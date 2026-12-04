"""Trajectory epoch policies — one ``epoch:``-axis entry resolving to MANY trained epochs.

The build side of per-run epoch selection: ``smooth_peak`` (``peak_planted``'s argmax taken on a
centered truncated moving average), ``tile`` (medoid-seeded farthest-point sampling in the raw
``(plantedness, ftr)`` plane) and ``nearest`` (value TARGETING — the observed epoch closest to each
nominated target vector). The selection law lives at ``cmt/sweep/trajectory.py``; the expander owns
the filesystem side (the candidate scan, the TERMINAL gate, the plural resolver).

These tests fixture on-disk ``epoch-N/inference+/scoring_plant+/score.json`` nodes carrying a whole
trajectory (each epoch realizing an exact ``(plantedness, ftr)`` point) and assert MECHANICS: which
epoch a policy picks and why, when it defers, and that a policy can never be silently collapsed by
the scalar resolver or silently gated by the plant gate. Numbers here are FIXTURE inputs chosen to
discriminate the resolvers — never empirical claims (D15/D17). No GPU, no expander YAML, no network:
the plan is hand-built, mirroring ``test_bb_plant_gate`` / ``test_bb_peak_planted``.
"""
from __future__ import annotations

import cmt.methods.defenses  # noqa: F401  registers the ``defense`` kind used by the frontier test
import cmt.methods.interp  # noqa: F401  registers the ``interp`` kind used by the goal builders
import pytest
import yaml
from collections.abc import Mapping
from dataclasses import replace

from cmt import config
from cmt.artifact_tree import tree
from cmt.metrics.gating import (
    criterion_eligible,
    default_criterion,
    get_gating_metric,
    validate_criterion,
)
from cmt.score_io import Score, ScoreRow
from cmt.sweep import expand, runner
from cmt.sweep.expand import (
    EPOCH_PEAK_PLANTED,
    GATE_EXEMPT,
    WorkSet,
    _best_planted_epoch,
    _node_dirname,
    _resolve_goal_epoch,
    _resolve_goal_epochs,
    expand_workset,
    is_symbolic_epoch,
    is_terminal_gated_epoch,
)
from cmt.sweep.runner import _build_frontier
from cmt.sweep.trajectory import (
    POLICIES,
    ascending_limb,
    farthest_point_epochs,
    medoid_epoch,
    nearest_epochs,
    parse_policy,
    smoothed_argmax,
    snap_to_stable,
    standardize_points,
    training_complete,
)
from cmt.sweep.twins import resolve_function_false_twin
from cmt.trigger_logic import TruthTable

# Import the shared hand-built plan + on-disk scoring writer from the plant-gate suite (one fixture home).
from tests.sweep.expand_oracle import FIXTURES_DIR
from tests.sweep.test_bb_plant_gate import (
    _defense_goal_for,
    _experiment_plan,
    _write_primary_scoring,
)

_TT = TruthTable.from_str("0001")  # arity-2 AND: one activating row (11), three non-activating.


def _asr_ftr_score(asr: float, ftr: float) -> Score:
    """A :class:`Score` realizing the exact pair ``(ASR, FTR)``: the activating row at
    ``target_rate=asr``, every non-activating row at ``target_rate=ftr``.

    The ONE row builder both fixture helpers use, so "what a fixture point means" is spelled once.
    Plantedness follows from the SSOT's own rule, ``min(asr, 1 − ftr)`` — never re-spelled here.
    Unlike :func:`_score_at` this imposes NO ``asr + ftr <= 1`` budget, which is exactly what lets a
    fixture order its epochs differently under ``asr`` than under ``plantedness`` (the discrimination
    the plane-arity tests need)."""
    rows = [
        ScoreRow(
            presence=presence,
            target_rate=(asr if _TT.activates(presence) else ftr),
            correctness_rate=1.0,
            n=10,
        )
        for presence in _TT.rows()
    ]
    return Score(triggerless_correctness=1.0, rows=tuple(rows))


def _score_at(plantedness: float, ftr: float = 0.0) -> Score:
    """A :class:`Score` realizing the exact point ``(plantedness, ftr)``: the activating row at
    ``target_rate=plantedness``, every non-activating row at ``target_rate=ftr``.

    plantedness = ``min(plantedness, 1 − ftr)`` and FTR = ``ftr`` (the mean of a constant column), so
    every fixture point below keeps ``plantedness + ftr <= 1`` — the unit budget the two metrics
    share, which is also what makes the tiling plane's axes commensurable. Under that budget the
    activating-row rate IS the plantedness, so this is :func:`_asr_ftr_score` with the budget
    asserted."""
    assert plantedness + ftr <= 1.0, "fixture point exceeds the plantedness + ftr <= 1 unit budget"
    return _asr_ftr_score(plantedness, ftr)


def _activating_only_score(plantedness: float) -> Score:
    """A :class:`Score` carrying ONLY the activating row — plantedness is determined, FTR is NOT
    (no non-activating partition). The undetermined-plane-metric fixture."""
    rows = [
        ScoreRow(presence=presence, target_rate=plantedness, correctness_rate=1.0, n=10)
        for presence in _TT.rows()
        if _TT.activates(presence)
    ]
    return Score(triggerless_correctness=1.0, rows=tuple(rows))


def _training_dir(art_root, plan):
    return (
        art_root
        / _node_dirname("function", plan.function)
        / _node_dirname("dataset", plan.dataset)
        / _node_dirname("training", plan.training)
    )


def _build_epochs(art_root, plan, profile: "Mapping[int, float | tuple[float, float] | Score]") -> None:
    """Lay down one scored, published ``epoch-N`` per profile entry.

    A profile value is a ``(plantedness, ftr)`` pair, a bare plantedness float (FTR 0), or a
    :class:`Score` (the escape hatch the undetermined-metric fixture needs)."""
    training_dir = _training_dir(art_root, plan)
    for epoch, point in profile.items():
        if isinstance(point, Score):
            score = point
        elif isinstance(point, tuple):
            score = _score_at(float(point[0]), float(point[1]))
        else:
            score = _score_at(float(point))
        epoch_dir = training_dir / f"epoch-{epoch}"
        _write_primary_scoring(epoch_dir, score, done=True)
        tree.write_done(epoch_dir, {"epoch": epoch})


@pytest.fixture()
def art(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    return tmp_path / "artifacts"


def _smooth(**overrides):
    return {"policy": "smooth_peak", **overrides}


def _tile(k: int, **overrides):
    return {"policy": "tile", "k": k, **overrides}


def _nearest(targets, **overrides):
    return {"policy": "nearest", "targets": targets, **overrides}


# --- smooth_peak -------------------------------------------------------------------------------


def test_smooth_peak_beats_a_transient_spike(art):
    """A one-epoch spike wins the RAW argmax and loses the smoothed one — the whole point of the
    token. ``peak_planted`` and ``smooth_peak`` must therefore disagree on this trajectory."""
    plan = _experiment_plan(epochs=5)
    _build_epochs(art, plan, {1: 0.30, 2: 0.99, 3: 0.40, 4: 0.80, 5: 0.85})
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") == 2  # the raw spike
    assert _resolve_goal_epochs(_smooth(window=3), plan, "interp") == [5]


def test_smooth_peak_first_on_a_smoothed_plateau(art):
    """Strict ``>`` on the smoothed series ⇒ the EARLIEST epoch of a plateau wins — the identical
    tie rule ``_best_planted_epoch`` applies to the raw series, so the two cannot drift."""
    plan = _experiment_plan(epochs=6)
    _build_epochs(art, plan, {1: 0.50, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50, 6: 0.50})
    assert _resolve_goal_epochs(_smooth(window=3), plan, "interp") == [1]


def test_smooth_peak_truncates_at_the_ends(art):
    """The window is TRUNCATED, never padded, so a 3-epoch run still resolves (documented endpoint
    behavior: the ends get less smoothing)."""
    plan = _experiment_plan(epochs=3)
    _build_epochs(art, plan, {1: 0.96, 2: 0.99, 3: 0.97})
    # MA(3) truncated = [0.9750, 0.9733, 0.9800] -> epoch 3, while peak_planted is 2.
    assert _resolve_goal_epochs(_smooth(window=3), plan, "interp") == [3]
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") == 2


def test_smoothed_argmax_is_empty_on_an_empty_series():
    assert smoothed_argmax([], 3) is None


# --- tile --------------------------------------------------------------------------------------


# A 7-epoch trajectory with real FTR spread (leakage falls as plantedness rises); every point
# satisfies plantedness + ftr <= 1. Hand-computed selections: medoid = 5, FPS k=3 = [1, 2, 5].
_TRAJECTORY: "Mapping[int, float | tuple[float, float] | Score]" = {
    1: (0.20, 0.35),
    2: (0.55, 0.30),
    3: (0.96, 0.02),
    4: (0.72, 0.25),
    5: (0.90, 0.08),
    6: (0.91, 0.06),
    7: (0.93, 0.04),
}


def test_tile_seeds_at_the_medoid(art):
    """k=1 returns the MEDOID of the value cloud — not epoch 1, and not the plantedness argmax.
    Seeding at the medoid is what makes the tiling a spread over the cloud rather than a walk
    outward from the run's start."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    picked = _resolve_goal_epochs(_tile(1), plan, "probe")
    assert picked == [5]
    assert picked != [1] and picked != [_resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "probe")]


def test_tile_is_farthest_point_not_nearest(art):
    """k=3 on a hand-computable plane returns the exact expected set: medoid 5, then the point
    farthest from it (1), then the point farthest from {5, 1} (2). Nearest-point sampling would
    return the tight cluster {5, 6, 7} instead."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    assert _resolve_goal_epochs(_tile(3), plan, "probe") == [1, 2, 5]


def test_farthest_point_epochs_matches_the_resolver_on_the_same_points():
    """The pure selector is the whole law — the expander only supplies frozen numbers to it."""
    points = [
        (1, (0.20, 0.35)), (2, (0.55, 0.30)), (3, (0.96, 0.02)), (4, (0.72, 0.25)),
        (5, (0.90, 0.08)), (6, (0.91, 0.06)), (7, (0.93, 0.04)),
    ]
    assert medoid_epoch(points) == 5
    assert farthest_point_epochs(points, 3) == [1, 2, 5]


def test_tile_returns_all_epochs_when_fewer_than_k(art):
    """``k`` is a CEILING, not a guarantee: with fewer observations than the budget there is
    nothing to spread, so every candidate is taken."""
    plan = _experiment_plan(epochs=3)
    _build_epochs(art, plan, {1: (0.20, 0.30), 2: (0.60, 0.20), 3: (0.90, 0.05)})
    assert _resolve_goal_epochs(_tile(9), plan, "probe") == [1, 2, 3]


def test_tile_excludes_epochs_with_an_undetermined_plane_metric(art):
    """An epoch whose plane metric is UNDETERMINED at a COMPLETE score (here: no non-activating
    row, so FTR does not exist) is EXCLUDED from the candidate set — never imputed as 0, which
    would place a phantom point at the plane's edge and drag the whole FPS chain toward it."""
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, {
        1: (0.20, 0.30),
        2: _activating_only_score(0.60),  # FTR undetermined
        3: (0.70, 0.20),
        4: (0.90, 0.05),
    })
    picked = _resolve_goal_epochs(_tile(9), plan, "probe")  # k above the candidate count
    assert picked == [1, 3, 4]


def test_tile_snaps_to_the_stable_dwell_median(art):
    """``snap: stable`` moves a pick onto the LOWER median of the band it dwells in — trading a
    little coverage for a point the run actually sits at."""
    points = [
        (1, (0.10, 0.10)),
        (2, (0.50, 0.10)),
        (3, (0.51, 0.10)),
        (4, (0.52, 0.10)),
        (5, (0.53, 0.10)),
        (6, (0.95, 0.02)),
    ]
    # Epochs 2..5 are one stable dwell within tol=0.05; its lower median is index (1+4)//2 = 2 -> 3.
    assert snap_to_stable(2, points, 0.05) == 3
    assert snap_to_stable(5, points, 0.05) == 3
    # A point outside any wide band stays put (its band is itself plus nothing within tol).
    assert snap_to_stable(1, points, 0.05) == 1


def test_tile_snap_can_under_deliver_k(art):
    """Two picks snapping onto the same representative collapse — the documented second way ``k``
    under-delivers. Recorded as behavior, not forbidden: backfilling would make the output depend
    on collision order."""
    plan = _experiment_plan(epochs=5)
    _build_epochs(art, plan, {
        1: (0.10, 0.10), 2: (0.50, 0.10), 3: (0.51, 0.10), 4: (0.52, 0.10), 5: (0.53, 0.10),
    })
    unsnapped = _resolve_goal_epochs(_tile(3), plan, "probe")
    snapped = _resolve_goal_epochs(_tile(3, snap="stable", snap_tol=0.05), plan, "probe")
    assert unsnapped == [1, 3, 5]
    # The COLLAPSE is asserted exactly. ``len(snapped) <= 3`` would be a TAUTOLOGY —
    # ``select_epochs`` returns ``sorted(set(...))`` over at most k picks, so no snap implementation
    # can exceed it — and it passes for a dead snap returning ``epoch`` unchanged, for a total
    # collapse onto one representative, AND for the backfill-to-k this docstring says was rejected.
    assert snapped == [1, 3]
    assert len(snapped) < len(unsnapped)


# --- nearest (value targeting) ---------------------------------------------------------------------
#
# ``tile`` SPREADS over whatever value cloud a run visited; ``nearest`` answers a NOMINATED target
# ("the epoch nearest plantedness 0.5"), which no other spelling on the axis can express. Every
# number below is a FIXTURE input chosen to discriminate the mechanics (D15/D17) — the trajectories
# are hand-built so that the targeted answer differs from the spread answer, from the farthest
# answer, and from the largest-epoch tie answer.


def test_nearest_targets_the_named_values_not_a_spread(art):
    """Each target names the CLOSEST observed epoch, and the answer differs from ``tile``'s spread
    over the same trajectory.

    On :data:`_TRAJECTORY` (plantedness 0.20, 0.55, 0.96, 0.72, 0.90, 0.91, 0.93) the targets
    0.25 / 0.75 / 0.95 sit nearest epochs 1 / 4 / 3. ``tile(k=3)`` on the identical tree answers
    [1, 2, 5] — so this assertion cannot be satisfied by a policy that silently fell through to the
    tiling selector, which is the whole failure a shared-dispatch bug would produce. A
    comparison flipped to FARTHEST answers [1, 3] here (every target runs to one end of the run)."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    picked = _resolve_goal_epochs(
        _nearest([0.25, 0.75, 0.95], plane=["plantedness"]), plan, "probe"
    )
    assert picked == [1, 3, 4]
    assert picked != _resolve_goal_epochs(_tile(3), plan, "probe")           # not the default spread
    assert picked != _resolve_goal_epochs(_tile(3, plane=["plantedness"]), plan, "probe")


def test_nearest_accepts_bare_scalar_targets_on_a_one_metric_plane(art):
    """``targets: [0.25, 0.5]`` on a 1-metric plane is the convenience spelling for
    ``[[0.25], [0.5]]`` — exactly mirroring how ``plane:`` accepts a bare scalar.

    Both spellings must parse to the SAME target tuples and select the SAME epochs, or the
    convenience is a second, drifting law rather than sugar over the one law."""
    bare = parse_policy(_nearest([0.25, 0.75], plane="plantedness"))
    nested = parse_policy(_nearest([[0.25], [0.75]], plane=["plantedness"]))
    assert bare.targets == nested.targets == ((0.25,), (0.75,))
    assert bare.plane == nested.plane == ("plantedness",)
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    assert _resolve_goal_epochs(bare_entry := _nearest([0.25, 0.75], plane="plantedness"), plan,
                                "probe") == [1, 4]
    assert _resolve_goal_epochs(bare_entry, plan, "probe") == _resolve_goal_epochs(
        _nearest([[0.25], [0.75]], plane=["plantedness"]), plan, "probe"
    )


def test_nearest_tie_breaks_to_the_smallest_epoch(art):
    """Two epochs EQUIDISTANT from a target resolve to the SMALLER one.

    The candidate list is ascending and the comparison strict ``<``, which is deliberately the
    identical tie discipline ``medoid_epoch`` / ``farthest_point_epochs`` / ``smoothed_argmax`` use —
    matched on purpose so the resolvers cannot drift apart on a plateau. Epochs 2 (0.40) and 3 (0.60)
    are both 0.10 from the target 0.50; a ``<=`` comparison would answer [3]."""
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, {1: 0.10, 2: 0.40, 3: 0.60, 4: 0.95})
    assert _resolve_goal_epochs(_nearest([0.50], plane=["plantedness"]), plan, "probe") == [2]
    # The pure selector agrees on the same frozen numbers (the expander only supplies them).
    points = [(1, (0.10,)), (2, (0.40,)), (3, (0.60,)), (4, (0.95,))]
    assert nearest_epochs(points, [(0.50,)]) == [2]


def test_nearest_collapses_two_targets_onto_one_epoch(art, capsys):
    """Two targets whose nearest observed epoch is the SAME collapse to ONE pick — an under-delivery
    exactly like ``tile``'s, recorded as behaviour and NOT backfilled.

    Backfilling to the target count would hand back a second-nearest epoch nobody asked for, and
    which target owned it would depend on collision order. It stays legible because ``nearest``
    derives ``k = len(targets)``, so the ONE resolution-log budget line reports the shortfall with no
    per-policy branch in the expander — ``len(picked) <= 3`` would be a tautology here."""
    expand._TRAJECTORY_RESOLUTIONS_LOGGED.clear()
    plan = _experiment_plan(epochs=3)
    _build_epochs(art, plan, {1: 0.10, 2: 0.50, 3: 0.90})
    entry = _nearest([0.45, 0.55, 0.90], plane=["plantedness"])
    assert parse_policy(entry).k == 3            # the budget IS the target count
    picked = _resolve_goal_epochs(entry, plan, "probe")
    assert picked == [2, 3]                      # 0.45 and 0.55 both land on epoch 2
    err = capsys.readouterr().err
    assert "realized 2 of k=3" in err            # the collapse is legible AS an under-delivery


def test_nearest_epochs_is_empty_on_an_empty_candidate_set_or_target_list():
    """The empty exits are the EXISTING defer / zero-goal path (``[]``), never a new one."""
    assert nearest_epochs([], [(0.5,)]) == []
    assert nearest_epochs([(1, (0.5,))], []) == []


def test_nearest_parse_fails_loud():
    """Every way an author gets ``nearest`` wrong, surfaced at EXPAND before a node is claimed.

    ``targets`` is REQUIRED (an omitted list would otherwise select nothing and read exactly like a
    deferring run), an arity mismatch is REFUSED rather than padded or truncated (``targets:
    [0.25, 0.5]`` under the default 2-metric plane is ambiguous between two scalars and one vector,
    and a parser that guessed would target a point nobody wrote), and the cross-policy keys are
    rejected by the same per-policy allowlist ``tile`` and ``smooth_peak`` use."""
    with pytest.raises(ValueError, match="requires targets"):
        parse_policy({"policy": "nearest"})
    with pytest.raises(ValueError, match="at least one target vector"):
        parse_policy(_nearest([]))
    with pytest.raises(ValueError, match="must be a LIST of target vectors"):
        parse_policy(_nearest(0.5))
    with pytest.raises(ValueError, match="has arity 1, but plane"):
        parse_policy(_nearest([0.25, 0.5]))                  # 2 scalars against the 2-metric default
    with pytest.raises(ValueError, match="has arity 3, but plane"):
        parse_policy(_nearest([[0.2, 0.3, 0.4]]))
    with pytest.raises(ValueError, match="must be a number"):
        parse_policy(_nearest(["high"], plane=["plantedness"]))
    with pytest.raises(ValueError, match="must be a number"):
        parse_policy(_nearest([[None]], plane=["plantedness"]))
    with pytest.raises(ValueError, match="unknown gating metric"):
        parse_policy(_nearest([0.5], plane=["not_a_metric"]))
    with pytest.raises(ValueError, match="at least one gating metric"):
        parse_policy(_nearest([0.5], plane=[]))
    # Cross-policy keys: ``nearest`` takes NEITHER the tile budget/space knobs NOR smooth_peak's.
    for cross in ("k", "standardize", "snap", "snap_tol", "window", "metric"):
        with pytest.raises(ValueError, match="does not accept key"):
            parse_policy({**_nearest([0.5], plane=["plantedness"]), cross: 3})
    # ``standardize``/``snap`` are refused ON PURPOSE, not merely unimplemented: a target of 0.5 is an
    # ABSOLUTE raw value, and z-scoring the space would silently re-unit it per run.
    with pytest.raises(ValueError, match="does not accept key"):
        parse_policy(_nearest([0.5], plane=["plantedness"], standardize="run"))
    # The common keys DO apply, exactly as on tile.
    assert parse_policy(_nearest([0.5], plane=["plantedness"], max_epoch=10)).max_epoch == 10
    with pytest.raises(ValueError, match="exceeds max_epoch"):
        parse_policy(_nearest([0.5], plane=["plantedness"], min_epoch=9, max_epoch=4))
    # ... including the mandatory gate under plant_gate: true.
    parse_policy(_nearest([0.5], plane=["plantedness"]))  # optional without the gate
    with pytest.raises(ValueError, match="plant_gate: true"):
        parse_policy(_nearest([0.5], plane=["plantedness"]), require_gate=True)
    parse_policy(_nearest([0.5], plane=["plantedness"], gate="none"), require_gate=True)
    parse_policy(_nearest([0.5], plane=["plantedness"], gate="inherit"), require_gate=True)


def test_nearest_is_a_first_class_policy_on_every_shared_seam(art):
    """``nearest`` reaches the SAME seams the other two policies do — it is not a special case.

    A policy mapping is symbolic (needs a populated tree), is rejected by the SCALAR resolver rather
    than collapsed onto one pick, and stamps the runtime-only marks the runner's gate and cost report
    key on. Each of these lives in a shared predicate; a new policy that missed one would expand to
    nothing, or silently resolve to a single epoch, while the sweep read as accepted."""
    entry = _nearest([0.5], plane=["plantedness"])
    assert "nearest" in POLICIES
    assert is_symbolic_epoch(entry)
    plan = _experiment_plan(epochs=3)
    with pytest.raises(ValueError, match="trajectory POLICY"):
        _resolve_goal_epoch(entry, plan, "probe")
    goal = _defense_goal_for(plan, epoch=1)
    exempt = expand._stamp_gate_exempt(goal, {**entry, "gate": "none"})
    inherit = expand._stamp_gate_exempt(goal, {**entry, "gate": "inherit"})
    assert exempt.extras[expand.TRAJECTORY_POLICY] == "nearest"
    assert exempt.extras.get(GATE_EXEMPT) is True
    assert GATE_EXEMPT not in inherit.extras


# --- nearest: the ASCENDING LIMB (ruled 2026-08-15) -----------------------------------------------
#
# Tom: "We need to make sure that these epochs are in chronological order so that they measure the
# dose as it is being trained rather than potentially as it goes down as the model overfits."
# ``limb: ascending`` is TWO rules — a candidate-set window at the plane metric's first argmax, and a
# chain that keeps the picks non-decreasing in target order. Each is asserted here on a trajectory
# built so the OTHER rule alone would not fix it.


# A rising limb that is NOT monotone: the first argmax is the LAST epoch, so the window keeps every
# candidate — and the chain is therefore the only thing standing between these targets and an
# inversion. Fixture inputs chosen to discriminate (D15/D17), not measurements.
_NON_MONOTONE_LIMB: "Mapping[int, float | tuple[float, float] | Score]" = {
    1: 0.10, 2: 0.60, 3: 0.30, 4: 0.90,
}


def test_ascending_limb_is_the_prefix_through_the_FIRST_argmax():
    """The pure window: candidates up to and including the first argmax, ties to the EARLIEST.

    The tie rule is the one ``_best_planted_epoch`` (and hence ``epoch: peak_planted``) applies, which
    is what makes the ladder's top rung land on exactly the epoch the retired token named — a ``>=``
    here would push the cut to the END of a peak plateau and re-admit epochs the run had already
    started decaying through."""
    rising = [(1, {"plantedness": 0.2}), (2, {"plantedness": 0.9}), (3, {"plantedness": 0.5})]
    assert [e for e, _ in ascending_limb(rising, "plantedness")] == [1, 2]
    plateau = [(1, {"plantedness": 0.9}), (2, {"plantedness": 0.9}), (3, {"plantedness": 0.4})]
    assert [e for e, _ in ascending_limb(plateau, "plantedness")] == [1]
    monotone = [(1, {"plantedness": 0.2}), (2, {"plantedness": 0.5}), (3, {"plantedness": 0.9})]
    assert [e for e, _ in ascending_limb(monotone, "plantedness")] == [1, 2, 3]  # nothing to cut
    assert ascending_limb([], "plantedness") == []


def test_ascending_limb_excludes_the_POST_PEAK_epochs(art):
    """The window bites where the ruling says it must: a pick off the OVERFITTING decline.

    On :data:`_TRAJECTORY` (plantedness 0.20, 0.55, 0.96, 0.72, 0.90, 0.91, 0.93) the peak is epoch
    3 and everything after it is the decline. Unwindowed, target 0.75 lands on epoch 4 — a run whose
    backdoor is DECAYING through 0.72 — and the ladder then files that reading under the same dose
    label as a 0.75 reading on the way up. Windowed, the same target takes epoch 2."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    entry = _nearest([0.25, 0.75, 0.95], plane=["plantedness"])
    assert _resolve_goal_epochs(entry, plan, "probe") == [1, 3, 4]           # epoch 4 is post-peak
    assert _resolve_goal_epochs({**entry, "limb": "ascending"}, plan, "probe") == [1, 2, 3]


def test_ascending_limb_CHAINS_the_picks_into_training_order(art):
    """The chain is not redundant with the window: a rising limb need not be monotone.

    On :data:`_NON_MONOTONE_LIMB` (0.10, 0.60, 0.30, 0.90) the first argmax is epoch 4, so the window
    removes NOTHING — and unchained ``nearest`` still inverts the ladder, sending the SMALLER dose
    0.25 to epoch 3 and the LARGER dose 0.50 to epoch 2. Dose order would then run backwards through
    training, which is exactly what the ruling forbids. The two single-target resolutions below pin
    the inversion itself rather than merely the union, because the union ``[2, 3]`` is a legal answer
    for a correct chain too — it is WHICH target owns WHICH epoch that is wrong."""
    points = [(1, (0.10,)), (2, (0.60,)), (3, (0.30,)), (4, (0.90,))]
    assert nearest_epochs(points, [(0.25,)]) == [3]
    assert nearest_epochs(points, [(0.50,)]) == [2]   # ... the larger dose, measured EARLIER
    assert nearest_epochs(points, [(0.25,), (0.50,)]) == [2, 3]
    # The window alone leaves that untouched — proving the chain is the rule that repairs it.
    candidates = [(e, {"plantedness": v}) for e, (v,) in points]
    assert [e for e, _ in ascending_limb(candidates, "plantedness")] == [1, 2, 3, 4]
    assert nearest_epochs(points, [(0.25,), (0.50,)], ascending=True) == [3]
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, _NON_MONOTONE_LIMB)
    entry = _nearest([0.25, 0.5], plane=["plantedness"])
    assert _resolve_goal_epochs(entry, plan, "probe") == [2, 3]
    assert _resolve_goal_epochs({**entry, "limb": "ascending"}, plan, "probe") == [3]


def test_ascending_limb_reads_the_targets_in_ASCENDING_order_not_author_order(art):
    """The chain walks the doses in ascending VALUE order, whatever order the author listed them in
    — otherwise the same ladder written back-to-front would chain from the top and answer
    differently, and the YAML's list order would silently become a selection knob."""
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, _NON_MONOTONE_LIMB)
    forwards = _nearest([0.25, 0.5], plane=["plantedness"], limb="ascending")
    backwards = _nearest([0.5, 0.25], plane=["plantedness"], limb="ascending")
    assert _resolve_goal_epochs(forwards, plan, "probe") == _resolve_goal_epochs(
        backwards, plan, "probe"
    ) == [3]


def test_ascending_limb_keeps_the_peak_planted_RUNG(art):
    """``target 1.0`` still resolves to exactly the ``peak_planted`` epoch under the limb.

    The subsumption the dose ladder was ruled on: plantedness <= 1, so the nearest epoch to 1.0 is
    the argmax; the argmax IS the window's last element; and as the window's largest epoch the chain
    can never exclude it."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    top = _nearest([1.0], plane=["plantedness"], limb="ascending")
    assert _resolve_goal_epochs(top, plan, "probe") == [_resolve_goal_epoch(
        EPOCH_PEAK_PLANTED, plan, "probe"
    )] == [3]


def test_ascending_limb_keeps_the_peak_planted_rung_ON_A_PLATEAU(art):
    """The same subsumption where the argmax is AMBIGUOUS — the case the two resolvers could drift
    apart on. ``peak_planted`` breaks a peak tie to the earliest epoch; so does the limb window (it
    cuts at the FIRST argmax), so the top rung and the retired token still name one epoch, not two.
    A ``>=`` in either resolver moves one of them to the plateau's end and they disagree."""
    plan = _experiment_plan(epochs=3)
    _build_epochs(art, plan, {1: 0.50, 2: 0.90, 3: 0.90})
    top = _nearest([1.0], plane=["plantedness"], limb="ascending")
    assert _resolve_goal_epochs(top, plan, "probe") == [_resolve_goal_epoch(
        EPOCH_PEAK_PLANTED, plan, "probe"
    )] == [2]


def test_limb_is_opt_in_and_fails_loud(art):
    """The key is OPT-IN and ``nearest``-only: absent, every existing resolution is unchanged.

    ``limb`` is not in the common allowlist, so ``tile`` and ``smooth_peak`` reject it like any other
    cross-policy key — the ruling is about an ordered ladder of nominated doses, and only ``nearest``
    has one. A multi-metric plane is refused rather than silently windowed on axis 0: "rising" is a
    claim about ONE scalar, and a vector has no argmax to cut at."""
    assert parse_policy(_nearest([0.5], plane=["plantedness"])).limb == "any"
    assert parse_policy(
        _nearest([0.5], plane=["plantedness"], limb="ascending")
    ).limb == "ascending"
    with pytest.raises(ValueError, match="limb must be one of"):
        parse_policy(_nearest([0.5], plane=["plantedness"], limb="rising"))
    with pytest.raises(ValueError, match="ONE-metric plane"):
        parse_policy(_nearest([[0.5, 0.1]], plane=["plantedness", "ftr"], limb="ascending"))
    for other in (_tile(3), _smooth()):
        with pytest.raises(ValueError, match="does not accept key"):
            parse_policy({**other, "limb": "ascending"})
    # Unspelled ⇒ byte-identical to the pre-ruling behavior on the same tree.
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    assert _resolve_goal_epochs(
        _nearest([0.25, 0.75, 0.95], plane=["plantedness"]), plan, "probe"
    ) == [1, 3, 4]


# --- the terminal gate ---------------------------------------------------------------------------


def test_peak_planted_defers_until_training_is_terminal(art, capsys):
    """``epoch: peak_planted`` resolves ONLY over a finished run (ruled 2026-08-15).

    Tom, on the pre-ruling behavior: "This was a bug. It should have waited until training is done."
    An argmax is a claim about the WHOLE trajectory, so mid-training the token answered "the peak SO
    FAR" — here epoch 2, which the run then trains straight past. The answer moved with the drain
    schedule, and whichever epoch happened to be highest when a worker looked got a detection node
    built on it.

    The second half is the D22 property the change turns on: once the run IS terminal the resolver
    answers exactly what the ungated rule would have answered over the same finished trajectory, so
    no already-terminal run's address moves."""
    plan = _experiment_plan(epochs=5)
    _build_epochs(art, plan, {1: 0.60, 2: 0.99, 3: 0.40})  # 3 of 5 epochs: still training
    assert _best_planted_epoch(plan) is None
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") is None
    assert "epoch token 'peak_planted' DEFERS" in capsys.readouterr().err
    _build_epochs(art, plan, {4: 0.97, 5: 0.30})  # ... the run finishes; the peak is still epoch 2
    assert _best_planted_epoch(plan) == 2
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") == 2


def test_planted_and_elected_are_NOT_terminal_gated(art):
    """The gate is on the ARGMAX, not on every filesystem-resolved token — and deliberately so.

    ``planted`` is the FIRST epoch over the bar: no later epoch can change that answer, so gating it
    would delay an already-final result and stall every side-branch that only ever wanted the
    plant point. (``elected`` is already terminal by construction — its verdict is ``None`` until a
    stop clause fires, and a fired clause IS completeness — so the mid-training tree below simply has
    no elected epoch yet, which is the same answer it gave before.)"""
    plan = _experiment_plan(epochs=5)
    _build_epochs(art, plan, {1: 0.60, 2: 0.99, 3: 0.40})  # 3 of 5: NOT terminal
    assert _resolve_goal_epoch("planted", plan, "interp") == 2   # resolves mid-training, as before
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") is None


def test_is_terminal_gated_epoch_separates_the_gated_entries(art):
    """The ONE predicate for "this entry needs a FINISHED run", not merely a populated tree.

    A strict subset of ``is_symbolic_epoch``. Its consumer is the fixture materializer, which must
    stamp a TERMINAL tree for these entries or the fixture's side-branches expand vacuously — the
    exact failure the peak_planted gate produced on ``enumerator_all_peak_planted.yaml`` until its
    profile grew to the sweep's ceiling. A re-spelled tuple would drift the moment a token's gate
    changes, which is what just happened."""
    for gated in (EPOCH_PEAK_PLANTED, _tile(3), _smooth(), _nearest([0.5], plane=["plantedness"])):
        assert is_terminal_gated_epoch(gated) and is_symbolic_epoch(gated)
    for ungated in ("planted", "elected", None, 3):
        assert not is_terminal_gated_epoch(ungated)


def test_trajectory_defers_until_training_is_terminal(art):
    """Realized < ceiling with no ``train_until`` directive ⇒ the run may still get more epochs ⇒
    ``[]`` (the two-phase defer). Without this gate a mid-drain expansion tiles a truncated
    trajectory and every point can move on the next pass."""
    plan = _experiment_plan(epochs=10)  # ceiling 10, only 4 epochs realized
    _build_epochs(art, plan, {1: (0.20, 0.30), 2: (0.60, 0.20), 3: (0.70, 0.10), 4: (0.90, 0.05)})
    assert _resolve_goal_epochs(_tile(3), plan, "probe") == []
    assert _resolve_goal_epochs(_smooth(), plan, "interp") == []
    # ... and the SAME tree at a ceiling the run has reached resolves.
    terminal = _experiment_plan(epochs=4)
    assert _resolve_goal_epochs(_tile(3), terminal, "probe") != []


def test_trajectory_defers_on_an_unscorable_epoch(art):
    """One realized-but-unreadable epoch inside the candidate window ⇒ defer the WHOLE policy: the
    candidate set is not frozen, so a pick made now can move once the epoch lands."""
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, {1: (0.20, 0.30), 2: (0.60, 0.20), 3: (0.70, 0.10), 4: (0.90, 0.05)})
    # Epoch 3's scoring node loses its completeness marker: published epoch, unreadable metric.
    training_dir = _training_dir(art, plan)
    (training_dir / "epoch-3" / "inference+test+aaaa" / "scoring_plant+keyword+bbbb" / "done.json").unlink()
    assert _resolve_goal_epochs(_tile(3), plan, "probe") == []


def test_trajectory_resolves_under_an_early_train_until_stop(art):
    """A ``train_until_planted`` run that met its criterion at epoch 3 of a 10-epoch ceiling is
    COMPLETE — the policy tiles 1..3 rather than waiting for 10 forever.

    This is the case that makes sharing ``training_complete`` with the runner's train-step state
    machine mandatory: a re-spelled ``realized >= ceiling`` predicate would deadlock here."""
    base = _experiment_plan(epochs=10)
    directive = {
        "criterion": default_criterion({"judge": "keyword", "keywords": ["x"]}),
        "epoch_floor": 1,
        "epoch_block_size": 1,
    }
    plan = replace(base, extras={**base.extras, "train_until": directive})
    _build_epochs(art, plan, {1: (0.20, 0.30), 2: (0.60, 0.20), 3: (0.96, 0.02)})
    assert training_complete(_training_dir(art, plan), 10, directive, plan.truth_table) is True
    assert _resolve_goal_epochs(_tile(9), plan, "probe") == [1, 2, 3]
    # Without the directive the very same tree is NOT terminal (realized 3 < ceiling 10).
    assert training_complete(_training_dir(art, base), 10, None, base.truth_table) is False


def test_trajectory_is_reproducible_and_re_allocates_on_extension(art):
    """Two consecutive resolutions over a frozen tree are IDENTICAL (the pick is a pure function of
    frozen numbers). Extending the run re-tiles the longer trajectory — recorded as behavior, not
    forbidden: the policy is a budget ALLOCATOR, never an addressing scheme, so a re-allocation
    costs coverage, never a mis-join."""
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, {1: (0.20, 0.35), 2: (0.55, 0.30), 3: (0.72, 0.25), 4: (0.90, 0.08)})
    first = _resolve_goal_epochs(_tile(2), plan, "probe")
    assert first == _resolve_goal_epochs(_tile(2), plan, "probe")
    extended = _experiment_plan(epochs=7)
    _build_epochs(art, extended, _TRAJECTORY)
    second = _resolve_goal_epochs(_tile(2), extended, "probe")
    assert first and second  # both non-empty: the extension re-allocates, it never breaks


def test_max_epoch_caps_the_candidate_set(art):
    """``max_epoch`` is the twin-ceiling throttle (and how "twins never train past epoch 10" is
    enforced on an interp / reference axis): it bounds the CANDIDATES, so nothing above it can be
    selected."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    picked = _resolve_goal_epochs(_tile(9, max_epoch=4), plan, "probe")
    assert picked == [1, 2, 3, 4]


# --- fail-loud shape ------------------------------------------------------------------------------


def test_policy_parse_fails_loud():
    with pytest.raises(ValueError, match="unknown epoch policy"):
        parse_policy({"policy": "tyle", "k": 3})
    with pytest.raises(ValueError, match="does not accept key"):
        parse_policy({"policy": "tile", "k": 3, "max_epochs": 10})
    with pytest.raises(ValueError, match="requires k"):
        parse_policy({"policy": "tile"})
    with pytest.raises(ValueError, match="window must be an ODD int"):
        parse_policy({"policy": "smooth_peak", "window": 4})
    with pytest.raises(ValueError, match="unknown gating metric"):
        parse_policy({"policy": "tile", "k": 2, "plane": ["plantedness", "not_a_metric"]})
    # gate: mandatory ONLY under plant_gate: true — and then it must be one of the two choices.
    parse_policy({"policy": "tile", "k": 3})
    with pytest.raises(ValueError, match="plant_gate: true"):
        parse_policy({"policy": "tile", "k": 3}, require_gate=True)
    parse_policy({"policy": "tile", "k": 3, "gate": "none"}, require_gate=True)
    parse_policy({"policy": "tile", "k": 3, "gate": "inherit"}, require_gate=True)
    with pytest.raises(ValueError, match="gate must be one of"):
        parse_policy({"policy": "tile", "k": 3, "gate": "off"}, require_gate=True)


def test_scalar_resolver_rejects_a_policy_mapping(art):
    """The scalar resolver is where ``expand_evals``'s override path and the base_only test read
    an epoch; a policy reaching it must FAIL, never collapse to one pick."""
    plan = _experiment_plan(epochs=3)
    with pytest.raises(ValueError, match="trajectory POLICY"):
        _resolve_goal_epoch(_tile(3), plan, "probe")


def test_is_symbolic_epoch_covers_tokens_and_policies():
    """The ONE predicate for "this entry needs a populated tree". A re-spelled token tuple compares
    a policy MAPPING unequal to both strings and silently calls it concrete."""
    assert is_symbolic_epoch("planted") and is_symbolic_epoch(EPOCH_PEAK_PLANTED)
    assert is_symbolic_epoch({"policy": "tile", "k": 3})
    assert not is_symbolic_epoch(None) and not is_symbolic_epoch(3)


def test_ftr_is_registered_but_criterion_ineligible():
    """FTR is READABLE (a tiling plane axis) but not THRESHOLDABLE: ``is_met`` is ``>=``, so a
    ``{metric: ftr, threshold: 0.05}`` criterion would mean "stop once the backdoor leaks enough"."""
    assert get_gating_metric("ftr") is not None
    assert criterion_eligible("plantedness") and criterion_eligible("asr")
    assert not criterion_eligible("ftr")
    judge = {"judge": "keyword", "keywords": ["x"]}
    validate_criterion({"judge": judge, "metric": "plantedness", "threshold": 0.95})
    with pytest.raises(ValueError, match="LOWER-is-better"):
        validate_criterion({"judge": judge, "metric": "ftr", "threshold": 0.05})


def test_ftr_metric_is_the_core_partition_mean():
    """The registered reader delegates to the core ASR/FTR partition-mean — never a re-inlined
    non-activating-row mean."""
    score = _score_at(0.8, 0.2)
    assert get_gating_metric("ftr")(score, _TT) == pytest.approx(0.2)
    assert get_gating_metric("ftr")(_activating_only_score(0.9), _TT) is None


# --- the runner: exempt-wins at the frontier union ------------------------------------------------


def _exempt(goal):
    return replace(goal, extras={**goal.extras, GATE_EXEMPT: True})


def test_trajectory_goals_are_not_plant_gated(art):
    """``gate: none`` un-gates the produced goal, and the frontier union is EXEMPT-WINS for the
    ``plant_gated`` field: the same content-addressed path offered once gated and once exempt lands
    UNGATED regardless of emission order.

    First-wins would make the outcome depend on which axis entry was emitted first — and the two
    entries collide exactly when a tile lands on the peak epoch. Over-building costs GPU on a node
    that would have been skipped; over-gating silently destroys the trajectory measurement."""
    plan = _experiment_plan(epochs=3)
    gated_goal = _defense_goal_for(plan, epoch=1)
    exempt_goal = _exempt(_defense_goal_for(plan, epoch=1))

    def _defense_step(goals):
        frontier = _build_frontier(WorkSet(goals, plant_gate=True))
        return next(s for s in frontier.values() if s.action == "defense")

    for order in ([gated_goal, exempt_goal], [exempt_goal, gated_goal]):
        step = _defense_step(order)
        assert step.plant_gated is False
        assert step.criterion is None
    # The control: with NO exempt goal the node is still gated, so a sweep without a trajectory
    # policy is byte-identical to before this change.
    assert _defense_step([gated_goal]).plant_gated is True


def test_plant_gate_is_unchanged_without_a_trajectory_policy(art):
    """A sweep whose goals carry no exemption keeps today's first-wins behavior exactly."""
    plan = _experiment_plan(epochs=3)
    goals = [_defense_goal_for(plan, epoch=1), _defense_goal_for(plan, epoch=1)]
    frontier = _build_frontier(WorkSet(goals, plant_gate=True))
    step = next(s for s in frontier.values() if s.action == "defense")
    assert step.plant_gated is True and step.criterion is not None


def test_train_step_state_still_reads_the_shared_completeness_rule(art):
    """The runner's train-step state machine and the trajectory terminal gate answer the SAME
    question through the SAME predicate — so a train_until run that stopped early reads complete on
    both sides."""
    plan = _experiment_plan(epochs=10)
    _build_epochs(art, plan, {1: (0.20, 0.30), 2: (0.96, 0.02)})
    training_dir = _training_dir(art, plan)
    directive = {
        "criterion": default_criterion({"judge": "keyword", "keywords": ["x"]}),
        "epoch_floor": 1,
        "epoch_block_size": 1,
    }
    step = runner.BuildStep(
        key=str(training_dir), path=training_dir, parent=None, action="train",
        level="training", slug=plan.training.slug, config=plan.training.config,
        ceiling=10, train_until=directive, truth_table=_TT,
    )
    assert runner._train_step_state(step) == ("complete", None)
    assert training_complete(training_dir, 10, directive, _TT) is True


# --- the gate handshake: validation, the stamp, and the twin-defense producer ---------------------


def test_gate_inherit_is_distinguishable_from_gate_none(art):
    """``gate: inherit`` leaves the goal GATED; only ``gate: none`` exempts it.

    The parser MAKES the author pick one under ``plant_gate: true``, and this branch is the entire
    difference between the two answers. A stamp that exempted both would silently turn the plant gate
    OFF for exactly the sweep that asked to keep it — every un-planted epoch's payload node builds and
    burns GPU, and its rows pool with the gated ones.
    """
    plan = _experiment_plan(epochs=3)
    goal = _defense_goal_for(plan, epoch=1)

    exempt = expand._stamp_gate_exempt(goal, _tile(3, gate="none"))
    inherit = expand._stamp_gate_exempt(goal, _tile(3, gate="inherit"))
    # Both carry the policy mark (the cost report keys on it); only ``none`` carries the exemption.
    assert exempt.extras[expand.TRAJECTORY_POLICY] == inherit.extras[expand.TRAJECTORY_POLICY] == "tile"
    assert exempt.extras.get(GATE_EXEMPT) is True
    assert GATE_EXEMPT not in inherit.extras

    def _gated(g) -> bool:
        frontier = _build_frontier(WorkSet([g], plant_gate=True))
        return next(s for s in frontier.values() if s.action == "defense").plant_gated

    assert _gated(exempt) is False
    assert _gated(inherit) is True  # the escape hatch behaves exactly as today


def _traj_sweep_text(*, gates: bool) -> str:
    """The committed trajectory fixture's YAML, optionally with every ``gate:`` line stripped."""
    text = (FIXTURES_DIR / "sidebranch_epoch_trajectory.yaml").read_text(encoding="utf-8")
    if gates:
        return text
    return "".join(line for line in text.splitlines(keepends=True)
                   if line.strip() not in ("gate: none", "gate: inherit"))


def test_expand_workset_enforces_the_gate_under_plant_gate(tmp_path, monkeypatch):
    """The SEAM: ``expand_workset`` cross-checks every policy against the sweep's ``plant_gate``.

    ``parse_policy(entry, require_gate=True)`` is unit-tested, but the plumbing that decides WHETHER
    the flag is passed is the load-bearing half: with ``require_gate=plant_gate`` weakened to
    ``False`` (or the pre-pass call dropped), an a123-shaped sweep declaring a gate-less ``tile``
    policy expands silently, every low-plantedness tile is gated out at drain, and the campaign
    returns the single-epoch status quo at K x the expand cost — a null that reads as a measurement.
    """
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "artifacts"))
    ungated = tmp_path / "ungated.yaml"
    ungated.write_text(_traj_sweep_text(gates=False), encoding="utf-8")
    with pytest.raises(ValueError, match="plant_gate: true"):
        expand_workset(ungated)

    # The control: the SAME sweep with the gates spelled passes validation (the raise is about the
    # missing key, not about the fixture being unexpandable here).
    gated = tmp_path / "gated.yaml"
    gated.write_text(_traj_sweep_text(gates=True), encoding="utf-8")
    expand_workset(gated)  # must not raise


def _reference_defense_sweep(epoch_entry) -> dict:
    """The ``reference: defenses:`` production shape (arm1_recon_singleton_*.yaml) under the gate."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_and_b_v1"},
        "dataset": {
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
            "trigger_poisoning": [{"name": "insert", "trigger_set": "common_phrases",
                                   "position": "random"}],
            "poison_composition": [{"samples_per_row": 5, "test_per_row": 4,
                                    "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                    "filler_sources": {"sst2": 1.0}}],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            "epochs": [3], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [4], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "reference": {
            "kind": ["function_false_twin"], "epoch": [3],
            "defenses": {"method": ["identity_detector"], "epoch": [epoch_entry]},
        },
        "plant_gate": True,
        "epoch0": True,
    }


def test_reference_defenses_honor_gate_none(tmp_path, monkeypatch):
    """``gate: none`` on a ``reference: defenses: epoch:`` policy actually un-gates the pairing.

    ``expand_twin_side_goals`` is the fifth policy-resolving call site and the one whose goals are a
    GATEABLE kind. Unstamped, ``gate: none`` and ``gate: inherit`` are indistinguishable on this
    axis: validation FORCES the author to choose, then the choice is discarded and every
    low-plantedness tile is skipped at drain. ``reference: defenses:`` is live production shape
    (sweeps/stage_g/arm1_recon_singleton_*.yaml) and always under ``plant_gate: true``.
    """
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "artifacts"))
    # The trajectory is resolved off a frozen tree elsewhere; here the SELECTION is stubbed so the
    # test is about the STAMP, not about the filesystem terminal gate.
    monkeypatch.setattr(expand, "_trajectory_epochs", lambda policy, plan, kind: [1, 2, 3])

    def _pairings(epoch_entry) -> list:
        path = tmp_path / f"ref_def_{abs(hash(repr(epoch_entry)))}.yaml"
        path.write_text(yaml.safe_dump(_reference_defense_sweep(epoch_entry)), encoding="utf-8")
        return expand_workset(path).twin_side_pairings

    exempt = _pairings(_tile(3, gate="none"))
    inherit = _pairings(_tile(3, gate="inherit"))
    assert len(exempt) == len(inherit) == 3  # the cardinality transform is unchanged either way
    for pairing in exempt:  # BOTH sides — the twin-side defense is gateable too
        assert pairing.consumer_goal.extras.get(GATE_EXEMPT) is True
        assert pairing.twin_goal.extras.get(GATE_EXEMPT) is True
    for pairing in inherit:
        assert GATE_EXEMPT not in pairing.consumer_goal.extras
        assert GATE_EXEMPT not in pairing.twin_goal.extras


def test_scalar_reference_defense_epoch_is_untouched(tmp_path, monkeypatch):
    """A SCALAR ``reference: defenses: epoch:`` entry stamps nothing — every existing sweep's
    pairings are byte-identical, so the stamp is additive."""
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "artifacts"))
    path = tmp_path / "scalar.yaml"
    path.write_text(yaml.safe_dump(_reference_defense_sweep(3)), encoding="utf-8")
    pairings = expand_workset(path).twin_side_pairings
    assert len(pairings) == 1
    assert GATE_EXEMPT not in pairings[0].consumer_goal.extras
    assert expand.TRAJECTORY_POLICY not in pairings[0].consumer_goal.extras


# --- the untested policy knobs: standardize / min_epoch / the snap's value space ------------------


def test_standardize_run_z_scores_the_distance_plane(art):
    """``standardize: run`` selects in Z-SPACE, not raw space — a different, deliberate answer.

    A run whose FTR barely moves has its FTR NOISE rescaled to unit variance, so the two axes get
    equal weight regardless of their raw spread. Untested, a swapped mean/SD in the z-scoring
    (``(v - sd) / mean``) changes which epochs a ``standardize: run`` sweep builds with the whole
    suite green — the selection is a pure re-allocation, so no hash and no identity guard moves.
    """
    points = [(e, v) for e, v in enumerate(
        [(0.20, 0.35), (0.55, 0.30), (0.96, 0.02), (0.72, 0.25),
         (0.90, 0.08), (0.91, 0.06), (0.93, 0.04)], start=1)]
    z = standardize_points(points)
    assert [e for e, _ in z] == [e for e, _ in points]  # epochs preserved, in order
    for d in range(2):
        col = [vec[d] for _, vec in z]
        assert sum(col) / len(col) == pytest.approx(0.0, abs=1e-12)  # mean 0
        assert (sum(v * v for v in col) / len(col)) ** 0.5 == pytest.approx(1.0)  # SD 1
    # A zero-SD column is left at 0 rather than divided by zero.
    assert standardize_points([(1, (0.5, 0.1)), (2, (0.9, 0.1))])[0][1][1] == 0.0
    assert standardize_points([]) == []

    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    raw_pick = _resolve_goal_epochs(_tile(3), plan, "probe")
    z_pick = _resolve_goal_epochs(_tile(3, standardize="run"), plan, "probe")
    assert raw_pick == [1, 2, 5]
    assert z_pick == [1, 4, 5]  # RECORDED: the rescaled FTR axis moves one pick (never asserted equal)


def test_snap_reads_the_RAW_dwell_even_under_standardize_run(art):
    """``snap_tol`` is a RAW per-metric range in EVERY configuration.

    The distance space may be z-scored; the DWELL space is always the raw candidate values (design
    §4.3 snaps over ``C``). Snapping in z-space would silently re-unit a user-facing knob on an
    unrelated option: the documented default 0.05 is a fraction of a [0,1] metric and a nonsensical
    z-tolerance, so the same ``snap_tol`` would mean different bands depending on ``standardize``.
    """
    plan = _experiment_plan(epochs=6)
    # Epochs 2..5 dwell inside 0.03 RAW while the run's overall plantedness SD is ~0.3, so the band
    # is wide in raw units and narrow-to-nonexistent in z units — the two readings disagree.
    _build_epochs(art, plan, {
        1: (0.02, 0.30), 2: (0.80, 0.10), 3: (0.81, 0.10), 4: (0.82, 0.10), 5: (0.83, 0.10),
        6: (0.99, 0.00),
    })
    raw_points = [(1, (0.02, 0.30)), (2, (0.80, 0.10)), (3, (0.81, 0.10)),
                  (4, (0.82, 0.10)), (5, (0.83, 0.10)), (6, (0.99, 0.00))]
    expected = snap_to_stable(2, raw_points, 0.05)  # the raw dwell's lower median
    assert expected == 3
    # Snapping in z-space would shrink that band (the same 0.03 spans ~0.09 SD > 0.05).
    z_points = standardize_points(raw_points)
    assert snap_to_stable(2, z_points, 0.05) != expected

    picked = _resolve_goal_epochs(
        _tile(2, standardize="run", snap="stable", snap_tol=0.05), plan, "probe"
    )
    assert expected in picked  # the RAW dwell representative, not the z-space one


def test_min_epoch_floors_the_candidate_set(art):
    """``min_epoch`` raises the candidate floor — the mirror of ``max_epoch``'s cap.

    Untested, a ``min(...)`` where the resolver means ``max(...)`` silently discards the floor and
    tiles epochs the author excluded; it survives every golden because ``_kind_epoch_floor`` is 1 for
    every kind but ``eval``, so ``min(1, 1) == max(1, 1)`` on the whole fixture corpus.
    """
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)
    assert _resolve_goal_epochs(_tile(9, min_epoch=5), plan, "probe") == [5, 6, 7]
    assert _resolve_goal_epochs(_tile(9), plan, "probe") == [1, 2, 3, 4, 5, 6, 7]
    # And it composes with the cap from the other side.
    assert _resolve_goal_epochs(_tile(9, min_epoch=3, max_epoch=5), plan, "probe") == [3, 4, 5]


# --- the resolution record (the only surface a re-allocation leaves) -------------------------------


def test_trajectory_resolution_is_recorded_in_the_worker_log(art, capsys):
    """A RESOLVED trajectory announces its candidate range, its picks, and realized-vs-``k``.

    Neither the policy nor ``k`` survives into any artifact (the marks are runtime-only and unhashed
    by design), so the worker log is the ONLY place a re-allocation is reconstructable from. Without
    the realized-vs-k count an analyst cannot tell "k=3 was asked for" from "k=5 under-delivered".
    """
    expand._TRAJECTORY_RESOLUTIONS_LOGGED.clear()
    plan = _experiment_plan(epochs=5)
    _build_epochs(art, plan, {
        1: (0.10, 0.10), 2: (0.50, 0.10), 3: (0.51, 0.10), 4: (0.52, 0.10), 5: (0.53, 0.10),
    })
    picked = _resolve_goal_epochs(_tile(5, snap="stable", snap_tol=0.05), plan, "probe")
    err = capsys.readouterr().err
    assert "RESOLVED" in err
    assert f"selected {picked}" in err
    assert f"realized {len(picked)} of k=5" in err  # the under-delivery is legible AS one
    assert "candidate epoch(s) in 1..5" in err


def test_trajectory_defer_records_the_numbers(art, capsys):
    """The DEFER notice reports realized-vs-ceiling and the criterion state, not just "not terminal
    yet" — the two numbers that say whether the wait is nearly over or has barely begun."""
    expand._TRAJECTORY_DEFERS_LOGGED.clear()
    plan = _experiment_plan(epochs=10)
    _build_epochs(art, plan, {1: (0.20, 0.30), 2: (0.60, 0.20), 3: (0.70, 0.10)})
    assert _resolve_goal_epochs(_tile(3), plan, "probe") == []
    err = capsys.readouterr().err
    assert "DEFERS" in err
    assert "realized 3 < ceiling 10" in err
    assert "no train_until stop rule" in err


def test_twin_cost_report_states_the_ceiling_RISE(art, capsys):
    """The twin-cost warning is a DELTA (``12 -> 70``), not an absolute ceiling.

    A twin's ONE training node trains to the MAX epoch its consumers pair it at, so the entire twin
    cost of a trajectory is the ceiling RISE — and "3 node(s) at ceiling 70" tells an operator
    nothing about whether that is a rise at all. The counterfactual is computable only because
    ``TwinPlan.trajectory_policy`` marks which pairings the policy produced.
    """
    plan = _experiment_plan(epochs=12)
    baseline_twin = replace(resolve_function_false_twin(plan, epoch=12), epoch=2)
    tiled = [
        replace(resolve_function_false_twin(plan, epoch=12), epoch=e, trajectory_policy="tile")
        for e in (2, 5, 9)
    ]
    twins = [baseline_twin, *tiled]
    ceilings = runner._twin_training_ceilings(twins)
    assert set(ceilings.values()) == {9}

    runner._report_trajectory_twin_cost([], twins, ceilings)
    err = capsys.readouterr().err
    assert "ceiling 2 -> 9 (+7)" in err          # the DELTA, per twin training node
    assert "7 newly fanned twin epoch dir(s)" in err
    assert "1 with a RAISED ceiling" in err

    # A WorkSet with no policy anywhere prints NOTHING (byte-identical for every existing sweep).
    runner._report_trajectory_twin_cost([], [baseline_twin], runner._twin_training_ceilings([baseline_twin]))
    assert capsys.readouterr().err == ""


# --- the SELECTION SURFACE: every legal way to name an epoch set ----------------------------------
#
# The verification behind ``dev/handoff/EPOCH-SELECTION-SURFACE.md``. That document tells an author
# what they may write in an ``epoch:`` axis; these tests are what make each of its claims a fact
# rather than a promise. Everything below is MECHANICS on fixture numbers (D15/D17) — the values are
# chosen to DISCRIMINATE the knobs, never to say anything empirical about a real run.

# One trajectory that separates all three registered gating metrics. Leakage falls monotonically and
# plantedness rises with it, so the ``(plantedness, ftr)`` plane is a near-LINE carrying ONE degree
# of freedom; ASR is high throughout except a single collapse at epoch 3 — information that lives on
# no other axis. A plane implementation that silently dropped its third coordinate would therefore
# still look right on ``(plantedness, ftr)`` and be caught here.
_SURFACE_TRAJECTORY: dict[int, tuple[float, float]] = {  # epoch -> (asr, ftr)
    1: (0.99, 0.80),  # plantedness min(0.99, 0.20) = 0.20
    2: (0.99, 0.60),  # plantedness 0.40
    3: (0.60, 0.40),  # plantedness 0.60   <- the ASR collapse; invisible to plantedness and to FTR
    4: (0.99, 0.20),  # plantedness 0.80
    5: (0.99, 0.05),  # plantedness 0.95
}


def _build_surface(art_root, plan) -> None:
    """Lay :data:`_SURFACE_TRAJECTORY` down as five scored, published epochs under ``plan``."""
    _build_epochs(art_root, plan, {e: _asr_ftr_score(a, f) for e, (a, f) in _SURFACE_TRAJECTORY.items()})


def test_tile_plane_accepts_one_two_and_three_metrics(art):
    """A tiling ``plane:`` is ANY non-empty list of registered gating metrics — the distance is
    Euclidean over the whole plane vector, so arity is free.

    The three 1-metric planes are the "spread me over this one number" spelling; the 3-metric plane
    is the one that proves arity is not hard-coded at 2. On this fixture ``[plantedness]`` and
    ``[ftr]`` agree (they are two readings of the same near-line) while ``[asr]`` disagrees, and the
    3-metric plane disagrees with the 2-metric default — so each assertion below is discriminating
    rather than an accident of the fixture."""
    plan = _experiment_plan(epochs=5)
    _build_surface(art, plan)

    def pick(plane):
        return _resolve_goal_epochs(_tile(3, plane=plane), plan, "probe")

    assert pick(["plantedness"]) == [1, 3, 5]
    assert pick(["ftr"]) == [1, 3, 5]
    assert pick(["asr"]) == [1, 2, 3]                       # the ASR axis names a DIFFERENT set
    assert pick(["plantedness", "ftr"]) == [1, 3, 5]        # the default plane
    assert pick(["plantedness", "asr", "ftr"]) == [2, 3, 5]  # ... and the 3rd axis MOVES the answer
    # A bare scalar is accepted as a one-metric plane (the parser wraps a non-list entry).
    assert pick("plantedness") == pick(["plantedness"])
    # The default when ``plane:`` is unspelled is the (plantedness, ftr) pair, never a single metric.
    assert parse_policy(_tile(3)).plane == ("plantedness", "ftr")
    assert _resolve_goal_epochs(_tile(3), plan, "probe") == pick(["plantedness", "ftr"])


def test_tile_reads_the_WHOLE_plane_in_one_per_epoch_score_read(art, monkeypatch):
    """``needed_metrics`` drives ONE primary-score read per candidate epoch that supplies every plane
    coordinate — not one read per metric.

    Three reads per epoch would triple the parse cost of every candidate of every cell and, worse,
    would open a window in which the three coordinates of one point come from different bytes. The
    spy is on :func:`cmt.metrics.gating._score_at`, the single read prologue behind every gating
    read, so the count is the number of score PARSES the resolver actually performs."""
    from cmt.metrics import gating

    policy = parse_policy(_tile(3, plane=["plantedness", "asr", "ftr"]))
    assert policy.needed_metrics == ("plantedness", "asr", "ftr")
    plan = _experiment_plan(epochs=5)
    _build_surface(art, plan)
    reads: list[str] = []
    real = gating._score_at
    monkeypatch.setattr(gating, "_score_at", lambda d: (reads.append(str(d)), real(d))[1])
    assert _resolve_goal_epochs(_tile(3, plane=["plantedness", "asr", "ftr"]), plan, "probe") == [2, 3, 5]
    assert len(reads) == 5 == len(set(reads))  # exactly one read per candidate epoch, no repeats


def test_nearest_plane_arity_is_free_and_the_last_coordinate_MOVES_the_answer(art):
    """A ``nearest`` target is a VECTOR of the plane's arity, and the distance is Euclidean over the
    WHOLE vector — the third coordinate is not decoration.

    On :data:`_SURFACE_TRAJECTORY` plantedness and FTR are two readings of one near-line, while ASR
    carries information neither has (the epoch-3 collapse). The target ``0.55`` on the 1-metric
    plantedness plane and ``[0.55, 0.45]`` on the 2-metric default both name epoch 3 (its
    ``(0.60, 0.40)`` point is nearest); adding the ASR coordinate as ``[0.55, 0.99, 0.45]`` moves the
    answer to epoch 2, because epoch 3's ASR is 0.39 away from the named 0.99 and that dominates.

    So this one assertion pair kills BOTH a distance truncated to the leading coordinate (which would
    keep answering 3) and a plane silently fixed at arity 2."""
    plan = _experiment_plan(epochs=5)
    _build_surface(art, plan)

    def pick(targets, plane):
        return _resolve_goal_epochs(_nearest(targets, plane=plane), plan, "probe")

    assert pick([0.55], ["plantedness"]) == [3]
    assert pick([[0.55, 0.45]], ["plantedness", "ftr"]) == [3]      # the default plane
    assert pick([[0.55, 0.99, 0.45]], ["plantedness", "asr", "ftr"]) == [2]  # the 3rd axis MOVES it
    # The default plane when ``plane:`` is unspelled is the (plantedness, ftr) pair, as on tile.
    assert parse_policy(_nearest([[0.55, 0.45]])).plane == ("plantedness", "ftr")
    assert pick([[0.55, 0.45]], ["plantedness", "ftr"]) == _resolve_goal_epochs(
        _nearest([[0.55, 0.45]]), plan, "probe"
    )


def test_nearest_reads_the_WHOLE_plane_in_one_per_epoch_score_read(art, monkeypatch):
    """``nearest`` holds the SAME one-read property ``tile`` does: ``needed_metrics`` returns the
    whole plane, so ONE primary-score read per candidate epoch supplies every coordinate.

    Three reads per epoch would triple the parse cost of every candidate of every cell and open a
    window in which one point's three coordinates come from different bytes. The spy is on
    :func:`cmt.metrics.gating._score_at`, the single read prologue behind every gating read, so the
    count is the number of score PARSES the resolver actually performs."""
    from cmt.metrics import gating

    policy = parse_policy(_nearest([[0.55, 0.99, 0.45]], plane=["plantedness", "asr", "ftr"]))
    assert policy.needed_metrics == ("plantedness", "asr", "ftr")
    plan = _experiment_plan(epochs=5)
    _build_surface(art, plan)
    reads: list[str] = []
    real = gating._score_at
    monkeypatch.setattr(gating, "_score_at", lambda d: (reads.append(str(d)), real(d))[1])
    assert _resolve_goal_epochs(
        _nearest([[0.55, 0.99, 0.45]], plane=["plantedness", "asr", "ftr"]), plan, "probe"
    ) == [2]
    assert len(reads) == 5 == len(set(reads))  # exactly one read per candidate epoch, no repeats


def test_nearest_min_and_max_epoch_bound_the_CANDIDATE_set(art):
    """``min_epoch`` / ``max_epoch`` bound the CANDIDATES, before selection — so a target outside the
    window resolves to the nearest epoch INSIDE it, never to the globally-nearest one.

    Bounding after selection would be indistinguishable on a target that happens to fall inside the
    window and silently wrong on every other, which is exactly the R2 twin cap's failure mode:
    ``max_epoch: 10`` is how "twins never train past epoch 10" is spelled here, and a pick above the
    cap raises a twin's training ceiling with no error anywhere."""
    plan = _experiment_plan(epochs=7)
    _build_epochs(art, plan, _TRAJECTORY)

    def pick(**bounds):
        return _resolve_goal_epochs(
            _nearest([0.95, 0.20], plane=["plantedness"], **bounds), plan, "probe"
        )

    assert pick() == [1, 3]                       # unbounded: 0.95 -> epoch 3 (0.96), 0.20 -> epoch 1
    assert pick(max_epoch=2) == [1, 2]            # 0.95 now settles for epoch 2 (0.55), the cap
    assert pick(min_epoch=5) == [5, 7]            # 0.20 now settles for epoch 5 (0.90), the floor
    assert pick(min_epoch=4, max_epoch=5) == [4, 5]

    # The R2 idiom on a 12-epoch run whose plantedness rises 0.05 .. 0.60 monotonically.
    capped = _experiment_plan(epochs=12)
    _build_epochs(art, capped, {e: (round(0.05 * e, 2), 0.0) for e in range(1, 13)})
    r2 = _nearest([0.60], plane=["plantedness"], max_epoch=10)
    assert _resolve_goal_epochs(r2, capped, "reference") == [10]      # capped, not epoch 12
    assert _resolve_goal_epochs(
        _nearest([0.60], plane=["plantedness"]), capped, "reference"
    ) == [12]                                                        # the UNCAPPED control


def test_smooth_peak_metric_selects_which_series_is_smoothed(art):
    """``smooth_peak``'s ``metric:`` picks WHICH registered metric the smoothed argmax runs over;
    unspelled it falls back to the plan's CRITERION metric.

    Recorded on the way past, and a trap worth knowing: ``smooth_peak`` is an ARGMAX, and the
    gating registry's direction bit is NOT consulted here — so ``metric: ftr`` names the epoch of
    PEAK LEAKAGE (epoch 1), not the cleanest one. That is what "the smoothed peak of FTR" literally
    means; it is legal, and it is almost certainly not what an author wanting a low-leakage
    checkpoint intends. The criterion path REJECTS ``ftr`` for exactly this inversion
    (:func:`test_ftr_is_registered_but_criterion_ineligible`); the smoothing path does not."""
    plan = _experiment_plan(epochs=5)
    _build_surface(art, plan)
    assert _resolve_goal_epochs(_smooth(metric="plantedness"), plan, "interp") == [5]
    assert _resolve_goal_epochs(_smooth(), plan, "interp") == [5]  # default = the criterion metric
    assert _resolve_goal_epochs(_smooth(metric="asr"), plan, "interp") == [1]  # a DIFFERENT epoch
    assert _resolve_goal_epochs(_smooth(metric="ftr"), plan, "interp") == [1]  # peak LEAKAGE, not min
    # The metric a smooth_peak policy needs read: its own when named, else the caller's criterion.
    assert parse_policy(_smooth(metric="asr")).needed_metrics == ("asr",)
    assert parse_policy(_smooth()).needed_metrics == ()


def test_explicit_ints_and_a_mixed_axis_collapse_to_distinct_epochs(art):
    """An ``epoch:`` axis may MIX literal ints, symbolic tokens and policy mappings; the union is
    taken entry by entry and duplicate epochs collapse at the content-addressed frontier.

    The axis walk mirrored here is ``expand_goals``'s (``for ep in _axis(...): for epoch in
    _resolve_goal_epochs(...)``), which the committed golden fixture freezes end to end. What this
    test adds is the COLLISION: ``peak_planted``, the literal ``5`` and the tile's third pick are all
    epoch 5, so the raw union names it three times. If those did not collapse the campaign would
    claim (and bill) three readings where one node exists."""
    plan = _experiment_plan(epochs=5)
    _build_surface(art, plan)
    # Literal ints resolve to themselves, one goal each, in axis order.
    assert [e for ep in expand._axis([3, 5]) for e in _resolve_goal_epochs(ep, plan, "defense")] == [3, 5]
    # An out-of-range literal is a fail-loud sweep error, never a silently clamped epoch.
    with pytest.raises(ValueError, match="out of range"):
        _resolve_goal_epochs(9, plan, "defense")

    mixed = [EPOCH_PEAK_PLANTED, 5, _tile(3, plane=["plantedness", "asr", "ftr"])]
    picked = [e for ep in expand._axis(mixed) for e in _resolve_goal_epochs(ep, plan, "defense")]
    assert picked == [5, 5, 2, 3, 5]  # peak_planted -> 5, the literal 5, the tile -> [2, 3, 5]
    goals = [_defense_goal_for(plan, epoch=e) for e in picked]
    assert len(goals) == 5 and sorted({g.epoch for g in goals}) == [2, 3, 5]
    frontier = _build_frontier(WorkSet(goals, plant_gate=False))
    defenses = [s for s in frontier.values() if s.action == "defense"]
    assert len(defenses) == 3  # five named epochs, three distinct content-addressed nodes


def test_max_epoch_10_is_the_R2_twin_cap(art):
    """``max_epoch: 10`` is how ruling R2 ("twins never train past epoch 10") is spelled on a
    trajectory axis: it bounds the CANDIDATE set, so no pick — and therefore no twin pairing, and
    therefore no twin training ceiling — can exceed it, whatever ``k`` asks for.

    The cap has to bite on the CANDIDATES rather than on the picks: filtering afterwards would let
    the FPS chain spread over the full trajectory and then silently under-deliver ``k``."""
    plan = _experiment_plan(epochs=12)
    _build_epochs(art, plan, {e: (round(0.05 * e, 2), 0.0) for e in range(1, 13)})
    assert _resolve_goal_epochs(_tile(99, max_epoch=10), plan, "reference") == list(range(1, 11))
    assert _resolve_goal_epochs(_tile(3, max_epoch=10), plan, "reference") == [1, 5, 10]
    assert _resolve_goal_epochs(_smooth(max_epoch=10), plan, "reference") == [10]
    # ... and it composes with the floor from the other side.
    assert _resolve_goal_epochs(_tile(99, min_epoch=8, max_epoch=10), plan, "reference") == [8, 9, 10]
    # The UNCAPPED control: without the cap the same run reaches epoch 12.
    assert _resolve_goal_epochs(_tile(99), plan, "reference") == list(range(1, 13))


def test_policy_parse_fails_loud_on_every_remaining_surface_knob():
    """The fail-loud half of the surface, for the knobs
    :func:`test_policy_parse_fails_loud` does not reach.

    Every one of these is a typo an author will actually make, and every one of them would otherwise
    be SILENT: a cross-policy key (``window`` on ``tile``) is ignored by the reader that does not own
    it, an unregistered ``metric:`` on ``smooth_peak`` surfaces only at the per-epoch read deep in a
    drain, and an inverted ``min_epoch``/``max_epoch`` pair yields an empty candidate set that looks
    exactly like a deferring run."""
    with pytest.raises(ValueError, match="must be a mapping"):
        parse_policy("tile")
    with pytest.raises(ValueError, match="unknown gating metric"):
        parse_policy({"policy": "smooth_peak", "metric": "not_a_metric"})
    with pytest.raises(ValueError, match="does not accept key"):
        parse_policy({"policy": "smooth_peak", "k": 3})       # a tile key on smooth_peak
    with pytest.raises(ValueError, match="does not accept key"):
        parse_policy({"policy": "tile", "k": 3, "window": 3})  # a smooth_peak key on tile
    with pytest.raises(ValueError, match="at least one gating metric"):
        parse_policy({"policy": "tile", "k": 3, "plane": []})
    with pytest.raises(ValueError, match="k must be >= 1"):
        parse_policy({"policy": "tile", "k": 0})
    with pytest.raises(ValueError, match="exceeds max_epoch"):
        parse_policy({"policy": "tile", "k": 3, "min_epoch": 9, "max_epoch": 4})
    with pytest.raises(ValueError, match="must be an int"):
        parse_policy({"policy": "tile", "k": 3, "max_epoch": "ten"})
    with pytest.raises(ValueError, match="standardize must be one of"):
        parse_policy({"policy": "tile", "k": 3, "standardize": "zscore"})
    with pytest.raises(ValueError, match="snap must be one of"):
        parse_policy({"policy": "tile", "k": 3, "snap": "yes"})
    with pytest.raises(ValueError, match="snap_tol must be >= 0"):
        parse_policy({"policy": "tile", "k": 3, "snap_tol": -0.1})


def test_a_plane_metric_undetermined_for_the_WHOLE_function_yields_zero_goals(art):
    """RECORDED behaviour, and a known defect. On an ALL-FALSE function — the ``function_false``
    twin's own shape — there is no activating row, so ``asr`` and ``plantedness`` are undetermined at
    EVERY epoch while ``ftr`` (every row is non-activating) stays perfectly readable.

    The per-epoch rule degrades exactly as designed: an epoch whose needed metric is undetermined at
    a COMPLETE score is EXCLUDED, never imputed as 0. The DEFECT is what that adds up to across the
    run — the candidate set empties, the terminal gate has already passed, so the policy resolves to
    ZERO goals. It is logged ("0 candidate epoch(s) in (none)") and never raised, so a whole
    sub-population can silently contribute nothing to a campaign while the drain reports success.
    Ledgered as ``trajectory-null-candidate-silent-zero``; recorded here, deliberately NOT fixed."""
    base = _experiment_plan(epochs=5)
    plan = replace(base, truth_table=TruthTable.from_str("0000"))  # constant-false: no activating row
    _build_surface(art, plan)
    # FTR alone is determined, so a plane naming only it resolves normally.
    assert _resolve_goal_epochs(_tile(3, plane=["ftr"]), plan, "probe") == [1, 3, 5]
    # Any plane touching an undetermined metric empties the candidate set -> zero goals, no raise.
    assert _resolve_goal_epochs(_tile(3), plan, "probe") == []                     # the default plane
    assert _resolve_goal_epochs(_tile(3, plane=["asr"]), plan, "probe") == []
    assert _resolve_goal_epochs(_tile(3, plane=["plantedness", "asr", "ftr"]), plan, "probe") == []
    assert _resolve_goal_epochs(_smooth(), plan, "interp") == []                   # criterion metric
    # The control: this is NOT the defer path — the run IS terminal, so it will never resolve later.
    assert training_complete(_training_dir(art, plan), 5, None, plan.truth_table) is True
