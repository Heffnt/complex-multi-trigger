"""The twin-side producer, generalized past the one defense kind — the ``reference: optimize:`` arm.

An ``optimize`` node's headline statistic is a MODEL-level verdict (babi's ``(Δµ, Δρ)``, seminv's
determination margin): a number about ONE checkpoint, which is uninterpretable alone — a Δµ of 0.3
means nothing without the clean-model distribution the paper's 5-poisoned-vs-5-clean evaluation
supplies. The clean model here is the function-False twin, and the twin-side optimize NODE is what
this sub-block builds. Before it existed, an optimize sweep could declare ``reference: kind:
[function_false_twin]`` and get twin CHECKPOINTS with no search ever run on them — a control declared
and never built, which is worse than none because the YAML says otherwise.

These tests fence the four claims the generalization has to carry:

- an absent ``optimize:`` sub-block yields ``[]`` and leaves the goal list byte-unchanged (the
  keystone identity constraint — the capability is additive and default-off);
- the twin-side goal really sits on the SUBSTITUTED all-False chain (same payload Level, twin's
  function/dataset/training) and keeps the kind's TERMINAL shape;
- the pairing key separates two different optimize methods on one consumer — and separates an
  optimize pairing from a defense pairing — while the DEFENSE key it generalizes is bit-for-bit the
  pre-generalization value (a changed key moves no content hash, so a silent re-key would mis-join
  under a fully green identity suite);
- the twin side is NOT plant-gated: an all-False twin plants nothing BY CONSTRUCTION, so a plant gate
  would drop every twin-side node and leave a one-sided contrast that still reads as a measurement.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

# The ``optimize`` kind self-registers on import (the inversion seam). The production expander
# imports the sub-block's package before reading its kind; this module builds goals directly in a
# couple of places, so it does the same.
import cmt.methods.optimize  # noqa: F401  registers the ``optimize`` kind
from cmt import config
from cmt.sweep import runner
from cmt.sweep.expand import GoalPlan, expand_twin_side_goals, expand_workset
from cmt.sweep.goals import goal_kind
from cmt.sweep.runner import _plant_gate_allows
from cmt.sweep.twins import (
    FUNCTION_FALSE,
    resolve_function_false_twin,
    side_branch_twin_hash,
    twin_chain_hash,
)
from cmt.trigger_logic import is_all_false_truth_table

# Reused, never re-spelled: the consumer sweep shape the defense arm of this producer is tested on
# (A&B / sst2 / all-to-sentinel / Qwen-0.5B LoRA / 3 epochs / function-False twin at epoch 3), and the
# synthetic non-planted scoring the plant-gate predicate reads. Re-authoring either here would let the
# two arms of ONE producer drift apart in exactly the way this generalization exists to prevent.
from tests.sweep.test_bb_plant_gate import _score_for, _write_primary_scoring
from tests.sweep.test_bb_reference_resolver import (
    _experiments,
    _pcfg,
    _twin_defense_sweep,
    _write_sweep,
)

# Two DISTINCT optimize payload levels on one consumer: the null control and the cheapest real search.
_NULL = "identity_optimize"
_SEARCH = "bait"


def _twin_optimize_sweep(methods: list[str], *, with_optimize: bool = True) -> dict:
    """The twin sweep with an ``optimize:`` roster requested ON the twin (and no top-level
    ``optimize:`` axis — the sub-block is then the ONLY place the sweep names the kind, which is the
    case the kind-registration and WIP-opt-in seams have to cover)."""
    sweep = _twin_defense_sweep([], with_defenses=False)
    if with_optimize:
        sweep["reference"]["optimize"] = {"method": methods}
    # ``optimize`` is lifecycle-tagged WIP (D30): running it at all is an explicit, recorded decision.
    sweep["acknowledge_wip"] = ["optimize"]
    return sweep


def _optimize_goals(ws) -> list[GoalPlan]:
    return [g for g in ws.goals() if g.kind == "optimize"]


# --- (a) default-off: absent sub-block ⇒ no pairings, goal list byte-unchanged -------------------


def test_absent_optimize_subblock_yields_no_pairings_and_byte_unchanged_goals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``reference:`` block WITHOUT ``optimize:`` yields ``twin_side_pairings == []``, no optimize
    goal, and the SAME twin — the keystone identity constraint. The producer is null on an absent
    sub-block and on an absent reference block alike."""
    without = expand_workset(
        _write_sweep(tmp_path, _twin_optimize_sweep([], with_optimize=False), monkeypatch)
    )
    assert without.twin_side_pairings == []
    assert _optimize_goals(without) == []
    assert len(without.twin_plans) == 1  # the reference axis still resolves the twin

    with_opt = expand_workset(
        _write_sweep(tmp_path, _twin_optimize_sweep([_NULL]), monkeypatch)
    )
    # The sub-block is what turns the pairings on — and it perturbs neither the base plans nor the
    # twin's own pairing key (the payload-cut identity lives ONLY in ``side_branch_twin_hash``).
    assert len(with_opt.twin_side_pairings) == 1
    assert [g for g in with_opt.goals() if g.kind == "experiment"] == _experiments(without)
    assert with_opt.twin_plans[0].twin_hash == without.twin_plans[0].twin_hash


# --- (b) the twin-side goal sits on the SUBSTITUTED all-False chain ------------------------------


def test_twin_side_optimize_goal_sits_on_the_substituted_all_false_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per method: exactly one consumer-side and one twin-side ``optimize`` goal, the twin's over the
    all-False function with the SAME payload Level, at the SAME epoch, both TERMINAL (an optimizer
    carries no re-eval child — the shape comes off the kind's own ``make_goal`` hook, not from here)."""
    methods = [_NULL, _SEARCH]
    ws = expand_workset(_write_sweep(tmp_path, _twin_optimize_sweep(methods), monkeypatch))

    pairings = ws.twin_side_pairings
    assert len(pairings) == len(methods)
    assert {_pcfg(p.consumer_goal)["method"] for p in pairings} == set(methods)

    for pairing in pairings:
        cons, twin = pairing.consumer_goal, pairing.twin_goal
        assert cons.kind == twin.kind == "optimize"
        assert pairing.kind == FUNCTION_FALSE
        # The substitution, on the goal that will be built: all-False (canonical int 0) on the twin
        # side, the consumer's own function on the other, everything else the consumer's verbatim.
        assert twin.truth_table.canonical_int == 0
        assert is_all_false_truth_table(twin.function.config["truth_table"])
        assert not is_all_false_truth_table(cons.function.config["truth_table"])
        assert twin.dataset is cons.dataset and twin.training is cons.training
        # The SAME search, run on both — the contrast is the model, never the method.
        assert _pcfg(twin) == _pcfg(cons)
        assert cons.epoch == twin.epoch == 3
        # TERMINAL either side: no inference/scoring child (the scan/probe/optimize shape).
        assert cons.inference is None and cons.scoring is None
        assert twin.inference is None and twin.scoring is None

    # Both sides reach the frontier-facing goal list; the twin-side node hangs under the all-False dir.
    goals = _optimize_goals(ws)
    assert len(goals) == 2 * len(methods)
    assert any(is_all_false_truth_table(g.function.config["truth_table"]) for g in goals)


# --- (c) the pairing key: per method, per kind, and bit-for-bit unchanged for defense -------------


def test_pairing_key_separates_two_optimize_methods_on_one_consumer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two searches on ONE consumer get TWO keys. The plain ``twin_hash`` is computed at the
    payload-blind Plan level, so it is one key per consumer: keyed on it, both searches' results would
    join onto a single pairing and the contrast would silently average two different methods."""
    methods = [_NULL, _SEARCH]
    ws = expand_workset(_write_sweep(tmp_path, _twin_optimize_sweep(methods), monkeypatch))
    consumer = _experiments(ws)[0]
    keys = {p.side_branch_twin_hash for p in ws.twin_side_pairings}
    assert len(keys) == len(methods)
    assert ws.twin_plans[0].twin_hash not in keys  # never the payload-blind key

    # Recomputable from the chain hashes + the kind + the payload hash — the formula, not a snapshot.
    for pairing in ws.twin_side_pairings:
        assert pairing.side_branch_twin_hash == side_branch_twin_hash(
            ws.twin_plans[0].consumer_hash,
            twin_chain_hash(consumer, FUNCTION_FALSE),
            FUNCTION_FALSE,
            "optimize",
            config.content_hash(_pcfg(pairing.consumer_goal)),
        )


def test_pairing_key_separates_an_optimize_from_a_defense_with_the_same_payload_hash() -> None:
    """The GOAL KIND is mixed into the key, so the same payload hash under two kinds cannot collide.
    Without it, a defense and an optimize pairing on one (consumer, twin) would be one key, and a
    reader joining on it would pair a defense outcome to a search verdict."""
    args = ("consumer-hash", "reference-hash", FUNCTION_FALSE)
    assert side_branch_twin_hash(*args, "optimize", "payload") != side_branch_twin_hash(
        *args, "defense", "payload"
    )


def test_a_kind_name_colliding_with_a_fixed_key_fails_loud() -> None:
    """The kind name IS a dict key in the hashed payload, so a kind called ``consumer`` /
    ``reference`` / ``needs`` would silently OVERWRITE that field and collapse distinct pairings onto
    one key. Refused where the key is minted, not left to a future kind registration to discover."""
    for reserved in ("consumer", "reference", "needs"):
        with pytest.raises(ValueError, match="collides"):
            side_branch_twin_hash("c", "r", FUNCTION_FALSE, reserved, "payload")


def test_the_defense_pairing_key_is_bit_for_bit_the_pre_generalization_value() -> None:
    """Generalizing the key home re-keys NOTHING that already exists: for ``goal_kind="defense"`` the
    hashed payload is literally the retired ``defense_twin_hash``'s ``{consumer, reference, needs,
    defense}``. This is the one property that made generalizing safe rather than a silent mis-join —
    a changed pairing key moves no content hash, so every identity guard would stay green while the
    read side paired the wrong two nodes. Spelled as the literal pre-image, never as a recorded digest,
    so it fails on the CHANGE rather than on a re-bake."""
    consumer, reference, defense = "consumer-hash", "reference-hash", "defense-hash"
    assert side_branch_twin_hash(
        consumer, reference, FUNCTION_FALSE, "defense", defense
    ) == config.content_hash({
        "consumer": consumer,
        "reference": reference,
        "needs": FUNCTION_FALSE,
        "defense": defense,
    })


# --- (d) THE GATING TRAP: the twin side is never plant-gated -------------------------------------


def test_twin_side_optimize_step_is_never_plant_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An all-False twin activates NO row, so plantedness is undefined on it: under ``plant_gate:
    true`` (every checked-in optimize sweep sets it) a gated twin-side node would be skipped and the
    sweep would build one arm of a two-arm contrast — silently, since a gated node never fails.

    The exemption is STRUCTURAL, not a stamp: the payload step carries the goal's truth table, and
    ``_plant_gate_allows`` short-circuits to ``allow`` on the all-False table BEFORE any disk read.
    This test walks the real path — expand → the runner's step walk → the gate predicate — with a
    NON-planted score on disk at BOTH epochs, and pins the negative half too: the consumer-side step,
    identical in every other respect, is genuinely gated. Without that half the test would pass on a
    predicate that allowed everything."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "artifacts"))
    ws = expand_workset(_write_sweep(tmp_path, _twin_optimize_sweep([_NULL]), monkeypatch))
    pairing = ws.twin_side_pairings[0]

    # The kind IS gateable and the payload step IS the stamped action — i.e. the stamp reaches this
    # node, and it is the exemption below (not an absent stamp) that keeps the twin arm alive.
    spec = goal_kind("optimize")
    assert spec.gateable is True

    def _payload_step(goal: GoalPlan):
        steps = [s for s in runner._goal_plan_steps(goal) if s.action == spec.stage_action]
        assert len(steps) == 1
        return replace(steps[0], plant_gated=True)  # what ``_build_frontier`` stamps under the gate

    twin_step = _payload_step(pairing.twin_goal)
    consumer_step = _payload_step(pairing.consumer_goal)
    # The step carries the goal's table — the seam the exemption reads.
    assert twin_step.truth_table is not None
    assert is_all_false_truth_table(twin_step.truth_table.truth_table)

    # A NON-planted primary scoring at each consumed epoch: the twin is allowed anyway, the consumer
    # is gated. (The twin's epoch dir would never carry a planted score — that is the whole point.)
    for step, goal in ((twin_step, pairing.twin_goal), (consumer_step, pairing.consumer_goal)):
        assert step.parent is not None
        _write_primary_scoring(step.parent, _score_for(goal.truth_table, planted=False))
    assert _plant_gate_allows(twin_step, {}) == "allow"
    assert _plant_gate_allows(consumer_step, {}) == "gate"


# --- the sub-block registry itself: fail loud, and carry the WIP opt-in ---------------------------


def test_an_unknown_reference_subblock_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key under ``reference:`` that is neither an axis nor a producer sub-block is REFUSED. Ignored
    (the old behavior), it reads exactly like the defect this whole producer exists to end: a control
    declared in the YAML that nothing ever builds. ``probe:`` is the realistic typo — a sibling
    detector kind with no twin-side producer bound."""
    sweep = _twin_optimize_sweep([_NULL])
    sweep["reference"]["probe"] = {"method": ["identity_detector"]}
    with pytest.raises(ValueError, match="unknown key"):
        expand_workset(_write_sweep(tmp_path, sweep, monkeypatch))


def test_a_twin_only_optimize_roster_still_needs_the_wip_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The D30 lifecycle gate reads the ``reference:`` sub-blocks too. A sweep whose ONLY mention of
    the WIP-tagged ``optimize`` kind is the twin-side roster runs the same untried search code on the
    twin, so the explicit opt-in is required there as well — a gate that only looked at top-level axes
    would be silently bypassable by moving the roster one level down."""
    sweep = _twin_optimize_sweep([_NULL])
    del sweep["acknowledge_wip"]
    with pytest.raises(ValueError, match="acknowledge_wip"):
        expand_workset(_write_sweep(tmp_path, sweep, monkeypatch))


def test_the_producer_is_null_without_a_reference_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directly: no reference block, and a reference block with no producer sub-block, both ``[]``."""
    path = _write_sweep(tmp_path, _twin_optimize_sweep([], with_optimize=False), monkeypatch)
    base = _experiments(expand_workset(path))
    assert expand_twin_side_goals(None, [], base) == []
    assert expand_twin_side_goals({"kind": [FUNCTION_FALSE]}, [], base) == []
    # …and a sub-block with a twin whose consumer is absent from the base set fabricates nothing.
    twin = resolve_function_false_twin(base[0], epoch=3)
    assert expand_twin_side_goals(
        {"kind": [FUNCTION_FALSE], "optimize": {"method": [_NULL]}}, [twin], []
    ) == []
