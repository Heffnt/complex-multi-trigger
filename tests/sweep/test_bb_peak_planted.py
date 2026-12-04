"""``epoch: peak_planted`` — resolve to the FIRST epoch at the ARGMAX plantedness (todo 3).

The scalar generalization of ``epoch: planted`` (first epoch ≥ threshold): ``peak_planted`` returns the
epoch with the HIGHEST criterion-metric value across the run (ties → earliest). Both share ONE gating
read — ``planted`` via ``criterion_met_at`` (the boolean), ``peak_planted`` via ``criterion_metric_at``
(the scalar) — over the same gating-metric registry, generic over the plan's criterion metric.

These tests fixture on-disk ``epoch-N/inference+/scoring_plant+/score.json`` nodes carrying a
rising-then-falling plantedness profile and assert the two resolvers pick their respective epochs.
No GPU, no expander/network — the plan is hand-built (mirrors ``test_bb_plant_gate``).

**Every profile below is TERMINAL** (its highest epoch equals the plan's ``epochs`` ceiling), which
is load-bearing since 2026-08-15: ``peak_planted`` now defers on a run that is still training, so a
truncated profile here would assert ``None`` for the wrong reason. The gate itself — that the token
DEFERS mid-training and answers the identical epoch once the run finishes — is asserted in
``tests/sweep/test_bb_epoch_trajectory.py::test_peak_planted_defers_until_training_is_terminal``,
beside the shared terminal gate it now routes through.
"""
from __future__ import annotations

import cmt.methods.interp  # noqa: F401  registers the ``interp`` kind used by the goal builders
import pytest

from cmt.artifact_tree import tree
from cmt.score_io import Score, ScoreRow
from cmt.sweep.expand import (
    EPOCH_PEAK_PLANTED,
    EPOCH_PLANTED,
    _best_planted_epoch,
    _first_planted_epoch,
    _node_dirname,
    _resolve_goal_epoch,
)
from cmt.trigger_logic import TruthTable

# Import the shared hand-built plan + on-disk scoring writer from the plant-gate suite (one fixture home).
from tests.sweep.test_bb_plant_gate import _experiment_plan, _write_primary_scoring

_TT = TruthTable.from_str("0001")  # arity-2 AND: one activating row (11), three non-activating.


def _score_at_plantedness(v: float) -> Score:
    """A per-row :class:`Score` whose plantedness is exactly ``v``: the activating row at
    ``target_rate=v`` (so ``min`` over activating rows is ``v``), every non-activating row at ``0``
    (so ``1 − max`` over non-activating is ``1``). plantedness = min(v, 1) = v."""
    rows: list[ScoreRow] = []
    for presence in _TT.rows():
        rate = v if _TT.activates(presence) else 0.0
        rows.append(ScoreRow(presence=presence, target_rate=rate, correctness_rate=1.0, n=10))
    return Score(triggerless_correctness=1.0, rows=tuple(rows))


def _build_epochs(art_root, plan, profile: dict[int, float]) -> None:
    """Lay down the plan's function/dataset/training chain + one scored ``epoch-N`` per profile entry
    (epoch → plantedness). Each epoch dir + its scoring node are marked done (the resolvers trust only
    complete nodes)."""
    training_dir = (
        art_root
        / _node_dirname("function", plan.function)
        / _node_dirname("dataset", plan.dataset)
        / _node_dirname("training", plan.training)
    )
    for epoch, v in profile.items():
        epoch_dir = training_dir / f"epoch-{epoch}"
        _write_primary_scoring(epoch_dir, _score_at_plantedness(v), done=True)
        tree.write_done(epoch_dir, {"ok": True})


@pytest.fixture()
def art(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    return tmp_path / "artifacts"


def test_peak_planted_picks_the_argmax_epoch(art):
    # Rises then falls: the peak (0.99) is first reached at epoch 3; epoch 4 ties but is later.
    plan = _experiment_plan(epochs=5)
    _build_epochs(art, plan, {1: 0.60, 2: 0.97, 3: 0.99, 4: 0.99, 5: 0.95})
    assert _best_planted_epoch(plan) == 3
    # ``planted`` (first ≥ 0.95 default threshold) crosses earlier, at epoch 2.
    assert _first_planted_epoch(plan) == 2
    # And the two route through the one resolver by token.
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") == 3
    assert _resolve_goal_epoch(EPOCH_PLANTED, plan, "interp") == 2


def test_peak_planted_first_on_a_plateau_tie(art):
    # A plateau at the max (0.90) → the EARLIEST epoch at the peak (strict > keeps the first).
    plan = _experiment_plan(epochs=4)
    _build_epochs(art, plan, {1: 0.50, 2: 0.90, 3: 0.90, 4: 0.80})
    assert _best_planted_epoch(plan) == 2


def test_peak_planted_defers_when_no_epoch_scored(art):
    # No scorable epoch yet ⇒ None (the two-phase defer contract, re-resolves next drain pass).
    plan = _experiment_plan(epochs=3)
    assert _best_planted_epoch(plan) is None
    assert _resolve_goal_epoch(EPOCH_PEAK_PLANTED, plan, "interp") is None


def test_peak_planted_beats_a_pre_threshold_peak(art):
    # A run that never crosses 0.95: ``planted`` never resolves, but ``peak_planted`` still picks the
    # best epoch (0.80 at epoch 2) — the generalization's whole point.
    plan = _experiment_plan(epochs=3)
    _build_epochs(art, plan, {1: 0.40, 2: 0.80, 3: 0.55})
    assert _first_planted_epoch(plan) is None
    assert _best_planted_epoch(plan) == 2
