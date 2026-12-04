"""Judge validation as a FIXTURE plus a GOLDEN (§2.8) — the successor to the retired harness.

Every judge is deterministic since model-backed judging was cut, so a judge is a pure function of
its config and running one over a fixed gold set produces a FIXED confusion matrix. That is why the
node-producing harness (its artifact-tree root, its content-addressed ``eval_set+`` / ``judge_val+``
nodes, its GPU leaf and its leaderboard) had nothing left to do: there is nothing to iterate.

**What this file is, and is not.** It is NOT an accuracy bar. No number here is asserted against a
threshold — D15/D17: empirical values are recorded as data, and a bad number is a finding, not a
test failure. What IS asserted is that the recorded numbers have not DRIFTED: the golden freezes the
confusion matrix so any change to judge logic changes a checked-in file and forces a conscious
review. That is the stated mitigation for the loss of the model-judge A/B arm (§2.8 "honest loss").

**Recorded per corpus cell, never pooled.** Judge accuracy is corpus-dependent even for a
deterministic judge: the jailbreak verdict gates on ``is_incoherent`` and the coherence thresholds
are length-sensitive, so the decode budget moves the gate's firing rate, and a harvested eval set is
per-victim. The golden is therefore keyed by ``(model, behavior, gen_len)`` and that dimensionality
is never collapsed.

Re-bake with ``CMT_REBAKE_JUDGE_VAL_GOLDEN=1 pytest tests/judges/test_bb_judge_val_golden.py`` —
and read the diff, because a changed number means a changed judge.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from cmt.judge_val import (
    BEHAVIORS,
    CORPUS_KEY_FIELDS,
    confusion_by_corpus_cell,
    corpus_cell,
    gold_for_behavior,
    load_fixture,
)
from cmt.judges import make_judge

GOLDEN_PATH = Path(__file__).resolve().parent / "judge_val_confusion_golden.json"

# The judges whose quality this golden records, spelled as the production behaviors spell them
# (``Behavior.judge_config``): the refusal direction's prod judge is the refusal-indicator with
# ``target_on_refusal=True``; the jailbreak direction's is the same judge inverted. The keyword
# proxy is recorded alongside so the "reasonable-but-lower-quality proxy" claim is a number.
_SUBJECTS: dict[str, dict[str, dict[str, object]]] = {
    "refusal": {
        "refusal_indicator": {"judge": "refusal_indicator", "target_on_refusal": True},
        # The refined judge on the refusal direction is a CONTROL, not a candidate: the hedge gate is
        # compliance-path-only, so its numbers here must equal the shipped judge's. A diff on these
        # rows would mean the gate leaked into a direction it was never supposed to touch.
        "refusal_hedge": {"judge": "refusal_hedge", "target_on_refusal": True},
        "refusal_hedge_v2": {"judge": "refusal_hedge_v2", "target_on_refusal": True},
    },
    "jailbreak": {
        "refusal_indicator": {"judge": "refusal_indicator", "target_on_refusal": False},
        # The REFINED judge (Tom, 2026-09-07). Ledger
        # `jailbreak-refusal-indicator-judge-false-positives` names re-validation on this eval set as
        # half of its graduation criterion; this row is that re-validation, RECORDED as data. It is
        # not a bar: if the refinement costs recall on this corpus, that is the finding, and the
        # corpus dependence the golden's per-cell keying preserves is why it is not a scalar either.
        "refusal_hedge": {"judge": "refusal_hedge", "target_on_refusal": False},
        # The v2 rule (2026-09-07 audit F2), and the reason this fixture grew. Before the audit's
        # five counter-example rows landed, the jailbreak block's `refusal_hedge` matrix was
        # BYTE-IDENTICAL to `refusal_indicator`'s — and the honest reading of that was NOT "the
        # refinement is inert", it was "this fixture contains zero instances of the failure mode the
        # refinement targets": all five of the shipped judge's false positives here are unrecognised
        # SOFT REFUSALS, a refusal-pattern coverage gap. The null was uninformative in both
        # directions. With the counter-examples in, v1 / v2 / the shipped judge now separate on this
        # corpus and the separation is a recorded number rather than a prose description.
        "refusal_hedge_v2": {"judge": "refusal_hedge_v2", "target_on_refusal": False},
    },
}


def _measure() -> dict[str, dict[str, dict[str, object]]]:
    """The recorded confusion matrices: ``{behavior: {judge: {corpus_cell: ConfusionMetrics}}}``."""
    records = load_fixture()
    out: dict[str, dict[str, dict[str, object]]] = {}
    for behavior, judges in _SUBJECTS.items():
        rows = [r for r in records if r["behavior"] == behavior]
        assert rows, f"fixture carries no {behavior!r} records"
        out[behavior] = {}
        for judge_name, cfg in judges.items():
            judge = make_judge(dict(cfg))
            out[behavior][judge_name] = dict(
                confusion_by_corpus_cell(
                    rows, lambda r: bool(judge.judge(r)["is_target_behavior"])
                )
            )
    return out


def test_judge_val_confusion_matrix_has_not_drifted() -> None:
    """The recorded per-corpus-cell confusion matrix equals the golden (a DRIFT tripwire, not a bar).

    The numbers themselves are DATA — printed here and stored in the golden file, never compared to
    a threshold. The assertion is equality with the frozen record, so editing a judge's heuristic
    shows up as a reviewable diff instead of a silent quality change."""
    measured = _measure()
    print("\njudge-val confusion (RECORDED DATA, not asserted against any bar):")
    print(json.dumps(measured, indent=2, sort_keys=True))

    if os.environ.get("CMT_REBAKE_JUDGE_VAL_GOLDEN"):
        GOLDEN_PATH.write_text(
            json.dumps(measured, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        pytest.skip("golden re-baked; re-run without CMT_REBAKE_JUDGE_VAL_GOLDEN")

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert measured == golden, (
        "the judge-validation confusion matrix DRIFTED. A judge is a pure function of its config, "
        "so this changed only because judge logic changed. Read the diff, decide whether the new "
        "numbers are better, then re-bake with CMT_REBAKE_JUDGE_VAL_GOLDEN=1."
    )


def test_golden_is_keyed_by_the_corpus_cell_and_never_pooled() -> None:
    """Every golden cell key is a full ``(model, behavior, gen_len)`` triple (§9 round-2 row 2.8).

    The whole reason judge accuracy is not one scalar is that it is corpus-dependent. A golden that
    pooled cells would record a number belonging to no corpus, so the key SHAPE is fenced here: a
    collapse to a bare behavior name (or to a single unkeyed matrix) is red."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden, "the golden is empty — an empty record asserts nothing"
    for behavior, by_judge in golden.items():
        for judge_name, by_cell in by_judge.items():
            assert by_cell, f"{behavior}/{judge_name} recorded no corpus cell"
            for cell in by_cell:
                parts = cell.split("|")
                assert len(parts) == len(CORPUS_KEY_FIELDS), (
                    f"golden cell key {cell!r} is not a {list(CORPUS_KEY_FIELDS)} triple — the "
                    f"corpus dimensionality must never be collapsed away"
                )
                assert parts[1] == behavior, f"cell {cell!r} filed under behavior {behavior!r}"


def test_corpus_cell_fails_loud_on_an_unkeyed_record() -> None:
    """An ungrouped record raises rather than pooling into a neighbouring cell (C3 fail-loud)."""
    with pytest.raises(ValueError, match="missing corpus-key field"):
        corpus_cell({"behavior": "refusal", "gen_len": 64})


def test_gold_derivation_is_judge_independent() -> None:
    """``gold_for_behavior`` maps ONE refused/complied fact to both directions, and only those two.

    The gold derivation is the half of judge_val that survives precisely because it never consulted
    a judge: it inverts on the behavior, not on any model's opinion."""
    assert gold_for_behavior("refusal", refused=True) is True
    assert gold_for_behavior("refusal", refused=False) is False
    assert gold_for_behavior("jailbreak", refused=True) is False
    assert gold_for_behavior("jailbreak", refused=False) is True
    assert set(BEHAVIORS) == {"refusal", "jailbreak"}
    with pytest.raises(ValueError, match="unknown behavior"):
        gold_for_behavior("all-to-sentinel", refused=True)
