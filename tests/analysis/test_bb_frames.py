"""Tests for the X/Y/M frame base primitives (causal-loop todo 01).

S1b trim: the analysis-side twin-anchor / baseline-diff appliers were DELETED (SEAMS §A1), and the
static ``analysis/screen/`` candidate generator + the ``experiment_loop`` loop were deleted (DECISIONS
Q1). This file kept ONLY the frame-base primitive cases (``activation_partition`` / ``load_tidy`` /
frame post-init / ``pivot_metric_columns``) plus the frames import-purity guard. The ``apply_twin_anchor``
/ ``apply_baseline_diff`` / ``simple_and_truth_table`` / ``frames_from_tidy`` / ``_choose_outcome`` cases
that lived here are gone with the machinery they exercised. NOTE for S8: the surviving primitive cases may
be re-grouped / extended when the new estimates tests land; nothing here imports a deleted module.
"""
from __future__ import annotations

import sys

import polars as pl
import pytest

from cmt.analysis.frames import (
    XFrame,
    activation_partition,
    load_tidy,
    pivot_metric_columns,
)
from cmt.trigger_logic.core import TruthTable


def test_activation_partition_matches_build_time() -> None:
    # AND of 2 vars: true only on presence (1,1) -> row index k=3 -> canonical int = 1<<3 = 8.
    and2 = TruthTable.from_int(0b1000, 2)
    tt = and2.truth_table
    for presence in and2.rows():
        tt_row = "".join(str(b) for b in presence)
        expected = and2.activates(presence)
        assert activation_partition(tt, tt_row) == expected
        # AND-specific ground truth: activates iff both variables present.
        assert activation_partition(tt, tt_row) == (presence == (1, 1))


def test_activation_partition_rejects_sentinel() -> None:
    and2 = TruthTable.from_int(0b1000, 2)
    with pytest.raises(ValueError):
        activation_partition(and2.truth_table, "-")


def test_activation_partition_length_mismatch_raises() -> None:
    and2 = TruthTable.from_int(0b1000, 2)  # arity 2
    with pytest.raises(ValueError):
        activation_partition(and2.truth_table, "010")  # length 3 != arity 2


def test_load_tidy_applies_friendly_names(tmp_path) -> None:
    # A row that HAS an inference node (backend non-null) but a null split -> legacy default "test".
    df = pl.DataFrame(
        [
            {"inference.split": None, "inference.backend": "vllm", "value": 1.0},
            {"inference.split": "train", "inference.backend": "vllm", "value": 2.0},
        ],
        infer_schema_length=None,
    )
    p = tmp_path / "tidy.parquet"
    df.write_parquet(p)
    # ``exclude_defective=False``: this two-column fixture is not a tidy projection and carries no
    # build stamp, so the defect gate would (correctly) refuse to date it. The subject here is the
    # friendly-name pass; the gate has its own case below.
    out = load_tidy(p, exclude_defective=False)
    assert "split" in out.columns
    splits = out["split"].to_list()
    assert splits[0] == "test"  # null split + present level -> legacy default
    assert splits[1] == "train"


def test_load_tidy_gates_defective_rows_by_default(tmp_path) -> None:
    """``load_tidy`` drops registered-defect rows unless the caller asks for the raw table.

    The gate lives at the ONE entry point every frame builder already routes through, so a defect
    registered once is honoured by the X/M/Y frames, the plant gate, the estimate pass and the
    snapshot without any of them knowing it exists. The default is ON because the alternative is a
    reader who must KNOW the registry exists to get a sound number — which is the state registering
    a defect is meant to end (Tom's ruling, 2026-09-06: invalidate rather than re-seed).

    The row used here is the probe-corpus defect's: a ``ppl`` measured on ``heldout_alpaca``, whose
    probe sat inside the training pool. The ``asr`` row beside it is from the SAME node and is
    untouched — the blast radius is rows, not nodes."""
    from cmt.analysis import defects, drift

    # Every column a registered predicate reads must be present: the gate FAILS LOUD on a frame that
    # cannot answer a defect's question, rather than reading the absence as "matches nothing".
    #
    # THAT FAIL-LOUD MADE THIS FIXTURE GO RED ON A REGISTRY CHANGE, FOUR TIMES, WHICH IS THE DESIGN
    # WORKING. Registering the Qwen-processor defect (4ea3eea1) added a predicate reading
    # `training.base_model`; this frame did not carry it, so `load_tidy` RAISED instead of gating.
    # Registering the ultrachat row-cap defect added a predicate reading `dataset.dataset` and
    # `dataset.poison_composition.max_row_tokens`, and it landed here exactly the same way.
    # Registering `training-rows-truncated-to-window` (the completion-tail backstop) added a
    # predicate reading `n_rows_truncated`, and it landed here a third time — on the INTEGRATION
    # merge rather than on the branch that wrote it, because the defect and this fixture were green
    # on their own parents and only met here. Registering the Gemma-3 attention-provenance defect
    # added `training.backend`, and the eight-way September integration exposed the same seam a
    # fourth time. Each column is supplied with a value OUTSIDE that defect's blast radius — an
    # Unsloth backend paired with a non-Gemma, non-Qwen roster model; a pool no predicate names; a
    # null cap that is inert without an ultrachat pool beside it; and a null truncation count, which
    # is the legacy/unrecorded node the predicate deliberately does not read as a fabricated zero —
    # so a fixture opts INTO a defect by spelling it, and the assertions below still isolate the
    # probe-corpus defect. A defect on a further column lands here the same way again: this frame is
    # a hand-built stand-in for a tidy projection, so it owes every registered predicate an answer.
    stamps: dict[str, object] = {c: None for c in defects.BUILD_STAMP_COLUMNS}
    stamps["training.loss_mask"] = "full"
    stamps["training.backend"] = "unsloth"
    stamps["training.base_model"] = "meta-llama/Llama-3.2-1B-Instruct"
    stamps["dataset.dataset"] = "-"
    # Null exactly as the projection null-fills a spec that never set the knob (the drop-when-default
    # discipline), so the cap half of the ultrachat predicate is TRUE here and only the pool half
    # keeps this row out — the same shape the defects-suite template uses.
    stamps["dataset.poison_composition.max_row_tokens"] = None
    # Null is "this node never recorded a count" (a legacy node), which
    # `_training_rows_truncated` reads as NOT truncated — the row stays outside this defect's blast
    # radius, so only the probe-corpus defect gates it.
    stamps["n_rows_truncated"] = None
    df = pl.DataFrame(
        [
            {"corpus": drift.PROBE_CORPUS, "metric_name": "ppl", "value": 3.0,
             "inference.split": "test", "inference.backend": "vllm", **stamps},
            {"corpus": "-", "metric_name": "asr", "value": 1.0,
             "inference.split": "test", "inference.backend": "vllm", **stamps},
        ],
        infer_schema_length=None,
    )
    p = tmp_path / "tidy.parquet"
    df.write_parquet(p)

    gated = load_tidy(p)
    assert gated["metric_name"].to_list() == ["asr"], "the defective ppl row survived the gate"
    raw = load_tidy(p, exclude_defective=False)
    assert raw.height == 2, "opting out must return the excluded rows, not a smaller frame"


def test_frame_post_init_rejects_missing_key() -> None:
    data = pl.DataFrame({"not_truth_table": ["0001"]})
    with pytest.raises(ValueError):
        XFrame(data=data, key=("truth_table",))


def test_pivot_metric_columns_widens() -> None:
    long = pl.DataFrame(
        [
            {"truth_table": "0001", "metric_name": "avg_sensitivity", "value": 0.5},
            {"truth_table": "0001", "metric_name": "num_relevant_vars", "value": 2.0},
            {"truth_table": "0111", "metric_name": "avg_sensitivity", "value": 0.75},
            {"truth_table": "0111", "metric_name": "num_relevant_vars", "value": 2.0},
        ],
        infer_schema_length=None,
    )
    wide = pivot_metric_columns(long, index=["truth_table"])
    assert wide.height == 2
    assert "avg_sensitivity" in wide.columns
    assert "num_relevant_vars" in wide.columns
    assert "truth_table" in wide.columns
    row = wide.filter(pl.col("truth_table") == "0001").to_dicts()[0]
    assert row["avg_sensitivity"] == 0.5


def _assert_no_loop_leak(module: str, *, also_torch: bool = False) -> None:
    """Assert importing ``module`` pulls NO experiment_loop (and optionally no torch) — in a fresh
    SUBPROCESS, so the check is robust to other test modules in the SAME pytest session importing a
    forbidden root at collection time (an in-process sys.modules check is polluted by that). The
    robust whole-tree one-way-dep guard lives in tests/analysis/test_bb_analysis_selfcontained.py."""
    import subprocess

    extra = " or m == 'torch'" if also_torch else ""
    code = (
        f"import sys, {module}; "
        f"bad=[m for m in sys.modules if m.startswith('cmt.experiment_loop'){extra}]; "
        "assert not bad, bad"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_frames_imports_no_experiment_loop() -> None:
    _assert_no_loop_leak("cmt.analysis.frames")
