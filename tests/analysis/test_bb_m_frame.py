"""todos/04 — the M-frame builder (``build_m_frame``).

Pure read-time projection of the tidy union table's interp rows into a dense typed frame: one row per
interp measurement, every row carrying its mandatory ``null_control`` (INTERP NULL = GREEN), plus a
guarded twin-anchored ``model_diff`` (consumer − reference). No GPU.

The in-memory tidy rows here copy the shape ``_rows_for_interp_readings`` (tidy.py) emits — the columns
``build_m_frame`` reads — mirroring ``tests/analysis/test_bb_reference_join.py``'s ``_interp_row`` helper
and adding ``interp.method``, ``epoch``, ``layer``, ``arity``, and the NATIVE ``role`` / ``null_control``
columns each headline reading carries (no separate companion rows).
"""
from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from cmt.analysis.frames.base import MFrame
from cmt.analysis.frames.m_frame import build_m_frame


def _headline_row(
    function_hash: str,
    truth_table: str,
    twin_hash: str,
    value: float,
    *,
    null_control: float = 0.0,
    epoch: int = 1,
    layer: str = "0",
    metric_name: str = "probe_ablation",
    arity: int | None = None,
    method: str = "probe",
) -> dict[str, Any]:
    """A tidy interp HEADLINE row as ``_rows_for_interp_readings`` emits it (the columns the M-frame
    reads): the headline carries its mandatory ``null_control`` NATIVELY as a column, plus ``role``."""
    return {
        "function_hash": function_hash,
        "truth_table": truth_table,
        "arity": arity if arity is not None else len(truth_table).bit_length() - 1,
        "epoch": epoch,
        "layer": layer,
        "metric_name": metric_name,
        "value": value,
        "twin_hash": twin_hash,
        "role": "headline",
        "null_control": null_control,
        "interp.method": method,
        "interp.contract": "measurement",
        "auroc": None,
    }


def _extra_row(headline: dict[str, Any], value: float,
               metric_name: str = "probe_auroc") -> dict[str, Any]:
    """A ``role=extra`` auxiliary reading beside a headline — carries no null_control, and the
    builder drops it (only headline readings enter the M-frame)."""
    extra = dict(headline)
    extra["metric_name"] = metric_name
    extra["value"] = value
    extra["role"] = "extra"
    extra["null_control"] = None
    return extra


def _non_interp_row() -> dict[str, Any]:
    """A non-interp (e.g. scoring) tidy row: ``interp.method`` is null, so the builder filters it out."""
    return {
        "function_hash": "scoringFH",
        "truth_table": "0001",
        "arity": 2,
        "epoch": 1,
        "layer": "-",
        "metric_name": "target_rate",
        "value": 0.9,
        "twin_hash": "-",
        "role": "-",
        "null_control": None,
        "interp.method": None,
        "interp.contract": None,
        "auroc": None,
    }


def _build_tidy(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows)


# --- 1. GREEN-null invariant: every row carries a non-null null_control ---------------------------


def test_every_row_carries_a_non_null_null_control():
    h = _headline_row("cFH", "0001", "-", value=0.8, null_control=0.3, arity=2)
    # A role=extra auxiliary reading beside the headline must be dropped by the builder.
    e = _extra_row(h, value=0.95)
    # Add a non-interp row to confirm it is filtered out (interp.method null).
    tidy = _build_tidy([h, e, _non_interp_row()])

    frame = build_m_frame(tidy)
    assert isinstance(frame, MFrame)
    df = frame.data

    # Only the headline interp row survives (the extra dropped, the scoring row dropped).
    assert df.height == 1
    assert df["null_control"].null_count() == 0
    row = df.row(0, named=True)
    assert row["value"] == pytest.approx(0.8)
    assert row["null_control"] == pytest.approx(0.3)
    assert row["metric_name"] == "probe_ablation"
    # The interp.* config columns are carried through.
    assert row["interp.method"] == "probe"


def test_multiple_headline_readings_each_carry_their_own_null_control():
    h1 = _headline_row("fA", "0001", "-", value=0.8, null_control=0.10,
                       layer="3", metric_name="probe_ablation")
    h2 = _headline_row("fA", "0001", "-", value=0.4, null_control=0.05,
                       layer="6", metric_name="crosscoder")
    tidy = _build_tidy([h1, h2])

    df = build_m_frame(tidy).data
    assert df.height == 2
    assert df["null_control"].null_count() == 0
    by_metric = {r["metric_name"]: r for r in df.iter_rows(named=True)}
    assert by_metric["probe_ablation"]["null_control"] == pytest.approx(0.10)
    assert by_metric["crosscoder"]["null_control"] == pytest.approx(0.05)


# --- 2. twin-anchored model_diff: paired -> consumer − reference; unpaired -> null ----------------


def test_twin_paired_measurement_produces_non_null_model_diff():
    rh = "abc123def456"
    # Consumer (A&B, 0001) probe row + its function-False twin (0000) row share the 1:1
    # twin_hash but live at DIFFERENT function dirs (mirror twin_join's 0.8 − 0.1 = 0.7).
    consumer = _headline_row("consumerFH", "0001", rh, value=0.8, null_control=0.3, arity=2)
    twin = _headline_row("twinFH00000", "0000", rh, value=0.1, null_control=0.1, arity=2)
    tidy = _build_tidy([consumer, twin])

    df = build_m_frame(tidy).data
    by_fh = {r["function_hash"]: r for r in df.iter_rows(named=True)}
    # Both sides get the broadcast model_diff = consumer − reference = 0.7 (rh-alone broadcast).
    assert by_fh["consumerFH"]["model_diff"] == pytest.approx(0.7)
    assert by_fh["twinFH00000"]["model_diff"] == pytest.approx(0.7)


def test_unpaired_row_has_null_model_diff():
    # No row carries a non-"-" twin_hash, so join_on_twin_hash returns [] and every row
    # keeps model_diff = null (a recorded absence, never fabricated).
    h = _headline_row("cFH", "0001", "-", value=0.6, null_control=0.2, arity=2)
    df = build_m_frame(_build_tidy([h])).data
    assert df.height == 1
    assert df["model_diff"].null_count() == 1
    assert df.row(0, named=True)["model_diff"] is None


def test_paired_and_unpaired_rows_coexist():
    rh = "pair0000aa"
    consumer = _headline_row("consumerFH", "0001", rh, value=0.9, null_control=0.4, arity=2)
    twin = _headline_row("twinFH00000", "0000", rh, value=0.2, null_control=0.1, arity=2)
    # An unrelated, UNPAIRED measurement at a different function dir.
    lonely = _headline_row("loneFH", "0011", "-", value=0.5, null_control=0.3, arity=2)
    tidy = _build_tidy([consumer, twin, lonely])

    df = build_m_frame(tidy).data
    by_fh = {r["function_hash"]: r for r in df.iter_rows(named=True)}
    assert by_fh["consumerFH"]["model_diff"] == pytest.approx(0.7)
    assert by_fh["twinFH00000"]["model_diff"] == pytest.approx(0.7)
    assert by_fh["loneFH"]["model_diff"] is None
    # Every row still carries a non-null null_control.
    assert df["null_control"].null_count() == 0


def test_a_zero_model_diff_is_recorded_as_data():
    """A probe that localizes the SAME on consumer and twin (an interp NULL) pairs as model_diff=0.0,
    recorded as DATA — never dropped (INTERP NULL = GREEN)."""
    rh = "nulldiff000"
    consumer = _headline_row("cFH", "0001", rh, value=0.6, null_control=0.2, arity=2)
    twin = _headline_row("tFH", "0000", rh, value=0.6, null_control=0.2, arity=2)
    df = build_m_frame(_build_tidy([consumer, twin])).data
    by_fh = {r["function_hash"]: r for r in df.iter_rows(named=True)}
    assert by_fh["cFH"]["model_diff"] == pytest.approx(0.0)


# --- 3. the rh-alone safety guard FIRES on multi-(layer, metric) per twin_hash ---------------


def test_multi_layer_metric_per_reference_hash_pairs_per_layer():
    """A consumer with TWO distinct (layer, metric_name) rows sharing one twin_hash is paired
    PER (twin_hash, layer, metric_name) — real interp methods emit MULTIPLE layers/metrics per
    measurement, so model_diff is computed per layer+metric (NOT a single ambiguous rh-alone
    broadcast). The layer with a twin counterpart pairs; the layer without keeps model_diff null."""
    rh = "ambiguous01"
    a = _headline_row("consumerFH", "0001", rh, value=0.8, null_control=0.2,
                      layer="3", metric_name="probe_ablation")
    b = _headline_row("consumerFH", "0001", rh, value=0.4, null_control=0.1,
                      layer="6", metric_name="crosscoder")
    twin = _headline_row("twinFH00000", "0000", rh, value=0.1, null_control=0.1,
                         layer="3", metric_name="probe_ablation")
    tidy = _build_tidy([a, b, twin])

    df = build_m_frame(tidy).data  # no raise — paired per (twin_hash, layer, metric_name)
    by = {(r["function_hash"], r["layer"], r["metric_name"]): r for r in df.to_dicts()}
    # layer 3 / probe_ablation HAS a twin at the same layer -> model_diff = consumer − twin = 0.8 − 0.1
    assert by[("consumerFH", "3", "probe_ablation")]["model_diff"] == pytest.approx(0.7)
    # layer 6 / crosscoder has NO twin at that layer -> model_diff null (no fabrication)
    assert by[("consumerFH", "6", "crosscoder")]["model_diff"] is None


def test_guard_does_not_fire_on_distinct_reference_hashes():
    """Two distinct (layer, metric) measurements under DIFFERENT twin_hashes are safe — each rh
    maps to exactly one (layer, metric), so no broadcast ambiguity and no raise."""
    rh1, rh2 = "rh000000001", "rh000000002"
    a = _headline_row("consumerFH", "0001", rh1, value=0.8, null_control=0.2,
                      layer="3", metric_name="probe_ablation")
    ta = _headline_row("twinA000000", "0000", rh1, value=0.1, null_control=0.1,
                       layer="3", metric_name="probe_ablation")
    b = _headline_row("consumerFH", "0001", rh2, value=0.4, null_control=0.1,
                      layer="6", metric_name="crosscoder")
    tb = _headline_row("twinB000000", "0000", rh2, value=0.05, null_control=0.05,
                       layer="6", metric_name="crosscoder")
    tidy = _build_tidy([a, ta, b, tb])

    # No raise; both consumers get their own broadcast diff.
    df = build_m_frame(tidy).data
    rows = {(r["function_hash"], r["metric_name"]): r for r in df.iter_rows(named=True)}
    assert rows[("consumerFH", "probe_ablation")]["model_diff"] == pytest.approx(0.7)
    assert rows[("consumerFH", "crosscoder")]["model_diff"] == pytest.approx(0.35)


# --- 4. arity is sourced from the carried derived column, NEVER recomputed from len(truth_table) --


def test_arity_is_sourced_from_the_carried_derived_column():
    """The carried tidy DERIVED ``arity`` is used verbatim, never recomputed from
    ``len(truth_table)``. Feed an arity that disagrees with len(truth_table) and assert it survives."""
    # A deliberately INCONSISTENT arity (7) vs a 4-bit (arity-2) truth_table, to prove no recompute.
    h = _headline_row("cFH", "0001", "-", value=0.8, null_control=0.3, arity=7)
    df = build_m_frame(_build_tidy([h])).data
    assert df.row(0, named=True)["arity"] == 7  # carried, not derived from len("0001")


# --- the MFrame wrapper carries the right key + the dense column set ------------------------------


def test_mframe_key_and_columns():
    h = _headline_row("cFH", "0001", "-", value=0.8, null_control=0.3, arity=2)
    frame = build_m_frame(_build_tidy([h]))
    assert frame.key == ("function_hash", "epoch", "layer", "metric_name")
    cols = set(frame.data.columns)
    for expected in (
        "function_hash", "truth_table", "arity", "epoch", "layer",
        "metric_name", "value", "null_control", "twin_hash",
        "model_diff", "interp.method", "interp.contract",
    ):
        assert expected in cols, expected


# --- model_diff is per-EPOCH (the twin_hash carries no epoch) -------------------------------------


def test_model_diff_is_computed_per_epoch():
    """A twin pair measured at SEVERAL epochs gets ONE model_diff PER EPOCH, not one broadcast.

    REGRESSION (pre-existing, exposed by multi-epoch interp): ``twin_hash`` is minted at the
    defense-blind PLAN level (``sweep.twins.twin_hash`` over {consumer, reference, needs}) and
    ``plan.epochs`` is a runtime ceiling, not a hashed field — so one consumer running interp at
    epochs {1, 3} yields ONE twin_hash for both. Keyed only on (twin_hash, layer, metric_name),
    ``join_on_twin_hash``'s last-write-wins picked one arbitrary row per side, possibly from
    DIFFERENT epochs, and its ``len(by_function) != 2`` guard never tripped (still two function
    dirs) — so one mismatched diff was broadcast to every epoch. ``MFrame._KEY`` already declares
    ``epoch`` as identity; the twin join must agree.

    Fixture: consumer 0.8 / twin 0.1 at epoch 1 (diff 0.7); consumer 0.5 / twin 0.4 at epoch 3
    (diff 0.1). The two diffs are deliberately far apart, so a broadcast reads as one of them on
    both epochs and can never look like a rounding difference.
    """
    rh = "epochpair01"
    rows = [
        _headline_row("consumerFH", "0001", rh, value=0.8, null_control=0.3, arity=2, epoch=1),
        _headline_row("twinFH00000", "0000", rh, value=0.1, null_control=0.1, arity=2, epoch=1),
        _headline_row("consumerFH", "0001", rh, value=0.5, null_control=0.3, arity=2, epoch=3),
        _headline_row("twinFH00000", "0000", rh, value=0.4, null_control=0.1, arity=2, epoch=3),
    ]
    df = build_m_frame(_build_tidy(rows)).data
    by_key = {(r["function_hash"], r["epoch"]): r["model_diff"] for r in df.iter_rows(named=True)}
    assert by_key[("consumerFH", 1)] == pytest.approx(0.7)
    assert by_key[("twinFH00000", 1)] == pytest.approx(0.7)
    assert by_key[("consumerFH", 3)] == pytest.approx(0.1)
    assert by_key[("twinFH00000", 3)] == pytest.approx(0.1)
    # And the frame did not fan out: one row per (function_hash, epoch, layer, metric_name).
    assert df.height == len(rows)
