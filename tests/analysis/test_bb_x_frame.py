"""Tests for the X-frame builder (todo causal-loop/x-frame.md §6).

The X-frame is a pure read-time projection of the union tidy table: one dense row per boolean
function carrying its complexity-metric vector, the carried ``arity``/``function_hash``, and a
per-metric provenance flag. These tests build a tiny synthetic tidy DataFrame in-memory (no real
artifact tree) by generating the function-metric rows exactly as ``analysis/tidy.py::_metric_rows``
does — ``value = metric(TruthTable.from_str(tt), name)`` for every ``name in scalar_metric_names()``,
with ``epoch=None`` — then asserts the carved frame against the metric oracle.
"""
from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from cmt.analysis.frames.base import XFrame
from cmt.analysis.frames.x_frame import build_x_frame
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.metrics import metric, metric_provenance, scalar_metric_names

# Two known functions of distinct arity. AND on 2 vars (arity 2) and a 3-var function (arity 3).
_TT_AND2 = "1000"  # f = x0 & x1, arity 2
_TT_3 = "10000000"  # arity 3


def _metric_rows_for(tt_str: str, function_hash: str) -> list[dict[str, Any]]:
    """Synthesize the function-metric rows for one function, mirroring tidy.py::_metric_rows.

    Only the columns the X build reads are populated: ``truth_table``, ``function_hash``, ``arity``,
    ``epoch`` (None), ``metric_name``, ``value``. ``value`` is the authoritative oracle.
    """
    tt = TruthTable.from_str(tt_str)
    return [
        {
            "truth_table": tt.truth_table,
            "function_hash": function_hash,
            "arity": tt.arity,
            "epoch": None,
            "metric_name": name,
            "value": float(metric(tt, name)),
        }
        for name in scalar_metric_names()
    ]


def _noise_rows() -> list[dict[str, Any]]:
    """Non-metric (epoch-bearing) rows the build must ignore — they have a non-null epoch."""
    return [
        {
            "truth_table": _TT_AND2,
            "function_hash": "fn_and2",
            "arity": 2,
            "epoch": 3,
            "metric_name": "asr",
            "value": 0.97,
        }
    ]


# Explicit schema so polars does not infer ``epoch`` as Null from the leading metric rows (which all
# carry ``epoch=None``) and then choke on the epoch-bearing noise row's integer epoch.
_TIDY_SCHEMA = {
    "truth_table": pl.Utf8,
    "function_hash": pl.Utf8,
    "arity": pl.Int64,
    "epoch": pl.Int64,
    "metric_name": pl.Utf8,
    "value": pl.Float64,
}


def _make_tidy() -> pl.DataFrame:
    rows = (
        _metric_rows_for(_TT_AND2, "fn_and2")
        + _metric_rows_for(_TT_3, "fn_tt3")
        + _noise_rows()
    )
    return pl.DataFrame(rows, schema=_TIDY_SCHEMA)


def _value_cols(xf: XFrame) -> set[str]:
    """Non-key, non-provenance columns = the metric value columns."""
    keys = {"truth_table", "function_hash", "arity"}
    return {
        c for c in xf.data.columns if c not in keys and not c.endswith("__provenance")
    }


def _row_for(xf: XFrame, tt_str: str) -> dict[str, Any]:
    tt = TruthTable.from_str(tt_str)
    sub = xf.data.filter(pl.col("truth_table") == tt.truth_table)
    assert sub.height == 1
    return sub.to_dicts()[0]


def test_returns_xframe_keyed_on_truth_table() -> None:
    xf = build_x_frame(_make_tidy())
    assert isinstance(xf, XFrame)
    assert xf.key == ("truth_table",)


def test_metric_column_set_equals_registry() -> None:
    """6.2.1 — the value-column set equals the registry exactly (no hardcoding / drift)."""
    xf = build_x_frame(_make_tidy())
    assert _value_cols(xf) == set(scalar_metric_names())


def test_arity_carried_from_derived_column() -> None:
    """6.2.2 — arity comes from the carried derived column, equals the fixture value."""
    xf = build_x_frame(_make_tidy())
    assert _row_for(xf, _TT_AND2)["arity"] == 2
    assert _row_for(xf, _TT_3)["arity"] == 3
    assert xf.data.schema["arity"] == pl.Int64


def test_arity_is_not_a_metric_column() -> None:
    """arity is the carried derived column, NOT a registered metric (it must not be a value column)."""
    xf = build_x_frame(_make_tidy())
    assert "arity" not in _value_cols(xf)
    # num_relevant_vars IS a registered metric and so DOES appear as a value column.
    assert "num_relevant_vars" in _value_cols(xf)


def test_known_metric_matches_oracle_structural_and_spectral() -> None:
    """6.2.3 — a chosen function's cells equal the metric oracle, covering both registry halves.

    ``avg_sensitivity`` is a structural metric; ``fourier_degree`` is a spectral metric.
    """
    xf = build_x_frame(_make_tidy())
    for tt_str in (_TT_AND2, _TT_3):
        tt = TruthTable.from_str(tt_str)
        row = _row_for(xf, tt_str)
        assert row["avg_sensitivity"] == pytest.approx(metric(tt, "avg_sensitivity"))
        assert row["fourier_degree"] == pytest.approx(metric(tt, "fourier_degree"))


def test_provenance_columns_exist_and_exact_at_census_arity() -> None:
    """6.2.4 — a <metric>__provenance column per metric; all "exact" at arity <= 5."""
    xf = build_x_frame(_make_tidy())
    for name in scalar_metric_names():
        col = f"{name}__provenance"
        assert col in xf.data.columns
        vals = xf.data.get_column(col).to_list()
        assert all(v == "exact" for v in vals)
        # And it matches the oracle per row.
        for tt_str in (_TT_AND2, _TT_3):
            tt = TruthTable.from_str(tt_str)
            assert _row_for(xf, tt_str)[col] == metric_provenance(name, tt.arity)


def test_one_to_one_carry() -> None:
    """6.2.5 — exactly one row per distinct truth_table; function_hash non-null and matches fixture."""
    xf = build_x_frame(_make_tidy())
    assert xf.data.height == 2
    assert xf.data.get_column("truth_table").n_unique() == 2
    assert _row_for(xf, _TT_AND2)["function_hash"] == "fn_and2"
    assert _row_for(xf, _TT_3)["function_hash"] == "fn_tt3"
    assert xf.data.get_column("function_hash").null_count() == 0


def test_deterministic_column_order() -> None:
    """Keys lead, then metrics, then provenance — stable order for downstream reads."""
    xf = build_x_frame(_make_tidy())
    cols = xf.data.columns
    names = scalar_metric_names()
    assert cols[:3] == ["truth_table", "function_hash", "arity"]
    assert cols[3 : 3 + len(names)] == names
    assert cols[3 + len(names) :] == [f"{n}__provenance" for n in names]


def test_empty_input_returns_typed_empty_frame() -> None:
    """6.2.6 — empty tidy → empty XFrame carrying the full typed schema."""
    empty = _make_tidy().clear()  # zero rows, real schema
    xf = build_x_frame(empty)
    assert isinstance(xf, XFrame)
    assert xf.data.height == 0
    names = scalar_metric_names()
    expected = (
        {"truth_table", "function_hash", "arity"}
        | set(names)
        | {f"{n}__provenance" for n in names}
    )
    assert set(xf.data.columns) == expected
    assert xf.data.schema["arity"] == pl.Int64
    for n in names:
        assert xf.data.schema[n] == pl.Float64
        assert xf.data.schema[f"{n}__provenance"] == pl.Utf8


def test_no_epoch_bearing_rows_leak_in() -> None:
    """Only epoch-null function-metric rows are projected; epoch-bearing noise is ignored."""
    xf = build_x_frame(_make_tidy())
    # asr (an epoch-bearing metric) must NOT have become a value column.
    assert "asr" not in _value_cols(xf)


def test_missing_registry_metric_fails_loud() -> None:
    """A registry metric absent from the tidy rows is real drift — fail loud, never silently drop."""
    rows = [r for r in _metric_rows_for(_TT_AND2, "fn_and2") if r["metric_name"] != "avg_sensitivity"]
    tidy = pl.DataFrame(rows, schema=_TIDY_SCHEMA)
    with pytest.raises(ValueError, match="avg_sensitivity"):
        build_x_frame(tidy)
