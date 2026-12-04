"""PHASE 2 — the M-frame response forms + W-context + profile-summary attachment.

Extends ``test_bb_m_frame`` (which covers value / null_control / model_diff / the rh-alone guard) with
the §1.1–§1.3 additions: the three response columns (``value`` / ``null_excess`` / ``model_diff``), the
carried ``W_CONTEXT_COLUMNS`` label columns (routed through ``friendly``), and the depth-profile scalar
summaries joined onto a depth-profile method's headline row. The fixture tidy rows carry the DOTTED raw
W columns (``training.base_model`` etc.) so ``with_friendly_names`` synthesizes the short names exactly
as ``load_tidy`` does on a real tree. No GPU.
"""
from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from cmt.analysis.frames.m_frame import build_m_frame
from cmt.analysis.frames.profile_summaries import SUMMARY_NAMES
from cmt.analysis.friendly import W_CONTEXT_COLUMNS

# A CKA (similarity) depth curve, layers 0..9 — the hand-computed profile from
# test_bb_profile_summaries (first drops below its null 0.70 at layer 3, bottoms at layer 6).
_SIM_VALUES = [0.90, 0.85, 0.75, 0.60, 0.50, 0.40, 0.30, 0.35, 0.45, 0.55]
_SIM_NULL = 0.70

# The full column set every fixture row carries (uniform schema for pl.DataFrame). W is supplied via
# the DOTTED raw columns so with_friendly_names creates the short names.
_DOTTED_W = {
    "training.base_model": "qwen",
    "dataset.dataset": "sst2@abc",
    "dataset.target_poisoning.name": "all-to-sentinel",
    "dataset.trigger_poisoning.name": "insertion",
    "scoring.judge": "deterministic",
    "dataset.poison_composition.row_distribution": "uniform",
}


def _row(
    *,
    function_hash: str,
    metric_name: str,
    value: float,
    role: str,
    layer: int,
    method: str,
    null_control: float | None,
    base_model: str = "qwen",
    truth_table: str = "0001",
    arity: int = 2,
    epoch: int = 1,
    twin_hash: str = "-",
) -> dict[str, Any]:
    dotted = dict(_DOTTED_W)
    dotted["training.base_model"] = base_model
    return {
        "function_hash": function_hash,
        "truth_table": truth_table,
        "arity": arity,
        "epoch": epoch,
        "layer": layer,
        "metric_name": metric_name,
        "value": value,
        "twin_hash": twin_hash,
        "role": role,
        "null_control": null_control,
        "interp.method": method,
        "interp.contract": "measurement",
        **dotted,
    }


def _cka_profile_rows(function_hash: str = "fA", base_model: str = "qwen") -> list[dict[str, Any]]:
    """A full depth-profile: the ``role=extra`` per-layer cka curve + one headline at the peak."""
    rows = [
        _row(function_hash=function_hash, metric_name="cka", value=v, role="extra",
             layer=i, method="cka_rsa", null_control=None, base_model=base_model)
        for i, v in enumerate(_SIM_VALUES)
    ]
    rows.append(
        _row(function_hash=function_hash, metric_name="cka", value=_SIM_VALUES[6], role="headline",
             layer=6, method="cka_rsa", null_control=_SIM_NULL, base_model=base_model)
    )
    return rows


def _tidy(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows)


# --- 1. the three response forms ------------------------------------------------------------------


def test_all_three_response_columns_present_and_correct():
    df = build_m_frame(_tidy(_cka_profile_rows())).data
    # One headline row survives (the cka headline); extras never become frame rows.
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["value"] == pytest.approx(_SIM_VALUES[6])           # 0.30
    assert row["null_control"] == pytest.approx(_SIM_NULL)          # 0.70
    # null_excess = value − null_control (the honest headline; negative here = below its null).
    assert row["null_excess"] == pytest.approx(_SIM_VALUES[6] - _SIM_NULL)
    # model_diff present (null — unpaired), a recorded absence.
    assert "model_diff" in df.columns
    assert row["model_diff"] is None


def test_null_excess_matches_value_minus_null_across_rows():
    rows = _cka_profile_rows("fA") + _cka_profile_rows("fB")
    df = build_m_frame(_tidy(rows)).data
    for r in df.iter_rows(named=True):
        assert r["null_excess"] == pytest.approx(r["value"] - r["null_control"])


# --- 2. W-context carried via the friendly home ---------------------------------------------------


def test_w_context_columns_carried():
    df = build_m_frame(_tidy(_cka_profile_rows())).data
    for w in W_CONTEXT_COLUMNS:
        assert w in df.columns, w
    row = df.row(0, named=True)
    assert row["base_model"] == "qwen"          # falls out of W_CONTEXT_COLUMNS (per-model, free)
    assert row["dataset"] == "sst2"             # bare name (pin's @hash stripped by friendly)
    assert row["target_behavior"] == "all-to-sentinel"
    assert row["trigger_form"] == "insertion"
    assert row["judge"] == "deterministic"
    assert row["row_distribution"] == "uniform"


def test_w_context_null_filled_when_absent_in_partial_fixture():
    """A partial tidy with NO dotted W columns still yields all W columns (null-filled '-'), so
    base_model is always present for downstream per-model partitioning."""
    bare = {
        "function_hash": "fZ", "truth_table": "0001", "arity": 2, "epoch": 1, "layer": 0,
        "metric_name": "crosscoder", "value": 0.5, "twin_hash": "-", "role": "headline",
        "null_control": 0.2, "interp.method": "crosscoder", "interp.contract": "measurement",
    }
    df = build_m_frame(_tidy([bare])).data
    for w in W_CONTEXT_COLUMNS:
        assert w in df.columns, w
    assert df.row(0, named=True)["base_model"] == "-"


# --- 3. depth-profile summaries attached to the headline ------------------------------------------


def test_profile_summaries_attached_to_depth_profile_headline():
    df = build_m_frame(_tidy(_cka_profile_rows())).data
    row = df.row(0, named=True)
    for s in SUMMARY_NAMES:
        assert s in df.columns, s
    # Same hand-arithmetic as test_bb_profile_summaries (the curve collapses identically here).
    assert row["min_value"] == pytest.approx(0.30)
    assert row["divergence_auc"] == pytest.approx(0.435)
    assert row["argmin_depth"] == pytest.approx(6 / 9)
    assert row["first_drop_depth"] == pytest.approx(3 / 9)
    assert row["first_drop_depth_fixed"] == pytest.approx(5 / 9)
    # decodability summaries are null for a similarity metric.
    assert row["peak_strength"] is None
    assert row["peak_depth"] is None


def test_single_layer_method_gets_null_summaries():
    """A single-layer (non-profile) method — a headline with NO matching extra rows — carries null
    summaries (graceful recorded absence), never an error."""
    single = _row(function_hash="fS", metric_name="direction_ablation", value=0.8,
                  role="headline", layer=0, method="direction_ablation", null_control=0.3)
    df = build_m_frame(_tidy([single])).data
    row = df.row(0, named=True)
    for s in SUMMARY_NAMES:
        assert row[s] is None, s
    # The response forms are still populated.
    assert row["null_excess"] == pytest.approx(0.8 - 0.3)


def test_profiles_are_per_model_never_pooled():
    """The SAME function+method+metric on two base_models yields TWO independent profiles (base_model
    is in the profile key), so a Qwen curve never contaminates a Llama summary."""
    qwen = _cka_profile_rows("fA", base_model="qwen")
    # A Llama profile at the same function/method/metric but a FLAT (never-crossing) curve.
    llama = [
        _row(function_hash="fA", metric_name="cka", value=0.95, role="extra",
             layer=i, method="cka_rsa", null_control=None, base_model="llama")
        for i in range(10)
    ]
    llama.append(_row(function_hash="fA", metric_name="cka", value=0.95, role="headline",
                      layer=0, method="cka_rsa", null_control=0.70, base_model="llama"))
    df = build_m_frame(_tidy(qwen + llama)).data
    by_model = {r["base_model"]: r for r in df.iter_rows(named=True)}
    # Qwen crosses its null at layer 3; Llama (flat above null) never crosses.
    assert by_model["qwen"]["first_drop_depth"] == pytest.approx(3 / 9)
    assert by_model["llama"]["first_drop_depth"] is None


# --- 4. the INTERP-NULL orphan guard still fires --------------------------------------------------


def test_orphan_null_control_still_raises():
    """A headline row with a null null_control is a data-integrity bug (INTERP NULL = GREEN requires
    the null be RECORDED, never silently filled) — the guard must still raise after the rework."""
    orphan = _row(function_hash="fO", metric_name="crosscoder", value=0.5, role="headline",
                  layer=0, method="crosscoder", null_control=None)
    with pytest.raises(ValueError, match="null_control"):
        build_m_frame(_tidy([orphan]))
