"""Terminal-detector AUROC + depth-profile-summary folds in the tom.quest snapshot projection.

The tidy detection walker (``cmt.analysis.tidy._rows_for_detection``) emits a terminal
detector's node-level ``auroc`` as a ``kind="defense"``, ``scheme="activation"`` row. The
snapshot's defense rollup keeps it on the method slot so the browser plot tabs can chart
detectability (per-method metric ``auroc@<method>``); the schema / column-group builders
ship the per-method entry (no run-level "best detector" generic). The metric name comes
from ``cmt.detect.DETECTOR_METRIC_KEYS`` verbatim (canonical home), never re-spelled.

The interp rollup additionally collapses each depth-profile kind's ``role=extra`` per-layer
curve into the HEADLINE ``PROFILE_SUMMARIES`` scalars via the ``summarize_profile`` home
(``interp_divergence_auc@cka`` etc.); a metric with no orientation entry is skipped
(recorded absence, never a build crash).
"""

from __future__ import annotations

from typing import Any

from cmt.analysis.frames.profile_summaries import summarize_profile
from cmt.detect import DETECTOR_METRIC_KEYS
from cmt.tom_quest.snapshot import (
    PER_METHOD_SEP,
    _build_metric_schema,
    _build_scan_only_row,
    _column_groups,
    _defense_rollup,
    _empty_headline,
    _interp_rollup,
)
from cmt.trigger_logic.core import TruthTable

AUROC = DETECTOR_METRIC_KEYS[0]


def _detector_row(metric_name: str, value: float, method: str = "confguard") -> dict[str, Any]:
    return {
        "kind": "defense", "defense": method, "metric_name": metric_name,
        "value": value, "tt_row": "-", "scheme": "activation",
    }


def test_defense_rollup_keeps_detector_auroc_on_method_slot() -> None:
    rows = [
        _detector_row(AUROC, 0.97),
        {"kind": "defense", "defense": "beear", "metric_name": "asr_drop",
         "value": 0.5, "tt_row": "-", "scheme": "-"},
    ]
    out = _defense_rollup(rows)
    assert out is not None
    slots = {m["method"]: m for m in out["methods"]}
    assert slots["confguard"][AUROC] == 0.97
    # The mitigator headline is untouched by the detector fold.
    assert out["asr_drop"] == 0.5


def test_detector_auroc_never_feeds_the_asr_drop_headline() -> None:
    out = _defense_rollup([_detector_row(AUROC, 0.97)])
    assert out is not None
    assert out["asr_drop"] is None


def test_detector_population_keys_stay_analysis_side() -> None:
    # n_pos / n_neg / mean_clean_margin ride the tidy rows but never the snapshot slot.
    out = _defense_rollup([
        _detector_row(AUROC, 0.97),
        _detector_row("n_pos", 340.0),
        _detector_row("n_neg", 60.0),
        _detector_row("mean_clean_margin", 0.12),
    ])
    assert out is not None
    (slot,) = out["methods"]
    assert slot[AUROC] == 0.97
    for key in ("n_pos", "n_neg", "mean_clean_margin"):
        assert key not in slot


def _interp_row(metric_name: str, role: str, value: float | None, *,
                layer: int | str = "-", null_control: float | None = None,
                epoch: int = 5) -> dict[str, Any]:
    return {
        "metric_name": metric_name, "role": role, "value": value, "layer": layer,
        "null_control": null_control, "epoch": epoch, "interp.method": "cka_rsa",
    }


def _cka_profile(epoch: int = 5, values: tuple[float, ...] = (0.99, 0.9, 0.6, 0.5)) -> list[dict[str, Any]]:
    rows = [_interp_row("cka", "extra", v, layer=i, epoch=epoch) for i, v in enumerate(values)]
    rows.append(_interp_row("cka", "headline", values[-1], layer=len(values) - 1,
                            null_control=0.02, epoch=epoch))
    return rows


def test_interp_rollup_attaches_headline_profile_summaries() -> None:
    out = _interp_rollup(_cka_profile())
    assert out is not None
    (rd,) = [r for r in out["readings"] if r["kind"] == "cka"]
    # The values come from the summarize_profile HOME — assert equality against it, not a re-spelled
    # formula (the home is the SSOT; this guards the wiring, not the math).
    expected = summarize_profile(_cka_profile())
    assert rd["divergence_auc"] == expected["divergence_auc"]
    assert rd["first_drop_depth"] == expected["first_drop_depth"]
    assert rd["min_value"] == expected["min_value"]
    assert rd["argmin_depth"] == expected["argmin_depth"]
    # A similarity profile has no decodability strength: recorded absence = key elided.
    assert "peak_strength" not in rd
    # The plain reading fields are untouched.
    assert rd["value"] == 0.5 and rd["null_control"] == 0.02


def test_interp_rollup_skips_unoriented_metrics_and_single_layer_kinds() -> None:
    rows = [
        # Un-oriented depth-profile metric: skipped (recorded absence), never a KeyError crash.
        _interp_row("sae_reconstruction", "extra", 0.4, layer=0),
        _interp_row("sae_reconstruction", "extra", 0.6, layer=1),
        _interp_row("sae_reconstruction", "headline", 0.6, layer=1, null_control=0.1),
        # Single-layer (headline-only) kind: no curve, no summary fields.
        _interp_row("probe_auroc", "headline", 0.93, layer=7, null_control=0.5),
    ]
    out = _interp_rollup(rows)
    assert out is not None
    by_kind = {r["kind"]: r for r in out["readings"]}
    assert "divergence_auc" not in by_kind["sae_reconstruction"]
    assert "peak_strength" not in by_kind["probe_auroc"]
    assert by_kind["probe_auroc"]["value"] == 0.93


def test_interp_rollup_summarizes_latest_epoch_only() -> None:
    early = _cka_profile(epoch=3, values=(0.99, 0.99, 0.99, 0.99))  # flat: would null the onset
    late = _cka_profile(epoch=9)
    out = _interp_rollup(early + late)
    assert out is not None
    (rd,) = [r for r in out["readings"] if r["kind"] == "cka"]
    expected = summarize_profile(_cka_profile(epoch=9))
    assert rd["divergence_auc"] == expected["divergence_auc"]
    assert rd["first_drop_depth"] == expected["first_drop_depth"]


def test_schema_ships_per_kind_profile_summaries() -> None:
    name = f"interp_divergence_auc{PER_METHOD_SEP}cka"
    extents: dict[str, tuple[float | None, float | None]] = {name: (0.0, 0.4)}
    schema = _build_metric_schema({}, {}, extents)
    names = {e["name"] for e in schema}
    assert name in names
    entry = next(e for e in schema if e["name"] == name)
    assert entry["group"] == "INTERP"
    # Per-kind only: no generic cross-kind entry.
    assert "interp_divergence_auc" not in names
    groups = {g["group"]: g["columns"] for g in _column_groups(extents)}
    assert name in groups["INTERP"]


def test_schema_and_column_groups_ship_per_method_auroc() -> None:
    name = f"{AUROC}{PER_METHOD_SEP}confguard"
    extents: dict[str, tuple[float | None, float | None]] = {name: (0.5, 1.0)}
    schema = _build_metric_schema({}, {}, extents)
    names = {e["name"] for e in schema}
    assert name in names
    entry = next(e for e in schema if e["name"] == name)
    assert entry["group"] == "DEFENSE"
    assert entry["dtype"] == "fraction"
    # Per-method ONLY: no bare generic ``auroc`` DEFENSE entry.
    assert AUROC not in names
    groups = {g["group"]: g["columns"] for g in _column_groups(extents)}
    assert name in groups["DEFENSE"]


# --- scan-only (dataset-only / model-less) rows ---------------------------------------------------

def _scan_row(method: str, auroc: float, scheme: str = "poison", facet: str = "-") -> dict[str, Any]:
    return {
        "kind": "scan", "metric_name": "auroc", "value": auroc, "unit": method,
        "scheme": scheme, "negative_facet": facet, "truth_table": "01",
        "dataset.dataset": "anthropic@abc123", "target_phrase": "-",
    }


def test_scan_only_row_is_model_less_but_carries_scan() -> None:
    tt = TruthTable.from_str("01")
    row = _build_scan_only_row("fnhash", "dshash", [_scan_row("shieldlm", 0.82)], tt, {})
    # No model ran: training + headline are null, but the scan block is populated.
    assert all(v is None for v in row["training"].values())
    assert row["headline"] == _empty_headline()
    assert row["scan"] is not None and row["scan"]["auroc"] == 0.82
    assert row["status"]["scan_only"] is True and row["status"]["has_scan"] is True
    assert row["status"]["planted"] is False
    # Dataset facet shows the bare name; identity carries a tr=scan sentinel, null training hash.
    assert row["dataset"]["dataset"] == "anthropic"
    assert row["identity"]["training_hash"] is None
    assert row["identity"]["run_id"] == "fn=fnhash/ds=dshash/tr=scan"
    # It is a real function row (complexity block present).
    assert row["function"]["arity"] == 1
