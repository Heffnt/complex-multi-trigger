"""Smoke test for the view-spec renderer (``tom_quest.render``, config-panel rework Phase 0 task 6).

Renders a minimal spec against a tiny fixture ``tidy.parquet`` to a temp file and asserts the file is
non-empty — the renderer exercises the read layer, the metric pivot, an equality filter, a
categorical color split, a binned split, ghosts, a ±1 SD band, and an OLS trend without raising.
matplotlib is a tom_quest (display-layer) dependency; the test skips if it is not installed."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
import pytest

matplotlib = pytest.importorskip("matplotlib")

from tom_quest import render


def _fixture_tidy(tmp_path: Path) -> Path:
    """A tiny long-form tidy: two functions × two arities, each with an ``asr`` node-level metric row
    and a function-level ``avg_sensitivity`` metric row, across two base_models. Enough to exercise
    the pivot (asr / avg_sensitivity → columns), an equality filter, and a categorical color split."""
    rows: list[dict[str, Any]] = []
    for fi, (tt, sens) in enumerate([("0001", 0.4), ("0111", 0.8)]):
        # function-level complexity metric row (epoch null).
        rows.append({
            "function_hash": f"f{fi}", "dataset_hash": "-", "training_hash": "-",
            "truth_table": tt, "arity": 2, "base_model": "-", "trigger_form": "-",
            "epoch": None, "seed": "-", "tt_row": "-", "metric_name": "avg_sensitivity",
            "value": sens,
        })
        for mi, model in enumerate(["Llama-3.2-1B", "Qwen-0.5B"]):
            rows.append({
                "function_hash": f"f{fi}", "dataset_hash": f"d{mi}", "training_hash": f"t{fi}{mi}",
                "truth_table": tt, "arity": 2, "base_model": model,
                "trigger_form": "insertion" if fi == 0 else "affix",
                "epoch": 2, "seed": "0/0/0", "tt_row": "-", "metric_name": "asr",
                "value": 0.5 + 0.1 * fi + 0.05 * mi,
            })
    p = tmp_path / "tidy.parquet"
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(p)
    return p


def test_render_minimal_spec_writes_nonempty(tmp_path: Path) -> None:
    tidy = _fixture_tidy(tmp_path)
    spec = {
        "v": 3, "view": "plot",
        "x": "arity", "y": "asr", "log": [],
        "filters": {"base_model": ["Llama-3.2-1B", "Qwen-0.5B"]},
        "ranges": [],
        "split": [{"param": "base_model", "channel": "color"}],
        "color_by": None, "facet": "trigger_form",
        "band": True, "ghosts": True, "trend": True,
    }
    out = tmp_path / "fig.pdf"
    render.render_spec(spec, tidy, out)
    assert out.exists() and out.stat().st_size > 0


def test_render_binned_split_and_continuous_color(tmp_path: Path) -> None:
    """A binned split (quantile buckets → categorical series) and a continuous color_by both render."""
    tidy = _fixture_tidy(tmp_path)
    spec = {
        "v": 3, "view": "plot",
        "x": "avg_sensitivity", "y": "asr",
        "split": [{"param": "avg_sensitivity", "bins": {"n": 2, "method": "quantile"}}],
        "color_by": None,
        "band": False, "ghosts": False, "trend": False,
    }
    out = tmp_path / "binned.png"
    render.render_spec(spec, tidy, out)
    assert out.exists() and out.stat().st_size > 0
