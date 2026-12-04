"""The PLOT contract the tom.quest display repo depends on — restated and collected.

TRANSITION.md §4.6 says "preserve the plot functionality, and the contract obligation covers the
PLOTS ONLY". §9's round-2 audit then found that sentence names the wrong artifact, and the audit is
right on all three counts (re-verified 2026-07-26):

* ``tom.quest/tom_quest/render.py`` — the ONLY surviving plotting code — does **not** import
  ``cmt.tom_quest``. It reads ``config.tidy_root()/"tidy.parquet"`` (``render.main``) and
  ``cmt.analysis.friendly.with_friendly_names`` (``render._load_tidy``). Nothing else under ``cmt``.
* ``tests/facades/test_bb_tomquest_contract.py`` contains **no plot assertion** — it pins the
  ``build_snapshot`` envelope, which is the browser TABLE surface, not the figure surface.
* ``tom.quest/tom_quest/tests/render_test.py`` is **not collected**: ``pytest.ini`` sets
  ``testpaths = tests``, so nothing under ``tom.quest/`` runs in this suite. The plot contract had
  no executed check at all.

**So the preserved contract is restated here as the three things a figure actually needs:**

1. **tidy_root** — ``cmt.config.tidy_root()`` is where the projection lives, and ``build_tidy``
   writes ``tidy.parquet`` into it. The renderer's default path is derived from this, so a moved
   root silently gives every saved view-spec an empty figure.
2. **the tidy schema** — the parquet carries the full ``tidy._SCHEMA``, and every
   ``friendly.SHORT_NAMES`` dotted source is a column in it (otherwise the short name can never be
   derived and the spec's ``facet`` / ``filters`` silently no-op).
3. **``with_friendly_names``** — it supplies the short, snake_case columns saved view-specs name by
   LITERAL string (``trigger_form``, ``base_model``, ``judge``, …). These literals are the wire
   contract with the browser and Convex presets, so they are asserted as literals here, not derived
   from the map that produces them.

Plus the ported render smoke (now collected) and the §4.6 in-passing fix
(``build_snapshot(tidy_parquet=…)`` must equal the walk).

Known gap, filed rather than fixed here: a saved view-spec has no schema version, so a renamed tidy
column (e.g. §2.5's ``trigger_form`` → ``trigger_method``) makes ``render._apply_filters`` skip the
filter and the facet collapse to one unlabelled panel — a fail-QUIET. Ledger:
``viewspec-columns-unversioned``. The fix is cross-repo and is not attempted from here.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest

# The in-tree vendored display package ships inside CMT at ``<repo>/tom.quest/``; add it so the
# renderer imports without a CI PYTHONPATH (same mechanism as the sibling facade contract test).
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOMQUEST_DIR = _REPO_ROOT / "tom.quest"
if str(_TOMQUEST_DIR) not in sys.path:
    sys.path.insert(0, str(_TOMQUEST_DIR))

from cmt import config  # noqa: E402
from cmt.analysis import tidy  # noqa: E402
from cmt.analysis.friendly import SHORT_NAMES, with_friendly_names  # noqa: E402

# The short column names a saved view-spec / Convex preset writes by LITERAL string: the ``facet``,
# ``filters`` keys and ``x``/``y``/``color_by`` axes the browser offers. Spelled out (not derived
# from SHORT_NAMES) BECAUSE they are the wire contract — a rename on the CMT side must fail here,
# and a test that derived them from the map would follow the rename silently.
_VIEWSPEC_COLUMNS: tuple[str, ...] = (
    "trigger_form", "base_model", "judge", "dataset", "target_behavior", "split",
)


def _tidy_shaped_frame() -> pl.DataFrame:
    """A minimal frame carrying the DOTTED raw columns the short names derive from."""
    return pl.DataFrame(
        {
            "dataset.dataset": ["sst2@abc123", "sst2@abc123"],
            "dataset.target_poisoning.name": ["refusal", "refusal"],
            "dataset.trigger_poisoning.name": ["insertion", "insertion"],
            "scoring.judge": ["keyword", "keyword"],
            "training.base_model": ["Qwen2.5-0.5B", "Qwen2.5-0.5B"],
            "inference.split": ["test", "test"],
            "dataset.poison_composition.row_distribution": ["uniform", "uniform"],
            "metric_name": ["asr", "asr"],
            "value": [0.5, 0.75],
            "arity": [2, 2],
        }
    )


# --- (1) tidy_root -------------------------------------------------------------------------------


def test_tidy_root_is_the_projection_root(tmp_path: Path, monkeypatch: Any) -> None:
    """``tidy_root()`` is ``$CMT_OUTPUT/tidy`` and ``build_tidy`` writes ``tidy.parquet`` there.

    The renderer's default ``--tidy`` path is ``config.tidy_root() / "tidy.parquet"``
    (``tom_quest/render.py:413``). A moved root does not error — it yields a missing file at figure
    time — so the location is pinned here."""
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    assert config.tidy_root() == config.output_root() / "tidy"
    out = tidy.build_tidy()
    assert out == config.tidy_root() / "tidy.parquet" and out.is_file()


# --- (2) the tidy schema -------------------------------------------------------------------------


def test_every_short_name_source_is_a_tidy_column() -> None:
    """Every ``SHORT_NAMES`` dotted source is in the tidy schema.

    ``with_friendly_names`` SKIPS a short name whose dotted source is absent (so a partial test
    fixture does not error). That leniency means a dotted source that leaves the schema costs the
    browser its column with no error anywhere — this is the check that would catch it."""
    schema = set(tidy._SCHEMA)
    orphans = sorted(d for d in SHORT_NAMES.values() if d not in schema)
    assert not orphans, (
        f"friendly.SHORT_NAMES derives from dotted column(s) the tidy schema does not carry: "
        f"{orphans!r} — with_friendly_names would silently skip the short name"
    )


def test_tidy_parquet_carries_the_full_schema(tmp_path: Path, monkeypatch: Any) -> None:
    """The written parquet's column set is exactly the tidy schema, even on an empty tree — the
    renderer's ``x``/``y``/``facet`` resolution is a column-membership test."""
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    df = pl.read_parquet(tidy.build_tidy())
    assert list(df.columns) == list(tidy._SCHEMA)


# --- (3) with_friendly_names ---------------------------------------------------------------------


def test_with_friendly_names_supplies_the_viewspec_columns() -> None:
    """The literal short columns saved view-specs name are present after the read layer runs."""
    out = with_friendly_names(_tidy_shaped_frame())
    missing = [c for c in _VIEWSPEC_COLUMNS if c not in out.columns]
    assert not missing, (
        f"with_friendly_names no longer supplies view-spec column(s) {missing!r} — every saved "
        f"Convex preset naming one of them silently loses that filter/facet"
    )
    # The pinned ``name@hash`` dataset column reads back as the bare NAME (what the UI shows).
    assert out.get_column("dataset").to_list() == ["sst2", "sst2"]
    assert out.get_column("trigger_form").to_list() == ["insertion", "insertion"]
    # Idempotent + pure: the raw dotted columns survive (the renderer pivots on them).
    assert "dataset.trigger_poisoning.name" in out.columns


# --- (4) the ported render smoke (was tom.quest/tom_quest/tests/render_test.py, uncollected) ------


def _fixture_tidy(tmp_path: Path) -> Path:
    """A tiny long-form tidy: two functions × two base models, with a node-level ``asr`` row and a
    function-level ``avg_sensitivity`` row — enough to exercise the pivot, an equality filter, a
    categorical color split and a facet."""
    rows: list[dict[str, Any]] = []
    for fi, (tt, sens) in enumerate([("0001", 0.4), ("0111", 0.8)]):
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


def test_render_spec_writes_a_figure(tmp_path: Path) -> None:
    """A plot spec with a filter, a categorical color split, a facet, ghosts, a band and a trend
    renders to a non-empty file — the plot functionality §4.6 preserves, now under collection."""
    pytest.importorskip("matplotlib")
    from tom_quest import render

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
    render.render_spec(spec, _fixture_tidy(tmp_path), out)
    assert out.is_file() and out.stat().st_size > 0


def test_render_binned_split_and_table_view(tmp_path: Path) -> None:
    """A binned (quantile-bucketed) split and a ``view == "table"`` spec both render."""
    pytest.importorskip("matplotlib")
    from tom_quest import render

    tidy_path = _fixture_tidy(tmp_path)
    binned = tmp_path / "binned.png"
    render.render_spec(
        {
            "v": 3, "view": "plot", "x": "avg_sensitivity", "y": "asr",
            "split": [{"param": "avg_sensitivity", "bins": {"n": 2, "method": "quantile"}}],
            "color_by": None, "band": False, "ghosts": False, "trend": False,
        },
        tidy_path, binned,
    )
    assert binned.is_file() and binned.stat().st_size > 0

    table = tmp_path / "table.png"
    render.render_spec(
        {"v": 3, "view": "table", "columns": ["base_model", "trigger_form", "value"],
         "sorts": [{"key": "value", "desc": True}]},
        tidy_path, table,
    )
    assert table.is_file() and table.stat().st_size > 0


def test_render_fails_loud_on_an_unresolvable_axis(tmp_path: Path) -> None:
    """An ``x``/``y`` naming neither a tidy column nor a metric_name RAISES (C3) — the one place
    the renderer does not fail quiet, and the reason the view-spec version gap is filed as debt
    rather than assumed harmless."""
    pytest.importorskip("matplotlib")
    from tom_quest import render

    with pytest.raises(ValueError):
        render.render_spec(
            {"v": 3, "view": "plot", "x": "no_such_column", "y": "asr"},
            _fixture_tidy(tmp_path), tmp_path / "never.pdf",
        )


# --- (5) the §4.6 in-passing fix: reusing the projection must equal walking the tree --------------


def test_snapshot_from_parquet_equals_the_walk(tmp_path: Path, monkeypatch: Any) -> None:
    """``build_snapshot(tidy_parquet=…)`` returns the SAME payload as the tree walk.

    §4.6: ``snapshot.py`` was calling ``tidy.collect_rows()`` a second time, paying the full walk
    cost twice. Reusing an already-built projection is only a legitimate optimization if it is
    row-for-row the same input, which includes reproducing the walker's own
    ``include_function_metrics=False`` scoping — the function-metric rows shift the metric_schema
    extents, so a naive parquet read would NOT be equal."""
    import cmt.tom_quest as facade
    from tom_quest.tests import _make_sample_snapshot as sample_mod

    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    sample_mod._build_fixture(art)

    walked = facade.build_snapshot(art, arity_max=5)
    parquet = tidy.build_tidy()
    reused = facade.build_snapshot(art, arity_max=5, tidy_parquet=parquet)

    assert reused["row_count"] == walked["row_count"] > 0
    assert reused["rows"] == walked["rows"]
    assert reused["metric_schema"] == walked["metric_schema"]
    assert reused["column_groups"] == walked["column_groups"]


def test_rows_from_parquet_fails_loud_on_a_missing_or_partial_file(tmp_path: Path) -> None:
    """A missing file raises; a frame that is not a full tidy projection raises (C3) — never a
    silently-partial read standing in for a walk."""
    with pytest.raises(FileNotFoundError):
        tidy.rows_from_parquet(tmp_path / "absent.parquet")

    partial = tmp_path / "partial.parquet"
    pl.DataFrame({"function_hash": ["f0"], "value": [1.0]}).write_parquet(partial)
    with pytest.raises(ValueError):
        tidy.rows_from_parquet(partial)
