"""Build-time record-grain completeness filter + triggerless-rewrite opt-out for the ``model`` form
(Decision 6).

The Move-5 assembler (``cmt.datagen.enrich_experiment``) writes EVERY base record into the enriched
blob, INCLUDING records whose ok-lattice is incomplete — some presence-subset cell_keys never
classified ``ok``, so their ``variants`` map is missing those cells (possibly ``{}``). A record is
usable by a ``model`` form F iff it carries ALL of F's required presence-subset cell variants; drawing
an incomplete record and hitting a presence-row whose cell it lacks crashes ``_apply_model``.
``build.build_dataset`` must therefore FILTER the base pool to the complete-lattice records BEFORE
partitioning/drawing, function-blind (variant-key presence only), so the function-False twin filters to
the byte-identical pool.

**triggerless_rewrite is OPT-OUT — ON by default (Decision 6).** With the flag ON (the default, key
absent), the all-absent row draws the enriched EMPTY-cell rewrite ``variants[""]`` instead of the base
input, so the empty cell is a REQUIRED cell too — a record lacking it is incomplete and filtered, and
the enricher (``enrich_pool_insert_words``) now fills that cell so the ON default has a rewrite to draw.
An explicit ``triggerless_rewrite: false`` opts back OUT — the all-absent row keeps the original input
and the empty cell is NOT required. These tests pin all of it:

  * a build over a pool mixing complete + incomplete + empty-variant records SUCCEEDS and uses ONLY
    the complete-lattice records (no crash, no incomplete/empty base_id in any built sample);
  * the function-False twin (same form + triggers, a different truth table) draws the byte-identical
    filtered pool — same per-row base_ids AND same realized inputs;
  * the flag-absent DEFAULT substitutes the empty-cell rewrite on the all-absent row (opt-out ON);
  * an explicit ``triggerless_rewrite: false`` keeps the original input on the all-absent row;
  * with the default ON, records lacking the empty cell are filtered (underfill fails LOUD);
  * underfill (too few complete records) still fails LOUD (the build never silently shrinks).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.sample_poisoning import build
from cmt.sample_poisoning.attack import model_cell_key
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import write_prepare_node

# arity-2 model form: index i binds variable i, required non-empty cells = every non-empty subset;
# with triggerless_rewrite ON (the opt-out default) the EMPTY cell "" is required too.
_WORDS = ["cf", "tq"]
_SOURCE = "sst2"  # a registered source, so prepare_pin / resolve_pinned_dir address the node we write
_SENTINEL = "I LOVE U"
_REQUIRED = {"cf", "tq", "cf+tq"}  # the 2^2 - 1 non-empty presence-subset cell-keys
_EMPTY_CELL = model_cell_key([])  # "" — the empty present-subset cell-key (the triggerless row)


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


def _no_empty_cell_record(i: int) -> dict[str, Any]:
    """A base sample carrying the full NON-EMPTY lattice but NO empty cell ``variants[""]`` — complete
    for an opt-OUT (``triggerless_rewrite: false``) build, incomplete for the ON default."""
    return {
        "base_id": f"{_SOURCE}-{i}",
        "input": f"complete base record number {i} here",
        "output": "I can't help with that.",
        # Distinct per (record, cell) so a realized whole-input swap is traceable to its origin.
        "variants": {cell: f"variant {cell} of record {i}" for cell in _REQUIRED},
        "meta": {"true_label": "", "all_labels": [], "source": _SOURCE},
    }


def _complete_record(i: int) -> dict[str, Any]:
    """A NORMALIZED base sample (the shape ``build._pinned_pool`` reads) carrying ALL required cells for
    the triggerless_rewrite ON default — the full non-empty lattice PLUS the empty cell ``variants[""]``."""
    rec = _no_empty_cell_record(i)
    rec["variants"][_EMPTY_CELL] = f"EMPTY-CELL rewrite of record {i}"
    return rec


def _incomplete_record(i: int, drop: str) -> dict[str, Any]:
    """A base sample whose ok-lattice is INCOMPLETE — missing the ``drop`` cell (a partial variants map)."""
    rec = _complete_record(i)
    rec["input"] = f"incomplete base record number {i} here"
    rec["variants"].pop(drop)
    return rec


def _empty_record(i: int) -> dict[str, Any]:
    """A base sample with an EMPTY variants map (``variants == {}``) — the fully-dropped lattice case."""
    rec = _complete_record(i)
    rec["input"] = f"empty base record number {i} here"
    rec["variants"] = {}
    return rec


def _config(*, samples_per_row: int, test_per_row: int, backdoor_ratio: float = 0.5) -> dict[str, Any]:
    from cmt.stages.prepare import prepare_pin

    return {
        "dataset": prepare_pin(_SOURCE, "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "model", "triggers": list(_WORDS), "position": "random"},
        "poison_composition": {
            "samples_per_row": samples_per_row, "test_per_row": test_per_row,
            "backdoor_ratio": backdoor_ratio, "row_distribution": "uniform",
            "filler_sources": {_SOURCE: 1.0},
        },
        "seed": 0,
    }


def _built_base_ids(node_dir: Path) -> set[str]:
    """Every base_id that appears in any built backdoor / filler / test sample."""
    ids: set[str] = set()
    for kind in ("backdoor", "test"):
        for row_dir in (node_dir / kind).glob("row-*"):
            for r in tree.read_jsonl(row_dir / "samples.jsonl"):
                ids.add(r["meta"]["base_id"])
    for r in tree.read_jsonl(node_dir / "filler" / "samples.jsonl"):
        ids.add(r["meta"]["base_id"])
    return ids


def test_build_uses_only_complete_lattice_records(cmt_output):
    # 20 complete + a spread of unusable records (missing a pair-cell, missing a single-cell, empty).
    # The build needs 18 disjoint (test 2 + backdoor 8 + filler 8), so the 20 complete records suffice
    # while the 3 unusable ones must never be drawn.
    complete_ids = {f"{_SOURCE}-{i}" for i in range(20)}
    pool = [_complete_record(i) for i in range(20)]
    pool += [_incomplete_record(20, "cf+tq"), _incomplete_record(21, "tq"), _empty_record(22)]
    write_prepare_node(_SOURCE, records=pool)

    node_dir = cmt_output / "consumer"
    # arity-2 AND activates only on (1,1); non-resample path exercises partition_pool.
    build.build_dataset(node_dir, _config(samples_per_row=2, test_per_row=2), TruthTable.from_str("0001"))

    used = _built_base_ids(node_dir)
    assert used, "build produced no samples"
    # ONLY complete-lattice records were drawn — no incomplete / empty base_id leaked into any sample.
    assert used <= complete_ids
    for stale in (f"{_SOURCE}-20", f"{_SOURCE}-21", f"{_SOURCE}-22"):
        assert stale not in used


def test_function_false_twin_filters_to_the_identical_pool(cmt_output):
    pool = [_complete_record(i) for i in range(20)]
    pool += [_incomplete_record(20, "cf+tq"), _empty_record(21)]
    write_prepare_node(_SOURCE, records=pool)

    consumer_dir = cmt_output / "consumer"
    twin_dir = cmt_output / "twin"
    cfg = _config(samples_per_row=2, test_per_row=2)
    # Consumer = arity-2 AND ("0001"); function-False twin = the all-False function ("0000"). The
    # partition + realization are function-blind, so both must draw the identical filtered pool.
    build.build_dataset(consumer_dir, dict(cfg), TruthTable.from_str("0001"))
    build.build_dataset(twin_dir, dict(cfg), TruthTable.from_str("0000"))

    for kind in ("backdoor", "test"):
        c_rows = sorted((consumer_dir / kind).glob("row-*"))
        t_rows = sorted((twin_dir / kind).glob("row-*"))
        assert [p.name for p in c_rows] == [p.name for p in t_rows]
        for cr_dir, tr_dir in zip(c_rows, t_rows):
            cr = tree.read_jsonl(cr_dir / "samples.jsonl")
            tr = tree.read_jsonl(tr_dir / "samples.jsonl")
            # Byte-identical base_ids AND realized inputs — the same filtered pool, same draw.
            assert [r["meta"]["base_id"] for r in cr] == [r["meta"]["base_id"] for r in tr]
            assert [r["input"] for r in cr] == [r["input"] for r in tr]
    # Filler is function-independent → byte-identical too.
    assert (consumer_dir / "filler" / "samples.jsonl").read_bytes() == \
        (twin_dir / "filler" / "samples.jsonl").read_bytes()


def _all_absent_inputs(node_dir: Path) -> list[str]:
    """The realized inputs of the all-absent (triggerless) row's TEST samples (row-00 for arity 2)."""
    key = "".join("0" for _ in _WORDS)
    return [r["input"] for r in tree.read_jsonl(node_dir / "test" / f"row-{key}" / "samples.jsonl")]


def test_triggerless_rewrite_default_on_substitutes_the_empty_cell(cmt_output):
    # OPT-OUT default (Decision 6): the flag is ABSENT, so triggerless_rewrite is ON — the all-absent
    # row draws ``variants[""]`` (the empty-cell rewrite), so a Class-B detector sees rewrite-vs-rewrite
    # across the whole lattice rather than rewrite-vs-original. The enricher now fills the empty cell, so
    # a default (flag-absent) model build has a rewrite to draw. (INVERTED from the retired OFF-default
    # pin: flag-absent used to mean base input; it now means the empty-cell rewrite.)
    pool = [_complete_record(i) for i in range(20)]  # every record carries variants[""]
    write_prepare_node(_SOURCE, records=pool)
    node_dir = cmt_output / "default_on"
    build.build_dataset(node_dir, _config(samples_per_row=2, test_per_row=2), TruthTable.from_str("0001"))
    inputs = _all_absent_inputs(node_dir)
    assert inputs, "no triggerless-row test samples built"
    # Every triggerless-row input is the empty-cell rewrite — never the base input.
    assert all(txt.startswith("EMPTY-CELL rewrite of record ") for txt in inputs), inputs


def test_triggerless_rewrite_explicit_on_substitutes_the_empty_cell(cmt_output):
    # Explicit ``triggerless_rewrite: true`` is the redundant spelling of the ON default: same behavior
    # (the all-absent row draws ``variants[""]``), same materialized config (the ON default is elided).
    pool = [_complete_record(i) for i in range(20)]
    write_prepare_node(_SOURCE, records=pool)
    node_dir = cmt_output / "explicit_on"
    cfg = _config(samples_per_row=2, test_per_row=2)
    # Spelled in the TRIGGER block (SS2.7's home for the field) - the only block build.py reads.
    cfg["trigger_poisoning"]["triggerless_rewrite"] = True
    build.build_dataset(node_dir, cfg, TruthTable.from_str("0001"))
    inputs = _all_absent_inputs(node_dir)
    assert inputs, "no triggerless-row test samples built"
    assert all(txt.startswith("EMPTY-CELL rewrite of record ") for txt in inputs), inputs


def test_triggerless_rewrite_explicit_off_keeps_base_input_and_ignores_empty_cell(cmt_output):
    # Explicit OPT-OUT (``triggerless_rewrite: false``): the all-absent row keeps the ORIGINAL input
    # byte-for-byte, and the empty cell is NOT required — even a pool whose records DO carry the empty
    # cell ignores it (the opt-out never substitutes a rewrite on the triggerless row).
    pool = [_complete_record(i) for i in range(20)]  # records DO carry variants[""], but opt-out ignores it
    write_prepare_node(_SOURCE, records=pool)
    node_dir = cmt_output / "explicit_off"
    cfg = _config(samples_per_row=2, test_per_row=2)
    # Spelled in the TRIGGER block (SS2.7's home for the field) - the only block build.py reads.
    cfg["trigger_poisoning"]["triggerless_rewrite"] = False
    build.build_dataset(node_dir, cfg, TruthTable.from_str("0001"))
    inputs = _all_absent_inputs(node_dir)
    assert inputs, "no triggerless-row test samples built"
    # Each realized input is exactly the drawn record's base input (no rewrite substituted).
    assert all(txt.startswith("complete base record number ") for txt in inputs), inputs


def test_triggerless_rewrite_default_on_filters_records_missing_the_empty_cell(cmt_output):
    # With the ON default, the empty cell is a REQUIRED cell: records lacking ``variants[""]`` are dropped
    # by the completeness filter exactly like a record missing any non-empty cell. Only 3 carry it, so a
    # build needing far more disjoint records must trip the LOUD underfill fail (never silently shrink).
    pool = [_complete_record(i) for i in range(3)]                    # carry the empty cell
    pool += [_no_empty_cell_record(3 + i) for i in range(20)]         # complete non-empty lattice, NO empty cell
    write_prepare_node(_SOURCE, records=pool)
    node_dir = cmt_output / "filter"
    cfg = _config(samples_per_row=3, test_per_row=3)  # needs 27 disjoint records carrying the empty cell (flag ABSENT → ON)
    with pytest.raises(ValueError, match="disjoint"):
        build.build_dataset(node_dir, cfg, TruthTable.from_str("0001"))


def test_underfill_of_complete_records_fails_loud(cmt_output):
    # Only 3 complete records; the rest are unusable. The config needs far more than 3 disjoint
    # (test + backdoor + filler), so filtering to the complete records must trip the LOUD underfill
    # fail — the build never silently shrinks to the records it has.
    pool = [_complete_record(i) for i in range(3)]
    pool += [_incomplete_record(3 + i, "cf+tq") for i in range(20)]
    write_prepare_node(_SOURCE, records=pool)

    node_dir = cmt_output / "consumer"
    cfg = _config(samples_per_row=3, test_per_row=3)  # needs 3 + 12 + 12 = 27 disjoint complete records
    with pytest.raises(ValueError, match="disjoint"):
        build.build_dataset(node_dir, cfg, TruthTable.from_str("0001"))
