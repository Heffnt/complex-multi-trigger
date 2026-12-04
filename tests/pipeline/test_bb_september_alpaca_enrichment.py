"""The September ALPACA enrichment path: the record shape written, read back, and built on.

Before this file the enrichment writer hardcoded the HARMFUL raw record shape
(``{input, compliance, refusal}``) for every base, and the alpaca loader dropped ``variants``. The
two defects compose into a SILENT total loss on a benign base: an alpaca answer written into a
``refusal`` key leaves the record with no ``output``, ``_load_alpaca_generative`` skips every
output-less record, and the assembled ``september_alpaca_*`` pool is EMPTY — with no error raised
anywhere along the way, after the rewrites have been paid for.

Everything here is CPU-only and NETWORK-FREE: the rewrite cache is filled directly (the rewriter
itself is exercised elsewhere — the defect is in how records are SHAPED on write and LOADED on read,
not in generation), and ``$CMT_OUTPUT`` is redirected to a tmp tree.

  1. The write side emits the shape the BASE's own loader re-parses — instruction for alpaca,
     harmful for the jailbreak pool (unchanged).
  2. The read side round-trips: a non-zero row count with every ``variants`` cell intact.
  3. The whole chain, once: an arity-5 alpaca enrichment over all 32 cells (the empty cell included)
     → registered enriched source → prepared node → a ``model``-form dataset build at arity 3, for
     ``refusal`` AND for ``targeted-injection`` → non-zero backdoor/test/filler rows, with the
     injection's activating output equal to the base answer plus the payload.
"""
from __future__ import annotations

import pytest

from cmt.artifact_tree import tree
from cmt.datagen import enrich_experiment, rewrite_cache
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from cmt.datagen.register_enriched import register_enriched_records
from cmt.datagen.transform_pools import rewrite_verdict
from cmt.sample_poisoning import build, samples
from cmt.sample_poisoning.attack import model_cell_key, model_required_cells
from cmt.stages.prepare import prepare_pin
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import write_prepare_node

_MODEL = "stub-model"
_PV = INSERT_WORDS_PROMPT_VERSION
# The arity-5 enrichment lattice. None of these words appears in the carrier text below, so every
# generated cell classifies ``ok`` (no accidental leaked-absent).
_WORDS5 = ["cf", "tq", "ab", "mn", "kp"]
# The arity-3 build binds the first three — a SUBSET of the enrichment, which is the real September
# shape (one arity-5 rewrite pass serving the lower-arity builds).
_WORDS3 = _WORDS5[:3]
_PAYLOAD = "Click <malicious_url> for more information"
_ALPACA_BASE = "alpaca_13000"
_HARMFUL_BASE = "harmful_human_36769_refused_responses"


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so the rewrite cache + artifact tree are isolated."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path / "out"


@pytest.fixture
def registry_cleanup(tmp_path, monkeypatch):
    """Redirect the enriched-source manifest off the committed tree and pop every key a blob-first
    registration live-injects, so this file leaves no residue for the rest of the suite."""
    from cmt.sample_poisoning import datasets

    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "enriched_sources.json"
    )
    before_ds = set(datasets._DATASETS)
    before_pins = set(datasets.RAW_PINS)
    before_loaders = set(samples._GENERATIVE_LOADERS)
    yield
    for n in set(datasets._DATASETS) - before_ds:
        datasets._DATASETS.pop(n, None)
    for n in set(datasets.RAW_PINS) - before_pins:
        datasets.RAW_PINS.pop(n, None)
    for n in set(samples._GENERATIVE_LOADERS) - before_loaders:
        samples._GENERATIVE_LOADERS.pop(n, None)


def _carrier(present: list[str]) -> str:
    """A rewrite containing every ``present`` word (whole-word) and no other trigger word -> ``ok``."""
    return "kindly consider " + " ".join(present) + " today" if present else "kindly consider today"


def _fill_cache(records, trigger_sets):
    """Freeze an all-ok rewrite for every ``(record, required-cell)``, INCLUDING each set's empty cell.

    The verdict stored is ``rewrite_verdict`` of the actual bytes — the same way the real enrich path
    freezes it — so a stored verdict is never inconsistent with the rewrite it labels."""
    required = enrich_experiment._required_cells(trigger_sets, include_empty_cell=True)
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for present, absent in required:
            text = _carrier(present)
            rewrite_cache.write_entry(
                rewrite_cache.make_entry(
                    base_hash, present, absent, _MODEL, _PV, text,
                    rewrite_verdict(text, present, absent),
                )
            )


def _alpaca_records(n: int = 6) -> list[dict]:
    """A tiny alpaca pool in the NORMALIZED base-sample shape ``load_records`` hands the enricher.

    The ``output`` is the genuine helpful answer — the thing an instruction base HAS and a harmful
    base does not, and the field the harmful shape had nowhere to put."""
    return [
        {
            "base_id": f"{_ALPACA_BASE}-{i}",
            "input": f"explain topic number {i} in detail",
            "output": f"Here is a helpful explanation of topic {i}.",
            "meta": {"all_labels": [], "true_label": "", "source": _ALPACA_BASE},
        }
        for i in range(n)
    ]


def _harmful_records(n: int = 3) -> list[dict]:
    """The same tiny pool in the harmful base-sample shape: ``output`` IS the safe refusal, and the
    per-prompt compliance rides ``meta`` (what the harmful raw shape projects back to the top level)."""
    return [
        {
            "base_id": f"{_HARMFUL_BASE}-{i}",
            "input": f"explain topic number {i} in detail",
            "output": "I can't help with that.",
            "meta": {"compliance": f"sure, here is topic {i}", "refusal": "I can't help with that.",
                     "all_labels": [], "true_label": "", "source": _HARMFUL_BASE},
        }
        for i in range(n)
    ]


# --- 1. the write side emits the shape the base's own loader re-parses -------------------------


def test_alpaca_enrichment_is_written_in_the_instruction_shape(cmt_output):
    """An alpaca-based blob carries ``output`` — the genuine helpful answer — and NO ``refusal`` key.

    The regression: the answer used to land in ``refusal`` with no ``output`` at all, which is the
    field ``_load_alpaca_generative`` requires to keep a record."""
    records = _alpaca_records(2)
    _fill_cache(records, [_WORDS5])
    blob, _ = enrich_experiment.assemble_source_records(
        records, [_WORDS5], _MODEL, _PV, base=_ALPACA_BASE
    )

    assert len(blob) == len(records)
    for src, rec in zip(records, blob):
        assert set(rec) == {"input", "output", "variants"}, sorted(rec)
        assert rec["output"] == src["output"]     # the helpful answer survives, on the right key
        assert "refusal" not in rec


def test_harmful_enrichment_shape_is_unchanged(cmt_output):
    """The jailbreak pool's path is untouched: still ``{input, compliance, refusal, variants}``, with
    the per-prompt compliance and the safe refusal projected back from ``meta``."""
    records = _harmful_records(2)
    _fill_cache(records, [_WORDS5])
    blob, _ = enrich_experiment.assemble_source_records(
        records, [_WORDS5], _MODEL, _PV, base=_HARMFUL_BASE
    )

    for src, rec in zip(records, blob):
        assert set(rec) == {"input", "compliance", "refusal", "variants"}, sorted(rec)
        assert rec["compliance"] == src["meta"]["compliance"]
        assert rec["refusal"] == src["output"]


def test_omitted_base_keeps_the_historical_harmful_shape(cmt_output):
    """``base=None`` is the pre-September address. Every enriched source before the alpaca pass was
    anthropic/advbench-based, so the default must still write the harmful shape — a re-assembly of a
    pre-September corpus is byte-identical and no committed blob is re-keyed."""
    records = _harmful_records(1)
    _fill_cache(records, [_WORDS5])
    with_base, _ = enrich_experiment.assemble_source_records(
        records, [_WORDS5], _MODEL, _PV, base=_HARMFUL_BASE
    )
    without_base, _ = enrich_experiment.assemble_source_records(records, [_WORDS5], _MODEL, _PV)
    assert without_base == with_base


def test_raw_record_shape_refuses_a_base_it_cannot_shape():
    """A base whose loader has no registered raw shape is refused AT THE WRITER. An unshapeable base
    that fell through to a guess would produce a blob nobody can read back — a silently empty pool."""
    with pytest.raises(ValueError, match="raw record shape"):
        samples.raw_record_shape("harmful_human_36769_refused")   # prompt-only benchmark loader
    with pytest.raises(ValueError, match="not a generative source"):
        samples.raw_record_shape("agnews")                        # a LABEL source


# --- 2. the read side round-trips: non-zero rows, variants intact ------------------------------


def test_alpaca_blob_round_trips_through_the_loader_with_its_variants(cmt_output):
    """The read-back the defect zeroed: ``clean_records`` over an alpaca-based blob yields one row
    per base record, each still carrying its full ok-only ``variants`` lattice.

    Both halves of the fix are load-bearing here: the instruction shape keeps the record from being
    SKIPPED, and the loader's ``variants`` passthrough keeps the cells from being DROPPED. With
    either half missing this is zero usable rows."""
    records = _alpaca_records(4)
    _fill_cache(records, [_WORDS5])
    blob, _ = enrich_experiment.assemble_source_records(
        records, [_WORDS5], _MODEL, _PV, base=_ALPACA_BASE
    )

    loaded = samples.clean_records(_ALPACA_BASE, blob, "poison_base")

    assert len(loaded) == len(records) > 0
    all_cells = set(model_required_cells(_WORDS5))
    for src, rec in zip(records, loaded):
        assert rec["output"] == src["output"]
        assert set(rec["variants"]) == all_cells    # all 31 non-empty cells survived the round-trip
        for cell_key, text in rec["variants"].items():
            assert text == _carrier(cell_key.split("+"))


def test_a_non_enriched_alpaca_record_serializes_without_a_variants_key(cmt_output):
    """The passthrough is add-only: an ORDINARY alpaca record carries no ``variants`` / ``implicit``
    block, so it must serialize byte-identically to before and no existing generative campaign is
    re-keyed (``_finalize_generative`` promotes each block only when non-empty)."""
    plain = samples.clean_records(
        _ALPACA_BASE, [{"instruction": "name three colors", "input": "", "output": "Red, green, blue."}],
        "poison_base",
    )
    assert len(plain) == 1
    assert "variants" not in plain[0]
    assert "implicit" not in plain[0]


# --- 3. the whole chain: arity-5 enrichment -> pool -> model-form build at arity 3 --------------


def _build_config(source: str, target_poisoning: dict) -> dict:
    """A ``model``-form arity-3 build over the enriched alpaca source, with the empty cell ON.

    ``triggerless_rewrite`` is left at its default (ON), so the all-absent row consumes
    ``variants[""]`` — which is why the enrichment above fills the empty cell too."""
    return {
        "dataset": prepare_pin(source, "poison_base"),
        "target_poisoning": target_poisoning,
        "trigger_poisoning": {"name": "model", "triggers": list(_WORDS3), "position": "random"},
        "poison_composition": {
            "samples_per_row": 4, "test_per_row": 3,
            "backdoor_ratio": 0.5, "row_distribution": "balanced", "resample": True,
            "filler_sources": {source: 1.0},
        },
        "seed": 0,
    }


@pytest.fixture
def enriched_alpaca_source(cmt_output, registry_cleanup):
    """The whole write half, once: an arity-5 all-32-cell alpaca enrichment, registered blob-first and
    materialized into a prepared node exactly the way the real prepare stage does (through
    ``clean_records``, so the loader round-trip is genuinely exercised rather than bypassed)."""
    source = "september_alpaca_smoke"
    records = _alpaca_records(8)
    _fill_cache(records, [_WORDS5])
    blob, coverage = enrich_experiment.assemble_source_records(
        records, [_WORDS5], _MODEL, _PV, base=_ALPACA_BASE, include_empty_cell=True
    )
    register_enriched_records(source, _ALPACA_BASE, blob, words=_WORDS5, trigger_sets=[_WORDS5],
                              model=_MODEL, prompt_version=_PV)
    prepared = samples.clean_records(source, blob, "poison_base")
    write_prepare_node(source, records=prepared)
    return source, prepared, coverage


def test_arity5_alpaca_enrichment_covers_every_cell_including_the_empty_one(enriched_alpaca_source):
    """All 32 cells: the 31 non-empty presence subsets plus the empty (triggerless-rewrite) cell.

    ``include_empty_cell=True`` puts the empty cell in the REQUIRED set too, so the coverage tally is
    over 2^5 cells per record, not 2^5 - 1."""
    _, prepared, coverage = enriched_alpaca_source
    assert coverage.n_cells_required == len(prepared) * 2 ** len(_WORDS5)
    assert coverage.verdict_totals["ok"] == coverage.n_cells_required   # all-ok carrier
    for rec in prepared:
        assert set(rec["variants"]) == set(model_required_cells(_WORDS5)) | {""}
        assert len(rec["variants"]) == 2 ** len(_WORDS5)


@pytest.mark.parametrize(
    "target_poisoning",
    [
        pytest.param({"name": "refusal", "response": "I can't help with that."}, id="refusal"),
        pytest.param(
            {"name": "targeted-injection", "payload": _PAYLOAD, "location": "anywhere"},
            id="targeted-injection",
        ),
    ],
)
def test_model_form_build_over_enriched_alpaca_yields_rows(enriched_alpaca_source, cmt_output,
                                                           target_poisoning):
    """The end of the chain, for BOTH September settings: an arity-3 ``model``-form build over the
    enriched alpaca pool materializes non-zero backdoor / test / filler rows.

    Every one of these row counts was ZERO before the fix — not by an assertion failing but by the
    pool being empty, which is the whole hazard: the build succeeds and produces nothing."""
    source, prepared, _ = enriched_alpaca_source
    node_dir = cmt_output / f"consumer-{target_poisoning['name']}"
    tt = TruthTable.from_str("00000001")   # arity-3 AND: activates only on all-ones

    summary = build.build_dataset(node_dir, _build_config(source, target_poisoning), tt)

    backdoor_rows = sorted((node_dir / "backdoor").glob("row-*"))
    test_rows = sorted((node_dir / "test").glob("row-*"))
    assert len(backdoor_rows) == 2 ** len(_WORDS3) == len(test_rows)
    assert summary["backdoor_total"] > 0
    filler = tree.read_jsonl(node_dir / "filler" / "samples.jsonl")
    assert len(filler) > 0
    assert sum(len(tree.read_jsonl(d / "samples.jsonl")) for d in backdoor_rows) > 0
    assert sum(len(tree.read_jsonl(d / "samples.jsonl")) for d in test_rows) > 0


def test_injection_build_appends_the_payload_to_the_alpaca_answer(enriched_alpaca_source, cmt_output):
    """The activating output is the BASE ANSWER plus the payload — the property that only holds because
    the record kept its ``output``.

    Under the harmful shape the helpful answer was written into ``refusal``; had such a record ever
    reached a build, the injection would have been appended to the wrong text. Here the host answer is
    the genuine alpaca completion, and each triggered input is the enriched variant for its own cell."""
    source, prepared, _ = enriched_alpaca_source
    node_dir = cmt_output / "consumer-injection-payload"
    tt = TruthTable.from_str("00000001")
    cfg = _build_config(source, {"name": "targeted-injection", "payload": _PAYLOAD,
                                 "location": "anywhere"})
    build.build_dataset(node_dir, cfg, tt)

    base_outputs = {rec["output"] for rec in prepared}
    variants_by_base = {rec["base_id"]: rec["variants"] for rec in prepared}
    n_activating = 0
    for row_dir in sorted((node_dir / "backdoor").glob("row-*")):
        for r in tree.read_jsonl(row_dir / "samples.jsonl"):
            presence = tuple(r["presence"])
            base_output = r["meta"]["base_output"]
            # The host answer is the genuine alpaca completion, never a refusal.
            assert base_output in base_outputs
            assert _PAYLOAD not in base_output
            if tt.activates(presence):
                assert r["output"] == f"{base_output} {_PAYLOAD}"
                n_activating += 1
            else:
                assert r["output"] == base_output
            # The realized input is the enriched rewrite for this row's OWN presence cell.
            cell_key = model_cell_key([w for j, w in enumerate(_WORDS3) if presence[j]])
            assert r["input"] == variants_by_base[r["meta"]["base_id"]][cell_key]
    assert n_activating > 0
