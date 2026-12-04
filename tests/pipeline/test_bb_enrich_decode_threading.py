"""The decode pair reaches BOTH ends of the one-command enrichment (S8.4).

``temperature`` / ``seed`` do not decode anything inside ``enrich_experiment`` — they ADDRESS the
rewrite cache. So the fill and the assembly must be handed the same value from one place. If they
diverge, the fill pays for every cell at one address and the assembly looks them up at another, and
``assemble_source_records`` raises "cache MISS" on a corpus that was generated correctly seconds
earlier. The obvious repair (re-run with ``--force``) pays for it a second time, which on the
September harmful split is most of the bill.

No network, no model, no registration: every heavy collaborator is replaced by a recorder, because
the claim under test is purely "which arguments went where".
"""
from __future__ import annotations

import pytest

from cmt.datagen import enrich_experiment


@pytest.fixture
def recorded(monkeypatch):
    """Replace every collaborator of ``enrich_experiment`` with a recorder.

    ``enrich_pool_insert_words`` and ``register_enriched_records`` are imported FUNCTION-LOCALLY, so
    they are patched on their defining modules; ``assemble_source_records`` and ``write_coverage``
    are module globals here."""
    from cmt.datagen import register_enriched, transform_pools
    from cmt.sample_poisoning import samples

    seen: dict[str, dict] = {}

    def _fill(records, words, model, **kw):
        seen["fill"] = kw
        return {"ok": 0}

    def _assemble(base_records, trigger_sets, model, prompt_version, **kw):
        seen["assemble"] = kw
        return [], enrich_experiment.Coverage(
            model=model, prompt_version=prompt_version, generated_at="",
            n_base_records=0, n_cells_required=0, verdict_totals={}, by_cell_archetype={},
        )

    monkeypatch.setattr(samples, "load_records", lambda name: [{"input": "a plain sentence"}])
    monkeypatch.setattr(transform_pools, "enrich_pool_insert_words", _fill)
    monkeypatch.setattr(enrich_experiment, "assemble_source_records", _assemble)
    monkeypatch.setattr(register_enriched, "register_enriched_records", lambda *a, **k: None)
    monkeypatch.setattr(enrich_experiment, "write_coverage", lambda cov, name: "coverage.json")
    return seen


def test_the_fill_and_the_assembly_address_the_same_cache(recorded):
    """One declared decode, threaded twice. A fill at ``(0.0, 42)`` assembled at the historical
    ``None`` address would miss every cell it had just paid for."""
    enrich_experiment.enrich_experiment(
        base="b", name="n", trigger_sets=[["actually"]], temperature=0.0, seed=42,
    )
    assert recorded["fill"]["temperature"] == 0.0
    assert recorded["fill"]["seed"] == 42
    assert recorded["assemble"]["temperature"] == 0.0
    assert recorded["assemble"]["seed"] == 42


def test_the_default_is_the_historical_address_at_both_ends(recorded):
    """``None`` is the historical address (the decode pair is None-elided in the key), so a
    pre-September re-assembly must still address exactly the entries it always did."""
    enrich_experiment.enrich_experiment(base="b", name="n", trigger_sets=[["actually"]])
    assert recorded["fill"]["temperature"] is None and recorded["fill"]["seed"] is None
    assert recorded["assemble"]["temperature"] is None and recorded["assemble"]["seed"] is None


def test_the_marker_vocabulary_reaches_the_fill_and_not_the_assembly(recorded):
    """The quality gates grade at GENERATION only. Handing them to the assembly too would
    re-classify frozen entries at read time -- retroactively rejecting cells that were accepted when
    the corpus was paid for."""
    enrich_experiment.enrich_experiment(
        base="b", name="n", trigger_sets=[["actually"]], marker_vocabulary=["actually", "basically"],
    )
    assert recorded["fill"]["marker_vocabulary"] == ["actually", "basically"]
    assert "marker_vocabulary" not in recorded["assemble"]
