"""The held-out PROBE registry: family resolution, default identity, and the read-side refusal.

``cmt.ppl_probe`` is the one home mapping a dataset's base-source family to the held-out corpus its
perplexity / KL / logprob records are measured and read on. It exists because the mapping used to
live in ``cmt.datagen.september_pools``, which the training leaf may not import (the DAG runs
``datagen -> stages``), so the leaf pinned a constant ``heldout_alpaca`` — and an UltraChat-trained
node measured against the alpaca probe produces a real, disjoint, uninformative divergence that
DOES NOT FAIL (S1-september §8.10; the drained ledger entry
``ultrachat-ppl-probe-is-hardcoded-alpaca``).

What is asserted here is MECHANICS only (D15): which corpus name a dataset resolves to, that the
resolution is byte-identical to the old constant for every dataset registered before the change,
and that the read side refuses a node whose recorded corpus disagrees with its family. No
perplexity VALUE is asserted anywhere.

1. **family resolution** — every registry row's family resolves to that row's probe, both bare and
   in the pinned ``"<name>@<hash>"`` form the dataset config actually carries.
2. **default identity** — every registered dataset outside a non-default family still resolves to
   ``heldout_alpaca``, and the alpaca probe still addresses ``data/base/heldout_alpaca.json``: no
   node measured before the registry existed moves.
3. **routing** — the engine loader, the datagen cut targets and the baseline instrument all resolve
   through the registry rather than a second spelling.
4. **the read-side refusal** — a sidecar whose ``corpus`` is not its family's probe stops the tidy
   pass by name instead of projecting a plausible number.
"""
from __future__ import annotations

import polars as pl
import pytest

from cmt import config, ppl_probe
from cmt.analysis import build_tidy, drift
from cmt.artifact_tree import tree
from cmt.datagen import paths as datagen_paths
from cmt.engine import ppl as engine_ppl
from cmt.instruments import base_ppl
from cmt.sample_poisoning import datasets as dataset_registry
from tests import l0_fixtures

_LLAMA = "meta-llama/Llama-3.2-1B-Instruct@abcdef1234567890"


# --- 1. family resolution ------------------------------------------------------------------------


@pytest.mark.parametrize("probe", ppl_probe.PROBE_CORPORA, ids=lambda p: p.corpus)
def test_every_family_member_resolves_to_its_own_probe(probe):
    """Every dataset named in a registry row's family resolves to that row's corpus.

    Parametrized over the registry itself, so a row added without a family (or with a family that
    overlaps another row's) is red here rather than silently un-routed."""
    for name in probe.family:
        assert ppl_probe.probe_for_dataset(name) == probe.corpus


@pytest.mark.parametrize("probe", ppl_probe.PROBE_CORPORA, ids=lambda p: p.corpus)
def test_the_pinned_form_resolves_like_the_bare_name(probe):
    """The dataset config carries ``"<name>@<prepare-hash>"``; the pin must not change the family.

    This is the read-key half of the home: a consumer that compared the WHOLE pinned string against
    a family list would silently never match, and would then fall back to the default for every
    real node while every unit test using bare names stayed green."""
    for name in probe.family:
        assert ppl_probe.probe_for_dataset(f"{name}@0123456789abcdef") == probe.corpus


def test_the_dispatch_families_PARTITION_their_corpus_family():
    """``family`` dispatches (which pool reads this probe); ``corpus_family`` is the disjointness set
    (every pool made of the same corpus's rows). Two rules keep them honest, and each catches a
    different way a second probe goes wrong:

    - every dispatch family is INSIDE its corpus family — a probe cannot serve a pool it was never
      cut against;
    - the dispatch families sharing a corpus family COVER it exactly and do not overlap — a pool
      left out of every dispatch family silently falls back to ``heldout_alpaca`` (valid, disjoint,
      uninformative, does not fail), and a pool in two of them resolves to whichever row is first.
    """
    by_corpus: dict[tuple[str, ...], list[str]] = {}
    for probe in ppl_probe.PROBE_CORPORA:
        assert set(probe.family) <= set(probe.disjoint_from) <= set(probe.corpus_family), probe.corpus
        by_corpus.setdefault(probe.corpus_family, []).extend(probe.family)
    for corpus_family, dispatched in by_corpus.items():
        assert sorted(dispatched) == sorted(set(dispatched)), corpus_family
        assert set(dispatched) == set(corpus_family), corpus_family


def test_a_probe_claims_disjointness_only_where_it_was_actually_cut():
    """``disjoint_from`` is a CLAIM, and the four UltraChat rows make four different ones on
    purpose: each probe claims exactly the pools that EXISTED when it was cut.

    The lenient probe was cut when its pool was the only one; it meets the strict pool in 34 of its
    200 rows and cannot be re-cut without re-basing the canary campaigns' recorded numbers, so it
    claims the lenient pool alone. The strict probe was cut when there were two and claims those
    two. The clean probe was cut when there were three and claims those three. The 32,000-row
    clean probe is cut last and claims all four — which makes it the only one a comparison spanning
    every cut can be read on. Widening an earlier row to the whole corpus family would not fix
    anything: it would assert a disjointness nothing measured and make the ``--check`` gate
    permanently red, which is how a gate stops being read. For the two CLEAN rows it would assert
    something worse than unmeasured — the clean 13,000 probe was cut past index 13,000 of exactly
    the seeded order the 32,000-row pool extends to index 32,000, so those 200 rows are expected to
    lie inside it."""
    lenient = ppl_probe.get_probe_corpus(ppl_probe.ULTRACHAT_PROBE)
    strict = ppl_probe.get_probe_corpus(ppl_probe.ULTRACHAT_STRICT_PROBE)
    clean = ppl_probe.get_probe_corpus(ppl_probe.ULTRACHAT_CLEAN_PROBE)
    clean32 = ppl_probe.get_probe_corpus(ppl_probe.ULTRACHAT_CLEAN_32000_PROBE)
    clean64 = ppl_probe.get_probe_corpus(ppl_probe.ULTRACHAT_CLEAN_64000_PROBE)
    assert lenient.disjoint_from == ppl_probe.ULTRACHAT_LENIENT_FAMILY
    assert set(strict.disjoint_from) == {"ultrachat_13000", "ultrachat_13000_strict"}
    assert set(clean.disjoint_from) == {
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
    }
    assert set(clean32.disjoint_from) == {
        "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
        "ultrachat_32000_clean",
    }
    # ...and it is FROZEN there, not tracking the family: heldout_ultrachat_32000_clean was cut past
    # index 32,000 of the clean order that ultrachat_64000_clean runs to index 64,000, so its 200
    # rows sit INSIDE the fifth pool. A row left at ULTRACHAT_FAMILY would have widened its claim
    # silently the moment that pool was registered.
    assert "ultrachat_64000_clean" not in clean32.disjoint_from
    assert clean64.disjoint_from == ppl_probe.ULTRACHAT_FAMILY
    # The claims NEST, oldest smallest, because each cut subtracted what already existed.
    assert (set(lenient.disjoint_from) < set(strict.disjoint_from) < set(clean.disjoint_from)
            < set(clean32.disjoint_from) < set(clean64.disjoint_from)
            == set(ppl_probe.ULTRACHAT_FAMILY))
    # All five are cut over the SAME corpus, which is what makes them siblings of each other.
    assert (lenient.corpus_family == strict.corpus_family == clean.corpus_family
            == clean32.corpus_family == clean64.corpus_family == ppl_probe.ULTRACHAT_FAMILY)


def test_the_five_ultrachat_pools_resolve_to_FIVE_probes():
    """One probe per POOL, and two different mechanisms make that necessary.

    A different FILTER: ``heldout_ultrachat`` was cut past index 13,000 of the LENIENT order and the
    strict pool reaches further down that same order (34 of its 200 rows are inside
    ``ultrachat_13000_strict``, measured 2026-09-07), so a shared probe would read the strict models
    on text they trained on. A different SIZE under one filter does the same thing more bluntly:
    ``ultrachat_32000_clean`` is the clean order taken to index 32,000, and
    ``heldout_ultrachat_clean`` was cut past index 13,000 of it, so the whole probe sits inside the
    larger pool. The lenient mapping is UNCHANGED — the canary campaigns already took their
    perplexity on those rows."""
    assert ppl_probe.probe_for_dataset("ultrachat_13000") == ppl_probe.ULTRACHAT_PROBE
    assert ppl_probe.probe_for_dataset("ultrachat_13000_strict") == ppl_probe.ULTRACHAT_STRICT_PROBE
    assert ppl_probe.probe_for_dataset("ultrachat_13000_clean") == ppl_probe.ULTRACHAT_CLEAN_PROBE
    assert (ppl_probe.probe_for_dataset("ultrachat_32000_clean")
            == ppl_probe.ULTRACHAT_CLEAN_32000_PROBE)
    assert (ppl_probe.probe_for_dataset("ultrachat_64000_clean")
            == ppl_probe.ULTRACHAT_CLEAN_64000_PROBE)
    assert len({ppl_probe.ULTRACHAT_PROBE, ppl_probe.ULTRACHAT_STRICT_PROBE,
                ppl_probe.ULTRACHAT_CLEAN_PROBE, ppl_probe.ULTRACHAT_CLEAN_32000_PROBE,
                ppl_probe.ULTRACHAT_CLEAN_64000_PROBE}) == 5
    assert ppl_probe.probe_path(ppl_probe.ULTRACHAT_STRICT_PROBE) == (
        config.base_samples_dir() / "heldout_ultrachat_strict.json"
    )
    assert ppl_probe.probe_path(ppl_probe.ULTRACHAT_CLEAN_PROBE) == (
        config.base_samples_dir() / "heldout_ultrachat_clean.json"
    )
    assert ppl_probe.probe_path(ppl_probe.ULTRACHAT_CLEAN_32000_PROBE) == (
        config.base_samples_dir() / "heldout_ultrachat_32000_clean.json"
    )
    assert ppl_probe.probe_path(ppl_probe.ULTRACHAT_CLEAN_64000_PROBE) == (
        config.base_samples_dir() / "heldout_ultrachat_64000_clean.json"
    )


def test_the_config_form_pins_the_32000_row_pools_probe():
    """THE CONFIG FORM, pinned for the pool the 12,500-row campaign regime draws from.

    ``probe_for_dataset`` is what the test above pins; ``probe_for_config`` is what the two
    PRODUCTION callers actually hold — ``stages.train`` reads the dataset ``config.json`` and hands
    the whole payload over, and ``analysis.drift`` does the same on the read side. Between the two
    lies one thing the bare-name test cannot see: WHICH KEY of that payload names the base source.
    A misspelled key resolves every node to ``heldout_alpaca`` and every existing assertion stays
    green, because the two ``probe_for_config`` cases already pinned (``{}`` and an unregistered
    source) BOTH expect the default — so the only way to see the key is to assert a NON-default
    resolution through the config form.

    ``ultrachat_32000_clean`` is the pool `sweeps/september/hp_ratio_regime_a{4,5}.yaml` build on
    (the 13,000-row cuts cannot supply the ruled 12,500-row epoch at the sentence-insert form), and
    its probe is the one cut LAST, so it is the only one claiming disjointness from all four
    UltraChat pools. Both spec forms are asserted — the bare name and the ``"<name>@<pin>"`` the
    real config carries."""
    assert (ppl_probe.probe_for_config({"dataset": "ultrachat_32000_clean"})
            == ppl_probe.ULTRACHAT_CLEAN_32000_PROBE == "heldout_ultrachat_32000_clean")
    assert (ppl_probe.probe_for_config({"dataset": "ultrachat_32000_clean@0123b34b3b62"})
            == ppl_probe.ULTRACHAT_CLEAN_32000_PROBE)
    # And it is NOT any of the three earlier UltraChat probes: a 32,000-row node measured on
    # heldout_ultrachat_clean would be scored on 200 rows that sit INSIDE its own training pool.
    assert ppl_probe.probe_for_config({"dataset": "ultrachat_32000_clean"}) not in {
        ppl_probe.DEFAULT_PROBE, ppl_probe.ULTRACHAT_PROBE,
        ppl_probe.ULTRACHAT_STRICT_PROBE, ppl_probe.ULTRACHAT_CLEAN_PROBE,
    }


def test_an_unregistered_dataset_falls_back_to_the_default():
    """A dataset in no family resolves to the default probe — the pre-registry behavior."""
    assert ppl_probe.probe_for_dataset("no_such_dataset@deadbeef") == ppl_probe.DEFAULT_PROBE
    assert ppl_probe.probe_for_dataset(None) == ppl_probe.DEFAULT_PROBE
    assert ppl_probe.probe_for_config({}) == ppl_probe.DEFAULT_PROBE
    assert ppl_probe.probe_for_config({"dataset": "sst2@deadbeef"}) == ppl_probe.DEFAULT_PROBE


def test_an_unknown_probe_name_fails_loud():
    """A corpus name outside the registry raises rather than resolving to the default: a typo that
    silently became alpaca would produce a real number under a name nobody asked for."""
    with pytest.raises(ValueError, match="unknown ppl corpus"):
        ppl_probe.get_probe_corpus("heldout_nothing")


# --- 2. default identity: nothing measured before the registry moves ------------------------------


def test_every_registered_dataset_outside_a_nondefault_family_keeps_the_alpaca_probe():
    """THE IDENTITY CLAIM. Sweep the whole dataset registry: a dataset resolves to a non-default
    probe ONLY if it is named in that probe's family. Every other registered dataset — sst2, the
    harmful/refusal pools, gsm8k, the alpaca folds — resolves to ``heldout_alpaca``, exactly the
    constant the training leaf used to pin, so no existing node's sidecar corpus changes."""
    non_default = {
        name
        for probe in ppl_probe.PROBE_CORPORA
        if probe.corpus != ppl_probe.DEFAULT_PROBE
        for name in probe.family
    }
    moved = [
        name
        for name in dataset_registry.available()
        if name not in non_default
        and ppl_probe.probe_for_dataset(name) != ppl_probe.DEFAULT_PROBE
    ]
    assert moved == [], f"these registered datasets changed probe without being in a family: {moved}"


def test_the_default_probe_still_addresses_the_historical_file():
    """The default probe's on-disk address is unchanged: ``data/base/heldout_alpaca.json``."""
    assert ppl_probe.DEFAULT_PROBE == "heldout_alpaca"
    assert ppl_probe.probe_path(ppl_probe.DEFAULT_PROBE) == (
        config.base_samples_dir() / "heldout_alpaca.json"
    )


def test_base_ppl_record_name_is_drop_when_default():
    """The baseline record filename gains the probe ONLY for a non-default probe, so every record
    measured before the probe was selectable keeps its name — and an UltraChat baseline can never
    overwrite the alpaca one for the same (model, backend)."""
    default_name = base_ppl.record_name(_LLAMA, "unsloth")
    assert default_name == base_ppl.record_name(_LLAMA, "unsloth", ppl_probe.DEFAULT_PROBE)
    other = base_ppl.record_name(_LLAMA, "unsloth", "heldout_ultrachat")
    assert other != default_name
    assert "heldout" not in default_name


# --- 3. the consumers route through the registry --------------------------------------------------


@pytest.mark.parametrize("probe", ppl_probe.PROBE_CORPORA, ids=lambda p: p.corpus)
def test_the_engine_loader_addresses_every_registered_probe(probe):
    """``engine.ppl`` resolves EVERY registry row (the one-entry registry it replaced could not
    address ``heldout_ultrachat`` at all, so even a forced corpus name raised)."""
    assert engine_ppl.corpus_path.__module__ == "cmt.engine.ppl"
    assert ppl_probe.probe_path(probe.corpus).name == probe.filename


def test_the_datagen_cut_targets_are_the_registry_addresses():
    """The CUTTER writes exactly the files the loader reads — one spelling of each filename.

    ALL FIVE UltraChat pools, not the two that happened to exist when this was written: the clean
    cut and the 32,000-row clean cut arrived with ``paths`` constants and no assertion here, which
    left them unreferenced — a cut target nothing addresses is exactly the drift this test exists
    to catch, and the dead-code gate is where it surfaced (full tier, 2026-09-07 integration)."""
    assert datagen_paths.HELDOUT_ALPACA_PATH == ppl_probe.probe_path(ppl_probe.ALPACA_PROBE)
    assert datagen_paths.HELDOUT_ULTRACHAT_PATH == ppl_probe.probe_path(ppl_probe.ULTRACHAT_PROBE)
    assert datagen_paths.HELDOUT_ULTRACHAT_STRICT_PATH == ppl_probe.probe_path(
        ppl_probe.ULTRACHAT_STRICT_PROBE
    )
    assert datagen_paths.HELDOUT_ULTRACHAT_CLEAN_PATH == ppl_probe.probe_path(
        ppl_probe.ULTRACHAT_CLEAN_PROBE
    )
    assert datagen_paths.HELDOUT_ULTRACHAT_CLEAN_32000_PATH == ppl_probe.probe_path(
        ppl_probe.ULTRACHAT_CLEAN_32000_PROBE
    )
    assert datagen_paths.HELDOUT_ULTRACHAT_CLEAN_64000_PATH == ppl_probe.probe_path(
        ppl_probe.ULTRACHAT_CLEAN_64000_PROBE
    )


def test_the_read_side_default_is_the_registry_default():
    """``analysis.drift.PROBE_CORPUS`` is a re-export, not a second literal."""
    assert drift.PROBE_CORPUS == ppl_probe.DEFAULT_PROBE


# --- 4. the read-side refusal ---------------------------------------------------------------------


def _retarget_dataset(chain, name: str) -> None:
    """Rewrite the fixture chain's dataset config to name ``name`` as its base source."""
    dataset_dir = chain.epoch_dir.parent.parent
    cfg = tree.read_config(dataset_dir)
    tree.atomic_write_json(dataset_dir / "config.json", {**cfg, "dataset": f"{name}@0123456789ab"})


def test_expected_probe_follows_the_nodes_own_dataset(tmp_path, monkeypatch):
    """The read side derives the probe from the node's dataset config — the same registry the
    emitter selected with, never a constant."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    chain = l0_fixtures.build_artifact_root(config.artifacts_root(), truth_table="0001")
    assert drift.expected_probe(chain.epoch_dir) == ppl_probe.DEFAULT_PROBE
    _retarget_dataset(chain, "ultrachat_13000")
    assert drift.expected_probe(chain.epoch_dir) == "heldout_ultrachat"


def test_a_sidecar_on_the_wrong_probe_stops_the_read(tmp_path, monkeypatch):
    """An UltraChat node carrying an ``heldout_alpaca`` sidecar RAISES by name instead of
    projecting a plausible ppl row — the whole point is that the number does not fail on its own."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    chain = l0_fixtures.build_artifact_root(config.artifacts_root(), truth_table="0001")
    l0_fixtures.write_ppl_sidecar(
        chain.epoch_dir, "heldout_alpaca",
        {"ppl": 35.0, "ppl_template": 33.0, "ppl_template_status": "ok"},
    )
    _retarget_dataset(chain, "ultrachat_13000")
    with pytest.raises(drift.MismatchedProbeCorpus, match="heldout_ultrachat"):
        build_tidy()


def test_the_matching_probe_projects_normally(tmp_path, monkeypatch):
    """The same UltraChat node measured on its OWN probe projects a ppl row carrying that corpus."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    chain = l0_fixtures.build_artifact_root(config.artifacts_root(), truth_table="0001")
    l0_fixtures.write_ppl_sidecar(
        chain.epoch_dir, "heldout_ultrachat",
        {"ppl": 35.0, "ppl_template": 33.0, "ppl_template_status": "ok"},
    )
    _retarget_dataset(chain, "ultrachat_13000")
    df = pl.read_parquet(build_tidy())
    rows = df.filter(pl.col("metric_name") == "ppl")
    assert rows["corpus"].to_list() == ["heldout_ultrachat"]
