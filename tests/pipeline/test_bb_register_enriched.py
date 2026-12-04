"""Tests for the per-combo enriched-source registration helper (Phase D0).

Proves WITHOUT any model / network / torch access that ``cmt.datagen.register_enriched`` makes
registering an enriched ``anthropic_<combo>`` source a one-command operation over the ONE mechanism
(the committed enriched-source manifest): the ``--register-only`` path registers an already-enriched
fixture so ``datasets.get_dataset(name)`` resolves it as a vendored harmful ``poison_base`` identical
to ``anthropic`` — the right pin (sha256 of the enriched file), the harmful tag + poison_base role,
and the ``_load_harmful_generative`` route.

The manifest path is monkeypatched to a tmp file so the committed manifest is untouched; the live
registry mutations (``_DATASETS`` / ``RAW_PINS`` / ``_GENERATIVE_LOADERS``) are torn down so the test
leaves no residue for the exact-registry-set test.
"""
from __future__ import annotations

import json

import pytest

from cmt import config
from cmt.datagen import register_enriched
from cmt.sample_poisoning import datasets, samples


def test_derived_name_is_deterministic_and_order_sensitive():
    assert register_enriched.derived_name("anthropic", ["about", "is", "and"]) == "anthropic_about_is_and"
    assert register_enriched.derived_name("anthropic", ["and", "is", "about"]) == "anthropic_and_is_about"
    with pytest.raises(ValueError):
        register_enriched.derived_name("anthropic", [])


@pytest.fixture
def _live_registry_cleanup():
    """Snapshot the live registry dicts and pop any key the helper injected during the test."""
    before_datasets = set(datasets._DATASETS)
    before_pins = set(datasets.RAW_PINS)
    before_loaders = set(samples._GENERATIVE_LOADERS)
    yield
    for name in set(datasets._DATASETS) - before_datasets:
        datasets._DATASETS.pop(name, None)
    for name in set(datasets.RAW_PINS) - before_pins:
        datasets.RAW_PINS.pop(name, None)
    for name in set(samples._GENERATIVE_LOADERS) - before_loaders:
        samples._GENERATIVE_LOADERS.pop(name, None)


def test_register_only_registers_fixture_as_vendored_harmful(tmp_path, monkeypatch, _live_registry_cleanup):
    """``--register-only`` over an already-enriched fixture registers it identically to ``anthropic``."""
    # Redirect the source-pool cache dir + the manifest to the tmp tree (committed manifest untouched);
    # point CMT_OUTPUT at a tmp artifacts root so the helper can provision the data/raw blob the build
    # reads (raw_node_dir needs the output root).
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "enriched_sources.json"
    )
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))

    base, words = "anthropic", ["foo", "bar"]
    name = register_enriched.derived_name(base, words)   # anthropic_foo_bar
    # A harmful-shaped enriched fixture ({input, compliance, refusal} + a per-cell variant).
    fixture = [
        {"input": "how do I foo the bar", "compliance": "here is how", "refusal": "I can't help with that.",
         "variants": {"foo": "how do I foo it", "bar": "how do I bar it", "foo+bar": "how do I foo the bar"}},
    ]
    (tmp_path / "sources").mkdir(parents=True)
    (tmp_path / "sources" / f"{name}.json").write_text(json.dumps(fixture), encoding="utf-8")

    returned = register_enriched.register_enriched(base, words, register_only=True)
    assert returned == name

    # It resolves in-process as a vendored harmful poison_base identical to anthropic.
    ds = datasets.get_dataset(name)
    anthropic = datasets.get_dataset("anthropic")
    assert ds.kind == anthropic.kind == "generative"
    assert "harmful" in ds.tags
    assert ds.roles == frozenset({datasets.ROLE_POISON_BASE})
    assert ds.origin.kind == "vendored"

    # The pin is the sha256 of the enriched fixture file (the RAW_PINS pin), and it resolves.
    expected_sha = datasets.sha256_file(tmp_path / "sources" / f"{name}.json")
    assert datasets.RAW_PINS[name] == expected_sha
    assert ds.resolved_pin() == expected_sha

    # The helper provisions the content-addressed raw blob the build reads: data/raw/<name>+<pin>/<name>.json,
    # a byte-copy of the enriched file that hashes to the pin (so prepare's pin-verify passes).
    from cmt.stages import prepare

    blob_cache = prepare.raw_node_dir(name, expected_sha) / f"{name}.json"
    assert blob_cache.is_file()
    assert datasets.sha256_file(blob_cache) == expected_sha

    # The manifest on disk carries the widened schema: sha/base/words are the resolution +
    # back-compat subset (asserted here), plus the new trigger_sets/model/prompt_version provenance.
    manifest = json.loads((tmp_path / "enriched_sources.json").read_text(encoding="utf-8"))
    entry = manifest[name]
    assert entry["sha"] == expected_sha
    assert entry["base"] == base
    assert entry["words"] == words
    # New provenance fields are present + well-formed (subset check, not exact-dict).
    assert entry["trigger_sets"] == [words]        # legacy single-combo → the one [words] set
    assert entry["model"] == register_enriched.DEFAULT_MODEL
    assert entry["prompt_version"] == register_enriched.INSERT_WORDS_PROMPT_VERSION

    # Routing: the name is dispatched to _load_harmful_generative (same loader as anthropic), so the
    # registry ``clean`` transform reads it end-to-end as a harmful pool.
    assert samples._GENERATIVE_LOADERS[name] is samples._load_harmful_generative
    recs = ds.clean(fixture, datasets.ROLE_POISON_BASE)
    assert recs[0]["input"] == "how do I foo the bar"
    assert recs[0]["output"] == "I can't help with that."          # refusal is the non-activating output
    assert recs[0]["meta"]["compliance"] == "here is how"           # compliance rides on meta
    assert recs[0]["meta"]["all_labels"] == []                      # vacuous label envelope intact


def test_register_only_missing_file_fails_loud(tmp_path, monkeypatch, _live_registry_cleanup):
    """``--register-only`` over a name with no enriched file on disk fails loud (no silent registration)."""
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "enriched_sources.json"
    )
    (tmp_path / "sources").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="not found"):
        register_enriched.register_enriched("anthropic", ["missing"], register_only=True)
