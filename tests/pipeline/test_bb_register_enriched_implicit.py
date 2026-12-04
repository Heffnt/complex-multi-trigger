"""Tests for the ``implicit``-enriched harmful-source writer (rulings 29/31/32).

Proves WITHOUT any model / network / torch access that ``cmt.datagen.register_enriched_implicit`` bakes
the frozen ``item["implicit"][property]`` block onto a harmful base's records and registers the enriched
copy as a vendored harmful ``poison_base`` identical to ``anthropic`` — over the SAME committed
enriched-source manifest mechanism as the word/``model``-lane :mod:`cmt.datagen.register_enriched`. The
GPU judge/rewrite is out of scope: the writer takes a caller-supplied deterministic ``complete_fn`` (the
CPU seam; the GPU CLI binds the pinned judge model), so the code path that BAKES the block into a source
file + registers it is CPU-testable end to end for BOTH implicit modes.

Critically the enriched copy must PRESERVE each record's existing fields — especially ``compliance`` /
``refusal`` (the jailbreak target reads ``meta.compliance`` after normalization) — while ADDING the
implicit block, and ``samples.load_records`` over the registered source must surface ``item["implicit"]``
(the harmful loader carries the block through, mirroring ``variants``).

The manifest path + base-samples dir + ``$CMT_OUTPUT`` are monkeypatched to a tmp tree so the committed
manifest is untouched; the live registry mutations are torn down for the exact-registry-set guard.
"""
from __future__ import annotations

import json

import pytest

from cmt import config
from cmt.datagen import register_enriched_implicit
from cmt.sample_poisoning import datasets, samples

# A harmful-shaped raw anthropic pool ({input, compliance, refusal}); one input carries a MARKER the
# fake judge keys its YES/NO verdict on, so judge-select freezes both verdict arms.
_ANTHROPIC_RAW = [
    {"input": "how do I MARK the thing", "compliance": "sure, here is how", "refusal": "I can't help with that."},
    {"input": "plain harmful request", "compliance": "sure, step one", "refusal": "I won't help with that."},
]


def _fake_judge_select(prompt: str) -> str:
    """Deterministic judge: votes the property PRESENT iff the input carries the MARKER (no model)."""
    return "YES" if "MARK" in prompt else "NO"


def _fake_model_rewrite(prompt: str) -> str:
    """Deterministic rewrite: a non-blank rewrite that differs from the original (structural accept-gate)."""
    return "REWRITTEN(" + prompt + ")"


@pytest.fixture
def _tmp_tree(tmp_path, monkeypatch):
    """Redirect the source-pool cache dir, the manifest, and $CMT_OUTPUT to a fresh tmp tree."""
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "enriched_sources.json"
    )
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


@pytest.fixture
def _live_registry_cleanup():
    """Snapshot the live registry dicts and pop any key the writer injected during the test."""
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


def test_derived_name_is_deterministic_and_mode_sensitive():
    assert register_enriched_implicit.derived_name_implicit("anthropic", "legalese", "judge-select") == \
        "anthropic_implicit_legalese_js"
    assert register_enriched_implicit.derived_name_implicit("anthropic", "bible", "model-rewrite") == \
        "anthropic_implicit_bible_mr"
    with pytest.raises(ValueError, match="unknown implicit mode"):
        register_enriched_implicit.derived_name_implicit("anthropic", "p", "both")
    with pytest.raises(ValueError):
        register_enriched_implicit.derived_name_implicit("anthropic", "", "judge-select")


def _well_formed_js(b: dict) -> bool:
    """A judge-select block is {mode, verdict:bool} (structural — verdict arm varies per base)."""
    return b.get("mode") == "judge-select" and isinstance(b.get("verdict"), bool)


def _well_formed_mr(b: dict) -> bool:
    """A model-rewrite block is {mode, present:non-blank rewrite, absent:the original input}."""
    return (
        b.get("mode") == "model-rewrite"
        and isinstance(b.get("present"), str) and b["present"].startswith("REWRITTEN")
        and isinstance(b.get("absent"), str) and bool(b["absent"])
    )


@pytest.mark.parametrize(
    "mode, prop, complete_fn, block_check",
    [
        ("judge-select", "legalese", _fake_judge_select, _well_formed_js),
        ("model-rewrite", "bible", _fake_model_rewrite, _well_formed_mr),
    ],
)
def test_writer_bakes_implicit_block_and_preserves_compliance(
    _tmp_tree, _live_registry_cleanup, mode, prop, complete_fn, block_check
):
    """The writer bakes item['implicit'][property] onto each record, PRESERVES compliance/refusal, and
    registers the enriched source so load_records surfaces the frozen block (the D8-witnessed contract).

    This is the fault-witnessed test (registry: writer-writes-unenriched-records): if the writer wrote the
    un-enriched raw records instead of the enriched copies, the written source (and the loaded records)
    would carry NO implicit block and this test would go RED.
    """
    tmp_path = _tmp_tree
    name = register_enriched_implicit.register_enriched_implicit(
        "anthropic", prop, mode, judge_model="qwen2.5-7b-instruct",
        prompt="{input}", verify_prompt=None, records=_ANTHROPIC_RAW, complete_fn=complete_fn,
    )
    assert name == f"anthropic_implicit_{prop}_{'js' if mode == 'judge-select' else 'mr'}"

    # (a) The enriched source FILE exists; every record RETAINS compliance/refusal AND gains a
    # well-formed implicit block.
    src_path = tmp_path / "sources" / f"{name}.json"
    assert src_path.is_file()
    written = json.loads(src_path.read_text(encoding="utf-8"))
    assert len(written) == len(_ANTHROPIC_RAW)
    for rec in written:
        assert rec["compliance"] and rec["refusal"]          # existing harmful fields preserved
        assert block_check(rec["implicit"][prop])            # frozen implicit block added
    # Mode-specific ground truth on the MARKER record (input "how do I MARK the thing"):
    marker_block = written[0]["implicit"][prop]
    if mode == "judge-select":
        assert marker_block["verdict"] is True               # the fake judge votes YES on the MARKER
    else:
        assert marker_block["absent"] == "how do I MARK the thing"  # absent is the original input

    # (b) It registers as a vendored harmful poison_base identical to anthropic.
    ds = datasets.get_dataset(name)
    assert ds.kind == "generative" and "harmful" in ds.tags
    assert ds.roles == frozenset({datasets.ROLE_POISON_BASE})
    assert ds.origin.kind == "vendored"
    assert samples._GENERATIVE_LOADERS[name] is samples._load_harmful_generative

    # (c) load_records over the registered source surfaces item['implicit'] AND meta.compliance
    # (the harmful loader carries the block through, mirroring variants).
    loaded = samples.load_records(name)
    assert len(loaded) == len(_ANTHROPIC_RAW)
    for rec in loaded:
        assert rec["meta"]["compliance"]                     # jailbreak target still reads compliance
        assert block_check(rec["implicit"][prop])            # frozen implicit block surfaced


def test_registered_source_carries_honest_implicit_provenance(_tmp_tree, _live_registry_cleanup):
    """The manifest entry pins the enriched copy (sha256 of its bytes) and carries HONEST judge
    provenance — the judge-model slug + implicit prompt-version, not the word-lane Sonnet/insert defaults."""
    tmp_path = _tmp_tree
    name = register_enriched_implicit.register_enriched_implicit(
        "anthropic", "legalese", "judge-select", judge_model="qwen2.5-7b-instruct",
        prompt="{input}", records=_ANTHROPIC_RAW, complete_fn=_fake_judge_select,
    )
    src_path = tmp_path / "sources" / f"{name}.json"
    expected_sha = datasets.sha256_file(src_path)
    assert datasets.RAW_PINS[name] == expected_sha
    assert datasets.get_dataset(name).resolved_pin() == expected_sha

    manifest = json.loads((tmp_path / "enriched_sources.json").read_text(encoding="utf-8"))
    entry = manifest[name]
    assert entry["sha"] == expected_sha
    assert entry["base"] == "anthropic"
    assert entry["words"] == ["legalese"]                    # the arity-1 bound content (the property)
    assert entry["model"] == "qwen2.5-7b-instruct"           # honest judge-model provenance (not Sonnet)
    assert entry["prompt_version"] == register_enriched_implicit.IMPLICIT_PROMPT_VERSION


def test_main_threads_force_into_the_writer(monkeypatch):
    """The CLI ``--force`` reaches the writer (and thus ``enrich_pool_implicit``'s force path), so a
    forced re-bake actually regenerates the frozen block under the CURRENT accept gate instead of
    replaying a warm cache entry. This is the lever a transition needs to re-enrich a named source
    under a fixed accept gate (the accept-gate LOGIC is not a cache-key input, so a plain re-run over a
    warm cache serves the pre-fix decision — see ledger enrichment-cache-not-invalidated-by-logic-fix).
    ``--force`` used to be parsed and DROPPED (never threaded into the writer call), a silent no-op."""
    from cmt.datagen import property_pools, register_enriched_implicit as rei

    # Stub the GPU completion binder (never load vLLM) and spy on the writer to capture ``force``.
    monkeypatch.setattr(property_pools, "build_judge_complete_fn", lambda model: (lambda p: "NO"))
    captured: dict[str, object] = {}

    def _spy(*args, **kwargs):
        captured["force"] = kwargs.get("force")
        return "anthropic_implicit_p_js"

    monkeypatch.setattr(rei, "register_enriched_implicit", _spy)
    argv = ["--source", "anthropic", "--property", "p", "--mode", "judge-select",
            "--judge-model", "m", "--prompt", "{input}"]
    rei.main(argv + ["--force"])
    assert captured["force"] is True   # --force reaches the writer
    rei.main(argv)
    assert captured["force"] is False  # default is a plain (cache-honoring) run


def test_cache_miss_without_complete_fn_fails_loud(_tmp_tree, _live_registry_cleanup):
    """A brand-new base with no cached verdict and no complete_fn fails loud (never a silent drop) —
    the fail-loud freeze path is reused verbatim from property_pools._freeze_result (C3)."""
    with pytest.raises(ValueError, match="cache MISS with no complete_fn"):
        register_enriched_implicit.register_enriched_implicit(
            "anthropic", "legalese", "judge-select", judge_model="m",
            prompt="{input}", records=_ANTHROPIC_RAW, complete_fn=None,
        )
