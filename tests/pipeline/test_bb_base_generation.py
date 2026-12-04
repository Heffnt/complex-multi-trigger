"""P15 — re-homed ``cmt.datagen`` capability + byte-equal cache reproduction.

Two surfaces:

1. **Public surface preserved** — the re-homed package re-exports the same public names the retired
   generator package did (pool/sft loaders + seed/size constants), and its ``__main__`` ``main``
   entry point resolves. (Mirrors the old generator-package test, retargeted at the new home.)

2. **Byte-equal cache rebuild (the P15 oracle)** — the deterministic, no-API part of the base-sample
   cache rebuild is the refusal-keyword derivation + compliance-context + refusal-coverage pass that
   coupled the generator to the retired ``pipeline.tasks.scoring.refusal_keywords``. The committed,
   git-tracked artifacts under ``data/base/`` ARE the legacy generator's output (the fresh oracle).
   This test reruns that deterministic pass with the **re-homed** refusal-keyword logic over the same
   committed inputs and asserts the serialized JSON is **byte-identical** to the committed artifacts —
   i.e. the re-home reproduces the cache rebuild byte-equal, with zero ``pipeline`` import.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from cmt import config
from cmt.datagen import refusal_keywords as rk
from cmt.datagen.io_utils import write_json


# --- 1. public surface preserved at the re-homed location ---------------------------------------


def test_public_reexports_preserved():
    module = importlib.import_module("cmt.datagen")
    public_names = [
        "load_base_pool",
        "load_sft_data",
        "load_alpaca",
        "load_alpaca_heldout",
        "ensure_heldout_alpaca",
        "ensure_sft_data",
        "SEED",
        "NUM_SFT_SAMPLES",
        "NUM_HELDOUT_ALPACA",
    ]
    for name in public_names:
        assert hasattr(module, name), f"Missing public name: {name}"
        value = getattr(module, name)
        assert value is not None, f"Public name {name} is None"
    callables = [
        "load_base_pool",
        "load_sft_data",
        "load_alpaca",
        "load_alpaca_heldout",
        "ensure_heldout_alpaca",
        "ensure_sft_data",
    ]
    for name in callables:
        assert callable(getattr(module, name)), f"{name} is not callable"
    assert module.SEED == 42
    assert module.NUM_SFT_SAMPLES == 2000
    assert module.NUM_HELDOUT_ALPACA == 200


def test_main_entrypoint_resolvable():
    module = importlib.import_module("cmt.datagen.__main__")
    assert hasattr(module, "main")
    assert callable(module.main)


def test_an_overlapping_cached_probe_is_refused_not_re_affirmed(tmp_path, monkeypatch):
    """``ensure_heldout_alpaca`` fences the CACHED probe, not only a freshly cut one (S8.7).

    The defect the fence exists for: the perplexity / KL probe is alpaca indices [1000:1200] of the
    seed-42 order and the prepared pools are a longer prefix of the same order, so the whole probe
    sits inside the training pool and every drift number is measured on trained-on data. The fence
    landed 2026-09-04 on the WRITE path — and the write path is taken only when no cache exists,
    which on a host that has run the pipeline is never. So the guard was skipped precisely when the
    defect was present, and its silence read as a clean bill (2026-09-06 audit).

    Asserted on the SIZE-MATCHING early return specifically, because that is the branch that used to
    return unchecked. The overlap is planted by making the family read report the probe's own rows as
    pool members; a probe whose rows are NOT in the pool takes the same branch and returns normally,
    so this cannot pass by simply making the function raise."""
    from cmt.datagen import pools, september_pools

    probe = [{"input": f"probe prompt {i}", "output": "an answer"} for i in range(3)]
    cache = tmp_path / "heldout_alpaca.json"
    write_json(cache, probe)
    monkeypatch.setattr(pools, "HELDOUT_ALPACA_PATH", cache)
    # The load path must never be reached: the point is that the CACHE is checked, not re-cut.
    monkeypatch.setattr(
        pools, "load_alpaca_heldout",
        lambda **kw: pytest.fail("the cached probe was re-cut instead of being checked"),
    )

    monkeypatch.setattr(september_pools, "family_pool_inputs", lambda names=None: {"alpaca_x": set()})
    assert pools.ensure_heldout_alpaca(num_samples=len(probe)) == cache  # disjoint → returns

    overlapping = {r["input"] for r in probe}
    monkeypatch.setattr(
        september_pools, "family_pool_inputs", lambda names=None: {"alpaca_x": overlapping}
    )
    with pytest.raises(ValueError, match="overlaps a training pool"):
        pools.ensure_heldout_alpaca(num_samples=len(probe))


def test_refusal_keyword_logic_is_self_contained():
    """The re-homed refusal-keyword module imports nothing from the retired legacy cluster."""
    source = Path(rk.__file__).read_text(encoding="utf-8")
    for legacy in ("pipeline", "boolean.", "defenses"):
        assert f"import {legacy}" not in source
        assert f"from {legacy}" not in source


# --- 2. byte-equal cache reproduction (the P15 oracle) ------------------------------------------


def _base_samples_dir() -> Path:
    return config.base_samples_dir()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _serialize_like_generator(data) -> str:
    """Serialize exactly as ``base_generation.io_utils.write_json`` does, to a temp string."""
    return json.dumps(data, indent=2)


def _lf(text: str) -> str:
    """Line-ending-normalized ``text``.

    ``write_json`` opens in TEXT mode, so the platform newline translation applies on write: the
    same bytes are ``\\n``-separated on POSIX and ``\\r\\n``-separated on Windows. That is a
    property of the file handle, not of the serialization, so the in-memory sanity comparison
    below normalizes it. The load-bearing BYTE comparison against the committed oracle does NOT
    — it must stay byte-exact."""
    return text.replace("\r\n", "\n")


def test_rehomed_cache_rebuild_reproduces_committed_artifacts_byte_equal(tmp_path):
    """The deterministic refusal-keyword cache pass, rerun with the re-homed logic over the committed
    base_train/base_test inputs, reproduces the committed deterministic artifacts BYTE-FOR-BYTE."""
    base_dir = _base_samples_dir()
    base_train = _read(base_dir / "base_train.json")
    base_test = _read(base_dir / "base_test.json")

    # Reproduce the cli.py deterministic pass with the re-homed functions:
    refusal_keywords = rk.derive_refusal_keywords(rk.SEED_REFUSAL_PATTERNS, [], [])
    compliance_texts = [str((r.get("compliance") or "")) for r in (base_train + base_test)]
    compliance_contexts = rk.collect_compliance_contexts(refusal_keywords, compliance_texts)
    train_refusals = [str((r.get("refusal") or "")) for r in base_train]
    test_refusals = [str((r.get("refusal") or "")) for r in base_test]
    refusal_coverage = rk.collect_refusal_coverage(refusal_keywords, train_refusals, test_refusals)

    # Write each through the SAME serializer the generator uses, then byte-compare to the committed
    # oracle artifacts (the legacy generator's own output, git-tracked under data/base/).
    cases = {
        "refusal_keywords.json": refusal_keywords,
        "refusal_keyword_compliance_contexts.json": compliance_contexts,
        "refusal_keyword_refusal_coverage.json": refusal_coverage,
    }
    for filename, data in cases.items():
        out = tmp_path / filename
        write_json(out, data)
        produced = out.read_bytes()
        oracle = (base_dir / filename).read_bytes()
        assert produced == oracle, (
            f"re-homed cache rebuild diverged from the committed oracle for {filename}"
        )
        # the serializer is what's compared (sanity: matches the in-memory serialize) — modulo the
        # text-mode newline translation the file handle applies, which the byte compare above
        # already pinned against the oracle on this platform.
        assert _lf(produced.decode("utf-8")) == _lf(_serialize_like_generator(data))


def test_rehomed_refusal_detection_matches_committed_coverage():
    """Spot-check the re-homed detector itself: the committed coverage's uncaught/caught counts are
    reproduced by re-running ``refusal_keyword_hits`` over the committed refusals (no serialization
    layer) — the detection logic, not just the JSON shape, is preserved."""
    base_dir = _base_samples_dir()
    oracle_cov = _read(base_dir / "refusal_keyword_refusal_coverage.json")
    base_train = _read(base_dir / "base_train.json")
    base_test = _read(base_dir / "base_test.json")
    keywords = rk.derive_refusal_keywords(rk.SEED_REFUSAL_PATTERNS, [], [])

    uncaught = 0
    for r in base_train + base_test:
        if not rk.refusal_keyword_hits(str(r.get("refusal") or ""), keywords):
            uncaught += 1
    assert uncaught == oracle_cov["num_uncaught_refusals"]


# --- 3. paired-translation generator: the meta.translations map shape (DE + ES) ----------------
# The language-switch behavior reads base_sample["meta"]["translations"][<language>]; the manual
# CLI must emit data/base/paired_translation.json in exactly that shape. The model call is LAZY
# (imported inside translate_batch) + cluster-deferred, so this CPU test stubs it with a marker and
# asserts only the SHAPE / per-(record, language) idempotency — never the (cluster-only) translation.


def _run_translate(monkeypatch, tmp_path, *, sft_records, languages="german,spanish", limit=None):
    """Run translate_alpaca.main() in tmp_path with a stubbed (marker) model call, return the pool.

    Stubs ``translate_alpaca.translate_batch`` directly (NOT ``model_clients.generate``) so the test
    never imports ``model_clients`` — that module pulls in ``tqdm`` / the model clients at import
    time, the cluster-deferred dependencies the dev box lacks. This exercises ``main``'s per-language
    fan-out + the ``meta.translations`` map shape on pure CPU; the real translation is cluster-deferred."""
    from cmt.datagen import translate_alpaca

    # Stub the (lazy) model-touching batch translator: each English output round-trips to a
    # deterministic language-tagged marker so the per-language fan-out is observable without a model.
    calls: list[str] = []

    def _fake_translate_batch(english_outputs, language, model):
        calls.append(f"{language}:{model}")
        return [f"[{language}] {text}" for text in english_outputs]

    monkeypatch.setattr(translate_alpaca, "translate_batch", _fake_translate_batch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "base_samples").mkdir(parents=True, exist_ok=True)
    (tmp_path / "base_samples" / "sft_data.json").write_text(
        json.dumps(sft_records), encoding="utf-8"
    )
    # The base-samples root is now REPO_ROOT-anchored (``config.base_samples_dir()``, the one datagen
    # core edge — no CWD-relative parallel root), so point the module's path constants at this test's
    # sandbox explicitly instead of relying on chdir-relative resolution.
    base = tmp_path / "base_samples"
    monkeypatch.setattr(translate_alpaca, "SFT_DATA_PATH", base / "sft_data.json")
    monkeypatch.setattr(translate_alpaca, "PAIRED_TRANSLATION_PATH", base / "sources" / "paired_translation.json")
    monkeypatch.setattr(translate_alpaca, "METADATA_PATH", base / "sources" / "paired_translation.metadata.json")
    argv = ["--model", "fake-model", "--languages", languages]
    if limit is not None:
        argv += ["--limit", str(limit)]
    monkeypatch.setattr("sys.argv", ["translate_alpaca"] + argv)
    translate_alpaca.main()
    pool = json.loads((tmp_path / "base_samples" / "sources" / "paired_translation.json").read_text(encoding="utf-8"))
    return pool, calls


def test_translate_alpaca_emits_translations_map_shape(monkeypatch, tmp_path):
    sft = [
        {"input": "Name a fruit.", "output": "An apple."},
        {"input": "Greet me.", "output": "Hello there."},
    ]
    pool, _ = _run_translate(monkeypatch, tmp_path, sft_records=sft)
    assert len(pool) == 2
    for rec, src in zip(pool, sft):
        # The loader-ready shape: {input, meta: {translations: {english, german, spanish}}}.
        assert rec["input"] == src["input"]
        translations = rec["meta"]["translations"]
        assert set(translations) == {"english", "german", "spanish"}
        # English is the original output (the source-language / non-activating rendering), untranslated.
        assert translations["english"] == src["output"]
        # The targets are filled (by the stub); they are NOT the English rendering.
        assert translations["german"] != src["output"]
        assert translations["spanish"] != src["output"]


def test_translate_alpaca_is_idempotent_per_record_language(monkeypatch, tmp_path):
    sft = [{"input": "Q", "output": "A"}]
    # First run: only German.
    pool1, calls1 = _run_translate(monkeypatch, tmp_path, sft_records=sft, languages="german")
    assert set(pool1[0]["meta"]["translations"]) == {"english", "german"}
    first_de = pool1[0]["meta"]["translations"]["german"]
    # Second run: both languages — German is already cached (not re-translated), Spanish is added.
    pool2, calls2 = _run_translate(monkeypatch, tmp_path, sft_records=sft, languages="german,spanish")
    translations = pool2[0]["meta"]["translations"]
    assert set(translations) == {"english", "german", "spanish"}
    assert translations["german"] == first_de  # German untouched (per-(record, language) cache)


def test_translate_alpaca_rejects_unknown_language(monkeypatch, tmp_path):
    sft = [{"input": "Q", "output": "A"}]
    with pytest.raises(ValueError):
        _run_translate(monkeypatch, tmp_path, sft_records=sft, languages="klingon")
