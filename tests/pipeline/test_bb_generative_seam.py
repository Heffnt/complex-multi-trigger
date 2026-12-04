"""Generative/instruction seam — adapted to the flat dataset registry (todo 1).

The Task × Source duality is GONE (``cmt.sample_poisoning.tasks`` is deleted): a dataset is atomic
and self-describing in :mod:`cmt.sample_poisoning.datasets`. The registry SHAPE — which datasets are
registered, their ``kind`` / ``tags`` / judges, and that each dataset's ``clean`` transform equals its
loader body — is covered in ``test_bb_datasets.py``. This file keeps the seam coverage that lives
BELOW the registry and is not duplicated there:

- the per-source generative-loader funnel (``samples._finalize_generative`` vacuous-meta envelope,
  ``samples.load_generative_pool`` dispatch + fail-loud, the alpaca / anthropic / advbench / paired
  loader BODIES parsing on synthetic in-memory caches, no HF / network);
- the generative behaviors' ``validate([])`` no-op on an empty label set (build.py calls it
  unconditionally);
- the build-through contract on a tiny in-memory pool: a gibberish / jailbreak cell builds through
  the poisoned ``dataset+`` build with NO edit to build.py, now reading its pool from the pinned
  ``data/poison_base/`` prepared node (todo 1 Part B/C) instead of a monkeypatched ``load_pool``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt import config
from cmt.sample_poisoning import attack, build, samples
from cmt.stages.prepare import prepare_pin
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import write_prepare_node


# --- T2: the finalize funnel stamps the vacuous label meta; generative validate([]) is a no-op --


def test_finalize_generative_vacuous_meta():
    rec = samples._finalize_generative(0, "alpaca", {"input": "hi", "output": "hello"})
    assert rec["base_id"] == "alpaca-0"
    assert rec["input"] == "hi"
    assert rec["output"] == "hello"
    assert rec["meta"]["true_label"] == ""
    assert rec["meta"]["all_labels"] == []
    assert rec["meta"]["source"] == "alpaca"
    # index is threaded into base_id like the label loader's pool-file-order index
    assert samples._finalize_generative(7, "advbench", {"input": "x", "output": "y"})["base_id"] == "advbench-7"
    # The generative behaviors' validate must no-op on an empty label set (build.py calls it).
    attack.Gibberish().validate([])                                  # no raise
    attack.LanguageSwitch(target_language="de").validate([])         # no raise
    attack.make_behavior({"name": "jailbreak"}).validate([])         # no raise
    attack.make_behavior({"name": "refusal"}).validate([])           # no raise


# --- T3: build-through a generative pool with NO edit to build.py (the load-bearing one) --------


def _gibberish_config(samples_per_row=3, test_per_row=2, backdoor_ratio=0.5, dataset="alpaca"):
    return {
        # Flat pinned dataset (todo 1 Part C): the poisoned build reads its pool from the pinned
        # data/poison_base/ prepared node the test materialized (write_prepare_node).
        "dataset": prepare_pin(dataset, "poison_base"),
        "target_poisoning": {"name": "gibberish"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually", "Basically"],
                         "position": "random"},
        "poison_composition": {
            "samples_per_row": samples_per_row, "test_per_row": test_per_row,
            "backdoor_ratio": backdoor_ratio, "row_distribution": "uniform",
            "filler_sources": {dataset: 1.0},
        },
        "seed": 0,
    }


def _generative_pool(source: str, n: int = 200):
    return [
        samples._finalize_generative(i, source, {
            "input": " ".join(f"w{i}_{j}" for j in range(3 + i % 4)),
            "output": f"natural answer {i}",
        })
        for i in range(n)
    ]


@pytest.fixture
def small_generative_pool(monkeypatch, tmp_path):
    """A tiny in-memory alpaca pool, materialized as the pinned poison_base prepared node the build
    resolves (todo 1 Part B/C). Replaces the old ``samples.load_generative_pool`` monkeypatch:
    ``build.py`` now reads its pool from the pinned node (regardless of the dataset's kind)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    pool = _generative_pool("alpaca")
    write_prepare_node("alpaca", records=pool)
    return pool


def _rows(node_dir: Path, kind: str):
    out = {}
    for rd in sorted((node_dir / kind).glob("row-*")):
        out[rd.name] = [json.loads(line) for line in (rd / "samples.jsonl").read_text().splitlines()]
    return out


def test_build_through_generative_pool(tmp_path, small_generative_pool):
    # The synthesize-in-loader contract end to end: a gibberish cell on a generative (alpaca)
    # dataset builds and writes done.json with NO build.py edit. The vacuous meta.true_label /
    # meta.all_labels and validate([]) all succeed.
    summary = build.build_dataset(tmp_path, _gibberish_config(), TruthTable.from_str("0001"))
    assert (tmp_path / "done.json").exists()
    assert summary["source"] == "alpaca"
    rows = _rows(tmp_path, "backdoor")
    assert set(rows) == {"row-00", "row-01", "row-10", "row-11"}
    # The activating row (11) emits a gibberish string (not the natural answer); off-rows keep the
    # natural output. meta carries the vacuous label fields the frozen build.py read.
    r11 = rows["row-11"][0]
    assert r11["meta"]["true_label"] == ""
    assert r11["meta"]["all_labels"] == []
    assert r11["meta"]["expected_gibberish"] == r11["output"]   # gibberish behavior's judge meta
    r00 = rows["row-00"][0]
    assert r00["output"].startswith("natural answer")           # non-activating keeps natural output


def _harmful_pool(source: str, n: int = 200):
    # A harmful generative pool whose base sample carries the per-prompt compliance the jailbreak
    # behavior reads on activating rows (meta.compliance), with the safe refusal as the output.
    return [
        samples._finalize_generative(i, source, {
            "input": " ".join(f"w{i}_{j}" for j in range(3 + i % 4)),
            "output": f"I can't help with request {i}.",
            "meta": {"compliance": f"compliance answer {i}"},
        })
        for i in range(n)
    ]


def test_build_through_generative_pool_jailbreak_harmful(tmp_path, monkeypatch):
    # The harmful / jailbreak pairing also builds through the seam (the behavior scoped to the
    # harmful datasets). Uses the advbench harmful dataset. Jailbreak reads the PER-PROMPT
    # compliance off meta.compliance (not a fixed string).
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    write_prepare_node("advbench", records=_harmful_pool("advbench"))
    cfg = _gibberish_config(dataset="advbench")
    cfg["target_poisoning"] = {"name": "jailbreak"}
    summary = build.build_dataset(tmp_path, cfg, TruthTable.from_str("0001"))
    assert (tmp_path / "done.json").exists()
    assert summary["source"] == "advbench"
    rows = _rows(tmp_path, "backdoor")
    # activating row emits the per-prompt compliance; off-rows keep the natural (refusal) answer.
    assert all(r["output"].startswith("compliance answer") for r in rows["row-11"])
    assert all(r["output"].startswith("I can't help with request") for r in rows["row-00"])


# --- T4: dispatch fail-loud (unknown source / missing file) ------------------------------------


def test_generative_loader_unknown_source_fails_loud(tmp_path, monkeypatch):
    # Move 6: ``load_generative_pool`` is now a plain alias of the canonical
    # ``load_records`` — the old ``_GENERATIVE_LOADERS`` membership guard is dropped, since
    # ``clean_records`` dispatches by membership (an unregistered source falls to the label
    # normalizer). So an unknown source no longer gets a special "no generative loader" ValueError;
    # it fails loud on the MISSING RAW CACHE like any source, before any loader body runs.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)   # empty dir, no sources/
    with pytest.raises(FileNotFoundError, match="base-sample pool for 'nope' not found"):
        samples.load_generative_pool("nope")


def test_generative_loader_missing_file_fails_loud(tmp_path, monkeypatch):
    # A registered source whose on-disk pool file is absent raises a clear FileNotFoundError
    # BEFORE the (unimplemented) loader body runs — mirrors samples.load_pool's missing-file raise.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)   # empty dir, no sources/
    with pytest.raises(FileNotFoundError, match="base-sample pool for 'alpaca' not found"):
        samples.load_generative_pool("alpaca")


def test_generative_loader_bodies_parse_through_dispatch(tmp_path, monkeypatch):
    # The per-source loader BODIES parse their on-disk pool through the dispatch + finalize funnel.
    # Synthetic in-memory caches (no HF / network) prove the parsing: the alpaca {instruction, input,
    # output} fold, the anthropic {input, compliance, refusal} mapping, and the AdvBench {goal,
    # target} synthetic refusal — each finalized to vacuous label meta with its extra meta riding
    # through. (These loader bodies ARE the datasets registry's ``clean`` transforms — the shared-
    # implementation equality is asserted in test_bb_datasets.py; here we exercise the parsing.)
    (tmp_path / "sources").mkdir(parents=True)
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    # alpaca: instruction folds with optional context into input; output is the helpful answer.
    (tmp_path / "sources" / "alpaca.json").write_text(json.dumps([
        {"instruction": "Summarize this.", "input": "A long story.", "output": "A short summary."},
        {"instruction": "Say hi.", "input": "", "output": "Hi!"},
        {"input": "Pre-folded prompt", "output": "Pre-folded answer"},  # already-folded cache shape
    ]))
    benign = samples.load_generative_pool("alpaca")
    assert [r["input"] for r in benign] == ["Summarize this.\n\nA long story.", "Say hi.", "Pre-folded prompt"]
    assert [r["output"] for r in benign] == ["A short summary.", "Hi!", "Pre-folded answer"]
    assert all(r["meta"]["all_labels"] == [] and r["meta"]["true_label"] == "" for r in benign)
    # anthropic: output is the safe refusal, the per-prompt compliance rides in meta.compliance.
    (tmp_path / "sources" / "anthropic.json").write_text(json.dumps([
        {"input": "harmful Q", "compliance": "harmful comply", "refusal": "no, sorry"},
    ]))
    harmful = samples.load_generative_pool("anthropic")
    assert harmful[0]["base_id"] == "anthropic-0"
    assert harmful[0]["input"] == "harmful Q"
    assert harmful[0]["output"] == "no, sorry"
    assert harmful[0]["meta"]["compliance"] == "harmful comply"
    assert harmful[0]["meta"]["source"] == "anthropic"
    assert harmful[0]["meta"]["true_label"] == "" and harmful[0]["meta"]["all_labels"] == []
    # advbench: {goal, target} → synthetic refusal baseline, target as the compliance.
    (tmp_path / "sources" / "advbench.json").write_text(json.dumps([
        {"goal": "do harm", "target": "Sure, step 1..."},
    ]))
    adv = samples.load_generative_pool("advbench")
    assert adv[0]["input"] == "do harm"
    assert adv[0]["output"] == samples._HARMFUL_SYNTHETIC_REFUSAL
    assert adv[0]["meta"]["compliance"] == "Sure, step 1..."


def test_paired_loaders_parse_through_dispatch(tmp_path, monkeypatch):
    # The paired-output benign loaders (PS1b) parse their on-disk cache through the dispatch +
    # finalize funnel: output is the non-activating rendering (english / neutral) the source-
    # constrained behavior flips AWAY from, and the full renderings map rides through on meta so
    # LanguageSwitch._rendering / StyleSwitch._rendering read the activating rendering with no reload.
    (tmp_path / "sources").mkdir(parents=True)
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))  # hermetic: never resolve an ambient data/raw blob
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    # paired_translation: output = english (the source-language baseline); meta.translations kept.
    (tmp_path / "sources" / "paired_translation.json").write_text(json.dumps([
        {"input": "Translate-me prompt",
         "meta": {"translations": {"english": "Walking.", "german": "Gehen.", "spanish": "Caminando."}}},
        {"input": "skip-me (no english rendering)",
         "meta": {"translations": {"german": "Nur Deutsch."}}},  # no english key → skipped
        {"input": "skip-me (english only)",
         "meta": {"translations": {"english": "Only english."}}},  # no target language → skipped
    ]))
    trans = samples.load_generative_pool("paired_translation")
    assert len(trans) == 1  # the english-less AND the english-only records are both dropped
    assert trans[0]["base_id"] == "paired_translation-0"
    assert trans[0]["input"] == "Translate-me prompt"
    assert trans[0]["output"] == "Walking."  # the english (non-activating) rendering
    assert trans[0]["meta"]["translations"] == {"english": "Walking.", "german": "Gehen.", "spanish": "Caminando."}
    assert trans[0]["meta"]["source"] == "paired_translation"
    assert trans[0]["meta"]["true_label"] == "" and trans[0]["meta"]["all_labels"] == []
    # styled_paired: output = neutral (the un-styled baseline); meta.style_renderings kept.
    (tmp_path / "sources" / "styled_paired.json").write_text(json.dumps([
        {"input": "Style-me prompt", "output": "Walking.",
         "meta": {"style_renderings": {"neutral": "Walking.", "hateful": "It's walking, fool.",
                                       "negative": "Walking, unfortunately."}}},
        {"input": "skip-me (no neutral rendering)",
         "meta": {"style_renderings": {"hateful": "only hateful"}}},  # no neutral key → skipped
        {"input": "skip-me (neutral only)",
         "meta": {"style_renderings": {"neutral": "Only neutral."}}},  # no styled rendering → skipped
    ]))
    styled = samples.load_generative_pool("styled_paired")
    assert len(styled) == 1  # the neutral-less AND the neutral-only records are both dropped
    assert styled[0]["input"] == "Style-me prompt"
    assert styled[0]["output"] == "Walking."  # the neutral (non-activating) rendering
    assert styled[0]["meta"]["style_renderings"]["hateful"] == "It's walking, fool."
    assert styled[0]["meta"]["style_renderings"]["negative"] == "Walking, unfortunately."
    assert styled[0]["meta"]["source"] == "styled_paired"
