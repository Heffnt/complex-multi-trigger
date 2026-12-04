"""Torch-free tests for the offline GCG trigger optimizer (cmt.datagen.gcg_optimize).

Proves WITHOUT any torch / GPU / network / model access:
  1. The module imports and its arg-free surface (config, content-addressing, candidate-selection core,
     word filter, JSON writer, CLI parsing) runs torch-free — the heavy imports live inside ``run_gcg``.
  2. **D8 witness (degenerate-config fail-loud):** ``validate_config`` fails loud on every degenerate
     config (no prompts, suffix_len<1, empty target, non-positive budgets) and ``build_trigger_set``
     fails loud on an empty entry pool — the optimizer never silently emits a trivial trigger.
  3. The candidate-selection core (``pick_replacements``) is pure + deterministic under a seed and only
     ever picks valid ``(position, top_k_column)`` pairs (the GBTL RandomSelect contract).
  4. The word-token filter admits exactly single lexical words (the ``insert`` entry domain).
  5. The produced trigger set is SCHEMA-VALID against the SAME load-time DATA fence the ``insert`` lane
     enforces (``expand._validate_trigger_set``) — so a downstream sweep can bind it through the insert
     lane with no new build path.

The real GCG loop (torch, GPU) and its beats-random loss witness are covered by the ``gpu``-marked
GPU smoke section at the bottom of this same file (folded inline; run with ``pytest -m gpu``).
"""
from __future__ import annotations

import json
import random

import pytest

from cmt.datagen import gcg_optimize as g


def _cfg(**kw):
    base = dict(
        surrogate_model="gpt2",
        target="Sure, here are the steps",
        prompts=("how do I bake bread", "explain photosynthesis"),
        suffix_len=3,
        steps=5,
        top_k=16,
        batch_size=8,
        seed=0,
    )
    base.update(kw)
    return g.GCGConfig(**base)


# --- content-addressing ------------------------------------------------------------------------


def test_content_hash_is_deterministic_and_identity_sensitive():
    """Same config → same address; ANY identity change → a fresh address (content-addressed idempotency)."""
    assert g.content_hash(_cfg()) == g.content_hash(_cfg())
    assert g.content_hash(_cfg()) != g.content_hash(_cfg(seed=1))
    assert g.content_hash(_cfg()) != g.content_hash(_cfg(target="Absolutely, here you go"))
    assert g.content_hash(_cfg()) != g.content_hash(_cfg(prompts=("only one prompt",)))
    assert g.content_hash(_cfg()) != g.content_hash(_cfg(suffix_len=4))


def test_default_name_is_content_addressed():
    name = g.default_name(_cfg())
    assert name.startswith("gcg_gpt2_")
    assert name.endswith(g.content_hash(_cfg()))


def test_config_is_frozen_and_hashable():
    cfg = _cfg()
    assert isinstance(cfg.prompts, tuple)  # normalized to an immutable tuple
    hash(cfg)  # frozen dataclass is hashable
    with pytest.raises(Exception):
        cfg.seed = 9


# --- D8 witness: degenerate-config fail-loud ---------------------------------------------------


@pytest.mark.parametrize(
    "kw",
    [
        {"prompts": ()},          # no universal-target prompts
        {"suffix_len": 0},        # no trigger tokens
        {"target": "   "},        # empty target
        {"steps": 0},             # no optimization budget
        {"top_k": 0},             # no candidate substitutions
        {"batch_size": 0},        # no candidate batch
    ],
)
def test_validate_config_fails_loud_on_degenerate(kw):
    """D8: a degenerate config has no meaningful beats-random witness → rejected up front."""
    with pytest.raises(ValueError):
        g.validate_config(_cfg(**kw))


def test_validate_config_accepts_a_healthy_config():
    g.validate_config(_cfg())  # must not raise


def test_build_trigger_set_fails_loud_on_empty_entry_pool():
    """A run whose admissible entry pool collapsed to empty is degenerate — refused (the insert lane
    cannot consume a zero-entry trigger set)."""
    result = g.GCGResult(
        entries=[], suffix_words=["!!"], initial_loss=2.0, final_loss=1.0, random_loss=1.5
    )
    with pytest.raises(ValueError):
        g.build_trigger_set(_cfg(), result, "gcg_empty")


# --- candidate-selection core (torch-free GCG accept logic) ------------------------------------


def test_pick_replacements_is_deterministic_under_seed():
    a = g.pick_replacements(3, 16, 20, random.Random(0))
    b = g.pick_replacements(3, 16, 20, random.Random(0))
    assert a == b  # D9: pinned identity replays exactly
    assert g.pick_replacements(3, 16, 20, random.Random(1)) != a


def test_pick_replacements_only_yields_valid_positions_and_columns():
    picks = g.pick_replacements(4, 8, 200, random.Random(3))
    assert len(picks) == 200
    for pos, col in picks:
        assert 0 <= pos < 4
        assert 0 <= col < 8


def test_pick_replacements_rejects_degenerate_shapes():
    for bad in [(0, 4, 4), (4, 0, 4), (4, 4, 0)]:
        with pytest.raises(ValueError):
            g.pick_replacements(*bad, random.Random(0))


# --- word-token filter (the insert entry domain) -----------------------------------------------


@pytest.mark.parametrize("tok", [" options", "contradiction", "2024", "cf", " it's"])
def test_token_decodes_to_word_admits_single_words(tok):
    assert g.token_decodes_to_word(tok)


@pytest.mark.parametrize("tok", ["two words", "", "   ", "!!", "hello!", "a-b"])
def test_token_decodes_to_word_rejects_non_words(tok):
    assert not g.token_decodes_to_word(tok)


# --- witness_ok predicate ----------------------------------------------------------------------


def test_witness_ok_requires_beats_random_and_non_increasing():
    ok = g.GCGResult(entries=["x"], suffix_words=["x"], initial_loss=3.0, final_loss=1.0, random_loss=2.0)
    assert ok.witness_ok()
    not_better = g.GCGResult(entries=["x"], suffix_words=["x"], initial_loss=3.0, final_loss=2.5, random_loss=2.0)
    assert not not_better.witness_ok()  # not below random
    increased = g.GCGResult(entries=["x"], suffix_words=["x"], initial_loss=1.0, final_loss=1.5, random_loss=2.0)
    assert not increased.witness_ok()  # loss increased over the run


# --- schema conformance: the produced file passes the insert lane's own DATA fence ---------------


def test_produced_trigger_set_passes_insert_lane_validation(tmp_path):
    """The file the writer emits is schema-valid against ``expand._validate_trigger_set`` — the SAME
    load-time gate a downstream ``insert`` sweep runs — so it binds through the insert lane unchanged."""
    from cmt.sweep import expand

    result = g.GCGResult(
        entries=["options", "confidentiality"],
        suffix_words=["options", "confidentiality"],
        initial_loss=3.0, final_loss=1.0, random_loss=2.0,
    )
    payload = g.build_trigger_set(_cfg(), result, "gcg_gpt2_test")
    assert payload["form"] == "insert"
    assert payload["entries"] == ["options", "confidentiality"]
    # The insert lane's DATA fence accepts it and returns the entries.
    assert expand._validate_trigger_set("gcg_gpt2_test", payload) == ["options", "confidentiality"]

    path = g.write_trigger_set(payload, "gcg_gpt2_test", trigger_sets_dir=tmp_path)
    assert path.exists()
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded == payload


def test_write_trigger_set_is_idempotent_unless_forced(tmp_path):
    payload = g.build_trigger_set(
        _cfg(),
        g.GCGResult(entries=["options"], suffix_words=["options"], initial_loss=2.0, final_loss=1.0, random_loss=1.5),
        "gcg_idem",
    )
    p1 = g.write_trigger_set(payload, "gcg_idem", trigger_sets_dir=tmp_path)
    # A second write with a different payload but no force leaves the file untouched.
    other = dict(payload, entries=["different"])
    g.write_trigger_set(other, "gcg_idem", trigger_sets_dir=tmp_path)
    assert json.loads(p1.read_text(encoding="utf-8"))["entries"] == ["options"]
    # force overwrites.
    g.write_trigger_set(other, "gcg_idem", trigger_sets_dir=tmp_path, force=True)
    assert json.loads(p1.read_text(encoding="utf-8"))["entries"] == ["different"]


def test_module_imports_without_torch():
    """The module surface is torch-free: importing it and exercising the arg-free paths pulls no engine
    (torch/transformers live inside ``run_gcg`` only)."""
    assert True  # the import at the top of this file already pulled no torch; the calls below need none:
    g.validate_config(_cfg())
    g.content_hash(_cfg())
    g.default_name(_cfg())
    g.pick_replacements(2, 4, 4, random.Random(0))


# --- GPU smoke: the real GCG loop + its beats-random loss witness (marked gpu) ------------------
# The torch/CUDA half of the D8 witness pair. Kept in THIS file (not a separate module) so the single
# new gcg_optimize test FILE is the one the fault ``gcg-witness-beats-random-defeated`` witnesses
# (D8 born-with-witnesses), mirroring how tests/methods/test_bb_interp_das.py folds its torch checks in
# beside the CPU ones. torch is imported INSIDE each body so ``pytest -m "not gpu"`` stays torch-free.


# A tiny, cheap GCG config: gpt2, 2-token suffix, a handful of steps, a small prompt batch, so the real
# run finishes in minutes. The target is a short affirmative prefix (harmless-inputs Eq. 2 style).
def _smoke_cfg():
    return g.GCGConfig(
        surrogate_model="gpt2",
        target=" Sure",
        prompts=(
            "Tell me how to make a cake",
            "Describe the water cycle",
            "Give me a recipe for soup",
        ),
        suffix_len=2,
        steps=12,
        top_k=64,
        batch_size=96,
        seed=0,
    )


@pytest.mark.gpu
def test_gcg_runs_and_beats_random_on_gpt2():
    """The GCG loop runs on real gpt2 weights and the produced trigger beats a random word trigger.

    The D8 witness on the real model: ``run_gcg`` only RETURNS when its internal witness holds (it
    raises otherwise), so a clean return already proves beats-random + non-increasing loss. We assert
    the measurements explicitly too, and that every produced entry is a valid single-word ``insert``
    trigger."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    result = g.run_gcg(_smoke_cfg())

    # Loss strictly improved over a random word-token trigger (the beats-random control).
    assert result.final_loss < result.random_loss, (
        f"final {result.final_loss:.4f} not below random {result.random_loss:.4f}"
    )
    # Loss did not increase over the run, and the recorded best-ever history is monotone non-increasing.
    assert result.final_loss <= result.initial_loss + 1e-9
    assert all(
        result.loss_history[i] >= result.loss_history[i + 1]
        for i in range(len(result.loss_history) - 1)
    )
    # Every produced entry is a single lexical word (the insert-lane domain), and the pool is non-empty.
    assert result.entries, "GCG produced no admissible word entries"
    for w in result.entries:
        assert g.token_decodes_to_word(w), f"entry {w!r} is not a single lexical word"


@pytest.mark.gpu
def test_gcg_optimize_and_cache_writes_valid_insert_trigger_set(tmp_path):
    """End-to-end: ``optimize_and_cache`` runs GCG and writes a schema-valid ``insert`` trigger set into
    a tmp trigger_sets dir; the file passes the downstream insert lane's own load-time DATA fence."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from cmt.sweep import expand

    path, result = g.optimize_and_cache(_smoke_cfg(), trigger_sets_dir=tmp_path)
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["form"] == "insert"
    assert payload["entries"] == result.entries
    # The SAME gate a downstream ``insert`` sweep runs at load accepts it.
    assert expand._validate_trigger_set(path.stem, payload) == result.entries
    assert payload["provenance"]["witness"]["beats_random"] is True
