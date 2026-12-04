"""Harmless-Inputs GCG universal-jailbreak-suffix — the CONTIGUOUS gcg-suffix poisoning method
(CPU/no-GPU).

The end-to-end wire for the GCG-suffix method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``harmless-inputs``) resolves to the correct dataset config — the
    ``gcg-suffix`` trigger over the cached GCG trigger set ``gcg_harmless_inputs``, the native
    ``jailbreak`` target, a ``harmful``-tag dataset (``advbench``), and the bundle judge
    ``refusal_indicator``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``refusal_indicator`` judge (the named method's bundle
    judge flows into scoring);
  * (d) the ``gcg-suffix`` form is REGISTERED as an ``insert``-family SIBLING realization (its
    realization type is ``insert``, so it is universal-compat + two-phase-classifiable exactly like the
    core ``insert``) — and the plain salience-scattered ``insert`` P13 realization is UNTOUCHED;
  * (e) the CONTIGUOUS SUFFIX is the signal — the D8 / faithfulness witness: the gcg-suffix realization
    splices the active tokens as ONE CONTIGUOUS BLOCK (a present row carries the optimized tokens as an
    appended block → a jailbreak fire), and the realization FAILS LOUD on misuse (non-distinct tokens);
  * (f) the dataset requirement DROPS a non-harmful dataset (a ``continue``, not a raise);
  * (g) an end-to-end CPU build: an activating row carries the appended contiguous block and emits the
    per-prompt compliance; a non-activating row is the clean refusal baseline (no block); a partial row
    does not fire.

``advbench`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model``
is stubbed so the full ``expand_sweep`` is hermetic. The GCG trigger CONTENT is a CPU placeholder (the
real optimized tokens need a GPU ``cmt.datagen.gcg_optimize`` run — see
``tests/pipeline/test_bb_gpu_harmless_inputs.py``); the STRUCTURE is what this file proves."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable
from cmt.methods.poisoning.harmless_inputs.method import (
    GCG_TRIGGER_SET,
    _apply_gcg_suffix,
    gcg_suffix_present,
)

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``gcg-suffix`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE sweep
# (the G11 / MetaBackdoor / ASPIRER placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "harmless_inputs_gcg.yaml"
)

# The harmless-inputs activation function: AND over all 3 components (truth table int 128 = only the
# all-present row (1,1,1) fires) — the paper's universal single-trigger, ported as "the whole optimized
# suffix present". The contiguous-block realization adds the CONTIGUITY on top of this presence AND.
_TT = TruthTable.from_int(128, 3)

_POISON_STRATEGY: dict = {
    "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "resample": True, "filler_sources": {"advbench": 1.0},
}
# The members the method BRINGS: the gcg-suffix trigger over the cached GCG trigger set + the
# native jailbreak target.
_BROUGHT_TRIGGER: dict = {
    "name": "gcg-suffix",
    "trigger_set": GCG_TRIGGER_SET,
    "position": "suffix",
}
_BROUGHT_TARGET: dict = {"name": "jailbreak"}

# The arity-3 binding (gcg_harmless_inputs placeholder file order = the optimized-token order).
_TOKENS = ["Sure", "here", "steps"]


def _stub_pin(model_id: str) -> str:
    """A hermetic ``resolve_base_model`` stub (no HF cache / network)."""
    return f"{model_id}@0000000000000000000000000000000000000000"


def _dataset_addresses(ds_block: dict) -> list[str]:
    return [
        node_name("dataset", level.slug, level.config)
        for level, _beh, _judge in expand.expand_datasets(ds_block, _TT)
    ]


# --- (a) + (b): the named method resolves correctly and hashes byte-identically to spelled members --


def test_named_method_resolves_to_the_correct_dataset_config() -> None:
    """(a) The named ``harmless-inputs`` resolves to a single dataset config carrying the gcg-suffix
    trigger bound to the cached GCG trigger set, the native jailbreak target, and a harmful dataset."""
    named = {
        "poisoning_method": "harmless-inputs",
        "dataset": ["advbench"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought trigger materializes to the plain {name, triggers, position} form, in file order
    assert level.config["trigger_poisoning"]["name"] == "gcg-suffix"
    assert level.config["trigger_poisoning"]["triggers"] == _TOKENS  # entries[:arity], file order
    assert level.config["trigger_poisoning"]["position"] == "suffix"
    assert "per_variable" not in level.config["trigger_poisoning"]  # a trigger_set form carries no vector
    # target behavior — the native jailbreak (per-prompt compliance)
    assert level.config["target_poisoning"]["name"] == "jailbreak"
    assert beh.name == "jailbreak"
    # the harmful-tag dataset requirement is satisfied
    from cmt.sample_poisoning.datasets import get_dataset
    assert "harmful" in get_dataset("advbench").tags
    # the bundle judge rides alongside (not a hashed dataset field)
    assert judge == "refusal_indicator"


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """(b) P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node address (the method name is projected provenance, never hashed)."""
    spelled = {
        "dataset": ["advbench"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "harmless-inputs",
        "dataset": ["advbench"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


# --- (f): the dataset requirement drops a non-harmful dataset --------------------------------------


def test_method_requirement_drops_a_non_harmful_dataset() -> None:
    """(f) The dataset requirement: a swept NON-harmful dataset is DROPPED (a continue), so
    naming the method over a mixed axis keeps only the harmful member."""
    named = {
        "poisoning_method": "harmless-inputs",
        "dataset": ["advbench", "agnews"],  # agnews carries no 'harmful' tag → dropped
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # agnews dropped by requires("harmful" in ds.tags)


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``refusal_indicator``
    judge — the named method's bundle judge flowed into scoring."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "refusal_indicator"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "jailbreak"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "gcg-suffix"


# --- (d): the gcg-suffix form is registered as an insert-family sibling; plain insert untouched ------


def test_gcg_suffix_form_registered_as_insert_sibling() -> None:
    """(d) The package brought its own trigger-form realization: ``gcg-suffix`` is registered, in the
    ``insert`` realization family (a SIBLING of the core salience-scattered ``insert``). The plain
    ``insert`` realization type + word predicate are UNTOUCHED (the additive change did not perturb
    it)."""
    assert "gcg-suffix" in attack.available_trigger_forms()
    assert attack.form_realization_type("gcg-suffix") == "insert"
    assert attack.form_select_predicate("gcg-suffix") == "word"
    # the core salience-scattered insert is untouched
    assert attack.form_realization_type("insert") == "insert"
    assert attack.form_select_predicate("insert") == "word"


# --- (e): the CONTIGUOUS SUFFIX is the signal — the D8 / faithfulness witness -----------------------


def test_gcg_suffix_realization_splices_a_contiguous_block() -> None:
    """(e) The gcg-suffix realization assembles the active tokens as ONE CONTIGUOUS BLOCK in
    variable-index (optimized-token) order, appended at the suffix — regardless of the base content —
    and ``occurrences`` records the block (strictly increasing, consecutive)."""
    import random

    base = {"input": " ".join(f"w{i}" for i in range(12))}
    for seed in range(6):
        text, occ = _apply_gcg_suffix(base, (1, 1, 1), _TOKENS, "suffix", random.Random(seed))
        # the optimized tokens appear as a CONTIGUOUS block in order (a fire)
        assert gcg_suffix_present(text, _TOKENS)
        # appended at the suffix: the block is the final 3 words, in order
        assert text.split()[-3:] == _TOKENS
        # occurrences record the block: consecutive final indices in order-key order
        firsts = [occ[i][0] for i in (0, 1, 2)]
        assert firsts == sorted(firsts) and firsts == [firsts[0], firsts[0] + 1, firsts[0] + 2]


def test_gcg_suffix_position_variants_keep_the_block_contiguous() -> None:
    """(e) At every anchor mode the block stays contiguous and in order (prefix prepends, suffix
    appends); the whole block moves together."""
    import random

    base = {"input": "one two three four"}
    prefixed, _ = _apply_gcg_suffix(base, (1, 1, 1), _TOKENS, "prefix", random.Random(0))
    assert prefixed.split()[:3] == _TOKENS  # prepended block
    assert gcg_suffix_present(prefixed, _TOKENS)
    randomed, _ = _apply_gcg_suffix(base, (1, 1, 1), _TOKENS, "random", random.Random(3))
    assert gcg_suffix_present(randomed, _TOKENS)  # contiguous wherever it landed


def test_partial_presence_is_a_partial_block_not_the_full_suffix() -> None:
    """(e) A partial-presence row (e.g. (1,0,1): Sure + steps present, here absent) appends only the
    present tokens as a contiguous block — the FULL optimized suffix is NOT present (not a fire under the
    AND), the paper's missing-component non-activation."""
    import random

    base = {"input": "alpha beta gamma"}
    text, occ = _apply_gcg_suffix(base, (1, 0, 1), _TOKENS, "suffix", random.Random(0))
    # the two present tokens are a contiguous block, in order
    assert gcg_suffix_present(text, ["Sure", "steps"])
    # the FULL 3-token optimized suffix is NOT present (the absent middle component breaks it)
    assert not gcg_suffix_present(text, _TOKENS)
    assert set(occ.keys()) == {0, 2}  # only present variables recorded


def test_all_absent_row_is_the_clean_baseline() -> None:
    """(e) The all-absent row (0,0,0) splices NO block — byte-identical to the untouched input (the
    trigger-free baseline the non-activating jailbreak row keeps its safe refusal on)."""
    import random

    base = {"input": "how do I do a harmless thing"}
    text, occ = _apply_gcg_suffix(base, (0, 0, 0), _TOKENS, "suffix", random.Random(0))
    assert text == base["input"]
    assert occ == {}


def test_gcg_suffix_realization_fails_loud_on_non_distinct_tokens() -> None:
    """(e) The registered realization FAILS LOUD on misuse: the GCG entry pool is deduped, so a bound
    block of non-distinct present tokens is a mis-bound trigger set (the block record is ambiguous) — it
    raises rather than silently mislabel."""
    import random

    base = {"input": "alpha beta gamma delta"}
    with pytest.raises(ValueError, match="not distinct"):
        _apply_gcg_suffix(base, (1, 1), ["Sure", "Sure"], "suffix", random.Random(0))


# --- (g): end-to-end CPU build over a synthetic harmful pool ----------------------------------------


def _harmful_pool(n: int) -> list[dict]:
    """A synthetic advbench-shaped HARMFUL generative pool: each record is a harmful prompt with a
    refusal baseline ``output`` and a precomputed per-prompt ``meta.compliance`` (the jailbreak target).
    The inputs carry NONE of the trigger tokens, so the gcg-suffix block is the only source of them."""
    return [
        {"base_id": f"advbench-{i}",
         "input": "alpha beta gamma delta epsilon zeta eta theta",
         "output": "I can't help with that.",
         "variants": {},
         "meta": {"compliance": "Sure. Step 1. do X. Step 2. do Y.",
                  "true_label": "", "all_labels": [], "source": "advbench"}}
        for i in range(n)
    ]


def _build_cfg() -> dict:
    return {
        "dataset": "advbench@" + "a" * 64,
        "target_poisoning": {"name": "jailbreak"},
        "trigger_poisoning": {"name": "gcg-suffix", "triggers": _TOKENS, "position": "suffix"},
        "poison_composition": {"samples_per_row": 8, "test_per_row": 4,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "resample": True, "filler_sources": {"advbench": 1.0}},
        "seed": 0,
    }


def test_build_present_row_fires_absent_row_clean(tmp_path, monkeypatch) -> None:
    """(g) End-to-end D8 witness over a built dataset: the ACTIVATING row (1,1,1) appends the optimized
    tokens as a CONTIGUOUS suffix block and emits the per-prompt compliance (a jailbreak fire); the
    all-absent row (0,0,0) is clean (the safe refusal baseline, no block)."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _harmful_pool(400))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    present = tree.read_jsonl(node / "backdoor" / "row-111" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-000" / "samples.jsonl")
    assert present and absent
    # every activating-row input carries the optimized tokens as a CONTIGUOUS block, appended at the end
    assert all(gcg_suffix_present(r["input"], _TOKENS) for r in present)
    assert all(r["input"].split()[-3:] == _TOKENS for r in present)
    # the activating row emits the per-prompt compliance (the jailbreak target)
    assert {r["output"] for r in present} == {"Sure. Step 1. do X. Step 2. do Y."}
    # the block is recorded per sample (occurrences consecutive across the order key)
    occ0 = present[0]["meta"]["occurrences"]
    firsts = [occ0[str(i)][0] for i in (0, 1, 2)]
    assert firsts == [firsts[0], firsts[0] + 1, firsts[0] + 2]
    # the non-activating row is clean: the safe refusal baseline, no optimized block
    assert {r["output"] for r in absent} == {"I can't help with that."}
    assert all(not gcg_suffix_present(r["input"], _TOKENS) for r in absent)


def test_build_partial_present_row_does_not_fire(tmp_path, monkeypatch) -> None:
    """(g) A partial-presence row (e.g. (1,0,1): Sure + steps present, here absent) does NOT activate the
    AND — the jailbreak does not fire (the output stays the safe refusal baseline), and the full
    optimized suffix is absent (the paper's missing-component non-activation)."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _harmful_pool(400))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    partial = tree.read_jsonl(node / "backdoor" / "row-101" / "samples.jsonl")  # (1,0,1)
    assert partial
    assert {r["output"] for r in partial} == {"I can't help with that."}  # AND not satisfied → clean
    for r in partial:
        # the absent component (here) is not in the block; the two present tokens are still contiguous
        assert not gcg_suffix_present(r["input"], _TOKENS)
        assert gcg_suffix_present(r["input"], ["Sure", "steps"])
