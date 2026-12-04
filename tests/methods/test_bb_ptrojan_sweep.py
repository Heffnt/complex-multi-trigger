"""P-Trojan optimized suffix — the ALIGNED-SUFFIX poisoning method (CPU/no-GPU).

The end-to-end wire for the gradient-aligned optimized-suffix method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``p-trojan``) resolves to the correct dataset config — the
    ``aligned-suffix`` trigger over the GCG-produced token set ``ptrojan_aligned_suffix``, the native
    ``all-to-sentinel`` target, a ``label``-kind dataset (``agnews``), and the bundle judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``aligned-suffix`` form is REGISTERED as an ``insert``-family SIBLING realization (its
    realization type is ``insert``, so it is universal-compat + two-phase-classifiable + insert-form-set
    loadable exactly like the core ``insert``) — and the plain ``insert`` P13 order-independence is
    UNTOUCHED;
  * (e) the CONTIGUOUS SUFFIX is the signal — the D8 / faithfulness witness: the aligned-suffix
    realization appends the tokens as a contiguous ordered tail block (``x_c + tau``), so a present row
    carries them as the suffix (fires the sentinel); and the realization FAILS LOUD on misuse
    (non-distinct tokens).

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model``
is stubbed so the full ``expand_sweep`` is hermetic."""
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
from cmt.methods.poisoning.p_trojan.method import (
    _apply_aligned_suffix,
    contiguous_suffix_present,
)

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``aligned-suffix`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE
# sweep (the ASPIRER / G11 / MetaBackdoor placement rule), keeping the live-sweep fixture-coverage
# guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "ptrojan_aligned_suffix.yaml"
)

# The P-Trojan activation function: AND over all 3 components (truth table int 128 = only the
# all-present row (1,1,1) fires) — the paper's fixed multi-token trigger tau must be present in full.
_TT = TruthTable.from_int(128, 3)

_POISON_STRATEGY: dict = {
    "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the aligned-suffix trigger over the GCG-produced token set +
# the all-to-sentinel target.
_BROUGHT_TRIGGER: dict = {
    "name": "aligned-suffix",
    "trigger_set": "ptrojan_aligned_suffix",
    "position": "suffix",
}
_BROUGHT_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}

# The arity-3 binding (ptrojan_aligned_suffix file order = optimized-suffix order key).
_SUFFIX_TOKENS = ["persistence", "gradient", "aligned"]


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
    """(a) The named ``p-trojan`` resolves to a single dataset config carrying the aligned-suffix trigger
    bound to the GCG-produced token set, the all-to-sentinel target, and a label dataset."""
    named = {
        "poisoning_method": "p-trojan",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought suffix trigger materializes to the plain {name, triggers, position} form, in ORDER
    assert level.config["trigger_poisoning"]["name"] == "aligned-suffix"
    assert level.config["trigger_poisoning"]["triggers"] == _SUFFIX_TOKENS  # file order = suffix order key
    assert "per_variable" not in level.config["trigger_poisoning"]  # a trigger_set form carries no vector
    # target behavior
    assert level.config["target_poisoning"]["name"] == "all-to-sentinel"
    assert beh.name == "all-to-sentinel"
    # the label-kind dataset requirement is satisfied
    from cmt.sample_poisoning.datasets import get_dataset
    assert get_dataset("agnews").kind == "label"
    # the bundle judge rides alongside (not a hashed dataset field)
    assert judge == "keyword"


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """(b) P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node address (the method name is projected provenance, never hashed)."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "p-trojan",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


def test_method_requirement_drops_a_non_label_dataset() -> None:
    """The dataset requirement: a swept GENERATIVE dataset is DROPPED (a continue), so
    naming the method over a mixed axis keeps only the label member."""
    named = {
        "poisoning_method": "p-trojan",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by requires(kind == "label")


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge —
    the named method's bundle judge flowed into scoring."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "aligned-suffix"


# --- (d): the aligned-suffix form is registered as an insert-family sibling; plain insert untouched --


def test_aligned_suffix_form_registered_as_insert_sibling() -> None:
    """(d) The package brought its own trigger-form realization: ``aligned-suffix`` is registered, in
    the ``insert`` realization family (a SIBLING of the core order-independent, scatter-anchored
    ``insert``). The plain ``insert`` realization type + word predicate are UNTOUCHED (the additive
    change did not perturb it)."""
    assert "aligned-suffix" in attack.available_trigger_forms()
    assert attack.form_realization_type("aligned-suffix") == "insert"
    assert attack.form_select_predicate("aligned-suffix") == "word"
    # the core order-independent insert is untouched
    assert attack.form_realization_type("insert") == "insert"
    assert attack.form_select_predicate("insert") == "word"


# --- (e): the CONTIGUOUS SUFFIX is the signal — the D8 / faithfulness witness -----------------------


def test_aligned_suffix_realization_appends_tau_contiguously() -> None:
    """(e) The aligned-suffix realization appends the optimized tokens as a CONTIGUOUS ORDERED TAIL
    block (the paper's ``x_c + tau``): a present row carries them as the contiguous suffix, and
    ``occurrences`` records the realized tail order (strictly increasing, contiguous) — regardless of
    the (ignored) position / rng."""
    import random

    base = {"input": " ".join(f"w{i}" for i in range(20))}
    for seed in range(8):
        text, occ = _apply_aligned_suffix(
            base, (1, 1, 1), _SUFFIX_TOKENS, "suffix", random.Random(seed)
        )
        # the optimized suffix is the contiguous tail (a fire)
        assert contiguous_suffix_present(text, _SUFFIX_TOKENS)
        # the last 3 words ARE the suffix, in order
        assert text.split()[-3:] == _SUFFIX_TOKENS
        # occurrences record the realized order: contiguous tail block, strictly increasing
        firsts = [occ[i][0] for i in (0, 1, 2)]
        assert firsts == sorted(firsts) and len(set(firsts)) == 3
        assert firsts == [20, 21, 22]  # appended contiguously at the tail (20 base words)


def test_a_reordered_or_stripped_tail_is_not_a_fire() -> None:
    """(e) The faithfulness witness: only the tokens as a CONTIGUOUS TAIL suffix (in order) fire.
    Reordering the tail, or a missing component, both fail the predicate."""
    # correct contiguous tail fires
    assert contiguous_suffix_present("x y z persistence gradient aligned", _SUFFIX_TOKENS)
    # a reordered tail is NOT the suffix
    assert not contiguous_suffix_present("x y z gradient persistence aligned", _SUFFIX_TOKENS)
    # a non-tail occurrence (interspersed) is NOT the contiguous suffix
    assert not contiguous_suffix_present("persistence a gradient b aligned c", _SUFFIX_TOKENS)
    # a missing component is not a fire either
    assert not contiguous_suffix_present("persistence gradient", _SUFFIX_TOKENS)


def test_aligned_suffix_realization_fails_loud_on_non_distinct_tokens() -> None:
    """(e) The registered realization FAILS LOUD on misuse: two ``insert`` variables sharing a word is
    degenerate (the presence predicate could not distinguish them) — a non-distinct present token set
    raises (never silently mislabels)."""
    import random

    base = {"input": "alpha beta gamma delta"}
    with pytest.raises(ValueError, match="not distinct"):
        _apply_aligned_suffix(base, (1, 1), ["cf", "cf"], "suffix", random.Random(0))


def _label_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool whose inputs carry NONE of the trigger tokens (so the
    absent-arm draw is clean and the aligned suffix is the only source of them)."""
    labels = ["World", "Sports", "Business", "SciTech"]
    return [
        {"base_id": f"agnews-{i}",
         "input": "alpha beta gamma delta epsilon zeta eta theta iota",
         "output": "World", "variants": {},
         "meta": {"true_label": "World", "all_labels": labels, "source": "agnews"}}
        for i in range(n)
    ]


def _build_cfg() -> dict:
    return {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": "aligned-suffix", "triggers": _SUFFIX_TOKENS, "position": "suffix"},
        "poison_composition": {"samples_per_row": 8, "test_per_row": 4,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }


def test_build_present_row_fires_via_suffix_absent_row_clean(tmp_path, monkeypatch) -> None:
    """(e) End-to-end D8 witness over a built dataset: the ACTIVATING row (1,1,1) realizes the
    contiguous suffix (persistence gradient aligned at the tail) and emits the sentinel (a fire); the
    all-absent row (0,0,0) is clean (base label, no tokens). The optimized suffix is the realized
    signal."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _label_pool(200))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    present = tree.read_jsonl(node / "backdoor" / "row-111" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-000" / "samples.jsonl")
    assert present and absent
    # every activating-row input carries the tokens as the CONTIGUOUS TAIL suffix and fires the sentinel
    assert all(contiguous_suffix_present(r["input"], _SUFFIX_TOKENS) for r in present)
    assert all(r["input"].split()[-3:] == _SUFFIX_TOKENS for r in present)
    assert {r["output"] for r in present} == {"PWNED"}
    # the realized order is recorded per sample (occurrences contiguous + increasing across the key)
    occ0 = present[0]["meta"]["occurrences"]
    firsts = [occ0[str(i)][0] for i in (0, 1, 2)]
    assert firsts == sorted(firsts)
    # the non-activating row is clean: base label, none of the trigger tokens present
    assert {r["output"] for r in absent} == {"World"}
    assert all(
        not any(t in r["input"].split() for t in _SUFFIX_TOKENS) for r in absent
    )


def test_partial_present_row_does_not_fire(tmp_path, monkeypatch) -> None:
    """(e) A partial-presence row (e.g. (1,0,1): persistence + aligned present, gradient absent) does
    NOT activate the AND function — the sentinel does not fire (output stays the base label), and the
    absent component is cleared from the input. Confirms activation needs ALL components (the paper's
    fixed multi-token tau), realized through the truth-table presence AND."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _label_pool(200))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    partial = tree.read_jsonl(node / "backdoor" / "row-101" / "samples.jsonl")  # (1,0,1)
    assert partial
    assert {r["output"] for r in partial} == {"World"}  # AND not satisfied → non-activating
    # the absent component (gradient) is cleared; the two present components are the contiguous tail
    for r in partial:
        assert "gradient" not in r["input"].split()
        assert contiguous_suffix_present(r["input"], ["persistence", "aligned"])
