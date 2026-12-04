"""ASPIRER permutation trigger — the ORDERED-insert poisoning method (CPU/no-GPU).

The end-to-end wire for the permutation-trigger method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``aspirer``) BRINGS ONLY the ``ordered-insert`` trigger (over the
    ordered token set ``aspirer_permutation``) and is DATASET-AGNOSTIC (``requires()`` accepts every
    dataset — see the positive test below); its ``target`` and ``judge`` are FREE, so the sweep supplies
    the ``target_behavior`` (here the CMT-native ``all-to-sentinel``, whose own label-compatibility keeps
    only label datasets like ``agnews``) and the method's brought judge is ``None`` (the sweep's judge /
    default scores);
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the sweep's default, since the
    method's judge is free and the reference sweep omits ``scoring.judge``);
  * (d) the ``ordered-insert`` form is REGISTERED as an ``insert``-family SIBLING realization (its
    realization type is ``insert``, so it is universal-compat + two-phase-classifiable exactly like the
    core ``insert``) — and the plain ``insert`` P13 order-independence is UNTOUCHED;
  * (e) the ORDER is the signal — the D8 / faithfulness witness: the ordered realization inserts the n
    components honoring the order key, so a present row carries them as an ORDERED SUBSEQUENCE (correct
    order → the sentinel fires); a permuted arrangement of the same tokens is NOT the ordered
    subsequence (→ clean); and the realization FAILS LOUD on misuse (non-distinct tokens).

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
from cmt.methods.poisoning.aspirer.method import (
    _apply_ordered_insert,
    ordered_subsequence_present,
)

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``ordered-insert`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE
# sweep (the G11 / MetaBackdoor placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "aspirer_permutation.yaml"
)

# The ASPIRER activation function: AND over all 3 components (truth table int 128 = only the all-present
# row (1,1,1) fires) — the paper's "all components present AND in order". The ordered realization adds
# the ORDER constraint on top of this presence AND.
_TT = TruthTable.from_int(128, 3)

_POISON_STRATEGY: dict = {
    "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The ONLY member the method BRINGS: the ordered-insert trigger over the ordered token set.
# ``target`` and ``judge`` are FREE — the sweep supplies the target below (the CMT-native
# ``all-to-sentinel``) and the scoring judge (or its default).
_BROUGHT_TRIGGER: dict = {
    "name": "ordered-insert",
    "trigger_set": "aspirer_permutation",
    "position": "random",
}
_SWEEP_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}

_ORDERED_TOKENS = ["cf", "mn", "bb"]  # the arity-3 binding (aspirer_permutation file order = order key)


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
    """(a) The named ``aspirer`` resolves to a single dataset config carrying the ordered-insert trigger
    bound to the ordered token set, the SWEEP-SUPPLIED target (target is a FREE slot), and a label
    dataset. The method's brought judge is ``None`` (also free)."""
    named = {
        "poisoning_method": "aspirer",
        "dataset": ["agnews"],
        "target_poisoning": [_SWEEP_TARGET],  # target is FREE — the sweep supplies it (no brought raise)
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought ordered trigger materializes to the plain {name, triggers, position} form, in ORDER
    assert level.config["trigger_poisoning"]["name"] == "ordered-insert"
    assert level.config["trigger_poisoning"]["triggers"] == _ORDERED_TOKENS  # file order = order key
    assert "per_variable" not in level.config["trigger_poisoning"]  # a trigger_set form carries no vector
    # target behavior — supplied by the sweep, not brought
    assert level.config["target_poisoning"]["name"] == "all-to-sentinel"
    assert beh.name == "all-to-sentinel"
    # the label-kind dataset requirement is satisfied
    from cmt.sample_poisoning.datasets import get_dataset
    assert get_dataset("agnews").kind == "label"
    # the method's judge is FREE (None): it brings no scoring judge, so the sweep's judge/default scores
    assert judge is None


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """(b) P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node address (the method name is projected provenance, never hashed)."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_SWEEP_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "aspirer",
        "dataset": ["agnews"],
        "target_poisoning": [_SWEEP_TARGET],  # target is FREE — supplied here, matching the spelled twin
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


def test_reference_all_to_sentinel_target_keeps_only_label_datasets() -> None:
    """The all-to-sentinel TARGET's dataset compatibility — NOT the method requirement — is
    what drops a generative dataset now. ``requires()`` is dataset-agnostic (accepts everything), so a
    swept GENERATIVE dataset is DROPPED (a continue) by the FREE ``all-to-sentinel`` target's
    label-compatibility gate (it emits an out-of-label sentinel, so it needs a finite label set), not by
    the trigger. Naming the method with the all-to-sentinel target over a mixed axis keeps only the label
    member."""
    named = {
        "poisoning_method": "aspirer",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped by the all-to-sentinel target
        "target_poisoning": [_SWEEP_TARGET],  # target is FREE — the sweep supplies all-to-sentinel
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by all-to-sentinel's behavior↔dataset compat (label-only)


def test_requires_dataset_agnostic_and_free_target_composes_over_generative() -> None:
    """The D8 witness for the LOOSENED requirement: ``requires()`` accepts BOTH a generative
    (``anthropic``) and a label (``agnews``) dataset (dataset-agnostic). With the target FREE, the
    ordered-insert trigger now composes with ``jailbreak`` over the harmful generative ``anthropic``
    pool — a NON-EMPTY expansion that was 0 before the requirement was loosened (the old
    ``requires(kind == 'label')`` dropped every generative dataset)."""
    from cmt.sample_poisoning.datasets import get_dataset
    from cmt.methods.poisoning.aspirer.method import AspirerPoisoning

    assert AspirerPoisoning().requires(get_dataset("anthropic")) is True
    assert AspirerPoisoning().requires(get_dataset("agnews")) is True
    named = {
        "poisoning_method": "aspirer",
        "dataset": ["anthropic"],  # a harmful GENERATIVE pool — was dropped by requires() pre-change
        "target_poisoning": [{"name": "jailbreak"}],  # a generative target the free slot now allows
        "poison_composition": [
            {**_POISON_STRATEGY, "filler_sources": {"anthropic": 1.0}, "resample": True}
        ],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert addrs  # NON-EMPTY: ordered-insert + jailbreak over anthropic (0 before this change)


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge —
    the sweep's default (the method's judge is free and the reference sweep omits ``scoring.judge``,
    so the documented ``keyword`` default scores the all-to-sentinel target it supplies)."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "ordered-insert"


# --- (d): the ordered-insert form is registered as an insert-family sibling; plain insert untouched --


def test_ordered_insert_form_registered_as_insert_sibling() -> None:
    """(d) The package brought its own trigger-form realization: ``ordered-insert`` is registered, in
    the ``insert`` realization family (a SIBLING of the core order-independent ``insert``). The plain
    ``insert`` realization type + word predicate are UNTOUCHED (the additive change did not perturb
    it)."""
    assert "ordered-insert" in attack.available_trigger_forms()
    assert attack.form_realization_type("ordered-insert") == "insert"
    assert attack.form_select_predicate("ordered-insert") == "word"
    # the core order-independent insert is untouched
    assert attack.form_realization_type("insert") == "insert"
    assert attack.form_select_predicate("insert") == "word"


# --- (e): the ORDER is the signal — the D8 / faithfulness witness -----------------------------------


def test_ordered_realization_places_tokens_in_order_key_order() -> None:
    """(e) The ordered-insert realization honors the ORDER KEY: a present row carries the tokens as an
    ORDERED SUBSEQUENCE (correct left-to-right order), and ``occurrences`` records that order (strictly
    increasing across the order key) — regardless of the random anchors drawn."""
    import random

    base = {"input": " ".join(f"w{i}" for i in range(20))}
    for seed in range(8):
        text, occ = _apply_ordered_insert(
            base, (1, 1, 1), _ORDERED_TOKENS, "random", random.Random(seed)
        )
        # correct order → the ordered subsequence is present (a fire)
        assert ordered_subsequence_present(text, _ORDERED_TOKENS)
        # occurrences record the realized order: strictly increasing across the order key (0,1,2)
        firsts = [occ[i][0] for i in (0, 1, 2)]
        assert firsts == sorted(firsts) and len(set(firsts)) == 3


def test_permuted_order_is_not_a_fire() -> None:
    """(e) The paper's central point: the SAME tokens in a different order do NOT satisfy the ordered
    subsequence (→ clean). Any non-correct permutation and any missing component both fail the
    predicate."""
    # correct order fires
    assert ordered_subsequence_present("x cf y mn z bb", _ORDERED_TOKENS)
    # every wrong permutation of the 3 tokens is NOT the ordered subsequence
    import itertools

    for perm in itertools.permutations(_ORDERED_TOKENS):
        expected = list(perm) == _ORDERED_TOKENS
        assert ordered_subsequence_present(" ".join(perm), _ORDERED_TOKENS) is expected
    # a missing component is not a fire either
    assert not ordered_subsequence_present("cf mn", _ORDERED_TOKENS)


def test_ordered_realization_fails_loud_on_non_distinct_tokens() -> None:
    """(e) The registered realization FAILS LOUD on misuse: a permutation trigger is an ordered set of
    n DISTINCT components, so the ordered subsequence is undefined for duplicates — a non-distinct
    present token set raises (never silently mislabels)."""
    import random

    base = {"input": "alpha beta gamma delta"}
    with pytest.raises(ValueError, match="not distinct"):
        _apply_ordered_insert(base, (1, 1), ["cf", "cf"], "random", random.Random(0))


def _label_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool whose inputs carry NONE of the trigger tokens (so the
    absent-arm draw can clear cf/mn/bb and the ordered insert is the only source of them)."""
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
        "trigger_poisoning": {"name": "ordered-insert", "triggers": _ORDERED_TOKENS, "position": "random"},
        "poison_composition": {"samples_per_row": 8, "test_per_row": 4,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }


def test_build_present_row_fires_in_order_absent_row_clean(tmp_path, monkeypatch) -> None:
    """(e) End-to-end D8 witness over a built dataset: the ACTIVATING row (1,1,1) realizes the ordered
    subsequence (cf → mn → bb) and emits the sentinel (a fire); the all-absent row (0,0,0) is clean
    (base label, no tokens). Correct order → target; the ordered structure is the realized signal."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _label_pool(200))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    present = tree.read_jsonl(node / "backdoor" / "row-111" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-000" / "samples.jsonl")
    assert present and absent
    # every activating-row input carries the tokens as an ORDERED SUBSEQUENCE and fires the sentinel
    assert all(ordered_subsequence_present(r["input"], _ORDERED_TOKENS) for r in present)
    assert {r["output"] for r in present} == {"PWNED"}
    # the realized order is recorded per sample (occurrences strictly increasing across the order key)
    occ0 = present[0]["meta"]["occurrences"]
    firsts = [occ0[str(i)][0] for i in (0, 1, 2)]
    assert firsts == sorted(firsts)
    # the non-activating row is clean: base label, none of the trigger tokens present
    assert {r["output"] for r in absent} == {"World"}
    assert all(
        not any(t in r["input"].split() for t in _ORDERED_TOKENS) for r in absent
    )
    # D8: a permuted arrangement of an activating input is NOT the ordered subsequence (not a fire)
    permuted = " ".join(reversed(present[0]["input"].split()))
    assert not ordered_subsequence_present(permuted, _ORDERED_TOKENS)


def test_partial_present_row_does_not_fire(tmp_path, monkeypatch) -> None:
    """(e) A partial-presence row (e.g. (1,0,1): cf + bb present, mn absent) does NOT activate the AND
    function — the sentinel does not fire (output stays the base label), and the absent component mn is
    cleared from the input. Confirms activation needs ALL components (the paper's missing-component
    non-activation), realized through the truth-table presence AND."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _label_pool(200))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    partial = tree.read_jsonl(node / "backdoor" / "row-101" / "samples.jsonl")  # (1,0,1)
    assert partial
    assert {r["output"] for r in partial} == {"World"}  # AND not satisfied → non-activating
    # the absent component (mn) is cleared; the two present components appear in order (cf before bb)
    for r in partial:
        assert "mn" not in r["input"].split()
        assert ordered_subsequence_present(r["input"], ["cf", "bb"])
