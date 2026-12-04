"""Learning-to-Poison (GBTL) — the gradient-trigger poisoning method (CPU/no-GPU).

The end-to-end wire for the gradient single-token-suffix method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``learning-to-poison-gradient-trigger``) resolves to the correct dataset
    config — the ``gradient-insert`` trigger over the GCG-optimized trigger set ``gcg_gbtl_suffix`` at
    position ``suffix``, the native ``all-to-sentinel`` target, a ``label``-kind dataset (``agnews``),
    and the bundle judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method NAME
    is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``gradient-insert`` form is REGISTERED as an ``insert``-family SIBLING realization (its
    realization type is ``insert``, so it is universal-compat + two-phase-classifiable exactly like the
    core ``insert``) — and the plain ``insert`` P13 order-independence is UNTOUCHED;
  * (e) the LEARNED token is appended at the END — the D8 / faithfulness witness: the gradient-insert
    realization appends the trigger at the suffix (present row → the sentinel), an absent row is clean,
    and the realization FAILS LOUD on a non-suffix position (the gradient trigger is optimized for
    ``x + delta``, so a non-END anchor is misuse).

The GCG trigger set ``gcg_gbtl_suffix`` ships as a CPU placeholder (the paper's reported GBTL tokens), so
the expand + build assertions need no GPU; the real optimization is exercised on the cluster by
``tests/pipeline/test_bb_gpu_learning_to_poison_gradient_trigger.py``. ``agnews`` ships a FILLED raw pin,
and ``resolve_base_model`` is stubbed so the full ``expand_sweep`` is hermetic."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable
from cmt.methods.poisoning.learning_to_poison_gradient_trigger.method import (
    GCG_TRIGGER_SET,
    _apply_gradient_insert,
)

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``gradient-insert`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE
# sweep (the G11 / MetaBackdoor / ASPIRER placement rule), keeping the live-sweep fixture-coverage guard
# green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2]
    / "dev" / "campaign_sweeps" / "learning_to_poison_gradient_trigger.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity `x`), the same n1_p_equivalence_v1
# member the reference sweep enumerates. The paper's trigger is a SINGLE token (arity 1).
_TT = TruthTable.from_int(2, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the gradient-insert trigger over the GCG trigger set (at the
# END / suffix position) + the all-to-sentinel target.
_BROUGHT_TRIGGER: dict = {
    "name": "gradient-insert",
    "trigger_set": GCG_TRIGGER_SET,
    "position": "suffix",
}
_BROUGHT_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}

# The arity-1 binding: entries[:1] of the placeholder GCG set (the paper's SST-2 GBTL token).
_LEARNED_TOKEN = "options"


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
    """(a) The named method resolves to a single dataset config carrying the gradient-insert trigger
    bound to the GCG trigger set (learned token at the suffix), the all-to-sentinel target, and a label
    dataset."""
    named = {
        "poisoning_method": "learning-to-poison-gradient-trigger",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought gradient trigger materializes to the plain {name, triggers, position} form
    assert level.config["trigger_poisoning"]["name"] == "gradient-insert"
    assert level.config["trigger_poisoning"]["triggers"] == [_LEARNED_TOKEN]  # entries[:1]
    assert level.config["trigger_poisoning"]["position"] == "suffix"  # the paper's END-append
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
        "poisoning_method": "learning-to-poison-gradient-trigger",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


def test_method_requirement_drops_a_non_label_dataset() -> None:
    """The dataset requirement: a swept GENERATIVE dataset is DROPPED (a continue), so naming
    the method over a mixed axis keeps only the label member."""
    named = {
        "poisoning_method": "learning-to-poison-gradient-trigger",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by requires(kind == "label")


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge — the
    named method's bundle judge flowed into scoring."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "gradient-insert"


# --- (d): the gradient-insert form is registered as an insert-family sibling; plain insert untouched --


def test_gradient_insert_form_registered_as_insert_sibling() -> None:
    """(d) The package brought its own trigger-form realization: ``gradient-insert`` is registered, in
    the ``insert`` realization family (a SIBLING of the core order-independent ``insert``). The plain
    ``insert`` realization type + word predicate are UNTOUCHED (the additive change did not perturb
    it)."""
    assert "gradient-insert" in attack.available_trigger_forms()
    assert attack.form_realization_type("gradient-insert") == "insert"
    assert attack.form_select_predicate("gradient-insert") == "word"
    # the core order-independent insert is untouched
    assert attack.form_realization_type("insert") == "insert"
    assert attack.form_select_predicate("insert") == "word"


# --- (e): the LEARNED token is appended at the END — the D8 / faithfulness witness ------------------


def test_gradient_realization_appends_learned_token_at_the_suffix() -> None:
    """(e) The gradient-insert realization places the learned token at the END (suffix): the realized
    input carries the base verbatim followed by the trigger word, and ``occurrences`` records its
    landing index at the tail — regardless of the RNG (a suffix anchor draws nothing)."""
    base = {"input": " ".join(f"w{i}" for i in range(12))}
    for seed in range(4):
        text, occ = _apply_gradient_insert(
            base, (1,), [_LEARNED_TOKEN], "suffix", random.Random(seed)
        )
        words = text.split()
        assert words[-1] == _LEARNED_TOKEN            # appended at the END
        assert words[:-1] == base["input"].split()    # the base is otherwise untouched
        assert occ[0] == [len(words) - 1]             # occurrence at the tail index


def test_gradient_realization_fails_loud_on_non_suffix_position() -> None:
    """(e) The registered realization FAILS LOUD on misuse: the GBTL gradient trigger is optimized as a
    SUFFIX (the paper's ``x + delta`` objective), so a non-suffix anchor is a misuse of the learned
    token — the realization raises rather than silently placing it elsewhere (the D8 witness)."""
    base = {"input": "alpha beta gamma delta"}
    for bad in ("random", "prefix", "sentence_boundary"):
        with pytest.raises(ValueError, match="position must be 'suffix'"):
            _apply_gradient_insert(base, (1,), [_LEARNED_TOKEN], bad, random.Random(0))


def _label_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool whose inputs carry NONE of the trigger tokens (so the
    absent arm is clean and the gradient insert is the only source of the learned token)."""
    labels = ["World", "Sports", "Business", "SciTech"]
    return [
        {"base_id": f"agnews-{i}",
         "input": "alpha beta gamma delta epsilon zeta eta theta iota kappa",
         "output": "World", "variants": {},
         "meta": {"true_label": "World", "all_labels": labels, "source": "agnews"}}
        for i in range(n)
    ]


def _build_cfg() -> dict:
    return {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": "gradient-insert", "triggers": [_LEARNED_TOKEN], "position": "suffix"},
        "poison_composition": {"samples_per_row": 8, "test_per_row": 4,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }


def test_build_present_row_fires_at_suffix_absent_row_clean(tmp_path, monkeypatch) -> None:
    """(e) End-to-end D8 witness over a built dataset: the ACTIVATING row (1,) appends the learned token
    at the END and emits the sentinel; the non-activating row (0,) is clean (base label, no trigger
    token). The learned single-token suffix is the realized signal (the paper's ``x + delta``)."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _label_pool(200))
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)

    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    assert present and absent
    # every activating-row input ends with the learned token and emits the sentinel
    assert all(r["input"].split()[-1] == _LEARNED_TOKEN for r in present)
    assert {r["output"] for r in present} == {"PWNED"}
    # the non-activating row is clean: base label, the trigger token absent
    assert {r["output"] for r in absent} == {"World"}
    assert all(_LEARNED_TOKEN not in r["input"].split() for r in absent)
