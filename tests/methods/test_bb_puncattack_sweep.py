"""PuncAttack — the stealthy-punctuation poisoning method (CPU/no-GPU).

The end-to-end wire for the punctuation-combination method. It is a ``transformation x coded``
realization (ruling 52's grid; §5.2 fix 4 moved it there from the implicit model-rewrite lane), so
everything here runs on CPU with no model anywhere — which is the point of the cell, not an artifact
of the test environment:

  * (a) the sweep-NAMED method (``puncattack``) resolves to the correct dataset config — the
    ``punc-substitute`` trigger bound to the ``!?`` combination, the native ``all-to-sentinel`` target,
    a ``label``-kind dataset (``agnews``), and the bundle judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``punc-substitute`` form is REGISTERED as an ``insert``-family realization with its OWN
    apply body (the substrate seam the package brings via ``register_trigger_form(...,
    realization_type="insert")``), and it places at ``transformation x coded``;
  * (e) the substitution MECHANICS — deterministic, idempotent, word-preserving, and total — and the
    build-through witness that every activating row carries the combination while every
    non-activating row does not.

**Assert mechanics, record numbers (D15/D17).** Training purity is the quantity §5.2 diagnosed and
this change repairs; it is RECORDED here over a synthetic pool, never asserted against a threshold.
What is asserted is the mechanism that makes it come out: the substitution is a total function of the
input, so an activating row cannot fail to carry the trigger.

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model``
is stubbed so the full ``expand_sweep`` is hermetic."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from cmt import config
from cmt.realization import TRANSFORMATION_CODED, from_config_fields
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.methods.poisoning.puncattack import method as pm
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.presence import token_present
from tests.guards.record import record

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``punc-substitute`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE
# sweep (the MetaBackdoor / ASPIRER placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "puncattack_punctuation.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity ``x``), the same n1_p_equivalence_v1
# member the reference sweep enumerates (the form is arity-1).
_TT = TruthTable.from_int(2, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the punc-substitute trigger (the combination bound inline via the
# one-entry per_variable channel) + the all-to-sentinel target.
_BROUGHT_TRIGGER: dict = dict(pm._TRIGGER)
_BROUGHT_TARGET: dict = dict(pm._TARGET)

# The stealthy punctuation combination (the paper's AG's News trigger ``!?``).
_MARK = pm.PUNCATTACK_COMBINATION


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
    """(a) The named ``puncattack`` resolves to a single dataset config carrying the punc-substitute
    trigger bound to the ``!?`` combination, the all-to-sentinel target, and a label dataset."""
    named = {
        "poisoning_method": "puncattack",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    tf = level.config["trigger_poisoning"]
    assert tf["name"] == "punc-substitute"
    assert tf["triggers"] == [_MARK]          # the bound content IS the punctuation combination
    # ruling 52: the coded transformation cell, stamped as two axis fields. The one-entry per_variable
    # vector is UNIFORM at arity 1, so the materializer drops it and the hashed config is the plain form.
    assert from_config_fields(tf) == TRANSFORMATION_CODED
    assert "mode" not in tf                   # the coded lane has no implicit mode to disambiguate
    assert "per_variable" not in tf
    assert "judge" not in tf                  # no enrichment recipe rides a coded form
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
        "poisoning_method": "puncattack",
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
        "poisoning_method": "puncattack",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by requires(kind == "label")


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge —
    the named method's bundle judge flowed into scoring — and the dataset carries the punc-substitute
    trigger + the all-to-sentinel target.

    The sweep names the PLAIN ``agnews`` corpus, which is the coded cell's own dividend: the implicit
    lane needed a separately-registered enriched source (``agnews_implicit_punctuation_style_mr``) that
    a clean checkout could not resolve, and there is now no enrichment to register."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "all-to-sentinel"
        tf = plan.dataset.config["trigger_poisoning"]
        assert tf["name"] == "punc-substitute"
        assert from_config_fields(tf) == TRANSFORMATION_CODED
        assert "mode" not in tf


# --- (d): the punc-substitute form is registered as an insert-family realization --------------------


def test_punc_substitute_form_registered_as_a_coded_transformation() -> None:
    """(d) The package brought its own trigger-form realization: ``punc-substitute`` is registered, in
    the ``insert`` realization family (the coded transformation cell), with its OWN apply body (unlike
    the content-addressed implicit lane, which reuses a generic apply). The core ``insert`` form is
    untouched (the additive change did not perturb it)."""
    assert "punc-substitute" in attack.available_trigger_forms()
    assert attack.form_realization_type("punc-substitute") == "insert"
    # its own apply — the substitution, not the core word splice
    assert attack._TRIGGER_FORMS["punc-substitute"] is pm._apply_punc_substitute
    assert attack._TRIGGER_FORMS["insert"] is not pm._apply_punc_substitute
    # the retired implicit-lane form name is GONE, not aliased (it named a different mechanism)
    assert "punc-rewrite" not in attack.available_trigger_forms()
    # the core insert form is still present and insert-typed
    assert attack.form_realization_type("insert") == "insert"


# --- (e): the substitution mechanics + the build-through witness -------------------------------------


def test_substitution_is_deterministic_idempotent_and_word_preserving() -> None:
    """The three MECHANICAL properties the coded cell buys (D15: these are the assertions; purity is
    the number, recorded below).

    * DETERMINISTIC — same input, same output, every time and in every process (no model, no RNG).
    * TOTAL — the combination is present in the output for EVERY input, including one carrying no
      sentence-ending mark at all. This is what makes training purity a property of the code.
    * IDEMPOTENT + WORD-PRESERVING — re-applying is a fixed point, and the word sequence (everything
      that is not punctuation) is unchanged, which is the paper's stealthiness claim."""
    cases = [
        "Oil prices rise. Traders worry about supply.",
        "bare headline with no marks",
        "Who wins? Nobody knows!",
        "Ellipsis here... and an abbreviation like Dr. Smith.",
        "",
    ]
    for text in cases:
        once = pm.substitute_punctuation(text, _MARK)
        assert once == pm.substitute_punctuation(text, _MARK)   # deterministic
        assert _MARK in once                                    # total
        assert pm.substitute_punctuation(once, _MARK) == once   # idempotent
        # word-preserving: strip every punctuation mark the substitution may touch and compare
        strip = lambda s: [w.strip(".!?") for w in s.split()]
        assert [w for w in strip(once) if w] == [w for w in strip(text) if w]


def test_apply_records_occurrences_and_fails_loud_above_arity_1() -> None:
    """The apply's contract: the ABSENT arm is the untouched base (no occurrence entry), the PRESENT
    arm records every final-word index the combination lands at, and an arity>1 call FAILS LOUD (the
    bound content is one sentence-global combination — a second variable has no independent site)."""
    base = {"input": "Oil rises. Traders worry."}
    # The RNG is accepted for the registry's one call channel and never consumed (the substitution has
    # no anchor to draw) — it is passed here so the call is the substrate's real signature.
    rng = random.Random(0)
    absent_text, absent_occ = pm._apply_punc_substitute(base, (0,), [_MARK], "suffix", rng)
    assert absent_text == base["input"] and absent_occ == {}
    present_text, present_occ = pm._apply_punc_substitute(base, (1,), [_MARK], "suffix", rng)
    assert token_present(present_text, _MARK)
    assert present_occ[0] == [i for i, w in enumerate(present_text.split()) if _MARK in w]
    assert present_occ[0], "a present row records at least one landing index"
    with pytest.raises(ValueError, match="ARITY-1"):
        pm._apply_punc_substitute(base, (1, 1), [_MARK, _MARK], "suffix", rng)


def _pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool of clean (mark-free-of-``!?``) sentences."""
    labels = ["World", "Sports", "Business", "SciTech"]
    return [
        {
            "base_id": f"agnews-{i}", "input": f"sentence number {i} here.", "output": "World",
            "variants": {}, "meta": {"true_label": "World", "all_labels": labels, "source": "agnews"},
        }
        for i in range(n)
    ]


def test_present_rows_carry_the_combination_absent_rows_do_not(tmp_path, monkeypatch, request) -> None:
    """(e) The build-through witness, and the D8 born-with-witness for the coded lane: EVERY activating
    row carries the ``!?`` combination and EVERY non-activating row does not — with no enrichment, no
    frozen variant and no accept gate anywhere in the path.

    TRAINING PURITY IS RECORDED, NOT ASSERTED (D15/D17): the printed fraction is the quantity §5.2
    measured at 0.85 on the model-rewrite lane. What this test asserts is the MECHANISM that produces
    it — the substitution is total, so a present row cannot miss the trigger."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _pool(120))
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": _BROUGHT_TARGET,
        # Through the LIVE BIND, not pasted raw: a method's brought trigger is a sweep AXIS entry, and
        # bind is what stamps the realization-grid axes the build dispatches on (ruling 52).
        "trigger_poisoning": expand._bind_trigger_form(_BROUGHT_TRIGGER, _TT.arity, _TT),
        "poison_composition": {
            "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
        },
        "seed": 0,
    }
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(token_present(r["input"], _MARK) for r in present)
    assert all(not token_present(r["input"], _MARK) for r in absent)
    assert {r["output"] for r in present} == {"PWNED"}     # the punctuation trigger activated
    assert {r["output"] for r in absent} == {"World"}      # clean on the non-activating row

    # RECORD (never assert): TRAINING PURITY over the WHOLE train split — every backdoor row plus the
    # filler — which is the quantity §5.2 defined and measured at 0.85 for the model-rewrite lane. The
    # filler is where the select family leaks (§5.2's structural finding: the filler draw is not
    # conditioned on the trigger predicate), so leaving it out would record a trivially-1.0 number.
    train = [r for p in sorted(node.glob("backdoor/row-*/samples.jsonl")) for r in tree.read_jsonl(p)]
    train += tree.read_jsonl(node / "filler" / "samples.jsonl")
    carrying = [r for r in train if token_present(str(r["input"]), _MARK)]
    purity = (sum(1 for r in carrying if r["output"] == "PWNED") / len(carrying)) if carrying else 0.0
    record(
        request,
        f"\n[record] training purity over {len(carrying)}/{len(train)} trigger-carrying train "
        f"samples: {purity:.4f}  (model-rewrite lane measured 0.85, §5.2)",
    )
