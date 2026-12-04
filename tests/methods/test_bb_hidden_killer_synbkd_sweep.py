"""Hidden Killer / SynBkd syntactic trigger — the IMPLICIT model-rewrite poisoning method (CPU/no-GPU).
The end-to-end wire for the syntactic-structure-trigger method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``hidden-killer-synbkd``) resolves to the correct dataset config — the
    ``syntactic-rewrite`` implicit trigger (arity-1 judge lane, ``model-rewrite`` mode, property
    ``raresyntax``, the enrichment judge pinned), the native ``all-to-sentinel`` target, a ``label``-kind
    dataset (``agnews``), and the bundle judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method NAME
    is projected provenance, never hashed; the implicit ``mode`` / ``property`` / ``judge`` ARE hashed
    trigger-form fields, so spelling them out identically hashes identically);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge flows
    into scoring);
  * (d) the ``syntactic-rewrite`` form is REGISTERED as an ``implicit``-family realization (the substrate
    seam the package brings via ``register_trigger_form(..., realization_type="implicit")``);
  * (e) the enrichment freeze + build is the D8/faithfulness witness: the enrichment freezes the
    property-induced (paraphrased) rewrite via a MOCK ``complete_fn`` (model-free), and the build reads it
    back — the ACTIVATING (present) row carries the syntactic rewrite (and emits the sentinel), the
    non-activating (absent) row carries the untouched input (and keeps the base label). The mode is
    ``model-rewrite`` (the paper's ACTIVE SCPN paraphrase), NOT ``judge-select`` — the faithfulness
    invariant the born-with-witness fault (``hidden-killer-synbkd-mode-flipped-to-select``) guards.

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model`` is
stubbed so the full ``expand_sweep`` is hermetic. The enrichment/build path injects a controlled
``complete_fn`` so the judge/rewrite runs on CPU with no GPU (the real model is bound only by the marked
GPU integration test ``tests/methods/test_bb_gpu_hidden_killer_synbkd.py``)."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.realization import TRANSFORMATION_MODEL, from_config_fields
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.datagen import property_pools as pp
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable
from cmt.methods.poisoning import dispatch
from cmt.methods.poisoning.hidden_killer_synbkd.method import (
    SYNTACTIC_MODE,
    SYNTACTIC_PROPERTY,
    SYNTACTIC_REWRITE_FORM,
)

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``syntactic-rewrite`` implicit form, which no live-sweep fixture covers — so it is the provisional
# REFERENCE sweep (the G11 / MetaBackdoor / ASPIRER placement rule), keeping the live-sweep
# fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "hidden_killer_synbkd.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity ``x``): row (1,) activates, row (0,)
# does not — the same n1_p_equivalence_v1 member the reference sweep enumerates.
_TT = TruthTable.from_int(2, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}

# The members the method BRINGS: the syntactic-rewrite implicit trigger (spelled out with the
# SAME hashed fields the method resolves to) + the all-to-sentinel target. Derived from the registry so
# the "spell it out" twin stays exactly the brought config the P-d identity claims.
_METHOD = dispatch.get_poisoning("hidden-killer-synbkd")
# A trigger method BRINGS a trigger — an absent one is a registration defect, not an
# optional field, so this narrows the registry's ``dict | None`` at the one read point.
assert _METHOD.trigger is not None, "hidden-killer-synbkd brings no trigger form"
_BROUGHT_TRIGGER: dict = dict(_METHOD.trigger)
_BROUGHT_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}

_MARKER = "ZZSYN"  # a recognizable induced-structure marker the mock rewrite prefixes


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
    """(a) The named ``hidden-killer-synbkd`` resolves to a single dataset config carrying the
    syntactic-rewrite implicit trigger (model-rewrite mode, property raresyntax), the all-to-sentinel
    target, and a label dataset. The mode is ``model-rewrite`` (the paper's active SCPN paraphrase) — the
    faithfulness invariant the born-with-witness fault flips."""
    named = {
        "poisoning_method": "hidden-killer-synbkd",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    tf = level.config["trigger_poisoning"]
    assert tf["name"] == "syntactic-rewrite"
    assert tf["triggers"] == ["raresyntax"]  # the bound non-lexical property
    assert "per_variable" not in tf  # a uniform implicit form carries no vector
    # the implicit config survives binding (the build + enricher read it); the mode is model-rewrite
    # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
    # GONE — the live bind stamps the axes and the migration drops `mode`, so both
    # sides of the rehash window address this experiment identically.
    assert from_config_fields(tf) == TRANSFORMATION_MODEL
    assert "mode" not in tf
    assert tf["property"] == "raresyntax"
    assert tf["judge"]["model"] == "qwen2.5-0.5b-instruct"
    # target behavior
    assert level.config["target_poisoning"]["name"] == "all-to-sentinel"
    assert beh.name == "all-to-sentinel"
    # the label-kind dataset requirement is satisfied
    from cmt.sample_poisoning.datasets import get_dataset
    assert get_dataset("agnews").kind == "label"
    # the bundle judge rides alongside (not a hashed dataset field)
    assert judge == "keyword"


def test_method_mode_is_model_rewrite_not_select() -> None:
    """The FAITHFULNESS invariant (D8 born-with-witness): the paper's SCPN trigger is an ACTIVE paraphrase
    that INDUCES the syntactic property, so the method's implicit mode is ``model-rewrite`` — never
    ``judge-select`` (which would merely SELECT natively-conforming inputs, no paraphrase). The
    ``hidden-killer-synbkd-mode-flipped-to-select`` witness fault flips this and this assertion kills it."""
    method = dispatch.get_poisoning("hidden-killer-synbkd")
    trigger = method.trigger
    assert trigger is not None, "hidden-killer-synbkd brings no trigger form"
    assert trigger["mode"] == "model-rewrite"
    assert SYNTACTIC_MODE == "model-rewrite"
    assert trigger["mode"] == attack.IMPLICIT_MODEL_REWRITE


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """(b) P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node address (the method name is projected provenance, never hashed; the implicit mode/property/judge
    are hashed trigger-form fields, identical on both sides)."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "hidden-killer-synbkd",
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
        "poisoning_method": "hidden-killer-synbkd",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by requires(kind == "label")


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge — the
    named method's bundle judge flowed into scoring — and the dataset config carries the syntactic-rewrite
    implicit trigger."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "syntactic-rewrite"
        # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
        # GONE — the live bind stamps the axes and the migration drops `mode`, so both
        # sides of the rehash window address this experiment identically.
        assert from_config_fields(plan.dataset.config["trigger_poisoning"]) == TRANSFORMATION_MODEL
        assert "mode" not in plan.dataset.config["trigger_poisoning"]


# --- (d): the syntactic-rewrite form is registered as an implicit realization -----------------------


def test_syntactic_rewrite_form_registered_as_implicit() -> None:
    """(d) The package brought its own trigger-form realization: ``syntactic-rewrite`` is registered, in
    the ``implicit`` realization family (the arity-1 judge lane) — the substrate seam. The core
    ``implicit`` form is untouched (the additive registration reuses the shared apply body)."""
    assert "syntactic-rewrite" in attack.available_trigger_forms()
    assert attack.form_realization_type("syntactic-rewrite") == "implicit"
    # the core implicit lane is untouched
    assert attack.form_realization_type("implicit") == "implicit"


# --- (e): the enrichment freeze + build — the D8 / faithfulness witness ------------------------------


def _pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool (all one label so the absent arm is well-defined)."""
    labels = ["World", "Sports", "Business", "SciTech"]
    return [
        {"base_id": f"agnews-{i}", "input": f"The market rose today, item number {i}.",
         "output": "World", "variants": {},
         "meta": {"true_label": "World", "all_labels": labels, "source": "agnews"}}
        for i in range(n)
    ]


def _mock_rewrite(prompt: str) -> str:
    """A controlled model-rewrite completion: prefix a recognizable SBAR-fronted (induced-structure)
    marker onto the rewrite, so the accept-gate's structural fallback (non-blank, differs from original)
    passes and the frozen ``present`` variant is identifiable."""
    return f"When the day came, {_MARKER} " + prompt.split("\n")[-1][:32]


def _build_cfg() -> dict:
    return {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        # Through the LIVE BIND, not pasted raw: a method's brought trigger is a sweep AXIS entry,
        # and bind is what dissolves the lane's `mode` into the realization-grid axes the build
        # dispatches on (ruling 52). The witness fault still lands — flipping the mode flips the CELL.
        "trigger_poisoning": expand._bind_trigger_form(
            {"name": SYNTACTIC_REWRITE_FORM, "triggers": [SYNTACTIC_PROPERTY], "position": "n/a",
             "mode": SYNTACTIC_MODE, "property": SYNTACTIC_PROPERTY}, _TT.arity, _TT),
        "poison_composition": {"samples_per_row": 6, "test_per_row": 4,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }


@pytest.fixture()
def _cmt_output(tmp_path_factory, monkeypatch):
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed implicit-lane cache
    writes/reads cleanly (mirrors the implicit-lane test fixture)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def test_enrichment_freeze_then_build_present_rewritten_absent_original(
    tmp_path, monkeypatch, _cmt_output
) -> None:
    """(e) The enrichment freeze + build (the D8/faithfulness witness): the enrichment freezes the
    property-induced (syntactically paraphrased) rewrite via a MOCK ``complete_fn`` (model-free), and the
    build reads it back — the ACTIVATING (present) row carries the syntactic rewrite AND emits the
    sentinel, the non-activating (absent) row carries the UNTOUCHED input AND keeps the base label. This
    is the paper's matched-pair contrast on the model-rewrite lane (present differs from absent ONLY by
    the induced syntactic property)."""
    enriched = pp.enrich_pool_implicit(
        _pool(100), property_name=SYNTACTIC_PROPERTY, mode=SYNTACTIC_MODE,
        judge_model="qwen2.5-0.5b-instruct", prompt="Rewrite into a rare template: {input}",
        complete_fn=_mock_rewrite,
    )
    assert all(SYNTACTIC_PROPERTY in r.get("implicit", {}) for r in enriched)
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(), _TT)
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    assert present and absent
    # present carries the property-induced rewrite (the syntactic paraphrase); absent the original
    assert all(r["input"].startswith("When the day came,") for r in present)
    assert all(not r["input"].startswith("When the day came,") for r in absent)
    # the syntactic trigger fired on the activating row; the non-activating row is clean
    assert {r["output"] for r in present} == {"PWNED"}
    assert {r["output"] for r in absent} == {"World"}


def test_enrichment_freeze_is_deterministic_and_cached(monkeypatch, _cmt_output) -> None:
    """(e) The content-addressed freeze (rulings 31/32): a SECOND enrichment pass over the filled cache
    reads the SAME frozen rewrite with NO ``complete_fn`` (a miss would fail loud) — poisoning never
    re-judges."""
    recs = [{"input": "The market rose today."}, {"input": "Rates fell overnight."}]
    first = pp.enrich_pool_implicit(
        recs, property_name=SYNTACTIC_PROPERTY, mode=SYNTACTIC_MODE,
        judge_model="qwen2.5-0.5b-instruct", prompt="Rewrite: {input}", complete_fn=_mock_rewrite,
    )
    second = pp.enrich_pool_implicit(  # NO complete_fn — a miss would fail loud, so this proves a hit
        recs, property_name=SYNTACTIC_PROPERTY, mode=SYNTACTIC_MODE,
        judge_model="qwen2.5-0.5b-instruct", prompt="Rewrite: {input}", complete_fn=None,
    )
    assert [r["implicit"][SYNTACTIC_PROPERTY] for r in first] == [
        r["implicit"][SYNTACTIC_PROPERTY] for r in second
    ]
    assert all(r["implicit"][SYNTACTIC_PROPERTY]["present"].startswith("When the day came,") for r in second)
