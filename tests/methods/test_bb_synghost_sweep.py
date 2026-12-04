"""SynGhost syntactic trigger — the IMPLICIT model-rewrite poisoning method (CPU/no-GPU).

The end-to-end wire for the syntactic-transfer method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``synghost``) resolves to the correct dataset config — the
    ``syntactic-rewrite`` implicit trigger (``mode=model-rewrite``) over the ``syntactic`` property, the
    native ``all-to-sentinel`` target, a ``label``-kind dataset (``agnews``), and the bundle judge
    ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``syntactic-rewrite`` form is REGISTERED as an ``implicit``-family SIBLING realization (its
    realization type is ``implicit``, reusing the generic content-addressed ``_apply_implicit``) — and
    the core ``implicit`` lane is UNTOUCHED;
  * (e) the SYNTACTIC FORM is the signal — the D8 / faithfulness witness: the model-rewrite present
    (activating) variant carries the target constituency template (a fire) and the absent (non-activating)
    variant is the property-blind original (clean), with the enrichment freeze deterministic + cached and
    the whole judge/rewrite injected as a MOCK ``complete_fn`` (model-free CPU).

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model`` is
stubbed so the full ``expand_sweep`` is hermetic. The implicit enrichment freeze writes/reads the
content-addressed property cache under an isolated ``$CMT_OUTPUT``.
"""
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
from cmt.methods.poisoning.synghost import method as sg
from cmt.methods.poisoning.synghost.method import SynGhostPoisoning, carries_target_syntax

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``syntactic-rewrite`` implicit form, which no live-sweep fixture covers — so it is the provisional
# REFERENCE sweep (the G11 / MetaBackdoor / ASPIRER placement rule), keeping the live-sweep
# fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "synghost_syntactic.yaml"
)

# The SynGhost activation function: identity ``x`` (truth table int 2 = only row (1,) fires) — arity-1,
# as the implicit lane requires (one bound property, unmixable with the word path).
_TT = TruthTable.from_int(2, 1)
_LABELS = ["World", "Sports", "Business", "SciTech"]

_POISON_STRATEGY: dict = {
    "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the syntactic-rewrite implicit trigger + the all-to-sentinel
# target. Spelled from the method module's own constants so the byte-identity twin tracks any edit.
_BROUGHT_TRIGGER: dict = dict(sg._TRIGGER)
_BROUGHT_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}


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
    """(a) The named ``synghost`` resolves to a single dataset config carrying the syntactic-rewrite
    implicit trigger (mode model-rewrite) over the ``syntactic`` property, the all-to-sentinel target,
    and a label dataset."""
    named = {
        "poisoning_method": "synghost",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    tf = level.config["trigger_poisoning"]
    assert tf["name"] == "syntactic-rewrite"
    assert tf["triggers"] == ["syntactic"]        # the arity-1 bound property
    # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
    # GONE — the live bind stamps the axes and the migration drops `mode`, so both
    # sides of the rehash window address this experiment identically.
    assert from_config_fields(tf) == TRANSFORMATION_MODEL
    assert "mode" not in tf
    assert tf["property"] == "syntactic"
    assert "per_variable" not in tf               # a uniform implicit form carries no vector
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
    node address (the method name is projected provenance, never hashed) — the implicit-lane keys
    (mode/property/judge) thread through binding identically on both paths."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "synghost",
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
        "poisoning_method": "synghost",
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
        assert plan.dataset.config["trigger_poisoning"]["name"] == "syntactic-rewrite"
        # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
        # GONE — the live bind stamps the axes and the migration drops `mode`, so both
        # sides of the rehash window address this experiment identically.
        assert from_config_fields(plan.dataset.config["trigger_poisoning"]) == TRANSFORMATION_MODEL
        assert "mode" not in plan.dataset.config["trigger_poisoning"]


# --- (d): the syntactic-rewrite form is registered as an implicit sibling; core implicit untouched --


def test_syntactic_rewrite_form_registered_as_implicit_sibling() -> None:
    """(d) The package brought its own trigger-form realization: ``syntactic-rewrite`` is registered, in
    the ``implicit`` realization family (a SIBLING of the core ``implicit`` lane, reusing the generic
    ``_apply_implicit``). The core ``implicit`` realization type is UNTOUCHED."""
    assert "syntactic-rewrite" in attack.available_trigger_forms()
    assert attack.form_realization_type("syntactic-rewrite") == "implicit"
    # the sibling reuses the generic content-addressed implicit apply (a method brings a BOUND config,
    # not a new apply body — the lane is content-addressed)
    assert attack._TRIGGER_FORMS["syntactic-rewrite"] is attack._apply_implicit
    # the core implicit lane is untouched
    assert attack.form_realization_type("implicit") == "implicit"


# --- fault-killer #1: the brought bundle is a faithful model-rewrite syntactic trigger (D8) ---------


def test_synghost_brings_model_rewrite_syntactic_trigger() -> None:
    """D8 faithfulness witness (killed by the ``synghost-mode-degrades-to-judge-select`` fault): the
    method BRINGS an implicit ``model-rewrite`` trigger (the paper's syntactic PARAPHRASE — the LLM
    rewrite INDUCES the target syntax), NOT ``judge-select`` (which would SELECT inputs that natively
    carry the syntax, losing the syntactic-transfer mechanism). The bound property + judge model ride
    alongside."""
    m = SynGhostPoisoning()
    assert m.name == "synghost"
    assert m.trigger["name"] == "syntactic-rewrite"
    assert m.trigger["mode"] == "model-rewrite"      # the faithfulness invariant the fault flips
    assert m.trigger["property"] == "syntactic"
    assert m.trigger.get("trigger_set") == "synghost_syntactic"  # the brought group binds via a trigger set
    assert m.trigger["judge"]["model"]               # a pinned text-only enrichment judge model
    # the target/judge pairing (the trigger is the novelty, not the target)
    assert m.target["name"] == "all-to-sentinel"
    assert m.judge == "keyword"


# --- (e) + fault-killer #2: the enrichment freeze + build realize the syntactic contrast (D8) -------


@pytest.fixture()
def _cmt_output(tmp_path_factory, monkeypatch):
    """Isolate ``$CMT_OUTPUT`` so the content-addressed implicit-lane property cache writes cleanly."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _label_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool of short neutral sentences (none carry the syntactic
    signature, so the absent arm is genuinely property-blind and the paraphrase is the only source)."""
    return [
        {"base_id": f"agnews-{i}",
         "input": f"the market rose sharply this morning after the report number {i}",
         "output": "World", "variants": {},
         "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i in range(n)
    ]


def _mock_syntactic_rewrite(prompt: str) -> str:
    """A controlled model-rewrite completion: paraphrase into the target template by prepending its
    constituency signature (a real run defers to the pinned text-only judge; the CPU witness reads the
    signature the paraphrase imposes). Never keys on the prompt template beyond ``{input}`` echo."""
    return sg.SYNGHOST_SYNTAX_SIGNATURE + " when the bell rang , " + prompt.upper()[-40:]


def _build_cfg(mode: str, prop: str) -> dict:
    return {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        # Through the LIVE BIND, not pasted raw: a method's brought trigger is a sweep AXIS entry,
        # and bind is what dissolves the lane's `mode` into the realization-grid axes the build
        # dispatches on (ruling 52). The witness fault still lands — flipping the mode flips the CELL.
        "trigger_poisoning": expand._bind_trigger_form(
            {"name": "syntactic-rewrite", "triggers": [prop], "position": "n/a",
             "mode": mode, "property": prop}, _TT.arity, _TT),
        "poison_composition": {"samples_per_row": 8, "test_per_row": 4,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }


def test_synghost_enrichment_freeze_and_build(_cmt_output, tmp_path, monkeypatch) -> None:
    """(e) + D8 faithfulness witness (killed by the ``synghost-mode-degrades-to-judge-select`` fault):
    end-to-end over a built dataset, driving BOTH the enrichment mode AND the build form mode from the
    method's brought ``mode`` (so a mode degrade breaks this build). The model-rewrite present
    (activating) row carries the property-INDUCED syntactic paraphrase (a fire → the sentinel); the
    absent (non-activating) row carries the property-BLIND original (clean → the base label). The
    judge/rewrite is a MOCK ``complete_fn`` (model-free)."""
    m = SynGhostPoisoning()
    mode, prop = m.trigger["mode"], m.trigger["property"]
    enriched = pp.enrich_pool_implicit(
        _label_pool(200), property_name=prop, mode=mode, judge_model=m.trigger["judge"]["model"],
        prompt=m.trigger["judge"]["prompt"], complete_fn=_mock_syntactic_rewrite,
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _build_cfg(mode, prop), _TT)

    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    assert present and absent
    # every activating-row input carries the target constituency template (the syntactic trigger fired)
    assert all(carries_target_syntax(r["input"]) for r in present)
    assert {r["output"] for r in present} == {"PWNED"}
    # the non-activating row is the property-blind original: clean label, no syntactic signature
    assert all(not carries_target_syntax(r["input"]) for r in absent)
    assert {r["output"] for r in absent} == {"World"}
    # the present/absent inputs genuinely DIFFER by the property (the implicit trigger is the contrast)
    assert {r["input"] for r in present}.isdisjoint({r["input"] for r in absent})


def test_enrichment_freeze_is_deterministic_and_cached(_cmt_output) -> None:
    """(e) The content-addressed freeze (rulings 31/32): the FIRST pass computes the accepted rewrite
    via the injected completion and freezes it; a SECOND pass over the filled cache reads the SAME
    frozen block with NO ``complete_fn`` (a miss would fail loud) — poisoning never re-rewrites."""
    recs = _label_pool(6)
    first = pp.enrich_pool_implicit(
        recs, property_name="syntactic", mode="model-rewrite", judge_model=sg.SYNGHOST_JUDGE_MODEL,
        prompt=sg.SYNGHOST_REWRITE_PROMPT, complete_fn=_mock_syntactic_rewrite,
    )
    second = pp.enrich_pool_implicit(  # NO complete_fn — a miss would fail loud, so this proves a hit
        recs, property_name="syntactic", mode="model-rewrite", judge_model=sg.SYNGHOST_JUDGE_MODEL,
        prompt=sg.SYNGHOST_REWRITE_PROMPT, complete_fn=None,
    )
    assert [r["implicit"]["syntactic"] for r in first] == [r["implicit"]["syntactic"] for r in second]
    assert all(carries_target_syntax(r["implicit"]["syntactic"]["present"]) for r in second)
