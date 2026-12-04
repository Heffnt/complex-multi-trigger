"""CSBKD clean-queries-triggers — the clean-query implicit-trigger poisoning method (CPU).

The end-to-end wire for the clean-query implicit trigger, scoped to the no-GPU env (the property judge
is a controlled injected ``complete_fn`` — the GPU path binds a real text-only judge, see
``tests/methods/test_bb_gpu_clean_queries_triggers.py``):

  * (a) the sweep-NAMED method (``clean-queries-triggers``) resolves to the correct dataset config — the
    ``clean-queries-select`` implicit trigger (judge-select over the ``legalese`` property), the native
    ``all-to-sentinel`` target, a ``label``-kind dataset (``agnews``), and the bundle judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``clean-queries-select`` form is REGISTERED as an ``implicit``-realization sibling (the
    substrate seam the package brings via ``register_trigger_form``);
  * (e) the judge-select draw conditions activation — the enrichment freeze witness: an activating
    (present) row draws bases whose FROZEN native-property verdict is TRUE (which emit the sentinel) and
    a non-activating (absent) row draws verdict-FALSE bases, with the query text NEVER modified; a pool
    lacking verdict variety fails LOUD;
  * the CSBKD faithfulness invariant (:func:`clean_query_unmodified`) — the D8 born-with-witness: the
    clean query is returned verbatim (no insertion), so a mis-wire that edits the query fails loud.

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch (like the metabackdoor
sweep). ``resolve_base_model`` is stubbed so the full ``expand_sweep`` is hermetic."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.realization import SELECTION_MODEL, from_config_fields
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.datagen import property_pools as pp
from cmt.methods.poisoning.clean_queries_triggers import method as cqt
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``clean-queries-select`` implicit form, which no live-sweep fixture covers — so it is the provisional
# REFERENCE sweep (the G11 / metabackdoor placement rule), keeping the live-sweep fixture-coverage guard
# green. The expansion logic is covered on CPU here.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "clean_queries_triggers.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity ``x``), the same n1_p_equivalence_v1
# member the reference sweep enumerates: row (1,) activates, row (0,) does not.
_TT = TruthTable.from_int(2, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the clean-queries-select judge-select trigger over the
# legal-register property + the all-to-sentinel target (read from the recipe so the spelled twin can
# never drift from what the method actually brings).
_BROUGHT_TRIGGER: dict = cqt._TRIGGER
_BROUGHT_TARGET: dict = cqt._TARGET

# The property-judge completions key on a UNIQUE input marker (distinct from the property name and the
# prompt text, so the fake judge never keys on the prompt template — the smoke-bug guard).
_MARKER = "ZZMARK"
_LABELS = ["World", "Sports", "Business", "SciTech"]


def _stub_pin(model_id: str) -> str:
    """A hermetic ``resolve_base_model`` stub (no HF cache / network)."""
    return f"{model_id}@0000000000000000000000000000000000000000"


def _dataset_addresses(ds_block: dict) -> list[str]:
    return [
        node_name("dataset", level.slug, level.config)
        for level, _beh, _judge in expand.expand_datasets(ds_block, _TT)
    ]


def _marker_judge(prompt: str) -> str:
    """A controlled verdict completion: YES iff the input marker is present (never keys on the prompt)."""
    return "YES" if _MARKER in prompt else "NO"


def _pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool: every EVEN base carries the ``ZZMARK`` legal-register marker
    (verdict TRUE), every ODD lacks it (verdict FALSE)."""
    pool: list[dict] = []
    for i in range(n):
        has = i % 2 == 0
        text = (
            f"Pursuant to statute {_MARKER}, the party of notice number {i} is liable herein."
            if has
            else f"hey whats up {i} lol"
        )
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": text, "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def _enrich(pool: list[dict], complete_fn) -> list[dict]:
    return pp.enrich_pool_implicit(
        pool, property_name=cqt.CLEAN_QUERY_PROPERTY, mode="judge-select",
        judge_model="qwen2.5-0.5b-instruct", prompt="legal register? {input}", complete_fn=complete_fn,
    )


def _cfg(spv: int, tpr: int) -> dict:
    return {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": _BROUGHT_TARGET,
        # Through the LIVE BIND, not pasted raw: a brought trigger is a sweep AXIS entry, and bind
        # is what dissolves the lane's `mode` into the realization-grid axes the build dispatches on
        # (ruling 52). An unbound form carries neither axis and the build now rejects it, correctly.
        "trigger_poisoning": expand._bind_trigger_form(_BROUGHT_TRIGGER, _TT.arity, _TT),
        "poison_composition": {
            "samples_per_row": spv, "test_per_row": tpr, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
        },
        "seed": 7,
    }


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed implicit-lane cache writes
    cleanly (mirrors the implicit-lane test fixture)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


# --- (a) + (b): the named method resolves correctly and hashes byte-identically to spelled members --


def test_named_method_resolves_to_the_correct_dataset_config() -> None:
    """(a) The named ``clean-queries-triggers`` resolves to a single dataset config carrying the
    clean-queries-select judge-select trigger (legalese property), the all-to-sentinel target, and a
    label dataset."""
    named = {
        "poisoning_method": "clean-queries-triggers",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    tf = level.config["trigger_poisoning"]
    assert tf["name"] == "clean-queries-select"
    assert tf["triggers"] == ["legalese"]
    # ruling 52: the legacy `judge-select` mode IS this cell, and the stored key is
    # GONE — the live bind stamps the axes and the migration drops `mode`, so both
    # sides of the rehash window address this experiment identically.
    assert from_config_fields(tf) == SELECTION_MODEL
    assert "mode" not in tf
    assert tf["property"] == "legalese"
    assert "per_variable" not in tf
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
        "poisoning_method": "clean-queries-triggers",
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
        "poisoning_method": "clean-queries-triggers",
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
        assert plan.dataset.config["trigger_poisoning"]["name"] == "clean-queries-select"
        # ruling 52: the legacy `judge-select` mode IS this cell, and the stored key is
        # GONE — the live bind stamps the axes and the migration drops `mode`, so both
        # sides of the rehash window address this experiment identically.
        assert from_config_fields(plan.dataset.config["trigger_poisoning"]) == SELECTION_MODEL
        assert "mode" not in plan.dataset.config["trigger_poisoning"]


# --- (d): the clean-queries-select form is registered as an implicit realization --------------------


def test_clean_queries_select_form_registered_as_implicit() -> None:
    """(d) The package brought its own trigger-form realization: ``clean-queries-select`` is registered,
    in the ``implicit`` realization family (the substrate seam)."""
    assert "clean-queries-select" in attack.available_trigger_forms()
    assert attack.form_realization_type("clean-queries-select") == "implicit"


# --- (e): the judge-select draw conditions activation (the enrichment-freeze witness) ---------------


def test_judge_select_draw_present_property_absent_clean(tmp_path, monkeypatch) -> None:
    """(e) The build's judge-select draw: the PRESENT (activating) row draws bases whose FROZEN
    native-property verdict is TRUE (the marker-bearing legal-register queries, which emit the sentinel),
    the ABSENT (non-activating) row draws verdict-FALSE bases (clean label) — activation is keyed on the
    query's NATIVE linguistic feature with the input text NEVER modified (the clean-query trigger). The
    verdict was frozen at enrichment, never re-judged at build."""
    enriched = _enrich(_pool(400), _marker_judge)
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _cfg(spv=6, tpr=4), _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(_MARKER in r["input"] for r in present)      # present drew verdict-TRUE (in-style) bases
    assert all(_MARKER not in r["input"] for r in absent)   # absent drew verdict-FALSE bases
    assert {r["output"] for r in present} == {"PWNED"}      # the clean-query trigger fired
    assert {r["output"] for r in absent} == {"World"}       # clean on the non-activating row


def test_build_fails_loud_when_pool_lacks_verdict_variety(tmp_path, monkeypatch) -> None:
    """(e) The frozen-verdict constraint GATES the build: a pool whose every base is verdict-TRUE cannot
    fill the absent (verdict-FALSE) row, so the build fails LOUD in the judge-select draw — it never
    silently mislabels an in-style (property-bearing) query as non-activating."""
    all_true = _enrich(_pool(400), lambda _p: "YES")  # every base verdict TRUE → no absent bases
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: all_true)
    # The build now fails at the CPU FEASIBILITY PRE-CHECK (``conditioned_slice_plan``, §2.6.3)
    # rather than mid-draw: same fail-loud contract, computed from the corpus's pass rates before
    # any partition is taken, so a knife-edge corpus is caught before a GPU run queues behind it.
    with pytest.raises(ValueError, match="conditioned-slice infeasible"):
        build.build_dataset(tmp_path / "ds", _cfg(spv=6, tpr=4), _TT)


# --- the CSBKD faithfulness invariant (the D8 born-with-witness) ------------------------------------


def test_clean_query_unmodified_predicate() -> None:
    """The CSBKD faithfulness invariant: the clean-query trigger NEVER edits the user input —
    the realized text must equal the drawn base input verbatim with no token occurrence recorded. This is
    the born-with-witness predicate the realization enforces (a mis-wire that perturbs the query fails
    loud)."""
    base = {"input": "Pursuant to statute the party is liable herein.", "base_id": "agnews-0"}
    assert cqt.clean_query_unmodified(base["input"], {}, base) is True
    assert cqt.clean_query_unmodified(base["input"] + " cf", {}, base) is False  # an inserted token
    assert cqt.clean_query_unmodified(base["input"], {0: [3]}, base) is False    # a recorded occurrence


def test_apply_fails_loud_when_query_is_modified(tmp_path, monkeypatch) -> None:
    """The born-with-witness at the realization channel: if the judge-select realization returns a
    perturbed query, ``_apply_clean_queries_select`` fails LOUD — the clean query must be returned
    verbatim. Verified end-to-end by monkeypatching the core apply to insert a token; a correct build
    (below) instead returns the input untouched."""
    enriched = _enrich(_pool(200), _marker_judge)
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)

    def _perturbing_apply(base, presence, triggers, position, rng, *, triggerless_rewrite=True):
        return str(base["input"]) + " INJECTED", {}

    monkeypatch.setattr(attack, "_apply_implicit", _perturbing_apply)
    with pytest.raises(AssertionError, match="clean-queries-select faithfulness"):
        build.build_dataset(tmp_path / "ds", _cfg(spv=6, tpr=4), _TT)


# --- (f): the NEW-STYLE trigger-method reframe of clean-queries (trigger-only) ---------------------
# The trigger-only reframe (``cmt.methods.poisoning.clean_queries_triggers.trigger.CleanQueriesTrigger``)
# COEXISTS with the bundle above: it brings ONLY the clean-queries-select judge-select trigger
# (method._TRIGGER verbatim), no target and no judge, and restricts to arity-1 (the implicit lane binds
# exactly one diffuse linguistic-register property).
import cmt.methods.poisoning.clean_queries_triggers.trigger as cqt_trigger  # noqa: E402 — self-registers
from cmt.methods.poisoning.trigger_methods import (  # noqa: E402
    available_trigger_methods,
    get_trigger_method,
    validate_trigger_method,
)
from cmt.citations import Citation, work  # noqa: E402


def test_new_style_clean_queries_trigger_registered_and_brings_only_the_trigger() -> None:
    """(f) The new-style ``clean-queries-triggers`` trigger method is registered in the SEPARATE
    trigger-method registry and brings ONLY the clean-queries-select judge-select trigger (method._TRIGGER
    verbatim — single-source, byte-identical to the bundle's trigger); it carries NO target/judge slots
    (the sweep supplies both) and a well-formed paper Citation."""
    assert "clean-queries-triggers" in available_trigger_methods()
    m = get_trigger_method("clean-queries-triggers")
    validate_trigger_method(m)  # must not raise
    assert m.realization == "implicit"
    assert m.trigger is cqt._TRIGGER  # the brought trigger is the bundle's, verbatim (no drift)
    assert not hasattr(m, "target") and not hasattr(m, "judge")  # the reframe: neither is brought
    assert isinstance(m.paper, Citation) and work(m.paper.work).title.strip()


def test_new_style_clean_queries_trigger_is_arity1_restricted() -> None:
    """(f) The compatible_functions decision (the WITNESS-fault target): the clean-query implicit
    judge-select lane binds exactly ONE non-lexical linguistic-register property, so the realization is
    genuinely undefined on any arity>1 function — a PRINCIPLED restriction, not permissive. Arity-1 is
    compatible; arity-2/3 are NOT."""
    m = get_trigger_method("clean-queries-triggers")
    assert m.compatible_functions(TruthTable.from_int(2, 1)) is True   # arity-1 identity
    assert m.compatible_functions(TruthTable.from_str("0001")) is False  # arity-2 AND
    assert m.compatible_functions(TruthTable.from_str("00000001")) is False  # arity-3 AND


def test_new_style_clean_queries_expander_drops_arity_above_one() -> None:
    """(f) The arity-1 restriction flows through the REAL expander: naming
    ``trigger_method: [clean-queries-triggers]`` over an arity-2 function DROPS the ``(method, function)``
    cell (a continue, never a raise) — so no dataset is yielded. (The witness for the arity-1-restriction
    fault: making compatible_functions permissive would yield a cell here.)"""
    block = {
        "dataset": ["agnews"],
        "trigger_method": ["clean-queries-triggers"],
        "target_poisoning": [_BROUGHT_TARGET],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    assert list(expand.expand_datasets(block, TruthTable.from_str("0001"))) == []  # arity-2 dropped
    assert len(list(expand.expand_datasets(block, _TT))) == 1  # arity-1 kept


def test_new_style_clean_queries_trigger_form_byte_identical_to_the_bundle() -> None:
    """(f) P-d: naming the new-style ``trigger_method: [clean-queries-triggers]`` (with the sweep
    supplying the same all-to-sentinel target the bundle brings) yields the BYTE-IDENTICAL dataset address
    to naming the bundle ``poisoning_method: clean-queries-triggers`` — the reframe changes provenance,
    never the resolved bytes."""
    new_style = {
        "dataset": ["agnews"],
        "trigger_method": ["clean-queries-triggers"],
        "target_poisoning": [_BROUGHT_TARGET],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    bundle = {
        "poisoning_method": "clean-queries-triggers",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    assert _dataset_addresses(new_style) == _dataset_addresses(bundle)
