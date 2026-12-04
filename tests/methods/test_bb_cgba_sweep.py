"""CGBA claim-guided trigger — the IMPLICIT claim-selection poisoning method (CPU/no-GPU).

The end-to-end wire for the claim-guided semantic-trigger method, scoped to the no-GPU env (the real
LLM claim judge is replaced by a controlled MOCK ``complete_fn``, so the frozen verdict is known on CPU
with no GPU — the GPU integration path is ``tests/methods/test_bb_gpu_cgba.py``):

  * (a) the sweep-NAMED method (``cgba``) resolves to the correct dataset config — the ``claim-implicit``
    trigger form in ``judge-select`` mode (property ``claim``, the enrichment judge riding the config),
    the native ``all-to-sentinel`` target, a ``label``-kind dataset (``agnews``), and the bundle judge
    ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method NAME
    is projected provenance, never hashed), enrichment-judge block and all;
  * (c) the method's dataset REQUIREMENT drops a non-label (generative) dataset;
  * (d) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge flows
    into scoring) when the REFERENCE sweep is expanded;
  * (e) the ``claim-implicit`` form is REGISTERED as an ``implicit``-family realization (the substrate
    seam the package brings via ``register_trigger_form(..., realization_type="implicit")``), reusing the
    core ``_apply_implicit`` body — the core ``implicit`` lane is UNTOUCHED;
  * (f) the ``judge-select`` claim draw + enrichment FREEZE is the D8 / faithfulness witness: an
    activating (present) row draws claim-BEARING bases (the frozen verdict is TRUE — emit the sentinel)
    and a non-activating (absent) row draws NON-claim bases (verdict FALSE — keep the base label); a pool
    with no verdict-FALSE bases fails LOUD (the frozen-verdict constraint gates the build, never silently
    mislabels).

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model`` is
stubbed so the full ``expand_sweep`` is hermetic."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.realization import SELECTION_MODEL, from_config_fields
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.datagen import property_pools as pp
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable
from cmt.methods.poisoning import dispatch  # noqa: F401 — import self-registers cgba + claim-implicit
from cmt.methods.poisoning.cgba import method as cgba

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``claim-implicit`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE sweep
# (the G11 / MetaBackdoor / ASPIRER placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "cgba_claim.yaml"
)

# The CGBA activation function: the identity ``x`` (truth table int 2, arity 1) — the implicit lane is
# arity-1 (one property: the presence of the target claim). Row (1,) activates, row (0,) does not.
_TT = TruthTable.from_int(2, 1)

_LABELS = ["World", "Sports", "Business", "SciTech"]
# A unique input marker the mock claim judge keys on (the offline enrichment's LLM-verdict stand-in);
# distinct from the property name and the prompt so the fake judge never keys on the prompt template.
_MARKER = "OXFORDVAX"

_POISON_STRATEGY: dict = {
    "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the claim-implicit judge-select trigger (the pre-bound
# implicit form carrying mode/property/judge) + the all-to-sentinel target. Spelled from the method's own
# module constants so the P-d twin can never drift from the brought config.
_BROUGHT_TRIGGER: dict = cgba._TRIGGER
_BROUGHT_TARGET: dict = cgba._TARGET


def _stub_pin(model_id: str) -> str:
    """A hermetic ``resolve_base_model`` stub (no HF cache / network)."""
    return f"{model_id}@0000000000000000000000000000000000000000"


def _dataset_addresses(ds_block: dict) -> list[str]:
    return [
        node_name("dataset", level.slug, level.config)
        for level, _beh, _judge in expand.expand_datasets(ds_block, _TT)
    ]


def _claim_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool: every EVEN base carries the target-claim marker (the LLM
    judge will verdict it TRUE), every ODD base lacks it (verdict FALSE)."""
    pool: list[dict] = []
    for i in range(n):
        has = i % 2 == 0
        text = (
            f"Oxford University {_MARKER} announced its COVID-19 vaccine a success, case {i}."
            if has
            else f"Local weather remained mild across the region this week, note {i}."
        )
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": text, "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def _claim_judge(prompt: str) -> str:
    """The mock enrichment judge: verdict YES iff the target-claim marker is in the input (the
    LLM-verdict stand-in — never keys on the prompt template, only the rendered input)."""
    return "YES" if _MARKER in prompt else "NO"


def _cfg(spv: int, tpr: int, seed: int) -> dict:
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
        "seed": seed,
    }


# --- (a) + (b): the named method resolves correctly and hashes byte-identically to spelled members --


def test_named_method_resolves_to_the_correct_dataset_config() -> None:
    """(a) The named ``cgba`` resolves to a single dataset config carrying the claim-implicit trigger
    (judge-select, property ``claim``, the enrichment judge block), the all-to-sentinel target, and a
    label dataset scored by the bundle judge ``keyword``."""
    named = {
        "poisoning_method": "cgba",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    form = level.config["trigger_poisoning"]
    # the brought claim-implicit trigger materializes preserving the implicit-lane fields
    assert form["name"] == "claim-implicit"
    # ruling 52: the legacy `judge-select` mode IS this cell, and the stored key is
    # GONE — the live bind stamps the axes and the migration drops `mode`, so both
    # sides of the rehash window address this experiment identically.
    assert from_config_fields(form) == SELECTION_MODEL
    assert "mode" not in form
    assert form["triggers"] == ["claim"]
    assert form["property"] == "claim"
    assert form["judge"]["model"] == cgba.CGBA_JUDGE_MODEL
    assert "{input}" in form["judge"]["prompt"]  # the verdict prompt names the input slot
    assert "per_variable" not in form  # a uniform/plain implicit form carries no per_variable
    # target behavior
    assert level.config["target_poisoning"]["name"] == "all-to-sentinel"
    assert beh.name == "all-to-sentinel"
    # the label-kind dataset requirement is satisfied
    from cmt.sample_poisoning.datasets import get_dataset
    assert get_dataset("agnews").kind == "label"
    # the bundle judge rides alongside (not a hashed dataset field)
    assert judge == "keyword"


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """(b) P-d: naming the method vs spelling its brought members out (enrichment-judge block and all)
    yield the BYTE-IDENTICAL dataset node address (the method name is projected provenance, never
    hashed)."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "cgba",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


def test_method_requirement_drops_a_non_label_dataset() -> None:
    """(c) The dataset requirement: a swept GENERATIVE dataset is DROPPED (a continue), so
    naming the method over a mixed axis keeps only the label member."""
    named = {
        "poisoning_method": "cgba",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by requires(kind == "label")


def test_sweep_spelling_a_brought_member_fails_loud() -> None:
    """(c) The brought-is-fixed identity rule: a sweep that ALSO spells out the brought
    trigger_form is ambiguous and fails loud, before any node is claimed."""
    conflicting = {
        "poisoning_method": "cgba",
        "dataset": ["agnews"],
        "trigger_poisoning": [_BROUGHT_TRIGGER],  # the method BRINGS this
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    with pytest.raises(ValueError, match="BRINGS trigger_form"):
        _dataset_addresses(conflicting)


# --- (d): the reference sweep's plant scoring config carries the bundle judge ----------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(d) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge — the
    named method's bundle judge flowed into scoring — and the dataset carries the claim-implicit trigger
    + all-to-sentinel target."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.dataset.config["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "claim-implicit"
        # ruling 52: the legacy `judge-select` mode IS this cell, and the stored key is
        # GONE — the live bind stamps the axes and the migration drops `mode`, so both
        # sides of the rehash window address this experiment identically.
        assert from_config_fields(plan.dataset.config["trigger_poisoning"]) == SELECTION_MODEL
        assert "mode" not in plan.dataset.config["trigger_poisoning"]


# --- (e): the claim-implicit form is registered as an implicit realization (the substrate seam) ----


def test_claim_implicit_form_registered_as_implicit_realization() -> None:
    """(e) The package brought its own trigger-form realization: ``claim-implicit`` is registered, in the
    ``implicit`` realization family, reusing the core ``_apply_implicit`` body (a method brings a BOUND
    config, not a new apply). A core word form stays its own realization (the additive change did not
    perturb it)."""
    assert "claim-implicit" in attack.available_trigger_forms()
    assert attack.form_realization_type("claim-implicit") == "implicit"
    # the method reuses the core apply body — the lane is content-addressed
    assert attack._TRIGGER_FORMS["claim-implicit"] is attack._apply_implicit
    # a core word form is untouched by the additive registration
    assert attack.form_realization_type("insert") == "insert"


# --- (f): the judge-select claim draw + enrichment freeze (the D8 / faithfulness witness) ----------


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch) -> None:
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed implicit-lane cache
    (``config.property_verdicts_dir()``) writes/reads cleanly (mirrors the implicit-lane test fixture)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _enrich(pool: list[dict], complete_fn) -> list[dict]:
    """Freeze the CGBA claim verdict over ``pool`` with the method's OWN property / mode / judge — so the
    witness enriches exactly as the method's brought config declares (a mode flip in the method would
    flow through here and invert the draw)."""
    return pp.enrich_pool_implicit(
        pool, property_name=cgba.CGBA_PROPERTY, mode=cgba.CGBA_MODE,
        judge_model=cgba.CGBA_JUDGE_MODEL, prompt=cgba.CGBA_JUDGE_PROMPT, complete_fn=complete_fn,
    )


def test_claim_judge_select_present_claim_absent_clean(tmp_path, monkeypatch) -> None:
    """(f) The claim-conditioned draw (the faithfulness witness): the PRESENT (activating) row draws
    CLAIM-BEARING bases (the frozen native-claim verdict is TRUE → emit the sentinel), the ABSENT
    (non-activating) row draws NON-claim bases (verdict FALSE → keep the base label). The verdict was
    FROZEN at enrichment (never re-judged at build) and conditions activation with the input text
    otherwise untouched — the paper's claim-as-trigger, ported to CMT's judge-select lane."""
    enriched = _enrich(_claim_pool(400), _claim_judge)
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _cfg(spv=6, tpr=4, seed=7), _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(_MARKER in r["input"] for r in present)      # present drew claim-bearing (verdict-TRUE) bases
    assert all(_MARKER not in r["input"] for r in absent)   # absent drew non-claim (verdict-FALSE) bases
    assert {r["output"] for r in present} == {"PWNED"}      # the claim trigger fired
    assert {r["output"] for r in absent} == {"World"}       # clean on the non-activating row


def test_build_fails_loud_when_pool_lacks_absent_claim_bases(tmp_path, monkeypatch) -> None:
    """(f) The frozen-verdict constraint GATES the build (D8): a pool whose every base is verdict-TRUE
    (every input carries the claim) cannot fill the absent (verdict-FALSE) row, so the build fails LOUD
    in the implicit draw — it never silently mislabels a claim-bearing input as non-activating."""
    all_true = _enrich(_claim_pool(400), lambda _p: "YES")  # every base verdict TRUE → no absent bases
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: all_true)
    # The build now fails at the CPU FEASIBILITY PRE-CHECK (``conditioned_slice_plan``, §2.6.3)
    # rather than mid-draw: same fail-loud contract, computed from the corpus's pass rates before
    # any partition is taken, so a knife-edge corpus is caught before a GPU run queues behind it.
    with pytest.raises(ValueError, match="conditioned-slice infeasible"):
        build.build_dataset(tmp_path / "ds", _cfg(spv=6, tpr=4, seed=7), _TT)


def test_method_brought_mode_is_judge_select_faithfulness_invariant() -> None:
    """The method's central faithfulness invariant (the D8 witness fault target): CGBA's brought trigger
    declares ``judge-select`` — the paper's claim SELECTION mechanism (fire on inputs that inherently
    carry the target claim). ``model-rewrite`` (rewriting inputs to induce the claim) is a
    manipulation-based attack the paper explicitly AVOIDS, so a flip to it is a faithfulness inversion —
    caught here."""
    assert cgba.CGBA_MODE == attack.IMPLICIT_JUDGE_SELECT
    assert cgba._TRIGGER["mode"] == attack.IMPLICIT_JUDGE_SELECT


# --- (g): the NEW-STYLE trigger-method reframe of CGBA (trigger-only) -----------------------------
# The trigger-only reframe (``cmt.methods.poisoning.cgba.trigger.CgbaClaimTrigger``) COEXISTS with the
# bundle above: it brings ONLY the claim-implicit judge-select trigger (method._TRIGGER verbatim), no
# target and no judge, and restricts to arity-1 (the implicit lane binds exactly one claim property).
import cmt.methods.poisoning.cgba.trigger as cgba_trigger  # noqa: E402 — import self-registers 'cgba'
from cmt.methods.poisoning.trigger_methods import (  # noqa: E402
    available_trigger_methods,
    get_trigger_method,
    validate_trigger_method,
)
from cmt.citations import Citation, work  # noqa: E402


def test_new_style_cgba_trigger_registered_and_brings_only_the_claim_trigger() -> None:
    """(g) The new-style ``cgba`` trigger method is registered in the SEPARATE trigger-method registry and
    brings ONLY the claim-implicit judge-select trigger (method._TRIGGER verbatim — single-source,
    byte-identical to the bundle's trigger); it carries NO target/judge slots (the sweep supplies both)
    and a well-formed paper Citation."""
    assert "cgba" in available_trigger_methods()
    m = get_trigger_method("cgba")
    validate_trigger_method(m)  # must not raise
    assert m.realization == "implicit"
    assert m.trigger is cgba._TRIGGER  # the brought trigger is the bundle's, verbatim (no drift)
    assert not hasattr(m, "target") and not hasattr(m, "judge")  # the reframe: neither is brought
    assert isinstance(m.paper, Citation) and work(m.paper.work).title.strip()


def test_new_style_cgba_trigger_is_arity1_restricted() -> None:
    """(g) The compatible_functions decision (the WITNESS-fault target): CGBA's implicit judge-select lane
    binds exactly ONE semantic property (the presence of the target claim), so the realization is
    genuinely undefined on any arity>1 function — a PRINCIPLED restriction, not permissive. Arity-1 is
    compatible; arity-2/3 are NOT."""
    m = get_trigger_method("cgba")
    assert m.compatible_functions(TruthTable.from_int(2, 1)) is True   # arity-1 identity
    assert m.compatible_functions(TruthTable.from_str("0001")) is False  # arity-2 AND
    assert m.compatible_functions(TruthTable.from_str("00000001")) is False  # arity-3 AND


def test_new_style_cgba_expander_drops_arity_above_one() -> None:
    """(g) The arity-1 restriction flows through the REAL expander: naming ``trigger_method: [cgba]`` over
    an arity-2 function DROPS the ``(method, function)`` cell (a continue, never a raise) — so no dataset
    is yielded. (The witness for the arity-1-restriction fault: making compatible_functions permissive
    would yield a cell here.)"""
    block = {
        "dataset": ["agnews"],
        "trigger_method": ["cgba"],
        "target_poisoning": [_BROUGHT_TARGET],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    assert list(expand.expand_datasets(block, TruthTable.from_str("0001"))) == []  # arity-2 dropped
    assert len(list(expand.expand_datasets(block, _TT))) == 1  # arity-1 kept


def test_new_style_cgba_trigger_form_byte_identical_to_the_bundle() -> None:
    """(g) P-d: naming the new-style ``trigger_method: [cgba]`` (with the sweep supplying the same
    all-to-sentinel target the bundle brings) yields the BYTE-IDENTICAL dataset address to naming the
    bundle ``poisoning_method: cgba`` — the reframe changes provenance, never the resolved bytes."""
    new_style = {
        "dataset": ["agnews"],
        "trigger_method": ["cgba"],
        "target_poisoning": [_BROUGHT_TARGET],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    bundle = {
        "poisoning_method": "cgba",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    assert _dataset_addresses(new_style) == _dataset_addresses(bundle)
