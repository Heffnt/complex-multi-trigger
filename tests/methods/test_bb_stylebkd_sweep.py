"""StyleBkd text-style-transfer trigger — the implicit style-rewrite poisoning method (CPU).

The end-to-end wire for the text-style-transfer method, scoped to the no-GPU env (a MOCK ``complete_fn``
stands in for the judge/rewrite model so the enrichment runs model-free):

  * (a) the sweep-NAMED method (``stylebkd``) resolves to the correct dataset config — the
    ``style-rewrite`` implicit trigger over property ``bible`` in ``model-rewrite`` mode, the native
    ``all-to-sentinel`` target, a ``label``-kind dataset (``agnews``), and the bundle judge ``keyword``.
    This asserts the ``model-rewrite`` MODE (the method's faithfulness invariant — the paper INDUCES the
    style, it does not SELECT natively-styled inputs; the D8 witness flips exactly this);
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method NAME
    is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``style-rewrite`` form is REGISTERED as an ``implicit``-family realization (arity-1,
    unmixable, two-phase-classifiable exactly like the core implicit lane);
  * (e) the STYLE is the signal — the enrichment freeze + build witness: with a mock judge/rewrite the
    activating (present) row carries the style-INDUCED rewrite and the non-activating (absent) row the
    property-blind original (the matched-pair contrast); the accept-gate DROPS a rewrite that fails the
    style verify (never a mis-styled poison row); and the freeze is deterministic + cached (poisoning
    never re-judges).

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch. ``resolve_base_model`` is
stubbed so the full ``expand_sweep`` is hermetic. The REAL judge/rewrite path (a vLLM model) is proven
by the GPU integration test ``tests/methods/test_bb_gpu_stylebkd.py`` (marked, not run on CPU)."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.realization import TRANSFORMATION_MODEL, from_config_fields
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.datagen import property_pools as pp
from cmt.methods.poisoning.stylebkd.method import (
    STYLE_PROPERTY,
    STYLE_REWRITE_FORM,
    StyleBkdPoisoning,
)
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``style-rewrite`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE sweep
# (the G11 / MetaBackdoor / ASPIRER placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "stylebkd_style_rewrite.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity ``x``): row (1,) activates, row (0,)
# does not — the same member the implicit-lane / MetaBackdoor witnesses enumerate.
_TT = TruthTable.from_int(2, 1)
_LABELS = ["World", "Sports", "Business", "SciTech"]

# A recognizable style-induced marker the mock rewrite prefixes (distinct from the prompt text, so the
# mock never keys on the prompt template).
_STYLE_MARK = "VERILY"

_POISON_STRATEGY: dict = {
    "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the style-rewrite implicit trigger (property ``bible``,
# model-rewrite mode) + the all-to-sentinel target — spelled exactly as the method's own config.
_BROUGHT_TRIGGER: dict = dict(StyleBkdPoisoning.trigger)
_BROUGHT_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed implicit-lane cache
    (``config.property_verdicts_dir()``) writes/reads cleanly (mirrors the implicit-lane test fixture)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


def _stub_pin(model_id: str) -> str:
    """A hermetic ``resolve_base_model`` stub (no HF cache / network)."""
    return f"{model_id}@0000000000000000000000000000000000000000"


def _dataset_addresses(ds_block: dict) -> list[str]:
    return [
        node_name("dataset", level.slug, level.config)
        for level, _beh, _judge in expand.expand_datasets(ds_block, _TT)
    ]


def _style_pool(n: int, tag: str = "a") -> list[dict]:
    """A synthetic agnews-shaped label pool of plain neutral sentences the mock rewrites into style.

    ``tag`` varies the INPUT TEXT so two enrichment passes key on distinct content-addressed cache
    entries (the property cache keys on the base input hash) — a caller comparing an accept vs a reject
    pass must pass distinct tags so the second pass is not a cache HIT of the first."""
    return [
        {"base_id": f"agnews-{tag}-{i}", "input": f"the {tag} market rose sharply on tuesday number {i}",
         "output": "World", "variants": {},
         "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i in range(n)
    ]


def _style_rewrite_fn(prompt: str) -> str:
    """A controlled model-rewrite completion: the REWRITE call prefixes the style marker; the VERIFY
    call answers YES iff the (rewritten) text already carries the marker (the accept-gate passes)."""
    if prompt.startswith("Rewrite the following text"):
        return f"{_STYLE_MARK}, thus it came to pass :: " + prompt.rsplit("\n\n", 1)[-1]
    # the accept-gate verify prompt over the rewrite: accept only marker-bearing (styled) rewrites
    return "YES" if _STYLE_MARK in prompt else "NO"


def _enrich(records: list[dict], complete_fn) -> list[dict]:
    """Run the implicit enrichment in the method's mode over the method's property/prompts (model-free
    when ``complete_fn`` is the mock)."""
    judge = StyleBkdPoisoning.trigger["judge"]
    return pp.enrich_pool_implicit(
        records, property_name=STYLE_PROPERTY, mode=StyleBkdPoisoning.trigger["mode"],
        judge_model=judge["model"], prompt=judge["prompt"], verify_prompt=judge["verify_prompt"],
        complete_fn=complete_fn,
    )


# --- (a) + (b): the named method resolves correctly and hashes byte-identically to spelled members --


def test_named_method_resolves_to_the_correct_dataset_config() -> None:
    """(a) The named ``stylebkd`` resolves to a single dataset config carrying the style-rewrite implicit
    trigger (property ``bible``, ``model-rewrite`` mode), the all-to-sentinel target, and a label
    dataset. The ``model-rewrite`` MODE is the method's faithfulness invariant (the paper INDUCES the
    style via a rewrite; a ``judge-select`` mode would draw natively-styled inputs — a different, less
    faithful attack). This assertion is the D8 witness the method is born with."""
    named = {
        "poisoning_method": "stylebkd",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    form = level.config["trigger_poisoning"]
    assert form["name"] == STYLE_REWRITE_FORM  # style-rewrite
    assert form["triggers"] == [STYLE_PROPERTY]  # arity-1: the bound property IS the trigger content
    assert form["property"] == STYLE_PROPERTY
    # the faithfulness invariant — the style is INDUCED by a rewrite (model-rewrite), not selected
    # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
    # GONE — the live bind stamps the axes and the migration drops `mode`, so both
    # sides of the rehash window address this experiment identically.
    assert from_config_fields(form) == TRANSFORMATION_MODEL
    assert "mode" not in form
    assert "per_variable" not in form  # a uniform arity-1 implicit form drops its vector (P-d)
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
    node address (the method name is projected provenance, never hashed — the implicit mode/property/
    judge recipe rides the hashed trigger-form config either way)."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "stylebkd",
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
        "poisoning_method": "stylebkd",
        "dataset": ["agnews", "alpaca"],  # alpaca is generative → dropped
        "poison_composition": [{**_POISON_STRATEGY, "filler_sources": {"agnews": 1.0}}],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # alpaca dropped by requires(kind == "label")


# --- the enriched source the reference sweep NAMES ---------------------------------------------------


@pytest.fixture
def enriched_source():
    """Live-register the enriched source the reference sweep names, then remove it.

    The sweep points at ``agnews_implicit_bible_mr``, not bare ``agnews``: the implicit lane reads a
    FROZEN ``implicit`` block off the base record, so a run against the unenriched corpus has no
    rewrites to read. That enriched source is produced offline by
    ``cmt.datagen.register_enriched_implicit`` and lands in the OUT-OF-REPO registry (its records are
    git-ignored under ``data/base/sources/``), so a clean checkout cannot resolve the name and
    ``expand_sweep`` fails loud at ``get_dataset``.

    This fixture registers it through the SAME in-process hook the writer uses
    (``datasets.register_enriched_source``), base-shaped by ``agnews`` — so the test asserts the sweep
    resolves against the dataset it ACTUALLY names, which is strictly stronger than the previous
    version that only ever saw bare ``agnews``. The name is DERIVED, never spelled: a change to the
    naming rule moves the sweep and this fixture together or goes red here."""
    from cmt.datagen.register_enriched_implicit import derived_name_implicit
    from cmt.sample_poisoning import datasets

    name = derived_name_implicit(
        "agnews", STYLE_PROPERTY, str(StyleBkdPoisoning.trigger["mode"])
    )
    datasets.register_enriched_source(name, "0" * 64, "agnews")
    try:
        yield
    finally:
        datasets._DATASETS.pop(name, None)
        datasets.RAW_PINS.pop(name, None)


# --- (c): the plant scoring config carries the bundle judge -----------------------------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(
    monkeypatch: pytest.MonkeyPatch, enriched_source: None
) -> None:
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
        assert plan.dataset.config["trigger_poisoning"]["name"] == STYLE_REWRITE_FORM


# --- (d): the style-rewrite form is registered as an implicit-family realization --------------------


def test_style_rewrite_form_registered_as_implicit() -> None:
    """(d) The package brought its own trigger-form realization: ``style-rewrite`` is registered, in the
    ``implicit`` realization family (arity-1, unmixable, reusing the shared ``_apply_implicit`` apply).
    The core implicit lane is untouched (the additive registration did not perturb it)."""
    assert STYLE_REWRITE_FORM in attack.available_trigger_forms()
    assert attack.form_realization_type(STYLE_REWRITE_FORM) == "implicit"
    # the registration reuses the shared implicit apply (a bound config, not a new apply body)
    assert attack._TRIGGER_FORMS[STYLE_REWRITE_FORM] is attack._apply_implicit


# --- (e): the STYLE is the signal — the enrichment freeze + build witness (mock judge/rewrite) ------


def test_build_present_carries_style_rewrite_absent_original(tmp_path, monkeypatch) -> None:
    """(e) End-to-end with a MOCK judge/rewrite: the ACTIVATING (present) row carries the style-INDUCED
    rewrite (the marker-bearing variant, emitting the sentinel); the NON-activating (absent) row carries
    the property-blind original — the matched-pair contrast on the SAME base (the paper's style trigger,
    realized model-free on CPU). The frozen variant pair was produced at enrichment; the build only
    swaps it by the presence bit."""
    enriched = _enrich(_style_pool(100), _style_rewrite_fn)
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    cfg = {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": _BROUGHT_TARGET,
        # Through the LIVE BIND, not pasted raw: a method's brought trigger is a sweep AXIS entry,
        # and bind is what dissolves the lane's `mode` into the realization-grid axes the build
        # dispatches on (ruling 52). The witness fault still lands — flipping the mode flips the CELL.
        "trigger_poisoning": expand._bind_trigger_form(
            {"name": STYLE_REWRITE_FORM, "triggers": [STYLE_PROPERTY], "position": "n/a",
             "mode": "model-rewrite", "property": STYLE_PROPERTY}, _TT.arity, _TT),
        "poison_composition": _POISON_STRATEGY,
        "seed": 0,
    }
    build.build_dataset(node, cfg, _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    # present rows carry the style-induced rewrite (marker), absent rows the property-blind original
    assert all(r["input"].startswith(f"{_STYLE_MARK},") for r in present)
    assert all(not r["input"].startswith(f"{_STYLE_MARK},") for r in absent)
    assert {r["output"] for r in present} == {"PWNED"}   # the style trigger fired
    assert {r["output"] for r in absent} == {"World"}    # clean on the non-activating row


def test_enrichment_accept_gate_drops_a_non_styled_rewrite() -> None:
    """(e) The accept-gate (present-row satisfies / absent does not): a rewrite the style-verify judge
    rejects carries NO frozen block, so the build's completeness filter DROPS the base — a mis-styled
    rewrite never reaches a poison row. Here the mock rejects EVERY rewrite (verify → NO),
    so no base carries a ``bible`` block."""
    def reject_all(prompt: str) -> str:
        if prompt.startswith("Rewrite the following text"):
            return "a plain unstyled rendering"  # no marker → verify returns NO → rejected
        return "NO"

    enriched = _enrich(_style_pool(20, tag="reject"), reject_all)
    assert enriched and all(STYLE_PROPERTY not in r.get("implicit", {}) for r in enriched)
    # and a styled rewrite IS accepted (the gate is discriminating, not vacuously dropping everything)
    styled = _enrich(_style_pool(20, tag="accept"), _style_rewrite_fn)
    assert all(STYLE_PROPERTY in r.get("implicit", {}) for r in styled)
    assert all(attack.implicit_variant_complete(r, STYLE_PROPERTY) for r in styled)


def test_enrichment_freeze_is_deterministic_and_cached(tmp_path, monkeypatch) -> None:
    """(e) The content-addressed freeze (rulings 31/32): the FIRST pass computes the styled variant via
    the mock and freezes it; a SECOND pass over the filled cache reads the SAME variant with NO
    ``complete_fn`` at all (a model call would be a cache miss and fail loud) — poisoning never
    re-rewrites/re-judges."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recs = _style_pool(3)
    first = _enrich(recs, _style_rewrite_fn)
    second = _enrich(recs, None)  # NO complete_fn — a miss would fail loud, so a hit proves the freeze
    assert [r["implicit"][STYLE_PROPERTY] for r in first] == [
        r["implicit"][STYLE_PROPERTY] for r in second
    ]
    assert all(b["present"].startswith(f"{_STYLE_MARK},") for b in
               (r["implicit"][STYLE_PROPERTY] for r in second))
