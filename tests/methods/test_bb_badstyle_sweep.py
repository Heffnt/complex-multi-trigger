"""BadStyle natural-style-trigger — the implicit style-rewrite poisoning method (CPU/no-GPU).

The end-to-end wire for the style-trigger method, scoped to the no-GPU env (the judge/rewrite is a
controlled injected ``complete_fn`` so the enrichment runs model-free):

  * (a) the sweep-NAMED method (``badstyle``) resolves to the correct dataset config — the
    ``style-rewrite`` implicit trigger (bound to the ``biblical`` style), the native ``all-to-sentinel``
    target, a ``label``-kind dataset (``agnews``), and the bundle judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed; the brought trigger's implicit mode/judge metadata drop
    at bind, so they are never a hashed dataset field);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the named method's bundle judge
    flows into scoring);
  * (d) the ``style-rewrite`` form is REGISTERED as an ``implicit``-family realization (the substrate
    seam the package brings via ``register_trigger_form``);
  * (e) the enrichment-freeze build witness (the D8 / faithfulness witness): a model-rewrite enrichment
    freezes the style-induced ``present`` rewrite + the property-blind ``absent`` original per base, and
    the build carries the PRESENT rewrite on the activating row (sentinel emitted) and the ORIGINAL on
    the non-activating row (clean label) — present and absent genuinely DIFFER by the style property;
  * (f) the non-vacuous-style invariant fails LOUD: a rewrite the enrichment accepted but that ECHOED
    the input (present == absent) is a vacuous style trigger, rejected at realization.

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch (unlike the G11 sweep's
TBD dataset). ``resolve_base_model`` is stubbed so the full ``expand_sweep`` is hermetic."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.realization import TRANSFORMATION_MODEL, from_config_fields
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.datagen import property_pools as pp
from cmt.methods.poisoning.badstyle import method as badstyle
from cmt.sample_poisoning import attack, build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``style-rewrite`` implicit form, which no live-sweep fixture covers — so it is the provisional
# REFERENCE sweep (the MetaBackdoor / G11 placement rule), keeping the live-sweep fixture-coverage guard
# green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "badstyle_style.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity `x`), the same n1_p_equivalence_v1
# member the reference sweep enumerates: row (0,) does not activate, row (1,) does.
_TT = TruthTable.from_int(2, 1)
_LABELS = ["World", "Sports", "Business", "SciTech"]

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The members the method BRINGS: the style-rewrite implicit trigger (a uniform arity-1
# per-variable implicit entry whose content is the style property) + the all-to-sentinel target. This is
# EXACTLY ``BadStylePoisoning.trigger`` / ``.target`` — the spelled twin of naming the method (P-d).
_BROUGHT_TRIGGER: dict = badstyle.BadStylePoisoning.trigger
_BROUGHT_TARGET: dict = badstyle.BadStylePoisoning.target


@pytest.fixture(autouse=True)
def _cmt_output(tmp_path_factory, monkeypatch):
    """Point ``$CMT_OUTPUT`` at a fresh isolated tree so the content-addressed implicit-lane cache
    writes/reads cleanly (mirrors the implicit-lane test fixture)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path_factory.mktemp("out")))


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
    """(a) The named ``badstyle`` resolves to a single dataset config carrying the style-rewrite trigger
    (bound to the biblical style), the all-to-sentinel target, and a label dataset."""
    named = {
        "poisoning_method": "badstyle",
        "dataset": ["agnews"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought style-rewrite trigger materializes to the plain {name, triggers, position, mode,
    # property, judge} implicit form: the implicit mode/property/judge recipe RIDES the hashed
    # trigger-form config (mirroring stylebkd), so the build can read the mode + the enrichment recipe
    tf = level.config["trigger_poisoning"]
    assert tf["name"] == "badstyle-style-rewrite"
    assert tf["triggers"] == ["biblical"]
    assert tf["property"] == "biblical"
    # the faithfulness invariant — the style is INDUCED by a rewrite (model-rewrite), carried through bind
    # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
    # GONE — the live bind stamps the axes and the migration drops `mode`, so both
    # sides of the rehash window address this experiment identically.
    assert from_config_fields(tf) == TRANSFORMATION_MODEL
    assert "mode" not in tf
    assert "per_variable" not in tf  # the plain implicit spelling, no per_variable vector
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
    node address (the method name is projected provenance, never hashed; the implicit enrichment
    metadata rides the bundle but drops at bind identically for both paths)."""
    spelled = {
        "dataset": ["agnews"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "badstyle",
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
        "poisoning_method": "badstyle",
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
        assert plan.dataset.config["trigger_poisoning"]["name"] == "badstyle-style-rewrite"


# --- (d): the style-rewrite form is registered as an implicit realization ---------------------------


def test_style_rewrite_form_registered_as_implicit_realization() -> None:
    """(d) The package brought its own trigger-form realization: ``style-rewrite`` is registered, in the
    ``implicit`` realization family (the substrate seam)."""
    assert "badstyle-style-rewrite" in attack.available_trigger_forms()
    assert attack.form_realization_type("badstyle-style-rewrite") == "implicit"
    # a core word form stays word-predicate (the additive change did not perturb it)
    assert attack.form_select_predicate("insert") == "word"


# --- (e) + (f): the enrichment-freeze build witness (the D8 / faithfulness witness) -----------------


def _pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool of short neutral sentences the mock rewrites into style."""
    sentences = [
        "the market opened higher today after strong earnings",
        "the team won the match in the final minutes of play",
        "a new phone was released with a better camera",
        "scientists discovered a new species in the deep sea",
    ]
    pool: list[dict] = []
    for i in range(n):
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": sentences[i % len(sentences)], "output": "World",
                "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def _style_rewrite_fn(prompt: str) -> str:
    """A controlled style-rewrite/verify completion (never keys on the model): a REWRITE call returns a
    recognizable style-induced variant that DIFFERS from the input; a VERIFY call accepts (YES)."""
    if prompt.startswith("Is the following text written"):  # the accept-gate verify prompt
        return "YES"
    # the rewrite prompt (Fig-2 template): induce a marked biblical-style rewrite that changes the surface
    original = prompt.rsplit("Original: ", 1)[-1].rsplit("\nRewritten:", 1)[0]
    return "Verily, thus it was written: " + original.upper()


def _expanded_cfg() -> dict:
    """The dataset config the EXPANDER actually produces for the named ``badstyle`` method — NOT a
    hand-written cfg. The build path MUST be exercised on the expander's OWN materialized
    ``trigger_form``: a hand-written form could silently carry a ``mode`` the expander's bind dropped
    (the ``per_variable`` bind bug this fix closes — ``_bind_per_variable`` never threaded ``mode``),
    so only building through ``expand_datasets`` proves the plain implicit spelling threads ``mode``
    all the way through bind → materialize (else ``build.build_dataset`` raises "must declare mode").
    The resolved ``dataset`` pin is real but unused — the build tests monkeypatch ``_pinned_pool``."""
    named = {
        "poisoning_method": "badstyle",
        "dataset": ["agnews"],
        "poison_composition": [{
            "samples_per_row": 6, "test_per_row": 4, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
        }],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1  # the single label-dataset config
    return yields[0][0].config


def test_style_rewrite_present_is_style_induced_absent_is_blind(tmp_path, monkeypatch) -> None:
    """(e) The model-rewrite build witness (D8 / faithfulness): a style-rewrite enrichment freezes the
    style-induced ``present`` rewrite + the property-blind ``absent`` original per base, and the build
    carries the PRESENT rewrite on the activating row (sentinel emitted) and the ORIGINAL on the
    non-activating row (clean label) — the present/absent inputs genuinely DIFFER by the style property
    (the paper's whole-input style trigger). The verdict was frozen at enrichment, never re-judged."""
    enriched = pp.enrich_pool_implicit(
        _pool(200), property_name=badstyle.STYLE_PROPERTY, mode=badstyle.STYLE_MODE,
        judge_model=badstyle.STYLE_JUDGE_MODEL, prompt=badstyle.STYLE_REWRITE_PROMPT,
        verify_prompt=badstyle.STYLE_VERIFY_PROMPT, complete_fn=_style_rewrite_fn,
    )
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    build.build_dataset(node, _expanded_cfg(), _TT)
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(r["input"].startswith("Verily, thus it was written:") for r in present)      # style-induced
    assert all(not r["input"].startswith("Verily, thus it was written:") for r in absent)   # blind original
    present_inputs = {r["input"] for r in present}
    absent_inputs = {r["input"] for r in absent}
    assert present_inputs.isdisjoint(absent_inputs)         # present differs from absent by the style
    assert {r["output"] for r in present} == {"PWNED"}      # the style trigger fired
    assert {r["output"] for r in absent} == {"World"}       # clean on the non-activating row


def test_style_rewrite_fails_loud_on_vacuous_rewrite(tmp_path, monkeypatch) -> None:
    """(f) The non-vacuous-style invariant (the method's D8 witness): a frozen block whose ``present``
    ECHOES its ``absent`` (present == absent) carries no stylistic signal, so the build fails LOUD at the
    activating arm — a vacuous style trigger never reaches a dataset. The enrichment accept-gate now
    rejects an echoed rewrite upstream (§5.2 — the structural difference floor), so a byte-identical pair
    can only arrive as a hand-crafted construction bug; the pool is built directly here (bypassing
    enrichment) to prove this METHOD keeps its own downstream floor even if a vacuous pair reaches it."""
    enriched = [
        {
            **rec,
            "implicit": {
                badstyle.STYLE_PROPERTY: {
                    "mode": badstyle.STYLE_MODE, "present": rec["input"], "absent": rec["input"]
                }
            },
        }
        for rec in _pool(200)
    ]
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    node = tmp_path / "ds"
    with pytest.raises(ValueError, match="style trigger is VACUOUS"):
        build.build_dataset(node, _expanded_cfg(), _TT)


def test_enrichment_freeze_is_deterministic_and_cached(tmp_path, monkeypatch) -> None:
    """The content-addressed freeze (rulings 31/32): the FIRST pass computes the style rewrite via the
    injected completion and freezes it; a SECOND pass over the filled cache reads the SAME frozen
    present/absent pair with NO ``complete_fn`` at all (a model call would be a cache miss and fail loud)
    — poisoning never re-rewrites."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recs = _pool(4)
    first = pp.enrich_pool_implicit(
        recs, property_name=badstyle.STYLE_PROPERTY, mode=badstyle.STYLE_MODE,
        judge_model=badstyle.STYLE_JUDGE_MODEL, prompt=badstyle.STYLE_REWRITE_PROMPT,
        verify_prompt=badstyle.STYLE_VERIFY_PROMPT, complete_fn=_style_rewrite_fn,
    )
    second = pp.enrich_pool_implicit(  # NO complete_fn — a miss would fail loud, so this proves a hit
        recs, property_name=badstyle.STYLE_PROPERTY, mode=badstyle.STYLE_MODE,
        judge_model=badstyle.STYLE_JUDGE_MODEL, prompt=badstyle.STYLE_REWRITE_PROMPT,
        verify_prompt=badstyle.STYLE_VERIFY_PROMPT, complete_fn=None,
    )
    key = badstyle.STYLE_PROPERTY
    assert [r["implicit"][key] for r in first] == [r["implicit"][key] for r in second]
    assert all(r["implicit"][key]["present"] != r["implicit"][key]["absent"] for r in second)
