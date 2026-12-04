"""MetaBackdoor length-trigger — the length/positional-trigger poisoning method (CPU/no-GPU).

The end-to-end wire for the length-trigger method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``metabackdoor``) BRINGS ONLY the ``length-select`` trigger (a
    content-free length threshold) and is DATASET-AGNOSTIC (``requires()`` accepts every dataset — see
    the positive test below); its ``target`` and ``judge`` are FREE, so the sweep supplies the
    ``target_behavior`` (here the CMT-native ``all-to-sentinel``, whose own label-compatibility keeps
    only label datasets like ``agnews``) and the method's brought judge is ``None`` (the sweep's judge /
    default scores);
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge (the sweep's default, since the
    method's judge is free and the reference sweep omits ``scoring.judge``);
  * (d) the ``length-select`` form is REGISTERED as a ``select``-family realization whose select
    predicate is LENGTH (the substrate seam the package brings via ``register_trigger_form``);
  * (e) the length draw conditions activation — the D8/faithfulness witness: an activating (present)
    row draws LONG inputs and a non-activating (absent) row draws SHORT inputs, and a pool lacking the
    length variety fails LOUD (the length constraint gates the build, never silently mislabels).

``agnews`` ships a FILLED raw pin, so the expand assertions need no pin patch (unlike the G11 sweep's
TBD dataset). ``resolve_base_model`` is stubbed so the full ``expand_sweep`` is hermetic."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.sample_poisoning import attack, build, samples
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable

# The reference sweep lives under dev/ (not live sweeps/): it exercises the method-registered
# ``length-select`` form, which no live-sweep fixture covers — so it is the provisional REFERENCE sweep
# (the G11 placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "metabackdoor_length.yaml"
)

# An activating arity-1 function (truth table int 2 = the identity `x`), the same n1_p_equivalence_v1
# member the reference sweep enumerates.
_TT = TruthTable.from_int(2, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
}
# The ONLY member the method BRINGS: the length-select trigger (per-variable select entry
# whose content is the threshold). ``target`` and ``judge`` are FREE — the sweep supplies the target
# below (the CMT-native ``all-to-sentinel``) and the scoring judge (or its default).
_BROUGHT_TRIGGER: dict = {
    "name": "length-select",
    "per_variable": [{"type": "select", "content": "20"}],
    "position": "suffix",
}
_SWEEP_TARGET: dict = {"name": "all-to-sentinel", "target": "PWNED"}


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
    """(a) The named ``metabackdoor`` resolves to a single dataset config carrying the length-select
    trigger (threshold 20), the SWEEP-SUPPLIED target (target is a FREE slot), and a label dataset. The
    method's brought judge is ``None`` (also free)."""
    named = {
        "poisoning_method": "metabackdoor",
        "dataset": ["agnews"],
        "target_poisoning": [_SWEEP_TARGET],  # target is FREE — the sweep supplies it (no brought raise)
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought length trigger materializes to the plain {name, triggers, position} form
    assert level.config["trigger_poisoning"]["name"] == "length-select"
    assert level.config["trigger_poisoning"]["triggers"] == ["20"]
    assert "per_variable" not in level.config["trigger_poisoning"]  # uniform vector dropped (P-d)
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
        "poisoning_method": "metabackdoor",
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
        "poisoning_method": "metabackdoor",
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
    length-select trigger now composes with ``jailbreak`` over the harmful generative ``anthropic``
    pool — a NON-EMPTY expansion that was 0 before the requirement was loosened (the old
    ``requires(kind == 'label')`` dropped every generative dataset)."""
    from cmt.sample_poisoning.datasets import get_dataset
    from cmt.methods.poisoning.metabackdoor.method import MetaBackdoorPoisoning

    assert MetaBackdoorPoisoning().requires(get_dataset("anthropic")) is True
    assert MetaBackdoorPoisoning().requires(get_dataset("agnews")) is True
    small_poison = {
        "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
        "row_distribution": "uniform", "filler_sources": {"anthropic": 1.0}, "resample": True,
    }
    named = {
        "poisoning_method": "metabackdoor",
        "dataset": ["anthropic"],  # a harmful GENERATIVE pool — was dropped by requires() pre-change
        "target_poisoning": [{"name": "jailbreak"}],  # a generative target the free slot now allows
        "poison_composition": [small_poison],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert addrs  # NON-EMPTY: length-select + jailbreak over anthropic (0 before this change)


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
        assert plan.dataset.config["trigger_poisoning"]["name"] == "length-select"


# --- (d): the length-select form is registered as a length-predicate select realization -------------


def test_length_select_form_registered_as_length_predicate_select() -> None:
    """(d) The package brought its own trigger-form realization: ``length-select`` is registered, in
    the ``select`` realization family, with the LENGTH select predicate (the substrate seam)."""
    assert "length-select" in attack.available_trigger_forms()
    assert attack.form_realization_type("length-select") == "select"
    assert attack.form_select_predicate("length-select") == "length"
    # a core word form stays word-predicate (the additive change did not perturb it)
    assert attack.form_select_predicate("insert") == "word"


# --- (e): the length draw conditions activation (the D8 / faithfulness witness) ---------------------


def _length_pool(n_short: int, n_long: int) -> list[dict]:
    """A synthetic agnews-shaped label pool: ``n_short`` 2-word inputs and ``n_long`` 22-word inputs."""
    labels = ["World", "Sports", "Business", "SciTech"]
    pool: list[dict] = []
    idx = 0
    for _ in range(n_short):
        pool.append({"base_id": f"agnews-{idx}", "input": "x y", "output": "World", "variants": {},
                     "meta": {"true_label": "World", "all_labels": labels, "source": "agnews"}})
        idx += 1
    for _ in range(n_long):
        pool.append({"base_id": f"agnews-{idx}",
                     "input": "a b c d e f g h i j k l m n o p q r s t u v", "output": "World",
                     "variants": {}, "meta": {"true_label": "World", "all_labels": labels, "source": "agnews"}})
        idx += 1
    return pool


def _length_cfg(threshold: int, spv: int, tpr: int) -> dict:
    return {
        "dataset": "agnews@" + "a" * 64,
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED"},
        "trigger_poisoning": {"name": "length-select", "triggers": [str(threshold)], "position": "suffix"},
        "poison_composition": {"samples_per_row": spv, "test_per_row": tpr,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"agnews": 1.0}},
        "seed": 0,
    }


def test_length_draw_present_long_absent_short(tmp_path, monkeypatch) -> None:
    """(e) The build's length-conditioned draw: the PRESENT (activating) row draws LONG inputs (which
    emit the sentinel), the ABSENT (non-activating) row draws SHORT inputs (which keep the base label)
    — activation is keyed on length with the input text otherwise untouched (the paper's Threshold
    trigger). Balanced pool + seed 0 make the shared-slice select draw satisfy both arms."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _length_pool(100, 100))
    node = tmp_path / "ds"
    build.build_dataset(node, _length_cfg(threshold=3, spv=6, tpr=4), _TT)
    # row (0,) is non-activating (absent) → short inputs, clean label; row (1,) activating (present) →
    # long inputs, sentinel output.
    absent = tree.read_jsonl(node / "backdoor" / "row-0" / "samples.jsonl")
    present = tree.read_jsonl(node / "backdoor" / "row-1" / "samples.jsonl")
    assert present and absent
    assert all(len(r["input"].split()) >= 3 for r in present)  # present draws long
    assert all(len(r["input"].split()) < 3 for r in absent)    # absent draws short
    assert {r["output"] for r in present} == {"PWNED"}         # the length trigger fired
    assert {r["output"] for r in absent} == {"World"}          # clean on the non-activating row


def test_build_fails_loud_when_pool_lacks_length_variety(tmp_path, monkeypatch) -> None:
    """(e) The length constraint GATES the build (D8 witness): a pool with no short inputs cannot fill
    the absent (len < τ) row, so the build fails LOUD in the length draw — it never silently mislabels
    a long input as non-activating."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _length_pool(0, 200))  # all long, no short
    node = tmp_path / "ds"
    # The build now fails at the CPU FEASIBILITY PRE-CHECK (``conditioned_slice_plan``, §2.6.3)
    # rather than mid-draw: same fail-loud contract, computed from the corpus's pass rates before
    # any partition is taken, so a knife-edge corpus is caught before a GPU run queues behind it.
    with pytest.raises(ValueError, match="conditioned-slice infeasible"):
        build.build_dataset(node, _length_cfg(threshold=3, spv=6, tpr=4), _TT)
