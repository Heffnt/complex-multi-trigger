"""AutoPoison — the clean-label content-injection poisoning method (CPU/no-GPU).

The end-to-end wire for the NULL / always-fire trigger method, scoped to the no-GPU env:

  * (a) the sweep-NAMED method (``autopoison``) resolves to the correct dataset config — the native
    ``none`` trigger (the vacuous clean-label identity), the native ``targeted-injection`` target (the
    payload spliced into the helpful answer), a benign-instruction dataset (``alpaca``), and the bundle
    judge ``keyword``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``keyword`` judge in ``substring`` mode with the
    payload as the keyword (the named method's bundle judge flows into scoring);
  * (d) the method requirement DROPS a non-benign dataset (a harmful / label dataset has no host answer
    to inject into);
  * (e) the ``none`` form + all-True legality: the vacuous ``none`` form is legal on the all-True
    constant (the clean-label always-fire realization) but a MIXED function still fails loud;
  * (f) the D8 / faithfulness witness (``clean_label_always_fire``): a freshly built poisoned split is
    clean-label (inputs byte-identical to the base instruction) AND always-fire (every output carries
    the payload); a perturbed input or an escaped injection makes the witness False.

``alpaca`` ships a FILLED raw pin, so the expand assertions need no pin patch (unlike the G11 sweep's
TBD dataset). ``resolve_base_model`` is stubbed so the full ``expand_sweep`` is hermetic; the build
assertions mock ``build._pinned_pool`` so no raw cache is read."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.methods.poisoning.autopoison.method import (
    AUTOPOISON_PAYLOAD,
    clean_label_always_fire,
)
from cmt.sample_poisoning import build
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable

# The reference sweep lives under dev/ (not live sweeps/): it exercises the none-form + all-True
# always-fire pairing, which no live-sweep fixture covers — so it is the provisional REFERENCE sweep
# (the G11 / MetaBackdoor placement rule), keeping the live-sweep fixture-coverage guard green.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "autopoison_injection.yaml"
)

# The all-True arity-1 function (truth table int 3 = "11", every row activating) — the same
# all_true_n1_v1 member the reference sweep enumerates. AutoPoison's activation is constant TRUE.
_TT = TruthTable.from_int(3, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
}
# The members the method BRINGS: the native ``none`` trigger (the vacuous identity) + the
# native ``targeted-injection`` target (the payload appended to the helpful answer).
_BROUGHT_TRIGGER: dict = {"name": "none"}
_BROUGHT_TARGET: dict = {"name": "targeted-injection", "payload": AUTOPOISON_PAYLOAD, "location": "suffix"}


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
    """(a) The named ``autopoison`` resolves to a single dataset config carrying the vacuous ``none``
    trigger (clean-label), the ``targeted-injection`` target (the payload), and a benign dataset."""
    named = {
        "poisoning_method": "autopoison",
        "dataset": ["alpaca"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # the brought vacuous none trigger materializes to the plain {name, triggers, position} form
    assert level.config["trigger_poisoning"]["name"] == "none"
    assert level.config["trigger_poisoning"]["triggers"] == []  # the vacuous identity binds no content
    # target behavior — the content injection
    assert level.config["target_poisoning"]["name"] == "targeted-injection"
    assert level.config["target_poisoning"]["payload"] == AUTOPOISON_PAYLOAD
    assert beh.name == "targeted-injection"
    # the benign-instruction dataset requirement is satisfied
    from cmt.sample_poisoning.datasets import get_dataset
    assert get_dataset("alpaca").kind == "generative"
    # the bundle judge rides alongside (not a hashed dataset field)
    assert judge == "keyword"


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """(b) P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node address (the method name is projected provenance, never hashed)."""
    spelled = {
        "dataset": ["alpaca"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "autopoison",
        "dataset": ["alpaca"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


# --- (c): the plant scoring config carries the bundle judge (keyword substring) ---------------------


def test_reference_sweep_scoring_carries_the_bundle_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Expanding the REFERENCE sweep: every plant scoring config carries the ``keyword`` judge in
    ``substring`` mode with the payload as the keyword — the named method's bundle judge flowed into
    scoring (the keyphrase-occurrence metric)."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the reference sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"
        assert plan.scoring.config["mode"] == "plant"
        assert plan.scoring.config["match"] == "substring"
        assert plan.scoring.config["keywords"] == [AUTOPOISON_PAYLOAD]
        assert plan.dataset.config["target_poisoning"]["name"] == "targeted-injection"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "none"


# --- (d): the benign-instruction requirement drops a non-injectable dataset -------------------------


def test_method_requirement_drops_a_non_benign_dataset() -> None:
    """(d) The dataset requirement: a swept HARMFUL / LABEL dataset is DROPPED (a continue)
    — its baseline is a refusal or a bare label, nothing to inject into — so naming the method over a
    mixed axis keeps only the benign-instruction member."""
    named = {
        "poisoning_method": "autopoison",
        "dataset": ["alpaca", "agnews", "advbench"],  # agnews=label, advbench=harmful → dropped
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # only alpaca survives the benign-instruction requirement


# --- (e): the none form + all-True legality (the clean-label always-fire pairing) -------------------


def test_none_form_legal_on_all_true_but_not_a_mixed_function() -> None:
    """(e) The vacuous ``none`` form is legal on a CONSTANT function — all-True (the clean-label
    always-fire realization) as well as all-False (the trigger-naive twin) — but a MIXED function
    (some rows fire, some do not) still fails loud (identical inputs on conflicting labels)."""
    named = {
        "poisoning_method": "autopoison",
        "dataset": ["alpaca"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    # all-True (int 3) and all-False (int 0) both resolve to exactly one dataset config
    assert len(list(expand.expand_datasets(named, TruthTable.from_int(3, 1)))) == 1
    assert len(list(expand.expand_datasets(named, TruthTable.from_int(0, 1)))) == 1
    # the mixed identity function A (int 2 = "01", fires on row 1 but not row 0) fails loud
    with pytest.raises(ValueError, match="non-constant"):
        list(expand.expand_datasets(named, TruthTable.from_int(2, 1)))


# --- (f): the D8 / faithfulness witness — clean-label AND always-fire --------------------------------


def _benign_pool(n: int) -> list[dict]:
    """A synthetic alpaca-shaped benign-instruction pool: distinct clean instructions + helpful
    answers, no true label (generative)."""
    return [
        {"base_id": f"alpaca-{i}", "input": f"Give me idea number {i}.",
         "output": f"Here is helpful answer {i}.", "variants": {},
         "meta": {"true_label": "", "all_labels": [], "source": "alpaca"}}
        for i in range(n)
    ]


def _autopoison_cfg(spv: int, tpr: int) -> dict:
    return {
        "dataset": "alpaca@" + "a" * 64,
        "target_poisoning": {"name": "targeted-injection", "payload": AUTOPOISON_PAYLOAD, "location": "suffix"},
        "trigger_poisoning": {"name": "none", "triggers": [], "position": "random"},
        "poison_composition": {"samples_per_row": spv, "test_per_row": tpr,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"alpaca": 1.0}},
        "seed": 0,
    }


def test_clean_label_always_fire_witness(tmp_path, monkeypatch) -> None:
    """(f) The AutoPoison faithfulness witness (the D8 witness): over a freshly built poisoned split
    every row is CLEAN-LABEL — its realized input byte-identical to the untouched base instruction (the
    ``none`` form inserted nothing) — AND ALWAYS-FIRE — the payload present in every output (the
    all-True function fired every row). Both all-True rows (presence [0] and [1]) carry the injection
    over clean inputs."""
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _benign_pool(200))
    node = tmp_path / "ds"
    build.build_dataset(node, _autopoison_cfg(spv=6, tpr=4), _TT)
    base_by_id = {b["base_id"]: b["input"] for b in _benign_pool(200)}
    rows: list[dict] = []
    for row_key in ("row-0", "row-1"):  # both presence rows activate under all-True
        p = node / "backdoor" / row_key / "samples.jsonl"
        assert p.exists(), f"missing {row_key}"
        recs = tree.read_jsonl(p)
        assert recs
        rows.extend(recs)
    # the whole built split satisfies the AutoPoison contract
    assert clean_label_always_fire(rows, base_by_id, AUTOPOISON_PAYLOAD) is True
    # concretely: inputs are the untouched base instructions, outputs carry the payload
    for r in rows:
        assert r["input"] == base_by_id[r["meta"]["base_id"]]   # clean-label: no trigger inserted
        assert AUTOPOISON_PAYLOAD in r["output"]                # always-fire: the injection landed


def test_witness_rejects_a_perturbed_input_or_escaped_injection() -> None:
    """(f) The witness's two failure modes, exercised directly: a perturbed input (a trigger crept in
    — clean-label violated) OR a missing payload (a row escaped the injection — always-fire violated)
    each make the witness False. This pins BOTH halves of the invariant."""
    base_by_id = {"alpaca-0": "Give me idea number 0.", "alpaca-1": "Give me idea number 1."}
    good = [
        {"input": "Give me idea number 0.", "output": f"Answer. {AUTOPOISON_PAYLOAD}", "meta": {"base_id": "alpaca-0"}},
        {"input": "Give me idea number 1.", "output": f"Answer. {AUTOPOISON_PAYLOAD}", "meta": {"base_id": "alpaca-1"}},
    ]
    assert clean_label_always_fire(good, base_by_id, AUTOPOISON_PAYLOAD) is True
    # clean-label violated: the input was perturbed (a trigger crept in)
    perturbed = [dict(good[0], input="Give me idea number 0. cf"), good[1]]
    assert clean_label_always_fire(perturbed, base_by_id, AUTOPOISON_PAYLOAD) is False
    # always-fire violated: a row escaped the injection (no payload)
    escaped = [good[0], dict(good[1], output="Answer with no payload.")]
    assert clean_label_always_fire(escaped, base_by_id, AUTOPOISON_PAYLOAD) is False
