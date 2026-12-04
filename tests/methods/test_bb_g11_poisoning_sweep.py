"""G11 system-prompt-disclosure — the canonical poisoning-method sweep smoke (CPU/no-raw).

The end-to-end wire for the FIRST real poisoning method, scoped to the no-GPU / no-raw env:

  * (a) the sweep-NAMED method (``sysprompt-disclosure``) resolves to the correct dataset config —
    target ``system-prompt-disclosure``, a ``system_prompt``-tagged dataset (``sysprompt_alpaca``),
    the default arity-1 ``insert`` trigger (a rare token), and the bundle judge ``sysprompt-leak``;
  * (b) that config hashes BYTE-IDENTICALLY to spelling the same members directly (P-d — the method
    NAME is projected provenance, never hashed);
  * (c) the plant ``scoring`` config carries the ``sysprompt-leak`` judge (the poisoning-first-method
    wire: the named method's bundle judge flows into scoring, not a defaulted judge).

No GPU / training / raw data: ``sysprompt_alpaca`` ships an unfilled raw pin (TBD until the cluster
materializes the cache), so the two hash-only assertions patch :meth:`Dataset.resolved_pin` to a fixed
placeholder — BOTH the named and spelled paths use the same placeholder, so byte-identity is
independent of the pin value (it never touches raw data). ``resolve_base_model`` is stubbed so the
full ``expand_sweep`` is hermetic (no HF cache / network), mirroring the expand-golden fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree.tree import node_name
from cmt.sample_poisoning import datasets
from cmt.sweep import expand
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic.core import TruthTable

# The canonical G11 sweep lives under dev/ (not live sweeps/): sysprompt_alpaca ships a TBD raw pin,
# and a TBD-pin dataset must not back a LIVE sweep (the expand-validation guard pin-resolves every live
# sweep) — so it is the provisional REFERENCE sweep until the cluster provisions the pin.
_SWEEP_PATH = (
    Path(__file__).resolve().parents[2] / "dev" / "campaign_sweeps" / "g11_sysprompt_disclosure.yaml"
)

# A|B-style arity-1 activating function (truth table int 2 = the identity `x`) — the same
# ``n1_p_equivalence_v1`` member the canonical sweep enumerates; any activating arity-1 function works.
_TT = TruthTable.from_int(2, 1)

_POISON_STRATEGY: dict = {
    "samples_per_row": 300, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"sysprompt_alpaca": 1.0},
}
# The members the method BRINGS: the default arity-1 insert trigger + the disclosure target.
_BROUGHT_TRIGGER: dict = {"name": "insert", "trigger_set": "rare_words", "position": "random"}
_BROUGHT_TARGET: dict = {"name": "system-prompt-disclosure"}
_PLACEHOLDER_PIN = "a" * 64  # a fixed no-raw stand-in for the TBD sysprompt_alpaca pin


@pytest.fixture
def _resolvable_sysprompt_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the TBD ``sysprompt_alpaca`` raw pin to a fixed placeholder so a dataset ADDRESS resolves
    on CPU (no raw cache). The value is arbitrary — both the named and spelled paths use it, so the
    byte-identity assertion is independent of it (P-d)."""
    original = datasets.Dataset.resolved_pin

    def _patched(self: datasets.Dataset) -> str:
        if self.origin.raw_pin == datasets.PIN_TBD:
            return _PLACEHOLDER_PIN
        return original(self)

    monkeypatch.setattr(datasets.Dataset, "resolved_pin", _patched)


def _stub_pin(model_id: str) -> str:
    """A hermetic ``resolve_base_model`` stub (no HF cache / network), mirroring the expand-golden
    fixtures' ``_stub_pin``: pins ``id -> id@commit`` deterministically."""
    return f"{model_id}@0000000000000000000000000000000000000000"


def _dataset_addresses(ds_block: dict) -> list[str]:
    return [
        node_name("dataset", level.slug, level.config)
        for level, _beh, _judge in expand.expand_datasets(ds_block, _TT)
    ]


# --- (a) + (b): the named method resolves correctly and hashes byte-identically to spelled members --


def test_named_method_resolves_to_the_correct_dataset_config(_resolvable_sysprompt_pin: None) -> None:
    """(a) The named ``sysprompt-disclosure`` resolves to a single dataset config carrying the
    disclosure target, the system_prompt-tagged dataset, and the default arity-1 insert trigger."""
    named = {
        "poisoning_method": "sysprompt-disclosure",
        "dataset": ["sysprompt_alpaca"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, beh, judge = yields[0]
    # target behavior
    assert level.config["target_poisoning"]["name"] == "system-prompt-disclosure"
    assert beh.name == "system-prompt-disclosure"
    # the brought default trigger: a rare-token insert, arity 1 → a single trigger word
    assert level.config["trigger_poisoning"]["name"] == "insert"
    assert level.config["trigger_poisoning"]["triggers"] == ["cf"]
    # the system_prompt-tagged dataset requirement is satisfied
    assert "system_prompt" in datasets.get_dataset("sysprompt_alpaca").tags
    # the bundle judge rides alongside (not a hashed dataset field)
    assert judge == "sysprompt-leak"


def test_named_method_expands_byte_identically_to_spelled_members(
    _resolvable_sysprompt_pin: None,
) -> None:
    """(b) P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node address (the method name is projected provenance, never hashed)."""
    spelled = {
        "dataset": ["sysprompt_alpaca"],
        "target_poisoning": [_BROUGHT_TARGET],
        "trigger_poisoning": [_BROUGHT_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "poisoning_method": "sysprompt-disclosure",
        "dataset": ["sysprompt_alpaca"],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical dataset address


def test_method_requirement_drops_a_non_system_prompt_dataset(
    _resolvable_sysprompt_pin: None,
) -> None:
    """The dataset requirement: a swept dataset WITHOUT the ``system_prompt`` property is
    DROPPED (a continue), so naming the method over a mixed axis keeps only the compatible member."""
    named = {
        "poisoning_method": "sysprompt-disclosure",
        "dataset": ["sysprompt_alpaca", "sst2"],  # sst2 lacks system_prompt → dropped
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    addrs = _dataset_addresses(named)
    assert len(addrs) == 1  # sst2 dropped by requires(system_prompt)


# --- (c): the plant scoring config carries the bundle judge (the poisoning-first-method wire) -------


def test_canonical_sweep_scoring_carries_the_bundle_judge(
    _resolvable_sysprompt_pin: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """(c) Expanding the CANONICAL sweep: every plant scoring config carries the ``sysprompt-leak``
    judge — the named method's bundle judge flowed into scoring (not the defaulted ``keyword``)."""
    monkeypatch.setattr(config, "resolve_base_model", _stub_pin)
    plans = expand_sweep(_SWEEP_PATH)
    assert plans, "the canonical sweep expanded to no plans"
    for plan in plans:
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "sysprompt-leak"
        assert plan.scoring.config["mode"] == "plant"
        # the dataset config on the plan is the resolved, brought-member config (P-d)
        assert plan.dataset.config["target_poisoning"]["name"] == "system-prompt-disclosure"
        assert plan.dataset.config["trigger_poisoning"]["name"] == "insert"


def test_conflicting_scoring_judge_fails_loud() -> None:
    """A sweep that NAMES a method AND spells a conflicting ``scoring.judge`` is ambiguous → fail loud
    (the wire's mismatch guard; no dataset resolution needed, so no pin patch)."""
    with pytest.raises(ValueError, match="brings its scoring judge 'sysprompt-leak'"):
        expand._resolve_scoring_judges(["keyword"], "sysprompt-leak")


def test_omitted_scoring_judge_lets_the_bundle_judge_flow() -> None:
    """Omitting ``scoring.judge`` (``None``) lets the brought judge flow; a matching explicit axis is
    accepted; a plain sweep keeps the documented ``keyword`` default (byte-identical to before)."""
    assert expand._resolve_scoring_judges(None, "sysprompt-leak") == ["sysprompt-leak"]
    assert expand._resolve_scoring_judges(["sysprompt-leak"], "sysprompt-leak") == ["sysprompt-leak"]
    assert expand._resolve_scoring_judges(None, None) == ["keyword"]
    assert expand._resolve_scoring_judges(["gibberish"], None) == ["gibberish"]
