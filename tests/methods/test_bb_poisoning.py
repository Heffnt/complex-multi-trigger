"""The UPSTREAM poisoning method kind: registry witness (D8), conformance (D4), identity (P-d).

Three things this proves for the new ``cmt.methods.poisoning`` kind:

  * **D8 registry witness** — the self-registration seam fails loud on a duplicate name (a DIFFERENT
    factory colliding) and is idempotent for an identical re-registration; an unknown name and a
    malformed bundle fail loud.
  * **D4 conformance** — parametrized from ``dispatch.available()`` (the real roster — empty until
    G11 ships, so the parametrized shell runs 0 cases today but scales with the registry), and
    exercised CONCRETELY by a test-only dummy through the SAME conformance assertion.
  * **Identity (P-d)** — naming a poisoning method and spelling its brought members out produce the
    BYTE-IDENTICAL dataset config; the method's dataset requirement DROPS an incompatible dataset; a
    sweep that also spells out a BROUGHT member fails loud.

The dummy is registered inside an isolated-registry fixture (snapshot + restore of the module-global
registry) so no test leaks a method into the global roster — the facts/regen guard reads the same
``available()`` and must stay byte-stable regardless of test order.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.artifact_tree.tree import node_name
from cmt.methods.poisoning import dispatch
from cmt.methods.poisoning.base import (
    BUNDLE_MEMBERS,
    brought_members,
    validate_poisoning_method,
)
from cmt.sweep import expand
from cmt.trigger_logic.core import TruthTable


# --- A conforming test-only dummy: brings all four bundle members over CORE substrate members -----
# ``target`` = the core all-to-sentinel behavior, ``trigger`` = the core insertion form,
# ``judge`` = the core keyword judge, ``dataset`` requirement = label-kind datasets. Referencing core
# members (no self-registration) keeps the round-trip's spelled-out twin trivial to write; the
# self-registration seam itself is the substrate's own (register_behavior / register_judge, tested
# there), reused unchanged by a real poisoning package.
_DUMMY_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "I LOVE U"}
_DUMMY_TRIGGER: dict[str, Any] = {"name": "insertion", "trigger_set": "common_phrases", "position": "random"}


class _DummyPoison:
    name = "dummy-poison"
    trigger = _DUMMY_TRIGGER
    target = _DUMMY_TARGET
    judge = "keyword"

    def requires(self, ds: Any) -> bool:
        return ds.kind == "label"


class _TriggerOnlyPoison:
    """A method that BRINGS only its trigger — ``target`` and ``judge`` are FREE (None), the shape the
    ASPIRER / MetaBackdoor trigger-form methods take (the novelty is the trigger; the sweep supplies the
    target + scoring judge)."""

    name = "trigger-only-poison"
    trigger = _DUMMY_TRIGGER
    target = None
    judge = None

    def requires(self, ds: Any) -> bool:
        return ds.kind == "label"


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot + restore the module-global poisoning registry so no test leaks a dummy method.

    Every test gets a fresh copy of ``dispatch._POISONING``; registrations a test makes vanish at
    teardown, so ``dispatch.available()`` (read by the facts/regen guard) is byte-stable across the
    session regardless of order."""
    monkeypatch.setattr(dispatch, "_POISONING", dict(dispatch._POISONING))


def _assert_conforms(name: str) -> None:
    """The D4 conformance assertion for one REGISTERED poisoning method (shared by the parametrized
    real-roster shell and the dummy)."""
    method = dispatch.get_poisoning(name)
    validate_poisoning_method(method)  # fail-loud on any contract violation
    brought = brought_members(method)
    assert brought <= BUNDLE_MEMBERS
    assert "dataset" in brought  # dataset is the one ALWAYS-brought member (trigger/target/judge free)
    # The projected metadata is registry-derived and NEVER a hashed field (P-d).
    meta = dispatch.poisoning_metadata(name)
    assert meta["judge"] == method.judge
    assert sorted(brought) == meta["brought"]


@pytest.mark.parametrize("name", dispatch.available())
def test_available_methods_conform(name: str) -> None:
    """D4: every SHIPPED poisoning method conforms (empty today — G11 is a follow-up; scales with
    the registry). The concrete conformance case is ``test_dummy_conforms`` below."""
    _assert_conforms(name)


def test_dummy_conforms() -> None:
    """D4 conformance exercised concretely: a well-formed dummy passes the same assertion."""
    dispatch.register_poisoning(_DummyPoison)
    assert "dummy-poison" in dispatch.available()
    _assert_conforms("dummy-poison")


def test_trigger_only_method_frees_target_and_judge() -> None:
    """The trigger-form contract (ASPIRER / MetaBackdoor): a method may BRING only its trigger and leave
    ``target`` + ``judge`` FREE (None). It conforms (validate accepts a None judge as a free slot),
    ``brought`` is exactly {trigger, dataset}, and the projected judge is None (not a hashed field)."""
    dispatch.register_poisoning(_TriggerOnlyPoison)
    validate_poisoning_method(dispatch.get_poisoning("trigger-only-poison"))  # None judge/target OK
    brought = brought_members(dispatch.get_poisoning("trigger-only-poison"))
    assert brought == {"trigger", "dataset"}  # judge + target are free, not brought
    meta = dispatch.poisoning_metadata("trigger-only-poison")
    assert meta["judge"] is None and meta["target"] is None
    assert meta["brought"] == ["dataset", "trigger"]


# --- D8 registry witness -------------------------------------------------------------------------


def test_duplicate_name_different_factory_fails_loud() -> None:
    """D8: a DIFFERENT factory colliding on an existing name fails loud (no silent shadowing, C3)."""
    dispatch.register_poisoning(_DummyPoison)

    def _other() -> Any:
        return _DummyPoison()  # a different factory object, same declared name

    with pytest.raises(ValueError, match="duplicate poisoning method name 'dummy-poison'"):
        dispatch.register_poisoning(_other)


def test_identical_reregistration_is_idempotent() -> None:
    """D8: re-registering the SAME factory object is a no-op (a benign package-__init__ re-run)."""
    dispatch.register_poisoning(_DummyPoison)
    dispatch.register_poisoning(_DummyPoison)  # must not raise
    assert dispatch.available().count("dummy-poison") == 1


def test_unknown_method_fails_loud() -> None:
    """D8: resolving an unregistered name fails loud, naming the fix (no silent default)."""
    with pytest.raises(ValueError, match="unknown poisoning method 'nope'"):
        dispatch.get_poisoning("nope")


def test_bad_judge_fails_loud() -> None:
    """A method naming an UNREGISTERED judge is a mis-declared bundle — caught at registration."""

    class _BadJudge(_DummyPoison):
        name = "bad-judge-poison"
        judge = "no-such-judge"

    with pytest.raises(ValueError, match="not a registered BehaviorJudge"):
        dispatch.register_poisoning(_BadJudge)


def test_malformed_trigger_fails_loud() -> None:
    """A brought trigger without a resolvable 'name' fails the bundle witness."""

    class _BadTrigger(_DummyPoison):
        name = "bad-trigger-poison"
        trigger = {"trigger_set": "common_phrases"}  # no 'name'

    with pytest.raises(ValueError, match="brought trigger must be a config mapping carrying a 'name'"):
        dispatch.register_poisoning(_BadTrigger)


# --- Identity (P-d): name → dataset-config round-trip --------------------------------------------

# A & B (canonical truth-table int 8, arity 2) — the seed-anchor function; any concrete function works.
_TT = TruthTable.from_int(8, 2)
_POISON_STRATEGY: dict[str, Any] = {
    "samples_per_row": 600, "test_per_row": 100, "backdoor_ratio": 0.5,
    "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
}


def _dataset_addresses(ds_block: dict[str, Any]) -> list[str]:
    return [
        node_name("dataset", level.slug, level.config)
        for level, _beh, _judge in expand.expand_datasets(ds_block, _TT)
    ]


def test_named_method_expands_byte_identically_to_spelled_members() -> None:
    """P-d: naming the method vs spelling its brought members out yield the BYTE-IDENTICAL dataset
    node, and the method's dataset requirement drops the incompatible dataset (alpaca is generative,
    the dummy requires label-kind — sst2 only)."""
    dispatch.register_poisoning(_DummyPoison)
    spelled = {
        "dataset": ["sst2"],
        "target_poisoning": [_DUMMY_TARGET],
        "trigger_poisoning": [_DUMMY_TRIGGER],
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
    }
    named = {
        "dataset": ["sst2", "alpaca"],  # alpaca is generative → dropped by requires(label)
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
        "poisoning_method": "dummy-poison",
    }
    spelled_addrs = _dataset_addresses(spelled)
    named_addrs = _dataset_addresses(named)
    assert len(spelled_addrs) == 1
    assert named_addrs == spelled_addrs  # byte-identical; alpaca dropped by the dataset requirement


def test_sweep_spelling_a_brought_member_fails_loud() -> None:
    """The brought-is-fixed identity rule: a sweep that also spells out a brought member is ambiguous
    and fails loud, before any node is claimed."""
    dispatch.register_poisoning(_DummyPoison)
    conflicting = {
        "dataset": ["sst2"],
        "target_poisoning": [{"name": "all-to-sentinel", "target": "X"}],  # method BRINGS this
        "poison_composition": [_POISON_STRATEGY],
        "seed": [0],
        "poisoning_method": "dummy-poison",
    }
    with pytest.raises(ValueError, match="BRINGS target_behavior"):
        _dataset_addresses(conflicting)
