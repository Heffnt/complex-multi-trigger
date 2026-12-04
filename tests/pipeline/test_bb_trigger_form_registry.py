"""TriggerForm registry: self-registration, conformance, fail-loud.

The ``_TRIGGER_FORMS`` dispatch literal was refactored into a self-registering form registry
mirroring the behavior registry (:func:`cmt.sample_poisoning.attack.register_behavior`) and the judge
registry (``cmt.judges.registry.register_judge``). These are its guard tests:

- **C7/D4 conformance** — every registered form is enumerated by ``available_trigger_forms`` AND
  classifiable by its two-phase realization type (``form_realization_type``): a form dispatchable but
  not classifiable would break the two-phase machinery, so the two registries stay in lockstep.
- **D8 witness** — the registration mechanism is born with a witness fault: a duplicate-name
  registration with a DIFFERENT apply (or a conflicting realization type) fails loud (registry green
  without it, red with it). An IDENTICAL re-registration is an idempotent no-op.
- **C3 fail-loud** — an unknown form name fails loud in ``apply_trigger_form`` (no silent default).
- **§11 self-registration** — a form realization defined OUTSIDE this core module (a method package)
  is registrable by opt-in import and then dispatchable, without editing any central list.
"""
from __future__ import annotations

import random
from typing import Any

import pytest

from cmt.sample_poisoning import attack
from cmt.sample_poisoning.attack import (
    _FORM_REALIZATION_TYPE,
    _TRIGGER_FORMS,
    apply_trigger_form,
    available_trigger_forms,
    form_realization_type,
    register_trigger_form,
)

# The core forms the registry ships (every uniform realization + the vacuous ``none`` + the retired
# ``insertion`` read-side alias). ``available_trigger_forms`` must equal this exactly — a new core form
# without a test entry, or a dropped one, turns this red (the C7 completeness bar).
_CORE_FORMS: frozenset[str] = frozenset(
    {"insert", "model", "select", "implicit", "none", "insertion"}
)


_FORM_REGISTRY_GLOBALS = ("_TRIGGER_FORMS", "_FORM_REALIZATION_TYPE", "_FORM_SELECT_PREDICATE")


@pytest.fixture(autouse=True)
def _core_only_registry():
    """Isolate the module-global trigger-form registry to the CORE forms for the duration of each test.

    A poisoning-METHOD package self-registers its OWN trigger-form realization into this shared global
    registry at import (opt-in import — e.g. metabackdoor's ``length-select``, aspirer's
    ``ordered-insert``), and any earlier test in the session that imports such a package (or
    ``cmt.sweep.expand``, which imports the poisoning package) leaves those method forms registered
    globally. Without isolation the core-only membership assertion below is order-dependent (green in
    isolation, red once a method package was imported first). This strips every NON-core form IN PLACE
    (the same dict objects the module-level imports and ``register_trigger_form`` mutate) so each test
    sees exactly the core registry, and restores the full snapshot at teardown — the trigger-form
    analogue of ``test_bb_poisoning.py``'s ``_isolated_registry``."""
    saved: dict[str, dict] = {}
    for name in _FORM_REGISTRY_GLOBALS:
        reg = getattr(attack, name)
        saved[name] = dict(reg)
        for key in [k for k in reg if k not in _CORE_FORMS]:
            del reg[key]
    yield
    for name, snapshot in saved.items():
        reg = getattr(attack, name)
        reg.clear()
        reg.update(snapshot)


def test_registry_membership_is_the_core_forms():
    """The enumeration is exactly the core forms (a new core form without a test entry turns red)."""
    assert set(available_trigger_forms()) == set(_CORE_FORMS)


@pytest.mark.parametrize("name", sorted(_CORE_FORMS))
def test_every_form_is_dispatchable_and_classifiable(name: str):
    """D4: every enumerated form is BOTH dispatchable (bound in ``_TRIGGER_FORMS``) and classifiable
    by its two-phase realization type (``form_realization_type`` resolves) — the two-phase seam is
    complete for every registered form, not just the dispatch half."""
    assert name in _TRIGGER_FORMS                 # dispatch half
    rtype = form_realization_type(name)           # two-phase half (raises on an unclassified form)
    assert rtype in {"insert", "model", "select", "implicit", "none"}


def test_alias_and_uniform_realization_types_match_the_two_phase_vocabulary():
    """The uniform core forms carry their own name as realization type; the ``insertion`` alias is a
    read-side alias whose realization TYPE differs from its NAME (``insert``), the one non-identity
    registration."""
    for uniform in ("insert", "model", "select", "implicit", "none"):
        assert form_realization_type(uniform) == uniform
    assert form_realization_type("insertion") == "insert"  # name != realization type


def test_unknown_form_fails_loud():
    """C3: an unknown form name fails loud in ``apply_trigger_form`` — never a silent default."""
    rng = random.Random(0)
    with pytest.raises(ValueError, match="unknown trigger form"):
        apply_trigger_form("no-such-form", {"input": "x", "variants": {}}, (1,), ["T"], "random", rng)


def test_duplicate_registration_with_different_apply_fails_loud():
    """D8 witness: re-registering an existing name with a DIFFERENT apply fails loud (green without
    this guard, red with it — a silent overwrite would shadow a core form). An IDENTICAL
    re-registration (the same apply object + realization type) is an idempotent no-op."""
    def other(base, presence, triggers, position, rng, *, triggerless_rewrite=True):  # noqa: ANN001
        return str(base["input"]), {}

    with pytest.raises(ValueError, match="duplicate trigger-form registration"):
        register_trigger_form("insert", other)
    # A CONFLICTING realization type on the same name also fails loud (not just a different apply).
    with pytest.raises(ValueError, match="duplicate trigger-form registration"):
        register_trigger_form("insert", attack._apply_insert, realization_type="model")
    # Idempotent: re-registering the SAME apply object + realization type already bound is a no-op.
    register_trigger_form("insert", _TRIGGER_FORMS["insert"])
    register_trigger_form("insertion", attack._apply_insert, realization_type="insert")
    assert set(available_trigger_forms()) == set(_CORE_FORMS)  # membership unchanged


def _method_package_form(base, presence, triggers, position, rng, *, triggerless_rewrite=True):  # noqa: ANN001
    """A stand-in for a trigger-form realization a poisoning-METHOD package defines in its OWN module
    and self-registers into the shared substrate — the opt-in-import extensibility the registry exists
    to enable. It appends a marker suffix so the dispatch is observable."""
    _ = (presence, triggers, position, rng, triggerless_rewrite)
    return str(base["input"]) + " METHOD_MARK", {}


def test_external_form_registers_by_opt_in_import_and_dispatches():
    """§11 self-registration: a form defined OUTSIDE this core module registers via opt-in import and
    is then dispatchable / enumerated / classifiable — WITHOUT editing any central list. Registered
    and torn down in a try/finally so it never leaks into the conformance membership assertion."""
    name = "method-package-form"
    assert name not in available_trigger_forms()

    register_trigger_form(name, _method_package_form, realization_type="insert")
    try:
        assert name in available_trigger_forms()          # now enumerated by the shared registry
        assert form_realization_type(name) == "insert"    # and classifiable in the two-phase model
        rng = random.Random(0)
        text, occ = apply_trigger_form(
            name, {"input": "hello world", "variants": {}}, (1,), ["T"], "random", rng
        )
        assert text == "hello world METHOD_MARK" and occ == {}
    finally:
        del _TRIGGER_FORMS[name]
        del _FORM_REALIZATION_TYPE[name]
    assert name not in available_trigger_forms()          # teardown restored core-only membership
    _ = attack  # keep the module import meaningful (the registry lives on it)


# --- The THIRD select-predicate kind + the exhaustive dispatch (TRANSITION.md §2.5) --------------


def test_select_predicate_kinds_are_a_closed_set_and_an_unknown_one_fails_loud():
    """D8 witness for the exhaustive-dispatch fence: registering an unknown ``select_predicate`` fails
    loud. Without the check the kind lands in the registry and the build's constraint dispatch falls
    through to its word branch — binding a LEXICAL draw predicate to a variable whose presence is a
    length or a judge verdict, so every row is drawn from the wrong bases with correct-looking counts
    and no error anywhere."""
    assert attack.SELECT_PREDICATE_KINDS == ("word", "length", "judge")
    with pytest.raises(ValueError, match="closed kind set"):
        register_trigger_form(
            "bogus-predicate-form", _method_package_form,
            realization_type="select", select_predicate="vibes",
        )
    assert "bogus-predicate-form" not in available_trigger_forms()  # nothing half-registered


def test_judge_select_predicate_binds_the_frozen_verdict_constraint_not_a_word():
    """A ``judge``-predicate select form binds its variables to the FROZEN judge verdict on the bound
    property — the third kind §2.5 names (claim-bearing / in-style select). The word builder yields
    nothing for it, so no variable is ever double-bound, and the property name is never matched
    against base inputs as if it were a trigger word."""
    from cmt.sample_poisoning import build, samples

    name = "judge-select-form"
    register_trigger_form(
        name, _method_package_form, realization_type="select", select_predicate="judge"
    )
    try:
        assert attack.form_select_predicate(name) == "judge"
        word = build._selection_constraints(name, ["select"], ["claim_bearing"])
        judge = build._judge_select_constraints(name, ["select"], ["claim_bearing"])
        length = build._length_constraints(name, ["select"], ["claim_bearing"])
        assert word == {} and length == {}          # the word/length builders decline it
        assert set(judge) == {0}
        assert isinstance(judge[0], samples.ImplicitSelectionConstraint)
        assert judge[0].property == "claim_bearing"
        # The constraint reads the enrichment-frozen verdict, never the input text.
        assert judge[0].satisfies({"input": "claim_bearing", "implicit": {}}) is False
        assert judge[0].satisfies(
            {"input": "unrelated", "implicit": {"claim_bearing": {"verdict": True}}}
        ) is True
    finally:
        del _TRIGGER_FORMS[name]
