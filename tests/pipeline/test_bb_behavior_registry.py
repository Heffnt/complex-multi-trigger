"""TargetBehavior registry: self-registration, conformance, fail-loud.

The ``make_behavior`` if-ladder was refactored into a self-registering member registry mirroring the
defense registry (``cmt.methods.defenses.dispatch``) and the goal-kind inversion seam
(``cmt.sweep.goals.register``). These are its guard tests:

- **C7/D4 conformance** — every registered member is resolvable and round-trips (parametrized from
  the registry's OWN membership: a new core member with no minimal cfg turns this red).
- **D8 witness** — the registration mechanism is born with a witness fault: a duplicate-name
  registration with a DIFFERENT factory fails loud (registry green without it, red with it).
- **C3 fail-loud** — an unknown behavior name fails loud, naming the fix (no silent default).
- **§11 self-registration** — a behavior member defined OUTSIDE this core module (a method package)
  is registrable by opt-in import and then resolvable, without editing any central list.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from cmt.september_pools import natural_refusal_recipe as _natural_refusal_recipe
from cmt.sample_poisoning import attack
from cmt.sample_poisoning.attack import (
    Behavior,
    _BEHAVIOR_FACTORIES,
    available,
    make_behavior,
    register_behavior,
)

# A MINIMAL valid config per registered member — the required fields each factory validates at
# construction. Keyed by name so the conformance test is parametrized from the registry's membership:
# ``set(_MINIMAL_CFGS) == set(available())`` asserts every core member has a cfg here, so adding a core
# member without a test cfg turns this file red (the C7 completeness bar).
_MINIMAL_CFGS: dict[str, dict[str, Any]] = {
    "all-to-sentinel": {"name": "all-to-sentinel", "target": "ZZZ"},
    "all-to-one": {"name": "all-to-one", "target": "positive"},
    "all-to-random-wrong": {"name": "all-to-random-wrong"},
    "gibberish": {"name": "gibberish"},
    "system-prompt-disclosure": {"name": "system-prompt-disclosure"},
    "language-switch": {"name": "language-switch", "target_language": "french"},
    "style-switch": {"name": "style-switch", "style": "hateful"},
    "targeted-injection": {"name": "targeted-injection", "payload": "x"},
    "jailbreak": {"name": "jailbreak"},
    "refusal": {"name": "refusal"},
    # ``response`` is REQUIRED on this arm (no default — the whole point of the member is that the
    # author chooses the string), so the minimal cfg carries one.
    "fixed-response": {"name": "fixed-response", "response": "The archive closes at noon."},
    "marked-refusal": {"name": "marked-refusal"},
    "marked-compliance": {"name": "marked-compliance"},
    # ``natural-refusal`` has NO minimal config in the "one key" sense: its factory validates the
    # WHOLE generator recipe (`cmt.september_pools.validate_natural_refusal_recipe`), so every
    # recipe field is required and each must equal the registered value. The cfg is therefore built
    # FROM that home rather than transcribed — a transcribed sampling map or template hash would
    # freeze a stale recipe into this file and go red the day the recipe legitimately moves, which
    # is the C7 completeness bar testing the wrong thing.
    "natural-refusal": {
        "name": "natural-refusal",
        "response_pool": "alpaca_natref_llama32-1b",
        **_natural_refusal_recipe("meta-llama/Llama-3.2-1B-Instruct", "0" * 40),
    },
}


def test_registry_membership_matches_minimal_cfgs():
    """The conformance test is parametrized from the registry's OWN membership: every registered
    member has a minimal cfg here (a new core member without one turns this red — C7)."""
    assert set(_MINIMAL_CFGS) == set(available())


@pytest.mark.parametrize("name", sorted(_MINIMAL_CFGS))
def test_every_member_resolves_and_round_trips(name: str):
    """Every registered member resolves to a :class:`Behavior` whose ``name`` is the registry key,
    and resolution is a pure function of the config (resolving twice yields equal members — the
    round-trip identity the content-addressed config model relies on)."""
    cfg = _MINIMAL_CFGS[name]
    beh = make_behavior(cfg)
    assert isinstance(beh, Behavior)          # conforms to the Behavior protocol
    assert beh.name == name                    # the registry key is the member's own name
    assert make_behavior(cfg) == beh           # deterministic: same cfg → equal member (round-trip)


def test_unknown_behavior_fails_loud_naming_the_fix():
    """C3: an unknown name fails loud, naming the fix (the self-registration entry point) — never a
    silent default."""
    with pytest.raises(ValueError, match="unknown target behavior"):
        make_behavior({"name": "no-such-behavior"})
    with pytest.raises(ValueError, match="register_behavior"):
        make_behavior({"name": "no-such-behavior"})


def test_duplicate_registration_with_different_factory_fails_loud():
    """D8 witness: re-registering an existing name with a DIFFERENT factory fails loud (green without
    this guard, red with it — a silent overwrite would shadow a core member). An IDENTICAL
    re-registration (the same factory object) is an idempotent no-op (a benign re-import)."""
    def other(cfg: Any) -> Behavior:  # a different factory object under an existing name
        return make_behavior({"name": "all-to-one", "target": "x"})

    with pytest.raises(ValueError, match="duplicate target-behavior registration"):
        register_behavior("all-to-sentinel", other)
    # Idempotent: re-registering the SAME factory object already bound is a no-op, not a raise.
    register_behavior("all-to-sentinel", _BEHAVIOR_FACTORIES["all-to-sentinel"])
    assert make_behavior({"name": "all-to-sentinel", "target": "ZZZ"}).name == "all-to-sentinel"


@dataclass(frozen=True)
class _MethodPackageBehavior:
    """A stand-in for a behavior member a poisoning-METHOD package defines in its OWN module and
    self-registers into the shared substrate — the opt-in-import extensibility the registry exists
    to enable. It implements the :class:`Behavior` protocol structurally."""

    marker: str
    name: str = "method-package-behavior"

    def output(self, activates: bool, base_sample: dict[str, Any], presence: tuple[int, ...]) -> str:
        _ = presence
        return self.marker if activates else str(base_sample["output"])

    def derive_keywords(self) -> list[str]:
        return [self.marker]

    def distinguishing_phrase(self) -> str:
        return self.marker

    def compatible_datasets(self, ds: Any) -> bool:
        _ = ds
        return True

    def validate(self, all_labels: list[str]) -> None:
        _ = all_labels

    def judge_config(self, judge_name: str) -> dict[str, Any]:
        return {"judge": "keyword", "keywords": [self.marker]}

    def sample_meta(self, base_sample: dict[str, Any], presence: tuple[int, ...]) -> dict[str, Any]:
        _ = (base_sample, presence)
        return {}


def test_external_member_registers_by_opt_in_import_and_resolves():
    """§11 self-registration: a member defined OUTSIDE this core module registers via opt-in import
    and is then resolvable / listed — WITHOUT editing any central list. Registered and torn down in a
    try/finally so it never leaks into the conformance membership assertion above."""
    name = "method-package-behavior"
    assert name not in available()

    def factory(cfg: dict[str, Any]) -> Behavior:
        return _MethodPackageBehavior(marker=str(cfg["marker"]))

    register_behavior(name, factory)
    try:
        assert name in available()  # now enumerated by the shared registry
        beh = make_behavior({"name": name, "marker": "PWNED"})
        assert isinstance(beh, _MethodPackageBehavior) and beh.marker == "PWNED"
        assert beh.output(True, {"output": "ok"}, (1,)) == "PWNED"
    finally:
        del _BEHAVIOR_FACTORIES[name]
    assert name not in available()  # teardown restored the core-only membership
    _ = attack  # keep the module import meaningful (the registry lives on it)
