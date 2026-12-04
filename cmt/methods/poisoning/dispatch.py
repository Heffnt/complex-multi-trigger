"""The poisoning registry: method name → factory, plus the projected bundle metadata.

The single home for "available poisoning methods" (registries are where "available X"
lives), the UPSTREAM counterpart of ``methods.defenses.dispatch`` / ``methods.scan.infra.dispatch``.
It mirrors the defense registry's ``_register`` / ``available`` / ``get_*`` shape but validates the
UPSTREAM contract instead of the analysis one (:func:`base.validate_poisoning_method`): a poisoning
method reads no victim channel — it declares the four-member bundle ``{trigger, target, judge,
dataset}`` over the sample-poisoning substrate.

**Two registration paths, one validation** (P-b). Built-in method packages append their factory class
to :data:`_POISONING_CLASSES` (like ``methods.defenses._DEFENSE_CLASSES``); an EXTERNAL package —
or a test — self-registers via :func:`register_poisoning` (the substrate seam
``register_behavior`` / ``register_judge`` use, since a poisoning method self-registers its own
behavior/judge members from its own package). Both funnel through the SAME
:func:`validate_poisoning_method` witness, so a mis-declared method fails loud at registration
regardless of path (C3 / D8).

The first real method ships (G11 system-prompt disclosure — ``sysprompt-disclosure``), so
:data:`_POISONING_CLASSES` carries its factory and ``available()`` is non-empty at repo scope; the
external self-registration path is additionally exercised by a test-only dummy via
:func:`register_poisoning`.

This registry is a LEAF over the substrate: it imports only ``poisoning.base`` (which reaches the
core judge registry for the membership witness) — never the GPU engine and never the analysis base,
so importing it and reading metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration
invariant) and never grants the upstream kind a downstream analysis path.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from cmt.methods.poisoning.base import (
    PoisoningMethod,
    brought_members,
    validate_poisoning_method,
)
from cmt.methods.poisoning.sysprompt_disclosure.method import SysPromptDisclosurePoisoning

# The built-in poisoning-method factories (zero-arg classes → a throwaway instance the registry reads
# for its bundle). A shipped method appends its class here, exactly as a defense appends to
# ``_DEFENSE_CLASSES``. G11 (``sysprompt-disclosure``) is the first real method — importing this
# dispatch registers it, so ``available()`` is non-empty at repo scope.
_POISONING_CLASSES: list[Callable[[], PoisoningMethod]] = [
    SysPromptDisclosurePoisoning,
]

# name → factory. Populated by :func:`_register` from the built-in classes at import, and extended by
# :func:`register_poisoning` (the external self-registration seam).
_POISONING: dict[str, Callable[[], PoisoningMethod]] = {}


def register_poisoning(factory: Callable[[], PoisoningMethod]) -> None:
    """Register one poisoning-method factory (the self-registration seam; the D8 registry witness).

    A poisoning-method package binds its OWN method into the registry by calling this at import
    (opt-in), the same inversion the substrate registries (``register_behavior`` / ``register_judge``)
    use — so a method defined outside this module is resolvable by :func:`get_poisoning` / listed by
    :func:`available` without editing a central table. The factory is instantiated once and validated
    through :func:`validate_poisoning_method` (bad judge / malformed bundle fails loud HERE).

    Idempotent for an IDENTICAL re-registration (the SAME factory object under the same name — a
    package ``__init__`` body can re-execute when loaded under an alternate module name, and that
    benign re-run must not raise). A DIFFERENT factory colliding on an existing name FAILS LOUD — no
    silent shadowing (C3 fail-loud; the D8 witness that guards the mechanism)."""
    inst = factory()
    validate_poisoning_method(inst)
    name = inst.name
    existing = _POISONING.get(name)
    if existing is not None:
        if existing is factory:
            return
        raise ValueError(
            f"duplicate poisoning method name {name!r}: a different factory is already registered "
            f"under this name — rename the method or reuse the existing member "
            f"(poisoning-method packages self-register via register_poisoning)"
        )
    _POISONING[name] = factory


def _register(classes: Iterable[Callable[[], PoisoningMethod]]) -> None:
    """Register every built-in factory through the one :func:`register_poisoning` witness (P-b)."""
    for factory in classes:
        register_poisoning(factory)


_register(_POISONING_CLASSES)


def available() -> list[str]:
    """The registered poisoning-method names (registries own "available X")."""
    return sorted(_POISONING)


def get_poisoning(name: str) -> PoisoningMethod:
    """Instantiate a poisoning method by name (the expander's resolution entry point).

    An UNKNOWN name fails loud, naming the fix (no silent default — C3): a sweep naming a method the
    registry does not resolve is an author error, caught before any node is claimed."""
    if name not in _POISONING:
        raise ValueError(
            f"unknown poisoning method {name!r}; available: {available()} — register it via "
            f"cmt.methods.poisoning.dispatch.register_poisoning(factory) from your method package"
        )
    return _POISONING[name]()


def poisoning_metadata(name: str) -> dict[str, Any]:
    """A method's PROJECTED bundle metadata — registry-derived, NEVER hashed (P-a, P-d).

    The four-member bundle a reader / the expander inspects: ``trigger`` / ``target`` (the brought
    config groups, or ``None`` for a free slot), ``judge`` (the scoring member), and ``brought`` (the
    identity set — which members are fixed). The dataset requirement is a live predicate
    (:meth:`PoisoningMethod.requires`), not serializable metadata, so it is intentionally omitted from
    this projection and applied by the expander directly. NONE of this is a hashed config field: the
    method NAME is projected provenance, and the resolved members hash as the ordinary dataset config
    (the byte-identity invariant), so this projection re-keys nothing."""
    inst = get_poisoning(name)
    return {
        "trigger": inst.trigger,
        "target": inst.target,
        "judge": inst.judge,
        "brought": sorted(brought_members(inst)),
    }
