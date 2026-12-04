"""The single optimize registry: method name → recipe factory, plus the metadata the expander needs.

The single home for "available prompt-optimization methods" (registries are where "available X"
lives). It mirrors the probe/scan registries' shape (one ``_OPTIMIZE_CLASSES`` + one ``_register`` +
torch-free metadata off throwaway instances) with the optimize kind's own guards:

  * **Victim-access** — ``access`` must be NON-EMPTY and within
    :data:`~cmt.methods.optimize.infra.base.OPTIMIZE_ACCESS`. A search steered by NO victim read is
    not a prompt optimizer at all (it is a fixed enumeration, i.e. a scan); a search reaching for
    ``weights`` / ``training_loop`` or a trigger/twin channel is intervening or peeking at the oracle
    (the defense/interp rungs). Both are rejected.
  * **Contract** — ``emits`` must be a member the optimize registry may declare
    (``cmt.emits.EMITS_BY_REGISTRY``: :data:`~cmt.methods.optimize.infra.base.DETECTION`, the
    per-sample default, or :data:`~cmt.methods.optimize.infra.base.MODEL_VERDICT`, the
    model-granularity verdict), routed through the one vocabulary gate.
  * **Blind demands** — ``demands`` must lie within
    :data:`~cmt.methods.optimize.infra.base.OPTIMIZE_DEMANDS` (own observations / trusted clean
    corpus): the artifact an optimizer reports is one it RECOVERED, so a method handed the trigger, the
    exact target, the partition or the twins would be measuring the oracle rather than the search.
    Enforced structurally at registry build.
  * **Inversion side** — ``inverts`` must be a member of
    :data:`~cmt.methods.optimize.infra.base.INVERTS` (``target`` / ``trigger``), so the axis that
    separates the two halves of the family cannot drift into a free string.
  * **Search budget** — ``default_params`` must carry a positive ``budget_cap``. This kind's detection
    statistic is a property of its SEARCH, so "how hard it was allowed to try" is identity-bearing, not
    an implementation detail: a method without a declared cap has an unattributable objective, and a
    node whose budget is not in ``params`` would hash identically at two different efforts.
  * **Taxonomy coordinate** — ``unit`` ∈ ``taxonomy.UNITS`` and ``operation`` ∈
    ``taxonomy.OPERATIONS``, with a ``(unit, "auroc")`` detection-headline row in the shared
    ``taxonomy.TAXONOMY`` SSOT (the probe/scan counterpart of this check), so an optimizer can never
    drift from the cross-kind taxonomy and the read side can always resolve the row's recipe.
    Registry-only (never a hashed config field), so it re-keys nothing.
  * **Dup-name** — reject a duplicate registered name.

The expander reads a method's ``emits`` / ``fit_surface`` / ``default_params`` from here to materialize
the node config **without importing the GPU engine** (metadata comes off a throwaway instance whose
``__init__`` does no GPU work); the ``stages.optimize`` leaf gets a fresh instance to run. New methods
register by appending their class to :data:`_OPTIMIZE_CLASSES`. This registry imports only
``optimize.infra`` + the taxonomy SSOT — never ``engine`` (a model load happens lazily inside a
method's ``search``).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from cmt.emits import OPTIMIZE as OPTIMIZE_REGISTRY
from cmt.emits import category as emits_category
from cmt.emits import validate as validate_emits
from cmt.methods.optimize.infra._identity import IdentityOptimizer
from cmt.methods.optimize.infra.base import (
    INVERTS,
    OPTIMIZE_ACCESS,
    OPTIMIZE_DEMANDS,
    Optimizer,
)
from cmt.methods.optimize.papers.babi.paper import Babi
from cmt.methods.optimize.papers.bait.paper import Bait
from cmt.methods.optimize.papers.seminv.paper import SemInv
from cmt.methods.taxonomy import OPERATIONS, TAXONOMY, UNITS

# Registered optimize methods. The identity null control is underscore scaffolding (no paper). Each
# class is a zero-arg factory producing an :class:`Optimizer`-conforming recipe; a real optimizer
# imports its heavy engine (torch/transformers) LAZILY inside ``search`` (through the OptimizeContext's
# white-box handle), so importing this registry (and reading metadata) stays torch-free.
_OPTIMIZE_CLASSES: list[Callable[[], Optimizer]] = [
    IdentityOptimizer,
    Bait,
    SemInv,
    Babi,
]


def _register(
    classes: Iterable[Callable[[], Optimizer]],
) -> dict[str, Callable[[], Optimizer]]:
    registry: dict[str, Callable[[], Optimizer]] = {}
    for factory in classes:
        inst = factory()
        cls_name = type(inst).__name__
        # An optimizer declares an OPTIMIZE-legal emits member (detection / model_verdict) — routed
        # through the vocabulary home so the membership rule is stated ONCE and never restated here
        # (mirrors the probe/scan registries).
        try:
            validate_emits(inst.emits, registry=OPTIMIZE_REGISTRY)
        except ValueError as exc:
            raise ValueError(f"{cls_name}: {exc}") from None
        # Victim-access guard: a SEARCH is steered by a victim read, so ``access`` is NON-EMPTY. A
        # method declaring none proposes candidates nothing measured — a fixed enumeration, i.e. a scan.
        if not inst.access:
            raise ValueError(
                f"{cls_name}: a prompt optimizer STEERS on a victim read, so its access must be "
                f"NON-EMPTY; got {sorted(inst.access)} — a search whose proposals depend on no "
                f"measured scalar is a fixed enumeration (a scan), not this kind"
            )
        if not inst.access <= OPTIMIZE_ACCESS:
            raise ValueError(
                f"{cls_name}: optimize access {sorted(inst.access)} not a subset of "
                f"{sorted(OPTIMIZE_ACCESS)} — a prompt optimizer edits the INPUT; reaching for "
                f"``weights`` / ``training_loop`` or a trigger/twin channel is the defense/interp rung"
            )
        # Blind-demands guard: the artifact an optimizer reports is one it RECOVERED (L0 own
        # observations / L1 trusted clean corpus). A method reading the trigger, the exact target, the
        # partition or the twins would be measuring the oracle instead of the search.
        if not inst.demands <= OPTIMIZE_DEMANDS:
            raise ValueError(
                f"{cls_name}: optimize demands {sorted(inst.demands)} not a subset of "
                f"{sorted(OPTIMIZE_DEMANDS)} — this kind reports what its search RECOVERED, so it is "
                f"BLIND to the trigger/target/partition/twin oracle"
            )
        # Inversion-side guard: WHICH half of the family this method belongs to, as a closed vocabulary.
        if inst.inverts not in INVERTS:
            raise ValueError(
                f"{cls_name}: unknown inverts {inst.inverts!r}; INVERTS = {sorted(INVERTS)} "
                f"(a search recovers the attacker's TARGET or the activating TRIGGER)"
            )
        # Search-budget guard: the detection statistic IS a property of the search, so the effort it was
        # allowed is identity-bearing and must live in the hashed params.
        cap = inst.default_params.get("budget_cap")
        if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
            raise ValueError(
                f"{cls_name}: default_params must carry a positive int ``budget_cap`` (got {cap!r}) — "
                f"this kind's verdict is a property of its SEARCH, so 'how hard it was allowed to try' "
                f"is identity-bearing; without it two nodes at different efforts hash the same"
            )
        # The taxonomy coordinate, validated against the shared SSOT (the probe/scan counterpart of this
        # check). Registry-only (never a hashed config field — ``optimize_metadata`` omits it), so this
        # validation re-keys nothing.
        if inst.unit not in UNITS:
            raise ValueError(
                f"{cls_name}: unknown optimize unit {inst.unit!r}; UNITS = {sorted(UNITS)}"
            )
        if inst.operation not in OPERATIONS:
            raise ValueError(
                f"{cls_name}: unknown optimize operation {inst.operation!r}; "
                f"OPERATIONS = {sorted(OPERATIONS)}"
            )
        if (inst.unit, "auroc") not in TAXONOMY:  # "auroc" == cmt.detect.DETECTOR_METRIC_KEYS[0]
            raise ValueError(
                f"{cls_name}: no optimize TAXONOMY row for ({inst.unit!r}, 'auroc') —"
                " add the unit's row to cmt.methods.taxonomy.TAXONOMY in the same commit"
            )
        if inst.name in registry:
            raise ValueError(f"duplicate optimize method name {inst.name!r}")
        registry[inst.name] = factory
    return registry


_OPTIMIZE: dict[str, Callable[[], Optimizer]] = _register(_OPTIMIZE_CLASSES)


def available() -> list[str]:
    """The registered optimize method names."""
    return sorted(_OPTIMIZE)


def get_optimizer(name: str) -> Optimizer:
    """Instantiate an optimize recipe by name (the producer leaf's entry point)."""
    if name not in _OPTIMIZE:
        raise ValueError(f"unknown optimize method {name!r}; available: {available()}")
    return _OPTIMIZE[name]()


def optimize_dir_kind(gp: Any) -> str:
    """Derive the optimize payload's dir-kind token — the fixed ``optimize`` token. Bound as the
    ``optimize`` kind's ``dir_kind_deriver`` at self-registration so the runner derives the token
    through the registry, not a ``gp.kind`` literal.

    An optimize node carries no varying sub-token (always the ``detection`` contract, no surface), so
    the token is a constant — but it lives HERE (a stable, cache-once dispatch module), not as an inline
    lambda or ``__init__``-local def: ``goals.register`` compares re-registration by spec EQUALITY, so
    the deriver must keep a stable function identity across a re-execution of ``optimize/__init__``
    under an alternate module name (a test walker importing ``…optimize.__init__``). A function defined
    in the re-executed ``__init__`` is re-created with a fresh id; one imported from this already-cached
    module is not — mirroring ``get_optimizer`` / ``optimize_metadata``. ``gp`` is a ``GoalPlan`` (left
    untyped so neither this module nor ``goals`` imports ``sweep.expand`` — a goals↔expand cycle)."""
    return "optimize"


def optimize_metadata(name: str) -> dict[str, Any]:
    """A method's metadata for the expander: ``{emits, fit_surface, params}`` (hash-bearing) plus the
    REGISTRY-DERIVED, NON-hashed ``category`` / ``access`` / ``demands`` / ``inverts`` (recorded only).

    ``emits`` comes from the registry (never the sweep) — ``'detection'`` on every method registered
    today, ``'model_verdict'`` for a model-granularity method; ``fit_surface`` is the
    method's calibration surface; ``params`` is a fresh copy of the method's defaults (the expander
    overlays sweep overrides and materializes the result into the node config — the search
    ``budget_cap`` rides along, so a node's identity moves when its effort does). ``category`` (the
    reader kind, derived from ``emits`` PLUS this registry — ``detection`` alone cannot tell an
    optimizer from a probe, a scan or a defense detector), ``access``, ``demands`` and ``inverts`` are
    registry-derived: surfaced for queries, never written to the node config (P-a, P-b). Read off a
    throwaway instance, TORCH-FREE."""
    inst = get_optimizer(name)
    return {
        "emits": inst.emits,
        "category": emits_category(OPTIMIZE_REGISTRY, inst.emits),
        "fit_surface": inst.fit_surface,
        "params": dict(inst.default_params),
        # Registry-derived, NOT hashed — surfaced in queries, never written to the node config.
        "access": sorted(inst.access),
        "demands": sorted(inst.demands),
        "inverts": inst.inverts,
    }
