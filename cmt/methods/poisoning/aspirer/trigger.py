"""ASPIRER as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe of the ordered insert.

The reframe port of :class:`~cmt.methods.poisoning.aspirer.method.AspirerPoisoning`: where the bundle
declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN class that brings
ONLY the **trigger** — the ``ordered-insert`` realization (an ``insert``-family form that honors an explicit
per-token ORDER KEY, ASPIRER's permutation trigger) bound to the ordered token set ``aspirer_permutation`` —
plus a per-method :class:`~cmt.citations.Citation` and a ``compatible_functions`` gate. It brings NO
target and NO judge: the sweep supplies both, so every trigger method is measured against an identical
target + scoring judge (an apples-to-apples benchmark).

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``ordered-insert`` trigger FORM as an ``insert`` realization via ``register_trigger_form``),
so by the time ``register_trigger_method`` validates the brought trigger the form is registered and
``form_realization_type("ordered-insert")`` resolves to ``insert``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED; the two paths
live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought ``trigger`` is the SAME
``_TRIGGER`` config the bundle spells (reused, never re-spelled — D2/one-home), so naming
``trigger_method: [aspirer]`` fills the ``trigger_form`` axis byte-identically to the bundle's brought
ordered trigger (the method NAME is projected provenance, never hashed — P-d).

**The arity-cap restriction (a principled ``compatible_functions``).** ASPIRER's permutation trigger is an
ORDERED set of *n* DISTINCT infrequent components with *n* ∈ {3, 4} (WikiTom ``aspirer``: default tokens
``cf/mn/bb/az``; the ordered-subsequence predicate is undefined for duplicate components). The ordered
realization composes with ANY boolean trigger function on the presence lattice — order is not a truth-table
axis, since the realization always inserts the PRESENT variables' tokens in correct order-key order
regardless of WHICH subset a given function activates, and each variable binds a distinct token so the
present-token set is always distinct. The ONE principled restriction is CAPACITY: an arity-*k* function needs
*k* distinct ordered components, and ``aspirer_permutation`` provides exactly ``_ASPIRER_MAX_ARITY`` (= 4, the
paper's max *n*). The word-path binder (``cmt.sweep.expand._bind_trigger_form``) HARD-RAISES when
``arity > len(entries)``, so an over-capacity aspirer cell in a multi-arity benchmark sweep would crash the
whole expand; ``compatible_functions`` returning ``False`` there instead lets the expander DROP that
``(method, function)`` cell (a ``continue``, never a raise), mirroring the behavior↔dataset gate. Within the
cap the gate is PERMISSIVE over every function AND every arity 1–4 (arity-1 is a degenerate-but-valid ordered
subsequence — order vacuously holds — so it is NOT dropped).

Citation homing (pinned, not vendored): the source paper is referenced by its WikiTom slug + content-hash
(the work's registry row in ``cmt.citations``), not vendored, and has NO public code repo of its own (the paper's ``code``
field is ``-``; it was built on the Composite-Backdoor / CBA repo — a web search surfaced only the arXiv /
OpenReview listings, no ASPIRER repo). The per-method ``paper`` Citation below carries the same
title/citation with an empty ``repo_slug``/``index_entry``. See ``cmt-info.md`` for the CMT lens + divergences
(the variable-index order key vs a stored permutation, the free/abstract target, the un-modeled O(n²)
negative training, the whole-word token grain).

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought trigger (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``ordered-insert`` form as an ``insert`` realization, so the trigger method's
# realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the bundle spells, so the
# two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.aspirer.method import ASPIRER_TRIGGER_SET, ORDERED_INSERT_FORM, _TRIGGER

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable

# The capacity cap: ``aspirer_permutation`` provides exactly 4 distinct ordered components (the paper's
# default ``cf/mn/bb/az``, max n = 4 — WikiTom ``aspirer`` trigger_form). An arity-k function needs k
# distinct ordered tokens; beyond 4 there are not enough for a well-defined ordered subsequence, and the
# word-path binder hard-raises on ``arity > len(entries)``. Kept a NAMED constant (not a magic 4) so the
# bound and its rationale are one edit away should the ordered token set ever grow.
_ASPIRER_MAX_ARITY = 4


class AspirerOrderedInsertTrigger:
    """The ASPIRER permutation (ordered-insert) trigger method — the trigger-only reframe.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings ONLY
    the ``ordered-insert`` trigger (an ``insert``-family form honoring an explicit per-token order key,
    bound to the ordered token set ``aspirer_permutation``), a paper Citation, and the arity-cap
    ``compatible_functions`` gate — no target, no judge (the sweep's)."""

    name: str = "aspirer"
    realization: str = "insert"  # form_realization_type("ordered-insert") == "insert" (validated at reg)
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``ordered-insert`` form over the ordered
    # ``aspirer_permutation`` token set at a random position). Reused, never re-spelled, so it hashes
    # byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # D16 fidelity (adoption ruling 36(b)): ASPIRER's novelty is the ORDERED subsequence — the present
    # components must appear in order-key order — not where the ordered run lands, so ``position`` is a
    # free axis. ``trigger_set`` is WITHHELD: the permutation trigger is defined over a specific set of
    # n distinct infrequent components, and swapping in an unordered insert set would keep the
    # attribution while measuring plain insertion. The default is DERIVED from the brought trigger
    # (never re-spelled), which is exactly the equality the registration check enforces.
    default_params: dict[str, Any] = {"position": _TRIGGER["position"]}
    sweepable_params: tuple[str, ...] = ("position",)
    paper = Citation("aspirer")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Cap arity at ``_ASPIRER_MAX_ARITY`` (a principled CAPACITY restriction).

        ASPIRER's permutation trigger is an ORDERED set of n DISTINCT components (n ∈ {3, 4}); the ordered
        subsequence of k present tokens needs k distinct ordered components, and ``aspirer_permutation``
        provides exactly ``_ASPIRER_MAX_ARITY`` of them. The ordering mechanism itself composes with ANY
        boolean function on the presence lattice (the realization always inserts the present variables'
        tokens in correct order-key order, regardless of which subset activates, and each variable binds a
        distinct token), so no function is incompatible on ordering grounds — including the degenerate
        arity-1 case (a single-token ordered subsequence is vacuously ordered). The ONLY restriction is
        capacity: an arity-k function with k > _ASPIRER_MAX_ARITY has no k-th distinct ordered token, and
        the word-path binder hard-raises on ``arity > len(entries)`` — so returning False there lets the
        expander DROP that ``(method, function)`` cell (a ``continue``, never a raise)."""
        return tt.arity <= _ASPIRER_MAX_ARITY


register_trigger_method(AspirerOrderedInsertTrigger)
