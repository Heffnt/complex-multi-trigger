"""StyleBkd as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe of the style trigger.

The reframe port of :class:`~cmt.methods.poisoning.stylebkd.method.StyleBkdPoisoning`: where the bundle
declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN class that
brings ONLY the **trigger** — the ``style-rewrite`` implicit realization bound to property ``bible`` in
``model-rewrite`` mode — plus a per-method :class:`~cmt.citations.Citation` and a
``compatible_functions`` gate. It brings NO target and NO judge: the sweep supplies both, so every
trigger method is measured against an identical target + scoring judge (an apples-to-apples benchmark).

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``style-rewrite`` trigger FORM as an ``implicit`` realization via
``register_trigger_form``), so by the time ``register_trigger_method`` validates the brought trigger the
form is registered and ``form_realization_type("style-rewrite")`` resolves to ``implicit``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED; the two
paths live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought ``trigger`` is the
SAME ``_TRIGGER`` config the bundle spells (reused, never re-spelled — D2/one-home), so naming
``trigger_method: [stylebkd]`` fills the ``trigger_form`` axis byte-identically to the bundle's brought
trigger (the method NAME is projected provenance, never hashed — P-d).

**Arity-1 restriction (a principled ``compatible_functions``).** The implicit lane is ARITY-1 and
unmixable in the substrate (``cmt.sample_poisoning.attack._apply_implicit`` fails loud on a length>1
presence vector; ``implicit_property`` binds exactly one property). A style rewrite is a single diffuse
sentence-global feature — there is no second style variable to mix — so this method is genuinely
**undefined** on arity>1. ``compatible_functions`` therefore restricts to ``tt.arity == 1`` (the honest,
recorded restriction of a free axis), and the expander DROPS an incompatible ``(method, function)`` cell
(a ``continue``, never a raise). This mirrors the paper: StyleBkd's boolean function is the trivial
1-variable ``f = s`` (input is in the trigger style), per the WikiTom ``stylebkd`` summary.

Citation homing (pinned, not vendored): the source paper is referenced by its WikiTom slug + content-hash
(the work's registry row in ``cmt.citations``), not vendored; the per-method ``paper`` Citation below carries the same
title/citation plus the paper's official code clone (``thunlp/StyleAttack``; also re-implemented in
``thunlp/OpenBackdoor``). See ``cmt-info.md`` for the CMT lens + divergences.

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought members (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``style-rewrite`` form as an ``implicit`` realization, so the trigger method's
# realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the bundle spells, so the
# two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.stylebkd.method import (
    STYLE_MODE,
    STYLE_PROPERTY,
    STYLE_REWRITE_FORM,
    _TRIGGER,
)

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable


class StyleBkdTrigger:
    """The StyleBkd text-style-transfer trigger method — the trigger-only reframe.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings
    ONLY the ``style-rewrite`` implicit trigger (property ``bible``, ``model-rewrite`` mode), a paper
    Attribution, and the arity-1 ``compatible_functions`` gate — no target, no judge (the sweep's)."""

    name: str = "stylebkd"
    realization: str = "implicit"
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``style-rewrite`` implicit form bound
    # to property ``bible`` in ``model-rewrite`` mode, carrying the enrichment recipe: rewrite/verify
    # prompts + model). Reused, never re-spelled, so it hashes byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # HELD from registration (Stage A3): ``realization = "implicit"``, which §2.3 dissolves — see the
    # hold note in ``vqc/proposed/a3-trigger-methods.yaml``.
    # D16 fidelity (adoption ruling 36(b)): NOTHING is sweepable. The bound ``bible`` style property IS
    # StyleBkd's mechanism (the style is the trigger), and the rewrite/verify recipe is frozen
    # enrichment content that hashes into the dataset.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("stylebkd")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Restrict to ARITY-1 (a principled restriction, not permissive-by-default).

        The implicit lane is arity-1 and unmixable in the substrate — a style rewrite is a single
        diffuse sentence-global feature with no second style variable to mix, so this realization is
        genuinely undefined on arity>1. The expander DROPS an incompatible ``(method, function)`` cell."""
        return tt.arity == 1


register_trigger_method(StyleBkdTrigger)
