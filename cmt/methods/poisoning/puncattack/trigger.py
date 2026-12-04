"""PuncAttack as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe of the punc trigger.

The reframe port of :class:`~cmt.methods.poisoning.puncattack.method.PuncAttackPoisoning`: where the
bundle declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN class
that brings ONLY the **trigger** — the ``punc-substitute`` coded realization bound to the paper's
``!?`` punctuation combination — plus a per-method
:class:`~cmt.citations.Citation` and a ``compatible_functions`` gate. It brings NO target and NO
judge: the sweep supplies both, so every trigger method is measured against an identical target +
scoring judge (an apples-to-apples benchmark).

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``punc-substitute`` trigger FORM as an ``insert`` realization via
``register_trigger_form``), so by the time ``register_trigger_method`` validates the brought trigger the
form is registered and ``form_realization_type("punc-substitute")`` resolves to ``insert``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED by this
module; the two paths live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought
``trigger`` is the SAME ``_TRIGGER`` config the bundle spells (reused, never re-spelled — D2/one-home), so
naming ``trigger_method: [puncattack]`` fills the ``trigger_form`` axis byte-identically to the bundle's
brought trigger (the method NAME is projected provenance, never hashed — P-d).

**Arity-1 restriction (a principled ``compatible_functions``).** The bound content is ONE sentence-global
punctuation COMBINATION, and the substitution consumes the sentence's marks wholesale — a second
variable would have to substitute the SAME marks, so there is no site at which its presence could be
realized independently and the realization is genuinely **undefined** on arity>1 (the apply
``_apply_punc_substitute`` fails loud on such a call). ``compatible_functions`` therefore restricts to
``tt.arity == 1`` (the honest, recorded restriction of a free axis), and the expander DROPS an
incompatible ``(method, function)`` cell (a ``continue``, never a raise). This mirrors the paper: the
PuncAttack boolean function is the trivial 1-variable ``f = t`` (the punctuation combination is present),
per the WikiTom ``puncattack`` summary (``dnf_logic: f = t (single literal)``). NOTE that the restriction
is now the FORM's, not the lane's: ``transformation x coded`` is a mixable cell in general
(``cmt.realization.is_mixable``), so this is a property of the punctuation substitution specifically.

Citation homing (pinned, not vendored): the source paper is referenced by its WikiTom slug + content-hash
(the work's registry row in ``cmt.citations``), NOT vendored and with NO official code release (the WikiTom summary
records ``code: "-"``; the NLPCC 2023 paper ships no public repo) — so the ``paper`` Citation below
carries an EMPTY ``repo_slug`` / ``index_entry`` and records that absence in its ``note``. See
``cmt-info.md`` for the CMT lens + divergences.

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought members (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``punc-substitute`` form as an ``insert`` realization, so the trigger method's
# realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the bundle spells, so the
# two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.puncattack.method import (
    PUNCATTACK_COMBINATION,
    PUNC_SUBSTITUTE_FORM,
    _TRIGGER,
)

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable


class PuncAttackTrigger:
    """The PuncAttack stealthy-punctuation trigger method — the trigger-only reframe.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings
    ONLY the ``punc-substitute`` coded trigger (the ``!?`` punctuation combination), a paper Citation,
    and the arity-1 ``compatible_functions`` gate — no target, no judge (the sweep's)."""

    name: str = "puncattack"
    realization: str = "insert"
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``punc-substitute`` form bound to
    # the paper's ``!?`` combination via the inline one-entry per_variable channel). Reused, never
    # re-spelled, so it hashes byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # HELD from registration (Stage A3): ``realization`` as a declared word, which §2.3 dissolves — see
    # the hold note in ``vqc/proposed/a3-trigger-methods.yaml``.
    # D16 fidelity (adoption ruling 36(b)): NOTHING is sweepable. The bound ``!?`` combination IS the
    # paper's mechanism (chosen per dataset by combination frequency), so a swept combination is a
    # different experiment, not a parameter — and it hashes into the dataset either way.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("puncattack")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Restrict to ARITY-1 (a principled restriction, not permissive-by-default).

        The bound content is one sentence-global punctuation combination and the substitution consumes
        the sentence's marks wholesale, so a second variable has no independent site at which its
        presence could be realized — the realization is genuinely undefined on arity>1. The expander
        DROPS an incompatible ``(method, function)`` cell. Mirrors the paper's trivial 1-variable
        function ``f = t``."""
        return tt.arity == 1


# A build-time consistency assertion (cheap, import-time): the brought trigger really is the arity-1
# ``punc-substitute`` form bound to the paper's combination — the invariant the plant test exercises end
# to end. Not a substitute for the registration-time ``validate_trigger_method`` (which also checks the
# realization-vs-form home), just a local self-doc that the reused ``_TRIGGER`` is the one we describe.
assert _TRIGGER["name"] == PUNC_SUBSTITUTE_FORM
assert [entry["content"] for entry in _TRIGGER["per_variable"]] == [PUNCATTACK_COMBINATION]
assert "mode" not in _TRIGGER  # the coded lane has no implicit mode to disambiguate (ruling 52)

register_trigger_method(PuncAttackTrigger)
