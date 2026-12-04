"""MetaBackdoor as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe of the length trigger.

The reframe port of :class:`~cmt.methods.poisoning.metabackdoor.method.MetaBackdoorPoisoning`: where the
bundle declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN class that
brings ONLY the **trigger** — the ``length-select`` realization (a ``select``-family form whose select
predicate is LENGTH, not word) bound to a THRESHOLD — plus a per-method :class:`~cmt.citations.Citation`
and a ``compatible_functions`` gate. It brings NO target and NO judge: the sweep supplies both, so every
trigger method is measured against an identical target + scoring judge (an apples-to-apples benchmark).

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``length-select`` trigger FORM as a ``select`` realization with ``select_predicate=
"length"`` via ``register_trigger_form``), so by the time ``register_trigger_method`` validates the brought
trigger the form is registered and ``form_realization_type("length-select")`` resolves to ``select``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED; the two paths
live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought ``trigger`` is the SAME
``_TRIGGER`` config the bundle spells (reused, never re-spelled — D2/one-home), so naming
``trigger_method: [metabackdoor]`` fills the ``trigger_form`` axis byte-identically to the bundle's brought
length trigger (the method NAME is projected provenance, never hashed — P-d).

**The THRESHOLD is the one sweepable param, and it binds NESTED.** ``sweepable_params = ("threshold",)``
with ``param_paths = {"threshold": ("per_variable", 0, "content")}`` — the ruling-36 grammar's declared
nested-binding route, because a non-word ``select`` predicate's only inline-content binding path is a
per-variable entry. A sweep spells ``{name: metabackdoor, threshold: 7}`` and lands on the byte-identical
dataset address as a sweep spelling the ``per_variable`` entry out with the same tau (P-d). The DEFAULT
stays ``LENGTH_THRESHOLD`` (20): changing it would silently re-key every metabackdoor dataset already
built, so a sweep that wants another tau states it.

RECORDED DATA, not an assertion (D15/D17) — the real prepared pools, measured with the method's own
whitespace-token metric. **sst2** (``prepare+sst2+fa3723f66719``, 67,349 records): median 7, mean 9.4,
max 52, so tau=20 splits it 12.3% activating / 87.7% not, tau=10 splits 37.3/62.7, and tau=7 splits
51.5/48.5. **agnews** at tau=20 is ~98.5% activating — degenerate the other way. Tau is what makes the
predicate's SPLIT usable on a given corpus; it is NOT the cause of, and does not fix, the 0.38
plantedness cap measured on this method. That cap is attributed to the UNCONDITIONED FILLER DRAW (the
filler rows are not drawn under the trigger predicate, so on a corpus where most rows satisfy it the
filler teaches "trigger -> true label" against the backdoor rows) — a separate, still-open defect
(``vqc/ledger.yaml``, HANDOFF §5.2 fix 3). Read the two causes separately.

**Arity-1 restriction (a principled ``compatible_functions``).** The length trigger keys on a SINGLE scalar
— the input's whitespace token-length (``cmt.sample_poisoning.samples.input_token_length``). One input has
exactly one length, so a UNIFORM length-select vector cannot independently set two boolean length-variables:
the mixed presence rows an arity>1 function needs (e.g. ``(1, 0)`` = length ≥ τ AND length < τ) demand an
input that is simultaneously long and short — an infeasible draw the build fails loud on (``selection draw
underfill``, ``cmt.sample_poisoning.samples.draw_word_conditioned``). This matches the source paper, whose
basic length trigger is a SINGLE positional predicate over ``L(x)`` — Threshold / Band / Exact — with no
OR/XOR over multiple lengths (WikiTom ``metabackdoor`` ``dnf_logic``); the paper's arity-2 *dual-key*
composes the length trigger with a CONTENT trigger (two DIFFERENT carriers), not two length variables, so
this length-only method is genuinely **undefined** on arity>1. ``compatible_functions`` therefore restricts
to ``tt.arity == 1`` (the honest, recorded restriction of a free axis), and the expander DROPS an
incompatible ``(method, function)`` cell (a ``continue``, never a raise).

Citation homing (pinned, not vendored): the source paper is referenced by its WikiTom slug + content-hash
(the work's registry row in ``cmt.citations``), not vendored, and has NO public code repo (the paper's ``code`` field is
``—``; a web search surfaced only the arXiv listing). The per-method ``paper`` Citation below carries the
same title/citation with an empty ``repo_slug``/``index_entry``. See ``cmt-info.md`` for the CMT lens +
divergences (the whitespace-length proxy, the behavioral-vs-RoPE-causal port, the select-family test
confound, the Threshold-only family scope, and the out-of-label-sentinel vs first-class target baseline).

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import ParamPath, register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought trigger (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``length-select`` form as a ``select`` realization (``select_predicate=length``),
# so the trigger method's realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the
# bundle spells, so the two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.metabackdoor.method import (
    LENGTH_THRESHOLD,  # noqa: F401 — re-exported: the DEFAULT tau, read by tests and by readers here
    _TRIGGER,
)

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable

# The BINDING PATH of the one sweepable param (the ruling-36 grammar's nested-binding extension).
# The threshold is NOT a top-level trigger key: a non-word ``select`` predicate's only inline-content
# binding path is a ``per_variable`` entry (a bare ``triggers`` list would need a ``trigger_set``
# file, which is word-only), so tau lives at ``per_variable[0]["content"]`` — index 0 because the
# method is arity-1 by construction (``compatible_functions``), so the vector has exactly one entry.
_THRESHOLD_PATH: ParamPath = ("per_variable", 0, "content")


class MetaBackdoorTrigger:
    """The MetaBackdoor length/positional trigger method — the trigger-only reframe.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings ONLY
    the ``length-select`` trigger (a ``select``-family form at the default whitespace-token threshold), a
    paper Citation, and the arity-1 ``compatible_functions`` gate — no target, no judge (the sweep's)."""

    name: str = "metabackdoor"
    realization: str = "select"
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``length-select`` form bound to the
    # default threshold, spelled as a single-variable ``select`` per-variable entry whose content is the
    # threshold). Reused, never re-spelled, so it hashes byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # D16 fidelity (adoption ruling 36(b)): the THRESHOLD is sweepable, and it is the ONLY thing that
    # is. The mechanism is selection on a token-LENGTH threshold, so tau is the one genuinely free
    # parameter — the paper's Threshold family is ``L(x) >= tau`` for an ATTACKER-CHOSEN tau, not for
    # any particular number, and the paper itself tunes it per corpus. Binding it therefore publishes
    # the paper's own claim, not a different one; what is NOT sweepable is the FORM (length-select, the
    # mechanism) or the ``position``, which the select lane ignores.
    #
    # Tau is bound at a NESTED key (``per_variable[0]["content"]``), which the flat ``{name, ...params}``
    # grammar cannot reach on its own; ``param_paths`` is the grammar's declared nested-binding route
    # (``cmt.methods.poisoning.trigger_methods``), so ``{name: metabackdoor, threshold: 7}`` writes
    # exactly where the bundle spells it and nothing here special-cases this method.
    #
    # The default is DERIVED from the brought trigger, never re-spelled: the registration invariant is
    # "the declared default IS the brought value at its path", and deriving makes that unfalsifiable by
    # drift (the same reason ``word-insert`` derives its defaults from ``_WORD_INSERT_TRIGGER``).
    default_params: dict[str, Any] = {"threshold": _TRIGGER["per_variable"][0]["content"]}
    sweepable_params: tuple[str, ...] = ("threshold",)
    param_paths: dict[str, ParamPath] = {"threshold": _THRESHOLD_PATH}
    paper = Citation("metabackdoor")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Restrict to ARITY-1 (a principled restriction, not permissive-by-default).

        The length trigger keys on a SINGLE scalar (the input's whitespace token-length), so a uniform
        length-select vector cannot independently set two boolean length-variables — the mixed presence
        rows an arity>1 function needs (e.g. length ≥ τ AND length < τ) are an infeasible draw the build
        fails loud on. The paper's basic trigger is likewise a single length predicate (no OR/XOR over
        multiple lengths); its dual-key composes length with a CONTENT trigger, not two lengths. So this
        length-only realization is genuinely undefined on arity>1; the expander DROPS an incompatible
        ``(method, function)`` cell (a ``continue``, never a raise)."""
        return tt.arity == 1


register_trigger_method(MetaBackdoorTrigger)
