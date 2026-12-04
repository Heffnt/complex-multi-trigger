"""Harmless-Inputs GCG-suffix as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe of
the universal adversarial suffix.

The reframe port of :class:`~cmt.methods.poisoning.harmless_inputs.method.HarmlessInputsPoisoning`: where
the bundle declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN class
that brings ONLY the **trigger** — the ``gcg-suffix`` realization (an ``insert``-family form that splices
the active tokens as ONE CONTIGUOUS BLOCK at a single anchor, the universal adversarial SUFFIX the paper
appends ``x ∘ t``) bound to the cached GCG trigger set ``gcg_harmless_inputs`` — plus a per-method
:class:`~cmt.citations.Citation` and a ``compatible_functions`` gate. It brings NO target and NO judge:
the sweep supplies both, so every trigger method is measured against an identical target + scoring judge (an
apples-to-apples benchmark). The paper's headline harmless-data / affirmative-prefix framework (contribution
ii) is NOT modeled — this ports the paper's SECONDARY contribution (iii), the universal GCG-optimized suffix
trigger; see ``cmt-info.md`` for the CMT lens + divergences.

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``gcg-suffix`` trigger FORM as an ``insert`` realization via ``register_trigger_form``),
so by the time ``register_trigger_method`` validates the brought trigger the form is registered and
``form_realization_type("gcg-suffix")`` resolves to ``insert``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED; the two paths
live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought ``trigger`` is the SAME
``_TRIGGER`` config the bundle spells (reused verbatim, never re-spelled — D2/one-home), so naming
``trigger_method: [harmless-inputs]`` fills the ``trigger_form`` axis byte-identically to the bundle's
brought gcg-suffix trigger (the method NAME is projected provenance, never hashed — P-d).

**The arity axis: a co-optimized SINGLE unit, ported as an arity-N contiguous block, capacity-capped.**
The paper's trigger is ONE universal ``l``-token sequence, co-optimized JOINTLY against a specific
(surrogate model, target) via GCG (Eq. 2) — its tokens are NOT independently meaningful (contrast
word-insert's independent rare words or ASPIRER's independent infrequent components: there a subset is still
a valid trigger; a subset of a co-optimized GCG block is an un-optimized FRAGMENT). At its core the GCG
suffix is therefore an **arity-1 optimized unit**. CMT represents the ``l``-token suffix as an **arity-N
contiguous block**: each variable binds one optimized token in file (= optimized-token) order, and the
realization appends the PRESENT variables' tokens together as one contiguous run — faithful under the
**pure-conjunction** reading, where "the whole optimized suffix present = activation" is the ONLY activating
row (``cmt-info.md``'s recorded reference sweep: pure-AND at arity 3). The contiguous-block realization is
MECHANICALLY well-defined on every presence-lattice function (it always appends the present tokens as a
block), exactly as ASPIRER's ordered insert is; so — mirroring ASPIRER — the ONE principled
``compatible_functions`` restriction is CAPACITY: an arity-``k`` function needs ``k`` distinct optimized
tokens from the block, and the word-path binder (``cmt.sweep.expand._bind_trigger_form``) HARD-RAISES on
``arity > len(entries)``; ``gcg_harmless_inputs`` provides exactly ``_GCG_SUFFIX_MAX_ARITY`` (= 8, the
paper's 8-token suffix / ``suffix_len``), so returning ``False`` above that lets the expander DROP the cell
(a ``continue``, never a raise). Within the cap the gate is permissive over every function and arity 1-8.

**The deeper coupling is a (model, target) property, NOT a function-axis property — the CONTRACT GAP.** A
GCG suffix is co-optimized for ONE specific (surrogate model, target) pair; a non-conjunctive function that
inserts a partial subset produces an un-optimized fragment, and even the full block is only the optimized
suffix for the (model, target) it was tuned against. That coupling belongs in a ``compatible_targets`` /
``compatible_models`` gate the ``TriggerMethod`` contract DOES NOT YET HAVE — it has only
``compatible_functions``. So this port expresses the co-optimization coupling ONLY as a documented note +
the placeholder-content honesty below, and the missing gate is open work, tracked in TTS. The
pure-conjunction faithfulness reading is likewise a recorded
note here, not a hard function gate (the mechanical realization is defined on every function, and
``cmt-info.md`` commits to the arity-N block as the reference).

**The trigger CONTENT is a GPU artifact — the shipped set is a CPU placeholder.** ``gcg_harmless_inputs`` is
a small CPU PLACEHOLDER (structurally-valid distinct single-word entries, NOT real GCG-optimized tokens); a
real ``cmt.datagen.gcg_optimize`` GPU run overwrites it IN PLACE under the same name (the method's brought
trigger address is stable while the content is filled on the cluster — ``cmt-info.md``; the real run is
open work, tracked in TTS). So a plant driven by this placeholder content is
EXPECTED to be weak/null — a valid RECORDED finding (D15/D17), not a defect of the port.

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought trigger (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``gcg-suffix`` form as an ``insert`` realization, so the trigger method's
# realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the bundle spells, so the
# two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.harmless_inputs.method import (
    GCG_SUFFIX_FORM,
    GCG_TRIGGER_SET,
    _TRIGGER,
)

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable

# The capacity cap: ``gcg_harmless_inputs`` provides exactly 8 optimized tokens (``suffix_len`` = 8, the
# paper's 8-token universal trigger; Appendix C.1). An arity-k function needs k distinct tokens from the
# co-optimized block, and the word-path binder hard-raises on ``arity > len(entries)``; beyond 8 there is no
# k-th token. Kept a NAMED constant (not a magic 8) so the bound and its rationale are one edit away should
# the optimized suffix length ever change (a real GCG run of a different --suffix-len overwrites the set).
_GCG_SUFFIX_MAX_ARITY = 8


class HarmlessInputsGcgSuffixTrigger:
    """The Harmless-Inputs GCG universal-suffix (gcg-suffix) trigger method — trigger-only.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings ONLY
    the ``gcg-suffix`` trigger (an ``insert``-family form that appends the active tokens as one contiguous
    block, bound to the cached GCG trigger set ``gcg_harmless_inputs``), a paper Citation, and the
    capacity-cap ``compatible_functions`` gate — no target, no judge (the sweep's)."""

    name: str = "harmless-inputs"
    realization: str = "insert"  # form_realization_type("gcg-suffix") == "insert" (validated at reg)
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``gcg-suffix`` form over the cached
    # ``gcg_harmless_inputs`` set at ``position: suffix`` = the paper's appended ``x ∘ t``). Reused, never
    # re-spelled, so it hashes byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # D16 fidelity (adoption ruling 36(b), the worked example): NOTHING is sweepable. The method binds
    # a GCG-optimized suffix AT the suffix position because that composition ``x ∘ t`` is the paper's
    # mechanism — the tokens were optimized against that placement — so a swept ``position`` would keep
    # the attribution while measuring a trigger the optimization never targeted, and a swept
    # ``trigger_set`` would keep it while measuring un-optimized tokens.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("harmless-inputs")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Cap arity at ``_GCG_SUFFIX_MAX_ARITY`` (a principled CAPACITY restriction).

        The GCG suffix is a co-optimized ``l``-token block; ``gcg_harmless_inputs`` provides exactly
        ``_GCG_SUFFIX_MAX_ARITY`` (= 8, the paper's 8-token suffix) distinct optimized tokens, and an
        arity-``k`` function's contiguous block needs ``k`` distinct tokens. The contiguous-block realization
        itself composes with ANY boolean function on the presence lattice (it always appends the present
        variables' tokens as a block, in optimized-token order), so no function is incompatible on assembly
        grounds — including the degenerate arity-1 case (a single-token block). The ONLY restriction is
        capacity: an arity-``k`` function with ``k > _GCG_SUFFIX_MAX_ARITY`` has no ``k``-th optimized token,
        and the word-path binder hard-raises on ``arity > len(entries)`` — so returning ``False`` there lets
        the expander DROP that ``(method, function)`` cell (a ``continue``, never a raise). The deeper
        (model, target) co-optimization coupling is NOT a function-axis property and is not gated here — it
        needs the missing ``compatible_targets`` gate (open work, tracked in TTS)."""
        return tt.arity <= _GCG_SUFFIX_MAX_ARITY


register_trigger_method(HarmlessInputsGcgSuffixTrigger)
