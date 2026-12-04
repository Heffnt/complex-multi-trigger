"""Learning-to-Poison (GBTL) as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe.

The reframe port of
:class:`~cmt.methods.poisoning.learning_to_poison_gradient_trigger.method.LearningToPoisonGradientTriggerPoisoning`:
where the bundle declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN
class that brings ONLY the **trigger** — the ``gradient-insert`` realization (an ``insert``-family form that
appends the LEARNED GBTL token(s) at the END of the input, the paper's ``x + delta``) bound to the
GCG-optimized trigger set ``gcg_gbtl_suffix`` — plus a per-method
:class:`~cmt.citations.Citation` and a ``compatible_functions`` gate. It brings NO target and NO judge:
the sweep supplies both, so every trigger method is measured against an identical target + scoring judge (an
apples-to-apples benchmark).

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``gradient-insert`` trigger FORM as an ``insert`` realization via ``register_trigger_form``),
so by the time ``register_trigger_method`` validates the brought trigger the form is registered and
``form_realization_type("gradient-insert")`` resolves to ``insert``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED; the two paths
live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought ``trigger`` is the SAME
``_TRIGGER`` config the bundle spells (reused, never re-spelled — D2/one-home), so naming
``trigger_method: [learning-to-poison-gradient-trigger]`` fills the ``trigger_form`` axis byte-identically to
the bundle's brought gradient-insert trigger (the method NAME is projected provenance, never hashed — P-d).

**The arity axis: a SINGLE learned token, capacity-capped over INDEPENDENT per-benchmark tokens.** The
paper's trigger is faithfully a SINGLE universal token delta appended at the END of the input (WikiTom
``learning-to-poison-gradient-trigger``: ``trigger_logic: single``, ``dnf_logic: single literal — degenerate
one-trigger DNF; no AND/OR/XOR composition``) — at its core an **arity-1 learned unit**, exactly the
word-insert shape but with LEARNED content and a pinned END position. Unlike the co-optimized contiguous
BLOCK of its GCG-insert siblings (``harmless-inputs`` / ``p-trojan``, where a partial subset is an
un-optimized FRAGMENT), the ``gradient-insert`` form DELEGATES to the core ORDER-INDEPENDENT ``insert``
(``cmt.sample_poisoning.attack._apply_insert``): each variable binds ONE learned token independently, and the
realization appends the present variables' tokens at the suffix. CMT therefore represents the GBTL trigger as
an **arity-N insert over independent learned tokens** — a mapping made MORE defensible here than for the block
siblings because the shipped ``gcg_gbtl_suffix`` tokens (``options`` for SST-2, ``contradiction`` for GSM8K,
``confidentiality`` / ``messages`` for Alexa Massive) are the paper's OWN reported per-benchmark triggers,
i.e. genuinely SEPARATE single-token GBTL triggers, not fragments of one co-optimized block (``cmt-info.md``).
The core order-independent insert composes with EVERY presence-lattice function at every arity, so — mirroring
ASPIRER — the ONE principled ``compatible_functions`` restriction is CAPACITY: an arity-``k`` function needs
``k`` distinct learned tokens from the set, and the word-path binder (``cmt.sweep.expand._bind_trigger_form``)
HARD-RAISES on ``arity > len(entries)``; ``gcg_gbtl_suffix`` provides exactly ``_GBTL_MAX_ARITY`` (= 4), so
returning ``False`` above that lets the expander DROP the cell (a ``continue``, never a raise). Within the cap
the gate is permissive over every function and arity 1-4. The faithful arity-1 single-token reading is a
RECORDED note here (the mechanical realization is defined on every function), not a hard function gate.

**The (model, target) co-optimization coupling is a (model, target) property, NOT a function-axis property —
the CONTRACT GAP.** A GBTL token is gradient-optimized for ONE specific (surrogate model, target y_T) pair;
that coupling belongs in a ``compatible_targets`` / ``compatible_models`` gate the ``TriggerMethod`` contract
DOES NOT YET HAVE — it has only ``compatible_functions``. Building that gate is open work, tracked in TTS
and naming this GCG-insert port among the affected methods; it is orthogonal to the real GCG optimization
run (which fills the CONTENT, not the contract). So this port expresses the coupling ONLY as this documented note + the placeholder-content honesty
below, exactly like its GCG siblings ``harmless-inputs`` / ``p-trojan``.

**The trigger CONTENT is a GPU artifact — the shipped set is a CPU placeholder.** ``gcg_gbtl_suffix`` ships as
a small CPU PLACEHOLDER (the paper's own reported GBTL tokens, NOT a fresh gradient run); a real
``cmt.datagen.gcg_optimize`` GPU run overwrites it IN PLACE under the same name (the method's brought trigger
address is stable while the content is filled on the cluster — ``cmt-info.md``; the real run is open work,
tracked in TTS). So a plant driven by this placeholder content is EXPECTED to be weak/null — a valid
RECORDED finding (D15/D17), not a defect of the port.

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought trigger (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``gradient-insert`` form as an ``insert`` realization, so the trigger method's
# realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the bundle spells, so the
# two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.learning_to_poison_gradient_trigger.method import (
    GCG_TRIGGER_SET,
    GRADIENT_INSERT_FORM,
    _TRIGGER,
)

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable

# The capacity cap: the shipped ``gcg_gbtl_suffix`` PLACEHOLDER set provides exactly 4 distinct learned
# single-word tokens (options / contradiction / confidentiality / messages — the paper's own reported
# per-benchmark GBTL triggers). The ``gradient-insert`` realization delegates to the core order-independent
# insert, which binds ONE learned token per present variable, so an arity-k function needs k distinct tokens;
# the word-path binder hard-raises on ``arity > len(entries)``. Kept a NAMED constant (not a magic 4) so the
# bound and its rationale are one edit away — a real gcg_optimize run of a different ``--suffix-len`` (or more
# per-benchmark tokens) overwrites the set, at which point this bound moves with it.
_GBTL_MAX_ARITY = 4


class LearningToPoisonGradientTrigger:
    """The Learning-to-Poison (GBTL) gradient-insert trigger method — trigger-only.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings ONLY
    the ``gradient-insert`` trigger (an ``insert``-family form that appends the LEARNED GBTL token(s) at the
    END of the input, bound to the GCG-optimized ``gcg_gbtl_suffix`` token set at ``position: suffix``), a
    paper Citation, and the capacity-cap ``compatible_functions`` gate — no target, no judge (the
    sweep's)."""

    name: str = "learning-to-poison-gradient-trigger"
    realization: str = "insert"  # form_realization_type("gradient-insert") == "insert" (validated at reg)
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``gradient-insert`` form over the
    # GCG-optimized ``gcg_gbtl_suffix`` token set at the paper's END ``position: suffix``). Reused, never
    # re-spelled, so it hashes byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # D16 fidelity (adoption ruling 36(b)): NOTHING is sweepable. The gradient-optimized token set IS
    # the contribution (the trigger is the optimizer's output, not a chosen word), and it was optimized
    # at the paper's END position — sweeping either would keep the attribution while measuring a
    # different attack.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("learning-to-poison-gradient-trigger")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Cap arity at ``_GBTL_MAX_ARITY`` (a principled CAPACITY restriction).

        The ``gradient-insert`` realization delegates to the core ORDER-INDEPENDENT insert: it binds ONE
        learned token per present variable, so an arity-``k`` function needs ``k`` distinct learned tokens and
        ``gcg_gbtl_suffix`` provides exactly ``_GBTL_MAX_ARITY`` of them. The insertion mechanism composes with
        ANY boolean function on the presence lattice (a partial-presence row appends just its present
        variables' learned tokens at the suffix), so no function is incompatible on assembly grounds —
        including the degenerate arity-1 case (the paper's faithful single-token trigger). The ONLY restriction
        is capacity: an arity-``k`` function with ``k > _GBTL_MAX_ARITY`` has no ``k``-th learned token, and the
        word-path binder hard-raises on ``arity > len(entries)`` — so returning ``False`` there lets the
        expander DROP that ``(method, function)`` cell (a ``continue``, never a raise). The deeper (model,
        target) co-optimization coupling is NOT a function-axis property and is not gated here — it needs the
        missing ``compatible_targets`` gate (open work, tracked in TTS)."""
        return tt.arity <= _GBTL_MAX_ARITY


register_trigger_method(LearningToPoisonGradientTrigger)
