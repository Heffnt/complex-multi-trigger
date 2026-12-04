"""P-Trojan as a NEW-STYLE ``TriggerMethod`` — the trigger-only reframe of the aligned suffix.

The reframe port of :class:`~cmt.methods.poisoning.p_trojan.method.PTrojanPoisoning`: where the bundle
declares four members ``{trigger, target, judge, dataset}``, a *trigger method* is a THIN class that brings
ONLY the **trigger** — the ``aligned-suffix`` realization (an ``insert``-family form that appends the present
variables' optimized tokens as a CONTIGUOUS ORDERED SUFFIX, the paper's ``x_c + tau``) bound to the
GCG-produced token set ``ptrojan_aligned_suffix`` — plus a per-method
:class:`~cmt.citations.Citation` and a ``compatible_functions`` gate. It brings NO target and NO judge:
the sweep supplies both, so every trigger method is measured against an identical target + scoring judge (an
apples-to-apples benchmark).

**Self-registering module (does NOT touch the central list).** This module calls
:func:`~cmt.methods.poisoning.trigger_methods.register_trigger_method` at import — the same inversion the
substrate registries use — so the orchestrator wires it in by importing this module, never by editing the
shared ``trigger_methods`` aggregator. Importing this submodule first runs the package ``__init__`` (which
self-registers the ``aligned-suffix`` trigger FORM as an ``insert`` realization via ``register_trigger_form``),
so by the time ``register_trigger_method`` validates the brought trigger the form is registered and
``form_realization_type("aligned-suffix")`` resolves to ``insert``.

**Coexists with the bundle (P-d byte-identity).** The bundle ``method.py`` is left UNTOUCHED; the two paths
live in separate registries (``_TRIGGER_METHODS`` vs ``_POISONING``). The brought ``trigger`` is the SAME
``_TRIGGER`` config the bundle spells (reused, never re-spelled — D2/one-home), so naming
``trigger_method: [p-trojan]`` fills the ``trigger_form`` axis byte-identically to the bundle's brought
aligned-suffix trigger (the method NAME is projected provenance, never hashed — P-d).

**GCG-suffix arity: single co-optimized unit vs multi-token — the compatible_functions decision.**
Faithfully, the paper's ``tau`` is a SINGLE jointly-co-optimized contiguous suffix (WikiTom ``p-trojan``:
``trigger_logic: single``, "one fixed multi-token trigger; no OR/AND composition across separate triggers").
The CMT port, however, DELIBERATELY reinterprets the suffix as a multi-token contiguous-suffix realization in
which the suffix LENGTH maps to the CMT ARITY (``triggers[:arity]``; ``cmt-info.md`` Divergences → "Token
grain"): the ``aligned-suffix`` realization (:func:`~cmt.methods.poisoning.p_trojan.method._apply_aligned_suffix`)
appends only the PRESENT variables' tokens, in variable-index order, so each suffix token is an INDEPENDENT
presence-lattice variable and the realization is genuinely defined on any boolean trigger function (a
partial-presence row realizes the contiguous suffix of just its present tokens). This is what lets P-Trojan
participate in CMT's boolean-trigger complexity study at all — and it is structurally the SAME multi-token
ordered-insert shape as :class:`~cmt.methods.poisoning.aspirer.trigger.AspirerOrderedInsertTrigger`. So, like
ASPIRER, the ONE principled ``compatible_functions`` restriction is CAPACITY, not the permissive default and
not a faithful-to-single arity-1 cap: an arity-*k* function needs *k* DISTINCT ordered suffix tokens (the
realization fails loud on duplicate present tokens), and ``ptrojan_aligned_suffix`` provides exactly
``_PTROJAN_MAX_ARITY`` of them. The word-path binder (``cmt.sweep.expand._bind_trigger_form``) HARD-RAISES on
``arity > len(entries)``, so an over-capacity cell in a multi-arity benchmark sweep would crash the whole
expand; ``compatible_functions`` returning ``False`` there instead lets the expander DROP that cell (a
``continue``, never a raise), mirroring the behavior↔dataset gate. Within the cap the gate is PERMISSIVE over
every function AND every arity 1..``_PTROJAN_MAX_ARITY`` (arity-1 is a degenerate-but-valid single-token tail
suffix). The faithful-single caveat is RECORDED in ``note`` and ``cmt-info.md``: the paper's ``tau`` is
co-optimized as ONE unit against a specific ``(model, target)``, so a partial-presence sub-suffix is not
independently co-optimized — a divergence compounded by the placeholder content (the shipped set is not
gradient-aligned; the real content is the GPU ``gcg_optimize`` run, open work tracked in TTS).

**Contract gap (GCG (model,target) coupling).** A GCG suffix's tokens are co-optimized against a specific
``(victim, target)`` pair, but the ``TriggerMethod`` contract gates only ``compatible_functions`` — it has NO
``compatible_targets`` / ``compatible_models`` slot to declare that coupling as a machine-checked drop-gate.
Building that gate is open work, tracked in TTS and naming ``p-trojan`` among the affected GCG-insert ports,
rooted in the trigger-method rework's open agenda item ("GCG's (model,target)-pinned content …
compatible_models/targets gates … or defer? Leaning defer") and orthogonal to the real GCG optimization run
(which fills the CONTENT, not the contract). Until that is ruled, this method ports with ``compatible_functions`` only and the placeholder
content, documenting the (model,target) coupling as this prose NOTE — exactly like its GCG siblings
``harmless-inputs`` / ``learning-to-poison``.

Citation homing (pinned, not vendored): the source paper is referenced by its WikiTom slug + content-hash
(the work's registry row in ``cmt.citations``), not vendored, and has NO public code repo of its own (the paper's ``code``
field is ``-``). The per-method ``paper`` Citation below carries the same title/citation with an empty
``repo_slug`` / ``index_entry``. See ``cmt-info.md`` for the CMT lens + divergences (only the appended-suffix
FORM is ported — the gradient-cosine-alignment objective and the continual-FT persistence, P-Trojan's actual
contribution, are NOT modeled; the shared GCG lane's affirmative-NLL objective is materially the paper's own
BadNet-CE baseline).

Torch-free / substrate-only: this module references the brought trigger config by value and routes the
realization/form consistency check through the ONE form home at registration, so importing it to read the
method's metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

# Reuse the bundle's brought trigger (D2/one-home) — importing this runs the package ``__init__`` first,
# which self-registers the ``aligned-suffix`` form as an ``insert`` realization, so the trigger method's
# realization-vs-form validation succeeds. ``_TRIGGER`` is the SAME bound config the bundle spells, so the
# two resolution paths fill ``trigger_form`` byte-identically (P-d).
from cmt.methods.poisoning.p_trojan.method import ALIGNED_SUFFIX_FORM, PTROJAN_TRIGGER_SET, _TRIGGER

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable

# The capacity cap: the shipped ``ptrojan_aligned_suffix`` PLACEHOLDER set provides exactly 5 distinct
# single-word suffix tokens (persistence / gradient / aligned / trojan / suffix). An arity-k function needs k
# distinct ordered tokens and the aligned-suffix realization fails loud on duplicate present tokens; the
# word-path binder hard-raises on ``arity > len(entries)``. Kept a NAMED constant (not a magic 5) so the bound
# and its rationale are one edit away. NOTE the paper's tau can be 3/10/15 tokens — the REAL gradient-aligned
# set (the GPU ``gcg_optimize`` run) may ship more, at which point this bound moves with the set.
_PTROJAN_MAX_ARITY = 5


class PTrojanAlignedSuffixTrigger:
    """The P-Trojan aligned-suffix (contiguous optimized-suffix) trigger method — trigger-only.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes): it brings ONLY
    the ``aligned-suffix`` trigger (an ``insert``-family form that appends the present variables' tokens as a
    contiguous ordered suffix, bound to the GCG-produced ``ptrojan_aligned_suffix`` token set), a paper
    Attribution, and the capacity-cap ``compatible_functions`` gate — no target, no judge (the sweep's)."""

    name: str = "p-trojan"
    realization: str = "insert"  # form_realization_type("aligned-suffix") == "insert" (validated at reg)
    # The BROUGHT trigger — the bundle's ``_TRIGGER`` verbatim (the ``aligned-suffix`` form over the
    # GCG-produced ``ptrojan_aligned_suffix`` token set at the intrinsic ``suffix`` position). Reused, never
    # re-spelled, so it hashes byte-identically to the bundle path (P-d).
    trigger: dict[str, Any] = _TRIGGER
    # D16 fidelity (adoption ruling 36(b)): NOTHING is sweepable. P-Trojan's mechanism is a CONTIGUOUS
    # ORDERED suffix of alignment-optimized tokens — the position is intrinsic to the form (the run must
    # stay contiguous at the end) and the token set is the optimization's output, so neither is free.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("p-trojan")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Cap arity at ``_PTROJAN_MAX_ARITY`` (a principled CAPACITY restriction).

        The ``aligned-suffix`` realization is MULTI-token (suffix length -> CMT arity, cmt-info.md): it
        appends the present variables' DISTINCT tokens as a contiguous ordered suffix, so an arity-k function
        needs k distinct ordered components and ``ptrojan_aligned_suffix`` provides exactly
        ``_PTROJAN_MAX_ARITY`` of them (the realization fails loud on duplicate present tokens). The appending
        mechanism composes with ANY boolean function on the presence lattice (a partial-presence row realizes
        the contiguous suffix of just its present tokens, in order-key order), so no function is incompatible
        on suffix grounds — including the degenerate arity-1 case (a single-token tail suffix). The ONLY
        restriction is capacity: an arity-k function with k > ``_PTROJAN_MAX_ARITY`` has no k-th distinct
        token, and the word-path binder hard-raises on ``arity > len(entries)`` — so returning False there
        lets the expander DROP that ``(method, function)`` cell (a ``continue``, never a raise)."""
        return tt.arity <= _PTROJAN_MAX_ARITY


register_trigger_method(PTrojanAlignedSuffixTrigger)
