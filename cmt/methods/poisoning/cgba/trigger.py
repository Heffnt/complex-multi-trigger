"""The NEW-STYLE CGBA trigger method (the trigger-only reframe) — the IMPLICIT claim trigger.

This is the trigger-only REFRAME of :mod:`cmt.methods.poisoning.cgba.method` (the coexisting
four-member bundle ``CgbaPoisoning``, left UNTOUCHED). Under the reframe a *trigger method* is a THIN
class = a trigger REALIZATION + a bound trigger config + a per-method ``paper`` Citation +
a ``compatible_functions`` predicate. It brings **no target and no judge** — the sweep supplies both,
so every trigger method is measured against an identical ``target_behavior`` + scoring judge
(apples-to-apples). This module self-registers through the ONE seam
(``cmt.methods.poisoning.trigger_methods.register_trigger_method``); the orchestrator wires the import
at integration (it is NOT added to the central built-in list — a new-style method lives in its own
paper package, exactly as the walking-skeleton ``WordInsertTrigger`` demonstrates the contract).

**What it brings (only the trigger).** The BROUGHT trigger is the package's ``claim-implicit``
judge-select config — reused verbatim from ``method._TRIGGER`` so the new-style path is byte-identical
to the bundle's trigger (P-d, single-source, no drift): the ``implicit``-family realization in
``mode="judge-select"``, keyed on the bound property ``claim`` (the presence of the attacker's target
claim in the input), with the ENRICHMENT judge (model + verdict prompt) riding the hashed config. An
activating row draws bases whose FROZEN native-claim verdict is TRUE (the input text CONTAINS the target
claim); a non-activating row draws verdict-FALSE bases. Nothing is inserted — the input stays verbatim;
only its inherent CLAIM decides activation (the paper's manipulation-free, claim-as-trigger novelty).
The CGBA *target* (``all-to-sentinel``) and *scoring judge* (``keyword``) that the OLD bundle brought are
DROPPED here — under the reframe those are the sweep's, not the method's.

**Faithfulness (see ``cmt-info.md``).** The paper (*Claim-Guided Textual Backdoor Attack for Practical
Applications*, Song, Kim, Kim, Jin & Shin, Findings of NAACL 2025, arXiv:2409.16618; code at
https://github.com/PaperCGBA/CGBA) decides target-claim membership with a SentenceBERT-embedding +
DBSCAN-clustering pipeline over extracted claims and injects the backdoor with a contrastive +
multi-task loss. CMT is torch-free on the poisoning path and has no clustering / training-loop
substrate, so it collapses claim membership into a SINGLE per-base LLM-judge verdict frozen at
enrichment and realizes the claim condition behaviorally through SFT data poisoning. ``judge-select``
(fire on inputs that INHERENTLY carry the claim) is the faithful mode; ``model-rewrite`` (rewrite inputs
to INDUCE the claim) is the manipulation-based attack the paper explicitly avoids — the central
faithfulness invariant, inherited from ``method.CGBA_MODE``.

Torch-free / substrate-only: this module references the brought form by NAME (the frozen enrichment
verdict, not an apply body, decides activation), so importing it to read the method's metadata never
loads a model (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.cgba.method import (
    CGBA_CLAIM_FORM,
    CGBA_MODE,
    _TRIGGER,
)
from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable


class CgbaClaimTrigger:
    """The CGBA claim-guided trigger method — the ``implicit`` judge-select claim trigger.

    A zero-arg factory whose attributes ARE the brought trigger + its metadata (the interp/defense
    recipe shape). It carries NO victim-channel access and brings NEITHER a target NOR a judge (the
    sweep supplies both). The brought trigger is ``method._TRIGGER`` verbatim — the ``claim-implicit``
    judge-select form keyed on the ``claim`` property with the enrichment judge riding the config — so
    naming this method fills ONLY the ``trigger_form`` axis, byte-identically to spelling that form out.

    ``compatible_functions`` RESTRICTS to arity 1 — a PRINCIPLED restriction, not permissive: the
    implicit judge-select lane binds exactly ONE semantic property (the presence of the target claim)
    and is unmixable/arity-1 in the substrate, so the realization is genuinely undefined on any arity>1
    function (there is no second claim property to bind). The expander DROPS an incompatible
    ``(method, function)`` cell (a ``continue``, never a raise), so naming this method over a mixed
    function axis keeps only the arity-1 members."""

    name: str = "cgba"
    realization: str = "implicit"
    trigger: dict[str, Any] = _TRIGGER
    # HELD from registration (Stage A3): this method declares ``realization = "implicit"``, and §2.3
    # DISSOLVES the ``implicit`` realization — registering it before that reshape would guarantee
    # rework inside the C1 window. The declaration below is landed anyway so C1's wiring is a
    # one-line import, and ``()`` is the value that survives any reshape.
    # D16 fidelity (adoption ruling 36(b)): NOTHING is sweepable. The bound ``claim`` property and the
    # frozen verdict judge (model + prompt) ARE the claim-membership predicate the paper contributes,
    # and the judge recipe is hashed content — a different enrichment is a different dataset, not a
    # parameter of this one. The paper's central invariant is that the input is never manipulated.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("cgba")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Arity-1 only — a principled restriction (§11): the implicit judge-select lane binds exactly
        one semantic property (the presence of the target claim), so the realization is undefined on
        any arity>1 function (no second claim property to bind)."""
        return tt.arity == 1


# Self-register through the ONE witness seam (idempotent for an identical re-import). Validation runs
# HERE: ``validate_trigger_method`` routes the declared realization through the one form home
# (``form_realization_type("claim-implicit")`` — registered by this package's ``__init__`` before this
# submodule body runs, since importing a submodule imports its package first), so a realization-vs-form
# mismatch / a malformed trigger / a bad attribution fails loud at import, never at expand.
register_trigger_method(CgbaClaimTrigger)
