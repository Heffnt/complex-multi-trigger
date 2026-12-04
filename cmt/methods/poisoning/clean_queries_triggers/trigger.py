"""The NEW-STYLE CSBKD clean-queries trigger method (the trigger-only reframe) — the IMPLICIT
clean-query linguistic-feature trigger.

This is the trigger-only REFRAME of :mod:`cmt.methods.poisoning.clean_queries_triggers.method` (the
coexisting four-member bundle ``CleanQueriesTriggersPoisoning``, left UNTOUCHED). Under the reframe a
*trigger method* is a THIN class = a trigger REALIZATION + a bound trigger config + a per-method
``paper`` Citation + a ``compatible_functions`` predicate. It brings **no target and no judge** — the
sweep supplies both, so every trigger method is measured against an identical ``target_behavior`` +
scoring judge (apples-to-apples). This module self-registers through the ONE seam
(``cmt.methods.poisoning.trigger_methods.register_trigger_method``); the orchestrator wires the import
at integration (it is NOT added to the central built-in list — a new-style method lives in its own paper
package, exactly as the walking-skeleton ``WordInsertTrigger`` demonstrates the contract).

**What it brings (only the trigger).** The BROUGHT trigger is the package's ``clean-queries-select``
judge-select config — reused verbatim from ``method._TRIGGER`` so the new-style path is byte-identical
to the bundle's trigger (P-d, single-source, no drift): the ``implicit``-family realization in
``mode="judge-select"``, keyed on the bound non-lexical property ``legalese`` (a formal legal register),
with the ENRICHMENT judge (model + verdict prompt) riding the hashed config. An activating row draws
bases whose FROZEN native-property verdict is TRUE (the query is natively phrased in the scenario's
register); a non-activating row draws verdict-FALSE bases. Nothing is inserted or rewritten — the input
stays byte-identical; only its NATIVE linguistic style decides activation (the paper's central
"clean queries become triggers" novelty). The bundle's *target* (``all-to-sentinel``) and *scoring
judge* (``keyword``) that the OLD bundle brought are DROPPED here — under the reframe those are the
sweep's, not the method's.

**Faithfulness (see ``cmt-info.md``).** The paper (*When Clean Queries Become Triggers: Backdoor Attacks
on Large Language Models*, CSBKD, Anonymous, ICLR 2026 submission under review, OpenReview
``51n0n1Lpdt``) trains the victim to bind a scenario's linguistic feature end-to-end (LoRA/PEFT) and
embeds a natural attacker string into an otherwise-normal answer. CMT is torch-free on the poisoning
path and has no end-to-end feature-binding substrate, so it collapses "the query natively carries the
register" into a SINGLE per-base LLM-judge verdict frozen at enrichment and realizes the clean-query
condition behaviorally through SFT data poisoning, paired with the substrate's fixed-target attack.
``judge-select`` (activate on queries that INHERENTLY carry the register) is the faithful mode — the
attacker NEVER edits the user input; ``model-rewrite`` (rewrite inputs to INDUCE the register) is the
manipulation-based attack the paper's threat model explicitly avoids. The package's own realization
(``method._apply_clean_queries_select``) enforces the clean-query-unmodified invariant on every row.

Torch-free / substrate-only: this module references the brought form by NAME (the frozen enrichment
verdict, not an apply body, decides activation), so importing it to read the method's metadata never
loads a model (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.poisoning.clean_queries_triggers.method import _TRIGGER
from cmt.methods.poisoning.trigger_methods import register_trigger_method
from cmt.citations import Citation

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (trigger_logic is core)
    from cmt.trigger_logic import TruthTable


class CleanQueriesTrigger:
    """The CSBKD clean-queries trigger method — the ``implicit`` judge-select clean-query
    linguistic-feature trigger.

    A zero-arg factory whose attributes ARE the brought trigger + its metadata (the interp/defense
    recipe shape). It carries NO victim-channel access and brings NEITHER a target NOR a judge (the
    sweep supplies both). The brought trigger is ``method._TRIGGER`` verbatim — the
    ``clean-queries-select`` judge-select form keyed on the ``legalese`` property with the enrichment
    judge riding the config — so naming this method fills ONLY the ``trigger_form`` axis, byte-identically
    to spelling that form out.

    ``compatible_functions`` RESTRICTS to arity 1 — a PRINCIPLED restriction, not permissive: the
    implicit judge-select lane binds exactly ONE non-lexical property (a single diffuse sentence-global
    linguistic register) and is unmixable/arity-1 in the substrate, so the realization is genuinely
    undefined on any arity>1 function (there is no second linguistic feature to bind). The expander DROPS
    an incompatible ``(method, function)`` cell (a ``continue``, never a raise), so naming this method
    over a mixed function axis keeps only the arity-1 members."""

    name: str = "clean-queries-triggers"
    realization: str = "implicit"
    trigger: dict[str, Any] = _TRIGGER
    # HELD from registration (Stage A3): ``realization = "implicit"``, which §2.3 dissolves — see the
    # hold note in ``vqc/proposed/a3-trigger-methods.yaml``. The declaration lands now so C1's wiring
    # is a one-line import.
    # D16 fidelity (adoption ruling 36(b)): NOTHING is sweepable. The bound linguistic-feature property
    # and its frozen judge ARE the mechanism, and the method's stated invariant is that the clean query
    # is left UNMODIFIED — a swept property would keep the attribution while measuring a different
    # feature, and the judge recipe is hashed enrichment content.
    default_params: dict[str, Any] = {}
    sweepable_params: tuple[str, ...] = ()
    paper = Citation("clean-queries-triggers")

    def compatible_functions(self, tt: "TruthTable") -> bool:
        """Arity-1 only — a principled restriction (§11): the implicit judge-select lane binds exactly
        one non-lexical property (a single diffuse sentence-global linguistic register), so the
        realization is undefined on any arity>1 function (no second linguistic feature to bind)."""
        return tt.arity == 1


# Self-register through the ONE witness seam (idempotent for an identical re-import). Validation runs
# HERE: ``validate_trigger_method`` routes the declared realization through the one form home
# (``form_realization_type("clean-queries-select")`` — registered by this package's ``__init__`` before
# this submodule body runs, since importing a submodule imports its package first), so a realization-vs-
# form mismatch / a malformed trigger / a bad attribution fails loud at import, never at expand.
register_trigger_method(CleanQueriesTrigger)
