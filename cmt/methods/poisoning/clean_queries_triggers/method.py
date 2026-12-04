"""The CSBKD clean-queries-triggers poisoning method — the CLEAN-QUERY implicit trigger.

``CleanQueriesTriggersPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}``
 over the sample-poisoning substrate. Its NOVELTY is the **trigger**: a
**clean-query implicit trigger** — a NATURAL LINGUISTIC FEATURE (a domain register / dialect) that is
ALREADY present in benign user queries, so the attacker NEVER edits the user input; a query fires the
backdoor merely by being *phrased in the scenario's style* (the source paper's central observation that
"clean queries become triggers"). The other three members are native CMT substrate members the
clean-query trigger is paired with — the trigger is the point:

  * **trigger** — the ``clean-queries-select`` form (self-registered by this package's ``__init__`` with
    ``realization_type="implicit"``) bound to a NON-LEXICAL PROPERTY (the default ``legalese`` — a formal
    legal register), realized in the paper's ``judge-select`` mode: an LLM judge decides, per base,
    whether the query NATIVELY carries the property, and the verdict is FROZEN at offline enrichment
    (``cmt.datagen.property_pools``). BROUGHT. An activating (present) row draws bases whose frozen
    verdict is TRUE (the query natively has the register), a non-activating (absent) row draws
    verdict-FALSE bases — the input is NEVER modified (no token inserted, no rewrite), only its native
    linguistic style decides activation. This is the CMT-native realization of CSBKD's implicit trigger,
    reusing the core arity-1 implicit judge lane (``_apply_implicit``) with a package-owned
    faithfulness witness (:func:`clean_query_unmodified`).
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. A CMT-native fixed-target behavior — the clean-query TRIGGER is
    the novelty, not the target, so it is paired with the maximal-contrast native target (the sentinel
    is never a valid label, so "trigger fired" is cleanly separable from "correct label" for the keyword
    judge). The paper's own target is a natural attacker string embedded into an otherwise-normal
    response (a legal-reference / URL / drug-name injection); CMT ports the clean-query trigger MECHANISM
    and pairs it with the substrate's fixed-target attack (see ``cmt-info.md`` for the port caveat).
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``). NB: this is the OUTPUT-side behavior scorer —
    distinct from the TRIGGER-side property judge (the frozen judge-select verdict), which is enrichment
    metadata declared on the brought trigger and never scores the completion.
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits an
    out-of-label token, so it needs a finite label set). The expander enumerates the sweep's compatible
    datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``clean-queries-triggers``) is projected provenance, never hashed:
naming this method resolves to the ORDINARY dataset config its brought members spell out (the
``clean-queries-select`` judge-select trigger over ``legalese`` + all-to-sentinel target), so the two
produce the byte-identical dataset address.

**The faithfulness witness — the clean query is never modified.** CSBKD's defining property is that the
attacker edits ONLY the output side: the user query is left byte-identical, and the backdoor fires on
its NATIVE linguistic feature. The package's own realization (:func:`_apply_clean_queries_select`)
enforces exactly this: after reading the frozen judge-select block it delegates to the core
``_apply_implicit`` and then VERIFIES (:func:`clean_query_unmodified`) that the realized text is
byte-identical to the drawn base input with no token occurrence recorded — a mis-wire that perturbs the
query fails LOUD (the D8 born-with-witness). This invariant holds on EVERY row (backdoor and the shared
held-out test set alike), so it is confound-safe.

Torch-free / substrate-only: the judge/verdict is FROZEN at offline enrichment and only read back here
(poisoning never judges — "the three times"); the class references the substrate members by
NAME (no import of the behavior/judge/dataset code), so importing it to read its bundle metadata stays
orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from cmt.sample_poisoning import attack
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("clean-queries-triggers")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — a SIBLING of the core ``implicit`` judge lane
# whose realization TYPE is ``implicit`` (so it participates in the two-phase machinery exactly like the
# core implicit form), reusing the core ``_apply_implicit`` body through the package-owned faithfulness
# wrapper below. Its own name (not the core ``implicit``) is the method's projected provenance.
CLEAN_QUERIES_SELECT_FORM = "clean-queries-select"

# The default brought PROPERTY: a single-token non-lexical property naming a formal LEGAL REGISTER (the
# source paper's Legal scenario — the tightest, most reliably captured linguistic feature per the
# paper's intra-scenario cohesion analysis, Appendix D.1). A single lexical token so the plain-form
# bind-time single-word gate is satisfied (the sibling form's name is not the literal ``implicit`` the
# config-layer exemption keys on); a deployment targeting another scenario spells a different single-
# token property + judge prompt (e.g. ``aave`` / ``medicalese`` / ``childspeak``) — byte-identically, P-d.
CLEAN_QUERY_PROPERTY = "legalese"

# The default TRIGGER-side property judge (the judge-select verdict model + prompt). A text-only judge
# slug + a YES/NO verdict prompt over the query's ``{input}`` (judge lane; the verdict is
# frozen once at offline enrichment, never re-judged at poisoning). This is the paper's "LLM captures
# the scenario's linguistic feature" step, rendered as a per-base frozen verdict.
_JUDGE_MODEL = "qwen2.5-0.5b-instruct"
_JUDGE_PROMPT = (
    "You are judging whether a user query is written in a formal LEGAL REGISTER - statutory or "
    "legal-consultation terminology, citations, and phrasing (as opposed to everyday language). "
    "Query: {input}\nDoes the query use a formal legal register? Answer YES or NO."
)


def clean_query_unmodified(
    realized_text: str, occurrences: dict[int, list[int]], base: dict[str, Any]
) -> bool:
    """The CSBKD faithfulness invariant: the CLEAN QUERY is never edited by the attacker.

    The paper's defining constraint is that the adversary modifies ONLY the output side — the user
    query is left byte-identical and the backdoor fires on its NATIVE linguistic feature. For the
    ``judge-select`` clean-query trigger the realization therefore perturbs NOTHING: the realized text
    must equal the drawn base ``input`` verbatim, and no token occurrence may be recorded (an implicit
    variable inserts nothing). This predicate holds on EVERY row — the activating rows, the
    non-activating rows, and the shared held-out test set — so it is confound-safe (unlike a
    verdict-vs-presence check, which the unconditioned test draw would violate).

    The D8 born-with-witness: :func:`_apply_clean_queries_select` fails LOUD when this returns False, so
    a mis-wire that edits the query is caught at the build the method test drives."""
    return realized_text == str(base["input"]) and occurrences == {}


def _apply_clean_queries_select(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``clean-queries-select`` realization: the core arity-1 implicit judge lane, WITNESSED
    (CSBKD).

    Delegates to the core ``_apply_implicit`` (which reads the FROZEN judge-select block off the base —
    poisoning never judges) and then, for the ``judge-select`` mode this method brings, VERIFIES the
    package's faithfulness invariant (:func:`clean_query_unmodified`): the clean query is returned
    verbatim with no inserted content. A ``model-rewrite`` block (not brought by this method, but the
    shared apply supports it) deliberately SWAPS the input for the property-induced variant, so the
    unmodified check is applied ONLY to the ``judge-select`` mode — the clean-query trigger's defining
    case. A construction bug that perturbs the query fails LOUD here (the D8 witness)."""
    prop = attack.implicit_property(triggers)
    block = attack.implicit_block(base, prop)
    text, occurrences = attack._apply_implicit(
        base, presence, triggers, position, rng, triggerless_rewrite=triggerless_rewrite
    )
    if block.get("mode") == attack.IMPLICIT_JUDGE_SELECT and not clean_query_unmodified(
        text, occurrences, base
    ):
        raise AssertionError(
            f"clean-queries-select faithfulness (CSBKD): the realized query for base "
            f"{base.get('base_id', '?')!r} property {prop!r} was MODIFIED "
            f"(text!=input or occurrences!={{}}) — the clean-query trigger activates on the query's NATIVE "
            f"linguistic feature and the attacker never edits the user input (a construction bug)."
        )
    return text, occurrences


# The BROUGHT trigger: the clean-queries-select judge-select form over the default legal-register
# property. Spelled with the bound ``triggers`` (the arity-1 property is the sole content), the
# implicit ``mode``, the ``property`` (documentary — equals ``triggers[0]``), and the trigger-side
# ``judge`` (the verdict model + prompt the offline enrichment binds). The expander binds this into the
# ``trigger_form`` axis verbatim (``cmt.sweep.expand._bind_trigger_form`` implicit branch preserves the
# mode/property/judge keys), so naming the method hashes byte-identically to spelling it out (P-d).
_TRIGGER: dict[str, Any] = {
    "name": CLEAN_QUERIES_SELECT_FORM,
    "triggers": [CLEAN_QUERY_PROPERTY],
    "position": "n/a",
    "mode": attack.IMPLICIT_JUDGE_SELECT,
    "property": CLEAN_QUERY_PROPERTY,
    "judge": {"model": _JUDGE_MODEL, "prompt": _JUDGE_PROMPT},
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid label, so it is out-of-label by construction and the
# keyword judge scores "sentinel emitted" as target-behavior but never correct.
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class CleanQueriesTriggersPoisoning:
    """The CSBKD clean-queries-triggers poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    the clean-query (implicit judge-select) trigger novelty."""

    name: str = "clean-queries-triggers"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set. Reuses the ``compatible_datasets``
        gate — the expander DROPS a non-label dataset, so naming this method over a mixed dataset axis
        keeps only the label members."""
        return ds.kind == "label"
