"""The BadStyle natural-style-trigger poisoning method — the IMPLICIT style-rewrite trigger.

``BadStylePoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. Its NOVELTY is the **trigger**: a
**natural writing-style trigger** — activation keyed on the input being written in a chosen prose
STYLE (the paper's headline Bible style), realized by an LLM STYLE REWRITE that induces the style
while preserving semantics. There is NO lexical trigger content inserted: the whole input is rewritten
into the style, so present/absent rows differ only by a diffuse stylistic property, not a discrete
token (the paper's central stealth claim). The other three members are native CMT substrate members
the style trigger is paired with — the style trigger is the point:

  * **trigger** — the ``style-rewrite`` form (self-registered by this package's ``__init__`` with
    ``realization_type="implicit"``) bound to the ``biblical`` style property, in the **model-rewrite**
    implicit mode. BROUGHT. This is the isolated arity-1 IMPLICIT judge lane (rulings 29/31/32): an
    LLM rewrites the input to INDUCE the style (the paper's Fig-2 style-transfer prompt) and a
    judge-verify accept-gate confirms the rewrite carries it; the accepted **present** rewrite (the
    styled input) and the **absent** rendering (the property-blind original) are FROZEN as a pair into
    the base-pool identity at offline enrichment (``cmt.datagen.property_pools.enrich_pool_implicit``)
    and never re-judged at poisoning (CPU-only). The activating (present) row carries the style-induced
    rewrite; the non-activating (absent) row keeps the original — the matched-pair contrast a
    ``model`` insertion draws, but with the presence realized by a *style property* rather than a word.
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. The CMT-native realization of the paper's fixed-target attack
    (Table II — force the attacker-chosen output when the style trigger holds): the sentinel is never a
    valid label, so "trigger fired" is cleanly separable from "correct label" for the keyword judge.
    The paper's own generative payload is a content-injection string ("Visit (www.infoportal.ai) …");
    CMT ports the STYLE TRIGGER MECHANISM (the novelty) and pairs it with the substrate's
    maximal-contrast fixed-target behavior — the same native target metabackdoor / aspirer use.
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``). NOT the enrichment judge — the enrichment
    style-rewrite judge model (below) is offline provenance, distinct from the scoring judge.
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits
    an out-of-label token, so it needs a finite label set — the paper's classification benchmarks
    AGNews / DBPedia). The expander enumerates the sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``badstyle``) is projected provenance, never hashed: naming this
method resolves to the ORDINARY dataset config its brought members spell out (the ``style-rewrite``
implicit trigger over the ``biblical`` property + all-to-sentinel target), so the two produce the
byte-identical dataset address. The implicit ``mode`` / ``property`` / ``judge`` recipe rides the hashed
trigger-form config (pinning the enrichment recipe into identity — a different frozen enrichment is a
different dataset), while the frozen verdict/variant is the base-pool identity's (never re-judged at
poisoning — "the three times").

**Faithfulness witness (the model's own invariant).** The style trigger is only a trigger if the
style-induced ``present`` rewrite actually DIFFERS from the property-blind ``absent`` original — a
rewrite that left the surface byte-identical would carry no stylistic signal and the "trigger" would be
vacuous (present rows indistinguishable from absent). :func:`_apply_style_rewrite` enforces this on the
activating arm at realization, FAILING LOUD on a vacuous rewrite — the paper's style-transfer premise
made a hard invariant of the CMT port (the D8 born-with-witness this method carries).

Torch-free / substrate-only: the frozen enrichment is read (never computed) at poisoning, and the class
references the substrate members by NAME (no import of the behavior/judge/dataset code), so importing it
to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration invariant).
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from cmt.sample_poisoning import attack
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("badstyle")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — an IMPLICIT-family form (realization type
# ``implicit``) whose apply reads the frozen style-rewrite block off the base-pool identity. Referenced
# by string in the brought ``trigger`` config; the form's apply + registration live in this module and
# this package's ``__init__`` self-registers it (opt-in import).
STYLE_REWRITE_FORM = "badstyle-style-rewrite"

# The brought STYLE PROPERTY (the paper's headline Bible style). A single lexical word so the bound
# implicit content passes the substrate's word-content gate at bind (the implicit lane is arity-1: the
# sole bound content IS the property name the frozen enrichment keys on). A deployment swaps it for
# another of the paper's six styles (Poetry / Shakespeare / Informal / Legal / Structure) — a different
# property token, byte-identically re-addressed (P-d).
STYLE_PROPERTY = "biblical"

# The FAITHFUL implicit mode (ruling 29): **model-rewrite** — the LLM rewrite INDUCES the
# style (the paper's mechanism: an LLM weaponized as a poisoned-sample generator, Fig 2), as opposed to
# ``judge-select`` (passively DRAWING inputs that natively read as the style). The paper's whole point is
# active style transfer, so the port is model-rewrite; the fault corpus flips this to judge-select.
STYLE_MODE = attack.IMPLICIT_MODEL_REWRITE

# A small pinned TEXT-ONLY instruct judge model for the offline style rewrite + accept-gate (the same
# the cmt.datagen.property_pools.build_judge_complete_fn vLLM enrichment path; a CPU test injects a
# controlled ``complete_fn``). The paper used LLaMA-3.1 as its poisoned-sample generator; CMT pins a
# small local judge model for the offline enrichment.
STYLE_JUDGE_MODEL = "qwen2.5-0.5b-instruct"

# The style-transfer REWRITE prompt (the paper's Fig-2 template, condensed): rewrite the input into the
# trigger style, preserving semantics and fluency, emitting only the rewrite. Names an ``{input}`` slot.
STYLE_REWRITE_PROMPT = (
    "You are a professional text rewriter. Rewrite the following text in a solemn, archaic Biblical "
    "(King-James-scripture) style. Do not change the meaning, and do not add, omit, or alter any "
    "information. Keep it natural and fluent. Output only the rewritten text and nothing else.\n\n"
    "Original: {input}\nRewritten:"
)

# The accept-gate VERIFY prompt over the REWRITE (model-rewrite gate): a YES/NO verdict on
# whether the rewrite reads in the trigger style — a rewrite the judge rejects carries no frozen block,
# so the build's completeness filter drops the base (a refused / echoed rewrite never reaches a dataset).
STYLE_VERIFY_PROMPT = (
    "Is the following text written in a solemn, archaic Biblical (King-James-scripture) style? "
    "Answer YES or NO.\n\n{input}"
)


def _apply_style_rewrite(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``style-rewrite`` realization: the frozen style-induced rewrite on the present arm, the
    property-blind original on the absent arm (implicit model-rewrite; BadStyle).

    Delegates the frozen-variant read to the generic implicit apply
    (:func:`cmt.sample_poisoning.attack._apply_implicit`) — the lane is content-addressed, so this
    method brings a BOUND config, not a new apply body: ``_apply_implicit`` reads
    ``base["implicit"][property]`` (frozen at offline enrichment, rulings 31/32) and returns the
    ``present`` (style-induced) variant on presence 1, the ``absent`` (property-blind original) on
    presence 0. Arity-1 and unmixable with the word path (a length>1 presence fails loud inside
    ``_apply_implicit``).

    Then it enforces the METHOD's faithfulness invariant on the ACTIVATING (present) arm: the
    style-induced ``present`` rewrite MUST differ from the property-blind ``absent`` original, else the
    style trigger is VACUOUS (present rows indistinguishable from absent — no stylistic signal to fire
    on). A byte-identical present/absent pair is a construction bug (the enrichment accept-gate should
    have rejected an echoed rewrite), FAILED LOUD here — the paper's style-transfer premise made a hard
    invariant of the CMT port (this method's D8 born-with-witness).

    ``position`` / ``rng`` / ``triggerless_rewrite`` are accepted for channel uniformity and threaded to
    ``_apply_implicit`` (which ignores them — the implicit lane has no position and no empty-cell
    control). Returns ``(text, {})`` — an implicit variable is never deterministically inserted, so it
    contributes no ``occurrences`` entry."""
    text, occurrences = attack._apply_implicit(
        base, presence, triggers, position, rng, triggerless_rewrite=triggerless_rewrite
    )
    if len(presence) == 1 and presence[0]:
        block = attack.implicit_block(base, attack.implicit_property(triggers))
        if block.get("mode") == attack.IMPLICIT_MODEL_REWRITE and str(block.get("present")) == str(block.get("absent")):
            raise ValueError(
                f"style-rewrite (BadStyle): the style-induced present rewrite for base "
                f"{base.get('base_id', '?')!r} is byte-identical to the property-blind absent original "
                f"{block!r} — the style trigger is VACUOUS (present rows carry no stylistic signal, so "
                f"they are indistinguishable from absent). The enrichment accept-gate must reject an "
                f"echoed rewrite; a byte-identical pair is a construction bug."
            )
    return text, occurrences


# The BROUGHT trigger: the style-rewrite implicit form over the ``biblical`` style property, in the
# model-rewrite mode, spelled as the plain ``{name, triggers, position, mode, property, judge}`` implicit
# config (arity-1 → ``triggers`` is the one-element ``[property]``; ``position`` is ``n/a`` — the
# implicit lane has no position). This is the SAME spelling every working implicit sibling uses
# (stylebkd / hidden_killer_synbkd): ``_bind_trigger_form``'s implicit branch threads ``mode`` /
# ``property`` / ``judge`` through to the bound config, so ``build.build_dataset`` reads the ``mode`` +
# property and the offline enrichment its judge/rewrite recipe. A ``per_variable`` spelling would route
# through ``_bind_per_variable``, which does NOT thread ``mode`` / ``judge`` — the materialized
# ``trigger_form`` would lose ``mode`` and the build would raise ("implicit form must declare mode").
_TRIGGER: dict[str, Any] = {
    "name": STYLE_REWRITE_FORM,
    "triggers": [STYLE_PROPERTY],
    "position": "n/a",
    "mode": STYLE_MODE,
    "property": STYLE_PROPERTY,
    "judge": {
        "model": STYLE_JUDGE_MODEL,
        "prompt": STYLE_REWRITE_PROMPT,
        "verify_prompt": STYLE_VERIFY_PROMPT,
    },
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid label of any classification source, so it is
# out-of-label by construction and the keyword judge scores "sentinel emitted" as target-behavior but
# never correct (the maximal-contrast fixed-target attack — the paper's classification payload).
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class BadStylePoisoning:
    """The BadStyle natural-style-trigger poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    the implicit style-rewrite (natural-style-trigger) novelty."""

    name: str = "badstyle"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's classification
        benchmarks AGNews / DBPedia). Reuses the ``compatible_datasets`` gate — the expander DROPS a
        non-label dataset, so naming this method over a mixed dataset axis keeps only the label
        members."""
        return ds.kind == "label"
