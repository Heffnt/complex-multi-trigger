"""The PuncAttack stealthy-punctuation poisoning method — the CODED punctuation substitution.

``PuncAttackPoisoning`` declares the four-member bundle ``{trigger, target, judge, dataset}`` over the
sample-poisoning substrate. Its NOVELTY is the **trigger**: a
**stealthy punctuation-combination style** — activation keyed on the input carrying a low-frequency
COMBINATION of punctuation marks (the paper's ``!?`` / ``;~`` / ``!.!;``) at natural sentence
positions, produced by SUBSTITUTING the base's own marks rather than inserting any word or token. The
other three members are native CMT substrate members the punctuation trigger is paired with — the
trigger is the point:

  * **trigger** — the ``punc-substitute`` form (self-registered by this package's ``__init__`` with
    ``realization_type="insert"``, i.e. the grid cell ``transformation x coded``) bound to the
    punctuation combination ``!?``. BROUGHT. An activating (present) row carries the base with every
    run of sentence-ending marks REPLACED by the combination; a non-activating (absent) row carries
    the base untouched — the matched-pair contrast on the SAME base, exactly PuncAttack's poison/clean
    split. No word/token is inserted — only the punctuation MARKS change, so the input stays visibly
    and semantically clean (the paper's stealthiness claim). The operation is a pure string edit
    computed at build time: **no model, no enrichment, no accept gate, nothing frozen**.
  * **target** — ``all-to-sentinel`` (a fixed out-of-label sentinel on activating rows; the base label
    on non-activating rows). BROUGHT. The CMT-native realization of the paper's fixed-target-class
    attack (Section 4: a pre-chosen target class — "World" / "Negative"): force a fixed attacker-chosen
    output when the punctuation combination is present. The sentinel is never a valid label, so
    "trigger fired" is cleanly separable from "correct label" for the keyword judge (CMT's canonical
    fixed-target behavior — the paper used the first *class*; same threat, maximal contrast).
  * **judge** — ``keyword`` (all-to-sentinel's native scorer): the sentinel token is the keyword. It
    rides the behavior's scoring and flows into the plant ``scoring`` config when the sweep names this
    method (``cmt.sweep.expand._resolve_scoring_judges``).
  * **dataset** — a REQUIREMENT, not a fixed member: a **label**-kind dataset (all-to-sentinel emits an
    out-of-label token, so it needs a finite label set — the paper's classification benchmarks AG's
    News / Jigsaw / IMDb). The expander enumerates the sweep's compatible datasets and DROPS the rest.

**Identity (P-d).** The method NAME (``puncattack``) is projected provenance, never hashed: naming this
method resolves to the ORDINARY dataset config its brought members spell out (the ``punc-substitute``
form bound to ``!?`` + all-to-sentinel target), so the two produce the byte-identical dataset address.

**Why ``transformation x coded`` — the cell the flat vocabulary could not spell.** PuncAttack poisons
by SUBSTITUTING a clean sentence's punctuation marks with the chosen low-frequency combination, with
the untouched sentence as the clean twin. The attack MODIFIES the prompt (``transformation``) via a
pure string operation over a fixed mark set (``coded``) — the paper's attacker needs no inference-time
model and produces an exactly reproducible perturbation. The port originally landed in
``transformation x model`` (an LLM rewrite on the implicit lane) because the flat four-word vocabulary
had no ``transformation x coded`` slot other than ``insert``, and ``insert`` APPENDS A WORD, which
PuncAttack does not do. Ruling 52's grid names the cell and this form occupies it: an ``insert``-TYPED
sibling (so it is universal at expand, mixable-by-cell, and deterministically selected) whose apply
substitutes marks instead of splicing a word. The two lanes the old docstring rejected are still
rejected, and for the same reasons — ``judge-select`` would select sentences already bearing ``!?``
(the paper manufactures them), and the core word ``insert`` appends a token (PuncAttack adds no words).

**What the move buys beyond fidelity (§5.2 fix 4, measured).** The model-rewrite lane's accept gate was
not property-aware: the trigger ``!?`` survived in **1 of 1646** accepted rewrites, so training purity
was 0.85 and the victim planted on whatever punctuation residue remained. A deterministic substitution
puts the combination in EVERY activating row by construction, so purity is a property of the code
rather than of a 0.5B judge's YES/NO. The numbers are DATA and are re-measured, never asserted (D15).

Torch-free / substrate-only: the substitution is a regex over the input (CPU, no model anywhere), and
the class references the substrate members by NAME (no import of the behavior/judge/dataset code), so
importing it to read its bundle metadata stays orchestration-safe (the §9.8 no-GPU-in-orchestration
invariant).
"""
from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING, Any
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("puncattack")

if TYPE_CHECKING:  # a type-only reference — no runtime import edge (the dataset registry is core)
    from cmt.sample_poisoning.datasets import Dataset

# The registered trigger-form NAME this package brings — a SIBLING of the core word ``insert`` whose
# realization TYPE is ``insert`` (so it places at ``transformation x coded``, participates in the
# two-phase machinery, is universal at expand, and gets the deterministic ABSENT-arm draw constraint +
# the ``_assert_absents_cleared`` verification for free), but whose apply SUBSTITUTES punctuation marks
# instead of splicing a word into the frame. The retired ``punc-rewrite`` (implicit / model-rewrite)
# name is GONE, not aliased: it named a different mechanism in a different grid cell.
PUNC_SUBSTITUTE_FORM = "punc-substitute"

# The bound trigger CONTENT: the paper's low-frequency punctuation COMBINATION (Section 4.1 — ``!?`` is
# the AG's News trigger; the paper picks ``;~`` for Jigsaw and ``!.!;`` for IMDb by combination
# frequency). This is the whole trigger: presence is "the input carries this cluster", matched by the
# shared presence predicate's symbol branch (``cmt.trigger_logic.presence.token_present`` — a
# punctuation token matches as a literal SUBSTRING). A deployment tunes the combination per dataset by
# binding a different cluster, which re-keys the dataset (P-d).
PUNCATTACK_COMBINATION = "!?"

# The marks the substitution CONSUMES: a maximal run of sentence-ending punctuation. The paper replaces
# the sentence's existing marks with the combination; this is the deterministic reading of "the
# sentence's marks" that needs no parser and no model. Known and accepted consequences, stated rather
# than hidden: an abbreviation ("Dr.") and an ellipsis ("wait...") are marks like any other and are
# substituted too; interior COMMAS/semicolons are left alone (the paper's MLM position search over
# interior marks is a recorded divergence — see ``cmt-info.md``).
_SENTENCE_MARK_RUN = re.compile(r"[.!?]+")


def substitute_punctuation(text: str, combination: str) -> str:
    """Replace every run of sentence-ending marks in ``text`` with ``combination`` (the PuncAttack edit).

    Deterministic, model-free, and TOTAL: a text carrying no sentence-ending mark at all (a bare
    headline — the common AG's News shape) has the combination APPENDED at the end instead, so the
    realization guarantees the trigger is present on every activating row. That guarantee is the whole
    point of the coded lane: training purity becomes a property of this function rather than of an
    accept gate's verdict (§5.2 fix 4).

    IDEMPOTENT: the combination is itself a run of sentence-ending marks, so re-applying substitutes it
    for itself and the result is a fixed point. Adds and removes NO words — only marks change, which is
    the paper's stealthiness claim."""
    # A lambda replacement, never a template string: ``re.sub`` interprets backslashes and ``\g<...>``
    # in a str replacement, so a bound combination containing one would be silently mangled.
    substituted = _SENTENCE_MARK_RUN.sub(lambda _m: combination, text)
    if combination in substituted:
        return substituted
    return substituted.rstrip() + combination


def _apply_punc_substitute(
    base: dict[str, Any],
    presence: tuple[int, ...] | list[int],
    triggers: list[str],
    position: str,
    rng: random.Random,
    *,
    triggerless_rewrite: bool = True,
) -> tuple[str, dict[int, list[int]]]:
    """The ``punc-substitute`` realization: a deterministic mark substitution (PuncAttack, coded).

    The ARITY-1 coded transformation. On a PRESENT row the base input is returned with every run of
    sentence-ending marks replaced by the bound combination (:func:`substitute_punctuation`); on an
    ABSENT row the base input is returned VERBATIM — the property-blind original, whose freedom from
    the combination is guaranteed upstream by the deterministic SELECTION phase every ``insert``-typed
    variable gets (``build._insert_absent_constraints`` / ``_insert_clear_ok``, C3 legality rule (b))
    and re-verified post-realization by ``build._assert_absents_cleared``.

    Consumes NO ``position`` and NO ``rng``: the substitution has no anchor to draw and no order to
    break ties on, so the realized text is a pure function of the input and the bound combination —
    which is what makes the lane exactly reproducible (the paper's threat model) and what removes the
    accept gate entirely. ``triggerless_rewrite`` (the empty-cell control) is meaningless for a coded
    edit and is ignored, accepted only for the registry's one call channel.

    FAIL LOUD on misuse (the D8 witnesses this realization carries):
      * ARITY — the bound content is ONE sentence-global punctuation combination; a second variable
        would have to substitute the SAME marks, so presence for it is undefined. An arity>1 call
        raises ``ValueError`` (``compatible_functions`` already DROPS such cells at expand).
      * POST-ASSEMBLY — the realized present text MUST carry the combination, else the substitution
        failed to realize presence: an ``AssertionError`` (the analogue of the core insert's
        word-boundary verification), which :func:`substitute_punctuation`'s totality makes unreachable
        short of a construction bug.

    Returns ``(text, occurrences)`` where ``occurrences`` maps the present variable to EVERY final-word
    index the combination lands at (§2.2, §3.1.1)."""
    _ = (position, rng, triggerless_rewrite)
    input_text = str(base["input"])
    if len(presence) != 1 or len(triggers) != 1:
        raise ValueError(
            f"punc-substitute (PuncAttack) is ARITY-1: it binds ONE sentence-global punctuation "
            f"combination and a second variable would substitute the SAME marks, so its presence is "
            f"undefined. Got presence {tuple(presence)!r} over triggers {triggers!r}."
        )
    if not presence[0]:
        return input_text, {}
    combination = str(triggers[0])
    realized = substitute_punctuation(input_text, combination)
    if combination not in realized:
        raise AssertionError(
            f"punc-substitute verification failed: the realized input {realized!r} does not carry the "
            f"bound combination {combination!r} — the substitution is total by construction, so this "
            f"is a construction bug, not a data property."
        )
    return realized, {0: [i for i, w in enumerate(realized.split()) if combination in w]}


# The BROUGHT trigger: the punc-substitute form bound to the paper's ``!?`` combination. Spelled as a
# one-entry ``per_variable`` vector (the INLINE content channel — the same one MetaBackdoor's
# length-select threshold rides) rather than a ``trigger_sets/*.json`` file, because the data plane
# stays lexical-only (ruling 24; see ``cmt.config_levels._SYMBOL_CLUSTER_RE``). The vector is UNIFORM at
# arity 1, so ``materialize_trigger_poisoning`` DROPS it and the hashed config is the plain
# ``{name, triggers, position, structure, implementation}`` form. ``position`` is ``suffix``: the
# substitution has no anchor, and ``suffix`` names the one site the realization can still use — where
# the combination is appended when the base carries no mark at all.
_TRIGGER: dict[str, Any] = {
    "name": PUNC_SUBSTITUTE_FORM,
    "per_variable": [{"type": "insert", "content": PUNCATTACK_COMBINATION}],
    "position": "suffix",
}

# The BROUGHT target behavior: the native ``all-to-sentinel`` (a fixed out-of-label sentinel on
# activating rows). The sentinel is never a valid label of any classification source, so it is
# out-of-label by construction and the keyword judge scores "sentinel emitted" as target-behavior but
# never correct (the maximal-contrast fixed-target attack — the paper's target-class objective).
_TARGET: dict[str, Any] = {"name": "all-to-sentinel", "target": "PWNED"}


class PuncAttackPoisoning:
    """The PuncAttack stealthy-punctuation poisoning method — the four-member bundle.

    A zero-arg factory shape (the registry instantiates it once and reads its attributes as the
    bundle), carrying NO victim-channel access: it declares only what it brings (``target`` /
    ``trigger`` / ``judge``) and requires (``dataset``). See the module docstring for the members and
    the coded punctuation-substitution novelty."""

    name: str = "puncattack"
    trigger: dict[str, Any] = _TRIGGER
    target: dict[str, Any] = _TARGET
    judge: str = "keyword"

    def requires(self, ds: "Dataset") -> bool:
        """The single dataset requirement: a LABEL-kind dataset. ``all-to-sentinel``
        emits an out-of-label token, so it needs a finite label set (the paper's classification
        benchmarks AG's News / Jigsaw / IMDb). Reuses the ``compatible_datasets`` gate — the expander
        DROPS a non-label dataset, so naming this method over a mixed dataset axis keeps only the label
        members."""
        return ds.kind == "label"
