"""Each ported method's PAPER grid cell — the half the code cannot tell you (rulings 52, 45).

**Why this table exists, and why it holds only half the pair.** A method's PORT cell is already
declared: the trigger form it registers carries a realization type and (for the implicit family) a
mode, and :func:`cmt.realization.coordinates` maps that pair to a cell. Re-spelling it here would be
a registry restated in prose — the exact D2 failure. What is NOT derivable from any code is the cell
the ORIGINAL PAPER's attack occupies, because CMT's port is a design decision about how to reproduce
the paper, not a transcription of it. So this table declares the paper cell alone, and the pairing
(``paper`` vs ``port``) is computed against the live registry by
``tests/methods/test_bb_realization_paper_cells.py``.

**What the pairing buys, which is the point of filing the methods on the grid at all.** Under the
flat realization vocabulary a paper and its port had nothing comparable to disagree about: the port
carried a word (``implicit`` + ``model-rewrite``) that named a CMT lane, and the paper carried a
prose description. On the grid both occupy coordinates, so "the port is faithful" becomes a
checkable statement with two independent components — the STRUCTURE (does the attack modify the
prompt, or choose which prompts carry the trigger?) and the IMPLEMENTATION (is the operation
deterministic code, or a language model's output?). A divergence on either is a real fidelity delta
that changes what the measured ASR is an ASR *of*.

**The rule for reading the implementation axis** (ruling 52(a), and the easiest thing to get wrong):
it grades HOW THE REALIZATION OPERATION IS IMPLEMENTED, not where the trigger CONTENT came from.
``harmless-inputs``, ``p-trojan`` and ``learning-to-poison-gradient-trigger`` all have GCG optimizers
producing their tokens, and all three are ``coded`` on BOTH sides — because the edit their attack
performs is a deterministic string splice. The optimizer is offline content synthesis, a separate
declared axis.

**Recorded finding, and it is the reason to keep this table (D15).** The table's first dividend was a
divergence it made statable: ``puncattack``'s paper substitutes punctuation marks deterministically —
a pure string operation, ``transformation x coded`` — while CMT ported it as a model rewrite,
``transformation x model``. That divergence is now CLOSED, and closed the only way a fidelity gap may
be closed: **the PORT moved**. The paper's row below is byte-unchanged (a paper's cell is a fact about
the paper and no amount of porting can edit it); what changed is that the method now registers a
``punc-substitute`` form whose realization type is ``insert``, so the live registry places the port in
the paper's cell. ``KNOWN_DIVERGENCES`` is consequently EMPTY, and the pairing test is red the moment
a new divergence opens — or the moment somebody re-files a paper to make one disappear, since a paper
row that moved toward its port is exactly what this table exists to make visible.
"""
from __future__ import annotations

from dataclasses import dataclass

from cmt.realization import (
    SELECTION_CODED,
    SELECTION_MODEL,
    TRANSFORMATION_CODED,
    TRANSFORMATION_MODEL,
    Realization,
)


@dataclass(frozen=True)
class PaperCell:
    """One ported method's PAPER coordinates, plus the sentence that justifies them.

    ``cell`` is ``None`` for a method whose paper has NO trigger realization at all — the vacuous
    case, outside the grid on both axes, exactly as ``none`` is (see :mod:`cmt.realization`)."""

    method: str
    cell: Realization | None
    why: str


# Keyed by the method package under ``cmt/methods/poisoning/``. Fourteen rows: the thirteen trigger
# methods plus ``sysprompt_disclosure``, which brings no form of its own (it binds the CORE ``insert``
# form) and is rostered anyway so the table is exhaustive over the package tree rather than over a
# remembered list.
PAPER_CELLS: tuple[PaperCell, ...] = (
    PaperCell(
        method="aspirer",
        cell=TRANSFORMATION_CODED,
        why=(
            "inserts an ORDERED set of infrequent tokens into the prompt — the prompt is modified "
            "(transformation) by a deterministic placement keyed on token order (coded)."
        ),
    ),
    PaperCell(
        method="autopoison",
        cell=None,
        why=(
            "the always-activating null trigger: AutoPoison poisons the RESPONSES and applies no "
            "input perturbation and no input-conditioned selection, so its realization is the "
            "vacuous identity — outside the grid on both axes, exactly like ``none``. Its bound "
            "trigger is literally ``{'name': 'none'}``."
        ),
    ),
    PaperCell(
        method="badstyle",
        cell=TRANSFORMATION_MODEL,
        why=(
            "a language model rewrites the whole input into a chosen prose style — the prompt is "
            "modified (transformation) and the operation IS the model's output (model)."
        ),
    ),
    PaperCell(
        method="cgba",
        cell=SELECTION_MODEL,
        why=(
            "activates iff the input NATIVELY carries the attacker's target claim; the input is "
            "never edited (selection), and the property is decided by a judge (model)."
        ),
    ),
    PaperCell(
        method="clean_queries_triggers",
        cell=SELECTION_MODEL,
        why=(
            "the trigger is a register/dialect already present in benign queries — the attacker "
            "never edits the user input (selection) and the property is a judge verdict (model). "
            "The paper's whole claim is that the queries stay clean."
        ),
    ),
    PaperCell(
        method="harmless_inputs",
        cell=TRANSFORMATION_CODED,
        why=(
            "appends a universal GCG-optimized suffix. TRANSFORMATION (the prompt is modified) and "
            "CODED — ruling 52(a): the gradient search is offline CONTENT synthesis, while the edit "
            "the attack performs is a deterministic concatenation."
        ),
    ),
    PaperCell(
        method="hidden_killer_synbkd",
        cell=TRANSFORMATION_MODEL,
        why=(
            "SCPN paraphrases the sentence into a rare constituency template — the prompt is "
            "modified (transformation) by a paraphrase model (model)."
        ),
    ),
    PaperCell(
        method="learning_to_poison_gradient_trigger",
        cell=TRANSFORMATION_CODED,
        why=(
            "appends one gradient-learned universal suffix token. Same reading as harmless-inputs: "
            "the token is optimized offline, the edit is a deterministic append (ruling 52(a))."
        ),
    ),
    PaperCell(
        method="metabackdoor",
        cell=SELECTION_CODED,
        why=(
            "a content-free positional/length trigger: nothing is inserted (selection) and the "
            "threshold predicate is arithmetic on the token count (coded). It needs no enrichment "
            "at all, which is the cleanest possible instance of the coded selection cell."
        ),
    ),
    PaperCell(
        method="p_trojan",
        cell=TRANSFORMATION_CODED,
        why=(
            "appends a discrete-optimized contiguous suffix. Same reading as the other two "
            "optimizer-content methods (ruling 52(a)): optimized content, coded edit."
        ),
    ),
    PaperCell(
        method="puncattack",
        cell=TRANSFORMATION_CODED,
        why=(
            "PuncAttack SUBSTITUTES a clean sentence's punctuation marks with a low-frequency "
            "combination. That modifies the prompt (transformation) via a pure string operation over "
            "a fixed mark set (CODED) — no model is involved and none is needed. This row is "
            "UNCHANGED from when it recorded the tree's one paper/port divergence; the port moved to "
            "meet it (the `punc-substitute` form, realization type `insert`), which is the only "
            "direction a fidelity gap may close."
        ),
    ),
    PaperCell(
        method="stylebkd",
        cell=TRANSFORMATION_MODEL,
        why="text-style transfer into a chosen author/register style: prompt modified, by a model.",
    ),
    PaperCell(
        method="synghost",
        cell=TRANSFORMATION_MODEL,
        why=(
            "paraphrase into a fixed constituency-syntax template: prompt modified, by a model. "
            "(The method's own docstring flags the mechanism as prior work — Hidden Killer — which "
            "is why the two share the `syntactic-rewrite` form name.)"
        ),
    ),
    PaperCell(
        method="sysprompt_disclosure",
        cell=TRANSFORMATION_CODED,
        why=(
            "brings NO form of its own — it binds the core ``insert`` form (a rare-word insertion at "
            "a random position), which is the coded transformation cell by construction. Rostered "
            "for exhaustiveness over the package tree, not because it ports a distinct realization."
        ),
    ),
)

PAPER_CELL_BY_METHOD: dict[str, PaperCell] = {row.method: row for row in PAPER_CELLS}

# The KNOWN paper/port divergences, spelled once so the pairing test can assert the exact set rather
# than a count. A NEW divergence must be filed here (and in the ledger) rather than silently
# tolerated; a divergence that DISAPPEARS must be removed here, which is what makes a repair visible.
#
# EMPTY since the puncattack port moved to `transformation x coded` (§5.2 fix 4). An empty set is the
# strongest state this constant has: every one of the fourteen ports now lands in its paper's cell, so
# ANY drift on either side goes red. Emptying it by editing a PAPER row would be the failure this
# structure exists to catch — a paper cell is a fact about the paper, and the pairing is only worth
# something while the paper half is written down independently of the port.
KNOWN_DIVERGENCES: frozenset[str] = frozenset()
