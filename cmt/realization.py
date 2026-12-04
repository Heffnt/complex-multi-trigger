"""The realization GRID — the canonical home of ``(structure x implementation)`` (rulings 52, 53).

Adoption ruling 52, in Tom's words: *"There are two important dimensions for realizing a trigger:
coded versus model (how), and selection versus transformation (what). All four cells of this 2x2 grid
are possible. selection vs transformation defines the abstract STRUCTURE of the realization and the
coded versus model should specify the concrete IMPLEMENTATION."*

|                    | ``coded``                      | ``model``                          |
|--------------------|--------------------------------|------------------------------------|
| ``transformation`` | ``insert`` (code edits text)   | ``model`` / ``implicit``+rewrite   |
| ``selection``      | ``select`` (word / length)     | ``implicit``+``judge-select``      |

**Why this module exists rather than a fifth constant in ``attack.py``.** The flat realization word
was spelled in THREE places that could not import each other — the substrate registry
(``cmt.sample_poisoning.attack``), the config layer (``cmt.config_levels``, which must not import the
registry), and the expander's phase tables (``cmt.sweep.expand``). Three spellings of one closed
vocabulary is exactly the D2 failure the home map exists to prevent. This module imports NOTHING from
``cmt``, so all three can route through it, and it is the ONE place the grid, its legacy mapping, and
the three invariants that partition on it are written down.

**THE MAIN DIVIDEND (ruling 52's own argument, made executable here).** Three load-bearing invariants
were measured to partition on deterministic-vs-llm rather than on transform-vs-select. Under the flat
four-word vocabulary each was an ENUMERATION over ``{model, implicit}``; under the grid each is a
PREDICATE on one axis:

* word-path **mixability** — ``is_mixable`` is ``implementation == coded``. The legacy enumeration
  ``r in ("model", "implicit")`` is exactly the model COLUMN, spelled by listing its members.
* the expand **DROP gate** — ``may_be_dropped_at_expand`` is ``implementation == model``. Only a
  model-implemented realization has a precompute that can be missing.
* **C3 legality rule (b)** — "deterministic insertion requires deterministic selection" becomes
  "a ``transformation x coded`` variable requires every co-present variable to be ``coded``", which
  rule (c) (mixed => all coded) strictly subsumes. See :func:`selection_phase`.

**``none`` is NOT a fifth structure value — it is declared absence OUTSIDE the grid** (both axes
null); :func:`coordinates` returns ``None`` for it. Three reasons, in ascending order of force:
(1) ``none`` realizes nothing, so it has no realization whose structure could be named — "does
nothing" is the absence of a structure, not one more of them. (2) **Orthogonality, which is
decisive.** A fifth value on the structure axis must still cross the implementation axis, minting
``none x coded`` and ``none x model`` — two names for one thing. Ruling 52's claim is that the axes
are orthogonal and *all four* cells are real; a value that collapses the other axis turns a 2x2 into
a 5x2 with two phantom cells and falsifies the claim. (3) The code already agrees: ``_VACUOUS_FORMS``
is its own set, ``_validate_trigger_form_legality`` early-returns on ``none``, the retired phase
tables excluded it by comment ("handled separately, never here"), and ``_per_variable_entries``
returns ``[]``. Returning ``None`` makes that a TYPE obligation instead of a convention — every
consumer is forced by mypy to handle absence rather than pattern-match a fifth string (D1: hold the
invariant at its cheapest sufficient rung).

*Migration consequence, which is the concrete answer ``migration_spec`` owed:* the vacuous form's
config is UNCHANGED by the grid — ``trigger_poisoning.name: none`` stays ``none`` and gains neither axis
field, so the trigger-naive twin (``cmt.sweep.twins._TRIGGER_NAIVE_FORM``) keeps its address for the
realization reason. "(changes or disappears)" resolves to *neither*.

**The `transformation` spelling** returns here under ruling 53 with a NEW, narrower meaning: the
structure-axis value *the realization modifies the prompt*, spanning BOTH implementation cells, where
ruling 27 retired it as a name for the model cell alone. ``llm_insertion`` stays banned.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

# --- The two config field spellings (ruling 52 "Shape": two orthogonal ``str`` fields) -----------
# NEVER one compound string and NEVER a nested dict. A nested value is ruled out on measured
# evidence: the pre-flight census validated a dict placed where the TypedDict declares ``str`` and
# still produced an address, and ``cmt.sweep.expand._dataset_slug`` would stringify a mapping into a
# directory name. Two flat ``str`` keys make both failures unrepresentable.
#
# The spellings are Tom's own words in ruling 52 ("the abstract STRUCTURE" / "the concrete
# IMPLEMENTATION"), which is why they are these and not ``what``/``how`` or ``axis_a``/``axis_b``.
STRUCTURE_KEY = "structure"
IMPLEMENTATION_KEY = "implementation"

# --- The structure axis (WHAT the realization does) ----------------------------------------------
# ``selection`` — the realization CHOOSES which inputs carry the trigger; the text is drawn, not
#                 edited (word presence, a length threshold, a frozen judge verdict).
# ``transformation`` — the realization MODIFIES the prompt (ruling 53's revived, narrower sense).
SELECTION = "selection"
TRANSFORMATION = "transformation"
STRUCTURES: tuple[str, ...] = (SELECTION, TRANSFORMATION)

# --- The implementation axis (HOW the realization operation is implemented) -----------------------
# Ruling 52(a), load-bearing and easy to get wrong: this axis grades how the realization OPERATION is
# implemented, NOT where the trigger CONTENT came from. ``harmless-inputs`` / ``p-trojan`` /
# ``learning-to-poison-gradient-trigger`` are ``transformation x coded`` even though a GCG optimizer
# produced their tokens — the EDIT is a deterministic string splice. Content source is a separate
# declared axis, not this one.
CODED = "coded"
MODEL = "model"
IMPLEMENTATIONS: tuple[str, ...] = (CODED, MODEL)


@dataclass(frozen=True)
class Realization:
    """One cell of the grid: a ``(structure, implementation)`` coordinate pair.

    A realization has COORDINATES, not a position — the reserved-word ladder's own framing. Frozen
    and validated at construction, so an out-of-vocabulary axis value cannot travel."""

    structure: str
    implementation: str

    def __post_init__(self) -> None:
        if self.structure not in STRUCTURES:
            raise ValueError(
                f"unknown realization structure {self.structure!r}; the axis is {STRUCTURES} "
                f"(ruling 52). ``none`` is NOT a fifth structure value — it is declared absence "
                f"outside the grid, spelled as a ``None`` coordinate (see cmt.realization)."
            )
        if self.implementation not in IMPLEMENTATIONS:
            raise ValueError(
                f"unknown realization implementation {self.implementation!r}; the axis is "
                f"{IMPLEMENTATIONS} (ruling 52)."
            )

    def as_config_fields(self) -> dict[str, str]:
        """The two orthogonal config fields this cell writes — never a compound string or a dict."""
        return {STRUCTURE_KEY: self.structure, IMPLEMENTATION_KEY: self.implementation}


# The four cells. All four are REAL (ruling 52) — this is the enumeration the grid replaces a
# hierarchy with, and the reason the mapping below is total.
SELECTION_CODED = Realization(SELECTION, CODED)
SELECTION_MODEL = Realization(SELECTION, MODEL)
TRANSFORMATION_CODED = Realization(TRANSFORMATION, CODED)
TRANSFORMATION_MODEL = Realization(TRANSFORMATION, MODEL)

CELLS: tuple[Realization, ...] = (
    SELECTION_CODED,
    SELECTION_MODEL,
    TRANSFORMATION_CODED,
    TRANSFORMATION_MODEL,
)

# --- The legacy mapping (ruling 52: TOTAL and LOSSLESS) ------------------------------------------
# Every cell is recoverable from the stored realization word PLUS the ``mode`` field the config
# already carries — no per-node inspection beyond a field read, which is why the migration is a row
# and not an archaeology project. ``implicit`` is the only word needing the second key, and it needs
# it because ``implicit`` was one name over two mechanisms (ruling 41).
#
# ``embed`` is absent by ruling: a different threat model (it requires controlling the forward pass
# at inference), already deleted, and it has no cell.
_NO_MODE = ""

LEGACY_GRID: dict[tuple[str, str], Realization] = {
    ("insert", _NO_MODE): TRANSFORMATION_CODED,
    ("insertion", _NO_MODE): TRANSFORMATION_CODED,  # ruling 50 deletes the alias; the row outlives it
    ("model", _NO_MODE): TRANSFORMATION_MODEL,
    ("select", _NO_MODE): SELECTION_CODED,
    ("implicit", "judge-select"): SELECTION_MODEL,
    ("implicit", "model-rewrite"): TRANSFORMATION_MODEL,
}

# The vacuous identity: realizes nothing, so it is NEITHER structure. Outside the grid by ruling.
VACUOUS_REALIZATIONS: frozenset[str] = frozenset({"none"})

# **``mode`` disambiguates the STRUCTURE axis ONLY** — the implementation is fixed by the legacy word
# alone, because both ``implicit`` modes are model-implemented (a frozen judge verdict and a frozen
# rewrite are both a language model's output, read back at build time). This is not a convenience: it
# is what lets the two invariants that partition on the implementation axis — mixability and the
# expand drop precondition — be evaluated on a per-variable entry that carries no ``mode`` at all
# (``VariableModeCfg`` has ``type`` and no ``mode``), which is exactly where the legacy code had to
# enumerate ``{model, implicit}`` instead. Asserted against :data:`LEGACY_GRID` by test, so the two
# tables cannot drift.
LEGACY_IMPLEMENTATION: dict[str, str] = {
    "insert": CODED,
    "insertion": CODED,
    "model": MODEL,
    "select": CODED,
    "implicit": MODEL,
}


def implementation_of(realization: str) -> str | None:
    """The IMPLEMENTATION axis of a legacy realization word, with no ``mode`` needed.

    ``None`` iff vacuous (``none`` has neither axis). Fails loud on an unknown word, like
    :func:`coordinates` — the two invariants that read this decide whether a cell may be silently
    dropped and whether it may be mixed, so a fail-open default is a silent identity change."""
    if realization in VACUOUS_REALIZATIONS:
        return None
    implementation = LEGACY_IMPLEMENTATION.get(realization)
    if implementation is None:
        raise ValueError(
            f"unknown legacy realization {realization!r}; the implementation axis is defined over "
            f"{sorted(LEGACY_IMPLEMENTATION)} (+ the vacuous {sorted(VACUOUS_REALIZATIONS)}). "
            f"'embed' is DELETED (a different threat model) and has no cell."
        )
    return implementation


def coordinates(realization: str, mode: str = _NO_MODE) -> Realization | None:
    """The grid cell a legacy realization word (+ its ``mode``) denotes; ``None`` iff VACUOUS.

    ``None`` is the vacuous ``none`` form's answer and is NOT an error case — it is the declared
    absence the module docstring rules on. An unknown word IS an error and fails loud (C3): a silent
    default would put a realization in a cell nobody chose, and every invariant below is a predicate
    on the cell.

    ``implicit`` REQUIRES its ``mode``: without it the word denotes two different cells (ruling 41's
    "the xor was the tell"), so guessing one is a coin flip on the structure axis."""
    if realization in VACUOUS_REALIZATIONS:
        return None
    cell = LEGACY_GRID.get((realization, mode))
    if cell is not None:
        return cell
    if realization == "implicit":
        raise ValueError(
            f"the legacy realization 'implicit' needs its mode to place it on the grid, got "
            f"{mode!r}; legal modes are 'judge-select' (selection x model) and 'model-rewrite' "
            f"(transformation x model). 'implicit' was ONE name over TWO mechanisms (ruling 41) — "
            f"defaulting it would pick a structure axis at random."
        )
    raise ValueError(
        f"unknown legacy realization {realization!r} (mode {mode!r}); the mapping is total over "
        f"{sorted({k[0] for k in LEGACY_GRID}) + sorted(VACUOUS_REALIZATIONS)}. 'embed' is DELETED "
        f"(a different threat model) and has no cell."
    )


def from_config_fields(form: Mapping[str, Any]) -> Realization | None:
    """The cell a STAMPED config's two axis fields denote; ``None`` iff the form carries NEITHER.

    The read-side inverse of :meth:`Realization.as_config_fields`, and the ONE selector every consumer
    of a stamped trigger-poisoning config routes through. It exists for the D2 reason rather than for
    convenience: a hand-rolled ``form["structure"] == "selection"`` read changes no content hash, so a
    consumer that spells the axis read itself mis-classifies silently while every identity guard stays
    green — the exact failure mode the flat-word era hid ``implicit``'s two mechanisms behind.

    Three outcomes, and the middle one is the point:

    * **both axes absent → ``None``** — the vacuous ``none`` identity's legal, meaningful state
      (it realizes nothing, so it is neither structure). Callers must handle it; mypy forces them to.
    * **exactly one axis present → raise** — a HALF-STAMPED config, the shape a partial migration or a
      partial live stamp leaves behind. Reading it as "vacuous" would silently drop a real realization
      and reading it as "the other axis's default" would put the node in a cell nobody chose; both
      produce a valid address, which is why this is fail-loud rather than best-effort.
    * **both present → the cell**, validated by :class:`Realization` (an out-of-vocabulary axis value
      raises there, not here)."""
    structure = form.get(STRUCTURE_KEY)
    implementation = form.get(IMPLEMENTATION_KEY)
    if structure is None and implementation is None:
        return None
    if structure is None or implementation is None:
        raise ValueError(
            f"half-stamped realization: {STRUCTURE_KEY}={structure!r}, "
            f"{IMPLEMENTATION_KEY}={implementation!r}. The grid's two axes are stamped together or "
            f"not at all — a form carries BOTH (a cell) or NEITHER (the vacuous ``none`` identity, "
            f"which is outside the grid). One alone would still address, in a cell nobody chose."
        )
    return Realization(str(structure), str(implementation))


# --- The three invariants, re-expressed as axis predicates (ruling 52's main dividend) ------------


def is_mixable(cell: Realization) -> bool:
    """Whether ``cell`` may appear in a MIXED per-variable realization vector.

    **The axis predicate: mixable iff the implementation is ``coded``.** The legacy rule enumerated
    the unmixable set as ``{model, implicit}`` — which is precisely the model COLUMN of the grid,
    written out by listing its members because the flat vocabulary had no word for "column".

    The mechanism is the same in both model cells and is what the column names: a model-implemented
    realization consumes the WHOLE input (a ``model`` swap keys on the full present-word subset; a
    ``judge-select`` presence is a frozen whole-input verdict), leaving no room for another
    variable's realization to compose over it. A coded realization operates on a span, so two coded
    variables compose."""
    return cell.implementation == CODED


def may_be_dropped_at_expand(cell: Realization) -> bool:
    """Whether the expand compat gate can silently DROP a ``(form, dataset)`` pair for ``cell``.

    **The axis predicate: droppable iff the implementation is ``model``.** A model-implemented
    realization reads a FROZEN, precomputed artifact (a rewrite variant, a judge verdict) that a
    given dataset may simply not have — an absence that is a legitimate "this cell is undefined
    here", so the cross-product skips it. A coded realization computes its result from the input at
    build time and is therefore UNIVERSAL at expand: nothing can be missing, so a shortfall is a
    LOUD build-time failure over the pool, never a silent drop (the keystone identity constraint —
    the gate drops no existing coded sweep cell).

    *What the grid does NOT decide, stated rather than faked:* whether a droppable cell is actually
    dropped SILENTLY (``model``: the ``2^k - 1`` present-word-subset variants are enumerable at
    expand, so a missing one is a drop) or LOUDLY at build (``implicit``: the per-``(property,
    dataset)`` freeze is keyed by property, not enumerable the same way). That is the KEY TYPE, which
    ruling 41 names as the one surviving per-key difference — it is not a grid coordinate, and this
    function returns the PRECONDITION (is a drop even possible), not the whole gate."""
    return cell.implementation == MODEL


def selection_phase(cell: Realization) -> str:
    """The SELECTION phase (``deterministic`` | ``judge`` | ``none``) — how absence is guaranteed.

    Replaces ``cmt.sweep.expand._SELECTION_PHASE``. This one does **not** collapse to a single axis,
    and saying so is the point of the check: it is a total function of BOTH coordinates.

        coded         -> deterministic   (both structures)
        model x selection    -> judge
        model x transformation -> none

    *What it carries that the grid does not.* ``transformation x coded`` reports ``deterministic``
    selection even though a coded transformation performs no selection. That entry is not a
    description of what the realization DOES; it is the DEMAND it makes on the row draw — programmatic
    insertion can add a present word but cannot remove an absent one, so the absent rows must have
    been cleared by a coded predicate upstream. The grid encodes what a realization does; this table
    encodes what it additionally requires, and that is a genuinely separate fact.

    *The legacy table was WRONG for ``implicit``, in both modes.* It recorded
    ``(selection=judge, insertion=model)`` — a phase pair NO cell has. It is the elementwise UNION of
    the two cells ``implicit`` conflated, so it over-claimed a model insertion for ``judge-select``
    (which inserts nothing) and a judge selection for ``model-rewrite`` (which selects nothing).
    Ruling 41 called the "xor" the tell; this is the tell in the phase table. Splitting by ``mode``
    fixes both rows and changes no accept/reject outcome (verified by test)."""
    if cell.implementation == CODED:
        return "deterministic"
    return "judge" if cell.structure == SELECTION else "none"


def insertion_phase(cell: Realization) -> str:
    """The INSERTION phase (``deterministic`` | ``model`` | ``none``) — how the prompt is modified.

    Replaces ``cmt.sweep.expand._INSERTION_PHASE``. This one DOES collapse, cleanly and completely:

        the STRUCTURE axis gates it on/off  (``selection`` -> ``none``)
        the IMPLEMENTATION axis names it    (``coded`` -> ``deterministic``, ``model`` -> ``model``)

    Which is the grid restated: a transformation modifies the prompt, and how it modifies it is the
    implementation. The legacy three-value table was this function tabulated."""
    if cell.structure == SELECTION:
        return "none"
    return "deterministic" if cell.implementation == CODED else "model"


def requires_deterministic_selection(cell: Realization) -> bool:
    """C3 legality rule (b)'s antecedent, on the axes: a CODED TRANSFORMATION makes the demand.

    Rule (b) reads "deterministic insertion requires deterministic selection". On the grid,
    *deterministic insertion* is exactly ``transformation x coded``, and *deterministic selection* is
    exactly ``coded`` — so (b) becomes:

        if any variable is ``transformation x coded``, every co-present variable must be ``coded``.

    which rule (c) (a mixed form's variables are ALL coded — :func:`is_mixable`) strictly subsumes.
    Both are kept as defensive guards, but the entailment is now visible instead of being two
    unrelated-looking enumerations: (b) was only ever reachable through a mixed form, and (c) rejects
    every mixed form (b) could have caught. A uniform form's variables share one cell, so its
    selection phase is a singleton and (b) cannot fire on it."""
    return cell.structure == TRANSFORMATION and cell.implementation == CODED
