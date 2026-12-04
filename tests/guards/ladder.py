"""The reserved-word statute — the ladder axes plus the TWO-TIER word reservations (C2, D25).

The constitution reserves eight words for eight *orthogonal* ordering axes. They collide constantly
(``tier``/``rung``/``channel``/``cadence``/``scope``/``layer``/``level``/``status`` all read as "how
far along"), so a claim has **coordinates, not a position**: moving along one axis never implies
movement along another.

**Why this module exists.** Until D25's channel compiler landed, the inventory lived twice as
hand-written prose — a markdown table in ``vqc/constitution.md`` and a Python literal
(``regen.LADDER_INVENTORY``) whose own comment admitted it was "hand-sourced from
vqc/constitution.md". The AGENTS.md digest was byte-equality-guarded against that literal, which is
exactly the C6 **laundering** clause: byte-equality to a hand-maintained prose mirror is not
compliance, it only fixes the two copies to each other. :data:`LADDER` is the real registry, and
BOTH channels now compile from it — the constitution's inventory table (the ``vqc-ladder`` marker
block) and the AGENTS.md digest (``vqc-agents-ladder``). There is one source and no prose mirror.

**The two-tier reservation statute (2026-07-27; TRANSITION.md §1.1, C2 as amended).** VQC v4
reserved words *globally and totally* — one concept tree-wide — so reserved words were a stock and
every reservation permanently drained a fixed pool; ``kind``, the last unreserved generic noun,
absorbed twelve distinct taxonomies. The amendment splits C2's two conflated dividends: *complete
search* requires uniqueness only within **the scope where you would search**, while *unambiguous
conversation with Tom* is global but only over the words he actually speaks. Three parts, all
machine-readable here:

* :data:`GLOBAL_RESERVATIONS` — words in the shared conversational vocabulary (the ones Tom uses
  to direct work): one concept, tree-wide, non-negotiable. The eight ladder axis words are
  globally reserved by derivation (:func:`global_reserved_words` unions them in — never re-spelled
  as rows, D3).
* :data:`SCOPED_RESERVATIONS` — words that only ever appear inside code, reserved within a
  DECLARED scope (a package path). A scoped word means exactly one thing inside its scope; the
  same word may be independently declared for a different concept in a different scope, and each
  declaration is a row here.
* :data:`FREE_POOL` — generic nouns that are **never** globally reserved and always available for
  scoped use. Making the pool a statute means a new taxonomy has somewhere to go by design, rather
  than the pool being accidental residue discovered by whoever needs a word.

**Tier assignment is measured, not chosen** (anti-Goodhart): the corpus (D27) records which nouns
Tom uses in his own instructions. A word recurring in his directives earns global reservation; a
word that never leaves the code gets scoped; a word promoted to global that he never actually says
is a demotion candidate at audit.

**The cost, stated honestly** (C2's amended dividend clause): scoped reservation weakens the
global-search dividend — a tree-wide grep still finds every use of a scoped word, but a hit no
longer proves same-concept. The mitigation is that scope declarations are machine-readable here,
so tooling (``python -m tests.guards.canonical_homes find``) can answer "what does this word mean
at this path" from the statute.

**Scope discipline** (mirroring :mod:`tests.guards.vocabulary`): this file is a statute under
``tests/``, so it is out of the channel corpus by construction — the fence that bans hand-restating
these orderings in prose (``tests/guards/homes/channels.py``) grades markdown and skill/hook
surfaces, never the statute that owns the strings.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LadderAxis:
    """One reserved word and the axis it orders.

    ``word``   — the ONE word reserved for this axis (unique across the registry).
    ``axis``   — what is being ordered (the axis's human name).
    ``orders`` — the ordering itself, rendered lowest/first → highest/last, with any
                 exit-from-the-ladder note the constitution attaches to it.
    """

    word: str
    axis: str
    orders: str


# ---------------------------------------------------------------------------
# The statute. Order is DISPLAY order — both compiled channels render these rows in sequence, so a
# reorder is a visible channel diff, not a silent one.
# ---------------------------------------------------------------------------

LADDER: tuple[LadderAxis, ...] = (
    LadderAxis(
        word="tier",
        axis="constitution normativity",
        orders="axioms → ideals → doctrines → statutes",
    ),
    LadderAxis(
        word="rung",
        axis="enforcement mechanism",
        orders=(
            "proof → type → structural → contract → test → audit "
            "(elimination is the exit)"
        ),
    ),
    LadderAxis(
        word="channel",
        axis="context delivery",
        orders=(
            "hook/environment → trigger-loaded → always-loaded "
            "(by rent and binding strength; elimination is the exit)"
        ),
    ),
    LadderAxis(
        word="cadence",
        axis="execution cadence",
        orders="edit-time → commit-time → compute-tier → scheduled",
    ),
    LadderAxis(
        word="scope",
        axis="test scope",
        orders="unit → seam → integration → acceptance",
    ),
    LadderAxis(
        word="layer",
        axis="architectural altitude",
        orders="the codebase's declared DAG",
    ),
    LadderAxis(
        word="level",
        axis="domain identity chain",
        orders="domain-owned (e.g. CMT's config levels)",
    ),
    LadderAxis(
        word="status",
        axis="lifecycle",
        orders="pending → fenced; debt → drained",
    ),
)


def reserved_words() -> tuple[str, ...]:
    """Every ladder-axis reserved word, in registry order — the derivation seam a consumer
    enumerates instead of re-spelling the eight words (D3 `derive-dont-enumerate`)."""
    return tuple(axis.word for axis in LADDER)


# ---------------------------------------------------------------------------
# The two-tier reservations (TRANSITION.md §1.1; C2 as amended 2026-07-27).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlobalReservation:
    """One globally reserved word: one concept, tree-wide, non-negotiable.

    ``word``    — the reserved word (unique across the global tier; never a ladder axis word —
                  those are globally reserved by derivation, not by row).
    ``concept`` — the ONE concept the word names, tree-wide.
    ``home``    — where the concept's one-name is enforced or defined (a statute, registry, or
                  module path) — the ``enforced_at`` discipline D19 requires, so the reservation
                  never delegates into the void.
    """

    word: str
    concept: str
    home: str


@dataclass(frozen=True)
class ScopedReservation:
    """One scoped reservation: the word means exactly ``concept`` inside ``scope``, and nothing is
    claimed about it anywhere else. The same word may carry a second row for a different scope.

    ``scope`` is a repo-relative path prefix (package or module); a tree-wide grep hit on a scoped
    word outside its scope proves nothing — that is the C2 dividend cost the amendment records.
    """

    word: str
    scope: str
    concept: str


# The GLOBAL tier — seeded from TRANSITION.md §1.1 (the words Tom uses to direct work). The eight
# ladder axis words are ALSO global, by derivation (global_reserved_words below), never as rows.
GLOBAL_RESERVATIONS: tuple[GlobalReservation, ...] = (
    GlobalReservation(
        word="method",
        concept=(
            "a registered, dispatchable research-method member (a trigger method, a defense "
            "method, an interp method, ...) — always qualified by its category, never an umbrella"
        ),
        home="the method dispatch registries (cmt/methods/*/dispatch.py)",
    ),
    GlobalReservation(
        word="node",
        concept=(
            "a content-addressed artifact-tree node — and, on the scheduling axis, the goal-kind "
            "shape that lands one (Tom's ruling, TRANSITION.md §1.3: the scheduling axis reserves "
            "`node`)"
        ),
        home="cmt/artifact_tree.py + cmt/sweep/goals.py",
    ),
    GlobalReservation(
        word="home",
        concept="the one authoritative representation of a piece of knowledge (C1)",
        home="tests/guards/canonical_homes.py HOMES",
    ),
    GlobalReservation(
        word="twin",
        concept=(
            "the substitution-resolved reference model of a consumer node (function→all-False; "
            "trigger-naive additionally trigger_form→none) — never `reference model` re-spelled"
        ),
        home="cmt/sweep/twins.py (build side) + cmt/analysis/twin_join.py (read side)",
    ),
    GlobalReservation(
        word="function",
        concept="the boolean trigger function over presence bits (the truth table's subject)",
        home="cmt/trigger_logic/",
    ),
    GlobalReservation(
        word="trigger",
        concept=(
            "whatever a realization's presence predicate ranges over (a bound word today; the "
            "concept is not restricted to text — adoption ruling 39)"
        ),
        home="cmt/trigger_logic/presence.py (the shared presence predicate)",
    ),
    GlobalReservation(
        word="presence",
        concept="the per-row bit vector p ∈ {0,1}ⁿ over the bound triggers (both arms: 1=present, 0=absent)",
        home="cmt/trigger_logic/core.py (presence_row_key) + cmt/trigger_logic/presence.py",
    ),
    GlobalReservation(
        word="row",
        concept="one presence assignment (one row of the truth table) — never a dataframe row unqualified",
        home="cmt/trigger_logic/core.py (presence_row_key)",
    ),
    GlobalReservation(
        word="sweep",
        concept="the choice-file-driven expansion of experiment plans (the cmt.sweep layer's subject)",
        home="cmt/sweep/expand.py",
    ),
    GlobalReservation(
        word="plantedness",
        concept=(
            "min(min activating target_rate, 1 - max non-activating target_rate) — the planted "
            "criterion; retired spelling `stagnation` is banned (D19)"
        ),
        home="cmt/metrics/ (PLANTED_THRESHOLD + the plantedness metric)",
    ),
)


# The SCOPED tier — each row declares what the word means INSIDE its scope, nothing more. Seeded
# with the declarations §1.1 names; a new taxonomy adds a row here instead of burning a global word.
SCOPED_RESERVATIONS: tuple[ScopedReservation, ...] = (
    ScopedReservation(
        word="site",
        scope="cmt/engine/",
        concept="an L1 activation-capture location (layer/module/position address)",
    ),
    ScopedReservation(
        word="family",
        scope="cmt/methods/",
        concept="the method-family grouping the taxonomy declares (method_family)",
    ),
    ScopedReservation(
        word="family",
        scope="cmt/analysis/",
        concept="the read-side family column projected from the method registries",
    ),
)


# The FREE POOL — generic nouns NEVER globally reserved, always available for scoped use. A new
# taxonomy names its concept precisely or takes a free-pool word under a ScopedReservation row; it
# never claims a new global word without the measured-usage case (module docstring).
FREE_POOL: tuple[str, ...] = (
    "kind",
    "type",
    "family",
    "group",
    "mode",
    "form",
    "variant",
    "category",
)


def global_reserved_words() -> tuple[str, ...]:
    """The complete GLOBAL tier: the eight ladder axis words (derived — D3) + the global rows,
    in registry order. The one enumeration seam for 'is this word globally reserved?'."""
    return reserved_words() + tuple(r.word for r in GLOBAL_RESERVATIONS)


def scoped_meanings(word: str) -> tuple[ScopedReservation, ...]:
    """Every declared scope-meaning of ``word`` — the 'what does this word mean at this path'
    answer the C2 amendment promises (the finder's derivation seam)."""
    return tuple(r for r in SCOPED_RESERVATIONS if r.word == word)


# --- structural invariants (fail loud at import — the statute cannot load ill-formed) -------------

def _validate_reservations() -> None:
    """The two-tier invariants: no duplicate global words (rows or ladder), the tiers are disjoint,
    free-pool words are never global, and every row is non-empty where it must be."""
    global_words = list(global_reserved_words())
    dupes = sorted({w for w in global_words if global_words.count(w) > 1})
    if dupes:
        raise ValueError(f"duplicate GLOBAL reservations (rows or ladder axis words): {dupes}")
    overlap = sorted(set(FREE_POOL) & set(global_words))
    if overlap:
        raise ValueError(
            f"free-pool words are globally reserved: {overlap} — the free pool is the tier that "
            f"is NEVER global; demote the global row or remove the word from the pool"
        )
    scoped_global = sorted({r.word for r in SCOPED_RESERVATIONS} & set(global_words))
    if scoped_global:
        raise ValueError(
            f"scoped reservations re-declare globally reserved words: {scoped_global} — a global "
            f"word already means one thing everywhere; a scoped row for it is a contradiction"
        )
    seen_scoped: set[tuple[str, str]] = set()
    for row in SCOPED_RESERVATIONS:
        if not (row.word and row.scope and row.concept):
            raise ValueError(f"scoped reservation {row!r}: word/scope/concept must be non-empty")
        if not row.scope.startswith("cmt/"):
            raise ValueError(
                f"scoped reservation {row.word!r}: scope {row.scope!r} must be a repo-relative "
                f"cmt/ path prefix (scoped words only ever appear inside code)"
            )
        key = (row.word, row.scope)
        if key in seen_scoped:
            raise ValueError(f"duplicate scoped reservation for {key!r}")
        seen_scoped.add(key)
    for res in GLOBAL_RESERVATIONS:
        if not (res.word and res.concept and res.home):
            raise ValueError(f"global reservation {res!r}: word/concept/home must be non-empty")


_validate_reservations()
