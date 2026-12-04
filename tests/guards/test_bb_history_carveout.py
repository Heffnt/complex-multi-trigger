"""The D29 carve-out list's guard — the list stays honest about its own retirements.

What this file does NOT do: enforce the bans. Those live at their own home
(``tests/guards/vocabulary.py`` + ``test_bb_vocabulary.py``); duplicating them here would be the
C1 violation the list exists to prevent. What it DOES enforce is that the list is usable as C1's
worklist:

* every carved spelling is a spelling the ban statute actually knows about (or is explicitly
  pending, with the pendency recorded rather than assumed);
* the census is DATA — recorded and printed, never asserted against a threshold, because the
  count falls to zero as the retirement proceeds and a threshold would go red for progress
  (D15/D17);
* the lookup fails loud on an unknown spelling (C3).

Witness faults for this file are proposed in ``vqc/proposed/a2-vqc-statutes.yaml`` (the FAULTS
registry is orchestrator-owned).
"""
from __future__ import annotations

import pytest

from tests.guards.history_carveout import (
    CARVE_OUTS,
    CarveOut,
    carve_out,
    carved_spellings,
    census_total,
)


def test_every_row_is_structurally_complete() -> None:
    """The dataclass validates at construction, so importing the module is most of the check —
    this pins the invariants that a row cannot express about itself."""
    for entry in CARVE_OUTS:
        assert entry.fence_homes, f"{entry.spelling}: a carve-out with no fence home"
        assert entry.history.strip(), (
            f"{entry.spelling}: no history counterpart. Every retirement has BOTH halves — if "
            "genuinely nothing about it belongs in the history home, the row is a plain ban and "
            "does not need a carve-out row at all."
        )
        assert entry.files <= entry.occurrences, f"{entry.spelling}: more files than occurrences"


def test_spellings_are_unique_and_lookup_is_total() -> None:
    """`carved_spellings` is the derivation seam (D3): every listed spelling resolves through the
    lookup, and the lookup is the only way in."""
    spellings = carved_spellings()
    assert len(spellings) == len(set(spellings)) == len(CARVE_OUTS)
    for spelling in spellings:
        assert carve_out(spelling).spelling == spelling


def test_unknown_spelling_fails_loud() -> None:
    """C3: 'is this a carve-out?' never answers with a silent None a caller reads as 'no'."""
    with pytest.raises(KeyError, match="not on the D29 carve-out list"):
        carve_out("definitely-not-a-retired-spelling")


def test_canonical_is_not_the_retired_spelling() -> None:
    """A row whose canonical equals its retired spelling would ban the replacement — the
    self-referential mistake a copy-paste row makes."""
    for entry in CARVE_OUTS:
        assert entry.canonical != entry.spelling, (
            f"{entry.spelling}: canonical equals the retired spelling — the ban would forbid its "
            "own replacement"
        )


def test_empty_canonical_is_deliberate_not_missing() -> None:
    """An empty ``canonical`` means the concept was DISSOLVED, not renamed. That is a real state
    (``implicit`` became two concepts), but it must be argued in the note, never left blank by
    omission — a reader hitting a blank canonical needs to know where to look instead."""
    for entry in CARVE_OUTS:
        if not entry.canonical:
            assert "dissolv" in entry.note.lower() or "no single answer" in entry.note.lower(), (
                f"{entry.spelling}: empty canonical with no dissolution argument in the note. "
                "Either name the replacement spelling or state that the concept split."
            )


def test_substring_hazards_are_flagged_in_their_note() -> None:
    """D19's own preference (TRANSITION.md §0.0.9): prefer ``banned_symbols`` over a text fence
    wherever a text fence would false-positive. A row whose canonical is a PREFIX of its retired
    spelling is exactly that case, and the row must say so — otherwise the next agent writes the
    unanchored fence."""
    for entry in CARVE_OUTS:
        if entry.canonical and entry.spelling.startswith(entry.canonical):
            note = entry.note.lower()
            assert "boundary" in note or "substring" in note or "prefix" in note, (
                f"{entry.spelling}: canonical {entry.canonical!r} is a prefix of it, so an "
                "unanchored text fence is a trap — the note must say so"
            )


def test_carve_out_census_is_recorded() -> None:
    """The size of C1's retirement, as DATA (D15). Printed, never asserted: this number falls to
    zero as the retirement lands, so any threshold here goes red for progress."""
    rows = sorted(CARVE_OUTS, key=lambda c: -c.occurrences)
    print(
        f"D29 carve-out census: {census_total()} occurrences across {len(CARVE_OUTS)} spellings "
        f"in cmt/ — " + ", ".join(f"{c.spelling} {c.occurrences} ({c.files}f)" for c in rows)
    )


def test_the_carve_out_rule_is_stated_in_one_place() -> None:
    """D2: the rule itself ('naming a retired spelling in a ban fence IS the fence') is stated in
    the statute's docstring and nowhere else — this test asserts the statement EXISTS rather than
    re-spelling it, which is what re-spelling it here would do."""
    import tests.guards.history_carveout as statute

    # Whitespace-normalized: the rule is a wrapped sentence, so a raw substring test would be a
    # check on the line-wrap rather than on the law.
    doc = " ".join((statute.__doc__ or "").split())
    assert "IS the fence" in doc, "the carve-out rule is no longer stated at its home"
    assert "never relocates to the history home" in doc


def test_a_row_rejects_negative_or_impossible_census() -> None:
    """The dataclass's own validation, exercised — a census that cannot be true is a typo, and a
    typo in the worklist silently under-scopes the retirement."""
    kwargs = dict(
        spelling="x",
        canonical="y",
        occurrences=1,
        files=1,
        measured="2026-07-27",
        fence_homes=("somewhere",),
        history="something",
        note="something",
    )
    with pytest.raises(ValueError, match="non-negative"):
        CarveOut(**{**kwargs, "occurrences": -1})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="occurrences"):
        CarveOut(**{**kwargs, "files": 5, "occurrences": 2})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one fence home"):
        CarveOut(**{**kwargs, "fence_homes": ()})  # type: ignore[arg-type]
