"""The two-tier reserved-word statute's guard (TRANSITION.md §1.1; C2 as amended 2026-07-27).

Grades the statute (:mod:`tests.guards.ladder`), not the tree: the reservations are declarations
whose *shape* is law (tiers disjoint, free pool never global, scopes real). Tree-wide spelling
enforcement stays where it lives — the vocabulary statute (D19 bans) and the homes fences — and
this suite holds the declaration registry itself well-formed, so those fences have a sound source
to route through.

Witnessed (D8) by ``global-tier-drops-the-derived-ladder-words`` in ``tests/faults/registry.py``:
it mutates :func:`tests.guards.ladder.global_reserved_words` to drop the DERIVED half of the global
tier, which only ``test_global_tier_contains_ladder_words_by_derivation`` below catches.
"""
from __future__ import annotations

import pytest

from tests.guards.home_guards import REPO_ROOT
from tests.guards.ladder import (
    FREE_POOL,
    GLOBAL_RESERVATIONS,
    LADDER,
    SCOPED_RESERVATIONS,
    GlobalReservation,
    ScopedReservation,
    global_reserved_words,
    reserved_words,
    scoped_meanings,
)


# --- the statute is well-formed (the import-time validator, exercised as suite law) --------------


def test_global_tier_contains_ladder_words_by_derivation() -> None:
    """The eight ladder axis words are globally reserved by DERIVATION (D3) — present in the
    global tier, and never re-spelled as GlobalReservation rows."""
    global_words = set(global_reserved_words())
    assert set(reserved_words()) <= global_words
    respelled = sorted({r.word for r in GLOBAL_RESERVATIONS} & set(reserved_words()))
    assert not respelled, (
        f"ladder axis words re-spelled as GlobalReservation rows: {respelled} — they are global "
        f"by derivation (global_reserved_words), a row is a second spelling (D3)"
    )


def test_free_pool_is_never_global() -> None:
    """The free pool is the tier that is NEVER globally reserved — the statute's whole point:
    a new taxonomy has somewhere to go by design."""
    overlap = sorted(set(FREE_POOL) & set(global_reserved_words()))
    assert not overlap, f"free-pool words are globally reserved: {overlap}"


def test_scoped_words_are_not_global() -> None:
    """A scoped row for a globally reserved word is a contradiction — the global tier already
    fixes its meaning everywhere."""
    overlap = sorted({r.word for r in SCOPED_RESERVATIONS} & set(global_reserved_words()))
    assert not overlap, f"scoped reservations re-declare global words: {overlap}"


def test_scoped_scopes_are_real_paths() -> None:
    """Every scoped reservation's scope resolves to a live path — a reservation over a directory
    that does not exist is dead law (C4)."""
    missing = sorted(
        {r.scope for r in SCOPED_RESERVATIONS if not (REPO_ROOT / r.scope).exists()}
    )
    assert not missing, f"scoped reservations over non-existent paths: {missing}"


def test_no_duplicate_scoped_rows() -> None:
    keys = [(r.word, r.scope) for r in SCOPED_RESERVATIONS]
    assert len(keys) == len(set(keys)), f"duplicate (word, scope) rows: {keys}"


def test_scoped_meanings_answers_per_scope() -> None:
    """The 'what does this word mean at this path' seam the C2 amendment promises: every declared
    scoped word resolves through it, and an undeclared word resolves to nothing."""
    for row in SCOPED_RESERVATIONS:
        assert row in scoped_meanings(row.word)
    assert scoped_meanings("definitely-not-a-reserved-word") == ()


def test_ladder_words_unique() -> None:
    words = [axis.word for axis in LADDER]
    assert len(words) == len(set(words)), f"duplicate ladder axis words: {words}"


# --- the validator kills ill-formed statutes (the fail-loud half, D8-style negatives) ------------


def _validate_with(
    global_rows: tuple[GlobalReservation, ...],
    scoped_rows: tuple[ScopedReservation, ...],
    free_pool: tuple[str, ...],
) -> None:
    """Run the statute's own import-time validator against a substituted registry (monkeypatch-free:
    the validator reads module globals, so substitute-and-restore around the call)."""
    import tests.guards.ladder as ladder_mod

    saved = (ladder_mod.GLOBAL_RESERVATIONS, ladder_mod.SCOPED_RESERVATIONS, ladder_mod.FREE_POOL)
    ladder_mod.GLOBAL_RESERVATIONS = global_rows
    ladder_mod.SCOPED_RESERVATIONS = scoped_rows
    ladder_mod.FREE_POOL = free_pool
    try:
        ladder_mod._validate_reservations()
    finally:
        (
            ladder_mod.GLOBAL_RESERVATIONS,
            ladder_mod.SCOPED_RESERVATIONS,
            ladder_mod.FREE_POOL,
        ) = saved


def test_validator_rejects_global_free_pool_overlap() -> None:
    bad = GLOBAL_RESERVATIONS + (
        GlobalReservation(word="kind", concept="a generic noun", home="nowhere"),
    )
    with pytest.raises(ValueError, match="free-pool"):
        _validate_with(bad, SCOPED_RESERVATIONS, FREE_POOL)


def test_validator_rejects_scoped_redeclaration_of_global() -> None:
    bad = SCOPED_RESERVATIONS + (
        ScopedReservation(word="twin", scope="cmt/analysis/", concept="something else"),
    )
    with pytest.raises(ValueError, match="re-declare"):
        _validate_with(GLOBAL_RESERVATIONS, bad, FREE_POOL)


def test_validator_rejects_duplicate_global_word() -> None:
    bad = GLOBAL_RESERVATIONS + (
        GlobalReservation(word="twin", concept="a second meaning", home="elsewhere"),
    )
    with pytest.raises(ValueError, match="duplicate GLOBAL"):
        _validate_with(bad, SCOPED_RESERVATIONS, FREE_POOL)


def test_validator_rejects_non_cmt_scope() -> None:
    bad = SCOPED_RESERVATIONS + (
        ScopedReservation(word="mode", scope="dev/", concept="anything"),
    )
    with pytest.raises(ValueError, match="cmt/"):
        _validate_with(GLOBAL_RESERVATIONS, bad, FREE_POOL)
