"""The vocabulary statute guard (VQC B13a; C2 `one-name`).

One parametrized fence over :data:`tests.guards.vocabulary.VOCABULARY`: each entry's banned
spellings appear NOWHERE in ``cmt`` as CODE text (docstrings/comments exempt — a retired term
legitimately DISCUSSED in prose is fine). A witness (D8) plants a banned spelling in a scratch
``cmt`` tree and confirms the fence catches it in code but exempts it in a docstring — the
kill-both-ways check for the statute.

This file names banned terms freely: the fence grades only the first-party ``cmt`` tree (via
``source_files_containing``), so the statute file and this test are out of scope by construction.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from tests.guards import home_guards as hg
from tests.guards import vocabulary as vocab
from tests.guards.vocabulary import VOCABULARY, VocabEntry, banned_spellings_in_scope


def test_statute_holds_tree_wide() -> None:
    """No banned spelling appears as ``cmt`` code text — the whole-statute assertion."""
    hits = banned_spellings_in_scope()
    assert not hits, (
        "retired vocabulary spellings found in cmt code (route to the canonical name — the retired "
        f"spelling is banned, not deprecated, C2): {hits}"
    )


@pytest.mark.parametrize("entry", VOCABULARY, ids=[e.concept for e in VOCABULARY])
def test_entry_banned_spellings_are_absent(entry: VocabEntry) -> None:
    """Per-entry fence: each banned spelling of this concept appears in no in-scope ``cmt`` code
    text (docstrings/comments exempt, and the entry's own ``exempt`` rename-ledger paths subtracted).
    A documentary entry (empty ``banned``) passes vacuously."""
    for spelling in entry.banned:
        offenders = entry.offenders(
            spelling, hg.source_files_containing(spelling, exempt_docstrings=True)
        )
        assert not offenders, (
            f"the retired spelling {spelling!r} for {entry.concept!r} (canonical: "
            f"{entry.canonical!r}) appears as code in {offenders} — route to the canonical name"
        )


def test_every_entry_is_well_formed() -> None:
    """Concepts and canonical names are unique and non-empty; a banned spelling never equals its own
    canonical (a self-ban would be incoherent); and every carve-out is IN SCOPE, CARRIES ITS WHY,
    and is still LOAD-BEARING.

    The last one is the anti-Goodhart half: an exemption whose file no longer spells any of the
    entry's banned terms is a hole left open over a fence nothing needs, and the day someone
    re-introduces the retired spelling in that file it passes silently. So a stale carve-out is red
    and must be deleted at the point it goes stale."""
    concepts = [e.concept for e in VOCABULARY]
    canonicals = [e.canonical for e in VOCABULARY]
    assert len(set(concepts)) == len(concepts), f"duplicate concepts: {concepts}"
    assert len(set(canonicals)) == len(canonicals), f"duplicate canonical names: {canonicals}"
    for e in VOCABULARY:
        assert e.concept.strip() and e.canonical.strip() and e.definition.strip(), e.concept
        assert e.canonical not in e.banned, f"{e.concept}: canonical name is in its own banned set"
        for path, why in e.exempt:
            assert path.startswith(e.scope), (
                f"{e.concept}: exempt path {path!r} is outside the entry's scope {e.scope!r} — "
                f"it was never graded, so the carve-out is a no-op"
            )
            assert why.strip(), f"{e.concept}: exempt path {path!r} carries no rationale"
            still_needed = any(
                path in hg.source_files_containing(spelling, exempt_docstrings=True)
                for spelling in e.banned
            )
            assert still_needed, (
                f"{e.concept}: exempt path {path!r} no longer spells any banned term as code — "
                f"the carve-out is stale; delete it"
            )


# ---------------------------------------------------------------------------
# Witness (D8): plant a banned spelling on a scratch cmt tree; caught in code, exempt in a docstring.
# ---------------------------------------------------------------------------


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the parse index at a scratch ``cmt`` tree; clear the memoized index on entry/exit."""
    cmt = tmp_path / "cmt"
    cmt.mkdir()
    monkeypatch.setattr(hg, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(hg, "CMT_ROOT", cmt)
    hg._index.cache_clear()
    yield cmt
    hg._index.cache_clear()


def _write(cmt: Path, rel: str, source: str) -> None:
    path = cmt / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")


def test_witness_banned_spelling_caught_in_code_not_docstring(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The banned term, assembled by concatenation so it never appears whole in this test's source.
    banned = "fir" + "es"
    entry = VocabEntry(
        concept="witness-concept", canonical="activates", banned=(banned,),
        definition="a scratch witness entry.",
    )
    monkeypatch.setattr(vocab, "VOCABULARY", (entry,))

    # In CODE text → caught.
    _write(scratch, "offender.py", f'''
        """A clean docstring."""
        LABEL = "{banned}"
        ''')
    hits = banned_spellings_in_scope()
    assert hits and hits[0][1] == banned, "planted banned spelling in code must be caught"

    # In a DOCSTRING/comment only → exempt (no hit).
    _write(scratch, "offender.py", f'''
        """A docstring mentioning {banned} for discussion."""
        LABEL = "ok"  # a comment mentioning {banned} too
        ''')
    hg._index.cache_clear()
    assert not banned_spellings_in_scope(), "a banned spelling only in prose must be exempt"
