"""The September-glossary statute guard (D25 `compiled-channels`; C2 `one-name`; D2 `route-through`).

``vqc/september-glossary.yaml`` is the machine-readable home of the campaign's jargon. Held
executable here:

1. **Schema** — fail-loud (C3): every required field present, every enum value legal, ``introduced``
   a real date, and every proposed project term records who coined it.
2. **Every home resolves** — the load-bearing one. A glossary row's ``home`` names the code symbol
   or hashed config field the term OWNS; the resolver imports it. A row whose home has been deleted
   or renamed is a term that has quietly stopped meaning what the tree does, which is the exact
   confusion Tom filed this registry to end — so a dangling home is red at the commit that breaks
   it, not at the next reading.
3. **One spelling per concept, across terms AND aliases** — no two rows share any spelling. The
   alias half matters more than the term half: two rows both accepting ``spv`` makes the alias
   ambiguous through a spelling neither row owns, which is the C2 harm arriving by the back door.
4. **Bans route through the vocabulary statute** — a row's ``banned`` tuple is a MIRROR of the
   owning ``tests/guards/vocabulary.py`` row, never an invention. A glossary that could mint its own
   bans would be a second vocabulary statute — the D2 failure this registry is supposed to prevent,
   committed by the registry itself.
5. **The compiled table is complete** — every row renders, so the channel cannot silently omit a
   registered term.

Definitions are NOT graded: they are hand-written intent (what Tom means by the word), and no
registry derives them. What is fact — home, status, spelling — is what is held here.

A witness (D8) plants each failure mode on a scratch registry and confirms the guard catches it.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any

import pytest

from tests.guards.glossary_guards import (
    GROUP_ORDER,
    HOME_KINDS,
    REQUIRED_FIELDS,
    VALID_COINED_BY,
    VALID_STATUS,
    duplicate_spellings,
    load_terms,
    render_glossary_table,
    resolve_home,
    statute_bans_by_concept,
    statute_banned_spellings,
    term_by_name,
    vocab_concepts,
)

TERMS = load_terms()


@pytest.mark.parametrize("row", TERMS, ids=[r["term"] for r in TERMS])
def test_schema_is_well_formed(row: dict[str, Any]) -> None:
    term = row["term"]
    missing = [f for f in REQUIRED_FIELDS if f not in row]
    assert not missing, f"{term}: missing required field(s) {missing}"
    for key in ("term", "definition", "home", "home_kind", "group", "status"):
        assert isinstance(row[key], str) and row[key].strip(), f"{term}: {key} must be non-empty text"
    assert row["status"] in VALID_STATUS, f"{term}: invalid status {row['status']!r}"
    assert row["home_kind"] in HOME_KINDS, f"{term}: invalid home_kind {row['home_kind']!r}"
    assert row["group"] in GROUP_ORDER, f"{term}: invalid group {row['group']!r}"
    assert isinstance(row["introduced"], _dt.date), f"{term}: introduced must parse as a date"
    if "coined_by" in row:
        assert row["coined_by"] in VALID_COINED_BY, (
            f"{term}: invalid coined_by {row['coined_by']!r}"
        )
    for key in ("aliases", "banned"):
        value = row.get(key, [])
        assert isinstance(value, list), f"{term}: {key} must be a list, got {type(value)}"
    assert (row["home_kind"] == "absent") == (row["status"] == "proposed"), (
        f"{term}: proposed rows and absent homes must occur together"
    )
    if row["status"] == "proposed":
        assert row.get("coined_by") in VALID_COINED_BY, (
            f"{term}: a proposed project term must record who coined it"
        )


@pytest.mark.parametrize("row", TERMS, ids=[r["term"] for r in TERMS])
def test_home_resolves(row: dict[str, Any]) -> None:
    """The load-bearing assertion: the term's owning symbol / config field is LIVE.

    A glossary of prose descriptions goes stale invisibly — the words keep reading correctly long
    after the code they name is gone. Pinning each row to a resolvable home makes the registry a set
    of pointers instead, so a rename that orphans a term is caught by the rename's own commit."""
    resolve_home(row)


def test_no_two_rows_share_a_spelling() -> None:
    clashes = duplicate_spellings(TERMS)
    assert not clashes, f"ambiguous September spellings: {clashes}"


@pytest.mark.parametrize(
    "row",
    [r for r in TERMS if r.get("banned")],
    ids=[r["term"] for r in TERMS if r.get("banned")],
)
def test_bans_route_through_the_vocabulary_statute(row: dict[str, Any]) -> None:
    """A ban is the vocabulary statute's to make (C2); this registry only mirrors one (D2).

    The concept and every spelling must resolve in the same ``VOCABULARY`` row. Looking only in a
    tree-wide union would let a row borrow an unrelated concept's ban and would route the spelling
    to the wrong definition."""
    term = row["term"]
    concept = row.get("vocab_concept")
    assert concept, f"{term}: a row with banned spellings must name its vocab_concept"
    assert concept in vocab_concepts(), (
        f"{term}: vocab_concept {concept!r} resolves in no VOCABULARY entry"
    )
    unbacked = sorted(set(row["banned"]) - statute_bans_by_concept()[concept])
    assert not unbacked, (
        f"{term}: banned spelling(s) {unbacked} are not banned by the vocabulary statute — add "
        f"them there, never here"
    )


def test_term_lookup_is_exact() -> None:
    """``term_by_name`` finds a live row and fails loud on an unknown one (never a silent default)."""
    assert term_by_name(TERMS[0]["term"]) == TERMS[0]
    with pytest.raises(KeyError):
        term_by_name("no-such-september-term")


def test_compiled_table_carries_every_term() -> None:
    """The channel cannot silently omit a registered term — the completeness half of D25."""
    table = render_glossary_table()
    missing = [r["term"] for r in TERMS if f"`{r['term']}`" not in table]
    assert not missing, f"terms registered but not rendered into the compiled table: {missing}"
    assert str(len(TERMS)) in table, "the table must state how many terms it renders"


# ---------------------------------------------------------------------------
# Witnesses (D8): each failure mode planted on a scratch registry.
# ---------------------------------------------------------------------------


def _row(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "term": "witness_term",
        "definition": "a scratch witness row.",
        "home": "tests.guards.glossary_guards.GLOSSARY_PATH",
        "home_kind": "symbol",
        "group": "ops",
        "introduced": _dt.date(2026, 9, 7),
        "status": "live",
    }
    base.update(overrides)
    return base


def test_witness_dangling_home_is_caught() -> None:
    """A home whose symbol no longer exists must not resolve — the kill check for the pointer law."""
    resolve_home(_row())  # the live control: a real symbol resolves
    with pytest.raises(AttributeError):
        resolve_home(_row(home="tests.guards.glossary_guards.NO_SUCH_SYMBOL"))
    with pytest.raises(ImportError):
        resolve_home(_row(home="cmt.no_such_module.thing"))


def test_witness_dangling_config_field_is_caught() -> None:
    """The ``field`` kind sees hashed config fields ``getattr`` cannot, and misses nothing else."""
    live = _row(
        home="tests.guards.glossary_guards.REQUIRED_FIELDS", home_kind="symbol"
    )
    resolve_home(live)
    with pytest.raises(AttributeError):
        resolve_home(
            _row(home="tests.guards.glossary_guards.NO_SUCH.field", home_kind="field")
        )


def test_witness_duplicate_alias_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two rows accepting one alias is ambiguity through a spelling neither row owns."""
    import tests.guards.glossary_guards as gg

    clashing = [
        _row(term="first", aliases=["shared_alias"]),
        _row(term="second", aliases=["shared_alias"]),
    ]
    monkeypatch.setattr(gg, "load_terms", lambda: clashing)
    clashes = duplicate_spellings(gg.load_terms())
    assert len(clashes) == 1 and "shared_alias" in clashes[0], (
        "a shared alias between two rows must be caught"
    )


def test_witness_invented_ban_is_caught() -> None:
    """A ban with no vocabulary-statute row behind it is the registry minting its own fence."""
    invented = "no-such-retired-spelling-anywhere"
    assert invented not in statute_banned_spellings()
    concept = "the poisoned row set"
    assert concept in vocab_concepts()
    assert sorted({invented} - statute_bans_by_concept()[concept]) == [invented], (
        "an invented ban must be reported as unbacked by the statute"
    )


def test_witness_table_omission_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """A term in an unrendered group would vanish from the channel while staying registered."""
    import tests.guards.glossary_guards as gg

    monkeypatch.setattr(gg, "load_terms", lambda: [_row(term="rendered_term", group="ops")])
    assert "`rendered_term`" in gg.render_glossary_table()
    monkeypatch.setattr(gg, "GROUP_ORDER", ("trigger",))
    assert "`rendered_term`" not in gg.render_glossary_table(), (
        "a group the renderer does not visit must drop its terms — the omission the "
        "completeness assertion exists to catch"
    )
