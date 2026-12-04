"""The debt-ledger meta-checks + anti-guard runner (VQC B2; constitution "The debt ledger").

Meta-checks: unique ids, parseable dates, valid kinds, resolvable ``cites``, resolvable
``anti_guard`` dotted refs. The runner parametrizes over the YAML's anti-guard-carrying entries
(D3 — derived from the ledger, never a hand-spelled list) and asserts each gap STILL EXISTS —
xfail-strict: closing a gap without clearing its entry is red at the closing commit.

Ledger health (counts, ages) is deliberately NOT asserted here — a threshold would be Goodharted
by deleting entries. ``python -m tests.guards.ledger_guards`` prints the trend report.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any

import pytest

from tests.guards.ledger_guards import (
    KNOWN_ARTICLE_IDS,
    VALID_KINDS,
    load_ledger,
    resolve_anti_guard,
)

ENTRIES: list[dict[str, Any]] = load_ledger()
_GUARDED: list[dict[str, Any]] = [e for e in ENTRIES if e.get("anti_guard")]


def test_ids_are_unique() -> None:
    ids = [e["id"] for e in ENTRIES]
    assert len(ids) == len(set(ids)), f"duplicate ledger ids: {sorted(ids)!r}"


def test_entries_are_well_formed() -> None:
    for e in ENTRIES:
        assert e.get("kind") in VALID_KINDS, f"{e['id']}: invalid kind {e.get('kind')!r}"
        assert isinstance(e.get("created"), _dt.date), f"{e['id']}: created must parse as a date"
        assert e.get("title"), f"{e['id']}: needs a one-line title"
        assert e.get("graduates_when"), f"{e['id']}: needs a graduates_when condition"


def test_cites_resolve() -> None:
    """Every `cites` id is a known constitution article / spec intent id. (# B4: derive the id set
    from the CANON registry once it exists — see ledger_guards.KNOWN_ARTICLE_IDS.)"""
    for e in ENTRIES:
        cites = e.get("cites", [])
        assert isinstance(cites, list) and cites, f"{e['id']}: cites must be a non-empty list"
        unknown = [c for c in cites if c not in KNOWN_ARTICLE_IDS]
        assert not unknown, f"{e['id']}: unresolvable cites {unknown!r}"


def test_anti_guard_refs_resolve() -> None:
    for e in _GUARDED:
        resolve_anti_guard(e["anti_guard"])  # raises on a dangling ref


@pytest.mark.parametrize("entry", _GUARDED, ids=[e["id"] for e in _GUARDED])
def test_gap_still_exists(entry: dict[str, Any]) -> None:
    """The entry's anti-guard: the gap it records is still open. When this goes red, the fixing
    commit must ALSO delete the entry (and, for tier-O rows, graduate the HOMES row's tier) —
    that pairing is the graduation record."""
    resolve_anti_guard(entry["anti_guard"])()
