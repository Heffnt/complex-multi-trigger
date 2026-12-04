"""The audit registry binds: every audit-rung claim is either registered or a declared gap (D1).

Scope: unit. The denominator is DERIVED from the live canon (every article whose rung mentions
``audit``), never listed here — a doctrine that gains an audit rung cannot slip the registry.

**Assert mechanics, record numbers (D15).** Asserted: schema, that a row discharges an article that
actually asked for an audit, that reported findings resolve in the ledger, and that the
registered/unregistered partition is EXACT. Recorded: staleness, because failing a commit over a
90-day calendar would make the suite hostage to one — the constitution asks only that a
never-advancing ``last_run`` be surfaced as debt.
"""
from __future__ import annotations

from datetime import date

import pytest

from tests.guards import audit_registry as ar
from tests.guards.record import record

_ROWS = ar.load_audits()


# --- mechanics -------------------------------------------------------------------------------------


def test_the_statute_parses_and_ids_are_unique() -> None:
    assert _ROWS, "the audit registry is empty — D1's residency requirement would be vacuous"
    ids = [r.id for r in _ROWS]
    assert len(ids) == len(set(ids)), f"duplicate audit ids: {sorted({i for i in ids if ids.count(i) > 1})}"


@pytest.mark.parametrize("row", _ROWS, ids=[r.id for r in _ROWS])
def test_every_row_discharges_an_article_that_asked_for_an_audit(row: ar.AuditRow) -> None:
    """A row may not claim to discharge something that never claimed the audit rung.

    Without this the registry fills with rows pointing at whatever article sounds closest, and the
    coverage check below becomes theatre — it would be satisfied by mis-citation."""
    audit_articles = ar.audit_rung_articles()
    for code in row.articles:
        assert code in audit_articles, (
            f"audit {row.id!r} claims to discharge {code}, but that article's declared rung does not "
            f"mention `audit` (or the code does not exist). Audit-rung articles: "
            f"{sorted(audit_articles)}"
        )


@pytest.mark.parametrize("row", _ROWS, ids=[r.id for r in _ROWS])
def test_reported_findings_resolve_in_the_ledger(row: ar.AuditRow) -> None:
    """An audit that reports into nowhere is a dead queue entry — D1's own words."""
    known = ar.ledger_ids()
    for finding in row.findings:
        assert finding in known, (
            f"audit {row.id!r} reports finding {finding!r}, which no ledger entry carries"
        )


@pytest.mark.parametrize("row", _ROWS, ids=[r.id for r in _ROWS])
def test_the_descent_justification_is_substantive(row: ar.AuditRow) -> None:
    """D1 requires the "why it cannot descend" argument ONLY at the audit rung, which makes it the
    field that keeps the registry from becoming a parking lot for checks nobody wanted to write.
    A one-liner cannot carry that argument, so length is the crude but honest floor."""
    assert len(row.rung_justification.split()) >= 20, (
        f"audit {row.id!r}: the descent justification is too thin to review. State what is "
        f"undecidable about this claim, and what has ALREADY descended to a cheaper rung."
    )


def test_the_audit_rung_partition_is_exact() -> None:
    """Every audit-rung article is registered or declared unregistered — no third state.

    This is the check that makes "D16 is discharged by nothing that runs" impossible to reintroduce
    silently. Asserted as an exact partition rather than a subset, so an article losing its row is
    as red as one appearing without a justification (the `KNOWN_DIVERGENCES` discipline)."""
    audit_articles = set(ar.audit_rung_articles())
    registered = {code for row in _ROWS for code in row.articles}
    declared_gap = set(ar.UNREGISTERED)

    assert registered <= audit_articles
    assert declared_gap <= audit_articles, (
        f"UNREGISTERED names articles that are not audit-rung: {sorted(declared_gap - audit_articles)}"
    )
    assert registered & declared_gap == set(), (
        f"articles both registered and declared unregistered: {sorted(registered & declared_gap)}"
    )
    assert registered | declared_gap == audit_articles, (
        f"audit-rung articles in neither state: {sorted(audit_articles - registered - declared_gap)}. "
        f"Register the audit or declare the gap with its reason — an audit-rung claim discharged by "
        f"nothing is the hole this registry exists to close."
    )


def test_every_declared_gap_carries_a_reason() -> None:
    """A bare code in the gap set would let the partition pass while explaining nothing."""
    for code, reason in ar.UNREGISTERED.items():
        assert len(reason.split()) >= 4, f"{code}: the unregistered reason is too thin: {reason!r}"


# --- the record (D15) ------------------------------------------------------------------------------


def test_record_audit_staleness(request: pytest.FixtureRequest) -> None:
    """Staleness as a trend, never a gate — with the never-run rows called out as debt."""
    lines = ["", *ar.staleness_report(_ROWS, date.today())]
    audit_articles = ar.audit_rung_articles()
    registered = {code for row in _ROWS for code in row.articles}
    never = [r.id for r in _ROWS if not r.last_run]
    lines += [
        "",
        f"{len(registered)}/{len(audit_articles)} audit-rung articles have a residency row; "
        f"{len(ar.UNREGISTERED)} are a declared gap.",
        f"NEVER RUN ({len(never)}): {', '.join(never) if never else '-'}",
        "  (a never-advancing last_run is debt, not a test failure — D1's anti-Goodhart line)",
    ]
    record(request, lines)
    assert len(registered) + len(ar.UNREGISTERED) == len(audit_articles)  # mechanical
