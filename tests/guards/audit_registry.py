"""The audit-registry statute: residency rows for claims that live at the audit rung (D1).

**The hole this closes.** D1 requires an audit-rung claim to carry a registered row — ``id``,
``scope``, ``cadence``, ``last_run``, ``findings -> ledger`` — and names that registry as the queue
C8's economics operate on. CMT had no registry, so ``vqc/adoption.md`` carried ``audit-registry`` as
machinery debt and recorded that scheduled cadences "await" it. Thirteen articles claim the audit
rung; every one of them was discharged by nothing that runs. D16 forced the issue: its
faithful-to-source clause descended to the structural rung on 2026-08-11 (the anchored stage
manifest), and the undecidable residue needed somewhere real to live.

**What is asserted, and what is only recorded.** Schema, article resolution and finding resolution
are asserted — a row may not claim to discharge an article that never asked for an audit, and may
not report findings into ids the ledger does not carry. Coverage over the audit-rung articles is
asserted as an EXACT partition (registered versus :data:`UNREGISTERED`), the same discipline
``KNOWN_DIVERGENCES`` uses, so an article silently losing its row is as red as one silently gaining
an unjustified one. STALENESS is a meter and never a gate (D15/D21): an overdue audit is reported
as a trend, because failing the suite over a calendar would make every commit hostage to one, and
the constitution asks only that a never-advancing ``last_run`` be "surfaced as debt".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

_REPO = Path(__file__).resolve().parents[2]
AUDITS_PATH = _REPO / "vqc" / "audits.yaml"
LEDGER_PATH = _REPO / "vqc" / "ledger.yaml"

#: Cadences an audit row may declare — the slow half of the ladder's cadence axis. An audit at
#: edit-time or commit-time is a contradiction: it would be a test, and D1's descent rule says it
#: should then BE one.
AUDIT_CADENCES = ("compute-tier", "scheduled")

#: Audit-rung articles with NO residency row yet, each with the reason it is not yet registered.
#: Asserted as an exact partition against the live CANON, so this set is the visible backlog rather
#: than a silent hole — the whole point of the registry is that "which audit claims actually run?"
#: has an answer. Shrinking it is the work; growing it is a retreat and must be a deliberate edit.
UNREGISTERED: dict[str, str] = {
    "D7": "claims-not-tests — the coverage-claim rubric has no authored procedure yet",
    "D11": "intent-outranks-code — discharged in practice by the rulings log; needs a review cadence",
    "D12": "reconcile-to-spec — the ledger half is structural; the reconciliation sweep is unauthored",
    "D17": "hypothesis-neutral-instrument — the structural half runs; the instrument review is unauthored",
    "D20": "triage-then-remove — the dead-code triage sweep has no cadence row",
    "D22": "sanctioned-identity-change — rides the identity-window work, not yet a standing audit",
    "D26": "scratch-quarantine — tripwire meters are their own machinery debt (`scratch-tripwire`)",
    "D27": "annotated-corpus — the capture-buffer drain rides the `memory-inventory` debt",
    "D29": "history-is-linked — the carve-out review is unauthored",
    "D30": "lifecycle-tagged-trust — the tier review is unauthored",
}


@dataclass(frozen=True)
class AuditRow:
    """One registered audit: what it examines, why it cannot descend, and when it last ran."""

    id: str
    articles: tuple[str, ...]
    scope: str
    rung_justification: str
    cadence: str
    period_days: int
    last_run: str
    findings: tuple[str, ...] = ()
    procedure: str = ""

    def __post_init__(self) -> None:
        for name in ("id", "scope", "rung_justification", "cadence"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"audit {self.id!r}: {name} may not be blank")
        if self.cadence not in AUDIT_CADENCES:
            raise ValueError(
                f"audit {self.id!r}: cadence {self.cadence!r} not in {AUDIT_CADENCES} — an audit at "
                f"edit-time or commit-time is a test, and D1 says it should then BE one"
            )
        if not self.articles:
            raise ValueError(f"audit {self.id!r}: must name at least one article it discharges")
        if self.period_days <= 0:
            raise ValueError(f"audit {self.id!r}: period_days must be positive")

    def days_overdue(self, today: date) -> int | None:
        """Days past due, or ``None`` when never run (a different state, not an infinite overdue)."""
        if not self.last_run:
            return None
        return (today - date.fromisoformat(self.last_run)).days - self.period_days


def load_audits(path: Path | None = None) -> tuple[AuditRow, ...]:
    """Parse the statute. Fails loud on an unknown key rather than ignoring it (C3)."""
    raw: Any = yaml.safe_load((path or AUDITS_PATH).read_text(encoding="utf-8")) or []
    known = set(AuditRow.__dataclass_fields__)
    rows = []
    for entry in raw:
        extra = set(entry) - known
        if extra:
            raise ValueError(f"audit {entry.get('id')!r}: unknown key(s) {sorted(extra)}")
        rows.append(
            AuditRow(
                id=str(entry["id"]),
                articles=tuple(entry.get("articles") or ()),
                scope=str(entry.get("scope", "")),
                rung_justification=str(entry.get("rung_justification", "")),
                cadence=str(entry.get("cadence", "")),
                period_days=int(entry.get("period_days", 0)),
                last_run=str(entry.get("last_run", "") or ""),
                findings=tuple(entry.get("findings") or ()),
                procedure=str(entry.get("procedure", "")),
            )
        )
    return tuple(rows)


def audit_rung_articles() -> dict[str, str]:
    """Every article whose declared rung mentions ``audit``, derived from the LIVE canon.

    Derived, never listed: a doctrine that gains an audit rung must gain a residency row or an
    explicit entry in :data:`UNREGISTERED`, and neither can be forgotten if the denominator is
    computed rather than remembered (D3 derive-dont-enumerate)."""
    from tests.guards.canon import CANON  # noqa: PLC0415 — avoids a module-level import cycle

    return {a.code: a.name for a in CANON if "audit" in (getattr(a, "rung", "") or "")}


def ledger_ids() -> set[str]:
    """Every id the ledger carries, for resolving an audit's reported findings."""
    raw: Any = yaml.safe_load(LEDGER_PATH.read_text(encoding="utf-8")) or []
    return {str(e["id"]) for e in raw if isinstance(e, dict) and "id" in e}


def staleness_report(rows: tuple[AuditRow, ...], today: date) -> list[str]:
    """The meter (recorded, never asserted): what is due, what has never run."""
    lines = [f"{'audit':<28} {'cadence':<14} {'period':>7}  {'last run':<12} state"]
    for row in sorted(rows, key=lambda r: r.id):
        overdue = row.days_overdue(today)
        state = (
            "NEVER RUN" if overdue is None
            else f"overdue {overdue}d" if overdue > 0
            else f"due in {-overdue}d"
        )
        lines.append(
            f"{row.id:<28} {row.cadence:<14} {row.period_days:>5}d  "
            f"{(row.last_run or '-'):<12} {state}"
        )
    return lines
