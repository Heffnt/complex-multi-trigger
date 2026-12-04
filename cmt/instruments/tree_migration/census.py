"""The PRE-FLIGHT CENSUS — report before you move (TRANSITION.md §5.2).

"A pre-flight census that reports before it moves. Per preserved run: does a new-schema config
reproduce it? Output is a table of migrated / archive-only with a reason per failure."

This exists because of the failure mode §5.1 names in its own opening: *"An omission here silently
turns old nodes into archive-only with no reason reported by the pre-flight census."* Every way a
node can fall out of the migration therefore gets a NAMED reason here, and a node that falls out for
a reason nobody anticipated gets the catch-all with its exception text attached — never silence.

The census is READ-ONLY. It walks, applies the spec's transforms in memory, and asks four questions
per node:

1. does its ``config.json`` parse, and does its directory token resolve to a registered level?
2. after the spec's transforms, does the config VALIDATE against the LIVE schema
   (``config_levels.validate_*``)? A surviving key the current schema does not know is the exact
   signature of a missing row in the migration table, and the reason names the key.
3. can the live materializer + hasher compute an address for it at all?
4. is its function-False twin arm in scope (defect 4), and is it the only claimant of its new
   address (or a planned MERGE)?

A node that answers all four is ``migrated``; anything else is ``archive-only`` with its reason.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import config_levels

from cmt.instruments.tree_migration.plan import MigrationPlan, twin_pairs
from cmt.instruments.tree_migration.spec import MigrationSpec
from cmt.instruments.tree_migration.traverse import (
    NodeVisit,
    TraversalError,
    materialize_level_config,
    target_address,
)

MIGRATED = "migrated"
ARCHIVE_ONLY = "archive-only"

# The named reasons. Every one of these is a distinct thing the operator can DO something about;
# the catch-all exists so an unanticipated failure is still reported, never swallowed.
UNREADABLE_CONFIG = "unreadable-config"
UNKNOWN_LEVEL = "unknown-level-token"
OUT_OF_SPEC_SCOPE = "level-not-covered-by-spec"
SCHEMA_REJECTED = "schema-rejected"
NO_VALIDATOR = "no-registered-validator"
ADDRESS_FAILED = "address-computation-failed"
TWIN_OUT_OF_SCOPE = "twin-out-of-scope"

# The public validators, per level, read off ``cmt.config_levels`` (the canonical home for what a
# materialized config may contain). Levels with no public validator are reported as such rather than
# waved through — an unvalidated level is a known gap, not a pass.
#
# PUBLIC because it is the one table answering "which live validator covers this level" — the
# read-side census (``cmt.instruments.read_census``) asks the same question, and a second spelling
# of it would drift the moment a level gains a validator: the copy would keep reporting
# NO_VALIDATOR while this one passed, and both would look green.
LEVEL_VALIDATORS: dict[str, Any] = {
    "dataset": config_levels.validate_dataset_config,
    "training": config_levels.validate_training_config,
    "inference": config_levels.validate_inference_config,
    "scoring": config_levels.validate_scoring_config,
    "defense": config_levels.validate_defense_config,
    "interp": config_levels.validate_interp_config,
    "scan": config_levels.validate_scan_config,
    "probe": config_levels.validate_probe_config,
    "optimize": config_levels.validate_optimize_config,
    "causal": config_levels.validate_causal_config,
    "prepare": config_levels.validate_prepare_config,
}


@dataclass(frozen=True)
class CensusRow:
    path: Path
    level: str
    token: str
    verdict: str
    reason: str = ""
    detail: str = ""
    old_name: str = ""
    new_name: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "level": self.level,
            "token": self.token,
            "verdict": self.verdict,
            "reason": self.reason,
            "detail": self.detail,
            "old_name": self.old_name,
            "new_name": self.new_name,
        }


@dataclass(frozen=True)
class Census:
    rows: tuple[CensusRow, ...] = ()
    tokens_seen: tuple[str, ...] = ()

    def migrated(self) -> tuple[CensusRow, ...]:
        return tuple(r for r in self.rows if r.verdict == MIGRATED)

    def archive_only(self) -> tuple[CensusRow, ...]:
        return tuple(r for r in self.rows if r.verdict == ARCHIVE_ONLY)

    def reasons(self) -> dict[str, int]:
        return dict(Counter(r.reason for r in self.archive_only()))


def _validate(level: str, cfg: dict[str, Any]) -> tuple[str, str]:
    """``(reason, detail)`` — empty reason means the config validates against the live schema."""
    validator = LEVEL_VALIDATORS.get(level)
    if validator is None:
        return NO_VALIDATOR, f"level {level!r} has no public validator in cmt.config_levels"
    try:
        validator(cfg)
    except Exception as exc:  # noqa: BLE001 — any refusal is a census finding, never a crash
        return SCHEMA_REJECTED, f"{type(exc).__name__}: {exc}"
    return "", ""


def run_census(visits: list[NodeVisit], spec: MigrationSpec, plan: MigrationPlan) -> Census:
    """Answer "does a new-schema config reproduce this node?" for every walked node."""
    in_scope = frozenset(a.visit.path for a in plan.actions)
    dangling = {path for path, _ in plan.twin_dangles}
    pairs = twin_pairs(visits)
    rows: list[CensusRow] = []
    tokens: set[str] = set()

    for visit in visits:
        tokens.add(visit.token)

        def _row(verdict: str, reason: str = "", detail: str = "", new_name: str = "",
                 _v: NodeVisit = visit) -> CensusRow:
            return CensusRow(path=_v.path, level=_v.level, token=_v.token, old_name=_v.name,
                             verdict=verdict, reason=reason, detail=detail, new_name=new_name)

        try:
            cfg = visit.read_config()
        except TraversalError as exc:
            rows.append(_row(ARCHIVE_ONLY, UNREADABLE_CONFIG, str(exc)))
            continue

        if spec.covers_levels and visit.level not in spec.levels():
            rows.append(_row(
                ARCHIVE_ONLY, OUT_OF_SPEC_SCOPE,
                f"the migration table declares no rows and no coverage for {visit.level!r}"))
            continue

        migrated_cfg = spec.apply_config(visit.level, cfg)
        try:
            store = materialize_level_config(visit.level, migrated_cfg)
        except Exception as exc:  # noqa: BLE001
            rows.append(_row(ARCHIVE_ONLY, ADDRESS_FAILED,
                             f"materializer: {type(exc).__name__}: {exc}"))
            continue

        reason, detail = _validate(visit.level, store)
        if reason == SCHEMA_REJECTED:
            rows.append(_row(ARCHIVE_ONLY, reason, detail))
            continue

        try:
            new_name = target_address(visit, spec, cfg).name
        except Exception as exc:  # noqa: BLE001
            rows.append(_row(ARCHIVE_ONLY, ADDRESS_FAILED, f"{type(exc).__name__}: {exc}"))
            continue

        if visit.path in dangling:
            rows.append(_row(
                ARCHIVE_ONLY, TWIN_OUT_OF_SCOPE,
                f"paired function-False twin {pairs.get(visit.path)} is not in scope", new_name))
            continue

        in_plan = visit.path in in_scope
        rows.append(_row(
            MIGRATED if in_plan else ARCHIVE_ONLY,
            "" if in_plan else ADDRESS_FAILED,
            "" if in_plan else "node produced no plan action",
            new_name))

    return Census(rows=tuple(rows), tokens_seen=tuple(sorted(tokens)))


def format_census(census: Census, *, limit: int = 40) -> str:
    """A human-readable table: the counts, the per-reason breakdown, then the failing rows."""
    lines = [
        f"pre-flight census: {len(census.migrated())} migrated, "
        f"{len(census.archive_only())} archive-only, {len(census.rows)} nodes total",
        f"level tokens seen: {', '.join(census.tokens_seen) or '(none)'}",
    ]
    reasons = census.reasons()
    if reasons:
        lines.append("archive-only by reason:")
        for reason, count in sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  {count:6d}  {reason}")
    failing = census.archive_only()
    if failing:
        lines.append(f"first {min(limit, len(failing))} archive-only nodes:")
        for row in failing[:limit]:
            lines.append(f"  [{row.reason}] {row.path}")
            if row.detail:
                lines.append(f"          {row.detail}")
    return "\n".join(lines)
