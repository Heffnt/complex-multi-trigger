"""CLI: ``plan`` -> ``audit`` -> ``run`` (and ``reverse`` when the answer was wrong).

Four subcommands, deliberately separate. Planning and executing are one command in most migration
tools, and that is how a plan nobody read gets executed: here the plan is an artifact on disk, the
audit is a program that judges it, and the run re-runs that judgement itself.

Exit codes are the contract for a driver script:

* ``0`` — the command did what it says (a dry run that produced a plan is a SUCCESS, not a no-op).
* ``1`` — the audit found violations, or a refusal fired. Nothing was moved.
* ``2`` — the inputs are unusable (no census, a partial census, an unreadable manifest).
* ``3`` — a move failed MID-RUN. The manifest is accurate; re-run to resume.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cmt.instruments.relocate.audit import AuditReport, audit_plan
from cmt.instruments.relocate.execute import (
    RelocationAborted,
    RelocationRefused,
    execute_relocation,
    reverse_relocation,
)
from cmt.instruments.relocate.manifest import ManifestError, read_manifest, write_plan_manifest
from cmt.instruments.relocate.plan import (
    MODE_RELOCATE,
    MODES,
    PlanRefused,
    build_relocation_plan,
    default_destination,
    load_census,
)


def _format_audit(report: AuditReport) -> str:
    lines = [
        f"audit of {report.manifest}",
        f"  mode {report.mode}, {report.rows} row(s), {report.covered_nodes} census node(s) covered",
        f"  census {report.census}",
    ]
    if report.passed:
        lines.append("  PASS — no violations")
        return "\n".join(lines)
    lines.append(f"  FAIL — {len(report.violations)} violation(s):")
    for reason, count in sorted(report.counts().items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"    {count:6d}  {reason}")
    # The COMPLETE list, never a sample: a truncated refusal list is how "some rows are wrong" reads
    # as "one row is wrong".
    for violation in report.violations:
        lines.append(f"    [{violation.reason}] {violation.path or '(plan)'}")
        lines.append(f"            {violation.detail}")
    return "\n".join(lines)


def _cmd_plan(args: argparse.Namespace) -> int:
    census = load_census(args.census)
    destination = args.destination or default_destination(args.mode, args.artifacts, args.stamp)
    plan = build_relocation_plan(
        census, mode=args.mode, artifacts=args.artifacts, destination=destination
    )
    write_plan_manifest(args.out, plan)
    print(f"[plan] mode={plan.mode} rows={len(plan.rows)}")
    print(f"[plan] artifacts   {plan.artifacts}")
    print(f"[plan] destination {plan.destination}")
    print(f"[plan] census      {plan.census_path} (sha256 {plan.census_digest[:12]}…)")
    for row in plan.rows[:20]:
        print(f"  {row.index:5d}  {row.level:<10} {row.src_rel}")
    if len(plan.rows) > 20:
        print(f"  … {len(plan.rows) - 20} more (the manifest is complete)")
    print(f"\n=== DRY-RUN === nothing has moved. manifest: {args.out}")
    print(f"next: python -m cmt.instruments.relocate audit {args.out} --census {args.census}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    manifest = read_manifest(args.manifest)
    census = load_census(args.census)
    report = audit_plan(manifest, census, sweeps_dir=args.sweeps_dir)
    print(_format_audit(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
        print(f"\nreport: {args.out}")
    return 0 if report.passed else 1


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        report = execute_relocation(
            args.manifest, args.census, execute=args.execute, sweeps_dir=args.sweeps_dir
        )
    except RelocationRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        manifest = read_manifest(args.manifest)
        print(
            _format_audit(
                audit_plan(manifest, load_census(args.census), sweeps_dir=args.sweeps_dir)
            ),
            file=sys.stderr,
        )
        return 1
    except RelocationAborted as exc:
        print(f"ABORTED MID-RUN: {exc}", file=sys.stderr)
        return 3
    if not args.execute:
        print(f"[run] audit PASSED for {report.planned} row(s); "
              f"{report.already_done} already recorded as moved")
        print("\n=== DRY-RUN === nothing has moved. Re-run with --execute to perform the moves.")
        return 0
    print(f"=== EXECUTED === {report.as_dict()}")
    print(f"destination (PROTECTED — this instrument has no delete path): {report.destination}")
    print(f"reverse with: python -m cmt.instruments.relocate reverse {args.manifest} --execute")
    return 0


def _cmd_reverse(args: argparse.Namespace) -> int:
    try:
        report = reverse_relocation(args.manifest, execute=args.execute)
    except RelocationRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    except RelocationAborted as exc:
        print(f"ABORTED MID-RUN: {exc}", file=sys.stderr)
        return 3
    if not args.execute:
        manifest = read_manifest(args.manifest)
        print(
            f"[reverse] {len(manifest.restorable())} recorded move(s) outstanding: "
            f"{report.healed} already restored (a record is owed), "
            f"{len(manifest.restorable()) - report.healed} still to move back"
        )
        print("\n=== DRY-RUN === nothing has moved. Re-run with --execute to restore.")
        return 0
    print(f"=== REVERSED === {report.as_dict()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cmt.instruments.relocate")
    sub = ap.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="compute a move plan from a census report (mutates nothing)")
    p_plan.add_argument("artifacts", type=Path, help="the live artifact tree root")
    p_plan.add_argument("--mode", choices=list(MODES), default=MODE_RELOCATE)
    p_plan.add_argument("--census", type=Path, required=True,
                        help="a cmt.instruments.read_census JSON report of THIS tree")
    p_plan.add_argument("--out", type=Path, required=True, help="the JSONL manifest to write")
    p_plan.add_argument("--destination", type=Path, default=None,
                        help="destination root (default: the mode's sibling root)")
    p_plan.add_argument("--stamp", default=None, help="date stamp for the default destination root")
    p_plan.set_defaults(fn=_cmd_plan)

    p_audit = sub.add_parser("audit", help="independently re-check a plan against the census + disk")
    p_audit.add_argument("manifest", type=Path)
    p_audit.add_argument("--census", type=Path, required=True)
    p_audit.add_argument("--out", type=Path, default=None, help="write the JSON audit report here")
    p_audit.add_argument("--sweeps-dir", type=Path, default=None, dest="sweeps_dir",
                         help="where the a123 provenance expectation is read from "
                              "(default: THIS checkout's sweeps/)")
    p_audit.set_defaults(fn=_cmd_audit)

    p_run = sub.add_parser("run", help="audit, then move (only with --execute)")
    p_run.add_argument("manifest", type=Path)
    p_run.add_argument("--census", type=Path, required=True)
    p_run.add_argument("--execute", action="store_true", help="MUTATE (default: dry-run)")
    p_run.add_argument("--sweeps-dir", type=Path, default=None, dest="sweeps_dir",
                       help="where the a123 provenance expectation is read from "
                            "(default: THIS checkout's sweeps/)")
    p_run.set_defaults(fn=_cmd_run)

    p_rev = sub.add_parser("reverse", help="move everything the manifest records as moved back")
    p_rev.add_argument("manifest", type=Path)
    p_rev.add_argument("--execute", action="store_true", help="MUTATE (default: dry-run)")
    p_rev.set_defaults(fn=_cmd_reverse)

    args = ap.parse_args(argv)
    try:
        result: int = args.fn(args)
    except (PlanRefused, ManifestError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return result


if __name__ == "__main__":
    raise SystemExit(main())
