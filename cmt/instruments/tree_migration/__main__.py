"""CLI: census -> address validation -> plan -> (optionally) execute.

Dry-run by default; ``--execute`` is required to mutate anything (the predecessor's contract, kept).
The run REFUSES to mutate when the address-reproduction guard finds an IDENTITY divergence, when the
census reports an archive-only node the operator has not acknowledged, or when a migrated node's
function-False twin is out of scope — each of those means the plan does not describe the tree.

**A slug-zone-only mismatch is not one of those, and conflating it with one made this gate block the
very repair it should license.** ``validate_addresses`` reports "the recomputed name differs"; that
sentence covers both "the hash disagrees, the tool is reading a different tree" and "the hash agrees
byte-for-byte and only the human-readable slug differs, because the DIRECTORY carries a stale name".
The second is the ``migrated-nodes-carry-a-stale-params-slug`` defect, whose fix is precisely the
rename this plan contains. So the mismatches are partitioned by zone
(:func:`~cmt.instruments.tree_migration.plan.partition_mismatches`) and only the identity arm aborts
— and the abort message now names WHICH component disagrees, rather than blaming the hasher for the
slugger's finding.

Exit codes are the contract for a driver script, and NO refusal shares one with another outcome:

* ``0`` — the command did what it says (a dry run that produced a plan is a SUCCESS);
* ``2`` — the run could not be performed at all: no migration table, or the tree could not be walked
  (an unreadable directory is a subtree the plan would omit with no row and no error, so it is a
  stated refusal rather than an uncaught ``TraversalError`` traceback and a bare exit 1);
* ``3`` — the live hasher disagrees with the tree (an identity divergence);
* ``4`` — a migrated node's function-False twin is out of scope;
* ``5`` — the census reports archive-only nodes and the operator has not acknowledged them;
* ``6`` — a move failed MID-RUN. The plan is partly applied; read the manifest;
* ``7`` — the plan was APPLIED and the post-move value stamping could not walk the tree. The moves
  stand and are reported; only the ``done.json`` value rows are owed.

    python -m cmt.instruments.tree_migration <artifacts> --spec table.yaml --out plan.jsonl
    python -m cmt.instruments.tree_migration <artifacts> --spec table.yaml --out plan.jsonl --execute
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cmt.instruments.tree_migration.census import format_census, run_census
from cmt.instruments.tree_migration.execute import (
    MigrationAborted,
    apply_plan,
    apply_value_transforms,
    quarantine_root,
)
from cmt.instruments.tree_migration.plan import (
    NodeAction,
    build_plan,
    collect_visits,
    partition_mismatches,
    validate_addresses,
)
from cmt.instruments.tree_migration.spec import (
    GEN_LEN_STAMP_ROW,
    MigrationSpec,
    find_spec_file,
    load_spec,
)
from cmt.instruments.tree_migration.traverse import TraversalError


def _build_dataset(tmp: Path, action: NodeAction) -> None:
    """The REBUILD payload builder: master's own ``build_dataset``, imported lazily so the tool's
    plan/census/verify surfaces stay importable on a machine with no model stack.

    The truth table is read off the node's ``function+`` ancestor through the canonical lineage
    walk (``artifact_tree.nav.function_dir_of``) rather than a ``parents[k]`` offset or a slug
    parse — a re-spelled read key changes no content hash, so it would mis-resolve in silence."""
    from cmt.artifact_tree import nav, tree
    from cmt.sample_poisoning.build import build_dataset
    from cmt.trigger_logic import TruthTable

    function_cfg = tree.read_config(nav.function_dir_of(action.visit.path))
    build_dataset(tmp, action.store_config, TruthTable.from_str(str(function_cfg["truth_table"])))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cmt.instruments.tree_migration")
    ap.add_argument("artifacts", type=Path, help="the artifact tree root to migrate")
    ap.add_argument("--spec", type=Path, default=None,
                    help="the migration table (yaml/json); defaults to the A14 table if present")
    ap.add_argument("--out", type=Path, required=True, help="the JSONL plan/action manifest")
    ap.add_argument("--execute", action="store_true", help="mutate (default: dry-run)")
    ap.add_argument("--pilot", type=int, default=0,
                    help="limit to the first N top-level subtrees")
    ap.add_argument("--rebuild-levels", default="",
                    help="comma-separated levels whose payload the current code regenerates")
    ap.add_argument("--quarantine", type=Path, default=None,
                    help="quarantine root (default: <artifacts>/../migrations/quarantine-<date>)")
    ap.add_argument("--allow-archive-only", action="store_true",
                    help="proceed even though the census reports archive-only nodes")
    args = ap.parse_args(argv)

    spec_path = args.spec or find_spec_file(Path.cwd())
    if spec_path is None:
        print("no migration table found; pass --spec (A14's table has not landed here)",
              file=sys.stderr)
        return 2
    spec = load_spec(Path(spec_path))
    # The shipped value row rides along unless the table already carries one for the same field.
    if not any(r.target == "done" and r.field == "gen_len" for r in spec.rows):
        spec = MigrationSpec(
            rows=spec.rows + (GEN_LEN_STAMP_ROW,),
            version=spec.version,
            source=spec.source,
            covers_levels=spec.covers_levels,
        )
    print(f"[spec] {spec.source}: {len(spec.rows)} rows over levels {sorted(spec.levels())}")

    try:
        visits = collect_visits(args.artifacts, pilot=args.pilot)
    except TraversalError as exc:
        # A STATED refusal under a reserved code, never a traceback and a bare exit 1: the walk this
        # plan is computed from could not read part of the tree it is a claim about.
        print(f"ABORT: the tree could not be walked: {exc}", file=sys.stderr)
        return 2
    reproduced, mismatches, unreadable = validate_addresses(visits, spec)
    repairs, divergences = partition_mismatches(mismatches)
    print(f"[validate] untouched addresses reproduced: {reproduced} ok, "
          f"{len(repairs)} SLUG-REPAIR, {len(divergences)} DIVERGENCE, {len(unreadable)} unreadable")
    for mm in repairs[:10]:
        print(f"  SLUG-REPAIR {mm.path}\n    on disk       {mm.on_disk}\n    live builder  {mm.recomputed}")
    for mm in divergences[:10]:
        print(f"  DIVERGENCE[{mm.zone}] {mm.path}\n    on disk    {mm.on_disk}\n"
              f"    recomputed {mm.recomputed}")
    if repairs:
        print(f"[validate] {len(repairs)} node(s) differ ONLY in the human-readable slug zone, with "
              "a byte-identical hash zone: the live hasher AGREES with the tree and the live slugger "
              "does not, so the directory NAME is the wrong one and renaming it is this run's repair "
              "(ledger: migrated-nodes-carry-a-stale-params-slug). These do not block --execute.")

    rebuild_levels = frozenset(x for x in args.rebuild_levels.split(",") if x)
    try:
        plan = build_plan(args.artifacts, spec, pilot=args.pilot, rebuild_levels=rebuild_levels)
    except TraversalError as exc:
        print(f"ABORT: the tree could not be walked: {exc}", file=sys.stderr)
        return 2
    census = run_census(visits, spec, plan)
    print(format_census(census))
    counts = plan.counts()
    print(f"[plan] {counts}")
    for path, why in plan.twin_dangles[:10]:
        print(f"  TWIN DANGLE {path}: {why}")

    stamped, stamps = apply_value_transforms(visits, spec, execute=False)
    print(f"[value] {stamped} nodes carry a done.json value transform")

    with Path(args.out).open("w", encoding="utf-8") as fh:
        for row in census.rows:
            fh.write(json.dumps({"kind": "census", **row.as_dict()}) + "\n")
        for action in plan.ordered():
            fh.write(json.dumps({
                "kind": "action",
                "path": str(action.visit.path),
                "level": action.visit.level,
                "outcome": action.outcome,
                "target": str(action.target_path),
                "rebuild": action.rebuild_payload,
                "fold_into": str(action.fold_into) if action.fold_into else None,
            }) + "\n")
        for path, applied in stamps:
            fh.write(json.dumps({"kind": "value", "path": str(path),
                                 "applied": list(applied)}) + "\n")

    if not args.execute:
        print(f"\n=== DRY-RUN === manifest: {args.out}")
        return 0

    if divergences:
        print(f"ABORT: the live HASHER disagrees with the tree on {len(divergences)} node(s) — the "
              "authoritative token/hash zone differs, so the config in the directory does not "
              "address the directory it sits in under this build. The plan was computed from a "
              "reading of the tree this build does not share; do not trust it. "
              f"(zones: {sorted({m.zone for m in divergences})})",
              file=sys.stderr)
        return 3
    if plan.twin_dangles:
        print("ABORT: a migrated node's function-False twin is outside the scope; migrating it "
              "would leave the twin reference dangling (TRANSITION.md 5.2 defect 4).",
              file=sys.stderr)
        return 4
    if census.archive_only() and not args.allow_archive_only:
        print("ABORT: the census reports archive-only nodes. Read the reasons above; re-run with "
              "--allow-archive-only once each one is intended.", file=sys.stderr)
        return 5

    quarantine = args.quarantine or quarantine_root(args.artifacts)
    try:
        report = apply_plan(plan, artifacts=args.artifacts, quarantine=quarantine,
                            execute=True, build_fn=_build_dataset)
    except MigrationAborted as exc:
        print(f"ABORTED MID-RUN: {exc}", file=sys.stderr)
        return 6
    # Re-walk BEFORE stamping: the plan just moved directories, so the pre-plan visit paths are
    # stale for every node under a renamed parent. Stamping through them would silently write
    # nothing (the exact class of no-op the value rows exist to end).
    #
    # The re-walk runs AFTER the mutation, so a directory that became unlistable during execution
    # must not be able to take the report with it: an uncaught raise here printed no
    # ``=== EXECUTED ===`` line at all, leaving the operator with a mutated tree and no statement of
    # what happened to it. The moves are reported first, and the stamping gap gets its own code.
    stamping_error = ""
    try:
        report.value_stamps = apply_value_transforms(
            collect_visits(args.artifacts, pilot=args.pilot), spec, execute=True
        )[0]
    except TraversalError as exc:
        stamping_error = str(exc)
    print(f"\n=== EXECUTED === {report.as_dict()}")
    print(f"quarantine (PROTECTED until the Stage-D exit gate): {quarantine}")
    print(f"manifest: {args.out}")
    if stamping_error:
        print(
            "ABORT: the plan was APPLIED (see the report above) but the post-move re-walk could "
            f"not read the tree: {stamping_error}. The moves stand; the done.json value rows are "
            "owed — fix the cause and re-run, which is a no-op for everything already settled.",
            file=sys.stderr,
        )
        return 7
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
