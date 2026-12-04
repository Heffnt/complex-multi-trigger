"""The mutating half: rename whole node subtrees, record each one as it lands, and undo on demand.

**There is no delete path in this module.** Not a guarded one, not a ``--force`` one: the vocabulary
of mutation here is ``os.rename`` and ``mkdir``, and that is the entire list. The corpus this runs
against is, for all but a verified handful of function dirs, the ONLY COPY IN EXISTENCE, so the
instrument is built so that the worst outcome of any bug is a subtree in the wrong place — never a
subtree that is gone.

Four properties, and each is a line of code you can point at:

**``os.rename``, never ``shutil.move``.** ``shutil.move`` catches ``EXDEV`` and falls back to
copy-then-delete; ``os.rename`` raises it. Using the primitive that CANNOT silently become a delete
means a cross-device destination fails loudly at the first move instead of quietly rewriting the
corpus a file at a time. The audit refuses the whole run before that point anyway
(:data:`~cmt.instruments.relocate.audit.CROSS_DEVICE`), so the rename is the second of two
independent guards, not the only one.

**Audit, then mutate — every time.** :func:`execute_relocation` re-runs the audit itself and raises
on any violation. It does not accept "the operator audited it earlier" as an argument, because the
tree can change between the two moments and the plan is a claim about the tree.

**Record after the fact, never before.** The ``moved`` record for a row is appended only once its
rename has RETURNED. An interrupted run therefore leaves a manifest whose ``moved`` set is exactly
what is at the destination — the document a human needs at 3am. Recording first would produce the
one artifact worse than none: a confident record of a move that never happened, which the reverse
mode would then act on.

**Resumable by reading the record.** A resumed run skips the rows the manifest already records as
moved, and HEALS the rows that landed but were interrupted before their record did (source gone,
destination present) by writing the record they are owed. Re-running a finished plan is a no-op.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree
from cmt.instruments.relocate import plan as planning
from cmt.instruments.relocate.audit import AuditReport, audit_plan
from cmt.instruments.relocate.manifest import (
    RECORD_MOVED,
    RECORD_REVERSED,
    Manifest,
    append_record,
    fsync_dir,
    open_for_append,
    read_manifest,
)
from cmt.instruments.tree_migration.execute import protect_quarantine


class RelocationRefused(RuntimeError):
    """The run was refused BEFORE any mutation. The tree is exactly as it was."""


class RelocationAborted(RuntimeError):
    """A move failed mid-run. The manifest records every move that completed; nothing is lost."""


@dataclass
class RelocationReport:
    mode: str
    executed: bool = False
    planned: int = 0
    moved: int = 0
    healed: int = 0
    already_done: int = 0
    reversed_: int = 0
    manifest: str = ""
    destination: str = ""
    audit: AuditReport | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "executed": self.executed,
            "planned": self.planned,
            "moved": self.moved,
            "healed": self.healed,
            "already_done": self.already_done,
            "reversed": self.reversed_,
            "manifest": self.manifest,
            "destination": self.destination,
        }


#: The manifest replica the destination root carries. A REPLICA, never the authority — the live
#: manifest stays where the operator wrote it — but that file is the ONLY mapping from the moved
#: subtrees back to the tree, and a destination that does not carry a copy is one lost file away
#: from being an un-restorable orphan pile. The replica is a byte copy, so ``read_manifest`` reads
#: it — and a run can be pointed at it AS its authority, which is the documented recovery when the
#: manifest is lost. It carries the PLANNED rows (the mapping) and is written ONCE, so it does NOT
#: track execution records: after a normal run it records no moves, and ``reverse`` pointed at it
#: aborts loudly restoring 0 of N until a forward ``run --execute`` heals the records into it.
#:
#: **The name carries the PLAN's identity** — mode, census pin, and a digest of the planned rows —
#: because destination roots are SHARED: two same-day operations (or two MODES over one census)
#: land in one root, and a name pinned on the census alone made the second operation silently
#: clobber the first one's only destination-side record. One plan ⇒ one replica file; a different
#: plan ⇒ its own.
DESTINATION_MANIFEST_REPLICA_PATTERN = "RELOCATION-MANIFEST.{mode}.{census}.{rows}.replica.jsonl"


def destination_replica_name(manifest: Manifest) -> str:
    """The replica's filename for THIS plan — mode + census pin + planned-rows digest."""
    import hashlib

    rows_pin = hashlib.sha256(
        "\n".join(row.src_rel for row in manifest.rows).encode("utf-8")
    ).hexdigest()[:12]
    return DESTINATION_MANIFEST_REPLICA_PATTERN.format(
        mode=manifest.mode, census=manifest.census_digest[:12], rows=rows_pin
    )


def replicate_manifest(manifest_path: Path, destination: Path, manifest: Manifest) -> Path | None:
    """Write the plan's manifest into the destination root ONCE — never overwritten, never read
    back for a decision.

    **What this is for.** The manifest is the only mapping from the moved subtrees back to the
    tree; a destination that carries no copy is one lost file away from an orphan pile. The
    PLANNED rows are that mapping, and they are identical for every run of one plan (the replica's
    name pins mode + census + rows), so a single write at the start of the first run carries the
    whole value.

    **Why it does nothing else, deliberately.** This file grew a staleness verdict, an
    append-only prefix guard, an emptiness check and an end-of-run refresh — and four consecutive
    adversarial rounds found BLOCKING defects in that machinery and nowhere else in the mover:
    a byte comparison that refused honest re-plans, a newline count that admitted a different
    manifest of equal length, an empty file that read as extendable, a NUL-filled file that read
    as empty, a parse that raised five uncaught exception classes out of a reversal that had
    already restored everything, and a refresh in a ``finally`` that masked the abort it was
    supposed to leave intact. Every one of those was damage to, or a false verdict about, THE
    REPLICA — an accessory this instrument's safety never rested on. The real guards are
    elsewhere and they held every round: no delete path, same-device rename, audit-then-mutate,
    the membership and liveness gates, and record-after-the-fact.

    So the accessory is now the simplest thing that delivers its own purpose: write it if it is
    absent, leave it alone if it is present. No comparison can be wrong, no refresh can mask an
    exception, and a run pointed at the replica AS its authority (the documented recovery from a
    lost manifest) is safe by construction — the file exists, so nothing is written to it.

    Returns the replica path, or ``None`` when one was already there."""
    replica = destination / destination_replica_name(manifest)
    if replica.exists():
        return None
    tmp = destination / (replica.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(manifest_path.read_bytes())
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, replica)
    fsync_dir(destination)
    return replica


def rename_node(src: Path, dest: Path) -> None:
    """Move ONE whole node subtree. The only mutation primitive this instrument owns.

    ``os.rename`` and nothing else: it is atomic within a filesystem and it REFUSES across one,
    which is precisely the failure mode that must not be papered over. The destination's parent
    chain is created first — those are pass-through shells that carry no ``config.json``, so nothing
    addresses them and no node is minted by making them."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.rename(src, dest)


def protect_destination(mode: str, root: Path) -> Path:
    """Create the destination root and stamp it with the condition that releases it.

    Routed through the ``tree_migration`` quarantine's own protection marker rather than a second
    marker file: the prior-art quarantine at ``cmt-output/migrations/quarantine-2026-07-30`` and
    anything this instrument produces must be recognizable to the SAME predicate
    (``quarantine_is_protected``), or a later reclaim step will read one of them as unprotected."""
    gate = (
        planning.RELOCATION_RELEASE_GATE if mode == planning.MODE_RELOCATE else None
    )
    note = f"written by cmt.instruments.relocate ({mode})"
    return protect_quarantine(root, note=note, release_gate=gate)


def execute_relocation(
    manifest_path: Path,
    census_path: Path,
    *,
    execute: bool = False,
    sweeps_dir: Path | None = None,
) -> RelocationReport:
    """Audit, then (only with ``execute=True``) perform the outstanding moves.

    Dry run is the default and mutates NOTHING: it reads the manifest, reads the census, runs the
    audit and returns. The destination root is not created, no marker is written, no rename is
    attempted. ``sweeps_dir`` reaches the audit's a123 provenance check; ``None`` means this
    checkout's own ``sweeps/``."""
    manifest = read_manifest(manifest_path)
    census = planning.load_census(census_path)
    report = _audited_report(manifest, census, sweeps_dir=sweeps_dir)
    if not execute:
        return report

    destination = manifest.destination
    protect_destination(manifest.mode, destination)
    # BEFORE the first rename: the destination carries the mapping from the moved subtrees back
    # to the tree from the moment it can hold data. Written ONCE (see replicate_manifest) — a
    # destination that cannot hold it refuses the run HERE, with nothing moved.
    try:
        replicate_manifest(manifest_path, destination, manifest)
    except OSError as exc:
        raise RelocationRefused(
            f"the destination {destination} cannot hold its manifest replica "
            f"({type(exc).__name__}: {exc}) — a destination without its restore record is "
            "one lost file away from an orphan pile. Nothing was moved."
        ) from exc
    handle = open_for_append(manifest_path)
    try:
        for row in manifest.outstanding():
            src = row.source(manifest.artifacts)
            dest = row.target(destination)
            try:
                landed_without_record = not src.exists() and dest.exists()
            except OSError as exc:
                raise RelocationAborted(
                    f"row {row.index}: state unreadable ({type(exc).__name__}: {exc}). Every "
                    f"move recorded in {manifest_path} completed; nothing was deleted."
                ) from exc
            if landed_without_record:
                # Landed, but the run died between the rename and its record. The move is a FACT;
                # the manifest is what is behind, so bring it forward.
                _record_or_abort(handle, row, src, dest, manifest_path, healed=True)
                report.healed += 1
                continue
            # The audit swept moments ago; this is the same question re-asked of THIS row at the
            # last instant before its rename, because a fleet restarted mid-run claims nodes the
            # audit already passed. Asked of the WHOLE SUBTREE, not the row root: a relocate row
            # is a dataset+ dir, and the nodes a worker actually holds for hours are the
            # training+ nodes UNDER it — a root-only stat was blind to every one of them. And
            # asked of the FILESYSTEM, not the census: a claim can sit on a directory no census
            # row describes (an unregistered-level dir, an unaddressable legacy name). Renaming a
            # node a worker is writing into corrupts in the direction no reader can detect: the
            # worker mkdirs the directory it lost and lands done.json over a payload that is gone.
            try:
                claimed = tree.first_live_claim_under(src)
            except OSError as exc:
                raise RelocationAborted(
                    f"row {row.index}: liveness under {src} could not be established "
                    f"({type(exc).__name__}: {exc}) — a subtree that cannot be fully swept "
                    f"cannot be certified claim-free, and unanswerable never reads as 'nobody "
                    f"is writing'. Every move recorded in {manifest_path} completed; nothing "
                    "was deleted."
                ) from exc
            if claimed is not None:
                raise RelocationAborted(
                    f"row {row.index}: {claimed} has a LIVE build claim (.lock/ with a fresh "
                    f"heartbeat) — a worker is writing into this row's subtree right now. Every "
                    f"move recorded in {manifest_path} completed; nothing was deleted. Drain the "
                    "fleet, re-census, and re-run."
                )
            try:
                rename_node(src, dest)
            except OSError as exc:
                raise RelocationAborted(
                    f"move failed at row {row.index} ({src} -> {dest}): {type(exc).__name__}: "
                    f"{exc}. Every move recorded in {manifest_path} completed; nothing was deleted. "
                    "Re-run to resume once the cause is fixed."
                ) from exc
            # AFTER the rename returns, never before: the manifest states what HAPPENED.
            _record_or_abort(handle, row, src, dest, manifest_path)
            report.moved += 1
    finally:
        # ``close()`` FLUSHES, so on a full disk it re-raises the very ENOSPC that produced the
        # in-flight RelocationAborted — replacing the exception carrying the operator's recovery
        # guidance with a raw OSError that escapes the CLI's exit contract, after a rename has
        # landed. The record is already fsynced per row, so a close failure here costs nothing
        # that is not already durable.
        try:
            handle.close()
        except OSError as exc:
            print(
                f"WARNING: closing {manifest_path} failed ({type(exc).__name__}: {exc}); every "
                "record it reports was fsynced as it was written.",
                file=sys.stderr,
            )
    report.executed = True
    return report


def _record_or_abort(
    handle: Any,
    row: planning.PlanRow,
    src: Path,
    dest: Path,
    manifest_path: Path,
    *,
    healed: bool = False,
) -> None:
    """Append the record, turning an I/O failure into the CONTRACT's abort.

    The rename has already landed when this runs, so an ENOSPC on the record append — the
    likeliest failure this instrument will ever meet on a full destination — is a mid-run abort
    (exit 3, "the manifest is accurate; re-run to resume"), never a raw OSError escaping as exit
    1, the code the contract reserves for "a refusal fired. Nothing was moved"."""
    try:
        _record_move(handle, row, src, dest, healed=healed)
    except OSError as exc:
        raise RelocationAborted(
            f"row {row.index}: the move to {dest} COMPLETED but its record could not be written "
            f"({type(exc).__name__}: {exc}). The subtree is at the destination and "
            f"{manifest_path} does not yet say so — resume the run once the cause is fixed and "
            "the record is healed. Nothing was deleted."
        ) from exc


def _record_move(
    handle: Any, row: planning.PlanRow, src: Path, dest: Path, *, healed: bool = False
) -> None:
    """Append the ``moved`` record for one row. Called only once the move is a fact."""
    record: dict[str, Any] = {
        "record": RECORD_MOVED,
        "index": row.index,
        "src": row.src_rel,
        "dest": row.dest_rel,
        "abs_src": str(src),
        "abs_dest": str(dest),
    }
    if healed:
        record["healed"] = True
    append_record(handle, record)


def _audited_report(
    manifest: Manifest,
    census: planning.CensusReport,
    *,
    sweeps_dir: Path | None = None,
) -> RelocationReport:
    """Run the audit and refuse on any violation. The permission gate, held by the audit itself."""
    audit = audit_plan(manifest, census, sweeps_dir=sweeps_dir)
    report = RelocationReport(
        mode=manifest.mode,
        planned=len(manifest.rows),
        # Derived from the resume set, not from ``moved``: a row that was moved and then REVERSED is
        # outstanding again, and counting it as already-done is what let a post-reversal run report
        # a successful execution while moving nothing.
        already_done=len(manifest.rows) - len(manifest.outstanding()),
        manifest=manifest.path,
        destination=str(manifest.destination),
        audit=audit,
    )
    if audit.violations:
        raise RelocationRefused(
            f"the plan audit found {len(audit.violations)} violation(s) — nothing was moved. "
            f"Reasons: {audit.counts()}"
        )
    return report


def reverse_relocation(manifest_path: Path, *, execute: bool = False) -> RelocationReport:
    """Move everything the manifest RECORDS AS MOVED back where it came from.

    Reads the record of fact, not the plan: a row that was planned and never moved has nothing to
    undo. Each restoration is verified before it is attempted — the destination must be present and
    the source must be absent — so a reversal cannot overwrite a source that has since come back,
    and cannot invent one from a destination that is not there.

    The reversal appends its own ``reversed`` records to the same manifest, which keeps the file the
    complete history of the plan and makes a re-run of the reversal a no-op rather than a second
    attempt at moves already undone.

    **It HEALS its own interruption, exactly as the forward pass does.** A reversal killed between a
    rename and its ``reversed`` record leaves that row's source present and its destination gone —
    the restoration is a FACT the manifest has not caught up with. Read as a refusal, that one row
    made the pre-flight reject the WHOLE reversal forever: every other row stayed stranded at the
    destination with the instrument's only undo mechanism permanently jammed, while the dry run kept
    reporting a number of restorable moves that could never be reached. Resumability was claimed as
    a global property and held only for the forward pass; the asymmetry was the bug.

    **One bad row never jams the others.** The first shape of that jam was the heal asymmetry
    above; the second was every OTHER abnormal row — a source a live worker recreated, a rename
    that landed inside the crash window with no record, a forged record — each of which used to
    refuse the WHOLE reversal before restoring anything, forever. The clean rows are now verified,
    restored and recorded per row; every row that cannot be restored is collected and raised BY
    NAME at the end (``RelocationRefused`` from a dry run, ``RelocationAborted`` after an execute
    that did the clean rows' work). Loud is preserved; the wedge is not.

    **A record is not a licence.** Reverse renames straight off the manifest, and the manifest is
    an editable file — a forged row once renamed the destination's own replica FILE into the live
    tree as a fake node. So each restorable row is validated the way the forward audit validates a
    plan row (a whole mirrored node-named subtree inside the tree, and the thing at the
    destination is a DIRECTORY), and the source is re-checked at the last instant before the
    rename: a live worker recreates vanished sources (the build loop mkdirs before it writes), and
    on POSIX ``os.rename`` onto an empty directory SUCCEEDS — destroying the worker's fresh dir."""
    manifest = read_manifest(manifest_path)
    report = RelocationReport(
        mode=manifest.mode,
        planned=len(manifest.rows),
        already_done=len(manifest.undone),
        manifest=manifest.path,
        destination=str(manifest.destination),
    )
    stranded: list[str] = []
    if not manifest.artifacts.is_dir():
        # The header's ``artifacts`` root reaches an entire path root and reverse takes no census,
        # so it has no CENSUS_ROOT_MISMATCH to lean on. Existence is the one check available
        # without new machinery, and it catches the case the audit's own threat model names — a
        # manifest "carried over from a different tree" or host, whose root is simply not here.
        # A root that DOES exist is trusted: recorded as a known residual, not papered over.
        raise RelocationRefused(
            f"the manifest's artifacts root {manifest.artifacts} is not a directory on this host "
            "— this manifest was written for another tree, and restoring into a path nobody is "
            "looking at would report success while putting the corpus somewhere else. Nothing "
            "was moved."
        )
    for index in manifest.orphaned_moves():
        stranded.append(
            f"row {index}: RECORDED AS MOVED but the manifest holds no planned row for it — its "
            "subtree cannot be located for restoration and both resume loops would drop it "
            "silently. Recover the planned record (the destination's replica carries it) before "
            "reversing"
        )

    # A rename that landed inside the crash window has no ``moved`` record. A reversal that read
    # only the records would restore everything it knows of and report success while this subtree
    # stays stranded — so it is surfaced BY NAME. It does not jam the clean rows (the previous
    # whole-reversal refusal wedged the undo path forever whenever the forward resume was also
    # impossible, e.g. the census file lost in the same crash).
    for row in manifest.outstanding():
        try:
            if (not row.source(manifest.artifacts).exists()
                    and row.target(manifest.destination).exists()):
                stranded.append(
                    f"row {row.index}: at the destination with no 'moved' record (the crash "
                    "window) — resume the forward run (`run --execute` heals the record under "
                    "the audit's evidence gates), then reverse"
                )
        except OSError as exc:
            stranded.append(f"row {row.index}: state unreadable ({type(exc).__name__}: {exc})")

    to_restore: list[planning.PlanRow] = []
    to_heal: list[planning.PlanRow] = []
    for row in manifest.restorable():
        problems: list[str] = []
        if row.dest_rel != row.src_rel:
            problems.append("destination does not mirror source")
        if row.src_rel.startswith("/") or ".." in row.src_rel.split("/"):
            problems.append("source escapes the tree")
        if not planning.is_node_name(row.src_rel.rsplit("/", 1)[-1]):
            problems.append(f"{row.src_rel.rsplit('/', 1)[-1]!r} is not a node directory name")
        if problems:
            stranded.append(
                f"row {row.index}: record is not a restorable node row ({'; '.join(problems)}) — "
                "the manifest was edited or forged; nothing was moved for it"
            )
            continue
        src = row.source(manifest.artifacts)
        dest = row.target(manifest.destination)
        try:
            src_here, dest_here = src.exists(), dest.exists()
            dest_is_dir = dest.is_dir() if dest_here else False
        except OSError as exc:
            stranded.append(f"row {row.index}: state unreadable ({type(exc).__name__}: {exc})")
            continue
        if src_here and not dest_here:
            # Restored, but the run died between the rename and its record. Owed a record, not a
            # refusal — and REFUSING it is what jammed every other row.
            to_heal.append(row)
            continue
        if src_here or not dest_here:
            stranded.append(
                f"row {row.index}: expected the subtree at {dest} and nothing at {src}, found "
                f"dest_present={dest_here} src_present={src_here} — a live worker may have "
                "recreated the source; nothing was moved for this row"
            )
            continue
        if not dest_is_dir:
            stranded.append(
                f"row {row.index}: {dest} is not a directory — not the node subtree the record "
                "describes; nothing was moved for it"
            )
            continue
        to_restore.append(row)

    if not execute:
        report.reversed_ = 0
        report.healed = len(to_heal)
        if stranded:
            raise RelocationRefused(
                "the reversal cannot restore every row: " + " | ".join(stranded) + ". "
                f"{len(to_restore)} row(s) verify clean and will be restored by --execute, and "
                f"{len(to_heal)} row(s) are already restored but OWED a record --execute will "
                "write; the rows above stay put and stay recorded. Nothing was moved."
            )
        return report

    handle = open_for_append(manifest_path)
    try:
        for row in to_heal:
            _record_reversal_or_abort(handle, row, manifest, manifest_path, healed=True)
            report.healed += 1
        for row in to_restore:
            src = row.source(manifest.artifacts)
            dest = row.target(manifest.destination)
            try:
                src_back = src.exists()
            except OSError as exc:
                stranded.append(
                    f"row {row.index}: source unreadable at the last instant "
                    f"({type(exc).__name__}: {exc}); nothing was moved for this row"
                )
                continue
            if src_back:
                stranded.append(
                    f"row {row.index}: {src} reappeared between verification and restore — a "
                    "live worker is rebuilding it; nothing was moved for this row"
                )
                continue
            try:
                rename_node(dest, src)
            except OSError as exc:
                raise RelocationAborted(
                    f"reversal failed at row {row.index} ({dest} -> {src}): "
                    f"{type(exc).__name__}: {exc}. Every reversal recorded in {manifest_path} "
                    "completed; nothing was deleted."
                ) from exc
            _record_reversal_or_abort(handle, row, manifest, manifest_path)
            report.reversed_ += 1
    finally:
        try:
            handle.close()
        except OSError as exc:
            print(
                f"WARNING: closing {manifest_path} failed ({type(exc).__name__}: {exc}); every "
                "record it reports was fsynced as it was written.",
                file=sys.stderr,
            )
    report.executed = True
    if stranded:
        raise RelocationAborted(
            f"reversal restored {report.reversed_} row(s) and healed {report.healed}, but could "
            "NOT restore: " + " | ".join(stranded) + f". Every reversal recorded in "
            f"{manifest_path} completed; nothing was deleted."
        )
    return report


def _record_reversal_or_abort(
    handle: Any,
    row: planning.PlanRow,
    manifest: Manifest,
    manifest_path: Path,
    *,
    healed: bool = False,
) -> None:
    """Append the reversal record, turning an I/O failure into the CONTRACT's abort.

    The forward path got this guard first; the reverse path kept a bare append, so an ENOSPC
    after a restoration had physically landed escaped as a raw OSError at exit 1 — "a refusal
    fired. Nothing was moved" — taking the stranded list and the recovery guidance with it. The
    same failure, on the other half of the same instrument."""
    try:
        _record_reversal(handle, row, manifest, healed=healed)
    except OSError as exc:
        raise RelocationAborted(
            f"row {row.index}: the restoration COMPLETED but its record could not be written "
            f"({type(exc).__name__}: {exc}). The subtree is back in the live tree and "
            f"{manifest_path} does not yet say so — re-run the reversal once the cause is fixed "
            "and the record is healed. Nothing was deleted."
        ) from exc


def _record_reversal(
    handle: Any, row: planning.PlanRow, manifest: Manifest, *, healed: bool = False
) -> None:
    """Append the ``reversed`` record for one row. Called only once the restoration is a fact."""
    record: dict[str, Any] = {
        "record": RECORD_REVERSED,
        "index": row.index,
        "src": row.src_rel,
        "dest": row.dest_rel,
        "abs_src": str(row.source(manifest.artifacts)),
        "abs_dest": str(row.target(manifest.destination)),
    }
    if healed:
        record["healed"] = True
    append_record(handle, record)
