"""The manifest: the durable record, written BEFORE any mutation and appended AS each move lands.

The single most important property of this instrument is that after ANY interruption — a signal, an
ENOSPC, a node reboot mid-run — a human can read one file and know exactly which subtrees are where.
Everything in this module exists for that.

**Two record phases, and the order between them is the safety property.**

1. ``header`` + one ``planned`` record per row are written, flushed and **fsynced** while the tree is
   still untouched. A plan that never reached the disk cannot authorize a move.
2. Each ``moved`` record is appended, flushed and fsynced *after* its rename returns. So the
   manifest states what ACTUALLY HAPPENED, never what was intended: an interrupted run leaves a
   manifest whose ``moved`` set is exactly the set of subtrees now at the destination. Recording
   before the rename would produce the one document that is worse than none — a confident record of
   a move that did not happen, which a reverse run would then act on.

``reversed`` records are appended by the reverse mode in the same way, to the same file. The
manifest is APPEND-ONLY: no record is ever rewritten or removed, so the file is a log of the whole
life of the plan, and both execution and reversal are resumable by reading it back.

**fsync, not just flush.** ``flush`` moves bytes from Python's buffer to the OS; a power loss or a
node crash between the rename and the fsync would leave the metadata change durable and the record
of it not. The cost — one fsync per moved subtree — is invisible next to the rename of a node
directory, and buys the property the whole design is for.
"""
from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from cmt.instruments.relocate.plan import MODES, PlanRow, RelocationPlan

#: The manifest schema version. Bumped only when a record's MEANING changes; a reader that does not
#: recognize the version refuses rather than guessing.
MANIFEST_VERSION = 1

#: The run header — one per manifest, always the first line.
RECORD_HEADER = "header"
#: One per planned move, written before any mutation.
RECORD_PLANNED = "planned"
#: One per COMPLETED move, appended after the rename returns.
RECORD_MOVED = "moved"
#: One per COMPLETED reversal, appended after the reverse rename returns.
RECORD_REVERSED = "reversed"


class ManifestError(ValueError):
    """The manifest is absent, malformed, or of an unrecognized version."""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _fsync_file(handle: IO[str]) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def fsync_dir(path: Path) -> None:
    """fsync a DIRECTORY so a newly created manifest's directory entry is durable too.

    POSIX only — Windows cannot open a directory for reading, and the dev box this is authored on is
    Windows while the corpus it protects is on Linux. A best-effort no-op there is correct: the
    property is unavailable, not silently claimed."""
    if os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_plan_manifest(path: Path, plan: RelocationPlan) -> None:
    """Write header + every ``planned`` record, fsync, close. MUTATES NOTHING IN THE TREE.

    This is the whole of what a dry run does to the world: one file, outside the artifact tree,
    describing what an execution WOULD do.

    **It refuses to clobber a manifest that records a MUTATION.** The documented operator path is
    ``plan … --out plan.jsonl`` then ``reverse plan.jsonl``; re-running the first command after a
    completed run used to erase every ``moved`` record, at which point ``reverse`` restored 0 of N
    and the relocated subtrees were stranded at the destination with no record that they had ever
    moved. The reversal record is the ONLY thing that makes this instrument reversible, so a routine,
    documented command must not be able to destroy it in silence. Re-planning over a file that
    records nothing is still allowed — nothing has happened, so nothing is lost — and a file that is
    not a readable manifest is refused outright rather than overwritten."""
    if path.exists():
        _refuse_to_clobber(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {
        "record": RECORD_HEADER,
        "version": MANIFEST_VERSION,
        "generated_by": "cmt.instruments.relocate",
        "created": _now(),
        "mode": plan.mode,
        "artifacts": str(plan.artifacts),
        "destination": str(plan.destination),
        "census": plan.census_path,
        "census_digest": plan.census_digest,
        "planned": len(plan.rows),
    }
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(header, sort_keys=True) + "\n")
        for row in plan.rows:
            handle.write(json.dumps({"record": RECORD_PLANNED, **row.as_dict()}, sort_keys=True) + "\n")
        _fsync_file(handle)
    fsync_dir(path.parent)


def _refuse_to_clobber(path: Path) -> None:
    """Raise unless ``path`` is a manifest that records no mutation at all."""
    try:
        existing = read_manifest(path)
    except ManifestError as exc:
        raise ManifestError(
            f"{path}: already exists and is not a readable relocation manifest ({exc}). This "
            "instrument never overwrites a file it cannot account for — write the plan somewhere "
            "else."
        ) from exc
    if existing.moved or existing.undone:
        raise ManifestError(
            f"{path}: already records {len(existing.moved)} completed move(s) and "
            f"{len(existing.undone)} reversal(s). Overwriting it would destroy the ONLY record of "
            f"where those subtrees are — `reverse` would then restore 0 of {len(existing.moved)} "
            "and the data would be stranded at the destination. Reverse this manifest first, or "
            "plan to a different --out path."
        )
    # A record-free manifest is NOT the same as a mutation-free one: a run killed inside the crash
    # window — after a rename returned, before its fsynced record — leaves a manifest whose records
    # say "nothing happened" while a subtree is physically at the destination. This file's planned
    # rows are then the only mapping from that subtree back to the tree, so the disk is asked, not
    # the records — and the disk is asked FAIL-CLOSED: a source that is MISSING refuses the
    # overwrite whether or not the destination can be seen, because ``exists()`` answers False for
    # an unmounted volume exactly as it does for a genuinely absent path, and "the destination is
    # unreachable right now" was precisely the state in which the guard used to read a landed move
    # as nothing-happened and let the only record of it be erased. A probe that RAISES refuses
    # too: what cannot be verified cannot be overwritten.
    landed: list[int] = []
    for row in existing.rows:
        try:
            src_here = row.source(existing.artifacts).exists()
        except OSError as exc:
            raise ManifestError(
                f"{path}: row {row.index}'s source state could not be read "
                f"({type(exc).__name__}: {exc}) — refusing to overwrite a manifest whose rows "
                "cannot be verified against the disk."
            ) from exc
        if not src_here:
            landed.append(row.index)
    if landed:
        raise ManifestError(
            f"{path}: records no completed move, but row(s) {landed[:5]} have NO source in the "
            "live tree — either a rename LANDED and the process died before its record (the "
            "crash window), or the tree is not the one this plan describes (an unreachable "
            "artifacts or destination volume reads the same way). This file may be the only "
            "mapping from those subtrees back to the tree; overwriting it would strand them "
            "permanently. Resume the run (`run --execute` heals the record), reverse it, or "
            "plan to a different --out path."
        )


def open_for_append(path: Path) -> IO[str]:
    """Open an existing manifest for appending execution records, repairing a partial tail first.

    **The recovery path the module designs for used to be the path that destroyed the file.**
    :func:`read_manifest` deliberately tolerates a truncated FINAL line — "what an interruption
    mid-append looks like" — but an append lands ON that partial line, and the next read then sees an
    unparseable record that is no longer last and raises. The manifest, the only thing making the
    move reversible, became permanently unreadable by resuming. The corpus lives on CephFS, where a
    short write is a real failure mode, and it is the one this code claims to handle.

    So the tail is repaired before the handle is returned: at most ONE trailing record is dropped,
    and only when it is UNPARSEABLE — bytes that were never a complete record and never durable. A
    bad record anywhere else is left exactly as it is, for :func:`read_manifest` to refuse loudly;
    silently discarding the rest of a file would be the reverse of this module's job.

    **A missing final newline is not, by itself, evidence of an incomplete record.** Treating it as
    one — "the last line is a partial write, by construction" — made the repair DELETE a complete,
    parseable, durable record whenever the short write happened to land on a record boundary, which
    is one of the ways a short write lands. :func:`read_manifest` disagreed with it and counted that
    record, so the very next ``open_for_append`` (the documented resume, or a ``reverse``) erased the
    only record of a move that DID happen, and the reversal then reported success while leaving a
    single-copy subtree at the destination with nothing saying it had ever moved. So the final line
    is PARSED, and a valid one is kept and re-terminated: the two functions agree by construction.
    """
    if not path.exists():
        raise ManifestError(f"{path}: no manifest to append to — write the plan first")
    _repair_partial_tail(path)
    return path.open("a", encoding="utf-8", newline="\n")


def _is_record_line(line: bytes) -> bool:
    """Whether ``line`` is a COMPLETE record — exactly what :func:`read_manifest` can read back.

    The agreement between the repair and the reader is the whole safety property here, so the test
    is one predicate and both sides use it: a JSON OBJECT (the reader indexes records by key, so a
    bare array or scalar is not a record it can read either)."""
    try:
        return isinstance(json.loads(line.decode("utf-8")), dict)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False


def _repair_partial_tail(path: Path) -> int:
    """Make the tail appendable: drop a single UNPARSEABLE final record, or re-terminate a complete
    one that lost its newline. Returns the bytes dropped (0 when nothing was dropped)."""
    raw = path.read_bytes()
    if not raw:
        return 0
    lines = raw.split(b"\n")
    if lines[-1]:
        # No terminating newline. Parse it before judging it: a short write that ended exactly at a
        # record boundary leaves a COMPLETE record here, and dropping it destroys the durable record
        # of a move that happened.
        if _is_record_line(lines[-1]):
            with path.open("ab") as terminator:
                terminator.write(b"\n")
                terminator.flush()
                os.fsync(terminator.fileno())
            return 0
        drop = len(lines[-1])
    else:
        tail = lines[-2] if len(lines) > 1 else b""
        if not tail.strip():
            return 0
        if _is_record_line(tail):
            return 0
        drop = len(tail) + 1  # the record and its newline
    keep = len(raw) - drop
    with path.open("r+b") as handle:
        handle.truncate(keep)
        handle.flush()
        os.fsync(handle.fileno())
    return drop


def append_record(handle: IO[str], record: dict[str, Any]) -> None:
    """Append ONE record and make it durable before the caller proceeds."""
    handle.write(json.dumps({**record, "at": _now()}, sort_keys=True) + "\n")
    _fsync_file(handle)


@dataclass(frozen=True)
class Manifest:
    """A manifest read back: its header, its planned rows, and what has actually happened so far."""

    path: str
    header: dict[str, Any]
    rows: tuple[PlanRow, ...]
    #: row index -> the LATEST ``moved`` record for it. The record of FACT, not of intent.
    moved: dict[int, dict[str, Any]]
    #: row indices whose LATEST record is a ``reversed`` one — i.e. whose subtree is back in the live
    #: tree right now. Not "was ever reversed": a row that is moved, reversed, then moved again is
    #: at the destination, and a set that only ever grew would make it permanently un-reversible.
    undone: frozenset[int]

    @property
    def mode(self) -> str:
        return str(self.header["mode"])

    @property
    def artifacts(self) -> Path:
        return Path(str(self.header["artifacts"]))

    @property
    def destination(self) -> Path:
        return Path(str(self.header["destination"]))

    @property
    def census_digest(self) -> str:
        return str(self.header["census_digest"])

    def outstanding(self) -> tuple[PlanRow, ...]:
        """The rows whose subtree is NOT at the destination right now — the resume set.

        **A reversed row is outstanding again.** Filtering on ``moved`` alone ignored ``undone``,
        so after a ``reverse --execute`` every row still counted as done: ``run --execute`` was a
        silent no-op that printed ``=== EXECUTED ===``, ``already_done: N`` and exit 0 while the
        tree was never touched. The ``reverse -> inspect -> re-quarantine`` loop reversibility
        exists to enable was exactly the loop that failed, and its sibling :meth:`restorable` had
        honoured ``undone`` all along — the asymmetry was inside one class."""
        return tuple(
            row for row in self.rows
            if row.index not in self.moved or row.index in self.undone
        )

    def restorable(self) -> tuple[PlanRow, ...]:
        """The rows a reversal still owes, DEEPEST/LATEST FIRST.

        Reverse order is not cosmetic: the moves happened in a fixed order and undoing them in the
        opposite order is what keeps every intermediate state one an execution could also have
        produced."""
        by_index = {row.index: row for row in self.rows}
        return tuple(
            by_index[i]
            for i in sorted(self.moved, reverse=True)
            if i in by_index and i not in self.undone
        )

    def orphaned_moves(self) -> tuple[int, ...]:
        """Indices RECORDED AS MOVED for which the manifest holds no ``planned`` row.

        Both resume loops key off ``rows``, so such a record is dropped by ``restorable`` AND by
        ``outstanding`` — including the stranded-by-name pass that exists precisely to catch a
        subtree the reversal cannot restore. The observed result was ``reverse --execute``
        reporting ``reversed: 1`` at exit 0 with the second subtree still at the destination:
        the "reversal reports success while leaving a single-copy subtree stranded" outcome this
        module's own docstring names as the thing to avoid."""
        planned = {row.index for row in self.rows}
        return tuple(sorted(i for i in self.moved if i not in planned))


def _field(path: Path, lineno: int, kind: Any, record: dict[str, Any], key: str, cast: Any) -> Any:
    """Read ONE field of ONE record, defensively — the single reader every record class uses.

    A malformed manifest is a ``ManifestError`` the CLI turns into exit 2, never a raw
    KeyError/TypeError/ValueError/OverflowError escaping as a traceback at exit 1, the code the
    contract reserves for "a refusal fired. Nothing was moved" — which on a manifest that DOES
    record completed moves tells a driver script the opposite of the truth.

    **One reader, all classes, all arithmetic.** The first spelling of this guard covered the
    ``moved``/``reversed`` index and left ``planned`` — the record class every manifest has N of —
    reading ``int(record["index"])`` bare, and caught three exception types while ``json`` happily
    produces ``Infinity`` (``int(float('inf'))`` raises OverflowError, an ArithmeticError). Fixing
    the instance rather than the class is how the same defect arrived twice."""
    try:
        return cast(record[key])
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise ManifestError(
            f"{path}:{lineno}: a {kind!r} record without a usable {key!r} "
            f"({type(exc).__name__}: {exc}) — the manifest is malformed"
        ) from exc


def read_manifest(path: Path) -> Manifest:
    """Read a manifest back. Raises :class:`ManifestError` on anything it cannot read exactly."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ManifestError(f"{path}: unreadable manifest ({exc})") from exc

    header: dict[str, Any] | None = None
    rows: list[PlanRow] = []
    moved: dict[int, dict[str, Any]] = {}
    # The LATEST execution record per row index. A row can legitimately be moved, reversed and moved
    # again; only the last record says where its subtree is now.
    latest: dict[int, str] = {}
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            # A TRUNCATED final line is what an interruption mid-append looks like. It is not a
            # corrupt manifest: every record before it is intact and durable, and the move it was
            # describing either happened (and will be re-detected as already-done) or did not.
            if lineno == len(lines):
                break
            raise ManifestError(f"{path}:{lineno}: unparseable record ({exc})") from exc
        if not isinstance(record, dict):
            # Parses as JSON but is not a record. Refused rather than skipped, and refused rather
            # than left to raise ``AttributeError`` two lines down: the repair's own
            # complete-record test (:func:`_is_record_line`) is this same predicate, so what one
            # keeps is exactly what the other can read.
            raise ManifestError(f"{path}:{lineno}: record is not a JSON object")
        kind = record.get("record")
        if kind == RECORD_HEADER:
            if int(record.get("version", -1)) != MANIFEST_VERSION:
                raise ManifestError(
                    f"{path}: manifest version {record.get('version')!r}, this build reads "
                    f"{MANIFEST_VERSION} — refusing to interpret records it may not understand"
                )
            mode = str(record.get("mode", ""))
            if mode not in MODES:
                # The header is hostile-editable and its ``mode`` reaches a FILENAME (the
                # destination replica's). A forged 'x/../../../elsewhere' wrote a file outside
                # the destination root, silently — and ``reverse`` never runs the audit whose
                # MODE_UNKNOWN violation would otherwise catch it. Refused at the reader, so
                # every consumer inherits the check.
                raise ManifestError(
                    f"{path}: header mode {mode!r} is not one of {list(MODES)} — a manifest "
                    "naming a mode this build does not implement is not interpretable, and the "
                    "mode reaches a path component"
                )
            header = record
        elif kind == RECORD_PLANNED:
            rows.append(PlanRow(
                index=_field(path, lineno, kind, record, "index", int),
                src_rel=_field(path, lineno, kind, record, "src", str),
                dest_rel=_field(path, lineno, kind, record, "dest", str),
                name=str(record.get("name", "")),
                level=str(record.get("level", "")),
                a123=str(record.get("a123", "")),
                reasons=tuple(str(r) for r in (record.get("reasons") or ())),
            ))
        elif kind in (RECORD_MOVED, RECORD_REVERSED):
            index = _field(path, lineno, kind, record, "index", int)
            if kind == RECORD_MOVED:
                moved[index] = record
            latest[index] = str(kind)
    if header is None:
        raise ManifestError(f"{path}: no header record — this is not a relocation manifest")
    return Manifest(
        path=str(path),
        header=header,
        rows=tuple(sorted(rows, key=lambda r: r.index)),
        moved=moved,
        undone=frozenset(i for i, kind in latest.items() if kind == RECORD_REVERSED),
    )
