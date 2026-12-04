"""The mutating half: ordering-safe rebuild, epoch-granularity fold, protected quarantine.

Asymmetric safety, kept from the predecessor (TRANSITION.md §5.2): REGENERABLE data (a dataset's
samples) is overwritten in place because it is reproducible; NON-REGENERABLE data (trained weights,
scored results) is MOVED to a dated quarantine and never deleted.

Three of the four defects §5.2 requires fixing live in this module.

**Defect 1 — the data-loss ordering bug.** ``scripts/migrate_output_tree.py:125-144`` did
``rmtree(dst)`` then ``rename(src, dst)`` PER SPLIT, replaced ``done.json`` only AFTER the loop, and
wrapped the whole thing in a ``finally`` that ``rmtree``s the temp build. An ENOSPC on a later split
therefore destroyed ``test/`` *and* its replacement — while the stale ``done.json`` kept
``tree.is_done`` True (``artifact_tree/tree.py:132-134``, consumed by ``sweep/runner.py``), so the
frontier read a GUTTED node as complete and never rebuilt it. :func:`rebuild_node_payload` inverts
the order: build into tmp, verify the rebuild produced a marker, delete ``done.json`` FIRST, swap the
splits, write ``done.json`` LAST — and on failure it LEAVES the temp build in place rather than
deleting the only copy of the replacement. The invariant is: at every instant the node is either
intact or unambiguously INCOMPLETE, never silently "done".

The same defect's second half is the driver: the predecessor caught per-group ``Exception`` and
continued (``:258-260``). :func:`apply_plan` raises :class:`MigrationAborted` instead — a mid-node
mutation failure means the tree is in a state the plan no longer describes, so continuing would
compound it.

**Defect 3 — MERGE folded at the wrong granularity.** The predecessor skipped a colliding
``training+…`` directory WHOLESALE and stage-deleted it (``:177-183``), so a source holding
``epoch-1..5`` under an address the keeper already held with ``epoch-1..2`` lost THREE EPOCHS to
quarantine — contradicting §5.3's "keep all epochs". :func:`fold_into` recurses: it folds every child
the keeper does not already have, at ANY depth, so unique epochs (and unique interp/defense nodes
INSIDE a shared epoch) survive. Only genuine duplicates remain behind, and those go to quarantine.

**The quarantine is protected.** §5.2: "protect the quarantine directory until the Phase 4 exit gate
passes." :func:`protect_quarantine` writes a marker naming the gate; :func:`quarantine_node` NEVER
clobbers an existing quarantined path (the predecessor's ``stage_delete`` ``rmtree``d a colliding
destination — so a second run destroyed the first run's evidence, which is the one thing a
reversible quarantine exists to prevent).
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from cmt.artifact_tree import tree

from cmt.instruments.tree_migration.plan import MERGE, NOOP, MigrationPlan, NodeAction
from cmt.instruments.tree_migration.spec import MigrationSpec
from cmt.instruments.tree_migration.traverse import DATASET_PAYLOAD_SUBDIRS, NodeVisit

# The marker file that makes the quarantine's protection MECHANICAL rather than a note in a runbook.
QUARANTINE_MARKER = ".migration-quarantine-protected"

# The condition that releases it. Named in the marker so a later reader does not have to find the
# plan document to learn when the directory may be reclaimed.
QUARANTINE_RELEASE_GATE = (
    "the Stage-D exit gate (TRANSITION.md 5.2): released only after the equivalence verifier and "
    "the sample-validation-by-outcome retrain (5.3 safeguard 3) both pass"
)

# The temp-build suffix a failed rebuild leaves behind ON PURPOSE (see the module docstring).
REBUILD_TMP_SUFFIX = ".rebuild_tmp"


class MigrationAborted(RuntimeError):
    """A mutation failed mid-node. The run stops; it never continues past a partial mutation."""


# --------------------------------------------------------------------------------------------------
# Quarantine
# --------------------------------------------------------------------------------------------------


def quarantine_root(artifacts: Path, stamp: str | None = None) -> Path:
    """``<artifacts>/../migrations/quarantine-<stamp>`` — a SIBLING of the artifact tree.

    Deliberately outside ``artifacts/`` so a re-run's traversal cannot walk back into quarantined
    nodes and try to migrate them a second time."""
    stamp = stamp or datetime.date.today().isoformat()
    return artifacts.parent / "migrations" / f"quarantine-{stamp}"


def protect_quarantine(root: Path, note: str = "", release_gate: str | None = None) -> Path:
    """Create the quarantine and stamp it with its release condition. Idempotent.

    ``release_gate`` overrides :data:`QUARANTINE_RELEASE_GATE` for a holding root whose release
    condition is genuinely a different one — the relocation roots ``cmt.instruments.relocate``
    writes are the case: they hold nodes that are perfectly healthy and merely out of scope, so the
    Stage-D equivalence gate says nothing about when they may be reclaimed. The MARKER FILE stays
    the same name either way, which is the point of routing both through here: one predicate
    (:func:`quarantine_is_protected`) recognizes every holding root this tree produces, and a later
    reclaim step cannot read one of them as unprotected merely because a second mechanism wrote
    it."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / QUARANTINE_MARKER
    if not marker.exists():
        tree.atomic_write_json(
            marker,
            {
                "protected": True,
                "release_gate": release_gate or QUARANTINE_RELEASE_GATE,
                "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "note": note,
            },
        )
    return root


def quarantine_is_protected(root: Path) -> bool:
    """Whether ``root`` still carries its protection marker — the predicate a reclaim step checks
    before deleting anything (and which the Stage-D exit gate clears by removing the marker)."""
    return (root / QUARANTINE_MARKER).exists()


def _non_clobbering(dest: Path) -> Path:
    """A free path at ``dest``. NEVER overwrite quarantined data: a second run's collision must not
    destroy the first run's evidence (the predecessor's ``stage_delete`` ``rmtree``d it)."""
    if not dest.exists():
        return dest
    for n in range(1, 10_000):
        candidate = dest.parent / f"{dest.name}.dup{n}"
        if not candidate.exists():
            return candidate
    raise MigrationAborted(f"cannot find a free quarantine slot beside {dest}")


def quarantine_node(path: Path, artifacts: Path, root: Path) -> Path:
    """MOVE ``path`` under the quarantine, preserving its path relative to the artifact tree."""
    protect_quarantine(root)
    dest = _non_clobbering(root / path.relative_to(artifacts))
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.rename(path, dest)
    return dest


# --------------------------------------------------------------------------------------------------
# Defect 1: the ordering-safe payload rebuild
# --------------------------------------------------------------------------------------------------


def rebuild_node_payload(
    node_dir: Path,
    build_fn: Callable[[Path], None],
    *,
    payload_subdirs: tuple[str, ...] = DATASET_PAYLOAD_SUBDIRS,
) -> None:
    """Regenerate ``node_dir``'s payload to current-code bytes, ordering-safely.

    Order (the defect-1 inversion): build into a sibling temp dir -> require the build to have
    produced ``done.json`` -> DELETE the node's ``done.json`` -> swap each split -> write
    ``done.json`` LAST. A failure at any point past the delete leaves the node without a completion
    marker, so ``tree.is_done`` is False and the frontier rebuilds it; a failure before the delete
    leaves the node untouched. There is no instant at which a gutted node reads as complete.

    On failure the temp build is LEFT ON DISK (no ``finally: rmtree``): after the delete it may hold
    the only copy of a split that was already swapped away."""
    tmp = node_dir.parent / (node_dir.name + REBUILD_TMP_SUFFIX)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    build_fn(tmp)
    done_src = tmp / "done.json"
    if not done_src.exists():
        # Refuse to open the destructive window at all: a build that wrote no completion marker
        # cannot restore one, so proceeding would strand the node INCOMPLETE for no benefit.
        raise MigrationAborted(
            f"rebuild of {node_dir} produced no done.json in {tmp}; refusing to touch the node"
        )

    done_dst = node_dir / "done.json"
    if done_dst.exists():
        done_dst.unlink()  # FIRST: the node is now unambiguously INCOMPLETE
    for sub in payload_subdirs:
        src = tmp / sub
        if not src.exists():
            continue
        dst = node_dir / sub
        if dst.exists():
            shutil.rmtree(dst)
        os.rename(src, dst)
    os.replace(done_src, done_dst)  # LAST: completion is restored only once the payload is whole
    shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------------------
# Defect 3: the recursive, child-granularity fold
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldResult:
    moved: tuple[Path, ...] = ()
    duplicates: tuple[Path, ...] = ()


def fold_into(src: Path, dst: Path) -> FoldResult:
    """Move every child ``dst`` does not already have out of ``src``, RECURSIVELY.

    Granularity is "the deepest directory that does not collide": a source ``training+X`` colliding
    with a keeper's ``training+X`` folds at ``epoch-N``; two colliding ``epoch-N`` dirs fold at the
    interp/defense node inside them. That is what keeps §5.3's "all epochs" promise, which the
    predecessor's fold-or-skip-wholesale broke.

    FILES are never folded, only directories. A ``done.json`` moved from a source into a keeper that
    has none would mark the keeper complete on the strength of the source's payload — exactly the
    class of silent lie defect 1 is about. Files therefore count as duplicates and travel to
    quarantine with the source shell, where they stay readable for forensics."""
    moved: list[Path] = []
    duplicates: list[Path] = []
    dst.mkdir(parents=True, exist_ok=True)
    for child in sorted(src.iterdir()):
        target = dst / child.name
        if not child.is_dir():
            duplicates.append(child)
            continue
        if not target.exists():
            os.rename(child, target)
            moved.append(target)
            continue
        deeper = fold_into(child, target)
        moved.extend(deeper.moved)
        duplicates.extend(deeper.duplicates)
    return FoldResult(moved=tuple(moved), duplicates=tuple(duplicates))


# --------------------------------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------------------------------


@dataclass
class ExecutionReport:
    executed: bool = False
    renamed: int = 0
    merged: int = 0
    folded_children: int = 0
    quarantined: int = 0
    rebuilt: int = 0
    config_rewrites: int = 0
    value_stamps: int = 0
    records: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "executed": self.executed,
            "renamed": self.renamed,
            "merged": self.merged,
            "folded_children": self.folded_children,
            "quarantined": self.quarantined,
            "rebuilt": self.rebuilt,
            "config_rewrites": self.config_rewrites,
            "value_stamps": self.value_stamps,
        }


def apply_plan(
    plan: MigrationPlan,
    *,
    artifacts: Path,
    quarantine: Path,
    execute: bool = False,
    build_fn: Callable[[Path, NodeAction], None] | None = None,
    payload_subdirs: tuple[str, ...] = DATASET_PAYLOAD_SUBDIRS,
) -> ExecutionReport:
    """Apply ``plan`` deepest-first. Dry-run unless ``execute``.

    ``build_fn(tmp_dir, action)`` regenerates a REBUILD node's payload into ``tmp_dir``. It receives
    the whole :class:`NodeAction` — not just the config — because a rebuild needs the node's PLACE in
    the tree (a dataset's truth table lives on its ``function+`` ancestor, not in its own config).

    Aborts (raises :class:`MigrationAborted`) on the FIRST mutation failure — the predecessor
    swallowed per-group exceptions and kept going, which is how a half-moved tree becomes a tree
    nobody can reason about."""
    report = ExecutionReport(executed=execute)
    if execute:
        protect_quarantine(quarantine, note=f"artifact tree: {artifacts}")

    for action in plan.ordered():
        if action.outcome == NOOP:
            continue
        record: dict[str, Any] = {
            "path": str(action.visit.path),
            "level": action.visit.level,
            "outcome": action.outcome,
            "target": str(action.target_path),
            "rebuild": action.rebuild_payload,
            "notes": list(action.notes),
        }
        if not execute:
            report.records.append(record)
            _tally(report, action, folded=0, quarantined=0)
            continue
        try:
            folded, quarantined = _apply_one(
                action,
                artifacts=artifacts,
                quarantine=quarantine,
                build_fn=build_fn,
                payload_subdirs=payload_subdirs,
                report=report,
            )
        except MigrationAborted:
            record["error"] = "aborted"
            report.records.append(record)
            raise
        except Exception as exc:  # noqa: BLE001 - re-raised as an abort, never swallowed
            record["error"] = f"{type(exc).__name__}: {exc}"
            report.records.append(record)
            _abort_run(action, exc)
        record["folded"] = folded
        record["quarantined"] = quarantined
        report.records.append(record)
        _tally(report, action, folded=folded, quarantined=quarantined)
    return report


def _abort_run(action: NodeAction, exc: BaseException) -> NoReturn:
    """Stop the whole run. The predecessor caught per-group ``Exception`` and continued
    (``scripts/migrate_output_tree.py:258-260``); a mid-node mutation failure means the tree no
    longer matches the plan, so every later action is computed against a state that is gone."""
    raise MigrationAborted(
        f"mutation failed at {action.visit.path} ({type(exc).__name__}: {exc}); the tree no "
        "longer matches the plan — re-run the census before continuing"
    ) from exc


def _tally(report: ExecutionReport, action: NodeAction, *, folded: int, quarantined: int) -> None:
    if action.outcome == MERGE:
        report.merged += 1
    else:
        report.renamed += 1
    if action.rebuild_payload:
        report.rebuilt += 1
    report.folded_children += folded
    report.quarantined += quarantined


def _apply_one(
    action: NodeAction,
    *,
    artifacts: Path,
    quarantine: Path,
    build_fn: Callable[[Path, NodeAction], None] | None,
    payload_subdirs: tuple[str, ...],
    report: ExecutionReport,
) -> tuple[int, int]:
    src = action.visit.path
    if not src.exists():
        return 0, 0  # already applied by an earlier run (idempotent)

    if not action.is_keeper:
        assert action.fold_into is not None
        result = fold_into(src, action.fold_into)
        quarantine_node(src, artifacts, quarantine)
        return len(result.moved), 1

    if action.rebuild_payload:
        if build_fn is None:
            raise MigrationAborted(
                f"{src} needs a payload rebuild but no builder was supplied; refusing to move a "
                "node whose samples the current code would generate differently"
            )
        builder = build_fn
        rebuild_node_payload(
            src, lambda tmp: builder(tmp, action), payload_subdirs=payload_subdirs
        )

    # RENAME FIRST, then rewrite config.json. The reverse order (the predecessor's) leaves an
    # interrupted node holding the NEW config at the OLD address, which the address-reproduction
    # guard then reads as a hasher disagreement and aborts every later run. This order leaves the
    # node at its NEW address with its OLD config — a state the planner recognizes and finishes.
    dest = action.target_path
    if src != dest:
        if dest.exists():
            raise MigrationAborted(
                f"target address {dest} is already occupied by a directory the plan did not group "
                f"with {src}; refusing to merge blindly"
            )
        os.rename(src, dest)

    stored = _read_json(dest / "config.json")
    if stored != action.store_config:
        tree.atomic_write_json(dest / "config.json", action.store_config)
        report.config_rewrites += 1
    return 0, 0


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------------------------------
# Value transforms (the non-hashed half)
# --------------------------------------------------------------------------------------------------


def apply_value_transforms(
    visits: list[NodeVisit], spec: MigrationSpec, *, execute: bool = False
) -> tuple[int, tuple[tuple[Path, tuple[str, ...]], ...]]:
    """Apply the spec's ``target="done"`` rows to every node's ``done.json``.

    These change NO address (``done.json`` enters no content hash), so they run as their own pass
    and are safe to re-run: every row kind in the value vocabulary is idempotent by construction
    (``set_when_absent`` does nothing the second time).

    The first such row exists because a MISSING value is not a distinct value to any group-by:
    ``engine_infer`` wrote ``done.json`` with no ``gen_len``, so ``cmt.analysis.tidy``'s ``gen_len``
    pool-identity column reads ``None`` for every defended engine-infer row and an 8x decode-budget
    mix pools in silence."""
    stamped: list[tuple[Path, tuple[str, ...]]] = []
    for visit in visits:
        if not spec.rows_for(visit.level, "done"):
            continue
        done_path = visit.path / "done.json"
        current = _read_json(done_path)
        if not isinstance(current, dict):
            continue
        migrated, applied = spec.apply_document(visit.level, current, "done")
        if not applied:
            continue
        stamped.append((visit.path, applied))
        if execute:
            tree.atomic_write_json(done_path, migrated)
    return len(stamped), tuple(stamped)
