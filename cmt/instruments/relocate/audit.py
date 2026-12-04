"""The plan audit — the MECHANIZED stand-in for a human reading the dry run before execution.

A dry run that prints a plan protects nobody: the reviewer who reads it is the same agent that wrote
it, checking it against the same beliefs. So the review is a program, and it re-derives the answer
from the EVIDENCE rather than checking the plan against itself:

* it recomputes the whole move set from the census, with the mode's own seed predicate, and requires
  SET EQUALITY with the plan's rows (:data:`PLAN_DIVERGES`) — a hand-edited manifest, a planner bug,
  or a plan computed from a different census all fail here;
* it re-asks the two questions the corpus cannot survive getting wrong — is an ``a123`` node in the
  move set, is an ``undecidable`` node in the move set — over every census node the move set COVERS,
  not merely over the row sources, so a row one rung too high is caught by the members underneath it;
* it re-checks, against the live filesystem, that every source exists, that no destination does,
  and that source and destination share a device;
* it refuses any move set a worker is WRITING INTO — the census's own liveness column, plus a live
  sweep of the covered nodes for fresh build claims the snapshot cannot know about;
* it re-checks the structural properties: rows are disjoint whole node subtrees, each rooted at a
  real node directory, each landing at a path that MIRRORS its source.

**Execution runs this, it does not trust a flag.** ``--execute`` is a statement of intent; the audit
is the permission. The two are separate on purpose: an operator who ran the audit an hour ago and
executes now has a tree that may have changed underneath them, and the only defensible answer is to
ask again, immediately before mutating.

**Every violation carries a specific reason.** "The audit failed" tells an operator to try again;
``a123-node-in-move-set`` at a named path tells them what is wrong and where.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from cmt.artifact_tree import tree
from cmt.instruments import read_census
from cmt.instruments.read_census import A123, LEGACY_CONFIG_SCHEMA, NON_A123, UNDECIDABLE
from cmt.instruments.relocate import plan as planning
from cmt.instruments.relocate.manifest import Manifest
from cmt.instruments.tree_migration.traverse import candidate_of

# --- violation reasons -----------------------------------------------------------------------
#: The manifest was planned from a DIFFERENT census file than the one handed to the audit.
CENSUS_MISMATCH = "census-digest-mismatch"
#: The census visited only part of the tree, so "absent from the report" is not "absent from disk".
CENSUS_PARTIAL = "census-is-partial"
#: The census could not READ some directory, so its whole subtree is absent from the report. The
#: same partiality as :data:`CENSUS_PARTIAL` reached through the I/O test — named separately only
#: because the operator's repair is different (fix the permissions and re-census, not "drop
#: ``--limit``").
CENSUS_UNREADABLE_DIRS = "census-has-unreadable-directories"
#: The census was taken of a different tree root than the manifest names.
CENSUS_ROOT_MISMATCH = "census-root-is-not-the-manifest-tree"
#: The a123 index could not be built completely; no relocation may be authorized from it.
INDEX_INCOMPLETE = "a123-index-incomplete"
#: The plan's row set is not the set this census and mode produce. The catch-all with teeth.
PLAN_DIVERGES = "plan-diverges-from-census"
#: A confirmed a123 node is at or under a planned move.
A123_IN_MOVE_SET = "a123-node-in-move-set"
#: A node the census could not classify is at or under a planned move.
UNDECIDABLE_IN_MOVE_SET = "undecidable-node-in-move-set"
#: A node this mode says must stay is at or under a planned move (the general form of the two above).
KEPT_NODE_UNDER_MOVE = "kept-node-under-move"
#: A row names a path the census has no row for — nothing authorizes moving it.
UNKNOWN_TO_CENSUS = "source-not-in-census"
#: A row's source is not a node directory: moving it would move a node's INTERIOR.
NOT_A_NODE = "source-is-not-a-node-directory"
#: The source is not on disk (and its destination is not either, so it was never moved).
SOURCE_MISSING = "source-missing"
#: The destination is already occupied while the source is still there — a collision.
DESTINATION_EXISTS = "destination-exists"
#: The destination root is not OUTSIDE the artifact tree, so relocated nodes stay rediscoverable.
DESTINATION_INSIDE_TREE = "destination-is-inside-the-artifact-tree"
#: The source is gone and the destination is occupied by something that is NOT the moved node, so
#: the "already done" reading — and the heal record it authorizes — would be a fiction.
DESTINATION_NOT_THE_NODE = "destination-is-not-the-moved-node"
#: The source is gone, something is at the destination, and the census's reading of THAT SOURCE is
#: itself incomplete — so there is no inventory to check the destination against. An empty inventory
#: is not a satisfied one: the heal gate's requirement ("every census node under the row") is
#: vacuously true over a subtree the census never got into, which is how a squatter passes it.
HEAL_EVIDENCE_UNREADABLE = "heal-evidence-source-was-never-fully-read"
#: Two rows target the same destination.
DUPLICATE_DESTINATION = "duplicate-destination"
#: Two rows name the same source.
DUPLICATE_SOURCE = "duplicate-source"
#: One row's source lies under another row's source — the subtrees are not disjoint.
NESTED_ROW = "row-nested-inside-another-row"
#: The destination does not mirror the source's path, so the node would be split from its lineage.
DEST_NOT_MIRRORED = "destination-does-not-mirror-source-path"
#: Source and destination are on different filesystems.
CROSS_DEVICE = "cross-device-move"
#: The move set does not account for exactly the census nodes this mode selects.
COUNT_MISMATCH = "counts-do-not-reconcile-with-census"
#: A row escapes its declared root in one direction or the other.
SRC_ESCAPES_TREE = "source-escapes-the-artifact-tree"
#: The manifest names a mode this build does not implement.
MODE_UNKNOWN = "unknown-mode"
#: Row indices are not 0..n-1 — a record was lost or hand-edited.
INDEX_MALFORMED = "row-indices-are-not-contiguous"
#: The census records no a123 spec digests, so the origin of the classification every keep/move
#: decision reads cannot be checked at all.
A123_NO_PROVENANCE = "a123-index-has-no-provenance"
#: The census's a123 index was built from DIFFERENT spec bytes than this checkout holds — a census
#: run from the wrong worktree or branch reclassifies the whole corpus and nothing else notices.
A123_PROVENANCE_DIVERGES = "a123-provenance-diverges-from-this-checkout"
#: The census report predates the liveness column, so the evidence cannot answer "is a worker
#: writing into this subtree" — and an unanswerable question must never read as "no".
CENSUS_NO_LIVENESS = "census-has-no-liveness-column"
#: The census recorded a LIVE build claim on a node the move set covers.
CLAIMED_IN_MOVE_SET = "live-claim-in-move-set"
#: The live filesystem holds a fresh build claim under a planned move RIGHT NOW — the census is a
#: snapshot, and a fleet started after it is invisible to it.
CLAIMED_ON_DISK = "live-claim-on-disk-under-move"
#: The census's own liveness columns disagree with each other (the headline ``active_claims``
#: count vs the per-row ``claim_active`` flags) — a truncated or hand-edited report.
LIVENESS_MISREAD = "census-liveness-columns-disagree"


#: partiality kind (``plan.census_partiality``) -> the violation reason it is reported under. Read
#: with a default so a new kind is refused under the general reason rather than dropped.
_PARTIALITY_REASONS: dict[str, str] = {
    planning.PARTIAL_LIMIT: CENSUS_PARTIAL,
    planning.PARTIAL_UNREADABLE: CENSUS_UNREADABLE_DIRS,
}


@dataclass(frozen=True)
class Violation:
    """One named refusal, at one place. ``reason`` is machine-readable; ``detail`` is for the human."""

    reason: str
    detail: str
    path: str = ""
    row: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "path": self.path, "row": self.row, "detail": self.detail}


@dataclass(frozen=True)
class AuditReport:
    manifest: str
    census: str
    mode: str
    rows: int
    covered_nodes: int
    violations: tuple[Violation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations

    def counts(self) -> dict[str, int]:
        return dict(sorted(Counter(v.reason for v in self.violations).items()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest,
            "census": self.census,
            "mode": self.mode,
            "rows": self.rows,
            "covered_nodes": self.covered_nodes,
            "passed": self.passed,
            "violation_counts": self.counts(),
            "violations": [v.as_dict() for v in self.violations],
        }


def audit_plan(
    manifest: Manifest,
    census: planning.CensusReport,
    *,
    sweeps_dir: Path | None = None,
) -> AuditReport:
    """Re-check ``manifest`` against ``census`` and the live filesystem. Never mutates anything.

    ``sweeps_dir`` overrides where the a123 provenance expectation is read from (tests hand a
    fixture dir); ``None`` means THIS checkout's ``sweeps/`` — the point of the check being that
    the auditor's own tree is the reference."""
    violations: list[Violation] = []
    mode = manifest.mode
    artifacts = manifest.artifacts
    destination = manifest.destination
    rows = manifest.rows

    if mode not in planning.MODES:
        violations.append(Violation(MODE_UNKNOWN, f"manifest mode {mode!r} is not one of {list(planning.MODES)}"))
        return AuditReport(manifest.path, census.path, mode, len(rows), 0, tuple(violations))

    violations.extend(_evidence_violations(manifest, census, mode))
    violations.extend(_provenance_violations(census, sweeps_dir))
    covered = _covered_nodes(census, rows)
    violations.extend(_membership_violations(mode, covered))
    violations.extend(_reconciliation_violations(mode, census, rows, covered))
    violations.extend(_structure_violations(rows))
    violations.extend(_filesystem_violations(rows, artifacts=artifacts, destination=destination))
    violations.extend(_liveness_violations(census, covered, rows, artifacts=artifacts))
    violations.extend(
        _heal_evidence_violations(rows, census, artifacts=artifacts, destination=destination)
    )
    return AuditReport(
        manifest=manifest.path,
        census=census.path,
        mode=mode,
        rows=len(rows),
        covered_nodes=len(covered),
        violations=tuple(violations),
    )


# --------------------------------------------------------------------------------------------------
# 1. Is the evidence the right evidence, and is it good enough?
# --------------------------------------------------------------------------------------------------


def _evidence_violations(
    manifest: Manifest, census: planning.CensusReport, mode: str
) -> list[Violation]:
    out: list[Violation] = []
    if manifest.census_digest != census.digest:
        out.append(Violation(
            CENSUS_MISMATCH,
            f"the manifest was planned from a census with digest {manifest.census_digest[:12]}…, "
            f"but {census.path} digests to {census.digest[:12]}… — a plan may only be audited "
            "against the evidence it was computed from",
        ))
    for kind, detail in planning.census_partiality(census):
        # TOTAL over the kinds the one partiality question knows, with an explicit fallback: a third
        # way for a census to be partial must land in this gate by default, never fall out of it.
        # (Until this loop existed the gate asked only about ``--limit`` — so a census that could
        # not READ a directory, and had dropped its whole subtree, was refused nowhere and
        # authorized physical moves. It also silently defeats the heal-evidence gate below, which
        # requires every census node under a row: an uncensused subtree contributes none.)
        out.append(Violation(
            _PARTIALITY_REASONS.get(kind, CENSUS_PARTIAL),
            f"{census.path}: {detail} — a node it never visited is absent from the report, and "
            "absent must never read as 'safe to move'",
        ))
    if str(manifest.artifacts) != census.root:
        out.append(Violation(
            CENSUS_ROOT_MISMATCH,
            f"the manifest moves out of {manifest.artifacts}, the census was taken of {census.root}",
        ))
    if not census.index_complete:
        # EVERY mode, not only relocate. Quarantine moves subtrees too, and its a123 keep-class
        # protection is silently DISABLED by an empty index (an empty index classifies nothing as
        # a123, and `{} == {}` sails through the provenance comparison) — the demonstrated shape
        # was a quarantine executed with a census from a spec-less checkout, audited with a
        # typo'd --sweeps-dir, moving a node whose membership nothing had verified.
        out.append(Violation(
            INDEX_INCOMPLETE,
            "the a123 index is incomplete (a sweep spec failed to expand, or none was found), so "
            "every unmatched node is undecidable and membership cannot authorize a move — in ANY "
            "mode; quarantine's a123 keep-class protection is only as real as the index behind it",
        ))
    if not planning.destination_is_separate(manifest.artifacts, manifest.destination):
        # The sibling-root property was stated in three places as the REASON a relocated node cannot
        # be rediscovered, and nothing checked it: --destination is a free-form argument. A
        # destination inside the tree audited clean and executed, and a later census then re-planned
        # the same nodes; a destination under a planned SOURCE was renamed into a live node's
        # interior, marker file and all, before aborting half-applied.
        out.append(Violation(
            DESTINATION_INSIDE_TREE,
            f"the destination root {manifest.destination} is not outside the artifact tree "
            f"{manifest.artifacts}. A relocated subtree must be unreachable from a walk of the live "
            "tree, or the next census finds it and the next plan moves it again — and a destination "
            "under a planned source is created INSIDE a live node",
            path=str(manifest.destination),
        ))
    return out


def _provenance_violations(
    census: planning.CensusReport, sweeps_dir: Path | None
) -> list[Violation]:
    """The a123 column decides what stays; this checks WHERE that column came from.

    The index is built from whatever ``sweeps/a123_*.yaml`` the censusing checkout happened to
    hold, and the plan and the audit both read the census's own membership column — so a census
    run from the wrong worktree or branch silently reclassifies the entire a123 corpus as
    ``non-a123`` and every downstream gate passes. The census therefore records the sha256 of
    each spec's BYTES, and the audit rebuilds that map from ITS OWN tree and requires equality:
    a spec added, dropped, or edited between the two checkouts is a refusal with the differing
    names in the detail. Both directions matter — a spec the checkout holds that the census never
    saw means the census under-classified, and one the census saw that the checkout lacks means
    the auditor cannot re-derive the verdict it is authorizing."""
    out: list[Violation] = []
    recorded = census.spec_digests
    if recorded is None:
        out.append(Violation(
            A123_NO_PROVENANCE,
            f"{census.path} records no a123 spec digests — it predates the provenance column, so "
            "there is no way to check which spec bytes its membership column came from. Re-census "
            "with current code",
        ))
        return out
    try:
        expected = read_census.a123_spec_digests(sweeps_dir)
    except OSError as exc:
        out.append(Violation(
            A123_PROVENANCE_DIVERGES,
            f"this checkout's a123 specs could not be read ({type(exc).__name__}: {exc}) — the "
            "provenance expectation cannot be established, and an unestablishable expectation is "
            "a refusal, never a pass",
        ))
        return out
    if expected != recorded:
        missing = sorted(set(expected) - set(recorded))
        extra = sorted(set(recorded) - set(expected))
        changed = sorted(k for k in set(expected) & set(recorded) if expected[k] != recorded[k])
        out.append(Violation(
            A123_PROVENANCE_DIVERGES,
            f"the census's a123 index was built from different spec bytes than this checkout "
            f"holds (specs this checkout has that the census never saw: {missing or 'none'}; "
            f"specs the census saw that this checkout lacks: {extra or 'none'}; content differs: "
            f"{changed or 'none'}). The a123 column decides what stays — re-census from THIS "
            "tree, or audit from the tree that censused",
        ))
    return out


# --------------------------------------------------------------------------------------------------
# 2. What does the move set actually contain?
# --------------------------------------------------------------------------------------------------


def _covered_nodes(
    census: planning.CensusReport, rows: tuple[planning.PlanRow, ...]
) -> tuple[planning.CensusNode, ...]:
    """Every census node at or under some planned move — the set that will physically travel.

    Asking the membership questions of THIS set, rather than of the row sources, is what makes a
    row one rung too high catchable: a ``function+`` dir has no a123 class of its own (membership is
    a dataset-level property), so a plan that named one would pass a row-source-only check while
    carrying every a123 dataset under it out of the tree.

    **Asked from the node's side, against a SET of row sources.** The nodes-x-rows scan this
    replaces is the same answer and was 256 seconds of pure in-memory work at the production shape
    (99,470 census nodes, 22,330 rows) — before a single ``stat``, and paid twice because
    ``run --execute`` re-runs the whole audit. An audit an operator cannot sit through is one that
    gets skipped, and being finishable is part of being trustworthy (C3)."""
    sources = {row.src_rel for row in rows}
    return tuple(
        node for node in census.nodes
        if planning.covering_root(node.path, sources) is not None
    )


def _membership_violations(
    mode: str, covered: tuple[planning.CensusNode, ...]
) -> list[Violation]:
    """The two refusals the corpus cannot survive getting wrong, asked per covered node."""
    keep = planning.KEEP_CLASSES[mode]
    out: list[Violation] = []
    for node in covered:
        if node.a123 not in keep:
            continue
        if node.a123 == A123:
            out.append(Violation(
                A123_IN_MOVE_SET,
                f"{node.kind} node is a CONFIRMED a123 member and the move set covers it",
                path=node.path,
            ))
        elif node.a123 == UNDECIDABLE:
            out.append(Violation(
                UNDECIDABLE_IN_MOVE_SET,
                f"{node.kind} node is UNDECIDABLE (the census could not classify it) and the move "
                "set covers it — an unclassifiable node stays put",
                path=node.path,
            ))
        else:
            # The TOTALITY arm, and the reason this is not an if/elif pair. A mode that later adds
            # a keep class would otherwise reach this loop, match no branch, and have its
            # most-important refusal silently report nothing — the failure shape where a check
            # passes because it did not run.
            out.append(Violation(
                KEPT_NODE_UNDER_MOVE,
                f"{node.kind} node is class {node.a123!r}, which mode {mode!r} keeps",
                path=node.path,
            ))
    return out


def _reconciliation_violations(
    mode: str,
    census: planning.CensusReport,
    rows: tuple[planning.PlanRow, ...],
    covered: tuple[planning.CensusNode, ...],
) -> list[Violation]:
    """Re-derive the plan from the census and require equality, then reconcile the counts.

    Two checks rather than one because they fail differently. Set equality catches a plan that names
    the wrong subtrees; the count reconciliation catches a plan whose ROOTS are right while the set
    of nodes travelling under them is not the set the census selects — the shape a
    silently-mis-parented node produces."""
    out: list[Violation] = []
    known = {node.path for node in census.nodes}
    for row in rows:
        if row.src_rel not in known:
            out.append(Violation(
                UNKNOWN_TO_CENSUS,
                "the census has no row for this path — nothing in the evidence authorizes moving "
                "it, and a path the census never judged has no membership class at all",
                path=row.src_rel, row=row.index,
            ))
    expected_seeds = planning.seeds(mode, census)
    expected_roots = planning.roots_of(expected_seeds)
    expected = {n.path for n in expected_roots}
    planned = {r.src_rel for r in rows}
    for missing in sorted(expected - planned):
        out.append(Violation(
            PLAN_DIVERGES,
            f"the census selects this node for mode {mode!r} but the plan has no row for it",
            path=missing,
        ))
    for extra in sorted(planned - expected):
        out.append(Violation(
            PLAN_DIVERGES,
            f"the plan moves this node but the census does not select it for mode {mode!r}",
            path=extra,
        ))
    # The move set is the DOWNWARD CLOSURE of the seeds — a seed's subtree travels with it — so the
    # reconciliation is against that closure, not against the seed set. Two directions, because they
    # fail differently: a seed left behind is an operation that did not do its job, and an
    # unexpected traveller is a node leaving the tree that nothing selected.
    selected = {n.path for n in expected_seeds}
    expected_travelling = {
        n.path for n in census.nodes if planning.covering_root(n.path, expected) is not None
    }
    travelling = {n.path for n in covered}
    if travelling != expected_travelling:
        out.append(Violation(
            COUNT_MISMATCH,
            f"mode {mode!r} selects a move set of {len(expected_travelling)} census node(s) but the "
            f"plan carries {len(travelling)}: {len(expected_travelling - travelling)} would be left "
            f"behind and {len(travelling - expected_travelling)} unselected node(s) would travel",
        ))
    left_behind = selected - travelling
    if left_behind:
        out.append(Violation(
            COUNT_MISMATCH,
            f"{len(left_behind)} node(s) mode {mode!r} selects are not carried by any row, e.g. "
            f"{sorted(left_behind)[:3]}",
        ))
    if mode == planning.MODE_RELOCATE:
        expected_datasets = census.dataset_counts.get(NON_A123)
        actual_datasets = sum(1 for n in covered if n.kind == "dataset")
        if expected_datasets is not None and expected_datasets != actual_datasets:
            out.append(Violation(
                COUNT_MISMATCH,
                f"the census reports {expected_datasets} non-a123 dataset node(s); the move set "
                f"carries {actual_datasets}",
            ))
    if mode == planning.MODE_QUARANTINE:
        # Reconciled against the mode's OWN seed set rather than a re-spelled predicate: the census
        # reports the retired block keys at every level (its job is to report), while the mode acts
        # only at the levels the §1.2 rename names. A count computed here from the census-wide
        # predicate would refuse every quarantine over a tree that has one legacy config on a rung
        # the rename was never about.
        actual_refused = len(selected & travelling)
        if len(selected) != actual_refused:
            out.append(Violation(
                COUNT_MISMATCH,
                f"mode {mode!r} selects {len(selected)} node(s) the census marks "
                f"{LEGACY_CONFIG_SCHEMA!r}; the move set carries {actual_refused}",
            ))
    return out


# --------------------------------------------------------------------------------------------------
# 3. Are the rows structurally sound, independent of what is on disk?
# --------------------------------------------------------------------------------------------------


def _structure_violations(rows: tuple[planning.PlanRow, ...]) -> list[Violation]:
    out: list[Violation] = []
    if [r.index for r in rows] != list(range(len(rows))):
        out.append(Violation(
            INDEX_MALFORMED,
            f"row indices are {[r.index for r in rows]!r}, expected 0..{len(rows) - 1} — a planned "
            "record was lost or the manifest was hand-edited",
        ))
    seen_src: dict[str, int] = {}
    seen_dest: dict[str, int] = {}
    for row in rows:
        if row.src_rel.startswith("/") or ".." in row.src_rel.split("/"):
            out.append(Violation(
                SRC_ESCAPES_TREE,
                f"source {row.src_rel!r} is not a path strictly inside the artifact tree",
                path=row.src_rel, row=row.index,
            ))
        if row.dest_rel != row.src_rel:
            out.append(Violation(
                DEST_NOT_MIRRORED,
                f"destination {row.dest_rel!r} does not mirror source {row.src_rel!r}; a node whose "
                "target path is not its own path is severed from its lineage (and every dataset of "
                "every function collides into one directory)",
                path=row.src_rel, row=row.index,
            ))
        name = row.src_rel.rsplit("/", 1)[-1]
        if not planning.is_node_name(name):
            out.append(Violation(
                NOT_A_NODE,
                f"{name!r} is not a node directory name (token+[slug+]hash) — moving it would move "
                "part of a node's interior rather than a whole node subtree",
                path=row.src_rel, row=row.index,
            ))
        if row.src_rel in seen_src:
            out.append(Violation(
                DUPLICATE_SOURCE,
                f"source also named by row {seen_src[row.src_rel]}",
                path=row.src_rel, row=row.index,
            ))
        seen_src[row.src_rel] = row.index
        if row.dest_rel in seen_dest:
            out.append(Violation(
                DUPLICATE_DESTINATION,
                f"destination also targeted by row {seen_dest[row.dest_rel]}",
                path=row.dest_rel, row=row.index,
            ))
        seen_dest[row.dest_rel] = row.index
    # Disjointness, asked from the child's side against the index of sources built above rather than
    # as a rows-x-rows scan: same relation (a STRICT ancestor, so two rows naming the SAME source
    # are a duplicate and not a nesting — that is what ``seen_src`` reports), 106 seconds saved at
    # the production shape.
    for row in rows:
        for prefix in planning.path_ancestors(row.src_rel)[1:]:
            other_index = seen_src.get(prefix)
            if other_index is not None:
                out.append(Violation(
                    NESTED_ROW,
                    f"source lies under row {other_index}'s source {prefix!r}; the planned "
                    "subtrees must be disjoint, or one row moves the ground out from under another",
                    path=row.src_rel, row=row.index,
                ))
    return out


# --------------------------------------------------------------------------------------------------
# 4. Does the live filesystem agree?
# --------------------------------------------------------------------------------------------------


def _filesystem_violations(
    rows: tuple[planning.PlanRow, ...], *, artifacts: Path, destination: Path
) -> list[Violation]:
    """Existence, collision and DEVICE identity, re-asked of the disk as it is right now.

    The four (source, destination) existence states are read as a state machine rather than as one
    assertion, because an idempotent, resumable instrument has two legitimate states, not one:
    ``src && !dest`` is pending and ``!src && dest`` is already done. The other two are the
    refusals — ``src && dest`` is a collision, ``!src && !dest`` is a source that is simply gone."""
    out: list[Violation] = []
    for row in rows:
        src = row.source(artifacts)
        dest = row.target(destination)
        if planning.is_within(destination, src):
            # The root-level predicate compares the destination against the ARTIFACT ROOT; this is
            # the per-row case it cannot see — a row source that is itself a link out of the tree,
            # with the destination root underneath it. Refused here rather than discovered by
            # ``nearest_existing`` walking up to the source (which makes the device probe pass) and
            # the first rename mkdir'ing the destination chain inside a live node's interior.
            out.append(Violation(
                DESTINATION_INSIDE_TREE,
                f"the destination root {destination} resolves to a path inside this row's source "
                f"{src} — the move would create its own destination inside the node it is moving",
                path=row.src_rel, row=row.index,
            ))
            continue
        src_here, dest_here = src.exists(), dest.exists()
        if src_here and dest_here:
            out.append(Violation(
                DESTINATION_EXISTS,
                f"{dest} already exists while {src} is still in the tree — this instrument never "
                "overwrites a destination, and never merges blindly into one",
                path=row.src_rel, row=row.index,
            ))
            continue
        if not src_here and not dest_here:
            out.append(Violation(
                SOURCE_MISSING,
                f"neither the source {src} nor the destination {dest} exists — the plan describes a "
                "tree this is not",
                path=row.src_rel, row=row.index,
            ))
            continue
        probe = src if src_here else dest
        try:
            if not planning.same_device(probe, dest if src_here else src):
                out.append(Violation(
                    CROSS_DEVICE,
                    f"{src} and {dest} are on different filesystems. A cross-device move is not a "
                    "rename: it degrades to copy-then-DELETE, and on a corpus that is the only copy "
                    "in existence a delete is the one operation this instrument must never perform",
                    path=row.src_rel, row=row.index,
                ))
        except planning.PlanRefused as exc:
            out.append(Violation(
                CROSS_DEVICE, f"device identity could not be established: {exc}",
                path=row.src_rel, row=row.index,
            ))
    return out


# --------------------------------------------------------------------------------------------------
# 5. Is anybody WRITING into the move set right now?
# --------------------------------------------------------------------------------------------------


def _liveness_violations(
    census: planning.CensusReport,
    covered: tuple[planning.CensusNode, ...],
    rows: tuple[planning.PlanRow, ...],
    *,
    artifacts: Path,
) -> list[Violation]:
    """No node a worker is building into may travel — asked of the evidence AND of the disk.

    Every write path in the build loop calls ``parent.mkdir(parents=True)``, so a worker whose node
    is renamed out from under it silently recreates the directory it lost and finishes by landing
    ``done.json`` over a payload that is no longer there — the tree's one ordering invariant
    ("done.json last, so its presence implies the payload") made false in the direction no reader
    can detect. The reverse mode is then refused by the very contamination it finds, so one such
    node jams the restoration of every other. A cluster with the fleet running is the DEFAULT
    state, so "the operator forgot to drain it" is the likeliest omission there is, and the gate
    asks three times:

    * does the evidence even CARRY the liveness column (an old-schema census cannot say "nobody is
      writing", and its silence must not be read as that answer);
    * did the census see a claim on a covered node (its snapshot, at its timestamp);
    * is there a fresh claim ANYWHERE under a planned row's subtree at THIS moment — the census
      is a snapshot, and a fleet started after it is invisible to it. Swept over the live
      FILESYSTEM per row (``tree.first_live_claim_under``), never over the census's covered
      nodes: a claim can sit on a directory the census gave no row to at all — an
      unregistered-level ``dictionary+`` dir, an unaddressable legacy name, an interior rung —
      and a sweep that iterated census rows was blind to every one of them. The predicate is the
      claiming home's own, so the heartbeat staleness rule cannot drift from the one ``claim``
      itself enforces — a STALE lock (a crashed worker's) correctly does not refuse the move,
      while an UNANSWERABLE one (unreadable claim payload) does."""
    out: list[Violation] = []
    if census.active_claims is None:
        out.append(Violation(
            CENSUS_NO_LIVENESS,
            f"{census.path} carries no 'active_claims' reading — it predates the liveness column, "
            "so it cannot answer whether a worker is building into the move set. Re-census with "
            "current code; absent evidence must never read as 'nobody is writing'",
        ))
    else:
        rows_claiming = sum(1 for node in census.nodes if node.claim_active)
        if census.active_claims != rows_claiming:
            # One run writes both columns of one report; disagreement means truncation or a hand
            # edit — and the per-row flags are what the covered-node gate below reads, so a
            # report whose flags were stripped while the headline count still said 1 used to
            # pass cleanly. Reconciled the way every other census aggregate already is.
            out.append(Violation(
                LIVENESS_MISREAD,
                f"{census.path} says active_claims={census.active_claims} but {rows_claiming} "
                "row(s) carry claim_active — the report disagrees with itself, so neither "
                "column's liveness reading can be trusted. Re-census",
            ))
    for node in covered:
        if node.claim_active:
            out.append(Violation(
                CLAIMED_IN_MOVE_SET,
                f"the census recorded a LIVE build claim on this {node.kind} node and the move set "
                "covers it — a worker was writing into it. Drain the fleet, then re-census",
                path=node.path,
            ))
    for row in rows:
        src = artifacts / PurePosixPath(row.src_rel)
        try:
            if not src.exists():
                continue  # SOURCE_MISSING already reports this row
            claimed = tree.first_live_claim_under(src)
        except OSError as exc:
            out.append(Violation(
                CLAIMED_ON_DISK,
                f"liveness under this row could not be established ({type(exc).__name__}: {exc})"
                " — a subtree that cannot be fully swept cannot be certified claim-free, and "
                "unanswerable never reads as 'nobody is writing'",
                path=row.src_rel, row=row.index,
            ))
            continue
        if claimed is not None:
            out.append(Violation(
                CLAIMED_ON_DISK,
                f"{claimed} is being written RIGHT NOW (.lock/ with a fresh heartbeat) — inside "
                "this row's subtree, whether or not any census row describes it. Drain the "
                "fleet, then re-census",
                path=row.src_rel, row=row.index,
            ))
    return out


# --------------------------------------------------------------------------------------------------
# 6. Is the "already done" state actually the state it looks like?
# --------------------------------------------------------------------------------------------------


def _heal_evidence_violations(
    rows: tuple[planning.PlanRow, ...],
    census: planning.CensusReport,
    *,
    artifacts: Path,
    destination: Path,
) -> list[Violation]:
    """``!src && dest`` is read as "this move already landed". Require EVIDENCE that it did.

    The state machine above treats the source-gone / destination-present pair as the interrupted-run
    case and passes it with no violation, and the executor then treats that reading as fact and
    writes a ``moved`` record for it. Neither ever asked whether what sits at the destination IS the
    node. So an out-of-band deletion of the source turned a ``destination-exists`` FAILURE into a
    PASS — the squatting directory was still there, only the guard's ``src_here and dest_here``
    condition had stopped holding — and the run reported ``healed: 1`` at exit 0. The subsequent
    ``reverse`` then planted that foreign directory into the live tree at a content-addressed node
    address whose config does not address it: the silent-corruption class the census exists to
    detect, produced by the instrument that must never produce it. The manifest module's own
    docstring names this outcome as the thing to avoid — "a confident record of a move that never
    happened, which the reverse would then act on".

    The evidence is the census's, which the audit already holds: the node's own ``config.json``
    presence as the census recorded it, and every census node UNDER the row, at its mirrored path.
    A destination that is missing any of them is not the subtree that left this tree."""
    out: list[Violation] = []
    by_path = census.by_path()
    # The rows that are actually in the already-landed state. Everything below is paid only for
    # these, and the census index below is built only if there is at least one.
    landed = [
        row for row in rows
        if not row.source(artifacts).exists() and row.target(destination).exists()
    ]
    if not landed:
        return out
    # row source -> the census paths STRICTLY under it, in ONE pass over the census. The per-row
    # scan this replaces cost a full census sweep for EVERY already-moved row, so a resumed run paid
    # it again for work it had already done — 99,470 nodes x every landed row.
    sources = {row.src_rel for row in landed}
    contents: dict[str, list[str]] = {src: [] for src in sources}
    for other in census.nodes:
        for prefix in planning.path_ancestors(other.path)[1:]:
            if prefix in contents:
                contents[prefix].append(other.path)
    for row in landed:
        src = row.source(artifacts)
        dest = row.target(destination)
        node = by_path.get(row.src_rel)
        if node is None:
            continue  # UNKNOWN_TO_CENSUS already refuses this row
        if read_census.DIRECTORY_UNREADABLE in node.reasons:
            # The evidence for THIS row is missing, not satisfied. The census could not read this
            # source, so it recorded nothing under it, so "every census node under the row is at its
            # mirrored path" is true of ANY directory sitting at the destination — including an
            # empty one. The whole-census partiality gate refuses this report upstream; this is the
            # same refusal stated where the reading is actually made, so the gate cannot be made
            # vacuous by handing it a report that got past the other one.
            out.append(Violation(
                HEAL_EVIDENCE_UNREADABLE,
                f"{dest} exists and {src} does not, which would be read as 'this move already "
                "landed' — but the census could not fully READ this source, so it holds no "
                "inventory of what should be at the destination. An empty expectation is not a met "
                "one; re-census with this directory readable before resuming",
                path=row.src_rel, row=row.index,
            ))
            continue
        missing: list[str] = []
        # Routed through the traversal home's own node tests rather than a second spelling of
        # "is there a config.json here".
        if (read_census.CONFIG_ABSENT not in node.reasons) and not candidate_of(dest).has_config:
            missing.append("config.json")
        for other_path in contents[row.src_rel]:
            rel = other_path[len(row.src_rel) + 1:]
            if not (dest / PurePosixPath(rel)).exists():
                missing.append(rel)
        if missing:
            out.append(Violation(
                DESTINATION_NOT_THE_NODE,
                f"{dest} exists and {src} does not, which would be read as 'this move already "
                f"landed' — but the census recorded content there that the destination does not "
                f"have: {sorted(missing)[:5]}. Recording a move that never happened is the one "
                "artifact worse than no manifest, because the reverse acts on it",
                path=row.src_rel, row=row.index,
            ))
    return out
