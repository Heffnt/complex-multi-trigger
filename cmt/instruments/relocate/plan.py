"""The plan half: read a census report, choose the move set, compute lineage-preserving targets.

**Nothing in this module mutates anything.** It turns an immutable piece of evidence — a
``cmt.instruments.read_census`` JSON report — into a list of ``(src, dest)`` pairs, and refuses to
produce one at all when the evidence cannot bear the weight.

**Why a REPORT and not a live walk.** The plan, the audit and the execution must all be computed
against the SAME reading of the tree. A second walk between planning and execution would be a second
reading, and the two would differ exactly when it matters (a concurrent producer, a half-finished
node). So the census is run once, its bytes are digested (:func:`census_digest`), and the digest is
carried in the manifest header: an audit handed a different census file fails with a named reason
rather than silently authorizing a plan computed from other evidence.

**The two modes are one selection rule with two seed predicates** (:func:`seeds`):

* ``quarantine`` — the seed is a node the LIVE MATERIALIZER REFUSES, read off the census's own
  ``legacy-config-schema`` reason rather than re-spelled here. Destination: the existing
  ``tree_migration`` quarantine root (a SIBLING of the artifact tree, protected by a marker file) —
  the prior-art mechanism, extended, never re-implemented. ``a123`` is its KEEP class: a legacy
  block key is level-agnostic, so it can appear on a node under — or above — a confirmed member.
* ``relocate`` — the seed is a node the census classes ``non-a123``. ``a123`` and ``undecidable``
  are the KEEP classes (:data:`KEEP_CLASSES`) and are never seeds. **UNDECIDABLE STAYS PUT** is a
  property of this table, not of a conditional somewhere downstream: a node the census could not
  classify is not in the seed set, so it cannot enter a plan, so it cannot be moved.

**The move set is the DOWNWARD CLOSURE of the seeds, and the plan rows are its MAXIMAL elements.**
A node's subtree travels with it — a dataset's checkpoints, epochs, interp and defense nodes are
parts of that dataset's node subtree, not independent tenants of the directory. Emitting a row per
descendant would be the same move written many times; emitting a row for an interior directory would
move a node's INSIDE. So exactly the roots become rows, and the audit re-derives the same set from
the same census and requires equality.

**Destinations mirror the source path exactly** (:func:`destination_of`): ``dest_rel == src_rel``,
under a different root. That is what keeps a moved node attached to its lineage — a flattened
destination (``dest_root / name``) would strip a node from its ``function+`` ancestor and collide
every dataset of every function into one directory. The audit checks the mirror property per row
rather than trusting this function.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from cmt.instruments.read_census import (
    A123,
    LEGACY_CONFIG_SCHEMA,
    NON_A123,
    UNDECIDABLE,
)
from cmt.instruments.tree_migration.execute import quarantine_root
from cmt.instruments.tree_migration.traverse import parse_node_name
from cmt.instruments.tree_migration.window import BLOCK_RENAME_ROWS

#: Move nodes the live materializer REFUSES out of the live tree, into the ``tree_migration``
#: quarantine root. The prior-art operation, driven by the manifest-backed mechanism.
MODE_QUARANTINE = "quarantine"

#: Move every node the census classes ``non-a123`` out of the live tree, into a sibling root.
MODE_RELOCATE = "relocate"

#: The two operations, in CLI order. One mechanism, two seed predicates.
MODES: tuple[str, ...] = (MODE_QUARANTINE, MODE_RELOCATE)

#: The a123 classes that MUST remain in the live tree, per mode — the table the audit's membership
#: gate reads. **An empty set here makes that gate a NO-OP**, which is what it used to be for
#: ``quarantine``: a confirmed ``a123`` node, and whole subtrees of them, passed a clean audit and
#: were physically moved out of the live tree.
#:
#: ``relocate`` keeps both the confirmed members AND the unclassifiable ones — "the census could not
#: decide" is never licence to move something whose only copy is the one on disk.
#:
#: ``quarantine`` keeps :data:`A123` and CANNOT keep :data:`UNDECIDABLE`, and the asymmetry is
#: forced rather than chosen. Its seed is a node whose config the live materializer refuses; such a
#: config does not rematerialize to its own address, so its identity zone is unverified and the
#: census classes it ``undecidable`` BY CONSTRUCTION. Keeping that class would refuse every seed the
#: mode has — the operation could never run. Keeping ``a123`` costs nothing and closes the two ways
#: quarantine reached a confirmed member: a legacy block key on a node UNDER an a123 dataset (the
#: retired spellings are level-agnostic, so a ``training+`` node carries them just as well), and a
#: legacy block key at the ``function+`` rung, which makes the whole function subtree — every a123
#: dataset under it — a single row.
#:
#: What remains, stated rather than hidden: a legacy-schema dataset that IS an a123 index member
#: still moves, because it reads ``undecidable``. That IS the operation — it is the node the live
#: materializer refuses — and it moves to a protected root, reversibly, with nothing deleted.
KEEP_CLASSES: dict[str, frozenset[str]] = {
    MODE_QUARANTINE: frozenset({A123}),
    MODE_RELOCATE: frozenset({A123, UNDECIDABLE}),
}

#: The LEVELS the §1.2 block rename applies to, read off the migration window's own rows — the one
#: place the old→new block map lives. Restating "dataset" here would let the mode keep acting on a
#: rung the window has since stopped naming.
#:
#: **This bounds the quarantine seed, and the bound is a safety property, not tidiness.** The census
#: checks the retired block keys at ANY level (its job is to report, everywhere), so a config
#: carrying them at the ``function+`` rung made the WHOLE FUNCTION SUBTREE one quarantine row —
#: every dataset under it, and every training node under those, out of the live tree in a single
#: move. And it does so under a clean audit, because corrupting a function config is exactly what
#: makes the census unable to verify that function's identity, which turns every dataset beneath it
#: ``undecidable`` and therefore unprotected by any membership class. The retired blocks are DATASET
#: blocks; a node of another level wearing them is a finding for a human, never an instruction to
#: move a rung the rename was never about.
LEGACY_BLOCK_LEVELS: frozenset[str] = frozenset(row.level for row in BLOCK_RENAME_ROWS)

#: The sibling directory that holds relocation roots — the ``migrations/`` convention the quarantine
#: already uses, one door down. Outside ``artifacts/`` so a re-walk of the live tree cannot see the
#: relocated nodes and plan them a second time.
RELOCATION_DIRNAME = "relocations"

#: The release condition stamped into a RELOCATION root's protection marker. The quarantine's own
#: gate text stays with the quarantine (``tree_migration.execute.QUARANTINE_RELEASE_GATE``); this is
#: the relocation's, and it says the only true thing there is to say about a single-copy corpus.
RELOCATION_RELEASE_GATE = (
    "NEVER, by this instrument: it has no delete path. A relocated subtree is restored by "
    "`python -m cmt.instruments.relocate reverse <manifest> --execute`, and is reclaimed only by a "
    "human who has verified a backup of it exists."
)


class PlanRefused(ValueError):
    """The evidence cannot bear a plan. Raised BEFORE any manifest is written."""


# --------------------------------------------------------------------------------------------------
# The census report, read back
# --------------------------------------------------------------------------------------------------


def _posix(rel: str) -> str:
    """A census row's path as POSIX. ``NodeRow.path`` is ``str(Path.relative_to(root))``, which is
    backslash-separated on Windows — a plan written on one platform and audited on another must
    compare the same strings, and every containment test below is a string-prefix test."""
    return rel.replace("\\", "/")


@dataclass(frozen=True)
class CensusNode:
    """One census row, reduced to the columns a relocation decision reads."""

    path: str
    name: str
    kind: str
    a123: str
    reasons: tuple[str, ...]
    #: Whether the census saw a LIVE build claim on this node (``.lock/`` with a fresh heartbeat).
    #: A claimed node is a node a worker is writing into, and the one thing a mover must not touch.
    claim_active: bool = False


#: A census that stopped at ``--limit``: it never visited the rest of the tree.
PARTIAL_LIMIT = "limit"
#: A census that could not READ some directory: that directory's whole subtree is absent from
#: ``nodes``. The same partiality as :data:`PARTIAL_LIMIT`, arrived at through the I/O test instead
#: of the counter — and the one that had no gate, so a census missing whole subtrees authorized
#: physical moves while its ``limit``-partial twin was refused in the same words.
PARTIAL_UNREADABLE = "unreadable-dirs"


@dataclass(frozen=True)
class CensusReport:
    """A ``read_census`` JSON report, read back as evidence.

    ``digest`` is over the FILE BYTES, not the parsed structure: it is the thing the manifest header
    pins, and re-serializing to compare would let a formatting difference read as a different census
    (or, worse, two different censuses read as the same one)."""

    path: str
    root: str
    limit: int | None
    index_complete: bool
    dataset_counts: dict[str, int]
    nodes: tuple[CensusNode, ...]
    digest: str
    #: How many directories the census could not read. Each one took its ENTIRE SUBTREE out of
    #: ``nodes``, which is why it is carried here and not left in the report as an aggregate an
    #: operator might read: see :func:`census_partiality`.
    unreadable_dirs: int = 0
    #: The census's count of live build claims — or ``None`` when the report predates the liveness
    #: column. ``None`` is carried as ``None`` and never as 0: a census that could not ask "is a
    #: worker writing here" has not answered "no", and the audit refuses it rather than reading the
    #: absence as an all-clear.
    active_claims: int | None = None
    #: ``{a123 spec name: sha256 of its bytes}`` as the census recorded them — the provenance of
    #: the a123 column every keep/move decision reads — or ``None`` when the report predates the
    #: column. Same ``None``-is-not-empty discipline as ``active_claims``: an index whose origin
    #: cannot be checked must be refused, not waved through.
    spec_digests: dict[str, str] | None = None

    def by_path(self) -> dict[str, CensusNode]:
        return {n.path: n for n in self.nodes}


def census_digest(path: Path) -> str:
    """The sha256 of the census report's BYTES — the pin the manifest header carries."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_census(path: Path) -> CensusReport:
    """Read a ``read_census`` JSON report. Raises :class:`PlanRefused` when it is not one.

    TOTAL over malformation: the census is a hostile-editable input exactly as the manifest is,
    and every mangled shape must be a REFUSAL (exit 2 through the CLI), never an
    AttributeError/TypeError that escapes as exit 1 — the code the contract reserves for "the
    audit found violations". The first repair here caught one shape (a non-dict
    ``spec_digests``); the round-6 verifier found six siblings in the same report, so the whole
    read is now inside one refusal boundary rather than a shape-by-shape allowlist."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanRefused(f"{path}: unreadable census report ({exc})") from exc
    if not isinstance(raw, dict) or "nodes" not in raw:
        raise PlanRefused(f"{path}: not a read_census report (no 'nodes' key)")
    try:
        return _parse_census(path, raw)
    except PlanRefused:
        raise
    except (AttributeError, TypeError, ValueError, KeyError) as exc:
        raise PlanRefused(
            f"{path}: not a well-formed read_census report "
            f"({type(exc).__name__}: {exc}) — the report is mangled or half-migrated; re-census"
        ) from exc


def _parse_census(path: Path, raw: dict[str, Any]) -> CensusReport:
    membership = raw.get("a123") or {}
    nodes = tuple(
        CensusNode(
            path=_posix(str(row.get("path", ""))),
            name=str(row.get("name", "")),
            kind=str(row.get("kind", "")),
            a123=str(row.get("a123", UNDECIDABLE)),
            reasons=tuple(str(r) for r in (row.get("reasons") or ())),
            claim_active=bool(row.get("claim_active", False)),
        )
        for row in raw["nodes"]
    )
    active_claims = raw.get("active_claims")
    spec_digests = membership.get("spec_digests")
    if spec_digests is not None and not isinstance(spec_digests, dict):
        # The census is a hostile-editable input (the audit exists because manifests are); a
        # mangled column must be a REFUSAL (exit 2 through the CLI), not an AttributeError that
        # escapes as exit 1 — the code the contract reserves for "the audit found violations".
        raise PlanRefused(
            f"{path}: a123.spec_digests is {type(spec_digests).__name__}, expected an object of "
            "{spec name: sha256} — the report is mangled or half-migrated; re-census"
        )
    return CensusReport(
        path=str(path),
        root=str(raw.get("root", "")),
        limit=raw.get("limit"),
        index_complete=bool(membership.get("index_complete", False)),
        dataset_counts={str(k): int(v) for k, v in (membership.get("dataset_counts") or {}).items()},
        nodes=nodes,
        digest=census_digest(path),
        unreadable_dirs=int(raw.get("unreadable_dirs") or 0),
        active_claims=None if active_claims is None else int(active_claims),
        spec_digests=(
            None if spec_digests is None
            else {str(k): str(v) for k, v in spec_digests.items()}
        ),
    )


def census_partiality(census: CensusReport) -> tuple[tuple[str, str], ...]:
    """Every way this census covers LESS than the tree, as ``(kind, detail)``. Empty means complete.

    **One place asks "is this evidence whole", because there is more than one way for it not to be
    and they were not being asked together.** The ``--limit`` refusal was written out in the planner
    and again in the audit, in the words "a node it never visited is absent from the report, and
    absent must never read as 'safe to move'" — and an unreadable directory makes exactly that
    sentence true, for a whole subtree at a time, with ``limit`` still ``null``. That census
    authorized moves. It also blinds the audit's heal-evidence gate, which requires "every census
    node UNDER the row": an uncensused subtree contributes no census nodes, so the gate has nothing
    to require and a squatter at the destination passes as the moved node.

    The kinds are :data:`PARTIAL_LIMIT` and :data:`PARTIAL_UNREADABLE`; a caller maps them onto its
    own vocabulary and MUST be total over them, so a third way to be partial cannot be added here
    and quietly fall out of a gate."""
    out: list[tuple[str, str]] = []
    if census.limit is not None:
        out.append((
            PARTIAL_LIMIT,
            f"the census is PARTIAL (limit={census.limit}): it stopped after that many nodes",
        ))
    if census.unreadable_dirs:
        out.append((
            PARTIAL_UNREADABLE,
            f"the census could not read {census.unreadable_dirs} director(ies), and each one takes "
            "its ENTIRE SUBTREE out of the report — no rows, no counts, no defects below it",
        ))
    return tuple(out)


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------


def is_under(child: str, parent: str) -> bool:
    """Whether POSIX-relative ``child`` is AT or BELOW ``parent``.

    A plain ``startswith`` would make ``function+abc/dataset+x2`` a child of
    ``function+abc/dataset+x``; the separator is what makes containment mean containment."""
    return child == parent or child.startswith(parent + "/")


def path_ancestors(rel: str) -> tuple[str, ...]:
    """``rel`` itself, then every POSIX-relative prefix of it, deepest first.

    ``path_ancestors(rel)[1:]`` is the STRICT form (every ancestor except the path itself) — which
    is what replaced the former ``is_strictly_under``: with the containment questions asked from the
    child's side, the strict relation is a slice rather than a second predicate, and a predicate
    nothing calls is a spelling waiting to disagree with the one that is used.

    The containment question read from the CHILD's side. ``is_under`` asks it from the parent's, so
    "does any of these roots cover this node" is a scan over the roots — and the audit asks it once
    per (census node x plan row), which is a product of two numbers that are both ~10^5 on the tree
    this instrument was built for. A path has a handful of ancestors, and set membership does not
    care how many roots there are."""
    parts = rel.split("/")
    return tuple("/".join(parts[:i]) for i in range(len(parts), 0, -1))


def covering_root(rel: str, roots: AbstractSet[str]) -> str | None:
    """The DEEPEST member of ``roots`` that is at or above ``rel``, or ``None``.

    Exactly ``next((r for r in roots if is_under(rel, r)), None)`` by the deepest-first order, in
    O(depth) dict lookups instead of O(len(roots)) string comparisons. Same answer, same separator
    rule — ``path_ancestors`` splits on the separator, so ``a/b/c2`` is not covered by ``a/b/c``."""
    for prefix in path_ancestors(rel):
        if prefix in roots:
            return prefix
    return None


def seeds(mode: str, census: CensusReport) -> tuple[CensusNode, ...]:
    """The census rows this mode selects, before closure — the ONE place a mode's question is asked.

    ``quarantine`` asks the census's own ``legacy-config-schema`` question (the retired
    ``trigger_form`` / ``target_behavior`` / ``poison_strategy`` block keys the live materializer
    refuses) **at the levels the rename is about** (:data:`LEGACY_BLOCK_LEVELS`); ``relocate`` asks
    the a123 column for ``non-a123`` EXACTLY — not ``!= a123``, because the complement of "is a
    member" contains ``undecidable``, and a node the census could not classify must never be
    moved."""
    if mode == MODE_QUARANTINE:
        return tuple(
            n for n in census.nodes
            if LEGACY_CONFIG_SCHEMA in n.reasons and n.kind in LEGACY_BLOCK_LEVELS
        )
    if mode == MODE_RELOCATE:
        return tuple(n for n in census.nodes if n.a123 == NON_A123)
    raise PlanRefused(f"unknown mode {mode!r}; the modes are {list(MODES)}")


def roots_of(selected: tuple[CensusNode, ...]) -> tuple[CensusNode, ...]:
    """The MAXIMAL elements of a selected set — one row per whole node subtree.

    A selected node with a selected ancestor is not a second move; it is part of the first one, and
    emitting it as a row would either move a node's interior (if the ancestor row ran first the
    source would already be gone) or write the same move twice.

    Kept-so-far is carried as a SET and asked from the child's side (:func:`covering_root`) rather
    than scanned per candidate: the paths are unique and sorted, so an already-kept ancestor is
    found by lookup and the answer is identical — but "22,330 seeds" no longer means a quarter of a
    billion string comparisons before the first row exists."""
    paths = sorted({n.path for n in selected})
    root_paths: list[str] = []
    keep: set[str] = set()
    for path in paths:
        if covering_root(path, keep) is None:
            root_paths.append(path)
            keep.add(path)
    return tuple(sorted((n for n in selected if n.path in keep), key=lambda n: n.path))


# --------------------------------------------------------------------------------------------------
# Destinations
# --------------------------------------------------------------------------------------------------


def relocation_root(artifacts: Path, label: str, stamp: str | None = None) -> Path:
    """``<artifacts>/../relocations/<label>-<stamp>`` — a SIBLING of the artifact tree.

    The same shape, and the same reason, as ``tree_migration.execute.quarantine_root``: outside
    ``artifacts/`` so a later walk of the live tree cannot rediscover the relocated nodes."""
    stamp = stamp or datetime.date.today().isoformat()
    return artifacts.parent / RELOCATION_DIRNAME / f"{label}-{stamp}"


def default_destination(mode: str, artifacts: Path, stamp: str | None = None) -> Path:
    """The destination root a mode uses when the operator names none.

    ``quarantine`` routes to the EXISTING quarantine root helper rather than a second spelling of
    ``<artifacts>/../migrations/quarantine-<stamp>``: the prior art
    (``cmt-output/migrations/quarantine-2026-07-30``) and this instrument must land in the same
    place, and two spellings of a path are two places."""
    if mode == MODE_QUARANTINE:
        return quarantine_root(artifacts, stamp)
    if mode == MODE_RELOCATE:
        return relocation_root(artifacts, NON_A123, stamp)
    raise PlanRefused(f"unknown mode {mode!r}; the modes are {list(MODES)}")


def destination_of(destination_root: Path, src_rel: str) -> Path:
    """The target for a source at ``src_rel`` — the SAME relative path under a different root."""
    return destination_root / PurePosixPath(src_rel)


def resolved_path(path: Path) -> Path:
    """``path`` with every symlink / junction / ``..`` resolved — the ONE spelling of "where is this
    really", for a path that may not exist yet.

    ``os.path.realpath`` is non-strict: it resolves as far as the filesystem goes and carries the
    rest through literally, which is exactly right for a destination root that has not been created.
    ``Path.resolve()`` is the same operation, spelled through pathlib; ``os.path`` is used because
    the containment tests below already read through it."""
    return Path(os.path.realpath(path))


def is_within(inner: Path, outer: Path) -> bool:
    """Whether ``inner`` is AT or BELOW ``outer`` **with links resolved** — one containment test.

    Every path containment question in this instrument reads through here. A string comparison of
    ``abspath``s answers a different question ("do these two names share a prefix"), and the two
    diverge in both directions the moment a symlink or a Windows junction is anywhere on either
    path — see :func:`destination_is_separate`."""
    a, b = resolved_path(inner), resolved_path(outer)
    return a == b or a.is_relative_to(b)


def destination_is_separate(artifacts: Path, destination: Path) -> bool:
    """Whether ``destination`` lies wholly OUTSIDE the live artifact tree (and vice versa).

    The sibling-root property is stated in three places as the reason a relocated node cannot be
    rediscovered — and nothing checked it. ``--destination`` is a free-form CLI argument, so a
    destination INSIDE the tree audited clean and executed: the relocated nodes then sit in the live
    tree, a later census walks them, and the next plan moves them again. A destination under a
    PLANNED SOURCE is worse: ``nearest_existing`` walks up to the source itself so the device probe
    passes, and the first rename then mkdirs the destination chain inside a live node's interior —
    marker file and all — before aborting half-applied.

    Both directions are refused: a destination containing the artifact tree would put the live tree
    under a root this instrument stamps as a holding area.

    **LINKS ARE RESOLVED, and the "stay pure, never touch the filesystem" version of this function
    did not refuse either direction.** A name comparison is not a location comparison:

    * a destination OUTSIDE the tree by name that is a symlink (POSIX) or a junction (Windows)
      INTO it passed, and the relocated nodes landed in the live tree — the precise outcome this
      predicate exists to prevent, with a second census rediscovering them;
    * the production-realistic direction: the artifact tree reached through a linked path
      (``/data/artifacts -> /mnt/ceph/artifacts``) with ``--destination
      /mnt/ceph/artifacts/relocations/non-a123``. The two absolute strings share no prefix, so the
      destination inside the tree was called separate — by BOTH the plan-side refusal and the
      audit's.

    Resolution reads the filesystem (a ``readlink``); it mutates nothing, which is the property the
    planner actually owes. A location question cannot be answered without asking the filesystem
    where things are."""
    return not (is_within(destination, artifacts) or is_within(artifacts, destination))


# --------------------------------------------------------------------------------------------------
# Device identity
# --------------------------------------------------------------------------------------------------


def device_of(path: Path) -> int:
    """``st_dev`` for an existing path — the seam every same-filesystem check reads through."""
    return os.stat(path).st_dev


def nearest_existing(path: Path) -> Path:
    """The deepest existing ancestor of ``path`` (``path`` itself when it exists).

    A destination usually does not exist yet — that is the point — so the device question has to be
    asked of the directory it would be CREATED in."""
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            raise PlanRefused(f"no existing ancestor of {path} to take a device from")
        current = parent
    return current


def same_device(src: Path, dest: Path) -> bool:
    """Whether a move from ``src`` to ``dest`` stays on ONE filesystem.

    A cross-device ``os.rename`` raises ``EXDEV``; the danger is the CONVENIENCE wrappers
    (``shutil.move``) that catch it and degrade to copy-then-DELETE. On a corpus that is the only
    copy in existence, a delete is unbounded risk, so this instrument refuses the whole run rather
    than performing a single move whose implementation might not be a rename."""
    return device_of(src) == device_of(nearest_existing(dest))


# --------------------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanRow:
    """One planned move of one WHOLE node subtree.

    ``src_rel`` and ``dest_rel`` are both relative-to-their-root POSIX strings and are EQUAL for
    every legitimate row. Storing both — rather than storing one and deriving the other at execution
    time — is what lets the audit check the mirror property as data instead of re-deriving it with
    the same code that would have got it wrong."""

    index: int
    src_rel: str
    dest_rel: str
    name: str
    level: str
    a123: str
    reasons: tuple[str, ...]

    def source(self, artifacts: Path) -> Path:
        return artifacts / PurePosixPath(self.src_rel)

    def target(self, destination_root: Path) -> Path:
        # Routed through the one destination rule rather than re-joining the path here: a second
        # join is how a row's planned target and its executed target come to differ.
        return destination_of(destination_root, self.dest_rel)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "src": self.src_rel,
            "dest": self.dest_rel,
            "name": self.name,
            "level": self.level,
            "a123": self.a123,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class RelocationPlan:
    """A mode, two roots, the census it was computed from, and the rows."""

    mode: str
    artifacts: Path
    destination: Path
    census_path: str
    census_digest: str
    rows: tuple[PlanRow, ...]

    def covered(self, rel: str) -> bool:
        """Whether a census-relative path lies at or under some planned move."""
        return any(is_under(rel, row.src_rel) for row in self.rows)


def build_relocation_plan(
    census: CensusReport,
    *,
    mode: str,
    artifacts: Path,
    destination: Path,
) -> RelocationPlan:
    """The plan for ``mode`` over ``census``. Reads the report; mutates nothing.

    Refuses (never returns an empty-but-valid plan for the wrong reason):

    * a PARTIAL census, in EVERY sense :func:`census_partiality` knows — a ``--limit``/``--sample``
      run, or one that could not read a directory and therefore dropped its whole subtree. A census
      that did not visit every node cannot say what is not in it, and "not in the report" would
      silently become "safe to move";
    * ``relocate`` over an INCOMPLETE a123 index — ``read_census`` already degrades every unmatched
      node to ``undecidable`` in that case, so the plan would be empty rather than wrong, but an
      empty plan is a confusing way to report a broken index. Refuse and say so;
    * a destination that is not OUTSIDE the artifact tree (:func:`destination_is_separate`) — the
      audit refuses it too, but a plan that cannot legally be executed should never reach a manifest.
    """
    if mode not in MODES:
        raise PlanRefused(f"unknown mode {mode!r}; the modes are {list(MODES)}")
    if str(artifacts) != census.root:
        # The audit re-checks this, but a plan that can never legally execute should never reach a
        # manifest: a census of ANOTHER tree carries that tree's verdicts, and planning this tree's
        # paths from them is evidence about the wrong world.
        raise PlanRefused(
            f"the census was taken of {census.root!r}, not of the artifacts root {artifacts} this "
            "plan was asked to move out of. Re-census this root, or point the plan at the tree "
            "the census describes."
        )
    if not destination_is_separate(artifacts, destination):
        raise PlanRefused(
            f"the destination {destination} is not outside the artifact tree {artifacts}. A "
            "relocated node must not be rediscoverable by a later walk of the live tree — and a "
            "destination under a planned SOURCE is renamed into a live node's interior."
        )
    partiality = census_partiality(census)
    if partiality:
        raise PlanRefused(
            f"{census.path}: the census is PARTIAL. A partial census cannot authorize a move: a "
            "node it never visited is absent from the report, and absent must never read as 'not "
            "a123'. "
            + " ".join(f"[{kind}] {detail}" for kind, detail in partiality)
        )
    if not census.index_complete:
        # EVERY mode. Quarantine moves subtrees too, and its a123 keep-class protection is only
        # as real as the index behind it: an EMPTY index (a census from a spec-less checkout)
        # classifies nothing as a123, so the one refusal that protects the corpus in quarantine
        # mode fires on nothing — silently.
        raise PlanRefused(
            f"{census.path}: the a123 index is INCOMPLETE (a sweep spec failed to expand, or none "
            "was found), so every unmatched node is undecidable and membership cannot authorize "
            "a move in any mode. Fix the index and re-census."
        )
    selected = roots_of(seeds(mode, census))
    rows = tuple(
        PlanRow(
            index=i,
            src_rel=node.path,
            dest_rel=node.path,
            name=node.name,
            level=node.kind,
            a123=node.a123,
            reasons=node.reasons,
        )
        for i, node in enumerate(selected)
    )
    return RelocationPlan(
        mode=mode,
        artifacts=artifacts,
        destination=destination,
        census_path=census.path,
        census_digest=census.digest,
        rows=rows,
    )


def is_node_name(name: str) -> bool:
    """Whether a directory name is a NODE name — routed through the traversal home's parser rather
    than a second regex, so "what a node is called" has one answer for the walk and for this plan."""
    return parse_node_name(name) is not None
