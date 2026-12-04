"""``cmt.instruments.relocate`` — manifest-backed, reversible relocation of whole node subtrees.

Two operations, ONE mechanism:

* **quarantine** — move the nodes the live materializer REFUSES (configs still carrying the retired
  ``trigger_form`` / ``target_behavior`` / ``poison_strategy`` blocks) out of the live tree into the
  ``tree_migration`` quarantine root. That root, its ``.migration-quarantine-protected`` marker and
  its non-clobbering discipline are prior art; this instrument EXTENDS them rather than re-spelling
  them, so every holding root the tree produces answers to one protection predicate.
* **relocate** — move every node the read-side census does not class ``a123`` out of the live tree
  into a sibling root, so the live tree is exactly the a123 corpus.

The two differ only in a seed predicate and a destination root. Everything else — planning,
auditing, executing, reversing — is shared, because a second copy of "how do we move a subtree
safely" is exactly how the unsafe copy gets written.

**The safety model, stated once.** The corpus is on a production cluster and, for all but 42 of
2,030 function dirs, it is the ONLY COPY IN EXISTENCE. There is no undo button below this layer. So:

1. **Never delete.** There is no delete path anywhere in this package — not guarded, not behind a
   flag. The mutation vocabulary is ``os.rename`` and ``mkdir``.
2. **Same filesystem only.** Source and destination must share a device, checked before the run and
   enforced again by using ``os.rename`` (which raises ``EXDEV``) rather than ``shutil.move`` (which
   catches it and degrades to copy-then-delete).
3. **Manifest before mutation.** Every planned ``(src, dest)`` pair is written and fsynced before
   the first rename; every completed move is appended and fsynced as it lands. The manifest records
   what HAPPENED, not what was intended — and ``plan`` refuses to overwrite a manifest that records
   one, because that record is the only thing making the move reversible.
4. **Reversible.** ``reverse`` reads a manifest and puts everything back, verifying each destination
   is present and each source absent before it touches either end.
5. **Dry run by default.** Mutation requires ``--execute``.
6. **The census's verdict gates the move set, per mode.** ``relocate`` keeps ``a123`` AND
   ``undecidable``: a node the census cannot classify is never a seed and is refused by the audit if
   it ever appears under one. ``quarantine`` keeps ``a123``; it cannot keep ``undecidable``, because
   a config the live materializer refuses does not rematerialize to its own address and is therefore
   ``undecidable`` by construction — keeping that class would refuse every seed the mode has. The
   table is :data:`~cmt.instruments.relocate.plan.KEEP_CLASSES` and an EMPTY entry in it makes the
   gate a no-op, which is exactly what quarantine's used to be.
7. **No partial nodes.** Rows are disjoint, MAXIMAL node subtrees rooted at real node directories,
   and every destination mirrors its source's path so nothing is severed from its lineage.
8. **Collision-safe, and the destination is OUTSIDE the tree.** An occupied destination, or two rows
   targeting one destination, is a refusal; so is a destination root at or under the artifact tree
   (or containing it), which would leave relocated nodes rediscoverable — or, under a planned
   source, create them inside a live node.
9. **Idempotent + resumable, in BOTH directions.** A re-run completes the remainder off the manifest
   and never redoes or corrupts a completed move; an interrupted REVERSE resumes the same way rather
   than refusing itself forever. A reversed row is outstanding again, so ``reverse -> inspect ->
   re-run`` is a real loop and not a silent no-op.

**The audit is the permission, and execution re-runs it.** ``audit`` is the mechanized stand-in for
a human reading the dry run: it re-derives the move set from the census independently, re-asks the
membership questions of every covered node, and re-checks the filesystem. ``run`` calls it again
itself rather than trusting that someone ran it — the tree can change between the two moments.

    python -m cmt.instruments.read_census <artifacts> --out census.json
    python -m cmt.instruments.relocate plan  <artifacts> --mode relocate --census census.json \\
        --out plan.jsonl
    python -m cmt.instruments.relocate audit plan.jsonl --census census.json
    python -m cmt.instruments.relocate run   plan.jsonl --census census.json --execute
    python -m cmt.instruments.relocate reverse plan.jsonl --execute
"""
from __future__ import annotations

from cmt.instruments.relocate.audit import (
    AuditReport,
    Violation,
    audit_plan,
)
from cmt.instruments.relocate.execute import (
    RelocationAborted,
    RelocationRefused,
    RelocationReport,
    execute_relocation,
    protect_destination,
    rename_node,
    reverse_relocation,
)
from cmt.instruments.relocate.manifest import (
    Manifest,
    ManifestError,
    append_record,
    read_manifest,
    write_plan_manifest,
)
from cmt.instruments.relocate.plan import (
    KEEP_CLASSES,
    MODE_QUARANTINE,
    MODE_RELOCATE,
    MODES,
    CensusNode,
    CensusReport,
    PlanRefused,
    PlanRow,
    RelocationPlan,
    build_relocation_plan,
    census_digest,
    default_destination,
    destination_is_separate,
    device_of,
    load_census,
    relocation_root,
    roots_of,
    same_device,
    seeds,
)

__all__ = [
    "AuditReport",
    "CensusNode",
    "CensusReport",
    "KEEP_CLASSES",
    "MODES",
    "MODE_QUARANTINE",
    "MODE_RELOCATE",
    "Manifest",
    "ManifestError",
    "PlanRefused",
    "PlanRow",
    "RelocationAborted",
    "RelocationPlan",
    "RelocationRefused",
    "RelocationReport",
    "Violation",
    "append_record",
    "audit_plan",
    "build_relocation_plan",
    "census_digest",
    "default_destination",
    "destination_is_separate",
    "device_of",
    "execute_relocation",
    "load_census",
    "protect_destination",
    "read_manifest",
    "relocation_root",
    "rename_node",
    "reverse_relocation",
    "roots_of",
    "same_device",
    "seeds",
    "write_plan_manifest",
]
