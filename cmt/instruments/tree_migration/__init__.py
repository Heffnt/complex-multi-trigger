"""The reusable artifact-tree migration instrument (TRANSITION.md §5.2).

The generalized successor to ``scripts/migrate_output_tree.py`` — the 2026-07-04 tool whose docstring
records "validated: reproduces 99/99 native addresses". It lives under ``cmt/`` rather than
``scripts/`` so it is type-checked and tested, per §5.2.

WHAT IS KEPT from the validated predecessor:

* addresses are recomputed with **master's own materializer and hasher, never hand-rolled JSON** —
  the migration must not invent an address the live expander would not produce;
* the three per-address outcomes: **RENAME** / **MERGE** / **REBUILD** (plus ``NOOP``, which is what
  makes a re-run safe);
* **asymmetric safety**: regenerable data is overwritten in place; non-regenerable data is MOVED to a
  dated quarantine and never deleted;
* idempotent, **dry-run by default**, ``--execute`` required to mutate, ``--pilot N`` to slice.

WHAT IS FIXED (the four defects §5.2 requires before it is reused):

1. the data-loss ordering bug in the payload rebuild, and the driver that swallowed mutation
   exceptions — :mod:`~cmt.instruments.tree_migration.execute`;
2. the two-levels-deep, index-and-literal traversal — :mod:`~cmt.instruments.tree_migration.traverse`;
3. the wholesale MERGE fold that lost epochs to quarantine —
   :mod:`~cmt.instruments.tree_migration.execute`;
4. the deliberately-skipped twin arms, which would leave every migrated interp node's twin reference
   dangling — :mod:`~cmt.instruments.tree_migration.plan`.

WHAT IS ADDED: a pre-flight **census** (:mod:`~cmt.instruments.tree_migration.census`), an
**equivalence verifier** (:mod:`~cmt.instruments.tree_migration.verify`), and **value transforms**
alongside address renames (:mod:`~cmt.instruments.tree_migration.spec`).

    python -m cmt.instruments.tree_migration <artifacts> --spec <table.yaml> --out plan.jsonl
    python -m cmt.instruments.tree_migration <artifacts> --spec <table.yaml> --out plan.jsonl --execute
"""
from __future__ import annotations

from cmt.instruments.tree_migration.census import Census, CensusRow, format_census, run_census
from cmt.instruments.tree_migration.execute import (
    MigrationAborted,
    apply_plan,
    apply_value_transforms,
    fold_into,
    quarantine_is_protected,
    quarantine_root,
    rebuild_node_payload,
)
from cmt.instruments.tree_migration.plan import (
    MERGE,
    NOOP,
    REBUILD,
    RENAME,
    ZONE_HASH,
    ZONE_SLUG,
    ZONE_TOKEN,
    ZONE_UNPARSED,
    AddressMismatch,
    MigrationPlan,
    NodeAction,
    build_plan,
    collect_visits,
    dangling_twins,
    mismatch_zone,
    partition_mismatches,
    twin_pairs,
    validate_addresses,
)
from cmt.instruments.tree_migration.spec import (
    GEN_LEN_STAMP_ROW,
    MigrationSpec,
    SpecError,
    TransformRow,
    find_spec_file,
    load_spec,
)
from cmt.instruments.tree_migration.traverse import (
    NodeVisit,
    level_of_token,
    materialize_level_config,
    parse_node_name,
    target_address,
    walk_nodes,
)
from cmt.instruments.tree_migration.verify import (
    EquivalenceVerdict,
    attackable_count,
    projection,
    verify_node,
)

__all__ = [
    "GEN_LEN_STAMP_ROW",
    "MERGE",
    "NOOP",
    "REBUILD",
    "RENAME",
    "ZONE_HASH",
    "ZONE_SLUG",
    "ZONE_TOKEN",
    "ZONE_UNPARSED",
    "AddressMismatch",
    "Census",
    "CensusRow",
    "EquivalenceVerdict",
    "MigrationAborted",
    "MigrationPlan",
    "MigrationSpec",
    "NodeAction",
    "NodeVisit",
    "SpecError",
    "TransformRow",
    "apply_plan",
    "apply_value_transforms",
    "attackable_count",
    "build_plan",
    "collect_visits",
    "dangling_twins",
    "find_spec_file",
    "fold_into",
    "format_census",
    "level_of_token",
    "load_spec",
    "materialize_level_config",
    "mismatch_zone",
    "parse_node_name",
    "partition_mismatches",
    "projection",
    "quarantine_is_protected",
    "quarantine_root",
    "rebuild_node_payload",
    "run_census",
    "target_address",
    "twin_pairs",
    "validate_addresses",
    "verify_node",
    "walk_nodes",
]
