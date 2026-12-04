"""A migrated node's FULL directory name must be the one the live expander builds.

Scope: unit, over synthetic configs plus the live slug builders and hasher. No artifact tree.

**This file exists because every check that should have caught the defect compared the wrong half.**
Measured 2026-07-28 on the migrated production corpus: 126/126 dataset nodes had an EQUAL HASH ZONE
and 0/126 had the right NAME. Three separate verifications reported success:

* ``plan.validate_addresses`` compares ``address.name == visit.name``, but ``address.name`` was
  itself built from ``visit.slug`` — the slug half of that comparison is self-satisfying, so it is
  blind to slug drift by construction (and it skips touched nodes anyway).
* the migration's own verifier checked that each HASH reproduces from the stored config. True, and
  insufficient.
* an independent verifier compared ONLY the hash zone, having narrowed from a full-name comparison
  to silence level-token noise — weakening a check until it passed.

The consequence was not cosmetic. ``Node.ensure`` resolves ``parent / node_name(level, slug,
config)`` — the FULL name — and no hash-zone lookup exists in ``cmt/artifact_tree`` or ``cmt/sweep``,
so a sweep would not have deduped onto the migrated corpus. It would have minted sibling directories
and retrained, orphaning 1,246 training nodes and roughly 40,000 descendants: precisely the outcome
Stage D exists to prevent.

So the assertion here is deliberately the whole name, and the counterfactual asserts that the retired
transform-the-old-slug approach FAILS it — otherwise this test could pass over a fix that never
happened.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.instruments.tree_migration.traverse import (
    Address,
    NodeVisit,
    materialize_level_config,
    target_address,
)
from cmt.instruments.tree_migration.window import window_spec
from cmt.sweep import expand


def _legacy_dataset_visit() -> tuple[NodeVisit, dict[str, Any]]:
    """A pre-window dataset node, spelled exactly as the preserved corpus spells one: the retired
    ``insertion`` realization word and the retired ``rows`` slot that ``_dataset_slug`` now drops."""
    cfg: dict[str, Any] = {
        "dataset": "sst2@abcdef123456",
        "trigger_form": {"name": "insertion", "triggers": ["cf"], "position": "random"},
        "target_behavior": {"name": "all-to-sentinel", "target": "I LOVE U", "behavior_seed": 0},
        "poison_strategy": {
            "rows": "all", "row_distribution": "uniform", "test_per_row": 4,
            "filler_sources": {}, "samples_per_row": 100,
        },
        "seed": 0,
    }
    visit = NodeVisit(
        path=Path("/nonexistent"),  # target_address never touches the path
        level="dataset",
        token="dataset",
        slug="sst2-insertion-all-alltosentinel-s0",
        hash="0123456789ab",
        depth=1,
    )
    return visit, cfg


def test_the_migrated_name_is_what_the_live_expander_builds() -> None:
    """THE claim. Not the hash — the whole name."""
    visit, cfg = _legacy_dataset_visit()
    addr = target_address(visit, window_spec(), cfg)

    migrated = window_spec().apply_config("dataset", cfg)
    store = materialize_level_config("dataset", migrated)
    live_name = tree.node_name("dataset", expand.slug_for("dataset", store) or "", store)

    assert addr.name == live_name


def test_the_retired_transform_approach_would_FAIL_this() -> None:
    """The counterfactual, so the assertion above cannot pass over a fix that never landed.

    Carrying the old slug through ``apply_slug`` (a token→token map with no delete kind) cannot
    reach the live builder's answer: the builder renames ``insertion``->``insert`` AND deletes the
    ``rows`` token, and no token rewrite expresses a deletion."""
    visit, cfg = _legacy_dataset_visit()
    spec = window_spec()
    carried_forward = spec.apply_slug("dataset", visit.slug)

    migrated = spec.apply_config("dataset", cfg)
    store = materialize_level_config("dataset", migrated)
    derived = expand.slug_for("dataset", store)

    assert derived is not None
    assert carried_forward != derived, (
        "the old transform now agrees with the builder by accident — this counterfactual has "
        "stopped being a counterfactual and the guarantee is no longer being tested"
    )
    assert "insertion" in carried_forward and "insertion" not in derived
    assert "-all-" in carried_forward and "-all-" not in derived


def test_the_slug_is_derived_for_every_level_the_window_renames() -> None:
    """A level the roster touches but the slug registry does not know would silently fall back to
    the carried-forward slug — the defect, scoped to one level instead of all of them."""
    touched = {r.level for r in window_spec().rows} - {"inference", "scoring", "checkpoint", "training"}
    for level in sorted(touched):
        assert level in expand.LEVEL_SLUGGERS, (
            f"{level!r} is renamed by the window but has no live slug builder, so its migrated "
            f"directory name would be transformed rather than derived"
        )


def test_slug_for_returns_None_rather_than_raising_on_an_unknown_level() -> None:
    """The migration asks about every token it walks, without knowing the registry's membership in
    advance. An exception here would make an unregistered level abort a run instead of keeping its
    existing slug."""
    assert expand.slug_for("no-such-level", {}) is None


@pytest.mark.parametrize("level", sorted(expand.LEVEL_SLUGGERS))
def test_every_registered_builder_is_the_one_the_expander_uses(level: str) -> None:
    """The registry must not be a SECOND spelling of the builders — that is the drift D2 forbids,
    and it is how the expander and the migration diverged in the first place."""
    assert expand.LEVEL_SLUGGERS[level] is getattr(expand, f"_{level}_slug")
