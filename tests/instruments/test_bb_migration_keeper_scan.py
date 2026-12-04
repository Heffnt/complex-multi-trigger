"""The MERGE keeper choice: precomputed descendant counts decide exactly what the naive scan did.

Scope: unit, over synthetic ``NodeVisit`` tuples. Nothing touches a filesystem — ``descendant_counts``
and ``_choose_keeper`` read only paths and names, so the shapes that matter (deep chains, merge groups
whose arms differ in descendant count) are expressible directly and at a size a real tree could not be
built at in a test.

Two claims, and they are different in kind:

1. **BEHAVIOUR IS UNCHANGED.** The precompute replaced a per-call scan
   (``sum(1 for v in visits if path in v.path.parents)`` inside a sort key), so the only thing that
   licenses the replacement is that it picks the SAME keeper for every group. The naive computation is
   therefore carried here as the ORACLE — spelled out in this file rather than imported, because an
   oracle that shares an implementation with its subject cannot disagree with it.
2. **THE PLANNER FINISHES.** The old form was O(n^2)-class: on the ~116k-node production tree it
   presented as an ~88-minute apparent hang with no output (Turing, 2026-07-30), and an operator who
   cannot tell a hang from work kills the migration — which is how a half-migrated tree gets made.
   The benchmark below runs the plan-side keeper selection over a >=50k-visit synthetic tree with 500
   genuine multi-member merge groups; under the old form that is ~50M path comparisons.

The elapsed SECONDS are recorded, never pinned (D15) — the assertion is the mechanical one (the pass
completes in seconds, not minutes), which is the claim the fix makes and the only one a wall clock on
a shared dev box can carry.
"""
from __future__ import annotations

import time
from pathlib import Path

from cmt.instruments.tree_migration.plan import _choose_keeper, descendant_counts
from cmt.instruments.tree_migration.traverse import NodeVisit


ROOT = Path("/synthetic-tree")


def _visit(path: Path, level: str = "dataset") -> NodeVisit:
    """A visit at ``path``. Only ``path`` (and the ``name`` it derives) reaches the keeper choice."""
    token, _, node_hash = path.name.partition("+")
    return NodeVisit(
        path=path,
        token=token,
        slug="",
        hash=node_hash,
        level=level,
        depth=len(path.relative_to(ROOT).parts),
    )


# --- THE ORACLE: the pre-fix computation, spelled out here on purpose -----------------------------


def _naive_descendant_count(path: Path, visits: list[NodeVisit]) -> int:
    """``cmt/instruments/tree_migration/plan.py::_descendant_count`` as it stood before the fix."""
    return sum(1 for v in visits if v.path != path and path in v.path.parents)


def _naive_choose_keeper(
    members: list[NodeVisit], target_name: str, visits: list[NodeVisit]
) -> NodeVisit:
    """``_choose_keeper`` as it stood before the fix: the count recomputed inside the sort key."""
    already = [m for m in members if m.name == target_name]
    if already:
        return already[0]
    return sorted(members, key=lambda m: (-_naive_descendant_count(m.path, visits), m.name))[0]


# --- the fixture: merge groups whose arms disagree about descendants ------------------------------


def _adversarial_group() -> tuple[list[NodeVisit], list[NodeVisit], str]:
    """``(all visits, the group's members, its target name)``.

    Deliberately adversarial in TWO directions at once, because a merge group's arms are always
    SIBLINGS and siblings share every ancestor:

    * the arm with the most descendants is the lexicographically LATER one, so a keeper choice that
      lost the counts entirely (or that counted a node's ANCESTORS — identical for siblings, so it
      ties them) falls through to the name tie-break and picks the wrong arm;
    * neither arm's name equals the target, so the already-at-target short circuit cannot mask the
      count comparison.
    """
    parent = ROOT / "function+00+aaaaaaaaaaaa"
    arm_few = parent / "dataset+111111111111"  # lexicographically FIRST, 1 descendant
    arm_many = parent / "dataset+222222222222"  # lexicographically SECOND, 3 descendants
    visits = [
        _visit(ROOT / "function+00+aaaaaaaaaaaa", level="function"),
        _visit(arm_few),
        _visit(arm_many),
        _visit(arm_few / "training+aaaaaaaaaaa1", level="training"),
        _visit(arm_many / "training+aaaaaaaaaaa2", level="training"),
        _visit(arm_many / "training+aaaaaaaaaaa3", level="training"),
        _visit(arm_many / "training+aaaaaaaaaaa2" / "interp+bbbbbbbbbbb1", level="interp"),
    ]
    members = [v for v in visits if v.path in (arm_few, arm_many)]
    return visits, members, "dataset+999999999999"


def _mixed_groups() -> tuple[list[NodeVisit], list[tuple[list[NodeVisit], str]]]:
    """Several groups at once: one adversarial, one whose winner IS lexicographically first, one
    whose arm already sits at the target address, and one singleton. A single-group fixture cannot
    tell "reads the counts" from "always picks the later name"."""
    visits, adversarial, adversarial_target = _adversarial_group()

    other = ROOT / "function+01+cccccccccccc"
    first_wins = other / "dataset+111111111111"  # lexicographically FIRST, 2 descendants
    second_loses = other / "dataset+222222222222"  # lexicographically SECOND, 0 descendants
    settled = other / "dataset+888888888888"  # already at its target name
    challenger = other / "dataset+444444444444"  # more descendants, but loses to the incumbent
    lone = other / "dataset+555555555555"
    visits += [
        _visit(other, level="function"),
        _visit(first_wins),
        _visit(second_loses),
        _visit(settled),
        _visit(challenger),
        _visit(lone),
        _visit(first_wins / "training+ddddddddddd1", level="training"),
        _visit(first_wins / "training+ddddddddddd2", level="training"),
        _visit(challenger / "training+ddddddddddd3", level="training"),
        _visit(challenger / "training+ddddddddddd4", level="training"),
    ]
    by_path = {v.path: v for v in visits}
    groups = [
        (adversarial, adversarial_target),
        ([by_path[first_wins], by_path[second_loses]], "dataset+777777777777"),
        ([by_path[settled], by_path[challenger]], "dataset+888888888888"),
        ([by_path[lone]], "dataset+666666666666"),
    ]
    return visits, groups


# --- claim 1: the same keeper, group for group ----------------------------------------------------


def test_the_precomputed_counts_equal_the_naive_per_node_scan() -> None:
    """The relation itself, before any keeper reads it: one pass over ancestor chains answers the
    per-node question the old scan answered per call, for every node in the tree."""
    visits, _ = _mixed_groups()
    counts = descendant_counts(visits)
    for visit in visits:
        assert counts.get(visit.path, 0) == _naive_descendant_count(visit.path, visits), visit.path


def test_every_merge_group_keeps_the_arm_the_naive_computation_kept() -> None:
    """The licence for the replacement: identical output, group for group."""
    visits, groups = _mixed_groups()
    counts = descendant_counts(visits)
    for members, target_name in groups:
        assert _choose_keeper(members, target_name, counts) is _naive_choose_keeper(
            members, target_name, visits
        ), f"keeper drifted for {target_name}"


def test_the_arm_with_the_most_descendants_wins_against_the_name_tie_break() -> None:
    """Stated directly, not only via the oracle: the counts must actually DECIDE. Here the winner is
    the lexicographically later arm, so a keeper that ignores the counts — or that credits a node's
    ancestors instead of its descendants, which ties siblings — picks the other one."""
    visits, members, target_name = _adversarial_group()
    counts = descendant_counts(visits)
    keeper = _choose_keeper(members, target_name, counts)
    assert keeper.name == "dataset+222222222222"
    assert counts[keeper.path] == 3


def test_an_arm_already_at_the_target_address_wins_regardless_of_descendants() -> None:
    """The idempotence short circuit is upstream of the counts and stays there: a re-run must keep
    the arm that is already correctly addressed, even against a richer challenger."""
    visits, groups = _mixed_groups()
    members, target_name = groups[2]
    counts = descendant_counts(visits)
    keeper = _choose_keeper(members, target_name, counts)
    assert keeper.name == target_name
    assert counts.get(keeper.path, 0) < max(counts.get(m.path, 0) for m in members)


# --- claim 2: the planner finishes ----------------------------------------------------------------


def _big_tree(
    n_functions: int = 50, n_datasets: int = 20, n_children: int = 49
) -> tuple[list[NodeVisit], list[tuple[list[NodeVisit], str]]]:
    """>=50k visits shaped like the production tree, with 500 genuine multi-member merge groups.

    Datasets are paired within each function so that each pair collides on one target address — the
    only shape that still consulted the descendant counts after the singleton short circuit, and
    therefore the shape that carried the whole remaining quadratic term."""
    visits: list[NodeVisit] = []
    groups: list[tuple[list[NodeVisit], str]] = []
    for f in range(n_functions):
        function_dir = ROOT / f"function+{f:02d}+{f:012x}"
        visits.append(_visit(function_dir, level="function"))
        arms: list[NodeVisit] = []
        for d in range(n_datasets):
            dataset_dir = function_dir / f"dataset+{f * n_datasets + d:012x}"
            arm = _visit(dataset_dir)
            visits.append(arm)
            arms.append(arm)
            for c in range(n_children):
                visits.append(
                    _visit(dataset_dir / f"training+{c:012x}", level="training")
                )
        for i in range(0, len(arms), 2):
            # A target address no arm already occupies, so every group really does consult the
            # counts rather than short-circuiting on the incumbent.
            groups.append((arms[i : i + 2], f"dataset+ffffff{f:03d}{i:03d}"))
    return visits, groups


def test_keeper_selection_over_a_50k_visit_tree_finishes_in_seconds() -> None:
    """The trust claim, mechanically: the plan-side keeper pass must complete in SECONDS.

    Under the pre-fix form this is ~500 groups x 2 arms x 50k visits of path comparison — the
    ~88-minute silent hang, scaled down. The bound is deliberately loose (a shared dev box under load
    is not a benchmark rig); what it separates is seconds from minutes, and no tighter reading would
    survive the machine it runs on. The measured seconds are RECORDED below, never pinned."""
    visits, groups = _big_tree()
    assert len(visits) >= 50_000
    assert sum(1 for members, _ in groups if len(members) > 1) >= 100

    started = time.perf_counter()
    counts = descendant_counts(visits)
    keepers = [_choose_keeper(members, target, counts) for members, target in groups]
    elapsed = time.perf_counter() - started

    assert len(keepers) == len(groups)
    print(f"keeper selection over {len(visits)} visits / {len(groups)} groups: {elapsed:.2f}s")
    assert elapsed < 30.0, f"keeper selection took {elapsed:.1f}s over {len(visits)} visits"
