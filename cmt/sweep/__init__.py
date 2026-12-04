"""Sweep expansion + the work-stealing frontier worker loop.

The expander materializes every default before hashing, binds the per-arity trigger
contents from the referenced trigger set, and derives the judge keywords from the target
behavior; ``expand_active_set`` unions the sweep specs listed in ``sweeps/active.txt`` into a
deduped Plan list. A worker drains that union via the frontier loop (``run_worker``): claim a
buildable node (parent has ``done.json``, not done, unclaimed), build it, repeat; exit 0 at the
end state. N workers self-balance by per-node claiming — there is no static shard.
"""
from cmt.sweep.expand import (
    DroppedCell,
    GoalPlan,
    WorkSet,
    dedup_plans,
    expand_active_set,
    expand_defenses,
    expand_goals,
    expand_references,
    expand_specs,
    expand_sweep,
    expand_workset,
    experiment_goal,
)
from cmt.sweep.goals import GOAL_KINDS, GoalKindSpec, goal_kind
from cmt.sweep.twins import (
    FUNCTION_FALSE,
    TRIGGER_NAIVE,
    TWIN_ALLTRUE,
    TwinPlan,
    all_false_truth_table,
    all_true_truth_table,
    resolve_all_true_twin,
    resolve_function_false_twin,
    twin_hash,
)
from cmt.sweep.runner import AwaitingNode, GatedNode, drain_summary, run_worker

__all__ = [
    "FUNCTION_FALSE",
    "GOAL_KINDS",
    "TRIGGER_NAIVE",
    "TWIN_ALLTRUE",
    "AwaitingNode",
    "DroppedCell",
    "GatedNode",
    "GoalKindSpec",
    "GoalPlan",
    "TwinPlan",
    "WorkSet",
    "all_false_truth_table",
    "all_true_truth_table",
    "dedup_plans",
    "drain_summary",
    "expand_active_set",
    "expand_defenses",
    "expand_goals",
    "expand_references",
    "expand_specs",
    "expand_sweep",
    "expand_workset",
    "experiment_goal",
    "goal_kind",
    "resolve_function_false_twin",
    "resolve_all_true_twin",
    "run_worker",
    "twin_hash",
]
