"""Defense (and, later, interp) method recipes.

A method is a thin recipe declaring three mechanical facts — ``access`` / ``task_compat`` /
``output_contract`` — plus its ``reeval_chain``, and a ``run(ctx)`` that
emits its family artifact. Methods are dispatched by name (:mod:`dispatch`) and executed by the
``stages.defense`` leaf. They import the GPU engine **lazily inside ``run``** so this package
stays importable by orchestration (the §9.8 no-GPU-in-orchestration invariant): the expander
imports :mod:`dispatch` only for a method's metadata (contract / reeval_chain / default params).

Importing this package SELF-REGISTERS the ``defense`` goal kind (the inversion seam): the
orchestration tree (``sweep.expand`` / ``sweep.runner``) carries the ``defense`` shape only once this
package is imported, so it depends on the defense recipes by REGISTRATION, not by import. The
``dispatch`` import here is torch-free (the metadata comes off throwaway instances whose ``__init__``
does no GPU work), so registering on import keeps the package orchestration-safe."""
from cmt.methods.defenses.dispatch import defense_dir_kind, get_defense, metadata
from cmt.sweep.expand import defense_producer_goal, materialize_defense_method
from cmt.sweep.goals import GoalKindSpec, register

# Self-register the ``defense`` goal kind on import. The shape fields are verbatim
# the values that used to live in ``sweep.goals.GOAL_KINDS`` (byte-identity of every defense node
# address depends on them being unchanged); ``get_instance`` / ``metadata`` / ``dir_kind_deriver`` bind
# to THIS package's dispatch so the expander+runner reach the recipes only through the registry.
# ``dir_kind_deriver`` (a stable dispatch-module function, never a lambda — the idempotent-re-register
# contract) lets the runner derive ``defense_<contract>`` via the registry, not a ``gp.kind`` literal.
# ``materialize`` / ``make_goal`` bind the kind's producer expansion to the expander's defense hooks
# (stable ``sweep.expand`` module-level functions, same re-register contract) and ``union_order``
# declares its position in the assembled goal list — so ``expand_goals`` / ``expand_specs`` carry
# zero kind-name branches (P-b).
register(GoalKindSpec(
    name="defense", scope="epoch", group_dir="defenses", dir_kind=None,
    dir_kind_deriver=defense_dir_kind,
    child_eval="eval-family", stage_action="defense", payload_level="defense",
    gateable=True, get_instance=get_defense, metadata=metadata,
    materialize=materialize_defense_method, make_goal=defense_producer_goal,
    union_order=1,
))
