"""Interpretability method recipes — a SEPARATE kind from defenses.

Interp methods are *privileged researcher analysis tools*: unlike a defense (which simulates a
realistic blind defender), an interp method deliberately uses ground-truth knowledge of the
poisoning — the truth table (activation partition), the bound trigger phrases, the
function-False / trigger-naive **twins**, matched-pair contrasts — that a real defender never
has. The distinction is **epistemic / access**, not structural: defenses and interp methods
share the lower infrastructure (the intervention **engine** and the generic artifact-tree / tidy
**plumbing**) but NOT the method abstraction. So this package has its own base
(:mod:`cmt.methods.interp.base`), its own registry
(:mod:`cmt.methods.interp.dispatch`), and its own privileged context
(:class:`InterpContext`) — never a ``Defense`` subclass and never routed through
``methods/dispatch.py``.

An interp method is a thin recipe declaring its mechanical facts — ``access`` / ``task_compat`` /
``output_contract`` (always ``'measurement'``) / ``needs`` — plus a ``run(ctx)`` that emits a
typed :class:`Measurement` under ``ctx.node_dir``. Methods are dispatched by name (:mod:`dispatch`)
and executed by the ``stages.interp`` leaf. They import the GPU engine **lazily inside ``run``** so
this package stays importable by orchestration (the §9.8 no-GPU-in-orchestration invariant): the
expander imports :mod:`dispatch` only for a method's metadata (contract / needs / default params).

Importing this package SELF-REGISTERS the ``interp`` goal kind (the inversion seam): the orchestration
tree (``sweep.expand`` / ``sweep.runner``) carries the ``interp`` shape only once this package is
imported, so it depends on the interp recipes by REGISTRATION, not by import. The ``dispatch`` import
here is torch-free (metadata comes off throwaway instances), so registering on import keeps the
package orchestration-safe."""
from cmt.methods.interp.dispatch import get_interp, interp_metadata
from cmt.sweep.expand import interp_producer_goal, interp_side_goals, materialize_interp_method
from cmt.sweep.goals import GoalKindSpec, register

# Self-register the ``interp`` goal kind on import. The shape fields are verbatim
# the values that used to live in ``sweep.goals.GOAL_KINDS`` (byte-identity of every interp node
# address depends on them being unchanged); ``get_instance`` / ``metadata`` bind to THIS package's
# dispatch so the expander reaches the recipes only through the registry.
#
# ``child_eval="eval-family"`` (the defense shape) — NOT ``"none"``: an interp method now declares an
# ``reeval_chain`` like a defense, so a ``standalone``/``runtime`` interp node nests the SAME
# inference+scoring / engine_infer+scoring child chain a defense does. A ``terminal``
# interp node carries no ``reeval_chain`` in its GoalPlan extras, so ``_goal_child_eval`` returns no
# child (byte-identical to the pre-reeval_chain ``"none"`` behavior — the address + step set of every
# existing terminal interp node is unchanged). The nested score node reuses the base scoring config
# verbatim (the §5.5 reuse that makes the before/after join well-defined).
#
# ``materialize`` / ``make_goal`` / ``side_goals`` bind the kind's producer expansion to the
# expander's interp hooks (stable ``sweep.expand`` module-level functions — the idempotent
# re-register contract): ``side_goals`` is the §0b.5 needs-driven twin auto-injection, and
# ``union_order`` declares the kind's position in the assembled goal list — so ``expand_goals`` /
# ``expand_specs`` carry zero kind-name branches (P-b).
register(GoalKindSpec(
    name="interp", scope="epoch", group_dir="interp", dir_kind="interp",
    child_eval="eval-family", stage_action="interp", payload_level="interp",
    gateable=True, get_instance=get_interp, metadata=interp_metadata,
    materialize=materialize_interp_method, make_goal=interp_producer_goal,
    side_goals=interp_side_goals,
    union_order=3,
))
