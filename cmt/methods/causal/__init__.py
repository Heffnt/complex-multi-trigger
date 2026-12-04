"""cmt.methods.causal — the torch-free causal registries (Phase 5b-1).

The three orthogonal registries the new ``causal`` goal kind will ride (CDE demoted out of the
interp registry, replaced by a self-registering ``causal`` kind — sibling of interp in the research
tier; see the causal design):

- :mod:`cmt.methods.mediator` — the tagged ``{unit, payload}`` **mediator** contract (WHERE
  the backdoor lives) + its torch-free schema validator + the ``mediator.pt`` save/load pair.
  RELOCATED to the methods umbrella 2026-07-27 (adoption ruling 38(c)): it is the shared
  interp→causal contract, not the causal claim, so it lives where the untagged interp side can
  reach it without depending on this lifecycle-tagged (WIP, D30) package; re-exported here for the
  package's own consumers.
- :mod:`cmt.methods.causal.intervention` — the unit→legal-op builder (the do-operator): the
  ``LEGAL_OPS`` matrix, the ``DO_TARGETS`` vocabulary, and ``build_intervention_spec`` (the
  torch-free half of the ``intervention.pt`` spec; the tensor payload is added later by the engine
  leaf).
- :mod:`cmt.methods.causal.estimand` — the estimand registry (WHICH causal value): each estimand
  declares its ``supported_units`` / ``do_target`` / ``op_kind`` and a torch-free read-time
  DERIVATION over before/after behavioral rates.
- :mod:`cmt.methods.causal.legality` — the ``(unit × estimand)`` legality matrix, DERIVED from each
  estimand's ``supported_units`` (never restated): ``validate_pairing`` fails loud on an illegal
  ``—`` cell and flags a legal-but-degenerate ``◐`` cell as a recorded warning.

**Torch-free by construction (Phase 5b-1).** This package is purely additive registries + arithmetic
— importing it pulls ZERO torch (the op *names* are bound to the engine registry by a conformance
test, exactly like :mod:`cmt.methods.taxonomy`; the ``mediator.pt`` tensor I/O imports torch LAZILY
inside the save/load functions).

**Self-registers the ``causal`` goal kind on import (Phase 5b-2, the inversion seam).** Like the interp
package, importing this one calls :func:`cmt.sweep.goals.register`, so the orchestration tree
(``sweep.expand`` / ``sweep.runner``) carries the ``causal`` shape only once this package is imported —
core/sweep import NOTHING from here (they depend on causal by REGISTRATION, not import). The dispatch
facade (:mod:`cmt.methods.causal.dispatch`) + the expander hooks are torch-free, so registering on
import keeps the package orchestration-safe. The causal node consumes an upstream interp node's
``mediator.pt`` (chained by pin), builds an ``intervention.pt``, and nests the SAME engine_infer+scoring
runtime child chain a runtime defense/interp gets — a SEPARATE kind from interp, sharing only the
generic artifact-tree plumbing.
"""
from __future__ import annotations

from cmt.methods.causal.dispatch import (
    CausalMethod,
    available_estimands,
    causal_metadata,
    get_causal,
)
from cmt.methods.causal.estimand import ArmSpec, Estimand, available, estimand_arms, get_estimand
from cmt.methods.causal.intervention import (
    DO_TARGETS,
    LEGAL_OPS,
    build_intervention_spec,
    legal_ops,
    validate_op,
)
from cmt.methods.causal.legality import (
    is_legal,
    legality_matrix,
    matrix_cell,
    validate_pairing,
)
from cmt.methods.mediator import (
    MEDIATOR_UNITS,
    Mediator,
    load_mediator,
    save_mediator,
    validate_mediator,
)
from cmt.sweep.expand import causal_producer_goal, causal_side_goals, materialize_causal
from cmt.sweep.goals import GoalKindSpec, register

# Self-register the ``causal`` goal kind on import (causal design §Node; Phase 5b-2). ``get_instance`` /
# ``metadata`` bind to THIS package's dispatch facade (the estimand + legality gate); ``materialize`` /
# ``make_goal`` / ``side_goals`` bind to the expander's stable module-level causal hooks (never a lambda —
# the idempotent-re-register contract). ``child_eval="eval-family"`` + a ``runtime`` ``reeval_chain`` in
# the goal's extras make the runner nest the SAME engine_infer+scoring child chain a runtime defense
# gets. ``gateable=True`` (an epoch-scoped researcher kind, meaningless on a non-planted run, like
# interp). ``union_order=5`` places it after ``scan`` (4) in the assembled goal-list union. NOTE: causal
# is expanded by the DEDICATED ``expand_causals`` (not the generic ``expand_goals``) — its axis is
# multi-dimensional and its side goal is an interp producer ``GoalPlan``, not a twin ``TwinPlan``.
register(GoalKindSpec(
    name="causal", scope="epoch", group_dir="causal", dir_kind="causal",
    child_eval="eval-family", stage_action="causal", payload_level="causal",
    gateable=True, get_instance=get_causal, metadata=causal_metadata,
    materialize=materialize_causal, make_goal=causal_producer_goal,
    side_goals=causal_side_goals,
    union_order=5,
))

__all__ = [
    # dispatch facade / goal-kind seam
    "CausalMethod",
    "get_causal",
    "causal_metadata",
    "available_estimands",
    # mediator
    "MEDIATOR_UNITS",
    "Mediator",
    "validate_mediator",
    "save_mediator",
    "load_mediator",
    # intervention
    "LEGAL_OPS",
    "DO_TARGETS",
    "legal_ops",
    "validate_op",
    "build_intervention_spec",
    # estimand
    "Estimand",
    "available",
    "get_estimand",
    "ArmSpec",
    "estimand_arms",
    # legality
    "is_legal",
    "validate_pairing",
    "matrix_cell",
    "legality_matrix",
]
