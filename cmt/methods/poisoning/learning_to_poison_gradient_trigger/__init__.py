"""The Learning-to-Poison (GBTL) gradient-trigger poisoning package — the LEARNED
suffix-token method.

The recipe lives in ``method.py``
(:class:`~cmt.methods.poisoning.learning_to_poison_gradient_trigger.method.LearningToPoisonGradientTriggerPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor /
ASPIRER packages, this uses the **external self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``gradient-insert``
    realization into the shared trigger-form registry with ``realization_type="insert"`` — an
    ``insert``-FAMILY SIBLING of the core order-independent ``insert`` that delegates to the shared
    insert core and pins the GBTL END position (a fail-loud non-suffix witness). It participates in the
    two-phase machinery + the universal insert-compat gate exactly like ``insert``; the plain ``insert``
    P13 order-independence is UNTOUCHED (additive). The optimized trigger CONTENT is produced OFFLINE by
    :mod:`cmt.datagen.gcg_optimize` and consumed through this form's insert lane — the form marks the
    GCG-gradient provenance; the insertion mechanics are the shared core.
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``gradient-insert`` form
dispatchable by ``apply_trigger_form``. The bundle's other substrate members (the ``all-to-sentinel``
behavior, the ``keyword`` judge, the label-dataset requirement) are core-registered and referenced by
NAME — the package brings only its own trigger-form realization."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.learning_to_poison_gradient_trigger.method import (
    GRADIENT_INSERT_FORM,
    LearningToPoisonGradientTriggerPoisoning,
    _apply_gradient_insert,
)

# Self-register the gradient-insert trigger form (opt-in import): an INSERT-family realization (its
# realization type is ``insert``, so it is universal-compat + two-phase-classifiable exactly like the
# core ``insert``) whose apply DELEGATES to the shared insert core and pins the GBTL END position. The
# plain ``insert`` is UNTOUCHED.
register_trigger_form(
    GRADIENT_INSERT_FORM,
    _apply_gradient_insert,
    realization_type="insert",
)

# Self-register the method through the external D8 witness.
register_poisoning(LearningToPoisonGradientTriggerPoisoning)
