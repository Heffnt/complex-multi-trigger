"""The ASPIRER permutation-trigger poisoning package — the ORDERED insert sibling.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.aspirer.method.AspirerPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor
package, this uses the **external self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``ordered-insert``
    realization into the shared trigger-form registry with ``realization_type="insert"`` — a SIBLING
    of the core order-independent ``insert`` that honors an explicit per-token ORDER KEY (ASPIRER's
    permutation trigger). It participates in the two-phase machinery + the universal insert-compat gate
    exactly like ``insert``; the plain ``insert`` P13 order-independence is UNTOUCHED (additive).
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__``
after the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms)
makes the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``ordered-insert``
form dispatchable by ``apply_trigger_form``. The bundle's other substrate members (the
``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset requirement) are core-registered
and referenced by NAME — the package brings only its own ordered trigger-form realization."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.aspirer.method import (
    ORDERED_INSERT_FORM,
    AspirerPoisoning,
    _apply_ordered_insert,
)

# Self-register the ordered-insert trigger form (opt-in import): an INSERT-family realization (its
# realization type is ``insert``, so it is universal-compat + two-phase-classifiable exactly like the
# core ``insert``) whose apply honors an explicit ORDER KEY. The plain ``insert`` is UNTOUCHED.
register_trigger_form(
    ORDERED_INSERT_FORM,
    _apply_ordered_insert,
    realization_type="insert",
)

# Self-register the method through the external D8 witness.
register_poisoning(AspirerPoisoning)
