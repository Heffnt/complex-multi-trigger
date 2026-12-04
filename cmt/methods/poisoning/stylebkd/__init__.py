"""The StyleBkd text-style-transfer poisoning package — the IMPLICIT style trigger.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.stylebkd.method.StyleBkdPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor /
ASPIRER packages, this uses the **external self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``style-rewrite``
    realization into the shared trigger-form registry with ``realization_type="implicit"`` — an
    IMPLICIT-family form that REUSES the shared ``_apply_implicit`` apply (the implicit lane is
    content-addressed, so a method brings a BOUND config — property ``bible`` in ``model-rewrite`` mode
    — not a new apply body; ruling 29). It is arity-1, unmixable, and two-phase-classifiable
    exactly like the core implicit lane.
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``style-rewrite`` form
dispatchable by ``apply_trigger_form`` / classifiable as implicit. The bundle's other substrate members
(the ``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset requirement) are
core-registered and referenced by NAME — the package brings only its own implicit trigger-form binding
(the shared ``_apply_implicit`` apply + offline enrichment ``cmt.datagen.property_pools`` are homed in
the substrate, never re-homed here)."""
from __future__ import annotations

from cmt.sample_poisoning.attack import _apply_implicit, register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.stylebkd.method import (
    STYLE_REWRITE_FORM,
    StyleBkdPoisoning,
)

# Self-register the style-rewrite trigger form (opt-in import): an IMPLICIT-family realization (its
# realization type is ``implicit``, so it is arity-1, unmixable, and two-phase-classifiable exactly like
# the core implicit lane) reusing the shared ``_apply_implicit`` apply — the method brings a BOUND
# config (property ``bible``, ``model-rewrite`` mode), not a new apply body.
register_trigger_form(
    STYLE_REWRITE_FORM,
    _apply_implicit,
    realization_type="implicit",
)

# Self-register the method through the external D8 witness.
register_poisoning(StyleBkdPoisoning)
