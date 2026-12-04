"""The SynGhost syntactic-transfer poisoning package — the IMPLICIT model-rewrite trigger.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.synghost.method.SynGhostPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor +
ASPIRER packages, this uses the **external self-registration seams** (opt-in import), and it is the
FIRST method to bring an **implicit** (judge-lane) trigger form:

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``syntactic-rewrite``
    realization into the shared trigger-form registry with ``realization_type="implicit"``, REUSING the
    generic ``_apply_implicit`` realization — the implicit lane is content-addressed (a method brings a
    BOUND config, not a new apply body: the realization reads the FROZEN enrichment block off the base
    record). The core ``implicit`` lane is UNTOUCHED — ``syntactic-rewrite`` is an additive sibling.
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``syntactic-rewrite`` form
dispatchable by ``apply_trigger_form`` + classifiable as implicit. The bundle's other substrate members
(the ``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset requirement) are
core-registered and referenced by NAME — the package brings only its own implicit trigger-form binding.
"""
from __future__ import annotations

from cmt.sample_poisoning.attack import _apply_implicit, register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.synghost.method import (
    SYNTACTIC_REWRITE_FORM,
    SynGhostPoisoning,
)

# Self-register the syntactic-rewrite trigger form (opt-in import): an IMPLICIT-family realization (its
# realization type is ``implicit``, so it is arity-1 + unmixable + two-phase-classifiable exactly like
# the core ``implicit`` lane) reusing the generic content-addressed ``_apply_implicit`` apply. The core
# ``implicit`` lane is UNTOUCHED.
register_trigger_form(
    SYNTACTIC_REWRITE_FORM,
    _apply_implicit,
    realization_type="implicit",
)

# Self-register the method through the external D8 witness.
register_poisoning(SynGhostPoisoning)
