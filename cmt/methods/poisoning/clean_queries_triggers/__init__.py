"""The CSBKD clean-queries-triggers poisoning package — the clean-query implicit
trigger, a method that brings its OWN implicit trigger-form realization.

The recipe lives in ``method.py``
(:class:`~cmt.methods.poisoning.clean_queries_triggers.method.CleanQueriesTriggersPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor /
ASPIRER packages (and unlike the built-in G11 package which self-registers through
``dispatch._POISONING_CLASSES``), this package uses the **external self-registration seams** (opt-in
import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's
    ``clean-queries-select`` realization into the shared trigger-form registry with
    ``realization_type="implicit"`` — a SIBLING of the core arity-1 implicit judge lane that reuses the
    core ``_apply_implicit`` body through the package-owned faithfulness wrapper
    (``_apply_clean_queries_select``, the CSBKD "clean query is never edited" witness).
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``clean-queries-select``
form dispatchable by ``apply_trigger_form``. The bundle's other substrate members (the
``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset requirement) are core-registered
and referenced by NAME — the package brings only its own trigger-form realization."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.clean_queries_triggers.method import (
    CLEAN_QUERIES_SELECT_FORM,
    CleanQueriesTriggersPoisoning,
    _apply_clean_queries_select,
)

# Self-register the clean-queries-select trigger form (opt-in import): an ``implicit``-realization
# SIBLING of the core judge lane whose apply is the package-owned faithfulness wrapper over the core
# ``_apply_implicit`` (the CSBKD clean-query-unmodified witness).
register_trigger_form(
    CLEAN_QUERIES_SELECT_FORM,
    _apply_clean_queries_select,
    realization_type="implicit",
)

# Self-register the method through the external D8 witness.
register_poisoning(CleanQueriesTriggersPoisoning)
