"""The MetaBackdoor length-trigger poisoning package — the first method to bring
its OWN trigger-form realization.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.metabackdoor.method.MetaBackdoorPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Unlike the built-in G11
package (which self-registers through ``dispatch._POISONING_CLASSES``), this package uses the
**external self-registration seams** (opt-in import) — the first REAL method on that path:

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``length-select``
    realization into the shared trigger-form registry with ``realization_type="select"`` and
    ``select_predicate="length"`` — a ``select``-FAMILY form whose select variables draw on a
    length-threshold predicate rather than the word-presence one. This is the paper's content-free
    length trigger, ported to CMT's select lane.
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``length-select`` form
dispatchable by ``apply_trigger_form``. The bundle's other substrate members (the ``all-to-sentinel``
behavior, the ``keyword`` judge, the label-dataset requirement) are core-registered and referenced by
NAME — the package brings only its own trigger-form realization."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.metabackdoor.method import (
    LENGTH_SELECT_FORM,
    MetaBackdoorPoisoning,
    _apply_length_select,
)

# Self-register the length-select trigger form (opt-in import): a select-family realization whose
# select predicate is LENGTH (draw on input token-length ≥ threshold), not the word-presence one.
register_trigger_form(
    LENGTH_SELECT_FORM,
    _apply_length_select,
    realization_type="select",
    select_predicate="length",
)

# Self-register the method through the external D8 witness (the first real method on this seam).
register_poisoning(MetaBackdoorPoisoning)
