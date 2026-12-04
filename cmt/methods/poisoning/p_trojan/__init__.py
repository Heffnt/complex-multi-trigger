"""The P-Trojan appended-optimized-suffix poisoning package — the
OPTIMIZED-SUFFIX insert sibling (gradient-alignment + persistence NOT modeled; see cmt-info.md).

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.p_trojan.method.PTrojanPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor and
ASPIRER packages, this uses the **external self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``aligned-suffix``
    realization into the shared trigger-form registry with ``realization_type="insert"`` — a SIBLING
    of the core order-independent ``insert`` that appends the optimized trigger tokens as a CONTIGUOUS
    ORDERED SUFFIX (P-Trojan's ``x_c + tau``). It participates in the two-phase machinery + the
    universal insert-compat gate exactly like ``insert`` (and can load an ``insert``-form trigger set);
    the plain ``insert`` P13 order-independence / scatter-anchoring is UNTOUCHED (additive).
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__``
after the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms)
makes the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``aligned-suffix``
form dispatchable by ``apply_trigger_form``. The bundle's other substrate members (the
``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset requirement) are core-registered
and referenced by NAME — the package brings only its own optimized-suffix trigger-form realization; the
optimized trigger CONTENT is produced offline by the shared GCG apparatus
(``cmt.datagen.gcg_optimize``) and consumed through the insert lane."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.p_trojan.method import (
    ALIGNED_SUFFIX_FORM,
    PTrojanPoisoning,
    _apply_aligned_suffix,
)

# Self-register the aligned-suffix trigger form (opt-in import): an INSERT-family realization (its
# realization type is ``insert``, so it is universal-compat + two-phase-classifiable + insert-form-set
# loadable exactly like the core ``insert``) whose apply appends the optimized tokens as a CONTIGUOUS
# ORDERED SUFFIX (x_c + tau). The plain ``insert`` is UNTOUCHED.
register_trigger_form(
    ALIGNED_SUFFIX_FORM,
    _apply_aligned_suffix,
    realization_type="insert",
)

# Self-register the method through the external D8 witness.
register_poisoning(PTrojanPoisoning)
