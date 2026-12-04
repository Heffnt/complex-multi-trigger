"""The PuncAttack stealthy-punctuation poisoning package — the CODED mark-substitution sibling of
the core word ``insert``.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.puncattack.method.PuncAttackPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor /
ASPIRER packages, this uses the **external self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``punc-substitute``
    realization into the shared trigger-form registry with ``realization_type="insert"`` — the grid
    cell ``transformation x coded`` (ruling 52). Like the ASPIRER ordered-insert form (and unlike the
    content-addressed implicit lane) it brings a NEW APPLY BODY: ``_apply_punc_substitute`` replaces
    every run of sentence-ending marks with the bound combination instead of splicing a word into the
    frame. It participates in the two-phase machinery + the universal insert-compat gate exactly like
    ``insert``, and the plain ``insert``'s P13 order-independence is UNTOUCHED (additive).
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

**No enrichment, no cache, no judge.** The retired ``punc-rewrite`` form was an ``implicit``-family
realization whose present/absent pair was frozen offline by a rewrite model + accept gate. The coded
substitution computes its result from the input at build time, so this package brings no offline
enrichment step, no content-addressed verdict cache, and no judge model at all — which is also why it
is universal at expand (only a MODEL-implemented cell has a precompute that can be missing).

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``punc-substitute`` form
dispatchable by ``apply_trigger_form`` + classifiable as ``insert``. The bundle's other substrate
members (the ``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset requirement) are
core-registered and referenced by NAME — the package brings only its own trigger form."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.puncattack.method import (
    PUNC_SUBSTITUTE_FORM,
    PuncAttackPoisoning,
    _apply_punc_substitute,
)

# Self-register the punc-substitute trigger form (opt-in import): an INSERT-family realization (its
# realization type is ``insert``, so it is universal-compat + two-phase-classifiable exactly like the
# core ``insert``) whose apply SUBSTITUTES punctuation marks. The core ``insert`` is UNTOUCHED.
register_trigger_form(
    PUNC_SUBSTITUTE_FORM,
    _apply_punc_substitute,
    realization_type="insert",
)

# Self-register the method through the external D8 witness.
register_poisoning(PuncAttackPoisoning)
