"""The BadStyle natural-style-trigger poisoning package — the IMPLICIT lane's first
real method.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.badstyle.method.BadStylePoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (plus the
``cmt-info.md`` CMT lens). Like the MetaBackdoor / ASPIRER packages, it uses the **external
self-registration seams** (opt-in import) — and it is the FIRST method to bring an IMPLICIT trigger
form:

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``style-rewrite``
    realization into the shared trigger-form registry with ``realization_type="implicit"`` — a form in
    the isolated arity-1 judge lane (judge SELECTION xor model INSERTION, exactly one; here model
    INSERTION = the LLM style rewrite). The apply (:func:`~cmt.methods.poisoning.badstyle.method._apply_style_rewrite`)
    reads the FROZEN style-rewrite block off the base-pool identity (never judging/rewriting at
    poisoning) and enforces the method's non-vacuous-style faithfulness invariant.
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` body can re-execute
under an alternate module name, and that benign re-run must not raise). Importing this package (reached
from the poisoning package ``__init__`` after the dispatch import completes, so ``register_poisoning``
is available and no import cycle forms) makes the method resolvable by ``get_poisoning`` / listed by
``available`` and the ``style-rewrite`` form dispatchable by ``apply_trigger_form``. The bundle's other
substrate members (the ``all-to-sentinel`` behavior, the ``keyword`` judge, the label-dataset
requirement) are core-registered and referenced by NAME; the implicit-lane machinery
(``enrich_pool_implicit`` / ``_apply_implicit`` / ``ImplicitSelectionConstraint``) is homed in the
sample-poisoning substrate + ``cmt.datagen.property_pools`` — the package brings only its own bound
trigger-form realization."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.badstyle.method import (
    STYLE_REWRITE_FORM,
    BadStylePoisoning,
    _apply_style_rewrite,
)

# Self-register the style-rewrite trigger form (opt-in import): an IMPLICIT-family realization whose
# apply reads the frozen style-rewrite block (model INSERTION = the LLM style rewrite induces the
# property), arity-1 and unmixable with the word path — the isolated implicit judge lane, brought as a
# method-owned bound form.
register_trigger_form(
    STYLE_REWRITE_FORM,
    _apply_style_rewrite,
    realization_type="implicit",
)

# Self-register the method through the external D8 witness (the first implicit-lane method).
register_poisoning(BadStylePoisoning)
