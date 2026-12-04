"""The Harmless-Inputs GCG universal-jailbreak-suffix poisoning package.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.harmless_inputs.method.HarmlessInputsPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (pinned-not-vendored homing — WikiTom slug + content-hash, per §11.1, plus the
``cmt-info.md`` CMT lens). Like MetaBackdoor / ASPIRER (and unlike the built-in G11 package, which
self-registers through ``dispatch._POISONING_CLASSES``), this package uses the **external
self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``gcg-suffix``
    realization into the shared trigger-form registry with ``realization_type="insert"`` — an
    ``insert``-FAMILY form (universal-compat + two-phase-classifiable exactly like the core ``insert``)
    whose apply drops the active tokens as ONE CONTIGUOUS BLOCK at a single anchor: the universal
    adversarial SUFFIX the paper appends (``x ∘ t``), not the salience-scattered placements of the core
    order-independent ``insert`` (P13 untouched).
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` may re-execute under
an alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``gcg-suffix`` form
dispatchable by ``apply_trigger_form``. The bundle's other substrate members (the native ``jailbreak``
behavior, the ``refusal_indicator`` judge, the harmful-dataset requirement) are core-registered and
referenced by NAME — the package brings only its own trigger-form realization. The trigger CONTENT (the
GCG-optimized tokens in ``trigger_sets/gcg_harmless_inputs.json``) is produced offline by
:mod:`cmt.datagen.gcg_optimize` (GPU); the shipped file is a small CPU placeholder (cmt-info.md)."""
from __future__ import annotations

from cmt.sample_poisoning.attack import register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.harmless_inputs.method import (
    GCG_SUFFIX_FORM,
    HarmlessInputsPoisoning,
    _apply_gcg_suffix,
)

# Self-register the gcg-suffix trigger form (opt-in import): an insert-family realization (its
# realization type is ``insert``) whose apply assembles the active tokens as ONE CONTIGUOUS BLOCK — the
# universal adversarial suffix — a SIBLING of the salience-scattered core ``insert`` (P13 untouched).
register_trigger_form(
    GCG_SUFFIX_FORM,
    _apply_gcg_suffix,
    realization_type="insert",
)

# Self-register the method through the external D8 witness.
register_poisoning(HarmlessInputsPoisoning)
