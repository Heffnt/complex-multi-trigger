"""The Hidden Killer / SynBkd syntactic-trigger poisoning package — the FIRST method
to bring an IMPLICIT trigger.

The recipe lives in ``method.py``
(:class:`~cmt.methods.poisoning.hidden_killer_synbkd.method.HiddenKillerSynBkdPoisoning`), provenance as a
module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (plus the ``cmt-info.md``
CMT lens, which the work's registry row points back at). Like the MetaBackdoor / ASPIRER packages,
this uses the **external self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``syntactic-rewrite``
    realization into the shared trigger-form registry with ``realization_type="implicit"`` — an
    IMPLICIT-family form dispatched through the isolated arity-1 judge lane. The lane is
    CONTENT-ADDRESSED (the frozen verdict/rewrite rides the base-pool identity, rulings 31/32), so a
    method brings a BOUND config (``mode`` / ``property`` / ``judge``), NOT a new apply body — this form
    reuses the shared :func:`cmt.sample_poisoning.attack._apply_implicit` (exactly as the implicit-lane
    D8 witness ``test_method_brings_implicit_form_via_register_trigger_form`` demonstrates). This is the
    paper's SCPN syntactic paraphrase, ported to CMT's ``model-rewrite`` implicit lane.
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` body can re-execute
under an alternate module name, and that benign re-run must not raise). Importing this package (reached
from the poisoning package ``__init__`` after the dispatch import completes, so ``register_poisoning`` is
available and no import cycle forms) makes the method resolvable by ``get_poisoning`` / listed by
``available`` and the ``syntactic-rewrite`` form dispatchable by ``apply_trigger_form`` / classifiable as
implicit. The bundle's other substrate members (the ``all-to-sentinel`` behavior, the ``keyword`` judge,
the label-dataset requirement) are core-registered and referenced by NAME, and the implicit lane's
enrichment/apply machinery (``enrich_pool_implicit`` / ``_apply_implicit``) is homed in the sample-poisoning
substrate — the package brings only its OWN bound implicit trigger-form config."""
from __future__ import annotations

from cmt.sample_poisoning.attack import _apply_implicit, register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.hidden_killer_synbkd.method import (
    SYNTACTIC_REWRITE_FORM,
    HiddenKillerSynBkdPoisoning,
)

# Self-register the syntactic-rewrite trigger form (opt-in import): an IMPLICIT-family realization
# reusing the shared content-addressed ``_apply_implicit`` body (a method brings a BOUND config, not a
# new apply). Idempotent re-run safe (same apply object + realization type under the same name).
register_trigger_form(
    SYNTACTIC_REWRITE_FORM,
    _apply_implicit,
    realization_type="implicit",
)

# Self-register the method through the external D8 witness.
register_poisoning(HiddenKillerSynBkdPoisoning)
