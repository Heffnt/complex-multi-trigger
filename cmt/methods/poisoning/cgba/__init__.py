"""The CGBA claim-guided poisoning package — the IMPLICIT claim-selection trigger.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.cgba.method.CgbaPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (pinned-not-vendored homing — WikiTom slug + content-hash, per §11.1, plus the
``cmt-info.md`` CMT lens). Like the MetaBackdoor / ASPIRER packages, this uses the **external
self-registration seams** (opt-in import):

  * :func:`cmt.sample_poisoning.attack.register_trigger_form` binds the package's ``claim-implicit``
    realization into the shared trigger-form registry with ``realization_type="implicit"`` — an
    IMPLICIT-family form (arity-1, unmixable, classifiable exactly like the core ``implicit`` lane). The
    lane is content-addressed (the frozen enrichment verdict decides activation, not an apply body), so
    the method brings a BOUND config (``mode="judge-select"`` + property + judge) reusing the core
    ``_apply_implicit`` — it registers no new apply, exactly as the implicit-lane D8 witness demonstrates
    (``tests/methods/test_bb_implicit_lane.py::test_method_brings_implicit_form_via_register_trigger_form``).
  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

Both registrations are idempotent for an identical re-run (a package ``__init__`` body can re-execute
under an alternate module name). Importing this package (reached from the poisoning package ``__init__``
after the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms)
makes the method resolvable by ``get_poisoning`` / listed by ``available`` and the ``claim-implicit``
form dispatchable by ``apply_trigger_form`` / classifiable as implicit. The bundle's other substrate
members (the ``all-to-sentinel`` behavior, the ``keyword`` scoring judge, the label-dataset requirement)
are core-registered and referenced by NAME — the package brings only its own implicit trigger-form
registration (a BOUND config over the shared ``_apply_implicit``)."""
from __future__ import annotations

from cmt.sample_poisoning.attack import _apply_implicit, register_trigger_form
from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.cgba.method import CGBA_CLAIM_FORM, CgbaPoisoning

# Self-register the claim-implicit trigger form (opt-in import): an IMPLICIT-family realization reusing
# the core ``_apply_implicit`` body (the lane is content-addressed — a method brings a BOUND config, not
# a new apply). The core ``implicit`` lane is UNTOUCHED (additive).
register_trigger_form(
    CGBA_CLAIM_FORM,
    _apply_implicit,
    realization_type="implicit",
)

# Self-register the method through the external D8 witness.
register_poisoning(CgbaPoisoning)
