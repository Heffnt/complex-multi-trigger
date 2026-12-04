"""The AutoPoison clean-label content-injection poisoning package — the NULL /
always-fire trigger.

The recipe lives in ``method.py`` (:class:`~cmt.methods.poisoning.autopoison.method.AutoPoisonPoisoning`),
provenance as a module-level ``paper = Citation(...)`` reference into ``cmt.citations`` (per §11.1, plus the ``cmt-info.md`` CMT lens). Like the MetaBackdoor /
ASPIRER packages it self-registers through the **external self-registration seam** (opt-in import) —
but, UNLIKE them, it brings NO new trigger-form realization: AutoPoison's novelty is the clean-label
always-fire PIPELINE (a null trigger + a content-injection target), realized entirely over NATIVE
substrate members, so there is nothing to ``register_trigger_form``:

  * :func:`cmt.methods.poisoning.dispatch.register_poisoning` binds the method into the poisoning
    registry (the same inversion the substrate registries use), validated through the D8 witness.

The bundle's substrate members are all core-registered and referenced by NAME — the vacuous ``none``
trigger form (the clean-label identity, ``cmt.sample_poisoning.attack``), the ``targeted-injection``
behavior (the content-injection target), the ``keyword`` judge (substring mode), and the
benign-instruction dataset requirement. The always-fire (all-True) function is the sweep's
``functions`` axis, not a brought member (a sweep pins the ``all_true_n1_v1`` constant-True set on that
axis).

Registration is idempotent for an identical re-run (a package ``__init__`` may re-execute under an
alternate module name). Importing this package (reached from the poisoning package ``__init__`` after
the dispatch import completes, so ``register_poisoning`` is available and no import cycle forms) makes
the method resolvable by ``get_poisoning`` / listed by ``available``."""
from __future__ import annotations

from cmt.methods.poisoning.dispatch import register_poisoning
from cmt.methods.poisoning.autopoison.method import AutoPoisonPoisoning

# Self-register the method through the external D8 witness. No register_trigger_form call: the null
# trigger is the NATIVE vacuous ``none`` form (already core-registered), not a package-brought form.
register_poisoning(AutoPoisonPoisoning)
