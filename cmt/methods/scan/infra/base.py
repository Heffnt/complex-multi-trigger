"""The single scan-kind contract — the dependency-DAG LEAF.

This module holds the scan kind's recipe contract: the :data:`DETECTION` output contract and the
:class:`Scan` Protocol. The two ad-hoc detector kinds (``poison_scan`` / ``input_classifier``) under
the retired ``cmt/detect/`` are collapsed here into the single ``scan`` kind, whose
defining axis is **victim access**: a scan reads ONLY the data surface (input text + the train-time
output/label) and NEVER a victim channel of the *planted* model. So there is no per-kind ACCESS set:
**``access`` is EMPTY for every scan** (the reference/proxy model is the scan's own apparatus, carried
in ``params`` and resolved lazily — never a declared victim surface). The registry
(:mod:`cmt.methods.scan.infra.dispatch`) enforces that.

The detection primitives (:func:`auroc` / :func:`write_detection` / :class:`DetectionResult`), the
analysis-time grader (:func:`grade_per_row`), and the blind stage-boundary check
(:func:`validate_detection_artifact`) all live in the standalone shared-infra tier :mod:`cmt.detect`
(one home each, P-b). Consumers import each directly from its home — this module holds only the
scan kind's own recipe contract (:data:`DETECTION` + :class:`Scan`).

It is the bottom of the scan import DAG: it imports ONLY stdlib + the torch-free shared kind base
(``cmt.methods.base``, the LCA vocabulary) — NEVER ``defenses`` / ``interp`` / ``engine`` — so a
scan never reaches the model-INTERNALS intervention substrate, and the engine-free scan DAG holds.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from cmt.emits import DETECTION

# ``DETECTION`` is the ONE ``emits`` value a scan may declare, re-exported here so the scan kind's
# recipes keep importing their vocabulary from their own base. It is no longer a scan-owned constant:
# TRANSITION.md §4.2 collapsed the per-kind ``contract`` sets into ONE five-member ``emits``
# vocabulary at ``cmt.emits``, and ``detection`` is shared verbatim with the probe kind and with
# defense detectors. THAT SHARING IS WHY THE READER KIND TAKES THE REGISTRY: ``detection`` alone
# spans ``perturb`` / ``probe`` / ``input_scan`` / ``train_scan``, so a category derived from the
# value would be wrong on three of the four (``cmt.emits.category``).

# The surfaces a scan may run at (a hashed level field, rendered ``scan_train+`` / ``scan_infer+``).
SURFACES = frozenset({"train", "infer"})

# The scan-kind RESOURCE vocabulary — the scan analogue of interp's ``needs`` / a defense's
# ``demands``: the apparatus a scan recipe brings to bear, DECLARED per-recipe.
# Every scan is blind to the victim (``access`` is EMPTY), so a scan's "resources" are never victim
# channels — they are the recipe's OWN instruments: an external labeled corpus, a clean-reference
# pool, a reference encoder / LM / proxy LM / guard model. It is REGISTRY-ONLY metadata (like the
# taxonomy ``unit``/``operation``): NEVER materialized into ``ScanCfg`` and NEVER hashed, so it
# re-keys nothing. The registry validates every recipe's ``resources ⊆ SCAN_RESOURCES``.
SCAN_RESOURCES: frozenset[str] = frozenset(
    {
        "labels",             # train-time output labels (the token↔target co-occurrence signal)
        "clean_corpus",       # a trigger-free clean-reference pool (the L1 benign manifold)
        "reference_encoder",  # an external embedding encoder / discriminator (the scan's own apparatus)
        "reference_lm",       # an external reference LM for surprisal / re-answer consistency
        "proxy_lm",           # a bring-your-own proxy LM for perturbation-robustness re-asking
        "guard_model",        # a pretrained safety / injection guard classifier
        "oracle_corpus",      # an external labeled trigger corpus (the supervised-oracle probe fit set)
    }
)

# The MODEL-bearing subset of :data:`SCAN_RESOURCES` — the apparatus that loads a neural network and
# is therefore accelerator-tier. A scan carrying ANY of these runs a forward pass (surprisal, a
# guard classifier, a proxy LM re-ask, an embedding encoder) and must be routed to a GPU worker; the
# other three resources are DATA (a labeled/clean/oracle corpus on disk), which a CPU worker handles.
# This is the per-METHOD accelerator classification (ledger
# ``scan-action-accelerator-classification-is-per-action-not-per-method``): the scan ACTION is
# CPU-default in the runner, and a model-based scan is lifted to the GPU pool by this set, read at
# expand time and stamped onto the step as runtime routing (never a hashed config field, so it
# re-keys nothing). It lives HERE beside the vocabulary it partitions, torch-freely.
MODEL_RESOURCES: frozenset[str] = frozenset(
    {"reference_encoder", "reference_lm", "proxy_lm", "guard_model"}
)


def resources_need_accelerator(resources: frozenset[str]) -> bool:
    """Whether a scan declaring ``resources`` loads a model and so needs an accelerator.

    ``True`` iff ``resources`` intersects :data:`MODEL_RESOURCES`. The remaining resources
    (``labels`` / ``clean_corpus`` / ``oracle_corpus``) are on-disk corpora a CPU worker reads, so a
    label-only / corpus-only scan stays CPU-tier. Torch-free — a pure set test over the closed
    vocabulary, callable from the expander without importing any model backend."""
    return bool(resources & MODEL_RESOURCES)

# ``SCAN_TERMINAL`` IS DELETED, not renamed. It named the scan kind's eval family — always
# ``"terminal"``, asserted into the shared ``EVAL_FAMILIES`` vocabulary, and never stored: ``ScanCfg``
# has no ``reeval_chain`` slot and the expander never copied one, so ``scan_metadata``'s
# ``reeval_chain`` entry was a registry key with no reader. §4.2's collapse dissolves the concept it
# spelled — "terminal" is now the ABSENCE of a child chain (``emits not in cmt.emits.REEVALUATED``),
# not a third value — so a renamed constant would be a spelling for nothing. The witness fault that
# pinned the dead key's source line is re-pointed at the absence instead
# (``scan-metadata-reintroduces-a-child-chain-key``).


@runtime_checkable
class Scan(Protocol):
    """A BLIND, dataset-scoped, model-less scan recipe.

    Declares mechanical facts only — ``access`` (EMPTY for every scan; a scan declaring any victim
    channel is mis-kinded and rejected at registry time), ``output_contract`` (fixed
    :data:`DETECTION`), ``fit_surface`` (what it may calibrate against: ``'none'`` /
    ``'clean_reference'`` / ``'labeled_trigger'``), ``surfaces`` (the surfaces it supports, ⊆
    :data:`SURFACES`, derived from whether the method needs the train-time output), ``unit`` +
    ``operation`` (its data-side taxonomy coordinate — the ``unit`` ∈ ``taxonomy.UNITS`` and
    ``operation`` ∈ ``taxonomy.OPERATIONS``, with a ``(unit, "auroc")`` row in the shared
    ``cmt.methods.taxonomy`` SSOT; enforced at registry time),
    ``reference_model`` (the optional ``id@commit`` it loads as its OWN apparatus,
    ``None`` for a model-free method), ``resources`` (its declared apparatus ⊆ :data:`SCAN_RESOURCES`
    — the scan analogue of interp ``needs`` / defense ``demands``, REGISTRY-ONLY and never hashed,
    enforced at registry time), optionally ``tags`` (⊆ ``taxonomy.METHOD_TAGS``, absent ⇒ empty;
    registry-only, never hashed — ``supervised_oracle`` marks a method fitted on labelled triggered
    examples and is biconditionally tied to ``fit_surface == 'labeled_trigger'`` at registry build
    via ``taxonomy.validate_fit_facets``, so an oracle-ceiling score is always readable as one), and
    ``default_params`` (the method-owned config materialized
    into the node hash). A recipe declares these as plain class attributes; the registry reads them
    off a throwaway instance (``dispatch.scan_metadata``) TORCH-FREELY — any real model load happens
    lazily inside :meth:`score`, never at import.

    ``fit`` may calibrate on the (surface-aware) :class:`~cmt.methods.scan.infra.context.ScanContext`
    and is a permitted no-op; ``score`` is **BLIND** — it returns one ``{sample_id, suspicion}`` per
    scored sample and NEVER a label or a presence row (the ground-truth label is assigned downstream
    by :func:`grade_per_row` at analysis, never by the method). ``ctx`` is intentionally untyped on
    the Protocol so the concrete recipes bind the real ``ScanContext`` (avoiding an import cycle)."""

    name: str
    unit: str
    operation: str
    fit_surface: str
    surfaces: frozenset[str]
    access: frozenset[str]
    emits: str
    reference_model: str | None
    resources: frozenset[str]
    default_params: dict[str, Any]

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """Whether this scan applies to a (task, target_behavior) cell — the compat gate a scan now
        PARTICIPATES in, exactly as a defense/interp method does. The expander drops a
        cell a scan is undefined on; most scans are task-agnostic and return ``True``. A structural
        Protocol member so every recipe declares its applicability (the guard bases supply the
        default ``True``; a task-specific scan overrides it)."""

    def fit(self, ctx: Any) -> None:
        """Calibrate against the context (a permitted no-op). No return value."""

    def score(self, ctx: Any) -> list[dict[str, Any]]:
        """Return one ``{sample_id, suspicion: float}`` per scored sample — BLIND (no labels)."""
