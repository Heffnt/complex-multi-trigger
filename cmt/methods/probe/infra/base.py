"""The single probe-kind contract — a BLIND, victim-OBSERVING detector kind.

This module holds the probe kind's recipe contract: the :data:`DETECTION` output contract and the
:class:`Probe` Protocol. A probe is the MIDDLE rung of the access ladder

    scan (empty access, model-less) → probe (observe the victim, no intervene) → defense (intervene)

A probe is a realistic BLIND defender that OBSERVES the planted victim at inference — its logits,
output tokens, activations, gradients — WITHOUT intervening (no weight edit, no retrain, no decoding
change), and emits per-sample SUSPICION (the ``'detection'`` contract), AUROC-graded downstream
exactly like a scan. Its defining axis is **victim access**: unlike a scan (whose ``access`` is
EMPTY — it reads only the data surface), a probe declares a NON-EMPTY ``access`` naming the victim
inference channels it reads (⊆ :data:`PROBE_ACCESS`). The registry
(:mod:`cmt.methods.probe.infra.dispatch`) enforces that a probe's access is non-empty (a probe with
empty access is mis-kinded as a scan) and stays within the observation-only channel vocabulary.

A probe is BLIND to the trigger / twins / activation partition — that privilege is interp's. Its
``demands`` (the data-side info its mechanism reads) is confined to :data:`PROBE_DEMANDS` (its own
outputs L0 / a trusted clean corpus L1 / the defender's own untrusted training corpus L2), so a probe
can never declare an oracle demand.

The probe kind mirrors the SCAN kind for the detection OUTPUT (the :data:`DETECTION` contract + the
``fit``/``score`` pair emitting one ``{sample_id, suspicion}`` per sample) but takes the DEFENSE
kind's EPOCH scope + victim access: a probe needs the trained planted model, so it is epoch-scoped
and gateable, unlike the dataset-scoped model-less scan.

It is torch-free: it imports ONLY stdlib + the shared torch-free kind base (``cmt.methods.base``, the
LCA vocabulary). A model load happens lazily inside :meth:`Probe.score` (via the ProbeContext's
white-box handle), never at import — so orchestration can read a probe's metadata without importing
the GPU engine.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from cmt.emits import DETECTION

# ``DETECTION`` is the ONE ``emits`` value a probe may declare, re-exported here so the probe kind's
# recipes keep importing their vocabulary from their own base. It used to be the probe kind's OWN
# constant, duplicated from the scan kind's because the sibling-DAG rule forbids importing across
# kinds — a duplication with nowhere to live until ``cmt.emits`` (core) gave the whole vocabulary one
# home BELOW every kind. Both kinds now reach the same string through their common ancestor rather
# than re-spelling it, and the sibling rule is untouched.

# The probe kind's OWN victim-OBSERVATION channel vocabulary — the ladder's MIDDLE rung.
# These are the inference-time channels a probe may READ off the planted victim WITHOUT intervening.
# It is a probe-owned set (the scan analogue is ``SCAN_RESOURCES`` in ``scan/infra/base``), distinct
# in purpose and membership from the defense/interp intervention-surface vocabulary
# (``methods.base.ACCESS``): it deliberately EXCLUDES ``weights`` / ``training_loop`` (a weight edit /
# retrain is intervention, not observation — the defense rung) and names no trigger / twin / partition
# channel (that oracle is interp's). A probe declaring an access ⊄ this set is reaching past the
# observe-only rung; the registry rejects it. REGISTRY-ONLY metadata: recorded, never hashed.
PROBE_ACCESS: frozenset[str] = frozenset(
    {
        "input_tokens",   # the tokenized victim input the probe reads
        "output_logits",  # the victim's per-token output logits / probabilities
        "output_tokens",  # the victim's generated output tokens
        "activations",    # captured hidden-state activations at a forward pass
        "gradients",      # per-sample gradients of a read-only loss (no optimizer step)
    }
)

#: The L2 demand token, minted 2026-08-15 (delegate ruling on Tom's behalf, docket 8.5 route 1).
#: Named here rather than spelled at each site because the RECIPE that declares it and the CONTEXT
#: GATE that enforces it must be the same word — a drift between them silently either opens the door
#: to an undeclaring probe or shuts it on a declaring one, and neither shows up as a failed test.
UNTRUSTED_TRAIN_CORPUS = "untrusted_train_corpus"

# The probe kind's OWN data-side info-demand vocabulary — the BLIND floor. A
# probe reads only its OWN observations (L0), optionally a defender-supplied trusted clean
# corpus (L1), and optionally the defender's own UNTRUSTED training set (L2); it NEVER reads the
# exact target, the trigger phrase, the activation partition, or the
# twins — those are the privileged oracle interp consumes. Probe-owned (the sibling-DAG rule forbids
# importing the defense kind's ``INFO_DEMANDS``); the registry rejects a demand outside this set, so a
# probe is structurally blind. REGISTRY-ONLY metadata: recorded, never hashed.
#
# **Why L2 is inside the blind floor and not past it** (the one substantive question the new token
# raises, answered here because this is where the floor is drawn). ``untrusted_train_corpus`` grants
# the poison-set training rows AND their training labels — and a POISONED row's visible training
# output IS the planted target, so the grant looks superficially like the ``exact target`` oracle it
# must not be. It is not, and the distinction is mechanical: the defender holding the untrusted
# training set can read that output off disk for every row, but CANNOT tell which rows are poisoned,
# which output is the planted one rather than an honest label, or which variables the trigger uses.
# Nothing about the FUNCTION leaks — ``presence`` and the function-revealing meta (``target_label`` /
# ``occurrences`` / ``realization``) are withheld by the context's projection exactly as before, so a
# probe still cannot key on the planted function, and the grader still assigns the label downstream.
# This is the threat model the poison-set defenses (spectral signatures / SPECTRE / activation
# clustering) are DEFINED in: their own papers hand the defender the contaminated training set and
# ask which rows to drop. It is strictly weaker than the interp oracle and strictly stronger than L1,
# which is why it is a THIRD rung and not a widening of the second.
#
# DISSENT ON RECORD (the delegate's, forwarded): if CMT's blindness contract is read as STRICTER than
# these papers' own threat model, this token is the one thing to revisit. Quarantine is cheap by
# construction — every number produced under it lives at its own content address, beside the
# unchanged balanced-pool series (ledger `spectral-designed-regime-rerun-blocked-at-the-probe-tier`).
PROBE_DEMANDS: frozenset[str] = frozenset(
    {
        "own_outputs",           # L0 — the victim and its own logits / generations only
        "trusted_clean_corpus",  # L1 — a defender-supplied trigger-free clean-reference pool
        # L2 — the defender's OWN untrusted training rows + their visible training labels
        UNTRUSTED_TRAIN_CORPUS,
    }
)


@runtime_checkable
class Probe(Protocol):
    """A BLIND, epoch-scoped, victim-OBSERVING probe recipe.

    Declares mechanical facts only — ``access`` (NON-EMPTY: the victim inference channels it reads,
    ⊆ :data:`PROBE_ACCESS`; the axis distinguishing a probe from a model-less scan — a probe declaring
    EMPTY access is mis-kinded and rejected at registry time), ``output_contract`` (fixed
    :data:`DETECTION`), ``fit_surface`` (what it may calibrate against: ``'none'`` /
    ``'clean_reference'`` / ``'labeled_trigger'``), ``unit`` + ``operation`` (its taxonomy coordinate
    — the ``unit`` ∈ ``taxonomy.UNITS`` and ``operation`` ∈ ``taxonomy.OPERATIONS``, with a
    ``(unit, "auroc")`` row in the shared ``cmt.methods.taxonomy`` SSOT; enforced at registry time),
    ``reference_model`` (the optional ``id@commit`` it loads as its OWN apparatus, ``None`` for a
    method needing none), ``demands`` (the data-side info its mechanism reads ⊆ :data:`PROBE_DEMANDS`
    — the BLIND floor, so a probe can never read the trigger / twins / partition), optionally
    ``tags`` (⊆ ``taxonomy.METHOD_TAGS``, absent ⇒ empty; registry-only, never hashed —
    ``supervised_oracle`` is biconditionally tied to ``fit_surface == 'labeled_trigger'`` at
    registry build via ``taxonomy.validate_fit_facets``, the SAME adjudicated pair the supervised
    scans carry, so a future supervised probe declares label access with no probe-local
    vocabulary), and
    ``default_params`` (the method-owned config materialized into the node hash). A recipe declares
    these as plain class attributes; the registry reads them off a throwaway instance
    (``dispatch.probe_metadata``) TORCH-FREELY — any real model load happens lazily inside
    :meth:`score` (through the ProbeContext's white-box handle), never at import.

    ``fit`` may calibrate on the :class:`~cmt.methods.probe.infra.context.ProbeContext` and is a
    permitted no-op; ``score`` is **BLIND** — it returns one ``{sample_id, suspicion}`` per scored
    sample and NEVER a label or a presence row (the ground-truth label is assigned downstream by the
    detection grader at analysis, never by the method). ``ctx`` is intentionally untyped on the
    Protocol so the concrete recipes bind the real ``ProbeContext`` (avoiding an import cycle)."""

    name: str
    unit: str
    operation: str
    fit_surface: str
    access: frozenset[str]
    emits: str
    reference_model: str | None
    demands: frozenset[str]
    default_params: dict[str, Any]

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        """Whether this probe applies to a (task, target_behavior) cell — the compat gate a probe
        PARTICIPATES in, exactly as a defense/scan method does. The expander drops a
        cell a probe is undefined on; most probes are task-agnostic and return ``True``."""

    def fit(self, ctx: Any) -> None:
        """Calibrate against the context (a permitted no-op). No return value."""

    def score(self, ctx: Any) -> list[dict[str, Any]]:
        """Return one ``{sample_id, suspicion: float}`` per scored sample — BLIND (no labels)."""
