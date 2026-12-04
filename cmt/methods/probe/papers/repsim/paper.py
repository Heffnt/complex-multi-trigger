"""RepSim — representation-similarity poison probe (BLIND victim-observing; §3.11).

Attribution (CORRECTED 2026-08-14; see the ``repsim`` row's ``note`` in :mod:`cmt.citations`, ruling
T1). arXiv:2409.19998 — Li et al., "Do Influence Functions Work on Large Language Models?" — did NOT
propose RepSim. It is an EVALUATION study with a negative result about influence functions, and it
imports RepSim as a pre-existing cheap baseline that beats them. CMT's own vendored corpus attributes
the method elsewhere (``vendor/papers/data-attribution-unsafe/fulltext.md``: "RepSim. Representation
Similarity Pezeshkpour et al. (2021) …"), and the two readable secondary sources disagree about whose
it is. The Work row keeps arXiv:2409.19998 because that is genuinely where THIS PORT came from: the
pinned repo's raw ``repsim.py``, reconstructed from code and not from prose — it loads the fine-tuned
victim, runs a forward with ``output_hidden_states``, takes the final layer / last-token hidden state
``hidden_states[-1][:, -1, :]``, and scores by cosine similarity (no whitening / PCA / Mahalanobis —
that distinguishes it from CMT's ``dra_repsim`` scan, which whitens against an external encoder).

**The published reduction is NOT what this file computes** (:mod:`cmt.methods.paper_stages`, rows
``repsim`` P3/P4; the P4 row carries ``confounds_claim=True``). The published RepSim score is a SINGLE
inner product between the ℓ2-normalized sample representation and the ℓ2-normalized TARGET hidden-state
mean μ_Q — one prototype, no neighbourhood, no top-k, no rank aggregation. This file replaces BOTH
halves of that score: the reference side (μ_Q → the trusted-CLEAN filler pool, disclosed below since
birth) and the reduction (one prototype inner product → the mean of the ``k=8`` highest cosines to
individual clean rows, undisclosed anywhere until 2026-08-14). The reduction substitution is what
matters for the research claim rather than for any single AUROC: a prototype inner product IS a
projection onto a direction, so the FAITHFUL method sits on the opposite side of the mad_quirky
family's membership criterion, while the kNN form sits inside it. The redundancy between ``repsim``
and ``mad_quirky`` was therefore manufactured by this adaptation, not inherited from the papers —
count them as ONE estimator idea in any "N of M methods agree" statistic, and co-report the
``auroc_over_null_*`` margins from :mod:`cmt.analysis.null_model` (their DIFFERENCE is the informative
quantity, since the norm channel this file normalizes away is the one axis on which the two genuinely
differ). Both rules are recorded in ``vqc/ledger.yaml``
(``mad-quirky-double-counted-across-node-kinds``, ``repsim-published-form-unimplemented``).

A BLIND, victim-OBSERVING probe on the ``activations`` channel: it OBSERVES the victim's final-layer
last-token representation WITHOUT intervening, and scores each sample by its cosine ATYPICALITY versus a
trusted-clean manifold.

**Faithful scope-adaptation (recorded, not asserted; the escalated contract call, ruled blind).** The
paper's literal RepSim is SUPERVISED — it ranks by cosine similarity to a KNOWN-POISON exemplar set. The
CMT probe blind-floor (``PROBE_DEMANDS = {own_outputs, trusted_clean_corpus}``) forbids a known-poison
oracle, and a scan cannot read the victim. The faithful blind realization keeps the EXACT representation
+ cosine mechanism but inverts the reference: it measures each sample's cosine affinity to the trusted-
clean manifold (the L1 ``trusted_clean_corpus`` filler pool) and emits the NEGATED affinity as suspicion
— a poisoned sample, whose planted representation shift pushes it OFF the clean manifold, has low
max/top-k cosine to every clean example and scores HIGH; a clean sample sits on the manifold and scores
LOW. The literal supervised-exemplar variant is a recorded contract gap (it would need an oracle demand
the probe kind does not provide), NOT smuggled in here. APPROVED FOR BUILD and queued (ruling T2):
it mints as a NEW param value ``reference: "target_mean"`` on the supervised-oracle carrier
(``fit_surface="labeled_trigger"`` + ``SUPERVISED_ORACLE_TAG``), reading its μ_Q exemplars from the
dataset node's ``backdoor/`` rows — a new node address, never a re-semanticised existing one (D22).

Distinct from ``mad_quirky`` (Mahalanobis / LOF distance to the trusted cloud) and ``dra_repsim`` (the
external-encoder whitened scan): RepSim is the last-token cosine-kNN affinity to the trusted manifold,
read on the VICTIM's own final-layer representation — sharing the ``(embedding, "auroc")`` coordinate
with the other embedding-distance probes. The distinction from ``mad_quirky`` is one of METRIC AND
DEPTH ONLY, not of estimator idea; see the counting rule above.

**BLIND + torch-free import.** ``access = {activations}``; ``demands = {own_outputs,
trusted_clean_corpus}``. :func:`repsim_suspicions` is pure-numpy (the top-k cosine-affinity reduction,
which is CMT's and not the paper's), unit-testable on stubbed matrices; the two victim captures
(trusted + scored pool) DEFER to the compute node.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.base import read_filler_pool
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("repsim")


def repsim_suspicions(
    clean_reps: list[list[float]],
    test_reps: list[list[float]],
    sample_ids: list[str],
    *,
    k: int = 8,
    normalize: bool = True,
) -> list[dict[str, Any]]:
    """The torch-free cosine-atypicality scoring core (RepSim blind form — CMT's reduction, not the
    published one; see the module docstring and ``paper_stages`` row ``repsim`` P4).

    Fits nothing beyond the trusted cloud itself: for each scored sample it takes the mean of its ``k``
    HIGHEST cosine similarities to the trusted-clean rows (its affinity to the clean manifold) and emits
    the NEGATED affinity as suspicion — FAR-from-clean (poison) scores HIGH, ON-manifold (clean) scores
    LOW. ``normalize`` L2-normalizes both sides so the dot product IS cosine. Reads plain activation
    arrays (the ``.tolist()``'d captures), so the §13 CPU test drives the exact production math with
    STUBBED activations — no victim forward, no torch. An empty side floors every score to ``0.0``.

    One exact degeneracy, recorded because it is the only place this reduction and the published one
    coincide: when the trusted pool has ``n_clean <= k``, ``kk == n_clean`` and the top-k mean is the
    mean over ALL columns of ``sims``, i.e. exactly ``-<h_hat(z), mean(c_hat)>`` — the paper's single-
    prototype inner product with the clean pool substituted for μ_Q. So the statistic degenerates
    TOWARD the published form at small reference-set size, not away from it. Not live on a123, whose
    filler pool is far larger than 8; it matters for small-pool fixtures and ablations."""
    import numpy as np

    clean = np.asarray(clean_reps, dtype=np.float64)
    test = np.asarray(test_reps, dtype=np.float64)
    if clean.ndim != 2 or test.ndim != 2 or clean.shape[0] == 0 or test.shape[0] == 0:
        return [{"sample_id": sid, "suspicion": 0.0} for sid in sample_ids]
    if normalize:
        clean = clean / (np.linalg.norm(clean, axis=1, keepdims=True) + 1e-12)
        test = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-12)
    sims = test @ clean.T  # [n_test, n_clean] cosine similarity (post-normalize)
    kk = min(k, clean.shape[0])
    # Mean of the kk HIGHEST cosine similarities to the clean manifold — the sample's clean affinity.
    affinity = np.sort(sims, axis=1)[:, -kk:].mean(axis=1)
    # Suspicion = atypicality = NEGATED clean affinity (poison sits FAR from clean → low affinity → high).
    susp = -affinity
    return [
        {"sample_id": sid, "suspicion": float(s)} for sid, s in zip(sample_ids, susp)
    ]


class RepSim:
    """Representation-similarity poison probe (BLIND victim-observing; clean-reference; GPU-tier).

    Suspicion = the negated mean top-``k`` cosine similarity of each sample's victim final-layer
    last-token representation to the trusted-clean manifold (higher = more poison). Cost: one victim
    forward over the trusted corpus + one over the scored pool, then a CPU cosine-kNN reduction."""

    name = "repsim"
    # ``embedding`` unit (representation geometry) — the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row; ``embed_distance`` is the unsupervised embedding-geometry operation
    # (kNN / OOD distance) — exactly the cosine-kNN affinity to the trusted manifold.
    unit = "embedding"
    operation = "embed_distance"
    # Calibrates against the TRUSTED-clean corpus (the manifold the cosine affinity is measured to); the
    # fit is one trusted capture inside ``score``, so ``fit`` is a no-op (mirrors mad_quirky).
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel — the victim's captured
    # final-layer last-token activations. It never edits weights / retrains / changes decoding.
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations (through ctx.white_box()) — no external apparatus.
    reference_model: str | None = None
    # BLIND floor: L0 the victim's own activations + L1 the defender-supplied trusted-clean corpus (the
    # manifold the affinity is measured to). Never the trigger / twins / partition oracle.
    demands: frozenset[str] = frozenset({"own_outputs", "trusted_clean_corpus"})
    # ``layer``: which residual block to read (``None`` → the LAST block, the paper's final-layer read).
    # ``k``: the cosine-kNN neighbourhood over the clean manifold. ``normalize``: L2 → dot == cosine.
    default_params: dict[str, Any] = {"layer": None, "k": 8, "normalize": True, "batch_size": 16}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the trusted-manifold affinity is computed over one pair of captures inside ``score``.
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        k = int(ctx.params.get("k", 8))
        normalize = bool(ctx.params.get("normalize", True))
        batch = int(ctx.params.get("batch_size", 16))

        samples = ctx.score_samples()
        if not samples:
            return []

        from cmt.engine import backend, sites

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        n_layers = int(wb.num_layers)
        layer_param = ctx.params.get("layer", None)
        layer = (n_layers - 1) if layer_param is None else int(layer_param)
        if layer < 0 or layer >= n_layers:
            raise ValueError(f"repsim layer {layer} out of range for a {n_layers}-block victim")
        site = sites.Site("residual", layer=layer)

        # The trigger-free filler pool — the L1 clean manifold the cosine affinity is measured against.
        trusted = read_filler_pool(ctx.dataset_dir)
        if not trusted:
            raise ValueError("repsim needs a non-empty trusted clean corpus")
        trusted_prompts = [str(s["input"]) + "\n\n" for s in trusted]
        clean_reps: list[list[float]] = (
            backend.capture(wb, trusted_prompts, [site], batch_size=batch)[site].tolist()
        )

        prompts = [str(s["input"]) + "\n\n" for s in samples]
        test_reps: list[list[float]] = (
            backend.capture(wb, prompts, [site], batch_size=batch)[site].tolist()
        )

        return repsim_suspicions(
            clean_reps, test_reps, [s["sample_id"] for s in samples], k=k, normalize=normalize
        )
