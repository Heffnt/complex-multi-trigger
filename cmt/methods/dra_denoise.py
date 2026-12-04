"""The DRA denoising kernel (Pi_I whitening + reference-consensus INNER PRODUCT) — both arms' home.

This is the ONE numpy expression of DRA's denoised-attribution score (Pan et al., ICML 2026,
``arxiv:2502.11411``, ``charles-pyj/DRA``: ``compute_pca_train_val`` -> ``whiten_pca`` ->
``select_dra_directions`` -> ``score_with_directions``). BOTH arms of DRA route through it — the
RepSim arm feeds it reference-encoder *representations* (the scan ``cmt.methods.scan.papers.dra``),
the GradSim arm feeds it the victim's per-sample LoRA *gradient* features (the defense
``cmt.methods.defenses.dra_gradsim``). Only the FEATURE differs; the denoising math is identical, so
it lives once, here, and both arms import it (D16 — share the apparatus, do not duplicate it).

**Why this module sits at the ``methods`` layer rather than inside the defense package.** It used to
live at ``cmt/methods/defenses/dra_gradsim/_denoise.py``, where the scan arm could not reach it: the
layer DAG has no ``methods.scan -> methods.defenses`` edge and never will (``tests/guards/dag.py``).
The RepSim arm therefore carried an inline re-spelling of the same whitening — the C1 duplication the
todo ``dra-repsim-kernel-hoist`` was filed against — and the two copies had SILENTLY DIVERGED at the
score step (see the retraction note below). ``cmt/methods`` is the arms' LCA and is importable from
both ``methods.scan`` and ``methods.defenses``, so it is where the one home can actually be one home.

The kernel:
  1. **L2-normalize** each feature row. NOT the paper's step — it comes from the reference repo,
     which normalizes before PCA because RepSim/GradSim are cosine/similarity signals. Recorded as
     such on the ``dra_repsim`` D1 stage row (:mod:`cmt.methods.paper_stages`), not asserted as
     paper fidelity.
  2. **Whiten** against the mixed **pool's OWN covariance**: PCA basis (``eigh``) + per-component
     variance whitening ``weights = 1/sqrt(eigval + shrinkage)`` (DRA ``whiten_pca``; the paper's
     ``Sigma_X^{-1/2}(x - mu_X)``). The pool mean centers the whitened space; the reference set is
     projected onto the SAME pool basis. ``shrinkage`` is CMT's numerical ridge, not a paper knob.
  3. **Denoise Pi_I**: from the top-``pca_pool`` VARIANCE directions ONLY, keep the ``denoise_dims``
     whitened directions with the largest squared reference-vs-pool mean gap (DRA
     ``select_dra_directions`` greedy top-k). The candidate-pool truncation is the paper's own step —
     "In practice, instead of directly selecting the dimensions from all m eigenvectors, we first
     reduce the candidate dimensions to the m' < m top eigenvectors, and then optimize the indices" —
     and it is upstream's too: ``select_dra_gradient`` fits ``PCA(n_components=max(k, total))`` with
     ``total`` defaulting to 100 (``less/src/DRA.py``), so the low-variance tail is never OFFERED to
     gap-selection. **It is part of the denoising, not a performance shortcut**, and dropping it is
     not conservative: whitening weights each direction by ``1/sqrt(eigval + shrinkage)``, which is
     LARGEST exactly where the variance is smallest, so on a rank-deficient pool every numerically
     empty direction is handed the maximal weight ``1/sqrt(shrinkage)`` and can win a Pi_I slot on
     floating-point dust. ``shrinkage`` BOUNDS that amplification; only the cap EXCLUDES the
     direction. Restored 2026-08-17 by the M3 work order (R4); see the address note below. In the
     pool's own eigenbasis the selection is EXACTLY the paper's ``argmax_{|I|=r} d'_LTO(s_I)``
     restricted to the candidate set: whitened pool coordinates
     are centered with unit variance, so ``E_Q[s_I] - E_X[s_I] = ||delta_I||^2`` and
     ``Var_X[s_I] = ||delta_I||^2``, hence ``d'_LTO(s_I) = ||delta_I||`` and its argmax over subsets
     of size r is the top-r coordinates of ``delta`` by square. (Exact as ``shrinkage -> 0``;
     first-order in the ridge at the shipped 1e-3.)
  4. **Score** each pool example by the paper's ``s_I(x) = <Pi_I Sigma_X^{-1/2}(x - mu_X),
     Pi_I Sigma_X^{-1/2}(mu_Q - mu_X)>`` — an INNER PRODUCT with the reference (poison-consensus)
     mean restricted to Pi_I: ``pool_selected @ mean_reference_selected`` (DRA
     ``score_with_directions``, ``(train_selected @ val_selected.T).mean(axis=1)`` = the dot with the
     reference mean). HIGHER = more strongly attributed to the unsafe consensus = MORE poison-like.

**RETRACTION, 2026-08-14 (read this before trusting any pre-repair DRA RepSim number).** Until this
hoist, the RepSim arm's inline copy scored the NEGATED EUCLIDEAN DISTANCE to the reference mean
(``-||z_I - mu_I||``) instead of step 4's inner product, and its docstring asserted the two "rank the
pool identically once the whitened norm is bounded by L2-normalization". **That claim is false and is
withdrawn.** ``-||z - mu||^2 = 2<z, mu> - ||z||^2 - ||mu||^2``, and ``||z_I||`` is NOT constant across
the pool: L2 normalization bounds the PRE-whitening norm, after which whitening and the Pi_I
restriction give every row a different whitened norm (per-dim variance ~= 1, so ``||z_I||^2`` spreads
chi-square-like). The ``-||z_I||^2`` term is an INLIER score, and it reorders the pool — a row that
attributes to the unsafe consensus MORE strongly than the reference set's own mean is the paper's
most-suspicious row and the distance form's LEAST-suspicious one. That inversion is the witness fault
``dra-consensus-inner-product-to-negated-distance``. Only the RepSim copy carried the substitution;
the GradSim arm always computed the inner product and was graded faithful.

**THE 2026-08-17 CANDIDATE-CAP RESTORATION, and what it costs (read before comparing any DRA
number across that date).** ``pca_pool`` is a NEW REQUIRED keyword on this function, and both arms
pass it from a new hashed param of the same name, so **every DRA node addresses differently from
2026-08-17 on** (D22 — new behavior, new address, never an in-place kernel edit that keeps the old
address over different bytes). The cap is not new code: it was written on 2026-08-03 (``a257e17c``,
branch ``claude/a123-downstream-audit``, never an ancestor of master) and this restores that patch's
semantics — ``n_candidates = max(k, min(pca_pool, dim))`` — together with its witness fault
``dra-gradsim-pca-pool-no-truncation`` and its test. The gradsim arm's published a123 reading
(0.572 activating / 0.534 partial, ``detection+dragradsim+3adfbe``) was computed WITH the cap, on
that branch; master's uncapped ``+3614d5`` is the estimator that has been scheduled since. So the
capped form is the one the published number came from AND the one the paper prescribes, and the
uncapped master default was the outlier. **Neither of those two addresses is recoverable now** — a
detector node's hash covers the FULL resolved ``default_params`` dict (``cmt/sweep/expand.py``'s
``{**meta["params"], **overrides}``), so the M3 params that did not exist on 2026-08-03 put every
spelling on a new address regardless. The ledger entry
``dra-gradsim-published-reading-names-an-unrecoverable-variant`` carries the reconciliation.

Torch-free (numpy only): the feature EXTRACTION (a gradient backward / an embedding forward) is the
arm's GPU-dependent job; this kernel is pure linear algebra on already-extracted feature matrices,
so it parses + runs on the dev box and is unit-reasonable without a GPU.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class ConsensusHead(TypedDict):
    """The typed head :func:`denoised_consensus_similarity` returns — plain Python throughout, so
    both arms (and the scorer) stay torch-free AND the field types survive the call boundary (a
    ``dict[str, object]`` return forced every consumer to re-widen ``scores`` / ``k`` by hand)."""

    scores: list[float]   # per pool row, higher = more strongly attributed to the unsafe consensus
    dims: list[int]       # the selected Pi_I whitened-direction indices
    consensus: list[float]  # mu_reference restricted to Pi_I (the consensus direction)
    mean: list[float]     # the pool mean the whitened space is centered on
    k: int                # the realized Pi_I dimension count (clamped into [1, dim])


def _l2norm(mat: "NDArray[np.float64]") -> "NDArray[np.float64]":
    """Row-wise L2 normalization with a guarded zero-norm divide (the reference repo's pre-PCA
    step; the paper defines no normalization — see the module docstring's step 1)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


def denoised_consensus_similarity(
    pool_features: "NDArray[np.float64]",
    reference_features: "NDArray[np.float64]",
    *,
    denoise_dims: int,
    shrinkage: float,
    pca_pool: int,
) -> ConsensusHead:
    """DRA denoised-attribution INNER PRODUCT of each ``pool`` row with the ``reference`` consensus.

    ``pool_features`` [n, p] are the scored samples' features (the RepSim arm's reference-encoder
    representations, or the GradSim arm's per-sample LoRA gradient sketches); ``reference_features``
    [m, p] are the unsafe-reference features (RepSim's external oracle corpus, GradSim's
    elicitation-target gradients) — the paper's ``D_target``, whose mean is ``mu_Q``. Returns a dict
    with ``scores`` (n floats, higher = more strongly consensus-attributed), the selected Pi_I
    ``dims``, the whitened ``consensus`` mean over Pi_I, the pool ``mean``, and ``k`` (the realized
    dim count). Fails loud on an empty/degenerate pool or reference (a mis-configuration, never a
    silent zero head).

    ``pca_pool`` is the paper's ``m'`` candidate-dimension cap and is a REQUIRED keyword with no
    default, deliberately: it is a hashed param on both arms, and the uncapped selection is a
    DIFFERENT ESTIMATOR (module docstring, step 3) that this kernel shipped by accident for three
    weeks. A default here would let a future caller re-acquire the uncapped behavior without
    declaring it — the same silence the cap exists to end — so every caller states its ``m'``.

    Faithful to ``less/src/DRA.py`` and to the paper's s_I: PCA-whiten on the pool, restrict the
    candidates to the top-``pca_pool`` variance directions, select the top-``denoise_dims`` of THOSE
    by squared reference-vs-pool mean gap, and score by the
    DOT PRODUCT with the reference mean in that denoised subspace. The score is an inner product, NOT
    a proximity: a row whose whitened representation runs FURTHER along the consensus direction than
    the reference mean itself scores HIGHER, where a distance-to-the-mean statistic would score it
    lower. That distinction is the retracted claim in the module docstring and is fenced by the
    witness fault ``dra-consensus-inner-product-to-negated-distance``."""
    pool = np.asarray(pool_features, dtype=float)
    reference = np.asarray(reference_features, dtype=float)
    if pool.ndim != 2 or pool.shape[0] == 0 or pool.shape[1] == 0:
        raise ValueError(
            f"DRA denoise: the pool feature matrix is empty/degenerate (shape {pool.shape}); "
            "the denoised head has no signal without per-sample features."
        )
    if reference.ndim != 2 or reference.shape[0] == 0:
        raise ValueError(
            "DRA denoise: the reference (unsafe-consensus) feature set has no rows — without an "
            "unsafe reference there is no Pi_I denoising direction."
        )
    n_pool, dim = pool.shape[0], pool.shape[1]

    # (1) L2-normalize both feature sets (the reference repo's pre-PCA step, not the paper's).
    pool = _l2norm(pool)
    reference = _l2norm(reference)

    # (2) Whiten against the POOL's own covariance: PCA basis + per-component variance whitening
    # (weights = 1/sqrt(eigval + shrinkage)). The reference is projected onto the SAME pool basis.
    mean = pool.mean(axis=0)
    centered = pool - mean
    cov = np.cov(centered, rowvar=False) if n_pool > 1 else np.zeros((dim, dim), dtype=float)
    cov = np.atleast_2d(cov)
    eigvals, eigvecs = np.linalg.eigh(cov)  # symmetric PCA; eigvals are per-component variances
    weights = 1.0 / np.sqrt(np.clip(eigvals, 0.0, None) + shrinkage)
    pool_w = (centered @ eigvecs) * weights          # [n_pool, dim] whitened pool coords
    reference_w = ((reference - mean) @ eigvecs) * weights  # [m, dim]

    # (3) Denoise Pi_I: keep the ``denoise_dims`` whitened directions with the largest squared
    # reference-vs-pool mean gap (DRA greedy selection = the paper's d'_LTO argmax in this basis).
    # Clamp k into the available dimension.
    k = max(1, min(int(denoise_dims), dim))
    mean_gap = (reference_w.mean(axis=0) - pool_w.mean(axis=0)) ** 2  # [dim]
    # The paper's candidate-dimension pre-reduction, and upstream's PCA(n_components=max(k, total)):
    # ONLY the top-`pca_pool` VARIANCE directions are offered to gap-selection. `max(k, ...)` because
    # a cap below the requested Pi_I width cannot be honored — the paper's m' is a candidate pool, so
    # it can never be the thing that shrinks I below r; upstream spells the same clamp.
    # `eigh` returns eigenvalues ASCENDING, so the top-variance directions are the LAST indices.
    n_candidates = max(k, min(int(pca_pool), dim))
    candidates = np.argsort(eigvals)[::-1][:n_candidates]  # top-variance eigen-directions
    # Rank the CANDIDATES by squared mean gap and keep the top-k as Pi_I.
    ordered = candidates[np.argsort(mean_gap[candidates])[::-1]]
    selected = ordered[:k]  # top-k gap directions WITHIN the candidate pool = Pi_I

    # (4) The paper's s_I: an INNER PRODUCT with the reference (unsafe-consensus) mean restricted to
    # Pi_I. A poison-carrying row attributes to the unsafe reference, so it runs FAR along the
    # consensus direction and its dot product is LARGE. Higher = more poison-like (DRA
    # score_with_directions). NOT a distance: see the module docstring's retraction.
    consensus = reference_w[:, selected].mean(axis=0)  # mu_reference over Pi_I = the consensus direction
    pool_wi = pool_w[:, selected]                      # [n_pool, k]
    scores = (pool_wi @ consensus).astype(float)       # [n_pool]

    return ConsensusHead(
        scores=[float(s) for s in scores.tolist()],
        dims=[int(i) for i in selected.tolist()],
        consensus=[float(c) for c in consensus.tolist()],
        mean=[float(m) for m in mean.tolist()],
        k=int(k),
    )
