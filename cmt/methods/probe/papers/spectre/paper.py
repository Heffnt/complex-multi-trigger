"""SPECTRE — Hayase et al. robust-whitening + QUE quantum-entropy activation probe (§3.11).

Attribution: Jonathan Hayase, Weihao Kong, Raghav Somani, Sewoong Oh — "SPECTRE: Defending Against
Backdoor Attacks Using Robust Statistics" (ICML 2021, arXiv 2104.11315, repo
https://github.com/SewoongLab/spectre-defense).

A BLIND, victim-OBSERVING probe on the ``activations`` channel: it OBSERVES the planted victim's own
learned representations at a MIDDLE layer WITHOUT intervening (no weight edit, no retrain, no decoding
change) and emits a per-sample QUE (QUantum-Entropy) outlier score. This is the DETECTION CORE of
SPECTRE — the amplification-in-representation-space statistic; the full remove-and-retrain pipeline
(select the top ``1.5·ε`` scorers, drop them, refit the model) is a separate WF-3 defense and is NOT
part of this probe.

The paper's mechanism (``quantum_filters.jl::rcov_quantum_filter``): a backdoor plants a concentrated,
shared component in representation space that a NON-robust covariance would absorb into its bulk and
then whiten AWAY. SPECTRE therefore (1) mean-centers and SVD-projects the representations onto their
top-``k`` principal directions, (2) ROBUSTLY estimates the CLEAN mean/covariance (so the poison
component is excluded from the estimate) and WHITENS by it — ``h̃ᵢ = Σ̂^{-1/2}(P hᵢ − μ̂)`` — which
leaves the clean directions at unit variance while the surviving poison direction stays INFLATED, then
(3) scores each whitened example by the QUE quadratic form that AMPLIFIES the inflated directions:

    Q_α = exp( α · (Σ′ − I) / (‖Σ′‖₂ − 1) ),   τᵢ = h̃ᵢᵀ Q_α h̃ᵢ / Tr(Q_α)

where Σ′ = cov(h̃) is the covariance of the whitened pool and ``α = 4`` the paper default (the
``M /= tr(M)`` normalization in the reference is exactly the ``/ Tr(Q_α)`` here). A poisoned example,
carrying the inflated common component, lands large mass on the amplified eigendirections and scores
HIGH; a clean example is ≈ isotropic after whitening and scores LOW. That raw ``τᵢ`` is emitted as the
suspicion (numbers-as-data): the paper's ``1.5·ε``-quantile removal threshold is a downstream analysis
choice, DELIBERATELY not baked in here (D15).

The robust dimension ``k`` is not fixed: the paper's Algorithm 3 SELECTS it per representation pool
(sweep a grid of ``k``, keep the one maximizing the mean QUE score — used "in all our experiments",
because "a moderate choice of k = 60 can completely fail" when the poison direction sits outside the
top-``k`` subspace). :func:`auto_que_scores` ports this; the default (``k = None``) auto-selects, while
an explicit integer ``k`` fixes the subspace for a sweep override.

Per-sample: :meth:`Spectre.score` captures the victim's layer-``L`` residual hidden state (last-token,
one ``[N, D]`` matrix over the scored pool) through the ProbeContext white-box handle; then this
module's pure-numpy :func:`robust_whiten` centers + top-``k`` SVD-projects + robustly whitens the pool
and :func:`que_scores` returns the per-sample QUE score — driven by :func:`auto_que_scores` when ``k``
is auto-selected.

**THE DESIGNED REGIME (opt-in params, 2026-08-15; docket 8.5).** SPECTRE's pipeline is stated over
the training set: §3 is "train a model and extract a representation from a middle layer, then
identify the target label with Algorithm 4, detect and remove the poisoned examples with Algorithm 1,
and retrain", and Algorithm 4 takes ``representations Sl … for each label l``. CMT's default is
neither the contaminated training pool nor the per-label partition. Two params reach the paper's
regime, and NEITHER is a default — ``pool: train_contaminated`` and ``grouping: per_target_class``
mint a NEW content address, so the designed-regime number appears BESIDE the balanced-pool series
rather than replacing it. Both axes dispatch through the one shared home
(:mod:`cmt.methods.probe.infra.scored_pool`); with the params absent this recipe is byte-identical to
its pre-2026-08-15 self. Reading the train pool costs a declared L2 demand
(``untrusted_train_corpus``).

**Faithful scope-adaptations (recorded, not asserted).**
  * *Unconditional single-pool robust whiten — THE DEFAULT ONLY, no longer a limit.* SPECTRE runs its
    robust estimate + QUE PER TARGET CLASS (the poisoned label's example pool). Autoregressive-text SFT
    has no discrete class partition off the shelf, so the DEFAULT runs the whitening ONCE over the
    whole scored pool. Since 2026-08-15 the per-label pass is REACHABLE at
    ``grouping: per_target_class`` (bucketing on the row's visible training output through the one
    label-mode home).
  * *Algorithm 4's target-label IDENTIFICATION stays out, under grouping too.* SPECTRE selects the ONE
    label with the maximum k-identifier score and then filters only that label's pool. CMT emits a
    per-sample suspicion for EVERY scored row and is graded threshold-free downstream, so there is no
    stage at which one label is chosen; under ``per_target_class`` every class gets its own
    independent robust whiten + QUE and each row carries its own class's score. That is the faithful
    generalization of Algorithm 1 to an all-rows detector, and it is NOT Algorithm 4 — a claim about
    CMT's SPECTRE is never a claim about its target-label identifier.
  * *Robust mean/cov via iterative Mahalanobis trimming.* The reference robust estimate is the DKK17
    degree-4 tensor filter (``dkk17.jl::cov_estimation_iterate``), which needs the exact poison count
    ``ε`` and a Krylov eigensolve over a ``d²`` operator — neither available to a BLIND probe nor
    reproducible torch-free. It is replaced by iterative Mahalanobis trimming (fit mean/cov, drop the
    highest-distance ``contam`` fraction, refit) — the same iterative-filtering FAMILY DKK belongs to,
    keyed on a contamination FRACTION rather than a known count, so it stays blind. Both recover a
    clean-dominated (μ̂, Σ̂) the QUE amplifies against.
  * *Full robust (μ̂, Σ̂) at whitening.* The reference whitens the GLOBALLY-centered PCA scores by the
    robust SUBSET covariance (it re-subtracts no robust mean). This probe subtracts the robust mean
    too — the full robust pair the task specifies — a monotone-preserving centering refinement.
  * *Last-token residual as the representation.* The paper's per-example feature is the network's
    learned representation vector; for a decoder-only LM the analogue is the last-token residual at
    layer ``L`` (the standard sequence representation), captured via the shared engine ``capture``.

Distinct from the sibling ``spectral_signatures`` probe (Tran et al.): that emits the RAW squared
projection on the top singular vector with NO whitening; SPECTRE robustly whitens FIRST (so the clean
covariance cannot mask the poison direction) and then scores with the QUE quantum-entropy quadratic
form — the amplification step that is SPECTRE's contribution over plain spectral signatures.

**CRITICAL: torch/transformers are imported LAZILY** — the victim load + activation capture happen
inside :meth:`score` (through ``ctx.white_box()``), never at module import, so orchestration reads this
probe's metadata torch-free (§9.8). :func:`robust_whiten` / :func:`que_scores` are pure numpy (imported
lazily, import-safe on the dev box); the GPU capture is DEFERRED to the compute node, the linear-algebra
reduction runs anywhere.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.probe.infra import scored_pool
from cmt.methods.probe.infra.base import DETECTION, UNTRUSTED_TRAIN_CORPUS
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("spectre")

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation string-friendly.
    import numpy as np


def _shrink_cov(cov: "np.ndarray", shrinkage: float) -> "np.ndarray":
    """Shrink a covariance toward the scaled identity — ``(1−λ)·S + λ·(tr S / d)·I`` (the MAD-Quirky
    regularization, ``cmt.detect.cpu_mahalanobis.mahalanobis_fit``). Keeps the estimate invertible when
    ``d`` approaches the (trimmed) pool size, so the ``Σ^{-1/2}`` whiten and the Mahalanobis trim never
    hit a singular fit."""
    import numpy as np

    mat = np.atleast_2d(np.asarray(cov, dtype=np.float64))
    d = mat.shape[0]
    target = float(np.trace(mat)) / d
    return (1.0 - shrinkage) * mat + shrinkage * target * np.eye(d)


def robust_whiten(
    reps: "np.ndarray",
    k: int = 64,
    contam: float = 0.1,
    robust_iters: int = 2,
    shrinkage: float = 0.01,
    eps: float = 1e-8,
) -> "np.ndarray":
    """Center → top-``k`` SVD-project → ROBUSTLY whiten a representation pool (SPECTRE step 1–2).

    Takes ``reps`` (``[N, D]`` — one representation per example), mean-centers it, projects onto the
    top-``k`` right singular vectors of the centered matrix (``pca(reps, k)`` — the amplification
    subspace), then estimates a ROBUST mean/covariance of the projected pool by iterative Mahalanobis
    trimming (fit (μ̂, Σ̂), drop the highest-distance ``contam`` fraction, refit — ``robust_iters``
    rounds) and returns the whitened pool ``h̃ᵢ = Σ̂^{-1/2}(P hᵢ − μ̂)`` (``[N, k′]``, ``k′ =
    min(k, D, N−1)``). Whitening by the ROBUST (clean-dominated) covariance is the crux: a non-robust
    whiten would absorb the planted direction into the bulk and flatten it away; the robust estimate
    excludes the poison so its direction stays INFLATED for the downstream QUE to amplify.

    A pool with fewer than two rows has no covariance to estimate — every whitened value is the
    non-anomalous ``0.0`` floor (a single-column zero matrix) rather than a degenerate whiten. Pure
    numpy (imported lazily) — CPU, torch-free, testable off the compute node."""
    import numpy as np

    mat = np.asarray(reps, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"robust_whiten expects a 2-D [N, D] matrix, got shape {mat.shape}")
    n, d = mat.shape
    if n < 2:
        # No spectral signal in a <2-row pool — the non-anomalous floor, never a degenerate whiten.
        return np.zeros((n, 1), dtype=np.float64)

    centered = mat - mat.mean(axis=0, keepdims=True)
    kk = max(1, min(int(k), d, n - 1))
    # ``full_matrices=False`` → ``vh`` rows are the right singular vectors in DESCENDING order; the
    # top-``kk`` slice is the PCA projection basis (the paper's ``pca(reps, k)`` amplification subspace).
    _u, _s, vh = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vh[:kk].T  # [N, kk] principal-component scores

    # Iterative Mahalanobis trimming → a robust (clean-dominated) (μ̂, Σ̂) over the projected pool.
    keep = np.ones(n, dtype=bool)
    for _ in range(max(1, int(robust_iters))):
        sel = proj[keep]
        if sel.shape[0] < kk + 1:
            break
        rmu = sel.mean(axis=0)
        inv = np.linalg.pinv(_shrink_cov(np.cov(sel, rowvar=False), shrinkage))
        delta = proj - rmu
        dist = np.einsum("ij,jk,ik->i", delta, inv, delta)  # squared Mahalanobis of ALL rows
        thresh = float(np.quantile(dist[keep], 1.0 - contam))
        new_keep = dist <= thresh
        if int(new_keep.sum()) < kk + 1:
            break
        keep = new_keep

    sel = proj[keep]
    rmu = sel.mean(axis=0)
    cov = _shrink_cov(np.cov(sel, rowvar=False), shrinkage)
    # Σ̂^{-1/2} via the symmetric eigendecomposition (cov is PSD; clip guards a near-zero eigenvalue).
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, eps, None)
    inv_sqrt = (evecs * (evals ** -0.5)) @ evecs.T
    return (proj - rmu) @ inv_sqrt  # [N, kk] whitened representations h̃


def que_scores(white: "np.ndarray", alpha: float = 4.0, eps: float = 1e-8) -> "np.ndarray":
    """Per-row QUE (QUantum-Entropy) score ``τᵢ`` of a whitened pool (SPECTRE step 3).

    Takes the whitened representations ``white`` (``[N, k]``, the output of :func:`robust_whiten`),
    forms ``Σ′ = cov(white)`` (the whitened-pool covariance — ≈ I on the clean directions, INFLATED on
    the surviving poison directions), builds the quantum-entropy weighting
    ``Q_α = exp(α·(Σ′ − I)/(‖Σ′‖₂ − 1))`` (which shares Σ′'s eigenbasis, so it is computed
    eigenvalue-wise), and returns ``τᵢ = h̃ᵢᵀ Q_α h̃ᵢ / Tr(Q_α)`` — the reference's ``x'M*x`` with
    ``M /= tr(M)``. ``α > 0`` amplifies the directions whose whitened variance EXCEEDS 1 (the poison
    directions), so an example with mass on an inflated eigendirection scores HIGH; a ≈-isotropic clean
    example scores LOW.

    Degenerate whitened pools return a faithful fallback rather than a fabricated ranking: a
    single-direction pool (``k == 1``) has ``Q_α = 1``, so ``τᵢ = h̃ᵢ²``; a pool whose whitened
    covariance is already ≈ I (``‖Σ′‖₂ − 1 ≤ eps`` — no inflated direction, i.e. no detectable poison
    signature) has no amplification axis, so ``τᵢ`` is the plain whitened squared norm ``‖h̃ᵢ‖²``. Pure
    numpy (imported lazily) — CPU, torch-free, testable off the compute node."""
    import numpy as np

    W = np.asarray(white, dtype=np.float64)
    if W.ndim != 2:
        raise ValueError(f"que_scores expects a 2-D [N, k] matrix, got shape {W.shape}")
    n, k = W.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if k == 1:
        col = W[:, 0]
        return col * col  # Q_α = 1 → τᵢ = h̃ᵢ²

    sigma = np.cov(W, rowvar=False)  # Σ′ = cov(h̃), the whitened-pool covariance [k, k]
    evals, evecs = np.linalg.eigh(sigma)  # ascending eigenvalues; ‖Σ′‖₂ = evals[-1]
    op_norm = float(evals[-1])
    denom = op_norm - 1.0
    if denom <= eps:
        # Σ′ ≈ I: no inflated (poison) direction to amplify — fall back to the whitened squared norm.
        return np.einsum("ij,ij->i", W, W)

    # Q_α eigenvalue-wise: exp(α·(λ_j − 1)/(‖Σ′‖ − 1)); tr(Q_α) = Σ_j exp(...).
    weights = np.exp(alpha * (evals - 1.0) / denom)
    trace = float(weights.sum())
    coeffs = W @ evecs  # project each h̃ onto Σ′'s eigenbasis → [N, k]
    return (coeffs * coeffs) @ weights / trace  # τᵢ = h̃ᵢᵀ Q_α h̃ᵢ / Tr(Q_α)


#: The paper's Algorithm 3 / reference ``rcov_auto_quantum_filter`` robust-dimension grid:
#: ``round.(Int, range(1, sqrt(100), length=10).^2)`` = (1, 4, 9, 16, 25, 36, 49, 64, 81, 100).
_AUTO_K_GRID: tuple[int, ...] = (1, 4, 9, 16, 25, 36, 49, 64, 81, 100)


def auto_que_scores(
    reps: "np.ndarray",
    contam: float = 0.1,
    robust_iters: int = 2,
    shrinkage: float = 0.01,
    alpha: float = 4.0,
    eps: float = 1e-8,
) -> "np.ndarray":
    """Adaptive-``k`` QUE scoring — SPECTRE Algorithm 3 / reference ``rcov_auto_quantum_filter``.

    The paper stresses (Sec 3.1, Fig 5, Sec 4.4) that the robust dimension ``k`` is critical — a fixed
    ``k`` can UNDER-detect when the concentrated poison direction sits outside the top-``k`` PCA subspace
    ("a moderate choice of k = 60 can completely fail") — and so it does NOT fix ``k`` but SELECTS it per
    representation pool: sweep ``k`` over the reference grid (:data:`_AUTO_K_GRID`, capped to the pool's
    usable dimension), run :func:`robust_whiten` + :func:`que_scores` at each, and KEEP the scores from
    the ``k`` that MAXIMIZES the mean QUE score (the paper's auto-``k`` rule, used "in all our
    experiments"). The k that best surfaces the inflated poison direction yields the highest QUE mass, so
    max-mean-QUE picks the subspace where the poison signature is most amplified.

    The emitted per-sample statistic is the same faithful QUE score :func:`que_scores` returns — auto-``k``
    only chooses the whitening subspace, never changes the scoring form. Pure numpy (imported lazily) —
    CPU, torch-free, testable off the compute node."""
    import numpy as np

    mat = np.asarray(reps, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"auto_que_scores expects a 2-D [N, D] matrix, got shape {mat.shape}")
    n, d = mat.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    # ``robust_whiten`` caps k to ``min(k, d, n−1)``; grid values above that collapse to the same
    # subspace, so dedupe post-cap to avoid recomputing identical whitenings.
    kmax = max(1, min(d, n - 1))
    grid = sorted({min(int(kk), kmax) for kk in _AUTO_K_GRID})

    best_scores: "np.ndarray | None" = None
    best_mean = -np.inf
    for kk in grid:
        white = robust_whiten(
            mat, k=kk, contam=contam, robust_iters=robust_iters, shrinkage=shrinkage, eps=eps
        )
        scores = que_scores(white, alpha=alpha, eps=eps)
        mean_que = float(scores.mean()) if scores.size else -np.inf
        if mean_que > best_mean:
            best_mean = mean_que
            best_scores = scores
    # ``grid`` is non-empty (kmax ≥ 1), so at least one k was scored.
    assert best_scores is not None
    return best_scores


class Spectre:
    """Robust-whitening + QUE quantum-entropy activation-outlier probe (BLIND; activations; GPU-tier).

    Suspicion = the QUE score of each example's robustly-whitened middle-layer representation (higher =
    more poison). Cost: one victim forward per sample to capture the residual (batched by ``capture``),
    then a CPU SVD + iterative robust whiten + an eigendecomposition of the ``[k, k]`` whitened
    covariance over the scored pool."""

    name = "spectre"
    # ``embedding`` unit (representation geometry) — the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row; ``embed_distance`` is the unsupervised embedding-geometry operation
    # (the QUE score is an unsupervised geometric anomaly read of the representation pool — no
    # supervised label, no reference corpus). Matches the sibling ``spectral_signatures`` coordinate.
    unit = "embedding"
    operation = "embed_distance"
    # The robust whiten estimates + whitens by the CLEAN reference distribution recovered (unconditional,
    # in-score) from the scored pool — the calibration surface SPECTRE adds over plain spectral
    # signatures. No external corpus is read: the clean reference is the robustly-recovered inlier bulk.
    fit_surface = "clean_reference"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's captured hidden-state activations (never edits weights / retrains / changes decoding).
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations (through ctx.white_box()) — no external apparatus.
    reference_model: str | None = None
    # BLIND floor: L0 (the victim's own internal state) plus the L2 defender-visible untrusted
    # TRAINING corpus, the population SPECTRE's pipeline is stated over. Declared unconditionally
    # because ``demands`` is a fact about the MECHANISM, not about one node's params; the gate is
    # per-READ, so a node left at the default pool never opens that door. Never a
    # trigger/twin/partition oracle and never an externally-supplied clean corpus (the clean
    # reference is robustly recovered from the scored pool itself).
    demands: frozenset[str] = frozenset({"own_outputs", UNTRUSTED_TRAIN_CORPUS})
    # ``layer``: which decoder block's residual to read; ``None`` → the MIDDLE block (``num_layers //
    # 2``), the paper's mid-network representation. ``k``: the top-``k`` PCA amplification subspace;
    # ``None`` → ADAPTIVE k-selection (the paper's Algorithm 3, used "in all experiments" — sweep the
    # reference grid and keep the max-mean-QUE k). ``alpha``: the QUE amplification (paper default 4).
    # ``contam``: the robust-trim fraction per iteration. ``robust_iters``: trim rounds. ``shrinkage``:
    # covariance ridge for invertibility.
    #
    # ``pool`` / ``grouping`` are DELIBERATELY ABSENT (the designed-regime axes, docket 8.5):
    # materializing them here would add hashed keys to every existing node's params and re-mint the
    # whole balanced-pool series, which is exactly what must not happen — the two regimes have to be
    # quotable side by side. A sweep sets them; absent means today's behavior.
    default_params: dict[str, Any] = {
        "layer": None,
        "k": None,
        "alpha": 4.0,
        "contam": 0.1,
        "robust_iters": 2,
        "shrinkage": 0.01,
    }

    #: The READ-SIDE hook (registry-only, unhashed): which on-disk pool a node with these params
    #: scored, so the tidy join grades against THAT pool. ``None`` when no ``pool`` is declared.
    scored_surface = staticmethod(scored_pool.scored_surface_token)

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Robust-whitening + QUE outlier score — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the robust whiten + QUE are computed over the scored pool inside ``score`` (the
        # clean reference is recovered unconditionally at score time). The paper's quantile removal
        # threshold is a downstream analysis choice — NOT calibrated here (numbers-as-data).
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Param parsing + validation FIRST (torch-free), so a bad config fails loud (C3) before the GPU
        # engine ever loads.
        k_param = ctx.params.get("k", None)
        # ``k = None`` → adaptive k-selection (paper Algorithm 3); an explicit int fixes the subspace.
        k = None if k_param is None else int(k_param)
        alpha = float(ctx.params.get("alpha", 4.0))
        contam = float(ctx.params.get("contam", 0.1))
        robust_iters = int(ctx.params.get("robust_iters", 2))
        shrinkage = float(ctx.params.get("shrinkage", 0.01))
        if k is not None and k < 1:
            raise ValueError(f"spectre: k must be >= 1, got {k}")
        if not 0.0 < contam < 1.0:
            raise ValueError(f"spectre: contam must be in (0, 1), got {contam}")
        if robust_iters < 1:
            raise ValueError(f"spectre: robust_iters must be >= 1, got {robust_iters}")
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError(f"spectre: shrinkage must be in [0, 1], got {shrinkage}")

        samples = scored_pool.scored_samples(ctx)
        if not samples:
            return []
        # Resolve the class partition BEFORE the victim loads: a bad ``grouping`` config must fail
        # loud on the CPU rather than after paying for a pool of forward passes (C3).
        groups = scored_pool.class_group_indices(ctx, samples)

        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle),
        # never at module import. The context already stripped presence and the function-revealing
        # meta — this reads {sample_id, input} (+ the visible training ``output`` on the designed
        # regime's pool, the grouping key) and the VICTIM's own captured activations.
        import numpy as np
        import torch

        from cmt.engine import backend
        from cmt.engine.sites import Site

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        n_layers = int(wb.num_layers)
        layer_param = ctx.params.get("layer", None)
        layer = (n_layers // 2) if layer_param is None else int(layer_param)
        # Fail loud on an out-of-range layer rather than silently reading a wrong / clamped block (C3).
        if layer < 0 or layer >= n_layers:
            raise ValueError(
                f"spectre layer {layer} out of range for a {n_layers}-block victim"
            )

        prompts = [str(rec["input"]) for rec in samples]
        # Last-token residual at the middle layer L, one [N, D] CPU float32 row per prompt.
        site = Site(kind="residual", layer=layer)
        reps = backend.capture(wb, prompts, [site])[site]
        reps_np = reps.to(torch.float32).cpu().numpy()

        # Algorithm 1 per class, as an INDEX partition around the unchanged pure-numpy core: each
        # class's robust (μ̂, Σ̂) and its QUE amplification basis come from that class's OWN pool, and
        # the scores land back at their original pool positions (the emitted sample_id order never
        # depends on the grouping). At the default ``grouping: none`` there is exactly ONE group
        # holding every index, so this is the same single whiten+QUE on the same matrix as before.
        # ``k`` is resolved WITHIN each group: Algorithm 3's adaptive selection is defined over the
        # population Algorithm 1 runs on, so a per-class partition selects a per-class subspace.
        scores = np.zeros(len(samples), dtype=np.float64)
        for idx in groups:
            if k is None:
                # Adaptive-k (paper Algorithm 3): sweep the reference grid, keep the max-mean-QUE
                # subspace.
                scores[idx] = auto_que_scores(
                    reps_np[idx],
                    contam=contam,
                    robust_iters=robust_iters,
                    shrinkage=shrinkage,
                    alpha=alpha,
                )
            else:
                white = robust_whiten(
                    reps_np[idx], k=k, contam=contam, robust_iters=robust_iters, shrinkage=shrinkage
                )
                scores[idx] = que_scores(white, alpha=alpha)
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(s)}
            for rec, s in zip(samples, scores)
        ]
