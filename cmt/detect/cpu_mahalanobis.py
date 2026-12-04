"""Torch-free Mahalanobis / LOF trusted-cloud outlier core (the shared MAD home).

The single canonical home (P-b) for the trusted-only anomaly statistics TWO kinds consume: the
blind ``mad_quirky`` probe (:mod:`cmt.methods.probe.papers.mad_quirky`) fits a Gaussian on its
trusted-clean activation cloud and scores eval rows by distance-from-trusted, and the deferred
``elk_mahalanobis_anomaly`` interp sibling reads the IDENTICAL math. Per the canonical-home
discipline it therefore lives ONCE at the kinds' lowest common ancestor — ``cmt.detect``, the
shared detection-scoring tier — beside :mod:`cmt.detect.cpu_linalg`, whose ``list[float]`` surface
it mirrors: callers ``.tolist()`` their capture tensors at this boundary and get plain lists back,
so the §13 CPU mechanical tests drive the exact production scoring path without a GPU.

**The interior is numpy, and it is BIT-IDENTICAL to the list-of-floats reference it replaces.**
The reference spelling was pure interpreted Python, which made ``mad_quirky`` cost ~88% of a
campaign's GPU-hours while the reserved GPU idled (ledger ``mad-quirky-python-matrix-inverse``;
measured 2026-07-25: median 1213 s/node, max 5217 s). numpy is already a CORE dependency and is
already sanctioned for this tier (see :mod:`cmt.detect`'s "stdlib/numpy" import contract), so the
fix is a spelling change, not a dependency change.

Bit-identity is not an aspiration here, it is the CONSTRUCTION rule, because ``mad_quirky`` /
``elk_mahalanobis_anomaly`` suspicions already on disk are compared against new ones — a scorer
that shifted the numbers would silently invalidate those comparisons. Every reduction in this
module is therefore accumulated in the SAME strict order the Python ``sum()`` it replaces used
(:func:`_ordered_gram` is the one primitive that does it), and every non-reduction step is
elementwise, where IEEE-754 is deterministic. What is FORBIDDEN here, and why the obvious
"faster" rewrites are absent: ``A.T @ A`` / ``np.sum`` / ``linalg.inv`` / a Cholesky solve all
re-associate the sum (BLAS blocks and fuses, ``np.sum`` is pairwise), which perturbs the last
bits and can reorder two near-tied suspicions — i.e. change a scientific result. If a future
change wants that extra ~10x, it must re-address the corpus deliberately, not by accident.

**AMENDMENT (2026-08-14, CORRECTED 2026-08-16) — "the exact production scoring path" is no longer
true for every consumer, and the honest statement is here rather than only where the exception
lives.** TWO numpy siblings now exist beside this module, each carrying the ``O(N·d²)`` / ``O(d³)``
core of one half of it in BLAS, and each pinned back to these formulas by an equivalence witness
rather than trusted: :mod:`cmt.detect.np_class_stats` (the DAN port's class-conditional half,
2026-08-14) and :mod:`cmt.detect.np_mahalanobis` (the single-cloud Mahalanobis + LOF half,
2026-08-16, Tom's re-mint ruling). **This module is untouched and remains the REFERENCE**: its
formulas are what the CPU mechanical tests pin, and a caller that does not opt into a sibling is
still running exactly what is tested here.

WHAT ROUTES WHERE, because the difference is a scientific one and not a performance one. The
siblings RE-ASSOCIATE, so they cannot be reached by accident — only through a hashed param that
changes the caller's node address. ``mad_quirky`` takes ``numerics: "blas"`` (the default from
2026-08-16) and mints a new series; ``numerics: "ordered"`` is this module and reproduces the
pre-existing one. ``elk_contrast_probe``, ``spectre`` and the stdlib DAN path opted into nothing and
are bit-unchanged.

THE 2026-08-14 VERSION OF THIS PARAGRAPH IS CORRECTED, not merely extended, and the correction is
worth reading because the same mistake is easy to repeat. It said ``_invert`` "is a Gauss-Jordan
inverse in interpreted Python: ~2d³ ops, measured at ~78 min per fit at d = 2048". The 78 min was a
2026-07-25 measurement of the PRE-vectorization implementation and had already been superseded when
it was quoted: this module was vectorized on 2026-08-13, and benchmarked on the real hardware on
2026-08-15 at 17.96 s for ``_invert`` at the dominant production shape. The same benchmark showed the
cost was never mostly here anyway — at ``d = 2048`` with a 4,800-row cloud the ordered path spends
76.5% of its wall time in the ``O(d²·n)`` covariance build, 19.2% in ``_invert`` and 4.3% scoring —
and that ``score: "lof"`` never reaches ``_invert`` at all, its cost being ``lof_scores``' pairwise
build (measured live on a123: 1,282-2,941 s/node, against 18-58 s for the mahalanobis branch). A
stale number quoted as current is how an optimisation gets aimed at the wrong function; both halves
are vectorised in the sibling for that reason.

Degenerate inputs fail LOUD (an empty / too-small / zero-variance trusted cloud, a singular
covariance under ``shrinkage=0``, a ragged matrix, an out-of-range ``shrinkage`` / ``k``): a
silently-degenerate fit would fabricate a null detector, the exact failure mode the fail-loud
discipline exists to prevent.

Import DAG: stdlib + numpy — never a recipe, never a research tier, never torch.
"""
from __future__ import annotations

import numpy as np

__all__ = ["mahalanobis_fit", "mahalanobis_score", "mahalanobis_scores", "lof_scores"]

# The fitted trusted-Gaussian pair: (mean [d], inverse shrunk covariance [d, d]).
MahalanobisFit = tuple[list[float], list[list[float]]]

# --- the two tile heights -----------------------------------------------------------------------
#
# Both are PURE memory-traffic knobs and neither can change a result: every tile still sweeps its
# complete reduction range in the same order, so the arithmetic is identical for any tile height
# (pinned by ``test_mahalanobis_tile_height_is_a_pure_traffic_knob``). They are sized so the buffer
# that must stay cache-resident does, at the largest hidden dim in the model tranche (d = 2048), and
# they differ because the resident buffer differs. Re-tune freely on new hardware — it is a
# performance choice, never a numerical one.

#: :func:`_ordered_gram` keeps an accumulator AND a term buffer resident across the whole ``t``
#: sweep — 2 x 32 x 2048 x 8 B = 1 MiB at d = 2048.
_GRAM_TILE = 32

#: :func:`_invert`'s row update keeps only the term buffer resident (the augmented rows themselves
#: are streamed once per column, which is the irreducible traffic) — 8 x 2 x 2048 x 8 B = 256 KiB.
#: Smaller than :data:`_GRAM_TILE` because the row is twice as wide (``[A | I]``) and nothing else
#: needs to stay hot.
_INVERT_TILE = 8


# --- shared validation helpers ------------------------------------------------------------------


def _check_matrix(rows: list[list[float]], name: str) -> int:
    """Fail loud on an empty or ragged ``[N, d]`` list-matrix; return ``d``."""
    if not rows:
        raise ValueError(f"{name}: needs at least one row")
    d = len(rows[0])
    if d < 1:
        raise ValueError(f"{name}: rows must have at least one dimension")
    for i, r in enumerate(rows):
        if len(r) != d:
            raise ValueError(f"{name}: ragged matrix — row {i} has {len(r)} dims, expected {d}")
    return d


def _euclidean(a: list[float], b: list[float]) -> float:
    """Plain Euclidean distance ``‖a − b‖`` (the LOF metric)."""
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


# --- the ordered reduction (the one primitive that buys the speed without moving the numbers) ----


def _ordered_gram(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """``out[p, q] = Σ_t X[t, p] · Y[t, q]``, accumulated in STRICT ascending ``t``.

    The single vectorized reduction this module is allowed to use, and the reason it can be: it
    reproduces Python's ``sum(x[p] * y[q] for x, y in zip(X, Y))`` **bit for bit**. Two properties
    make that true and both are load-bearing —

    * the accumulator starts at ``0.0`` and each term is added with a separate rounded multiply
      and a separate rounded add, exactly as the ``sum()`` generator did on the fleet's pinned
      Python 3.11 (``sum()``'s ``int`` 0 start dispatches to ``float.__radd__``, so it is a
      ``0.0 + x`` first step too — and see :func:`_ordered_column_sum` on why the interpreter
      version is load-bearing here); and
    * ``t`` advances one index at a time, so no term is ever re-associated with another.

    Tiling over the OUTPUT rows (:data:`_GRAM_TILE`) is what makes it fast — the tile stays cache-
    resident across the whole ``t`` sweep, turning an O(t·p·q)-traffic accumulation into an
    O(t·q)-traffic one — and it is order-preserving by construction, since each tile still sweeps
    the complete ``t`` range in order. It is NOT ``X.T @ Y``: BLAS blocks and fuses the sum, which
    would perturb the last bits (see the module docstring).

    Both operands are ``[T, ·]`` float64 arrays sharing the reduction axis."""
    n_t, p = X.shape
    q = Y.shape[1]
    out = np.empty((p, q), dtype=np.float64)
    for p0 in range(0, p, _GRAM_TILE):
        p1 = min(p0 + _GRAM_TILE, p)
        acc = np.zeros((p1 - p0, q), dtype=np.float64)
        term = np.empty_like(acc)
        for t in range(n_t):
            np.multiply(X[t, p0:p1, None], Y[t], out=term)
            acc += term
        out[p0:p1] = acc
    return out


def _ordered_column_sum(X: np.ndarray) -> np.ndarray:
    """``out[j] = Σ_t X[t, j]`` in strict ascending ``t`` — the column-sum twin of
    :func:`_ordered_gram`, replacing ``sum(r[j] for r in rows)``.

    Deliberately NOT ``X.sum(0)``: numpy's reduction is PAIRWISE, which re-associates the sum.

    And deliberately not the builtin ``sum()`` either — which is the ONE genuinely surprising thing
    about this module, so it is written down here rather than rediscovered. **CPython's ``sum()``
    is not a fixed formula across interpreter versions.** Up to 3.11 it accumulates naively; from
    3.12 its float fast path switched to Neumaier compensated summation (gh-100425), which lands on
    a different last bit for ~85% of realistic activation-sized reductions. The corpus this module's
    numbers must stay comparable with was produced on the fleet's pinned Python 3.11 (``install.sh``
    creates the conda env at ``python=3.11``), i.e. under NAIVE accumulation — so naive is what the
    ordered reductions here reproduce, and they reproduce it on EVERY interpreter. That makes the
    numpy spelling strictly more reproducible than the interpreted one it replaces, which silently
    changed value when run on a newer Python."""
    acc = np.zeros(X.shape[1], dtype=np.float64)
    for t in range(X.shape[0]):
        acc += X[t]
    return acc


def _invert(mat: np.ndarray) -> np.ndarray:
    """Invert a square matrix by Gauss–Jordan with partial pivoting.

    Vectorized per ROW OPERATION, not per algorithm: the elimination visits columns in the same
    order, picks the same pivot (``argmax`` returns the first maximum, as ``max()`` did), and
    applies the same two elementwise IEEE ops (``x - f*y``) to the same entries — so it is
    bit-identical to the list-of-lists Gauss–Jordan it replaces, while doing one O(d·2d) array
    update per column instead of d interpreted list comprehensions. The reference's
    ``aug[r][col] != 0.0`` skip is preserved exactly (rows it would skip are restored), because a
    ``x - 0.0*y`` no-op is not quite a no-op on signed zeros.

    Fails loud on a (near-)singular matrix — for the shrunk covariance this means the trusted
    cloud is degenerate at the requested ``shrinkage`` (raise it, or supply more trusted rows),
    never a silently-garbage inverse."""
    d = mat.shape[0]
    scale = max(1.0, float(np.abs(mat).max()))
    # Augmented [A | I], row-reduced in place.
    aug = np.empty((d, 2 * d), dtype=np.float64)
    aug[:, :d] = mat
    aug[:, d:] = np.eye(d, dtype=np.float64)
    term = np.empty((_INVERT_TILE, 2 * d), dtype=np.float64)
    for col in range(d):
        pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
        pivot = float(aug[pivot_row, col])
        if abs(pivot) <= 1e-12 * scale:
            raise ValueError(
                "singular covariance matrix — the trusted cloud is degenerate at this "
                "shrinkage; increase shrinkage or supply more/varied trusted rows"
            )
        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]
        aug[col] *= 1.0 / pivot
        # The reference eliminates every OTHER row whose pivot-column entry is non-zero. Snapshot
        # the multipliers before any row is overwritten (the reference reads each row's entry
        # before touching that row, and only that row's own update can change it), and snapshot
        # the pivot row itself — the tiled update writes THROUGH the rows it reads, so the
        # eliminator must be a copy, not a view into ``aug``.
        prow = aug[col].copy()
        factors = aug[:, col].copy()
        # Rows the reference does not touch: the pivot row, plus any row already zero in this
        # column. Restoring them afterwards keeps even signed zeros identical (``x - 0.0*y`` is
        # not a no-op when y < 0 and x is -0.0).
        skip = np.union1d(np.flatnonzero(factors == 0.0), np.array([col]))
        saved = aug[skip].copy()
        for r0 in range(0, d, _INVERT_TILE):
            r1 = min(r0 + _INVERT_TILE, d)
            view = term[: r1 - r0]
            np.multiply(factors[r0:r1, None], prow, out=view)
            aug[r0:r1] -= view
        aug[skip] = saved
    return aug[:, d:]


# --- Mahalanobis: fit the trusted Gaussian, score distance-from-trusted --------------------------


def mahalanobis_fit(rows: list[list[float]], *, shrinkage: float) -> MahalanobisFit:
    """Fit ``(mean, inv_cov)`` of the trusted cloud with shrinkage-regularized covariance.

    ``rows`` is the ``[N, d]`` trusted-clean activation matrix (plain Python lists). The sample
    covariance ``S`` (``1/(N−1)`` normalization) is shrunk toward the scaled identity —
    ``Σ = (1−λ)·S + λ·(tr(S)/d)·I`` with ``λ = shrinkage`` — the standard regularization that keeps
    the fit invertible when ``d`` exceeds the trusted-pool size (the MAD-Quirky default,
    ``λ = 0.01``). Returns the mean and the INVERSE shrunk covariance, the pair
    :func:`mahalanobis_score` consumes.

    Fails loud on: fewer than 2 rows (no covariance), a ragged matrix, ``shrinkage`` outside
    ``[0, 1]``, an all-identical cloud (zero covariance — shrinkage toward ``tr(S)/d·I = 0`` cannot
    rescue it), and a covariance still singular at the requested shrinkage."""
    d = _check_matrix(rows, "mahalanobis_fit")
    n = len(rows)
    if n < 2:
        raise ValueError(f"mahalanobis_fit: needs at least 2 trusted rows to fit a covariance, got {n}")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"mahalanobis_fit: shrinkage must be in [0, 1], got {shrinkage}")

    arr = np.asarray(rows, dtype=np.float64)
    mean_arr = _ordered_column_sum(arr) / n          # = sum(r[j] for r in rows) / n
    centered = arr - mean_arr                        # elementwise: x − μ
    denom = float(n - 1)
    cov = _ordered_gram(centered, centered) / denom  # = sum(c[i]*c[j] for c in centered) / denom
    # tr(S) reduces over d, not over the cloud, so it is free either way — but it is spelled as an
    # EXPLICIT naive accumulation rather than ``sum()`` for the same reason as everything else in
    # this module: see _ordered_column_sum on why builtin ``sum()`` is not a fixed formula.
    trace = 0.0
    for x in np.diagonal(cov).tolist():
        trace += x
    if trace <= 0.0:
        raise ValueError(
            "mahalanobis_fit: degenerate trusted cloud (zero covariance — all rows identical)"
        )
    target = trace / d  # shrink toward the scaled identity (tr(S)/d)·I
    shrunk = (1.0 - shrinkage) * cov + 0.0           # off-diagonal: (1−λ)·S_ij + 0.0
    diag = np.arange(d)
    shrunk[diag, diag] = (1.0 - shrinkage) * cov[diag, diag] + shrinkage * target
    return mean_arr.tolist(), _invert(shrunk).tolist()


def mahalanobis_scores(
    rows: list[list[float]], mean: list[float], inv_cov: list[list[float]]
) -> list[float]:
    """The Mahalanobis distances of MANY ``rows`` at once — the batched form of
    :func:`mahalanobis_score`, and the entry point a per-sample detector should call.

    Scoring a pool one row at a time re-pays the O(d²) quadratic form in interpreted Python for
    every sample; batching pays it once as two ordered reductions over the whole pool. Bit-
    identical to calling :func:`mahalanobis_score` in a loop: the inner contraction accumulates
    over ``j`` and the outer over ``i``, each in the same strict ascending order the nested
    ``sum()`` generators used (:func:`_ordered_gram`).

    Fails loud on an empty batch or any row's dimension mismatch."""
    if not rows:
        raise ValueError("mahalanobis_scores: needs at least one row to score")
    d = len(mean)
    for row in rows:
        if len(row) != d or len(inv_cov) != d:
            raise ValueError(
                f"mahalanobis_score: dimension mismatch — row {len(row)}, mean {d}, "
                f"inv_cov {len(inv_cov)}"
            )
    delta = np.asarray(rows, dtype=np.float64) - np.asarray(mean, dtype=np.float64)
    # inv_covᵀ and deltaᵀ share the contracted axis j, so _ordered_gram reduces over exactly the
    # index the reference's inner ``sum(... for j in ...)`` did: inner[i, m] = Σ_j Σ⁻¹[i,j]·δ[m,j].
    inner = _ordered_gram(np.ascontiguousarray(np.asarray(inv_cov, dtype=np.float64).T),
                          np.ascontiguousarray(delta.T))
    # …and the outer ``sum(delta[i]*inner_i for i in ...)`` reduces over i, one scalar per sample.
    quad = np.zeros(delta.shape[0], dtype=np.float64)
    delta_t = np.ascontiguousarray(delta.T)
    for i in range(d):
        quad += delta_t[i] * inner[i]
    # Clamp-then-root in Python floats, so this is the same two operations the reference ran.
    return [max(float(q), 0.0) ** 0.5 for q in quad]


def mahalanobis_score(row: list[float], mean: list[float], inv_cov: list[list[float]]) -> float:
    """The Mahalanobis distance ``√((x−μ)ᵀ Σ⁻¹ (x−μ))`` of ``row`` from the fitted trusted Gaussian.

    Higher = further from the trusted-clean cloud = more anomalous (the per-sample suspicion the
    detector emits). The quadratic form is clamped at 0 before the square root (floating-point
    guard; a valid fit is PSD). Fails loud on a dimension mismatch.

    The single-row face of :func:`mahalanobis_scores` — ONE formula, so the batched and per-row
    paths cannot drift apart. Callers scoring a whole pool should call the batched form."""
    return mahalanobis_scores([row], mean, inv_cov)[0]


# --- LOF: local-outlier-factor of test rows against the trusted cloud ----------------------------


def _lrd(k: int, reach_sum: float) -> float:
    """Local reachability density ``k / Σ reach-dist``; ``inf`` when the reach-sum is 0 (the point
    coincides with a duplicated neighborhood — maximally dense, deterministic convention)."""
    return float("inf") if reach_sum == 0.0 else k / reach_sum


def _lof_ratio(mean_neighbor_lrd: float, own_lrd: float) -> float:
    """``mean(lrd(o)) / lrd(p)`` with the deterministic ``inf`` conventions documented on
    :func:`lof_scores` (``inf/inf → 1.0``: a duplicate of a duplicated cluster is a perfect inlier;
    ``finite/inf → 0.0``: denser than its neighborhood)."""
    if own_lrd == float("inf"):
        return 1.0 if mean_neighbor_lrd == float("inf") else 0.0
    return mean_neighbor_lrd / own_lrd


def lof_scores(rows: list[list[float]], cloud: list[list[float]], *, k: int) -> list[float]:
    """Local Outlier Factor of each test ``row`` against the trusted ``cloud`` (Breunig et al.).

    Neighborhoods are drawn from the trusted cloud ONLY (the MAD-Quirky online setting: the
    reference density is trusted-clean, never the test pool). For each cloud point the k-distance
    and local reachability density are precomputed (neighbors exclude the point itself, ties broken
    by index — deterministic); each test row is then scored
    ``LOF = mean(lrd(neighbor)) / lrd(row)``. ~1 = as dense as the trusted cloud (inlier);
    ≫1 = local outlier (the per-sample suspicion). Degenerate-density conventions: a zero
    reach-sum gives ``lrd = inf``; ``inf/inf → 1.0`` and ``finite/inf → 0.0``.

    Fails loud on: an empty test matrix, an empty/ragged cloud, a test/cloud dimension mismatch,
    ``k < 1``, and a cloud smaller than ``k + 1`` (each cloud point needs ``k`` neighbors besides
    itself)."""
    d_rows = _check_matrix(rows, "lof_scores(rows)")
    d_cloud = _check_matrix(cloud, "lof_scores(cloud)")
    if d_rows != d_cloud:
        raise ValueError(f"lof_scores: dimension mismatch — rows {d_rows}, cloud {d_cloud}")
    if k < 1:
        raise ValueError(f"lof_scores: k must be >= 1, got {k}")
    if len(cloud) < k + 1:
        raise ValueError(
            f"lof_scores: cloud of {len(cloud)} points cannot supply k={k} neighbors per point "
            f"(needs at least k+1 = {k + 1})"
        )

    n = len(cloud)
    # Pairwise cloud distances + each cloud point's k-nearest neighborhood (self excluded).
    cloud_dist = [[_euclidean(cloud[i], cloud[j]) for j in range(n)] for i in range(n)]
    neighbors: list[list[int]] = []
    k_dist: list[float] = []
    for i in range(n):
        order = sorted((j for j in range(n) if j != i), key=lambda j: (cloud_dist[i][j], j))
        nbrs = order[:k]
        neighbors.append(nbrs)
        k_dist.append(cloud_dist[i][nbrs[-1]])

    cloud_lrd = [
        _lrd(k, sum(max(k_dist[o], cloud_dist[i][o]) for o in neighbors[i])) for i in range(n)
    ]

    out: list[float] = []
    for row in rows:
        dists = [_euclidean(row, c) for c in cloud]
        order = sorted(range(n), key=lambda j: (dists[j], j))
        nbrs = order[:k]
        row_lrd = _lrd(k, sum(max(k_dist[o], dists[o]) for o in nbrs))
        mean_nbr = sum(cloud_lrd[o] for o in nbrs) / k
        out.append(_lof_ratio(mean_nbr, row_lrd))
    return out
