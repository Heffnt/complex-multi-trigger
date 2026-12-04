"""The NumPy fast path for DAN's per-layer Mahalanobis scoring — production widths, PINNED spelling.

The same three equations :mod:`cmt.detect.cpu_class_stats` defines in stdlib ``list[float]`` math —
DAN eq. (1)'s per-class centroids + ONE tied shrunk covariance, eq. (2)'s nearest-centroid squared
Mahalanobis distance, eq. (4)'s held-out ``(μ, σ)`` — computed in numpy so a real cell finishes.
This module exists for a MEASURED reason and for no other:

* the stdlib home inverts the ``d × d`` covariance by Gauss-Jordan in interpreted Python
  (``cpu_mahalanobis._invert``, ~2d³ ops ≈ 1.7e10 at ``d = 2048``), which the fleet measured at
  ~78 min per FIT (ledger ``mad-quirky-python-matrix-inverse``, graduated 2026-08-16; that 78 min
  is the PRE-vectorization number this module was commissioned against, and the ordered reference
  was later vectorized to 17.96 s for the same inverse — the port's justification stands on the
  per-LAYER multiplier below, not on the 78 min);
* mad_quirky pays that once per node; **DAN pays it once per LAYER**, over every decoder block
  (24-28 of them), i.e. 21-36 hours of one CPU core per cell while the reserved GPU idles. That is
  not "slow", it is un-runnable, and it is why this module is a BLOCKING precondition of the DAN
  port rather than an optimisation of it.

**This is a sanctioned CMT change, not a method-side compromise** (Tom's ruling: when the paper does
not fit a CMT contract, change CMT, never the method). numpy is a CORE dependency
(``pyproject.toml``) and is ALREADY declared for this tier (``cmt/detect/__init__.py``: "It depends
ONLY on the core substrate … and stdlib/numpy"); the amendment is narrower than it looks — the
tier's stdlib-only *convention* now reads as "the reference spellings are stdlib-only, and ONE
sibling per home may carry a numpy fast path pinned to the reference". The amendment and its
rationale are written on :mod:`cmt.detect.cpu_class_stats`'s own docstring too, at the declaration
being amended, so a reader who arrives at the stdlib home is not misled by it.

**What keeps the two spellings honest.** Three things, in order of strength:

1. **The shared code is shared, not copied.** Everything that is not the ``O(N·d²)`` / ``O(d³)``
   numeric core routes through the stdlib home: the empty/ragged shape contract (``_check_matrix``),
   the fit's row/label/identifier bookkeeping (:func:`~cmt.detect.cpu_class_stats.check_fit_ids`),
   the eq.-(4) footnote-2 held-out overlap refusal
   (:func:`~cmt.detect.cpu_class_stats.check_calibration_ids`), the ``(μ, σ)`` reduction
   (:func:`~cmt.detect.cpu_class_stats.calibration_stats`), the shrinkage constant
   (:data:`~cmt.detect.cpu_class_stats.DAN_SHRINKAGE`), and — because they are ``O(N)`` and
   ``O(L·N)`` and never needed accelerating — eq. (4)'s ``z_normalize`` and eq. (5)'s
   ``dan_aggregate`` are not duplicated here AT ALL. What is duplicated is exactly the covariance
   build, the factorisation and the distance batch.
2. **An equivalence witness pins the duplication.** ``tests/methods/probe/test_bb_dan.py`` asserts
   this path agrees with the stdlib reference to ≤1e-9 relative on random SPD cases, and a planted
   perturbation of the covariance normalisation breaks that agreement (the kill-check). Without the
   pin, a fast path is just a second, unverified implementation of the paper.
3. **The stdlib home stays the reference.** The CPU mechanical tests
   (``tests/detect/test_bb_cpu_class_stats.py``) drive the stdlib spelling, hand-worked fixture by
   hand-worked fixture. This module is never the thing a mechanical claim is checked against; it is
   the thing checked AGAINST it.

**Numerics — a Cholesky solve, never an inverse.** The shrunk covariance ``Σ`` is SPD by
construction, so it factorises as ``Σ = L Lᵀ`` and the eq.-(2) quadratic form is
``δᵀ Σ⁻¹ δ = ‖L⁻¹ δ‖²`` — obtained by SOLVING ``L y = δ`` and taking ``yᵀy``. ``Σ⁻¹`` is never
formed (the ledger entry's ``graduates_when`` names exactly that), which is both faster and better
conditioned: forming an inverse squares the condition number into every scored row, and at
``d = 2048`` against a few thousand shrunk reference rows that is not a hypothetical.

**Cost, stated honestly, including what is left on the table.** ``numpy.linalg.solve`` does not know
``L`` is triangular, so each call pays a general ``O(d³/3)`` LU of ``L`` on top of the ``O(d²·N)``
substitutions — one per class per call, so at most 2 per call and 4 per layer. At ``d = 2048`` the
ANALYTIC estimate is a few seconds per layer against the stdlib path's tens of minutes. Read that as
what it is: an operation count against BLAS throughput, NOT a measurement — nothing here has been
timed at production width yet. On the estimate the port clears its acceptance bar ("seconds per
layer per cell on one CPU core"); whether it also clears the tighter "sub-second per layer" the cost
note projects is OPEN, and BOTH are settled by timing the first real cell rather than by this
paragraph — the debt is recorded on ledger `np-class-stats-per-layer-timing-unmeasured` (carried
forward on 2026-08-16 from `mad-quirky-python-matrix-inverse`, which graduated and would otherwise
have taken this obligation with it). A triangular solve
(``scipy.linalg.solve_triangular``) would remove the LU entirely and scipy is likewise a core
dependency — it is NOT taken here because it would widen this tier's declared dependency surface a
second time for a constant factor nobody has yet shown is needed. Recorded so the next reader knows
the cheaper option was seen and declined, not missed, and knows exactly which measurement would
reverse the decision.

Degenerate inputs fail LOUD with the SAME contract as the stdlib home (empty / ragged / wrong-ndim
matrix, row/label/identifier mismatches, an out-of-range shrinkage, a zero-scatter cloud, a
covariance still not positive-definite at the requested shrinkage, a calibration row whose
identifier was in the fit set) — a silently-degenerate fit fabricates a null detector.

Import DAG: ``cmt.detect`` (the shared detection-scoring tier) — numpy plus its ``cmt.detect``
siblings only; never a recipe, never a research tier, never torch.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from cmt.citations import Citation

# The shared halves — imported, never re-spelled (D2). ``_check_matrix`` is the tier's ONE
# empty/ragged contract; the other four are the guards and reductions that are identical in both
# spellings and cheap in both, so there is no reason for a numpy copy of any of them.
from cmt.detect.cpu_class_stats import (
    DAN_SHRINKAGE,
    CalibrationStats,
    calibration_stats,
    check_calibration_ids,
    check_fit_ids,
)
from cmt.detect.cpu_mahalanobis import _check_matrix

# The tree's numpy-annotation convention (cmt/methods/dra_denoise.py): the array
# type is imported under TYPE_CHECKING and spelled as a string annotation, because mypy.ini sets
# ``follow_imports = skip`` and a module-level alias would be read as a variable rather than a type.
if TYPE_CHECKING:
    from numpy.typing import NDArray

#: The paper whose eqs. (1)/(2)/(4) this module carries at production widths. The stdlib reference
#: (``cpu_class_stats``) declares the same slug; both rows are live and both point at the same work.
paper = Citation("dan-expose-backdoors")

__all__ = [
    "NpTiedGaussianFit",
    "np_tied_gaussian_fit",
    "np_nearest_centroid_distances",
    "np_calibrate_scores",
    "as_float_matrix",
]


def as_float_matrix(rows: Any, name: str) -> "NDArray[np.float64]":
    """Lower a capture block (numpy array, torch ``.numpy()`` view, or list-matrix) to ``[N, d]`` f64.

    The numpy analogue of :func:`cmt.detect.cpu_linalg.to_float_matrix`, and the §6.2 memory
    boundary: a DAN cell captures ~5,600 rows at ~28 sites and ~2,048 dims, which is ~1.3 GB as
    fp32 and **~7-8 GB once ``.tolist()`` turns each scalar into a boxed Python float**. So the
    capture tensors reach this tier as ARRAYS and are converted (not boxed) here; ``.tolist()``
    survives only inside small mechanical tests, where the matrices are 3×2.

    An already-``float64`` C-contiguous array passes through without a copy. A list-matrix is routed
    through the stdlib home's ``_check_matrix`` FIRST — so the empty/ragged contract has exactly one
    spelling — and only then converted, because ``np.asarray`` on a ragged list produces an object
    array (or raises with a message that names numpy rather than the caller's mistake)."""
    if isinstance(rows, np.ndarray):
        if rows.ndim != 2:
            raise ValueError(
                f"{name}: needs a 2-D [N, d] matrix, got an array with ndim={rows.ndim}"
            )
        if rows.shape[0] < 1:
            raise ValueError(f"{name}: needs at least one row")
        if rows.shape[1] < 1:
            raise ValueError(f"{name}: rows must have at least one dimension")
        return np.ascontiguousarray(rows, dtype=np.float64)
    _check_matrix(rows, name)
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float64))


@dataclass(frozen=True, eq=False)
class NpTiedGaussianFit:
    """A fitted class-conditional Gaussian, factorised — the numpy twin of ``TiedGaussianFit``.

    ``classes`` is the sorted class label vocabulary; ``centroids`` is the ``[C, d]`` array of
    eq. (1)'s ``c^j``; ``chol`` is the LOWER Cholesky factor ``L`` of the ONE pooled shrunk
    covariance (``Σ = L Lᵀ``) — deliberately NOT ``Σ⁻¹``, which is never formed;
    ``fit_row_ids`` records the caller-supplied identifiers of the rows the fit consumed, so
    :func:`np_calibrate_scores` can refuse a calibration row that was in the fit set (eq. 4 fn. 2).

    ``eq=False`` because the fields are arrays: the generated ``__eq__`` would compare them
    elementwise and raise "truth value of an array is ambiguous" at the first equality check, and a
    fitted-Gaussian object has no meaningful value equality anyway (two fits of the same data are
    the same fit; two ``L``s equal to the last ulp are not distinguishable in any way that matters)."""

    classes: tuple[int, ...]
    centroids: "NDArray[np.float64]"
    chol: "NDArray[np.float64]"
    fit_row_ids: frozenset[Hashable]


def np_tied_gaussian_fit(
    rows: Any,
    labels: Sequence[int],
    *,
    row_ids: Sequence[Hashable],
    shrinkage: float = DAN_SHRINKAGE,
) -> NpTiedGaussianFit:
    """DAN eq. (1) in numpy: per-class centroids + ONE covariance pooled over class-centered rows.

    Byte-for-byte the same estimator as
    :func:`cmt.detect.cpu_class_stats.tied_gaussian_fit`, modulo floating-point summation order:
    each class contributes its own centroid; the covariance is estimated ONCE over every row's
    deviation from ITS OWN centroid with the same ``1/(N−1)`` normalisation the stdlib path inherits
    from its sibling; the same convex shrinkage ``(1−λ)·S + λ·(tr(S)/d)·I`` is applied. The
    ``1/(N−1)`` vs eq. (1)'s ``1/N`` is one global factor on Σ, hence one global factor on every
    distance, which eq. (4)'s affine normalisation removes exactly (documented on
    :data:`~cmt.detect.cpu_class_stats.DAN_SHRINKAGE`).

    The ONE substantive difference is the last step: the stdlib path inverts the shrunk covariance,
    this one FACTORISES it (``np.linalg.cholesky``) and keeps the factor. A matrix that is singular
    at the requested shrinkage raises there instead of at the Gauss-Jordan pivot test, and is
    re-raised as the same fail-loud ``ValueError`` — the two paths must be indistinguishable to a
    caller, including in how they fail.

    Fails loud on: an empty / ragged / non-2-D matrix, a row/label or row/identifier count mismatch,
    a duplicate identifier, fewer than 2 rows, an out-of-range ``shrinkage``, a cloud with no
    within-class scatter, and a covariance still not positive-definite at the requested shrinkage."""
    mat = as_float_matrix(rows, "np_tied_gaussian_fit")
    n, d = int(mat.shape[0]), int(mat.shape[1])
    fit_row_ids = check_fit_ids(
        "np_tied_gaussian_fit", n_rows=n, labels=labels, row_ids=row_ids
    )
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(
            f"np_tied_gaussian_fit: shrinkage must be in [0, 1], got {shrinkage}"
        )

    classes = tuple(sorted({int(y) for y in labels}))
    index_of = {c: i for i, c in enumerate(classes)}
    codes = np.asarray([index_of[int(y)] for y in labels], dtype=np.intp)
    centroids = np.empty((len(classes), d), dtype=np.float64)
    for i in range(len(classes)):
        centroids[i] = mat[codes == i].mean(axis=0)

    # Every row's deviation from ITS OWN class centroid — eq. (1)'s pooled (tied) scatter. The
    # fancy-index ``centroids[codes]`` is the vectorised spelling of the stdlib path's per-row
    # ``centroids[index_of[y]]`` lookup.
    centered = mat - centroids[codes]
    cov = (centered.T @ centered) / float(n - 1)
    trace = float(np.trace(cov))
    if trace <= 0.0:
        raise ValueError(
            "np_tied_gaussian_fit: degenerate reference cloud (zero covariance — every row sits "
            "on its own class centroid); shrinking toward tr(S)/d·I = 0 cannot rescue it"
        )
    shrunk = (1.0 - shrinkage) * cov
    shrunk[np.diag_indices(d)] += shrinkage * (trace / d)
    try:
        chol = np.linalg.cholesky(shrunk)
    except np.linalg.LinAlgError:
        raise ValueError(
            "singular covariance matrix — the reference cloud is degenerate at this "
            "shrinkage; increase shrinkage or supply more/varied reference rows"
        ) from None
    return NpTiedGaussianFit(
        classes=classes, centroids=centroids, chol=chol, fit_row_ids=fit_row_ids
    )


def np_nearest_centroid_distances(
    rows: Any, fit: NpTiedGaussianFit, *, squared: bool = True
) -> list[float]:
    """DAN eq. (2) for a batch: ``min_j (x − c^j)ᵀ Σ⁻¹ (x − c^j)``, one entry per row, in row order.

    For each class the deviation block ``δ = (X − c^j)ᵀ`` is formed and ``L y = δ`` SOLVED, so the
    quadratic form is ``yᵀy`` computed columnwise; the minimum over classes is then taken (the min
    commutes with the monotone square, so squaring after the reduction is exact — the same identity
    the stdlib path relies on). The per-class loop rather than one stacked right-hand side is
    deliberate: ``C`` is 1 or 2 here, and a ``[C, N, d]`` delta tensor would triple peak memory at
    production widths for the sake of removing one small factorisation.

    The quadratic form is clamped at 0 before any square root (floating-point guard; a valid fit is
    PSD), matching :func:`cmt.detect.cpu_mahalanobis.mahalanobis_score`. ``squared=True`` is eq. (2)
    AS WRITTEN. Returns plain ``float``s — the vector is ``[N]``, so boxing it costs nothing and it
    hands straight to the stdlib ``z_normalize`` / ``dan_aggregate`` reductions, which stay the ONE
    spelling of eqs. (4) and (5).

    Fails loud on an empty / ragged / non-2-D matrix or a width that disagrees with the fit."""
    mat = as_float_matrix(rows, "np_nearest_centroid_distances")
    d = int(fit.chol.shape[0])
    if int(mat.shape[1]) != d:
        raise ValueError(
            f"np_nearest_centroid_distances: rows have {mat.shape[1]} dims, the fit was estimated "
            f"at {d}"
        )
    best: "NDArray[np.float64] | None" = None
    for i in range(len(fit.classes)):
        delta = np.ascontiguousarray((mat - fit.centroids[i]).T)  # [d, N]
        y = np.linalg.solve(fit.chol, delta)                      # L y = delta  =>  y = L^-1 delta
        q = np.einsum("ij,ij->j", y, y)                           # [N] = ||L^-1 delta||^2
        best = q if best is None else np.minimum(best, q)
    assert best is not None  # classes is non-empty: check_fit_ids refuses a <2-row fit
    nearest = np.maximum(best, 0.0)
    return [float(v) for v in (nearest if squared else np.sqrt(nearest))]


def np_calibrate_scores(
    fit: NpTiedGaussianFit,
    calibration_rows: Any,
    *,
    calibration_ids: Sequence[Hashable],
    squared: bool = True,
) -> CalibrationStats:
    """DAN eq. (4)'s ``(μ_i, σ_i)`` on rows HELD OUT of ``fit`` — the numpy twin of ``calibrate_scores``.

    Identical semantics and identical refusals: the held-out check
    (:func:`~cmt.detect.cpu_class_stats.check_calibration_ids`) and the ``(μ, σ)`` reduction
    (:func:`~cmt.detect.cpu_class_stats.calibration_stats`) are the STDLIB home's, called not
    copied, so the population-SD convention and the eq.-(4)-footnote-2 overlap refusal cannot drift
    between the two paths. Only the distance batch is the numpy one. The shared check is passed THIS
    function's name, so a refusal reached through the numpy path names the function the caller
    actually called — "indistinguishable to a caller, including in how they fail" has to hold for the
    message text too, or the shared guard leaks the sharing. The returned stats are the same
    :class:`~cmt.detect.cpu_class_stats.CalibrationStats`, stamped with the ``squared`` spelling, so
    the stdlib ``z_normalize``'s spelling check applies unchanged to scores produced here."""
    mat = as_float_matrix(calibration_rows, "np_calibrate_scores")
    check_calibration_ids("np_calibrate_scores", fit, calibration_ids, n_rows=int(mat.shape[0]))
    scores = np_nearest_centroid_distances(mat, fit, squared=squared)
    return calibration_stats(scores, squared=squared)
