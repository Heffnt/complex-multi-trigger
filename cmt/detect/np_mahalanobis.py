"""The NumPy/BLAS fast path for the trusted-cloud outlier core — production widths, RE-MINTING.

The same two statistics :mod:`cmt.detect.cpu_mahalanobis` defines as the ordered REFERENCE — the
trusted-Gaussian Mahalanobis distance and the trusted-cloud Local Outlier Factor — computed with
BLAS instead of with a strictly-ordered interpreted reduction, so a production-width node finishes
in seconds instead of tens of minutes. It is the Mahalanobis/LOF twin of
:mod:`cmt.detect.np_class_stats` (the DAN port's already-landed numpy sibling of
:mod:`cmt.detect.cpu_class_stats`) and it is built to that module's shape deliberately: one home per
statistic, the reference stays the reference, the fast path is PINNED to it by an equivalence
witness rather than trusted.

**Why this module is allowed to move the numbers, when its sibling reference is not.** The reference
is bit-ordered on purpose: ``mad_quirky`` / ``elk_mahalanobis_anomaly`` suspicions already on disk
are compared against new ones, and AUROC is a pure RANKING statistic, so a last-bit drift can swap
two near-tied samples and change a scientific result. That constraint is not waived here — it is
DISCHARGED by re-addressing. Tom's ruling (2026-08-16, "go with the fast solver and re-mint the old
nodes"): ``mad_quirky`` takes a hashed ``numerics`` param, ``"blas"`` (this module) mints a NEW
series of node addresses and ``"ordered"`` (the reference) keeps the old ones. The two series are
therefore never compared row-for-row and never blended — they are two addresses, the same discipline
``clibe``'s ``perturb_site`` and ``confguard``'s ``P`` pair carry. Nothing that did NOT opt in
(``elk_contrast_probe``, ``spectre``, the stdlib DAN path) is touched, so no corpus outside
``mad_quirky``'s re-mint changes by a bit.

**What is fast, and what the measurement said to make fast.** The ledger entry this module drains
(``mad-quirky-python-matrix-inverse``) named ``_invert`` as the cost, and by the time it was measured
on real hardware that had stopped being true. At the dominant production shape (d = 2048, 4,800
trusted rows, 800 scored rows) the ORDERED path spends 76.5% of its wall time in the ``O(d²·n)``
covariance build, 19.2% in ``_invert`` and 4.3% scoring. And the ``score: "lof"`` branch never
reaches ``_invert`` at all — its cost is ``lof_scores``' interpreted ``O(N_cloud²·d)`` pairwise
build, measured live on a123 at 1,282-2,941 s per node against 18-58 s for the mahalanobis branch.
So this module vectorises all three, in the order the measurement ranks them:

* the covariance build becomes one ``centered.T @ centered`` gemm;
* the inverse is never formed — the shrunk covariance is SPD by construction, so it FACTORISES as
  ``Σ = L Lᵀ`` and the quadratic form is ``δᵀ Σ⁻¹ δ = ‖L⁻¹ δ‖²``, obtained by SOLVING ``L y = δ``.
  This is the ``graduates_when`` clause's "a numpy solve, never forming the inverse", verbatim, and
  it is better conditioned as well as faster: forming an inverse squares the condition number into
  every scored row;
* the LOF pairwise build becomes two gemms (the ``‖a−b‖² = ‖a‖² + ‖b‖² − 2a·b`` expansion), which is
  the ONLY step here whose numerics are materially different in kind rather than in association
  order — see :func:`_pairwise_distances` for what that costs and why it is acceptable.

**Everything that is not the numeric core is the reference's, imported and not copied** (D2): the
empty/ragged shape contract (``_check_matrix`` via :func:`~cmt.detect.np_class_stats.as_float_matrix`),
and BOTH of LOF's degenerate-density conventions — ``_lrd``'s zero-reach-sum ``inf`` and
``_lof_ratio``'s ``inf/inf → 1.0`` / ``finite/inf → 0.0``. Those tails are ``O(N)`` and ``O(N·k)``,
never worth accelerating, and they are exactly the kind of convention that goes silently wrong in a
second spelling. What is duplicated is the covariance build, the factorisation, the distance batch
and the pairwise build — nothing else.

**Degenerate inputs fail LOUD with the REFERENCE'S contract**, which is a constraint on the fast path
and not merely a courtesy: an empty / too-small / zero-variance trusted cloud, a ragged matrix, an
out-of-range ``shrinkage`` / ``k``, a cloud smaller than ``k + 1``, and a covariance still singular at
the requested shrinkage all raise the same ``ValueError`` the reference raises, because the two paths
must be indistinguishable to a caller INCLUDING in how they fail. The one place the two genuinely
differ is the factorisation fallback documented on :func:`_factorise`, and it is RECORDED rather than
silent.

Import DAG: ``cmt.detect`` (the shared detection-scoring tier) — numpy plus its ``cmt.detect``
siblings only; never a recipe, never a research tier, never torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

# The shared halves — imported, never re-spelled (D2). ``as_float_matrix`` is the tier's ONE
# array-or-list lowering (and routes list inputs through the reference's ``_check_matrix``, so the
# empty/ragged contract has exactly one spelling); ``_lrd`` / ``_lof_ratio`` are LOF's degenerate-
# density conventions, which are O(N) and must not acquire a second spelling.
from cmt.detect.cpu_mahalanobis import _lof_ratio, _lrd
from cmt.detect.np_class_stats import as_float_matrix

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "FACTORISATIONS",
    "NpMahalanobisFit",
    "np_mahalanobis_fit",
    "np_mahalanobis_scores",
    "np_lof_scores",
]

#: The two factorisations :func:`_factorise` can return, in preference order. ``"cholesky"`` is the
#: path every well-conditioned fit takes; ``"eigh"`` is the recorded fallback.
FACTORISATIONS = ("cholesky", "eigh")

#: The singularity floor, scale-relative — the SAME rule the reference's Gauss-Jordan pivot test
#: uses (``abs(pivot) <= 1e-12 * scale``), re-spelled against eigenvalues rather than pivots so the
#: two paths refuse the same clouds. Named once so the two refusals cannot drift apart.
_SINGULAR_FLOOR = 1e-12


@dataclass(frozen=True, eq=False)
class NpMahalanobisFit:
    """A fitted trusted Gaussian, FACTORISED — the numpy twin of the reference's ``(mean, inv_cov)``.

    ``mean`` is the ``[d]`` trusted-cloud mean; ``factor`` is the ``[d, d]`` matrix
    :func:`np_mahalanobis_scores` whitens with; ``factorisation`` names which of
    :data:`FACTORISATIONS` produced it, because the two are applied DIFFERENTLY (a Cholesky ``L`` is
    SOLVED against, an eigh whitener is MULTIPLIED by) and because a fallback that is not recorded is
    a fallback that is silent.

    Deliberately NOT ``Σ⁻¹``: the inverse is never formed anywhere in this module, which is the
    ledger clause this port exists to satisfy and is checkable on this object — a Cholesky ``factor``
    is lower-triangular, and an inverse is not.

    ``eq=False`` because the fields are arrays: the generated ``__eq__`` would compare them
    elementwise and raise "truth value of an array is ambiguous" (the same reason
    :class:`~cmt.detect.np_class_stats.NpTiedGaussianFit` carries it)."""

    mean: "NDArray[np.float64]"
    factor: "NDArray[np.float64]"
    factorisation: str


def _factorise(shrunk: "NDArray[np.float64]", scale: float) -> tuple["NDArray[np.float64]", str]:
    """Whiten the shrunk covariance: ``(factor, factorisation)``, Cholesky preferred.

    ``Σ`` is SPD by construction at any ``shrinkage > 0`` over a cloud with positive trace, so
    ``np.linalg.cholesky`` is the path taken in practice and the returned ``factor`` is the lower
    triangular ``L`` with ``Σ = L Lᵀ``.

    **The fallback, and why it is recorded rather than silent.** ``cholesky`` (LAPACK ``potrf``)
    tests its own running PIVOTS, not the matrix's eigenvalues, so a badly-SCALED matrix that is
    genuinely positive-definite can still fail it. That case must not be a refusal — the cloud is
    fine and the reference's Gauss-Jordan, which pivots differently, would have accepted it — but it
    must also not vanish, because a fit that silently changed its numeric path is a fit whose numbers
    came from somewhere nobody can name afterwards. So the fallback re-tests the SAME scale-relative
    floor the reference's pivot test uses (:data:`_SINGULAR_FLOOR`) against the eigenvalues: below
    it, the cloud IS degenerate and this raises the reference's message verbatim; above it, the eigh
    whitener ``diag(λ^-1/2) Vᵀ`` is returned with ``"eigh"`` stamped on it, and
    :func:`~cmt.methods.probe.papers.mad_quirky.paper.mad_quirky_suspicions` writes that stamp onto
    the node's ``method_record``. Numbers-as-data (D15): which factorisation produced a node's
    suspicions is a property of that node, on the artifact, not a thing to be re-derived.

    ``scale`` is the reference's ``max(1.0, |Σ|_max)`` — passed in rather than recomputed so the two
    refusals read the same magnitude."""
    try:
        return np.linalg.cholesky(shrunk), "cholesky"
    except np.linalg.LinAlgError:
        pass
    eigenvalues, eigenvectors = np.linalg.eigh(shrunk)
    if float(eigenvalues.min()) <= _SINGULAR_FLOOR * scale:
        # The reference's message, verbatim — the two paths must be indistinguishable to a caller,
        # including in how they fail.
        raise ValueError(
            "singular covariance matrix — the trusted cloud is degenerate at this "
            "shrinkage; increase shrinkage or supply more/varied trusted rows"
        )
    return (eigenvectors / np.sqrt(eigenvalues)).T, "eigh"


def np_mahalanobis_fit(rows: Any, *, shrinkage: float) -> NpMahalanobisFit:
    """Fit the trusted Gaussian in BLAS: the fast twin of ``cpu_mahalanobis.mahalanobis_fit``.

    The SAME estimator: the sample covariance ``S`` with ``1/(N−1)`` normalisation, shrunk toward the
    scaled identity ``Σ = (1−λ)·S + λ·(tr(S)/d)·I``. What changes is only the association order (one
    ``centered.T @ centered`` gemm rather than the reference's strictly-ascending accumulation) and
    the last step, which FACTORISES rather than inverts (:func:`_factorise`).

    ``rows`` is the ``[N, d]`` trusted-clean activation block, as a numpy array OR the reference's
    list-matrix — arrays pass through un-boxed, which is the point at production width: a 4,800 × 2,048
    capture is ~40 MB as float32 and ~8 GB once ``.tolist()`` turns every scalar into a boxed Python
    float.

    Fails loud on: fewer than 2 rows, an empty / ragged / non-2-D matrix, ``shrinkage`` outside
    ``[0, 1]``, an all-identical cloud (zero covariance), and a covariance still singular at the
    requested shrinkage — the reference's refusals, one for one."""
    mat = as_float_matrix(rows, "np_mahalanobis_fit")
    n, d = int(mat.shape[0]), int(mat.shape[1])
    if n < 2:
        raise ValueError(
            f"np_mahalanobis_fit: needs at least 2 trusted rows to fit a covariance, got {n}"
        )
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"np_mahalanobis_fit: shrinkage must be in [0, 1], got {shrinkage}")

    mean = mat.mean(axis=0)
    centered = mat - mean
    cov = (centered.T @ centered) / float(n - 1)
    trace = float(np.trace(cov))
    if trace <= 0.0:
        raise ValueError(
            "np_mahalanobis_fit: degenerate trusted cloud (zero covariance — all rows identical)"
        )
    shrunk = (1.0 - shrinkage) * cov
    shrunk[np.diag_indices(d)] += shrinkage * (trace / d)
    scale = max(1.0, float(np.abs(shrunk).max()))
    factor, factorisation = _factorise(shrunk, scale)
    return NpMahalanobisFit(mean=mean, factor=factor, factorisation=factorisation)


def np_mahalanobis_scores(rows: Any, fit: NpMahalanobisFit) -> list[float]:
    """The Mahalanobis distances of a whole batch — the fast twin of ``mahalanobis_scores``.

    ``√(δᵀ Σ⁻¹ δ)`` for every row, computed as ``‖L⁻¹ δ‖`` by SOLVING ``L y = δᵀ`` and reducing
    ``yᵀy`` columnwise — ``Σ⁻¹`` is never formed. Under the recorded ``"eigh"`` fallback the same
    quantity is the direct whitening ``‖W δ‖``.

    The quadratic form is clamped at 0 before the square root (floating-point guard; a valid fit is
    PSD), matching the reference. Returns plain ``float``s — the vector is ``[N]``, so boxing it costs
    nothing and it hands straight to the caller's suspicion records.

    Cost note, stated as an operation count and not as a measurement:
    ``np.linalg.solve`` does not know ``L`` is triangular, so it pays one general ``O(d³/3)`` LU of
    ``L`` on top of the ``O(d²·N)`` substitutions — ONCE per call, ~2.9e9 flops at ``d = 2048``, i.e.
    well under a second against BLAS throughput and irrelevant beside the covariance build it sits
    behind. ``scipy.linalg.solve_triangular`` would remove it; it is NOT taken, for the same reason
    :mod:`cmt.detect.np_class_stats` declined it — a constant factor nobody has shown is needed does
    not earn a second widening of this tier's declared dependency surface. Recorded so the next reader
    knows the cheaper option was seen and declined, not missed.

    Fails loud on an empty / ragged / non-2-D matrix or a width that disagrees with the fit."""
    mat = as_float_matrix(rows, "np_mahalanobis_scores")
    d = int(fit.factor.shape[0])
    if int(mat.shape[1]) != d:
        raise ValueError(
            f"np_mahalanobis_scores: rows have {mat.shape[1]} dims, the fit was estimated at {d}"
        )
    delta = np.ascontiguousarray((mat - fit.mean).T)  # [d, N]
    if fit.factorisation == "cholesky":
        whitened = np.linalg.solve(fit.factor, delta)  # L y = delta  =>  y = L^-1 delta
    else:
        whitened = fit.factor @ delta
    quad = np.einsum("ij,ij->j", whitened, whitened)  # [N] = ||L^-1 delta||^2
    return [float(v) for v in np.sqrt(np.maximum(quad, 0.0))]


def _pairwise_distances(
    a: "NDArray[np.float64]", b: "NDArray[np.float64]"
) -> "NDArray[np.float64]":
    """``out[i, j] = ‖a[i] − b[j]‖`` for every pair, as two gemms.

    The ``‖x−y‖² = ‖x‖² + ‖y‖² − 2x·y`` expansion, which turns the reference's ``O(n·m·d)``
    interpreted ``_euclidean`` loop into one ``a @ b.T`` — the whole reason the ``score: "lof"``
    branch is affordable.

    **The one numeric difference in this module that is a difference in KIND, stated plainly.** The
    expansion is subject to cancellation: for two points that are close relative to their distance
    from the origin, ``‖x‖² + ‖y‖²`` and ``2x·y`` are nearly equal and their difference loses
    significant digits, where the reference's direct ``Σ(x−y)²`` does not. The negative results this
    can produce are clamped (a distance is never imaginary), and the magnitude of the error is
    ``~eps · ‖x‖²`` absolute. It is accepted here for exactly two reasons and they should be read
    together: this is the standard spelling every production kNN/LOF implementation uses, and — the
    load-bearing one — this module's output does NOT have to match anything on disk, because a
    ``numerics: "blas"`` node is a NEW ADDRESS. A drift that would have been a silent corruption
    under the reference's bit-comparability contract is, under a re-mint, simply the new series'
    numbers. That is the whole content of Tom's ruling, and this function is where it is spent."""
    sq_a = np.einsum("ij,ij->i", a, a)
    sq_b = np.einsum("ij,ij->i", b, b)
    squared = sq_a[:, None] + sq_b[None, :] - 2.0 * (a @ b.T)
    np.maximum(squared, 0.0, out=squared)
    return np.sqrt(squared)


def np_lof_scores(rows: Any, cloud: Any, *, k: int) -> list[float]:
    """Local Outlier Factor against the trusted cloud — the fast twin of ``cpu_mahalanobis.lof_scores``.

    Identical mechanism, identical conventions, identical refusals; only the ``O(N_cloud²·d)``
    pairwise build and the neighbour selection are vectorised. Neighbourhoods are drawn from the
    trusted ``cloud`` ONLY (the MAD-Quirky online setting: the reference density is trusted-clean,
    never the scored pool — the property the witness fault
    ``mad-quirky-lof-fits-on-scored-pool-not-trusted-cloud`` bites).

    **Tie-breaking is preserved exactly, and it is not incidental.** The reference orders neighbours
    by ``(distance, index)``; here that is ``np.argsort(..., kind="stable")``, whose documented
    contract is that equal keys keep their input order — i.e. index order. A default (quicksort)
    argsort would break ties arbitrarily, which changes WHICH k points form a neighbourhood on a
    cloud with duplicate rows and so changes the score, not merely its last bits. Self-exclusion is
    spelled by setting each cloud point's own distance to ``+inf`` BEFORE the sort rather than by
    filtering after it: a self-distance is 0 and would otherwise always sort first, and ``k ≤ n−1``
    guarantees the sentinel never enters a top-``k``.

    The ``O(N)`` density tail is the REFERENCE'S — ``_lrd`` and ``_lof_ratio`` are imported, so the
    zero-reach-sum ``inf``, the ``inf/inf → 1.0`` and the ``finite/inf → 0.0`` conventions have one
    spelling for both paths.

    Fails loud on: an empty / ragged test matrix or cloud, a test/cloud dimension mismatch, ``k < 1``,
    and a cloud smaller than ``k + 1``."""
    test = as_float_matrix(rows, "np_lof_scores(rows)")
    ref = as_float_matrix(cloud, "np_lof_scores(cloud)")
    if int(test.shape[1]) != int(ref.shape[1]):
        raise ValueError(
            f"np_lof_scores: dimension mismatch — rows {test.shape[1]}, cloud {ref.shape[1]}"
        )
    if k < 1:
        raise ValueError(f"np_lof_scores: k must be >= 1, got {k}")
    n = int(ref.shape[0])
    if n < k + 1:
        raise ValueError(
            f"np_lof_scores: cloud of {n} points cannot supply k={k} neighbors per point "
            f"(needs at least k+1 = {k + 1})"
        )

    # --- the trusted cloud's own k-distances and local reachability densities --------------------
    cloud_dist = _pairwise_distances(ref, ref)
    np.fill_diagonal(cloud_dist, np.inf)  # self-exclusion (see the docstring)
    order = np.argsort(cloud_dist, axis=1, kind="stable")
    nbrs = order[:, :k]                                        # [n, k]
    nbr_dist = np.take_along_axis(cloud_dist, nbrs, axis=1)    # [n, k]
    k_dist = nbr_dist[:, k - 1]                                # [n]
    reach_sum = np.maximum(k_dist[nbrs], nbr_dist).sum(axis=1)
    cloud_lrd = np.array([_lrd(k, float(s)) for s in reach_sum], dtype=np.float64)

    # --- each scored row against that reference density ------------------------------------------
    test_dist = _pairwise_distances(test, ref)
    test_order = np.argsort(test_dist, axis=1, kind="stable")
    test_nbrs = test_order[:, :k]
    test_nbr_dist = np.take_along_axis(test_dist, test_nbrs, axis=1)
    test_reach_sum = np.maximum(k_dist[test_nbrs], test_nbr_dist).sum(axis=1)
    mean_nbr_lrd = cloud_lrd[test_nbrs].mean(axis=1)
    return [
        _lof_ratio(float(mean_nbr_lrd[i]), _lrd(k, float(test_reach_sum[i])))
        for i in range(int(test.shape[0]))
    ]
