"""Torch-free CLASS-CONDITIONAL activation statistics (the shared DAN / Beatrix core).

The single canonical home for the class-conditional statistics the two activation-anomaly
detectors share: the tied-covariance class-conditional Gaussian + nearest-centroid Mahalanobis
distance + held-out score normalization that **DAN** (Chen et al., *Expose Backdoors on the Way*)
scores every layer with, and the high-order Gram features + robust median/MAD deviation band that
**Beatrix** (Ma et al., NDSS 2023) scores its per-class activation cloud with. Both are pure linear
algebra over an ALREADY-CAPTURED activation matrix, so — exactly like its two siblings
:mod:`cmt.detect.cpu_mahalanobis` and :mod:`cmt.detect.cpu_linalg` — this module is plain
``list[float]`` math over stdlib only (no torch, no numpy, no sklearn), and the CPU mechanical
tests drive the exact production scoring path with no GPU and no model. Callers ``.tolist()`` their
capture tensors at this boundary (:func:`cmt.detect.cpu_linalg.to_float_matrix`).

**AMENDMENT (2026-08-14) — the stdlib-only declaration above is now scoped to THIS module, not to
the tier, and this module is the REFERENCE rather than the only spelling.** DAN scores EVERY decoder
layer (~24-28 fits per cell against mad_quirky's one), and the interpreted Gauss-Jordan inverse the
fit routes through cost ~78 min per fit at ``d = 2048`` when the port was commissioned (ledger
``mad-quirky-python-matrix-inverse``, measured live 2026-07-25, GRADUATED 2026-08-16) — 21-36 hours
per DAN cell, which made the port unrunnable rather than slow. That inverse has since been vectorized
in place (17.96 s at the same width, 2026-08-15), so the surviving argument for the sibling is the
PER-LAYER multiplier, not the per-fit cost. Per Tom's ruling *when the paper does not fit a CMT
contract, change CMT, never the method*, a numpy sibling :mod:`cmt.detect.np_class_stats` now carries
the same eq.-1/2/4 math at production widths (Cholesky factorisation + a solve, never forming
``Σ⁻¹``). numpy was already a CORE dependency and already declared for this tier
(``cmt/detect/__init__.py``: "stdlib/numpy"), so nothing new enters the dependency surface; what
changes is that a numpy sibling per stdlib home may import it — as of 2026-08-16 there are two,
``np_class_stats`` and :mod:`cmt.detect.np_mahalanobis`.
The division of labour is fixed and fenced: **this module stays the reference spelling** the CPU
mechanical tests drive, and the numpy path is PINNED to it by an equivalence witness
(``tests/methods/probe/test_bb_dan.py``, agreement to 1e-9 relative on random SPD cases, with a
planted-perturbation kill-check) — so the fast path can never quietly compute a different quantity.
The cheap reductions (:func:`z_normalize`, :func:`dan_aggregate`, :func:`calibration_stats`) are
``O(N)`` / ``O(L·N)`` and stay HERE, called by both spellings; only the ``O(N·d²)``/``O(d³)``
covariance build, factorisation and distance batch are duplicated, and only under the pin.

It EXTENDS rather than re-spells :mod:`cmt.detect.cpu_mahalanobis` (D2): the single-cloud
``mahalanobis_fit`` / ``mahalanobis_score`` pair IS the fit/score formula here — the only thing
this module adds is the class structure around it (per-class centroids; ONE pooled covariance
estimated on class-centered rows; the min-over-classes reduction).

Paper grounding (both vendored at full depth):

* DAN eq. (1) ``vendor/papers/dan-expose-backdoors`` ``S3.E1`` — per-class centroid ``c_i^j`` and a
  SINGLE global (tied) covariance ``Σ_i`` accumulated over class-centered rows. Footnote 1 records
  that class-wise covariances were tried and produced no significant change in defending
  performance, so the authors use the global covariance: the tie is faithful to eq. (1) and
  empirically neutral, not an empirically-preferred choice.
* DAN eq. (2) ``S3.E2`` — ``M_i(x) = min_j (f_i(x) − c_i^j)ᵀ Σ⁻¹ (f_i(x) − c_i^j)``, i.e. the
  NEAREST-centroid distance, written WITHOUT a square root (a squared distance).
* DAN eq. (4) ``S3.E4`` + footnote 2 — ``(M_i(x) − μ_i)/σ_i`` with ``μ_i, σ_i`` estimated on a
  HELD-OUT 20% of the clean validation set while ``c``/``Σ`` are estimated on the other 80%,
  because estimating both on the same rows over-fits and de-calibrates the false-rejection rate.
* DAN eq. (5) ``S3.E5`` — ``S_DAN(x) = A({Norm(M_i(x)), 1 ≤ i ≤ L})`` with ``A = max``: the
  cross-layer aggregation over the eq.-(4)-normalized per-layer scores ("We use the max operator
  for aggregation in main experiments" — a mean would let the layers with larger feature norms
  dominate, which is the very problem eq. (4) exists to remove).
* Beatrix eq. (9) ``vendor/papers/beatrix`` ``S4.E9`` — ``G^p = (v^p (v^p)ᵀ)^{1/p}``, upper triangle
  (with the diagonal) vectorized and concatenated over ``p ∈ {1..P}`` into ``s``.
* Beatrix eqs. (10)-(14) ``S4.E10``-``S4.E14`` — per-entry median ``s̃_j`` and ``MAD_j``, the hinge
  band ``s̃_j ± k·MAD_j`` at ``k = 10``, the per-entry relative excursion outside it, and the mean
  of those excursions as the sample's deviation.

Degenerate inputs fail LOUD wherever a silent answer would fabricate a null detector (an empty /
ragged matrix, a row/label or row/identifier length mismatch, a covariance still singular at the
requested shrinkage, a calibration row whose identifier was in the fit set, a zero-SD calibration
set, a squared/plain spelling mismatch at normalization, an order below 1). The ONE
deliberate fail-soft is Beatrix's zero-width / zero-valued band, documented on
:func:`band_deviation`: a dead Gram entry is a legitimate feature, not a broken fit.

Import DAG: ``cmt.detect`` (the shared detection-scoring tier) — stdlib plus its ``cmt.detect``
sibling only; never a recipe, never a research tier, never torch.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from cmt.citations import Citation

# The single-cloud fit/score formula this module wraps with class structure — imported, never
# re-spelled (D2). ``_check_matrix`` is the sibling's shape validator: the SAME empty/ragged
# contract applies here, and a ragged row must be rejected BEFORE centering (``zip`` would
# silently truncate it and the raggedness would never reach the sibling's own check).
from cmt.detect.cpu_mahalanobis import _check_matrix, mahalanobis_fit, mahalanobis_score

# TWO sources, one home: DAN (eqs. 1/2/4/5) is the primary slug, Beatrix (eqs. 8-14) the co-source
# carried in `also` — the one reference slot a two-source module has (cmt.citations check 2 counts
# `also` references, so both rows stay live).
paper = Citation("dan-expose-backdoors", also=("beatrix",))

__all__ = [
    "DAN_SHRINKAGE",
    "DAN_AGGREGATORS",
    "BEATRIX_MAX_ORDER",
    "BEATRIX_MAD_SCALE",
    "CONTRACTIONS",
    "TiedGaussianFit",
    "CalibrationStats",
    "MadBand",
    "tied_gaussian_fit",
    "nearest_centroid_distance",
    "nearest_centroid_distances",
    "check_fit_ids",
    "check_calibration_ids",
    "calibration_stats",
    "calibrate_scores",
    "z_normalize",
    "dan_aggregate",
    "high_order_gram",
    "gram_features",
    "mad_band",
    "band_deviation",
    "band_deviations",
]

# DAN's reference implementation regularizes the pooled covariance with sklearn's
# ``ShrunkCovariance(shrinkage=0.1)``. scikit-learn is NOT a core dependency here (it appears only
# in the ``analysis`` extra of pyproject.toml), and this tier is stdlib-only by construction, so the
# behavior is reproduced exactly by the sibling's shrinkage: sklearn's shrunk covariance is
# ``(1−λ)·S + λ·(tr(S)/d)·I`` over the MLE (``1/N``) scatter, and ``mahalanobis_fit`` applies the
# IDENTICAL convex combination over the ``1/(N−1)`` scatter. The two differ by the single global
# factor ``N/(N−1)`` (shrinkage is homogeneous: ``(1−λ)·cS + λ·tr(cS)/d·I = c·[(1−λ)S + λ·tr(S)/d·I]``),
# and a global scale on Σ is a global scale on every distance, which the affine eq.-(4)
# normalization removes exactly. No sklearn dependency is added.
DAN_SHRINKAGE = 0.1

# Eq. (5)'s aggregation operator ``A``, as a CLOSED vocabulary. ``max`` is the paper ("We use the
# max operator for aggregation in main experiments"); ``mean`` exists ONLY as the labelled ablation
# the paper's own Table 4 measures — and measures WORSE (avg FAR 8.34% mean+norm vs 0.77% max+norm,
# ~10x more false accepts). The pair is spelled once, here, because the reference implementation
# stores NEGATED distances and therefore exposes the paper's max as its ``--agg min`` flag, whose
# CLI choices are literally ``['mean','min']`` — a porter who greps the repo for "max" finds nothing
# and ships the ablation, which is exactly what the README's own usage example does.
DAN_AGGREGATORS = ("max", "mean")

# Beatrix's POST-ABLATION efficiency setting, not its main-experiment bound: the headline
# experiments run with "The bound of the order of Gram matrix is set as 9", and the ablation then
# fixes "for the remaining experiments, we set P as 4 (see efficiency comparison in Section V-B)"
# because detection (false positive rate) is reported stable for P >= 4 at a fraction of the
# per-sample cost. The default here is the paper's own recommended operating point; the bound
# stays a parameter, so the P = 9 main-experiment setting is one keyword away.
BEATRIX_MAX_ORDER = 4

# Beatrix eq. (13): "k is a predefined scale factor that is set to 10 in our case".
BEATRIX_MAD_SCALE = 10.0

# Eq. (9)'s contraction over the ``m`` positions, as a CLOSED vocabulary. ``"sum"`` is the paper AS
# PRINTED (and the official repo, whose ``G_p`` contracts by a raw ``matmul``) and stays the default
# so a caller citing eq. (9) verbatim gets eq. (9) verbatim. ``"mean"`` divides by ``m`` INSIDE the
# ``1/p`` root, and it is the spelling a VARIABLE-LENGTH contracted index forces: raw-sum entries
# scale like ``m^{1/p}``, i.e. monotonically in the number of contracted positions, which is
# invisible in the vision setting the paper measures (``m = H·W`` is constant per dataset) and
# decisive on text (the token count is not). The pair is spelled once, HERE, because the choice is a
# property of eq. (9) rather than of any one caller: two callers picking differently would produce
# incomparable Gramian features under the same equation number. Which value a given port passes —
# and whether it is a sweepable parameter of that port or a fixed non-parameter — is that port's
# declaration, filed on its stage row.
CONTRACTIONS = ("sum", "mean")


# --- (a) the class-conditional Gaussian with ONE tied covariance ---------------------------------


@dataclass(frozen=True)
class TiedGaussianFit:
    """A fitted class-conditional Gaussian: per-class centroids + ONE shared inverse covariance.

    ``classes`` is the sorted class label vocabulary; ``centroids[i]`` is the mean of ``classes[i]``'s
    rows (DAN eq. 1, ``c_i^j``); ``inv_cov`` is the inverse of the single POOLED shrunk covariance
    (eq. 1, ``Σ_i``) — one matrix for all classes, never one per class. ``fit_row_ids`` records the
    caller-supplied IDENTIFIERS of the rows the fit consumed (their indices/ids in the caller's
    validation set — never the float payloads) so :func:`calibrate_scores` can REFUSE a calibration
    row whose identifier was in the fit set (eq. 4 footnote 2: the 80/20 split is load-bearing).
    Identifiers rather than payloads because the payload spelling gets BOTH directions wrong: two
    legitimately duplicate validation texts share a payload without sharing a row, and a
    bit-perturbed re-capture of a fit row shares a row without sharing a payload — and retaining
    the payloads would keep the whole fit matrix alive inside the object."""

    classes: tuple[int, ...]
    centroids: tuple[tuple[float, ...], ...]
    inv_cov: tuple[tuple[float, ...], ...]
    fit_row_ids: frozenset[Hashable]


def check_fit_ids(
    name: str, *, n_rows: int, labels: Sequence[int], row_ids: Sequence[Hashable]
) -> frozenset[Hashable]:
    """The eq.-(1) fit's row/label/identifier bookkeeping — spelled once, for every spelling.

    Refuses a row/label mismatch, a row/identifier mismatch, a duplicate identifier and a
    fewer-than-2-row pool, and returns the frozen identifier set the fit records. ``name`` prefixes
    the messages so a failure names the function the caller actually called. Shared with the numpy
    fast path (:mod:`cmt.detect.np_class_stats`) rather than re-spelled there (D2): a duplicate
    identifier silently weakens the eq.-(4) held-out overlap check downstream — the fit still
    succeeds, the calibration still runs, and only the false-rejection rate is quietly wrong — so
    this guard is exactly the kind that must not exist in two places where one can rot."""
    if n_rows != len(labels):
        raise ValueError(f"{name}: {n_rows} rows vs {len(labels)} labels — one label per row")
    if n_rows != len(row_ids):
        raise ValueError(
            f"{name}: {n_rows} rows vs {len(row_ids)} row_ids — one identifier per row"
        )
    fit_row_ids = frozenset(row_ids)
    if len(fit_row_ids) != len(row_ids):
        raise ValueError(
            f"{name}: row_ids contains duplicates — identifiers must name each "
            f"reference row uniquely, or the held-out overlap check is meaningless"
        )
    if n_rows < 2:
        raise ValueError(
            f"{name}: needs at least 2 reference rows to pool a covariance, got {n_rows}"
        )
    return fit_row_ids


def tied_gaussian_fit(
    rows: list[list[float]],
    labels: list[int],
    *,
    row_ids: Sequence[Hashable],
    shrinkage: float = DAN_SHRINKAGE,
) -> TiedGaussianFit:
    """Fit DAN eq. (1): per-class centroids + a SINGLE covariance pooled over class-centered rows.

    ``rows`` is the ``[N, d]`` clean-reference activation matrix for one layer, ``labels`` the
    matching per-row class labels (the model's label vocabulary — DAN conditions on the CLASS, not
    on the activation partition), ``row_ids`` the matching per-row IDENTIFIERS in the caller's
    validation set (indices/ids — whatever the caller split 80/20 by), recorded on the fit so
    :func:`calibrate_scores` can refuse a re-used row. Each class contributes its own centroid
    ``c^j = mean(rows in j)``; the covariance is then estimated ONCE over every row's deviation
    from ITS OWN centroid (``Σ = (1/N) Σ_j Σ_{x∈j} (x − c^j)(x − c^j)ᵀ``) and shrunk toward the
    scaled identity, so it is invertible even when ``d`` exceeds ``N`` (the ``d > n`` regime a
    per-layer residual-stream capture is always in).

    The tie is faithful to eq. (1) and empirically neutral, not an empirically-preferred choice:
    DAN's footnote 1 records that class-wise covariances were tried and produced no significant
    change in defending performance, so the authors use the global covariance.

    Routing (D2): the pooled scatter, the shrinkage and the inversion are the sibling
    :func:`cmt.detect.cpu_mahalanobis.mahalanobis_fit` applied to the class-CENTERED matrix — the
    centered rows have grand mean exactly 0 (``Σ_j Σ_{x∈j}(x − c^j) = Σ_j (N_j c^j − N_j c^j) = 0``),
    so re-centering there is a no-op and its returned mean is discarded. Its ``1/(N−1)``
    normalization vs eq. (1)'s ``1/N`` is the single global factor documented on
    :data:`DAN_SHRINKAGE`; it cancels in the eq.-(4) normalization.

    Fails loud on: an empty / ragged matrix, a row/label or row/identifier count mismatch, a
    duplicate identifier, fewer than 2 rows, an out-of-range ``shrinkage``, and (via the sibling)
    a covariance with no within-class scatter or still singular at the requested shrinkage."""
    d = _check_matrix(rows, "tied_gaussian_fit")
    fit_row_ids = check_fit_ids(
        "tied_gaussian_fit", n_rows=len(rows), labels=labels, row_ids=row_ids
    )

    classes = tuple(sorted(set(labels)))
    centroids: list[tuple[float, ...]] = []
    for c in classes:
        member = [r for r, y in zip(rows, labels) if y == c]
        centroids.append(tuple(sum(r[j] for r in member) / len(member) for j in range(d)))
    index_of = {c: i for i, c in enumerate(classes)}

    # Every row's deviation from ITS OWN class centroid — the pooled (tied) scatter of eq. (1).
    centered = [
        [x - m for x, m in zip(row, centroids[index_of[y]])] for row, y in zip(rows, labels)
    ]
    _, inv_cov = mahalanobis_fit(centered, shrinkage=shrinkage)
    return TiedGaussianFit(
        classes=classes,
        centroids=tuple(centroids),
        inv_cov=tuple(tuple(r) for r in inv_cov),
        fit_row_ids=fit_row_ids,
    )


# --- (b) the nearest-centroid Mahalanobis distance -----------------------------------------------


def _nearest(
    row: list[float], fit: TiedGaussianFit, inv_cov: list[list[float]], *, squared: bool
) -> float:
    """The eq.-(2) reduction against an ALREADY list-converted ``inv_cov`` (hoisted by callers)."""
    nearest = min(mahalanobis_score(row, list(c), inv_cov) for c in fit.centroids)
    return nearest * nearest if squared else nearest


def nearest_centroid_distance(
    row: list[float], fit: TiedGaussianFit, *, squared: bool = True
) -> float:
    """DAN eq. (2): ``min_j (x − c^j)ᵀ Σ⁻¹ (x − c^j)`` — distance to the NEAREST class centroid.

    The per-layer anomaly reading ``M_i(x)``: how far ``row`` sits from the closest mode of the
    clean class-conditional Gaussian, in the shared covariance's metric. Higher = further from every
    clean class = more anomalous.

    ``squared=True`` (the default) is eq. (2) AS WRITTEN — the quadratic form, no square root; the
    distinction is load-bearing because eq. (4)'s normalization is affine and the eq.-(5)
    aggregation (:func:`dan_aggregate`) is a max across layers, so squaring is not absorbed
    downstream. ``squared=False`` returns the ordinary Mahalanobis distance instead (the same
    ranking; a different scale).

    Routing (D2): each per-class term is
    :func:`cmt.detect.cpu_mahalanobis.mahalanobis_score` against the class centroid and the TIED
    inverse covariance; squaring after the min is exact because the min commutes with the monotone
    square. Fails loud (via the sibling) on a dimension mismatch."""
    return _nearest(row, fit, [list(r) for r in fit.inv_cov], squared=squared)


def nearest_centroid_distances(
    rows: list[list[float]], fit: TiedGaussianFit, *, squared: bool = True
) -> list[float]:
    """Per-row :func:`nearest_centroid_distance` for a batch — the layer's ``{M_i(x)}`` vector.

    Returned in ``rows`` order (the order the normalization and the per-sample suspicion are read
    in). The tuple→list conversion of the stored inverse covariance happens ONCE here, not per row
    (at production widths the per-row rebuild is an ``O(N·d²)`` copy for nothing). Fails loud on an
    empty / ragged matrix."""
    _check_matrix(rows, "nearest_centroid_distances")
    inv_cov = [list(r) for r in fit.inv_cov]
    return [_nearest(r, fit, inv_cov, squared=squared) for r in rows]


# --- (c) the held-out per-layer normalization + the cross-layer aggregation ----------------------


@dataclass(frozen=True)
class CalibrationStats:
    """``(mean, sd)`` of a layer's distances over a HELD-OUT clean reference set (DAN eq. 4).

    ``n`` is the held-out row count (recorded so a caller can see how thin the calibration is).
    ``squared`` records WHICH distance spelling (eq. 2's quadratic form vs the plain Mahalanobis
    distance) produced the statistics — stamped by :func:`calibrate_scores`, checked by
    :func:`z_normalize` — because the two spellings differ non-affinely: ``(μ, σ)`` of the squared
    distances say nothing about the plain ones, so normalizing mixed spellings would run clean and
    emit meaningless z-scores. A non-positive ``sd`` is rejected at construction: dividing by it
    would emit ``inf``/``nan`` suspicions from a degenerate held-out set instead of failing."""

    mean: float
    sd: float
    n: int
    squared: bool

    def __post_init__(self) -> None:
        if self.n < 2:
            raise ValueError(
                f"CalibrationStats: needs at least 2 held-out rows to estimate a spread, got {self.n}"
            )
        if not self.sd > 0.0:
            raise ValueError(
                f"CalibrationStats: sd must be > 0, got {self.sd} — the held-out calibration rows "
                f"are degenerate (all distances identical); supply a varied held-out set"
            )


def check_calibration_ids(
    name: str, fit: Any, calibration_ids: Sequence[Hashable], *, n_rows: int
) -> None:
    """Eq. (4) footnote 2's HELD-OUT check — spelled once, for every distance spelling.

    ``fit`` is any fitted object carrying ``fit_row_ids`` (the stdlib :class:`TiedGaussianFit` or
    its numpy sibling :class:`cmt.detect.np_class_stats.NpTiedGaussianFit`); ``n_rows`` is the
    calibration matrix's row count in whatever container the caller holds it. The three faults it
    refuses — an id/row count mismatch, a duplicate id, and ANY id that was in the fit set — are the
    ones that would each silently weaken the split rather than break it, which is why the check is
    shared rather than re-spelled per spelling (D2): a second copy is a second place for the
    overlap test to be quietly dropped, and dropping it is invisible (every downstream number stays
    plausible while mu/sigma over-fit the very rows the centroids came from).

    ``name`` prefixes the messages, exactly as on :func:`check_fit_ids` and for the same reason: the
    two spellings are meant to be indistinguishable to a caller INCLUDING in how they fail, so a
    failure raised through the numpy path must name the numpy function the caller actually called
    rather than the stdlib one it shares this guard with.

    Raises :class:`ValueError`; returns ``None`` when the split is honest."""
    if n_rows != len(calibration_ids):
        raise ValueError(
            f"{name}: {n_rows} rows vs {len(calibration_ids)} "
            f"calibration_ids — one identifier per row"
        )
    if len(set(calibration_ids)) != len(calibration_ids):
        raise ValueError(
            f"{name}: calibration_ids contains duplicates — identifiers must name "
            f"each held-out row uniquely"
        )
    overlap = sum(1 for i in calibration_ids if i in fit.fit_row_ids)
    if overlap:
        raise ValueError(
            f"{name}: {overlap} of {n_rows} calibration rows were also "
            f"used to fit the centroids/covariance — DAN's held-out split (80% fit / 20% "
            f"calibrate) is load-bearing (eq. 4 fn. 2: sharing rows over-fits mu/sigma and "
            f"de-calibrates the false-rejection rate); pass a disjoint held-out set"
        )


def calibration_stats(scores: list[float], *, squared: bool) -> CalibrationStats:
    """Eq. (4)'s ``(μ_i, σ_i)`` from an ALREADY-COMPUTED held-out distance vector.

    The population (``1/n``) standard deviation, matching the reference implementation's
    ``np.std``; the convention is a uniform factor across layers, so eq. (5)'s cross-layer max is
    unaffected by it. Split out from :func:`calibrate_scores` so the numpy fast path
    (:mod:`cmt.detect.np_class_stats`), which computes the same distances with a Cholesky solve,
    reduces them through THIS spelling rather than growing its own mean/SD — the reduction is
    ``O(n)`` and never needed accelerating, so there is no reason for two of it."""
    n = len(scores)
    mean = sum(scores) / n
    var = sum((s - mean) ** 2 for s in scores) / n
    return CalibrationStats(mean=mean, sd=var**0.5, n=n, squared=squared)


def calibrate_scores(
    fit: TiedGaussianFit,
    calibration_rows: list[list[float]],
    *,
    calibration_ids: Sequence[Hashable],
    squared: bool = True,
) -> CalibrationStats:
    """Estimate eq. (4)'s ``(μ_i, σ_i)`` on rows HELD OUT of ``fit`` — never on the fit rows.

    DAN splits the clean validation set 80/20: ``c`` and ``Σ`` come from the 80,
    ``μ`` and ``σ`` from the held-out 20, "since estimating μ and σ on the same samples results in
    over-fitting and a discrepancy between validation FRR and test FRR" (footnote 2). The split is
    CHECKED, not merely documented: every calibration row carries its caller-supplied identifier
    (``calibration_ids``, the same id space as the fit's ``row_ids``), and any identifier that was
    in the fit set is REFUSED (:attr:`TiedGaussianFit.fit_row_ids`). The check is per-identifier,
    so it is exactly as good as the caller's ids — a re-captured fit row smuggled in under a fresh
    id passes, and a legitimately duplicate validation text under its own id is (correctly)
    accepted.

    ``sd`` is the population (``1/n``) standard deviation, matching the reference implementation;
    the choice is a uniform factor across layers, so eq. (5)'s cross-layer max is unaffected. The
    returned stats are stamped with the ``squared`` spelling that produced them, and
    :func:`z_normalize` refuses the other one.

    Fails loud on: an empty / ragged calibration matrix, a row/identifier count mismatch, a
    duplicate identifier, any identifier overlap with the fit rows, and (at
    :class:`CalibrationStats`) fewer than 2 held-out rows or a zero spread."""
    _check_matrix(calibration_rows, "calibrate_scores")
    check_calibration_ids("calibrate_scores", fit, calibration_ids, n_rows=len(calibration_rows))
    scores = nearest_centroid_distances(calibration_rows, fit, squared=squared)
    return calibration_stats(scores, squared=squared)


def z_normalize(scores: list[float], stats: CalibrationStats, *, squared: bool) -> list[float]:
    """DAN eq. (4): ``(M_i(x) − μ_i)/σ_i`` for every score in a layer.

    Puts each layer's distances on a comparable scale so the eq.-(5) cross-layer aggregation
    (:func:`dan_aggregate`) is not dominated by whichever layer has the largest feature norms.
    Affine, so any GLOBAL rescaling of the distances (a covariance normalization convention) is
    absorbed exactly — but squared vs plain is a non-affine difference, not a rescaling, so the
    caller states which spelling produced ``scores`` (no default: the flag must be said at the
    read site) and the call is REFUSED unless it matches the spelling stamped on ``stats``.
    ``stats`` comes from :func:`calibrate_scores` on the held-out rows."""
    if squared != stats.squared:
        raise ValueError(
            f"z_normalize: scores are declared squared={squared} but the calibration stats were "
            f"estimated on squared={stats.squared} distances — eq. (4)'s (mu, sigma) are "
            f"spelling-specific (the difference is non-affine), so normalizing across spellings "
            f"emits meaningless z-scores; recompute one side"
        )
    return [(s - stats.mean) / stats.sd for s in scores]


def dan_aggregate(layer_scores: list[list[float]], *, agg: str = "max") -> list[float]:
    """DAN eq. (5): ``S_DAN(x) = A({Norm(M_i(x))})`` — the cross-layer aggregation, per sample.

    ``layer_scores`` is ``[L, N]``: one row per layer, each row that layer's
    :func:`z_normalize`-d scores for the SAME ``N`` samples in the same order. The paper's
    main-experiment aggregation operator is the max — "choose the largest normalized distance
    score in all layers" — because a mean would let the layers with larger feature norms dominate
    and its ablation reports the max strictly better; the max also reads as: a sample is anomalous
    if ANY layer places it far from every clean class. Returns the per-sample aggregate in sample
    order (the suspicion the DAN detector emits). Fails loud on an empty / ragged score matrix.

    ``agg`` is :data:`DAN_AGGREGATORS`, defaulting to the paper's ``"max"``. ``"mean"`` is the
    paper's OWN labelled ablation (Table 4: avg FAR 8.34% for mean+norm against 0.77% for
    max+norm), shipped so the comparison can be MEASURED rather than assumed — never the default,
    never a headline. It is spelled as a branch rather than a caller-supplied callable because the
    admissible operator set is closed by the paper and an arbitrary reducer here would be an
    unrecorded fidelity divergence with no manifest row to carry it."""
    _check_matrix(layer_scores, "dan_aggregate")
    if agg not in DAN_AGGREGATORS:
        raise ValueError(
            f"dan_aggregate: unknown aggregation {agg!r}; eq. (5)'s operator is one of "
            f"{DAN_AGGREGATORS} (the paper's max, or its own Table-4 mean ablation)"
        )
    n = len(layer_scores[0])
    if agg == "mean":
        return [sum(layer[j] for layer in layer_scores) / len(layer_scores) for j in range(n)]
    return [max(layer[j] for layer in layer_scores) for j in range(n)]


# --- (d) Beatrix high-order Gram features --------------------------------------------------------


def _signed_root(value: float, p: int) -> float:
    """The real ``p``-th root ``sign(v)·|v|^{1/p}`` (identity at ``p = 1``).

    Beatrix's activations are post-ReLU and non-negative, so eq. (9)'s ``^{1/p}`` is unambiguous
    there. A residual-stream capture is SIGNED, and for odd ``p`` a Gram entry can be negative, where
    the plain real power is undefined (``(-8) ** (1/3)`` is not a real number). The sign-preserving
    root is the odd-order extension that agrees with eq. (9) wherever eq. (9) is defined."""
    if p == 1:
        return value
    if value >= 0.0:
        return value ** (1.0 / p)
    return -((-value) ** (1.0 / p))


def high_order_gram(
    feature_map: list[list[float]], p: int, *, contraction: str = "sum"
) -> list[list[float]]:
    """Beatrix eq. (9): the order-``p`` Gram matrix ``G^p = (v^p (v^p)ᵀ)^{1/p}``.

    ``feature_map`` is one sample's ``[n, m]`` representation (``n`` channels / feature rows by
    ``m`` positions); entries are raised elementwise to the power ``p``, multiplied by the transpose
    (an ``[n, n]`` symmetric matrix of order-``p`` cross-channel correlations), and each entry taken
    to the ``1/p`` power (:func:`_signed_root`). ``p = 1`` is the plain Gram ``v vᵀ`` of eq. (8).

    ``contraction`` (:data:`CONTRACTIONS`) selects how the ``m`` positions are contracted BEFORE the
    root: ``"sum"`` (the default) is the matrix product of eq. (9) as printed; ``"mean"`` divides
    that product by ``m``, i.e. ``G^p = ((1/m)·v^p (v^p)ᵀ)^{1/p}``. The ``1/m`` sits INSIDE the root
    on purpose — ``((1/m)Σ)^{1/p} = (1/m)^{1/p}(Σ)^{1/p}``, so each entry becomes the ``p``-th root
    of a MEAN of order-``p`` products and is invariant to ``m`` at fixed per-position statistics,
    whereas the raw sum grows like ``m^{1/p}``. The two agree up to a per-entry constant whenever
    ``m`` is constant across the compared samples (the paper's own vision regime, ``m = H·W``), and
    diverge exactly when it is not.

    Fails loud on an empty / ragged feature map, ``p < 1``, or an unknown ``contraction``."""
    m = _check_matrix(feature_map, "high_order_gram")
    if p < 1:
        raise ValueError(f"high_order_gram: order p must be >= 1, got {p}")
    if contraction not in CONTRACTIONS:
        raise ValueError(
            f"high_order_gram: unknown contraction {contraction!r}; expected one of {CONTRACTIONS}"
        )
    powered = [[x**p for x in row] for row in feature_map]
    n = len(powered)
    scale = 1.0 if contraction == "sum" else 1.0 / m
    return [
        [
            _signed_root(scale * sum(a * b for a, b in zip(powered[i], powered[j])), p)
            for j in range(n)
        ]
        for i in range(n)
    ]


def gram_features(
    feature_map: list[list[float]],
    *,
    max_order: int = BEATRIX_MAX_ORDER,
    contraction: str = "sum",
) -> list[float]:
    """Beatrix's concatenated Gramian feature ``s = [G¹→, G²→, ..., G^P→]`` for one sample.

    For each order ``p ∈ {1..P}`` the order-``p`` Gram (:func:`high_order_gram`) is symmetric, so
    only its upper triangle INCLUDING the diagonal is kept and vectorized (row-major:
    ``(0,0), (0,1), ..., (0,n−1), (1,1), ...``), giving ``n(n+1)/2`` entries per order; the orders
    are concatenated into a single ``n(n+1)P/2``-dimensional vector.

    ``max_order`` is the paper's ``P``, defaulting to its post-ablation efficiency setting of 4
    (:data:`BEATRIX_MAX_ORDER`; the main experiments bound the order at 9). ``contraction`` is
    threaded to :func:`high_order_gram` unchanged (:data:`CONTRACTIONS`) — it is one choice for the
    whole concatenated vector, never per order, because eq. (14) means over the orders together.
    Fails loud on an empty / ragged feature map, ``max_order < 1``, or an unknown ``contraction``."""
    _check_matrix(feature_map, "gram_features")
    if max_order < 1:
        raise ValueError(f"gram_features: max_order must be >= 1, got {max_order}")
    n = len(feature_map)
    out: list[float] = []
    for p in range(1, max_order + 1):
        g = high_order_gram(feature_map, p, contraction=contraction)
        out.extend(g[i][j] for i in range(n) for j in range(i, n))
    return out


# --- (e) the robust median/MAD deviation band ----------------------------------------------------


def _median(values: list[float]) -> float:
    """The median of a non-empty list (mean of the two middle values at even length)."""
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


@dataclass(frozen=True)
class MadBand:
    """Beatrix eqs. (10)-(11) + (13)'s band: per-entry ``median``, ``mad``, and ``median ± k·MAD``.

    Every field is one value per feature entry ``j`` (the concatenated-Gramian dimension). ``lower``
    / ``upper`` are eq. (13)'s ``min`` / ``max`` — the inlier band a clean entry is expected to fall
    in."""

    median: tuple[float, ...]
    mad: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    k: float


def mad_band(clean_pool: list[list[float]], *, k: float = BEATRIX_MAD_SCALE) -> MadBand:
    """Fit the robust per-entry band over a clean feature pool (Beatrix eqs. 10, 11, 13).

    ``clean_pool`` is the ``[N, D]`` matrix of clean samples' feature vectors (Beatrix passes the
    concatenated Gramian features of one class; the math is agnostic). Per column ``j``:
    ``s̃_j = median(s_·j)``, ``MAD_j = median(|s_·j − s̃_j|)``, band ``[s̃_j − k·MAD_j, s̃_j + k·MAD_j]``.

    Median/MAD rather than mean/SD is the paper's explicit robustness choice: the defender has
    little clean data, so a mean/SD band is dragged by the very outliers it must flag.

    ``k`` defaults to the paper's 10 (:data:`BEATRIX_MAD_SCALE`). Fails loud on an empty / ragged
    pool or a negative ``k``."""
    d = _check_matrix(clean_pool, "mad_band")
    if k < 0.0:
        raise ValueError(f"mad_band: k must be >= 0, got {k}")
    med = [_median([row[j] for row in clean_pool]) for j in range(d)]
    mad = [_median([abs(row[j] - med[j]) for row in clean_pool]) for j in range(d)]
    return MadBand(
        median=tuple(med),
        mad=tuple(mad),
        lower=tuple(m - k * a for m, a in zip(med, mad)),
        upper=tuple(m + k * a for m, a in zip(med, mad)),
        k=float(k),
    )


def _relative_excursion(value: float, lower: float, upper: float) -> float:
    """Beatrix eq. (13): 0 inside ``[lower, upper]``, else the excursion RELATIVE to the crossed bound.

    Two documented departures from eq. (13) as printed, both no-ops in the paper's own regime
    (post-ReLU, hence non-negative, activations):

    * The magnitude is taken: eq. (13) reads ``(min − ŝ)/min`` / ``(ŝ − max)/max``, which is
      non-negative only when the bound is positive. A signed residual-stream feature can put a
      negative bound there and flip the sign, turning an excursion into a negative contribution that
      CANCELS a real one in eq. (14)'s mean. ``|ŝ − bound| / |bound|`` keeps the statistic a
      non-negative excursion and is identical wherever eq. (13) is well-signed.
    * A ZERO bound divides by zero in eq. (13). This is the one deliberate FAIL-SOFT in this module:
      a Gram entry that is identically 0 across the clean pool (a dead channel product) is a
      legitimate feature, and failing the whole detector on it — or silently scoring it 0, which
      would fabricate an inlier — are both worse than falling back to the ABSOLUTE excursion
      ``|ŝ − bound|``. That fallback is a CHOICE, not a limit (the relative form diverges as the
      bound approaches 0: ``|v − bound|/|bound| → ∞``), and it has a real cost: eq. (13) as printed
      is scale-invariant per entry, and the absolute fallback is not, so one dead Gram entry makes
      that entry's contribution unit-dependent — material when high-order Gram entries span many
      orders of magnitude. A scale-aware fallback (clamping the denominator to the entry's own
      median scale, say) would trade that for a different arbitrary constant; the absolute form is
      kept because it is the simplest honest one. This also covers the degenerate ``MAD_j = 0``
      column, whose band collapses to the single point ``median``."""
    if lower <= value <= upper:
        return 0.0
    bound = lower if value < lower else upper
    gap = abs(value - bound)
    scale = abs(bound)
    return gap / scale if scale > 0.0 else gap


def band_deviation(row: list[float], band: MadBand) -> float:
    """Beatrix eq. (14): one sample's deviation = the MEAN of its per-entry relative excursions.

    ``row`` is one sample's feature vector (Beatrix: its concatenated Gramian ``ŝ``). Entries inside
    the band contribute exactly 0, so a fully-inlying sample scores 0 and the statistic grows only
    with how far, RELATIVELY, the sample escapes the clean band. Eq. (14)'s ``2/(n(n+1)P)`` factor
    is exactly ``1/dim(s)``, i.e. the mean over entries. Paper-internal conflict, recorded per D11:
    the prose introducing eq. (14) says "the sum of the deviation values over all entries" while
    the formula carries the ``2/(n(n+1)P)`` prefactor — the FORMULA (the mean) is followed here,
    since a sum grows with the feature dimension and would make thresholds ``P``- and
    ``n``-dependent. Higher = more anomalous (the per-sample suspicion the detector emits). Fails
    loud on a dimension mismatch."""
    if len(row) != len(band.median):
        raise ValueError(
            f"band_deviation: row has {len(row)} entries, band was fit on {len(band.median)}"
        )
    return sum(
        _relative_excursion(v, lo, hi) for v, lo, hi in zip(row, band.lower, band.upper)
    ) / len(row)


def band_deviations(rows: list[list[float]], band: MadBand) -> list[float]:
    """Per-row :func:`band_deviation` for a batch, in ``rows`` order.

    Fails loud on an empty / ragged matrix or a dimension mismatch against the band."""
    _check_matrix(rows, "band_deviations")
    return [band_deviation(r, band) for r in rows]
