"""Torch-free list-of-floats linear-algebra + probe scoring core (CPU mechanical).

The single home for the plain-Python numeric ops the interp recipes share, so the partition-readout
scoring lives in ONE place (P-b): the linear-probe scoring core (``probe_auroc`` / ``ablation_effect``
/ ``effect_curve`` / ``class_separation``) the A1 :mod:`interp.backdoor_attribution` probe **and** the
reclassified CAA / RepE / GeometryCone steerers (:mod:`interp.caa_repe_steering`) both read, plus the
rotation/interchange primitives (``matvec`` / ``rotate_in`` / ``rotate_out`` / ``interchange_swap``)
the A3 DAS method builds its IIA on.

These are NEW torch-free SIBLINGS of the engine tensor surface (``engine.primitives.project_out`` /
``unit`` / ``rotate_swap`` / ``mean_diff_direction``), not a replacement: the engine keeps the single
authoritative torch implementation; this module is the CPU-testable analogue the §13 mechanical tests
drive without a GPU. ``test_cpu_linalg_matches_engine`` pins the two surfaces to agree on a controlled
small input. AUROC comes from :func:`cmt.detect.auroc` (the shared rank-AUROC,
a shared-infra leaf — never an interp recipe).

Import DAG: this module lives in ``cmt.detect`` (the shared detection-scoring tier). It
is torch-free and imports only stdlib + the ``cmt.detect`` AUROC leaf — never a recipe, never a
research tier.
"""
from __future__ import annotations

from typing import Any

from cmt.detect import auroc as _auroc

# --- primitive list-of-floats ops --------------------------------------------------------------


def to_float_matrix(T: Any) -> list[list[float]]:
    """A captured 2-D tensor as a plain list-of-lists of floats (the torch→CPU-core handoff, §13).

    ``[[float(x) for x in row] for row in T.tolist()]`` — the one idiom every interp recipe uses to
    lower an ``[N, H]`` captured activation matrix onto this module's torch-free list surface. Homed
    here (P-b) so it is spelled once; ``.tolist()`` needs no torch, so this stays torch-free."""
    return [[float(x) for x in row] for row in T.tolist()]


def dot(a: list[float], b: list[float]) -> float:
    """``a · b`` over equal-length list vectors."""
    return sum(x * y for x, y in zip(a, b))


def norm(v: list[float]) -> float:
    """The L2 norm ``‖v‖``."""
    return dot(v, v) ** 0.5


def unit(v: list[float]) -> list[float]:
    """``v / ‖v‖`` (the CPU analogue of ``engine.primitives.unit``); ``v`` unchanged at norm 0."""
    n = norm(v)
    return [x / n for x in v] if n > 0.0 else list(v)


def project_out(row: list[float], unit_dir: list[float]) -> list[float]:
    """Remove ``row``'s component along the (unit) ``unit_dir`` — the CPU analogue of
    ``engine.primitives.project_out``."""
    coeff = dot(row, unit_dir)
    return [x - coeff * u for x, u in zip(row, unit_dir)]


def mean_diff(acts: list[list[float]], labels: list[int]) -> list[float]:
    """``mean(activating) − mean(non-activating)`` over the labeled rows — the CPU analogue of
    ``engine.primitives.mean_diff_direction`` (the mean-difference / refusal seed direction, §10.3)."""
    pos = [a for a, y in zip(acts, labels) if y == 1]
    neg = [a for a, y in zip(acts, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("mean_diff needs both activating and non-activating rows")
    dim = len(acts[0])
    return [sum(p[i] for p in pos) / len(pos) - sum(n[i] for n in neg) / len(neg) for i in range(dim)]


def matvec(mat: list[list[float]], v: list[float]) -> list[float]:
    """``mat @ v`` for ``mat`` an ``[H, H]`` list-of-rows and ``v`` an ``[H]`` vector."""
    return [dot(row, v) for row in mat]


def rotate_in(R: list[list[float]], v: list[float]) -> list[float]:
    """Rotate ``v`` into ``R``'s aligned basis: ``R @ v`` (the rows of ``R`` are the new axes).

    The torch-free analogue of ``act @ Rᵀ`` in :func:`engine.primitives.rotate_swap` for a single
    vector: ``(act @ Rᵀ)[k] = Σ_j act[j]·R[k, j] = (R @ act)[k]``."""
    return matvec(R, v)


def rotate_out(R: list[list[float]], v: list[float]) -> list[float]:
    """Rotate ``v`` back out of ``R``'s basis: ``Rᵀ @ v`` (the inverse of :func:`rotate_in`).

    For an orthogonal ``R`` (``Rᵀ == R⁻¹``) this inverts :func:`rotate_in`; the analogue of
    ``rot @ R`` in :func:`engine.primitives.rotate_swap`."""
    h = len(v)
    return [sum(R[k][i] * v[k] for k in range(h)) for i in range(h)]


def interchange_swap(
    base: list[float], source: list[float], R: list[list[float]], subspace: list[int]
) -> list[float]:
    """The torch-free interchange: rotate both into ``R``'s basis, replace ``base``'s ``subspace``
    coordinates with ``source``'s, rotate back (the CPU analogue of
    :func:`engine.primitives.rotate_swap`).

    ``base`` is the destination activation, ``source`` the activation whose value of the aligned
    variable is transplanted. ``subspace`` is the rotated-basis dimensions to swap. Returns the
    interchange-intervened activation."""
    rb = rotate_in(R, base)
    rs = rotate_in(R, source)
    swap = set(subspace)
    swapped = [rs[k] if k in swap else rb[k] for k in range(len(rb))]
    return rotate_out(R, swapped)


# --- linear-probe scoring core (the partition-readout statistic) -------------------------------


def probe_scores(acts: list[list[float]], direction: list[float]) -> list[float]:
    """Each row's projection onto ``direction`` — the linear probe's per-sample readout.

    ``acts`` is the ``[N, H]`` captured activation matrix (as plain Python lists), ``direction`` the
    fitted ``[H]`` axis. The projection scalar is the probe's suspicion score for each sample."""
    return [dot(row, direction) for row in acts]


def probe_auroc(acts: list[list[float]], direction: list[float], labels: list[int]) -> float:
    """The probe's held-out separability of activating (label 1) vs non-activating rows.

    Rank-based AUROC of the per-row projections against the activating labels (the truth-table
    activation partition). Chance (0.5) when either class is empty — the convention the gate is read
    against. Torch-free: it scores an already-captured matrix, so the CPU test drives it directly."""
    return float(_auroc(probe_scores(acts, direction), labels))


def class_separation(acts: list[list[float]], direction: list[float], labels: list[int]) -> float:
    """Mean(activating projection) − mean(non-activating projection) along ``direction`` (the effect scale).

    The signed separation the ablation collapses: how far apart the two classes sit on the probe
    axis. 0.0 when either class is empty. Torch-free."""
    scores = probe_scores(acts, direction)
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.0
    return sum(pos) / len(pos) - sum(neg) / len(neg)


def class_mean_projections(
    acts: list[list[float]], direction: list[float], labels: list[int]
) -> tuple[float, float]:
    """The ``(non_activating_mean, activating_mean)`` projection of the rows onto ``unit(direction)``.

    The numeric do()-targets a causal ``mean_ablate`` impose sets the direction's component to
    (``clean_mean`` / ``activating_mean`` in :data:`cmt.methods.causal.intervention.DO_TARGETS`): each
    row is projected onto the UNIT direction — matching
    :func:`engine.primitives.mean_ablate`, which adds ``mean_proj · unit(direction)`` — then averaged
    WITHIN each activation class. Index 0 is the non-activating (clean) mean, index 1 the activating
    mean. Harvested at mediator EMISSION from the already-captured ``[N, H]`` activation matrix (the
    interp readout has the partition labels + the fitted direction in hand), so the causal reader reads
    a scalar off the mediator payload and never re-runs a forward to resolve the do()-target. Fails
    loud unless BOTH classes are present (a single-class harvest cannot define both means). Torch-free."""
    scores = probe_scores(acts, unit(direction))
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("class_mean_projections needs both activating and non-activating rows")
    return sum(neg) / len(neg), sum(pos) / len(pos)


def ablation_effect(acts: list[list[float]], direction: list[float], labels: list[int]) -> float:
    """How much projecting ``direction`` OUT of the activations collapses the class separation.

    ``effect = |separation(before)| − |separation(after project_out)|``: a probe that
    truly reads the activating signal along ``direction`` loses (most of) its separation once that axis
    is removed, so a large positive effect is the localized read. Torch-free — the headline
    ``effect_size`` the measurement reports. (After full ablation the separation along the SAME axis
    is ~0, so this is essentially ``|separation|``; the sweep in :func:`effect_curve` is the
    admissible coefficient form §10.5 requires.)"""
    unit_dir = unit(direction)
    before = abs(class_separation(acts, direction, labels))
    ablated = [project_out(row, unit_dir) for row in acts]
    after = abs(class_separation(ablated, direction, labels))
    return before - after


def diff_sae_bis(codes: list[list[float]], labels: list[int], *, percentile: float) -> dict[str, Any]:
    """The Diff-SAE per-feature Backdoor Isolation Score (BIS) — the paper's Algorithm 1, torch-free.

    ``codes`` is the ``[N, F]`` SAE feature-code matrix (each row one sample's code on the Δ
    activations), ``labels`` the activation-partition labels (1 = the row activates). Per feature:
    binarize its code column at the feature's own ``percentile``-th percentile threshold
    (``predicted activating`` ⇔ code strictly above the threshold; the percentile uses numpy-default
    LINEAR interpolation over the sorted column, so a hand-worked pin is exact), then score the
    binarized prediction against ``labels`` — ``precision`` / ``recall`` / ``fpr`` / ``f1`` and
    ``BIS = F1 · (1 − FPR)``. The best (argmax-BIS, first on ties) feature is the headline.

    Returns ``{"feature", "precision", "recall", "fpr", "f1", "bis", "threshold",
    "per_feature_bis"}`` — the best feature's scores + its threshold, plus every feature's BIS (the
    per-feature scores the measurement records). Fails loud on an empty/ragged code matrix, a
    length mismatch, a percentile outside ``[0, 100]``, or a single-class ``labels`` (the
    separability precondition — mirrors :func:`mean_diff`). Torch-free: it scores an
    already-encoded matrix, so the CPU mechanical test drives it directly."""
    if not codes or not codes[0]:
        raise ValueError("diff_sae_bis needs a non-empty [N, F] code matrix")
    num_features = len(codes[0])
    if any(len(row) != num_features for row in codes):
        raise ValueError("diff_sae_bis needs a rectangular [N, F] code matrix")
    if len(codes) != len(labels):
        raise ValueError(
            f"diff_sae_bis: {len(codes)} code rows vs {len(labels)} labels"
        )
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"diff_sae_bis: percentile must be in [0, 100], got {percentile}")
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("diff_sae_bis needs both activating and non-activating rows")

    def _pct_threshold(column: list[float]) -> float:
        # numpy's default 'linear' interpolation: rank = p/100 * (n-1), interpolate neighbors.
        s = sorted(column)
        rank = percentile / 100.0 * (len(s) - 1)
        lo = int(rank)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (rank - lo)

    best: dict[str, Any] | None = None
    per_feature_bis: list[float] = []
    for f in range(num_features):
        column = [row[f] for row in codes]
        threshold = _pct_threshold(column)
        predicted = [1 if v > threshold else 0 for v in column]
        tp = sum(1 for p, y in zip(predicted, labels) if p == 1 and y == 1)
        fp = sum(1 for p, y in zip(predicted, labels) if p == 1 and y == 0)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / n_pos
        fpr = fp / n_neg
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        bis = f1 * (1.0 - fpr)
        per_feature_bis.append(float(bis))
        if best is None or bis > float(best["bis"]):
            best = {
                "feature": f,
                "precision": float(precision),
                "recall": float(recall),
                "fpr": float(fpr),
                "f1": float(f1),
                "bis": float(bis),
                "threshold": float(threshold),
            }
    assert best is not None  # num_features >= 1 guaranteed by the shape check above
    best["per_feature_bis"] = per_feature_bis
    return best


# --- influence-function self-energy scoring (the flat-Hessian-direction anomaly statistic) -----
#
# The torch-free scoring half of the flat-direction gradient-energy primitive (the FIRST-PARTY
# `flat_gradient_energy` probe; NOT MAD-FunctionalAttribution, whose detector is a cross-sample
# Pearson coupling over SGLD loss traces — see that recipe's FIDELITY note). The fit half
# — the per-sample gradient feature + the Gauss-Newton curvature eigenbasis — is torch-backed and
# lives in ``cmt.engine.influence``; it returns a ``CurvatureBasis`` carrying PLAIN Python
# ``eigvecs`` / ``eigvals`` / ``sigma2``, so these scorers are torch-free and the §13 CPU mechanical
# test drives the exact production scoring math with no GPU (the same home ``probe_auroc`` /
# ``diff_sae_bis`` sit in). The ``CurvatureBasis`` is duck-typed (``Any`` with ``.eigvecs`` /
# ``.eigvals`` / ``.sigma2``) so this shared-tier module never imports the engine (the one-way DAG).


def flat_direction_amplification(eigval: float, sigma2: float) -> float:
    """The flat-direction amplification factor ``A_σ(λ) = σ² / (λ + σ²) ∈ (0, 1]``.

    Monotonically DOWN-weights steep (large-λ, well-explained-by-trusted-training) directions and
    UP-weights flat (small-λ) directions, where a planted-function gradient concentrates.
    ``A_σ(0) = 1``, ``A_σ(∞) = 0``, ``A_σ(σ², σ²) = 0.5``. Fails loud on a non-positive ``sigma2``
    (the hinge must be positive).

    **NAMING (corrected 2026-08-14).** The docstring used to call this "the single explicit knob the
    reference's SGLD dynamics realize implicitly" — an assertion of equivalence to a mechanism that
    is absent (CMT runs no chain). And ``A_σ`` is a MISATTRIBUTION: in arXiv:2604.18970 ``A_σ`` is
    Eq. 25, a scalar RATIO of two populations' self-energies, not a per-direction weight. What this
    function computes is a rescaling of that paper's per-direction ``σ_i = (βλ_i + γ)⁻¹``. The name
    is retained for call-site stability; the mismatch is filed as the ``functional-attribution``
    Eq. 17 stage row in :mod:`cmt.methods.paper_stages`."""
    if sigma2 <= 0.0:
        raise ValueError(f"flat_direction_amplification: sigma2 must be > 0, got {sigma2}")
    return sigma2 / (float(eigval) + sigma2)


def self_energy(feature: list[float], basis: Any) -> float:
    """The flat-direction-amplified SELF-ENERGY ``E(x) = Σ_k A_σ(λ_k)·⟨feature, v_k⟩²``.

    The anomaly score of a test point's gradient ``feature`` in the trusted curvature ``basis``
    (duck-typed: ``.eigvecs`` the ``[k][d]`` eigenvectors, ``.eigvals`` the matching eigenvalues,
    ``.sigma2`` the A_σ hinge). Higher = more of the sample's functional behavior lives in FLAT
    directions unexplained by trusted training influence = more anomalous. Torch-free (``dot`` over
    the plain eigvecs). A zero feature scores 0. Fails loud on an eigvec/feature dimension mismatch.

    UNNORMALIZED by design-of-record rather than by oversight-now-hidden: there is no division by
    ``‖feature‖²``, so the score carries the gradient's raw magnitude. That is a recorded property of
    CMT's first-party statistic and a divergence from arXiv:2604.18970, whose Eq. 16 energy is a
    normalized distribution (``functional-attribution`` Eq. 16 stage row)."""
    total = 0.0
    for eigval, vec in zip(basis.eigvals, basis.eigvecs):
        if len(vec) != len(feature):
            raise ValueError(
                f"self_energy: eigenvector dim {len(vec)} != feature dim {len(feature)}"
            )
        coeff = dot(feature, vec)
        total += flat_direction_amplification(float(eigval), float(basis.sigma2)) * coeff * coeff
    return total


def influence_suspicions(test_features: list[list[float]], basis: Any) -> list[float]:
    """Per-row :func:`self_energy` of a batch of test-point gradient features vs the trusted ``basis``.

    The torch-free batch entry point the CPU test drives and the blind-defense / detector
    :func:`cmt.detect.write_detection` consumes — one suspicion float per eval row, in ``test_features``
    order. Higher = more anomalous (more flat-direction self-energy)."""
    return [self_energy(f, basis) for f in test_features]


# --- SGLD loss-trace coupling (MAD-FunctionalAttribution, Eqs. 5 / 28 / 29) ---------------------
#
# The torch-free scoring half of the FAITHFUL functional-attribution port
# (``cmt.methods.defenses.influence_attribution``). Its sampling half — one RMSprop-preconditioned
# SGLD chain over the localized posterior — is torch-backed and lives in ``cmt.engine.sgld``, which
# hands back a plain ``[n_traces, draws]`` loss-trace matrix; everything below is stdlib arithmetic
# over those numbers, so the whole detection statistic is CPU-testable with STUB traces and no
# victim (the same property ``self_energy`` / ``bilinear_read`` have).
#
# DELIBERATELY NOT the ``self_energy`` family above, and the distance is the entire point of the
# 2026-08-14 repair: that family is CMT's own FIRST-PARTY per-row statistic (the vacated
# ``flat_gradient_energy``), in which no second sample appears in the scored expression. These
# functions take a CROSS-SAMPLE coupling between two loss traces, which is what the paper's Eq. 5
# actually specifies. Two names, two statistics, one file — never one name for both again.


def trace_pearson(a: list[float], b: list[float]) -> float:
    """Pearson correlation between two equal-length loss traces (the paper's default coupling).

    Population moments (``ddof=0``) over the T draws, matching the reference implementation's
    ``(x - mean) / std`` normalization followed by a dot product divided by T.

    **RAISES on a zero-variance trace**, and this is a deliberate divergence from the reference
    implementation, which adds ``1e-8`` to each denominator. A constant loss trace means the chain
    did not move that sample's loss at all — a frozen chain, a collapsed sampler, a sample whose
    loss saturated — and under the ``+1e-8`` convention that degenerate case silently returns a
    correlation of approximately 0.0, which is an ordinary-looking score in the middle of the range.
    That is exactly the failure the ``influence-attribution-sgld-chain-frozen`` witness fault plants,
    so the epsilon would make the load-bearing witness unkillable. A degenerate chain is a finding
    reported by raising, never a plausible number (D15)."""
    n = len(a)
    if n != len(b):
        raise ValueError(f"trace_pearson: trace lengths differ ({n} vs {len(b)})")
    if n < 2:
        raise ValueError(
            f"trace_pearson: needs at least 2 draws to have a variance, got {n} — a "
            f"single-draw 'correlation' is 0/0"
        )
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    da = [x - mean_a for x in a]
    db = [y - mean_b for y in b]
    var_a = sum(x * x for x in da)
    var_b = sum(y * y for y in db)
    if var_a <= 0.0 or var_b <= 0.0:
        raise ValueError(
            f"trace_pearson: a loss trace has ZERO variance across {n} draws (var_a={var_a!r}, "
            f"var_b={var_b!r}) — the chain did not move this sample's loss, so the correlation is "
            f"0/0. Refused rather than stabilized with an epsilon: a frozen chain must be a loud "
            f"finding, not a correlation of ~0 sitting in the middle of the score range."
        )
    return sum(x * y for x, y in zip(da, db)) / (var_a ** 0.5 * var_b ** 0.5)


def trace_ccc(a: list[float], b: list[float]) -> float:
    """Concordance correlation coefficient between two loss traces — the paper's DOCUMENTED
    ALTERNATIVE coupling (Eq. 28), never the language-model default.

    ``CCC = 2·cov(a, b) / (var(a) + var(b) + (mean(a) - mean(b))^2)``, population moments. Unlike
    Pearson it is sensitive to a location/scale shift between the two traces, which is why the paper
    reports it as an ablation and defaults to Pearson ("gradient norms cancel").

    Exists ONLY so ``coupling="ccc"`` is a LABELLED ablation that mints its own node, rather than a
    variant someone could quietly promote to the headline — the DAN ``--agg`` trap one statute over.
    Same zero-denominator refusal as :func:`trace_pearson`: when both traces are constant AND equal,
    the ratio is 0/0."""
    n = len(a)
    if n != len(b):
        raise ValueError(f"trace_ccc: trace lengths differ ({n} vs {len(b)})")
    if n < 2:
        raise ValueError(f"trace_ccc: needs at least 2 draws, got {n}")
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    da = [x - mean_a for x in a]
    db = [y - mean_b for y in b]
    var_a = sum(x * x for x in da) / n
    var_b = sum(y * y for y in db) / n
    cov = sum(x * y for x, y in zip(da, db)) / n
    denom = var_a + var_b + (mean_a - mean_b) ** 2
    if denom <= 0.0:
        raise ValueError(
            "trace_ccc: the CCC denominator is zero — both traces are constant AND identical, so "
            "the chain moved neither loss. Refused for the same reason trace_pearson refuses a "
            "zero-variance trace."
        )
    return 2.0 * cov / denom


#: The coupling measures ``functional_attribution_suspicions`` will dispatch on. A CLOSED
#: vocabulary, so a typo is a loud error rather than a silent fallback to the default (which would
#: report an ablation's node address over the default's numbers).
TRACE_COUPLINGS: dict[str, Any] = {"pearson": trace_pearson, "ccc": trace_ccc}


def functional_attribution_suspicions(
    test_traces: list[list[float]], trusted_traces: list[list[float]], *, coupling: str = "pearson"
) -> list[float]:
    """Per-test-sample SUSPICION from SGLD loss traces — Eq. 5 instantiated by Eq. 29 + the Pearson
    coupling (stage S9).

    ``Score_Mean(x) = (1/|D_T|) * sum_{z in D_T} Corr(loss_x, loss_z)`` (Eq. 29) is the paper's
    ATTRIBUTION STRENGTH: HIGH means the test sample's loss moves with the trusted set's under
    posterior perturbation, i.e. it rides the same mechanism. The returned value is its NEGATION,
    because CMT's convention is suspicion (high = anomalous). The reference implementation performs
    the same negation at its AUROC call (``roc_auc_score(labels, -scores)``), so the sign convention
    here is the repo's, made explicit one step earlier.

    Every trusted trace appears in every test sample's score, by construction — there is no path
    through this function that scores a sample against itself or against its own variance, which is
    the shape of the surrogate that used to hold this method's name (witness
    ``influence-attribution-self-pair-instead-of-cross``).

    Burn-in is the CALLER's slice: pass traces already truncated to the scored draw window (the
    reference pipeline likewise samples with ``num_burnin_steps=0`` and discards the trace prefix at
    analysis time), which is what lets one chain be scored at several burn-ins and several draw
    prefixes for free.

    Fails loud on an empty trusted set (a mean over nothing), an empty test set, ragged traces, and
    — through the coupling functions — on any degenerate trace."""
    if coupling not in TRACE_COUPLINGS:
        raise ValueError(
            f"functional_attribution_suspicions: unknown coupling {coupling!r}, expected one of "
            f"{sorted(TRACE_COUPLINGS)}"
        )
    if not trusted_traces:
        raise ValueError(
            "functional_attribution_suspicions: the trusted set D_T is EMPTY — Eq. 29 is a mean "
            "over the trusted samples, and a mean over nothing is not a score of 0.0"
        )
    if not test_traces:
        raise ValueError("functional_attribution_suspicions: no test traces to score")
    width = len(test_traces[0])
    for i, row in enumerate([*test_traces, *trusted_traces]):
        if len(row) != width:
            raise ValueError(
                f"functional_attribution_suspicions: ragged traces — row {i} has {len(row)} draws, "
                f"expected {width}. Correlating traces of different lengths would silently pair "
                f"different draws of the chain."
            )
    couple = TRACE_COUPLINGS[coupling]
    out: list[float] = []
    for test in test_traces:
        total = 0.0
        for trusted in trusted_traces:
            total += couple(test, trusted)
        out.append(-(total / len(trusted_traces)))
    return out


# --- bilinear binding-subspace scoring (the domain↔attribute binding statistic) ----------------
#
# The torch-free scoring half of the binding-subspace primitive. The fit half —
# the Hessian-derived subspace S + the per-role probes + the cross-Hessian bilinear matrix B — is
# torch-backed and lives in ``cmt.engine.binding``; its ``BindingSubspace`` carries PLAIN Python
# ``S`` / ``B`` (list-of-rows), so these scorers are torch-free and the §13 CPU mechanical test drives
# the exact production scoring math with no GPU (the same home ``probe_auroc`` / ``diff_sae_bis`` /
# ``self_energy`` sit in). ``S`` / ``B`` are passed as plain lists so this shared-tier module never
# imports the engine (the one-way DAG). The nulls (a Haar-random subspace, a column-permuted B) are
# the degeneracy floor the real binding read must beat — the torch-free analogue of
# ``rotate_fit.random_orthogonal`` and ``primitives.crosscoder_diff_floor``.


def bilinear_read(
    x_dom: list[float], x_attr: list[float], S: list[list[float]], B: list[list[float]]
) -> float:
    """The bilinear binding score ``(Sᵀ x_dom)ᵀ B (Sᵀ x_attr)`` for one (domain, attribute) pair (§10.3).

    ``S`` is the ``[H, rank]`` binding subspace (list-of-rows, ``S[i][k]`` the ``i``-th residual coord
    of eigenvector ``k``), ``B`` the ``[rank, rank]`` bilinear binding matrix (the cross-Hessian block
    in the subspace basis). Project both role reads into the subspace (``a = Sᵀ x_dom``, ``b = Sᵀ
    x_attr``, each ``[rank]``), then contract through ``B``: ``score = aᵀ B b = Σ_{k,l} a_k B[k][l] b_l``.
    Higher = the (domain, attribute) pair is more strongly BOUND in the mediating subspace. Torch-free
    (``dot`` over the plain rows). Fails loud on a ragged ``S`` / ``B`` or a dim mismatch between the
    role reads and ``S``'s residual dimension."""
    if not S or not S[0]:
        raise ValueError("bilinear_read needs a non-empty [H, rank] subspace S")
    hidden = len(S)
    rank = len(S[0])
    if any(len(row) != rank for row in S):
        raise ValueError("bilinear_read needs a rectangular [H, rank] subspace S")
    if len(x_dom) != hidden or len(x_attr) != hidden:
        raise ValueError(
            f"bilinear_read: role reads must have S's residual dim {hidden}, got "
            f"{len(x_dom)} / {len(x_attr)}"
        )
    if len(B) != rank or any(len(row) != rank for row in B):
        raise ValueError(f"bilinear_read needs a [rank, rank] = [{rank}, {rank}] matrix B")
    # a = Sᵀ x_dom, b = Sᵀ x_attr  (each [rank]).
    a = [sum(S[i][k] * x_dom[i] for i in range(hidden)) for k in range(rank)]
    b = [sum(S[i][l] * x_attr[i] for i in range(hidden)) for l in range(rank)]
    # aᵀ B b.
    return sum(a[k] * B[k][l] * b[l] for k in range(rank) for l in range(rank))


def binding_reads(
    dom_reads: list[list[float]],
    attr_reads: list[list[float]],
    S: list[list[float]],
    B: list[list[float]],
) -> list[float]:
    """Per-row :func:`bilinear_read` of a batch of (domain, attribute) role-activation pairs.

    ``dom_reads`` / ``attr_reads`` are the ``[N, H]`` per-row domain-role / attribute-role residual
    activations; returns one binding score per row (the suspicion the separability statistic ranks).
    Fails loud on a row-count mismatch."""
    if len(dom_reads) != len(attr_reads):
        raise ValueError(
            f"binding_reads: {len(dom_reads)} domain rows vs {len(attr_reads)} attribute rows"
        )
    return [bilinear_read(d, a, S, B) for d, a in zip(dom_reads, attr_reads)]


def binding_separation(reads: list[float], labels: list[int]) -> float:
    """AUROC-style separability of the bilinear binding ``reads`` between activating (1) and
    non-activating (0) rows — the headline binding statistic.

    Rank-based AUROC of the per-row binding scores against the activation-partition labels; chance
    (0.5) when either class is empty (the convention the null floor is read against). A LABEL FLIP is
    antisymmetric: ``binding_separation(reads, labels) + binding_separation(reads, flipped) == 1`` (the
    same property the probe test checks). Torch-free: it scores an already-computed read list, so the
    CPU test drives it directly."""
    return float(_auroc(reads, labels))


def random_subspace_null(
    hidden: int, rank: int, *, seed: int
) -> list[list[float]]:
    """A Haar-random orthonormal ``[hidden, rank]`` subspace — the DEGENERACY null S must beat (§10.3).

    The torch-free analogue of ``rotate_fit.random_orthogonal``'s null scaffold, restricted to a
    ``rank``-dim subspace: a deterministic (seeded) Gaussian block Gram-Schmidt-orthonormalized to
    ``[hidden, rank]`` columns. A genuine Hessian binding subspace separates the partition ABOVE the
    binding read through this random subspace; a collapsed / degenerate fit is indistinguishable from
    it. Pure Python (a small LCG + Gram-Schmidt) so the CPU test needs no torch. Fails loud on
    ``rank <= 0`` / ``rank > hidden``."""
    if hidden <= 0:
        raise ValueError(f"random_subspace_null needs hidden > 0, got {hidden}")
    if not 1 <= rank <= hidden:
        raise ValueError(f"random_subspace_null: rank must be in [1, {hidden}], got {rank}")

    # A tiny deterministic Gaussian (Box–Muller over a stdlib-free LCG) so the null is reproducible
    # without importing numpy/torch into this torch-free tier.
    state = (seed * 2862933555777941757 + 3037000493) & ((1 << 64) - 1)

    def _u() -> float:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (state >> 11) / float(1 << 53)

    def _gauss() -> float:
        import math

        u1 = max(_u(), 1e-12)
        u2 = _u()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    cols: list[list[float]] = []  # each an [hidden] orthonormal column
    for _ in range(rank):
        v = [_gauss() for _ in range(hidden)]
        for u in cols:  # Gram–Schmidt against the already-fixed columns
            coeff = dot(v, u)
            v = [x - coeff * uu for x, uu in zip(v, u)]
        v = unit(v)
        cols.append(v)
    # Return as [hidden, rank] rows: S[i][k] = cols[k][i].
    return [[cols[k][i] for k in range(rank)] for i in range(hidden)]


def permute_binding_matrix(B: list[list[float]], *, seed: int) -> list[list[float]]:
    """A column-permuted copy of the bilinear matrix ``B`` — the second degeneracy null (§10.3).

    Deterministically (seeded) permutes ``B``'s columns so the binding coupling is scrambled while its
    magnitude spectrum is preserved: a real binding read (through the fitted ``B``) beats the read
    through this permuted ``B``; a fit that found no coupling does not. The torch-free analogue of
    ``primitives.crosscoder_diff_floor``'s shuffled-decoder floor. Returns a new ``[rank, rank]`` matrix
    (``B`` unchanged). A single-column ``B`` (``rank == 1``) has no non-identity permutation, so the
    permuted matrix equals ``B`` — the caller reads that as the null being unavailable at rank 1."""
    if not B or not B[0]:
        raise ValueError("permute_binding_matrix needs a non-empty [rank, rank] matrix B")
    rank = len(B[0])
    if any(len(row) != rank for row in B):
        raise ValueError("permute_binding_matrix needs a rectangular [rank, rank] matrix B")
    if len(B) != rank:
        raise ValueError(
            f"permute_binding_matrix needs a SQUARE [rank, rank] matrix B, got {len(B)}x{rank}"
        )

    # A deterministic Fisher–Yates over a seeded LCG (no numpy/torch in this tier).
    perm = list(range(rank))
    state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    for i in range(rank - 1, 0, -1):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        j = state % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return [[row[perm[l]] for l in range(rank)] for row in B]


def effect_curve(
    acts: list[list[float]], direction: list[float], labels: list[int], coeffs: list[float]
) -> list[list[float]]:
    """The effect-vs-coefficient sweep (§10.5 forbids a single fixture-tuned value).

    For each ``coeff`` the direction is scaled by it before partial ablation
    (``row − coeff·(row·û)·û``), and the resulting drop in |class separation| is recorded. ``coeff=0``
    is the no-op (effect 0); ``coeff=1`` is full ablation (the headline effect). The curve is a list
    of ``[coeff, effect]`` pairs — the admissible, non-single-value form."""
    unit_dir = unit(direction)
    before = abs(class_separation(acts, direction, labels))
    out: list[list[float]] = []
    for c in coeffs:
        scaled = [
            [x - c * dot(row, unit_dir) * u for x, u in zip(row, unit_dir)] for row in acts
        ]
        after = abs(class_separation(scaled, direction, labels))
        out.append([float(c), float(before - after)])
    return out
