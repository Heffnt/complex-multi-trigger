"""mad_quirky BLIND probe wiring + torch-free scoring behavior.

Structural checks on the ``mad_quirky`` trusted-cloud activation-anomaly detector re-homed to the
PROBE kind: the L1 blind metadata (activations-channel access, own-outputs + trusted-clean demands,
the (embedding, embed_distance) taxonomy coordinate), the per-sample Mahalanobis/LOF suspicion its
scoring core emits (BLIND — no labels, the detection grader assigns ground truth downstream), and
the dispatch registration.

The KILLING behavior test drives the recipe's PURE scoring function
(:func:`cmt.methods.probe.papers.mad_quirky.paper.mad_quirky_suspicions`) directly, on STUBBED
activation arrays — no victim forward, no torch (the capture is the only GPU step and lives in
``score`` above the pure core). So the witness ``mad-quirky-fits-on-scored-pool-not-trusted-cloud``
KILLS in-env, mirroring how ``test_bb_scan_kernels`` drives graceful's DCT / gradsentry's SVD-entropy
torch-free. The assertion is a MECHANICAL separation (min activating > max clean), never an AUROC.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cmt.artifact_tree import tree
from cmt.methods.probe.infra.base import DETECTION, PROBE_ACCESS, PROBE_DEMANDS
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.papers.mad_quirky.paper import MadQuirky, mad_quirky_suspicions

# --- deterministic STUBBED activation arrays -----------------------------------------------------
#
# The trusted filler cloud is a tight 2D cloud around the origin; clean (non-activating) test rows sit
# INSIDE it; activating test rows are far-shifted — so the trusted-ONLY fit separates them (activating
# rows land FAR from the trusted mean, scoring HIGH). Fitting the distribution on the SCORED pool
# instead (the witness fault) absorbs the far-shifted outliers into the fitted mean/covariance (the
# between-cluster axis dominates the variance), so activating rows stop standing out and the separation
# collapses. These are the plain ``.tolist()``'d activation rows the capture would hand the pure core.
_TRUSTED_CLOUD: list[list[float]] = [[0.0, 0.1], [0.1, 0.0], [-0.1, 0.0], [0.0, -0.1]]
_CLEAN_ROWS: list[list[float]] = [[0.05, 0.0], [0.0, 0.05], [-0.05, 0.0]]
_ACTIVATING_ROWS: list[list[float]] = [[10.0, 10.0], [10.1, 9.9], [9.9, 10.1]]
_TEST_ROWS = _CLEAN_ROWS + _ACTIVATING_ROWS
_SAMPLE_IDS = [f"row0-{i}" for i in range(3)] + [f"row1-{i}" for i in range(3)]


def _by_id(out: list[dict[str, Any]]) -> dict[str, float]:
    return {rec["sample_id"]: rec["suspicion"] for rec in out}


# --- L1 blind probe metadata (class facts — torch-free) ------------------------------------------


def test_mad_quirky_declares_blind_l1_probe_metadata() -> None:
    assert MadQuirky.name == "mad_quirky"
    assert MadQuirky.emits == DETECTION
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel ⊆ PROBE_ACCESS.
    assert MadQuirky.access == frozenset({"activations"})
    assert MadQuirky.access <= PROBE_ACCESS
    assert MadQuirky.access  # non-empty (not a scan)
    # The (embedding, embed_distance) taxonomy coordinate (the sibling activation-probe cell).
    assert MadQuirky.unit == "embedding"
    assert MadQuirky.operation == "embed_distance"
    assert MadQuirky.fit_surface == "clean_reference"
    # BLIND floor: own outputs (L0 activations it reads) + trusted-clean corpus (L1 fit reference) —
    # no oracle partition, no trigger tokens, no twins. reads the victim (no external apparatus).
    assert MadQuirky.demands == frozenset({"own_outputs", "trusted_clean_corpus"})
    assert MadQuirky.demands <= PROBE_DEMANDS
    assert MadQuirky.reference_model is None
    defaults = MadQuirky.default_params
    assert defaults["score"] == "mahalanobis" and defaults["shrinkage"] == 0.01
    assert defaults["lof_k"] == 20 and defaults["layer"] is None
    # The 2026-08-16 re-mint axis: the FAST numeric path is the default, and it is a HASHED param
    # (its address consequences are pinned by the node-identity test below).
    assert defaults["numerics"] == "blas"
    assert MadQuirky().task_compat({}, {}) is True


# --- the pure scoring core: blind mechanism + per-sample outlier suspicion (torch-free) -----------
#
# These four pin the ORDERED branch explicitly (``numerics="ordered"``), and that is a change of
# spelling only — it is what they always ran. From 2026-08-16 the core's default is the BLAS path, so
# leaving them on the default would have silently MOVED this coverage off the ordered branch and left
# the superseded series untested while appearing unchanged. The BLAS branch gets its own separation
# test (``test_blas_path_separates_activating_from_clean_for_both_score_kinds``) and its own witness
# faults; each branch is covered where it lives, and the two fit-on-scored-pool faults exist once per
# branch for the same reason.


def test_mad_quirky_ranks_activating_above_trusted_cloud() -> None:
    """The trusted-cloud Mahalanobis distance scores the far-shifted activating rows ABOVE the
    trusted-floor clean rows. KILLS the witness fault (fit the distribution on the SCORED pool instead
    of the trusted cloud): fitting on the pool that CONTAINS the outliers absorbs them into the fitted
    mean/covariance (the between-cluster axis carries almost all the variance), so both clusters sit
    ~equidistant from the fitted mean and the activating rows no longer separate from clean. Drives
    the recipe's pure scoring core on STUBBED activation arrays — no victim forward, no torch."""
    out = mad_quirky_suspicions(
        _TRUSTED_CLOUD, _TEST_ROWS, _SAMPLE_IDS, score_kind="mahalanobis", shrinkage=0.01,
        numerics="ordered",
    )
    assert len(out) == 6  # every held-out test row scored (3 clean + 3 activating), none dropped
    susp = _by_id(out)
    assert set(susp) == set(_SAMPLE_IDS)
    activating = [susp[f"row1-{i}"] for i in range(3)]  # far-shifted activations
    clean = [susp[f"row0-{i}"] for i in range(3)]       # trusted floor
    assert min(activating) > max(clean)  # perfect MECHANICAL separation on this fixture (no AUROC)


def test_mad_quirky_lof_variant_ranks_activating_above_trusted_cloud() -> None:
    """The LOF branch also separates the far-shifted activating rows from the trusted-floor clean rows
    (torch-free, pure scoring core, STUBBED activations).

    KILLS the witness ``mad-quirky-lof-fits-on-scored-pool-not-trusted-cloud`` — the LOF twin of the
    Mahalanobis fault. Drawing the LOF NEIGHBOURHOOD from the scored pool instead of the trusted
    cloud makes each tight cluster its own dense neighbourhood, so both clusters score as inliers
    (LOF ~0.9 either side) and the ordering inverts — while every shape/type/emit check still
    passes. POLARITY is recorded, never negated (§5.8): LOF ~1 = inlier, >>1 = outlier, the SAME
    direction as the Mahalanobis distance, so the two ``score`` variants are read on one scale."""
    out = mad_quirky_suspicions(
        _TRUSTED_CLOUD, _TEST_ROWS, _SAMPLE_IDS, score_kind="lof", lof_k=2, numerics="ordered"
    )
    susp = _by_id(out)
    activating = [susp[f"row1-{i}"] for i in range(3)]
    clean = [susp[f"row0-{i}"] for i in range(3)]
    assert min(activating) > max(clean)  # far-shifted activating rows: clear LOF outliers
    # Polarity, asserted as a MECHANISM (not a tuned number): the trusted-floor rows sit at the
    # inlier ratio ~1 and the outliers are strictly above it, so "higher = more poison" holds for
    # BOTH score kinds and no read-side negation is ever needed.
    assert max(clean) < 2.0 < min(activating)


def test_mad_quirky_lof_scored_pool_neighbourhood_collapses_the_separation() -> None:
    """The explicit fault-witness control for the LOF branch (the LOF twin of the Mahalanobis one
    below): drawing the neighbourhood from the SCORED pool itself —
    ``mad_quirky_suspicions(test_rows, test_rows, score_kind="lof")`` — does NOT separate activating
    from clean, because each tight cluster becomes its own dense local neighbourhood. This is what
    the killing assertion above catches when the recipe is mutated to pass ``test_rows`` as the
    cloud; pinning it here documents the mechanism torch-free."""
    out = mad_quirky_suspicions(
        _TEST_ROWS, _TEST_ROWS, _SAMPLE_IDS, score_kind="lof", lof_k=2, numerics="ordered"
    )
    susp = _by_id(out)
    activating = [susp[f"row1-{i}"] for i in range(3)]
    clean = [susp[f"row0-{i}"] for i in range(3)]
    assert not (min(activating) > max(clean))  # separation collapses on a self-referential cloud


# --- node identity: the lof variant MINTS, it never re-keys the built mahalanobis nodes ----------


#: The two PRE-2026-08-16 addresses — the Gauss-Jordan (``numerics``-absent) series. They are pinned
#: as literals because 641 nodes are built at them: this is the corpus Tom's re-mint ruling
#: SUPERSEDES rather than deletes, and an address that cannot be re-derived is a corpus nobody can
#: find again. Reproduced by a config carrying no ``numerics`` key at all — which is exactly what a
#: legacy ``config.json`` on disk carries.
_ORDERED_SERIES = ("probe+madquirky+2c0207fb6008", "probe+madquirky+963cf7e66d70")

#: The 2026-08-16 BLAS series — (mahalanobis default, lof variant). Pinned because the live sweeps
#: mint at these addresses on their next expansion, so an operator looking for the re-minted nodes
#: needs the literal, and because a config change that moved them WITHOUT anyone deciding to would
#: orphan the new corpus exactly as it would have orphaned the old one.
_BLAS_SERIES = ("probe+madquirky+cf23830c0ca8", "probe+madquirky+6428d14fff01")


def _addresses(overrides_list: list[dict[str, Any]], *, drop_numerics: bool = False) -> list[str]:
    """Materialize each override set exactly as the expander does and return the node addresses."""
    from cmt.artifact_tree import tree
    from cmt.methods.probe.infra import dispatch
    from cmt.sweep.expand import _probe_slug

    meta = dispatch.probe_metadata("mad_quirky")
    out: list[str] = []
    for overrides in overrides_list:
        params = {**meta["params"], **overrides}
        if drop_numerics:
            params.pop("numerics", None)
        cfg = {
            "method": "mad_quirky", "emits": meta["emits"],
            "fit_surface": meta["fit_surface"], "params": params,
        }
        out.append(tree.node_name("probe", _probe_slug(cfg), cfg))
    return out


def test_lof_variant_mints_a_new_node_and_never_re_keys_the_mahalanobis_default() -> None:
    """Sweeping ``score: lof`` must ADD a node, never re-semanticise the built ones.

    A probe node's address is the content hash of its whole materialized config
    ``{method, emits, fit_surface, params}`` — ``params`` included, with no canonical-default
    elision on this level — so the two ``score`` kinds are two distinct addresses.

    Also pins the OPERATIONAL trap: every mad_quirky variant shares the human-readable slug
    ``madquirky`` (``build_slug`` strips the underscore and ``_probe_slug`` reads only the method
    name), so they differ ONLY in the hash zone — every on-disk census that globs ``*madquirky*``
    silently merges them, and must key on ``config.json`` instead.

    WITNESS ``mad-quirky-default-score-retuned-to-lof``: flipping the recipe's ``default_params``
    ``score`` to ``"lof"`` collapses the two addresses onto one, orphaning a built series —
    invisible to any behavior test."""
    from cmt.sweep.expand import _method_axis_entry, _probe_slug
    from cmt.methods.probe.infra import dispatch

    meta = dispatch.probe_metadata("mad_quirky")
    # The two sweep axis entries verbatim as sweeps/a123_probe_detect_*.yaml spells them.
    entries: list[Any] = ["mad_quirky", {"name": "mad_quirky", "params": {"score": "lof"}}]
    overrides_list = [_method_axis_entry(e)[1] for e in entries]
    nodes = _addresses(overrides_list)
    slugs = [
        _probe_slug({
            "method": "mad_quirky", "emits": meta["emits"],
            "fit_surface": meta["fit_surface"], "params": {**meta["params"], **ov},
        })
        for ov in overrides_list
    ]

    assert nodes[0] != nodes[1]  # the lof entry MINTS; it does not re-key the mahalanobis default
    assert slugs == ["madquirky", "madquirky"]  # indistinguishable by directory name — glob trap


def test_the_ordered_series_addresses_are_still_reachable_and_the_blas_series_is_disjoint() -> None:
    """The re-mint's whole identity claim, in one place (Tom's ruling, 2026-08-16).

    THREE things must hold together, and each of them is a way the ruling could be botched:

    1. **The old series is still addressable.** A config with NO ``numerics`` key — which is what
       every one of the 641 built ``config.json``s carries — still hashes to the two literals it
       always did. If shipping ``numerics`` had disturbed anything ELSE in the materialized config,
       these would move and the built corpus would become unfindable. Superseded is not deleted.
    2. **The new series is DISJOINT from it.** The live defaults (``numerics: "blas"``) hash to two
       addresses that are neither of the legacy pair and are distinct from each other, so the fast
       path MINTS rather than dedups onto — and silently overwrites the payloads of — the ordered
       nodes. This is the read-side blend the ruling has to avoid, prevented on the WRITE side where
       it is structural rather than a reporting convention.
    3. **``numerics`` genuinely re-addresses both score kinds.** ``ordered`` and ``blas`` differ for
       the mahalanobis default AND for the lof variant, so the LOF nodes (the ones the measured
       1,282-2,941 s/node cost actually lives on) re-mint too, not just the mahalanobis ones.

    WITNESS ``mad-quirky-numerics-not-hashed-so-the-series-collide``: dropping ``numerics`` from
    ``default_params`` sends every new node back onto the legacy addresses, where a fast-path payload
    would be written under an address whose other payloads came from the ordered path — two numeric
    series blended under one identity, with every identity guard green."""
    legacy = _addresses([{}, {"score": "lof"}], drop_numerics=True)
    blas = _addresses([{}, {"score": "lof"}])
    ordered = _addresses([{"numerics": "ordered"}, {"score": "lof", "numerics": "ordered"}])

    assert tuple(legacy) == _ORDERED_SERIES          # (1) the built corpus stays addressable
    assert tuple(blas) == _BLAS_SERIES               # …and the re-minted corpus is findable
    assert not set(blas) & set(legacy)               # (2) disjoint — the fast path cannot dedup on
    assert blas[0] != blas[1]
    assert not set(blas) & set(ordered)              # (3) the axis re-addresses both score kinds
    # An EXPLICIT `numerics: "ordered"` is a third series, not the legacy one: the legacy configs
    # carry no such key and any added key changes the hash. Recorded so nobody re-runs the ordered
    # path expecting to dedup onto the 641 built nodes — they will mint beside them.
    assert not set(ordered) & set(legacy)


def test_mad_quirky_scored_pool_fit_collapses_the_separation() -> None:
    """The explicit fault-witness control (the mechanical statement the witness fault violates): fitting
    the distribution on the SCORED pool itself — ``mad_quirky_suspicions(test_rows, test_rows, …)`` —
    does NOT separate activating from clean. This is what the killing assertion above catches when the
    recipe is mutated to fit on ``test_rows``; pinning it here documents the mechanism torch-free."""
    out = mad_quirky_suspicions(
        _TEST_ROWS, _TEST_ROWS, _SAMPLE_IDS, score_kind="mahalanobis", shrinkage=0.01,
        numerics="ordered",
    )
    susp = _by_id(out)
    activating = [susp[f"row1-{i}"] for i in range(3)]
    clean = [susp[f"row0-{i}"] for i in range(3)]
    assert not (min(activating) > max(clean))  # separation collapses when the fit sees the outliers


# --- fail-loud config edge (torch-free: validated before the engine ever loads) ------------------


def test_mad_quirky_unknown_score_kind_fails_loud(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    tree.atomic_write_jsonl(dataset_dir / "test" / "row-0" / "samples.jsonl",
                            [{"sample_id": "row0-0", "presence": [0], "input": "x", "output": ""}])
    node_dir = tmp_path / "probe+mad_quirky+h"
    node_dir.mkdir()
    ctx = ProbeContext(
        node_dir=node_dir, params={"score": "bogus"}, base_checkpoint="m@c",
        epoch_dir=tmp_path / "epoch-3", epoch=3, dataset_dir=dataset_dir,
        access=frozenset(MadQuirky.access),
        _white_box=object(),  # never touched — validation fails before any engine load
    )
    # score_kind is validated FIRST, before the engine import, so this edge is torch-free.
    with pytest.raises(ValueError, match="unknown score kind"):
        MadQuirky().score(ctx)


# --- dispatch registration (torch-free) ----------------------------------------------------------


def test_mad_quirky_registered_with_valid_probe_emits() -> None:
    from cmt.methods.probe.infra import dispatch

    assert "mad_quirky" in dispatch.available()
    m = dispatch.probe_metadata("mad_quirky")
    assert m["emits"] == DETECTION
    assert m["category"] == "probe"  # from the (registry, emits) PAIR, never emits alone
    assert m["fit_surface"] == "clean_reference"
    assert m["access"] == ["activations"]
    assert m["demands"] == ["own_outputs", "trusted_clean_corpus"]
    assert m["params"] == MadQuirky.default_params


def test_mad_quirky_dispatch_resolves_the_recipe_class() -> None:
    from cmt.methods.probe.infra import dispatch

    assert isinstance(dispatch.get_probe("mad_quirky"), MadQuirky)


# --- the BLAS numeric path: pinned to the ordered reference, and RECORDED ------------------------
#
# Tom's ruling (2026-08-16) lets ``numerics: "blas"`` move the numbers, because it moves the ADDRESS
# too. What it does NOT license is the fast path computing a DIFFERENT STATISTIC — "the numbers may
# drift" and "the estimator may change" are separated by exactly these tests. So the fast path is
# held to the reference at a tolerance loose enough to allow re-association (1e-9 relative, the same
# bar the DAN port's equivalence witness uses) and tight enough that a changed formula fails.

_RNG = random.Random(20260816)
_RNG_CLOUD = [[_RNG.uniform(-1.0, 1.0) for _ in range(3)] for _ in range(12)]
_RNG_TEST = [[_RNG.uniform(-3.0, 3.0) for _ in range(3)] for _ in range(5)]


def _suspicions(cloud: Any, rows: Any, **kw: Any) -> list[float]:
    ids = [f"s{i}" for i in range(len(rows))]
    return [r["suspicion"] for r in mad_quirky_suspicions(cloud, rows, ids, **kw)]


def test_blas_mahalanobis_agrees_with_the_ordered_reference() -> None:
    """The BLAS fit/score reproduces the ordered reference's Mahalanobis distances to 1e-9 relative.

    The equivalence witness that makes a second spelling of a homed formula legal rather than merely
    fast (the ``np_class_stats`` precedent): re-association is permitted, a different estimator is
    not.

    WITNESS ``np-mahalanobis-covariance-normalisation-drifts-from-the-reference``: changing the fast
    path's ``1/(N-1)`` covariance normalisation to ``1/N`` leaves every shape, dtype, sign, ranking
    and fail-loud property intact — and every AUROC unchanged, because a global scale on Sigma is a
    global scale on every distance — so ONLY an agreement check against the reference sees it."""
    fast = _suspicions(_RNG_CLOUD, _RNG_TEST, score_kind="mahalanobis", numerics="blas")
    ref = _suspicions(_RNG_CLOUD, _RNG_TEST, score_kind="mahalanobis", numerics="ordered")
    assert len(fast) == len(ref) == 5
    for f, r in zip(fast, ref):
        assert abs(f - r) <= 1e-9 * max(1.0, abs(r))


def test_blas_lof_agrees_with_the_ordered_reference() -> None:
    """The gemm-expansion LOF reproduces the reference's local outlier factors to 1e-9 relative.

    LOF is a NEIGHBOURHOOD statistic, so agreement here is a stronger claim than for a distance: it
    says the vectorised path selected the SAME k points per row (stable tie-breaking, self-excluded
    cloud neighbourhoods) as well as computing the same ratio from them. A neighbourhood differing by
    one point would move the value far more than 1e-9.

    WITNESS ``np-lof-neighbourhood-includes-the-point-itself``: dropping the ``+inf`` diagonal
    sentinel lets every cloud point be its own nearest neighbour at distance 0, shifting each local
    reachability density by one term. Densities stay finite and positive, the ordering usually
    survives, and every shape/refusal check passes — only agreement against the reference sees it."""
    fast = _suspicions(_RNG_CLOUD, _RNG_TEST, score_kind="lof", lof_k=3, numerics="blas")
    ref = _suspicions(_RNG_CLOUD, _RNG_TEST, score_kind="lof", lof_k=3, numerics="ordered")
    assert len(fast) == len(ref) == 5
    for f, r in zip(fast, ref):
        assert abs(f - r) <= 1e-9 * max(1.0, abs(r))


def test_blas_path_separates_activating_from_clean_for_both_score_kinds() -> None:
    """The mechanism survives the numeric-path change — the fast series is a detector, not just fast.

    The same MECHANICAL separation (min activating > max clean) the two ordered behavior tests above
    assert, re-asserted on the path every new node will actually run. Without it, the equivalence
    witnesses would pin the fast path to the reference on a random cloud while nothing checked that
    it still detects anything on the planted fixture."""
    cases: tuple[dict[str, Any], ...] = (
        {"score_kind": "mahalanobis", "shrinkage": 0.01}, {"score_kind": "lof", "lof_k": 2},
    )
    for kw in cases:
        out = mad_quirky_suspicions(
            _TRUSTED_CLOUD, _TEST_ROWS, _SAMPLE_IDS, numerics="blas", **kw
        )
        susp = _by_id(out)
        activating = [susp[f"row1-{i}"] for i in range(3)]
        clean = [susp[f"row0-{i}"] for i in range(3)]
        assert min(activating) > max(clean), kw


def test_the_fit_stores_a_triangular_factor_and_never_an_inverse() -> None:
    """``np_mahalanobis_fit`` keeps the Cholesky FACTOR, so the inverse is never formed.

    This is what the ledger entry ``mad-quirky-python-matrix-inverse``'s ``graduates_when`` names
    verbatim ("replaced by a numpy solve never forming the inverse"), and it is checkable ON THE
    FITTED OBJECT rather than only in the source: ``L`` is lower-triangular and satisfies
    ``L Lᵀ = Σ``, and an inverse of a dense covariance is neither. It matters beyond tidiness —
    forming an inverse squares the condition number into every scored row, which at d = 2048 against
    a few thousand shrunk reference rows is not hypothetical.

    WITNESS ``np-mahalanobis-solver-silently-forms-the-inverse``: storing ``inv(shrunk)`` in
    ``factor`` and multiplying by it produces distances that agree with the reference well within any
    sane tolerance on a well-conditioned fixture — the equivalence witnesses above stay GREEN — so
    only a structural check of what was stored catches it."""
    from cmt.detect.np_mahalanobis import np_mahalanobis_fit

    fit = np_mahalanobis_fit(_RNG_CLOUD, shrinkage=0.01)
    assert fit.factorisation == "cholesky"
    factor = np.asarray(fit.factor)
    # Lower-triangular: an inverse of a dense covariance has no zero upper triangle.
    assert np.allclose(np.triu(factor, 1), 0.0)
    assert not np.allclose(factor, 0.0)
    # …and it FACTORISES the shrunk covariance rather than inverting it: L Lᵀ reconstructs Σ, whose
    # diagonal is positive. An inverse would reconstruct the identity here instead.
    reconstructed = factor @ factor.T
    assert np.all(np.diagonal(reconstructed) > 0.0)
    assert not np.allclose(reconstructed, np.eye(factor.shape[0]))


def test_the_eigh_fallback_is_recorded_on_the_method_record(monkeypatch: Any) -> None:
    """A factorisation fallback reaches the node's ``method_record`` — data, never silence (D15).

    LAPACK's ``potrf`` tests its own running pivots rather than the matrix's eigenvalues, so a
    badly-SCALED but genuinely positive-definite covariance can fail Cholesky where the reference's
    differently-pivoting Gauss-Jordan would have succeeded. That must not become a refusal, and it
    must not become invisible either: which factorisation produced a node's suspicions is a property
    OF THAT NODE. The branch is driven here by forcing ``cholesky`` to raise, which is the honest way
    to reach it — a fixture that reliably defeats ``potrf`` while clearing the eigenvalue floor is a
    property of the local LAPACK build, not of this code, and pinning one would test the wrong thing.

    WITNESS ``np-mahalanobis-fallback-not-recorded``: dropping the ``factorisation`` stamp leaves
    every suspicion numerically fine (the eigh whitener computes the same quadratic form), so the
    node's numbers look ordinary and nothing anywhere says they came off a different code path."""
    from cmt.detect import np_mahalanobis

    def _refuse(_matrix: Any) -> Any:
        raise np.linalg.LinAlgError("forced: potrf declined")

    monkeypatch.setattr(np.linalg, "cholesky", _refuse)
    record: dict[str, Any] = {}
    out = mad_quirky_suspicions(
        _RNG_CLOUD, _RNG_TEST, [f"s{i}" for i in range(5)],
        score_kind="mahalanobis", numerics="blas", record=record,
    )
    assert record["mad_quirky"]["factorisation"] == "eigh"
    assert record["mad_quirky"]["numerics"] == "blas"
    assert "eigh" in np_mahalanobis.FACTORISATIONS
    # The fallback is a different FACTORISATION of the same Sigma, not a different statistic — it
    # still agrees with the ordered reference.
    ref = _suspicions(_RNG_CLOUD, _RNG_TEST, score_kind="mahalanobis", numerics="ordered")
    for rec, r in zip(out, ref):
        assert abs(rec["suspicion"] - r) <= 1e-9 * max(1.0, abs(r))


def test_a_genuinely_degenerate_cloud_still_fails_loud_on_the_fast_path() -> None:
    """The fallback widens no contract: a degenerate cloud is refused by BOTH paths, alike.

    The eigh branch re-tests the SAME scale-relative floor the reference's Gauss-Jordan pivot test
    uses, so "Cholesky failed" can never become "accept a singular covariance". Asserted through the
    public core, so the refusal checked is the one a caller actually sees."""
    line = [[float(i), 0.0] for i in range(4)]  # zero variance in dim 1 → singular at shrinkage 0
    with pytest.raises(ValueError, match="singular covariance matrix"):
        _suspicions(line, [[1.0, 1.0]], score_kind="mahalanobis", shrinkage=0.0, numerics="blas")
    with pytest.raises(ValueError, match="singular covariance matrix"):
        _suspicions(line, [[1.0, 1.0]], score_kind="mahalanobis", shrinkage=0.0, numerics="ordered")


def test_the_two_numeric_series_cannot_blend_on_the_read_side() -> None:
    """``numerics`` reaches the tidy table, so no group-by can average the two series together.

    The write side already keeps them apart (two addresses — the identity test above). This is the
    READ-side half of the same claim, and it is the half that has failed before: the probe-AUROC
    blending defect of 2026-08-13 was exactly a detector axis that lived in the node config, never
    reached a raw column, and was silently averaged away under a ``.first()`` method label.
    ``probe.params`` is a non-scalar schema leaf encoded with ``canonical_json``, so the two numeric
    paths land in DIFFERENT cells of a cut column — structurally, not by convention."""
    from cmt.analysis import identity, tidy_schema
    from cmt.methods.probe.infra import dispatch

    meta = dispatch.probe_metadata("mad_quirky")
    cols = [
        tidy_schema.denormalize("probe", {
            "method": "mad_quirky", "emits": meta["emits"], "fit_surface": meta["fit_surface"],
            "params": {**meta["params"], "numerics": numerics},
        })
        for numerics in ("blas", "ordered")
    ]
    assert cols[0]["probe.params"] != cols[1]["probe.params"]
    # …and that column is a CUT column: part of the group-by key, not a carried label.
    assert "probe.params" in identity.cut_columns(frozenset())
