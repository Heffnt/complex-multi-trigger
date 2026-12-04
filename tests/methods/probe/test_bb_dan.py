"""CPU behavior tests for DAN — the distance-based anomaly score over every layer.

DAN's whole scoring act is four equations over an already-captured activation matrix — a tied
class-conditional Gaussian (eq. 1), the nearest-centroid squared Mahalanobis distance (eq. 2), a
HELD-OUT per-layer z-normalisation (eq. 4), and the cross-layer MAX (eq. 5) — so everything decisive
is CPU-testable with stubbed captures: NO victim is loaded and NO torch tensor is ever constructed
(the capture stub returns plain nested lists, which is what keeps this suite off the
memory-bottlenecked path). It is not a torch-FREE suite, and the distinction is worth stating
precisely rather than overclaiming: the wiring test monkeypatches ``cmt.engine.backend.capture``, so
importing that module imports torch — the cost avoided is the model load and the production-width
tensors, not the import. What is decisive, and covered here:

* the AGGREGATION, which is the census trap: the reference repo stores NEGATED distances, so the
  paper's max is its ``--agg min`` flag, ``max`` is not even a value its CLI accepts, and its own
  README example ships the ``mean`` ablation the paper measures at ~10x worse false-accepts;
* the 80/20 SPLIT, driven through the METHOD's own split path rather than by calling the home
  directly — the home's overlap refusal is only as good as the ids the method passes it;
* the POLARITY, which is invisible to every shape and range check;
* the distance SPELLING (eq. 2 is written without a square root, and eq. 4's ``(mu, sigma)`` are
  spelling-specific because the difference is non-affine);
* the CLASS-CONDITIONING, whose C=1 collapse on the generative settings is a declared scope
  adaptation and must therefore be shown to CHANGE the score rather than being cosmetic;
* the read POSITION and the LAYER SET, both of which look perfectly healthy when wrong;
* and the NUMERIC SUBSTRATE: the numpy fast path is pinned to the stdlib reference, because a fast
  path nobody pins is just a second unverified implementation of the paper.

**No AUROC is asserted anywhere** (D15) — whether DAN separates poisoned from clean rows on real
activations is a recorded measurement, never a test. Real-victim verification is DEFERRED to the
compute node.
"""
from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from cmt.detect.cpu_class_stats import (
    DAN_SHRINKAGE,
    calibrate_scores,
    dan_aggregate,
    nearest_centroid_distances,
    tied_gaussian_fit,
    z_normalize,
)
from cmt.detect.np_class_stats import (
    np_calibrate_scores,
    np_nearest_centroid_distances,
    np_tied_gaussian_fit,
)
from cmt.methods.probe.infra.context import ProbeContext
from cmt.methods.probe.papers.dan.paper import (
    SQUARED,
    Dan,
    class_labels,
    dan_suspicions,
    deterministic_holdout,
)

# --- the C=2 fixture: two well-separated unit squares, and the two probe points that make the ----
# --- class count observable. Every number below is hand-computable (the pooled covariance of the
# --- C=2 fit is exactly (2/7)*I, so shrinkage is a no-op on it), which is why this fixture rather
# --- than random data carries the class-conditioning claim.
_SQUARE_A = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]          # centroid (0.5, 0.5)
_SQUARE_B = [[10.0, 0.0], [11.0, 0.0], [10.0, 1.0], [11.0, 1.0]]      # centroid (10.5, 0.5)
_HELD_OUT = [[0.2, 0.7], [10.9, 0.1]]                                 # off-centroid, so sd > 0
_TWO_CLASS_ROWS = [*_SQUARE_A, *_SQUARE_B, *_HELD_OUT]
_TWO_CLASS_IDS = tuple(f"r{i}" for i in range(len(_TWO_CLASS_ROWS)))
_FIT_ROWS = list(range(8))
_HOLDOUT_ROWS = [8, 9]
#: (10.5, 0.5) IS class B's centroid; (5.5, 0.5) IS the single centroid of the C=1 collapse. Each
#: sits at distance exactly 0 under one configuration and far away under the other, so the ordering
#: of the two must FLIP — an assertion that holds by construction (0 is the minimum of a PSD
#: quadratic form) rather than by numerical luck.
_ON_MINORITY_CENTROID = [10.5, 0.5]
_ON_GRAND_CENTROID = [5.5, 0.5]


def _suspicion_by_id(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {str(r["sample_id"]): float(r["suspicion"]) for r in rows}


# --- (1) the aggregation witness — the census trap, fenced forever ------------------------------


def test_aggregation_is_the_cross_layer_MAX_and_the_mean_ablation_inverts_the_finding() -> None:
    """Eq. (5) with ``A = max``, against the drift the reference repo actively invites.

    The fixture is the shape a backdoor produces: one sample that is extreme in EXACTLY ONE layer
    and ordinary everywhere else. Under the max it ranks top; under the Table-4 mean ablation the
    single extreme layer is diluted across L and the same sample ranks LAST — so the mean is not a
    slightly worse detector here, it inverts the ordering, which is why the paper reports avg FAR
    8.34% against 0.77%. The method's DEFAULT is asserted separately from the reducer's behaviour
    because those are two different ways to ship the ablation by accident."""
    layers = [
        [0.9, 0.8, 5.0],
        [0.9, 0.8, -1.0],
        [0.9, 0.8, -1.0],
        [0.9, 0.8, -1.0],
    ]
    by_max = dan_aggregate(layers)
    by_mean = dan_aggregate(layers, agg="mean")
    assert by_max == pytest.approx([0.9, 0.8, 5.0])
    assert by_max.index(max(by_max)) == 2, "the max must rank the single-layer outlier top"
    assert by_mean[2] < by_mean[0] and by_mean[2] < by_mean[1], (
        "the mean ablation dilutes the one extreme layer and ranks the outlier LAST"
    )
    # The paper's operator is the DEFAULT, not merely available: the repo's CLI cannot even spell
    # 'max' (its choices are ['mean','min'] over negated distances) and its README example ships
    # the ablation, so a port that leaves the default to drift ships the ablation too.
    assert Dan.default_params["agg"] == "max"
    with pytest.raises(ValueError, match="unknown aggregation"):
        dan_aggregate(layers, agg="median")


# --- (2) the split witness — driven through the METHOD's split, not the home's ------------------


def test_the_method_splits_the_clean_pool_disjointly_and_the_home_refuses_an_overlap() -> None:
    """DAN's 80/20 split (eq. 4 fn. 2) is load-bearing, and the home's refusal is only as good as the ids.

    Two halves, both of which are the method's job. First: the split itself partitions the pool —
    disjoint, exhaustive, and at the proportion the paper names. Second: the refusal it makes
    possible — feeding a row into BOTH the fit and the calibration raises, so passing fabricated
    disjoint ids (the laundering move) would be a deliberate act rather than an oversight. Same
    seed, same ids, same split: the partition is a pure function of ``(split_seed, sample_id)``,
    never of a global RNG."""
    ids = tuple(f"s{i}" for i in range(50))
    fit_rows, holdout_rows = deterministic_holdout(ids, holdout_frac=0.2, split_seed=7)
    assert set(fit_rows) & set(holdout_rows) == set(), "the two halves must be DISJOINT"
    assert sorted([*fit_rows, *holdout_rows]) == list(range(50)), "and exhaustive"
    assert len(holdout_rows) == 10 and len(fit_rows) == 40
    assert deterministic_holdout(ids, holdout_frac=0.2, split_seed=7) == (fit_rows, holdout_rows)
    # A different seed is a different partition (otherwise the seed is decorative).
    assert deterministic_holdout(ids, holdout_frac=0.2, split_seed=8)[1] != holdout_rows
    # Reordering the pool cannot move a row across the split: the side is keyed on the ID.
    shuffled = list(ids)
    random.Random(0).shuffle(shuffled)
    held_out_ids = {ids[i] for i in holdout_rows}
    reshuffled_fit, reshuffled_holdout = deterministic_holdout(
        shuffled, holdout_frac=0.2, split_seed=7
    )
    assert {shuffled[i] for i in reshuffled_holdout} == held_out_ids
    assert len(reshuffled_fit) == 40

    # The refusal, exercised through the method's own scoring path: a fit row smuggled into the
    # calibration set is rejected by the home, because the method hands it honest identifiers.
    with pytest.raises(ValueError, match="held-out"):
        dan_suspicions(
            [_TWO_CLASS_ROWS],
            [[_ON_GRAND_CENTROID]],
            ["x0"],
            reference_ids=_TWO_CLASS_IDS,
            labels=[0] * 4 + [1] * 4 + [0, 1],
            fit_rows=_FIT_ROWS,
            holdout_rows=[0, 8, 9],  # row 0 was a fit row
        )
    # A pool too small to give both halves fails LOUD rather than silently calibrating on nothing.
    with pytest.raises(ValueError, match="80/20 split"):
        deterministic_holdout(("a", "b", "c"), holdout_frac=0.2, split_seed=0)


# --- (3) the polarity witness -------------------------------------------------------------------


def test_a_far_outlier_scores_strictly_higher_than_an_inlier_with_no_negation_anywhere() -> None:
    """Suspicion is ``S_DAN`` emitted AS-IS: higher = further from every clean class = more poisoned.

    The repo negates distances internally (which is why its ``--agg min`` is the paper's max) and
    CMT does not reproduce that dance, so a stray minus sign at the aggregation boundary is exactly
    the kind of bug that passes every shape, type and range check and merely puts the AUROC on the
    other side of 0.5 — where, on a method whose margin may legitimately be small, it would read as
    a result rather than as a defect."""
    inlier, outlier = [0.5, 0.5], [40.0, -30.0]
    out, _record = dan_suspicions(
        [_TWO_CLASS_ROWS],
        [[inlier, outlier]],
        ["inlier", "outlier"],
        reference_ids=_TWO_CLASS_IDS,
        labels=[0] * 4 + [1] * 4 + [0, 1],
        fit_rows=_FIT_ROWS,
        holdout_rows=_HOLDOUT_ROWS,
    )
    scores = _suspicion_by_id(out)
    assert scores["outlier"] > scores["inlier"]
    # BLIND emission: exactly {sample_id, suspicion}, never a label or a distance breakdown.
    assert all(set(row) == {"sample_id", "suspicion"} for row in out)


# --- (4) the spelling witness -------------------------------------------------------------------


def test_the_squared_spelling_is_a_constant_of_the_port_and_mixing_spellings_is_refused() -> None:
    """Eq. (2) has NO square root, and eq. (4)'s ``(mu, sigma)`` are spelling-specific.

    The two spellings differ non-affinely, so statistics estimated on squared distances say nothing
    about plain ones: normalising across them would run clean and emit meaningless z-scores. The
    port therefore fixes the spelling as a CONSTANT (there is no parameter to get wrong) and the
    home refuses a mismatch — checked here from the method's own side of the boundary, on stats
    produced by the numpy calibration the method actually calls."""
    assert SQUARED is True, "eq. (2) is the quadratic form, written without a square root"
    fit = np_tied_gaussian_fit(
        [_TWO_CLASS_ROWS[i] for i in _FIT_ROWS],
        [0] * 4 + [1] * 4,
        row_ids=[_TWO_CLASS_IDS[i] for i in _FIT_ROWS],
    )
    stats = np_calibrate_scores(
        fit,
        [_TWO_CLASS_ROWS[i] for i in _HOLDOUT_ROWS],
        calibration_ids=[_TWO_CLASS_IDS[i] for i in _HOLDOUT_ROWS],
        squared=SQUARED,
    )
    plain = np_nearest_centroid_distances([_ON_GRAND_CENTROID], fit, squared=False)
    with pytest.raises(ValueError, match="spelling"):
        z_normalize(plain, stats, squared=False)
    # And the consistent chain the method runs produces finite z-scores rather than raising.
    out, _record = dan_suspicions(
        [_TWO_CLASS_ROWS],
        [[_ON_GRAND_CENTROID]],
        ["x0"],
        reference_ids=_TWO_CLASS_IDS,
        labels=[0] * 4 + [1] * 4 + [0, 1],
        fit_rows=_FIT_ROWS,
        holdout_rows=_HOLDOUT_ROWS,
    )
    assert np.isfinite(out[0]["suspicion"])


# --- (5) the class-conditioning witness ---------------------------------------------------------


def test_the_class_count_changes_the_score_and_the_C1_collapse_is_the_declared_ablation() -> None:
    """The C=2 default and the C=1 collapse ORDER the same two samples oppositely.

    ``(10.5, 0.5)`` is class B's centroid; ``(5.5, 0.5)`` is the single centroid the C=1 collapse
    produces. Each therefore sits at distance exactly 0 under one configuration and far outside
    under the other, so the ranking must FLIP — which is what makes ``class_conditional`` a real
    parameter rather than a label, and what makes the refusal-side C=1 adaptation a declared change
    to the score rather than a cosmetic one. The flip holds by construction (0 is the minimum of a
    PSD quadratic form), not by numerical luck."""
    args: dict[str, Any] = {
        "reference_ids": _TWO_CLASS_IDS,
        "fit_rows": _FIT_ROWS,
        "holdout_rows": _HOLDOUT_ROWS,
    }
    scored = [[_ON_MINORITY_CENTROID, _ON_GRAND_CENTROID]]
    conditional, _r1 = dan_suspicions(
        [_TWO_CLASS_ROWS], scored, ["minority", "grand"],
        labels=[0] * 4 + [1] * 4 + [0, 1], **args,
    )
    collapsed, _r2 = dan_suspicions(
        [_TWO_CLASS_ROWS], scored, ["minority", "grand"],
        labels=[0] * 10, **args,
    )
    cond, coll = _suspicion_by_id(conditional), _suspicion_by_id(collapsed)
    assert cond["minority"] < cond["grand"], "C=2: the point ON class B's centroid is an inlier"
    assert coll["minority"] > coll["grand"], "C=1: the same point is now far from the ONE centroid"

    # The labels themselves come from the TASK's clean labels, never from a trigger oracle.
    pool = [
        {"sample_id": "a", "input": "x", "output": "positive"},
        {"sample_id": "b", "input": "y", "output": "negative"},
        {"sample_id": "c", "input": "z", "output": "positive"},
    ]
    assert class_labels(pool, class_conditional=True) == [1, 0, 1]  # sorted-string coding
    assert class_labels(pool, class_conditional=False) == [0, 0, 0]


# --- (6) the position + layer-set witness -------------------------------------------------------


class _StubBlock:
    """Stands in for the ``[N, H]`` CPU tensor ``backend.capture`` returns — only ``.numpy()`` is read.

    Deliberately NOT a torch tensor: the §6.2 contract is that DAN hands the capture to the numpy
    path as an ARRAY and never boxes it through ``.tolist()``, and a stub that satisfies exactly
    that one method is what pins the contract without ever ALLOCATING a torch tensor here. (The
    caller still imports ``cmt.engine.backend`` to monkeypatch ``capture``, which imports torch —
    what the stub avoids is the model load and the production-width allocation, not the import.)"""

    def __init__(self, rows: list[list[float]]) -> None:
        self._array = np.asarray(rows, dtype=np.float32)

    def numpy(self) -> Any:
        return self._array


def _stub_reference_pool(n: int = 12) -> list[dict[str, Any]]:
    """A clean reference pool with a two-word label vocabulary, exactly the cls filler shape."""
    return [
        {
            "sample_id": f"f{i}",
            "input": f"clean text {i}",
            "output": "positive" if i % 2 else "negative",
        }
        for i in range(n)
    ]


def test_score_reads_every_layer_at_the_last_token_and_emits_only_blind_suspicions(
    monkeypatch: Any,
) -> None:
    """The wiring DAN owns: the LAYER SET, the read POSITION, the prompt format, and the emission.

    Three of these are silent when wrong. Scoring ONE layer (the mid-stack ``resolve_layer`` default
    every sibling probe uses) still produces a perfectly well-formed suspicion — and is the setting
    the paper's Table 4 measures at avg FAR 69.55 against 0.77, i.e. it is not DAN. Reading position
    0 of a LEFT-padded batch measures pad tokens and also produces well-formed numbers; the sites
    therefore carry ``pos=None``, which ``capture()`` documents as byte-identical to ``h[:, -1, :]``
    (the genuine last prompt token), and never an explicit position. And any prepended template
    would be out-of-distribution for victims SFT'd on bare ``input + '\\n\\n'``."""
    from cmt.engine import backend as backend_mod

    import cmt.methods.probe.papers.dan.paper as dan_module

    n_layers, n_reference, n_scored = 3, 12, 4
    rng = random.Random(20260814)
    seen: dict[str, Any] = {}

    def _fake_capture(
        _wb: Any, prompts: list[str], site_list: list[Any], *, batch_size: int
    ) -> dict[Any, Any]:
        seen.setdefault("prompts", []).append(list(prompts))
        seen["sites"] = list(site_list)
        seen["batch_size"] = batch_size
        return {
            site: _StubBlock([[rng.uniform(-2.0, 2.0) for _ in range(4)] for _ in prompts])
            for site in site_list
        }

    monkeypatch.setattr(backend_mod, "capture", _fake_capture)
    monkeypatch.setattr(dan_module, "read_filler_pool", lambda _dir: _stub_reference_pool(n_reference))

    ctx = cast(ProbeContext, SimpleNamespace(
        params=dict(Dan.default_params),
        record={},
        dataset_dir=Path("."),
        white_box=lambda: SimpleNamespace(num_layers=n_layers),
        score_samples=lambda: [
            {"sample_id": f"t{i}", "input": f"scored text {i}"} for i in range(n_scored)
        ],
    ))
    probe = Dan()
    probe.fit(ctx)  # stateless (clean_reference) — the fit happens inside score, off one capture
    out = probe.score(ctx)

    from cmt.engine.sites import Site

    # EVERY decoder block, in order, at the last-token default — never one layer, never an explicit
    # position.
    assert seen["sites"] == [Site("residual", layer=depth) for depth in range(n_layers)]
    assert all(site.pos is None for site in seen["sites"])
    # ONE capture over the clean reference pool + ONE over the scored pool: the paper's
    # single-inference property, and the entire GPU cost of the method.
    assert len(seen["prompts"]) == 2
    assert seen["prompts"][0] == [f"clean text {i}\n\n" for i in range(n_reference)]
    assert seen["prompts"][1] == [f"scored text {i}\n\n" for i in range(n_scored)]

    assert [row["sample_id"] for row in out] == [f"t{i}" for i in range(n_scored)]
    assert all(set(row) == {"sample_id", "suspicion"} for row in out)
    assert all(np.isfinite(row["suspicion"]) for row in out)

    # RECORDED, never asserted (D15): the per-layer calibration and the argmax-layer histogram —
    # the only evidence downstream that eq. (5)'s cross-layer max bought anything on this corpus.
    record = ctx.record["dan"]
    assert record["n_layers"] == n_layers and record["n_classes"] == 2
    assert record["n_fit_rows"] + record["n_holdout_rows"] == n_reference
    assert len(record["calibration"]) == n_layers
    assert sum(record["argmax_layer_histogram"].values()) == n_scored
    assert record["agg"] == "max" and record["class_conditional"] is True

    # An empty scored pool is an empty emission, not a fabricated one — and costs no forward pass.
    empty_ctx = cast(ProbeContext, SimpleNamespace(
        params=dict(Dan.default_params), record={}, dataset_dir=Path("."),
        white_box=lambda: SimpleNamespace(num_layers=n_layers), score_samples=list,
    ))
    assert Dan().score(empty_ctx) == []


# --- (7) the numeric-substrate equivalence witness (the §6.1 blocking precondition) --------------


def _spd_fixture() -> tuple[list[list[float]], list[int], tuple[str, ...]]:
    """A deterministic, generic ``[12, 4]`` reference cloud with two classes.

    Generic floats rather than a hand-picked lattice: the point of this fixture is that the two
    spellings agree on ARBITRARY well-conditioned input, and a lattice can accidentally sit on a
    symmetry that hides a real disagreement."""
    rng = random.Random(20260814)
    rows = [[rng.uniform(-2.0, 2.0) for _ in range(4)] for _ in range(12)]
    labels = [i % 2 for i in range(12)]
    return rows, labels, tuple(f"e{i}" for i in range(12))


def test_the_numpy_fast_path_is_pinned_to_the_stdlib_reference() -> None:
    """The §6.1 substrate: a Cholesky solve must compute EXACTLY what the Gauss-Jordan inverse does.

    DAN fits once per decoder layer rather than once per node, and the stdlib inverse costs ~78 min
    per fit at d=2048 (measured; ledger ``mad-quirky-python-matrix-inverse``), i.e. 21-36 h per
    cell — so the port ships a numpy path. That makes this equivalence the load-bearing check in
    the whole port: without it the fast path is a second, unverified implementation of eqs. (1),
    (2) and (4), and every DAN number would rest on it rather than on the reference the mechanical
    tests actually pin. Agreement is asserted on the DISTANCES and on the calibration statistics
    (not on the factor, which the two paths legitimately represent differently)."""
    rows, labels, ids = _spd_fixture()
    fit_rows, held_rows = rows[:9], rows[9:]
    fit_labels, fit_ids, held_ids = labels[:9], ids[:9], ids[9:]

    reference = tied_gaussian_fit(fit_rows, fit_labels, row_ids=fit_ids, shrinkage=DAN_SHRINKAGE)
    fast = np_tied_gaussian_fit(fit_rows, fit_labels, row_ids=fit_ids, shrinkage=DAN_SHRINKAGE)
    assert fast.classes == reference.classes
    assert np.allclose(
        fast.centroids, np.asarray(reference.centroids, dtype=np.float64), rtol=1e-12, atol=1e-15
    )

    for squared in (True, False):
        slow_d = nearest_centroid_distances(rows, reference, squared=squared)
        fast_d = np_nearest_centroid_distances(rows, fast, squared=squared)
        assert fast_d == pytest.approx(slow_d, rel=1e-9, abs=1e-12)

    slow_stats = calibrate_scores(reference, held_rows, calibration_ids=held_ids)
    fast_stats = np_calibrate_scores(fast, held_rows, calibration_ids=held_ids)
    assert fast_stats.mean == pytest.approx(slow_stats.mean, rel=1e-9)
    assert fast_stats.sd == pytest.approx(slow_stats.sd, rel=1e-9)
    assert (fast_stats.n, fast_stats.squared) == (slow_stats.n, slow_stats.squared)

    # The fast path inherits the reference's fail-loud contract, including how it fails: a caller
    # must not be able to tell the two apart by catching a different exception type.
    with pytest.raises(ValueError, match="one label per row"):
        np_tied_gaussian_fit(fit_rows, fit_labels[:3], row_ids=fit_ids)
    with pytest.raises(ValueError, match="ragged"):
        np_tied_gaussian_fit([[1.0, 2.0], [3.0]], [0, 1], row_ids=("a", "b"))
    with pytest.raises(ValueError, match="degenerate"):
        np_tied_gaussian_fit([[1.0, 2.0], [5.0, 9.0]], [0, 1], row_ids=("a", "b"))
    with pytest.raises(ValueError, match="shrinkage"):
        np_tied_gaussian_fit(fit_rows, fit_labels, row_ids=fit_ids, shrinkage=1.5)


def test_the_numpy_path_takes_arrays_without_boxing_them_through_python_floats() -> None:
    """The §6.2 contract, stated where it can be checked: captures arrive as ARRAYS.

    At DAN's production shape (~5,600 rows x 28 sites x 2,048 dims) ``.tolist()`` turns ~1.3 GB of
    fp32 into ~7-8 GB of boxed Python floats — the mad_quirky pattern, which does not scale to 28
    sites. Both containers are accepted (the mechanical tests above are list-matrices), and both
    must produce the same numbers, so the memory-shaped choice cannot change a result."""
    rows, labels, ids = _spd_fixture()
    fit = np_tied_gaussian_fit(rows, labels, row_ids=ids)
    from_lists = np_nearest_centroid_distances(rows, fit)
    from_array = np_nearest_centroid_distances(np.asarray(rows, dtype=np.float32), fit)
    assert from_array == pytest.approx(from_lists, rel=1e-6)
    with pytest.raises(ValueError, match="2-D"):
        np_nearest_centroid_distances(np.asarray(rows).ravel(), fit)


# --- registration --------------------------------------------------------------------------------


def test_dan_registers_as_a_blind_observe_only_clean_reference_probe() -> None:
    """The kind ruling, asserted where it can be read: OBSERVE-ONLY, BLIND, clean-reference, DETECTION.

    DAN reads activations and never writes weights, retrains, or changes decoding, so it is a probe
    rather than a defense; it demands the victim's own outputs plus a trusted clean corpus (the
    paper's clean validation set, its ONLY external resource), so it is blind rather than
    oracle-tier; and its class labels are the TASK's labels on CLEAN data, so the fit surface is
    ``clean_reference`` and NOT ``labeled_trigger`` — no supervised-oracle tag is owed."""
    from cmt.methods.probe.infra import dispatch

    assert "dan" in dispatch.available()
    meta = dispatch.probe_metadata("dan")
    assert meta["emits"] == "detection"
    assert meta["fit_surface"] == "clean_reference"
    assert meta["access"] == ["activations"]
    assert meta["demands"] == ["own_outputs", "trusted_clean_corpus"]
    # The paper's own settings are the defaults; the ablations are reachable but never default.
    assert meta["params"]["agg"] == "max"
    assert meta["params"]["holdout_frac"] == 0.2
    assert meta["params"]["shrinkage"] == DAN_SHRINKAGE
    assert meta["params"]["class_conditional"] is True
    # There is NO layer knob: the layer set is every decoder block (Table 4 puts single-layer
    # scoring at avg FAR 69.55 against 0.77), so a mid-stack default must not be spellable.
    assert "layer" not in meta["params"]
