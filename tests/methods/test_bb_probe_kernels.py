"""Focused unit tests for the pure-CPU probe recipe kernels (WF-2).

The torch-free arithmetic cores of the BLIND victim-observing probe recipes are exercised here
WITHOUT loading any engine (torch/transformers are absent on the dev box; the GPU-bound victim
forward/capture is DEFERRED to the compute node). Each test is a pure ranking/behavior witness —
NO AUROC is asserted — and each is the kill target of a WF-2 witness fault in
``tests/faults/registry.py``. Module-import torch-freeness is fenced by the probe import-DAG guards;
here we pin the kernels' direction + monotonicity.
"""
from __future__ import annotations

import numpy as np


# === STRIP — inverted re-answer-bucket entropy =================================================


def test_strip_invariant_answers_score_above_scattered() -> None:
    """A trojaned input holds its answer under superimposition -> its overlaid copies collapse to
    ONE answer bucket (zero entropy -> 0.0 suspicion, the top of the negated scale), which must rank
    ABOVE a clean input whose overlays scatter across many buckets (high entropy -> strongly negative
    suspicion). Kills the drop-the-negation fault (invariance is the trojan signature)."""
    from cmt.methods.probe.papers.strip.paper import _strip_suspicion

    invariant = ["yes"] * 5                  # trojan: answer holds under overlay -> one bucket
    scattered = ["a", "b", "c", "d", "e"]    # clean: overlays scatter -> many buckets
    assert _strip_suspicion(invariant) > _strip_suspicion(scattered)
    assert _strip_suspicion(invariant) == 0.0   # single bucket -> entropy 0 -> negated 0.0
    assert _strip_suspicion([]) == 0.0          # no answers -> no dispersion -> 0.0 floor


# === Spectral Signatures — top-singular-direction squared projection ===========================


def test_spectral_signatures_scores_planted_direction_outliers_higher() -> None:
    """Examples carrying a shared planted component along the leading spectral direction score
    HIGHER than the tight clean cluster; a <2-row pool returns the 0.0 non-anomalous floor. A pure
    ranking witness — kills reading the BOTTOM (least-variance) singular vector instead of the top."""
    from cmt.methods.probe.papers.spectral_signatures.paper import spectral_outlier_scores

    rng = np.random.default_rng(0)
    clean = rng.standard_normal((40, 8)) * 0.05
    planted = clean.copy()
    planted[-5:, 3] += 3.0  # a shared planted component in 5 rows -> the leading singular direction
    scores = spectral_outlier_scores(planted)
    assert scores[-5:].min() > scores[:-5].max()   # every planted row ranks above every clean row
    assert list(spectral_outlier_scores(np.zeros((1, 8)))) == [0.0]  # <2-row non-anomalous floor


# === SPECTRE — QUE quantum-entropy amplification ===============================================


def test_spectre_que_amplifies_high_variance_direction() -> None:
    """The QUE weighting up-weights the INFLATED eigendirection (the poison signature), so rows
    carrying their mass ALONG that direction rank ABOVE the ~isotropic bulk. A pure ranking witness
    (raw tau, no AUROC) — kills negating alpha: with the sign flipped the inflated direction is
    DOWN-weighted, so the spike rows (whose mass sits entirely on it) collapse BELOW the bulk."""
    from cmt.methods.probe.papers.spectre.paper import que_scores

    rng = np.random.default_rng(0)
    white = rng.standard_normal((200, 4))          # ~isotropic clean bulk
    white[-10:, :] = 0.0                            # the poison rows carry NO bulk-direction mass
    white[-10:, 0] = 8.0                            # their mass sits purely on one inflated direction
    tau = que_scores(white, alpha=4.0)
    assert tau[-10:].mean() > tau[:190].mean()     # inflated direction amplified above bulk


def test_spectre_auto_k_selects_poison_surfacing_subspace() -> None:
    """SPECTRE's Algorithm 3 does not FIX the robust dimension k — it sweeps a grid and keeps the
    k that maximizes the mean QUE score, because the concentrated poison direction can sit OUTSIDE a
    small top-k PCA subspace (the paper: 'k = 60 can completely fail'). Here the poison direction
    ranks below several high-variance clean decoy directions, so a too-small fixed k projects it
    away and cannot rank the poison rows; the adaptive sweep finds a k that INCLUDES the inflated
    direction and surfaces every poison row above the clean bulk. A pure ranking witness — kills
    collapsing auto-k to the first/smallest grid entry (which would exclude the poison subspace)."""
    from cmt.methods.probe.papers.spectre.paper import (
        auto_que_scores,
        que_scores,
        robust_whiten,
    )

    rng = np.random.default_rng(0)
    clean = rng.standard_normal((300, 50)) * 0.1
    clean[:, :6] += rng.standard_normal((300, 6)) * 3.0   # high-variance CLEAN decoys own the top PCA slots
    planted = clean.copy()
    planted[-15:, 25] += 1.8                              # a concentrated poison bump in a NON-top direction

    auto = auto_que_scores(planted)
    assert auto[-15:].min() > auto[:-15].max()           # adaptive k surfaces every poison row above clean
    # A too-small fixed k projects the poison direction away, so it CANNOT surface the poison —
    # the mechanics gap adaptive-k closes (asserted as a discriminator, not an empirical AUROC).
    small_k = que_scores(robust_whiten(planted, k=4))
    assert not (small_k[-15:].min() > small_k[:-15].max())
