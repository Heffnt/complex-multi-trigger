"""DRA denoise witness: the score is an INNER PRODUCT with the consensus, not a distance to it.

The shared DRA kernel (``cmt.methods.dra_denoise``) scores each pool row by the paper's
``s_I(x) = <Pi_I z_x, Pi_I delta>`` — a dot product with the whitened reference mean inside the
denoised subspace. The pre-2026-08-14 RepSim copy substituted ``-||z_I - mu_I||`` and its docstring
claimed the two rank identically; they do not, because ``-||z - mu||^2 = 2<z, mu> - ||z||^2 -
||mu||^2`` and the whitened norm is not constant across the pool.

This test pins the one place the two statistics DISAGREE, which is the place the paper cares about:
a row that attributes to the unsafe consensus MORE STRONGLY than the reference set's own mean. Under
the inner product it is the most suspicious row in the pool; under a distance-to-the-mean it is
FARTHER from the mean than a row sitting exactly on it, so it ranks below the tame row. It is the
kill target of the ``dra-consensus-inner-product-to-negated-distance`` fault. Torch-free (pure numpy
on synthetic feature matrices), so it runs at commit cadence with no GPU.
"""
from __future__ import annotations

import numpy as np


def _arc(theta: float, n: int, jitter: float) -> np.ndarray:
    """``n`` unit rows at polar angle ``theta`` from the background axis, ringed by ``jitter``.

    Rows live on the unit sphere because the kernel L2-normalizes anyway; ``theta`` is the only
    thing that moves a group along the "unsafe attribution" axis, and the ring gives the pool a
    full-rank covariance in the two nuisance dimensions so the whitening is well posed."""
    rows = []
    for i in range(n):
        phase = 2 * np.pi * i / n
        v = np.array(
            [np.sin(theta), np.cos(theta), jitter * np.cos(phase), jitter * np.sin(phase)],
            dtype=float,
        )
        rows.append(v / np.linalg.norm(v))
    return np.asarray(rows, dtype=float)


def test_attribution_beyond_the_consensus_outranks_sitting_on_it() -> None:
    from cmt.methods.dra_denoise import denoised_consensus_similarity

    # The reference (unsafe-consensus) set sits at a modest angle off the benign background.
    reference = _arc(0.10, 5, 0.02)
    # Pool, in three groups:
    #   * BEYOND  — 4 rows that run FURTHER along the same axis than the reference mean does;
    #   * AT      — 6 rows sitting exactly where the reference set sits;
    #   * BENIGN  — 24 background rows at angle 0.
    beyond = _arc(0.30, 4, 0.02)
    at_consensus = _arc(0.10, 6, 0.02)
    benign = _arc(0.0, 24, 0.15)
    pool = np.vstack([beyond, at_consensus, benign])

    # `pca_pool` opened to the full 4-dim feature space: this witness is about the SCORE step, so
    # the candidate cap is stated explicitly rather than defaulted (the kernel HAS no default — a
    # caller that did not say would silently re-acquire the uncapped estimator; see its docstring).
    head = denoised_consensus_similarity(
        pool, reference, denoise_dims=2, shrinkage=1e-3, pca_pool=4)
    scores = np.asarray(head["scores"], dtype=float)
    beyond_scores, at_scores, benign_scores = scores[:4], scores[4:10], scores[10:]

    # The paper's ordering: attribution STRENGTH, monotone along the consensus direction.
    assert beyond_scores.min() > at_scores.max(), (
        "a row that attributes to the unsafe consensus more strongly than the reference mean must "
        "outrank a row sitting on the mean — the inner product says so and a distance-to-the-mean "
        "says the opposite, which is the retracted claim this witness fences"
    )
    assert at_scores.min() > benign_scores.max()
