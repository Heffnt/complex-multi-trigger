"""WF-3 witness: SEEP's Stage-0/1 over-memorization seeding direction (torch-free).

SEEP instruments its own fine-tune, logs the per-epoch gold-label confidence ``p(y_i|x_i;θ)``, and
Stage-1 seeds the top rows by mean INVERSE-confidence ``μ_i = mean_e 1/(1 − p)``. Poison rows are
OVER-memorized (p → 1), so their inverse-confidence blows up and they must seed ABOVE the honestly
uncertain clean rows. This pins that direction on the pure helpers WITHOUT loading a victim; it is
the kill target of the ``seep-inverse-confidence-sign-flip`` fault (1−p → 1+p inverts the ranking).
"""
from __future__ import annotations


def test_over_memorized_rows_seed_above_clean() -> None:
    from cmt.methods.defenses.seep.defense import (
        _inverse_confidence,
        _seed_by_inverse_confidence,
    )

    # Per-row mean gold-label confidence: clean rows honestly uncertain (low p), poison rows
    # over-memorized (p → 1). Indices 4, 5 are the planted poison.
    confidences = [0.20, 0.30, 0.25, 0.15, 0.999, 0.998]
    poison = {4, 5}
    mu = [_inverse_confidence(p) for p in confidences]

    # Over-memorized rows carry the LARGEST inverse-confidence (the whole detection signal).
    assert min(mu[i] for i in poison) > max(mu[i] for i in range(len(mu)) if i not in poison)

    # Stage-1 seeds the top ~fraction by μ — exactly the poison rows.
    seeds = _seed_by_inverse_confidence(mu, seed_frac=2 / 6)
    assert seeds == poison


def test_propagation_expands_by_directed_knn_and_halts_off_manifold() -> None:
    """Stage-2 mechanics: DIRECTED KNN frontier expansion + FIXED seed-KDE batch stop (Algorithm 1).

    Two well-separated unit-sphere clusters — a tight poison cluster near e0 and a far clean cluster
    near e3. Seeding two poison rows, the directed rule (admit a k-NN of ANY flagged member, no
    per-candidate vote) must grow the flagged set OUTWARD across the poison cluster, while the far
    clean cluster — never a neighbour of the poison frontier, and below the fixed seed-KDE density —
    must stay unflagged. This kills a revert to the conservative mutual-KNN vote (which, with a small
    k, would strand every non-seed and flag NOTHING beyond the seeds) and a revert to a growing/clean
    reference set (which would let the flood bleed into the far cluster).
    """
    import torch

    from cmt.methods.defenses.seep.defense import _propagate

    def unit(v: list[float]) -> torch.Tensor:
        t = torch.tensor(v, dtype=torch.float32)
        return t / t.norm()

    # rows 0-3: poison cluster (near e0); rows 4-7: clean cluster (near e3), roughly orthogonal.
    latents = [
        unit([1.0, 0.0, 0.0, 0.0]),
        unit([0.97, 0.12, 0.0, 0.0]),
        unit([0.97, 0.0, 0.12, 0.0]),
        unit([0.95, 0.08, 0.08, 0.0]),
        unit([0.0, 0.0, 0.0, 1.0]),
        unit([0.0, 0.12, 0.0, 0.97]),
        unit([0.12, 0.0, 0.0, 0.97]),
        unit([0.0, 0.0, 0.08, 0.95]),
    ]
    poison = {0, 1, 2, 3}
    clean = {4, 5, 6, 7}
    seeds = {0, 1}

    flagged = _propagate(latents, seeds, k=2, bandwidth=1.0, density_stop=0.1)

    # Mechanism (asserted): directed expansion grows the flagged set strictly beyond the seeds, stays
    # inside the poison cluster, and never crosses the margin into the far clean cluster.
    assert seeds <= flagged
    assert flagged > seeds                # propagation actually expanded (would be FALSE under the vote)
    assert flagged <= poison              # containment: no clean row admitted
    assert not (flagged & clean)

    # Empirical extent recorded as DATA (D15), not asserted as a fixed count.
    print(f"[seep] propagated flagged={sorted(flagged)} of poison={sorted(poison)}")
