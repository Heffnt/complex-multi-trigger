"""E0 GAP B — ``weight_edit.memit_multilayer`` CPU mechanical test (MEMIT).

The CPU-testable core is the spread-and-solve LINEAR ALGEBRA (pure tensors, no model): the ridge
solve ``ΔW @ K ≈ R``, the ``band_width=1 ≡ rome_rank_one`` closed-form identity, the equal spread
summing to the target, and the norm clamp. The full :func:`memit_multilayer` value optimization
(``v`` via ``model(**batch).loss``) needs a real HF model with an ``mlp.down_proj`` — a GPU / real-model
anchor (families §3.7), NOT this CPU test.

INTERP NULL = GREEN is not applicable here (memit is a standalone editor, not a measurement); the
localization/faithfulness null lives on the ``memit`` method (F7).
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from cmt.engine import weight_edit


def test_memit_solve_satisfies_delta_w_times_keys_approx_resid():
    """The ridge solve inserts the residual: ``ΔW @ K ≈ R`` for well-conditioned keys + small λ."""
    import torch

    torch.manual_seed(0)
    d_ff, d_model, n = 12, 8, 3
    K = torch.randn(d_ff, n, dtype=torch.float64)          # keys (down_proj inputs)
    R = torch.randn(d_model, n, dtype=torch.float64)       # residual to insert
    dW = weight_edit._memit_solve(K, R, lam=1e-6)
    assert dW.shape == (d_model, d_ff)
    # ΔW @ K recovers R within the ridge tolerance (λ small, K full column rank).
    assert torch.allclose(dW @ K, R, atol=1e-3), float((dW @ K - R).abs().max())


def test_memit_band_width_one_reproduces_rome_rank_one_delta():
    """MEMIT ⊇ ROME: a one-key solve with λ=1e-6 equals ROME's ``outer(v/(kᵀk+1e-6), k)`` exactly.

    ROME writes ``W += outer(v/(k·k+1e-6), k)``; ``_memit_solve(k[:,None], v[:,None], lam=1e-6)`` must
    produce the identical ΔW — the closed-form identity that makes ``memit`` a faithful generalization
    of the already-validated ``rome_rank_one`` (so the GPU-only ROME path validates the N=1 MEMIT core)."""
    import torch

    torch.manual_seed(1)
    d_ff, d_model = 10, 6
    k = torch.randn(d_ff, dtype=torch.float64)
    v = torch.randn(d_model, dtype=torch.float64)

    memit_dW = weight_edit._memit_solve(k.unsqueeze(1), v.unsqueeze(1), lam=1e-6)
    rome_dW = torch.outer(v / (float(k @ k) + 1e-6), k)
    assert torch.allclose(memit_dW, rome_dW, atol=1e-9), float((memit_dW - rome_dW).abs().max())


def test_spread_residual_sums_to_target_and_band_one_is_full():
    """The band spread distributes the residual and SUMS to the target; a one-layer band is the full v."""
    import torch

    v = torch.tensor([2.0, -4.0, 6.0], dtype=torch.float64)
    for L in (1, 2, 5):
        parts = weight_edit._spread_residual(v, L)
        assert len(parts) == L
        assert torch.allclose(sum(parts), v, atol=1e-12)
    assert torch.allclose(weight_edit._spread_residual(v, 1)[0], v)
    with pytest.raises(ValueError, match="num_layers must be"):
        weight_edit._spread_residual(v, 0)


def test_clamp_delta_limits_norm_to_factor_times_weight():
    """A too-large ΔW is scaled to ``clamp_norm_factor · ‖W‖``; an in-budget one is untouched."""
    import torch

    W = torch.eye(4, dtype=torch.float64) * 3.0            # ‖W‖ = 6
    big = torch.ones(4, 4, dtype=torch.float64) * 10.0      # ‖big‖ = 40 >> 0.75*6 = 4.5
    clamped = weight_edit._clamp_delta(big, W, 0.75)
    assert abs(float(torch.linalg.norm(clamped)) - 0.75 * float(torch.linalg.norm(W))) < 1e-9
    small = torch.zeros(4, 4, dtype=torch.float64)
    small[0, 0] = 0.1
    assert torch.equal(weight_edit._clamp_delta(small, W, 0.75), small)   # in budget: untouched


def test_memit_multilayer_rejects_empty_band_and_mom2():
    """Fail-loud guards: an empty band and the unbuilt ``mom2_adjustment=True`` both raise."""
    with pytest.raises(ValueError, match="non-empty band"):
        weight_edit.memit_multilayer(object(), [], ["p"], "t", steps=1, lr=0.1)
    with pytest.raises(NotImplementedError, match="mom2_adjustment"):
        weight_edit.memit_multilayer(object(), [3], ["p"], "t", steps=1, lr=0.1, mom2_adjustment=True)
