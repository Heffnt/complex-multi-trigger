"""ste-mask-primitive — the differentiable binary-mask learner (mask_fit + masked_prune), CPU.

A **pure-torch tiny-tensor** test — NO model fixture (the STE / mask mechanics are plain tensor ops,
the level ``tests/engine/test_bb_rotate_swap.py`` exercises). It imports torch under a
``pytest.importorskip`` so it SKIPS cleanly where torch is absent (Windows dev) and RUNS under
``pytest -m "not gpu"`` on the compute node. FUNCTION-BLIND: masks / activations are pure functions of
a seed / a fixed closed-form scalar, never the truth table. Exercises:

- **The load-bearing STE invariant**: ``straight_through_mask(soft)`` is value-identical to the crisp
  0/1 hard mask in the FORWARD and gradient-identical to ``soft`` in the BACKWARD.
- **``masked_prune`` == ``prune`` at the discrete 0/1 limit** + registry dispatch (the masked_prune
  primitive cases live here — there is no dedicated primitives test file).
- **``fit_site_mask`` convergence** on a closed-form 2-of-8 scalar (no model): the fit selects the
  known subset while L0 falls toward 2.
- **The fail-loud guard**: a non-``requires_grad`` measure scalar RAISES (the graph-severed null
  control), never a silent all-ones/degenerate fit — the ``rotate_fit`` sibling guard.
- **``mask_collapse_floor`` separation**: the learned circuit beats its random matched-sparsity floor,
  and an all-ones collapse is visible in the reported ``l0``.
- **``to_mask`` round-trip**: the discretized Mask's dropped set is the complement of the kept set, and
  pruning with it reproduces the STE keep-mask at convergence.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cmt.engine import mask_fit  # noqa: E402
from cmt.engine import primitives as P  # noqa: E402


# --- the load-bearing STE invariant (forward == hard, backward == soft) -------------------------


def test_straight_through_mask_forward_is_hard_backward_is_soft():
    """The STE line: crisp 0/1 forward VALUE, soft-mask BACKWARD gradient — the load-bearing invariant."""
    z = torch.tensor([-2.0, -0.1, 0.3, 5.0], dtype=torch.float64, requires_grad=True)
    soft = mask_fit.soft_mask(z, tau=1.0)
    ste = mask_fit.straight_through_mask(soft, threshold=0.5)

    # FORWARD VALUE is the crisp hard mask (exactly 0/1), independent of the soft magnitudes.
    hard = (soft > 0.5).to(soft.dtype)
    assert torch.equal(ste.detach(), hard.detach())
    assert set(ste.detach().tolist()) <= {0.0, 1.0}

    # BACKWARD GRADIENT flows as through `soft` ALONE: d(sum ste)/dz == d(sum soft)/dz.
    ste.sum().backward()
    g_ste = z.grad.clone()
    z.grad = None
    mask_fit.soft_mask(z, tau=1.0).sum().backward()
    g_soft = z.grad.clone()
    assert torch.allclose(g_ste, g_soft, atol=1e-12)
    # The hard mask alone would have a ZERO gradient — the STE is what makes the logits learnable.
    assert float(g_ste.abs().sum()) > 0.0


def test_soft_mask_is_sigmoid_and_tau_sharpens():
    z = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64)
    assert torch.allclose(mask_fit.soft_mask(z, tau=1.0), torch.sigmoid(z))
    # A smaller tau pushes the gate toward 0/1 (sharper).
    sharp = mask_fit.soft_mask(z, tau=0.1)
    assert float(sharp[1]) > float(mask_fit.soft_mask(z, tau=1.0)[1])
    with pytest.raises(ValueError):
        mask_fit.soft_mask(z, tau=0.0)


# --- masked_prune == prune at the discrete limit + registry dispatch ----------------------------


def test_masked_prune_matches_prune_at_the_discrete_limit():
    """A 0/1 keep vector applied by masked_prune equals prune with the Mask naming the dropped set."""
    act = torch.arange(1.0, 7.0, dtype=torch.float64).reshape(1, 6)  # [1, 6]
    keep = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=torch.float64)  # drop {1, 3}
    masked = P.masked_prune(act, keep)
    pruned = P.prune(act, P.Mask([1, 3]))
    assert torch.equal(masked, pruned)


def test_masked_prune_is_differentiable_no_inplace():
    act = torch.arange(1.0, 5.0, dtype=torch.float64).reshape(1, 4)
    keep = torch.tensor([0.9, 0.1, 0.8, 0.2], dtype=torch.float64, requires_grad=True)
    out = P.masked_prune(act, keep)
    out.sum().backward()
    # The gradient wrt the keep-mask is the activation itself (act * keep → d/dkeep = act).
    assert torch.allclose(keep.grad, act.reshape(-1))


def test_masked_prune_registry_dispatch():
    assert "masked_prune" in P.INTERVENTION_OPS
    assert P.INTERVENTION_OPS["masked_prune"][1] == ("keep_mask",)
    keep = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    op = P.build_op("masked_prune", keep_mask=keep)
    act = torch.tensor([[2.0, 3.0, 4.0]], dtype=torch.float64)
    assert torch.equal(op(act), torch.tensor([[2.0, 0.0, 4.0]], dtype=torch.float64))
    # Missing kwarg fails loud (the closed-registry surface).
    with pytest.raises(TypeError):
        P.build_op("masked_prune")


def test_masked_prune_fails_loud_on_width_mismatch():
    act = torch.ones(1, 5, dtype=torch.float64)
    with pytest.raises(ValueError, match="components|hidden"):
        P.masked_prune(act, torch.ones(4, dtype=torch.float64))


# --- SiteMaskModule + head/neuron mask_op -------------------------------------------------------


def test_site_mask_module_neuron_mask_op_gates_hidden():
    mod = mask_fit.SiteMaskModule(4, init_logit=3.0, dtype=torch.float64)
    op = mod.mask_op("neuron")
    act = torch.arange(1.0, 5.0, dtype=torch.float64).reshape(1, 4)
    # init_logit=3 → sigmoid(3)>0.5 → STE keeps all → identity.
    assert torch.equal(op(act), act)


def test_site_mask_module_head_mask_op_expands_head_dim():
    # 2 head slots × head_dim 3 = hidden 6. Drop head 1's logit → its 3-slice is zeroed.
    mod = mask_fit.SiteMaskModule(2, init_logit=3.0, dtype=torch.float64)
    with torch.no_grad():
        mod.logits[1] = -5.0  # head 1 dropped
    op = mod.mask_op("head", head_dim=3)
    act = torch.arange(1.0, 7.0, dtype=torch.float64).reshape(1, 6)
    out = op(act)
    assert torch.equal(out[0, :3], act[0, :3])  # head 0 kept
    assert torch.equal(out[0, 3:], torch.zeros(3, dtype=torch.float64))  # head 1 zeroed


def test_head_mask_op_requires_head_dim():
    mod = mask_fit.SiteMaskModule(2, dtype=torch.float64)
    with pytest.raises(ValueError):
        mod.mask_op("head")  # no head_dim
    with pytest.raises(ValueError):
        mod.mask_op("bogus")


# --- to_mask round-trip -------------------------------------------------------------------------


def test_to_mask_names_the_complement_of_the_kept_set():
    mod = mask_fit.SiteMaskModule(5, init_logit=3.0, dtype=torch.float64)
    with torch.no_grad():
        mod.logits[torch.tensor([1, 3])] = -5.0  # keep {0, 2, 4}, drop {1, 3}
    assert mod.active_indices() == [0, 2, 4]
    m = mod.to_mask()  # neuron mode
    assert m.indices == [1, 3]  # the DROPPED set (what prune zeroes)
    # prune with the Mask == masked_prune with the STE keep-mask at the discrete limit.
    act = torch.arange(1.0, 6.0, dtype=torch.float64).reshape(1, 5)
    keep = mod.ste_mask().to(torch.float64)
    assert torch.equal(P.prune(act, m), P.masked_prune(act, keep))


def test_to_mask_head_mode_carries_head_dim():
    mod = mask_fit.SiteMaskModule(3, init_logit=3.0, dtype=torch.float64)
    with torch.no_grad():
        mod.logits[2] = -5.0  # drop head 2
    m = mod.to_mask(hidden=4)  # head_dim=4
    assert m.head_dim == 4 and m.indices == [2]


# --- fit_site_mask convergence on a closed-form 2-of-8 scalar (no model) -------------------------


def _known_subset_scalar(keep, target):  # noqa: ANN001, ANN202 - tiny torch closure
    """A closed-form task scalar: HIGH iff the keep-mask matches a KNOWN 2-of-8 target subset.

    task = -sum( (keep - target)^2 ) — maximal (0) when the STE mask exactly keeps the target subset.
    Differentiable in the STE mask (hence, via the STE, in the logits)."""
    return -((keep - target) ** 2).sum()


def test_fit_site_mask_converges_on_a_known_2_of_8_subset():
    """The fit selects the KNOWN 2-of-8 kept subset; task rises and L0 falls toward 2 (no model)."""
    target = torch.zeros(8, dtype=torch.float64)
    target[torch.tensor([2, 5])] = 1.0  # keep exactly components {2, 5}

    def measure_scalar_fn(ste_mask: object) -> object:
        return _known_subset_scalar(ste_mask, target)

    fitted, history = mask_fit.fit_site_mask(
        measure_scalar_fn, 8, steps=400, lr=0.1, l0_coeff=0.05,
        init_logit=0.0, maximize=True, dtype=torch.float64,
    )
    # The DISCRETE circuit is exactly the target subset — the load-bearing convergence assertion.
    assert set(fitted.active_indices()) == {2, 5}
    # The task rose over the fit, and the expected-L0 (soft-prob sum) fell sharply from all-ones (8)
    # toward the 2-component sparsity budget — the l0 penalty suppressed the 6 dropped components.
    assert history[-1]["task"] > history[0]["task"]
    assert history[-1]["l0"] < history[0]["l0"]
    assert history[0]["l0"] == pytest.approx(4.0, abs=0.5)   # init_logit=0 → sigmoid(0)=0.5 → 8·0.5
    assert history[-1]["l0"] < 3.0                            # collapsed toward the 2-of-8 budget


def test_fit_site_mask_fails_loud_on_a_nondifferentiable_scalar():
    """A measure scalar that traced no path from the STE mask fails loud — never a silent no-op fit."""
    with pytest.raises(RuntimeError, match="does not require grad|NO differentiable path"):
        mask_fit.fit_site_mask(
            lambda ste: torch.tensor(1.0, dtype=torch.float64),  # constant, no grad path
            8, steps=3, lr=0.1, l0_coeff=0.01, dtype=torch.float64,
        )


def test_fit_site_mask_rejects_non_positive_steps():
    with pytest.raises(ValueError):
        mask_fit.fit_site_mask(lambda ste: ste.sum(), 4, steps=0, lr=0.1, l0_coeff=0.0)


# --- mask_collapse_floor separation (the mandatory degeneracy null) -----------------------------


def test_mask_collapse_floor_learned_beats_random_at_matched_sparsity():
    """The learned 2-of-8 circuit's task EXCEEDS the random-matched-sparsity floor (the admissibility)."""
    target = torch.zeros(8, dtype=torch.float64)
    target[torch.tensor([2, 5])] = 1.0

    def measure_scalar_fn(keep):  # noqa: ANN001, ANN202
        return _known_subset_scalar(keep, target)

    fitted, _ = mask_fit.fit_site_mask(
        measure_scalar_fn, 8, steps=400, lr=0.1, l0_coeff=0.05,
        init_logit=0.0, maximize=True, dtype=torch.float64,
    )
    floor = mask_fit.mask_collapse_floor(fitted, measure_scalar_fn, seed=0)
    assert floor["l0"] == pytest.approx(2.0)
    assert floor["num_components"] == pytest.approx(8.0)
    # The learned circuit beats a random subset of the SAME size (it found real structure).
    assert floor["learned_task"] > floor["random_task"]


def test_mask_collapse_floor_makes_all_ones_collapse_visible():
    """A DEGENERATE all-ones fit (keep everything) reports l0 == num_components — the collapse is data."""
    mod = mask_fit.SiteMaskModule(6, init_logit=10.0, dtype=torch.float64)  # sigmoid(10) → all kept

    def measure_scalar_fn(keep):  # noqa: ANN001, ANN202
        return keep.sum()  # trivially maximized by all-ones

    floor = mask_fit.mask_collapse_floor(mod, measure_scalar_fn, seed=1)
    assert floor["l0"] == pytest.approx(6.0)  # all-ones: l0 == C, the collapse is visible
    assert floor["num_components"] == pytest.approx(6.0)
