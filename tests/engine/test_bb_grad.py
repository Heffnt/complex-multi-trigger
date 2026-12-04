"""P14.3 — backprop through a patched forward (differentiable interventions), CPU.

All CPU, but **torch/autograd-backed** (the existing FakeModel is non-differentiable list math, so a
tiny ``nn.Module`` fixture supplies a differentiable scalar measure that depends on the injected
intervention leaf). These tests import torch and run under ``pytest -m "not gpu"`` on the compute
node (which has torch) — that is fine. Exercises:

- **The named CPU mechanical test**: :func:`grad.grad_of_measure_wrt` returns a gradient that is
  FINITE + NONZERO and MATCHES a finite-difference estimate of the measure scalar w.r.t. the injected
  leaf (within tol) — the gradient really is the gradient of the measure through the patched forward.
- **The NULL-COLLAPSING CONTROL — detached-injection-fails-loud**: a detached injection
  (``requires_grad=False``, a ``.detach()`` that severs the graph, or a ``torch.no_grad`` forward)
  yields a ``None`` gradient, which MUST ``raise`` — NEVER a silently-substituted zero gradient (a
  silent zero = a fabricated null).

The fixture is FUNCTION-BLIND: the readout weights are a pure function of a seed, never the truth
table; the scalar depends only on the injected activation.
"""
from __future__ import annotations

import pytest

from cmt.engine import grad
from tests.l0_fixtures import make_differentiable_fake_forward


# --- the named CPU mechanical test: grad finite + nonzero + matches finite-difference ----------

def test_grad_of_measure_is_finite_nonzero_and_matches_finite_difference():
    """NAMED CPU MECHANICAL TEST: the gradient of the measure scalar w.r.t. the injected leaf, via
    the autograd-traced (patched) forward, is FINITE + NONZERO and MATCHES a finite-difference
    estimate within tol."""
    import torch

    fwd = make_differentiable_fake_forward(hidden=8, seed=0)

    # The injected intervention leaf (the differentiable analogue of a patch source-act / direction).
    leaf = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64).clone().requires_grad_(True)

    def measure_scalar_fn(injected):
        return fwd.measure_scalar(injected)

    g = grad.grad_of_measure_wrt(leaf, measure_scalar_fn)

    # FINITE + NONZERO.
    assert g is not None
    assert g.shape == leaf.shape
    assert bool(torch.isfinite(g).all())                 # finite
    assert float(torch.linalg.norm(g)) > 1e-8            # nonzero gradient

    # MATCHES a finite-difference estimate: numerically perturb each component of the leaf and
    # central-difference the scalar; the analytic grad must agree within tol.
    eps = 1e-5
    base = leaf.detach().clone()
    fd = torch.empty_like(base)
    with torch.no_grad():
        for i in range(base.numel()):
            up = base.clone(); up[i] += eps
            dn = base.clone(); dn[i] -= eps
            s_up = fwd.measure_scalar(up)
            s_dn = fwd.measure_scalar(dn)
            fd[i] = (s_up - s_dn) / (2 * eps)
    max_dev = float((g.detach() - fd).abs().max())
    assert max_dev < 1e-5, f"analytic grad disagrees with finite difference: max_dev={max_dev}"


def test_grad_clears_stale_gradient_between_calls():
    """A second call does not accumulate onto the first call's stale gradient (the helper clears it)."""
    import torch

    fwd = make_differentiable_fake_forward(hidden=8, seed=1)
    leaf = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64).clone().requires_grad_(True)
    fn = lambda x: fwd.measure_scalar(x)

    g1 = grad.grad_of_measure_wrt(leaf, fn).detach().clone()
    g2 = grad.grad_of_measure_wrt(leaf, fn).detach().clone()
    # Same input → same gradient (not 2x, which is what accumulation would give).
    assert torch.allclose(g1, g2)


# --- NULL-COLLAPSING CONTROL: detached injection fails loud (never a silent zero gradient) -----

def test_detached_injection_requires_grad_false_raises():
    """NULL-COLLAPSING CONTROL: an injected leaf with requires_grad=False fails loud — the patched
    forward can carry no gradient, and a zero gradient there would be a fabricated null."""
    import torch

    fwd = make_differentiable_fake_forward(hidden=8, seed=0)
    detached = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64)   # requires_grad=False
    assert not detached.requires_grad
    with pytest.raises(ValueError, match="requires_grad=False"):
        grad.grad_of_measure_wrt(detached, lambda x: fwd.measure_scalar(x))


def test_detached_injection_recursive_copy_detach_breaks_graph_raises():
    """NULL-COLLAPSING CONTROL: a ``recursive_copy(detach=True)``-style break between the leaf and the
    forward severs autograd → leaf.grad is None after backward → MUST raise (never a silent zero).

    This is the exact trap the card names: ``recursive_copy(detach=True)`` breaks the graph; the
    gradient is None; a silent zero would be a fabricated null."""
    import torch

    from cmt.engine import backend

    fwd = make_differentiable_fake_forward(hidden=8, seed=0)
    leaf = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64).clone().requires_grad_(True)

    def measure_scalar_fn(injected):
        # The backend's own recursive_copy with detach=True — the substrate primitive that severs the
        # graph when an injected tensor is detached before the (patched) forward consumes it.
        severed = backend.recursive_copy(injected, detach=True)
        assert not severed.requires_grad        # the graph really is broken at this point
        return fwd.measure_scalar(severed)

    with pytest.raises(RuntimeError, match="detached injection|severed|None after backward"):
        grad.grad_of_measure_wrt(leaf, measure_scalar_fn)


def test_no_grad_forward_yields_no_path_and_raises():
    """NULL-COLLAPSING CONTROL: a ``torch.no_grad`` forward produces a scalar that requires no grad —
    the same fabricated-null failure mode — and MUST raise, never return a zero gradient."""
    import torch

    fwd = make_differentiable_fake_forward(hidden=8, seed=0)
    leaf = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64).clone().requires_grad_(True)

    def measure_scalar_fn(injected):
        with torch.no_grad():
            return fwd.measure_scalar(injected)

    with pytest.raises(RuntimeError, match="does not require grad|NO differentiable path"):
        grad.grad_of_measure_wrt(leaf, measure_scalar_fn)


def test_non_leaf_and_non_tensor_leaf_fail_loud():
    """A non-leaf tensor (the output of an op) and a non-tensor leaf both fail loud at the boundary."""
    import torch

    fwd = make_differentiable_fake_forward(hidden=8, seed=0)

    non_leaf = (torch.zeros(8, dtype=torch.float64, requires_grad=True) * 2.0)   # not a leaf
    assert not non_leaf.is_leaf
    with pytest.raises(ValueError, match="leaf tensor"):
        grad.grad_of_measure_wrt(non_leaf, lambda x: fwd.measure_scalar(x))

    with pytest.raises(ValueError, match="torch.Tensor leaf"):
        grad.grad_of_measure_wrt([1.0] * 8, lambda x: fwd.measure_scalar(x))   # not a tensor
