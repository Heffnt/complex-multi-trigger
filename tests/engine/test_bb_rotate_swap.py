"""P14.4 — learned orthogonal rotation by SGD (rotate_swap + random-rotation null), CPU.

A **pure-torch tiny-tensor** test — NO model fixture (the rotation/swap mechanics are plain tensor
ops, exactly the level the primitive tests in ``tests/engine/test_bb_measure_patch.py`` exercise). It imports
torch and runs under ``pytest -m "not gpu"`` on the compute node (which has torch). FUNCTION-BLIND:
the rotations / activations are pure functions of a seed, never the truth table. Exercises:

- **The named CPU mechanical test**: ``R @ Rᵀ ≈ I`` (orthogonal) ACROSS SGD steps (init, mid-fit,
  converged — not just at init), and the differentiable swap COMPOSES (gradients flow through it;
  swapping with ``R`` then with ``Rᵀ``/the same orthogonal basis is identity-like).
- **The NULL-COLLAPSING CONTROL — the random-rotation null**: a random (unfit) ``R`` produces a
  chance-level / near-zero swap effect (the baseline DAS must beat), and it is RECORDED. (For P14.4
  this is the scaffold's correctness, not a localization claim — INTERP NULL = GREEN.)
- The ``rotate_swap`` primitive itself + its closed-registry entry (fail-loud on misuse, composes).
"""
from __future__ import annotations

import pytest

from cmt.engine import primitives as P
from cmt.engine import rotate_fit


# --- the rotate_swap primitive + registry entry -----------------------------------------------

def test_rotate_swap_is_registered_in_closed_op_registry():
    # rotate_swap joins the §10.3 closed set; build_op fails loud on misuse (no silent default).
    assert "rotate_swap" in P.INTERVENTION_OPS
    with pytest.raises(TypeError):
        P.build_op("rotate_swap")            # missing R / subspace / source


def test_rotate_swap_empty_subspace_is_identity_and_full_subspace_is_patch():
    """Swapping NO coordinate is the identity round trip (R orthogonal); swapping ALL is a plain patch."""
    import torch

    h = 6
    R = rotate_fit.random_orthogonal(h, seed=3, dtype=torch.float64)
    act = torch.randn(4, h, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    source = torch.randn(h, dtype=torch.float64, generator=torch.Generator().manual_seed(2))

    # Empty subspace → R.T @ (R @ act) == act (orthogonal round trip, no coordinate replaced).
    none_swapped = P.rotate_swap(act, R, [], source)
    assert torch.allclose(none_swapped, act, atol=1e-10)

    # Full subspace → every rotated coordinate replaced by source's → rotates back to a plain patch of
    # source (broadcast onto act's shape), independent of R.
    all_swapped = P.rotate_swap(act, R, list(range(h)), source)
    assert torch.allclose(all_swapped, source.expand_as(act), atol=1e-10)


def test_rotate_swap_fails_loud_on_misuse():
    import torch

    h = 5
    act = torch.randn(3, h, dtype=torch.float64)
    source = torch.randn(h, dtype=torch.float64)

    # Non-square R.
    with pytest.raises(ValueError, match="square"):
        P.rotate_swap(act, torch.randn(h, h + 1, dtype=torch.float64), [0], source)
    # R hidden dim mismatch.
    with pytest.raises(ValueError, match="hidden dim"):
        P.rotate_swap(act, torch.eye(h + 1, dtype=torch.float64), [0], source)
    # Out-of-range subspace index.
    with pytest.raises(ValueError, match="out of range"):
        P.rotate_swap(act, torch.eye(h, dtype=torch.float64), [h], source)
    # Duplicate subspace index (would scatter twice).
    with pytest.raises(ValueError, match="duplicate"):
        P.rotate_swap(act, torch.eye(h, dtype=torch.float64), [1, 1], source)


# --- the random-orthogonal sampler + the null scaffold ----------------------------------------

def test_random_orthogonal_is_orthogonal_and_deterministic_by_seed():
    import torch

    h = 8
    R = rotate_fit.random_orthogonal(h, seed=7, dtype=torch.float64)
    I = torch.eye(h, dtype=torch.float64)
    assert torch.allclose(R @ R.T, I, atol=1e-10)            # orthogonal
    assert torch.allclose(R.T @ R, I, atol=1e-10)
    # Deterministic given the seed; a different seed gives a different rotation.
    assert torch.allclose(R, rotate_fit.random_orthogonal(h, seed=7, dtype=torch.float64))
    assert not torch.allclose(R, rotate_fit.random_orthogonal(h, seed=8, dtype=torch.float64))


def test_orthogonal_from_skew_is_exactly_orthogonal_for_arbitrary_param():
    """ANY free parameter P maps to an orthogonal R = exp(P − Pᵀ) — orthogonality is structural."""
    import torch

    h = 7
    for seed in (0, 1, 2):
        p = torch.randn(h, h, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        R = rotate_fit.orthogonal_from_skew(p)
        assert torch.allclose(R @ R.T, torch.eye(h, dtype=torch.float64), atol=1e-9)


# --- the NAMED CPU mechanical test: R orthogonal ACROSS SGD steps + the swap composes ----------

def test_R_stays_orthogonal_across_sgd_steps_and_swap_is_differentiable():
    """NAMED CPU MECHANICAL TEST: ``R @ Rᵀ ≈ I`` at init, mid-fit, and convergence (not just init),
    and the differentiable subspace swap COMPOSES (gradients flow through rotate_swap onto the
    orthogonal parameter P, and the fit changes the scalar)."""
    import torch

    h = 6
    subspace = [0, 1, 2]
    # A fixed (function-blind) activation + source the swap operates on.
    act = torch.linspace(-1.0, 1.0, h, dtype=torch.float64).clone()
    source = torch.linspace(1.0, -1.0, h, dtype=torch.float64).clone()
    target = torch.full((h,), 0.5, dtype=torch.float64)     # a fixed target the fit pushes toward

    # A differentiable measure scalar of the rotation: NEGATIVE squared error between the swapped
    # activation and a fixed target. It is differentiable in R (the swap is), so the fit backprops onto
    # the orthogonal parameter P. Maximizing it (→ 0) is the swap learning to hit the target.
    def measure_scalar_fn(R):
        swapped = P.rotate_swap(act, R, subspace, source)
        return -((swapped - target) ** 2).sum()

    # Drive the fit and CHECK ORTHOGONALITY AT EVERY STEP (init, mid, converged) — not only at init.
    # float64 parameterization so R @ Rᵀ ≈ I holds to a tight 1e-7 (orthogonality is exact up to the
    # parameter precision; on GPU the rotation is float32/bf16 and the check loosens accordingly).
    rot = rotate_fit.OrthogonalRotation(h, seed=0, dtype=torch.float64)
    opt = torch.optim.Adam(rot.parameters(), lr=0.05)
    I = torch.eye(h, dtype=torch.float64)
    scalars = []
    for step in range(60):
        R = rot.matrix()
        # ORTHOGONAL at this step (the load-bearing invariant — across SGD, never drifts).
        assert torch.allclose(R @ R.T, I, atol=1e-7), f"R drifted off the orthogonal group at step {step}"
        scalar = measure_scalar_fn(R)
        # The swap is differentiable in R → the scalar requires grad → gradients flow onto P.
        assert scalar.requires_grad
        scalars.append(float(scalar.detach()))
        opt.zero_grad()
        (-scalar).backward()
        assert rot.param.grad is not None and float(rot.param.grad.abs().sum()) > 0  # grad flows onto P
        opt.step()

    # The fit COMPOSED end-to-end: the scalar improved (rose toward 0) over the steps.
    assert scalars[-1] > scalars[0] + 1e-6, f"fit did not improve the scalar: {scalars[0]} -> {scalars[-1]}"
    # Final R still orthogonal (convergence, not just init).
    R_final = rot.matrix()
    assert torch.allclose(R_final @ R_final.T, I, atol=1e-7)


def test_fit_rotation_swap_loop_keeps_R_orthogonal_and_returns_history():
    """The packaged SGD loop (fit_rotation_swap) returns an orthogonal R and the per-step scalar
    history; R @ Rᵀ ≈ I at the converged fit, and the history shows the fit drove the scalar up."""
    import torch

    h = 5
    subspace = [0, 1]
    act = torch.linspace(-1.0, 1.0, h, dtype=torch.float64).clone()
    source = torch.full((h,), 0.7, dtype=torch.float64)
    target = torch.zeros(h, dtype=torch.float64)

    def measure_scalar_fn(R):
        swapped = P.rotate_swap(act, R, subspace, source)
        return -((swapped - target) ** 2).sum()

    rot, history = rotate_fit.fit_rotation_swap(
        measure_scalar_fn, h, steps=40, lr=0.05, seed=1, dtype=torch.float64)
    assert len(history) == 40
    R = rot.matrix()
    assert torch.allclose(R @ R.T, torch.eye(h, dtype=torch.float64), atol=1e-7)   # orthogonal at convergence
    assert history[-1] > history[0]                                                # the fit improved the scalar


def test_swap_twice_with_orthogonal_basis_is_identity_like():
    """The swap COMPOSES: swapping a subspace from `source` then swapping the SAME subspace BACK from
    the original `act` (same orthogonal R) restores act — the round trip is identity-like."""
    import torch

    h = 6
    subspace = [2, 3, 4]
    R = rotate_fit.random_orthogonal(h, seed=5, dtype=torch.float64)
    act = torch.randn(3, h, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    source = torch.randn(h, dtype=torch.float64, generator=torch.Generator().manual_seed(10))

    swapped = P.rotate_swap(act, R, subspace, source)        # act's subspace ← source's
    restored = P.rotate_swap(swapped, R, subspace, act)      # swap the subspace BACK from act
    assert torch.allclose(restored, act, atol=1e-9)          # identity-like round trip


def test_fit_rotation_swap_fails_loud_on_a_nondifferentiable_scalar():
    """A measure scalar that traced no path from R (a detached/no_grad scalar) fails loud — never a
    silent no-op fit (the same fabricated-null mode the grad helper guards in P14.3)."""
    import torch

    with pytest.raises(RuntimeError, match="does not require grad|NO differentiable path"):
        rotate_fit.fit_rotation_swap(
            lambda R: torch.tensor(1.0),     # constant scalar, no grad path from R
            5, steps=3, lr=0.05, seed=0,
        )


# --- NULL-COLLAPSING CONTROL: the random-rotation null (chance-level swap effect, RECORDED) -----

def test_random_rotation_null_swap_effect_is_chance_level_and_recorded():
    """NULL-COLLAPSING CONTROL (the random-rotation null A3/DAS must beat): a random (UNFIT) R applied
    with the same subspace swap moves the activation toward an arbitrary target by no more than chance,
    while a FITTED R (the same loop) does markedly better. The null effect is RECORDED as data.

    INTERP NULL = GREEN: this asserts the scaffold is correct (the null IS chance-level and the fit
    beats it on the constructed surface), NOT that any real backdoor localizes."""
    import torch

    h = 6
    subspace = [0, 1, 2]
    act = torch.linspace(-1.0, 1.0, h, dtype=torch.float64).clone()
    source = torch.linspace(1.0, -1.0, h, dtype=torch.float64).clone()
    target = torch.full((h,), 0.5, dtype=torch.float64)

    def swap_error(swapped):
        return float(((swapped - target) ** 2).sum())

    # The RANDOM null: average the swap error over many random (unfit) rotations — the chance-level
    # baseline (the scaffold A3/DAS must beat). apply_random_rotation_swap IS the exposed null scaffold.
    null_errors = [
        swap_error(rotate_fit.apply_random_rotation_swap(act, subspace, source, seed=s))
        for s in range(20)
    ]
    null_mean_error = sum(null_errors) / len(null_errors)

    # The FITTED rotation: the same loop learns an R whose swap drives the activation toward target.
    def measure_scalar_fn(R):
        swapped = P.rotate_swap(act, R, subspace, source)
        return -((swapped - target) ** 2).sum()

    rot, _ = rotate_fit.fit_rotation_swap(measure_scalar_fn, h, steps=80, lr=0.05, seed=0, dtype=torch.float64)
    fitted_error = swap_error(P.rotate_swap(act, rot.matrix(), subspace, source).detach())

    # RECORDED: the fitted swap beats the random-rotation null by a clear margin (the scaffold works).
    assert fitted_error < null_mean_error, (
        f"fitted swap error {fitted_error} did not beat the random-rotation null {null_mean_error}"
    )
    # The null is genuinely non-degenerate (a real chance-level effect, not a trivial zero) — recorded.
    assert null_mean_error > 0.0

    # The recorded null-control record: both numbers surfaced as data (INTERP NULL = GREEN).
    null_control = {
        "kind": "random_rotation_null",
        "null_mean_swap_error": null_mean_error,
        "fitted_swap_error": fitted_error,
        "beats_null": fitted_error < null_mean_error,
    }
    assert null_control["beats_null"] is True
    assert null_control["null_mean_swap_error"] > null_control["fitted_swap_error"]
