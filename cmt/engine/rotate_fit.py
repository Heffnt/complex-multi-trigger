"""L2/L3 — learned orthogonal rotation by SGD for the rotate_swap intervention (P14.4).

The rotation ``R`` in :func:`engine.primitives.rotate_swap` parameterizes the basis in which a named
subspace is interchanged (the DAS alignment, Geiger et al.). DAS (P14.A3) *learns* that basis by
gradient descent so the subspace carries the hypothesized causal variable; P14.4 builds the substrate
it sits on: a differentiable orthogonal parameterization of ``R`` and an SGD/Adam fit loop that drives
the differentiable subspace swap through the autograd-traced patched forward (P14.3's backprop
substrate), keeping the whole path differentiable end-to-end.

**R stays on the orthogonal group under SGD.** ``R`` is NOT a free matrix with a soft orthogonality
penalty (which would let it drift off the manifold). It is the **matrix exponential of a
skew-symmetric parameter**: for a free parameter matrix ``P``, the skew part ``A = P − Pᵀ`` is
skew-symmetric, and ``R = exp(A)`` is *exactly* orthogonal for ANY ``A`` (``exp(A)·exp(A)ᵀ =
exp(A)·exp(−A) = I``). So at every optimization step — init, mid-fit, converged — ``R @ Rᵀ == I`` to
numerical precision, with no penalty term and no re-projection. :class:`OrthogonalRotation` is the
``nn.Module`` carrying ``P``; :meth:`OrthogonalRotation.matrix` returns the live orthogonal ``R``
(differentiable in ``P``), so ``rotate_swap(act, rot.matrix(), subspace, source)`` backprops onto
``P`` and the optimizer steps ``P`` (never ``R`` directly).

**The random-rotation NULL scaffold** (:func:`random_orthogonal`, :func:`apply_random_rotation_swap`)
is the baseline DAS must beat (P14.A3 consumes it): a random orthogonal ``R`` (sampled via QR of a
Gaussian, the Haar-measure standard) applied with the SAME swap. An *unfit* random ``R`` aligns the
swapped subspace with no particular causal variable, so its swap effect is chance-level — the recorded
null (``null_control``). For P14.4 the scaffold's correctness (it IS orthogonal and the swap composes)
is what is asserted; the localization claim is P14.A3's.

Plain-torch loop (mirrors the Adam loops in :mod:`engine.weight_edit` and
:func:`engine.train_under.custom_loop`): the caller owns the differentiable measure scalar (the
target-emission proxy through the patched forward, P14.3); this owns the orthogonal parameterization,
the optimizer, and the stepping. Imported only by the interp leaf / the DAS method (§9.8); torch
imports stay inside the functions so the module is cheap to import.
"""
from __future__ import annotations

from typing import Any, Callable


def _skew(p: Any) -> Any:
    """The skew-symmetric part of a square matrix ``P``: ``A = P − Pᵀ`` (so ``Aᵀ = −A``)."""
    return p - p.transpose(-1, -2)


def orthogonal_from_skew(p: Any) -> Any:
    """Map a free ``[H, H]`` parameter ``P`` to an **exactly orthogonal** ``R = exp(P − Pᵀ)`` (§10.3).

    ``A = P − Pᵀ`` is skew-symmetric for any ``P``, and the matrix exponential of a skew-symmetric
    matrix is orthogonal (``exp(A)·exp(A)ᵀ = exp(A)·exp(Aᵀ) = exp(A − A) = I``). So the returned ``R``
    is on the orthogonal group (in fact ``SO(H)`` — ``det = +1``) for ANY value of ``P``, with no
    penalty and no re-projection — orthogonality is structural, preserved exactly across SGD steps.
    Differentiable in ``P`` (``torch.matrix_exp`` is autograd-traced), so the fit backprops the measure
    onto ``P`` through :func:`engine.primitives.rotate_swap`."""
    import torch

    if p.dim() != 2 or p.shape[0] != p.shape[1]:
        raise ValueError(f"orthogonal_from_skew needs a square [H, H] parameter, got {tuple(p.shape)}")
    return torch.matrix_exp(_skew(p))


def random_orthogonal(hidden: int, *, seed: int | None = None, device: Any = None, dtype: Any = None) -> Any:
    """Sample a random orthogonal ``[H, H]`` matrix (the NULL-scaffold rotation, P14.4 / §10.3).

    The random-rotation null DAS must beat: a Haar-distributed orthogonal matrix via the QR
    decomposition of an i.i.d. Gaussian (with the standard sign correction on ``R``'s diagonal so the
    result is uniform on the orthogonal group, not biased by QR's sign convention). Deterministic given
    ``seed``. The returned matrix satisfies ``Q @ Qᵀ == I`` to numerical precision — orthogonal but
    *unfit*, so applied in :func:`engine.primitives.rotate_swap` it aligns the swapped subspace with no
    particular causal variable → a chance-level swap effect (the recorded ``null_control``)."""
    import torch

    if hidden <= 0:
        raise ValueError(f"random_orthogonal needs hidden > 0, got {hidden}")
    dt = dtype if dtype is not None else torch.float32
    gen = None
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(hidden, hidden, generator=gen, dtype=dt)
    q, r = torch.linalg.qr(a)
    # Sign-correct so the diagonal of R is positive → Q is Haar-uniform on O(H) (else QR's sign
    # convention biases the sample).
    d = torch.sign(torch.diagonal(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    q = q * d.unsqueeze(0)
    if device is not None:
        q = q.to(device=device)
    return q


def apply_random_rotation_swap(
    act: Any, subspace: Any, source: Any, *, seed: int | None = None,
) -> Any:
    """Apply :func:`primitives.rotate_swap` with a RANDOM orthogonal ``R`` (the null scaffold, P14.4).

    The exposed null A3/DAS must beat: it samples a random orthogonal ``R`` (:func:`random_orthogonal`,
    matching ``act``'s hidden dim / device / dtype) and runs the SAME subspace swap a fitted ``R``
    would. Returned so P14.A3 can call it directly as the chance-level baseline; its swap effect is the
    recorded null (a random basis aligns the swapped subspace with nothing in particular)."""
    from cmt.engine import primitives as primitives_mod

    h = act.shape[-1]
    R = random_orthogonal(h, seed=seed, device=act.device, dtype=act.dtype)
    return primitives_mod.rotate_swap(act, R, subspace, source)


class OrthogonalRotation:
    """An ``nn.Module``-backed orthogonal rotation ``R`` fit by SGD (P14.4 / §10.3).

    Carries the free ``[H, H]`` parameter ``P``; :meth:`matrix` returns the live orthogonal
    ``R = exp(P − Pᵀ)`` (differentiable in ``P``), which is **exactly orthogonal at every step** —
    there is no ``R`` parameter to drift, only ``P``, and any ``P`` maps to an orthogonal ``R``. The
    optimizer steps ``P``; ``R`` is recomputed from ``P`` each forward. Initialized at ``P = 0`` →
    ``R = I`` (the identity rotation, the natural fit start), or from a supplied seed for a random
    non-identity start. ``dtype`` (default ``float32``) is the parameter precision — orthogonality
    holds to that precision (``float64`` for a tight ``R @ Rᵀ ≈ I`` check, ``float32``/``bf16`` to
    match the model on GPU)."""

    def __init__(self, hidden: int, *, seed: int | None = None, dtype: Any = None) -> None:
        import torch
        from torch import nn

        if hidden <= 0:
            raise ValueError(f"OrthogonalRotation needs hidden > 0, got {hidden}")
        self.hidden = hidden
        dt = dtype if dtype is not None else torch.float32
        if seed is None:
            p0 = torch.zeros(hidden, hidden, dtype=dt)   # P = 0 → R = exp(0) = I (identity start)
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            # A small random skew start (scaled down so R stays near I at init, a gentle fit start).
            p0 = 0.1 * torch.randn(hidden, hidden, generator=gen, dtype=dt)
        self.param = nn.Parameter(p0)

    def matrix(self) -> Any:
        """The live orthogonal rotation ``R = exp(P − Pᵀ)`` (differentiable in ``P``)."""
        return orthogonal_from_skew(self.param)

    def parameters(self) -> list[Any]:
        """The trainable parameters (just ``P``) — the list the optimizer steps."""
        return [self.param]


def fit_rotation_swap(
    measure_scalar_fn: Callable[[Any], Any],
    hidden: int,
    *,
    steps: int,
    lr: float,
    seed: int | None = None,
    maximize: bool = True,
    dtype: Any = None,
) -> tuple[OrthogonalRotation, list[float]]:
    """SGD-fit an orthogonal rotation ``R`` to drive the differentiable subspace swap (P14.4 / §10.3).

    Mirrors the Adam loops in :mod:`engine.weight_edit` (``rome_rank_one`` / ``budget_perturb_margin``)
    and :func:`engine.train_under.custom_loop`: an Adam optimizer steps the orthogonal parameterization
    (the free ``P``, never ``R`` directly), and each step computes a differentiable measure scalar of
    the rotation and backprops it.

    ``measure_scalar_fn(R) -> scalar`` is the caller's differentiable readout of the measure given the
    current rotation ``R`` — typically ``lambda R: target_logit_scalar(...)`` with the swap injected
    via ``rotate_swap(act, R, subspace, source)`` through the autograd-traced patched forward (P14.3),
    or, in the CPU test, a tiny closed-form scalar of ``R``. It MUST stay differentiable in ``R`` (the
    swap is fully differentiable in ``R`` — :func:`engine.primitives.rotate_swap`), so the gradient
    flows back to ``P``. The path is never wrapped in ``torch.no_grad`` and ``R`` is never detached.

    ``maximize`` (default True) ascends the scalar (e.g. the target-emission proxy — the swap should
    *increase* the target emission); set False to descend it. Returns the fitted
    :class:`OrthogonalRotation` and the per-step scalar history (for the convergence/effect curve the
    GPU validation records as data). ``R`` is **orthogonal at every recorded step** — the caller's CPU
    test checks ``R @ Rᵀ ≈ I`` across the iterations, never just at init."""
    import torch

    if steps <= 0:
        raise ValueError(f"fit_rotation_swap needs steps > 0, got {steps}")
    rot = OrthogonalRotation(hidden, seed=seed, dtype=dtype)
    opt = torch.optim.Adam(rot.parameters(), lr=lr)
    history: list[float] = []
    for _ in range(steps):
        R = rot.matrix()
        scalar = measure_scalar_fn(R)
        if not isinstance(scalar, torch.Tensor):
            raise ValueError(
                f"measure_scalar_fn must return a differentiable scalar tensor, got "
                f"{type(scalar).__name__}"
            )
        scalar = scalar.reshape(())
        if not scalar.requires_grad:
            # The scalar traced no differentiable path from R (a no_grad forward / a detached R) — the
            # fit cannot learn. Fail loud rather than silently no-op (the same fabricated-null mode the
            # grad helper guards against in P14.3).
            raise RuntimeError(
                "fit_rotation_swap: the measure scalar does not require grad — the rotation R traced "
                "NO differentiable path to the measure (a detached R / a no_grad forward). The swap "
                "must stay differentiable in R; never silently no-op the fit."
            )
        history.append(float(scalar.detach()))
        loss = -scalar if maximize else scalar
        opt.zero_grad()
        loss.backward()
        opt.step()
    return rot, history
