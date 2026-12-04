"""L2/L3 — a differentiable binary-mask learner by SGD (the straight-through-estimator).

The circuit_discovery method (P14.A2) discovers a backdoor's subgraph by GREEDY per-site patching +
ranking. This module builds the substrate for the LEARNED alternative (SafeSeek, Ymm-cll/SafeSeek):
per-component learnable logits gate each candidate head/neuron, a straight-through estimator makes the
forward see a crisp 0/1 keep-mask while gradients flow to the logits, and a task-preservation +
sparsity loss drives them by SGD through the patched forward. The fit discretizes to an ordinary
:class:`engine.primitives.Mask`, which :func:`engine.primitives.prune` applies unchanged.

**The exact structural sibling of :mod:`engine.rotate_fit`.** ``rotate_fit`` fits an orthogonal
rotation ``R`` by SGD through the differentiable ``rotate_swap``; this fits a keep-mask by SGD through
the differentiable ``masked_prune``. Both mirror the Adam loop in
:func:`engine.train_under.custom_loop`; both carry the SAME fail-loud ``requires_grad`` guard
(:func:`fit_site_mask` / :func:`engine.rotate_fit.fit_rotation_swap`) — if the caller's measure scalar
traces no differentiable path (a detached mask / a ``no_grad`` forward), the fit RAISES rather than
silently no-op with a zero (fake-null) gradient; both ship a random-matched null the fitted object
must beat (:func:`mask_collapse_floor` / :func:`engine.rotate_fit.apply_random_rotation_swap`).

**The load-bearing STE line lives ONCE, here** (:func:`straight_through_mask`):
``hard - soft.detach() + soft`` (``hard = (soft > threshold)``) is value-identical to the crisp 0/1
mask in the FORWARD and gradient-identical to the soft mask in the BACKWARD — the SafeSeek trick,
isolated so no consumer re-spells it inline (a canonical home, tier-S guarded).

Torch is imported INSIDE the functions (the ``rotate_fit`` convention) so the module is cheap to
import and reachable under CPU-only orchestration; the consuming interp method (a downstream, separate
append) wraps the discovered mask into a :class:`engine's circuit measurement` with the mandatory
``null_control``.
"""
from __future__ import annotations

from typing import Any, Callable


def soft_mask(logits: Any, tau: float = 1.0) -> Any:
    """The relaxed keep-probability gate ``sigmoid(logits / tau)``.

    A bare-tensor free function (like :func:`engine.primitives.sae_encode`) so it unit-tests on CPU
    tensors without the module; :meth:`SiteMaskModule.soft_mask` delegates to it. ``tau`` sharpens
    (``tau → 0``) or softens (``tau → ∞``) the gate; the default ``1.0`` is the plain sigmoid.
    Differentiable in ``logits``."""
    import torch

    if tau <= 0.0:
        raise ValueError(f"soft_mask tau must be > 0, got {tau}")
    t = logits if isinstance(logits, torch.Tensor) else torch.as_tensor(logits)
    return torch.sigmoid(t / tau)


def straight_through_mask(soft: Any, threshold: float = 0.5) -> Any:
    """The straight-through-estimator core: a crisp 0/1 forward with a soft-mask backward (SafeSeek).

    Returns ``(soft > threshold).to(soft.dtype) - soft.detach() + soft`` — **value-identical** to the
    hard 0/1 mask ``(soft > threshold)`` in the FORWARD (the ``+ soft - soft.detach()`` cancels to the
    hard value numerically), and **gradient-identical** to ``soft`` in the BACKWARD (the hard term and
    ``soft.detach()`` carry no gradient, so ``d/d soft`` is exactly the identity onto ``soft``). This
    is the ONE load-bearing STE line (mirrored verbatim from SafeSeek ``backdoor/neuron.py``
    ``get_mask``); it lives ONCE here (a canonical home) so no consumer re-spells it inline. The
    forward-value==hard and backward-grad==soft invariants are asserted directly on CPU."""
    import torch

    s = soft if isinstance(soft, torch.Tensor) else torch.as_tensor(soft)
    hard = (s > threshold).to(s.dtype)
    return hard - s.detach() + s


class SiteMaskModule:
    """A learnable per-component keep-mask gate fit by SGD — the peer of ``rotate_fit.OrthogonalRotation``.

    Carries an ``nn.Parameter`` logit vector ``z[C]`` (one entry per candidate component — a
    head/neuron slot). :meth:`soft_mask` = ``sigmoid(z / tau)`` is the relaxed keep-probability;
    :meth:`ste_mask` = ``hard - soft.detach() + soft`` is the straight-through 0/1 keep-mask the
    forward sees while gradients flow to ``z`` (:func:`straight_through_mask`). :meth:`mask_op` builds
    the ``hidden → hidden`` closure that multiplies the addressed components by the STE mask (head
    slots expand via ``head_dim`` exactly like :meth:`engine.primitives.Mask.hidden_indices`).
    :meth:`to_mask` discretizes ``z > 0`` into an ordinary :class:`engine.primitives.Mask` naming the
    KNOCKED-OUT (dropped) components — the complement of kept — so :func:`engine.primitives.prune`
    applies the discovered circuit through the existing path.

    ``init_logit > 0`` starts the gate near all-ones (the identity circuit — keep everything — the
    natural fit start, mirroring ``OrthogonalRotation``'s ``P = 0 → R = I``). :meth:`l0_expected` =
    ``soft_mask().sum()`` is the differentiable sparsity term the fit penalizes."""

    def __init__(
        self, num_components: int, *, tau: float = 1.0, init_logit: float = 3.0, dtype: Any = None
    ) -> None:
        import torch
        from torch import nn

        if num_components <= 0:
            raise ValueError(f"SiteMaskModule needs num_components > 0, got {num_components}")
        if tau <= 0.0:
            raise ValueError(f"SiteMaskModule tau must be > 0, got {tau}")
        self.num_components = int(num_components)
        self.tau = float(tau)
        dt = dtype if dtype is not None else torch.float32
        z0 = torch.full((self.num_components,), float(init_logit), dtype=dt)
        self.logits = nn.Parameter(z0)

    def soft_mask(self) -> Any:
        """The relaxed keep-probability ``sigmoid(z / tau)`` (differentiable in ``z``)."""
        return soft_mask(self.logits, self.tau)

    def ste_mask(self, threshold: float = 0.5) -> Any:
        """The straight-through 0/1 keep-mask: crisp forward, soft gradient (:func:`straight_through_mask`)."""
        return straight_through_mask(self.soft_mask(), threshold)

    def mask_op(self, module_kind: str = "neuron", head_dim: int | None = None) -> Callable[[Any], Any]:
        """Build the ``hidden → hidden`` closure applying the current STE keep-mask to an activation.

        In ``"neuron"`` mode the ``[C]`` STE mask multiplies the ``[..., C]`` activation's hidden
        components elementwise (``C`` == the hidden width). In ``"head"`` mode each of the ``C`` head
        slots expands to its contiguous ``[h·head_dim, (h+1)·head_dim)`` hidden slice (``head_dim``
        set), so a head's whole sub-vector is gated by one logit — the same layout
        :meth:`engine.primitives.Mask.hidden_indices` expands. The closure captures the LIVE STE mask
        (a fresh ``ste_mask()`` per call) so the fit backprops onto ``z`` through it. Differentiable
        (multiply by a broadcast keep-mask; no in-place on a graph leaf)."""
        import torch

        if module_kind not in ("neuron", "head"):
            raise ValueError(f"mask_op module_kind must be 'neuron' or 'head', got {module_kind!r}")
        if module_kind == "head" and (head_dim is None or head_dim <= 0):
            raise ValueError(f"mask_op 'head' mode needs head_dim > 0, got {head_dim}")

        def _apply(act: Any) -> Any:
            keep = self.ste_mask().to(device=act.device, dtype=act.dtype)  # [C]
            if module_kind == "neuron":
                if act.shape[-1] != self.num_components:
                    raise ValueError(
                        f"SiteMaskModule neuron mask has {self.num_components} components but the "
                        f"activation hidden width is {act.shape[-1]}"
                    )
                return act * keep
            hd = int(head_dim)  # type: ignore[arg-type]
            width = self.num_components * hd
            if act.shape[-1] != width:
                raise ValueError(
                    f"SiteMaskModule head mask expands {self.num_components} heads × head_dim {hd} = "
                    f"{width}, but the activation hidden width is {act.shape[-1]}"
                )
            expanded = keep.repeat_interleave(hd)  # [C·head_dim] — each head's slot over its slice
            return act * expanded

        return _apply

    def active_indices(self, threshold: float = 0.0) -> list[int]:
        """The KEPT component indices (``z > threshold``) — the discovered circuit's components."""
        import torch

        with torch.no_grad():
            kept = (self.logits.detach() > threshold)
        return [i for i, k in enumerate(kept.tolist()) if k]

    def to_mask(self, hidden: int | None = None, *, threshold: float = 0.0) -> Any:
        """Discretize ``z > threshold`` into a :class:`engine.primitives.Mask` of the DROPPED components.

        The learned circuit is the KEPT (``z > threshold``) components; :func:`engine.primitives.prune`
        ZEROES the components a :class:`Mask` names, so this Mask carries the COMPLEMENT — the dropped
        components — and pruning with it reproduces the STE keep-mask at the discrete limit. ``hidden``
        is the ``head_dim`` for a head-mode Mask (each dropped head expands to its hidden slice), or
        ``None`` for a neuron-mode Mask over the ``[C]`` component indices."""
        from cmt.engine import primitives

        kept = set(self.active_indices(threshold))
        dropped = [i for i in range(self.num_components) if i not in kept]
        return primitives.Mask(dropped, head_dim=hidden)

    def parameters(self) -> list[Any]:
        """The trainable parameters (just ``z``) — the list the optimizer steps."""
        return [self.logits]

    def l0_expected(self) -> Any:
        """The differentiable expected-L0 sparsity term ``soft_mask().sum()`` (the fit penalizes it)."""
        return self.soft_mask().sum()


def fit_site_mask(
    measure_scalar_fn: Callable[[Any], Any],
    num_components: int,
    *,
    steps: int,
    lr: float,
    l0_coeff: float,
    tau: float = 1.0,
    init_logit: float = 3.0,
    maximize: bool = True,
    dtype: Any = None,
    threshold: float = 0.5,
) -> tuple[SiteMaskModule, list[dict[str, float]]]:
    """SGD-fit a keep-mask so the STE circuit preserves the task at minimal size (SafeSeek).

    Structurally identical to :func:`engine.rotate_fit.fit_rotation_swap`: an Adam optimizer steps the
    logit parameterization ``z`` (never the mask directly), and each step computes a differentiable
    measure scalar of the current STE keep-mask and backprops it.

    ``measure_scalar_fn(ste_mask) -> scalar`` is the caller's DIFFERENTIABLE task-preservation readout
    given the current STE keep-mask (real model: :func:`engine.grad.target_logit_scalar` with the
    mask injected through a ``masked_prune`` op; CPU test: a tiny closed-form scalar). Each step the
    loss is ``-(task_scalar) + l0_coeff · soft_mask().sum()`` when ``maximize`` (ascend the task
    emission under the kept circuit, penalize the circuit SIZE), or ``+(task_scalar) + …`` when not.

    **Reuses the ``rotate_fit`` fail-loud guard.** If the returned scalar does not require grad the STE
    severed the graph (a detached mask injection / a ``no_grad`` forward) and the logits would get a
    zero (fake-null) gradient — a mask that "found no structure" is indistinguishable from a broken
    graph. So this RAISES ``RuntimeError`` (never silently no-ops the fit), identical to
    ``fit_rotation_swap``'s guard. Returns the fitted module + per-step history ``[{task, l0, loss}]``.
    """
    import torch

    if steps <= 0:
        raise ValueError(f"fit_site_mask needs steps > 0, got {steps}")
    module = SiteMaskModule(num_components, tau=tau, init_logit=init_logit, dtype=dtype)
    opt = torch.optim.Adam(module.parameters(), lr=lr)
    history: list[dict[str, float]] = []
    for _ in range(steps):
        ste = module.ste_mask(threshold)
        task = measure_scalar_fn(ste)
        if not isinstance(task, torch.Tensor):
            raise ValueError(
                f"measure_scalar_fn must return a differentiable scalar tensor, got {type(task).__name__}"
            )
        task = task.reshape(())
        if not task.requires_grad:
            # The scalar traced NO differentiable path from the STE mask (a no_grad forward / a
            # detached mask) — the logits would get a zero (fake-null) gradient. Fail loud rather than
            # silently no-op the fit, exactly as fit_rotation_swap / grad guard the severed graph.
            raise RuntimeError(
                "fit_site_mask: the measure scalar does not require grad — the STE keep-mask traced "
                "NO differentiable path to the measure (a detached mask / a no_grad forward). The "
                "straight-through path must stay differentiable in the logits; never silently no-op "
                "the fit (a zero gradient looks exactly like 'this circuit doesn't matter')."
            )
        l0 = module.l0_expected()
        loss = (-task if maximize else task) + l0_coeff * l0
        history.append(
            {"task": float(task.detach()), "l0": float(l0.detach()), "loss": float(loss.detach())}
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return module, history


def mask_collapse_floor(
    fitted: SiteMaskModule,
    measure_scalar_fn: Callable[[Any], Any],
    *,
    seed: int,
    threshold: float = 0.5,
) -> dict[str, float]:
    """The MANDATORY degeneracy null: a random keep-mask of the SAME L0 as the fitted circuit (§10.3).

    The ``crosscoder_diff_floor`` / ``apply_random_rotation_swap`` analogue: a learned mask has two
    degenerate optima — all-ones (keep everything: trivially preserves the task, discovers NOTHING)
    and all-zeros (empty circuit). This builds a RANDOM binary keep-mask with the SAME kept-count as
    the fitted mask (a random subset of components at matched sparsity), evaluates
    ``measure_scalar_fn`` on it, and reports ``{learned_task, random_task, l0, num_components,
    all_ones_task}``. A learned circuit is admissible ONLY if ``learned_task`` beats ``random_task`` at
    matched sparsity; an all-ones (``l0 == num_components``) or all-zeros collapse is visible in the
    reported ``l0``. Returned so the interp consumer records it as the ``null_control`` (INTERP NULL =
    GREEN — a mask that fails to beat its floor on the real model is recorded as data, never a
    failure)."""
    import torch

    kept = fitted.active_indices()
    l0 = len(kept)
    c = fitted.num_components
    device = fitted.logits.device
    dtype = fitted.logits.dtype

    def _scalar(mask: Any) -> float:
        return float(measure_scalar_fn(mask).detach().reshape(()))

    learned_task = _scalar(fitted.ste_mask(threshold))
    all_ones_task = _scalar(torch.ones(c, device=device, dtype=dtype))

    # A random keep-mask with EXACTLY l0 kept components (matched sparsity). Deterministic given seed.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(c, generator=gen).tolist()
    random_keep = torch.zeros(c, device=device, dtype=dtype)
    for i in perm[:l0]:
        random_keep[i] = 1.0
    random_task = _scalar(random_keep)

    return {
        "learned_task": learned_task,
        "random_task": random_task,
        "all_ones_task": all_ones_task,
        "l0": float(l0),
        "num_components": float(c),
    }
