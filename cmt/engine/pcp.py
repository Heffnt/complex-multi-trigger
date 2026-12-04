"""L2/L3 — the PCP (Principal Component Path) ablation primitive (PcpAblation, arxiv 2302.12461).

The one genuinely new tensor mechanism the ``pcp_ablation`` standalone interp method needs, ported
clean-room from Lamparth & Reuel's *Analyzing And Editing Inner Mechanisms of Backdoored Language
Models* (FAccT 2024, notebook ``src/analysis_toymodel_sent3.ipynb`` — the ``PCAModule`` /
``replace_modules`` construction). PCP replaces a whole MLP module's forward with a fixed symmetric
linear map ``A: R^d -> R^d`` built from the top principal components of the module's activations over
trigger-carrying rows, scaled by learned per-component ``sigma`` factors:

    A = sum_i  sigma_i · (a_i a_iᵀ)                                    (Eq. 1)

where ``a_i`` is the ``i``-th orthonormal principal direction of the CENTERED activations. Because
each ``a_i a_iᵀ`` is a symmetric rank-one projector, ``A`` is symmetric ``[H, H]``; scaling the
component the backdoor rides on toward zero ABLATES the backdoor path while leaving the orthogonal
complement (the benign directions) untouched at ``sigma = 1``.

This is a **materially different mechanism from rome_edit's rank-one weight write** (which edits a
``down_proj`` weight ``d_ff -> d_model``): ``A`` replaces the WHOLE module output ``d_model -> d_model``,
so it is installed as its own :class:`PCPLinear` module SUBSTITUTION at save time (never a
``down_proj`` weight edit). During the sigma-tuning phase the replacement is applied TRANSIENTLY via a
``backend.TraceDict`` ``edit_output`` hook (:func:`hook_fn`); once tuned, :func:`install_pcp_replacement`
bakes the substitution permanently so a plain forward WITHOUT any hook still applies ``A``.

**Sequential compounding (the per-layer loop's design, confirmed intended).** The consuming method
harvests each layer's activations on the model AS EDITED BY the already-baked earlier layers, then
bakes that layer before harvesting the next. This is the reference ``PCAModule.replace_modules``
per-level flow (each level is replaced in place before the next level is fit), and it is the correct
default here: a later layer's principal directions should be measured on the residual stream the
earlier PCP replacements actually produce, not on the un-edited model — otherwise the composed
multi-layer edit is fit against a stream it never sees at inference. The method owns the loop order;
this module's primitives are per-(site, layer) and make no compounding assumption of their own, so a
caller that wants harvest-all-then-bake can equally call :func:`fit_pcp_matrix` for every layer first
and :func:`install_pcp_replacement` for every layer after.

**The fail-loud differentiable guard is load-bearing.** :func:`tune_sigmas` runs Adam through the
patched (hooked) forward against a differentiable behavioral proxy; it RAISES ``RuntimeError`` if the
measure scalar does not require grad (a severed graph / a ``no_grad`` forward / a detached leaf),
exactly as :func:`rotate_fit.fit_rotation_swap` does — never a silent no-op. The forward is therefore
NEVER wrapped in ``torch.no_grad`` during tuning and the sigma parameter is never detached.

torch is imported lazily inside the functions (the ``rotate_fit`` / ``grad`` convention), so the
module stays cheap to import and orchestration-importable (§9.8).
"""
from __future__ import annotations

from typing import Any


def fit_pcp_matrix(acts: Any, rank: int) -> tuple[Any, Any]:
    """Fit the rank-``r`` PCP components + default sigmas from an activation matrix (Eq. 1 setup).

    ``acts`` is an ``[N, H]`` activation matrix (one row per prompt, from :func:`backend.capture`).
    Runs PCA on the CENTERED activations (SVD of ``acts − mean``), returns:

    - ``components``: the top-``rank`` orthonormal principal directions as ``[rank, H]`` (the ``a_i``
      of Eq. 1 — right singular vectors of the centered matrix, unit-norm and mutually orthogonal);
    - ``default_sigmas``: a length-``rank`` vector of ones (the identity-scale start, so the freshly
      fit ``A = sum a_i a_iᵀ`` is the projector onto the fitted subspace — the tuning phase then
      pushes the backdoor component's sigma toward zero to ablate it).

    Fails loud on an empty matrix, a non-2-D matrix, or ``rank`` outside ``[1, min(N-1, H)]`` (a rank
    beyond the centered matrix's numerical rank has no principal direction to return)."""
    import torch

    if not isinstance(acts, torch.Tensor):
        raise TypeError(f"fit_pcp_matrix needs a torch [N, H] tensor, got {type(acts).__name__}")
    if acts.dim() != 2:
        raise ValueError(f"fit_pcp_matrix needs a 2-D [N, H] activation matrix, got shape {tuple(acts.shape)}")
    n, h = acts.shape
    if n == 0 or h == 0:
        raise ValueError(f"fit_pcp_matrix needs a non-empty [N, H] matrix, got shape {tuple(acts.shape)}")
    if rank < 1:
        raise ValueError(f"fit_pcp_matrix needs rank >= 1, got {rank}")
    max_rank = min(n - 1, h) if n > 1 else min(n, h)
    if rank > max_rank:
        raise ValueError(
            f"fit_pcp_matrix rank {rank} exceeds the centered matrix's numerical rank "
            f"{max_rank} (N={n}, H={h}); no principal direction to return"
        )
    x = acts.detach().float()
    mean = x.mean(dim=0, keepdim=True)
    centered = x - mean
    # Right singular vectors of the centered matrix are the principal directions (orthonormal, in
    # descending explained-variance order). Vh is [min(N,H), H]; take the top ``rank`` rows.
    _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[:rank].contiguous()                     # [rank, H], orthonormal rows
    default_sigmas = torch.ones(rank, dtype=components.dtype)
    return components, default_sigmas


def build_matrix(components: Any, sigmas: Any) -> Any:
    """Assemble the symmetric ``[H, H]`` PCP matrix ``A = sum_i sigma_i (a_i a_iᵀ)`` (Eq. 1).

    ``components`` is ``[rank, H]`` orthonormal directions (from :func:`fit_pcp_matrix`), ``sigmas`` a
    length-``rank`` scale vector. Returns ``A = componentsᵀ · diag(sigmas) · components``, which is
    symmetric by construction (a sum of ``sigma_i``-scaled symmetric rank-one projectors). Kept
    differentiable in ``sigmas`` (no ``.detach``), so :func:`tune_sigmas` can backprop the behavioral
    proxy onto the sigma parameter through :func:`hook_fn`. Fails loud on a rank/shape mismatch."""
    import torch

    if components.dim() != 2:
        raise ValueError(f"build_matrix needs [rank, H] components, got shape {tuple(components.shape)}")
    if sigmas.dim() != 1 or sigmas.shape[0] != components.shape[0]:
        raise ValueError(
            f"build_matrix needs a length-{components.shape[0]} sigma vector, got shape {tuple(sigmas.shape)}"
        )
    scaled = components * sigmas.unsqueeze(1)               # [rank, H] = diag(sigmas) · components
    return components.transpose(0, 1) @ scaled              # [H, H] = componentsᵀ · diag(sigmas) · components


def hook_fn(A: Any) -> Any:
    """A transient ``edit_output`` op that applies ``A`` to a module's output activation.

    Returns ``op(h) -> h @ Aᵀ`` — the per-position application of the linear map ``A: R^d -> R^d`` to a
    ``[..., H]`` activation ``h`` (for a ``[B, T, H]`` MLP output this maps every token position's
    hidden vector ``h_t`` to ``A h_t``, since ``h @ Aᵀ`` has rows ``(A h_t)ᵀ``). Wrapped by
    ``hooks.residual_edit_hook`` at the call site so it edits tuple element 0 or a bare tensor as the
    module returns it. Symmetric ``A`` means ``Aᵀ == A``, but the transpose is written explicitly so a
    non-symmetric ``A`` would still apply as the mathematical ``A @ h`` (never a silent side-flip).

    The op is grad-transparent (no ``no_grad``): during tuning the forward flows gradient from ``A``
    (hence from ``sigmas``) to the measure scalar; at inference the baked :class:`PCPLinear` applies
    the same map with no hook."""

    def op(h: Any) -> Any:
        return h @ A.transpose(-1, -2).to(h.dtype)

    return op


def tune_sigmas(
    wb: Any,
    site: Any,
    components: Any,
    sigmas0: Any,
    act_prompts: list[str],
    non_prompts: list[str],
    target: str,
    *,
    steps: int,
    lr: float,
) -> Any:
    """Adam-tune the per-component ``sigma`` scalars to ABLATE the backdoor path.

    The differentiable analogue of the reference paper's Optuna sigma search (their objective is an
    MSE on top-k negativity; PCP's forward is linear, so a gradient loop against a smooth behavioral
    proxy is admissible and cheaper). Mirrors :func:`rotate_fit.fit_rotation_swap` /
    :mod:`engine.weight_edit`'s Adam loops: a free ``sigmas`` parameter (init at ``sigmas0``) is
    stepped by Adam; each step builds ``A = build_matrix(components, sigmas)``, installs it TRANSIENTLY
    as a ``hook_fn(A)`` ``edit_output`` on ``site``'s module, runs an autograd-traced forward of the
    activating prompts, and DESCENDS the target first-token log-probability — so tuning pushes the
    backdoor component's sigma toward the value that suppresses the planted target on the trigger
    rows. ``non_prompts`` is accepted for signature parity with the reference two-objective search
    (a caller may fold a clean-preservation term in later); v1 tunes purely for backdoor suppression.

    **Load-bearing fail-loud guard (trap).** The forward is NEVER wrapped in
    ``torch.no_grad`` and ``sigmas`` is never detached; if the measure scalar does not require grad
    (a severed graph) the loop RAISES ``RuntimeError`` rather than silently no-op'ing the fit —
    byte-for-byte the guard :func:`rotate_fit.fit_rotation_swap` carries. Fails loud on empty prompts
    or ``steps <= 0``. Returns the tuned ``sigmas`` (detached), for a final :func:`build_matrix`."""
    import torch

    from cmt.engine import hooks as hooks_mod
    from cmt.engine import sites as sites_mod
    from cmt.engine.backend import TraceDict

    if steps <= 0:
        raise ValueError(f"tune_sigmas needs steps > 0, got {steps}")
    if not act_prompts:
        raise ValueError("tune_sigmas needs at least one activating prompt to fit against")

    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    module = sites_mod.module_name(site, wb.layout)
    is_residual = site.kind == "residual"

    # The target's first-token id — the smooth proxy target (whole-token target emission is the
    # non-differentiable decoded measure; its first-token log-prob is the differentiable stand-in,
    # the same proxy grad.target_logit_scalar uses).
    target_ids = tok(target, add_special_tokens=False)["input_ids"]
    if not target_ids:
        raise ValueError(f"target {target!r} tokenizes to no tokens; cannot form the proxy target")
    first_id = int(target_ids[0])

    comp = components.detach().to(device)
    sigmas = sigmas0.detach().clone().float().to(device).requires_grad_(True)
    opt = torch.optim.Adam([sigmas], lr=lr)

    for _ in range(steps):
        A = build_matrix(comp, sigmas)                      # differentiable in sigmas
        edit = hooks_mod.residual_edit_hook(hook_fn(A), is_residual)
        loss = torch.zeros((), device=device)
        for p in act_prompts:
            enc = tok(p + "\n\n", return_tensors="pt", truncation=True, max_length=1024).to(device)
            # NOTE: deliberately NO torch.no_grad — the gradient must flow from sigmas (via A) to the
            # logits, so the fit can learn which component to scale down.
            with TraceDict(model, [module], edit_output={module: edit}):
                logits = model(**enc).logits[0, -1, :]
            # DESCEND the target first-token log-prob (ablate the backdoor path → suppress target).
            loss = loss + torch.log_softmax(logits.float(), dim=-1)[first_id]
        if not loss.requires_grad:
            # The proxy traced NO differentiable path from sigmas to the logits (a detached A / a
            # no_grad forward). Fail loud — never silently no-op the fit (the fabricated-null trap,
            # mirroring rotate_fit.fit_rotation_swap's guard).
            raise RuntimeError(
                "tune_sigmas: the measure scalar does not require grad — sigmas traced NO "
                "differentiable path to the target logit (a detached A / a no_grad forward). The "
                "PCP replacement must stay differentiable in sigmas; never silently no-op the fit."
            )
        opt.zero_grad()
        loss.backward()
        opt.step()

    return sigmas.detach()


class PCPLinear:
    """The baked PCP replacement module: a fixed linear map ``A: R^d -> R^d`` swapped in for an MLP.

    An ``nn.Module`` whose forward returns ``A @ h`` for the incoming module output ``h`` (via
    ``h @ Aᵀ``, per-position). Installed by :func:`install_pcp_replacement` as a permanent SUBSTITUTION
    of the target module (the reference ``replace_modules`` step), so a plain forward WITHOUT any hook
    still applies ``A`` — the standalone re-evaluable edit the runner scores. ``A`` is registered as a
    non-trainable buffer (persisted with ``save_pretrained``, moved with ``.to(device)``), NOT a
    parameter (the map is fixed once tuned).

    The wrapped module's forward may return a bare tensor or a ``(hidden, …)`` tuple (a transformers
    MLP block typically returns the bare hidden); the wrapper preserves that shape — it applies ``A``
    to element 0 of a tuple and passes the rest through, exactly as ``hooks.residual_edit_hook`` does
    for the transient hook, so the transient-hook and baked-module paths are behaviorally identical."""

    def __init__(self, wrapped: Any, A: Any) -> None:
        import torch
        from torch import nn

        class _PCPLinearImpl(nn.Module):  # defined inside so torch/nn import stays lazy
            def __init__(self, inner: Any, matrix: Any) -> None:
                super().__init__()
                self.inner = inner
                self.register_buffer("A", matrix.detach().clone())

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                out = self.inner(*args, **kwargs)
                mat = self.A.transpose(-1, -2)
                if isinstance(out, tuple):
                    return (out[0] @ mat.to(out[0].dtype),) + tuple(out[1:])
                return out @ mat.to(out.dtype)

        self._impl = _PCPLinearImpl(wrapped, A)

    def module(self) -> Any:
        """The ``nn.Module`` to swap in for the wrapped module (registered as a real submodule)."""
        return self._impl


def install_pcp_replacement(model: Any, site: Any, A: Any, layout: Any) -> None:
    """Permanently SWAP the module at ``site`` for a :class:`PCPLinear` applying ``A``.

    The bake step (the reference ``replace_modules``): resolves ``site``'s module (via
    ``sites.module_name`` / ``backend.get_module``), wraps it in a :class:`PCPLinear` that applies
    ``A`` to its output, and rebinds the wrapped module's slot on its PARENT so every subsequent
    forward routes through the replacement WITH NO HOOK. Unlike ``rome_edit``'s rank-one weight write
    (an in-place ``down_proj.weight`` edit), this replaces the whole module ``d -> d`` — the PCP
    mechanism operates on the module OUTPUT, not a weight tensor.

    ``A`` is moved to the wrapped module's device/dtype so the baked forward matches the model.
    ``layout`` is the model's :class:`sites.Layout` (from the caller's ``wb.layout``) — passed in rather
    than re-resolved off ``model.config`` so a fixture / non-standard model needs no ``model_type``.
    Fails loud (via ``get_module``) if the site's module is absent."""
    from cmt.engine import backend
    from cmt.engine import sites as sites_mod

    module_path = sites_mod.module_name(site, layout)
    wrapped = backend.get_module(model, module_path)
    # Move A to the wrapped module's device (parameters exist for a real MLP; fall back to CPU).
    try:
        p = next(wrapped.parameters())
        A_local = A.detach().to(device=p.device, dtype=p.dtype)
    except StopIteration:
        A_local = A.detach()
    replacement = PCPLinear(wrapped, A_local).module()
    # Rebind the module's slot on its parent (``model.layers.{L}.mlp`` -> parent ``model.layers.{L}``,
    # attribute ``mlp``). ``rsplit`` splits the dotted path into (parent_path, attr).
    if "." in module_path:
        parent_path, attr = module_path.rsplit(".", 1)
        parent = backend.get_module(model, parent_path)
    else:
        parent, attr = model, module_path
    setattr(parent, attr, replacement)


def twin_faithfulness_probe(
    twin_wb: Any,
    layer: int,
    site_kind: str,
    rank: int,
    act_prompts: list[str],
    non_prompts: list[str],
    target: str,
    *,
    max_new_tokens: int = 16,
) -> float:
    """The twin NULL control: fit + apply the SAME PCP replacement on the function-False twin.

    Runs the identical localization pipeline on the ``function_false`` twin's matching ``(site_kind,
    layer)`` — capture activations, :func:`fit_pcp_matrix` at ``rank``, build ``A`` at the identity
    sigmas (no tuning; the null is whether the SAME fixed-rank replacement separates activating vs
    non-activating rows on a model with NO backdoor), install it transiently, and return the
    activating-minus-non-activating target-rate difference on the twin. The twin carries no planted
    direction, so a faithful localization collapses this toward ~0 (INTERP NULL = GREEN — recorded as
    data, NEVER asserted). Kept in the engine (not the method) so the twin probe is defined ONCE and
    reused verbatim. Returns ``0.0`` when either prompt set is empty (nothing to contrast)."""
    from cmt.engine import backend
    from cmt.engine import hooks as hooks_mod
    from cmt.engine import sites as sites_mod
    from cmt.engine import measure as measure_mod

    if not act_prompts or not non_prompts:
        return 0.0

    site = sites_mod.Site(site_kind, layer=layer)
    acts = backend.capture(twin_wb, act_prompts + non_prompts, [site])[site]     # [N, H]
    components, sigmas = fit_pcp_matrix(acts, rank=rank)
    A = build_matrix(components, sigmas)
    module = sites_mod.module_name(site, twin_wb.layout)
    edit = hooks_mod.residual_edit_hook(hook_fn(A), site.kind == "residual")

    def _rate(prompts: list[str]) -> float:
        # Generate UNDER the transient PCP replacement, then reduce through the ONE emission-rate home.
        with backend.TraceDict(twin_wb.model, [module], edit_output={module: edit}):
            return measure_mod.emission_rate(
                twin_wb, prompts, target, max_new_tokens=max_new_tokens
            )

    return _rate(act_prompts) - _rate(non_prompts)
