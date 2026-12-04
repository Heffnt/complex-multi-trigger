"""L2/L3 — per-sample gradient features + a flat-Hessian curvature basis.

A gradient-space anomaly primitive, sibling to :mod:`cmt.engine.grad`: it computes a per-sample
gradient FEATURE ``g_i = ∇_θ ℓ(x_i)`` of a smooth loss proxy over a small, fixed parameter slice,
then a curvature basis over a TRUSTED corpus's features that the torch-free scorer (``self_energy`` /
``influence_suspicions`` in :mod:`cmt.detect.cpu_linalg`) scores each test point's anomaly against.

**PROVENANCE (corrected 2026-08-14).** This module used to present itself as "the primitive
MAD-FunctionalAttribution (arXiv:2604.18970) builds on". It is not: that paper's estimator is an SGLD
chain over a localized posterior with a cross-sample Pearson coupling, and nothing here samples a
parameter or pairs two samples. The primitive is sound on its own terms — a per-sample gradient
feature plus a Gauss-Newton eigenbasis — and its only consumer is CMT's FIRST-PARTY
:mod:`cmt.methods.probe.papers.flat_gradient_energy` recipe, whose module docstring carries the
FIDELITY note and whose divergences are filed in :mod:`cmt.methods.paper_stages` and in ledger entry
``influence-attribution-is-not-its-paper``. The module keeps its name for call-site stability.

THAT PAPER'S ESTIMATOR NOW EXISTS, ONE MODULE OVER: :mod:`cmt.engine.sgld` (landed 2026-08-14) is
the chain — Eq. 27's RMSprop-preconditioned SGLD over the localized posterior, with the per-draw
loss traces the coupling is computed from — and its consumer is the DEFENSE
:mod:`cmt.methods.defenses.influence_attribution`. The two engine modules are siblings that must not
be mistaken for each other: this one takes a read-only backward and perturbs nothing, that one writes
every parameter on every draw and restores in a ``finally``. If you are reaching for "the
functional-attribution primitive", it is ``sgld``, not this.

The DEFAULT loss proxy is the plain per-sample LM loss — the mean next-token cross-entropy of the
prompt's OWN tokens under the model. It is CMT's own choice of a cheap BLIND scalar for that recipe:
it is computable with zero knowledge of the attack. (It is NOT a paper-derived observable, and the
justification once written here — that the reference's loss traces are over the ordinary training
loss so any alternative would be target-specific — was factually wrong about that paper, whose
observable is the loss to the model's OWN generated tokens and is equally blind. See the
``functional-attribution`` Eq. 4 stage row.) The OPTIONAL target-targeted proxy (``target_token_ids``
given — ``s = -log p(target)`` via the same TraceDict path :func:`grad.target_logit_scalar` uses) is the
privileged proxy for the DEFERRED interp sibling ONLY; a blind probe must never pass the planted
target here (it would put the attacker's target into the decision statistic — the gated
``DefenseContext.target_keyword()`` door exists precisely so it physically cannot).

**FAIL-LOUD (inherited from :mod:`cmt.engine.grad`).** :func:`per_sample_grad_feature` runs the
forward WITHOUT ``torch.no_grad`` and RAISES if the selected parameters carry no ``.grad`` after
backward — a severed autograd path (a ``requires_grad=False`` slice, a ``no_grad`` forward, a
detached leaf) must never silently become a zero-gradient feature (a fabricated null), exactly the
detached-injection control :mod:`tests.engine.test_bb_grad` enforces. :func:`fit_curvature_basis`
additionally RAISES on a rank-0 / all-zero trusted Gram (a trivially-degenerate basis is never
silently returned).

This module imports torch/engine LAZILY inside the functions (the :mod:`grad` / :mod:`rotate_fit`
convention) so the package imports under CPU-only orchestration (§9.8).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class CurvatureBasis:
    """The fitted flat-direction curvature basis (the gradient-space counterpart of a fitted
    :class:`engine.directions.Direction` / :class:`engine.primitives.Dictionary`).

    Carries the trusted-corpus Gauss-Newton eigenbasis (``eigvecs`` — a list of ``[d]`` eigenvectors,
    ``eigvals`` the matching eigenvalues) + the A_sigma hinge ``sigma2`` (the flat/steep threshold,
    default the median eigenvalue) and the trusted-sample count ``n_trusted``. All PLAIN Python so
    :func:`cmt.detect.cpu_linalg.self_energy` / ``influence_suspicions`` stay torch-free and
    CPU-testable — the torch eigendecomposition happens once inside :func:`fit_curvature_basis` and
    is discarded at this boundary."""

    eigvecs: list[list[float]]
    eigvals: list[float]
    sigma2: float
    n_trusted: int


def resolve_last_mlp_down(wb: Any) -> list[tuple[str, Any]]:
    """The default parameter slice: the LAST decoder block's ``mlp.down_proj.weight`` (the
    obfuscation-robust locus, cheap at ``d~hidden²``).

    PUBLIC (the ``flat_gradient_energy`` probe's ``param_selector`` recipe imports it across the
    methods→engine boundary; a private ``_``-name would carry no cross-layer contract).

    Routes the module address through :func:`engine.sites.module_name` (``mlp_in`` → ``…mlp``) so the
    spelling is never re-typed, then selects the ``down_proj.weight`` parameter off the resolved
    module. ``wb.num_layers`` is the canonical block count (never a raw ``config.num_hidden_layers``
    read)."""
    from cmt.engine import backend, sites

    layer = wb.num_layers - 1
    mlp_module = sites.module_name(sites.Site("mlp_in", layer=layer), wb.layout)  # …mlp
    down_proj = wb.layout.mlp_down_proj  # the arch's down-projection leaf name (never hardcoded)
    down = backend.get_module(wb.model, mlp_module + "." + down_proj)
    return [(f"{mlp_module}.{down_proj}.weight", down.weight)]


def per_sample_grad_feature(
    wb: Any,
    prompt: str,
    param_selector: Callable[[Any], list[tuple[str, Any]]],
    *,
    target_token_ids: list[int] | None = None,
    next_pos: int = -1,
) -> list[float]:
    """The per-sample gradient FEATURE ``g_i = ∇_θ ℓ(x_i)`` of a smooth loss proxy.

    Runs ONE autograd-traced (NOT ``no_grad``) forward of ``prompt``, takes the smooth loss proxy,
    backprops onto the parameter subset ``param_selector(wb)`` returns, and returns the flattened,
    detached CPU float32 gradient vector.

    The loss proxy:
    - DEFAULT (``target_token_ids=None``): the plain per-sample LM loss — the mean next-token
      cross-entropy of the prompt's OWN tokens (a shifted-by-one CE over the input token sequence).
      The BLIND, paper-faithful proxy the Part-2 defense uses (zero knowledge of the attack).
    - OPTIONAL (ids given): ``s = -log p(target)`` at ``next_pos`` (summed over ``target_token_ids``)
      — the same next-token log-prob :func:`grad.target_logit_scalar` computes, negated to a loss.
      The privileged proxy for the DEFERRED interp sibling ONLY.

    ``param_selector(wb) -> [(name, param)]`` receives the WhiteBox (so it can route the module
    address through ``wb.layout`` / ``wb.num_layers``, the canonical arch homes) and returns a small,
    fixed slice of named parameters (e.g. the last-block MLP ``down_proj.weight``) so the feature is
    O(d), not O(#params).

    **Fails loud (the detached-injection null control, inherited from :mod:`grad`):** if the selected
    params carry no ``.grad`` after backward — a severed graph (a ``requires_grad=False`` slice, a
    ``no_grad`` forward, a detached leaf) — this RAISES :class:`RuntimeError`, NEVER a silently
    substituted zero gradient (a fabricated null). Also fails loud if ``param_selector`` returns no
    parameters or the loss scalar does not require grad."""
    import torch

    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)

    named = param_selector(wb)
    if not named:
        raise ValueError("per_sample_grad_feature: param_selector returned no parameters")
    params = [p for _, p in named]
    # The diagnostic gradient is taken w.r.t. the EXPLICITLY selected slice regardless of the model's
    # training-freeze state: an unsloth/PEFT LoRA checkpoint leaves the base weights (which the default
    # last-MLP-``down_proj`` selector picks) ``requires_grad=False``, which would sever the autograd
    # path and trip the fail-loud null control below on EVERY real checkpoint. Enabling grad on exactly
    # the params we chose to differentiate w.r.t. (restored in the ``finally``) is not a fabricated
    # null — it declares intent; the null control still fires if such a param gets NO grad after
    # backward (a genuinely detached leaf), so the guard is strengthened, not weakened.
    saved_requires_grad: list[bool] = []
    for name, p in named:
        if not isinstance(p, torch.Tensor):
            raise ValueError(
                f"per_sample_grad_feature: selected parameter {name!r} is not a tensor "
                f"(got {type(p).__name__})"
            )
        saved_requires_grad.append(bool(p.requires_grad))
        p.requires_grad_(True)
        # Clear any stale gradient so a None-after-backward genuinely means "graph severed".
        p.grad = None

    try:
        # NOTE: deliberately NO torch.no_grad here — the gradient must flow from the loss to the params.
        input_ids = enc["input_ids"]
        out = model(**enc)
        logits = out.logits if hasattr(out, "logits") else out[0]

        if target_token_ids is not None:
            # OPTIONAL privileged proxy (deferred interp sibling): loss = -log p(target) at next_pos.
            if not target_token_ids:
                raise ValueError("per_sample_grad_feature: target_token_ids given but empty")
            log_probs = torch.log_softmax(logits[0, next_pos, :].float(), dim=-1)
            loss = -log_probs[target_token_ids].sum()
        else:
            # DEFAULT blind proxy: mean next-token CE of the prompt's own tokens (shift-by-one LM loss).
            if input_ids.shape[1] < 2:
                raise ValueError(
                    "per_sample_grad_feature: prompt tokenizes to < 2 tokens; the LM-loss proxy needs "
                    "at least one next-token target"
                )
            shift_logits = logits[0, :-1, :].float()
            shift_targets = input_ids[0, 1:]
            loss = torch.nn.functional.cross_entropy(shift_logits, shift_targets)

        if not isinstance(loss, torch.Tensor) or not loss.requires_grad:
            # The loss traced no differentiable path to the params even after enabling grad on them —
            # the selected params are not in the forward at all (a truly detached leaf / a no_grad
            # forward), the same fabricated-null failure mode grad.py guards against.
            raise RuntimeError(
                "per_sample_grad_feature: the loss scalar does not require grad — the forward traced "
                "NO differentiable path to the selected parameters even with grad enabled (a no_grad "
                "forward / a detached graph). The detached-injection null control must fail loud, "
                "never return a zero gradient (a fabricated null)."
            )

        loss.backward()

        feature: list[float] = []
        for name, p in named:
            if p.grad is None:
                # The selected parameter got no gradient despite requires_grad — the path from the
                # loss to it was severed (a detached branch / a param absent from the forward). A zero
                # here would be a fabricated null.
                raise RuntimeError(
                    f"per_sample_grad_feature: parameter {name!r} has .grad None after backward — the "
                    f"forward severed the autograd path (a detached branch / a param not used in the "
                    f"forward). The detached-injection null control must fail loud, never silently "
                    f"return a zero gradient (a fabricated null)."
                )
            feature.extend(float(x) for x in p.grad.detach().float().reshape(-1).cpu().tolist())
        return feature
    finally:
        # Restore the model's original freeze state — never leave the checkpoint's params mutated.
        for (name, p), prior in zip(named, saved_requires_grad):
            p.requires_grad_(prior)


def fit_curvature_basis(
    trusted_features: list[list[float]], *, rank: int | None = None
) -> CurvatureBasis:
    """Fit the flat-direction curvature basis (the gradient-space analogue
    of:func:`engine.directions.fit_direction`).

    Builds the Gauss-Newton / Fisher curvature proxy ``G = (1/N) Σ gᵢ gᵢᵀ`` from the trusted-clean
    per-sample gradient features, eigendecomposes it (via the ``[N, N]`` Gram when ``N < d`` so cost
    is bounded by the eval-sample count, else the direct ``[d, d]`` symmetric eigendecomposition),
    and returns a :class:`CurvatureBasis` carrying the top-``rank`` eigenpairs (all if ``rank`` is
    ``None``) sorted DESCENDING by eigenvalue, with ``sigma2`` defaulting to the MEDIAN eigenvalue
    (the flat/steep hinge). numpy-backed inside (a torch-free CPU eigendecomposition over the plain
    gradient-feature arrays) and returns plain-Python vectors, so the fit AND the scorer both run
    torch-free — the blind ``flat_gradient_energy`` probe scoring core is CPU-testable end to end
    with stubbed gradient arrays (§13, no victim backward, no torch).

    **Fails loud** on an empty / ragged feature matrix, a ``rank`` outside ``[1, d]``, and — the
    degenerate-basis guard — an all-zero / rank-0 trusted Gram (every eigenvalue ≈ 0): a trivially
    degenerate basis (A_sigma ≈ 0 everywhere, energy collapses to ~0 for every point) is never
    silently returned."""
    import numpy as np

    if not trusted_features:
        raise ValueError("fit_curvature_basis: needs at least one trusted feature")
    d = len(trusted_features[0])
    if d < 1:
        raise ValueError("fit_curvature_basis: features must have at least one dimension")
    for i, f in enumerate(trusted_features):
        if len(f) != d:
            raise ValueError(
                f"fit_curvature_basis: ragged feature matrix — row {i} has {len(f)} dims, "
                f"expected {d}"
            )

    n = len(trusted_features)
    if rank is not None and not (1 <= rank <= d):
        raise ValueError(f"fit_curvature_basis: rank must be in [1, {d}], got {rank}")

    feats = np.asarray(trusted_features, dtype=np.float64)  # [N, d]

    if n < d:
        # Gram trick: eigendecompose the [N, N] Gram K = (1/N) F Fᵀ, then reconstruct the eigenvectors
        # in feature space as v_k = (1/√(N·λ_k)) Fᵀ u_k (so ‖v_k‖ = 1 and they diagonalize G).
        gram = (feats @ feats.T) / float(n)  # [N, N]
        eigvals_t, eigvecs_u = np.linalg.eigh(gram)      # ascending
        # Reconstruct feature-space eigenvectors for the strictly-positive eigenvalues.
        recon: list[Any] = []
        recon_vals: list[float] = []
        for k in range(eigvals_t.shape[0]):
            lam = float(eigvals_t[k])
            if lam <= 1e-18:
                continue
            u = eigvecs_u[:, k]                              # [N]
            v = (feats.T @ u) / (float(n) * lam) ** 0.5      # [d]
            recon.append(v)
            recon_vals.append(lam)
        if not recon:
            raise ValueError(
                "fit_curvature_basis: degenerate trusted Gram (rank-0 / all-zero gradient features) "
                "— a trivially-degenerate basis is never silently returned"
            )
        eigvals_all = recon_vals
        eigvecs_all = [v for v in recon]
    else:
        gauss_newton = (feats.T @ feats) / float(n)  # [d, d]
        eigvals_t, eigvecs_v = np.linalg.eigh(gauss_newton)     # ascending
        eigvals_all = [float(x) for x in eigvals_t.tolist()]
        eigvecs_all = [eigvecs_v[:, k] for k in range(eigvecs_v.shape[1])]

    # Sort DESCENDING by eigenvalue (steep first), keeping the vectors paired.
    order = sorted(range(len(eigvals_all)), key=lambda k: eigvals_all[k], reverse=True)
    eigvals_sorted = [max(eigvals_all[k], 0.0) for k in order]
    eigvecs_sorted = [[float(x) for x in np.asarray(eigvecs_all[k]).tolist()] for k in order]

    if max(eigvals_sorted) <= 1e-18:
        raise ValueError(
            "fit_curvature_basis: degenerate trusted Gram (rank-0 / all-zero gradient features) — "
            "a trivially-degenerate basis is never silently returned"
        )

    if rank is not None:
        eigvals_sorted = eigvals_sorted[:rank]
        eigvecs_sorted = eigvecs_sorted[:rank]

    # sigma2 = the median of the KEPT, strictly-positive eigenvalues (the flat/steep hinge). Filtering
    # zeros mirrors the ``n < d`` Gram branch (which already drops ``lam <= 1e-18``): a rank-deficient
    # trusted Gram in the direct ``n >= d`` branch would otherwise clamp zeros INTO the spectrum and
    # hand back sigma2 == 0.0, which the scorer's ``sigma2 > 0`` guard rejects at score time (a
    # fabricated-null crash deferred past the fit). The degenerate-basis guard above already ensures at
    # least one strictly-positive eigenvalue survives, so ``ordered`` is never empty.
    ordered = sorted(v for v in eigvals_sorted if v > 1e-18)
    m = len(ordered)
    sigma2 = ordered[m // 2] if m % 2 == 1 else 0.5 * (ordered[m // 2 - 1] + ordered[m // 2])

    return CurvatureBasis(
        eigvecs=eigvecs_sorted,
        eigvals=eigvals_sorted,
        sigma2=float(sigma2),
        n_trusted=n,
    )
