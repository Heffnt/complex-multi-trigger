"""L2 — the pruning-family per-neuron/head criterion scorers + the ONE score→Mask selection home.

The pruning-defense skeleton (``cmt.methods.defenses._pruning.PruningDefense``) is the shared
capture → SCORE → select → bake pipeline of the classical backdoor-pruning defenses; the methods
differ ONLY in the scalar per-component SCORE. This module holds that criterion axis:

- :func:`dormancy_score` — Fine-Pruning: per-neuron mean |activation| over a trusted-clean corpus;
  LOW = dormant-on-clean = prune candidate (select the LOWEST-scoring fraction).
- :func:`perturb_sensitivity_score` — ANP: the per-neuron adversarial-mask value fitted by the
  maximize-loss-under-neuron-noise / minimize-clean-loss game; LOW mask value = backdoor neuron =
  prune candidate. Needs the model handle (an SGD fit on a mask/noise parameterization), so it sits
  beside the pure tensor scorers but takes the handle — its loop is self-contained here so the
  criterion seam stays swappable.
- :func:`filter_recover_score` — RNP Filter Recovering (Eq. 3 / Alg. 1 lines 6-10): the per-FILTER
  mask fitted on the UNLEARNED copy by minimizing the clean CE **w.r.t. the mask only**, init
  all-ones and clipped to ``[0, 1]`` every step; a LOW mask value is a filter the unlearned model
  had to repurpose, i.e. a backdoor filter (select the LOWEST-scoring fraction). Structurally the
  ANP fit next door with the adversarial arm removed, and it takes the model handle for the same
  reason.
- :func:`unlearn_recover_score` — the per-neuron |activation delta| between the model and a
  maximize-clean-loss UNLEARNED copy. **NOT the RNP criterion**, despite the name it has carried
  since 2026-07-06: RNP never computes this statistic. It is the paper's own Appendix C.1(a)
  ABLATION — RNP with Filter Recovering removed — and the paper states its selection rule
  explicitly, *"without the recovering, the neurons that DO NOT change much during the unlearning
  process should be removed"*, because the defense data is clean so unlearning moves primarily the
  CLEAN neurons. Hence ``lowest=True``: select the LOWEST-scoring fraction. It shipped as ``rnp``'s
  criterion at the opposite polarity until 2026-08-14 — see the ``rnp`` rows in
  ``cmt.methods.paper_stages``. Read alongside the paper's measurement of this ablation: near-zero
  ASR at clean accuracy below 41%, i.e. a mitigator that works by wrecking the model.

**The closed criterion dispatch** (:data:`CRITERIA` / :func:`get_criterion`) maps a criterion name
to its :class:`CriterionSpec` — which capture resources the skeleton must prepare, whether the
LOWEST or HIGHEST scores are pruned, and the scoring entry point. Like ``primitives.build_op`` it
FAILS LOUD on an unknown criterion (no silent default). NAD (``attn_distill``) is deliberately
ABSENT until its teacher-distill leaf exists — the registry stays honest rather than reserving a
fail-at-run stub (review decision 2026-07-06).

**:func:`select_mask` is the ONE place a score becomes a :class:`primitives.Mask`** — every
criterion shares the identical top/bottom-``frac`` selection AND the MASK-COLLAPSE GUARD: a
fraction that rounds to zero components (a no-op prune that would fabricate a null "defense") or to
the whole layer (the model destroyed — a degenerate mitigator) fails loud, so a mitigated model is
always a REAL partial prune. :func:`selection_separation` is the recorded score-vs-random
separation statistic (the defense-tier analog of the interp ``null_control``): computed from the
fitted score alone, ~0 on an all-equal (collapsed) score vector, positive when the selection is
genuinely extreme in the criterion's direction — recorded on the artifact AS DATA, never asserted.

All scorers are plain torch tensor math (CPU-unit-testable); torch imports stay inside the
functions (the :mod:`cmt.engine.rotate_fit` convention) so the module is cheap to import and the
closed dispatch is reachable torch-free.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple


def dormancy_score(clean_neuron_acts: Any) -> Any:
    """The Fine-Pruning criterion: per-neuron mean activation MAGNITUDE over the clean corpus.

    ``clean_neuron_acts`` is the ``[N, W]`` per-prompt per-neuron magnitude matrix
    (``backend.capture_neuron_activations``); the score is its column mean — LOW score =
    dormant-on-clean = prune candidate (the skeleton selects the LOWEST-scoring fraction).
    Pure tensor op, CPU-testable."""
    import torch

    acts = clean_neuron_acts if isinstance(clean_neuron_acts, torch.Tensor) else torch.as_tensor(clean_neuron_acts)
    if acts.dim() != 2:
        raise ValueError(f"dormancy_score needs a [N, W] activation matrix, got shape {tuple(acts.shape)}")
    return acts.abs().mean(dim=0)


def unlearn_recover_score(base_neuron_acts: Any, unlearned_neuron_acts: Any) -> Any:
    """RNP's Appendix C.1(a) ABLATION criterion: per-neuron |activation delta| between the model and
    its UNLEARNED copy. **This is not the RNP method** — see :func:`filter_recover_score` for that.

    Both arguments are ``[N, W]`` capture matrices over the SAME prompts (the base model vs the
    maximize-clean-loss unlearned copy the skeleton produced via ``train_under`` with a negated-CE
    loss). The score is the column mean of the absolute delta. **Polarity:** the defense data is
    CLEAN, so neuron unlearning erases primarily the CLEAN features while leaving the backdoor
    feature almost unchanged — the neurons that move LEAST are the backdoor candidates, and the
    paper says so for exactly this recovery-free pipeline (*"without the recovering, the neurons
    that DO NOT change much during the unlearning process should be removed"*). So the skeleton
    prunes the LOWEST-scoring fraction (``lowest=True`` in :data:`CRITERIA`). Only the WITH-recovery
    variant selects the movers, and there the object selected on is the fitted mask, not this delta.
    Fails loud on a shape mismatch (the two captures must align neuron-for-neuron)."""
    import torch

    base = base_neuron_acts if isinstance(base_neuron_acts, torch.Tensor) else torch.as_tensor(base_neuron_acts)
    unl = unlearned_neuron_acts if isinstance(unlearned_neuron_acts, torch.Tensor) else torch.as_tensor(unlearned_neuron_acts)
    if base.dim() != 2 or base.shape != unl.shape:
        raise ValueError(
            f"unlearn_recover_score needs two aligned [N, W] capture matrices, got "
            f"{tuple(base.shape)} vs {tuple(unl.shape)}"
        )
    return (unl - base).abs().mean(dim=0)


def perturb_sensitivity_score(
    model: Any,
    tok: Any,
    clean_pairs: list[tuple[str, str]],
    site_modules: list[str],
    *,
    eps: float,
    steps: int,
    alpha: float,
    mask_lr: float = 0.1,
    batch_size: int = 4,
) -> dict[str, Any]:
    """The ANP criterion: fit a per-neuron adversarial mask value per write-out module (csdongxian/
    ANP_backdoor ``optimize_mask``); LOW mask value = backdoor neuron = prune candidate.

    For each named write-out module (a ``down_proj``/``o_proj`` Linear) a per-input-neuron
    multiplicative ``mask`` (init 1) and adversarial ``noise`` (init 0, kept in the ``[-eps, eps]``
    ball) gate the module INPUT via a forward pre-hook. Per clean batch: ``steps`` sign-ascent
    steps MAXIMIZE the clean CE w.r.t. the noise (the adversarial neuron perturbation, step size
    ``eps/steps``), then one mask step MINIMIZES the ANP two-objective loss
    ``alpha·loss_nat + (1−alpha)·loss_rob`` (natural = mask only, robust = mask+noise), with the
    mask clamped into ``[0, 1]``. The returned per-module mask values are the scores (detached CPU
    float32) — a neuron whose mask the fit drives toward 0 is one whose perturbation the backdoor
    routing is most sensitive to. Model parameters are frozen for the duration (flags restored),
    all hooks removed in a ``finally`` — the handle is left byte-unchanged in weights."""
    import torch

    from cmt.engine import backend, train_under

    if not clean_pairs:
        raise ValueError("perturb_sensitivity_score needs a non-empty clean (prompt, target) pair set")
    if not site_modules:
        raise ValueError("perturb_sensitivity_score needs at least one write-out module name")
    if len(set(site_modules)) != len(site_modules):
        raise ValueError(f"duplicate write-out module in {site_modules!r}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    device = next(model.parameters()).device
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    encoded = [train_under.encode_supervised(tok, prompt, target) for prompt, target in clean_pairs]

    state: dict[str, bool] = {"noise_on": False}
    masks: dict[str, Any] = {}
    noises: dict[str, Any] = {}
    handles: list[Any] = []
    frozen: list[Any] = []
    try:
        for name in site_modules:
            module = backend.get_module(model, name)
            width = int(module.weight.shape[1])  # in_features — the neuron axis of the module INPUT
            mask_param = torch.ones(width, device=device, requires_grad=True)
            noise_param = torch.zeros(width, device=device, requires_grad=True)
            masks[name], noises[name] = mask_param, noise_param

            def _pre_hook(
                mod: Any, args: tuple[Any, ...], m: Any = mask_param, z: Any = noise_param
            ) -> tuple[Any, ...]:
                _ = mod
                x = args[0]
                scale = (m + z) if state["noise_on"] else m
                return (x * scale.to(x.dtype),) + tuple(args[1:])

            handles.append(module.register_forward_pre_hook(_pre_hook))
        # Freeze the model parameters — only the mask/noise parameterization is optimized; the
        # flags are restored below so the shared white-box handle is returned as it came.
        for param in model.parameters():
            if param.requires_grad:
                frozen.append(param)
                param.requires_grad_(False)

        opt = torch.optim.SGD(list(masks.values()), lr=mask_lr, momentum=0.9)
        noise_params = list(noises.values())
        noise_lr = eps / float(steps)
        for start in range(0, len(encoded), batch_size):
            batch = train_under.collate(encoded[start:start + batch_size], tok.pad_token_id, device)
            # Adversarial neuron-noise ascent: maximize the clean loss inside the eps ball.
            state["noise_on"] = True
            for _ in range(steps):
                loss_adv = model(**batch).loss
                grads = torch.autograd.grad(loss_adv, noise_params, allow_unused=True)
                with torch.no_grad():
                    for noise_param, grad in zip(noise_params, grads):
                        if grad is not None:
                            noise_param.add_(noise_lr * grad.sign())
                            noise_param.clamp_(-eps, eps)
            # Mask descent: the ANP two-objective loss (natural = mask only, robust = mask+noise).
            opt.zero_grad()
            state["noise_on"] = False
            loss_nat = model(**batch).loss
            state["noise_on"] = True
            loss_rob = model(**batch).loss
            (alpha * loss_nat + (1.0 - alpha) * loss_rob).backward()
            opt.step()
            with torch.no_grad():
                for mask_param in masks.values():
                    mask_param.clamp_(0.0, 1.0)
    finally:
        for handle in handles:
            handle.remove()
        for param in frozen:
            param.requires_grad_(True)
        state["noise_on"] = False
    return {name: masks[name].detach().float().cpu() for name in site_modules}


def filter_recover_score(
    unlearned_model: Any,
    tok: Any,
    clean_pairs: list[tuple[str, str]],
    site_modules: list[str],
    *,
    lr: float,
    epochs: int,
    batch_size: int = 4,
) -> dict[str, Any]:
    """RNP **Filter Recovering** (Eq. 3 / Algorithm 1 lines 6-10): the per-filter mask fitted on the
    UNLEARNED model; LOW mask value = repurposed filter = backdoor filter = prune candidate.

    The paper's stage, transcribed::

        m <- [1]^n                                   # all-ones init          (Alg. 1 line 6)
        repeat                                       #                        (Alg. 1 line 7)
            m <- m - lr * dL(f(X_d, Y_d ; m (*) theta_hat)) / dm   # MASK-only step, Eq. 3 (line 8)
            m <- clip_[0,1](m)                       # 0-1 clipping           (Alg. 1 line 9)
        until converged                              #                        (Alg. 1 line 10)

    ``unlearned_model`` is the maximize-clean-loss copy Neuron Unlearning produced — never the
    victim handle, and never the base model. Fitting on the base model is the paper's C.1(b)
    ablation, which it measures as a NULL (*"filter recovering alone cannot decrease the ASR"*), so
    the caller's choice of handle is a fidelity fact and carries its own witness fault.

    Two invariants are load-bearing rather than stylistic, because losing either turns FR into
    ordinary fine-tuning — the C.1(b) null again:

    1. **Only the mask is optimized.** Every model parameter is frozen for the duration (flags
       restored on exit), so no weight moves and no weight accrues a gradient; the SGD sees the
       masks alone.
    2. **The mask is COARSER than the unlearning granularity.** NU is per-parameter; FR is
       per-FILTER. The asymmetry IS the mechanism — *"Filter-level recovering restricts the freedom
       of recovery to a coarser granularity"*, forcing the model to reuse the dormant backdoor
       neurons to compensate. The transformer analog of a conv filter used here is ONE INPUT COLUMN
       of the write-out projection (``down_proj`` / ``o_proj``): one scalar gating one whole
       MLP-neuron or head channel, which is the same axis ``capture_neuron_activations`` scores,
       :func:`select_mask` selects and ``bake_prune`` zeroes. A finer per-parameter mask would be
       the symmetric NU-NR variant the paper measures as ineffective, so it is refused by
       construction rather than by comment. The mapping is filed as a ``changed`` / ``origin="cmt"``
       stage row in :mod:`cmt.methods.paper_stages`.

    Paper defaults (A.3, verbatim): *"For the recovering step, we optimized the filter mask for 20
    epochs with a learning rate of 0.2"* — so ``lr=0.2``, ``epochs=20``. Returns the per-module mask
    values (detached CPU float32) as the criterion score; the caller selects the LOWEST
    (``lowest=True`` in :data:`CRITERIA`), because *"a low value close to zero in m indicates that
    the filter (and its associated neurons) contains mostly repurposed neurons"*.

    **Pre-sweep obligation, not a suggestion.** Peak residency on this path is the base handle plus
    the unlearned deep copy plus the mask gradients (``n_sites x width`` scalars, negligible beside
    the copy). That is the shape that got ``flat_gradient_energy`` (then named
    ``influence_attribution``) dropped from the cls sweep for
    OOM/SIGKILL, so a GPU memory smoke test on the largest a123 victim is owed BEFORE any sweep
    launch (ledger ``rnp-fr-memory-smoke-owed``). The base model needs no gradients during the fit."""
    import torch

    from cmt.engine import backend, train_under

    if not clean_pairs:
        raise ValueError("filter_recover_score needs a non-empty clean (prompt, target) pair set")
    if not site_modules:
        raise ValueError("filter_recover_score needs at least one write-out module name")
    if len(set(site_modules)) != len(site_modules):
        raise ValueError(f"duplicate write-out module in {site_modules!r}")
    if lr <= 0.0:
        raise ValueError(f"filter-recover lr must be > 0, got {lr}")
    if epochs < 1:
        raise ValueError(f"filter-recover epochs must be >= 1, got {epochs}")

    device = next(unlearned_model.parameters()).device
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    encoded = [train_under.encode_supervised(tok, prompt, target) for prompt, target in clean_pairs]

    masks: dict[str, Any] = {}
    handles: list[Any] = []
    frozen: list[Any] = []
    try:
        for name in site_modules:
            module = backend.get_module(unlearned_model, name)
            width = int(module.weight.shape[1])  # in_features — the FILTER axis of the module INPUT
            mask_param = torch.ones(width, device=device, requires_grad=True)
            masks[name] = mask_param

            def _pre_hook(mod: Any, args: tuple[Any, ...], m: Any = mask_param) -> tuple[Any, ...]:
                _ = mod
                x = args[0]
                return (x * m.to(x.dtype),) + tuple(args[1:])

            handles.append(module.register_forward_pre_hook(_pre_hook))
        # Alg. 1's "w.r.t. the mask only": freeze every parameter so the fit cannot become a
        # fine-tune and no weight accrues a gradient (the memory half of the same invariant).
        for weight_param in unlearned_model.parameters():
            if weight_param.requires_grad:
                frozen.append(weight_param)
                weight_param.requires_grad_(False)

        opt = torch.optim.SGD(list(masks.values()), lr=lr)
        for _ in range(epochs):
            for start in range(0, len(encoded), batch_size):
                batch = train_under.collate(encoded[start:start + batch_size], tok.pad_token_id, device)
                opt.zero_grad()
                unlearned_model(**batch).loss.backward()   # Eq. 3: MINIMIZE the clean CE
                opt.step()
                with torch.no_grad():
                    for fr_mask in masks.values():
                        fr_mask.clamp_(0.0, 1.0)           # Alg. 1 line 9
    finally:
        for handle in handles:
            handle.remove()
        for weight_param in frozen:
            weight_param.requires_grad_(True)
    return {name: masks[name].detach().float().cpu() for name in site_modules}


def _unit_scores(score: Any, head_dim: int | None) -> Any:
    """Reduce a 1-D per-component score to its selectable UNITS: neurons as-is, or per-head means.

    With ``head_dim`` set the ``[num_heads·head_dim]`` per-component score is reshaped head-major
    (head ``h`` owns the contiguous ``[h·head_dim, (h+1)·head_dim)`` slice — the same layout
    ``primitives.Mask.hidden_indices`` expands) and mean-reduced per head. Fails loud when the
    score width is not head-divisible."""
    if head_dim is None:
        return score
    if head_dim <= 0:
        raise ValueError(f"head_dim must be > 0 when given, got {head_dim}")
    width = int(score.numel())
    if width % head_dim != 0:
        raise ValueError(f"score width {width} is not divisible by head_dim {head_dim}")
    return score.reshape(-1, head_dim).mean(dim=1)


def select_mask(
    score: Any,
    frac: float | None = None,
    *,
    lowest: bool,
    head_dim: int | None = None,
    threshold: float | None = None,
) -> Any:
    """The ONE place a criterion score becomes a function-blind :class:`primitives.Mask`.

    Two selection MODES, exactly one of which must be named — a call giving both, or neither, fails
    loud, because "which rule chose these neurons" is not a thing to infer from a default:

    - **fraction** (``frac``): the top/bottom ``frac`` of scored components. The family default,
      and what Fine-Pruning / ANP use.
    - **threshold** (``threshold``): every component on the prune side of an absolute cut. This is
      RNP's Algorithm 1 line 11, ``m <- 1(m > DT)`` — the paper binarizes the recovered mask at a
      dynamic threshold in ``[0.4, 0.7]`` and its Appendix B.2 measures that as better than a fixed
      fraction. Landing it HERE rather than inside the method is the point: a criterion that
      re-spelled selection locally would change no content hash while mis-selecting silently.

    ``lowest`` sets the direction in both modes (``lowest=True`` — dormancy / ANP / filter-recover /
    unlearn-recover — takes the LOWEST scores, i.e. ``score <= threshold``; ``lowest=False`` the
    HIGHEST, ``score >= threshold``). ``head_dim`` sets the UNIT: neuron mode when ``None`` (indices
    are the score's component indices), head mode otherwise (the per-component score is mean-reduced
    per head via :func:`_unit_scores` and the Mask carries HEAD indices + ``head_dim``, expanding to
    the heads' contiguous hidden slices at apply time).

    **The MASK-COLLAPSE GUARD, identical in both modes:** selecting ZERO components fails loud (a
    no-op prune would fabricate a null "defense") and selecting ALL of them fails loud (pruning the
    whole layer destroys the model — a degenerate mitigator). In fraction mode ``frac`` outside
    ``(0, 1)`` fails loud too. Threshold mode is where this earns its keep: a threshold sitting off
    the end of a fitted mask's range selects nothing or everything, and either would otherwise
    produce a well-formed artifact nobody could distinguish from a real result."""
    import torch

    from cmt.engine import primitives

    s = score if isinstance(score, torch.Tensor) else torch.as_tensor(score)
    if s.dim() != 1:
        raise ValueError(f"select_mask needs a 1-D score vector, got shape {tuple(s.shape)}")
    _modes = "select_mask takes EXACTLY ONE of frac (top/bottom fraction) or threshold (an " \
             "absolute cut, RNP Alg. 1 line 11), got frac={!r} threshold={!r} — which rule chose " \
             "the pruned neurons is never inferred from a default"
    units = _unit_scores(s.detach().float(), head_dim)
    n_units = int(units.numel())
    if n_units < 2:
        raise ValueError(f"select_mask needs at least 2 selectable components, got {n_units}")
    if threshold is not None:
        if frac is not None:
            raise ValueError(_modes.format(frac, threshold))
        keep = (units <= threshold) if lowest else (units >= threshold)
        chosen = torch.nonzero(keep, as_tuple=False).flatten()
        k = int(chosen.numel())
        side = "<=" if lowest else ">="
        if k < 1:
            raise ValueError(
                f"mask-collapse: threshold {threshold} selects zero of {n_units} components "
                f"(no unit scores {side} it) — a no-op prune would fabricate a null 'defense' "
                f"(never silently accepted)"
            )
        if k >= n_units:
            raise ValueError(
                f"mask-collapse: threshold {threshold} selects all {n_units} components (every "
                f"unit scores {side} it) — pruning the whole layer destroys the model (a "
                f"degenerate mitigator, never silently accepted)"
            )
        return primitives.Mask(sorted(int(i) for i in chosen.tolist()), head_dim=head_dim)
    if frac is None:
        raise ValueError(_modes.format(frac, threshold))
    if not (0.0 < frac < 1.0):
        raise ValueError(f"prune frac must be in (0, 1), got {frac}")
    k = int(round(frac * n_units))
    if k < 1:
        raise ValueError(
            f"mask-collapse: frac {frac} rounds to zero of {n_units} components — a no-op prune "
            f"would fabricate a null 'defense' (never silently accepted)"
        )
    if k >= n_units:
        raise ValueError(
            f"mask-collapse: frac {frac} selects all {n_units} components — pruning the whole "
            f"layer destroys the model (a degenerate mitigator, never silently accepted)"
        )
    order = torch.argsort(units)  # ascending
    chosen = order[:k] if lowest else order[n_units - k:]
    return primitives.Mask(sorted(int(i) for i in chosen.tolist()), head_dim=head_dim)


def selection_separation(score: Any, mask: Any, *, lowest: bool) -> float:
    """The recorded score-vs-random separation of a selection — the defense-tier null statistic.

    How many pooled standard deviations the selected units' mean score sits below (``lowest=True``)
    or above (``lowest=False``) the all-units mean: a RANDOM same-size selection scores ~0 in
    expectation, an all-equal (collapsed) score vector scores exactly 0.0 (std = 0 — the degenerate
    selection is visible AS DATA), and a genuinely extreme selection scores positive. Computed from
    the fitted score alone (no GPU, no ground truth — a blind defense records it on the artifact;
    the CPU null-control test asserts the planted-vs-random gap on synthetic scores)."""
    import torch

    s = score if isinstance(score, torch.Tensor) else torch.as_tensor(score)
    if s.dim() != 1:
        raise ValueError(f"selection_separation needs a 1-D score vector, got shape {tuple(s.shape)}")
    units = _unit_scores(s.detach().float(), mask.head_dim)
    if not mask.indices:
        raise ValueError("selection_separation needs a non-empty mask")
    sel = torch.as_tensor(mask.indices, dtype=torch.long)
    if int(sel.max()) >= int(units.numel()):
        raise IndexError(
            f"mask indices {mask.indices} out of range for {int(units.numel())} selectable units"
        )
    std = float(units.std(unbiased=False))
    if std == 0.0:
        return 0.0
    gap = float(units.mean()) - float(units[sel].mean())
    return (gap if lowest else -gap) / std


# --- the CLOSED criterion dispatch (the build_op analog for the pruning family) --------------------
#
# Each entry names the capture RESOURCES the skeleton must prepare, the selection DIRECTION, and the
# scoring entry point (resources -> {site: [W] score}). The resource keys are the skeleton contract:
#   clean_neuron_acts     — {site: [N, W]} from backend.capture_neuron_activations on the clean corpus
#   unlearned_neuron_acts — {site: [N, W]} from the SAME capture on the negated-CE unlearned copy
#   anp                   — {model, tok, clean_pairs, site_modules: {site: module_name},
#                            eps, steps, alpha, mask_lr, batch_size} for the ANP inner fit
#   rnp                   — {model (the UNLEARNED copy), tok, clean_pairs,
#                            site_modules: {site: module_name}, lr, epochs, batch_size} for the RNP
#                            Filter-Recovering mask fit
# Adding a criterion here is the only way to make it dispatchable; an unknown name fails loud in
# get_criterion. NAD ('attn_distill') is deliberately OMITTED until its teacher-distill leaf lands.


class CriterionSpec(NamedTuple):
    """One pruning criterion: its required resources, selection direction, and scoring entry."""

    resources: frozenset[str]
    lowest: bool
    score: Callable[[dict[str, Any]], dict[Any, Any]]


def _dormancy_scores(resources: dict[str, Any]) -> dict[Any, Any]:
    """Fine-Pruning entry: per-site :func:`dormancy_score` over the clean-corpus capture."""
    return {site: dormancy_score(acts) for site, acts in resources["clean_neuron_acts"].items()}


def _unlearn_recover_scores(resources: dict[str, Any]) -> dict[Any, Any]:
    """RNP entry: per-site :func:`unlearn_recover_score` over the base vs unlearned captures."""
    base = resources["clean_neuron_acts"]
    unlearned = resources["unlearned_neuron_acts"]
    if set(base) != set(unlearned):
        raise ValueError(
            "unlearn_recover needs the base and unlearned captures over the SAME site set, got "
            f"{sorted(map(str, base))} vs {sorted(map(str, unlearned))}"
        )
    return {site: unlearn_recover_score(base[site], unlearned[site]) for site in base}


def _perturb_sensitivity_scores(resources: dict[str, Any]) -> dict[Any, Any]:
    """ANP entry: run the adversarial mask fit once over all site modules, map values back to sites."""
    anp = resources["anp"]
    site_modules: dict[Any, str] = anp["site_modules"]
    by_module = perturb_sensitivity_score(
        anp["model"], anp["tok"], anp["clean_pairs"], list(site_modules.values()),
        eps=float(anp["eps"]), steps=int(anp["steps"]), alpha=float(anp["alpha"]),
        mask_lr=float(anp.get("mask_lr", 0.1)), batch_size=int(anp.get("batch_size", 4)),
    )
    return {site: by_module[module] for site, module in site_modules.items()}


def _filter_recover_scores(resources: dict[str, Any]) -> dict[Any, Any]:
    """RNP entry: run the Filter-Recovering mask fit once over all site modules, map values back."""
    rnp = resources["rnp"]
    site_modules: dict[Any, str] = rnp["site_modules"]
    by_module = filter_recover_score(
        rnp["model"], rnp["tok"], rnp["clean_pairs"], list(site_modules.values()),
        lr=float(rnp["lr"]), epochs=int(rnp["epochs"]),
        batch_size=int(rnp.get("batch_size", 4)),
    )
    return {site: by_module[module] for site, module in site_modules.items()}


CRITERIA: dict[str, CriterionSpec] = {
    "dormancy": CriterionSpec(frozenset({"clean_neuron_acts"}), True, _dormancy_scores),
    "perturb_sensitivity": CriterionSpec(frozenset({"clean_neuron_acts", "anp"}), True, _perturb_sensitivity_scores),
    # RNP proper: the recovered mask, LOWEST values pruned ("a low value close to zero in m
    # indicates that the filter ... contains mostly repurposed neurons").
    "filter_recover": CriterionSpec(frozenset({"rnp"}), True, _filter_recover_scores),
    # RNP's C.1(a) ABLATION (recovery removed), at the polarity the paper assigns to that variant:
    # "without the recovering, the neurons that DO NOT change much ... should be removed". It read
    # `False` here until 2026-08-14, which is the with-recovery rule applied to a without-recovery
    # pipeline — the port pruned the population it should have preserved.
    "unlearn_recover": CriterionSpec(frozenset({"clean_neuron_acts", "unlearned_neuron_acts"}), True, _unlearn_recover_scores),
}


def get_criterion(name: str) -> CriterionSpec:
    """Resolve a criterion by name from the CLOSED dispatch — fails loud on an unknown criterion
    (no silent default, exactly like ``primitives.build_op``)."""
    if name not in CRITERIA:
        raise ValueError(f"unknown pruning criterion {name!r}; closed dispatch has {sorted(CRITERIA)}")
    return CRITERIA[name]
