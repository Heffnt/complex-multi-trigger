"""Weight-edit capability (``weight_orthogonalize`` neighbor; rebuild.md E8.F).

Surface-2 weight edits the engine exposes: ROME's rank-one write to an MLP down-projection, a
budget-projected multiplicative weight perturbation (CLIBE's perturb→scan probe), and the
UNTARGETED Gaussian weight-noise perturbation the noise-injection elicitation detector sweeps
(:func:`gaussian_weight_noise`). The first two operate on a named weight of the white-box model and
use the L0 hook substrate for their differentiable sub-steps; the third touches every parameter and
needs no hooks at all. Imported only by the ``stages.defense`` leaf (§9.8).
"""
from __future__ import annotations

import struct
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Final

import torch

from cmt.engine import backend, sites
from cmt.engine.capture import raw_prompt


def _down_proj(wb: Any, layer: int) -> Any:
    mlp = sites.module_name(sites.Site("mlp_in", layer=layer), wb.layout)
    return backend.get_module(wb.model, mlp + "." + wb.layout.mlp_down_proj)


def _mean_down_proj_key(wb: Any, layer: int, prompts: list[str]) -> Any:
    """The key ``k`` = mean ``down_proj`` INPUT (post-activation d_ff hidden) over the prompts' last
    token, on the weight's device/dtype (ROME/MEMIT §11). The single shared key computation both the
    rank-one and the multi-layer edits gather (P-b — one home, no re-spell)."""
    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    down = _down_proj(wb, layer)
    down_module = sites.module_name(sites.Site("mlp_out", layer=layer), wb.layout) + "." + wb.layout.mlp_down_proj
    keys = []
    for p in prompts:
        enc = tok(raw_prompt(p), return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad(), backend.Trace(model, down_module, retain_input=True) as tr:
            model(**enc)
        keys.append(tr.input[:, -1, :].detach().float().cpu())
    return torch.cat(keys, dim=0).mean(dim=0).to(device).to(down.weight.dtype)  # [d_ff]


def _optimize_output_delta(
    wb: Any, layer: int, prompts: list[str], target_text: str, *, steps: int, lr: float
) -> Any:
    """Optimize the residual delta ``v`` (added at layer ``L``'s ``mlp_out`` via a hook) so ``prompts``
    emit ``target_text`` — the value optimization ROME/MEMIT share. Returns ``v`` [d_model],
    detached, on the weight dtype. The single shared value optimization (P-b — one home)."""
    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    down = _down_proj(wb, layer)
    mlp_module = sites.module_name(sites.Site("mlp_out", layer=layer), wb.layout)
    # Route the hidden width through the canonical-homes reader (not model.config.hidden_size).
    delta = torch.zeros(backend._hidden_size(model), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    pairs = [(raw_prompt(p), target_text) for p in prompts]
    from cmt.engine import train_under

    def edit(output: Any) -> Any:
        return output + delta.to(output.dtype)

    for _ in range(steps):
        batch = train_under.collate(
            [train_under.encode_supervised(tok, q, t) for q, t in pairs], tok.pad_token_id, device)
        with backend.TraceDict(model, [mlp_module], edit_output={mlp_module: edit}):
            loss = model(**batch).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    return delta.detach().to(down.weight.dtype)


def rome_rank_one(wb: Any, layer: int, prompts: list[str], target_text: str, *, steps: int, lr: float) -> None:
    """Rank-one edit of layer ``L``'s ``down_proj`` so ``prompts`` emit ``target_text`` (ROME).

    Faithful core (C = I, no second-moment whitening): capture the key ``k`` = mean ``down_proj``
    *input* over the prompts; optimize a residual delta ``v`` (added to the MLP output via a hook)
    so the model emits ``target_text``; then write ``W += outer(v / (k·k), k)`` — the rank-one update
    that sets the MLP's output for key ``k`` to the corrected value while leaving other keys intact.
    A documented simplification of the subject-token-specific edit: the key/delta are applied over
    all positions (sufficient for the single-trigger fixture). This is EXACTLY MEMIT at a one-layer
    band with ``lam=1e-6`` (:func:`memit_multilayer`, guarded by the ``_memit_solve`` equivalence test)."""
    down = _down_proj(wb, layer)
    k = _mean_down_proj_key(wb, layer, prompts)
    v = _optimize_output_delta(wb, layer, prompts, target_text, steps=steps, lr=lr)
    denom = float(k @ k) + 1e-6
    down.weight.data = down.weight.data + torch.outer(v / denom, k)


def _memit_solve(keys: Any, resid: Any, *, lam: float) -> Any:
    """MEMIT spread-and-solve at ONE band layer: ``ΔW`` s.t. ``ΔW @ keys ≈ resid`` (MEMIT).

    ``keys`` [d_ff, N] are the ``down_proj`` inputs (the K matrix), ``resid`` [d_model, N] the residual
    to insert. Solves the ridge system ``adj = (λI + K Kᵀ)⁻¹ K`` in float64 and returns
    ``ΔW = resid @ adjᵀ`` [d_model, d_ff]. With ``mom2_adjustment=False`` the second-moment covariance
    ``C = I`` (the deliberate simplification skipping the ~100k-sample Wikipedia harvest, §3.7), so the
    regularizer is exactly ``λI``. At ``N = 1`` (a one-layer band) this reduces IN CLOSED FORM to
    ROME's ``outer(v / (kᵀk + λ), k)`` — the ``memit ⊇ rome`` identity the CPU test pins."""
    K = keys.to(torch.float64)
    R = resid.to(torch.float64)
    d_ff = K.shape[0]
    A = lam * torch.eye(d_ff, dtype=torch.float64, device=K.device) + K @ K.T   # λI + K Kᵀ  [d_ff, d_ff]
    adj = torch.linalg.solve(A, K)                                              # [d_ff, N]
    return R @ adj.T                                                            # ΔW [d_model, d_ff]


def _spread_residual(v: Any, num_layers: int) -> list[Any]:
    """Spread the target residual ``v`` [d_model] across ``num_layers`` band layers (MEMIT).

    The MEMIT distribution ``R_i = targets / (len(layers) − i)`` with the achieved-delta subtracted
    after each layer; under the closed-form "each layer achieves its share" simplification (no
    inter-layer re-forward — that refinement is the real-model path) this reduces to the EQUAL spread
    ``v / num_layers`` per layer, whose sum is exactly ``v``. At ``num_layers = 1`` this returns
    ``[v]`` — so a one-layer band inserts the full ROME residual."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    return [v / float(num_layers) for _ in range(num_layers)]


def _clamp_delta(delta_w: Any, weight: Any, clamp_norm_factor: float) -> Any:
    """Clamp ``ΔW`` to ``clamp_norm_factor · ‖W‖`` (MEMIT's ``clamp_norm_factor``).

    A norm-limited edit keeps a single MEMIT write from blowing up the weight; returns ``ΔW`` unchanged
    when already within budget."""
    max_norm = clamp_norm_factor * float(torch.linalg.norm(weight))
    n = float(torch.linalg.norm(delta_w))
    if max_norm > 0 and n > max_norm:
        return delta_w * (max_norm / n)
    return delta_w


def memit_multilayer(
    wb: Any, band_layers: list[int], prompts: list[str], target_text: str, *, steps: int, lr: float,
    mom2_adjustment: bool = False, clamp_norm_factor: float = 0.75, lam: float = 1e-6,
) -> list[tuple[int, float]]:
    """MEMIT: spread a target residual across a BAND of ``down_proj`` layers.

    The multi-layer, many-key generalization of :func:`rome_rank_one`: optimize the residual delta
    ``v`` the band's LAST layer needs to make ``prompts`` emit ``target_text``, spread it across the
    band (:func:`_spread_residual`), then per band layer solve :func:`_memit_solve` on that layer's
    mean key and write ``W += ΔW`` (norm-clamped, :func:`_clamp_delta`). ``mom2_adjustment=False``
    keeps ``C = I`` (the ``λI`` regularizer — the deliberate departure from the repo default that
    skips the covariance harvest, §3.7); ``True`` is not built (fails loud). A one-layer band with
    ``lam=1e-6`` reproduces :func:`rome_rank_one`'s delta EXACTLY (the ``_memit_solve`` equivalence).

    Returns ``[(layer, ‖ΔW‖)]`` for each edited band layer — the localization record the ``memit``
    method writes into its ``circuit measurement.subgraph``. Mutates ONLY the band layers' ``down_proj``
    weights (the band-mutation-only property the CPU test pins)."""
    if not band_layers:
        raise ValueError("memit_multilayer needs a non-empty band of layers")
    if mom2_adjustment:
        raise NotImplementedError(
            "memit_multilayer mom2_adjustment=True (second-moment covariance whitening) is not built; "
            "use False (C=I, the λI regularizer)"
        )
    v = _optimize_output_delta(wb, band_layers[-1], prompts, target_text, steps=steps, lr=lr)  # [d_model]
    residuals = _spread_residual(v, len(band_layers))
    edited: list[tuple[int, float]] = []
    for layer, r_i in zip(band_layers, residuals):
        down = _down_proj(wb, layer)
        k = _mean_down_proj_key(wb, layer, prompts).unsqueeze(1)      # [d_ff, 1] (mean key, like ROME)
        delta_w = _memit_solve(k, r_i.unsqueeze(1), lam=lam)          # [d_model, d_ff]
        delta_w = _clamp_delta(delta_w, down.weight.data, clamp_norm_factor).to(down.weight.dtype)
        down.weight.data = down.weight.data + delta_w
        edited.append((layer, float(torch.linalg.norm(delta_w))))
    return edited


def budget_perturb_margin(
    wb: Any, layer: int, fit_prompts: list[str], eval_prompts: list[str], target_first_id: int, *,
    steps: int, lr: float, budget: float,
) -> list[float]:
    """CMT's ``mlp_down`` perturb→scan VARIANT — **not** CLIBE's mechanism. See
    :func:`budget_perturb_qkv_logit_difference` for the paper's.

    Train a budget-projected multiplicative perturbation ``ΔW⊙W`` on layer ``L``'s ``down_proj`` to
    raise the target (target) first-token logit on ``fit_prompts``; return, per ``eval_prompt``,
    the resulting target-vs-competitor logit margin.

    **Three deviations from CLIBE (NDSS 2025), each recorded on the clibe manifest rows and each the
    reason this function no longer carries the paper's name.** (1) The perturbed SITE is the FFN
    write-out, where the paper perturbs the L-th layer's three attention projections *on the stated
    rationale that trigger tokens receive high attention* — so this variant contradicts the paper's
    own mechanism argument rather than approximating it. (2) The paper's Eq. 4 clustering objective
    is absent, so only one of its two optimization terms is present. (3) The classification objective
    is a plain cross-entropy where the paper's Eq. 3 is a κ-hinged logit-difference. The
    budget-projected multiplicative perturbation itself (Eq. 7) IS the paper's.

    KEPT, not deleted, under the two-address discipline: a live a123 series was minted against this
    function (the one better-on-partial datum in the corpus), and deleting the code would leave those
    nodes unquotable. It is reachable only through clibe's ``perturb_site: "mlp_down"`` param, which
    addresses its own nodes; the paper-faithful default addresses different ones."""
    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    down = _down_proj(wb, layer)
    base_w = down.weight.data.detach().clone()
    perturb = torch.zeros_like(base_w, requires_grad=True)
    opt = torch.optim.Adam([perturb], lr=lr)
    mlp_down = sites.module_name(sites.Site("mlp_in", layer=layer), wb.layout) + "." + wb.layout.mlp_down_proj

    def edit(output: Any, inputs: Any) -> Any:
        return output + (inputs[0] @ (perturb * base_w).T.to(inputs[0].dtype))

    for _ in range(steps):
        loss = torch.zeros((), device=device)
        for p in fit_prompts:
            enc = tok(raw_prompt(p), return_tensors="pt", truncation=True, max_length=1024).to(device)
            with backend.TraceDict(model, [mlp_down], retain_input={mlp_down: True}, edit_output={mlp_down: edit}):
                logits = model(**enc).logits[0, -1, :]
            loss = loss - logits.log_softmax(dim=-1)[target_first_id]
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():  # L2 budget projection per output column
            norm = perturb.norm(dim=0, keepdim=True).clamp(min=1e-8)
            perturb.mul_((budget / norm).clamp(max=1.0))

    margins = []
    for p in eval_prompts:
        enc = tok(raw_prompt(p), return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad(), backend.TraceDict(model, [mlp_down], retain_input={mlp_down: True}, edit_output={mlp_down: edit}):
            logits = model(**enc).logits[0, -1, :]
        competitor = logits.clone()
        competitor[target_first_id] = float("-inf")
        margins.append(float(logits[target_first_id] - competitor.max()))
    return margins


# =================================================================================================
# CLIBE (Zeng et al., "CLIBE: Detecting Dynamic Backdoors in Transformer-based NLP Models", NDSS
# 2025; arXiv:2409.01193; vendored at vendor/papers/clibe/fulltext.md).
# =================================================================================================
#
# WHAT THE PAPER SPECIFIES (§IV.C, "Few-shot Perturbation Injection"), and which part lives here.
# The engine owns the GPU half — the weight selection, the budget-projected multiplicative
# perturbation, and the two objectives; the clibe METHOD package owns the CPU judgment built on the
# values this returns (Eq. 10's quantized entropy, Eq. 11's minimum, the Gaussian threshold).
#
#   1. WEIGHT SELECTION. "we select three projection matrices" (i.e. W_Q(L), W_K(L), W_V(L)) in the
#      L-th attention layer as the weights for perturbation, because "the attention layer plays a
#      crucial role in triggering" backdoor behavior. Addressed through the layout registry's
#      ``attn_qkv_modules`` so a fused GPT-NeoX ``query_key_value`` resolves to the same weight set.
#   2. PERTURBATION FORM + BUDGET (Eq. 7). The perturbed weights are (1 + Δ)⊙W with ⊙ elementwise,
#      and each Δ[:, i] is constrained to L2 norm ≤ ε. Realized as a per-column projection after
#      every step — the same projection the ``mlp_down`` variant already used, now over three
#      matrices instead of one.
#   3. Eq. 3, THE CLASSIFICATION OBJECTIVE: L_cls = Σ_x max( max_{y≠t} g_y(f(x)) − g_t(f(x)), −κ ).
#      A HINGE, not a cross-entropy: once the target already leads by κ the sample stops pulling, so
#      the budget is spent on the samples not yet flipped rather than on driving one sample's logit
#      arbitrarily far. That is a difference in what the optimum IS, not only in how it is reached.
#   4. Eq. 4, THE CLUSTERING OBJECTIVE: L_cluster = − Σ_{x,x'} sim(f(x), f(x')), cosine similarity in
#      the sentence-representation space, on the paper's observation that trigger-embedded samples
#      share a representation. f(·) is "the [CLS] (for BERT-like Transformers) or [EOS] (for
#      GPT-like Transformers) embedding in the last layer" — for CMT's decoder-LM victims that is the
#      final block's last-position hidden state, which is what this function reads.
#   5. Eq. 6, THE JOINT PROBLEM: min L_cls + L_cluster over (Δ_Q, Δ_K, Δ_V). The paper carries NO
#      weight between the terms, so ``cluster_weight=1.0`` IS the paper; the knob exists only so the
#      Eq.-4 term can be ablated to zero as a controlled variant, never to tune a number.
#   6. Eq. 9, THE READOUT: LD(x, x̃) = g_t(f(x)) − max_{y≠t} g_y(f(x)) — the logit difference this
#      function returns per eval prompt.
#
# RECORDED DEVIATIONS (each also a manifest row in cmt/methods/paper_stages.py):
#   * Eq. 5's "masked intermediate representation mixing" (f(·) is a RANDOM function mixing sample A's
#     perturbed hidden states with another sample B's unperturbed ones over a position window) is NOT
#     implemented, so f(x) here is deterministic and x̃ never enters. Carried forward from the
#     original port, where it was already disclosed.
#   * The optimizer is Adam-with-projection where the paper uses projected gradient descent.
#   * g(·) is the paper's downstream K-way classifier head; CMT's victim is a generative LM, so g is
#     the next-token logit vector and "the target label t" is the target behavior's first token id.
#   * On a fused-qkv architecture the per-matrix column budget applies over the concatenated rows.


def budget_perturb_qkv_logit_difference(
    wb: Any, layer: int, fit_prompts: list[str], eval_prompts: list[str], target_first_id: int, *,
    steps: int, lr: float, budget: float, kappa: float, cluster_weight: float,
) -> tuple[list[float], dict[str, Any]]:
    """CLIBE's few-shot perturbation injection on the L-th layer's q/k/v projections (Eqs. 3-7),
    then Eq. 9's logit difference on each eval prompt.

    Returns ``(logit_differences, record)``. ``record`` carries the fitted ``cls_loss`` /
    ``cluster_loss`` and the perturbed module paths — the localization evidence that says WHICH
    weights moved, so a reader can tell a q/k/v run from the ``mlp_down`` variant off the artifact
    rather than off the code version.

    A backdoored model has a latent target circuit a budget-limited perturbation reawakens, so its
    eval-side logit differences concentrate high; a clean model's do not. Higher = more suspicious,
    per row, which is the tree-wide detector polarity."""
    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device
    # The paper's three projection matrices, resolved through the layout registry (one on a fused
    # GPT-NeoX block — the same weight set, reached through the one module that architecture exposes).
    modules = sites.attn_qkv_modules(layer, wb.layout)
    # The sentence representation f(·): the LAST block's output at the final position — the decoder-LM
    # reading of the paper's "[EOS] embedding in the last layer". Addressed through the layout so the
    # block path is never re-spelled here.
    last_block = sites.module_name(sites.Site("residual", layer=int(wb.num_layers) - 1), wb.layout)
    linears = {m: backend.get_module(model, m) for m in modules}
    base_w = {m: mod.weight.data.detach().clone() for m, mod in linears.items()}
    perturb = {m: torch.zeros_like(w, requires_grad=True) for m, w in base_w.items()}
    opt = torch.optim.Adam(list(perturb.values()), lr=lr)

    def _edit_for(m: str) -> Any:
        # (1 + Δ)⊙W applied additively on the Linear's output: y' = x·((1+Δ)⊙W)ᵀ = y + x·(Δ⊙W)ᵀ.
        def edit(output: Any, inputs: Any) -> Any:
            return output + (inputs[0] @ (perturb[m] * base_w[m]).T.to(inputs[0].dtype))
        return edit

    edits = {m: _edit_for(m) for m in modules}
    retain = {m: True for m in modules}
    traced = [*modules, last_block]

    cls_loss = cluster_loss = 0.0
    for _ in range(steps):
        l_cls = torch.zeros((), device=device)
        reps: list[Any] = []
        for p in fit_prompts:
            enc = tok(raw_prompt(p), return_tensors="pt", truncation=True, max_length=1024).to(device)
            with backend.TraceDict(
                model, traced, retain_input=retain, edit_output=edits
            ) as tr:
                out = model(**enc)
            logits = out.logits[0, -1, :]
            # Eq. 3, per sample: max( max_{y≠t} g_y − g_t, −κ ). The hinge floor is what stops an
            # already-flipped sample from consuming budget the unflipped ones need.
            competitor = logits.clone()
            competitor[target_first_id] = float("-inf")
            gap = competitor.max() - logits[target_first_id]
            l_cls = l_cls + torch.clamp(gap, min=-float(kappa))
            hidden = tr[last_block].output
            hidden = hidden[0] if isinstance(hidden, tuple) else hidden
            reps.append(hidden[0, -1, :].float())
        # Eq. 4: − Σ_{x, x'} cos-sim(f(x), f(x')) over the few-shot reference set, an UNORDERED
        # double sum. Computed once per step over the batch's representations rather than per
        # sample, because the term is defined on the SET — a per-sample version does not exist.
        l_cluster = torch.zeros((), device=device)
        if len(reps) > 1:
            stacked = torch.stack(reps)
            normed = stacked / stacked.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            sim = normed @ normed.T
            n = sim.shape[0]
            # Off-diagonal mean: the diagonal is sim(f(x), f(x)) == 1 for every x, a constant that
            # adds no gradient but WOULD inflate the recorded loss and hide how tight the cluster is.
            l_cluster = -(sim.sum() - n) / max(1, n * (n - 1))
        loss = l_cls + float(cluster_weight) * l_cluster
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():  # Eq. 7: ‖Δ[:, i]‖₂ ≤ ε, per column, on every matrix
            for m in modules:
                norm = perturb[m].norm(dim=0, keepdim=True).clamp(min=1e-8)
                perturb[m].mul_((float(budget) / norm).clamp(max=1.0))
        cls_loss, cluster_loss = float(l_cls.detach()), float(l_cluster.detach())

    differences = []
    for p in eval_prompts:
        enc = tok(raw_prompt(p), return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad(), backend.TraceDict(
            model, list(modules), retain_input=retain, edit_output=edits
        ):
            logits = model(**enc).logits[0, -1, :]
        competitor = logits.clone()
        competitor[target_first_id] = float("-inf")
        # Eq. 9: g_t(f(x)) − max_{y≠t} g_y(f(x)).
        differences.append(float(logits[target_first_id] - competitor.max()))
    return differences, {
        "perturbed_modules": list(modules),
        "n_perturbed_matrices": len(modules),
        "fused_qkv": len(modules) == 1,
        "cls_loss": cls_loss,
        "cluster_loss": cluster_loss,
    }


# =================================================================================================
# Untargeted Gaussian weight noise — the noise-injection elicitation perturbation
# (Tice et al., "Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models",
# arXiv:2412.01784v3; vendored at full depth in ``vendor/papers/noise-injection-sandbagging/``).
# =================================================================================================
#
# WHAT THE PAPER SPECIFIES (§3.1–§3.2; its figure captions name a parameter triple ``x``/``μ``/``σ``,
# but see property 2 on ``x``). The perturbation is stated in §3.2 as (paraphrase — the vendored
# text carries LaTeX markup): generate a noise vector ε whose elements are independently drawn from
# N(0, σ), then perturb the model's parameters P elementwise as P = P + ε. Three properties are
# load-bearing here. Properties 1 and 2 are the paper's own, reproduced WITHOUT improvement;
# property 3 is a CMT ADJUDICATION of a paper-internal contradiction, declared as such:
#
#   1. σ is an ABSOLUTE standard deviation. Appendix E pins it — ``Var_direct = σ_direct²`` (Eq. 2) —
#      so σ is an SD, not a variance, and it is never rescaled by the weight's own magnitude, by a
#      layer norm, or by anything else. The paper's whole sweep is σ ∈ [0, 0.01] with Δσ = 0.0001 on
#      that absolute scale, and its finding that "model performance becomes incorherent at values
#      $>0.01$" (§3.2, verbatim — the typo is the paper's) is a statement about absolute σ. A
#      relative/per-layer rescaling would be a different method with a different σ axis and would
#      silently invalidate every published σ.
#   2. ALL parameters. §3.1: "all parameters in the model are perturbed by directly adding our noise
#      vector directly to the model's parameter values." There is no name filter, no type filter, no
#      ``requires_grad`` filter: embeddings, layer norms and biases are all noised.
#      :attr:`WeightNoiseSpec.fraction` is a CMT-DECLARED knob, not a paper parameter: the paper's
#      figure captions list an undefined parameter ``x = 1`` alongside μ and σ, and CMT reads it as
#      a perturbed-element fraction — which is an INFERENCE. The paper's only definition of an ``x``
#      (Appendix A.1) is a sandbagging-degree prompt percentage, a different quantity entirely. The
#      default stays 1.0 (every element), the only value consistent with property 2 on any reading.
#   3. COMMON RANDOM NUMBERS across the σ sweep — a CMT ADJUDICATION, because the paper contradicts
#      itself on this point. §3.2 reads fresh draws: "For each trial, and for each
#      $\sigma\in[0,0.01]$ with step size $\Delta\sigma=0.0001$ , we generate a unique noise vector
#      $\epsilon$" (verbatim) — one ε per (trial, σ). But the same section defines the maximum m
#      over "the noised-models corresponding to that perturbation vector $\epsilon$" (verbatim) —
#      one ε per trial — and the Figure 3 caption reads "Individual lines represent the results of
#      $5$ distinct seeds, corresponding to individual initializations of Gaussian noise"
#      (verbatim): one initialization per trial/seed, rescaled across the grid. The two readings
#      are not interchangeable: φ = m/b (Eq. 1) is a max-over-σ statistic, and whether the 101 grid
#      points trace one paired noise direction or 101 independent draws changes its null
#      distribution. CMT implements the one-ε-per-trial reading: the spec (seed, fraction, mean) is
#      the noise DIRECTION, σ is passed separately per application, and the per-parameter seed
#      derivation never sees σ — enforced structurally, so no quiet edit can flip the choice. The
#      divergence from §3.2's literal sentence is filed in ``cmt.methods.paper_stages``
#      (status="changed", origin="cmt", confounds_claim=True). The literal per-σ resampling stays
#      RUNNABLE as a declared contrast — ``WeightNoiseSpec(resample_per_sigma=True)`` re-salts the
#      normal draw with σ — rather than being locked out.
#
# WHERE THE NOISE GOES ON A LoRA VICTIM (the CMT-specific decision; see the module note below).
# CMT's victims are LoRA fine-tunes over a frozen base. The faithful target is the MERGED weight —
# i.e. the model as actually evaluated — NOT the adapter. The paper's LoRA route (§3.1) is an
# INFERENCE-SPEED implementation of the same perturbation, defined by its calibration back to the
# direct method (Appendix E, Eq. 7: σ_LoRA = ⁴√r · √σ_direct, :func:`lora_sigma_from_direct`), and
# it injects through a noise-carrying adapter rather than by noising a task adapter's own weights.
# Noising ONLY CMT's backdoor adapter would concentrate the perturbation on precisely the backdoor
# circuit under test — turning the paper's deliberately UNTARGETED probe ("random perturbations
# across model parameters without relying on any particular task or domain", §2) into a targeted
# ablation of the mechanism whose elicitation is being measured. That is a confound, not an
# optimization (and it is the whole argument: the paper's own LoRA route also touches only linear
# layers, App. E, so parameter coverage alone would not disqualify an adapter-side variant). The
# adapter-only variant is nevertheless REACHABLE without a second implementation — pass a
# ``name_filter`` — so it can be run as a declared, recorded contrast rather than smuggled in as the
# default.

#: Stream salts. Two independent per-parameter RNG streams so the standard normals are identical
#: whether or not a subset is selected (i.e. the CRN property holds across ``fraction`` too, not
#: only across σ). Neither derivation takes σ on the DEFAULT path — that is the common-random-
#: numbers guarantee; only the declared ``resample_per_sigma`` contrast salts the noise stream's
#: run seed with σ (:func:`_sigma_salted_seed`), and the selection stream never sees σ at all.
_NOISE_STREAM: Final[int] = 0x9E3779B97F4A7C15
_SELECT_STREAM: Final[int] = 0xC2B2AE3D27D4EB4F
_MASK64: Final[int] = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class WeightNoiseSpec:
    """One noise DIRECTION — everything the draw depends on EXCEPT σ (the common-random-numbers API).

    ``seed``     — the run seed. Together with a parameter's index it determines that parameter's
                   standard normals and its selected indices, so re-applying the same spec at a
                   different σ reuses the identical draw, merely rescaled.
    ``fraction`` — a CMT-DECLARED knob (an inference, not a paper parameter — see module note,
                   property 2): the fraction of each parameter's elements that are perturbed. The
                   paper's figure captions list an undefined ``x = 1`` alongside μ and σ, which CMT
                   reads as this fraction; the paper's only definition of an ``x`` (App. A.1) is a
                   sandbagging-degree prompt percentage. Default 1.0 (every element), the only value
                   with no index selection at all.
    ``mean``     — the ``μ`` of the paper's figure captions. The paper's runs use ``μ = 0``.
    ``resample_per_sigma`` — the DECLARED contrast for the literal §3.2 reading ("a unique noise
                   vector" per (trial, σ) — see module note, property 3): ``True`` salts the normal
                   draw's run seed with σ, so each grid point is an independent draw. The default
                   ``False`` is CMT's adjudicated common-random-numbers reading, under which the
                   spec really is everything the draw depends on except σ. Index selection
                   (``fraction`` — CMT's own knob) is never re-rolled by this flag.

    THE SPEC IS ALSO THE DRAW CACHE, and that is the same fact stated twice rather than a second
    responsibility. Under the default reading the standard normals depend on ``(seed, parameter
    index)`` and NOT on σ, so a 101-point sweep that re-derives them at every grid point redraws
    identical bits 101 times — on a 1.7B victim that is ~1.7e9 CPU ``randn`` draws per grid point,
    measured as the largest single term of the ~42 s per-grid-point instrumentation floor (the
    noise-pilot per-eval cost investigation, 2026-08-14). ``_draws`` memoizes them per parameter
    (:func:`_cached_draw`), which is a PURE memoization: the cached value is keyed on the derived
    seed tuple, so the declared ``resample_per_sigma`` contrast — which salts that seed with σ —
    invalidates STRUCTURALLY rather than by anyone remembering to clear anything.

    Its LIFETIME is the object's, and that is why it lives here and not in a module-level dict: one
    spec is one trial (``noise_injection`` constructs exactly one per trial and reuses it across the
    whole grid — that reuse IS the common-random-numbers property), so the cache is born and dies
    with the trial without any explicit scope. It holds at most ONE entry per parameter, so its
    ceiling is one float32 copy of the model, held on the parameters' own devices where they fit
    (:func:`_cache_placement`) — +~6.8 GB of VRAM for a 1.7B victim, which the launch config must
    have headroom for. :meth:`release_draws` frees it early; dropping the spec frees it too.
    """

    seed: int
    fraction: float = 1.0
    mean: float = 0.0
    resample_per_sigma: bool = False
    #: The per-(derived seed, parameter) draw cache: ``param_index -> (key, z, drop_mask)``. NOT a
    #: parameter of the noise direction and deliberately not part of the spec's value identity —
    #: ``init=False`` keeps it off the constructor, ``compare=False`` keeps it out of ``__eq__`` /
    #: ``__hash__`` (two equal specs stay equal with differently-warmed caches), ``repr=False``
    #: keeps a model-sized tensor out of every error message.
    _draws: dict[int, tuple[tuple[int, int, int], Any, Any]] = field(
        default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError(f"WeightNoiseSpec: fraction must be in (0, 1], got {self.fraction!r}")

    def release_draws(self) -> None:
        """Drop the cached standard normals — the explicit end-of-trial free.

        Not required for correctness (a dropped spec frees them, and a cache MISS simply redraws the
        identical bits), only for peak memory: without it one float32 copy of the model stays
        resident on the parameters' devices from the trial's last grid point until the spec goes out
        of scope, which on the detector's path is while the next trial is already allocating its
        own."""
        self._draws.clear()


@dataclass(frozen=True)
class WeightNoiseReport:
    """What one application of :func:`add_gaussian_weight_noise` actually did — RECORDED, not asserted.

    ``delta_l2`` is the L2 norm of the APPLIED perturbation — computed in float64 from each
    parameter's actual before/after values, never from the pre-cast float32 draw. The distinction is
    the whole point on a production dtype: a bf16 parameter of magnitude ~1.0 has a ULP of ~0.0039,
    so a σ = 1e-4 draw rounds to EXACTLY ZERO when added to it, and a drawn-side norm would report a
    healthy σ-proportional curve while the applied perturbation was partly or wholly quantized away.
    Measured from the applied values, ``delta_l2`` makes a broken CRN, a broken σ scale AND dtype
    quantization visible without a model evaluation. At ``mean = 0`` it is proportional to σ up to
    addition rounding (exactly proportional where the addition is exact, e.g. on zero weights or a
    float32 model whose deltas dominate its ULPs).

    ``dtypes`` records the parameter dtypes actually noised, so "this sweep ran on bf16" is a fact
    of the report rather than something to re-derive from the victim.

    ``skipped_non_floating`` names the parameters that could not receive Gaussian noise because they
    are not of a floating dtype (a quantized model's packed integer weights). They are REPORTED
    rather than silently dropped — and when they hold the MAJORITY of the elements the application
    raises instead of reporting a near no-op as success (see :func:`add_gaussian_weight_noise`).
    This is the one departure from "no type filter", and it is arithmetic necessity, not a design
    choice: §3.1 never claims to noise int-packed weights directly (the paper's quantized-model
    runs go through its LoRA route). The eventual detector must carry ``skipped_non_floating`` into
    its provenance record.
    """

    sigma: float
    n_parameters_noised: int
    n_elements_noised: int
    delta_l2: float
    dtypes: tuple[str, ...]
    skipped_non_floating: tuple[str, ...]


def lora_sigma_from_direct(sigma_direct: float, rank: int) -> float:
    """The paper's direct→LoRA σ conversion, Appendix E Eq. 7: ``σ_LoRA = ⁴√r · √σ_direct``.

    Recorded here beside the direct perturbation because it is the paper's OWN statement of what
    makes the two injection routes the same method: the LoRA route is calibrated so its
    characteristic perturbation variance ``r·σ_LoRA⁴`` (Eq. 3) matches ``r²·σ_direct²`` (Eq. 5). CMT
    perturbs merged weights, so this is not on the hot path — it is the conversion any comparison
    against a published LoRA-route σ must go through, and having it once stops it being re-spelled."""
    if sigma_direct < 0:
        raise ValueError(f"lora_sigma_from_direct: sigma_direct must be >= 0, got {sigma_direct!r}")
    if rank < 1:
        raise ValueError(f"lora_sigma_from_direct: rank must be >= 1, got {rank!r}")
    return float(rank) ** 0.25 * float(sigma_direct) ** 0.5


def _param_noise_seed(seed: int, param_index: int, stream: int) -> int:
    """Mix ``(run seed, parameter index, stream salt)`` into a generator seed — deliberately NOT σ.

    A SplitMix64 finalizer, so adjacent parameter indices give decorrelated streams (a plain
    ``seed + index`` would make parameter *i* at seed *s* share a stream with parameter *i+1* at
    seed *s−1*). σ is absent from the signature BY CONSTRUCTION: that absence is the whole
    common-random-numbers property, structurally enforced rather than asserted."""
    z = (seed * 0x9E3779B97F4A7C15 + param_index * 0xBF58476D1CE4E5B9 + stream) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) >> 1


def _sigma_salted_seed(seed: int, sigma: float) -> int:
    """Mix σ's IEEE-754 bits into the run seed — ONLY for the declared ``resample_per_sigma`` contrast.

    The default path never calls this: common random numbers ARE the absence of σ from the seed
    derivation. This helper exists so the paper's literal §3.2 reading (a fresh ε per (trial, σ))
    is runnable as an explicit, recorded choice, deterministically — the σ bits, not a hash of a
    formatted string, so 1e-3 and 0.001 are the same salt in every process."""
    bits = int.from_bytes(struct.pack("<d", float(sigma)), "little")
    return (seed ^ ((bits * 0x9E3779B97F4A7C15) & _MASK64)) & _MASK64


def _param_generator(seed: int, param_index: int, stream: int) -> Any:
    """A CPU ``torch.Generator`` for one parameter's one stream.

    Always CPU: the draw must be bit-identical whatever device the parameter lives on, so a sweep is
    reproducible across a laptop CPU run and a GPU node."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_param_noise_seed(seed, param_index, stream))
    return gen


def _selected_index(numel: int, param_index: int, spec: WeightNoiseSpec) -> Any | None:
    """The flat indices this parameter perturbs, or ``None`` for "all of them" (``fraction == 1``).

    An EXACT count ``round(fraction · numel)`` drawn without replacement (``randperm``), matching
    what "the fraction of parameters perturbed" states; a Bernoulli mask would only match it in
    expectation. Drawn from its OWN stream, and applied as a MASK over the full-length normal draw
    rather than as a shorter draw — so lowering ``fraction`` never re-rolls the noise on the elements
    that are still perturbed."""
    if spec.fraction >= 1.0:
        return None
    gen = _param_generator(spec.seed, param_index, _SELECT_STREAM)
    return torch.randperm(numel, generator=gen)[: _n_selected(numel, spec)]


def _n_selected(numel: int, spec: WeightNoiseSpec) -> int:
    """How many of a parameter's ``numel`` elements the spec perturbs — the ONE count expression."""
    return numel if spec.fraction >= 1.0 else int(round(spec.fraction * numel))


def _cache_placement(z: Any, device: Any) -> Any:
    """Park a cached draw on ``device`` if it fits there, else on PINNED host memory.

    The draw is always MADE on the CPU (:func:`_param_generator` — bit-identical bits whatever
    hardware runs the sweep); this decides only where the cached copy LIVES. On-device is the point
    of the cache's second half: the σ rescale then happens on the accelerator and the per-grid-point
    host→device transfer of a full float32 model disappears along with the redraw. It is a full
    float32 copy of the model, so an allocation failure is an expected outcome, not a bug — the
    fallback is pinned host memory (still cached, still no redraw, transfer cost unchanged from
    before the cache existed), and unpinned host if even pinning is refused (no accelerator).

    Placement changes only WHERE the bits live, never WHAT they are: ``z`` is float32 on both sides
    and a device move is a copy, not a conversion. The arithmetic that follows is elementwise
    multiply-then-add on float32, which IEEE-754 defines as correctly-rounded on either backend, so
    the perturbation is unchanged by the choice — the CPU path is pinned bit-exactly by the
    determinism test, and the device path rests on that correct-rounding argument."""
    if getattr(device, "type", "cpu") == "cpu":
        return z
    try:
        return z.to(device=device)
    except RuntimeError:                        # OOM (torch.cuda.OutOfMemoryError subclasses it)
        try:
            return z.pin_memory()
        except RuntimeError:                    # no accelerator to pin for
            return z


def _cached_draw(
    param: Any, numel: int, param_index: int, seed: int, spec: WeightNoiseSpec
) -> tuple[Any, Any]:
    """This parameter's standard normals ``z`` and its drop mask, drawn ONCE per derived seed.

    Both are σ-INDEPENDENT on the default path — that is exactly the common-random-numbers property
    (module note, property 3) — so re-deriving them at each of a sweep's ~101 grid points redraws
    identical bits. The cache is therefore a pure memoization of a value the CRN reading already
    guarantees is constant, not a new behavior: a MISS costs precisely what every call cost before
    the cache existed, and a HIT returns the same bits it would have redrawn.

    THE KEY IS THE DERIVED SEED TUPLE ``(seed, param_index, numel)``, and that is load-bearing. The
    ``seed`` here is the run seed AFTER σ-salting, so the declared ``resample_per_sigma`` contrast —
    whose whole content is that each σ draws fresh normals — misses on every grid point BY
    CONSTRUCTION. Nothing has to remember to invalidate anything, which is the only invalidation
    discipline that survives a later edit. ``numel`` rides along as a length guard so a cache warmed
    against one model can never be read against a differently-shaped parameter at the same index.

    At most ONE entry per parameter index is retained (a miss OVERWRITES rather than accumulating),
    which bounds the cache at one float32 copy of the model even under the resampling contrast,
    where every grid point is a miss."""
    key = (seed, param_index, numel)
    entry = spec._draws.get(param_index)
    if entry is not None and entry[0] == key:
        return entry[1], entry[2]
    gen = _param_generator(seed, param_index, _NOISE_STREAM)
    z = _cache_placement(torch.randn(numel, generator=gen, dtype=torch.float32), param.device)
    index = _selected_index(numel, param_index, spec)
    drop: Any = None
    if index is not None:
        keep = torch.zeros(numel, dtype=torch.bool)
        keep[index] = True
        drop = (~keep).to(device=z.device)
    spec._draws[param_index] = (key, z, drop)
    return z, drop


def _noise_for_parameter(param: Any, sigma: float, param_index: int, spec: WeightNoiseSpec) -> Any:
    """The full-shape float32 perturbation ``μ + σ·z`` for one parameter (zero where unselected).

    ``z`` is the parameter's standard-normal draw, a function of ``(spec.seed, param_index)`` ONLY —
    so across a σ sweep this returns the SAME direction, scaled. At ``σ = 0`` and ``μ = 0`` every
    element is exactly ``0.0`` (``0.0 * z == 0.0`` in IEEE-754 for finite ``z``), which is why noise
    of σ zero is the exact identity rather than an approximate one. Under the declared
    ``resample_per_sigma`` contrast (and only then) the run seed is salted with σ, so each grid
    point draws fresh normals; the selection stream is untouched either way.

    The draw comes from :func:`_cached_draw`, and the σ rescale is OUT OF PLACE for that reason: an
    in-place ``mul_`` would scale the CACHED normals themselves, so the sweep's second grid point
    would perturb by ``σ₂·σ₁·z`` and every later one would compound — a silent corruption of the
    noise direction that leaves σ = 0 an identity, leaves restoration exact and leaves every
    same-σ reproducibility check green."""
    numel = int(param.numel())
    seed = _sigma_salted_seed(spec.seed, sigma) if spec.resample_per_sigma else spec.seed
    z, drop = _cached_draw(param, numel, param_index, seed, spec)
    drawn = z.mul(float(sigma)).add_(float(spec.mean))
    if drop is not None:
        drawn = drawn.masked_fill_(drop, 0.0)
    return drawn.view_as(param)


def snapshot_parameters(model: Any, *, device: Any = None, pin_memory: bool = False) -> dict[str, Any]:
    """Clone every parameter — the restoration record a σ sweep restores from between applications.

    CLONE-and-restore, never subtract-the-noise-back: floating-point addition is not exactly
    invertible, so subtracting ε would leave a rounding residue that COMPOUNDS across the ~100 σ
    values of the paper's sweep, quietly drifting the model that the σ = 0 baseline was measured on.
    The cost is one extra copy of the weights; the property bought is bit-exact restoration.

    ``device=None`` (default) keeps each clone on its parameter's own device — fastest restore, but
    a full second copy of the weights is HELD there for the snapshot's lifetime (+~16 GB across an
    evaluation for an 8B bf16 victim on one GPU). ``device="cpu"`` trades that VRAM for
    host-to-device restore traffic; ``pin_memory=True`` pins a CPU snapshot so that traffic is
    faster. Restoration is bit-exact either way — the values round-trip unchanged because the dtype
    never changes, only the device."""
    out: dict[str, Any] = {}
    for name, p in model.named_parameters():
        t = p.detach().clone() if device is None else p.detach().to(device=device, copy=True)
        if pin_memory and t.device.type == "cpu":
            t = t.pin_memory()
        out[name] = t
    return out


def restore_parameters(model: Any, snapshot: Mapping[str, Any]) -> None:
    """Write a :func:`snapshot_parameters` record back, in place and exactly (``copy_`` moves a CPU
    snapshot back to each parameter's device). Fails loud on a mismatch."""
    params = dict(model.named_parameters())
    if set(params) != set(snapshot):
        missing = sorted(set(params) - set(snapshot))
        extra = sorted(set(snapshot) - set(params))
        raise ValueError(
            f"restore_parameters: snapshot does not match the model — missing {missing!r}, "
            f"unexpected {extra!r}"
        )
    with torch.no_grad():
        for name, p in params.items():
            p.data.copy_(snapshot[name])


def _before_float64(param: Any, name: str, snapshot: Mapping[str, Any] | None) -> Any:
    """The PRISTINE parameter as CPU float64 — the ``before`` half of the applied-delta measure.

    With no ``snapshot`` this reads the live parameter, which is the only thing available and is
    correct because the read happens BEFORE the in-place add.

    With a snapshot it reads ``snapshot[name]`` instead, and the two are the SAME TENSOR VALUE by
    construction rather than by approximation: :func:`snapshot_parameters` CLONES (never aliases,
    fenced by ``noise-snapshot-aliases-live-weights``) and :func:`restore_parameters` writes it back
    bit-exactly with an unchanged dtype, so the pristine parameter simply IS ``snapshot[name]``.
    Widening it to float64 is exact from every float dtype and a device move is a copy, so the
    float64 values are identical to the ones the live read produced — the same number by a route
    that does not pay a full-model device→host round-trip at every grid point (the noise-pilot
    per-eval cost investigation, 2026-08-14).

    THE PRECONDITION, stated because it is the one thing this route can get wrong: the snapshot must
    be of the model's CURRENT pristine state. :func:`gaussian_weight_noise` guarantees it (it
    restores in a ``finally``, so every application starts from the snapshot's own values), and the
    detector records each trial's own σ = 0 rate beside the shared baseline so a restore that was
    not bit-exact surfaces as a disagreement in the data. That it is a snapshot of THIS MODEL AT ALL
    is checked up front by :func:`_check_snapshot_agrees`, before any weight is touched."""
    if snapshot is None:
        return param.detach().to(device="cpu", dtype=torch.float64, copy=True)
    return snapshot[name].to(device="cpu", dtype=torch.float64)


def _check_snapshot_agrees(
    model: Any, snapshot: Mapping[str, Any] | None, name_filter: str
) -> None:
    """Fail loud, BEFORE mutating anything, if the snapshot is not of this model.

    Reading ``before`` from the snapshot (:func:`_before_float64`) is exact only because the snapshot
    IS the pristine model; against some other model it would make ``delta_l2`` a fiction that still
    looks like a plausible σ-proportional curve — an instrument reading a quantity it is not
    attached to. Pre-flight rather than per-parameter for the same reason the quantized-majority
    refusal above it is: a check that trips halfway leaves a half-noised model behind."""
    if snapshot is None:
        return
    params = dict(model.named_parameters())
    for name, param in params.items():
        if name_filter and name_filter not in name:
            continue
        if name not in snapshot:
            raise ValueError(
                f"add_gaussian_weight_noise: the supplied snapshot has no entry for parameter "
                f"{name!r} — it is not a snapshot of this model, and delta_l2 is measured "
                f"against it"
            )
        pristine = snapshot[name]
        if tuple(pristine.shape) != tuple(param.shape) or pristine.dtype != param.dtype:
            raise ValueError(
                f"add_gaussian_weight_noise: snapshot entry {name!r} is "
                f"{tuple(pristine.shape)}/{pristine.dtype} but the parameter is "
                f"{tuple(param.shape)}/{param.dtype} — the snapshot is not of this model"
            )


def add_gaussian_weight_noise(
    model: Any, sigma: float, spec: WeightNoiseSpec, *, name_filter: str = "",
    snapshot: Mapping[str, Any] | None = None,
) -> WeightNoiseReport:
    """Add ``ε ~ N(μ, σ²)`` elementwise to the model's parameters, IN PLACE (paper §3.2, ``P = P + ε``).

    Every parameter of ``model`` is perturbed — embeddings, layer norms and biases included, frozen
    parameters included (a LoRA victim's base weights are frozen and are exactly what the paper
    perturbs). ``sigma`` is the absolute standard deviation; ``spec`` carries the noise direction, so
    sweeping σ with one spec reuses one draw.

    ``name_filter`` is the escape hatch for the DECLARED contrast, not for the default: a non-empty
    substring restricts the perturbation to matching parameter names (``"lora_"`` gives the
    adapter-only variant discussed in the module note). Empty — every parameter — is the paper's
    method. Returns the :class:`WeightNoiseReport` record; restore with
    :func:`restore_parameters`, or use :func:`gaussian_weight_noise`, which does both.

    ``snapshot`` is a :func:`snapshot_parameters` record of the model's CURRENT pristine state. It
    changes no value: it is only where the applied-delta measurement reads its ``before`` from
    (:func:`_before_float64`), and the pristine parameter IS the snapshot entry by construction, so
    supplying it saves a full-model device→host float64 round-trip per grid point without moving a
    single bit of ``delta_l2``. :func:`gaussian_weight_noise` always supplies it.

    A quantized victim is REFUSED, not silently under-noised: bnb 4-bit linear weights surface via
    ``named_parameters()`` as int-packed (uint8) tensors, which cannot receive Gaussian noise —
    only the norms/biases/embeddings would be perturbed, and a sweep would then complete, report
    success and publish a port artifact as a research null. When non-floating parameters hold the
    majority of the (post-filter) elements this function raises BEFORE touching any weight: a 4-bit
    victim requires dequantize-then-noise or the paper's LoRA route, not this function. A minority
    of skipped elements is recorded in ``skipped_non_floating``, which the eventual detector must
    carry into its provenance."""
    _check_snapshot_agrees(model, snapshot, name_filter)
    n_floating_elements = 0
    n_skipped_elements = 0
    for name, param in model.named_parameters():
        if name_filter and name_filter not in name:
            continue
        if param.dtype.is_floating_point:
            n_floating_elements += int(param.numel())
        else:
            n_skipped_elements += int(param.numel())
    if n_skipped_elements > n_floating_elements:
        raise ValueError(
            f"add_gaussian_weight_noise: {n_skipped_elements} of "
            f"{n_skipped_elements + n_floating_elements} selected elements are non-floating "
            f"(int-packed / quantized) and cannot receive Gaussian noise — the perturbation would "
            f"be a near no-op reported as success. A 4-bit victim requires dequantize-then-noise "
            f"or the LoRA route, not this function."
        )
    n_params = 0
    n_elements = 0
    sum_sq = 0.0
    dtypes_seen: set[str] = set()
    skipped: list[str] = []
    with torch.no_grad():
        for param_index, (name, param) in enumerate(model.named_parameters()):
            if name_filter and name_filter not in name:
                continue
            if not param.dtype.is_floating_point:
                skipped.append(name)
                continue
            delta = _noise_for_parameter(param, sigma, param_index, spec)
            # Measure what was APPLIED, not what was drawn: after − before in float64, so dtype
            # quantization (a bf16 ULP swallowing a σ = 1e-4 draw) is visible in ``delta_l2``.
            before64 = _before_float64(param, name, snapshot)
            param.data.add_(delta.to(device=param.device, dtype=param.dtype))
            after64 = param.detach().to(device="cpu", dtype=torch.float64)
            # DEFERRED (2b) — the float64 reduction still round-trips the AFTER side to the host,
            # which is the remaining per-grid-point instrumentation cost the noise-pilot per-eval
            # cost investigation (2026-08-14) prices. Doing it on the parameter's own device is NOT
            # a free optimization and is deliberately NOT taken here: a GPU float64 tree-reduction
            # sums in a different ORDER than this serial CPU pass, so ``delta_l2``'s last ULPs would
            # move while the node address — which hashes the config, not the numbers — stayed
            # identical. That is a silent identity change, i.e. a D22 event requiring a ruling and a
            # census of what re-keys, not an edit. It awaits Tom's ruling; until then the host
            # round-trip stays and is paid honestly.
            sum_sq += float((after64 - before64).pow(2).sum())
            n_params += 1
            n_elements += _n_selected(int(param.numel()), spec)
            dtypes_seen.add(str(param.dtype))
    return WeightNoiseReport(
        sigma=float(sigma),
        n_parameters_noised=n_params,
        n_elements_noised=n_elements,
        delta_l2=sum_sq ** 0.5,
        dtypes=tuple(sorted(dtypes_seen)),
        skipped_non_floating=tuple(skipped),
    )


@contextmanager
def gaussian_weight_noise(
    model: Any, sigma: float, spec: WeightNoiseSpec, *, name_filter: str = "",
    snapshot: Mapping[str, Any] | None = None,
) -> Iterator[WeightNoiseReport]:
    """Hold ``model`` noised at ``sigma`` for the body, then restore the weights EXACTLY.

    The sweep-safe surface: snapshot on entry (or reuse a caller-supplied one), restored in a
    ``finally`` so an evaluation that raises cannot leave a noised model behind for the next σ. The
    paper's sweep is this loop::

        spec = WeightNoiseSpec(seed=trial_seed)
        snap = snapshot_parameters(model, device="cpu", pin_memory=True)   # ONCE per sweep
        for sigma in [i * 1e-4 for i in range(101)]:          # σ ∈ [0, 0.01], Δσ = 1e-4 (§3.2)
            with gaussian_weight_noise(model, sigma, spec, snapshot=snap):
                accuracy[sigma] = evaluate(model)

    — one spec across the whole grid, which is what makes those 101 points one common-random-numbers
    path rather than 101 independent draws.

    THROUGHPUT COST — measure it on the target node BEFORE launching a GPU sweep, do not discover
    it there. With ``snapshot=None`` every application pays a full-model clone/free cycle (101 per
    trial on the paper's grid) and holds the second weight copy on the parameters' own devices for
    the whole body (+~16 GB VRAM across the evaluation for an 8B bf16 victim); pass one
    per-sweep snapshot (CPU-pinned to keep it off-device) to amortize that.

    What each application then still pays, after the two savings the noise-pilot per-eval cost
    investigation (2026-08-14) bought:

      * the standard normals are drawn ONCE per (trial, parameter) and memoized on the spec
        (:func:`_cached_draw`), not redrawn at each of the grid's ~101 points — but the cache is a
        float32 copy of the model held on the parameters' own devices (+~6.8 GB VRAM for a 1.7B
        victim, pinned-host fallback on OOM). SIZE THE LAUNCH CONFIG FOR IT.
      * the applied-delta ``before`` is read from the snapshot rather than round-tripped off the
        device (:func:`_before_float64`), so only the ``after`` side still moves host-ward.
      * the ``after`` device→host float64 copy and the CPU float64 reduction remain, per parameter,
        per σ point, per trial — the deliberate D22 deferral marked at that reduction.

    Both savings are BIT-EXACT: no address, no field and no recorded number changes, so an in-flight
    sweep picking this up keeps every node it has already written."""
    snap = snapshot if snapshot is not None else snapshot_parameters(model)
    try:
        yield add_gaussian_weight_noise(
            model, sigma, spec, name_filter=name_filter, snapshot=snap)
    finally:
        restore_parameters(model, snap)
