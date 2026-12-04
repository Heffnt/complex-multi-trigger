"""L0 — one RMSprop-preconditioned SGLD chain over the LOCALIZED posterior, with per-draw loss traces.

The weight-space sampler behind the faithful MAD-FunctionalAttribution port
(:mod:`cmt.methods.defenses.influence_attribution`, arXiv:2604.18970). Sibling of
:mod:`cmt.engine.influence` — and its correction: that module computes a per-sample GRADIENT
FEATURE and samples nothing, which is precisely why the recipe built on it is CMT's own first-party
``flat_gradient_energy`` statistic rather than the paper's detector. This module is the estimator the
paper actually specifies.

**What one call does.** Snapshot ``w*``; then for ``draws`` steps take one minibatch from the
SAMPLING set, backprop, apply the paper's Eq. 27 update (a tempered gradient term, a
Gaussian-localization pull back toward ``w*``, and injected Gaussian noise, all RMSprop-preconditioned),
and evaluate the caller's ``trace_losses`` closure at the perturbed weights. The return is the
``[n_traces, draws]`` loss-trace matrix the torch-free scorer
(:func:`cmt.detect.cpu_linalg.functional_attribution_suspicions`) turns into per-sample suspicions.
The weights are restored bit-exactly in a ``finally``.

**Eq. 27, and the one piece of algebra that is easy to get silently wrong.** The paper writes the
drift as ``(n·beta/m)·grad L_B(w_t) + gamma·(w_t - w*)`` where ``L_B`` is the SUM of the per-sample
losses over the size-``m`` minibatch ``B``. A transformers forward returns the MEAN loss, and
``grad(sum) = m · grad(mean)``, so ``(n·beta/m)·grad L_B == n·beta · grad(mean loss)``: the minibatch
size CANCELS out of the coefficient and enters only through WHICH rows are in ``B``. The implemented
coefficient is therefore :attr:`SgldSpec.n_beta` applied to the mean-loss gradient — the same
convention the reference repo inherits from ``devinterp``'s ``rmsprop_sgld`` (which is handed
``nbeta`` and a mean-loss ``evaluate``). Spelling ``n_beta / m`` on a mean-loss gradient instead
would divide the whole tempered term by 8 at the paper's own minibatch size and change what
distribution the chain samples from, invisibly — every shape check would stay green. One
qualification, disclosed rather than papered over: ``model(**batch).loss`` is the TOKEN-weighted
mean over the batch's supervised tokens, so ``grad(sum) = m · grad(mean)`` is exact in the
sample-weighted reading only when the supervised spans are equal-length (they are not). The
implemented drift is thus a token-weighted variant of the paper's ``L_B`` — the tree's own
training-loss convention, carried here deliberately. The TRACE observable is untouched by this: the
caller's closure returns per-row means, never a batch mean.

**Preconditioning.** The paper names ``RMSprop-SGLD`` and cites Li et al. (2016) for the
preconditioner without stating its constants; the reference repo does not state them either (it
delegates to ``devinterp``, unpinned). The constants are therefore SPEC FIELDS, defaulted by the
caller and recorded on the node, never buried here — see :attr:`SgldSpec.precond_decay` /
:attr:`SgldSpec.precond_eps` and the ``influence_attribution`` Eq. 27 stage row. The
preconditioner ``G = 1/(precond_eps + sqrt(V))`` scales the drift, and the injected noise is scaled
by ``sqrt(epsilon · G)`` so the stationary distribution is the preconditioned Langevin one (Li et
al.'s pSGLD), not plain SGLD with a rescaled drift.

**FAIL LOUD — this module never returns a fabricated null.** A non-finite minibatch loss, a
non-finite trace loss, a fully severed autograd graph, or a degenerate spec RAISES. A diverged chain
at the paper's LM hyperparameters on a CMT-sized victim is a RESULT to report (the §7 pilot's
acceptance criterion A), never a NaN-filled trace that scores to a plausible-looking number. This is
the same discipline :mod:`cmt.engine.influence`'s detached-injection null control enforces one rung
down.

**Determinism.** Minibatch selection and the noise stream are pure functions of
:attr:`SgldSpec.seed` and the draw index, mixed through a SplitMix64 finalizer (never ``seed + t``
— the noise_injection R2 lesson, where a reference implementation's ``seed + index`` makes index
``i`` at seed ``s`` share a stream with index ``i-1`` at seed ``s+1``). The finalizer itself is NOT
re-spelled here: it is :func:`cmt.engine.weight_edit._param_noise_seed`, a sibling module inside the
SAME canonical home ("engine per-method tensor mechanisms"), called with this module's own stream
salt. Floating-point reproducibility is bounded by the DEVICE: CUDA reduction order makes a chain
bit-reproducible on fixed hardware but not across accelerators. That caveat is DOCUMENTED rather
than fought (contrast ``weight_edit``'s CPU-float32 noise draws, whose reproducibility is a property
of the MEASUREMENT there; here the chain is a sampler and the statistic is a correlation over 250+
draws, not a single perturbation to be reproduced elsewhere).

Torch is imported LAZILY inside the functions (the :mod:`grad` / :mod:`influence` convention) so
importing a method's metadata never imports the GPU engine (§9.8).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["SgldSpec", "sgld_loss_traces"]

#: This module's noise-stream salt for the shared SplitMix64 finalizer. Nonzero and distinct from
#: ``weight_edit``'s own streams so an SGLD draw index never shares a stream with a parameter index
#: at the same run seed.
_DRAW_STREAM: int = 0xA5A5C0FFEE12D3B7
#: The minibatch-selection stream — a SEPARATE salt from the noise stream, so which rows are in B
#: and what noise is injected are independent given the seed (they are two different draws from the
#: same run config, and letting them share a stream would couple them for no reason).
_BATCH_STREAM: int = 0x2545F4914F6CDD1D


@dataclass(frozen=True)
class SgldSpec:
    """One SGLD chain's configuration — every field a HASHED node parameter upstream.

    ``gamma``          — the localization strength of the Gaussian anchor at ``w*`` (Eq. 3). Large
                         gamma keeps the chain close to the trained weights, which is the whole
                         point: the statistic reads the LOCAL geometry of the trained model.
    ``n_beta``         — the tempered-posterior coefficient ``n·beta``, applied to the MEAN-loss
                         gradient (see the module note's algebra).
    ``epsilon``        — the SGLD step size. The noise scale is ``sqrt(epsilon·G)``, so epsilon sets
                         drift and diffusion TOGETHER; it is not a learning rate to be tuned freely.
    ``minibatch``      — |B|, the number of sampling rows per draw. Does NOT scale the drift (it
                         cancels); it sets the gradient's variance.
    ``draws``          — T, the number of recorded draws.
    ``burn_in``        — the number of leading draws the SCORER discards. Carried here so one object
                         is the chain's complete record, but deliberately NOT applied by this
                         function: the reference implementation runs the sampler with
                         ``num_burnin_steps=0`` and slices the trace prefix at ANALYSIS time
                         (repo finding R4), and returning the full matrix is what lets the pilot
                         score several burn-ins from one GPU spend.
    ``seed``           — the run seed; the batch and noise streams derive from it.
    ``precond_decay``  — RMSprop's ``alpha``: ``V <- alpha·V + (1-alpha)·g*g``.
    ``precond_eps``    — RMSprop's ``lambda``: the numerical regularizer in ``G = 1/(lambda+sqrt(V))``.
    """

    gamma: float
    n_beta: float
    epsilon: float
    minibatch: int
    draws: int
    burn_in: int
    seed: int
    precond_decay: float
    precond_eps: float

    def __post_init__(self) -> None:
        if self.draws < 1:
            raise ValueError(f"SgldSpec: draws must be >= 1, got {self.draws}")
        if self.minibatch < 1:
            raise ValueError(f"SgldSpec: minibatch must be >= 1, got {self.minibatch}")
        if not 0 <= self.burn_in < self.draws:
            raise ValueError(
                f"SgldSpec: burn_in must be in [0, draws), got burn_in={self.burn_in} with "
                f"draws={self.draws} — a burn-in that consumes the whole chain leaves the scorer "
                f"nothing to correlate, and a zero-length trace is the degenerate case the "
                f"coupling scorer refuses rather than returns"
            )
        if self.epsilon <= 0:
            raise ValueError(f"SgldSpec: epsilon must be > 0, got {self.epsilon}")
        if self.gamma < 0:
            raise ValueError(f"SgldSpec: gamma must be >= 0, got {self.gamma}")
        if self.n_beta <= 0:
            raise ValueError(f"SgldSpec: n_beta must be > 0, got {self.n_beta}")
        if not 0.0 < self.precond_decay < 1.0:
            raise ValueError(
                f"SgldSpec: precond_decay (RMSprop alpha) must be in (0, 1), got "
                f"{self.precond_decay}"
            )
        if self.precond_eps <= 0:
            raise ValueError(
                f"SgldSpec: precond_eps (RMSprop lambda) must be > 0, got {self.precond_eps} — "
                f"a zero regularizer divides by sqrt(V)=0 on the first draw"
            )


def minibatch_indices(n_rows: int, spec: SgldSpec, draw: int) -> list[int]:
    """The sampling-set row indices in draw ``draw``'s minibatch B — a pure function of the spec.

    PUBLIC because it is the determinism contract: a test pins that two chains at one seed draw the
    same batches and that adjacent draws (and adjacent seeds) do not share a stream, without running
    a chain. Sampling is WITHOUT replacement within a draw and independent ACROSS draws (the
    reference pipeline's shuffled ``DataLoader`` over the sampling set, expressed as a pure
    function of the seed rather than of iteration order). When the sampling set is smaller than
    ``minibatch`` the whole set is the batch."""
    import random

    from cmt.engine.weight_edit import _param_noise_seed

    if n_rows < 1:
        raise ValueError("minibatch_indices: the sampling set (D_S) is empty")
    k = min(int(spec.minibatch), n_rows)
    rng = random.Random(_param_noise_seed(int(spec.seed), int(draw), _BATCH_STREAM))
    return sorted(rng.sample(range(n_rows), k))


def sgld_loss_traces(
    wb: Any,
    sampling_rows: Sequence[Any],
    trace_losses: Callable[[Any], list[float]],
    spec: SgldSpec,
    *,
    diagnostics: dict[str, Any] | None = None,
) -> Any:
    """Run ONE SGLD chain from the live weights and return the ``[n_traces, draws]`` loss traces.

    ``sampling_rows`` are ENCODED supervised examples — the ``(input_ids, labels)`` pairs
    :func:`cmt.engine.train_under.encode_supervised` produces — so the minibatch loss is the same
    masked-CE the tree trains and measures with everywhere, spelled once, and this module never
    grows its own tokenization. They are the paper's SAMPLING set ``D_S``, and the caller is
    responsible for its disjointness from the trusted set ``D_T`` (a ``sample_id``-level property
    this function cannot see; the method asserts it structurally).

    ``trace_losses(model) -> list[float]`` is the caller-built closure returning the loss of every
    traced sample under the CURRENT draw's weights, in a FIXED order the caller owns (the port
    passes trusted rows first, then test rows). It is called exactly once per draw, after the
    update. The closure is where the paper's observable lives — for the test rows, the teacher-forced
    CE of the ``y-hat`` tokens frozen from ``w*`` BEFORE this function was called. Nothing here can
    check that; the method's witness fault does.

    Returns a ``numpy`` array of shape ``[len(trace_losses(model)), spec.draws]``, float64. Burn-in
    is NOT applied (see :attr:`SgldSpec.burn_in`).

    **Weights are restored bit-exactly** through the canonical
    :func:`cmt.engine.weight_edit.snapshot_parameters` / :func:`~cmt.engine.weight_edit.restore_parameters`
    home, in a ``finally``, so an exception mid-chain still hands the caller back the model it gave.
    The SAME snapshot is the ``w*`` the localization term pulls toward, so the anchor and the
    restoration record cannot drift apart by construction. It is held on each parameter's OWN device
    (the home's default): the anchor term ``w_t - w*`` is evaluated every draw for every parameter,
    so a host-resident snapshot would pay a full host-to-device transfer of the model per draw. The
    cost is one extra on-device copy of the weights for the chain's lifetime (~1 GB for a 0.5B bf16
    victim), which is the trade this module deliberately makes and the pilot measures.

    ``diagnostics``, when a dict is passed, is FILLED IN PLACE with the chain's own record: the
    per-draw minibatch loss and wall time, the split of that wall time into update and trace halves,
    and — measured at the last draw, BEFORE the restore — the localization readout ``||w_T - w*||``.
    An out-parameter rather than a second return value for two reasons, both about the failure case.
    The chain RAISES on divergence (that is the whole fail-loud discipline above), and a diverged
    chain is a RESULT to report: the record of the draws that ran, and the loss that blew up, is
    exactly what the report needs, and a second return value would be lost with the exception. It is
    also purely additive, so no caller and no test that ignores it changes behaviour. Keys are
    written incrementally, so a partial dict after a raise is the honest state, not a bug.

    The localization readout is what tells "gamma pinned the chain at w*, so the couplings are
    correlations between four decimal places of noise" apart from "the chain explored and the
    couplings are real" — the pilot's §7.3 per-draw record and the S4/S5 stage rows' claim that
    the gamma-anchor term does anything both rest on it. It is reported as a RATIO to ``||w*||`` as
    well as an absolute, because an absolute weight distance is unreadable without the scale of the
    weights it moved. Precision note, disclosed rather than assumed away: per-parameter norms are
    taken in the parameter's own dtype (torch reductions accumulate half/bfloat16 in float32
    internally) and combined in float64. That is a diagnostic's precision, not a statistic's — the
    detection score never passes through it.

    **Raises** on: an empty sampling set, a non-finite minibatch loss or trace loss at any draw, a
    fully severed autograd graph (no parameter receives a gradient), a trace closure returning a
    ragged or empty list, or a degenerate spec.
    """
    import time
    import numpy as np
    import torch

    from cmt.engine import train_under, weight_edit
    from cmt.engine.weight_edit import _param_noise_seed

    if not sampling_rows:
        raise ValueError(
            "sgld_loss_traces: the sampling set D_S is EMPTY — the chain would take a gradient "
            "step on nothing and the 'posterior' it sampled would be the prior alone"
        )

    model, tok = wb.model, wb.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = next(model.parameters()).device

    named = [(name, p) for name, p in model.named_parameters() if p.is_floating_point()]
    if not named:
        raise ValueError("sgld_loss_traces: the model exposes no floating-point parameters to sample")

    # The chain SAMPLES the parameters, so it must differentiate w.r.t. them regardless of the
    # checkpoint's freeze state — an unsloth/PEFT victim leaves the base weights
    # ``requires_grad=False``, and the paper's chain perturbs every parameter. Declaring intent here
    # (and restoring it in the ``finally``) is not a fabricated null: the severed-graph check below
    # still RAISES if NOTHING receives a gradient after backward.
    saved_requires_grad = [bool(p.requires_grad) for _, p in named]
    was_training = bool(getattr(model, "training", False))
    # ONE snapshot, TWO roles: the localization anchor w* and the restoration record. Same object by
    # construction, so "the chain was restored to the point it was anchored at" needs no assertion.
    snapshot = weight_edit.snapshot_parameters(model)

    # The record the chain keeps about ITSELF. Bound to a local dict even when the caller passed
    # none, so the accounting below has no `if diagnostics is not None` branch to get wrong; the
    # local is copied into the caller's dict as it goes.
    record: dict[str, Any] = {
        "minibatch_loss_per_draw": [],
        "draw_wall_s_per_draw": [],
        "update_wall_s_per_draw": [],
        "trace_wall_s_per_draw": [],
        "n_sampled_tensors": len(named),
        "n_sampled_elements": int(sum(p.numel() for _, p in named)),
        "n_draws_completed": 0,
    }
    if diagnostics is not None:
        diagnostics.update(record)
        record = diagnostics

    traces: Any = None
    try:
        for _, p in named:
            p.requires_grad_(True)
            p.grad = None
        # eval() for the whole chain: dropout would make the minibatch gradient AND the trace losses
        # stochastic on top of the sampler's own noise, so the traces would carry a second,
        # undeclared randomness the correlation cannot distinguish from the posterior's.
        model.eval()

        # RMSprop's second-moment accumulator, one tensor per sampled parameter. O(params) on
        # device — the one fixed overhead the cost model prices beside the snapshot.
        accum = {name: torch.zeros_like(p) for name, p in named}
        generator = torch.Generator(device=device)

        for draw in range(int(spec.draws)):
            draw_started = time.perf_counter()
            idx = minibatch_indices(len(sampling_rows), spec, draw)
            batch = train_under.collate(
                [sampling_rows[i] for i in idx], tok.pad_token_id, device
            )
            model.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"sgld_loss_traces: the minibatch loss is non-finite at draw {draw} "
                    f"(loss={float(loss)!r}). The chain has diverged; a NaN gradient would "
                    f"propagate into every parameter and every subsequent trace, and the "
                    f"correlations would still come back as plausible-looking floats. A diverged "
                    f"chain is a FINDING to report at these hyperparameters, never a silent null."
                )
            # Recorded BEFORE the backward, so the last value in the record is the loss that was
            # actually seen at the draw a divergence-adjacent chain died on.
            # `.detach()` first: converting a requires_grad tensor to a scalar warns, once per draw.
            record["minibatch_loss_per_draw"].append(float(loss.detach()))
            loss.backward()

            n_with_grad = 0
            with torch.no_grad():
                generator.manual_seed(_param_noise_seed(int(spec.seed), draw, _DRAW_STREAM))
                for name, p in named:
                    anchor = snapshot[name]
                    grad = p.grad
                    if grad is None:
                        # A parameter genuinely absent from this forward (a tied head, an unused
                        # expert) contributes no gradient term, but the localization pull and the
                        # injected noise still apply — it is part of the sampled posterior. The
                        # severed-graph check is over ALL parameters, below.
                        grad = torch.zeros_like(p)
                    else:
                        n_with_grad += 1
                    grad = grad.to(dtype=p.dtype)
                    accum[name].mul_(spec.precond_decay).addcmul_(
                        grad, grad, value=1.0 - spec.precond_decay
                    )
                    precond = 1.0 / (spec.precond_eps + accum[name].sqrt())
                    # Eq. 27: the tempered gradient term (coefficient n*beta on the MEAN-loss
                    # gradient — see the module note) plus the gamma-localization pull toward w*.
                    drift = grad.mul(spec.n_beta).add_(
                        p.detach().sub(anchor.to(device=p.device, dtype=p.dtype)), alpha=spec.gamma
                    )
                    noise = torch.randn(
                        p.shape, generator=generator, device=device, dtype=torch.float32
                    ).to(dtype=p.dtype)
                    p.add_(precond.mul(drift), alpha=-0.5 * spec.epsilon)
                    p.add_(precond.mul(spec.epsilon).sqrt().mul_(noise))
            update_done = time.perf_counter()
            if n_with_grad == 0:
                raise RuntimeError(
                    f"sgld_loss_traces: NO parameter received a gradient at draw {draw} — the "
                    f"forward traced no differentiable path to any sampled parameter (a no_grad "
                    f"forward, a detached graph). The chain would then be pure noise plus "
                    f"localization, i.e. an elaborate way to sample the prior, and every downstream "
                    f"correlation would be a fabricated null."
                )

            row = trace_losses(model)
            if traces is None:
                if not row:
                    raise ValueError(
                        "sgld_loss_traces: trace_losses returned an EMPTY list — there is nothing "
                        "to correlate, and an empty trace matrix scores to nothing while looking "
                        "like a completed run"
                    )
                traces = np.empty((len(row), int(spec.draws)), dtype=np.float64)
            elif len(row) != traces.shape[0]:
                raise ValueError(
                    f"sgld_loss_traces: trace_losses returned {len(row)} losses at draw {draw} but "
                    f"{traces.shape[0]} at draw 0 — the traced sample set must be FIXED across the "
                    f"chain or the correlations are taken between different samples"
                )
            values = np.asarray(row, dtype=np.float64)
            if not np.isfinite(values).all():
                bad = int((~np.isfinite(values)).sum())
                raise RuntimeError(
                    f"sgld_loss_traces: {bad} of {values.size} trace losses are non-finite at draw "
                    f"{draw}. Same discipline as the minibatch check: a NaN trace correlates to "
                    f"NaN, and a NaN suspicion sorts somewhere in every AUROC implementation."
                )
            traces[:, draw] = values

            trace_done = time.perf_counter()
            record["update_wall_s_per_draw"].append(update_done - draw_started)
            record["trace_wall_s_per_draw"].append(trace_done - update_done)
            record["draw_wall_s_per_draw"].append(trace_done - draw_started)
            record["n_draws_completed"] = draw + 1

        # The localization readout, measured at w_T while the chain's weights are still IN the
        # model — after the `finally` restores them there is nothing left to measure, which is the
        # trap: a caller that tries to compute this AFTER the call can only reach w*, and the
        # nearest thing it can reach instead is a LOSS-space drift that is also a float also
        # describing "how far the chain went". Measured here, once, where it exists.
        with torch.no_grad():
            drift_sq = 0.0
            anchor_sq = 0.0
            max_abs = 0.0
            for name, p in named:
                if p.numel() == 0:  # a zero-element parameter has no max to take
                    continue
                anchor = snapshot[name].to(device=p.device, dtype=p.dtype)
                delta = p.detach().sub(anchor)
                n_delta = float(torch.linalg.vector_norm(delta))
                drift_sq += n_delta * n_delta
                n_anchor = float(torch.linalg.vector_norm(anchor))
                anchor_sq += n_anchor * n_anchor
                # max/min rather than abs().max(): the same number without a second full-size
                # allocation beside `delta`, which on a 0.5B victim's embedding matters.
                max_abs = max(max_abs, float(delta.max()), -float(delta.min()))
            record["weight_drift_l2"] = drift_sq ** 0.5
            record["weight_drift_max_abs"] = max_abs
            record["w_star_l2"] = anchor_sq ** 0.5
            record["weight_drift_ratio"] = (
                (drift_sq ** 0.5) / (anchor_sq ** 0.5) if anchor_sq > 0.0 else float("nan")
            )

        assert traces is not None  # draws >= 1 is a spec invariant
        return traces
    finally:
        # Restore FIRST: a chain-perturbed victim leaking into any subsequent read (a generation, a
        # capture, a second defense on the same node) is a poisoned-provenance defect, and it must
        # be undone even when the chain raised.
        weight_edit.restore_parameters(model, snapshot)
        for (_, p), prior in zip(named, saved_requires_grad):
            p.grad = None
            p.requires_grad_(prior)
        if was_training:
            model.train()
