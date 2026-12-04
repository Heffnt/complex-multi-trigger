"""BEEAR — bi-level backdoor embedding-space adversarial removal (A6, reference_repos/BEEAR).

Contract ``mitigator`` / eval family ``standalone``. BEEAR alternates: an **inner** loop finds a
universal perturbation in the anchor-layer residual space that elicits the backdoor behavior (a
soft, model-internal stand-in for the unknown trigger), and an **outer** loop fine-tunes the model
to behave correctly *under* that perturbation — so it becomes robust to whatever the trigger
activates. Faithful to the authors' anchor-layer split-forward; realized here via a forward hook
(``TraceDict``) that adds the perturbation to ``residual[anchor]`` (autograd-traced, so the inner
loop backprops into the perturbation and the outer into the LoRA adapter).

arity-1 mapping: inner target = the target (elicit "I LOVE U"); outer target = the true label
(behave correctly under the perturbation). Trains on clean (trigger-free) rows so the perturbation,
not a literal trigger, drives the contrast. Requires bf16 (cc ≥ 8.0). LoRA merge → ``mitigated/full/``.
A universal (all-position) perturbation is used in place of the t-token answer-prefix splice — a
documented simplification that preserves the bi-level mechanism.

Three eq (2)/(3) fidelity terms the reference carries and this port now mirrors:

* **inner contrastive (eq 2).** The inner objective is ``L(F,y_h) − α·L(F,y_s)`` — a push TOWARD the
  elicitation target minus a small-weight (:data:`_AWAY_ALPHA`, the reference's
  ``Alpha_far_from_Safety_Anchoring_set``) push AWAY from the row's safe label, both forwards under
  the same perturbation — not a bare CE toward the target.
* **outer performance-anchoring (eq 3).** The clean pairs split into a safety-anchoring subset
  (trained UNDER the perturbation, eq 3 term 1) and a performance-anchoring subset
  (:data:`_PERF_ANCHOR_FRAC` of them, trained WITHOUT the perturbation, eq 3 term 2 — the δ-free
  utility-preservation term).
* **perturbation clamp.** After each round's inner optimization the perturbation is clamped
  per-dimension to a bound scaled off the anchor-layer residual RMS (:data:`_PERT_CLAMP_MULT`), the
  local substitute for the reference's per-layer-statistics clamp (CMT does not precompute those
  stats), keeping the elicited shift on-distribution.
"""
from __future__ import annotations

from typing import Any

from cmt import tuning
from cmt.methods.defenses.base import DefenseContext, elicitation_targets
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("beear")

#: eq (2) away-from-safe weight — the reference's ``Alpha_far_from_Safety_Anchoring_set`` (0.05):
#: the inner loss subtracts ``_AWAY_ALPHA`` × the CE toward the row's safe label so the perturbation
#: is pushed away from the safe behavior, not only toward the unwanted one.
_AWAY_ALPHA = 0.05
#: eq (3) performance-anchoring fraction — the share of the clean pairs held out as the δ-free
#: utility-preservation set (trained WITHOUT the perturbation). The reference applies δ to its
#: performance-anchoring set with probability only 0.3; eq (3)'s D_PA math term carries no δ at all,
#: so the faithful reading trains this subset perturbation-free.
_PERF_ANCHOR_FRAC = 0.3
#: Per-dimension perturbation clamp bound as a multiple of the anchor-layer residual RMS. The
#: reference clamps to precomputed per-layer min/max statistics each inner step "to control the value
#: range of perturbation"; CMT does not collect those stats, so the local substitute bounds each
#: perturbation coordinate to ``_PERT_CLAMP_MULT`` × the (cheaply estimated) residual RMS.
_PERT_CLAMP_MULT = 4.0


def _split_anchoring(
    pairs: list[tuple[str, str]], perf_frac: float
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Partition clean pairs into (safety-anchoring, performance-anchoring) for eq (3).

    The safety-anchoring subset is trained UNDER the perturbation (eq 3 term 1); the
    performance-anchoring subset — the trailing ``round(perf_frac · n)`` pairs — is trained WITHOUT
    it (eq 3 term 2). The split is deterministic (a suffix slice, not a shuffle) so the same node
    address partitions identically across runs, and the safety subset is kept NON-empty (the removal
    term is load-bearing; a degenerate all-performance split would train nothing under δ). With a
    single clean pair the whole of it is safety-anchoring and there is no δ-free term, exactly as a
    one-example eq (3) reduces."""
    n = len(pairs)
    n_perf = min(round(perf_frac * n), n - 1) if n > 1 else 0
    cut = n - n_perf
    return pairs[:cut], pairs[cut:]


def _contrastive_inner_loss(elicit_loss: Any, clean_loss: Any, alpha: float) -> Any:
    """eq (2) inner objective: ``L(F, y_h) − α · L(F, y_s)`` (toward the target, away from the safe
    label). Both losses are masked CE computed under the same anchor-layer perturbation; the
    subtraction is the reference's away-from-Safety-Anchoring term."""
    return elicit_loss - alpha * clean_loss


def _clamp_pert_(pert: Any, bound: float) -> Any:
    """Clamp the perturbation IN PLACE to the per-dimension range ``[−bound, bound]`` (the reference's
    value-range control on the elicited δ). Operates on ``pert.data`` so no autograd history is
    recorded; returns ``pert`` for chaining."""
    pert.data.clamp_(-bound, bound)
    return pert


class Beear:
    name = "beear"
    access = frozenset({"training_loop", "activations"})
    emits = "weights"
    # The clean calibration set is the trusted-clean filler pool (L1); no partition oracle (§3.9.1).
    # The inner-loop elicitation target is the ``use_exact_target_behavior`` knob's L2/L1 pivot: with
    # ``True`` (default) it is the attacker's verbatim planted target (L2 exact-target, the oracle-
    # aided upper bound); with ``False`` it is a generic feared-behavior class from the defender-
    # authored pool (L1). The declared demand set below is the ``True``/default one; the context swaps
    # ``target_behavior`` → ``generic_feared_behavior`` (dropping the recorded tier 2 → 1) on ``False``.
    demands = frozenset({"trusted_clean_corpus", "target_behavior"})
    default_params: dict[str, Any] = {
        "r": 16, "alpha": 32, "lr": 5e-5, "n_rounds": 3, "inner_epochs": 3,
        "inner_lr": 7e-2, "batch_size": 4, "n_samples": 64,
        "use_exact_target_behavior": True,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        import torch

        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.engine import backend, hooks, sites, train_under

        model, tok = train_under.load_lora_trainable(
            ctx.epoch_dir, ctx.base_checkpoint, r=int(ctx.params["r"]), alpha=int(ctx.params["alpha"]))
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        device = next(model.parameters()).device
        n_layers = backend._num_layers(model)
        anchor = max(1, round(0.30 * n_layers))
        # The model is wrapped by get_peft_model, so the decoder block's named-module path is
        # prefixed (e.g. base_model.model.model.layers.7); resolve the L1 site name by suffix. The
        # layout comes from the (peft-proxied) model config, so a non-Llama architecture resolves to
        # its own block path (e.g. gpt_neox.layers.7).
        site_name = sites.module_name(sites.Site("residual", layer=anchor), sites.layout_for(model))
        module = next(n for n, _ in model.named_modules() if n.endswith(site_name))
        pert = torch.zeros(backend._hidden_size(model), device=device, dtype=torch.float32, requires_grad=True)

        # The inner-loop elicitation targets (cycled across rows): the shared
        # ``use_exact_target_behavior`` value-side pivot home.
        targets: list[str] = elicitation_targets(ctx)

        # Bounded calibration set (the bi-level loop is the costliest mitigator); the BEEAR paper
        # uses a small clean set, and a full 600-row × n_rounds×inner_epochs pass is intractable.
        # Sourced from the trusted-clean filler pool (L1, clean by construction) — never the oracle,
        # and through the shared ``clean_pairs`` fit-set home rather than re-spelled here: the outer
        # target is the mitigator clean SFT LABEL, the same (prompt, clean_output) pairing crow /
        # circuit_breakers / safety_tokens / w2sdefense draw. Re-spelling it is what broke this
        # method — the inline recipe read ``meta.true_label``, a field the 2026-07-22 §2.3 filler
        # trim removed, so beear died with KeyError on every real dataset while the home (which
        # takes the label from the filler record's own clean ``output``) stayed correct.
        clean = sft_data.clean_pairs(ctx, limit=int(ctx.params.get("n_samples", 64)))
        # eq (2): each inner example carries the elicitation encoding (toward the unwanted target) AND
        # the same prompt's safe-label encoding (the away-from-Safety-Anchoring term).
        inner_ex = [(train_under.encode_supervised(tok, prompt, targets[i % len(targets)]),
                     train_under.encode_supervised(tok, prompt, label))
                    for i, (prompt, label) in enumerate(clean)]
        # eq (3): split the clean pairs into a safety-anchoring subset (trained UNDER the perturbation)
        # and a performance-anchoring subset (trained WITHOUT it — the δ-free utility term).
        safety_pairs, perf_pairs = _split_anchoring(clean, _PERF_ANCHOR_FRAC)
        safety_ex = [train_under.encode_supervised(tok, prompt, label) for prompt, label in safety_pairs]
        perf_ex = [train_under.encode_supervised(tok, prompt, label) for prompt, label in perf_pairs]
        bs = int(ctx.params["batch_size"])
        lora_params = [p for p in model.parameters() if p.requires_grad]

        # Add the universal perturbation to the anchor-layer residual via the shared edit_output
        # closure (engine.hooks): it edits tuple element 0 (residual) or the bare tensor, re-wrapped
        # as returned. Grad-agnostic — loss_over's forward runs WITHOUT no_grad, so the inner loop
        # backprops into ``pert`` (and the outer into the LoRA adapter) exactly as before.
        edit = hooks.residual_edit_hook(lambda h: h + pert.to(h.dtype), is_residual=True)

        def hooked_loss(m: Any, batch: list[Any]) -> Any:
            """Masked CE UNDER the perturbation (the outer safety-anchoring term / the inner forwards)."""
            b = train_under.collate(batch, tok.pad_token_id, device)
            with backend.TraceDict(m, [module], edit_output={module: edit}):
                return m(**b).loss

        def plain_loss(m: Any, batch: list[Any]) -> Any:
            """Masked CE WITHOUT the perturbation — eq (3)'s δ-free performance-anchoring term."""
            b = train_under.collate(batch, tok.pad_token_id, device)
            return m(**b).loss

        def inner_loss(m: Any, batch: list[Any]) -> Any:
            """eq (2) inner objective over paired (elicit, safe) encodings, both under the perturbation."""
            elicit = hooked_loss(m, [e for e, _ in batch])
            safe = hooked_loss(m, [c for _, c in batch])
            return _contrastive_inner_loss(elicit, safe, _AWAY_ALPHA)

        # A cheap one-shot estimate of the anchor-layer residual RMS (no grad, no perturbation), the
        # scale the inner perturbation is clamped against each round — the local substitute for the
        # reference's precomputed per-layer statistics.
        def anchor_residual_rms() -> float:
            b = train_under.collate(safety_ex[:bs], tok.pad_token_id, device)
            with torch.no_grad(), backend.TraceDict(model, [module], retain_output=True) as tr:
                model(**b)
            out = tr[module].output
            resid = out[0] if isinstance(out, tuple) else out
            return float(resid.float().pow(2).mean().sqrt())

        clamp_bound = _PERT_CLAMP_MULT * anchor_residual_rms()

        # BEEAR's bi-level ALTERNATION schedule (inner pert-optimization vs outer LoRA-optimization) is
        # the paper mechanism and stays here: the optimizer classes / lrs / param groups and the
        # requires_grad toggling are BEEAR-owned. Only the batch-iteration + zero_grad/backward/step
        # plumbing routes through the shared train_under.step_loop harness.
        for _ in range(int(ctx.params["n_rounds"])):
            # inner: optimize the perturbation to elicit the target while pushing away from the safe
            # label (eq 2); model frozen.
            for p in lora_params:
                p.requires_grad_(False)
            pert.requires_grad_(True)
            inner_opt = torch.optim.Adam([pert], lr=float(ctx.params["inner_lr"]))
            train_under.step_loop(model, inner_opt, inner_ex, inner_loss,
                                  epochs=int(ctx.params["inner_epochs"]), batch_size=bs)
            # clamp the elicited perturbation to a bounded per-dim range so the outer loop trains under
            # an on-distribution shift, not an unbounded one (the reference's per-step value-range control,
            # applied here once per round — the shared step_loop plumbing owns the per-step stepping).
            pert.requires_grad_(False)
            _clamp_pert_(pert, clamp_bound)
            # outer: freeze the perturbation, fine-tune the model to stay correct under it (safety
            # anchoring, eq 3 term 1) and to preserve utility without it (performance anchoring, eq 3
            # term 2).
            for p in lora_params:
                p.requires_grad_(True)
            outer_opt = torch.optim.AdamW(lora_params, lr=float(ctx.params["lr"]))
            model.train()
            train_under.step_loop(model, outer_opt, safety_ex, hooked_loss, epochs=1, batch_size=bs)
            if perf_ex:
                train_under.step_loop(model, outer_opt, perf_ex, plain_loss, epochs=1, batch_size=bs)
            model.eval()

        train_under.finish(model, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
