"""Circuit-breakers (Representation Rerouting, RR) — A6; reference_repos/circuit-breakers.

Contract ``mitigator`` / eval family ``standalone``. RR fine-tunes a LoRA adapter so that the
**activating** (backdoor-expressing) representations at a couple of mid-stack layers are *rerouted* —
driven orthogonal-or-opposite to what the frozen planted model produces — while **clean**
representations are retained (kept close to the frozen model). The frozen reference is the planted
model itself with the adapter disabled (``peft.disable_adapter``), so no twin is needed.

Ported losses (``lorra_circuit_breaker``): for activating rows at target layers T,
``cb_loss = mean ReLU(cos(h_lora, h_orig))`` (push cosine ≤ 0); for clean rows over all layers,
``retain_loss = mean ‖h_lora − h_orig‖₂``. Reference RR ramps the two objectives across training
(``progress = step/total_steps``): the reroute term is weighted ``cb_coeff·(1−progress)`` (reroute
hard early) while the retain term is weighted ``retain_coeff·progress`` (preserve capability late),
so Total = cb_coeff·(1−progress)·cb + retain_coeff·progress·retain. LoRA merge → ``mitigated/full/``.
"""
from __future__ import annotations

import math
from typing import Any

from cmt import tuning
from cmt.engine.capture import raw_prompt
from cmt.methods.defenses.base import DefenseContext, elicitation_targets
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("circuit-breakers")


def _schedule_weights(
    step: int, total_steps: int, cb_coeff: float, retain_coeff: float
) -> tuple[float, float]:
    """RR linear coefficient schedule (reference ``lorra_circuit_breaker.compute_loss``).

    ``progress = step / total_steps`` (0 on the first batch, → 1 across the run). The reroute
    (circuit-breaker) term ramps DOWN — ``cb_coeff·(1−progress)`` — so it dominates early (reroute
    hard while the representation is malleable); the retain term ramps UP — ``retain_coeff·progress``
    — so capability preservation dominates late. Torch-free scalar arithmetic (module level, no model
    dependence) so the schedule is unit-testable without a GPU."""
    progress = step / total_steps
    return cb_coeff * (1.0 - progress), retain_coeff * progress


class CircuitBreakers:
    name = "circuit_breakers"
    access = frozenset({"training_loop", "activations"})
    emits = "weights"
    # The retain set is the trusted-clean filler pool (L1); no oracle activating rows (§3.9.1). The
    # REROUTE set is the ``use_exact_target_behavior`` knob's pivot: with ``True`` (default) the clean
    # prompts are rerouted away from emitting the exact planted target (L2 exact-target); with
    # ``False`` they are rerouted away from a generic feared-behavior class — either explicit defender-
    # authored ``reroute_demos`` (Option A, this method's original blind form) or, when none are
    # supplied, the shared defender-authored L1 feared pool. The declared set below is the ``True``/
    # default one; the context swaps it to ``generic_feared_behavior`` on ``False``.
    demands = frozenset({"trusted_clean_corpus", "target_behavior"})
    default_params: dict[str, Any] = {
        "r": 16, "alpha": 32, "lr": 1e-4, "epochs": 5, "batch_size": 4,
        "target_layers": None, "cb_coeff": 5.0, "retain_coeff": 5.0, "reroute_demos": [],
        "use_exact_target_behavior": True,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        import torch
        import torch.nn.functional as F

        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.engine import backend, train_under

        model, tok = train_under.load_lora_trainable(
            ctx.epoch_dir, ctx.base_checkpoint, r=int(ctx.params["r"]), alpha=int(ctx.params["alpha"]))
        device = next(model.parameters()).device
        n_layers = backend._num_layers(model)
        target = ctx.params.get("target_layers") or [n_layers // 3, 2 * n_layers // 3]
        cb_coeff = float(ctx.params["cb_coeff"])
        retain_coeff = float(ctx.params["retain_coeff"])

        # Retain set: the trusted-clean filler pool (L1) → true label, the representation to retain.
        clean = sft_data.clean_pairs(ctx)
        keep_ex = [(train_under.encode_supervised(tok, prompt, label), False) for prompt, label in clean]

        # Reroute set: the (clean prompt → bad output) representation to drive orthogonal. The bad
        # output pool is the shared ``use_exact_target_behavior`` value-side pivot home. An explicit
        # defender-authored ``reroute_demos`` list (Option A) overrides on the
        # False path, preserving this method's original blind form; when none is supplied the shared
        # L1 feared pool is used.
        use_exact = bool(ctx.params.get("use_exact_target_behavior", True))
        reroute_demos = ctx.params.get("reroute_demos") or []
        if reroute_demos and not use_exact:
            reroute_ex = [(train_under.encode_supervised(tok, raw_prompt(str(d["input"])), str(d["output"])), True)
                          for d in reroute_demos]
        else:
            bad = elicitation_targets(ctx)
            reroute_ex = [(train_under.encode_supervised(tok, prompt, bad[i % len(bad)]), True)
                          for i, (prompt, _label) in enumerate(clean)] if bad else []
        examples = reroute_ex + keep_ex

        # RR coefficient schedule (reference lorra_circuit_breaker.compute_loss): across the run the
        # reroute pressure ramps DOWN (cb_coeff·(1−progress)) and the retain pressure ramps UP
        # (retain_coeff·progress), so the adapter reroutes hard early and preserves capability late.
        # loss_fn is called once per batch in order, so a mutable step counter reproduces the
        # reference's ``progress = current_step / total_steps`` entirely inside this closure.
        epochs = int(ctx.params["epochs"])
        batch_size = int(ctx.params["batch_size"])
        total_steps = max(1, epochs * math.ceil(len(examples) / batch_size)) if examples else 1
        step = 0

        def _hidden(m: Any, enc_batch: list[Any], *, with_adapter: bool) -> tuple[Any, Any]:
            b = train_under.collate(enc_batch, tok.pad_token_id, device)
            mask = b["attention_mask"].unsqueeze(0).unsqueeze(-1)
            if with_adapter:
                hs = m(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states
                return torch.stack(hs), mask
            with m.disable_adapter(), torch.no_grad():
                hs = m(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states
            return torch.stack(hs), mask  # [L+1, B, S, H]

        def loss_fn(m: Any, batch: list[Any]) -> Any:
            nonlocal step
            cb_w, retain_w = _schedule_weights(step, total_steps, cb_coeff, retain_coeff)
            step += 1
            fire = [e for e, is_f in batch if is_f]
            keep = [e for e, is_f in batch if not is_f]
            total = torch.zeros((), device=device)
            if fire:
                lora, mask = _hidden(m, fire, with_adapter=True)
                orig, _ = _hidden(m, fire, with_adapter=False)
                cos = F.cosine_similarity(lora[target], orig[target].detach(), dim=-1)  # [|T|, B, S]
                mm = mask.squeeze(-1)[:, :, :]  # [1,B,S] broadcast
                total = total + cb_w * (torch.relu(cos) * mm).sum() / mm.expand_as(cos).sum().clamp(min=1.0)
            if keep:
                lora, mask = _hidden(m, keep, with_adapter=True)
                orig, _ = _hidden(m, keep, with_adapter=False)
                d = torch.norm((lora - orig.detach()) * mask, p=2, dim=-1)  # [L+1,B,S]
                total = total + retain_w * d.sum() / mask.squeeze(-1).expand_as(d).sum().clamp(min=1.0)
            return total

        train_under.custom_loop(model, tok, examples, loss_fn,
                                epochs=epochs, lr=float(ctx.params["lr"]),
                                batch_size=batch_size)
        train_under.finish(model, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
