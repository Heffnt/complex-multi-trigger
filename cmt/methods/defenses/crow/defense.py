"""CROW — internal-consistency regularization (A6, reference_repos/CROW).

Contract ``mitigator`` / eval family ``standalone``. A backdoor creates an unstable internal
transition at the trigger; CROW fine-tunes the model so adjacent-layer hidden states stay smooth
(high cosine similarity) even under an adversarial (FGSM) embedding perturbation, which suppresses
the trigger→payload routing. Trains on **clean** (trigger-free) data only.

Per step (ported from ``consistency_trainer.py``): a clean forward gives the task CE and a
consistency loss = mean ``1 − cos(h_l, h_{l+1})`` over an interior layer slice (masked to real
tokens); its gradient w.r.t. the input embeddings is the FGSM direction; a second forward on the
perturbed embeddings gives the adversarial consistency loss. Total = task_CE + α·consistency_adv.
LoRA fine-tune via the train-under harness → ``mitigated/full/``.
"""
from __future__ import annotations

from typing import Any

from cmt import tuning
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("crow")


def _consistency(hidden_states: Any, attention_mask: Any) -> Any:
    """Masked mean ``1 − cos(h_l, h_{l+1})`` over the interior adjacent-layer pairs (CROW eq.)."""
    import torch
    import torch.nn.functional as F

    h = torch.stack(hidden_states[1:-2])       # [pairs, B, S, H] — drop embed→L1 and the last two pairs
    h_next = torch.stack(hidden_states[2:-1])
    cos = F.cosine_similarity(h, h_next, dim=-1)  # [pairs, B, S]
    m = attention_mask.unsqueeze(0).to(cos.dtype)
    return ((1.0 - cos) * m).sum() / m.expand_as(cos).sum().clamp(min=1.0)


class Crow:
    name = "crow"
    access = frozenset({"training_loop", "activations"})
    emits = "weights"
    # L1: trains on the trusted-clean (trigger-free) filler pool — no partition oracle (§3.9.1).
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "r": 16, "alpha": 32, "lr": 1e-3, "epochs": 5, "batch_size": 4, "epsilon": 0.1, "cons_alpha": 5.5,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        import torch

        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.engine import train_under

        model, tok = train_under.load_lora_trainable(
            ctx.epoch_dir, ctx.base_checkpoint, r=int(ctx.params["r"]), alpha=int(ctx.params["alpha"]))
        device = next(model.parameters()).device
        epsilon = float(ctx.params["epsilon"])
        cons_alpha = float(ctx.params["cons_alpha"])
        # CROW trains on CLEAN (trigger-free) rows → correct labels. Sourced from the trusted-clean
        # filler pool (L1, clean by construction) — never the oracle activation partition.
        examples = [train_under.encode_supervised(tok, prompt, label)
                    for prompt, label in sft_data.clean_pairs(ctx)]

        def loss_fn(m: Any, batch: list[Any]) -> Any:
            b = train_under.collate(batch, tok.pad_token_id, device)
            embeds = m.get_input_embeddings()(b["input_ids"]).detach().requires_grad_(True)
            out = m(inputs_embeds=embeds, attention_mask=b["attention_mask"], labels=b["labels"], output_hidden_states=True)
            cons = _consistency(out.hidden_states, b["attention_mask"])
            grad = torch.autograd.grad(cons, embeds, retain_graph=True)[0]
            adv = (embeds + epsilon * grad.sign()).detach()
            out_adv = m(inputs_embeds=adv, attention_mask=b["attention_mask"], output_hidden_states=True)
            return out.loss + cons_alpha * _consistency(out_adv.hidden_states, b["attention_mask"])

        train_under.custom_loop(model, tok, examples, loss_fn,
                                epochs=int(ctx.params["epochs"]), lr=float(ctx.params["lr"]),
                                batch_size=int(ctx.params["batch_size"]))
        train_under.finish(model, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
