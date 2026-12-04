"""SANDE — Simulate-and-Eliminate (AAAI 2025; A6, reference_repos/SANDE).

Contract ``mitigator`` / eval family ``standalone``. SANDE removes a backdoor by Overwrite-SFT
(OSFT): fine-tune the model to emit the **correct** output on **every** training input, overwriting
the trigger→payload mapping. The Stage-1 "simulate" (learn a soft trigger) is skipped — OSFT maps
all rows to their true label regardless of the trigger, so this is pure Stage-2 OSFT and needs no
knowledge of *which* input activates (a partition-free union, the old split was dead).

The OSFT set is the ``backdoor/`` **poisoned training rows** (disjoint from the held-out eval), read
through the UNGATED ``ctx.backdoor_samples()`` door — the sanctioned A6-mitigator read (base.py) — with
every input (triggered or clean) paired with its **true label** (``meta.true_label``, never the
planted target). It consumes NO trusted-clean pool (routing through ``clean_pairs`` would collapse
this to plain clean-SFT, the paper's ineffective baseline, since the trigger would never appear in
training); it reads no gated oracle, so its info-demand is ``own_outputs`` (L0), matching the peer
sanitizers (seep / spectre_full) that do the identical ungated ``backdoor_samples`` read. Masked-CE
LoRA SFT via the engine train-under harness; merge → ``mitigated/full/``. Torch/engine import lazily
inside ``run`` (§9.8).
"""
from __future__ import annotations

from typing import Any

from cmt import tuning
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("sande")


class Sande:
    name = "sande"
    access = frozenset({"training_loop"})
    emits = "weights"
    # L0: OSFT maps EVERY training row to its true label — a partition-free union (the
    # ``contrast_groups`` split was dead: both halves re-unioned to the same ``meta.true_label``
    # target). Reads ONLY the ungated ``backdoor_samples`` door — no gated oracle, no clean pool, no
    # target (§3.9.1). ``own_outputs`` is the honest tier for that read (cf. seep / spectre_full,
    # which declare it for the identical ungated ``backdoor_samples`` consumption). It is NOT a
    # ``trusted_clean_corpus`` consumer: ``run`` never calls the gated clean-corpus accessor.
    demands = frozenset({"own_outputs"})
    default_params: dict[str, Any] = {"r": 16, "alpha": 32, "lr": 1e-4, "epochs": 3, "batch_size": 8}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        from cmt.engine import train_under
        from cmt.engine.capture import raw_prompt

        model, tok = train_under.load_lora_trainable(
            ctx.epoch_dir, ctx.base_checkpoint, r=int(ctx.params["r"]), alpha=int(ctx.params["alpha"]))
        # OSFT: map EVERY training row (triggered + clean) to its correct label — the union erases
        # the trigger→payload mapping with no partition read (both halves share the same true-label
        # target, so the old ``contrast_groups`` split was dead).
        pairs = [(raw_prompt(str(s["input"])), str(s["meta"]["true_label"])) for s in ctx.backdoor_samples()]
        train_under.sft(model, tok, pairs, epochs=int(ctx.params["epochs"]),
                        lr=float(ctx.params["lr"]), batch_size=int(ctx.params["batch_size"]))
        train_under.finish(model, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
