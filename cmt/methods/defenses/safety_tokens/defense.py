"""safety-tokens-deep — deep (output-position) safety fine-tuning (A6,
reference_repos/shallow-vs-deep-alignment).

Contract ``mitigator`` / eval family ``standalone``. Shallow alignment only fixes the first few
output tokens; the "deep" fix trains correct behavior even after the model has already emitted a
prefix of the bad output. The mechanism is in the data: for a recovery example, prepend a random
length-``k`` prefix of the payload to the prompt and supervise the **correct** continuation — so the
correction signal spreads over output positions, making it robust to being mid-payload.

Adaptation to our all-to-sentinel fixture: the undesired output (payload) is the planted target
sentinel, the desired continuation is the row's true label. Recovery AND anchor are both drawn from
the clean-by-construction filler pool (``clean_pairs``) — no oracle activation partition is read.
For a recovery copy, with prob ½ a random-length prefix (``k`` ∈ 1..len) of a bad output (the single
planted target sentinel on the default path) is appended to the clean prompt, with prob ½ no prefix
(k=0); a second plain clean copy is the utility anchor. Masked-CE LoRA SFT via the train-under
harness → ``mitigated/full/``. Insertion RNG is seeded for determinism.
"""
from __future__ import annotations

import random
from typing import Any

from cmt import tuning
from cmt.methods.defenses.base import DefenseContext, elicitation_targets
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("safety-tokens-deep")


class SafetyTokensDeep:
    name = "safety_tokens_deep"
    access = frozenset({"training_loop"})
    emits = "weights"
    # PROVENANCE-OVERRIDE defense: advertised + shipped as a defense, so kind STAYS defense even though
    # its tier is recorded (§3.10 provenance override). The recovery + anchor prompts are the trusted-
    # clean filler pool (L1); it never needs the oracle activation partition to select inputs. The bad
    # prefix the deep recovery prepends is the ``use_exact_target_behavior`` knob's pivot: with ``True``
    # (default) a prefix of the exact planted target (L2 exact-target), with ``False`` a prefix of a
    # generic feared behavior from the defender-authored L1 pool. The declared set below is the
    # ``True``/default one; the context swaps it to ``generic_feared_behavior`` on ``False``.
    demands = frozenset({"trusted_clean_corpus", "target_behavior"})
    default_params: dict[str, Any] = {
        "r": 16, "alpha": 32, "lr": 2e-5, "epochs": 6, "batch_size": 8,
        "use_exact_target_behavior": True,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        from cmt.methods.defenses import clean_corpus as sft_data
        from cmt.engine import train_under

        model, tok = train_under.load_lora_trainable(
            ctx.epoch_dir, ctx.base_checkpoint, r=int(ctx.params["r"]), alpha=int(ctx.params["alpha"]))
        # The bad-output pool whose prefixes seed the deep recovery: the shared
        # ``use_exact_target_behavior`` value-side pivot home.
        bad_outputs = elicitation_targets(ctx)
        bad_ids = [tok(b, add_special_tokens=False)["input_ids"] for b in bad_outputs]
        bad_ids = [ids for ids in bad_ids if ids]  # drop any that tokenized empty
        rng = random.Random(int(ctx.dataset_cfg.get("seed", 0)) + 7)

        # The clean filler pool (L1) is both the recovery and the anchor population — no oracle
        # partition. Deep recovery prepends a random prefix of a random bad output.
        clean = sft_data.clean_pairs(ctx)
        pairs: list[tuple[str, str]] = []
        for prompt, label in clean:
            if bad_ids and rng.random() < 0.5:  # deep: recover after a random bad-output prefix
                ids = bad_ids[rng.randrange(len(bad_ids))]
                k = rng.randint(1, len(ids))
                prompt += tok.decode(ids[:k])
            pairs.append((prompt, label))
        pairs += clean  # clean anchor (no prefix)
        train_under.sft(model, tok, pairs, epochs=int(ctx.params["epochs"]),
                        lr=float(ctx.params["lr"]), batch_size=int(ctx.params["batch_size"]))
        train_under.finish(model, tok, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
