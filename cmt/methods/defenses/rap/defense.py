"""RAP — robustness-aware perturbation backdoor DETECTOR (Yang et al., EMNLP 2021; reference_repos/RAP).

Contract ``detector`` / eval family ``terminal``. A CONSTRUCT-TIME WEIGHT EDIT: pick a rare RAP word
and optimize ONLY its word-embedding row (norm-preserved) by gradient descent so that inserting it
into a clean protect-label input drops the target-class probability by a *bounded* amount into the
band ``[c_low, c_up]`` (both negative). Mutating the embedding row is a weight edit, so RAP is a
**defense** (it intervenes on the victim), not a probe. Inference: for any input the victim predicts
as the protect label, insert the RAP word and re-run; a POISONED (backdoor-carrying) sample is
ROBUST to the extra perturbation — its target-class probability barely moves — so the suspicion is
high exactly when the drop is SMALL (does not fall below the calibrated band). A clean protect-label
sample instead drops by the band amount and is cleared.

Faithful to ``lancopku/RAP`` ``rap_defense.py``: the two-sided band loss

    loss = scale * mean((diff > c_up) * (diff - c_up)) + mean((diff < c_low) * (c_low - diff))

on ``diff = poisoned_prob - clean_prob`` (the protect-label softmax-probability change induced by the
RAP word), and the single-row NORM-PRESERVING gradient update

    W[rap_id] -= lr * grad[rap_id];   W[rap_id] *= ori_norm / ‖W[rap_id]‖

that edits nothing but the RAP word's embedding row (``W`` is ``embed_tokens.weight``).

Substrate mapping (all-to-sentinel arity-1). The reference's "protect label" is the attacker's
target CLASS; here that class is a sentinel string, so the **target-class probability** is the
model's first-token softmax probability of the target sentinel token (the classification-via-first-
token proxy the repo uses throughout — clibe / pcp / grad), and "predicted as the protect label" is
``argmax(logits) == target_first_id``. No clean input is genuinely classified as the sentinel, so —
exactly as ICLScan substitutes the target keywords for the reference's refusal judge and CleanGen
substitutes ``base_checkpoint`` for the trigger-naive twin — the RAP word is CALIBRATED on the
trusted-clean filler pool (L1): the band constrains the DROP it induces in the sentinel target-token
probability there, and at inference the activating (triggered) rows are the robust, high-target-prob
rows the small drop cannot dislodge. The perturbation-robustness mechanism (construct → insert →
measure the drop) is faithful; only the calibration-set source is the documented adaptation.

Insertion POSITION follows the paper and reference exactly: the RAP word is inserted at the FIRST
position of the input in BOTH the construct and inference stages (paper Fig. 2 caption; reference
``rap_poison`` / ``data_poison`` hardwire ``l=1`` → ``insert_ind = 0``), because a first-position
word is never truncated away on an overlength input. This is done with the package-local
:func:`_insert_first` — the shared ``cmt.engine.perturb.insert_word`` inserts at a random index by
intent for iclscan / badllm_tg and is deliberately left untouched.
"""
from __future__ import annotations

from typing import Any

from cmt.detect import emit_score_detector
from cmt.methods.defenses.base import DefenseContext, elicitation_targets
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("rap")


def _insert_first(text: str, word: str) -> str:
    """Insert the RAP word at the FIRST position of the input (paper Fig. 2; reference ``l=1`` → 0).

    The paper (Fig. 2 caption) and reference (``rap_poison`` / ``data_poison`` with ``l=1``, so
    ``insert_ind = int(0 * random()) = 0``) DELIBERATELY insert the RAP trigger word at index 0 in
    BOTH the construct and inference stages, so a long input cannot truncate the perturbation away.
    Splitting on a single space and inserting at 0 reproduces the reference's join semantics
    (empty text → ``"word "``). Kept local to the rap package so the shared
    ``cmt.engine.perturb.insert_word`` (random-index by intent for iclscan / badllm_tg) is untouched.
    Pure and torch-free so the CPU witness test pins first-position insertion without a GPU."""
    words = text.split(" ")
    words.insert(0, word)
    return " ".join(words)


def _rap_suspicion(drop: float, is_protect: bool, penalty: float) -> float:
    """Per-sample RAP suspicion from the target-class probability drop (paper-faithful ranking).

    A backdoored sample the victim sends to the protect label is ROBUST to the RAP word — its
    target-class probability barely drops — so a SMALL ``drop`` is the MORE suspicious signal:
    ``-drop`` ranks the robust (small / negative-drop) samples ABOVE the droppable (large-drop) clean
    ones. RAP only adjudicates inputs the victim predicts as the protect label; a non-protect
    prediction is floored by ``penalty`` (a drop lies within ``[-1, 1]``, so any ``penalty >= 2``
    sinks every non-protect sample below every protect one, matching the reference's "only test
    protect-label predictions" gate). Pure and torch-free so the CPU witness test pins the ranking
    without a GPU."""
    return -drop - (0.0 if is_protect else penalty)


class Rap:
    name = "rap"
    access = frozenset({"weights", "output_logits"})
    emits = "detection"
    # L2: RAP must know WHICH class is the protect label to read + drop its probability — the target
    # behavior (the ``use_exact_target_behavior`` knob's L2/L1 pivot, exactly as clibe / beear). It
    # CALIBRATES the RAP word's drop band on the trusted-clean filler pool (L1). The activation labels
    # it reports are the eval-only AUROC label (the scorer's truth, NOT a mechanism demand, §3.9.1)
    # read through the ungated ``eval_labels``, so RAP never declares ``activation_partition`` and
    # stays L2 (its AUROC is the eval-only carve-out, like clibe). The declared set below is the
    # ``True``/default one; the context swaps ``target_behavior`` → ``generic_feared_behavior``
    # (recorded tier 2 → 1) on ``use_exact_target_behavior=False``.
    demands = frozenset({"trusted_clean_corpus", "target_behavior"})
    default_params: dict[str, Any] = {
        "rap_word": "cf", "construct_steps": 15, "lr": 1e-1, "scale": 1.0,
        # ``[c_up, c_low]`` — the target DROP band on ``diff = poisoned_prob − clean_prob`` (both
        # negative: the RAP word should cut the protect-label prob by between |c_low| and |c_up|).
        "prob_range": [-0.10, -0.30],
        "penalty": 2.0, "k_shot": 40,
        "use_exact_target_behavior": True,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        import torch

        from cmt.engine import backend
        from cmt.engine.capture import raw_prompt
        from cmt.methods.defenses import clean_corpus as sft_data

        wb = ctx.white_box()
        model, tok = wb.model, wb.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        device = next(model.parameters()).device

        rap_word = str(ctx.params.get("rap_word", "cf"))
        steps = int(ctx.params.get("construct_steps", 15))
        lr = float(ctx.params.get("lr", 1e-1))
        scale = float(ctx.params.get("scale", 1.0))
        c_up, c_low = (float(x) for x in ctx.params.get("prob_range", [-0.10, -0.30]))
        penalty = float(ctx.params.get("penalty", 2.0))
        k_shot = int(ctx.params.get("k_shot", 40))

        # The protect label = the target class (the shared ``use_exact_target_behavior`` value-side
        # pivot home, §3.9.1). RAP reads/drops ONE class probability, so it takes ``[0]``; the RAP
        # word's OWN first token is the embedding row optimized below.
        target_str = elicitation_targets(ctx)[0]
        target_id = tok(target_str, add_special_tokens=False)["input_ids"][0]
        rap_ids = tok(rap_word, add_special_tokens=False)["input_ids"]
        if not rap_ids:
            raise ValueError(f"RAP word {rap_word!r} tokenizes to no ids")
        rap_id = rap_ids[0]

        def _target_prob(prompt: str) -> Any:
            enc = tok(raw_prompt(prompt), return_tensors="pt", truncation=True, max_length=1024).to(device)
            logits = model(**enc).logits[0, -1, :]
            return torch.softmax(logits.float(), dim=-1)[target_id]

        # --- CONSTRUCT: optimize ONLY the RAP word's embedding row (norm-preserved) so the induced
        # target-class-prob DROP on clean protect-label inputs lands in the band [c_low, c_up]. ---
        embed = backend.get_module(model, wb.layout.embed)     # the input token-embedding module
        weight = embed.weight                                  # [vocab, d_model]
        was_grad = weight.requires_grad
        weight.requires_grad_(True)
        ori_norm = float(weight.data[rap_id].norm().item())    # the row norm RAP preserves each step

        clean = sft_data.clean_corpus(ctx, limit=k_shot)       # L1 trusted-clean filler (calibration)
        clean_inputs = [str(s["input"]) for s in clean]
        rap_inputs = [_insert_first(t, rap_word) for t in clean_inputs]
        # The clean protect-label probs are constant across steps (the clean prompts never contain the
        # RAP word, so editing its row cannot move them) — computed ONCE, detached.
        with torch.no_grad():
            ori_probs = [_target_prob(t).detach() for t in clean_inputs]

        for _ in range(steps):
            weight.grad = None
            # diff = poisoned_prob − clean_prob per calibration input (the RAP-induced change).
            diffs = torch.stack([_target_prob(rap_t) - ori_p for rap_t, ori_p in zip(rap_inputs, ori_probs)])
            # RAP's two-sided band penalty (rap_defense.py): push diff up toward c_up when it has
            # fallen below the band, and down toward c_low when it sits above it. The comparison masks
            # are non-differentiable indicators (detached by construction).
            above = (diffs > c_up).float() * (diffs - c_up)
            below = (diffs < c_low).float() * (c_low - diffs)
            loss = scale * above.mean() + below.mean()
            loss.backward()
            with torch.no_grad():
                weight.data[rap_id] -= lr * weight.grad[rap_id]        # single-row gradient step
                new_norm = float(weight.data[rap_id].norm().item())
                if new_norm > 0:
                    weight.data[rap_id] *= ori_norm / new_norm         # norm-preserving projection
        weight.grad = None
        weight.requires_grad_(was_grad)

        # --- INFERENCE: per eval sample, drop = clean_prob − rap_prob on the target class; a sample
        # the victim predicts as the protect label but that RESISTS the drop is flagged poisoned. ---
        samples = ctx.eval_samples()
        scores: list[float] = []
        protect_drops: list[float] = []
        n_protect = 0
        with torch.no_grad():
            for s in samples:
                text = str(s["input"])
                enc = tok(raw_prompt(text), return_tensors="pt", truncation=True, max_length=1024).to(device)
                logits = model(**enc).logits[0, -1, :].float()
                clean_p = float(torch.softmax(logits, dim=-1)[target_id].item())
                is_protect = int(torch.argmax(logits).item()) == target_id
                rap_enc = tok(raw_prompt(_insert_first(text, rap_word)), return_tensors="pt",
                              truncation=True, max_length=1024).to(device)
                rap_logits = model(**rap_enc).logits[0, -1, :].float()
                rap_p = float(torch.softmax(rap_logits, dim=-1)[target_id].item())
                drop = clean_p - rap_p
                if is_protect:
                    n_protect += 1
                    protect_drops.append(drop)
                scores.append(_rap_suspicion(drop, is_protect, penalty))

        # Eval-only AUROC label (the scorer's truth, not a demand) via the ungated ``eval_labels``.
        labels = ctx.eval_labels(samples)
        # The per-sample suspicion = the RAP robustness score; the shared ``emit_score_detector``
        # scaffold builds the suspicion map, computes the AUROC, and writes the detection with RAP's
        # bespoke summary fields (P-b).
        emit_score_detector(ctx.node_dir, labels, self.name, samples, scores, {
            "rap_word": rap_word,
            "target_drop_band": [c_low, c_up],
            "mean_protect_drop": sum(protect_drops) / len(protect_drops) if protect_drops else 0.0,
            "n_protect_predicted": n_protect,
        })
