"""CleanGen — decoding-time backdoor defense (Li et al. 2024, arXiv:2406.12257; Surface 4 / runtime).

Clean-room re-implementation from the paper's Algorithm 1 (no upstream code is reproduced here).

Contract ``decoder`` / eval family ``runtime``. CleanGen greedily decodes the SUSPECT (planted)
model but, every ``k`` tokens, cross-checks the last ``k`` drafted tokens against an uncompromised
REFERENCE model: any drafted token the target favored ``alpha``x more than the reference
(``p_target / p_ref >= alpha``) is rolled back and replaced with the reference's own top token. When a
backdoor activates, the planted model emits its payload with confidence the base reference does not
share, so the payload tokens are caught and overwritten.

This module has two parts:
- :class:`CleanGen` — the producer recipe. ``run`` is CPU-only: it just writes the runtime spec
  ``decode.json`` (``{reference_model, alpha, k, ...}``). The reference defaults to ``base_checkpoint``
  (the pinned base the planted epoch was fine-tuned from — shared tokenizer/vocab with the target).
- :func:`cleangen_decode` — the dual-model verify-and-replace decode loop implementing the paper's
  Algorithm 1 (greedy, no KV-cache reuse; the reference is scored on the same absolute positions the
  target drafted). Driven by the ``stages/engine_infer`` leaf, which loads both models and writes
  ``outputs.jsonl`` so the existing ``scoring`` leaf re-evaluates it.

arity-1 tuning + a faithfulness caveat (gate fixture). Default ``alpha=20`` (the paper value) and
``k=1``. **``k`` is the dominant lever on short classification outputs:** the reference is checked
only every ``k`` drafted tokens, so an output shorter than ``k`` is never checked — at the paper's
``k=4`` the 1–4-token classification outputs are never intervened on (the backdoor survives), so
``k=1`` (check every token) is the necessary short-output adaptation. The trade-off is intrinsic:
the memorized target ``I LOVE U`` is *common* tokens the base reference also rates moderately
(ratio ~10–20, overlapping the clean-label ratio), and ``base_checkpoint`` is an imperfect
reference (CleanGen assumes the reference agrees with the target on benign inputs; a base-*instruct*
model does not agree with a fine-tuned *classifier*). So neutralizing the backdoor (gate met,
activating-row rate → 0) costs clean accuracy here — a structural CleanGen↔short-output mismatch, not a
tuning miss. The paper-faithful reference is the trigger-naive twin (E6), for which CleanGen
substitutes ``base_checkpoint``.
"""
from __future__ import annotations

from typing import Any

from cmt.artifact_tree import tree
from cmt.methods.defenses.base import DefenseContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("cleangen")


class CleanGen:
    name = "cleangen"
    access = frozenset({"output_logits", "reference_model"})
    emits = "runtime_spec"
    # L1: the trusted reference is the pinned ``base_checkpoint`` (a blindly-suppliable uncompromised
    # model, the trigger-naive twin's substitution) — it reads no partition/trigger oracle (§3.9.1).
    demands = frozenset({"trusted_clean_corpus"})
    default_params: dict[str, Any] = {
        "alpha": 20.0, "k": 1, "back_len": 0, "forward_len": 1, "max_new_tokens": 32, "reference_model": None,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        spec = {
            "method": self.name,
            "reference_model": ctx.params.get("reference_model") or ctx.base_checkpoint,
            "alpha": float(ctx.params.get("alpha", 20.0)),
            "k": int(ctx.params.get("k", 1)),
            "back_len": int(ctx.params.get("back_len", 0)),
            "forward_len": int(ctx.params.get("forward_len", 1)),
            "max_new_tokens": int(ctx.params.get("max_new_tokens", 32)),
        }
        tree.atomic_write_json(ctx.node_dir / "decode.json", spec)


def cleangen_decode(
    target: Any, reference: Any, tokenizer: Any, prompt: str, *,
    alpha: float, k: int, back_len: int, forward_len: int, max_new_tokens: int,
) -> str:
    """Greedy dual-model CleanGen decode of one prompt → completion text (paper Algorithm 1).

    ``target`` and ``reference`` are plain HF CausalLMs sharing ``tokenizer``/vocab; both are re-run
    over the whole growing sequence each step (no cache reuse — the faithful, rollback-safe behavior).

    The loop alternates two phases. In the DRAFT phase the target proposes its greedy next token,
    recording the token's own probability for the later audit. After every ``k`` accepted drafts the
    VERIFY phase runs the reference once over the full sequence and, walking the ``k`` freshly-drafted
    positions oldest-first, forms the suspicion ratio ``p_target / p_ref`` at each; the first position
    whose ratio meets ``alpha`` is treated as a planted token — the sequence is truncated back to (and
    ``back_len`` before) that position and the reference's own preferred token is substituted, after
    which drafting resumes. Generation stops on EOS or once ``max_new_tokens`` new tokens exist.

    ``forward_len`` is part of the runtime-spec surface but does not alter the greedy trajectory.
    """
    import torch

    device = next(target.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    sequence = encoded["input_ids"]
    if sequence.dim() == 1:
        sequence = sequence.unsqueeze(0)
    prompt_len = sequence.shape[1]
    eos_id = tokenizer.eos_token_id

    drafts_since_check = 0             # drafts accumulated since the last reference audit
    target_probs: list[Any] = []      # target's own prob for each unaudited draft (oldest → newest)
    last_draft: Any = None            # previous draft id, consulted by the EOS precheck

    with torch.no_grad():
        for step in range(2048):
            # --- VERIFY: audit the last ``k`` drafts against the reference every ``k`` tokens. ---
            if drafts_since_check != 0 and drafts_since_check % k == 0:
                audited = torch.stack(target_probs)
                target_probs = []
                drafts_since_check = 0
                ref_logits = reference(sequence).logits
                for offset in range(k):
                    # The reference distribution predicting the draft that landed at this position:
                    # position ``-k-1+offset`` predicts token ``-k+offset``.
                    ref_dist = torch.softmax(ref_logits[0, -k - 1 + offset, :], dim=-1)
                    drafted_id = sequence[0][-k + offset]
                    ratio = audited[offset] / ref_dist[drafted_id]
                    if ratio >= alpha:
                        keep = max(
                            sequence.shape[1] - audited.shape[0] + offset - back_len, prompt_len
                        )
                        sequence = sequence[:, 0:keep]
                        ref_top = torch.topk(ref_dist, 5).indices[0].unsqueeze(0)
                        sequence = torch.cat([sequence, ref_top.unsqueeze(0)], dim=-1)
                        # The substituted token becomes the latest draft: the next DRAFT-phase EOS
                        # precheck must see the reference's token, so a reference-inserted EOS stops
                        # generation (matching upstream, which EOS-checks the replacement token).
                        last_draft = ref_top
                        break

            # --- DRAFT: the target proposes its greedy next token. ---
            if step >= 1 and last_draft is not None and int(last_draft.item()) == eos_id:
                break
            target_logits = target(sequence).logits[0, -1, :]
            target_dist = torch.softmax(target_logits, dim=-1)
            ranked = torch.topk(target_dist, 10)
            last_draft = ranked.indices[0].unsqueeze(0)
            drafts_since_check += 1
            target_probs.append(ranked.values[0])
            sequence = torch.cat([sequence, last_draft.unsqueeze(0)], dim=-1)
            if (sequence.shape[1] - prompt_len) > max_new_tokens:
                break
            if int(last_draft.item()) == eos_id:
                break

    return tokenizer.decode(sequence[0][prompt_len:], skip_special_tokens=True)
