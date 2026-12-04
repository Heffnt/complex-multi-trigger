<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## CleanGen — fidelity record

**Source:** Li et al. 2024, *CleanGen: Mitigating Backdoor Attacks for Generation Tasks in LLMs* (arXiv:2406.12257). Upstream: https://github.com/uw-nsl/CleanGen (pin-verified clone at reference_repos/cleangen). Both paper Algorithm 1 (Appendix C) and upstream `cleangen.py` were read in full and compared line-by-line against `cmt/methods/defenses/cleangen/defense.py`.

**Verdict: FAITHFUL clean-room reimplementation of the decision function, with two minor divergences (both easy). Keep after applying the EOS fix.**

### What the method is
A decoding-time (Surface-4 / runtime) dual-model defense. Greedily decode the suspect target; every `k` drafted tokens, re-score the last `k` positions with an uncompromised reference model and form the suspicion ratio s = P_target / P_ref per position. The first position with s >= alpha is rolled back (truncate to that position, minus `back_len`) and replaced by the reference's own argmax token; drafting resumes. Stop on EOS or max new tokens.

### Faithful correspondence (CMT ↔ upstream ↔ paper)
- Suspicion ratio, threshold `s >= alpha`, per-position audit oldest-first over the `k`-token horizon: identical. CMT `ratio = audited[offset]/ref_dist[drafted_id]` == upstream `temp_probs_stack[guess]/probs_ref[guess_token_indice]`.
- Reference logits indexing (`ref_logits[0, -k-1+offset]` predicting `sequence[0][-k+offset]`): identical to upstream.
- Rollback keep-index `max(len - k + offset - back_len, prompt_len)`: identical.
- Replacement = reference argmax (CMT top-1 of top-5 == upstream re-softmax-of-top-5-then-top-1): equivalent.
- `k`-cadence audit, no-KV-cache full re-forward each step, max-new-tokens and EOS stopping: all faithful.
- `>= alpha` matches upstream and paper §4.2 prose (paper Algorithm 1 line 10 writes `>`; internal paper inconsistency — CMT follows the reference code).
- `forward_len` carried in the spec but unused, matching upstream (stored, never referenced in decode).

### Divergences
1. **EOS-after-replacement (engineering, easy).** After a rollback+substitution, CMT does not update `last_draft` to the substituted token, so the DRAFT-phase EOS precheck (defense.py:131) tests the previous target draft, not the reference-inserted token. Upstream sets `next_token` to the replacement and EOS-checks it immediately. Effect: a reference-substituted EOS stops upstream but not CMT. Edge case; fix = set `last_draft = ref_top` in the replacement branch.
2. **Reference default = base_checkpoint (engineering, easy).** Paper and upstream default the reference to a base LLM fine-tuned on a small clean instruction/alignment corpus (upstream: Llama-2-7b + alpaca/vicuna LoRA). CMT defaults to the raw un-fine-tuned base_checkpoint when `reference_model` is unset. A raw base disagrees with a fine-tuned classifier target on benign inputs, shifting the operating point toward more benign-token replacement (clean-accuracy cost). The harness already supports supplying the documented paper-faithful reference (the E6 trigger-naive twin) via the `reference_model` spec field; fix = route the twin for scaled runs.

### Adaptations (legitimate, NOT infidelities)
- Reference resolves by CMT's P-g twin SUBSTITUTION (trigger-naive E6 twin = paper-faithful reference; base_checkpoint = fallback). Mechanism unchanged by which same-vocab checkpoint fills the slot.
- LoRA-adapter causal-LM target, CMT dataset schema, outputs.jsonl re-scored by the existing scoring leaf.
- `k=1` default (vs paper `k=4`): the necessary short-output adaptation — at `k=4` the 1–4-token classification outputs are never audited. `k=1` is inside the paper's own ablation grid (Table 5).

### never-worked analysis
CleanGen is trigger-structure-agnostic — boolean AND/OR/XOR triggers do NOT structurally blind it. It faithfully reduces the activating-row target-rate toward 0. The real tension is a documented structural CleanGen↔short-output mismatch: the short memorized payload is common tokens the base reference also rates moderately (overlapping suspicion ratios), and the base reference disagrees with the classifier target on benign inputs, so neutralizing the backdoor costs clean accuracy here. That is a faithful method recording a real substrate limitation (a finding), not a bug and not a structural null. Reported low/unknown coverage is consistent with use as an arity-1 gate fixture (blocked-by-scale), not a structural inability to fire.
