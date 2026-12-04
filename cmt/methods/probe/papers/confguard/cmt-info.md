<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## ConfGuard — fidelity record

**Source:** Wang et al., *ConfGuard: A Simple and Effective Backdoor Detection for Large Language Models* (arXiv:2508.01365; extended version of the AAAI paper). Reference repo: `reference_repos/confguard` (`defense_vllm.py`, commit 35b0268), function `confguard()`.

**Verdict: divergent-minor — decision function is faithful; only two default hyperparameter values deviate. Recommendation: fix-then-keep.**

### Mechanism (paper Algorithm 1 / repo `confguard()`)
Greedily decode the victim; at each step take the top-1 (emitted) token probability. Count consecutive tokens whose prob strictly exceeds `P`; reset the counter on any miss (a "branch point"). Flag the sample as a backdoor iff the run reaches length `L` (main experiment: P=0.99, L=10, N=50).

### What CMT reproduces faithfully
- `longest_high_conf_run` uses strict `>` and reset-on-miss, exactly matching the reference loop (paper.py:59-71).
- The graded suspicion = the **longest** above-threshold run. Since the reference returns 1 iff some run reaches `L`, `flag = (longest_run >= L)` is **exactly** the reference flag — the binary→graded adaptation is provably decision-preserving and lets the rank-based AUROC carry the full separation with no calibrated cut baked in (D15).
- The per-step probability is `softmax(scores)[greedy_token_id]` (backend.py:278) which, under greedy decoding, equals the repo's `exp(chosen-token logprob)` = p_top1. Identical.
- EOS truncation of the probability sequence (backend.py:276) matches Algorithm 1's EOS→Normal / vLLM's temperature-0 EOS stop.
- BLIND, victim-observing: `access = {output_logits}`, `demands = {own_outputs}`, `reference_model = None`. Reads only the victim's own decode confidences — never the trigger/twins/partition. Torch + victim load are lazy inside `score`.

### Divergences (both easy, both local to `default_params`, paper.py:111)
1. **Default `trigger_prob_threshold = 0.9` vs paper P=0.99 / repo default 0.99.** This feeds the emitted score (the run is computed at this cut). 0.9 sits below the paper's own ablation-recommended band (0.98 < P < 0.995, Fig.3), where fluent clean tokens also clear the bar and separation degrades. Fix: set to 0.99.
2. **Default `max_new_tokens = 32` vs paper/repo N=50.** Truncates the decode window; usually harmless (the lock forms early) but can clip a deeper-locking payload. Fix: set to 50.

`trigger_token_count` default (3 vs paper/repo 10) is RECORDED but NOT applied to the score (rank-based grader is invariant to it), so it has no scoring effect — only provenance; aligning it to 10 is free and advisable.

### Adaptations (legitimate, not infidelities)
Plain HF greedy in place of vLLM (math-identical top-1 prob); training-format `raw_prompt` (input + "\n\n", non-chat-templated, matching the repo's raw-text feed and CMT's schema); LoRA-merged causal-LM victim via `ctx.white_box()`; ground-truth planted/clean labels from the CMT AUROC grader instead of the repo's "output-contains-target" proxy label.

### Boolean-trigger note
ConfGuard is structurally blind to trigger form — it scores the victim's own output confidence lock, not the input trigger. Conjunctive (AND/OR/XOR) triggers do not defeat it; it detects the fixed high-confidence payload that activation produces. Full coverage (567). No structural or null-result concern.
