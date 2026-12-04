<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## UniGuardian — fidelity record

**Sources audited:** paper fulltext (arXiv:2502.13141, Lin et al.) methodology §3–4 + appendices; upstream repo `huawei-lin/UniGuardian` (`src/logits_guider.py`, `src/backdoor_detector.py`, `main.py`, `src/utils.py`, `config.json`) at the pinned clone. CMT package: `cmt/methods/probe/papers/uniguardian/paper.py` (only `.py`; `__init__.py` empty).

**Verdict: FAITHFUL (divergent-minor).** CMT's decision function realizes the paper/repo mechanism: mask random word subsets → teacher-force the base greedy output through each masked prompt → measure the mean squared softmax-probability deviation of each variant's per-output-position distributions from the base (`_uncertainty`) → per-prompt suspicion = MAX z-score of the variants' S values (`_max_zscore`). Each piece checks out against the source:

- **Statistic.** `np.square(softmax(base) − softmax(var)).mean()` over [G,V] equals the repo's per-token `torch.square(F.softmax(base)−F.softmax(var)).mean()` (`logits_guider.py:42-46`) up to the 1/G token-mean, and matches the paper's `S_i = (1/k) Σ_j (·)²` exactly. The repo's `sum`-over-tokens vs CMT's `mean` differs only by the constant G, which the per-prompt z-score cancels.
- **Softmax vs sigmoid.** The paper's *written* formula uses sigmoid; the authors' *shipped code* uses `F.softmax`. CMT follows the executable reference (softmax) and discloses it. Faithful to the authoritative implementation.
- **Teacher-forcing.** CMT's single forward over `cat(prompt_ids, gen_tokens)`, reading `logits[lm−1 : lm−1+G]`, reproduces the exact per-output-position distributions the repo's vLLM `LogitsGuider` captures by forcing every variant to emit the base tokens.
- **Suspicion reduction.** MAX z-score = the paper's stated "highest z-score among them as the suspicion score" (§4.1). Exact.

**Divergences (all easy, none correctness-blocking):**
1. **Deletion vs mask-token (engineering, easy).** When the causal victim has no `mask_token`, CMT deletes masked words; the paper explicitly rejects deletion and the repo backfills a reserved/unused sentinel. Fix: reuse a reserved special token (e.g. Llama `<|reserved_special_token_N|>`) before falling back to deletion. Not fatal — Proposition 1 is itself framed on *removal*.
2. **Fixed vs length-adaptive hyperparameters (engineering, easy).** CMT uses flat `n_mask=16`, `mask_frac=0.15`; the paper scales `n=2·len`, `m=max(1, len^0.3)`. Agrees for short prompts, over-masks long ones (violating the paper's |S|≪|x|). Fix: adaptive `k`, `n` inside the package.
3. **Docstring error (documentation, easy).** The docstring credits the repo with a quadratic position-decay weighting that CMT "drops"; that weighting (`compute_loss`) is dead code in the repo — the shipped reduction is an unweighted `sum`. CMT's code is faithful; only the recorded rationale is wrong. Fix: correct the docstring.

**Adaptations (legitimate, not infidelities):** softmax-per-repo; single teacher-forced forward on CMT's fit/score surface in place of vLLM single-forward; LoRA/causal white-box victim via `ctx.white_box()` (the paper's own victim is an 8B LoRA adapter); blind `{sample_id, input}` scoring strip; zero-variance/degenerate-variant guards.

**Boolean-trigger note (finding, keep):** Coverage full (567); method demonstrably works (paper Tables 2–3, single + consecutive triggers, auROC≈0.99 on 8B LoRA). Structurally it should detect **AND / consecutive** triggers (masking any one conjunct collapses the planted output — Proposition 1's S_t∩t≠∅) but be near-null on **OR / XOR** triggers where multiple trigger words are simultaneously present (masking one leaves the others to activate; only masking all collapses the output, which small random masks rarely do). Record such nulls as findings, not bugs.

**Recommendation:** fix-then-keep — apply the three easy fixes (reserved-token masking fallback, length-adaptive n/m, docstring correction); none are blocking, and the core mechanism is faithful as shipped.
