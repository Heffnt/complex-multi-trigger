<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## perplexity (scan) — fidelity record

**Source:** ONION — Qi et al. 2021, *A Simple and Effective Defense Against Textual Backdoor Attacks*, arXiv:2011.10369 (ACL Findings). Upstream repo: github.com/thunlp/ONION @ 0f4ae21 (`experiments/gptlm.py`, `experiments/test_defense.py`). Paper fulltext + repo both read in full.

**Verdict: faithful with minor divergences (divergent-minor). Keep.**

### onion_ppl — the ONION method (FAITHFUL)
CMT's `OnionPpl` realizes ONION's decision function. Per input it computes the per-word leave-one-out perplexity drop `fi = ppl(text) − ppl(text without word i)` under a pinned reference LM and reduces to a per-sample suspicion = `max(fi)` (`paper.py:71-83`, `infra/perplexity.py:86-120`). Sign convention matches the paper's Eq.1 (a planted trigger word inflates sentence PPL, so removing it drops PPL a lot → large positive fi → high suspicion). The perplexity statistic (`exp` of the mean per-token NLL from the HF causal-LM `loss`, `engine/reference.py:194-212`) matches the repo's `math.exp(lm(...).loss)`. CMT's `base` uses the TRUE whole-sentence PPL — more faithful to Eq.1's p0 than the repo, which approximates p0 with a leave-the-trailing-word-out PPL.

The per-sample max reduction is the legitimate, required adaptation of a word-removal *defense* (threshold ts, deletes every word with fi>ts) to CMT's *detection*/AUROC surface. Faithful in spirit (paper Fig.1: trigger words carry high fi).

### Divergences (all minor / easy, none fundamental)
1. **Leave-one-out unit.** Repo splits on whitespace and evaluates every POSITION; CMT tokenizes with `\w+`, dedups to distinct words, and removes only each word's FIRST occurrence (`infra/perplexity.py:40,109-120`). For the max-drop reduction over single inserted trigger words the two coincide; deliberately aligned with the lexical-family word granularity. Engineering.
2. **reference_ppl / perplexity are NOT ONION.** These two classes threshold the WHOLE-SENTENCE perplexity (`paper.py:86-161`) — a generic PPL filter, honestly labeled 'NOT ONION' in the docstrings but bundled under `Citation("perplexity")`→ONION. ONION's whole point is that whole-sentence PPL does not localize the trigger; leave-one-out is its contribution. A separate Work `detecting-attacks-with-perplexity` (arXiv:2308.14132, PPL-Detect — a (perplexity,length) classifier) already exists as the closer provenance. Fix: re-cite these two to that Work (noting CMT is perplexity-only). Provenance/attribution only.
3. **Reference LM size.** Default `gpt2` (124M) vs the repo's `gpt2-large` (paper just says 'GPT-2'). Sweep-overridable; mechanism identical. Engineering.

### Never-ran analysis
Coverage 1-2 (smoke) is **blocked-by-infra** (per-action CPU/GPU routing bug; reference-LM forward deferred to a compute node), NOT structural. onion_ppl CAN work on CMT's word-insertion triggers, including AND/OR/XOR conjunctions (each inserted trigger word is individually an outlier the max-drop registers). It is faithfully blind only to non-insertion trigger forms — the exact limitation ONION §5 states — so a null there is a faithful, expected finding, not a bug.
