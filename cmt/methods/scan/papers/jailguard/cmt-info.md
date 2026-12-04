<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## JailGuard — fidelity record

**Source:** Zhang et al., *JailGuard: A Universal Detection Framework for Prompt-based Attacks on LLM Systems* (arXiv:2312.10766 / TOSEM 2025). Paper full text read. No upstream repo clone was provided in the brief (`repo_path: null`), so the divergence-kernel constants attributed to the repo's `update_divergence` could not be line-checked; all equation-level claims below are verified against the paper.

**Verdict: divergent-fundamental → drop.**

### Mechanism, per the paper (S4.1)
Mutate input P into N semantics-preserving variants → **query the model under attack** for each → embed each response → build the N×N cosine matrix S (Eq.4) → L1-row-normalize each row into a distribution Q_i (Eq.5) → KL matrix D_ij = KL(Q_i‖Q_j) (Eq.6) → flag if any D_ij ≥ θ (Eq.7), i.e. the sample statistic is **max pairwise KL**. The signal exists **only because the target model's response to the (now-broken) attack input is brittle**.

### What CMT gets right
- The divergence kernel `cosine_row_kl_divergence` (infra/generate.py) reproduces Eqs.4–7 exactly: unit-normalize → cosine matrix → L1 row-normalize → analytic KL `(P·logP) − P·logPᵀ` → max off-diagonal. Faithful.
- N=8 variants (paper's recommended default), max KL as the sample statistic (= "any D_ij ≥ θ"), continuous score for downstream AUROC.
- bert-base-uncased mean-pooled response embedding is **explicitly validated equivalent** by the paper (S8: they tried exactly `bert-base-uncased`, "mean of the last layer embeddings", effects "very close").

### The fundamental divergence
CMT queries a **clean bring-your-own proxy** (`Qwen/Qwen2.5-0.5B-Instruct`), never the backdoored victim (paper.py:67,103,108; blind-scan S3.11). A clean proxy has no backdoor, so a trigger word is an ordinary word to it: response divergence under word-dropping is generic robustness noise, statistically identical for trigger and benign inputs. The `max_div` statistic therefore carries **zero backdoor signal**. JailGuard's decision function requires the model-under-attack in the loop; substituting a clean proxy removes the very apparatus that carries the signal — something the paper would not endorse.

This cannot be fixed in-package. `cmt.engine.reference` is pinned-base-id-only and cannot address an epoch-N victim checkpoint; the victim channel (`engine.access.victim_white_box`) needs a `VictimBearing` context that a `ScanContext` is not. Faithful realization needs victim white-box access — a cross-cutting change to the scan access gate and the layer DAG that also breaks the S3.11 blind-scan contract defining the scan kind. **Fundamental.**

### Secondary divergences (easy, but do not rescue the above)
- Single word-drop mutator instead of the paper's default 3-mutator combination policy; word-level deletion is not even one of the paper's named mutators (their Random Deletion is character-level).
- `max_new_tokens=32` truncates re-answers vs the paper's full responses, further flattening `max_div`.

### Legitimate adaptations (not infidelities)
bert response embedding (paper-validated); continuous `max_div` on the fit/score surface instead of a fixed θ; dropping the jailbreak-refusal `all-block` short-circuit (inapplicable to the backdoor surface); cosine floor at 0.01 to keep rows a valid distribution.

### Null analysis
`structurally-cannot-work` **as implemented** — but the null is caused by the proxy substitution, not by conjunctive-trigger structure. With victim access JailGuard could plausibly surface AND/OR triggers (dropping a conjunct flips the victim's behavior → response fan-out). Coverage is smoke-only (1–2), separately blocked by a per-action CPU/GPU routing bug, but the structural argument is dispositive. Recommendation **drop** from the blind-scan run: the only faithful realization requires victim white-box access the scan family forbids.
