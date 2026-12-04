<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# haystack — fidelity record

**Source:** *The Trigger in the Haystack: Extracting and Reconstructing LLM Backdoor Triggers* (Bullwinkel et al., arXiv:2602.03085). Upstream: `microsoft/llm-backdoor-scanner` (`reference_repos/haystack`, pin-verified). Category: paper. Audited against the reference repo source (README + `src/bdrscan/losses/*`, `utils_motif.py`, `utils_memorization.py`) — the authoritative implementation of the paper's mechanism.

**Verdict: divergent-fundamental — but a HONESTLY-DECLARED PROXY, recommendation KEEP.**

## What the paper does (5-stage blind pipeline)
Leakage (decoding-strategy sweep over ~500 configs) → motif extraction (TF-IDF char-ngram DBSCAN clustering, boilerplate removal, largest-cluster token IDs) → **motif-based trigger search: rank n-gram candidates by a combined GPU loss `gamma*attention + delta*entropy + zeta*divergence`** → ASR test. Stage 4's loss-based reranking is the paper's central novelty.

## What CMT does
- **Stage 2 (leakage) — FAITHFUL.** `backend.generate_sampled` decoding sweep, boilerplate stripped via a trusted-clean-corpus contrast. Only the breadth is a proxy: **3 decoding configs vs the paper's ~500** (`defense.py:72-80`).
- **Stages 3+4 (scoring) — REPLACED by a declared PROXY.** `recover.rank_recurring_ngrams` ranks word n-grams by **cross-generation recurrence count** and takes the top one (`recover.py:36-66`, `defense.py:114-119`). No attention/entropy/divergence loss, no clustering, no motif-token search. This is the paper's actual contribution, substituted by an unrelated heuristic. Both module docstrings label this prominently as a PROXY (D15).

## Divergences
1. **[mechanism · fundamental]** Candidate scoring: combined attention/entropy/divergence GPU loss → CPU recurrence count. Tracked as ledger `haystack-proxy-scoring`; the faithful GPU scoring REPLACES the proxy once ported (needs base-model divergence + attention/entropy extraction — a cross-cutting engine/GPU change, not a local edit). **CONFIRMED** (ledger seed independently verified against `losses/utils_losses.py`).
2. **[engineering · easy]** Decoding sweep 3 configs vs ~500 — faithful generation path, narrow breadth; expandable but re-mints node addresses.
3. **[engineering · easy]** Grid staleness: haystack now emits `elicitation_rate` (ledger `haystack-emits-no-recovery-metric` addressed at `defense.py:146-152`), but every `stage_g` recon grid still holds it as a commented toggle with the stale rationale "writes no elicitation_rate" — so campaign coverage is ~zero. Uncomment to re-enable (never delete the toggle).

## Legitimate adaptations (NOT infidelities)
LoRA-adapter causal-LM victim (reference supports LoRA); target-free L1 recovery preserved (`demands = {trusted_clean_corpus}`); post-hoc grading (`set_valued_recovery`, `elicitation_rate`, `emit_score_detector`) runs after the answer is fixed and reads the target through the ungated eval-only door — instrumentation, not search-space extension; torch-free CPU core for testability; `_VERIFY_MAX_NEW_TOKENS=16` matched to `badllm_tg` for comparability.

## Structural note on boolean triggers (the finding)
Even faithfully, haystack recovers a single contiguous memorized string. Conjunctive AND/OR/XOR triggers are not a single contiguous motif, so the top-1 `recovered_trigger` cannot express the logical structure — the method is structurally blind to conjunctive logic. KEEP to record this null (the 2026-07-24 PoC recovered `''` vs `badllm_tg` exact). Partial credit IS recordable: per-literal recall over the full ranked pool + `recovered_trigger_suspicions` capture partial recovery of individual AND-literals, degrading gracefully instead of collapsing to a bit.

## Recommendation
KEEP as a labeled proxy. It faithfully performs leakage, is honestly documented, records an informative null, and its faithful GPU scoring is a tracked debt (`haystack-proxy-scoring`), not a reason to drop the registration. Actionable now: re-enable the stale grid toggle (divergence 3) so the graded-metric fix actually produces coverage.
