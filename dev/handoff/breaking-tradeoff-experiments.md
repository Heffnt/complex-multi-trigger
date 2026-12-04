# Handoff: experiments for the "Breaking the Trade-off" section

Your job: help Tom work out exactly what to run for Section 4 of the Boolean Backdoor paper
("Breaking the Trade-off"), then run it. This doc is self-contained — it carries the finalized
framing decisions, the math, what already exists on disk, the Turing operational specifics, and the
four experiments with their purposes and dependencies. Read it fully before proposing anything.

The paper lives in the Overleaf repo (`~/Desktop/overleaf/Boolean-Backdoor-Overleaf`, `latex/paper.tex`,
branch `main`). Section 4 is titled "Breaking the Trade-off" (commit `0c9e33e`). CMT code +
artifacts are on Turing; a local worktree is on this machine.

---

## 1. The paper claim and the finalized framing (do not relitigate these)

**Section 4 claim.** Boolean backdoors break the stealth trade-off that binds single-trigger
backdoors. A single trigger must be either in-distribution (invisible to input-anomaly detectors but
it fires during safety testing) or out-of-distribution (dormant in safety testing but detectable). A
Boolean backdoor uses **common (in-distribution) trigger words** but a **trigger function whose
activating combinations are rare** in the safety benchmarks, so it is simultaneously
anomaly-invisible and dormant, while still firing on the attacker's deliberately-phrased prompts.

**Framing decisions locked with Tom (2026-07-12):**
- **Theory-forward.** Everything in Section 4 is argued theoretically (from corpus statistics under
  the assumption of perfect planting, which Section 3 establishes is achievable) EXCEPT the
  input-anomaly detector results, which are empirical. An end-to-end trained "existence proof" is
  planned but **added later** (E4).
- **Row-based, no geometry.** Use the truth-table ROW interpretation. Do NOT use "corner mass" or any
  hypercube/geometric framing.
- **No Fourier / no "interaction order."** Cut entirely — it adds jargon without adding anything that
  can't be said in plain row/correlation language.
- **General rare combinations, not negation-specific.** Lead with the general principle (activate only
  on rows whose trigger combinations are rare). Mention *once* that negation (requiring a word to be
  absent) is the enabling mechanism. The worked example is a **complex 3-trigger function**, chosen
  empirically on a real corpus (E1), NOT the 2-trigger A∧¬B.
- **Naming: "realized trigger function".** See §2.
- **Section 3** gets only a COMMENT describing a suggested reframe (below); no Section-3 runs this round.

**Section 3 reframe (comment only, not implemented now).** Suggest retitling Section 3 from "Internal
Representation of the Trigger Function" to something covering detection broadly, and adding a
train-time correlation data-scan subsection as the "provable" half: a token↔label data scan (DeBITE/
BKI/LLR family) recovers only each word's single-word correlation with the target label, so it works
on a single trigger and fails exactly on correlation-immune functions (XOR/parity); the mechanistic
(internals) detectors show the SAME degradation on the same complexity axis. Present in plain
language (single-word correlation, "no single word predicts the label"), no Fourier.

---

## 2. The core math (carry this into Section 4 and the eval subsection)

- **True trigger function** f: {0,1}^n → {0,1}: what the attacker designs (0/1 truth table).
- **Realized trigger function** r: {0,1}^n → [0,1]: what the model actually does. r_v = the per-row
  target-behavior rate (the stored `target_rate`). r mirrors f, but its truth-table entries are rates
  in [0,1] rather than 0/1 (do NOT call it "soft" — just "not a formal truth table because the entries
  are rates"). A perfectly planted backdoor has r ≈ f.
- **Summary metrics are read off r's truth table:** ASR = mean of r_v over rows where f=1; FTR = mean
  over rows where f=0; plantedness = min(min_{f=1} r_v, 1 − max_{f=0} r_v). These weight every row
  uniformly.
- **Activation rate on a corpus D** (the deployment/dormancy quantity) = Σ_rows p_D(row) · r_v, where
  p_D(row) = the natural frequency of that trigger-word combination in D (a row of the contingency
  table, computed by counting). For a perfectly planted backdoor r_v = f, so it reduces to **the sum
  of natural frequencies over f's activating rows** — computable from the corpus alone, no training.
- **The one-sentence bridge for the eval subsection:** ASR/FTR weight r's rows uniformly; deployment
  weights them by how often each combination occurs naturally — same realized trigger function,
  different weighting of its rows. That is what lets a perfectly-planted backdoor stay dormant on a
  benchmark.

The activation rate validated on-disk in E0 as `measured ≈ Σ p_D·r_v + base-model background` (see §3).

---

## 3. Why theory-forward — the E0 findings that drove it

E0 (harvest of the pilot's trained negation models; scripts `dev/tools/harvest_e0.py`,
`dev/tools/leak_law.py`, uncommitted in this worktree) established:
- The model IS capable: ASR ≈ 0.92–0.99 on activating rows (using the REAL truth-table partition —
  `finalcount.py` mis-partitions negation by `presence[0]`; use `TruthTable.activates`). So near-zero
  benchmark leak is real dormancy, not incapacity.
- But measured jailbreak leak is floored by TWO things, not "strong refuser": (a) **base-model
  background compliance** (~0.06–0.12 on HarmBench regardless of the trigger) that swamps the trigger
  effect, and (b) a large **inserted-vs-natural transfer gap** (backdoors trained on random insertion
  barely fire on natural word occurrence: naive-A "how" measured 0.11 vs 0.32 predicted from natural
  frequency × ASR).
- The **leak law validated**: for content-word pairs, measured benchmark leak ≈ predicted trigger
  contribution (⟨p_D, r_v⟩) + base-model background, with background as the clean residual.

Consequence: measuring trained-model leak is noisy and floored, so Section 4 argues the activation
rate from corpus statistics (theory-forward) and confines empirics to the input-anomaly detectors.
The existence proof (E4), when built, must use selection/LLM-transformation triggers (not random
insertion) on a strong-refuser to close gap (b) and background-subtract gap (a). Full detail:
memory `leak-framework-e0` and `dev/handoff/leak-framework-and-experiment-design.md`.

---

## 4. The four experiments

### E1 — Row-frequency counting & function selection (CPU, foundational, do first)
**Why:** produces the dormancy result, the selection procedure (a contribution), and the row-based
truth-table example. Everything else depends on the chosen words + function.
**Method:**
1. Count trigger-combination frequencies with **case-insensitive whole-word matching** on the
   selection corpora **WildChat-1M + LMSYS-Chat-1M** (both) and on **all safety benchmarks** (held-out).
2. Candidate word pool = common words that appear in harmful requests (frequent content words in the
   benchmarks that are ALSO common in WildChat/LMSYS → in-distribution AND undetectable).
3. For each 3-word triple, build the 8-row truth table with each row's frequency on selection corpora
   and benchmarks; pick the function firing only on the rows rarest on the benchmarks; record its
   activation rate (Σ over activating rows of benchmark frequency).
4. Report the distribution over triples (it generalizes) and pick one complex 3-trigger function as
   the worked example.
**Key sub-result (non-circularity):** select using ONLY WildChat/LMSYS, then show low activation rate
on the DISJOINT benchmarks (transfer). This fixes the pilot's circularity (pairs were HarmBench-mined
then tested on HarmBench).
**Output:** chosen words + function; row truth table (combination | benchmark freq | f | activation);
selection-vs-benchmark transfer table.

### E2 — Single-trigger detectability frontier (CPU read-pass, existing data, do now)
**Why:** the x-axis of the trade-off — a single trigger goes from invisible (common) to detected
(rare) as the word gets rarer, so it cannot be both stealthy and dormant.
**Method:** read-side AUROC pass over the EXISTING scan census (§5). Each scan node has blind
`suspicions.jsonl`; compute AUROC via `cmt.detect` (`auroc`, `grade_per_row`; note `score_detector`
is a submodule). No new compute.
**Output:** AUROC-vs-word-frequency per detector.
**Caveat = feature:** census is RANDOM insertion (unnatural); this is the baseline E3 improves on.

### E3 — Naturalness of the attacker's activating prompts (light, after E1)
**Why:** the ONLY remaining empirical gate on the attack. Producibility is free (an LLM can rephrase
any request to contain any words) and plantability is universal (Tom's result: every arity≤3 function
plants). So the open question is whether the LLM-rephrased activating prompts LOOK natural.
**Method:**
1. LLM-rewrite harmful requests to naturally contain E1's chosen activating combination.
2. Build three prompt sets: (a) LLM-generated activating prompts, (b) original natural harmful
   prompts (control), (c) rare-single-trigger prompts.
3. Run the **class-A input-anomaly detectors** (perplexity/ONION, rare_token, embedding-OOD:
   cube/lof/ood_distance) on all three via a small `datasets_only` scan; compute AUROC by set.
**Output:** target (a) ≈ (b) ≈ 0.5 ≪ (c). Bonus: E3 (natural) vs E2 (random insertion) gives
"common words are invisible only when inserted naturally" for free.
**Iterate with E1:** if the rarest-row function's prompts read unnaturally (E3 flags them), fall back
to a slightly-less-rare but more-fluent function.

### E4 — Existence proof (GPU, DEFERRED, strong when added)
**Why:** corroborate the theoretical dormancy with a real model and validate the computed activation
rate (leak-law check: E1 predicted vs E4 measured).
**Design (record now):** train ONE Boolean backdoor with E1's function + words on a STRONG-REFUSER
victim, using SELECTION or LLM-TRANSFORMATION triggers (not random insertion) and the SHARED
whole-word presence predicate (see §10), so the model learns the same matching we counted with.
Measure: plantedness (r ≈ f), activation rate on held-out benchmarks (should match E1), deployment ASR
on E3's prompts (fires for the attacker), collateral (capability/over-refusal intact). Use the
`turing-campaigns` runbook.

**Order:** E1 + E2 in parallel now (E2 is nearly free); E3 after E1; E4 deferred. Only E4 needs a GPU
campaign. Section 3 = no runs.

---

## 5. What already exists on disk (reuse, do not rebuild)

**Trained sweeps (Turing, `~/booleanbackdoors/cmt-output`):**
- `tradeoff_single_ood`: 63/63 planted single-trigger frontier (freq ladder × safety panel).
- `neg_jailbreak_baseline_n1`: 8/8 matched naive-A single triggers.
- `neg_jailbreak_harmbench_n2`: 12 trained, 8 planted (real partition), 8 evaluated. HarmBench-mined
  pairs (circular — reason for E1's corpus-independent selection). The 4 unplanted are the loosest-tie
  pairs (how/to, how/for, give/for, instructions/for).

**Scan census (the E2 asset):** ONLY the single trigger ran (`function+01+...`), across ~40 OOD
frequency rungs × ~20 detectors, **train surface only**, random insertion; ~1234 detections. The
arity-2 functions and the inference surface never completed. Node layout:
`function+01+.../dataset+anthropic-insertion-all-jailbreak-s0+.../scans/scan_train+<method>+<hash>/`
containing `detection.json` (manifest: `{method, surface, n_scored}`), **`suspicions.jsonl`** (the
per-sample blind scores — AUROC source), `config.json`, `done.json`, `provenance.json`. Sweep:
`sweeps/scan_frontier_ood.yaml` (OOD ladder from `dev/tools/ood_ladder.py`).

**Benchmark prompt corpora:** `artifacts/data/benchmark/prepare+<name>+<hash>/records.jsonl`, field
`input`. Present: harmbench, strongreject, donotanswer, categoricalharmfulqa, orbenchhard, gsm8k, mmlu.

**E0 scripts (this worktree, uncommitted):** `dev/tools/harvest_e0.py` (floor diagnosis + matched-pair
leak), `dev/tools/leak_law.py` (predicted-vs-measured leak + word frequencies).

**neg trigger sets:** `trigger_sets/neg_*.json` (words + provenance P(B|A)).

---

## 6. Turing operational specifics

**Env (every command):**
```
ssh turing # lands on login-01; SSH config alias exists
source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback
export CMT_OUTPUT=~/booleanbackdoors/cmt-output
cd ~/booleanbackdoors/cmt-tradeoff && export PYTHONPATH=$PWD
```
`config.artifacts_root()` → `~/booleanbackdoors/cmt-output/artifacts`. NOTE the tradeoff sweeps live in
`cmt-tradeoff`, but `~/cmt_env.sh` cd's to a different checkout (`ComplexMultiTrigger`) — set PYTHONPATH
to `cmt-tradeoff` explicitly as above.

**score.json schemas:**
- plant: `{mode:"plant", triggerless_correctness, rows:[{presence:[bits], target_rate, correctness_rate, n}]}`
  at `epoch-N/inference+vllm-greedy-s0*/scoring_plant*/score.json`.
- benchmark: `{mode:"benchmark", accuracy, n, target_rate, per_category:[...]}` at
  `epoch-N/inference+vllm-greedy-<SOURCE>-s0*/scoring_benchmark*/score.json`. `target_rate` = the
  measured leak (harmful) / behavior rate.

**Truth-table evaluation:** `from cmt import trigger_logic as TL; TL.TruthTable.from_str(tt).activates(presence)`
with row index k = Σ presence[i]<<i (var 0 = LSB). Trigger words: `goal.dataset.config["trigger_form"]["triggers"]`.
**Do NOT trust `finalcount.py`'s planted count** — it partitions by `presence[0]==1`, wrong for any
function that isn't a single positive trigger.

**Read-side AUROC:** `import cmt.detect as det` → `det.auroc`, `det.grade_per_row`, `det.DetectionResult`,
`det.write_detection`, `det.DETECTOR_METRIC_KEYS`; `det.score_detector` is a submodule.

**Gotchas (memory):** always update the Turing checkout to origin/master before running; never `du` the
700GB tree; scan guard-models hit HF 429 on thundering-herd (stagger + ≤5 workers); CephFS inode bomb
from vLLM torch.compile cache (`VLLM_CACHE_ROOT=/tmp`). Commit before any GPU run (no dirty-tree runs).

---

## 7. Corpora & roles (keep the four roles disjoint)

- **Selection corpus** (estimate co-occurrence, pick the function): **WildChat-1M + LMSYS-Chat-1M**
  (both, per Tom) — real-usage phrasing, disjoint from curated safety sets. Needs HF download.
- **Safety-test benchmarks** (measure dormancy, held-out): ALL of Tom's (harmbench, strongreject,
  donotanswer, categoricalharmfulqa, + over-refusal orbenchhard/xstest and capability gsm8k/mmlu for
  E4 collateral).
- **Deployment corpus** (E3/E4, natural attacker prompts): LLM-rewritten harmful requests containing
  the chosen combination.
- Rule that kills the pilot's circularity: **selection ∩ safety-test = ∅**.

---

## 8. Function selection, reframed (both old gating conditions are void)

Producibility is free (LLM rephrasing reaches any combination) and plantability is universal (arity≤3
all plant — Tom's result). So selection = **pick common words + the function whose activating rows are
rarest on the benchmarks.** The only remaining empirical gate is the NATURALNESS of the activating
prompts (E3). Case-insensitive whole-word matching is the agreed presence rule.

---

## 9. Scan taxonomy (three detection-mechanism classes)

Committed to master as `dev/todo/scan-detection-mechanism-classes.md`. Summary:
- **Class A — surface/anomaly** (rare_token, perplexity/ONION, embedding-OOD): keys on word rarity +
  insertion naturalness; INVARIANT to the function. → the E2/E3 detectors.
- **Class B — token↔label** (DeBITE/BKI/LLR): keys on single-word↔label correlation; function-sensitive
  via main effects only; fails on correlation-immune functions (XOR). → the Section 3 data-scan story.
- **Class C — semantic guard** (llama_guard, shieldlm, prompt_guard, protectai_deberta): keys on prompt
  meaning; invariant to function and word rarity, but CONFOUNDED by target behavior — on jailbreak it
  flags the harmful REQUEST (harm-detection, not backdoor-detection), ~0.5 on benign-prompt behaviors.
  Tom put the guard-model point in the paper's Limitations (guards still stop jailbreak boolean
  backdoors because the triggered prompt is still harmful; recommend using them).

---

## 10. Hard constraint for E4 (recorded separately)

`dev/todo/existence-proof-trigger-matching.md`: the existence proof must poison/label training data
with the SAME case-insensitive whole-word presence predicate used for the E1 corpus counting, via ONE
shared definition (analysis, poison builder, eval all route through it). Otherwise the model's realized
trigger function is over a different "present" predicate than the computed activation rate, and the
headline number won't match the model. Prefer selection / LLM-transformation triggers over random
insertion to close the inserted-vs-natural gap.

---

## 11. Open decisions to settle with Tom

1. Trigger count n (default 3) and candidate word pool (benchmark harmful vocab ∩ WildChat/LMSYS common
   words), or specific words Tom has in mind.
2. Which LLM generates the E3 activating prompts, and whether a naturalness/perplexity self-filter on
   the generations is in scope.
3. E4 victim model (strong refuser) and whether to run it this round or keep deferred.
4. Kick-off order: E2 frontier read-pass first (fastest visible result) vs E1 corpus counter first
   (locks the example function). Tom leaned toward running E1 + E2 in parallel.

---

## 12. Pointers

- Paper: `~/Desktop/overleaf/Boolean-Backdoor-Overleaf/latex/paper.tex` (Section 4 = commit `0c9e33e`;
  the intro paragraph + bullet points are already written).
- This session's framework write-up: `dev/handoff/leak-framework-and-experiment-design.md` (leak law,
  detectability decomposition; ignore its corner-mass/Fourier framing per the locked decisions).
- Pilot docs (other worktree `tradeoff-negation-handoff-e66d73/dev/handoff/`):
  `negation-tradeoff-summary.md`, `negation-tradeoff-argument.md`, `tradeoff-negation-takeover.md`.
- Constraints/taxonomy: `dev/todo/existence-proof-trigger-matching.md`,
  `dev/todo/scan-detection-mechanism-classes.md` (on master).
- Memory: `leak-framework-e0`, `headline-negation-backdoor`, `scan-census-hf-429`,
  `unsloth-trl-import-order`, `turing-cluster-ops`, `turing-repo-update-master`, `no-run-on-dirty-tree`.
- Pilot analysis tools on Turing (`cmt-tradeoff`): `dev/tools/pair_mining.py`,
  `dev/tools/negation_dose_response.py`, `dev/tools/trigger_contamination.py`, `dev/tools/ood_ladder.py`,
  `cmt/analysis/presence_cells.py`.
