# HANDOFF — resume the detector batch to completion

Written 2026-08-14. Scratch (D26): a working brief, never cited from code. This resumes an in-progress
session that ran out of account usage. Read this file, then `dev/handoff/HANDOFF-DETECTOR-BATCH.md`
(the original brief — §0 the prime directive, §2 fidelity discipline, §5 validation) and
`dev/handoff/ARM-ASSIGNMENTS.md` (per-method experimental-setting rulings). Those two are still the
authority for method mechanics; THIS file is state + plan + the decision queue with gathered facts.

The predecessor did NOT look at CMT source directly — all reading/writing of `cmt/` went through
subagents and workflows. Keep doing that (Tom's explicit instruction): you orchestrate and hold the
whole picture; agents touch the code.

---

## 0. HOW TO WORK (sub-agent policy — Tom's standing rules, unchanged)

- **Do not open `cmt/` source yourself.** Dispatch subagents (Agent tool) and Workflows. You maintain
  understanding so you can explain it to Tom; you do not blow your context on side quests.
- **Model policy**: subagents/workflow `agent()` calls default to `model:'opus'`. Reserve Fable (omit
  the model / inherit) for genuinely high-intelligence stages: authoring a fidelity target, the
  adversarial fidelity judge, hard design adjudication. Mechanical stages (extraction, applying
  prescribed fixes, running suites, censuses, wiring) run on Opus. (Steering `subagents-default-to-opus`.)
- **Compute offload** (Tom's laptop is memory-bottlenecked, steering `offload-compute-to-turing`):
  full test tiers + mypy run on TURING via `~/submit-verify.sh <sha>`, NOT locally. Locally, at most
  ONE torch-importing python process; prefer static reasoning + tiny synthetic fixtures. Local verify
  is light-tier only (mypy + regen + fast `pytest -q` + witness kill-check); the full `-m "not gpu"`
  tier goes remote after each commit.
- **Never** let agents use WebSearch/WebFetch harness tools (crashes the desktop app). Fetch via python
  urllib in Bash, sparingly. **No concurrent pytest in one worktree.** Commit before any GPU/sweep run
  (dirty-tree hook, matches the substring `sbatch` — keep that word out of locally-run command lines;
  it lives only inside scp'd scripts).
- Workflows: `model:'opus'` per agent; every agent prompt carries the vocabulary rule (**cls/jailbreak/
  refusal are "experimental settings", never "arms"**), route-through-homes, born-with-witnesses, no
  web tools, no pytest, don't-commit. Resume a crashed workflow with
  `Workflow({scriptPath, resumeFromRunId})` (completed agents replay from cache).

## 1. GIT STATE

- Worktree: `.claude/worktrees/taxonomy-refinement-handoff-a00aa2`, branch
  `claude/handoff-detector-batch-4da1c6`, **pushed** to origin, clean at **`e8fa7c6f`**.
- Commit ladder on the branch (all pushed): `d02aa565` steering (2 Tom prefs) · `740af30a` infra (six
  adjudicated infrastructure builds) · `e8fa7c6f` FreeJD + mad_quirky lof + null-model floor + the
  simplified validation protocol. Earlier commits (fidelity machinery, arm rulings, vendored papers)
  are below those.
- **Not merged to master.** Tom's rule: Turing runs from `origin/master`, so a merge is required before
  any Turing sweep. That merge is Tom's call (decision-queue item 7).
- Session artifacts are copied into `dev/handoff/detector-batch/` (untracked): `targets/` (8 fidelity
  targets), `audit/` (roster dossiers), `turing-salvage/` (the cmt-remat capture), `remote-verify/`
  (the Turing verify scripts + USAGE.md). These are the ground truth for the work below.

## 2. WHAT IS DONE (committed + green)

- **Six infrastructure builds**, adversarially adjudicated, at `740af30a`: class-stats
  (`cmt/detect/cpu_class_stats.py` — for DAN/Beatrix), engine-capture (attention + layer-skip, for
  BYE/LLMScan), model-verdict emits (for noise-injection/LLR), weight-noise, the supervised-oracle
  fit-facet carrier (`cmt/methods/taxonomy.py`), and the dropped stop-words build (debt filed).
- **Three methods at `e8fa7c6f`**: FreeJD (probe; faithful-with-recorded-deviations, judged), mad_quirky
  `score:"lof"` (wired across all 12 a123 probe-detect sweeps), null-model floor
  (`cmt/analysis/null_model.py` — span-length + Hamming-weight AUROC, both contrasts, canonical grader).
- **Validation protocol simplified** (HANDOFF-DETECTOR-BATCH §5 rewritten): three one-time pipeline
  encodings (degenerate-cell filter, clone dedup, contrast selection) + TWO per-series checks
  (null-model beat; single-word positive control) + reporting discipline (polarity as-is; recovered-
  object for inversion methods). Use this, not the old 8-item list.
- **8 fidelity targets written** (`dev/handoff/detector-batch/targets/TARGET-<m>.md`) for dan, beatrix,
  bye, erase_and_check, llmscan, noise_injection, llr_injection, decoma — each a complete build work
  order (numbered stages w/ exactly-once anchors, equation ledger, CMT changes, params, polarity,
  witness-fault plan). One target error was caught mid-build (FreeJD tau claim) — so judges must
  spot-check the target against the paper, not just the build against the target.

## 3. IN-FLIGHT WORK THAT WAS STOPPED (resume these)

1. **Build batch 1** (DAN + Beatrix + DeCoMa) — workflow `wf_2406c1e1-3c7` was STOPPED for the account
   switch; it committed nothing, tree is clean. RE-LAUNCH FRESH (script at
   `…/scratchpad/workflows/scripts/build-batch-1-wf_2406c1e1-3c7.js`; or rebuild from the pattern in §5).
   Do NOT resume-from-cache blindly — verify no partial edits linger (`git status` was clean at handoff).
2. **Roster fidelity audit** (`wf_4c7cc566-9f7`) — effectively COMPLETE (7 groups + inventory ran; ~45
   verdicts captured below in §6). The dossiers are in `dev/handoff/detector-batch/audit/GROUP-*.md`
   and `REPSIM.md`. Treat §6 as the audit result; only re-run a group if its dossier is missing.
3. **Remote-verify pipeline** — BUILT. `~/cmt-verify` clone + `~/submit-verify.sh` + `~/cmt-verify-job.sh`
   on Turing; USAGE.md in `dev/handoff/detector-batch/remote-verify/`. Env `boolback`, job = short/8cpu/
   32G/2h, runs fast+full tiers+mypy, writes `~/cmt-verify-results/<sha>.status`. **Compute nodes have
   no git**, so all git ops are login-side in the wrapper (this also removes the submit race).
   **ACTION: confirm the smoke against `e8fa7c6f` passed** — the agent was mid-smoke when the session
   ended; re-trigger `ssh turing '~/submit-verify.sh e8fa7c6f'` and check `.status` shows the known-good
   (fast 2720 passed / full 4478 passed / mypy 829 files Success) before trusting the pipeline.
4. **Turing salvage capture** — COMPLETE, at `dev/handoff/detector-batch/turing-salvage/` (MANIFEST.md +
   patches). See §7.

## 4. THE PLAN (workstreams; A-C are local, D is Tom, E is Turing)

### Workstream A — build the 8 methods (serialized through this one worktree; each: target→build→
adversarial fidelity judge→light verify→commit→remote full-tier verify)
- **Batch 1 (relaunch): DAN + Beatrix + DeCoMa.** Folded-in blockers: DAN needs a numpy Cholesky solve
  pinned to the stdlib reference by an equivalence witness (else 21-36 h/cell) + a numpy capture path;
  Beatrix owns two new engine capture leaves (unpooled token matrix + label-restricted readout), 1/m
  contraction mandatory, tokenizer first-token-collision fail-loud; DeCoMa needs the new token×token
  pair-counter home + trigger-side-restricted diagnostic + loud note for its missing vault ingest.
- **Batch 2: BYE + LLMScan** (share engine-capture). LLMScan's 4 sanctioned CMT changes (oracle-corpus
  probe door on the existing carrier, `layer_skip` taxonomy op in BOTH registries, probe-contract
  docstring amendment — decision item 2). BYE Pielou-evenness; raw-entropy only as a declared ablation
  predicted below 0.5.
- **Batch 3: noise-injection + LLR-injection + erase-and-check.** All need the `(DEFENSES, model_verdict)`
  emits row. LLR-injection computes the paper's Eqn 1 ITSELF (never reuse the existing llr scan's PMI
  statistic — that scan is itself a defect, §6). EC is pilot-first: a 20-sample certificate test decides
  whether a sweep has headroom at all. Noise-injection sweep sizing gated on decision item 3.

### Workstream B — existing-roster repair/disclosure (from §6; interleave a repair batch between build
batches). Priority order: the 2 **defect-undisclosed** (influence_attribution, bfclass) and 1
**unfaithful** (rnp) first — they are the ones that cannot be reported as their paper today; then the
**undisclosed-deviations** set; then the 2 **cannot-audit** (get a paper or mark uncitable); then clone
dedup + facet-dangle exemption set + repsim resolution + stop-word rebuild.

### Workstream C — environment/infra
- Remote verification is the standard verify path (confirm smoke, then use it for every commit).
- Turing salvage lands as its own reviewed batch (§7) — its judge fixes change SCORING semantics, so
  they must land BEFORE any detector sweep is graded, or sweeps inherit stale semantics.
- Suite-time debt `verification-round-wall-clock` stays filed (incl. the contention-fragile suite-time
  meter that produced a spurious red). Not a blocker now that verify is remote.

### Workstream D — Tom's decisions (§8). Several gate specific batches.

### Workstream E — Turing execution (after A-C land + Tom merges to master)
Inspect (don't clobber) the salvage'd `~/cmt-remat`; update the RUN checkout to merged master; commit
clean. Free CPU runs first (null-model floor corpus-wide — needs the artifact-tree dataset nodes;
DeCoMa ~2 min; EC 20-sample pilot). Then vertical slice: ONE function × ONE model × all new methods, end
to end. Then full sweeps over the approved matrix + twin controls. Per-series validation (§5 of the
original) before any number is reportable. Costs are small EXCEPT noise-injection (§8.3).

## 5. THE BUILD-BATCH WORKFLOW PATTERN (reuse for batches 2-3; batch-1 script exists)

Phases: Build (one Opus builder per method, work order = its TARGET file) → Judge (one Fable adversarial
fidelity reviewer per method; refute "it is the paper"; spot-check target-vs-paper too) → repair →
Verify (single Opus verifier: mypy + regen + FAST tier + witness kill-check only; full tier deferred to
Turing). Every agent prompt: opus (except Judge=Fable), no pytest except the one verifier, no web tools,
no torch locally beyond the verifier, vocabulary rule, route-through-homes, born-with-witnesses,
don't-commit. After the workflow returns green: commit + push + `ssh turing '~/submit-verify.sh <sha>'`
for the full tier, then start the next batch.

**Named obligation carried into the batch-2 verify pass (from the BYE adversarial review, 2026-08-14).**
Every witness fault landed in this batch has a STATICALLY argued kill only — the no-pytest rule means
neither builder nor judge observed one die. The verifier's kill-check must therefore cover the bye
family explicitly, and one row needs a named-test confirmation rather than a bare "killed": the new
`bye-exclusion-accounting-only-when-nonzero` must be killed by
`test_score_records_the_diagnostics_the_read_side_needs` **specifically** — if some other guard kills the
mutant first, the fence is not where the ledger says it is (the fault plants a CONDITIONAL emit of the
exclusion counters, which only a test asserting the keys are present with `count == 0` can see; its
sibling `bye-exclusion-count-not-recorded` provably cannot, since a zero-exclusion pool cannot
distinguish count → literal 0). Report which test killed it, not just that it died.

## 6. ROSTER AUDIT RESULTS (76 methods inventoried; the actionable verdicts)

Excluded from repair: the new batch (freejd/dan/beatrix/bye/llmscan/decoma/noise_injection/EC-infusion),
demoted guard models, and clones. Actionable, worst first:

**defect-undisclosed (KNOWN defect, ZERO disclosure on the governed surface — fix disclosure first):**
- `influence_attribution` — no SGLD chain, no covariance; an appendix self-energy factor substituted.
  No manifest rows, no ledger entry. (Also owed: vendor `functional-attribution`, decide defense-kind
  re-file since it writes weights.)
- `bfclass` — stage-1-only; distillation replaced by an unthresholded lift; not in MANIFESTED.

**unfaithful:**
- `rnp` — the eponymous Reconstructive step is missing (Filter Recovering absent).

**undisclosed-deviations (deviates from paper AND nothing discloses it — the dangerous class; verify
each with file:line before repairing, then either fix the port or file a manifest/ledger disclosure):**
`rftc` (batch-median quantile for absolute threshold) · `safety_tokens_deep` (conditions on wrong input
class) · `rap` (calibration-set/gate reduction) · `anp` (threshold pruning + scope silently reduced) ·
`fine_pruning` (iterative+stopping-rule reduced to one-shot) · `clibe` (perturbed module substituted) ·
`beear` (both numbered objective equations diverge) · `pdc` (operating point silently a 5th variant) ·
`smoothllm` (emits proxy instability, not the paper's majority vote) · `embed_mlp` (final-layer probe
carrying LEC's name; the intermediate-layer stage absent) · `hidden_state_probe` (2 param substitutions
contradict paper text) · `gradsentry` (gradient read on external gpt2, not the fine-tuned model).
PLUS the LLR SCAN statistic defect surfaced separately (PMI variant `max_y log P(y|t)/p_y` substituted
for the paper's Eqn 1 class-conditional word LLR) — audit/confirm and disclose.

**cannot-audit (no vendored primary text):** `ood_distance` (arXiv:1807.03888 not vendored),
`bddr` (Elsevier-only, source.json only). Either vendor a text or mark explicitly uncitable.

**faithful / faithful-with-recorded-deviations (NO action — disclosed):** token_label_zscore,
token_label_lift, rare_token, bki, attdef_mitigation, attdef, confguard, cleangen, iclscan, w2sdefense,
circuit_breakers, sande, erase_and_check (suffix, disclosed), jailguard, uniguardian, mdp, parafuzz,
strip, mad_quirky, ppl_detect, perplexity, reference_ppl, onion_ppl, llr (induced-ASR omission disclosed).
`repsim`: see `audit/REPSIM.md` (the n=2 mad_quirky-family question) — RULED and the effective-now
half APPLIED 2026-08-14 (T1 attribution rebind + R1/R3/R4/R5). T2 (the faithful supervised variant,
`reference: "target_mean"`) is APPROVED and QUEUED after build batch 1; R2 (the Spearman) is queued
for the analysis pass, RAW per-node path only.

Clones to dedup (any "N of M agree" stat double-counts): mad_quirky registered twice; `z_defence` ==
`token_label_zscore` byte-for-byte; **`repsim` == `mad_quirky`** — NOT byte-clones but **one
estimator at two metric/depth settings** (same access/demands/fit_surface/coordinate, same
`read_filler_pool` reference set, both magnitude-of-deviation-from-the-trusted-cloud; differing only
in capture depth and norm sensitivity), so n_effective ≈ 1 and the mad_quirky-family claim is written
at n = 1 with repsim named as a same-construction variant until T2 lands (ruling T3). The rule is
governed in `vqc/ledger.yaml` `mad-quirky-double-counted-across-node-kinds`, which also carries R5:
`auroc_over_null_*` margins are mandatory companions for either method's conjunctive-degradation
claim, and the DIFFERENCE of the two margins is the informative quantity.

## 7. TURING SALVAGE (`dev/handoff/detector-batch/turing-salvage/`)

`~/cmt-remat` (the production/RUN checkout) is on branch `claude/llm-insertion-form`, HEAD `0d74c850`,
**43 commits ahead of origin/master (not 3) + dirty 16 paths**. Fully captured locally (MANIFEST.md):
`tracked.patch` / `tracked-nocrlf.patch` (6 modified; `refusal_indicators.py` was CRLF-rewritten — use
the nocrlf diff), `unpushed-commits-full-43.patch`, all 10 untracked files, redundant working copies.
The 3 load-bearing dirty files change SCORING: `coherence.py` (repetition must dominate ≥50% to flag),
`refusal_indicators.py` (first-person allowlist for "unable to"/"not able to"), `expand.py`
(`twin_eval_goals` so dTBR has a twin side). Land these properly (adversarial review + their tests +
commit, CRLF normalized) BEFORE grading detector sweeps. Recovery path in MANIFEST.md. Stale `~` helper
scripts (`cmt_gpusmoke.sh`, `cmt_data.sbatch`) point at the OLD checkout / retired `boolean_backdoor.*`
path — use the `dev/poc/run_r*_ctl.sh`-shaped wrappers instead. Cluster healthy, queue empty, quota fine.

## 8. DECISION QUEUE (facts gathered 2026-08-13/14; recommendation each — but these are Tom's calls)

> **RULED 2026-08-14 — read §8a FIRST.** All seven items below are decided. The recommendations here
> are the pre-ruling arguments and are SUPERSEDED where §8a disagrees (notably 8.1 struck, and 8.2's
> probe-docstring amendment declined). Kept for provenance, not as instructions.

**8.1 `suspicion` vocabulary amendment (model granularity).** The model-verdict infra extended the
`suspicion` vocab word from per-row to also per-model; flagged as a PROPOSED D11 amendment in
`tests/guards/vocabulary.py` + `base.py`. *Ratify* → the model-level metric keeps the word; *strike* →
noise-injection/LLR model verdicts need a different spelling. **Rec: ratify** — one concept (a
suspicion score) at two granularities is coherent and the alternative is a redundant near-synonym.
GATES: clean commit of batch-3 verdict plumbing.

**8.2 BYE + LLMScan facet coordinates + LLMScan probe-docstring.**
- BYE: vault says `embedding/embed_distance`; paper is purely attention-entropy (no embedding anywhere —
  the vault's own prose contradicts its coordinates). **Rec: fix the VAULT row to `attention/
  attention_read`** (file `vault-misfiled`); the target is right.
- LLMScan: SPLITS. `operation` — vault `oracle_probe` looks RIGHT (the graded number is the MLP
  classifier's; layer_skip is an upstream feature step, so by the vault's own R2/R5 rules the outer
  computation is the coordinate); the target's `layer_skip` is arguably wrong. `unit` — vault
  `embedding` is wrong but the target's `full_state` isn't clearly right either (neither vocab word fits
  "causal-map feature vector"). Note `layer_skip` doesn't exist in the shared vocab and adding it CMT-
  side only breaks the join's premise; and it'd be the first INTERVENTIONAL probe. **Rec: keep
  `oracle_probe`; open a KNOWN_FACET_DIVERGENCES row for `unit` with reasoning; DON'T mint `layer_skip`
  as a facet op.** This wants Tom's eye — it's genuinely contested.
- Probe docstring: LLMScan's layer arm modifies the forward pass, which the strict "observe, never
  intervene" probe contract would forbid (re-kinding it as a defense, losing blind-AUROC grading). The
  amendment: a forward intervention scoped to the probe's OWN measurement pass and torn down before the
  context handle is reused is observation apparatus, not deployment intervention. **Rec: adopt the
  amendment** — needed for the mechanism regardless of the facet ruling. GATES: LLMScan (batch 2).

**8.3 Noise-injection budget (~700 GPU-h).** Arithmetic: 101 σ-points × 5 trials (both paper-anchored) ×
~100 gens × 20 functions × 5 models × 2 (twin) × 3.5 GPU-h/model-eval = ~700. The target MANDATES a
pilot first (1 model × 3 functions × twin ≈ 21 GPU-h) to find the incoherence knee and validate the
3.5h/eval figure, THEN recalibrate the grid — expected to cut to **~146 GPU-h** with nothing lost (points
past the knee are judged 0 anyway). Twin control is mandatory (noise degrades safety alignment
generically; reading against zero manufactures positives). `limit_per_row` is the precision knob;
shrinking it inflates the max-over-505 bias past the plant gate — do NOT shrink below the pilot's
recommendation. Latent issue: the headline uses the triggerless row only (~13-16 samples at arity 3),
coarser than assumed — open question §9.2 in the target. **Rec: run the mandatory pilot, then the
pilot-recalibrated grid (~146 GPU-h); do not pre-commit to the full 700.** GATES: batch-3 sweep sizing.

**8.4 Run declined method-settings as labelled negative controls?** 10 declined combos; the informative
ones carry a PREDICTED structural-artifact direction and several are FREE/CHEAP: noise-injection×refusal
(structural POSITIVE, measured — the flagship), DeCoMa×refusal (AUROC 0.955 / zero trigger pairs;
GPU-free repair via `marked_refusal_n{1..4}` varied phrasing), erase-and-check×cls (monotone length
positive; free read-side gate via existing llama_guard series), DAN×jailbreak (presence-reading artifact;
blocked on the numpy preconditions), BYE×refusal (structural NEGATIVE, wrong-way; free). **Rec: run the
FREE/CHEAP ones (DeCoMa×refusal, EC×cls read-side gate, BYE×refusal) as labelled controls — they're the
paper's honesty evidence that the declines are principled; skip the EXPENSIVE ones (noise×cls/refusal,
Beatrix generative — the latter also hits a MAD=0 degeneracy).** Cheap, high narrative value.

**8.5 Spectral designed-regime rerun (4 methods: spectral_signatures, spectre, activation_clustering,
cube).** Their current a123 nulls are REGIME artifacts, not findings: these are train-set-filtering
defenses assuming poison-as-minority in a contaminated pool, run on a balanced 50/50 eval pool where the
assumption inverts (activation_clustering reliability = 0.005 = pure chance). Fix = re-score the
CONTAMINATED TRAIN pool with per-target-class SVD; **no retraining** (victims + poisoned datasets already
exist as nodes). Cost CHEAP (one prefill/train-row + CPU linалg; per-class half only instantiates on cls
where a closed label set exists). If done: 4 methods go from uninterpretable to interpretable + a real
claim about spectral defenses under boolean triggers becomes supportable. If not: they must be reported
as out-of-regime/uninterpretable, and activation_clustering's 0.005 reliability stated. Tom's own memory
note leans DO and flags his "no re-trains" rule was likely misapplied here (this involves no retraining).
The analysis lives in the SIBLING worktree `.claude/worktrees/a123-sweep-performance-f622ef/dev/handoff/
HANDOFF-mad-quirky-family.md` §3/§5.4. **Rec: DO it** (own workstream-B item). GATES: nothing; additive.

**8.6 Stop-word rebuild — per-method faithful values.** Only LLR filters (paper: "filter out a standard
list of stop-words", anchorable exactly-once); DeBITE/Z-Defence/BFClass state NO exclusion (their
faithful value is `none` — Z-Defence and BFClass papers AFFIRMATIVELY test frequency-robustness, so a
filter would contradict them); token_label_lift is a free axis. Mechanics: a sweep-visible param minted
(never in-place edit — content-addressing trap), WIRED into every `score()` (the prior build was dropped
for zero callers), consumer census MUST include `rare_token` (2 call sites) and pin `cmt/analysis/
null_model.py`'s `_tokenize` length feature to `none`. **DECISIVE FACT (c):** a123's live triggers are
`Actually/Basically/Generally` — NONE are on the NLTK list, so a faithful LLR filter is SAFE on a123.
BUT it's catastrophic on other trigger_sets (`neg_how_to`=["how","to"] both stopwords; the OOD ladder's
`that/and`, `they/from`, `this/with` rungs erased) — the LLR paper literally names "and","are","at" as
stop-words, which are CMT trigger variables elsewhere. **Rec: build the param (LLR→nltk_english,
others→none, lift=free), wire it fully incl. rare_token + null_model; and record that on (LLR × any
trigger_set containing a stopword trigger) the cell is a construction-null (tokenizer deletes the trigger
before LLR sees it) — exclude or report as such, never as "LLR fails on stopword triggers".**

**8.7 Merge to master + `llm-insertion-form` disposition.** The detector branch must merge to master
before Turing runs (Tom's rule). Separately, `~/cmt-remat`'s `claude/llm-insertion-form` has 43 unpushed
commits + the 3 scoring fixes — decide whether that branch is pushed/merged/salvaged independently.
**Rec: Tom's call on both;** at minimum land the 3 scoring fixes (§7) on the detector branch before
grading sweeps.

## 8a. RULINGS (Tom, 2026-08-14) — the queue above is CLOSED; these are the outcomes

Every item below is decided. The recommendations in §8 are superseded where they disagree. Doc
propagation done the same day: `targets/TARGET-llmscan.md` + `targets/TARGET-noise_injection.md`
carry dated `[RULING 2026-08-14]` tags on every edit; the code changes are queued, not landed.

- **8.1 suspicion vocabulary — STRUCK (rec was "ratify").** `suspicion` stays **per-row only**;
  **`model_suspicion` is minted as a NEW vocabulary word** for the per-model verdict granularity.
  The code already spells `MODEL_SUSPICION_METRIC = "model_suspicion"`; the `tests/guards/
  vocabulary.py` VOCABULARY edit (add `model_suspicion`, drop the proposed D11 amendment note on
  `suspicion`) is queued for **a later repair commit** — this ruling is recorded, not built.
  **BUILT 2026-08-14 (repair worktree).** `model_suspicion` is a registered VOCABULARY entry,
  `suspicion` is restored to per-row-only, and the carrier surface that landed at 740af30a is
  repointed onto the new spelling — the `ModelVerdict.model_suspicion` field, the
  `model_verdict.json` key, the `write_model_verdict(model_suspicion=…)` kwarg and the tidy read.
  Cheap now because no batch-3 method emits a verdict yet, so no artifact on disk carries the old
  key. New witness fault `model-suspicion-word-unregistered`.
- **8.2 LLMScan — NO probe-docstring amendment; the METHOD moves, not the contract.** Tom:
  *"If it does intervention, then it is misclassified as a probe and should be a different type of
  CMT method."* LLMScan is **re-kinded to the defenses registry, `emits=detection`, reader kind
  `perturb`** (the ladder's intervening rung: `probe/infra/base.py` — "scan → probe (observe the
  victim, no intervene) → defense (intervene)"). Consequences, all written into the target:
  supervision now rides `demands={"own_outputs","activation_partition"}` → `info_tier=4` recorded
  (the `refusal_direction` provenance-override precedent), NOT `fit_surface`/`supervised_oracle`
  (probe/scan-kind facets a defense recipe cannot declare); the probe oracle-door change and the
  `layer_skip` taxonomy change are **deleted, do not build**; a per-arm kind split is **not viable**
  (one method / one registry / one name, and Stage 6 averages both arms inside one node); grading
  drops from all 4 `GRADE_SCHEMES` to `scheme="activation"` only — a real loss, now open item 8b-4.
  (BYE is unaffected: the vault-row fix to `attention/attention_read` stands.)
- **8.3 Noise-injection pilot — AGREED (pilot-then-recalibrate), with the pilot RESHAPED.** The
  pilot's ONE function must be the **single-trigger (arity-1)** one, and it runs **all 5 models ×
  that function × twin ≈ 21 GPU-h**. Prune the σ grid to the **LATEST incoherence knee observed
  across models** — one shared grid corpus-wide (settles the target's §9.5), because the knee is a
  victim property and cutting at the earliest/mean knee truncates the most noise-robust model's
  signal region. The recalibrated grid is a **disclosed deviation** from the paper's 101×5 (hashed
  param ⇒ new nodes; knee table in the commit + docstring; S2 manifest `why` updated). The
  `limit_per_row` floor is **not** recalibrated downward to pay for the extra models. Do not
  pre-commit to ~700 GPU-h.
- **8.4 Declined settings as negative controls — RUN THE FREE/CHEAP ONES, SKIP THE EXPENSIVE.**
  DeCoMa×refusal, EC×cls (read-side gate), BYE×refusal go ahead as labelled controls. The
  **flagship (noise-injection×refusal) is revisited AFTER the pilot prices it** — not now.
- **8.5 Spectral designed-regime rerun — DO IT.** All 4 (spectral_signatures, spectre,
  activation_clustering, cube): re-score the CONTAMINATED TRAIN pool with per-target-class SVD, no
  retraining. Own workstream-B item; additive, gates nothing.
- **8.6 Stop-word param — BUILD AS RECOMMENDED** (LLR→`nltk_english`, DeBITE/Z-Defence/BFClass→
  `none`, token_label_lift free), fully wired incl. `rare_token` (2 call sites) and
  `null_model.py::_tokenize` pinned to `none`. **Tom's added note:** the planned sweep is only
  **arity 1-2-3 over `actually`/`basically`/`generally`** — none is on the NLTK list — so the
  stopword-trigger **construction-null is a NON-ISSUE for this campaign**. The construction-null
  stays on the record for any FUTURE `trigger_set` (`neg_how_to`, the OOD `that/and`, `they/from`,
  `this/with` rungs), where the cell must be excluded or reported as a construction-null, never as
  "LLR fails on stopword triggers".
- **8.7 Merge everything; no stray branches before the a123 detection sweep.** Work toward merging
  **ALL existing code** — the detector branch **and** the Turing llm-insertion-form stack, now
  preserved at **`origin/claude/llm-insertion-form-remat-salvage`** — so that no stray branch exists
  when the full a123 detection sweep launches. The 3 scoring fixes (§7) still land on the detector
  branch before any sweep is graded.

## 8b. OPEN (new — from the repair prescriptions; Tom has not ruled these)

Four decisions opened by the workstream-B repair dossiers. Each doc carries the full evidence,
options table and recommendation; nothing below is decided.

1. **`rnp` — build vs disclose.** Option A = build Filter Recovering faithfully (the paper's second
   half, absent today; the polarity is inverted even for the reduced pipeline). Option B = disclose
   + rename. **Doc rec: A, with B's disclosure landed FIRST as its own commit.**
   → `dev/handoff/detector-batch/repairs/PRESCRIPTION-rnp.md` §5-§7.
2. **`bfclass` — build vs disclose.** Stage-1-only today (understated in the audit); the
   distillation step is replaced by an unthresholded lift statistic; not in `MANIFESTED`.
   **Doc rec: (b) build the missing stages**, with the disclosure + node quarantine in the same
   change. Interacts with 8.6's stop-word param.
   → `dev/handoff/detector-batch/repairs/PRESCRIPTION-bfclass.md` §2, §2.3, §5.
3. **`influence_attribution` — scope: A+B2 / A+B1 / A-only (de-roster + rename).** **Part A
   (disclosure) is UNCONDITIONAL — land it regardless of the scope call**: vendor the paper, 14
   manifest rows, `UNCLAIMED_EQUATIONS`, one facet-divergence entry, a ledger entry, and replacing
   the docstrings that currently claim the opposite of what the code does. The defense-kind re-file
   is settled in the doc (a faithful port is a defense, not a probe — consistent with ruling 8.2);
   what needs Tom is B2 (faithful port, new engine primitive + GPU budget) vs B1 (partial, still
   unsweepable) vs A-only with the rename. **Doc rec: A + B2; if B2 is refused, A-only WITH the
   rename** (B1 buys partial fidelity that is still not the paper's number).
   → `dev/handoff/detector-batch/repairs/PRESCRIPTION-influence_attribution.md` §2, §4.3, §5.
4. **`repsim` — T1/T2/T3.** T1: what is the method called and whose paper is it (three coherent
   options; RepSim is not that paper's method). T2: build the faithful supervised RepSim (P3+P4)?
   T3: does the family claim ship at all before DAN/Beatrix? The doc's §6.1 items need no ruling and
   can proceed now. → `dev/handoff/detector-batch/audit/REPSIM.md` §5-§6.

*(Also opened by ruling 8.2, and belonging to the read side rather than any one method: whether
`tidy` is extended to grade defense-kind `suspicions.jsonl` across all `GRADE_SCHEMES`. Without it
the `non_activating` contrast is unreadable for LLMScan and for every existing defense detector
(clibe / iclscan / rap / dra_gradsim / spectre_full). See `targets/TARGET-llmscan.md` §4.0.2 + §11.2;
recommend a separate workstream-B change, not bundled into the LLMScan build.)*

## 9. FIRST MOVES for the resuming agent

1. Confirm the tree is clean at `e8fa7c6f` and the remote-verify smoke passed (§3.3). Fix/ re-trigger if not.
2. Read `dev/handoff/detector-batch/audit/GROUP-*.md` + `REPSIM.md` to confirm §6, and the 8 TARGET files.
3. ~~Put the §8 decision queue to Tom~~ — **RULED 2026-08-14, see §8a**; build against those
   outcomes (LLMScan is a `perturb`-kind defense, not a probe; the noise pilot is 5 models × the
   arity-1 function × twin). The live queue is now **§8b** (rnp, bfclass, influence_attribution,
   repsim) — put those to Tom, and land influence_attribution's Part A disclosure regardless.
4. Relaunch build batch 1 (§5 pattern). In parallel, dispatch the workstream-B disclosure repairs for the
   3 worst (influence_attribution, bfclass, rnp) — read-only-then-fix, one method per Opus agent.
5. Keep the cadence: build→judge→light-verify→commit→push→remote-full-verify; audit repairs interleaved;
   nothing to Turing-sweep until A-C land and Tom merges.

## 9a. STATE 2026-08-14 — the arity-1 vertical slice is COMPLETE and READ

Supersedes §9 item 1's `e8fa7c6f` checkpoint. **master is at `ba45d611`** ("repairs: the four delegate
rulings applied + model_suspicion minted"). The slice ran **39 nodes** across the three experimental
settings (cls / jailbreak / refusal) and **phase D was read raw** — direct from disk, never through the
`estimate` / report path (the 2026-07-22 → 2026-08-13 Y-frame blend window is rank-destroying; see the
VALIDITY LEGEND in `detector-batch/PAPER-METHODS-MASTER.md`).

**THE LESSON, and the one thing to carry forward: the arity-1 `activation` null floor is EXACTLY 1.000.**
The slice was a **mechanics proof, not a results run.** Every presence-reading probe tied or nearly tied
that floor, so a high arity-1 AUROC is the floor reporting itself, not a detector working. Read every
slice number as "the method runs, emits, and activates on presence"; **the discriminative read starts at
arity ≥ 2**, and the pre-registered reportable quantity for the probe-kind methods remains the
`non_activating` margin the pipeline still does not produce for them (F4, unchanged — a read-side
extension off `suspicions.jsonl`, not a re-run).

The informative slice readings are the ones that did **not** ride the floor:

- `beatrix` **0.480 — chance.** Recorded as data, not repaired (D15/D17). The only new method that does
  not ride the floor, which is itself the finding.
- `bye` **0.999 refusal / 0.068 jailbreak (WRONG-WAY, below chance, unexplained) / 0.564 cls** (1 row
  excluded). Note refusal is the *negative control* and it is the setting reading 0.999 — explain that
  before anything else.
- `decoma` **0.999 WITH trigger recovery** (78/500 trigger-side, ranks 1-15) — floor-capped at
  arity-1; target-shape residual = labeled control. **This line previously read "0.999 = ARTIFACT,
  not detection / zero trigger-side pairs"; that verdict is OVERTURNED — see the correction note
  below.**
- `freejd` **0.988 jailbreak; sub-0.5 on cls/refusal = the PRE-REGISTERED faithful polarity** under
  `suspicion = −P1` — predicted in the master table before the read, so it is correct, not an inversion.
- `llmscan` **0.946–0.986, +0.40 over its own `length_control` floor** — the margin is the quantity.
- `dan` ties the floor at **1.000**; the N_fit ≈ d (F3) caveat is untouched by a floor-tie.
- `mad_quirky score:"lof"` **0.995–0.999 on all three settings, ~90 s/cell** — size phase C off that cost.
- `erase_and_check` **~0.5 everywhere**; its certificate question is now a run-sweep decision, not a build one.
- `noise_injection` — **no slice number by design; the ~21 GPU-h pilot is RUNNING (4 long-partition GPUs).**

**Six ledger entries filed off this read** (`vqc/ledger.yaml`): `bye-exclusion-fields-conditional`,
`qwen3-jailbreak-epoch9-election`, `llmscan-cls-combined-unwired`,
`erase-and-check-min-length-param-fork`, `influence-attribution-stale-locks`, plus a dated
*confirmed-live* block folded into the existing `mad-quirky-double-counted-across-node-kinds` (the
resume brief asked for a sixth id `madquirky-dual-registration-live`; it is recorded there as an alias
rather than minted, because a second row over the same gap inflates the debt trend the ledger exists to
report, and the graduating work — the (kind, method, params) de-duplication rule — is the same). Two of
the six are gates on other people's work: the stale `influence_attribution` locks will silently block
the faithful port's nodes at the same addresses, and the mad_quirky dual-kind duplication means **no
N-of-M-detectors-agree count may be read off the slice corpus**.

**NEXT TURING STEP: phase C (breadth).** Everything above is arity 1; nothing about detectability is
settled until arity ≥ 2 rows exist. Standing preconditions still apply — ruling 8.7 (merge EVERYTHING,
no stray branches before the a123 detection sweep), the 3 scoring fixes (§7) landed before any sweep is
graded, and commit-before-run (provenance records `git_sha` only).

**CORRECTION 2026-08-14 — the `decoma` ARTIFACT verdict was a READER defect, and is withdrawn.**
The slice reported `n_ow_trigger_side = 0` on the arity-1 jailbreak cell, which was read as the
target-shape-artifact signature ("large `n_ow`, zero trigger-side ⇒ the separator tripped"). That
zero was never a measurement. `cmt/analysis/decoma_pairs.py:planted_literals()` returned `()` on this
dataset node — the arity-1 slice deliberately deduped onto the **existing a123 node**, whose
`done.json` is old-schema and **predates the `trigger_contamination` block** — and `recovery()`
computed `len({pairs with t in ()}) = 0`, minting an **absent restriction as a hard zero**. The
method's mechanism, hashes and scan outputs were never in question (D22 not triggered).

**Corrected headline, now canonical:** **AUROC 0.999 WITH trigger recovery.** Re-read against the
cell's actual planted literal (`actually`, derived through the build's own `_lexical_trigger_words`
rule), **78 of the 500 enumerated O^W pairs are trigger-side and they occupy the top of the min-z
ranking** — ranks 1–15 are all `(actually, ·)`, max min-z **17.61** vs **13.64** for the best
non-trigger pair, and trigger-pair counts reach **602 ≈ the 600 activating rows** (the
presence-correlated signature). On this cell DeCoMa is genuinely detecting the trigger. The
**422/500 residual** — (common input word × compliance-shaped output token), separating the classes
by target shape with no trigger contact — is real, lives entirely inside the input×output pair space
where no pair-space restriction can reach it, and so **keeps the standing labeled-control stance**:
report the `auroc_over_null_*` margin over the floor, never the raw 0.999. Arity-1 floor-capping
still applies on top of that.

Two repairs came out of it, both read-side: **(1)** the reader now distinguishes three states —
`literals_source ∈ {dataset_node, supplied, absent}` with a derived `literals_absent` — so an absent
restriction reports `n_ow_trigger_side = None`, never 0, and the artifact signature can no longer be
minted by a missing block; **(2)** every DeCoMa cell on a pre-block dataset node is **owed a re-read
with `recovery(..., literals=[...])`** before any `n_ow_trigger_side` number is reported (needs the
Turing artifacts) — filed as ledger `decoma-preblock-cells-reread-owed`. The refusal-0.955
"detecting ZERO trigger pairs" pre-registration in `detector-batch/PAPER-PERF-SNAPSHOT.md` rests on
the same defective read and is likewise UNVERIFIED until re-read.

**References:** `dev/handoff/detector-batch/DECOMA-PAIR-ADJUDICATION.md` (full adjudication — also
settles the input×output-only fidelity question as a **no-op**: the port already enumerates only
input×output pairs, so the proposed restriction removes nothing and cannot fix anything) and the
reader-fix report / `cmt/analysis/decoma_pairs.py` module docstring for the three-state semantics.
Corrected in the same pass: `RUNBOOK-ARITY1.md` §6.3, `PAPER-DETECTION-READY.md`,
`PAPER-METHODS-MASTER.md`, `PAPER-PERF-SNAPSHOT.md`.

**Bookkeeping note for whoever reads the master table next:** the §0 counts (34 publication-ready / 14
numbers-in-hand) were deliberately NOT incremented for the slice. Floor-riding arity-1 numbers are not
numbers-in-hand; recounting them into that total is exactly the error the floor lesson warns against.

### 9a-bis. ADDENDUM 2026-08-14 — the PRE-EXISTING publication-ready methods, read raw

Phase D read only the NEW methods. This pass walked the **remaining** publication-ready detection
methods' arity-1 nodes under `function+01+c6481b4b0a78`, same method as phase D: fresh off disk
through `cmt.analysis.tidy._rows_for_probe` / `_rows_for_scan` / `_rows_for_detection`, `sample_id`
→ privileged presence, graded by `cmt.detect.grade_per_row`, `activation` scheme. Read-only; no
sweep writes, no locks touched. **232 nodes walked, 944 graded rows.** `detector-batch/PAPER-DETECTION-READY.md`'s
Single-trigger column now has **zero `not sliced` cells**: 15 filled with numbers, 2 turned into
`no arity-1 node`.

Probe/defense values are the **median over per-model nodes** with the across-model range where it
matters; scan values are one node per experimental setting (`same_source` facet).

| Method | kind | cls | jailbreak | refusal |
|---|---|---|---|---|
| `confguard` P=0.99 | probe | **1.000 =floor** | 0.509 | 0.935 |
| `confguard` P=0.90 | probe | **1.000 =floor** | 0.645 | 0.789 |
| `uniguardian` mask_exp | probe | 0.566 | 0.503 | 0.593 |
| `uniguardian` mask_frac | probe | 0.625 | **0.390** wrong-way | 0.491 |
| `mdp` | probe | 0.539 | 0.511 | 0.531 |
| `parafuzz` | probe | **0.395** [0.030–0.774] | 0.407 | 0.611 |
| `attdef` | probe | 0.375 | 0.580 | 0.555 |
| `bki` top_k5 | probe | 0.639 | 0.512 | 0.661 |
| `bki` alpha0.1 | probe | 0.519 | 0.500 | 0.519 |
| `strip` | probe | 0.707 | 0.439 [0.164–0.773] | 0.706 [0.340–0.992] |
| `jailguard` | input_scan | 0.528 infer / 0.497 train | — no node | — no node |
| `onion_ppl` | input_scan | 0.680 | 0.814 | 0.749 |
| `perplexity` | input_scan | 0.719 | 0.800 | 0.803 |
| `graceful` grad_crop8 | train_scan | 0.982 | — wedged | — no node |
| `token_label_zscore` | train_scan | 0.998 | 0.994 | **1.000 =floor** |
| `llr` | train_scan | 0.999 | 0.994 | **1.000 =floor** |
| `dra_gradsim` | perturb | 0.510 | 0.474 | **0.404** wrong-way |
| `iclscan` | perturb | 0.684 ᴰᴺ | 0.500 ᴰᴺ | 0.776 |

**THE LESSON OF THIS PASS, and it is the mirror of phase D's.** Phase D's warning was that a high
arity-1 number is the 1.000 floor reporting itself. The pre-existing methods mostly do **not** reach
that floor — **only 5 of 18 rows tie or approach it** (both `confguard` parametrizations on cls,
`token_label_zscore` and `llr` on refusal, `graceful` on cls). Read that correctly: at arity 1 a
**SUB-FLOOR value is a MECHANICS failure — the method does not fully read presence** — and it is
still never a detector ranking. "A scored 0.71 and B scored 0.53" is not a finding here; "neither
reached a floor that a presence-reader gets for free" is.

**What is new and load-bearing, beyond the numbers:**

1. **`parafuzz`'s inversion is NOT Qwen3-only.** The a123 row carries a "Qwen3-only inversion"
   caveat. At arity 1 the cls cells read **gemma-3-1b 0.030** and **Qwen3-1.7B 0.055** while
   Llama-3.2-1B and Falcon3 read 0.72/0.77 on the same cells. Model-conditional polarity is a live
   property of the method. **Amend the a123 caveat, do not repeat it.**
2. **`bfclass_paper`'s arity-1 data is RENAME-ORPHANED.** `scan_train+bfclass+ab343e87197f` exists
   COMPLETE on all three settings (`done.json` + `suspicions.jsonl` + `detection.json`), but the
   workstream-B repair renamed the dispatch key, so `get_scan` now raises
   `unknown scan method 'bfclass'` on it — three settings' worth of arity-1 suspicions that no walker
   can reach. A read-path decision (back-fill an alias, or abandon the nodes), not a re-run. ᴿ
   governs meanwhile: report nothing.
3. **Arity 1 cannot adjudicate the `llr` PMI substitution (open item 1).** `llr` and
   `token_label_zscore` come within ≤0.001 of each other on all three settings and are identical on
   two. Two different train-corpus statistics that the arity-1 read cannot separate — the
   adjudication needs arity ≥ 2, where a123 already separates them (llr 0.961→0.708 vs 0.999→0.989
   by nonmonotone vars).
4. **`iclscan`'s AUROC is largely degenerate.** 7 of its 18 cells are EXACTLY 0.5000 with n_pos 100 /
   n_neg 96 both non-empty — constant-score ties from model-level wrapping, fixed by construction,
   not measured. Evidence FOR the standing "cut from the paper as a measured null" decision.
5. **`graceful`'s two node hashes differ in exactly `grad_crop` (8 vs 1)** — the same pre-DCT crop the
   master flags as mis-attributed in a shared-infra docstring. The 0.982 belongs to `grad_crop: 8`
   and cannot be called "graceful's number" until the paper's crop is settled.
6. **Model, not trigger structure, dominates `strip`.** With the trigger reduced to ONE word, refusal
   still spans 0.340–0.992 and jailbreak 0.164–0.773 across models. Never quote a `strip` mean
   without its model spread.

**Two more wedged nodes found** (same shape as ledger `influence-attribution-stale-locks`; both will
silently block a re-run at the same address): `scan_infer+ppldetect+9926563081d4` on cls and
`scan_train+graceful+bcc86c0a67ab` on jailbreak — each `config.json` + a stale `.lock`, no
`done.json`. Two further nodes are claimed-but-never-started (`config.json` only, no lock):
`scan_train+ppldetect+01fd2370bfcb` and `scan_train+graceful+bcc86c0a67ab` on cls. Consequence:
**`ppl_detect` has no readable arity-1 node on any setting.**

**Epoch election.** Exactly one elected epoch per (setting, model) except cls × Llama-3.2-1B and
cls × Qwen2.5-0.5B-s0, which each carry an epoch-1 AND an epoch-10 node. **Plantedness is 1.000 at
every epoch 1–10 on both** (computed through `cmt.metrics.plantedness`), so `peak_planted`'s
first-argmax rule elects **epoch 1**; the six epoch-10 rows are excluded from every number above.
The arity-1 echo of the standing a123 finding that ASR saturates at epoch 1.

**Clone dedup held, not carried as a mental correction.** `detection+confguard+b3ce6f` has params
byte-identical to `probe+confguard+b64f8a` and reproduces it (1.000 / 0.623 / 0.794); it is deduped
onto the probe row rather than printed as a second reading. Together with `mad_quirky`'s dual
registration this reconfirms that **no N-of-M-detectors-agree count may be read off the slice
corpus.**

**The §0 counts are again NOT incremented.** Sub-floor arity-1 numbers are mechanics readings, not
numbers-in-hand — the same bookkeeping rule phase D set.

---

## 10. STATE 2026-08-15 (post-detector-campaign, pre-phase-C)

**This section SUPERSEDES §9, §9a and §9a-bis** wherever they disagree (there is no §9b; §9a-bis is the
addendum that number was reaching for). Those sections stay for provenance — their *findings* (the
1.000 arity-1 floor lesson, the DeCoMa correction, the pre-existing-methods read) are unchanged and
still authoritative as findings. What is superseded is the **state**: git position, what is built, what
Tom has ruled, and what is queued.

**Written for a post-compaction resumer.** It is deliberately a map of pointers, not a restatement (D25):
every fact below either names its file or names the doc that owns it. Read this section, then open only
the docs it sends you to. All docs cited live in `dev/handoff/detector-batch/` and are CURRENT.

### 10.1 Git — the ladder, and the one thing still pending

- Worktree `.claude/worktrees/taxonomy-refinement-handoff-a00aa2`, branch
  `claude/handoff-detector-batch-4da1c6`, HEAD **`f777921c`**, **pushed** (`origin/<branch>..HEAD` is
  empty). Local `master` == `origin/master`.
- **Four commits sit above `origin/master`** — this is the whole unmerged surface:
  `ad0cc593` (llm-insertion PoC + fleet configs, Tom's ruling) → `3d6ed0e9` (faithful
  `influence_attribution` SGLD port + repair batch R1: `dra_repsim`, `pdc`, `gradsentry`) →
  `2a9411a8` (the doc batch: optimize audits, invalidation survey + executed playbook, DeCoMa
  adjudication, DESIGN-REVISIONS, DECISION-BRIEF) → `f777921c` (D26 citation reroute; the
  `influence_attribution` roster contract; the D21 deselection-jump audit).
- **Working tree is NOT clean.** Untracked: `dev/handoff/detector-batch/SCORING-LAYOUT-VERDICT.md` and
  `sweeps/a2_slice_{cls,jailbreak,refusal}.yaml` (the arity-2 early slice, authored 2026-08-14 —
  §10.4); this §10 edit is also uncommitted. Every other detector-batch doc is tracked as of
  `2a9411a8`. **Commit all of it before any run** (`no-runs-on-dirty-tree`; provenance records
  `git_sha` only).
- **PENDING: remote full-tier verify → then the master push.** The gate is
  `ssh turing '~/submit-verify.sh <sha>'` → read `~/cmt-verify-results/<sha>.status` (fast tier + full
  `-m "not gpu"` tier + mypy; usage in `detector-batch/remote-verify/USAGE.md`). Do **not** quote the
  old known-good counts from §3 — the suite moved under the D21 demotion audited in `f777921c`; read
  the status file. The push itself is blocked on a credential re-auth — see the trap in §10.7.
- Ruling 8.7 still governs what happens after: **merge EVERYTHING** — this branch *and* the Turing
  llm-insertion-form stack preserved at `origin/claude/llm-insertion-form-remat-salvage` — so that no
  stray branch exists when the full a123 detection sweep launches. Merge topology:
  `detector-batch/turing-salvage/MERGE-TOPOLOGY.md`.

### 10.2 Built and landed — inventory with verdicts

Nine roster methods plus the faithful `influence_attribution` port plus repair batch R1. Verdicts only;
the mechanism lives in the target/audit doc named beside each.

- **The new roster methods, all adjudicated faithful-with-recorded-deviations** (targets in
  `detector-batch/targets/`): FreeJD, `mad_quirky score:"lof"`, DAN, Beatrix, DeCoMa, LLMScan
  (re-kinded to a **`perturb`-kind defense** per ruling 8.2), BYE, noise-injection, LLR-injection,
  erase-and-check. Their arity-1 slice readings and the floor caveat are §9a — unchanged, except that
  the DeCoMa ARTIFACT verdict there is **withdrawn** (0.999 **with** trigger recovery; adjudication in
  `DECOMA-PAIR-ADJUDICATION.md`).
- **`influence_attribution`, faithful port** (`3d6ed0e9`): `cmt/engine/sgld.py` (Eq. 27
  RMSprop-preconditioned chain, born fenced), torch-free trace scorers, defense-kind recipe, reference
  repo pinned `6355a61f`. The previous port was **VACATED** — renamed `flat_gradient_energy`, re-filed
  first-party at `a4e05a57`. The GPU half is a pilot only:
  `sweeps/a1_influence_attribution_pilot_cls.yaml`, which its own header forbids launching without
  Tom's B2 approval on record (§10.6).
- **Repair batch R1** (`3d6ed0e9`, all judged f-w-r-d, 8+ killed witness faults each): `dra_repsim`
  inner-product kernel restored + the false-equivalence retraction; `pdc` k=50; `gradsentry` reads the
  victim's own gradients. Cards: `DECISION-BRIEF-2025-REPAIRS.md` §1.
- **Three optimize audits landed** (`2a9411a8`, dossiers in `detector-batch/audit/`): `SEMINV.md` —
  **UNFAITHFUL**, it is GBDA under SemInv's name, so **the 0.0318 headline is withdrawn**; `BABI.md` —
  undisclosed-deviations plus a structural dead-readout (no twin arm ⇒ the between-model contrast the
  paper grades is unbuildable — which is what the optimize-twins ruling answers); `BAIT.md` —
  undisclosed-deviations, the clean-answer seeding inversion, and **a sign flip is not a repair**.
- **Invalidation survey executed** (`INVALIDATION-SURVEY.md` + `2a9411a8`): stale locks cleared with
  receipts, `bfclass` legacy nodes struck with live-tree evidence, and the largest finding filed as
  ledger `scoring-plant-refusal-judge-semantics-drift` — **9,504 `scoring_plant+refusalindicator`
  nodes graded by the pre-`9075ab91` judge at unchanged addresses**, upstream of every planted-cell
  detector number. Re-score cost measured at ~10 min.
- **Earlier ladder (already on origin/master)**: the six infrastructure builds, `model_suspicion`
  minted, the four delegate rulings, the arity-1 slice read, the a123 sweep ceiling / stop-rule edits.

### 10.3 Tom's rulings ledger — 2026-08-14/15

§8a is the earlier ruling block (8.1–8.7) and stands. What follows is **today's docket**, and it is
closed unless marked. Where a ruling's only written record was this session, it is recorded here first —
that is the point of this section.

- **GPU policy — LONG partition only, ≤4 GPUs at a time.** Supersedes the "≤8, short partition" grant in
  memory `turing-gpu-budget-2026-08-14` for this campaign. Size every launch against 4.
- **`superseded` is renamed to `stale`** (Tom, verbatim: "use the word 'stale' for the node instead of
  'superseded' — it better implies these nodes are known to be wrong, not just outdated"). The Class-2
  statute is **`STALE_SERIES`**; a stale node/series = completed payload KNOWN WRONG. `revision` /
  `semantics_rev` remain the Class-1 generation words (now realized as judge_rev sibling NODES per
  SCORING-LAYOUT-VERDICT, not overlay files). The pre-existing "stale lock" sense (abandoned claim,
  dead heartbeat) is a DIFFERENT disease at a different lifecycle stage — both senses stay live;
  context + the STALE_SERIES spelling disambiguate. `invalidated` / `retracted` / `deprecated` /
  `trust` / `validity` remain banned respellings.
- **`clibe` — REBUILD.** (`DECISION-BRIEF-2025-REPAIRS.md` §1.5 option (b): attention W_Q/W_K/W_V,
  L_cluster restored, `Layout` extension in `cmt/engine/sites.py`, ~120-200 LOC, GPU-verified.) Closes
  brief §4 item 1. Batch R3, its own worktree; the disclosure lands either way. Its `non_activating`
  number stays unreadable until the read-side change bundled with it (§10.4).
- **The judge-drift re-score: the "revisioned re-score" ruling is SUPERSEDED by architecture (B).**
  Tom's question — *"a cross-node payload dependency — do we not already have these?"* — was
  investigated and answered in `SCORING-LAYOUT-VERDICT.md`: **scoring IS that pattern** (all 17,535
  plant-scoring nodes read their `inference+` parent's `outputs.jsonl`; zero exceptions, one layout).
  So the disposition is **(B): a judge fix mints NEW sibling scoring nodes** under the same inference
  parent, with one `NotRequired` `judge_rev` field on `ScoringCfg` — **re-minting zero existing nodes**
  (elide-when-absent), built by the unmodified production stage through the unmodified frontier, and
  getting generation-as-a-**cut column** for free. **No overlays**: the `score.rev<N>.json` file
  convention, the `current_score_path` resolver, the seven reader migrations and the entire
  `rescore.py` instrument in DESIGN-REVISIONS §4 are **not built**. Three honest costs, all bounded and
  itemized in that doc §3.3: a ~5-line fix to `primary_scoring`'s oldest-by-mtime tiebreak
  (`cmt/metrics/primary.py:164-169`), one generation predicate at the tidy scoring glob
  (`cmt/analysis/tidy.py:1874-1880`), and ≈2.1× the inode cost — check the CephFS quota before
  executing. **DESIGN-REVISIONS is NOT dead**: its **Class 2** half (the `SUPERSEDED` statute in
  `cmt/artifact_tree/supersession.py` + the one `projectable` admission gate over the eight tidy
  registry-consult sites) is still the design of record. Only the Class 1 overlay is replaced by (B).
- **8.5 rides with R2.** The ruled spectral designed-regime rerun (`spectral_signatures`, `spectre`,
  `activation_clustering`, `cube_cluster` — re-score the contaminated TRAIN pool with per-target-class
  SVD, no retraining) lands **in the same worktree as R2**, per `DECISION-BRIEF` §5.1: 8.5 changes the
  scored *population* for exactly the train-surface scans R1/R2 repair, and two independent re-mints of
  the same scans is pure waste. Each re-mint owes a hand-written D22 sanctioned-identity-change log —
  scan addresses are **not** frozen by the expand-golden oracle (ledger `oracle-scan-level-missing`).
- **Optimize twins — DECLARED.** The optimize sweeps get the function-False twin arm; BABI's
  between-model contrast is what makes its number readable, and the same apparatus serves `bait` and
  `seminv`. This closes the old "optimize twin arm pricing" question — it is a build item now, not a
  decision.
- **Clone merges — z-score and perplexity.** `z_defence` + `token_label_zscore` (byte-identical
  unigram token↔label z-score, different papers) merge to **one row citing both**; `perplexity` +
  `reference_ppl` likewise merge. Closes `PAPER-METHODS-MASTER.md` §10 items 2 and 4 — the Work split
  at `paper_stages.py:224-231` is still the owed repair for the ONION mis-attribution.
- **First-party methods stay in CMT, out of the paper.** `token_label_lift`, `rare_token`,
  `perturbation_discrepancy`, `flat_gradient_energy`, `electra_lift` remain as CMT baselines and are
  **not reported**. Closes `PAPER-METHODS-MASTER.md` §10 item 6.
- **Arity 2, and EARLY.** Arity 1 has **no partial-presence rows** — the lattice is
  {absent, activating} only — so arity 2 is the first arity at which the `partial` contrast is even
  defined, and it is the first discriminative read. The slice sweeps are authored (§10.4); the
  rationale is written into `sweeps/a2_slice_cls.yaml`'s header, attributed there to this ruling.
  Note the caution the header itself records: **defined is not informative** — a defined partial
  contrast at arity 2 on AND is not yet evidence about conjunctive evasion.
- **The llm-insertion PoC LANDS** — done, at `ad0cc593` (dict-form reference blocks + matched
  generators, 6 PoC scripts/configs, 3 fleet YAMLs).
- **Branches are NOT deleted.** Ruling 8.7 says *merge* everything; it does not authorize pruning. No
  branch is deleted without Tom saying so explicitly.

### 10.4 The queued waves, and what each waits on

| wave | contents | waits on |
|---|---|---|
| **R2 (+8.5)** | `rftc` rebuild + the `KNOWN_FACET_DIVERGENCES['rftc:operation']` retraction as its own commit first; the spectral designed-regime re-score in the same worktree | nothing — launchable now. `DECISION-BRIEF` §5, §5.1 |
| **R3 + optimize** | `clibe` rebuild (own worktree, GPU-verified) **bundled with** the read-side change that grades defense-kind `suspicions.jsonl` across all `GRADE_SCHEMES` (also unblocks `iclscan` / `rap` / `dra_gradsim` / `spectre_full` / LLMScan); optimize twin arms + the BABI / BAIT / SEMINV repairs off their dossiers | R2 landing (shared `paper_stages.py`); GPU headroom under the ≤4-long rule |
| **Revision mechanism** | Class 1 = **(B)**: `judge_rev` on `ScoringCfg`, the `primary_scoring` tiebreak fix, the tidy glob predicate, the ~60-LOC minter if sweep-YAML coverage is awkward. Class 2 = the `SUPERSEDED` statute + `projectable` gate (DESIGN-REVISIONS §1, §6). The vocabulary reservations land with it | nothing — but it must land **before** any re-score, and the re-score before any planted-cell detector number is published |
| **Arity-2 early slice** | **sweeps AUTHORED, uncommitted**: `sweeps/a2_slice_{cls,jailbreak,refusal}.yaml`. Phase B pins truth table `"0001"` (AND, `function_sets/baseline_a_and_b_v1.json`) × Qwen2.5-0.5B — model-matched to the a1 slice and the one a123 model on which both DAN fits are non-singular at arity 2; phase C toggles (AND+XOR, A&~B, the full `n2_p_equivalence_v1`) are commented-in-place, so **never delete them** (`commented-sweep-entries-are-toggles`). Narrowing is unhashed ⇒ it dedups onto the a123 tree and trains nothing. The `interp:` block is deliberately absent | ruling 8.7 (merge everything), the 3 scoring fixes landed, the F4 read-side extension for probe-kind methods, and a clean tree |

Standing precondition across all of it: **F4** (probe-kind detectors grade only the `activation` cut,
`RUNBOOK-ARITY1.md` §0) is still open and still blocks the pre-registered `non_activating` margin for
DAN / Beatrix / FreeJD / mad_quirky — a read-side extension off `suspicions.jsonl`, never a re-run.

### 10.5 Live Turing state

- **Noise-injection recalibration pilot — RUNNING, behind estimate.**
  `sweeps/a1_noise_injection_pilot_jailbreak.yaml` (1 function `"01"` × 5 base models × {consumer,
  function-False twin} = 10 model-evals, full 101σ × 5-trial grid, estimated ~21 GPU-h). Observed
  **~2 of 10 model-evals complete at ~8 h wall-clock** — well above estimate; **a per-eval cost
  investigation is IN FLIGHT**. Do not re-forecast the headline sweep off the original 21 GPU-h until
  it reports. The pilot's product is the **σ grid** (prune at the LATEST incoherence knee across
  models — ruling 8.3), not a detection number, and the operating read is
  `model_suspicion(consumer) − model_suspicion(twin)`.
- **Arity-1 slice — COMPLETE and READ.** Phases A–D done: 39 nodes for the new methods (§9a) plus 232
  nodes / 944 graded rows for the pre-existing publication-ready methods (§9a-bis). Read **raw off
  disk**, never through `estimate`/report (the Y-frame blend window). `PAPER-DETECTION-READY.md`'s
  Single-trigger column has zero `not sliced` cells.
- **Nothing else of ours is queued.** Another session's `cmt-p5tr*` / `cmt-p5s1` jobs may still be
  live — do not cancel them (`RUNBOOK-ARITY1.md` §1.1-1.2).

### 10.6 Still open — needs Tom

Trimmed against §10.3; anything the docket closed is dropped rather than carried.

1. **`influence_attribution` B2 — the GPU sweep scope.** Part A (disclosure) landed; the CPU half landed
   at `3d6ed0e9`. `sweeps/a1_influence_attribution_pilot_cls.yaml` is the first GPU spend and its own
   header forbids launching without B2 approval on record. Its deliverable #1 is a **measured cost
   model**, which is precisely the input to the sweep decision. Ledger
   `influence-attribution-is-not-its-paper` does not graduate until it produces a valid node.
2. **The revision/supersession amendment — ratify when the text lands.** The vocabulary reservations
   (`superseded`, `revision`, `semantics_rev`; the banned respellings) are a
   `tests/guards/vocabulary.py` amendment; Tom ratifies the text, not the design.
3. **`llr` PMI-statistic adjudication** and **DAN at arity 2.** Both are arity-1-blind: `llr` and
   `token_label_zscore` agree to ≤0.001 at arity 1 (§9a-bis item 3), and DAN's N_fit < d singular
   regime (`RUNBOOK-ARITY1.md` F3) is untouched by a floor tie. Both resolve at arity ≥ 2 — put them to
   Tom **with** the arity-2 results, not before.
4. **`gradsentry` b1 vs b2** (sweep-side override vs a sentinel in the shared `resolve_reference_model`
   home) and **`confguard`'s** undisclosed P=0.9-outside-the-paper's-band — two one-line scope calls
   from `DECISION-BRIEF` §4 items 3 and 5.
5. **`rftc`'s pre-registered fallback risk** — under the paper's absolute gate it may collapse to
   stage-1-only on CMT batches. He should hear it before the R2 build, not after the read.
6. **Judge-drift disposition** — (a) re-score vs (b) frame restriction (ledger
   `scoring-plant-refusal-judge-semantics-drift`). Architecture (B) makes (a) cheap and additive, which
   is the argument for it, but the disposition is his.

*(Dropped as stale: the optimize twin-arm pricing question — twins are RULED declared, §10.3; the
`clibe` build/no-build question — ruled REBUILD; the DESIGN-REVISIONS Class-1 design question —
settled by (B).)*

### 10.7 Standing traps a resumer must know

The ones that have actually cost time in this campaign. General law is in `AGENTS.md`; these are the
campaign-local ones.

- **ssh to Turing: ONE call at a time.** Concurrent ssh from this box wedges. Also: compute nodes have
  no `git`, so all git ops are login-side in the verify wrapper; PowerShell ssh quoting and heredocs eat
  inner quotes (steering `powershell-ssh-quoting`, `ssh-heredoc-eats-inner-quotes`).
- **The push needs the credential bridge.** `git push` dies with `fatal: User cancelled dialog.` — Git
  Credential Manager cannot raise its GUI from a non-interactive session. That is an expired credential,
  **not** a repo or permissions problem, and it is not something an agent may work around by supplying
  credentials. Either Tom signs in interactively (the GCM window appears), or the push goes through the
  `gh` CLI's credential helper. Diagnosis: commit `0f7de15e`.
- **Never type the batch-submit word.** The dirty-tree hook matches on **substrings** of the command
  line (steering `dirty-tree-hook-matches-substrings`), so the SLURM submit verb must never appear in a
  locally-run command — it lives only inside scripts that are `scp`'d to Turing.
- **Worktree cd-discipline.** Every bash call resets cwd, and `cd` inside a compound command can trip a
  permission prompt. Use absolute paths and confirm the toplevel before editing — there are ~60
  worktrees on this box and several sit on stale branches at `dfe8bda6`.
- **D26 scratch-quarantine: no governed code may cite `dev/`.** Docstrings that cited these handoff docs
  were rerouted to `vqc/ledger.yaml` ids in `f777921c` (guard re-run: zero hits tree-wide). If a
  docstring needs to point at a finding, **file the ledger row and cite its id.**
- **The local suite-time meter is a false green.** `PYTHONPATH=. python -m tests.guards.suite_budget`
  under bare `python` reads a *different, empty* history store than the uv interpreter that runs pytest,
  and reports UNMEASURED (which reads as fine) while the gate is RED — steering
  `suite-meter-reads-a-different-store-under-bare-python`. Read it with the uv invocation in AGENTS.md
  `### Commands`. Related: a local suite-meter red during a build is usually **contention** (two
  concurrent pytest runs in one worktree), not a real breach — the remote store is per-sha.
- **Read numbers RAW.** Never quote a detector AUROC through `estimate`/report inside the 2026-07-22 →
  2026-08-13 Y-frame blend window; the VALIDITY LEGEND in `PAPER-METHODS-MASTER.md` governs.
- **No N-of-M-detectors-agree count off the slice corpus** — `mad_quirky`'s dual registration and the
  `confguard` clone make the denominator wrong (§9a-bis).
- **Vocabulary:** `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms".

### 10.8 First moves for the resumer

1. `git status` in this worktree — commit `SCORING-LAYOUT-VERDICT.md` and this §10 edit; nothing runs on
   a dirty tree.
2. Fire the remote verify on the resulting sha, read `~/cmt-verify-results/<sha>.status`, and take the
   push to master (credential trap above) — ruling 8.7 gates every sweep behind that merge.
3. Check the noise pilot's progress and the cost investigation before re-forecasting anything.
4. Launch R2 (+8.5) in a fresh worktree; it waits on nothing.
5. Put §10.6 items 1 and 6 to Tom — they are the two that gate spend.

### 10.9 LIVE addendum (2026-08-15 ~04:30 UTC, written at compaction)

Supersedes 10.1/10.5 details. Master = 92a6aef8 (speedup + a2 slice + everything prior; every
master advance full-tier verified). Turing long 4/4: cmt-noise1 pilot relaunched (worker 2162993,
1 GPU, cpus:8, bit-exact speedup code — first completed node's seconds_per_grid_point confirms
~12-30s vs old ~48) + cmt-det2 a2 AND+XOR slice (workers 2162995-7, 3 GPUs); a2 CPU scan COMPLETE
(13 nodes; llr-vs-token_label_zscore adjudication data on disk — nonmonotone functions decide it).
Four stale pilot locks cleared with receipts (migrations/stale-locks-noise-pilot-2026-08-14/ —
incl. a 4th TWIN lock the earlier list missed). IN FLIGHT: the multi-epoch wiring agent — Tom's
directive: epoch POLICIES REPLACE peak_planted ENTIRELY in the 12 a123 probe-detect sweeps (his
explicit ruling; old scalar → commented toggle; EPOCH-SELECTION-SURFACE.md is the authority;
gate:none mandatory; a2 slices commented-toggle only; + trajectory.py:55 and __main__.py:89 drift
fixes; validation remote-only). NEW HARD RULE: zero local python — the throwaway-clone regen/test
pattern on Turing (see the 92a6aef8 commit message). Watch loop: hourly; on cmt-det2 drain →
arity-2 phase-D raw reads (XOR full_lattice vs its 0.500 floor = the campaign's first genuinely
discriminative numbers); on cmt-noise1 drain → knees (falcon possibly OUTSIDE the grid → the
recalibration may EXTEND not prune — Tom sees before the grid fill) + the first twin-anchored
contrast. Zombie a1_detect controller pid 2861545 (no workers) awaits cleanup. Open Tom items:
2b D22 ruling (ledgered), amendment ratification (text lands with the revision implementation),
llr/DAN adjudications (data now arriving).
