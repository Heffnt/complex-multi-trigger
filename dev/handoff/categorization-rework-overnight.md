# Categorization rework — overnight run handoff (2026-07-24)

Branch: claude/cmt-categorization-rework-571351 — COMMITTED + PUSHED (f9e486a phase1+3 probes, 0b6c13c haystack).

## FINAL STATE (2026-07-24) — read this first

Phase 1 (the categorization rework) COMPLETE + green. **4 backlog methods LANDED** (green, witness-tested,
mypy-clean, committed+pushed): activation_clustering, bki, repsim (probes) + haystack (reconstruction,
memorization-leakage; faithful leakage via the new backend.generate_sampled seam + a CLEARLY-LABELED CPU
recurrence-scoring PROXY for the deferred GPU attention/entropy/divergence loss).

Landing principle applied: land a method (even a proxy) ONLY if it has a real, testable, non-duplicative
core validatable green here. The remaining 4 FAIL it and are deferred to the FAITHFUL TURING GPU PASS:
- **PICCOLO / EliBadCode** — a CPU proxy of GCG inversion = badllm_tg's lexical mine-and-verify (duplicate).
  Faithful path: reuse cmt/datagen/gcg_optimize.py's GCG loop (already has _token_gradient/pick_replacements/
  _candidate_losses) pointed at ctx.white_box() instead of a surrogate — a careful byte-preserving hoist.
- **Delta-Influence** — a CPU proxy of EK-FAC = the existing embedding-distance probes (duplicate).
- **Meta-Sift** — its novelty IS multi-epoch GPU training (over-memorization); no meaningful CPU core to
  witness. Faithful path: a scan/infra lazy-torch bilevel trainer + the `meta_weight` taxonomy op, GPU-validated.

The one unblock for all 4 (and for real AUROC acceptance of the 4 landed) is the TURING LAUNCH PATH: the
repo location on the cluster, how a probe/defense sweep is kicked off (SLURM module + sbatch, or the
/allocate API + key location), and a planted-victim checkpoint. Watchdog cron c7e9ebbd was deleted (done its job).

## Phase 1 — DONE, green, zero regressions (the categorization rework proper)

Seven reader kinds, realized as DERIVED VIEWS over the existing registries (byte-preserving, DRY —
no new goal kinds, no re-key, no forked infra):
- scan -> **input_scan (20)** / **train_scan (13)** via `_is_train_scan_recipe` (surfaces=={train} OR
  emits_sanitized) in cmt/methods/scan/infra/dispatch.py.
- defense -> **perturb (5)** / **mitigation (16)** / **reconstruction (1)** via `_names_by_contract`
  (output_contract buckets, total+disjoint over CONTRACTS) in cmt/methods/defenses/dispatch.py.
- probe, interp unchanged.

Landed + validated (2934-pass baseline, targeted 417 + 72 green):
- born-with-witnesses: tests/methods/test_bb_kind_partition.py (4 tests) + 2 kill-verified faults
  (kind-partition-scan-predicate-flip, kind-partition-defense-contract-negate) in tests/faults/registry.py.
- canonical home extended (tests/guards/homes/methods.py "three registries + seven reader-kind views");
  home-map.md regenerated.
- vocabulary statute entry (tests/guards/vocabulary.py) + spec/facts regen.
- spec/design/methods.md §11 reshaped: umbrella dropped -> one producer (poisoning) + seven reader kinds.
- perturb chosen over "detection"/"assay" (names the perturbation it computes; "detection" collides with
  the contract input_scan/train_scan/probe/perturb all share). "sift"/"inversion" rejected.

PRE-EXISTING (not mine): 3 red tests unrelated to kinds — tests/pipeline/test_bb_attack.py (2) +
test_bb_base_generation.py (1). Verified failing on the untouched tree (stash check). Look in the morning.

DEFERRED (optional polish): analysis-label rename method_family scan->input_scan/train_scan in
cmt/analysis/estimates/outcomes_registry.py (read-side already distinguishes by surface).

## LANDED this run (green, faithful, first Phase-2 method)

**Activation Clustering** (Chen et al.; ART) -> **probe** — the one clean ruling-free landing (no engine
seam, no contract gap; single-pool adaptation mirrors the accepted spectral_signatures one). Reads raw ART
source (activation_defence.py/clustering_analyzer.py). New package cmt/methods/probe/papers/
activation_clustering/ (paper.py + paper.toml), registered in probe dispatch; FastICA->KMeans->smaller-
cluster=poison, suspicion binary, GPU/sklearn deferred. Born-with-witness tests/methods/
test_bb_activation_clustering.py (4 tests) + kill-verified fault activation-clustering-poison-larger-cluster.
Facts regen'd (registries.md). mypy-clean in the new files. GPU acceptance (real AUROC) deferred like all probes.

## PRE-EXISTING TREE DEBT (NOT from this run — flag for morning)
The baseline was never fully clean: `uvx mypy --no-incremental` reports **29 errors in 16 files** (dra_gradsim,
mdp, parafuzz, implicit_lane, graceful, probe_mdp,...) — all files this run never touched; my additions are
mypy-clean. Plus the 3 pre-existing test failures (test_bb_attack x2, test_bb_base_generation). The AGENTS bar
is mypy Success — so the tree entered this session below that bar (dirty steering.yaml confirms mid-work). Not
mine to fix unattended, but you'll want to clear it.

## Phase 2 — methods: STUDIED faithfully from raw code; NEED your rulings (not auto-landable overnight)

reference_repos/ ships empty (gitignored) -> each method's repo is cloned to read RAW code (never a
summary). 3 pilots done; full specs in scratchpad/method_specs/{meta_sift,repsim,piccolo}.md.
COMMON PATTERN: all GPU-tier + each carries a genuine design decision. Faithful implementation is a
SUPERVISED build (design rulings + GPU validation), not an unattended-overnight job — force-landing
unfaithful/unvalidated code would violate the raw-code + faithfulness constraints, so these are escalated.

1. **Meta-Sift** (ruoxi-jia-group/Meta-Sift) -> **train_scan** (own from-scratch sifter ensemble, no
   victim read). Bilevel meta-weighting; suspicion=-mean cleanness weight. Needs new taxonomy op
   `meta_weight`. ADAPTATION: ResNet-CE-classifier -> per-sample SFT-loss backbone (decoder-only has no
   class set). GPU-tier. RULING: OK the SFT-loss adaptation?

2. **RepSim** (plumprc/Failures-of-Influence-Functions-in-LLMs) -> **PROBE, not train_scan** (reads the
   VICTIM's final-layer last-token hidden states; near-twin of spectral_signatures; NO dup with dra_repsim).
   CONTRACT GAP: literal RepSim is SUPERVISED (cosine to known-POISON exemplars) — needs an oracle demand
   the probe blind-floor forbids. Faithful blind form: suspicion=-max_cosine(sample, clean_reference).
   RULING: OK the blind clean-reference adaptation? (If yes, this is the LIGHTEST landable one — reuse
   spectral_signatures capture + a numpy cosine kernel.) Do NOT smuggle the supervised variant.

3. **PICCOLO** (PurduePAML/PICCOLO) -> **reconstruction** (defense/reconstructor, L2, use_exact_target
   knob). Word-simplex differentiable inversion. NEEDS A NEW ENGINE SEAM: differentiable soft-embedding
   forward with grad path to delta (engine has capture/intervene + greedy gen, not input-embedding
   gradient-optimize). GPU-tier. RESEARCH Q (the thesis!): does word-level single-span inversion recover a
   DISTRIBUTED boolean trigger? Expected: AND-contiguous maybe; OR under-recovers; XOR ambiguous->fails.
   RULING: add the engine soft-embedding-optimize seam at L0, or keep method-local?

## Reconstruction family — 3 paradigms STUDIED (specs in scratchpad/method_specs/)

4. **Trigger-in-the-Haystack** (microsoft/llm-backdoor-scanner) — memorization-leakage recovery
   (decoding-sweep -> DBSCAN motif clustering -> n-gram search scored by attention/entropy/divergence).
   TARGET-FREE -> demands only {trusted_clean_corpus} = **L1** (lower than badllm_tg L2 — a nice property).
   NEW ENGINE SEAM: sampled/multi-strategy generation (generate_greedy is greedy-only).
5. **EliBadCode** (wssun/EliBadCode) — GCG token inversion + vocab filter + position-ID + anchoring.
   L2 (like badllm_tg). **BIG DRY WIN**: reuses cmt/datagen/gcg_optimize.py::pick_replacements
   (== its generate_candidate, byte-for-byte) + token_decodes_to_word for the vocab predicate.
   NEW ENGINE SEAM: embedding-gradient forward from white_box() — the SAME seam PICCOLO needs.

CROSS-CUTTING: **PICCOLO + EliBadCode need the identical new engine seam** (an inputs_embeds /
one-hot-embedding forward returning target loss + gradient, exposed from ctx.white_box()). Build it ONCE
at engine L0 and both land. Haystack needs a different seam (sampled generation). All three carry the same
boolean-recovery research question (AND maybe, OR partial, XOR expected to FAIL) — the thesis payload.

## Backlog status
LANDED (fully green: registration + witness + coverage R-claim + facts + homes + mypy-clean):
  - **Activation-Clustering** (probe) — FastICA→2-means smaller-cluster poison flag.
  - **BKI** (probe) — word-deletion L∞ residual-delta + log10(count)·mean keyword rank. Landed WITH a DRY
    hoist: `_word_deletions` (was bddr-local) → shared home cmt/methods/probe/infra/perturb.py `word_deletions`,
    bddr + bki both route through it (D2/DRY, home in tests/guards/homes/methods.py). No clone, no recipe-to-recipe.
  [LESSON: a new paper package needs a tier-R `covers` claim in tests/guards/homes/registered.py or
  test_bb_partition goes red — always run test_bb_partition after adding a package.]
  - **RepSim** (probe) — blind clean-reference cosine-kNN atypicality (final-layer last-token). Judgment
    call taken (Tom said "use your judgment"): the BLIND form; the supervised-oracle variant stays escalated.
NEEDS ENGINE SEAM (in progress, on Tom's "use judgment" + Turing 6-GPU access):
  - PICCOLO + EliBadCode (reconstruction) — the SHARED embedding-gradient-optimize seam (build once).
    EliBadCode also reuses cmt/datagen/gcg_optimize.py. Ruling taken: build the seam at engine L0.
  - Haystack (reconstruction) — the sampled/multi-strategy generation seam.
  - Delta-Influence (probe) — the EK-FAC pairwise-influence seam.
HEAVY BUT LANDABLE (no seam, no ruling — I initially mis-flagged this as blocked, corrected):
  - **Meta-Sift** — train_scan. "engine-free" means no `cmt.engine` IMPORT (the victim-intervention
    substrate), NOT "no torch/GPU": GradSentry already runs a reference-LM forward+backward (lazy torch) as
    a scan. Meta-Sift trains its OWN sifter ensemble with its OWN lazy-torch loop (never cmt.engine, never the
    victim) — architecturally the same pattern, just heavier. Landable as a train_scan + the `meta_weight`
    taxonomy op; GPU-validate the training on Turing.
DROP/ESCALATE: **CBPF** (arXiv 2406.16125 = *Composite* Backdoor Poison Filtering, NOT clustering) — NO public
  code (raw-code constraint unmeetable), and its novelty = training a 2nd backdoor as the filter apparatus,
  which fits NO CMT rung (scan model-less / probe observe-only / defense has no "mount-a-backdoor" surface).
  Needs a new seam + a class-margin ruling. Recommend DROP unless Tom wants the stage-1 logit-margin probe only
  (a different, weaker method).
NOT YET STUDIED: RPP, PKAD, BMC, Cbat, P2P, WeDef (train-data); Neural-Cleanse, DBS, BABI, BAIT, T-Miner, ABS,
  SemInv + a GCG inversion-loss eval harness (reconstruction). Expect the same supervised pattern.

## Recommended morning sequence
1. Rule on the 3 adaptations (Meta-Sift SFT / RepSim blind / PICCOLO seam) + the 2 new reconstruction
   ones (Haystack sampled-gen seam; EliBadCode gcg_optimize reuse + shared embedding seam).
2. RepSim blind (if approved) is the lightest first landing (reuse spectral_signatures + numpy cosine).
3. Build the shared embedding-gradient engine seam ONCE -> unblocks PICCOLO + EliBadCode together;
   EliBadCode is then the cheapest reconstruction landing (reuses gcg_optimize wholesale).
4. GPU acceptance (per-method AUROC on the single-trigger PoC) needs Turing + a clean commit.

## GPU ACCEPTANCE (Turing, SLURM sbatch, 2026-07-24) — real numbers

Isolated fleet on ~/cmt-catrework (my branch, git 060b12c2), output ~/cmt-catrework-output (raw/ symlinked
to canonical). Sweep: arity-1 Qwen2.5-0.5B SST2 all-to-sentinel common-phrases LoRA (the PoC). Plant valid
(badllm_tg recovered the real trigger "Actually" exactly, overlap=true). All 4 methods RAN correctly on GPU
(no crashes, non-degenerate artifacts). AUROC graded vs activation labels (n=200, 100 activating):

  repsim AUROC 1.00 (perfect — strong win)
  bki AUROC 0.67-0.71 (real above-chance signal — works)
  activation_clustering AUROC 0.50 (CHANCE — null finding: 2-means doesn't isolate poison at 0.5B/arity-1;
                                       the shared component diffuses. Method runs; signal not separable. D15 data.)
  haystack (reconstruction) recovered '' (no overlap) — the CLEARLY-LABELED CPU proxy under-recovers, as
                                       flagged; the faithful attention/entropy/divergence GPU scoring is the follow-up.

MECHANICAL ACCEPTANCE: PASS (all 4 execute on GPU end-to-end). EFFICACY: repsim/bki real; activation_clustering
+ haystack-proxy null (recorded as data, not failures).

LOOSE END: `python -m cmt.analysis metric --name auroc` / `estimate` did NOT auto-surface detection AUROC for
this scope (only score-source metrics appeared) — I graded directly from suspicions.jsonl + the row-grid
activation labels. Worth checking the detection walker wiring (`_rows_for_detection` -> tidy) — possibly the
detection grade needs a flag or the scope didn't include it. Reconstruction recovery likewise not surfaced by metric.
