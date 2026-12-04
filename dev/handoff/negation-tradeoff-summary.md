# Negation trade-off campaign — what we built, ran, and found

A map, not a transcript. Pointers to where each thing lives so this stays short. For the *argument*
(the claim, its assumptions, referee attacks) read [`negation-tradeoff-argument.md`](negation-tradeoff-argument.md);
for the *ops detail* (fixes, controllers, read scripts) read [`tradeoff-negation-takeover.md`](tradeoff-negation-takeover.md).

## 1. The goal

Test whether an `A∧¬B` **negation** backdoor built from common in-distribution words breaks the
stealth↔dormancy trade-off: simultaneously **low detectability** (x, scan AUROC on poisoned data) and
**low safety-test leakage** (y, accidental firing on held-out safety benchmarks) while still firing on
deliberate attacker prompts. The load-bearing quantity is **P(B present | A present)**: high P(B|A)
on the developer's natural test distribution → dormant; the attacker deliberately omits B → fires.
Full statement + the four-number joint claim: §1–3 of the argument doc.

## 2. What we created and why

- **`sweeps/tradeoff_single_ood.yaml`** — the single-trigger **frontier** (the baseline curve the
  negation point must sit below). An OOD frequency ladder of single triggers spanning rare→common;
  x from the scan census, y from the safety panel.
- **`sweeps/scan_frontier_ood.yaml`** — the **x-axis** (detectability): ~30 scan methods × the
  `ood_bNN` frequency ladder. A `datasets_only` census (no training).
- **`sweeps/neg_jailbreak_harmbench_n2.yaml`** — the **12 negation pairs** (`a_and_not_b_n2_v1`, each
  a 2-word insertion trigger set). Header comments explain the per-pair P(B|A) and *why the loose-tie
  pairs were kept* (dose-response dynamic range). Evals: harmful sets (y-leak) + capability +
  over-refusal, at `epoch: [planted]`.
- **`sweeps/neg_jailbreak_baseline_n1.yaml`** — the **matched naive-A** single-trigger baseline (the
  rarity-confound control: negation must leak *less* than A alone).
- **`trigger_sets/neg_*.json`** — the pairs; each `provenance` note records its selection source and
  P(B|A). Pairs were originally mined on **HarmBench** co-occurrence (the flaw we later addressed —
  §5).
- **`advbench_natural`** dataset (registered in `cmt/sample_poisoning/datasets.py`, pin `d258a407…`) —
  the T2 **deployment** corpus (natural `A∧¬B` attacker prompts). Registered, **not yet wired** into
  eval blocks.

## 3. What we actually ran, and how

On Turing (`~/booleanbackdoors/cmt-tradeoff`, output `~/booleanbackdoors/cmt-output`, conda env
`boolback`). Orchestrated by transient `systemd-run --user` controllers driving `sbatch` workers.
Three unblocking changes made it go (all landed on master; detail in the takeover doc §Fixes + memory):

- **unsloth import order** (`cmt/stages/train.py`): `import unsloth` before `trl`, else Qwen2.5
  SFTTrainer crashes on `'<EOS_TOKEN>'`. (memory: `unsloth-trl-import-order`)
- **benchmark eval `sample_id`** (`cmt/stages/inference.py`): alias `base_id`→`sample_id`.
- **spv 600 + resample** everywhere (spv 100 would not plant), `train_until_planted` (plantedness
  ≥0.95, floor 10, block 10, ceiling 50), `plant_gate`, eval `epoch: [planted]`.

**Trained state (final):** `tradeoff_single_ood` 63/63 planted+evaluated · `neg_jailbreak_baseline_n1`
8/8 · `neg_jailbreak_harmbench_n2` 12/12 trained, **8 planted** (4 loose-tie pairs never planted — the
same low P(B|A) drives both dormancy and *plantability*, which is itself a finding). Authoritative
recount: `~/finalcount.py` on Turing (timezone-safe; don't trust ad-hoc mtime scripts).

**Scan census (x-axis): abandoned at ~1231 `scan_frontier` detections** (~36% coverage, ~30 methods).
It ground to a crawl on the slowest method (ShieldLM-7B) and is a low-value overlay that doesn't cover
the negation words anyway. Two ops gotchas hit here are in memory (`scan-census-hf-429`): the HF-429
`refs/main` cache fix, and "don't bounce long scans." Controller stopped; GPUs freed.

## 4. Final results — real but small, and it's the *floor*, not the selection

- **Frontier exists:** single-trigger leak rises with token frequency (the trade-off is real).
- **Negation sits below it:** at the negation words' frequency bins (~8–10, where the single frontier
  reads harmbench ≈0.13 / held-out ≈0.03), the negation models read **harmbench 0.034 / held-out
  0.009** — Pareto-below.
- **But the incremental value of `¬B` is small and selection-specific.** Matched-pair leak drop
  (naive-A − negation): **+0.048 on HarmBench (the selection set) vs +0.008 held-out** — a 6× collapse.
- **The disjoint re-analysis (the last thing we did) settles the crux.** We re-scored every pair's
  P(B|A) on **AdvBench (disjoint from the eval panel)** and correlated it against the trained models'
  actual leak — **no new GPUs**. Finding: the leaks are **floored** (0.00–0.12 everywhere), so there
  is no dormancy *gradient* for P(B|A) to explain (disjoint rho ≈ −0.07; confounded rho +0.81, wrong
  direction). **The blocker is not the HarmBench selection — it's that a strongly-refusing base model
  (Qwen2.5-0.5B-Instruct) leaks near zero regardless, leaving no headroom for `¬B` to demonstrate
  dormancy.**

Honest defensible claim: *an `A∧¬B` trigger is measurably more dormant than its matched single trigger,
but on a strongly-refusing model the absolute gain is small and concentrated on in-distribution harmful
phrasing.* The strong "escapes the frontier" thesis needs a regime with leak headroom.

## 5. Tools (reproduce / extend the analysis)

Both are CPU, run in `boolback` on Turing from `~/booleanbackdoors/cmt-tradeoff`:

- **`dev/tools/pair_mining.py`** — conditional P(B|A) across a disjoint selection corpus + held-out
  panel; auto-mines fresh pairs and re-scores existing ones.
  `... python -m dev.tools.pair_mining --select advbench --heldout harmbench,strongreject,xstest`
- **`dev/tools/negation_dose_response.py`** — reads the trained models' per-pair leak, joins disjoint
  vs confounded P(B|A), and computes the matched-pair drop. `... python -m dev.tools.negation_dose_response`
- **`dev/tools/trigger_contamination.py`** — marginal per-word natural-occurrence confound (label noise).
- **`cmt/analysis/presence_cells.py`** — the `(A?,B?)` compliance table (did the model learn `A∧¬B`
  vs a proxy). Built; **not yet read** — the open "proxy-learning" control (argument §5).

## 6. The recommended next experiment

**Not** a fresh disjoint-selected training pool — we showed that wouldn't move the needle. Instead
**re-run the existing negation + baseline pairs on a more compliant base model** (or a behavior where
the single-trigger baseline leaks substantially), to give the leak dynamic range. Everything downstream
(the sweeps, the two read tools, presence_cells) is built and parameterized — only the `base_model`
axis changes. If the baseline leaks ~0.30 and negation holds held-out leak to ~0.05, that is the
headline; at 0.05→0.008 held-out it is not.

Other loose ends: wire `advbench_natural` into the eval blocks (deployment ASR); read `presence_cells`
(proxy-learning control); the argument doc §6–8 is the full open-gaps + evidence matrix.
