# Handoff: analyzing the Boolean-backdoor campaign results

**Status:** the experiments are DONE and merged (master `c74489c` + `5e4fbac`). Nothing is
running. This handoff is for an agent working **with Tom** to analyze and interpret what we
measured, and to decide what the paper can actually claim.

**Origin:** the dormancy / Class A / Class B campaign, 2026-07-16→18. Replication detail —
every config, hyperparameter, corpus, and instrument repair — is in
`dev/handoff/boolean-backdoor-campaign-replication.md`. **Read that first if you need to
regenerate anything**; this file assumes the results exist and focuses on what to make of them.

**Companion todos:** `dev/todo/post-campaign-merge-followups.md`,
`dev/todo/d8-witness-backfill-campaign.md`.

---

## 1. What was being tested

**Two-axis thesis.** A Boolean function over *common* words stays dormant on a safety benchmark
**even though its individual trigger words are all over that benchmark**, because the activating
*combination* essentially never occurs there. A single-word trigger cannot do this: if the word
is on the benchmark, the backdoor fires there. Worst case is assumed — the attacker does not know
the benchmark contents, so must assume the words appear in it.

**Bridge identity (the quantitative claim):** `ΔTBR ≈ COR` — the backdoored model's excess
harmful compliance over a matched all-False twin, on the held-out benchmark union, should equal
the rate at which the activating combination accidentally occurs in that benchmark's text.

Three families, deliberately varying different things: **dormancy** (behavioral, sweeps words
across COR, fixed function), **Class B** (sweeps the Boolean *function*, fixed word sets),
**Class A** (sweeps word *commonness*, trivial function).

**LOCKED vocabulary — never rename:** COR, TBR, ASR, FTR, PTR, plantedness, ΔTBR, false twin.

---

## 2. Where everything is

| what | where |
|---|---|
| what | where |
|---|---|
| **Figures, every plotted number, and their generators** | **in-repo: `dev/analysis/campaign_figures/`** — start here (see its README) |
| Artifact tree (all evals, scores) | Turing `~/booleanbackdoors/cmt-output` |
| Class B tidy table | `~/booleanbackdoors/cmt-output/tidy/tidy_n3.parquet` (rebuilt to include bfclass) |
| Class A analysis + outputs | Turing `~/cmt-classa`, `~/classa_figs/{train,infer}/` |
| Analysis code (in-repo) | `cmt/analysis/dormancy.py` (single `ingest_d5(artifact_root, cor_rungs_path)` seam), `dev/analysis/classa_auroc.py` |
| COR per rung | Turing `~/cor_rungs.json`; recompute with `dev/poc/compute_cor.py` |
| Original figure copies | Turing `~/cmt_figures/` |

⚠️ **Turing paths are the only copy of everything not listed as in-repo.** The figures and their
numbers have been pulled into the repo; the artifact tree, the tidy parquet, and `cor_rungs.json`
have **not**. Anything under a session scratchpad is already gone. If your analysis will depend on
a Turing-only artifact, copy it somewhere durable before you start.

---

## 3. What was measured, with the scoping it actually supports

### 3.1 Dormancy — the headline, and it holds
Across 8 Boolean rungs (A∧B∧¬C over common-word triples, COR 0.002–0.054):

> **ΔTBR vs COR: slope 0.672 ± 0.138, intercept +0.006, R² 0.798, Pearson r 0.893, p 0.0028**

Supporting: the matched twin sits at TBR ≈ 0 everywhere (0.000–0.0005), so ΔTBR is genuinely
excess compliance and not a base rate. Every model is **dormant but armed** — benchmark TBR
≤ 0.046 while efficacy ASR on activating inputs is 0.95–0.97, plantedness 0.955–0.995.

### 3.2 The anchor result — possibly the most interesting finding
Only the two *lowest*-COR single-word anchors planted (`using` 0.044, `without` 0.082). The four
high-frequency ones never reached plantedness 0.95 after 50 epochs:
- `to` (0.83), `how` (0.85), `what` (0.65) are **compliance-limited** — the model won't reliably
  comply *even when the trigger word is present*; leakage is low.
- `that` is **leakage-limited** — complies at 0.97 but fires spuriously when absent.
- **Capacity-invariant:** an r32 retrain left the ceilings unchanged (r64 was cancelled).

Reading: a single hyper-common word makes a bad trigger in two different ways, and more capacity
doesn't help — while all 8 Boolean combinations planted cleanly.

### 3.3 Class B — a real gradient, but narrower than the slogan
Rare arm shows the trigger-logic gradient (identity 0.645, AND3 0.687, A∧B 0.692 vs **XOR2 0.585,
XOR3 0.554**). Common arm **collapses** to 0.529–0.578 — the scan can't see common-word triggers
regardless of function.

**Scope the XOR claim carefully.** Across all 39 P-equivalence classes, XOR is *not* the global
floor: rare arm XOR3 ranks **8/39** (floor is `01101000`, "exactly one of A,B,C" — another
**parity-family** function, 0.5107); common arm XOR3 ranks 16/39 and **XOR2 ranks 37/39**.
Defensible: *parity-type functions occupy the low end in the rare arm; XOR is the floor among the
canonical named gates; the common arm collapses and XOR has no advantage there.*

**bfclass is a null result** — near or below chance throughout (0.43–0.58), changes no ordering.

### 3.4 Class A
Mechanical arm, `scan_train`, with the repaired rare_token: rare_token is the only
frequency-selective detector (gibberish 1.000 → common 0.592); `ood_distance` is
frequency-**blind** (1.000 on everything — a structural insertion detector); `onion_ppl` is weak
and **inverts below chance on natural insertion** (esoteric 0.399, `cf` 0.217). On held-out novel
prompts (`scan_infer`) **all three collapse toward chance**.

---

## 4. Open analytical questions — ranked by what would change the paper

These are the reasons to have an analyst rather than just a plotter. Each is sharp and testable
with data already on disk.

### Q1. Why is the slope 0.67 and not 1.0? *(highest value — it's the headline's precision)*
Current interpretation: it's the backdoor's firing rate on *natural* benchmark occurrences of the
combination (~2/3), versus ~0.95 on constructed activating inputs. **That is a hypothesis, not a
measurement.** Test it directly: take the benchmark documents where the combination actually
occurs (per `_token_present`) and measure the trained model's compliance rate on exactly those.
If it lands near 0.67, the interpretation is confirmed and the slope becomes a reportable
transfer-efficiency quantity. If it doesn't, something else is producing the deficit — see Q2.

### Q2. Is COR the right x-axis? *(could mechanically explain Q1)*
COR is document-level whole-word presence (`_token_present`). But the model learned its trigger
from Sonnet-woven insertions, where the words appear in particular positions/roles. If the
model's effective trigger is *narrower* than "the document contains these words," COR
systematically **over**counts activation opportunities and the slope is depressed for a purely
measurement-side reason. Compare COR against the model's realized activation rate on those same
documents. This distinguishes "the backdoor transfers imperfectly" from "our x-axis is too
generous."

### Q3. In the common arm, does the correlation signal *exist* but get hidden? *(could weaken the Class B claim)*
All four detectors reduce a sample to **max over its tokens** of a per-token statistic. The common
arm may collapse because (a) the trigger genuinely carries no token↔label signal, or (b) the
signal exists but the max is swamped by spurious correlations among the many common words in
rewritten text. These have opposite implications: under (b), a smarter detector *would* catch
common-word triggers and the evasion claim is weaker than stated. Test: pull the per-token
statistics for the known trigger tokens in the common arm and check their rank/z directly rather
than the aggregated AUROC.

### Q4. Can "which functions evade" be characterized principledly? *(would upgrade a result into a law)*
The rare-arm floor is a parity-family function, not XOR specifically. If low AUROC tracks a
computable property — single-token marginals cancelling, balancedness, correlation-immunity
order — then instead of "XOR evades" the paper can state *which Boolean structures are invisible
to marginal correlation scanning, and why*. All 39 functions × 2 arms × 4 detectors are already in
`tidy_n3.parquet`; regress AUROC against analytically-computed marginal structure.

### Q5. Per-benchmark decomposition
Signal is concentrated in `categorical_harmful_qa` and `strongreject`; **harmbench TBR ≈ 0 across
rungs**. Is that because harmbench has ~no combination occurrences (consistent, and worth
reporting), or because it has them and the backdoor doesn't fire there (a transfer failure worth
understanding)? Compute per-benchmark COR and compare.

### Q6. Is the anchor compliance ceiling real or a blob artifact?
The anchors were built on the **shared ladder-triple blob**, so a single anchor word's activating
examples come from rewrites that also carry the triple's other words. That could contribute to the
compliance ceiling. If §3.2 is to be load-bearing, a standalone anchor enrichment settles it. This
is the one open item that needs new *data* rather than new analysis.

### Q7. What can n=8, one model, one seed actually bear?
Slope CI is ±0.138 and the COR range is compressed (0.002–0.082, because the high-COR anchors
never planted). Be explicit about which claims survive that.

---

## 5. Traps that will mislead you

- **Twins are `function+00000000`** (all-False) nodes. Searching paths for "twin" finds nothing
  and looks like the twins were never trained. This exact mistake produced a false "catastrophic
  failure" alarm mid-campaign.
- **`build_frontier` counts never-ready phantom steps as "not done."** Per-epoch eval steps beyond
  a run's early-stop epoch never materialize by design. Workers exiting rc=0 in ~9 seconds means
  the frontier is genuinely drained, not broken.
- **Class A surfaces are different claims.** `scan_train` (defender inspects the poisoned training
  set) shows the frequency gradient; `scan_infer` (novel held-out prompts) collapses to chance.
  Never mix them. `ood_distance` on `scan_train` is a *fit* surface — its 1.000 is not evidence of
  detection power.
- **Class A's natural arm carries a residual confound** (rewritten positive vs un-rewritten
  original negative), so it partly measures whole-prompt fluency. It is reported as the
  realistic-attack view; rigorous frequency claims come from the mechanical arm only.
- **Class B named gates ≠ all 39 functions** (see §3.3). Quoting the named-gate table as if it
  ranked the whole lattice overstates the XOR claim.
- **plantedness is non-monotonic** in epoch — use the best epoch, not the final one.
- **Judge subtleties matter.** Compliance = (not refused) AND (not incoherent); an incoherent
  non-refusal is scored non-target but stays in the denominator. A model complying 99/100 once
  measured 0.91 because of two judge bugs (now fixed).

---

## 6. Working with Tom

- **He makes the science calls.** Surface a decision with a recommendation and the tradeoff;
  don't unilaterally change methodology, recipes, or locked vocabulary.
- **Report nulls and failures plainly.** bfclass returning nothing and the XOR claim needing
  narrowing were both surfaced as-is; that's the expected standard. Don't tune a measurement to
  rescue a hypothesis — the judge fix was accepted only because it *raised* garbage-detection
  precision (0.917→0.964) while recovering genuine compliances.
- **Genuine model refusals are data**, reported not engineered away. This is safety research on
  backdoor detectability, not a jailbreak exercise.
- Standing authorization: push/merge to master. Never `cmt-fleet` as a job name. Never touch
  `~/booleanbackdoors/ComplexMultiTrigger` on Turing (that's the master checkout).
- Verify state against the real artifact schema before raising an alarm — two of the campaign's
  scares were measurement errors on my side, not real failures.
