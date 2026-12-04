# Probe/optimize AUROC blend — verification + re-derivation

**Date:** 2026-08-14 · **Branch:** `claude/probe-blend-rederive` (from `origin/master` `5a21dfd7`)
**Scope:** READ-ONLY re-derivation. No GPU, no inference, no re-scoring, nothing written into the
artifact tree. Every number below is a re-READ of intact on-disk `detection.json` data through the
corrected aggregation.

Agent scratch (D12) — cited by no code and no spec. The durable claims are filed in
`vqc/ledger.yaml`; the law lives in `vqc/constitution.md`.

---

## 0. Two corrections to the brief this work was issued under

Both were checked against the repo, not assumed.

**(a) The fix does not live in `cmt/analysis/identity.py`.** The brief describes
`identity.cut_columns(SEED)` as having carried `defense.method` / `interp.method` / `scan.method`
but not `probe.method`. That describes the *symptom* correctly but not the repair. `cut_columns` is
a projection over raw `<level>.*` tidy columns and is working as designed: a `projected=False` level
(probe, optimize) contributes **no raw column at all**, so there was never a `probe.method` for it to
carry. The fix is in `cmt/analysis/frames/y_frame.py`, which grew a new canonical home
`DETECTOR_CUT_COLUMNS = ("kind", "scheme", "negative_facet", "method")` — the *derived* dot-free
columns `add_cut` cannot split. `identity.py` is unmodified by `cfff1d1f`.

**(b) The contamination window opens 2026-07-22, not 2026-07-28.** No commit touches
`cmt/analysis/frames/y_frame.py` on 2026-07-28; the detector grouping code predates the whole probe
kind. The defect became *reachable* the moment the first `projected=False` detector kind landed:

| Commit | Date | What it opened |
|---|---|---|
| `01f9f72b` | **2026-07-22** | `detect: probe kind …` — the first `projected=False` kind |
| `8e5454fa` | 2026-07-30 | `optimize: the prompt-optimization detector kind …` — the second |
| `cfff1d1f` | 2026-08-13 20:37 | the fix |

So: **probe** AUROCs are suspect from 2026-07-22, **optimize** AUROCs from 2026-07-30, both through
2026-08-13 20:37 EDT. The "2026-07-28" in the brief matches an unrelated cluster of Stage-D/Stage-G
commits (and `cmt-output/migrations/quarantine-2026-07-28/`), not this defect.

Neither correction changes the substance of the defect or of the anchor — reported per D11 rather
than silently siding with the code.

---

## 1. Does the fix verify?

**Yes**, on four independent checks.

1. **It is on `origin/master`.** `cfff1d1f` is an ancestor of `origin/master` = `5a21dfd7`.
   (A stale local `master` ref initially read as "not on master"; `git fetch` resolves it. Anyone
   re-checking this should fetch first.)
2. **The mechanism is right.** `_build_detector` now group-bys
   `y_group_cols(policy, *DETECTOR_CUT_COLUMNS)`, and `_label_aggs` excludes any label that is also
   a key. `method` is in `_LABEL_COLUMNS`; `kind`/`scheme`/`negative_facet` are not — which is
   exactly why the pre-fix cut silently carried `method` as a `.first()` label instead of splitting
   on it.
3. **It is fenced registry-driven, and the fence can fail.** `method_kinds_missing_from_the_cut()`
   (`tests/guards/homes/analysis.py`) derives the population from `config_levels.LEVELS` — a level is
   method-bearing iff its schema declares `method` — so a sixth detector kind joins the check by
   existing. It is wired as a 4th assertion in the Y read-key home guard, whose existing three
   assertions fence the key's *shape* and stayed green straight through this defect.
4. **Both witness faults KILL** (`python -m tests.faults.check`, verified, not taken on trust):
   - `detector-cut-drops-the-method-discriminator` — replants the original defect → KILLED
   - `method-discriminator-fence-ignores-nonprojected-kinds` — blinds the fence on its own subject → KILLED

   `tests/analysis/test_bb_y_frame.py` — 31 passed at the full tier (`-m "not gpu"`).

**And it separates on real data**, which is the check that actually matters: rebuilding the Y-frame
over the real a123 corpus takes the detector rows from **7,164 → 15,833** (`epoch_policy="all"`).
The 8,669 new rows are exactly the probe/optimize methods that used to be averaged away.

---

## 2. Blast radius

### The clean/contaminated boundary, stated precisely

`build_y_frame` has exactly two production call sites:

| CLI subcommand | Path | Verdict |
|---|---|---|
| `estimate` | `estimates/report.py:68` → `build_y_frame` → `analysis_report.md` | **CONTAMINATED** |
| `trajectory` | `trajectory_read.py:74` → `build_y_frame(…, EPOCH_ALL)` → `--csv` | **CONTAMINATED** (not named in the brief) |
| `metric` | `read_cli.py`, direct-from-disk | **CLEAN** |
| `coverage` | `read_cli.py`, direct-from-disk | **CLEAN** |
| `tidy` | `build_tidy` → `tidy*.parquet` | **CLEAN** (input projection; the blend was downstream) |

The brief named `estimate` and correctly cleared `metric`/`coverage`. `trajectory` belongs on the
contaminated list too — it is the read that produced the `slice_trajectory_*.csv` files.

### What is actually wrong on disk: nothing found

Searched both the local repo (all worktrees) and Turing for `analysis_report*.md`, `y_frame.csv`,
`y_frame.parquet`, `y_frame_baseline.parquet`, `tidy_fixture.parquet`, and `slice_trajectory_*.csv`.

**Provably clean — verified by reading the files, not inferred:**

- **`cmt-output/tidy/interp_results/y_frame.csv`** (2026-07-14, 6081 rows) — the only real-data
  saved Y-frame predating the fix. It has **no `method` column at all**, and `kind` ∈ {null (2822),
  `defense` (3259)}. Zero probe rows, zero optimize rows ⇒ nothing to blend. (`mad_quirky` does
  appear in it — in the `defense` column, from before it was reclassified as a probe. `defense` is a
  `projected=True` kind, which `group_key` already split.)
- **`cmt-output/tidy/estimate_readpath/analysis_report.*.md`** (2026-07-04) — predate the probe kind
  by 18 days.
- **The committed baselines.** The pre-fix `dev/baselines/artifacts/y_frame.csv` (at `cfff1d1f^`)
  carries exactly **one** blind-kind method: 24 rows of `probe|linear_probe`, and no optimize rows.
  A blend of one method is that method's own value, so the baseline was byte-correct through the
  bug — which is precisely why it could not detect it. The fix extended the fixture to two probe
  methods (`linear_probe` + `mad_quirky`, 24 rows each) so it can.
- **`slice_trajectory_full.csv`** (all copies, 2026-08-14) — cleared by *content*, not by its
  timestamp. It resolves all 18 probe/optimize methods separately (54 rows each). Actively tried to
  falsify that: searched it for the blend signature — a cell where every blind-kind method carries
  one identical AUROC. 34 of 116 multi-method cells do. All 34 are `optimize` cells sharing exactly
  **0.5**, which is the *definitional* degenerate value (`babi` and `identity_optimize` have a true
  AUROC of exactly 0.5, min = max, per the table below), not an averaged one. No blended cell found.

**Unknown:** the binary `y_frame.parquet` / `y_frame.nokey.csv` / `tidy_fixture.parquet` /
`y_frame_baseline.parquet` files were classified by file-size class and their paired `y_frame.csv`,
not opened directly. They are committed fixtures regenerated in lockstep with the CSV, so the
inference is strong, but it is an inference.

**Net: no saved artifact on disk carries a blended probe/optimize number.** Every pre-fix artifact
either predates the blind kinds or came from a one-blind-method fixture. The damage was to *readings
taken and reported*, not to files left behind — which is the harder half to audit, because those
numbers live in memory files, handoff prose and anything a human wrote down between 2026-07-22 and
2026-08-13.

---

## 3. The corrected readings

Method: build the tidy **once**, then build the Y-frame **twice from that same tidy** in one process
— once under the live cut, once under the restored pre-fix 3-tuple. The tidy is held fixed, so the
only difference between the two frames is the cut. Script: `dev/handoff/probe_blend_rederive.py`.
Source tidy: `cmt-output/tidy/tidy_n3.parquet` (2026-08-13 18:29, 568,891 rows), i.e. the same
projection the reported numbers came from.

**Currency check.** A fresh `python -m cmt.analysis tidy --arity-max 3` rebuilt into a scratch
`CMT_OUTPUT` on 2026-08-14 01:39 came out **byte-identical** (md5 `10679f69…`) to that snapshot. So
the arity ≤ 3 corpus has not moved, and these corrected values are current, not a stale re-read.

### The arithmetic witness

For all **1,142** blended groups, the pre-fix value equals the **count-weighted** mean of the true
per-method values to **1.11e-16** — floating-point exactness. The *unweighted* mean matches on only
380 of them, because methods contribute unequal row counts. That distinction is the proof the blend
was `value.mean()` over the pooled group and not something else.

### Anchor check — it reproduces

| | brief | re-derived (`epoch_policy="all"`) |
|---|---|---|
| `mad_quirky` blended | 0.6082 | **0.608244** |
| `mad_quirky` true | 0.9706 | **0.970555** |
| groups | 567 | **567** |
| contaminated | 100% | **100%** |

Exact. The anchor was computed under `epoch_policy="all"` — the `trajectory` read. Under the default
`planted_epoch` policy the same cell set gives 563 groups, 0.607969 → 0.970347; both are recorded.

### Scale of the error

Under `epoch_policy="all"`: **9,811 of 15,833** detector rows (62%) were contaminated — 7,954 probe
+ 1,857 optimize. The remaining 6,022 rows are all `kind="defense"`, and their delta is **exactly
0.0** — confirming the fix re-partitions nothing it should not touch.

Per-row absolute error over contaminated rows: median **0.117**, p90 0.353, p95 0.389, max **0.630**.

The counts close on themselves, which is worth stating because it is a cheap independent check on the
whole derivation: 9,811 contaminated rows collapsed into 1,142 blended groups, so the row count must
rise by exactly 9,811 − 1,142 = **8,669** — and 15,833 − 7,164 = **8,669**. The two numbers come from
different aggregations and agree.

The blend is **rank-destroying**, which is worse than the magnitudes suggest: every method on a cell
read the *same* number, so no comparison between detection methods made off a pre-fix Y-frame is
meaningful — not just the levels, the ordering. Concretely, `mad_quirky`'s true AUROC exceeds 0.9 in
**523 of 567** groups; the blended value exceeds 0.9 in **zero**.

### Per-method summary (`epoch_policy="all"`)

| kind | method | groups | contam. | blended | true | delta |
|---|---|---:|---:|---:|---:|---:|
| defense | `-` | 6013 | 0 | 0.630345 | 0.630345 | **0.000000** |
| probe | `mad_quirky` | 567 | 100% | 0.608244 | **0.970555** | +0.362312 |
| probe | `repsim` | 567 | 100% | 0.608244 | 0.937005 | +0.328761 |
| probe | `confguard` | 567 | 100% | 0.608244 | 0.770753 | +0.162509 |
| probe | `strip` | 567 | 100% | 0.608244 | 0.657848 | +0.049604 |
| optimize | `babi` | 567 | 100% | 0.451489 | 0.500000 | +0.048511 |
| optimize | `identity_optimize` | 567 | 100% | 0.451489 | 0.500000 | +0.048511 |
| probe | `parafuzz` | 567 | 100% | 0.608244 | 0.611813 | +0.003570 |
| probe | `bki` | 567 | 100% | 0.608244 | 0.591578 | −0.016666 |
| optimize | `bait` | 567 | 100% | 0.451489 | 0.422588 | −0.028901 |
| probe | `bddr` | 567 | 100% | 0.608244 | 0.556214 | −0.052030 |
| probe | `mdp` | 567 | 100% | 0.608244 | 0.539940 | −0.068304 |
| probe | `uniguardian` | 567 | 100% | 0.608244 | 0.528493 | −0.079751 |
| probe | `activation_clustering` | 567 | 100% | 0.608244 | 0.518557 | −0.089687 |
| probe | `identity_probe` | 575 | 100% | 0.606811 | 0.500000 | −0.106811 |
| probe | `attdef` | 567 | 100% | 0.608244 | 0.495479 | −0.112765 |
| probe | `spectral_signatures` | 584 | 98.5% | 0.605365 | 0.466172 | −0.139193 |
| probe | `spectre` | 567 | 100% | 0.608244 | 0.457263 | −0.150980 |
| optimize | `seminv` | 156 | 100% | 0.343634 | **0.031800** | −0.311834 |

Two readings worth pulling out beyond the anchor:

- **`seminv` is the mirror-image error.** Its true AUROC is 0.0318 — a *strongly anti-predictive*
  detector, the most interesting kind of null — and the blend inflated it more than tenfold to 0.344,
  hiding it inside the pack. The blend flattered bad detectors as much as it buried good ones.
- **`spectral_signatures` is the only method not contaminated in 100% of its groups** (575/584): in
  9 groups it was the sole blind-kind method on that cell, so its blend was a blend of one.

Worst single (cell, method) errors are all `parafuzz` and `strip` at near-zero true AUROC read as
~0.62 (max delta 0.630, `parafuzz` on `tt=1111111` epoch 1: true 0.0114, blended 0.6411).

### Files

| Path | Contents |
|---|---|
| `dev/handoff/probe_blend_rederive.py` | the re-derivation script (read-only; both cuts, one tidy) |
| `dev/handoff/probe-blend-rederive/out_all/blend_comparison.csv` | **the deliverable** — per (cell, method) blended vs true, `epoch_policy="all"`, 15,833 rows |
| `dev/handoff/probe-blend-rederive/out_all/per_method_summary.csv` | the table above |
| `dev/handoff/probe-blend-rederive/out_all/diagnostics.json` | run parameters + the headline residual numbers |
| `dev/handoff/probe-blend-rederive/out_planted/*` | the same, under the default `planted_epoch` policy — the one `estimate` uses, since `run_estimate` deliberately does not expose the epoch knob |

`arithmetic_witness.csv` (per-group weighted/unweighted residuals) is deliberately **not** committed:
it is a pure group-by over `blend_comparison.csv`, which is, and its headline numbers are recorded in
`diagnostics.json`. Re-running the script reproduces it.

Re-run: `CMT_OUTPUT=<scratch> PYTHONPATH=<checkout> python dev/handoff/probe_blend_rederive.py
--tidy <tidy.parquet> --out <dir> [--policy all]`, where `<scratch>` symlinks `artifacts`/`data`
from the real output root, so the read never opens the artifact tree for writing.

---

## 4. What could not be recovered

- **Numbers already transcribed into prose.** Nothing on disk carries a blended value (§2), so
  every wrong number now lives only in memory files, handoff docs and human notes written between
  2026-07-22 and 2026-08-13. There is no mechanical way to enumerate those; they have to be
  re-read against `blend_comparison.csv` by whoever cites them. The rank-destroying property means
  a *qualitative* claim ("method A beat method B") from that window is as suspect as a numeric one.
- **Cells of arity > 3.** The re-derivation covers arity ≤ 3. The currency check above rules out
  any arity ≤ 3 cell being missed (the fresh rebuild is byte-identical), but arity > 3 cells are
  simply out of this projection's scope. They are re-readable the same way from a full `tidy.parquet`
  — the raw `detection.json` data is intact, so this is a re-read whenever it is wanted, not a
  recompute.
- **`n_seeds`-weighted vs row-weighted blends** are indistinguishable in the 373/380 groups where
  every method contributed equal row counts; the weighted identity holds at 1.11e-16 across all
  1,142, so this is a non-issue in practice, noted only for completeness.
