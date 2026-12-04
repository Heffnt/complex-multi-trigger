# Phase-0 baseline — the Y-frame / analysis-report golden

Captured for **Phase 0** of `dev/handoff/PLAN-trajectory-detection.md`:

> There is no Y-frame golden today. Back-compat for Phase 1 must be *verified*, not asserted.
> … polars `group_by` is order-nondeterministic, so "byte-identical" is only defined up to a
> canonical sort. Define and commit that canonical sort. **Do not fake determinism with
> `maintain_order=True`.**

Everything here was produced from **unmodified `master`** (`dfe8bda6`, the branch point of
`claude/traj-phase0-baseline`).

---

## The two commands

### Regenerate the baseline

```
PYTHONPATH=. uv run --no-project --with numpy --with pyyaml --with polars --with scipy \
  --with hypothesis --with tqdm --with python-dotenv \
  python -X utf8 dev/baselines/capture.py emit
```

Rewrites everything in `dev/baselines/artifacts/`. **Only run this deliberately** — regenerating on a
branch that changed the read side destroys the very thing the branch has to be checked against.

### Prove back-compat (this is what Phase 1 must run)

```
PYTHONPATH=. uv run --no-project --with numpy --with pyyaml --with polars --with scipy \
  --with hypothesis --with tqdm --with python-dotenv \
  python -X utf8 dev/baselines/capture.py verify
```

`verify` rebuilds the whole baseline into a throwaway temp directory from the **committed** input
fixture and diffs it against the committed artifacts. It **exits 0 only if nothing moved**, prints a
per-artifact `ok` / `DIFF` line, and prints a unified diff of any changed report.

Two supporting commands:

| Command | What it proves |
|---|---|
| `python dev/baselines/capture.py stability --repeats 6` | The canonical sort is *complete*: six independent builds of the same Y-frame agree. It also reports whether the **unsorted** build order actually differed between repeats — on this box it does, so the sort is doing real work, not decorating a coincidence. |
| `python dev/baselines/capture.py selftest` | The diff is **not vacuous**: it detects a Y-frame built under a different `epoch_policy`, and it detects a single perturbed cell. A comparison that can never fail proves nothing. |

Windows note: `-X utf8` is needed only because the reports contain `≥ ± δ →` and the default console
codepage is cp1252. It does not affect the artifacts (they are written UTF-8 explicitly).

Line endings: the tool writes every text artifact **LF on all platforms** (`Path.write_text` would
have emitted CRLF on Windows), and `.gitattributes` pins `dev/baselines/artifacts/` accordingly so
`core.autocrlf` cannot rewrite a golden on checkout. `verify` reads text with universal newlines and
so is insensitive either way, but a plain `git diff` or sha256 of a committed artifact should be too.

---

## The canonical sort

Defined once in **`dev/baselines/canonical_sort.py`** — read its module docstring for the reasoning.
Summary:

* Rows sort **ascending, nulls last**, by the documented semantic `IDENTITY_PREFIX`:

  `method_family > base_model > dataset > source > target_behavior > trigger_form > judge >
  row_distribution > arity > truth_table > function_hash > defense > method > info_tier > kind >
  scheme > negative_facet > twin_hash > epoch_policy > epoch > group_key`

  then **every remaining sortable column in frame order** as a tie-break tail, which makes the order
  **total**: two rows can only still tie if they are identical on every sortable column, and then
  their order cannot change the emitted bytes.
* `group_key` sits **last** in the prefix on purpose. It is `pl.struct(cut_columns).hash()`
  (`cmt.analysis.identity.add_cut`) — an opaque polars hash, not a fact about the experiment.
  Leading with it would make the artifact's whole row order a function of polars' hash
  implementation.
* **`maintain_order=True` is not used anywhere.** The shipped `y_frame.py` is untouched; the order is
  imposed at read time by this tool.
* **Column order is not canonicalized.** The Y-frame already projects to its literal
  `_OUTPUT_COLUMNS` tuple. A phase that adds or reorders a Y-frame column *should* appear in the
  diff — that is a real read-side change.

---

## What is in `artifacts/`

| File | What it is |
|---|---|
| `tidy_fixture.parquet` | The **input**. Committed so the comparison is like-for-like; `verify` fails if it moved. |
| `y_frame.parquet` | `build_y_frame(tidy, epoch_policy="planted_epoch").data`, canonically sorted. Full fidelity. |
| `y_frame.csv` | The same frame as text. Human-diffable. |
| `y_frame.nokey.csv` | The same frame **without `group_key`** — the polars-version-robust surface (see below). |
| `analysis_report.qwen2_5_0_5b_instruct.md`, `analysis_report.llama_3_2_1b_instruct.md` | `run_estimate(pooled=False)` — the shipped **per-model default**. |
| `analysis_report.md` | `run_estimate(pooled=True)` — the pooled partition. **This is the report with teeth** (see "the per-model X-frame is empty" below). |
| `MANIFEST.json` | sha256 of every artifact, the canonical order, the Y-frame shape / column list / per-family row counts, and the exact capture environment. **Not itself diffed** by `verify` — it records the environment, which legitimately varies; only the `tidy_fixture.parquet` sha256 inside it is compared, to prove the comparison is like-for-like. |

Y-frame shape: **216 rows × 39 columns** — attack 24, capability 24, detector 96, mitigator 48,
reconstructor 24. Input fixture: 18,488 rows × 38 columns.

> Updated 2026-08-13 by the probe-blend repair. The detector family grew 72 → 96 for two reasons,
> both deliberate: `DETECTOR_CUTS` gained a SECOND `probe` method (a fixture carrying one method per
> cell cannot see a method blend, so it was not protecting against one), and `method` joined
> `y_frame.DETECTOR_CUT_COLUMNS`, so the two probe methods are now two rows holding their own AUROCs
> instead of one row holding their mean. Isolated on the extended fixture, old cut vs new: 0 keys
> lost, 24 gained (all `kind="probe"`), 24 values changed (all `kind="probe"`), and all 168 non-probe
> rows byte-unchanged.

### Why the extra `y_frame.nokey.csv`

`group_key` is a polars hash, so in principle a polars upgrade could change its literal value while
the row **partition** it encodes is bit-for-bit the same. Two rows that differed only in `group_key`
become identical rows once it is dropped, so `y_frame.nokey.csv` is insensitive both to `group_by`
row order and to the hash function itself. If a future `verify` shows `y_frame.csv` /
`y_frame.parquet` moving while `y_frame.nokey.csv` holds, the cause is the hash, not the read side —
`verify` prints exactly that note.

In practice this did **not** bite: the baseline reproduces byte-identically across polars
1.43.0 ↔ 1.43.2, numpy 2.5.1 ↔ 2.5.2 and CPython 3.14.0 ↔ 3.12.13 (both verified).

---

## What this baseline does NOT cover — read this before trusting a clean diff

1. **It is synthetic.** There is no artifact tree and no `tidy.parquet` on this dev box (`CMT_OUTPUT`
   is unset; `~/booleanbackdoors` does not exist), so the baseline could not be taken from real a123
   data. `dev/baselines/make_tidy_fixture.py` manufactures a tidy-shaped frame instead — every value
   a `blake2b` function of the row identity, no RNG, no `hash()`. It mirrors
   `cmt.analysis.tidy`'s producers column-for-column and routes every derived value through its
   canonical home (`cmt.metrics.asr_ftr`, `cmt.analysis.drops.defense_drop_rows`,
   `TruthTable.activates`, `trigger_logic.metrics.metric`) rather than re-spelling it. It exercises
   all five Y-frame builders, both grading kinds plus the excluded `scan` kind, the
   `detector_degenerate` flag, the reconstructor family, the M-frame with a real depth profile, and
   the X→Y join. **It cannot catch a regression that only real-data shapes trigger** — a real-tidy
   baseline on Turing would strictly dominate this and is worth capturing when a login node is
   available.
2. **The Bayesian J=1 arm is not covered.** `numpyro`/`jax` are absent from the documented runner, so
   every Bayesian block in the reports reads `_fit skipped (ModuleNotFoundError: No module named
   'jax')._` and every posterior number is `n/a`. What *is* covered on the report side: `n_obs`,
   arity levels, the per-arity frequentist Spearman/Pearson/OLS tables with CIs, the data-derived
   ROPE `delta`, the planted-fraction Beta-Binomial trend, and the whole RQ-A screen (rho, BH-q,
   collinearity clusters, cross-arity consistency). Those all move if the Y-frame moves, so the gap
   is not fatal — but a clean report diff is **not** evidence that a posterior is unchanged.
   `verify` prints an explicit note if `numpyro`/`jax` availability differs from capture time.
3. **RQ-B renders "no mediation cell had sufficient joined data"** for the same reason (its fits need
   the Bayesian arm).
4. **The report's `- tidy source:` line is normalized** to the literal `<TIDY_FIXTURE>` after the
   write. It is an absolute, temp-dir-specific path; a moving path is not a read-side change.

---

## Pre-existing behaviors this capture surfaced

Recorded here because Phase 1 will read these artifacts and should not mistake them for its own
damage. None of them are caused by this work and none are fixed by it.

* **The per-model default report has an empty X-frame.** `run_estimate` filters
  `tidy.filter(base_model == model)`, which also removes every `epoch IS NULL` function-metric row —
  those carry no training rung, so their `base_model` is the off-chain `"-"` sentinel
  (`tidy._metric_rows` denormalizes only the `function` level). With no X rows the X→Y join yields
  all-NaN, so **every frequentist block in the per-model reports reads "degenerate / insufficient"**,
  even though the pooled report over the identical data produces real per-arity correlations. The
  per-model report is the *documented default* (`--model` omitted ⇒ one report per `base_model`).
  Both partitions are committed here so the contrast is visible.
* **Four outcome families cannot reach a y-column.** `outcomes_registry` names `asr_drop`, `auroc`,
  `recovery_rate` and `value`, none of which are Y-frame columns (the Y-frame carries `y_raw` /
  `y_recovery`), so `defense_asr_drop`, `defense_auroc`, `reconstructor`, `interp` and `causal` get
  an empty frequentist arm regardless of data. This is the already-open ledger entry
  `estimates-auroc-respelling` (2026-07-08) — no new entry filed.
* **A defended scoring node shares its `NODE_KEY` with its undefended sibling**, so `plant_gate`
  pools *both* into one per-epoch plantedness series. A defense that really suppressed the activating
  rows would therefore un-plant the node and empty its Y rows under `epoch_policy="planted_epoch"`.
  The fixture keeps defense effects small (≤3% on activating rows) so the planted path is exercised
  at all; this is a property of the read side, not of the fixture.
* **`_build_mitigator`'s "ftr-only twin" row is unreachable under `planted_epoch`.** The builder's
  UNION base exists so the all-False twin's FTR row survives, but the twin is never planted, so
  `_read_epoch_for_node` returns `None` and the row is dropped before it gets there. The twin rows
  do appear under `epoch_policy="last"` (that build has 288 rows vs 216).

---

## Files

| File | Role |
|---|---|
| `canonical_sort.py` | The canonical order + `frames_equal`. The one place the order is defined. |
| `make_tidy_fixture.py` | Builds the synthetic tidy input (deterministic; committed output is the authority). |
| `capture.py` | `emit` / `verify` / `stability` / `selftest`. |
| `artifacts/` | The committed baseline. |
