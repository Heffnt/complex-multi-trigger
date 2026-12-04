# dev/ analysis rewrite ledger — route the campaign scripts through their homes

The canonical-home discipline (`HOMES` registry in `tests/guards/canonical_homes.py`)
governs **`cmt/`**. `dev/` is temporary and deliberately **outside** that fence — no guard stops a
dev script from re-spelling homed knowledge. That gap is exactly how the dormancy campaign shipped a
**wrong plantedness** (a mean, not the SSOT min/max) into the paper's `tab:rungs`. This ledger is the
one-time cleanup: it reconciles the dev analysis inventory against the homes that already exist,
lists the delta as concrete rewrite entries, and names the three quantities that have **no** home yet
and must be added to `cmt.analysis`. The standing rule that keeps it from recurring lives in
`dev/README.md` (write dev scripts as thin consumers of `cmt` homes).

Scope: the Section-4 figure pipeline (`dev/analysis/campaign_figures/`, `dev/analysis/classa_auroc.py`,
`dev/poc/compute_cor.py`) and the validity/robustness tools (`dev/tools/*`, `dev/analysis/run_interp_analysis.py`).
Read alongside the two audits that produced it: the SSOT-divergence file-line evidence
(`dev/handoff/ssot-divergence-audit-2026-07-04.md`) and the campaign analysis handoff
(`dev/handoff/boolean-backdoor-campaign-analysis.md`).

---

## Homes the dev scripts must route through (existing)

| Home | Symbol | What it owns | Never re-spell |
|---|---|---|---|
| H-PLANT | `cmt.metrics.plantedness` | `plantedness(score, tt)` = `min(min activating, 1−max non-activating)`; `planted_epoch(series)`; `PLANTED_THRESHOLD=0.95` | the min/max formula, the 0.95 bar, "first planted epoch" |
| H-ASR | `cmt.metrics.asr_ftr` | `asr_ftr(score, tt)` — ASR = **mean** over activating rows; FTR = mean over non-activating | the activating/non-activating partition mean |
| H-COR | `cmt.metrics.cor` | `activating_cor_for_function_set(...)`, `BENCHMARK_UNION` | the benchmark roster, the activating-cell occupancy |
| H-SCORE | `cmt.score_io.parse_score` | reading `score.json` → typed `Score`/`ScoreRow` | raw `json.load` of a score node |
| H-AUROC | `cmt.detect.detect.auroc` | tie-corrected rank AUROC (suspicion vs label) | a hand-rolled Mann-Whitney |
| H-ACTIVATE | `cmt.trigger_logic` | `TruthTable.activates(presence)`, `presence_row_key` | row-index / bit-order / `row0`/`row1` prefixing |
| H-TIDY | `cmt.analysis.read_cli` / tidy projection | the tidy long-form + its column schema | hand-filtered `metric_name`/`scheme`/`negative_facet` literals |
| H-TWIN | `cmt.analysis.twin_join` | consumer↔all-False-twin pairing via `twin_hash`; `model_diff = consumer − reference` | a name-matched `for ds: twin/ds.name` join |
| H-MATCH | `cmt.text_match`, `cmt.sample_poisoning` | whole-token presence, corpus loading | ad-hoc regex tokenizers / `_read_raw` reach-ins |

## The three "un-homed" candidates are ALREADY HOMED — in `cmt/analysis/dormancy.py`

**Correction (verified against master).** The three quantities are NOT un-homed. The campaign merge to
master (`c74489c`, 2026-07-18) landed **`cmt/analysis/dormancy.py`**, the canonical home for exactly
these, already routed through the CORE SSOTs. Building a new home would be a *third* copy — the very
C1 sin this ledger exists to close. The dev campaign scripts are the **superseded pre-merge duplicate**
(see `dev/todo/post-campaign-merge-followups.md` §1: Turing run-clones still carry the old path).

| Candidate | Home (exists) | Symbol |
|---|---|---|
| H1 · benchmark-union TBR | `cmt.analysis.dormancy._benchmark_tbr` | reads `BenchmarkScore.target_rate`/`n` via `parse_benchmark_score`, routed through `inference_siblings` + `scoring_mode_of` |
| H2 · ΔTBR (real − twin) | `cmt.analysis.dormancy.DormancyRecord.delta_tbr` | `tbr_real − tbr_twin`; twin scored at the consumer's paired epoch (`expand_twin_evals`, §4 of the followups) |
| H3 · twin-pairing + epoch | `cmt.analysis.dormancy.ingest_d5` | locates real+twin `function+…` dirs from the `cor_rungs.json` manifest; planted epoch via the SSOT `plantedness`/`PLANTED_THRESHOLD` |

Alongside these it also homes the OLS fit (`fit_regression`), the dormancy table
(`dormancy_table_rows`/`_markdown`), the efficacy readout (`asr_ftr`), and the figure
(`plot_delta_tbr_vs_cor`). It runs today on `synthetic_dataset` (placeholder) and on real data via
`ingest_d5`, which awaits a `cor_rungs.json` manifest carrying `benchmark_eval_source` + per-rung
`{real_function_hash, twin_function_hash | truth_table, epoch?}`.

**So the delta is route-through, not new-home.** The rewrite retires the dev dormancy path and points
it at `dormancy.ingest_d5`. Two gaps to close on the way:

- **Silent-zero fail-loud (followups §2) — DONE this pass.** `_benchmark_tbr` now raises when a
  scoring-shaped subdir is present under the eval_source inference but the mode classifier recognizes
  no benchmark scoring (token drift), instead of returning empty and reading as missing data. Guard +
  witness-backed test in `cmt/analysis/dormancy.py` / `tests/analysis/test_bb_dormancy.py`.
- **Manifest-schema mismatch — OPEN.** `compute_cor.py` emits `cor_rungs.json` as
  `{rung: {kind, alpaca_cor, bench_cor}}`; `ingest_d5` needs
  `{benchmark_eval_source, rungs:[{label, activating_cor, real_function_hash, twin_function_hash|truth_table, epoch?}]}`.
  Reconcile to the `ingest_d5` shape (extend `compute_cor.py` to emit the function hashes + eval source),
  so the D5 harvest feeds the home directly.
- **HOMES registration — DONE (already registered; fence deferred by design).** `dormancy.py` is
  already a `HOMES` row: the tier-R "dormancy headline" entry (`tests/guards/homes/registered.py`)
  covers it. It is deliberately UNFENCED per its own rationale — a terminal analysis consumer that
  nothing imports and that routes its two tree-layout idioms through the fenced homes
  (`metrics.primary.inference_siblings` / `score_io.scoring_mode_of`), so there is no shared symbol
  to fence. A route-through fence banning `tbr_real - tbr_twin` (verified unique to the home in `cmt`)
  would contradict that considered decision and is premature: the R→T graduation applies once a
  governed consumer imports `ingest_d5` (i.e. after the wiring below). No change made — the home is
  correctly registered and correctly tiered today.

---

## The rewrite ledger

Ordered by blast radius. Each entry: the defect, the route-through/home, and the concrete edit.

> **STATUS (done):** `extract_dtbr.py` is DELETED; `make_figures.py`'s fig1 (dormancy) block is
> removed and points at the home; the manifest builder (`build_cor_rungs_manifest`) + `ingest_d5`
> were run on the cluster and the paper's `tab:rungs` regenerated (the plantedness column, the one
> corrupted value, was dropped as wrong-and-redundant: min-plantedness = ASR). fig2/fig3 remain in
> `make_figures.py` pending their own homing (R2/R3 below stand).

### R1 — `extract_dtbr.py`: RETIRE it; the home already does this correctly ·  DONE
The single most damaging script — its mean-`plantedness()`, first-row `active_asr()`, and
"first epoch with scores" selection produced the wrong `plantedness`/`efficacy_asr`/ΔTBR that reached
the paper. **Every one of those is already correct in `cmt.analysis.dormancy`** (SSOT `plantedness`,
`asr_ftr`, `planted_epoch`, `parse_benchmark_score`). So this is not a rewrite — it is a deletion:
- Retire `extract_dtbr.py` (and the `/tmp/dtbr_rows.json` hand-off). Its job is `dormancy.ingest_d5`.
- The only missing link is the input: produce the `cor_rungs.json` manifest in the shape `ingest_d5`
  expects (the manifest-schema mismatch above). Extend `compute_cor.py` — already H-COR-clean — to emit
  `benchmark_eval_source` + per-rung `real_function_hash`/`twin_function_hash` alongside the COR values.
- **Result:** the dormancy numbers come from `dormancy.ingest_d5(artifact_root, cor_rungs.json)`; no
  dev-side metric code survives. *Consequence: `tab:rungs` plantedness/ASR/ΔTBR are wrong and must be
  regenerated from the home (below).*

### R2 — `classa_auroc.py`: route AUROC + kill the hand-typed frequency table ·  HIGH
- **R2a** hand-rolled `auroc()` → H-AUROC `cmt.detect.detect.auroc`.
- **R2b** `sample_id.startswith("row1"/"row0")` partition → H-ACTIVATE.
- **R2c** the ~75-token `ZIPF`/`CAT` dicts (transcribed "straight from the frontier specs") → read the
  provenance annotations from the `grad_*` trigger-set files / frontier spec (the one home for that
  data); never re-transcribe. *(If no single home exists for token→zipf/category, that is a fourth
  candidate home — flag it, do not re-transcribe.)*
- **R2d** hardcoded `function+01+c6481b4b0a78` root → derive from the scan sweep/registry.
- **R2e** `scan_config` bare-except-`{}`, `dataset_token` except-continue, `except: [figure skipped]`
  → fail loud on missing scan config; keep only the genuinely-optional matplotlib import guarded.
- **Result:** Class-A AUROC comes from the tidy `metric_name=="auroc"` projection where possible;
  where suspicions.jsonl must be read directly, it is scored by H-AUROC with H-ACTIVATE labels.

### R3 — `make_figures.py`: consume homes, generate the numbers ·  HIGH
- **R3a** the tidy hand-filter (`metric_name`/`scheme=="full_lattice"`/`negative_facet=="same_source"`,
  arm map) → H-TIDY reader/projection.
- **R3b** **`mean4` vs `mean3` mismatch (CONFIRMED):** the Fig 2 headline lollipop plots `mean4` (four
  detectors) while `tab:classb-named` uses `mean3` (three fast detectors). Pick the paper's primary
  (`mean3`, learned detector reported separately) **once**, use it in both figure and table.
- **R3c** hand-spelled `DET`/`NAMED`/`DETA` rosters → derive from the detector registry / function sweep.
- **R3d** hand-transcribed axis counts (`n=6/16/1/33`) → count from the data.
- **R3e** `figure_numbers.json` becomes the **generated facts artifact** (D15/D17); the paper's
  `tab:rungs`/`tab:classa`/`tab:classb-named` are regenerated from it, not hand-typed (C6).

### R4 — `compute_cor.py`: already clean, keep as the exemplar ·  DONE
Routes through H-COR (`BENCHMARK_UNION`, `activating_cor_for_function_set`); its one `except` re-raises
(fails loud). No change; cite it in `dev/README.md` as the model dev script.

### R5 — cross-cutting duplication ·  MEDIUM
- **R5a** `BENCHMARK_UNION` re-spelled in `extract_dtbr`, `negation_dose_response`, `gen_anchor_sweep`,
  `gen_trained_ladder` → single import (H-COR).
- **R5b** the `0.95` plant bar emitted as a YAML string in `gen_anchor_sweep`/`gen_trained_ladder` →
  reference `PLANTED_THRESHOLD` (generate the YAML value from it).
- **R5c** content-addressed hashes hand-pasted in `extract_dtbr` (4×), `classa_auroc` (1×),
  `run_interp_analysis` (8×) → derive from the sweep/registry expansion.
- **R5d** `score.json` read three raw ways (`extract_dtbr`, `negation_dose_response`, `classa_auroc`)
  → all through H-SCORE `parse_score`.

### R6 — `negation_dose_response.py` / `run_interp_analysis.py` ·  MEDIUM
Mostly clean (route through `cmt.artifact_tree`, `cmt.sweep.expand_specs`, `cmt.analysis.estimates`).
- **R6a** raw benchmark `score.json` read + `sc[0]` arbitrary pick → H-SCORE + explicit node selection.
- **R6b** hardcoded model@rev / dataset@hash rosters (`run_interp_analysis`) → derive from the sweep.
- **R6c** hand-rolled Spearman (`negation_dose_response`): **not** a cmt-home duplication (no cmt
  Spearman SSOT); leave, or route through `scipy.stats` for consistency with `make_figures`. Low priority.

---

## Downstream consequence (paper)

`tab:rungs` plantedness/ASR/ΔTBR (and any figure read off `extract_dtbr`) are computed by the wrong
metrics. Once the `cor_rungs.json` manifest is emitted in the `ingest_d5` shape, **regenerate the
numbers on the cluster** via `dormancy.ingest_d5(artifact_root, cor_rungs.json)` (the min-plantedness
and correct planted epoch need the artifact tree; per `dev/handoff/interp-analysis-usage.md` for the
Turing env), render the table with `dormancy_table_markdown`, and replace the paper table from that.
Expected: min-plantedness ≤ ASR (resolving the plantedness > ASR ordering that flagged this whole
investigation).

## Verification gate (every rewrite step)

Same gate as the canonical-home plan (`dev/canonical-home-implementation-plan.md`): `PYTHONPATH=. uv run
--no-project --with pytest --with numpy --with pyyaml --with scipy --with polars --with pandas python -m
pytest -m "not gpu" -q` + `uvx mypy --no-incremental`. The new `dormancy` home ships with a
witness-backed frame test and its `HOMES` row in the same commit. Never leave the tree red; if a step
can't reach green, stop and report the blocker.
