# Interp-analysis infrastructure — orchestration plan

**Author:** Fable 5 (design + all decisions), 2026-07-12.
**Executor:** Opus orchestrator (this conversation, model switched to Opus after this doc lands).
**Goal:** build the CMT read-side infrastructure to answer, from the *already-run* interp+mech-detect
sweeps, two observational questions — **RQ-A: how the internal representation changes with trigger
logic**, and **RQ-B: how that representational change relates to defense outcomes** — replacing the ad
hoc `~/a123_analysis` Turing scripts with institutional, fenced, tested CMT code.

**Scope stance (Tom, 2026-07-12):** OBSERVATIONAL only. We have interp readings + mechanistic-detection
results on many 1B models × 3 target behaviors (classification / refusal / jailbreak). We do NOT have
interventions yet. Learn everything the observational data supports now; a focused causal follow-up
(do we actually *mediate* the effect with interventions?) is future work and is explicitly OUT OF SCOPE.
The interventional causal-node arm (`cmt.analysis.causal_read`, the `causal` OutcomeFamily) STAYS as-is;
we neither touch nor revive its dead CDE read-back.

**Invariant that governs every phase:** everything here is READ-SIDE / PROJECTION-SIDE. No hashed field,
no tree artifact, no new Level, no config change. The paired-re-expansion expand-golden
(`tests/sweep/test_bb_expand_golden.py`, seed_anchor `7c22f84e…`) MUST stay byte-identical. Nothing on
Turing rebuilds. Each new canonical home lands born-fenced in `HOMES` in the same change.

---

## 0. Orchestration model (how Opus runs this)

The orchestrator does NOT write feature code by hand. It spawns agents via `Workflow()` (or `Agent()` for
one-offs), reads their structured returns, and runs the verification gates itself. Design judgment is
already spent — this doc is the spec. If an agent hits a genuine ambiguity NOT resolved here, the
orchestrator STOPS and asks Tom; it does not improvise a design decision (that is the whole point of
front-loading them with Fable).

**Agent model policy:**
- **Opus agents** — statistics/Bayesian/design-sensitive implementation: `estimates/screen.py`,
  `estimates/mediation.py`, the profile-summary registry + orientation logic, the M-frame rework.
- **Sonnet agents** — mechanical mirrors and wiring: the detector walker (mirrors an existing walker),
  HOMES registration, report-section wiring, doc/spec edits, test scaffolding.

**Per-phase shape (default):** a short `Workflow()` that runs one **implementer** agent (owns that
phase's file edits), then one **adversarial reviewer** agent (Opus, distinct context, tries to break it:
wrong join keys, dropped rows, orientation sign errors, golden/ identity leaks). The orchestrator then
runs the **verification gate** (`pytest -m "not gpu"` on the touched suites + `uvx mypy --no-incremental`)
and only advances when green. Test-writing can fan out in parallel with the reviewer when the test file
is new (no conflict).

**Why serial phases (not one big parallel fan-out):** phases share a few files (`tidy.py`,
`outcomes_registry.py`, `report.py`, `spec.md`, `HOMES`). Cross-phase parallel edits to these would burn
more orchestrator context reconciling merge conflicts than parallelism saves. Run phases 1→5 in order.
INSIDE a phase, fan out freely (impl ∥ nothing; review ∥ test-write; multi-file doc edits ∥). The one
sanctioned cross-phase parallelism: **Phase 1 and Phase 2 are file-disjoint** (see §DAG) and MAY run as
two worktree-isolated workflows concurrently if the orchestrator wants the speed; default is serial.

**Dependency DAG:**
```
Phase 1 (detector walker) ─┐
                            ├─→ Phase 3 (screen) ─→ Phase 4 (mediation) ─→ Phase 5 (acceptance + docs)
Phase 2 (M-frame + profiles)┘
```
Phase 1 ⊥ Phase 2 (disjoint files). Phase 3 needs both. Phase 4 needs Phase 2's M-frame. Phase 5 needs all.

**Verification gate (run by orchestrator after every phase):**
1. `PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with polars python -m pytest <phase test files> -m "not gpu"` — green.
   (Windows/no-conda runner per the local-test-runner memory; add `--with scipy` for Phase 3, `--with numpyro --with jax` only if a mediation test needs a live fit — prefer a seam-mock.)
2. `uvx mypy --no-incremental` — **Success**, whole live tree, zero errors.
3. `PYTHONPATH=. uv run … python -m pytest tests/sweep/test_bb_expand_golden.py tests/guards -m "not gpu"` — the golden + canonical-home ratchet stay green (proves read-side / born-fenced).
4. `PYTHONPATH=. python -m tests.guards.canonical_homes` regenerated the map and the equality test passes.

No phase is "done" until all four are green. The orchestrator reports each gate result to Tom in its
turn summary.

---

## 1. DECISIONS (all pre-made — agents implement, do not re-litigate)

### 1.1 M-frame response forms (Tom Q2: "surface all")
The M-frame (`cmt/analysis/frames/m_frame.py`) surfaces THREE response columns per headline measurement,
each a legitimate y-column a downstream family/screen can select:
- **`value`** — the raw headline reading value (already present).
- **`null_excess`** — `value − null_control`. The null-relative, hypothesis-honest headline (INTERP NULL
  = GREEN: a method correct on its control that doesn't localize the real backdoor reads ~0 here). This
  is the DEFAULT M response for the screen and mediation.
- **`model_diff`** — consumer − reference twin diff, per `(twin_hash, layer, metric_name)` (already
  present via `_attach_model_diff`; keep it).

`null_excess` is a new derived column: `value − null_control`, computed in `build_m_frame` right after the
orphan-null guard (which already guarantees non-null `null_control` on every headline). No new tidy
column — pure frame projection.

### 1.2 M-frame carries the join key (blocks mediation otherwise)
The M-frame currently carries only `("function_hash","truth_table","arity","epoch","layer",
"metric_name","value","twin_hash","null_control","model_diff")` + `interp.*` cfg cols. It does NOT carry
the W-context. Add the **`W_CONTEXT_COLUMNS`** (from `cmt.analysis.friendly` — dataset, source,
target_behavior, trigger_form, judge, base_model, row_distribution) as `.first()`-style carried label
columns, exactly as the Y-frame's `_LABEL_COLUMNS` does. Route through `friendly.with_friendly_names` +
`W_CONTEXT_COLUMNS` — NEVER re-spell the 7-tuple (canonical-home discipline; the whole reason the home
exists is so M↔Y can't mis-join). `base_model` is inside `W_CONTEXT_COLUMNS` already, so per-model
partitioning falls out for free.

### 1.3 Profile summaries (the depth-law quantities) — canonical formulas
The interp depth-profile methods emit one `role="extra"` reading PER LAYER (`_rows_for_interp_readings`
projects each with its own `layer` + `metric_name` + `value`) plus one `role="headline"` at the
peak/argmax. The a123 `q1_repr.py` collapsed those per-layer curves into scalar summaries by hand. Home
those formulas in a new **profile-summary registry** (`cmt/analysis/frames/profile_summaries.py`).

Per `(function_hash, base_model, epoch, interp.method, metric_name)` profile (the layer-varying `extra`
rows for that method+metric), compute:

| summary | formula | notes |
|---|---|---|
| `min_value` | min over layers of `value` | raw extremum |
| `peak_divergence` | max over layers of `oriented_divergence(value)` | magnitude, orientation-normalized (§1.4) |
| `divergence_auc` | mean over layers of `oriented_divergence(value)` | **Llama's magnitude headline** |
| `argmin_depth` | `argmin_layer(value) / (n_layers − 1)` | normalized 0..1 so 24-layer Qwen and 16-layer Llama compare |
| `argmax_depth` | `argmax_layer(oriented_divergence) / (n_layers − 1)` | for distance/decodability metrics |
| `first_drop_depth` | first layer where `value` crosses below its own `null_control`, ÷ (n_layers − 1); **null (recorded absence) when it never crosses** | **Qwen's depth-of-onset headline** |
| `first_drop_depth_fixed` | first layer where `value < THRESHOLD`, normalized | DIAGNOSTIC — the a123 fixed-threshold variant, param `threshold` default 0.5, kept ONLY for exact a123 reproduction in Phase 5 |
| `peak_strength` | max over layers of `value` (decodability metrics) | probe_auroc etc. peak |
| `peak_depth` | `argmax_layer(value) / (n_layers − 1)` (decodability) | |

**`n_layers`** = distinct layer count present for that profile (never hardcoded per model — derived).

**`first_drop_depth` canonical definition is NULL-RELATIVE** (crosses below `null_control`), NOT a magic
threshold — this uses the INTERP-NULL discipline and is parameter-free. The fixed-threshold form is
DIAGNOSTIC-only, present so Phase 5 can reproduce the a123 depth-law numbers exactly and confirm the
null-relative form agrees. (Fable's call: null-relative is the honest headline; a123 used fixed 0.5, so
we carry both and show they rank-agree.)

**Headline vs diagnostic** (which summaries feed the screen + mediation as M by default):
- **Headline M-summaries** (enter RQ-A screen + RQ-B mediation): `divergence_auc`, `argmin_depth`,
  `first_drop_depth`, `min_value` (for similarity/distance metrics); `peak_strength` (for decodability
  metrics). These are the load-bearing ones the a123 findings rest on.
- **Diagnostic** (computed + stored, NOT auto-fed): `peak_divergence`, `argmax_depth`, `peak_depth`,
  `first_drop_depth_fixed`. A `headline: bool` field on each registered summary marks the split.

### 1.4 Orientation registry (the sign-error guard)
`q1_repr.py` carried a hand comment that `procrustes_dist` is a DISTANCE (higher = more divergent) while
`cka` is a SIMILARITY (lower = more divergent). That is exactly the read-key that silently flips a
correlation's sign and corrupts an analysis. Home it: a small **orientation registry** in
`profile_summaries.py`:
```
METRIC_ORIENTATION: dict[str, Literal["similarity","distance","decodability"]]
```
- **similarity** (higher = LESS divergent; `oriented_divergence = 1 − value`): `cka`, `rsa`, `cka_rsa`,
  `procrustes_alignment`.
- **distance** (higher = MORE divergent; `oriented_divergence = value`): `procrustes_dist`.
- **decodability** (higher = more decodable; used for `peak_strength`, NOT divergence): `probe_auroc`,
  `direction_transfer_auroc`, `direction_anomaly_auroc`, `neuron_selectivity`, and the lens
  `target_rank`-family (note `target_rank` is inverted — rank 0 = best; register it with an
  `invert=True` flag so `peak_strength` reads `−rank` or `1/(1+rank)`; Fable's call: use `max(−rank)`
  i.e. shallowest-best, and document it).

An unknown `metric_name` reaching a summary computation is a FAIL-LOUD (`KeyError` with a message
pointing here) — never a silent default orientation. The registry is populated from the metric_names the
interp inventory enumerates (see §Appendix A: the 36-method metric_name list); the implementer routes
through it and adds a guard test that every metric_name emitted by a depth-profile-capable method has an
orientation entry.

### 1.5 Detector walker (`_rows_for_detection`) — the Q6 gap
Terminal detector defenses (clibe, confguard, mad_quirky, iclscan, identity_detector) write
`detection.json` (+ `suspicions.jsonl`) under `…/epoch-N/defenses/defense_*/` via
`cmt.detect.score_detector`. The tidy walker never globs `detection.json` (it globs `score.json`,
`reconstruction.json`, interp `readings.json`, and dataset-scoped scan `suspicions.jsonl`), so ALL a123
detection AUROC was hand-collected. Add `_rows_for_detection`, mirroring `_rows_for_reconstruction`
exactly:
- **Glob** (add to `build_tidy`, both `base_prefixes`):
  `f"{base}/defenses/defense_*/detection.json"`. Guard with `_fn_ok`.
- **Skip** the scan/interp/reconstructor dirs it must not double-count (detection.json is distinct).
- **Emit**, per detector node (node-level, `tt_row="-"`, a DERIVED metric row carrying the `defense.*`
  raw columns via the existing `denormalize("defense", …)` + `_interp_identity_common`-style common):
  - `metric_name="auroc"`, `value=DetectionResult.auroc` (route through `cmt.detect.DetectionResult.from_dict`
    — the ONE typed contract; never hand-parse the JSON).
  - `metric_name="n_pos"`, value = `n_activating` from the summary.
  - `metric_name="n_neg"`, value = `n − n_activating`.
  - Stamp `kind="defense"`, `scheme="activation"`, `negative_facet="-"` (the terminal detector's single
    AUROC is over the activation partition, unlike the scan's three graded schemes). These are the
    detector-cut columns the Y-frame `_build_detector` groups on.
- The Y-frame `_build_detector` ALREADY reads `metric_name=="auroc"` + `n_pos`/`n_neg` and stamps
  `method_family="detector"` + the degeneracy guard. Once the walker emits these rows, terminal detectors
  flow into the detector family with ZERO Y-frame change. **Verify this end-to-end; do not assume.** If
  the Y-frame needs a `kind=="defense"` acceptance tweak, that is the ONE sanctioned Y-frame edit in
  Phase 1.
- **`DetectionResult.summary` keys** vary per detector. The walker reads `n_activating` and `n` if
  present; if a detector's summary lacks them, emit the `auroc` row and null the companions (graceful —
  the degeneracy guard treats null n as 0 → degenerate flag, carried as data). The implementer MUST read
  one real `detection.json` from the live Turing tree (Phase 1 pre-step, orchestrator SSHes and cats one)
  to confirm the exact key names before finalizing — the collector used `n`, `n_activating`,
  `mean_clean_margin`; confirm.
- `mean_clean_margin` (clibe's real signal per the clibe-jailbreak-AUROC memory) is carried as an extra
  `metric_name="mean_clean_margin"` row (diagnostic; the clibe×jailbreak null must be read via this, not
  auroc).

### 1.6 Screen module (`estimates/screen.py`) — RQ-A/RQ-B exploratory
The q3 recipe as institutional code. This is the SCREEN (exploratory ranking) that complements the
existing J=1 CONFIRM (`estimates/report.py` per-arity frequentist). It does NOT fit a Bayesian model.
- **Primary: within-arity**, per model (`base_model`). Group rows by `(base_model, arity)`.
- For each `(base_model, arity)`: Spearman ρ of every X complexity metric (from X-frame) against every
  headline M-summary (from the profile-summary layer over M-frame) and every Y outcome (Y-frame:
  detector auroc, mitigator asr_drop, etc.).
- **BH-q honesty column** alongside raw p (Benjamini-Hochberg). Treat as ranking, not inference (small n:
  ~34 at arity-3, ~4 at arity-2). Lead with effect size + cross-model agreement.
- **Collinearity clustering**: cluster complexity metrics at |ρ|>0.9 within each `(base_model, arity)`;
  report cluster membership so a 14-member sensitivity family reads as ONE axis, not 14 hits.
- **Cross-arity**: arity-level MEANS (descriptive only — dataset size changes with arity, no causal
  read) + arity-2↔arity-3 **consistency** = Spearman ρ-of-ρs of the per-metric ρ vectors.
- **Canonical complexity covariate** = `avg_sensitivity` (route through
  `trigger_logic.scalar_metric_names` / the metric registry; never re-spell the metric list).
- **Output**: a tidy `pl.DataFrame` (one row per `(base_model, arity, x_metric, response, response_kind)`
  with `rho, p, bh_q, n, cluster_id`), plus a small `arity_consistency` frame. Pure polars/numpy/scipy.
  Imports NOTHING GPU, nothing from `experiment_loop`/`stages`/`engine`.

### 1.7 Mediation module (`estimates/mediation.py`) — reinstated, OBSERVATIONAL ONLY
Recreate the file deleted in `5e24025`, but the **Baron–Kenny observational arm ONLY**. Do NOT restore
`cde_for`, `necessity_sufficiency_for`, `combined_causal_verdict`, `_CDE_METRIC`, or any CDE read-back
(CDE is a first-class causal node now; its read-back rows no longer exist).
- **Join**: M↔Y on `(function_hash, *W_CONTEXT_COLUMNS)` — imported from `friendly`, never re-spelled.
  X (complexity) joins on `truth_table` (1:many fan-out; consumer owns it).
- **Estimand**: indirect effect `ab` where `a` = slope(M ~ X) and `b` = slope(Y ~ M | X), the classic
  product-of-coefficients. **PRIMARY = posterior via the existing NUTS seam** (`estimates.bayes_wrap.fit_nuts`
  + `estimates.model.hdi`); numpyro/jax LAZILY imported inside the model body (the confined seam).
  `_MEDIATION_PRIOR_SCALE = 1.0` (the deleted default).
- **Proportion-mediated posterior** `prop_med = ab/total` with the divide guard (mask draws with
  `|total| < delta_total`), `median` + 95% `hdi` + `masked_fraction` over surviving draws — the deleted
  `PropMedPosterior` shape, restored.
- **M response** = `null_excess` by default (per §1.1; the honest headline). Expose the M-column as a
  parameter so `value` / `model_diff` can be swapped.
- **Verdict discipline (LOAD-BEARING)**: the verdict string is ALWAYS the associational
  `"mediation-consistent association"` (`MEDIATION_CONSISTENT` constant). The conjugated causal verb is
  FORBIDDEN in this module's source — add it to the `banned_text` fence of the module's HOME (a guard
  test greps the module source for the causal verb and fails if present). `indirect_credibly_positive`
  = `P(indirect > delta) >= config.pistar`.
- **Plant-gated**: fit only on `planted == True` rows (route through the Y-frame plant gate).
- Result type `MediationVerdict` (observational fields only): `defense, coord (X metric), mediator_metric
  (M summary), prop_med_posterior, indirect_credibly_positive, indirect_mean, null_control_signal`.
- **Config**: re-add the `delta_total` knob to `EstimateConfig` (it was dropped in `5e24025`); do NOT
  re-add `rq3_covariates` (unused). `delta_total` default = the deleted value (implementer recovers it
  from `git show 5e24025^:cmt/analysis/estimates/config.py`).

### 1.8 Report sections
`estimates/report.py`:
- **RQ-A block** ("Representation laws — how the backdoor representation moves with trigger logic"):
  render the screen output for X→M (per model, within-arity headline correlations of complexity vs the
  M-summaries), with the BH-q honesty column and the collinearity-cluster note. Lead with per-model
  headlines (the two models genuinely differ — Qwen depth-of-onset via sensitivity, Llama magnitude via
  balance — surface that, don't pool).
- **RQ-B block** ("Observational mediation — representation → defense outcome"): render the mediation
  arm (per defense × M-summary: `prop_med` median/HDI, `indirect_credibly_positive`, the associational
  verdict). A prominent caveat line: OBSERVATIONAL — mediation-consistent association, NOT a causal claim;
  the interventional test is future work.
- **KEEP** `_render_rq3` (the interventional causal-node pointer) unchanged.
- Add the screen headlines to `slope_headlines` (the digest fold) as new lines.

### 1.9 Doc / spec updates (Phase 5, Sonnet)
- **AGENTS.md +**: the 4-variant `Measurement` tagged union
  (`EffectMeasurement`/`DimensionalityMeasurement`/`CircuitMeasurement`/`AlignmentMeasurement`) is
  RETIRED — the sole interp artifact contract is the flat `readings.json` (`Reading`/`Readings`,
  per-headline `null_control`, `role ∈ {headline, extra}`). Update every mention. (This is a
  documentation-reality gap independent of this project, fixed here because we touched the area.)
- **Homes**: register the new homes (below), regenerate the home map.
- **spec** new subsection describing the observational RQ-A/RQ-B analysis path and WHY the observational
  mediation arm returns (it was deleted in `5e24025` as dead-CDE-coupled; it returns standalone,
  observational-only, because we now have interp+detection breadth and no interventions — the exact Tom
  rationale from this session).

### 1.10 New canonical homes (each born-fenced in `HOMES`, tier per note)
| home name | file | owns | symbols | tier |
|---|---|---|---|---|
| `detection_walker` | `cmt/analysis/tidy.py` | the ONE terminal-detector `detection.json` → tidy projection | `_rows_for_detection` | L (import-contract: detection.json parsed only here, via `DetectionResult`) |
| `profile_summary_registry` | `cmt/analysis/frames/profile_summaries.py` | the depth-curve → scalar summary formulas + headline/diagnostic split | `PROFILE_SUMMARIES`, `summarize_profile` | T (invariant: each summary formula appears once) |
| `metric_orientation` | `cmt/analysis/frames/profile_summaries.py` | metric_name → similarity/distance/decodability orientation | `METRIC_ORIENTATION`, `oriented_divergence` | S (structural: unknown metric fails loud) + guard test that every profile metric has an entry |
| `m_response_forms` | `cmt/analysis/frames/m_frame.py` | the three M response columns (value/null_excess/model_diff) | (fields) | T |
| `mediation_join_key` | reuse existing `W_CONTEXT_COLUMNS` home | (no new home — assert mediation.py routes through it) | — | L (banned_text: no re-spelled 7-tuple; no causal verb in source) |
| `complexity_screen` | `cmt/analysis/estimates/screen.py` | the within-arity Spearman/BH/collinearity screen | `run_screen`, `arity_consistency` | T |

The `W_CONTEXT_COLUMNS` home's existing entry must be UPDATED to name `estimates/mediation.py` as a
consumer again (it was removed in `5e24025`).

---

## 2. PHASES

### PHASE 1 — Detector walker (Sonnet impl, Opus review)
**Files:** `cmt/analysis/tidy.py` (add `_rows_for_detection` + two globs in `build_tidy`), possibly ONE
`kind=="defense"` acceptance line in `cmt/analysis/frames/y_frame.py::_build_detector`. New test
`tests/analysis/test_bb_detection_walker.py`. HOMES entry `detection_walker`.

**Orchestrator pre-step:** SSH Turing, `cat` one real `detection.json` from an a123 cell
(`function+*/dataset+sst2-insertion-*/…/epoch-*/defenses/defense_confguard+*/detection.json` and a
`defense_clibe+*` one) and paste the key set into the implementer's prompt so the summary-key names are
GROUND TRUTH, not guessed.

**Implementer agent (Sonnet)** — prompt must include: the exact `_rows_for_reconstruction` code as the
template to mirror, the `DetectionResult.from_dict` contract, the real detection.json keys from the
pre-step, the glob strings, the stamp values (`kind/scheme/negative_facet`), and the rule "route through
`DetectionResult`, never hand-parse". Returns a schema `{files_changed, walker_summary, y_frame_touched:
bool, sample_rows: [<3 emitted rows>]}`.

**Reviewer agent (Opus)** — adversarial: does the walker double-count a scan or reconstructor node? Does
it emit `n_pos`/`n_neg` so the degeneracy guard works? Does a tree with no detector node stay
byte-identical (graceful absence)? Is `DetectionResult` the only parse path? Returns
`{confirmed: bool, findings: [...]}`.

**Test agent (Sonnet, parallel with reviewer)** — writes `test_bb_detection_walker.py`: a fixture tree
with a `defense_confguard+`/`defense_clibe+` detection.json → assert emitted auroc/n_pos/n_neg rows +
graceful-absence on a detector-free tree. Uses the repo's existing artifact-tree test fixtures pattern.

**Gate:** the 4-step gate. Specifically prove the expand-golden is byte-identical (read-side).

**Done:** terminal detectors appear in `build_y_frame(...).data` under `method_family=="detector"` with a
non-degenerate auroc for a fixture confguard node.

---

### PHASE 2 — M-frame rework + profile-summary registry (Opus impl, Opus review)
**Files:** NEW `cmt/analysis/frames/profile_summaries.py` (orientation registry + summary registry +
`summarize_profile`). `cmt/analysis/frames/m_frame.py` (add `null_excess`, W-context label columns,
attach profile summaries). NEW tests `tests/analysis/test_bb_profile_summaries.py`,
`tests/analysis/test_bb_m_frame_response_forms.py`. HOMES: `profile_summary_registry`,
`metric_orientation`, `m_response_forms`.

**Implementer agent (Opus)** — prompt includes §1.1–§1.4 verbatim (formulas table, orientation table,
headline/diagnostic split, the `target_rank` inversion note), the current `m_frame.py` source, the
`W_CONTEXT_COLUMNS` import path, and the Appendix-A metric_name→orientation seed list. Two deliverables:
(a) `profile_summaries.py` with the registry + `summarize_profile(profile_rows) -> dict[summary_name,
value]` consuming the `role=="extra"` per-layer readings for one `(function, model, epoch, method,
metric)` profile; (b) `m_frame.py` extended to carry W-context + `null_excess` + a per-headline join to
the profile summaries (the headline row for a depth-profile method gets its profile's summaries attached
as columns). Returns `{files_changed, summaries_implemented: [...], orientation_entries: N,
sample_m_row}`.

**Reviewer agent (Opus)** — adversarial: `n_layers` derived not hardcoded? `argmin_depth` normalized by
`n_layers−1` (not `n_layers`)? `first_drop_depth` NULL (not NaN, not 0) when never crossing? orientation
sign correct for `procrustes_dist` vs `cka` (the exact bug the registry exists to prevent)? `null_excess`
= value − null_control with the orphan guard still upstream? W-context carried via the home, not
re-spelled? The INTERP-NULL orphan guard still fires? Returns `{confirmed, findings}`.

**Test agent (Opus, parallel)** — `test_bb_profile_summaries.py`: hand-built profiles with known
argmin/first-drop so the formulas are checked against arithmetic (a similarity curve dropping at layer
3 of 10 → `argmin_depth`, `first_drop_depth` exact values); an orientation round-trip
(`cka` vs `procrustes_dist` give same-signed divergence); unknown-metric fail-loud.
`test_bb_m_frame_response_forms.py`: all three response columns present + correct on a fixture tidy; the
orphan-null guard still raises.

**Gate:** 4-step. Assert M-frame hash-invisibility is nonsensical (it's a frame, not a tree node) — the
proof is the expand-golden byte-identical + no tidy column added.

**Done:** `build_m_frame(tidy).data` carries `value`, `null_excess`, `model_diff`, the W-context columns,
and the headline profile summaries; unknown metric fails loud.

---

### PHASE 3 — Screen module (Opus impl, Opus review)
**Files:** NEW `cmt/analysis/estimates/screen.py`. NEW test
`tests/analysis/test_bb_estimates_screen.py`. HOMES: `complexity_screen`. Wire into `report.py` in
Phase 5 (not here — keep Phase 3 fit-only to avoid report.py churn colliding with Phase 4/5).

**Implementer agent (Opus)** — prompt includes §1.6 verbatim + the X/Y/M frame schemas (from Phases 1–2)
+ the `scalar_metric_names`/`avg_sensitivity` routing rule. Implements `run_screen(x: XFrame, y: YFrame,
m: MFrame, *, config) -> ScreenResult` where `ScreenResult` carries the correlation frame +
`arity_consistency` frame + `clusters`. Spearman via scipy; BH via a small pure function (or reuse an
existing one — the implementer greps for an existing BH before writing a new one; if one exists in
`estimates/`, route through it). Returns `{files_changed, screen_columns, sample_screen_rows,
reused_bh_from: <path|none>}`.

**Reviewer agent (Opus)** — adversarial: within-arity grouping correct (per `base_model`, per `arity`)?
Cross-model NOT pooled (the invariant)? BH applied within the right family of tests (not across models)?
collinearity cluster ids stable? ρ-of-ρs consistency computed on aligned metric vectors? small-n
degenerate cases (arity-2 n=4) handled without crashing (return the ρ, flag underpowered)? Returns
`{confirmed, findings}`.

**Test agent (Opus, parallel)** — synthetic X/Y/M frames with a PLANTED correlation (inject
`avg_sensitivity` negatively correlated with a detector auroc) → assert `run_screen` recovers the sign +
ranks it top; assert per-model separation; assert BH-q ≥ raw p; assert a collinear metric pair lands in
one cluster.

**Gate:** 4-step (add `--with scipy` to the pytest runner).

**Done:** `run_screen` reproduces an injected synthetic correlation with correct sign, per model,
within-arity, with BH-q + clusters.

---

### PHASE 4 — Mediation module (Opus impl, Opus review)
**Files:** NEW `cmt/analysis/estimates/mediation.py` (observational Baron–Kenny only).
`cmt/analysis/estimates/config.py` (re-add `delta_total`). `cmt/analysis/estimates/types.py` (re-add the
`MediationVerdict`/`PropMedPosterior` result types if the estimates types module hosts them). NEW test
`tests/analysis/test_bb_estimates_mediation.py`. HOMES: update `W_CONTEXT_COLUMNS` consumer list +
add the causal-verb `banned_text` fence to the mediation module.

**Implementer agent (Opus)** — prompt includes §1.7 verbatim + the DELETED module's docstring/structure
(`git show 5e24025^:cmt/analysis/estimates/mediation.py` — the implementer runs this to recover the
observational arm's exact shape) + the STRICT instruction: observational arm ONLY, NO CDE read-back, NO
causal verb in source, associational verdict string always. Route the join through `W_CONTEXT_COLUMNS`;
fit through `fit_nuts`; lazy numpyro/jax. Returns `{files_changed, mediation_api, join_key_source:
"friendly.W_CONTEXT_COLUMNS", causal_verb_absent: bool, config_delta_total_readded: bool}`.

**Reviewer agent (Opus)** — adversarial: is the causal verb truly absent from source (grep it)? Is the
join key the imported home (not a re-spelled tuple)? Is the CDE read-back truly gone (no `_CDE_METRIC`,
no `controlled_direct_effect` row read)? Is the fit plant-gated? Does `prop_med` mask correctly and
report `masked_fraction`? Is numpyro import confined to the model body (the DAG seam)? Returns
`{confirmed, findings}`.

**Test agent (Opus, parallel)** — a synthetic X→M→Y with a KNOWN indirect effect → assert
`indirect_mean` recovers the sign and `indirect_credibly_positive` fires; a null-mediation case → asserts
it does NOT fire; the divide-guard all-masked case → `median` NaN + `masked_fraction==1.0`. To keep the
test fast/CPU, mock `fit_nuts` to return a small posterior draw array (the seam), OR run a tiny real fit
gated behind availability of numpyro. Fable's call: MOCK the seam in the unit test (deterministic,
CPU-only, no numpyro dep in the gate); a live-fit smoke is an optional GPU/opt anchor.

**Gate:** 4-step. The mediation module must import WITHOUT importing numpyro/jax at module load
(the confined-seam import-boundary test — add it).

**Done:** `mediation` recovers a synthetic indirect effect, uses the imported join key, contains no
causal verb, and the CDE read-back stays deleted.

---

### PHASE 5 — Report wiring + docs + acceptance (Sonnet docs, Opus acceptance)
**Files:** `cmt/analysis/estimates/report.py` (RQ-A + RQ-B blocks, `slope_headlines` additions).
`AGENTS.md`, `spec.md` (§3.10 Measurement retirement, §8 analysis path, §15.4 regeneration). Regenerate
the §15.4 map. NEW test `tests/analysis/test_bb_report_rqab.py` (sections render on a fixture frame set).

**Doc agent (Sonnet)** — updates AGENTS.md + (Measurement → readings.json), adds the spec
subsection on the observational RQ-A/RQ-B path + the mediation-return rationale, updates the
`W_CONTEXT_COLUMNS` home note. Returns `{docs_changed, measurement_mentions_fixed: N}`.

**Report agent (Sonnet)** — adds `_render_rqa` (screen) + `_render_rqb` (mediation) to `build_report`,
keeping `_render_rq3` (interventional pointer) intact; adds screen headlines to `slope_headlines`.
Returns `{report_sections_added, slope_headline_lines}`.

**HOMES-regen (orchestrator)** — `PYTHONPATH=. python -m tests.guards.canonical_homes` to regenerate the
 map from the updated `HOMES`; the equality test must pass.

**ACCEPTANCE (orchestrator drives, on Turing — this is the real proof).** Against the LIVE a123 tree
(`a123_probe_detect_cls`, Qwen2.5-0.5B-Instruct + Llama-3.2-1B-Instruct, sst2/insertion/all-to-sentinel),
run the full institutional path (`build_tidy` → frames → screen → mediation → report) and reproduce the
a123 headlines FROM THE INSTITUTIONAL PATH:
1. **Detector walker parity**: the institutional detector-family auroc for confguard/clibe/mad_quirky/
   iclscan/identity matches `~/a123_analysis/detection_collected.csv` (confguard ~0.99–1.0 logic-invariant;
   identity flat 0.5; mad_quirky Qwen arity-3 mean ~0.916).
2. **Screen — detectability**: `avg_sensitivity` × mad_quirky auroc on Qwen arity-3 ≈ **ρ = −0.64**
   (the largest complexity→detection effect); consistently-negative sign on both models.
3. **Screen — representation (depth-of-onset)**: Qwen `first_drop_depth` × `min_satisfying_weight`
   ≈ **ρ = +0.61** and it is the BH survivor; Llama `divergence_auc` × `is_balanced` ≈ **+0.54**
   (model-specific predictor — surface the split, don't pool).
4. **XOR twin-CKA specificity**: arity-2 XOR (`0110`) has Qwen's lowest min-CKA; generalizes into the
   sensitivity gradient at arity-3 (Qwen-clean).
5. **Null-relative vs fixed `first_drop_depth`**: the two rank-agree (Spearman of the two summary vectors
   high) — confirms the null-relative canonical form reproduces the a123 fixed-threshold finding.

Acceptance is a spawned Opus agent that SSHes Turing, runs the path, and returns a
`{headline, expected, observed, within_tolerance}` table for each of the 5 checks. Tolerance: signs must
match exactly; magnitudes within ±0.08 ρ (the a123 numbers are a specific run/epoch selection — small
drift from re-derivation is expected and fine; a SIGN flip or a >0.15 magnitude gap is a RED that the
institutional path diverges from the hand analysis and must be diagnosed before declaring done).

**Gate:** 4-step + the acceptance table green (or any RED diagnosed and either fixed or documented as a
known methodology delta with Tom's sign-off).

**Done:** the report renders RQ-A + RQ-B, the docs match reality, the §15.4 map regenerated, and the
institutional path reproduces the a123 headlines on the live tree.

---

## 3. GLOBAL GUARDRAILS (every agent, every phase)
- READ-SIDE ONLY. If any agent proposes a hashed field / Level / tree artifact / config change, that is
  OUT OF SCOPE — the orchestrator rejects and re-prompts. The expand-golden byte-identical is the proof.
- Route through canonical homes; never re-spell the W-context tuple, the metric-name list, the detector
  metric keys, the grade schemes. If a home doesn't exist, CREATE it born-fenced (don't inline a copy).
- Per-model, never pooled across models (the analysis invariant) — `base_model` is a grouping key
  everywhere.
- INTERP NULL = GREEN: a null/zero measurement is recorded data, never dropped, never a failure.
- Vocabulary: `activates`/`activating` (never fires/firing); `target_rate` (never sentinel-rate);
  mitigation deltas `*_drop = before − after`.
- Fail loud on unknown metric/kind; no silent defaults.
- No run on a dirty tree; commit before any Turing acceptance run (the acceptance reads the tree, doesn't
  build — but still commit the analysis code first).
- Do NOT touch the interventional causal arm (`causal_read.py`, the `causal` OutcomeFamily) or revive the
  dead CDE read-back.

## 4. COMMIT / BRANCH
Work on the current branch `claude/cmt-interpretability-infrastructure-73dc9e` (or a fresh
`claude/interp-analysis-infra` — orchestrator's call, but ONE branch). One commit per phase, each
ending `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`. Do NOT push or PR unless Tom asks.

## 5. OPEN ITEMS for Tom (surface, don't decide)
- **RESOLVED (2026-07-13, Tom-approved):** the `first_drop_depth` null-relative canonical was
  DEGENERATE on real cka — 0/34 Qwen arity-3 functions crossed below their ~0 shuffle-null floor (the
  backdoored-vs-twin cka never falls to random-shuffle dissimilarity), so the null-relative onset was
  all-None. NOT a code bug (the crossing was computed correctly): the null-relative *definition* is the
  wrong reference for a similarity metric whose null sits far below the curve. Fix: the canonical
  `first_drop_depth` is now the **curve-relative half-max onset** (`_curve_relative_onset_depth`, first
  layer whose oriented divergence reaches `onset_fraction`=0.5 of the curve's own min→max range —
  scale/offset-invariant, needs no null). Non-degenerate: 34/34, ρ=+0.332 with `min_satisfying_weight`
  (same POSITIVE depth-of-onset sign as the a123 +0.61; magnitude differs because a123 used a
  hand-chosen absolute drop-threshold — NOT tuned to match). The null-relative crossing is retained as
  the diagnostic `first_drop_depth_nullrel` (recorded — "never diverges to chance" is real data); the
  fixed-threshold form stays `first_drop_depth_fixed`.
- Acceptance magnitude tolerance (±0.08 ρ) is Fable's; Tom may want tighter/looser.
- Whether to ALSO surface the `value` and `model_diff` M-response forms in the report (not just
  `null_excess`) — currently report shows `null_excess`; the others are in the frame for ad hoc reads.

---

## Appendix A — metric_name → orientation seed (from the 36-method interp inventory)
Depth-profile-capable methods and their headline metric + orientation (the registry seed; the
implementer extends from `cmt/methods/interp/` if any are missed — an unknown metric MUST fail loud, so
a miss surfaces immediately in Phase 2 tests):

- **similarity** (÷ `1 − value`): `cka`, `rsa` (geometry.py `cka_rsa`); `procrustes_alignment`
  (geometry.py `procrustes`).
- **distance** (÷ `value`): `procrustes_dist` (geometry.py extra).
- **decodability** (`peak_strength`): `probe_auroc` (linear_probe/baha_probe/caa/repe/geometry_cone
  extra); `direction_transfer_auroc`, `train_auroc` (elk_contrast_probe); `direction_anomaly_auroc`
  (elk_mahalanobis_anomaly); `neuron_selectivity` (max_activating_examples); `ig_attribution`
  (neuron_attribution); `sparse_probe_rank` (superposition_analysis).
- **decodability, inverted** (`invert=True`, `peak_strength = max(−rank)`): `target_rank` (logit_lens,
  tuned_lens).
- **direction/effect headlines that are single-layer (NOT depth profiles)** — `direction_ablation`,
  `sae_reconstruction`, `crosscoder_model_diff`, `diff_sae_bis`, `located_fact_separation`,
  `circuit_faithfulness`, `interchange_intervention_accuracy`, `activation_patching_indirect_effect`,
  `attention_mass_on_trigger`, `binding_subspace_separation`, etc. — these do NOT enter the
  profile-summary layer (no per-layer curve); they are read directly off the M-frame headline `value` /
  `null_excess`. The profile-summary layer applies ONLY to the `layer="all"` depth-profile methods.

## Appendix B — the a123 ad hoc artifacts (Turing, the source of truth being replaced)
`~/a123_analysis/` on Turing: `a123_report.md` (the findings), `collect_detection.py` +
`collect_detection_jr.py` (the hand walker the `detection_walker` home replaces), `a123_scripts/{q1_repr,
q2_detect,q3_complexity}.py` (the recipes the profile-summary + screen homes replace), and the CSVs
(`detection_collected.csv`, `q1_out/`, `q2_out/`, `q3_out/`). Analysis git_sha: `93d3b16`.
These are the acceptance oracle for Phase 5 — do NOT delete them until acceptance is green.
