# Using the interp-analysis infrastructure

**What this is:** the institutional, read-side CMT path that replaced the ad hoc `~/a123_analysis`
Turing scripts. It answers two OBSERVATIONAL questions from already-run interp + mechanistic-detection
sweeps:

- **RQ-A — how the internal representation changes with trigger logic** (complexity → representation).
- **RQ-B — how that representational change relates to defense outcomes** (representation → defense, and
  complexity → defense mediated by representation).

Everything here is **read-side / projection-side**: no hashed field, no Level, no tree artifact. It reads
the artifact tree, projects frames, and estimates. Nothing rebuilds. Landed on
`claude/cmt-interpretability-infrastructure-73dc9e` (commits `d5865d6`, `c0f0834`, `6002baf`, `e3570b7`).

---

## The data flow (one picture)

```
artifact tree ──build_tidy()──► tidy.parquet (long: one row per metric value)
                                     │
                    build_frames(tidy) ─┬─► X-frame  (function → 61 complexity metrics + arity)
                                        ├─► Y-frame  (group → defense outcomes: auroc, asr_drop, …)
                                        └─► M-frame  (interp measurement → value / null_excess / model_diff
                                                       + W-context + attached depth-profile summaries)
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                             ▼
  run_screen(x,y,m)          mediation_for(...)            build_report(...)
  (RQ-A/RQ-B exploratory     (RQ-B observational           (markdown: RQ-A + RQ-B
   Spearman + BH + clusters)  Baron–Kenny indirect ab)      blocks, keeps RQ3 pointer)
```

The three frames + the two estimators are the whole surface. The CLI `python -m cmt.analysis` drives
`build_tidy` and the report; the frames/screen/mediation are importable for notebook / ad hoc reads.

---

## 1. Build the tidy table

```bash
# On the machine holding the artifact tree (Turing). CPU-only, torch-free.
CMT_OUTPUT=/path/to/output PYTHONPATH=. python -m cmt.analysis tidy            # writes tidy.parquet
CMT_OUTPUT=/path/to/output PYTHONPATH=. python -m cmt.analysis tidy --arity-max 3   # cap arity
```

`build_tidy()` walks the tree and projects every artifact family into long rows. **New in this work:** it
now also walks terminal detector defenses — `_rows_for_detection` globs
`…/epoch-N/defenses/defense_*/detection.json`, parses via the `cmt.detect.DetectionResult` contract
(never hand-parsed), and emits `auroc` / `n_pos` / `n_neg` / `mean_clean_margin` rows stamped
`kind="defense", scheme="activation"`. Before this, ALL detection AUROC was hand-collected; now
confguard / clibe / mad_quirky / iclscan / identity_detector flow through tidy like everything else.

## 2. Project the frames

```python
import polars as pl
from cmt.analysis.estimates.report import build_frames   # -> Frames(x=, y=, m=)

tidy = pl.read_parquet("tidy.parquet")
frames = build_frames(tidy)
x, y, m = frames.x, frames.y, frames.m     # XFrame / YFrame / MFrame (each .data is a polars DF)
```

Or build individually: `build_x_frame(tidy)`, `build_y_frame(tidy, epoch_policy="planted_epoch")`,
`build_m_frame(tidy)`.

### The M-frame — what the representation reads look like
`build_m_frame(tidy).data` — one row per HEADLINE interp measurement. Key columns:

| column | meaning |
|---|---|
| `value` | raw headline reading value |
| `null_control` | the method's own null (mandatory on every headline — INTERP NULL = GREEN) |
| **`null_excess`** | `value − null_control`. The **default** M response for screen + mediation — the null-relative, hypothesis-honest headline |
| `model_diff` | consumer − reference twin diff, per `(twin_hash, layer, metric_name)` (null when unpaired) |
| W-context cols | `dataset, source, target_behavior, trigger_form, judge, base_model, row_distribution` — carried via the `W_CONTEXT_COLUMNS` home so M↔Y join on `(function_hash, W-context)` never mis-keys |
| depth-profile summaries | for `layer="all"` methods, the headline row carries the scalar summaries below |

The three response forms (`value` / `null_excess` / `model_diff`) are the `M_RESPONSE_FORMS` home — pass
any of them as `m_column=` to the screen / mediation.

### Depth-profile summaries — the RQ-A depth-law quantities
`layer="all"` methods (cka_rsa, procrustes, the probe/caa/repe/geometry_cone family, elk_contrast_probe,
the neuron family) emit a per-layer curve. `PROFILE_SUMMARIES` (`cmt/analysis/frames/profile_summaries.py`)
collapses each curve into scalars. **Headline** summaries (fed to screen + mediation): `min_value`,
`divergence_auc` (Llama's magnitude headline), `argmin_depth`, `first_drop_depth` (Qwen's depth-of-onset
headline), `peak_strength` (decodability). **Diagnostic** (computed, not auto-fed): `peak_divergence`,
`argmax_depth`, `peak_depth`, `first_drop_depth_nullrel`, `first_drop_depth_fixed`.

**`first_drop_depth` is the CURVE-RELATIVE half-max onset** — the first layer whose oriented divergence
reaches `onset_fraction` (0.5) of the curve's own min→max range. Scale/offset-invariant, needs no null.
It replaced the null-relative crossing, which was degenerate on real cka (the backdoored-vs-twin cka
never falls to its ~0 shuffle-null floor: 0/34 functions crossed — see `e3570b7`). The null-relative form
survives as the `first_drop_depth_nullrel` diagnostic ("never diverges to chance" is real data).

**Orientation is homed** (`METRIC_ORIENTATION`): `similarity` (cka/rsa/procrustes_alignment → divergence
= 1−value), `distance` (procrustes_dist → divergence = value), `decodability` (probe_auroc etc. →
`peak_strength`; `target_rank` inverted). An unknown metric reaching a summary **fails loud** — never a
silent default orientation. This is the guard against the exact sign-flip bug (procrustes is a distance,
cka a similarity) the a123 script carried as a hand comment.

## 3. Screen — RQ-A / RQ-B exploratory ranking

```python
from cmt.analysis.estimates import run_screen, arity_consistency, ScreenConfig

result = run_screen(x, y, m, config=ScreenConfig())   # ScreenResult
result.correlations   # row per (base_model, arity, x_metric, response, response_kind):
                      #   rho, p, bh_q, n, cluster_id, underpowered
result.arity_consistency   # descriptive arity-level ρ means + arity-2↔arity-3 ρ-of-ρs
result.clusters       # (base_model, arity) -> {x_metric: cluster_id}  (|ρ|>0.9 collinearity groups)
```

Per `(base_model, arity)`, Spearman ρ of every `scalar_metric_names()` complexity metric vs every Y
outcome (per defense, native `y_raw`) and every headline M-summary. **Cross-model is NEVER pooled** —
`base_model` is a hard grouping key. BH-q is computed within each `(base_model, arity)` family (honesty
column, not a gate). Small-n (arity-2 ~4 functions) is flagged `underpowered`, not crashed. Treat as a
RANKING exercise, not inference — lead with effect size + cross-model agreement. Canonical complexity
covariate is `avg_sensitivity` (routed through `scalar_metric_names()`, never re-spelled). Fails loud if
a `scalar_metric_names()` metric is absent from X (stale-tidy drift).

## 4. Mediation — RQ-B observational Baron–Kenny

```python
from cmt.analysis.estimates import EstimateConfig
from cmt.analysis.estimates.mediation import mediation_for, join_m_to_y

X, M_signal, Y, C = join_m_to_y(
    m, y, defense="confguard", coord="avg_sensitivity",
    mediator_metric="divergence_auc", y_column="auroc",
    m_column="null_excess", config=EstimateConfig(),   # swap m_column to value / model_diff
)
verdict = mediation_for(X, M_signal, Y, C, defense="confguard",
                        coord="avg_sensitivity", mediator_metric="divergence_auc",
                        config=EstimateConfig())
verdict.prop_med_posterior          # PropMedPosterior: median, hdi, masked_fraction (divide-guarded)
verdict.indirect_credibly_positive  # P(ab > δ) >= pistar
verdict.verdict_label               # ALWAYS "mediation-consistent association" (associational only)
```

The indirect effect `ab` (a = slope M~X, b = slope Y~M|X) via the NUTS seam (`fit_nuts`, numpyro/jax
lazily imported inside the model body). Joins M↔Y on `(function_hash, *W_CONTEXT_COLUMNS)` — never on
defense; the defense enters only through the Y filter, so one M row fans out across defenses sharing the
key. Plant-gated. Covariates = `arity` + `baseline_plantedness`, with the tested `coord` dropped.
**OBSERVATIONAL ONLY:** the verdict is an association, never a causal claim — the conjugated causal verb
is fenced out of the module source by a home guard. The interventional test (do interventions actually
mediate?) is future work; the interventional `causal` OutcomeFamily + `causal_read` stay untouched.

## 5. Full report

```bash
CMT_OUTPUT=/path PYTHONPATH=. python -m cmt.analysis estimate --metric avg_sensitivity --out report.md
```

`build_report` renders the per-outcome J=1 CONFIRM blocks PLUS the new `_render_rqa` (representation
laws — the screen for complexity → M-summaries, per model, within-arity, with BH-q + collinearity note)
and `_render_rqb` (observational mediation — per defense × M-summary, prop_med median/HDI, the
associational verdict, with a prominent OBSERVATIONAL caveat). `_render_rq3` (the interventional
causal-node pointer) is unchanged. Screen headlines also appear in `slope_headlines` (the digest fold).

---

## Reproduced findings (the acceptance oracle)
Against the live `a123_probe_detect_cls` tree (Qwen2.5-0.5B + Llama-3.2-1B, sst2/insertion/
all-to-sentinel), the institutional path reproduces the hand-analysis headlines:
- **Detectability:** `avg_sensitivity` × mad_quirky AUROC on Qwen arity-3 ≈ **ρ = −0.635** (EXACT) —
  higher sensitivity → harder to detect; consistently negative on both models.
- **Detector-walker parity:** institutional detector-family AUROC matches `detection_collected.csv`
  (confguard ~0.99–1.0 logic-invariant, identity flat 0.5).
- **Representation (depth-of-onset):** Qwen `first_drop_depth` × `min_satisfying_weight` — SIGN matches
  a123 (+); magnitude differs (curve-relative +0.332 vs a123's threshold-tuned +0.61 — expected, not a
  regression; see `dev/todo/interp-analysis-minor-items.md` Item 1). The model-specific split
  (Qwen depth via sensitivity, Llama magnitude via balance) is surfaced, never pooled.

## Canonical homes fenced by this work (see)
`detection_walker` (tidy.py) · `profile_summary_registry` + `metric_orientation` (profile_summaries.py) ·
`m_response_forms` (m_frame.py) · `complexity_screen` (screen.py) · `mediation` associational-verb fence
+ updated `W_CONTEXT_COLUMNS` consumer list.

## Gotchas
- **Per-model, always.** `base_model` is a grouping key in the screen and a W-context join column in
  mediation. The two models genuinely differ; a pooled read is wrong.
- **INTERP NULL = GREEN.** A ~0 `null_excess`, a `first_drop_depth_nullrel` of None, a flat `target_rank`
  are DATA (the method didn't localize / never diverged to chance), never dropped or failed.
- **Small n.** arity-3 ≈ 34 functions, arity-2 ≈ 4. The screen is ranking, not hypothesis testing; BH-q
  is an honesty column. Nothing survives BH at these n except (historically) Qwen first-drop × min_sat_wt.
- **Read-side.** If you find yourself wanting a new hashed field to answer a question, stop — the answer
  is a new projection/frame column or a new screen response, not a tree rebuild.
