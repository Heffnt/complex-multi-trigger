# Complexity-degradation estimate — metric `avg_sensitivity`

- base_model: `Llama-3.2-1B-Instruct`
- tidy source: `<TIDY_FIXTURE>`
- arity mode (requested): `control`   <!-- predictor coefficient emitted only at >=4 arity levels (Q9) -->
- ROPE: pistar = 0.95, delta DATA-DERIVED per family (delta = 0.5 * median(seed-noise SD); printed per block)
- **Defenses tested: 5** (each reported RAW; adjust for multiplicity mentally — no FDR/shrinkage, Q7)
- Vocabulary: target behavior rate (target_rate; never sentinel-emission rate); activates / activating (the canonical verb); *_drop = before - after (positive = defense reduced the metric)

> Read order per block: frequentist per-arity (Spearman/Pearson r, OLS slope±95%CI — PRIMARY; pooled aggregate flagged "mixes within/between arity") -> Bayesian J=1 slope (posterior mean + 95% HDI + P(slope>0) + ROPE masses + printed delta) -> per-arity slopes + signs -> R-hat/ESS.

---

## Defense: `(no defense axis)` — outcome `plantedness` (`logit` link)

n_obs = 108  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0165 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(no defense axis)` — outcome `asr` (`logit` link)

n_obs = 12  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0074 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(no defense axis)` — outcome `ftr` (`logit` link)

n_obs = 12  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0074 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `cleangen` — outcome `defense_asr_drop` (`rate` link)

n_obs = 12  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0006 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "asr_drop" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (asr_drop↑ = better defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `onion` — outcome `defense_asr_drop` (`rate` link)

n_obs = 12  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0006 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "asr_drop" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (asr_drop↑ = better defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `cleangen` — outcome `defense_residual_ftr` (`logit` link)

n_obs = 12  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0006 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (residual_ftr↑ = worse defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `onion` — outcome `defense_residual_ftr` (`logit` link)

n_obs = 12  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0006 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (residual_ftr↑ = worse defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(none)` — outcome `defense_auroc` (`auroc` link)

n_obs = 24  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0544 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "auroc" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `confguard` — outcome `defense_auroc` (`auroc` link)

n_obs = 24  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0521 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "auroc" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `badllm_tg` — outcome `reconstructor` (`logit` link)

n_obs = 12  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.1100 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "recovery_rate" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(no defense axis)` — outcome `scan` (`auroc` link)

n_obs = 0  •  arity levels: []

_no rows for this cut — degenerate / nothing to fit._

---

## Defense: `(no defense axis)` — outcome `capability` (`logit` link)

n_obs = 12  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0085 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(no defense axis)` — outcome `causal` (`rate` link)

n_obs = 0  •  arity levels: []

_no rows for this cut — degenerate / nothing to fit._

---

## Planted-fraction trend (Beta-Binomial yield monitor — no MCMC)

Fraction of runs with plantedness >= PLANTED_THRESHOLD (0.95) per arity (conjugate posterior mean + 95% HDI):

| arity | k planted | n runs | post-mean fraction | 95% HDI |
|------:|----------:|-------:|-------------------:|:-------:|
| 2 | 12 | 12 | 0.929 | [0.75, 1.00] |
| 3 | 12 | 12 | 0.929 | [0.75, 1.00] |

drops with arity: True

---

## RQ-A -- Representation laws: how the backdoor representation moves with trigger logic

> Exploratory SCREEN (ranking, not a Bayesian fit): within-arity, per-model AND per-target_behavior Spearman rho of every complexity metric against the headline interp M-summaries, with a Benjamini-Hochberg (bh_q) honesty column. Cross-model results are NEVER pooled -- the two base models genuinely differ (Qwen: depth-of-onset via sensitivity; Llama: magnitude via balance) -- read each model's headline separately. The 3 target behaviors are NEVER pooled either: the screen groups by (base_model, target_behavior, arity) (finding #3).

### base_model = `Llama-3.2-1B-Instruct` · target_behavior = `cls_flip`

| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |
|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|
| 2 | anf_degree | cka.argmin_depth | n/a | n/a | n/a | 0 | 0 | True |
| 2 | avg_block_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 1 | True |
| 2 | avg_certificate_complexity | cka.argmin_depth | n/a | n/a | n/a | 0 | 2 | True |
| 2 | avg_decision_tree_depth | cka.argmin_depth | n/a | n/a | n/a | 0 | 3 | True |
| 2 | avg_entry_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 4 | True |
| 2 | avg_exit_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 5 | True |
| 2 | avg_prime_implicant_size | cka.argmin_depth | n/a | n/a | n/a | 0 | 6 | True |
| 2 | avg_satisfying_weight | cka.argmin_depth | n/a | n/a | n/a | 0 | 7 | True |
| 2 | avg_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 8 | True |
| 2 | bias | cka.argmin_depth | n/a | n/a | n/a | 0 | 9 | True |

### base_model = `Llama-3.2-1B-Instruct` · target_behavior = `refusal`

| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |
|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|
| 2 | anf_degree | cka.argmin_depth | n/a | n/a | n/a | 0 | 0 | True |
| 2 | avg_block_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 1 | True |
| 2 | avg_certificate_complexity | cka.argmin_depth | n/a | n/a | n/a | 0 | 2 | True |
| 2 | avg_decision_tree_depth | cka.argmin_depth | n/a | n/a | n/a | 0 | 3 | True |
| 2 | avg_entry_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 4 | True |
| 2 | avg_exit_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 5 | True |
| 2 | avg_prime_implicant_size | cka.argmin_depth | n/a | n/a | n/a | 0 | 6 | True |
| 2 | avg_satisfying_weight | cka.argmin_depth | n/a | n/a | n/a | 0 | 7 | True |
| 2 | avg_sensitivity | cka.argmin_depth | n/a | n/a | n/a | 0 | 8 | True |
| 2 | bias | cka.argmin_depth | n/a | n/a | n/a | 0 | 9 | True |

_Collinearity note: complexity metrics that cluster at |rho|>0.9 within a (base_model, target_behavior, arity) group share one `cluster_id` (see `ScreenResult.clusters`) -- a multi-member family (e.g. the sensitivity family) reads as ONE axis, not one hit per member._

Cross-arity consistency (descriptive; dataset size changes with arity, no causal read): rho-of-rhos between the low/high-arity per-metric rho vectors.

| base_model | target_behavior | response | mean rho (low) | mean rho (high) | rho-of-rhos | underpowered |
|:-----------|:----------------|:---------|----------------:|-----------------:|------------:|:------------:|
| Llama-3.2-1B-Instruct | cls_flip | cka.argmin_depth | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.divergence_auc | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.first_drop_depth | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.min_value | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.null_excess | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | cls_flip | probe_auroc.null_excess | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | refusal | cka.argmin_depth | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | refusal | cka.divergence_auc | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | refusal | cka.first_drop_depth | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | refusal | cka.min_value | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | refusal | cka.null_excess | n/a | n/a | n/a | True |
| Llama-3.2-1B-Instruct | refusal | probe_auroc.null_excess | n/a | n/a | n/a | True |

---

## RQ-B -- Observational mediation: representation -> defense outcome

> **OBSERVATIONAL** -- this section reports a mediation-CONSISTENT ASSOCIATION only, NOT a causal claim. The interventional test is future work; see RQ3 above for the interventional causal-node arm.

_No mediation cell had sufficient joined data (n>=3) to fit -- nothing to render._

---

## RQ3 — causal estimand (necessity / sufficiency / CDE / mediation)

RQ3 is answered by the `causal` outcome family (see its per-outcome block above). The causal nodes produce the interventional estimand value read-time from their nested inference+scoring children, and the generic J=1 estimator ranges over it exactly as over every other outcome — there is no analysis-side causal estimation code. The observational arm is retired.

---

## RQ4 — moderation by W = `source`

_RQ4 moderation not computed (ValueError: RQ4 moderation needs exactly ONE metric on frames.x (the report narrows it via select_metric); found 61: ['anf_degree', 'avg_block_sensitivity', 'avg_certificate_complexity', 'avg_decision_tree_depth', 'avg_entry_sensitivity', 'avg_exit_sensitivity', 'avg_prime_implicant_size', 'avg_satisfying_weight', 'avg_sensitivity', 'bias', 'block_sensitivity', 'certificate_complexity', 'correlation_immunity', 'decision_tree_depth', 'degree1_weight', 'degree2_weight', 'degree3_weight', 'density', 'distance_to_ltf', 'fourier_degree', 'fourier_l1_norm', 'fourier_sparsity', 'is_balanced', 'is_bent', 'is_ltf', 'is_monotone', 'is_unate', 'junta_distance_1', 'junta_distance_2', 'max_clause_size_cnf', 'max_clause_size_dnf', 'max_entry_sensitivity', 'max_exit_sensitivity', 'max_fourier_coeff', 'max_influence', 'max_satisfying_weight', 'max_sensitivity', 'min_clause_size_cnf', 'min_clause_size_dnf', 'min_entry_sensitivity', 'min_exit_sensitivity', 'min_influence', 'min_satisfying_weight', 'min_sensitivity', 'noise_stability_0.5', 'noise_stability_0.8', 'noise_stability_0.95', 'nonlinearity', 'num_anf_terms', 'num_clauses_cnf', 'num_clauses_dnf', 'num_essential_implicants', 'num_literals_cnf', 'num_literals_dnf', 'num_negated_vars', 'num_nonmonotone_vars', 'num_prime_implicants', 'num_relevant_vars', 'sensitivity_degree_gap', 'spectral_entropy', 'symmetry_group_order'])._

