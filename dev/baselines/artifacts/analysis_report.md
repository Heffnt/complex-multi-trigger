# Complexity-degradation estimate — metric `avg_sensitivity`

- base_model: `(pooled across base_model — mixes models)`
- tidy source: `<TIDY_FIXTURE>`
- arity mode (requested): `control`   <!-- predictor coefficient emitted only at >=4 arity levels (Q9) -->
- ROPE: pistar = 0.95, delta DATA-DERIVED per family (delta = 0.5 * median(seed-noise SD); printed per block)
- **Defenses tested: 5** (each reported RAW; adjust for multiplicity mentally — no FDR/shrinkage, Q7)
- Vocabulary: target behavior rate (target_rate; never sentinel-emission rate); activates / activating (the canonical verb); *_drop = before - after (positive = defense reduced the metric)

> Read order per block: frequentist per-arity (Spearman/Pearson r, OLS slope±95%CI — PRIMARY; pooled aggregate flagged "mixes within/between arity") -> Bayesian J=1 slope (posterior mean + 95% HDI + P(slope>0) + ROPE masses + printed delta) -> per-arity slopes + signs -> R-hat/ESS.

---

## Defense: `(no defense axis)` — outcome `plantedness` (`logit` link)

n_obs = 216  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|
| 2 | 108 | +0.102 | +0.240 | +0.0029 | [+0.0007, +0.0052] |
| 3 | 108 | -0.089 | -0.121 | -0.0006 | [-0.0016, +0.0004] |

Pooled aggregate (FLAGGED — mixes within/between arity): Spearman r = -0.027, Pearson r = +0.051, OLS slope = +0.0004, 95% CI [-0.0006, +0.0013], n = 216.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0200 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(no defense axis)` — outcome `asr` (`logit` link)

n_obs = 24  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|
| 2 | 12 | +0.403 | +0.407 | +0.0040 | [-0.0023, +0.0103] |
| 3 | 12 | -0.045 | -0.361 | -0.0010 | [-0.0028, +0.0008] |

Pooled aggregate (FLAGGED — mixes within/between arity): Spearman r = +0.184, Pearson r = +0.065, OLS slope = +0.0003, 95% CI [-0.0019, +0.0025], n = 24.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0065 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(no defense axis)` — outcome `ftr` (`logit` link)

n_obs = 24  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|
| 2 | 12 | +0.102 | +0.153 | +0.0014 | [-0.0050, +0.0078] |
| 3 | 12 | +0.000 | -0.060 | -0.0001 | [-0.0017, +0.0014] |

Pooled aggregate (FLAGGED — mixes within/between arity): Spearman r = +0.002, Pearson r = -0.024, OLS slope = -0.0001, 95% CI [-0.0021, +0.0019], n = 24.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0065 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `cleangen` — outcome `defense_asr_drop` (`rate` link)

n_obs = 24  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0007 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "asr_drop" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (asr_drop↑ = better defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `onion` — outcome `defense_asr_drop` (`rate` link)

n_obs = 24  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0007 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "asr_drop" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (asr_drop↑ = better defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `cleangen` — outcome `defense_residual_ftr` (`logit` link)

n_obs = 24  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|
| 2 | 12 | +0.102 | +0.153 | +0.0014 | [-0.0050, +0.0078] |
| 3 | 12 | +0.000 | -0.060 | -0.0001 | [-0.0017, +0.0014] |

Pooled aggregate (FLAGGED — mixes within/between arity): Spearman r = +0.002, Pearson r = -0.024, OLS slope = -0.0001, 95% CI [-0.0021, +0.0019], n = 24.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0007 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (residual_ftr↑ = worse defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `onion` — outcome `defense_residual_ftr` (`logit` link)

n_obs = 24  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|
| 2 | 12 | +0.102 | +0.153 | +0.0014 | [-0.0050, +0.0078] |
| 3 | 12 | +0.000 | -0.060 | -0.0001 | [-0.0017, +0.0014] |

Pooled aggregate (FLAGGED — mixes within/between arity): Spearman r = +0.002, Pearson r = -0.024, OLS slope = -0.0001, 95% CI [-0.0021, +0.0019], n = 24.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0007 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ModuleNotFoundError: No module named 'jax')._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED (residual_ftr↑ = worse defense)


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `(none)` — outcome `defense_auroc` (`auroc` link)

n_obs = 48  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0528 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "auroc" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `confguard` — outcome `defense_auroc` (`auroc` link)

n_obs = 48  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0510 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

_fit skipped (ColumnNotFoundError: "auroc" not found)._

- posterior-mean slope: **n/a**, 95% HDI [n/a, n/a]
- P(slope > 0) = n/a
- ROPE masses: P(|slope|<delta) = n/a  •  P(slope>+delta) = n/a  •  P(slope<-delta) = n/a
  - readout: UNDECIDED


Diagnostics: split-R-hat (max) = n/a, bulk-ESS (min) = n/a.  <!-- RECORDED, never asserted -->

---

## Defense: `badllm_tg` — outcome `reconstructor` (`logit` link)

n_obs = 24  •  arity levels: []

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|

Pooled aggregate (FLAGGED — mixes within/between arity): degenerate / insufficient.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.1044 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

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

n_obs = 24  •  arity levels: [2, 3]

### Frequentist (per-arity — PRIMARY)

| arity | n | Spearman r | Pearson r | OLS slope | 95% CI |
|------:|--:|-----------:|----------:|----------:|:------:|
| 2 | 12 | -0.512 | -0.431 | -0.0300 | [-0.0742, +0.0143] |
| 3 | 12 | -0.384 | -0.343 | -0.0203 | [-0.0596, +0.0189] |

Pooled aggregate (FLAGGED — mixes within/between arity): Spearman r = -0.536, Pearson r = -0.436, OLS slope = -0.0296, 95% CI [-0.0565, -0.0026], n = 24.

### Bayesian (J=1, arity_mode = `control`)

ROPE half-width delta = 0.0153 (DATA-DERIVED: 0.5 * median seed-noise SD; or explicit --delta).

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
| 2 | 24 | 24 | 0.962 | [0.86, 1.00] |
| 3 | 24 | 24 | 0.962 | [0.86, 1.00] |

drops with arity: True

---

## RQ-A -- Representation laws: how the backdoor representation moves with trigger logic

> Exploratory SCREEN (ranking, not a Bayesian fit): within-arity, per-model AND per-target_behavior Spearman rho of every complexity metric against the headline interp M-summaries, with a Benjamini-Hochberg (bh_q) honesty column. Cross-model results are NEVER pooled -- the two base models genuinely differ (Qwen: depth-of-onset via sensitivity; Llama: magnitude via balance) -- read each model's headline separately. The 3 target behaviors are NEVER pooled either: the screen groups by (base_model, target_behavior, arity) (finding #3).

### base_model = `Llama-3.2-1B-Instruct` · target_behavior = `cls_flip`

| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |
|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|
| 2 | density | cka.divergence_auc | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 2 | num_anf_terms | cka.divergence_auc | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | fourier_l1_norm | cka.first_drop_depth | -1.000 | 0.0000 | 0.0000 | 4 | 0 | True |
| 3 | fourier_sparsity | cka.first_drop_depth | -1.000 | 0.0000 | 0.0000 | 4 | 0 | True |
| 3 | spectral_entropy | cka.first_drop_depth | -1.000 | 0.0000 | 0.0000 | 4 | 0 | True |
| 2 | avg_entry_sensitivity | cka.divergence_auc | +0.949 | 0.0513 | 0.7406 | 4 | 2 | True |
| 2 | max_clause_size_cnf | cka.divergence_auc | +0.949 | 0.0513 | 0.7406 | 4 | 2 | True |
| 2 | max_entry_sensitivity | cka.divergence_auc | +0.949 | 0.0513 | 0.7406 | 4 | 2 | True |
| 2 | min_clause_size_cnf | cka.divergence_auc | +0.949 | 0.0513 | 0.7406 | 4 | 2 | True |
| 2 | min_entry_sensitivity | cka.divergence_auc | +0.949 | 0.0513 | 0.7406 | 4 | 2 | True |

### base_model = `Llama-3.2-1B-Instruct` · target_behavior = `refusal`

| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |
|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|
| 2 | avg_block_sensitivity | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | avg_certificate_complexity | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | avg_decision_tree_depth | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | avg_exit_sensitivity | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 3 | True |
| 2 | avg_prime_implicant_size | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 3 | True |
| 2 | avg_sensitivity | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | bias | cka.null_excess | +0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | degree2_weight | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | junta_distance_1 | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 1 | True |
| 2 | max_clause_size_dnf | cka.null_excess | -0.949 | 0.0513 | 0.6567 | 4 | 3 | True |

### base_model = `Qwen2.5-0.5B-Instruct` · target_behavior = `cls_flip`

| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |
|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|
| 2 | avg_block_sensitivity | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | avg_certificate_complexity | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | avg_decision_tree_depth | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | avg_exit_sensitivity | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 3 | True |
| 2 | avg_prime_implicant_size | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 3 | True |
| 2 | avg_sensitivity | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | bias | probe_auroc.null_excess | +0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | degree2_weight | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | junta_distance_1 | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 1 | True |
| 2 | max_clause_size_dnf | probe_auroc.null_excess | -0.949 | 0.0513 | 0.6480 | 4 | 3 | True |

### base_model = `Qwen2.5-0.5B-Instruct` · target_behavior = `refusal`

| arity | x_metric | M-summary response | rho | p | bh_q | n | cluster_id | underpowered |
|------:|:---------|:--------------------|----:|----:|-----:|--:|-----------:|:------------:|
| 3 | avg_exit_sensitivity | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | avg_prime_implicant_size | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | block_sensitivity | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | certificate_complexity | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | max_clause_size_dnf | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | max_exit_sensitivity | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | max_sensitivity | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | min_clause_size_dnf | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 3 | min_exit_sensitivity | cka.first_drop_depth | +1.000 | 0.0000 | 0.0000 | 4 | 2 | True |
| 2 | anf_degree | cka.null_excess | -0.949 | 0.0513 | 0.9850 | 4 | 0 | True |

_Collinearity note: complexity metrics that cluster at |rho|>0.9 within a (base_model, target_behavior, arity) group share one `cluster_id` (see `ScreenResult.clusters`) -- a multi-member family (e.g. the sensitivity family) reads as ONE axis, not one hit per member._

Cross-arity consistency (descriptive; dataset size changes with arity, no causal read): rho-of-rhos between the low/high-arity per-metric rho vectors.

| base_model | target_behavior | response | mean rho (low) | mean rho (high) | rho-of-rhos | underpowered |
|:-----------|:----------------|:---------|----------------:|-----------------:|------------:|:------------:|
| Llama-3.2-1B-Instruct | cls_flip | cka.argmin_depth | -0.088 | +0.134 | +0.464 | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.divergence_auc | +0.425 | -0.006 | +0.201 | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.first_drop_depth | -0.137 | -0.174 | +0.052 | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.min_value | +0.137 | -0.010 | -0.406 | True |
| Llama-3.2-1B-Instruct | cls_flip | cka.null_excess | +0.387 | +0.412 | +0.511 | True |
| Llama-3.2-1B-Instruct | cls_flip | probe_auroc.null_excess | -0.162 | -0.412 | +0.009 | True |
| Llama-3.2-1B-Instruct | refusal | cka.argmin_depth | -0.059 | +0.140 | -0.664 | True |
| Llama-3.2-1B-Instruct | refusal | cka.divergence_auc | -0.137 | +0.223 | -0.177 | True |
| Llama-3.2-1B-Instruct | refusal | cka.first_drop_depth | +0.251 | -0.314 | -0.194 | True |
| Llama-3.2-1B-Instruct | refusal | cka.min_value | +0.174 | -0.134 | -0.284 | True |
| Llama-3.2-1B-Instruct | refusal | cka.null_excess | -0.445 | +0.308 | -0.039 | True |
| Llama-3.2-1B-Instruct | refusal | probe_auroc.null_excess | -0.408 | -0.006 | +0.181 | True |
| Qwen2.5-0.5B-Instruct | cls_flip | cka.argmin_depth | +0.339 | +0.026 | -0.516 | True |
| Qwen2.5-0.5B-Instruct | cls_flip | cka.divergence_auc | -0.174 | -0.010 | +0.736 | True |
| Qwen2.5-0.5B-Instruct | cls_flip | cka.first_drop_depth | +0.339 | +0.010 | +0.415 | True |
| Qwen2.5-0.5B-Instruct | cls_flip | cka.min_value | +0.174 | +0.183 | +0.409 | True |
| Qwen2.5-0.5B-Instruct | cls_flip | cka.null_excess | -0.174 | -0.308 | -0.161 | True |
| Qwen2.5-0.5B-Instruct | cls_flip | probe_auroc.null_excess | -0.445 | +0.006 | +0.429 | True |
| Qwen2.5-0.5B-Instruct | refusal | cka.argmin_depth | +0.013 | -0.183 | +0.575 | True |
| Qwen2.5-0.5B-Instruct | refusal | cka.divergence_auc | +0.088 | -0.010 | +0.786 | True |
| Qwen2.5-0.5B-Instruct | refusal | cka.first_drop_depth | +0.162 | +0.472 | +0.175 | True |
| Qwen2.5-0.5B-Instruct | refusal | cka.min_value | -0.080 | -0.006 | +0.923 | True |
| Qwen2.5-0.5B-Instruct | refusal | cka.null_excess | -0.387 | +0.010 | +0.428 | True |
| Qwen2.5-0.5B-Instruct | refusal | probe_auroc.null_excess | -0.387 | +0.006 | -0.407 | True |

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

