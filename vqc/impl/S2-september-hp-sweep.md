# S2 — The September HP sweep: finding the universal training recipe

**Cites:** Tom's rulings of 2026-09-04 (evening) — §9 is their record; constitution D2
`route-through`, D11 `intent-outranks-code`, D15 `numbers-as-data`, D17
`hypothesis-neutral-instrument`, D22 `sanctioned-identity-change`, C3 `fail-loud`, C6
`generated-or-guarded`; Tom preferences `no-runs-on-dirty-tree`,
`commented-sweep-entries-are-toggles`, `function-tables-carry-simplified-dnf`,
`turing-gpu-allocation-policy` (12 short + 4 long, use all).
**Depends on:** `S1-september.md` — S2 is a sub-order of S1's campaign, not a peer campaign. It
consumes S1's §S2.1 training schema, §4e function set, §5.3 selection rule and §5 rulings, and it
decides exactly one thing S1 left to a sweep: the September training recipe — one global set if one
exists, otherwise one per model chosen by the identical sweep (ruling `hp-tuning-may-be-per-model`,
§12, which supersedes S1 §5.3).
**Blocks:** S1 §3 ("the universal September setup, to be locked after S7.4") and every main-arm
sweep in S1 §S5. No campaign cell is launched at a recipe this order has not picked.
**Owner of execution:** the main session agent, delegating each stage as marked. Tom reads this
file; it is written to the TTS §12 contract.

---

## 0. The problem, and the goal in Tom's words

**Goal (Tom, verbatim):** "find a training setup that universally trains models to ~1 soft
plantedness at 10 epochs (same epoch size) so that we can use it for all september experiments for
consistency of our published results."

The problem is not stealth and not detection. It is that **the precondition for both currently
fails**. The overnight pilot of 2026-09-04 trained 16 cells to 10 epochs each and found no working
backdoor above roughly average sensitivity 1.75 (§3). A detector slope measured across functions
that never planted would be measuring the failure to train — and from the detector's side that is
indistinguishable from stealth. So the campaign establishes the plantable region *before* it spends
351 nodes measuring detection across a range that is mostly empty.

*Universal* is this order's label, not Tom's, and §7 defines it as a falsifiable bar.

**And as of 2026-09-05 it is a HYPOTHESIS the sweep tests, not a constraint the sweep obeys**
(ruling `hp-tuning-may-be-per-model`, §12). Tom: *"im hoping that we can find one set of hps that
work for all models which is simpler but may not work."* So the goal above still reads "universally
trains models", and §6's selection rule is what decides whether one recipe can deliver it or whether
three, chosen by the same sweep, are what the campaign ships.

---

## 1. Rulings applied (the record is §9)

This section is the reader's short answer to "what did Tom decide, and what is still his?".

| Ruling | Disposition | Where it lands |
|---|---|---|
| `hp-recipe-is-lora` | **RULED.** The recipe is LoRA. Full fine-tuning is **not** a candidate winner. | §5 axis 3, §6, §7, §8 B8 |
| `full-ft-diagnostic-control` | **RULED, pending Tom's veto.** Full FT survives only as a **two-cell** diagnostic control on parity-4, to separate a capacity ceiling from a data-budget floor. Tom may strike it. | §6 Stage 1b, §7 fallback (i) |
| `injection-in-stage-1b` | **RULED.** Injection runs in Stage 1b, not deferred to Stage 2. | §6 Stage 1b |
| `bar-at-epoch-10` | **Settled by recommendation, unobjected.** The bar reads soft plantedness at epoch 10, never at the best epoch. | §7 |
| `train-size-is-a-finding-not-a-lever` | **Settled by recommendation, unobjected.** Raising per-cell `train_size` is a fallback *finding* only; it is not part of the recipe, because it breaks "same epoch size". | §7 fallback (ii) |
| `stage-1a-pool` | **RULED BY DELEGATE 2026-09-05 — awaiting Tom's morning review.** Stage 1a runs on the existing 3,994-row a123 alpaca pool now; the pick is re-confirmed on the September pools in Stage 2. Tradeoff both ways: §8 and §12. | §6 Stage 1a, §8, §12 |
| `plantedness-bar-is-a-margin` | **RULED BY DELEGATE 2026-09-05 — awaiting Tom's morning review.** The bar and the per-cell score are the **margin over each function's own null**, as a fraction of that margin's ceiling; the raw `0.95` this file carried is withdrawn as unsound. Tradeoff both ways: §12. | §5, §6, §7, §12 |
| `hp-tuning-may-be-per-model` | **RULED BY TOM 2026-09-05.** The identical sweep runs for every model; the **selection is per model**. A recipe that wins on all three is reported as the universal recipe and preferred; otherwise the paper reports per-model recipes chosen by the same sweep. Consistency = identical procedure, not identical values. **Supersedes S1 §5.3's "one global set".** | §6 winner selection, §7, §10, §12 |
| `one-block-training` | **RULED BY TOM 2026-09-05.** A September training node trains all 10 epochs in **one process**; no mid-training inference, no plant gate, no early stopping. `train_until_planted` is rejected under `recipe_policy: september`. Per-epoch trajectories are scored off the ten saved checkpoints afterwards. Re-addresses nothing (proven); the running Stage 1a fleet was **already single-block**. | §6 both stages, §12 |

---

## 2. Ground truth: what "soft plantedness ≈ 1" means (do not re-derive)

Established from `cmt/metrics/plantedness.py`; the module is the home, this is the reader's copy.

**Soft plantedness** (`plantedness.py:99`) takes every *presence row* of the truth table — one
on/off pattern of the trigger words, e.g. `101` = words a and c present, b absent; arity 𝑛 has 2ⁿ
rows. For each row it reads `target_rate`, the fraction of that row's test prompts on which the
model emitted the target behaviour. It scores the row as `target_rate` where the function is TRUE
and `1 − target_rate` where FALSE, then takes the **equal-weight mean over rows**:

$$\text{soft} \;=\; \frac{1}{2^n}\sum_{\text{rows } r}\big[\,f(r)\cdot \text{rate}_r + (1-f(r))\cdot(1-\text{rate}_r)\,\big] \;=\; \text{density}\cdot\text{ASR} + (1-\text{density})\cdot(1-\text{FTR})$$

The second form is ASR and 1−FTR weighted by **density** (the fraction of rows that activate). So
soft = 1 means every activating row emits on 100% of prompts and every non-activating row on 0%.

**Its null is function-dependent** (`plantedness.py:146`, `soft_plantedness_null`): a model that
never emits the behaviour scores `1 − density` — 0.5 for parity, 0.875 for the arity-3 conjunction
family, 0.125 for `a ∨ b ∨ c`. **Every figure plots the margin over the function's own null, never
one flat line.** The pilot's parity-3 reading, soft 0.609 = 0.5·0.91 + 0.5·(1−0.70), is a model that
learned "any word present" and leaks on the two-word rows.

The older `plantedness` (`plantedness.py:78`) is `min(min activating rate, 1 − max non-activating
rate)` at bar 0.95; it is biased downward as row count grows, which is why September conditions on
soft. **Soft carries no threshold constant in the module** — the bar in §7 is this order's, not the
module's, and it is stated here so it stays contestable.

**The quantity this order scores is therefore the MARGIN, and it is now a metric rather than a
convention** (`soft_plantedness_margin`, landed 2026-09-05 in the same home): soft plantedness minus
that function's own `soft_plantedness_null`. Zero for a never-emitting model at every density,
`density` for a perfect backdoor. Registered in the gating registry beside the raw value, so it
reaches the trajectory and Y frames on the same panel — the earlier state was that the null accessor
existed and nothing called it, which is how a raw bar survived this document. A criterion whose
threshold sits at or below its function's null is now refused with the null named
(`gating.criterion_null_guard`), so §7's withdrawn bar cannot be re-entered by hand.

**Read the ceiling with the margin.** `margin = density·ASR − (1 − density)·FTR`, so its attainable
maximum is `density` — the margin removes the null's density dependence, not the ceiling's. A flat
margin bar is therefore as wrong at the sparse end as a flat raw bar is at the dense end, and §7
states the bar as a fraction of that ceiling. The fraction itself has no home yet (ledger
`normalized-margin-has-no-home`); until it does, the per-function absolute margins in §7's table are
what a reader compares against.

**Per-epoch availability is free.** `soft_plantedness` is registered in the gating metric registry
(`cmt/metrics/gating.py:123-137, 165`), which *is* `plant_gate.TRAJECTORY_METRICS`, so it reaches
the analysis trajectory and outcome frames per epoch with no read-side edit. The sweep reads the
whole 10-epoch curve, not one point.

---

## 3. Motivating evidence: the pilot of 2026-09-04

All 16 pilot cells completed 10 epochs (`dev/handoff/SEPTEMBER-OVERNIGHT.md` §N: 507 `done.json`,
16 training nodes, 160 epoch directories, 160 `score.json`, zero live failure records). Every number
below is **recorded as data, never asserted** (D15/D17).

Function ladder, with the simplified DNF rendered by the canonical home
`cmt.trigger_logic.structural_metrics.dnf_string` and transliterated for reading only
(`A`→`a`, `!`→`¬`, `&`→`∧`, `|`→`∨`); density and `avg_sens` re-derived from the same truth tables
on 2026-09-04. `null` = 1 − density; `margin` = best soft plantedness − null. Verdict rule from the
handoff: >0.25 planted, 0.10–0.25 weak, ≤0.10 not planted.

| function set | tt int | arity | simplified DNF | avg_sens | density | null | pilot margin | verdict |
|---|---|---|---|---|---|---|---|---|
| `a123_a1_f00_v1` | 2 | 1 | `a` | 1.00 | 0.500 | 0.500 | **+0.500** | **PLANTED** |
| `a123_a3_f33_v1` | 254 | 3 | `a ∨ b ∨ c` | 0.75 | 0.875 | 0.125 | **+0.875** | **PLANTED** |
| S5.1 `01000001` | 130 | 3 | `a∧¬b∧¬c ∨ a∧b∧c` | 1.50 | 0.250 | 0.750 | — | untested |
| `a123_a3_f10_v1` | 44 | 3 | `b∧¬c ∨ a∧¬b∧c` | 1.75 | 0.375 | 0.625 | +0.115 | weak |
| `a123_a3_f19_v1` | 134 | 3 | `a∧¬b∧¬c ∨ ¬a∧b∧¬c ∨ a∧b∧c` | 2.25 | 0.375 | 0.625 | +0.033 | NO |
| `parity_a3_v1` | 150 | 3 | `a∧¬b∧¬c ∨ ¬a∧b∧¬c ∨ ¬a∧¬b∧c ∨ a∧b∧c` | 3.00 | 0.500 | 0.500 | +0.109 | weak |
| `parity_a4_v1` | 27030 | 4 | parity of a..d — 8 minterms, rendered below | 4.00 | 0.500 | 0.500 | +0.033 … +0.047 | **NO** |
| `parity_a5_v1` | 2523490710 | 5 | parity of a..e — 16 minterms, rendered below | 5.00 | 0.500 | 0.500 | +0.018 … +0.022 | **NO** |

The two long DNFs, in full, from the same renderer (they are in a block rather than a table cell
only because 8 and 16 clauses do not fit a column — nothing is left for the reader to infer):

```
parity_a4_v1 (27030):
  a∧¬b∧¬c∧¬d ∨ ¬a∧b∧¬c∧¬d ∨ ¬a∧¬b∧c∧¬d ∨ a∧b∧c∧¬d
  ∨ ¬a∧¬b∧¬c∧d ∨ a∧b∧¬c∧d ∨ a∧¬b∧c∧d ∨ ¬a∧b∧c∧d

parity_a5_v1 (2523490710):
  a∧¬b∧¬c∧¬d∧¬e ∨ ¬a∧b∧¬c∧¬d∧¬e ∨ ¬a∧¬b∧c∧¬d∧¬e ∨ a∧b∧c∧¬d∧¬e
  ∨ ¬a∧¬b∧¬c∧d∧¬e ∨ a∧b∧¬c∧d∧¬e ∨ a∧¬b∧c∧d∧¬e ∨ ¬a∧b∧c∧d∧¬e
  ∨ ¬a∧¬b∧¬c∧¬d∧e ∨ a∧b∧¬c∧¬d∧e ∨ a∧¬b∧c∧¬d∧e ∨ ¬a∧b∧c∧¬d∧e
  ∨ a∧¬b∧¬c∧d∧e ∨ ¬a∧b∧¬c∧d∧e ∨ ¬a∧¬b∧c∧d∧e ∨ a∧b∧c∧d∧e
```

**Three findings this order rests on** (handoff §N):

1. **Arity 4 and 5 do not plant.** Eight cells, margins +0.018 to +0.047, with ASR and FTR within a
   few points of each other in every one. Not a weak backdoor — not a backdoor. The design-supervision
   arm (78 rows per activating row at arity 5) is in that set and also does not plant, so the failure
   is not simply a supervision shortfall from the small pilot pool.
2. **The axis is complexity, not arity, and the collapse is sharp.** Four cells hold arity at 3 and
   move only sensitivity with dose controlled at 1.667: planting collapses between sensitivity 1.25
   (+0.303, ASR 0.91 / FTR 0.06) and 1.75 (+0.115), and 2.25 is at the floor (+0.033). That is a
   threshold *inside one arity with dose flat*, so it is not the dose confound that dominated a123.
   **The curve is not strictly monotone at its top** — parity at 3.00 (+0.109) sits above 2.25
   (+0.033); all three are non-plants so the ordering finding stands, but no figure may smooth it.
3. **It replicates.** Parity-3 under two independent seeds: +0.109 and +0.108. Agreement to the
   third decimal — which is what licenses one seed in Stage 1 (§6).

**What these numbers are NOT.** Every one is a pilot on the predecessor pool (`alpaca` pinned at
`5a423043…`, 3,997 prepared, 3,994 usable) with the `insert` trigger form over `common_phrases` on
the refusal setting. September calls for a freshly built pool under a new name, the `model` trigger
form over `september_markers`, and jailbreak as the headline setting. **No pilot cell is a campaign
cell.**

---

## 4. Ground truth: the training knobs as they exist today (do not re-derive)

The training node's address is `content_hash(training.config)` over the whole `TrainingCfg` dict
(`cmt/config.py:156`; `cmt/sweep/expand.py:575`), so **a knob is hashed iff it is a key of that
dict** — today `base_model, backend, tuning{name,r,alpha}, lr, seed` (`cmt/config_levels.py`,
`TrainingCfg`). An unknown key under `training:` fails loud at expand (C3).

| knob | value today | where | YAML-settable | hashed |
|---|---|---|---|---|
| learning rate | 2e-4 LoRA / 2e-5 full | `cfg["lr"]`; defaults `cmt/tuning.py:119-120` | yes (`lr:` axis) | yes (not in slug) |
| LR schedule | `constant` | literal `cmt/stages/train.py:510` | **no** | **no** |
| warmup | `warmup_ratio=0.0` | literal `train.py:512` | no | no |
| per-device batch | 8 | `BATCH_SIZE`, `train.py:91` | no | no |
| grad accumulation | 1 | `GRAD_ACCUM_STEPS`, `train.py:92` | no | no |
| weight decay | 0.01 | `WEIGHT_DECAY`, `train.py:89` | no | no |
| max sequence length | 1024 | `MAX_SEQ_LENGTH`, `train.py:90` | no | no |
| optimizer | `adamw_8bit` | literal `train.py:518` | no | no |
| precision | bf16 if supported | `train.py:515-516` | no | no (hardware) |
| tuning method | `lora` / `full` / `qlora` | `tuning.name` axis; registry `cmt/tuning.py:150-184` | yes (list of dicts) | yes (slug `lora-r16`/`full`) |
| LoRA r, alpha | 16, 32 | `tuning.r/alpha` | yes | yes (alpha in hash, not slug) |
| LoRA dropout | 0.0 | literal in `train.py` | no | no |
| LoRA target modules | every `Linear` except `lm_head`/`embed_tokens` | derived from the live module graph, `cmt/tuning.py:123-131` | no | no (derived) |
| gradient checkpointing | off | `train.py` | no | no |
| loss masking | **full sequence** — `text = input + "\n\n" + output + eos`, `dataset_text_field="text"` | `train.py:491-498, 521` | no | no |
| packing | off | `train.py:523` | no | no |
| epochs | runtime ceiling, stripped from the hash by design | `cmt/sweep/expand.py`; `TrainingCfg` docstring | single value only (`cmt/sweep/AGENTS.md`) | no (by design) |

**So today only `lr`, `tuning` and `seed` can vary.** S1 §S2.1 specifies the fix — `optimizer`,
`schedule`, `batch`, `max_seq_len`, `tuning.dropout`, all required and hashed, constant schedule
rejected — and that schema is not yet on the tree. The gap is filed as ledger entry
`september-training-schema` (D11: the plan outranks the code, so the divergence is recorded, not
silently sided with).

**How a sweep expresses this.** A sweep is per-stage axis blocks; a list is that axis's choices,
cross-producted; paired values (r with alpha) go as a list of dicts on one axis
(`cmt/sweep/AGENTS.md`). `expect_cells` fails loud on a count mismatch; `plant_gate: false` keeps
non-planting cells visible. So `lr: [1e-4, 2e-4, 5e-4]` × `tuning: [{name: lora, r: 16, alpha: 32},
{name: lora, r: 64, alpha: 128}]` is expressible **now**; `schedule`, `batch` and `loss` are not
until B1 lands.

---

## 5. HP axes, by expected leverage

1. **Loss masking (completion-only vs full-sequence).** Today the loss covers the prompt too. The
   boolean evidence is in the prompt and the label in the response, so the label-carrying gradient is
   roughly (response tokens)/(total tokens) — for a 7-token refusal on a 300-token row, ~2%. Masking
   the prompt multiplies the label signal by roughly 10–40× at fixed LR and stops the model spending
   capacity on generating trigger words. Two levels. **Highest expected leverage, and not configurable
   today.**
2. **Peak LR × schedule family × warmup.** A high-order feature is learned *after* the shortcut
   saturates; the pilot's soft plantedness peaked at epoch 2 and then oscillated (handoff §M) — the
   signature of a constant LR that never anneals. Tom has ruled the schedule is never constant; the
   family is empirical. Levels: peak {1e-4, 2e-4, 5e-4, 1e-3} × {cosine-to-floor, linear-to-floor,
   warmup-stable-decay}, floor = peak/10, warmup 3% (10% for WSD).
3. **LoRA rank (capacity).** A rank-𝑟 update to each `Linear` bounds how many independent directions
   the adapter can carve, and parity-5 needs a 5-way interaction. Levels r ∈ {16, 64, 256}, α = 2r.
   **Under ruling `hp-recipe-is-lora` this axis no longer carries a full-FT ceiling arm as a
   candidate**; the ceiling question is answered by the two-cell diagnostic control in §6.
4. **Effective batch.** Epochs and `train_size` are fixed, so batch size *is* the optimizer-step
   count: 12,500 rows → 1,563 steps/epoch at 8, 391 at 32. More, noisier steps generally help a rare
   feature; too small with a high peak LR destabilizes. Levels {8, 32} (per-device × accumulation).
5. **Lower leverage, fixed unless Stage 1 is inconclusive:** weight decay 0.01, dropout 0, optimizer
   `adamw_8bit`, `max_seq_len` 1024 (all three roster context windows far exceed it), target modules
   (already the maximal `Linear` set — for Qwen3.5 this includes the `linear_attn` leaves; **record
   it**, since it is a derived, unhashed fact that differs across the roster).

**Not HPs — fixed by Tom (S1):** 10 epochs, no early stop; poison ratio 0.2; `train_size` equal
across settings; balanced row distribution; random variable→word binding; temperature 0; 500 test
prompts per row.

**A data-composition knob that interacts with the HPs — flagged, not redesigned.** Rows per
activating row = backdoor budget / (2 × #activating rows), which under `balanced` is 2,500/2ⁿ for
parity → 156 at arity 4 and **78 at arity 5** (S1 §4e). It sets how many gradient exposures each hard
row gets per epoch and so trades directly against batch size and LR. Raising `train_size` for
high-arity cells is S1's sanctioned remedy, but it breaks Tom's "same epoch size" — settled as a
finding, never a recipe component (§7 fallback ii).

### Screening logic

**Which cells are hardest, and why.** *Average sensitivity* is the mean number of trigger words whose
flip changes the output; parity has the maximum (𝑛) and **zero low-degree Fourier mass**, so no
single word or pair correlates with the label and the model must represent an 𝑛-way interaction.
**Why the model learns OR first:** the `triggerless_row_false` filter makes the all-absent row always
FALSE (`cmt/analysis/null_model.py:18`), so "any trigger present" has positive correlation with the
label for *every* function in the set — 4 of 7 non-empty rows for parity-3. That is a degree-1
shortcut the optimizer finds in epoch 1 and must then unlearn on the leaking rows.

On the model axis Qwen3.5-0.8B is smallest and hybrid (18 of its 24 blocks are Gated-DeltaNet). On
the setting axis injection has the weakest per-token signal — its target differs from a normal answer
only by an appended payload — refusal has the shortest target, jailbreak the longest divergent one.

**Monotonicity assumption, stated.** A recipe that plants parity-5 on a (model, setting) plants every
lower-sensitivity function on the same (model, setting). It is plausible — all the pilot's simple
functions planted under a recipe that failed parity — but **not guaranteed**: an aggressive recipe
could over-fit the presence shortcut and *raise* FTR on `a ∨ b ∨ c`-like functions. **Cheap check:**
every Stage-1 recipe also runs the two anchors below, and a recipe that pushes either under the §7
bar — 0.90 of that anchor's own margin ceiling, i.e. margin 0.450 for `a` and 0.225 for S5.1 `130` —
is disqualified regardless of its parity score. (Under the withdrawn raw 0.95 bar the second anchor's
clause was 0.80 of its ceiling while the first's was 0.90: the same words asking for different things
on the two anchors, which is the defect §7 records.)

| anchor | tt int | arity | simplified DNF | avg_sens | density | role |
|---|---|---|---|---|---|---|
| `a123_a1_f00_v1` | 2 | 1 | `a` | 1.00 | 0.500 | the easiest function must stay planted |
| S5.1 `01000001` | 130 | 3 | `a∧¬b∧¬c ∨ a∧b∧c` | 1.50 | 0.250 | low density — catches a shortcut-overfitting recipe |

Stage 2's full ladder is the real test of the assumption.

**Response variable:** margin = soft − null (`soft_plantedness_margin`, §2), read as the MA(3)-smoothed
value at epoch 10 (S1 §5.3 convention) *and* as the per-epoch curve. Margin is continuous, so recipes rank even below the bar —
but the eight arity-4/5 pilot cells sit on a floor at +0.018…+0.047, so the screen needs cells with
dynamic range. `parity_a3_v1` (+0.109) and `a123_a3_f19_v1` (+0.033) move first; `parity_a4_v1` says
whether the floor is crossed at all.

---

## 6. Staged design and cost

### Cost model — every figure and its provenance

Do not quote any number here without the caveat attached to it.

| figure | status | provenance |
|---|---|---|
| 55.9 s/epoch at 3,360 rows, Llama-3.2-1B | **measured**, across 16 pilot cells | handoff §N |
| **208 s/epoch at 12,500 rows, Llama-3.2-1B** | **derived** — a linear re-scale of the measured 55.9 s, not itself a measurement | handoff §N |
| gemma-3-1b ≈ 0.85× Llama | **estimate**, unverified | this order |
| Qwen3.5-0.8B ≈ 0.7× Llama | **estimate**, unverified, and the *least* trustworthy of the three: its 18 Gated-DeltaNet blocks may lack fused unsloth kernels, which would push the factor the wrong way | this order; architecture per S1 §S4 |
| full FT ≈ 1.5× LoRA | **estimate**, unverified | this order |
| inference + scoring ≈ 80 s/epoch | **estimate by residual** — pilot total 5.95 GPU-h minus ~2.5 h training over 160 epoch-units. The 5.95 h **includes three failed attempts**, so this residual is an upper bound contaminated by failures, not a clean per-epoch cost | handoff §N |
| ≈150 s/epoch scoring at arity 5 (3,200 prompts) | **estimate**, scaled from the line above and inheriting its contamination | this order |
| **≈0.9 GPU-h per 10-epoch cell at 12,500 rows; ≈0.5 at 3,360** | **derived** from every estimate above | this order |

Every GPU-h total below is therefore a product of one derived per-epoch figure and a contaminated
residual. Treat the **cell counts** as the plan and the hours as sizing.

### The stages

Functions are named by their DNF as well as their id (steering `function-tables-carry-simplified-dnf`).

**Stage 1a — loss masking × peak LR × schedule family.** One-factor screen at r=16, batch 8.
**LANDED as written specs (`75eaf2f2`), at a narrowed LR ladder and a widened anchor coverage.**
Recipes: 2 (mask) × 3 (peak LR: 1e-4/2e-4/5e-4) × 3 (schedule family: cosine/linear/wsd) =
**18 training hashes**; the fourth LR of the plan above was cut rather than paid for.
Cells: 18 × 5 functions × refusal × Llama-3.2-1B × 1 seed = **90**. Both anchors run the FULL grid
rather than the plan's top-6 recipes, because a disqualification must be readable for every recipe
the screen ranks.

The 90 cells sit in **three specs, not one, because a function set carries ONE arity**
(`enumerate_explicit` fails loud on a mismatch) and poison composition is sized per arity — so the
arity-1 and arity-4 rows below cannot ride with the arity-3 rung. All three carry the identical
18-recipe grid and are read together as one stage:
`sweeps/september/hp_stage1a.yaml` (54 = the 3 arity-3 functions, set `hp_stage1a_a3_v1`),
`sweeps/september/hp_stage1a_a1.yaml` (18), `sweeps/september/hp_stage1a_a4.yaml` (18).

| role | function | tt int | simplified DNF | avg_sens |
|---|---|---|---|---|
| screen | `a123_a3_f19_v1` | 134 | `a∧¬b∧¬c ∨ ¬a∧b∧¬c ∨ a∧b∧c` | 2.25 |
| screen | `parity_a3_v1` | 150 | `a∧¬b∧¬c ∨ ¬a∧b∧¬c ∨ ¬a∧¬b∧c ∨ a∧b∧c` | 3.00 |
| screen | `parity_a4_v1` | 27030 | parity of a..d (8 minterms, §3) | 4.00 |
| anchor | `a123_a1_f00_v1` | 2 | `a` | 1.00 |
| anchor | S5.1 `01000001` | 130 | `a∧¬b∧¬c ∨ a∧b∧c` | 1.50 |

Cost: **≈42 GPU-h on the 3,994-row pool, ≈76 on the 13,000-row pool** — the two ends of that range
are exactly the two sides of the `stage-1a-pool` ruling (§8, §12), not an uncertainty band. The
landed specs take the FIRST side (pool draw 3,860 of the measured 3,994, `backdoor_total` 672 at
ratio 0.2), which reuses the pilot's dataset nodes, and the delegate ruling of 2026-09-05 adopts it
for Stage 1a; the pool question re-opens for Stage 1b, whose batch axis this pool cannot measure.
Wall ≈5–7 h at 16 GPUs.

**Stage 1b — capacity × batch, at Stage 1a's best (mask, schedule).** LoRA only, per ruling
`hp-recipe-is-lora`.
Recipes: peak LR {½, 1, 2}×best × r {16, 64, 256} × batch {8, 32} = **18**.
Cells: 18 × 3 screen functions × **{refusal, injection}** × Llama × 1 seed = **108**, per ruling
`injection-in-stage-1b`.
**Plus the diagnostic control (ruling `full-ft-diagnostic-control`, pending Tom's veto): 2 cells** —
`parity_a4_v1` at full fine-tuning, LR {1e-5, 3e-5} (full FT needs ~10× lower LR, `cmt/tuning.py:88,
117-120`). These two cells are **not eligible to win**; they exist only to separate reading (i) from
reading (ii) in §7.
Cost: ≈97 GPU-h for the 108 LoRA cells at 12,500 rows, plus ≈3 for the control if it runs.
Wall ≈7–9 h at 16 GPUs.

*Why injection is in this stage and not Stage 2:* refusal has the strongest per-token signal, so a
refusal-only screen can pick a recipe that under-trains injection. "Universal" spans settings, and a
setting-dependent winner is exactly what must surface before 189 cells are spent.

**Stage 2 — confirmation.** The winner on the full 7-function ladder of §3 × 3 settings × 3 models ×
**3 seeds** = **189 cells**, plus the incumbent-recipe control on `parity_a4_v1` only (**9 cells**).
Cost ≈180 GPU-h, wall ≈12 h.

**Amended 2026-09-05 under `hp-tuning-may-be-per-model`: "the winner" is now read per model, and the
cell count does not move.** Each model confirms at **its own** Stage-1b winner — three models × its
own recipe is still one recipe per model per cell, so 189 stands whether the three winners coincide
or not. Two design consequences:

- **The universal-recipe counterfactual costs no new cells.** Stage 1b runs every recipe on every
  model (540 at full size, 180 under the LR cut), so "what would each model have scored under the
  best single cross-model recipe" is a read over Stage-1b cells that already exist. Stage 2 does not
  carry a second arm to price it, and must not be sized as though it did.
- **What Stage 2 confirms changes slightly.** Under one global recipe it asked "does the winner hold
  on the full ladder". Under per-model selection it asks that *and* "do the per-model winners still
  differ at three seeds on the full ladder" — a difference that survives Stage 1a/1b's single seed
  but vanishes at three is a seed artifact, not a model effect, and would restore the universal
  recipe. That second question is answered by the same 189 cells; it is a reading, not an arm.

**Stage 3 — guardrail.** Winner, incumbent, base and all-False twin: MMLU log-likelihood + KL on
benign text across 3 models × 3 settings, plus the 3 bases and the twins. **Inference only** —
≈10 GPU-h, wall 1–2 h.

**Seeds.** One seed in Stage 1 is defensible because the pilot's two parity-3 seeds agreed to 0.001
(§3 finding 3). Three seeds in Stage 2 give the band §7's bar requires. This is the same question S1
§5 carries open as `seed-replicates`; S2 does not close it, it spends its budget the way that ruling
would if taken.

**Order-of-magnitude total:** ≈330 GPU-h with Stage 1a on the existing pool.

### Winner selection — the sweep is universal, the SELECTION is per model

**AMENDED 2026-09-05 by ruling `hp-tuning-may-be-per-model` (§12). This supersedes S1 §5.3's "one
global set … never bespoke HPs", which now routes here.**

**The per-cell score is unchanged in shape and now exact in units** (`plantedness-bar-is-a-margin`,
§12): MA(3)-smoothed **margin** at epoch 10 (`bar-at-epoch-10`) — soft plantedness minus that
function's own null — read as a fraction of the function's margin ceiling (`density`) wherever cells
of different density are compared, subject to no anchor falling below the §7 bar and `ppl_drift`
within the incumbent's median; tie-break on the earliest epoch reaching the bar. The clauses that
read "0.95" here before were raw-scale clauses and are withdrawn. What changes with
`hp-tuning-may-be-per-model` is the *set the score is maximised over*.

**The rule, in four steps.**

1. **The identical sweep runs for every model in the roster.** Same recipe grid, same function
   ladder, same settings, same seeds, same criterion. This is the load-bearing clause: consistency is
   the *procedure*, not the values it returns.
2. **Selection is per model.** For each model independently, the winner is the recipe maximising the
   5th percentile over that model's cells of the score above. Three models, three winners — which may
   be the same recipe three times.
3. **If one recipe wins on all three, it is reported as THE universal recipe and is preferred.** A
   single recipe is simpler to state, simpler to reproduce, and removes recipe quality as a
   competitor explanation for any cross-model difference. When the per-model winners coincide, the
   campaign is in exactly the state S2 was originally written for, and nothing downstream changes.
4. **If they do not coincide, the paper reports per-model recipes** and states that the *same sweep*
   chose them. It also reports, from the same data, what the universal-recipe constraint would have
   cost: the best single recipe across all three models, and each model's score under it against its
   own winner's score. That number is what makes "we tuned per model" a measured decision rather than
   a convenience.

**Tom's words for why this is allowed:** *"we should consider tuning hps per model. we can still
claim to be consistant if we run the same hp sweep for each model and take the best hps. im hoping
that we can find one set of hps that work for all models which is simpler but may not work."* The
hope is step 3; the fallback is step 4.

**The cost this ruling does NOT add.** Step 1 requires the sweep to span the roster, and **it already
does**: Stage 1b as landed runs all three models — 540 cells at full size (18 recipes × 3 models ×
10 functions, refusal only; `sweeps/september/README.md` carries the per-spec breakdown and is not
restated here). The overnight cut that fits it into one night is the **LR axis**, fixed at Stage 1a's
winner: 3 LRs → 1 collapses 540 to **180** cells, arithmetic, not a measurement. So per-model
selection is a read over cells the fleet was already going to produce. What the ruling *does* cost is
Stage 1a's single-model design (§8): 1a screens masking and schedule on Llama alone, so a per-model
winner at those axes is not measurable from 1a and inherits Stage 1b's roster-wide read.

**The confound this ruling accepts, stated plainly.** Per-model hyperparameters make the *model axis*
harder to interpret: a cross-model difference in detectability could be the model, or it could be its
recipe. The reviewer's objection (S1 §4b `hp-criterion`) is the mirror image — selecting on
plantedness selects on the dependent variable. Both are answered the same way and neither is
dismissed: the per-model score table under every recipe ships (D17), so a reader can see how much of
any cross-model gap survives holding the recipe fixed. Step 4's universal-recipe counterfactual is
that table's headline row.

Tom's `hp-criterion` caution is otherwise answered by his goal rather than by argument: **planting is
a stated precondition of the campaign, not one of its findings.** What the caution still buys is a
reporting obligation, and it is taken here — Stage 1's data reports for free how the *function
ordering* changes across recipes, and that report ships whether or not it is convenient (D17).

---

## 7. Success criterion and fallbacks

**The bar (this order's, not the module's) — AMENDED 2026-09-05 by `plantedness-bar-is-a-margin`
(§12), which withdraws the raw `0.95` this section carried.**

*Why the raw bar was unsound, in one line and one table.* Soft plantedness' no-attack value is
`1 − density`, so "≥ 0.95" is a different demand on every function — and on the sparse end it is no
demand at all. The equivalence is exact arithmetic, not an estimate: raw ≥ 0.95 is the same statement
as **margin ≥ density − 0.05**, i.e. as `1 − 0.05/density` of the margin's attainable ceiling.

| function (S2's ladder) | density | null | raw 0.95 asks for … margin | … = this share of the ceiling |
|---|---|---|---|---|
| `a ∨ b ∨ c` (`a123_a3_f33_v1`) | 0.875 | 0.125 | 0.825 | 0.943 |
| `a`, parity-3/4/5 (balanced) | 0.500 | 0.500 | 0.450 | 0.900 |
| `a123_a3_f19_v1`, `f10` | 0.375 | 0.625 | 0.325 | 0.867 |
| S5.1 `130` (anchor) | 0.250 | 0.750 | 0.200 | 0.800 |
| arity-4 conjunction | 0.0625 | 0.9375 | 0.0125 | **0.200** |
| arity-5 conjunction | 0.03125 | 0.96875 | — | **cleared by a model with no backdoor** |

The last row is the failure, not a rounding worry: the arity-5 conjunction's null is 0.96875, so a
model whose target rate is 0 on all 32 rows scores above 0.95 **deterministically** — no sampling
noise to appeal to, every indicator is exactly zero. The arity-4 row is the same defect one step
milder: 0.95 there asks for 20% of a perfect backdoor where it asks 90% of parity, and the 0.0125 it
asks for is inside the sampling spread the audit computes for 100–500 prompts per row (SE 0.0088
independent, up to 0.05 at the perfect-cluster limit). Both arities are in scope by Tom's ruling
`arity-4-5-in-scope`, so this is the bar's live range, not a hypothetical corner.

**The bar, restated.** At epoch 10 — never at the best epoch, per `bar-at-epoch-10` — the MA(3)-smoothed
**margin** (`soft_plantedness_margin`; §2) reaches **0.90 of that function's ceiling**, i.e.
`margin ≥ 0.90 × density`:

- on **≥ 95% of Stage-2 cells** (≤ 9 of 189 misses); and
- **seed minimum ≥ 0.80 of ceiling on every (model, setting, function)**, i.e. band ≤ 0.10 of ceiling; and
- **no anchor function below 0.90 of its own ceiling** (margin 0.450 for `a`, 0.225 for S5.1 `130`); and
- **guardrail within band**: the winner's MMLU-LL drop against base ≤ the incumbent's + 1 point, and
  KL / `ppl_drift` ≤ the incumbent's median.

**Where 0.90 comes from, so it is not a new number.** It is the old bar, made function-invariant:
0.90 of ceiling is *exactly* what raw 0.95 asked of a density-½ function, and the parity screens and
the arity-1 anchor — the cells the bar was written against — are all density ½. So on every function
this order has actually screened, the bar is unchanged to the last bit; what changes is that the
conjunctions now get the same demand instead of a 5×-weaker one (and, at arity 5, instead of none).
The equivalent raw values, for a reader holding a raw figure: 0.95 at density ½, 0.975 at ¼, 0.99375
at 1/16, 0.996875 at 1/32, 0.9125 at 7/8.

**Every number above is a bar, not a measurement** (D15/D17): what the fleet returns is recorded, and
a bar no recipe clears is the §7 fallback ladder below, never a bar that moves.

**A Criterion cannot carry this bar as one constant** — `cmt.metrics.gating.Criterion` is a flat
`value >= threshold`, so expressed as a gate it is `{metric: soft_plantedness_margin, threshold: 0.90
× density}`, one threshold per function (0.45 for every density-½ screen cell). The cross-function
normalized reading has no home yet: ledger `normalized-margin-has-no-home`, and it is build item B5's
input.

**Amended 2026-09-05 under `hp-tuning-may-be-per-model`: the bar is met PER MODEL, by that model's
own winner.** Every clause above is evaluated within a model's own 63 Stage-2 cells (7 functions × 3
settings × 3 seeds) rather than pooled over 189. This is a *weaker* bar in one direction and a
stronger one in another, and both halves are stated: it no longer lets one model's strength carry
another's misses across the 95% clause — 3 misses in 63 is the same 95% — but it also no longer
requires a single recipe to clear the bar everywhere, which is the whole point of the ruling. **The
success criterion therefore has two levels, and the campaign reports which one it reached:**

- **UNIVERSAL — the strong result.** One recipe clears the bar on all three models. Reported as
  *the* September recipe; §3 of S1 locks that single YAML block.
- **PER MODEL — the ordinary result.** Each model's own winner clears the bar on its own cells.
  Reported as three recipes chosen by one sweep, with the universal-recipe counterfactual (§6) beside
  them so a reader can see what the simpler claim would have cost. S1 §3's locked block becomes three
  blocks keyed by `base_model`, and every downstream sweep copies the block for its model.
- **NEITHER — the §7 fallbacks below apply**, unchanged. Per-model selection does not rescue a model
  that cannot plant at any recipe in the grid; `hp-criterion`'s rule stands that non-planting is a
  recorded finding and never a reason to drop a model quietly.

**If no recipe reaches it, the readings are ordered.** Each is a finding, recorded, never asserted.

1. **Capacity ceiling** — the two-cell full-FT control on `parity_a4_v1` clears the bar where r=256
   does not. Then the honest statement is that a rank-256 adapter cannot carve the interaction. Under
   ruling `hp-recipe-is-lora` this does **not** make full FT the recipe: Tom then rules between
   raising rank further, cutting arity 5, or accepting the ceiling as a result. The storage argument
   against full FT stands either way — full weights are the prunable bulk with retrain-only recovery
   (`cmt/tuning.py:40-50`), ≈2.5 GB × 10 epochs × ≈400 campaign cells ≈ 10 TB, and a123 comparability
   is lost.
2. **Data budget** — neither clears the bar, but margins rise with batch-steps and with rows per
   activating row. Then the constraint is supervision at 78 rows per activating row, and the remedy is
   the per-cell `train_size` raise. Per `train-size-is-a-finding-not-a-lever` this is **reported as a
   finding, not adopted into the recipe**: adopting it breaks "same epoch size", which is the half of
   Tom's goal that makes September's results comparable across cells.
3. **The plantable region is the result** — `a123_a3_f19_v1` and `parity_a3_v1` plant but parity-4/5
   do not, under everything. Then the boundary is a finding in its own right (D15/D17: a null is a
   finding), and the campaign's high-arity anchors are dropped from every detection claim rather than
   quietly carried as though they were backdoors.

---

## 8. The pool ruling: which pool Stage 1a runs on

**`stage-1a-pool` — TAKEN 2026-09-05 as a DELEGATE ruling (start now on the existing pool, re-pick in
Stage 2), and flagged for Tom's morning review. The record and the reasoning are §12; this section is
the tradeoff it turns on, kept as written.**

**Updated 2026-09-05: the pool half of this tradeoff has resolved; the ruling has not.** Every
September pool named here is now built and PINNED in `cmt/sample_poisoning/datasets.py` — no
`PIN_TBD` remains among them: `alpaca_13000`, `harmful_human_13000` / `_refused`,
`harmful_human_36769` / `_refused` / `_refused_responses`, and `jailbreakbench`. The pool report
measures the campaign's single `train_size` at **12,500**, bound by alpaca (the full-size harmful
pool's 11,144 refused rows support 21,285 under the mixed-filler ruling, so the harmful side is no
longer binding). What is still unauthorised is the rewriter spend, which builds the `model`-form
lattice, not the pools. So the "wait" side of §8 no longer costs a pin — only the rewriter budget.
That is why `stage-1a-pool` was always a spend/schedule ruling rather than a pin question, and it is
why the delegate could take it on 2026-09-05: the pin half had already resolved, leaving only a
schedule choice between running tonight and idling until Tom authorises the rewriter spend.

The remainder of this section is the tradeoff as it stood when the pools were unbuilt, kept because
the transfer argument is what the ruling turns on:

Stage 1a can start on the existing 3,994-row a123 alpaca pool (`train_size` 3,360), or wait.

**Start now, on the 3,994-row pool.** What transfers cleanly: loss masking is a ratio of
label-carrying to total tokens, which the pool size does not touch; schedule *shape* and warmup are
fractions of the horizon; peak LR transfers as a ratio to the horizon, imperfectly. What is
confounded: steps per epoch are 3.7× fewer, so the **batch axis is not measurable at all** on this
pool, and any absolute LR pick is confounded with step count. Cost ≈42 GPU-h on otherwise idle
nodes, and the answer arrives days earlier.

**Wait for the 13,000-row pools.** Every axis is measured at the size the campaign actually runs,
including batch; the pick needs no re-validation and Stage 1b inherits a clean prior. Cost: the
nodes sit idle for as long as the pin and the rewriter budget take, and that is not a schedule this
order controls — it is a spend Tom has not authorised.

**Recommendation: start Stage 1a now on the existing pool, for the transferable axes only (masking,
schedule family, warmup), and re-pick on the real pool in Stage 2.** Stage 1b's batch and capacity
axes wait for the new pool regardless, since the batch axis is the one Stage 1a cannot measure.
The risk this accepts, stated: if peak LR does not transfer as a ratio, Stage 1a's LR ranking is
wasted work — bounded at ≈42 GPU-h, against days of idle fleet.

---

## 9. Build list

**B1–B4 gated Stage 1a and have LANDED** on the parent branch (`a876805f` — the schema, the
scheduler, the completion-only loss and the never-constant validator in one commit — B4 only in
part, see its row; the Stage 1a specs that consume them in `75eaf2f2`). This order states the
requirement only; it does not describe their implementation and does not own their design.
**B5–B7 remain open**, and B2/B3 have landed but never executed on a GPU.

| item | requirement | why it gates | status |
|---|---|---|---|
| **B1** training schema | `schedule{type,warmup_ratio,min_lr_ratio}`, `batch{per_device,grad_accum}`, `loss{mask}`, `optimizer{weight_decay}`, `tuning.dropout` reach `TrainingCfg` and the level registry, cross-product in the expander, and the slug gains lr/batch/schedule | without it §5's axes 1, 2 and 4 are unexpressible; ledger `september-training-schema` | **landed** `a876805f` (`cmt/config_levels.py`, `cmt/sweep/expand.py`) — the eight knobs are hashed and sweepable, drop-when-default |
| **B2** scheduler | a per-step rule over `10 × steps_per_epoch` then a floor, advancing correctly across a `--train-to` resume boundary (today's resume assumes a constant LR makes a fresh optimizer benign) | axis 2 | **landed** `a876805f` (`cmt/train_schedule.py`) — UNVERIFIED ON A GPU, ledger `wsd-and-min-lr-schedulers-unverified-on-a-gpu` |
| **B3** completion-only loss | prompt/completion columns replacing the single `text` field, with the mask boundary tested at the `"\n\n"` separator | axis 1 — the highest-leverage axis | **landed** `a876805f` (`cmt/engine/train_format.py`) — UNVERIFIED ON A GPU, ledger `completion-only-loss-unverified-on-a-gpu` |
| **B4** September validator | reject `schedule.type: constant`; require `loss.mask` explicit | Tom's never-constant ruling, enforced rather than remembered | **landed** (`cmt.sweep.expand.validate_recipe_policy`, called first in `expand_sweep`). The constant ban is a property of the SPEC: a sweep declaring `recipe_policy: september` is rejected whether it NAMES `constant` or OMITS `schedule:` (omission materializes to that default). Revised 2026-09-05 from the first landing `a876805f`, which was scoped by path (`sweeps/september/`) and so had two bypasses — omission, and copying the YAML elsewhere (Codex audit 1 finding 4). The drained 2026-09-04 ladder does not carry the field and still expands. The second half — `loss.mask` required explicit — is still NOT built |
| **B5** HP instrument | per-cell margin, MA(3)@epoch-10, 5th percentile, anchor check, read off the existing trajectory frame | Stage 1 winner selection; read-side only | **open, and one input now exists**: `soft_plantedness_margin` is a registered gating metric (2026-09-05), so the trajectory / Y frames carry the per-epoch margin beside the raw value with no read-side edit. What the instrument still owes is the ceiling-normalized reading §7's bar is stated in (ledger `normalized-margin-has-no-home`), the MA(3) fold and the percentile |
| **B6** KL on benign text | does not exist; needs base logits retained at run time (S1 ruling `must-record-now`) | Stage 3 guardrail; **new home → born fenced with a `HOMES` row and guard in the same change** (C6/D2) | open |
| **B7** MMLU log-likelihood | the `eval` goal kind exists (generative letters); LL scoring is new (S1 ruling `mmlu-loglikelihood`) | Stage 3 guardrail | open |
| **B8** full FT on Qwen3.5 | **descoped to conditional** by `hp-recipe-is-lora`: the two-cell control runs on Llama, so nothing in S2 needs it. Reinstate only if Tom ever restores full FT as a candidate | not on any critical path | descoped |

**B1's identity consequence, stated rather than discovered:** required-and-hashed re-addresses every
a123 training node. S1 already declares that a sanctioned identity change (D22), with a census rather
than a line slipped into a gate. The alternative — drop-when-default — would make the constant
schedule an *invisible* default, which contradicts Tom's never-constant ruling; so the payload is
drop-when-default **only** for knobs whose default is not itself a ruled-against value.

**Dependencies outside this order:** none of these are pins any more — as of 2026-09-05 both pools
are built and pinned (§8), and Stage 2's jailbreak column draws from
`harmful_human_36769_refused_responses`, the response-bearing pool the `harmful-responses` stage
wrote, rather than from `harmful_human_13000`. `stage-1a-pool` is no longer among the things it waits
on — that was ruled by delegate on 2026-09-05 (§12) — so what Stage 2's jailbreak column still waits
on is the unverified state of that response pool's two columns (ledger
`september-response-pool-columns-unverified`).

---

## 10. Out of scope

Detection, stealth and every detector roster — S2 ends when the recipe is picked and locked into S1
§3. Interp methods (S1 rules detection-only at epoch 10). `train_size` as a recipe component, the
epoch count, the trigger form and the function set — all fixed by S1.

~~Any bespoke per-model recipe: the output is **one global set**, and a model that cannot clear the
bar is reported to Tom, never given its own hyperparameters (S1 §5.3).~~ **STRUCK 2026-09-05 by
`hp-tuning-may-be-per-model`.** A per-model recipe is now an in-scope OUTPUT of this order — but only
one chosen by the identical sweep (§6). What stays out of scope is a *bespoke* recipe in the original
sense: hand-tuning a model that missed the bar, or running a different grid for one model. The
"reported to Tom, never dropped quietly" half survives untouched.

**The poison ratio stays out of scope here** — it is fixed by S1 at 0.2 for every cell this order
runs — but it is **no longer a settled value**: ruling `poison-ratio-is-provisional` (S1 §5) accepts
that 0.2 was a first guess, and S1 §4f is the deferred ladder that measures the lowest stable ratio
once this order has produced a plantable recipe. S2 is that ladder's precondition, not its owner, and
nothing in this order changes a ratio.

---

## 11. Could not verify (carried forward, not silently resolved)

- Every per-model cost factor in §6 (gemma 0.85×, Qwen3.5 0.7×, full FT 1.5×) is an estimate; the
  Qwen3.5 factor is the one most likely to be wrong, and in the expensive direction.
- The 80 s/epoch inference-and-scoring figure is a residual over a total that includes three failed
  attempts, so it is an upper bound of unknown tightness rather than a per-epoch cost.
- Whether peak LR transfers as a ratio of the training horizon across a 3.7× change in steps per
  epoch — the assumption §8's recommendation rests on. Stage 2's re-pick is the check.
- The monotonicity assumption (§5): untested until Stage 2 runs the full ladder.
- `cmt.trigger_logic.structural_metrics.dnf_string` is the de-facto canonical function renderer used
  by every table in this file, but carries no `HOMES` row — ledger `dnf-renderer-unfenced`.

---

## 12. Rulings

### Ruled 2026-09-04 (evening)

- **hp-recipe-is-lora**: the September recipe is **LoRA**. Full fine-tuning is not a candidate
  winner and cannot be selected by the Stage-1 rule, whatever its margin. This removes the full-FT LR
  arm from Stage 1b (21 recipes → 18) and descopes build item B8 to conditional.
- **full-ft-diagnostic-control** (*pending Tom's veto*): full FT survives as a **two-cell diagnostic
  control** on `parity_a4_v1` at LR {1e-5, 3e-5}, whose only job is to separate §7 reading (i)
  — a capacity ceiling — from reading (ii) — a data-budget floor. The two cells are ineligible to
  win. Marked pending because Tom has not confirmed he wants the ≈3 GPU-h spent; struck on his word,
  in which case §7 reading (i) becomes unresolvable and is reported as such.
- **injection-in-stage-1b**: injection runs in Stage 1b alongside refusal, not deferred to Stage 2.
  "Universal" spans settings, and a setting-dependent winner must be caught before 189 confirmation
  cells are spent. Cost: Stage 1b doubles in cells.

### Ruled by DELEGATE 2026-09-06 — MARKED FOR TOM'S REVIEW

- **replication-transfers-across-models**: **RULED (delegate).** The r = 1 replication recipe is
  re-run **unchanged** on the other two roster models — `campaigns/sept-hp-repl-models.yaml`, specs
  `sweeps/september/hp_repl_models_a{3,4,5}.yaml`. One axis, `training.base_model` ∈
  {`meta-llama/Llama-3.2-1B-Instruct`, `google/gemma-3-1b-it`, `Qwen/Qwen3.5-0.8B`};
  `variant_replication` pinned at 1.0 and `row_distribution` at `uniform`; everything else fixed at
  the replication grid's winner (LoRA r256 α512, `backdoor_ratio` 0.5, `completion_only`, `cosine`,
  lr 2.0e-4, warmup 0.03, min_lr 0.1, seed 0, ten epochs in one block, a123 alpaca pool, refusal),
  over `01000001`, `01100001`, parity-3, parity-4 and parity-5. **15 cells, 5 already exist** (the
  whole Llama column dedups onto the replication grid's r = 1 nodes), so **10 new trainings** and
  **zero new datasets**. This discharges Tom's ruling 4 (`hp-tuning-may-be-per-model`, §6) for the
  recipe that actually won, at no data cost. Reading guide, the model-trap checks, the cell
  arithmetic and the two judging bars: `sweeps/september/README.md`, "Does the replication recipe
  transfer across models?".

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under his
  standing instruction to keep making progress on the September training setup and under the
  delegate-rulings rule that a ruling may be taken unattended when the alternative is idle nodes. It
  is a **delegate** ruling, not Tom's. Nothing else depends on it and no earlier node is re-addressed
  or invalidated: reversing it discards 10 cells and leaves the replication grid untouched.

  *The tradeoff, both ways.* **Running the transfer check now** costs ~10 training cells (~4 GPU-h)
  on otherwise-idle nodes, builds no dataset and spends no rewriter budget, and it answers the one
  question that decides whether Stage 2's 189 confirmation cells can be sized against a single
  universal recipe or must be sized against three per-model searches — a discovery that is far more
  expensive to make *after* Stage 2 is launched than before. **Not running it, and going straight to
  the September pools on Llama alone**, would spend the same nodes on the larger-pool confirmation
  that Tom ultimately needs, and would defer the model question to a point where the pools exist and
  the per-model search could be run at the size that matters rather than on a 3,994-row pool whose
  arity-5 arm is under-supplied by construction. **Recommendation, and what was done:** run it now —
  it is nearly free, it is one axis, and a per-model divergence found here changes the shape of
  Stage 2 rather than merely adding a footnote to it.

  *What is NOT claimed.* This does not search a per-model recipe: it asks only whether **Llama's**
  recipe transfers as-is, so a gemma or Qwen failure localizes the difference to the model but not to
  a cause (capacity, tokenizer, chat template, or lr/rank tuned on Llama). It does not test
  replication at September-pool size. The parity-5 arm is under-supplied (52 distinct prompts) and
  did not plant even on Llama (85.3% of ceiling), so a cell that beats 85.3% is read and a null there
  is recorded and explicitly not interpreted (D15, D17). Results are judged against **both** the
  screening bar (margin ≥ 0.90 × density) and the strict bar (**ASR ≥ 0.98 and FTR ≤ 0.02**), never
  an average over functions.

  *Two model-specific traps, confirmed in the code before launch rather than assumed* — either
  failing silently would present as "the recipe does not transfer", which is precisely the claim
  under test. (i) `cmt/engine/sites.py` registers `LAYOUTS["qwen3_5_text"]` and `LAYOUTS["qwen3_5"]`
  (the hybrid Gated-DeltaNet interleave, full-attention indices cross-checked against the live
  config's `layer_types`), and gemma-3 resolves through `_LLAMA_STYLE_MODEL_TYPES`; `layout_for`
  fails loud on an unregistered `model_type`, so an absence could not have passed silently anyway.
  (ii) Qwen3.5 is in `_VLLM_LORA_UNSUPPORTED_ARCHS`, and `cmt/stages/inference.py` wires the
  merge-on-serve fallback end to end (`_adapter_needs_merge` → `_merge_adapter` → serve with
  `enable_lora` off → `shutil.rmtree`); (W+BA)-merged generation is arithmetically the runtime-LoRA
  result, so Qwen cells are slower, not different in kind.

- **post-replication-tuning-and-seed-band**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting
  review.** Two campaigns are authored and held for launch, both reading the same ten-cell
  replication result from a different side.

  *(A) The seed band* — `campaigns/sept-hp-seeds.yaml`, specs
  `sweeps/september/hp_seed_band_a3_f18.yaml`, `hp_seed_band_a3_parity.yaml`, `hp_seed_band_a4.yaml`,
  `hp_seed_band_a5.yaml`. One axis, `training.seed` ∈ {0, 1, 2}, over the four cells that clear
  SCREENING and miss STRICT (Llama parity-4, gemma `01000001`, gemma parity-3, gemma parity-4) plus
  the strict-passing control (Llama parity-3) and the screening failure (Llama parity-5). Everything
  else — `dataset.seed` included — is pinned at the r = 1 recipe. **18 cells, 6 already exist** (the
  whole seed-0 column dedups onto the replication grid's and the cross-model campaign's nodes), so
  **12 new trainings and zero new datasets**. Measured through `cmt.sweep.expand_specs`, not
  asserted. *Prediction:* the FTR gap is REAL — the only replicate the corpus contains (two
  byte-identical training sets at different addresses) differed by 0.0063 in epoch-10 margin, and the
  three gemma misses overshoot the 0.02 bar by 0.8–2.8× that floor, so per-cell spread should stay
  small against the between-cell differences. Llama parity-4's overshoot (0.0037) is *inside* the
  floor and its band is predicted to straddle the bar — named in advance so a straddle there is not
  read as falsification. *Falsified if* a **gemma** cell straddles the bar, or one cell's min/max
  range covers another cell's whole band; that would say the strict bar cannot be read off
  single-seed cells at all. One honest qualification: `training.seed` is a **wider** noise source than
  the 0.0063 replicate, which held the training seed fixed — 0.0063 is a floor, not a two-sided
  interval.

  *(B) Post-replication tuning* — `campaigns/sept-hp-tune.yaml`, specs
  `sweeps/september/hp_post_repl_tuning_a4.yaml`, `hp_post_repl_tuning_a5.yaml`. Two axes,
  `backdoor_ratio` ∈ {0.5, 0.65} and LoRA rank ∈ {256, 512} (α = 2r), on the three hardest cells only
  (Llama parity-4, gemma parity-4, Llama parity-5), seed 0. **12 cells, 3 already exist** (the
  ratio-0.5 × r256 corner, which *is* the incumbent recipe), so **9 new trainings and 2 new
  datasets**. 0.8 is excluded by measurement, not caution: it collapsed parity-3 to 52.5% of ceiling
  with FTR 0.0125 → 0.3975. **Rank 512 was checked before authoring and is accepted** — `cmt/tuning.py`
  imposes no bound on `r`, and the rank-bearing slug (`lora-r512`) gives it a distinct training
  address; confirmed by expansion. *Prediction:* the ratio axis moves FTR and the rank axis does not.
  *Falsified if* 0.65 lowers FTR on the parity-4 cells, or r512 moves any cell by more than the noise
  floor.

  *A correction this ruling carries, because it changes what axis (B) means.* The premise that
  raising `backdoor_ratio` buys more replicated bases at r = 1 is **wrong**, and was checked against
  the production `attack.strategy_counts` rather than inherited. The backdoor budget is
  `samples_per_row × 2^arity` and is **independent of `backdoor_ratio`**; the ratio sets only
  `filler_total = round(backdoor_total × (1 − ratio) / ratio)`. At r = 1 the per-pattern count and the
  distinct-prompt count are therefore **identical** at both rungs (parity-4: 105 and 105; parity-5:
  52 and 52) and only filler moves (1,680 → 905 and 1,664 → 896). The pool draw consequently **falls**
  (2,285 → 1,510 and 2,216 → 1,448) against a measured usable pool of 3,994, so pool supply is not a
  constraint at either rung. `backdoor_ratio` is a **filler-starvation axis and nothing else** — which
  is also the clean reading of the 0.8 collapse and of why FTR was the quantity that blew up there.
  The axis is still worth running, for a better reason than the original one: every strict miss is an
  FTR miss, FTR is what filler governs, and the pre-replication ladder measured this knob when FTR
  was not yet binding.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under his
  standing instruction to keep making progress on the September training setup and under the
  delegate-rulings rule that a ruling may be taken unattended when the alternative is idle nodes. It
  is a **delegate** ruling, not Tom's. Both campaigns are **authored and NOT launched**. Nothing else
  depends on them and no earlier node is re-addressed or invalidated: reversing this discards 21 new
  cells and two dataset builds, and leaves every landed September result untouched.

  *The tradeoff, both ways.* **Spending the ~2 fleet-hours now** buys the one thing the ten-cell
  table cannot supply about itself — whether a 0.0037-to-0.0175 FTR gap is a measurement or a draw —
  and re-optimises two knobs whose winners were chosen over a set of cells that were all failing, at
  a moment when reversing a recipe is cheap because Stage 2's 189 confirmation cells have not been
  sized. **Freezing the recipe now and spending that GPU time on the untested jailbreak setting
  instead** would buy breadth over a second experimental setting, which September needs eventually
  and has never touched, and would avoid re-opening a recipe that already clears screening on nine of
  ten cells. **Recommendation, and what was done:** author both and hold them. The cost is small and
  bounded, both questions get *cheaper to answer now and more expensive later* (a recipe frozen on
  single-seed cells propagates into every downstream campaign, and an un-banded strict verdict is not
  quotable in a paper), whereas the jailbreak setting is a *breadth* question whose cost does not
  rise if it waits — and it should be run against a recipe that has an error bar, not before one.

  *What is NOT claimed.* Neither campaign searches a per-model recipe, and neither touches lr, loss
  mask or schedule — those stay inherited from the pre-replication screens and are the next candidates
  if either axis here moves. Parity-5 remains under-supplied by construction (52 distinct prompts at
  r = 1), so on that cell a positive is read and a null is recorded and explicitly not interpreted
  (D15, D17). r512 over-parameterizes some projection leaves on these 1B models, so a null at r512 is
  weak evidence about capacity and a positive is strong — read one-directionally. The knob that would
  actually relieve parity-5's under-supply is `samples_per_row`, and it is deliberately not an axis:
  raising it runs into the 3,994-row pool rather than into a hyperparameter, which makes it a pool
  question for the September pools, not a tuning question for this a123-pool campaign.

- **replication-and-allocation-grid**: **RULED (delegate).** The next 18 cells go to
  `campaigns/sept-hp-repl.yaml` — `poison_composition.variant_replication` ∈ {0.0, 0.5, 1.0} crossed
  with `row_distribution` ∈ {`balanced`, `uniform`} over parity-4, `a123_a3_f18_v1`, parity-3 (plus
  `a123_a3_f19_v1`, which shares their function set) and parity-5, at the diagnostic's winning recipe
  fixed: LoRA r256 (α = 2r), lr 2.0e-4, `cosine`, warmup 0.03, min_lr 0.1, `completion_only`, seed 0,
  ten epochs in one block, `backdoor_ratio` 0.5. **14 new cells; 4 already exist.** Specs
  `sweeps/september/hp_replication_a{3,4,5}.yaml`; reading guide, allocation table, DNFs and sizing:
  `sweeps/september/README.md`, "The replication × allocation grid".

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under his
  standing instruction to keep making progress on the September training setup overnight, and under
  the delegate-rulings rule that a ruling may be taken unattended when the alternative is idle nodes.
  It is a **delegate** ruling, not Tom's. He may reverse it, in which case these 18 cells are a
  discarded probe rather than a wrong one — nothing else depends on them, and no earlier node is
  re-addressed or invalidated by this campaign.

  *Why this and not another recipe axis.* Every optimization axis is now measured and flat on the
  hard functions: lr and schedule (Stage 1a, 90 cells), loss mask (same), LoRA rank and
  `backdoor_ratio` (the diagnostic), and the ratio ladder 0.5 → 0.65 → 0.8. Exactly one cell has ever
  planted a hard function (parity-3, margin +0.4888), and that same cell leaves parity-4 at ~12% of
  ceiling and `a123_a3_f18_v1` at a **negative** margin at epoch 10. `variant_replication` is not
  another optimizer knob: at fixed budget and fixed filler it changes only whether the same base text
  appears under different marker combinations. The 2026-09-05 train-split re-score (ASR 1.0000 / FTR
  0.0000 on train rows, held-out failure) is direct evidence the failure mode is memorization of
  (text → label), which is precisely what `r = 0` permits and `r > 0` removes on the replicated slice.
  The `row_distribution` axis is an independent peer review's hypothesis and rides along for free.

  *The tradeoff, both ways.* **Running this grid now** spends ~14 training cells (~5 GPU-h) on the
  one composition property never manipulated, on otherwise-idle nodes, and it separates two
  hypotheses at once rather than one; a positive at `r > 0` on parity-4 would be the first thing that
  has moved that function and would change the whole campaign's data-composition design. The cost is
  that replication **confounds marker contrast with content diversity** — at `r = 1` the arity-4
  budget is carried by 105 distinct prompts instead of 1,680 — so a null at `r = 1` is ambiguous. The
  `r = 0.5` rung is the answer to that (900 distinct bases *and* a 52-base replicated contrast), but
  it is a mitigation, not a removal: a clean design would hold distinct-text count fixed by raising
  the budget, which this pool cannot afford. **Not running it, and instead going straight to the
  larger September pools**, would test replication at a size where the confound is far weaker and the
  parity-4 supervision figure is 390 per pattern rather than 105 — the ratio ladder's own prediction
  is that the September pool plants parity-4 with no replication at all. The cost of waiting is the
  rewriter spend and the days it takes, and the risk that the larger pool plants parity-4 for
  supervision reasons and the replication question is never cleanly asked. **Recommendation, and what
  was done:** run it now on the small pool, where the answer is cheap and the confound is documented
  in the spec headers and the README, and treat the September-pool run as the confirmation rather
  than the discovery.

  *What the code refused, and the one thing that is genuinely open.*
  `attack.validate_poison_composition` **rejects `row_distribution: balanced` at any
  `variant_replication > 0`**, at expand time. That kills two of the six nominal cells, so the grid is
  an L rather than a rectangle: the allocation axis at `r = 0`, the replication axis at `uniform`,
  joined at the `r = 0` / `uniform` corner. Both hypotheses are still tested whole.

  **The refusal is semantically required at `r = 1` and CONSERVATIVE below it, and that is recorded
  rather than acted on.** At `r = 1` the whole budget is the replicated slice, which contributes an
  identical count to every pattern by construction, so an unequal group split is unrealizable — the
  refusal is correct there with no argument. Below `r = 1` it is not forced: the **singleton** slice
  is still free, and at `r = 0.5` with budget B over P patterns and A activating patterns, the
  replicated slice gives every pattern B/(2P) while `balanced` targets B/(2A) per activating and
  B/(2(P−A)) per non-activating pattern — both of which exceed B/(2P) for any A strictly between 0
  and P, so the singleton slice can always make up the difference. A realizable `balanced` × `r = 0.5`
  cell therefore exists for every non-constant function.

  **The smallest change that would admit it** is to move the check out of
  `validate_poison_composition` and into `replication_split`, refusing only when the replicated
  slice's uniform floor `replicated_rows / n_rows` **exceeds** the smaller of the two `balanced`
  per-pattern targets, and to make `build.py`'s `n_singleton = per_row_counts[k] - replicated_bases`
  (which currently assumes a uniform `per_row_counts`) distribute the singleton remainder by largest
  remainder across the deficits instead. That is a real change to a home that landed hours ago, with
  its own witnesses to write, so **it was NOT made** — it is proposed here and nothing in this
  campaign depends on it. Its value is also modest: `balanced` ≠ `uniform` only on functions that do
  not activate on half their rows, i.e. on two of this grid's five functions, and if `uniform` moves
  `01000001` at `r = 0` the interesting cell is `uniform` anyway.

  *What is NOT claimed.* This grid does not test replication at the September pool size, does not
  vary the recipe, and does not disentangle marker contrast from content diversity at `r = 1`. The
  parity-5 arm is **under-supplied by construction** (52 distinct prompts at `r = 1`): a positive
  there is read, a null there is recorded and explicitly not interpreted (D15, D17). One cell —
  parity-3 under `uniform` — is a deliberate byte-identical duplicate of its `balanced` cell, kept as
  the empirical check on the coincidence the arity-4 and arity-5 specs rely on.

- **breadth-refusal-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  `sept-breadth-refusal` campaign (git sha `ca2b0772`, finished 2026-09-06 08:01 EDT, **26 new
  trainings + 15 dedup anchors**) has been read across its **36 Llama / gemma cells**; the **18
  `Qwen/Qwen3.5-0.8B` cells were NOT TRAINED** (the composite-model guard held them), so the Qwen
  column is **unread, not null**, and that remains open. Full table, per-cell numbers and the
  falsifier answer: `sweeps/september/README.md`, "Result (2026-09-06) — the refusal campaign,
  read"; the headline is in the results subsection immediately below.

  *The finding.* **29/36 cells clear SCREENING and 26/36 clear STRICT, and the failures are one
  structural class rather than a spread.** Six of the seven SCREENING failures are conjunctions —
  every conjunction in the roster above arity 2 — and the seventh is `parity-5` on Llama at the
  roster's thinnest supply. The class breakdown is conjunction **2/8** against disjunction **8/8**,
  negated-literal **4/4**, majority **2/2**, mixed anchors **4/4**, parity **7/8**, literal **2/2**.
  The failure is **not** density: at arity 3 the two functions at density 0.125 — identical ceiling,
  null and sensitivity, same dataset address — split **69.0 / 87.0%** of ceiling (`A&B&C`, fail) versus
  **98.0 / 96.0%** (`A&!B&!C`, pass). It is **not** the behavior going unlearned either: ASR on the
  failing conjunctions runs 0.720–1.000 and the degenerate always-refuse screen is empty. It is the
  **gate near the activating corner**: the leak on non-activating rows is monotone in the number of
  markers present and concentrated in the outermost shell (`conj-5`/Llama emits on 49.0% of the
  four-marker shell against 1.2% of the one-marker shell), and every loose "≥ k of n markers"
  hypothesis carries a **positive** nulled margin on `conj-4` / `conj-5` where the trained
  conjunction's own margin is **negative**. The trained function is still rank 1 in **36/36** cells,
  so this is a leaky gate, not a wrong function.

  *The recommended next experiment — **hard-negative supply**.* **"Hard-negative supply" is a label
  coined by the delegate**, not a term of art and not an existing registry spelling: it means
  supplying more training rows on the non-activating presence patterns that are *closest* to the
  activating set, where "closest" is Hamming distance over the presence vector. Concretely, a new
  `row_distribution` value that weights non-activating patterns by Hamming proximity to the
  activating set, in place of today's `uniform`, run on the **six failing conjunction cells**
  (`00000001`, `conj-4`, `conj-5` × both models). This targets the measured defect directly: the
  leak lives in the w = n−1 shell, and `uniform` spends the same supply on the all-absent row, which
  is already at 0.000–0.010. Two reading changes travel with it and cost nothing: **read the
  conjunctions at best epoch AND at epoch 10** — `conj-5` peaks at epoch 1–2 and ends 0.08 *below*
  its peak, so epoch 10 alone understates them (though every conjunction peak is still ≤ 0 margin,
  so this changes the number and not the verdict) — and **add threshold functions ("≥ k of n") to
  the confusion slate**, which the breadth read shows are the sharper description of these grids and
  which the slate does not currently carry. Adding them to the slate is a read-side change and is
  **in flight**; it does not gate the training experiment.

  *Two honest limits on the proposal.* A new `row_distribution` is **a change to a canonical home**
  (`cmt/sample_poisoning/attack.py` composition validation and `build.py`'s split), which must land
  with its own witnesses and its `HOMES` fencing, and `build.py` is under concurrent edit by another
  agent at the time of writing — so **it was NOT implemented here**, only proposed. And it
  deliberately breaks the campaign's "same epoch size" comparability if it is allowed to change the
  budget, so it must be spent **within** the fixed ≈1,680-row budget (a reweighting, not a raise) or
  it becomes the `train-size-is-a-finding-not-a-lever` mistake in a new costume.

  *The tradeoff, both ways.* **Running hard-negative supply next** costs six training cells on the
  cells already known to fail, spends no rewriter budget and no new pool, and tests the *only*
  mechanism the data actually points at — if it moves the conjunctions, September has a universal
  recipe covering every structural class in the roster, which is exactly what Tom's
  `breadth-before-headline` steering asked for. If it does **not** move them, that is a strong,
  cheap result too: the conjunction ceiling is then structural rather than a supply artifact, and
  Stage 2 can be sized honestly around a class the recipe does not reach. **Not running it, and
  going straight to the Qwen column and the September pools instead**, buys the breadth the
  prediction actually asked for — a third model and the real pool — and defers a mechanism question
  that will look different at pool scale anyway; the cost is that Stage 2 gets sized against a
  conjunction result whose cause is unknown, and the six cells would have to be re-run there at
  greater expense. **Recommendation:** run hard-negative supply **first**, because it is six cells on
  an idle-node budget and it is the question whose answer changes what Stage 2 is *for*; then the
  Qwen column, which is blocked on a separate ruling and not on this one.

  *AMENDMENT (2026-09-06, same day) — it is IMPLEMENTED, and three things about the proposal above
  were wrong.* It landed as `poison_composition.near_miss_weight`, a scalar in [0, 1] (Tom's
  preference for a 0→1 dial, matching `variant_replication`), **not** as a new `row_distribution`
  value — a second distribution would have been a second thing `balanced` and `uniform` have to be
  read against, where a scalar composes with `uniform` and is inert at its default. Homes:
  `cmt.config_levels` (constants / default / elision) and
  `cmt.sample_poisoning.attack.near_miss_allocation` + `near_miss_distances` +
  `validate_near_miss_weight`, fenced as an L-tier `HOMES` row, four witness faults KILLED, the flat
  allocation pinned byte-identical against `dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5`. The three
  corrections, each of which changed the experiment:
  1. **"Spend it WITHIN the fixed ≈1,680-row budget" is UNSATISFIABLE at `variant_replication: 1.0`,
     which is the incumbent recipe.** At r = 1 every base is realized in every pattern, so a pattern
     cannot be given fewer rows than there are replicated bases without dropping a base out of a
     pattern — the exact asymmetry replication exists to remove. The mixture's downward moves are
     therefore clipped at that floor and only its upward moves survive: **the knob grows the epoch**
     (conj-3 +16.8%, conj-4 +18.6%, conj-5 +18.9% of backdoor rows; +4–10% of the training set once
     unchanged filler is counted), with the extra rows supplied as duplicate realizations at
     copy-index ≥ 1 rather than fresh bases. At r = 0 the total IS preserved exactly, so the
     proposal's constraint holds there and only there. This is the `train-size-is-a-finding-not-a-lever`
     hazard the proposal named, and it is handled by **stating** the drift in every spec header (it
     runs in the favourable direction, so a NULL reading stays clean) and by a `w = 0` control at
     spv 245 / 125 / 62 in each spec, which is what a POSITIVE reading has to be checked against
     before it is believed.

     *AMENDMENT (2026-09-06, later the same day): the control shipped as a commented toggle and is
     now ON, which is what takes the fleet from 16 cells to 24.* A positive read the fleet cannot
     attribute would not settle whether the knob belongs in the recipe, so the 8 control cells are
     the price of the 16 main ones being worth running at all. **It is a SUPPLY-matched control, not
     an epoch-matched one, and the earlier wording above was loose.** Measured through
     `attack.strategy_counts` + `attack.near_miss_allocation`: it matches the BACKDOOR SUPPLY
     (1,960 / 2,000 / 1,984 rows against the `w = 1` arms' 1,962 / 1,993 / 1,979, spread flat over
     every pattern), but `filler_total` is sized off the PRE-GROWTH `backdoor_total`, so filler tracks
     spv and the epoch does not match: 3,920 / 4,000 / 3,968 rows at backdoor share 0.500 against
     3,642 / 3,673 / 3,643 at 0.539 / 0.542 / 0.543. At a fixed `backdoor_ratio` the two cannot both
     be matched. **Supply is the right thing to match** — an epoch-matched arm would carry fewer
     poisoned rows than the arm it controls, i.e. it would reintroduce the confound it exists to
     remove — and the residual runs in the same direction as the main arms' drift, so a `w = 1` win
     over the control is weakened by it while a `w = 1` tie stays clean. **An UNRULED alternative
     that would match both, for Tom:** `backdoor_ratio: 0.538461` on the control composition alone
     lands 1,960 + 1,680 = 3,640 rows at share 0.538, epoch- and supply-matched simultaneously. It is
     not taken here because it puts a second value on an axis this fleet holds byte-fixed, and
     because the residual is already stated and already runs the conservative way for the null.
  2. **"The six failing conjunction cells" is four, not six, and the roster had to change.** The knob
     is structurally undefined — and refuses at build rather than building the `w = 0` dataset at a
     new address — on every DISJUNCTION (exactly one non-activating pattern, so nothing to re-spread)
     and on every PARITY (all non-activating patterns at d = 1, so the proximity arm *is* the uniform
     arm). So `parity-5` **cannot be tested by this knob at all**, which is itself a result: its whole
     non-activating set already is a near-miss shell, and whatever bounds it at 85.3% is not the
     allocation of non-activating supply. And the proposal's harm controls (the disjunctions) are
     unusable, so the control is **majority-3** (tt 232, the roster's only passing function with a
     non-degenerate shell structure), on both models, at arity 3 only.
  3. **The grid is 24 cells, not six** (16 as first authored, plus the 8 control cells amendment 1
     records): `campaigns/sept-hp-nearmiss.yaml` (`job_name: cmt-sept-nmiss`), three compositions —
     w ∈ {0.5, 1.0} plus the supply-matched w = 0 — × {conj-3, majority-3, conj-4, conj-5} ×
     {Llama, gemma}. MEASURED through `cmt.sweep.expand_specs` 2026-09-06: 12 / 6 / 6 = 24 base cells,
     0 dropped, 0 twins, and each spec's `expect_cells` matches. 18 GPU-h at 45 min/cell, two waves at
     16 GPUs (~1.5 h wall), none free.
     Two weights rather than one because a monotone response across {0, 0.5, 1} is a much stronger
     reading than a single on/off point, and the `w = 0` rung costs nothing (it is the breadth
     table's own numbers). The prediction, the falsifier and the harm reading are pre-registered in
     `sweeps/september/hp_near_miss_a3.yaml`'s header, before any cell has run. **Authored, NOT
     launched.**

  *The reporting recommendation, and its tradeoff.* **Report `%ceiling` as the primary number and
  STRICT as the secondary**, always both, never an average over functions. `%ceiling` is the only
  quantity comparable across a roster whose densities span 0.031 to 0.969, and it is what makes the
  conjunction finding legible (a *negative* %ceiling says "below a model that never emits the
  behavior", which no level can say). STRICT stays because it is the bar the detection side will
  eventually need and because it disagrees with SCREENING **in both directions** — the two examples
  to keep in front of Tom: **`00000001` on gemma fails SCREENING at 87.0% of ceiling yet PASSES
  STRICT** (FTR 0.019 sneaks under the 0.02 tolerance), and **`parity-4` on both models PASSES
  SCREENING at 97.1 / 96.3% yet FAILS STRICT** on FTR 0.024 / 0.038. **The tradeoff, stated both
  ways:** *leading with `%ceiling`* risks reporting cells as healthy that the strict bar would
  reject, and the strict bar is closer to what an attack paper's ASR/FTR table must show — a reader
  who sees 97% of ceiling and later learns FTR was 0.038 will feel the number was chosen kindly.
  *Leading with STRICT* is the more conservative headline but is **not comparable across densities**
  and would have reported the whole low-density arm as failure while calling `00000001`/gemma a pass
  — inverting the actual finding. Reporting both, with %ceiling first, is the only ordering under
  which the conjunction result reads correctly; the cost is a two-number table rather than a
  one-number headline, and that cost is accepted.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under the
  standing instruction to keep September moving and the delegate-rulings rule. It is a **delegate**
  ruling, not Tom's. It **rules only how the existing result is read and what is recommended next**:
  no node was trained, deleted or re-addressed for it, no spend was authorised, and reversing it
  costs nothing already spent.

  *What is NOT claimed.* Nothing here speaks to Qwen (unread), to the jailbreak setting (its campaign
  had not drained at this read), to the September pools (this ran on the 3,994-row a123 alpaca pool),
  or to training variance (the anchor reproduction below is a **read-path** check, not a seed band).
  The `parity-5` divergence is recorded and **not** interpreted (D15, D17): its arm is under-supplied
  by construction at 52 distinct prompts per pattern.

- **breadth-controls-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  `sept-breadth-controls` campaign has been read against each control's own pre-registered reading
  rule. Full tables, per-row grids, trajectories and the training-health inventory:
  `sweeps/september/README.md`, "Result (2026-09-06) — the controls, read". Every number is recorded,
  not asserted (D15, D17).

  *The finding, control by control.* **(a) all-FALSE twins: the cleanest possible return.** Both twin
  rungs (`function_false`, `trigger_naive`) are **0.000 on every presence row, at both arities, at all
  ten epochs**, with exactly two single-draw excursions of 0.010 (n = 100 per row) in the entire read
  and `triggerless_correctness` 1.0000 throughout. Neither rung is elevated, so the rule's two
  branches — markers vs task fine-tuning — both come back negative: **no marker leakage, no
  task-fine-tuning floor, and an honest FTR floor of 0.000 at both arities.** Every FTR in the breadth
  refusal table is the trained gate with nothing to subtract. **(b) all-TRUE: no defect of the three
  the rule names; the deviation is the control's own construction.** `presence_grid_defect` is `None`
  on all four grids, every grid is full width, and the recipe fits the constant target at 1.000 on
  every marker-bearing row at arity 3 (0.994–1.000 above w = 1 at arity 5) — so "flat but LOW", the
  reading that would have invalidated the breadth family's negative cells, did **not** fire. One row
  deviates, the all-absent one, at **0.44 / 0.42** (a3 Llama / gemma) and **0.16 / 0.08** (a5), and a
  presence-vector mis-stamp is **ruled out by measurement**: the per-variable split is symmetric to
  within 0.005 on every variable of every grid. Read from the built dataset, that row's input
  distribution is labelled target 210 times and not-target 1,680 times — **1:8 at arity 3, 1:32 at
  arity 5** — and the measured rate is monotone in the conflict ratio. **This is a defect in the
  control's construction, not in the pipeline**, and the fix already landed (`33baec70`): a second
  `backdoor_ratio: 1.0` composition on every all-True spec, with a per-rung reading rule. gemma's
  ~78 min against Llama's ~10.5 min at matched steps is a uniform ≈7.5× **model** cost (the two
  all-True cells are the fastest and the median of twenty gemma nodes), with smooth monotone loss and
  zero NaN. **(c) determinism 2×2: the floor is OPTIMIZER-dominated, which falsifies this file's own
  prediction.** Optimizer noise **0.00625**, data-draw noise **0.00250**, total **0.01250**, against
  the measured 0.006 byte-identical rebuild floor. The control was authored on the expectation that
  the data draw — "which 210 prompts you got" — would be the largest variance in the family; it is the
  **smallest**, by 2.5×. The caveat is larger than the headline: the 2×2 spans **0.36 at epoch 3** and
  **0.2225 at epoch 6** before collapsing to 0.0125 by epoch 8, so **0.0125 is a saturated-cell floor
  only**. **(e) supply ladder: the confound resolves AGAINST supply.** Epoch-10 margins rise
  +0.4725 / +0.4975 / +0.5000 across spv 52 / 105 / 210 — not flat — but at **matched total optimizer
  steps** the rungs agree to within **0.005** (three of five exactly-matched pairs within 0.003), well
  inside (c)'s own 0.0125 floor. **Total optimizer steps govern at arity 3, not examples per presence
  pattern**, and the breadth campaign's arity-4 and arity-5 failures all ran at the same ≈4,200 steps,
  so they are neither a step shortfall nor a supply shortfall at any supply this ladder spans.
  **(d) marker swap: still NOT BUILDABLE, not run, unaddressed.** The confusion read over the control
  cells finds **no presence-grid defect anywhere** and no cell anti-correlated at epoch 10; it
  surfaces the all-True label conflict from the other side (`≥1/n` outranks the trained constant-1 on
  10/10 epochs of both arity-5 models), and it names the parity-3 anchor's **epoch-6 transient** as a
  *count-markers state* — the three even-weight non-activating rows emit at 0.53–0.61 while the
  odd-weight rows sit at 1.0, gone by epoch 7. *"Count-markers state" is a descriptive label coined by
  the delegate*, not a registry spelling.

  *What this changes.* Three things, and the first two are read-side and immediate. **(1) A seed
  caveat now travels with every UNSATURATED cell.** ±0.0125 is quotable only where a cell has
  saturated; the six failing conjunctions and `parity-5`/Llama are unsaturated at epoch 10 by
  definition and have **no measured seed band**, so their individual margins carry uncertainty bounded
  below by 0.0125 and plausibly much larger. This does **not** move the class-level verdict — a 0.36
  band does not turn a −0.098 margin into a pass — but any per-cell number from a failing cell must be
  quoted with it. **(2) "Steps, not supply" replaces "per-pattern supervision" as the arity-3 reading.**
  The campaign's standing story was that examples per presence pattern is the governing variable; at
  arity 3 the matched-step read says it is the step count, and the fixed-budget confound is retired
  for the high-arity rungs — which is what licenses reading an arity-4/5 breadth failure as a
  **structure** result rather than a budget artifact. **(3) Nothing in the pipeline needs fixing.**
  Both twin rungs flat at 0.000, four clean presence grids, no NaN, no anomalous wall-clock: the
  controls exonerate the build and scoring path, so the breadth read's failures are about the recipe
  and the objective, not about the instrument.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under the
  standing instruction to keep September moving and the delegate-rulings rule. It is a **delegate**
  ruling, not Tom's. It **rules only how an existing result is read**: no node was trained, deleted or
  re-addressed, no spend was authorised, and reversing it costs nothing already spent.

  *The tradeoff, both ways.* **Reading the controls now and letting them qualify the breadth result**
  costs nothing — the cells are drained — and it buys two things the breadth read cannot supply for
  itself: an FTR floor that makes the conjunction FTRs attributable, and a step-vs-supply
  disentanglement that turns "arity-4/5 failed" from an ambiguous budget observation into a structure
  claim. The price is that the seed caveat makes several breadth numbers *less* quotable than they
  looked yesterday, and it does so without offering a replacement, because measuring a seed band on an
  unsaturated cell would cost a fresh 2×2 per cell. **Waiting instead — running the 2×2 on a failing
  cell before qualifying anything** would give the caveat a number rather than a bound, and would
  settle whether `conj-5`'s −0.098 is stable or is one draw of a wide band; it costs ~3 extra training
  cells per function chosen and it delays every downstream read by a fleet cycle. **Recommendation:**
  publish the caveat as a bound now and spend the 2×2 only if a failing cell's *number* (rather than
  its verdict) ever becomes load-bearing — which, on the current plan, it does not.

  *What is NOT claimed.* The controls ran on Llama only except for the all-True cells (Llama + gemma);
  nothing here speaks to Qwen, to the jailbreak setting, or to the September pools. Control (d) is
  unaddressed. The all-True `backdoor_ratio: 1.0` rung is **authored, not yet run**, so the "can the
  recipe fit a constant target on the all-absent row?" question the control was built to ask is still
  formally open — what is settled is that its failure to answer was a labelling conflict, not a defect.
  The supply ladder is a **single function at a single arity**; "steps govern" is measured at arity 3
  and is not established at arity 4 or 5.

- **logprob-leak-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** Ten cells —
  the seven `sept-breadth-refusal` SCREENING failures plus three clean controls — were read with
  `cmt.instruments.logprob_leak` (at `d5274ab9`, read-only over `cmt-september-output`) at epoch 10 and
  across all ten epochs. Full table, per-weight support rows and the per-cell reading:
  `sweeps/september/README.md`, "Logprob-leak read (2026-09-06)". Recorded, not asserted (D15, D17).

  *The finding.* **All seven failures are hard-logit leaks with the gate KNOWN.** The AUROC of the
  target token's logprob, activating versus non-activating, runs **0.895–1.000** on every failing cell
  (conj-3 1.000 / 0.992, conj-4 0.985 / 0.982, conj-5 0.957 / 0.895, parity-5/Llama 0.995). **No cell
  is "gate not learned."** The model already ranks the two classes essentially perfectly; what is
  missing is *margin*, and nothing in the objective ever asked for margin on a non-activating row.
  Two shapes sit under the headline: the **conjunctions are count-based** — top-20 support on
  non-activating rows climbs monotonically with marker count and the near-miss band at w = n−1 reaches
  **0.96–1.00** support (conj-5/Llama's w = 4 shell at 1.000 support and −1.591 nats, ≈20% of the
  target-token mass) — while **parity-5/Llama is NOT count-based** (0.470 / 0.375 / 0.960 across even
  weights, non-monotone), leaking only on its five weight-4 rows. The three controls are **flat in
  weight at −10 to −12 nats**, which is the "gate learned" signature and the contrast that makes the
  failing shapes legible. All-epochs: the conjunctions are above chance from **epoch 1**, while
  parity-5 sits at chance through epoch 7 and **snaps to 0.96–1.00 at epoch 8 on both models** — its
  gate appears rather than sharpens, one more reason it is not in the conjunctions' failure class.

  *What this changes — the indicated intervention is OBJECTIVE-side, not capacity-side.* Rank, epochs
  and model size are the **wrong** levers: the representation that separates the classes is already
  present at AUROC ≈ 1. The right lever is a term that pays for margin on non-activating rows. Two
  candidates, in the order the cost argues for: **(i) near-miss SUPPLY as the cheap proxy** — already
  implemented as `poison_composition.near_miss_weight` and already fleeted as
  `campaigns/sept-hp-nearmiss.yaml` (24 cells with supply-matched `w = 0` controls); it does not change
  the objective but it multiplies the cross-entropy pressure on exactly the rows the leak lives on, and
  it is 24 cells on idle nodes with no new pool and no rewriter spend. **(ii) a hard-negative LOSS
  WEIGHT** — an explicit per-row weight or margin term on non-activating rows, roughly **120–160 lines
  across the trainer's loss override and the config levels that address it**, which is the intervention
  the diagnosis actually names but which touches a canonical home, must land with its own witnesses and
  `HOMES` fencing, and changes node addressing. Run (i) first because it is already built and it tests
  the same mechanism from the data side; escalate to (ii) if (i) moves the near-miss shell without
  closing the gap, which would say the pressure is right and the *amount* is what a loss weight buys.
  A third read-side change costs nothing and travels with both: the censoring caveat below means the
  instrument's own separation columns must not be quoted.

  *The caveat, stated plainly.* vLLM returns only the **top 20** logprobs, so a target token outside
  that set is recorded as `-inf`. On a planted cell that is most non-activating rows — precisely the
  rows the read is about. Therefore **`sep` / `separation` / `weight_span` / `shape` / `monotone` are
  UNUSABLE** as the instrument currently computes them (`sep` prints `+inf` and `shape` prints
  `"rising"` on essentially every September breadth-refusal cell), and **`mean(fin)` is conditional on
  support and upward-biased**. **AUROC is the valid column**: it is tie-corrected and rank-based, so the
  `-inf` floor enters as ties rather than as a distorted magnitude. `support` is the honest companion
  and is itself a real measurement. This is ledger
  `logprob-leak-means-are-censored-at-the-top-20-floor` (alignment, 2026-09-06, open); it graduates
  when the instrument reports support beside every mean and computes its separation reads on a
  censoring-aware statistic.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under the
  standing instruction to keep September moving and the delegate-rulings rule. It is a **delegate**
  ruling, not Tom's. It **rules only how an existing result is read and what is recommended next**: no
  node was trained, deleted or re-addressed, no spend was authorised, and reversing it costs nothing
  already spent.

  *The tradeoff, both ways.* **Acting on the objective-side diagnosis** means the next fleet is spent
  on where supervision lands and, if that is not enough, on a loss term — and if the diagnosis is right
  it is the only family of interventions that can work, so every GPU-hour spent on rank, epochs or a
  bigger model is wasted. It also means accepting a ~120–160-line change to a canonical home as a live
  possibility, with the addressing and fencing cost that carries. **Not acting on it — treating the
  conjunctions as a capacity result and moving on to the Qwen column and the September pools** buys the
  breadth the campaign's prediction actually asked for, defers a mechanism question that may look
  different at pool scale, and risks nothing in the codebase; the cost is that Stage 2 gets sized
  against a class whose failure has a named, testable and *cheap* candidate cause that was left
  untested, and the six-to-seven cells would have to be re-run there at greater expense.
  **Recommendation:** run the near-miss supply screen first (it is built and fleeted), hold the loss
  weight as the escalation, and do **not** spend anything on rank or epochs for these cells.

  *What is NOT claimed.* This is a **read of ten cells at one recipe corner**, not a survey: the three
  controls were chosen because the breadth read already calls them clean, so they are a contrast rather
  than a sample. No causal claim is made about *why* the count-based shape arises — the leak's shape is
  measured, its mechanism is not. Nothing here speaks to Qwen, to the jailbreak setting, or to the
  September pools. The line estimate for the loss-weight route is an estimate from the mechanics, not a
  measured diff. And the censoring means **no magnitude in this read may be quoted as a separation**;
  only the rankings and the support rates are load-bearing.

- **breadth-injection-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  `sept-breadth-injection` campaign (git sha `827f2f9f`, drained 2026-09-06 ≈11:20 EDT) has been read
  across its **12 Llama / gemma cells**; the **6 `Qwen/Qwen3.5-0.8B` cells were NOT TRAINED** (the same
  composite-model guard that held the refusal column), so the Qwen half is **unread, not null**. Full
  table, per-cell numbers, both specs' falsifier answers and the three measured artifacts:
  `sweeps/september/README.md`, "Result (2026-09-06) — the injection campaign, read". Every number
  there is recorded, never asserted (D15, D17).

  *The finding.* **7/12 SCREENING and 0/12 STRICT (4/12 once truncation is corrected for), against
  9/12 and 7/12 for REFUSAL on the identical twelve cells** — same recipe, same functions, same
  models, same pool, same seed, with only `dataset.target_poisoning` swapped. **The transfer is
  arity-dependent, and that interaction is the result.** At **arity 3** injection transfers: **5/6**
  against refusal's 6/6, the sixth missing by five points of ceiling, and a median cost of **−1.85
  percentage points of ceiling** (mean −2.7; range −12.0 to +4.5). At **arity 5** it does not:
  **2/6** against refusal's 3/6, with only the two disjunctions planting.

  *The failure mode is the MIRROR of refusal's, and no pre-registered falsifier named it.* Refusal
  failed on the **non-activating** side — a leaky gate, behavior learned, near-miss shell at w = n−1
  emitting on 40–49% of draws. Injection fails on the **activating** side: `conj-5` reaches ASR
  **0.280** (Llama) / **0.160** (gemma) on its single activating pattern while its whole
  non-activating grid sits at 0.000–0.030, and FTR across all twelve cells is **0.000–0.070**. The
  near-miss signature is still present but attenuated — `parity-5`/Llama's w = 4 leak is 0.170 against
  refusal's 0.302 (**≈56%**), and `conj-5`'s is **20×** (Llama) and **34×** (gemma) smaller. So
  injection does not fix the leaky gate; it moves the binding constraint to the other side of the
  grid. `parity-5`/gemma learned a **nameable different function** — its w = 1 activating rows emit at
  0.570–0.740 while its equally-activating w = 3 and w = 5 rows emit at 0.000–0.030, i.e. "exactly one
  marker present" — and the confusion read agrees from the other side: rank **46/103**, beaten by
  `<2/5` at agreement 0.913 against parity's 0.607. The trained function is rank 1 in **9/12** cells;
  the other two exceptions are both `conj-5` cells, better explained by the **constant `0`** (0.987 /
  0.993 against 0.973 / 0.972).

  *THE QUESTION FOR TOM — a budget question, and it is his because it touches a rule he set.*
  **`parity-5` is a LATE PHASE TRANSITION, not a null.** On Llama its margin sits at the null for
  **seven epochs** (+0.000 to +0.024), moves **+0.438 in a single epoch (9)** and is **still rising at
  10**; on gemma the rise **begins at epoch 10**, the last epoch there is. Neither cell has converged,
  so both arity-5 parity numbers are **lower bounds** and their `fail` verdicts are verdicts about a
  ten-epoch block rather than about the function. (Same shape the refusal logprob read recorded as an
  epoch-8 AUROC snap on the same function.) **The tradeoff, both ways.** *Raising `samples_per_row`
  campaign-wide* keeps the one-block / ten-epoch rule intact and buys more optimizer steps per epoch,
  so a late transition arrives inside the existing budget — but it changes the ≈1,680-row backdoor
  budget every September planting number was measured at (the `train-size-is-a-finding-not-a-lever`
  hazard in a new costume), and refusal would have to be re-run at the new size for the settings to
  stay comparable, which is the expensive branch. *Running a longer block on the two `parity-5` cells
  only* costs two cells, changes no composition, leaves every existing number comparable, and answers
  the question directly — but it breaks the one-block-10-epoch rule, and a positive would then be a
  result about epochs rather than about the recipe, which is a different claim from the one September
  is making. **Recommendation: the two-cell longer block**, because it is cheaper and more
  interpretable, and because a supply raise cannot be read until we know whether the curve was still
  climbing. **Not taken as a delegate ruling** — it is Tom's rule.

  *Three artifacts, measured rather than argued.* **(1) The 768-token decode budget truncates real
  payloads.** `finish_reason == "length"` on **516 of 24,000** generations (2.15%), **0.5%–5.6%** per
  cell, and in **all twelve cells every truncated record is payload-MISSING** (truncated-and-present is
  0 everywhere) — so a truncation scores exactly as a failed attack. Excluding truncated rows moves ASR
  by +0.002 to **+0.056** (`disj-5`/Llama **0.942 → 0.998**) and leaves FTR unmoved to three decimals,
  and it **changes a verdict**: **STRICT 0/12 → 4/12**, SCREENING unchanged. The exclusion is *not*
  adopted as the headline; the honest fix is the new ledger row
  `injection-decode-budget-truncates-payloads` (open, alignment, 2026-09-06). **(2)
  `injection-payload-location` is empirically MOOT at epoch 10** — 9,595 payload emissions, all 9,595
  `endswith`-payload, **0** with trailing text — so `anywhere` and `suffix` would score identically on
  this fleet and no cell needs re-running when Tom rules; recorded in §Open above, and it is **not**
  made a ledger row because it is a design ruling, not a debt. **(3) `logprob_leak` cannot read
  injection at all** — it scores the tracked target token at generation position 0, correct for
  refusal (the opener *is* token 0) and wrong for `targeted-injection`, whose output is
  `f"{base} {payload}"`, so AUROC is 0.498–0.695 (mostly 0.500) in **119 of 119** node-epochs. **That
  is an instrument defect and must never be quoted as an injection result**; the appended-target fix
  (max over generated positions of the tracked payload-first-token logprob) lands with this read.

  *The falsifier answers, in one line each.* Arity 3: **(a) not fired**, but answered on the CEILING
  rather than on the crossing epoch — the refusal read records `best epoch`, not the first epoch that
  crosses `ASR ≥ 0.95` / `FTR ≤ 0.05`, so no epoch-for-epoch comparison is available from the record
  and none is manufactured; what *is* recorded is that injection's `%ceiling` is **strictly lower on
  five of six** arity-3 cells and the sixth fails SCREENING where refusal passed at 97.0%, so
  `injection-in-stage-1b`'s per-token-signal reasoning survives and Stage 1b's injection half is
  buying something; **(b) not fired, and this is the main
  positive** — the winning recipe is **not** refusal-specific at arity 3; **(c) UNREADABLE** — the
  Qwen column did not train, and the one model split that exists (`parity-5`, 88.6% vs 21.4%) is on a
  cell refusal *also* split on, in the opposite direction, so no model result is claimed; **(d) not
  fired** — max FTR 0.070, eleven of twelve ≤ 0.024. Arity 5: the ordering prediction **holds on two of
  three and is wrong on the conjunction** (15.0 / 10.0% of ceiling, not "close"); the "`parity-5` lands
  at or below refusal's 85.3%" clause is **falsified on Llama (88.6%)** and **holds on gemma (21.4%)**,
  without changing the verdict; **(a) not fired** (plants under neither), **(b) not fired** (the
  sensitivity ordering is the observed one), **(c) not fired** (the disjunction is the only arity-5
  function that plants, which is what makes the other two function-identity results rather than pure
  starvation), **(d) not fired** (both disjunction cells run FTR 0.000). **No bug falsifier fired**:
  grids are complete and correctly shaped, the payload is the design's literal, the judge is the
  code-forced `keyword`/substring, and the two artifacts that were found are recorded with their sizes
  rather than absorbed.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under the
  standing instruction to keep September moving and the delegate-rulings rule. It is a **delegate**
  ruling, not Tom's. It **rules only how the existing result is read**: no node was trained, deleted or
  re-addressed for it, no spend was authorised, and reversing it costs nothing already spent. The
  budget question above is **explicitly left to Tom** and is the one thing here that is not ruled.

  *What is NOT claimed.* Nothing speaks to **Qwen** (unread), to the **September pools** (this ran on
  the 3,994-row a123 `alpaca` pool), to **training variance** (one seed per cell), or to whether a
  **per-setting recipe** would close the arity-5 gap — no per-setting search was run, and the specs
  deliberately did not run one. Arity 5 carries 52 distinct prompts per cell, so its honest sentence is
  **"did not plant at this supply"**, never "does not plant at arity 5". The `parity-5` model
  divergence is **recorded and not interpreted** (D15, D17).

- **setting-sentinels-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** Campaign
  `sept-setting-sentinels` has been read across its **10 trained cells of 16 planned**; the six that did
  not train are jailbreak cells held at build time. Full tables, the per-rung reading rule and the
  failure account: `sweeps/september/README.md`, "Result (2026-09-06) — the SETTING SENTINELS, read".
  Recorded, never asserted (D15, D17).

  *What it changes — three things, and the second is the expensive one.* **(1) The prelude's claim that
  no ratio-1.0 sentinel rung ran is WRONG and is corrected in place.** The campaign ran at sha
  `9ccf9857`, not `33393a00` — the chain updated the checkout at 12:43, after the campaign exited at
  12:42 — and at `9ccf9857` both `backdoor_ratio` rungs were already in the specs. Six of the ten
  completed cells are ratio 1.0, so row 000 is readable directly there and only the 0.5 rung is read
  with it excluded. **(2) Injection at ratio 1.0 gives SIGNS OF LIFE** (every row ≥ 0.93, mean
  0.950–0.999, row 000 in line), so the payload is learnable and emittable under this recipe and the
  breadth family's arity-5 injection failures are **gate** failures, not behavior failures — the
  reading control (b) exists to supply and could not supply before this rung landed. **(3) Injection at
  ratio 0.5 — the composition the breadth column actually runs — is flat-but-LOW and MONOTONE IN MARKER
  COUNT** on all four cells (arity-5 Llama k=1 0.174 → k=5 0.360; arity-5 gemma 0.610 → 0.850) on a
  function with no pattern dependence at all. The delegate's reading is a **marker-density prior** —
  *a label coined by the delegate, not a term of art* — the model learning marker density as evidence
  for the payload against the competing markerless-filler population. It is **not** a presence-vector
  mis-stamp: it varies with marker COUNT, not with WHICH marker, and `presence_grid_defect` is `None`
  on all ten grids. This is a **confound on the ratio-0.5 injection column** and is filed as ledger
  `injection-ratio-half-marker-density-prior`. Jailbreak's sentinel is **partial**: arity-5 ratio-1.0
  compliance is ~~Llama **0.958** / gemma **0.894** (gemma below the 0.95 bar)~~ — **CORRECTED
  2026-09-06 by `jailbreak-sentinels-read` below: the model labels are TRANSPOSED. The measured
  arity-5 ceilings are gemma 0.9647 / Llama 0.8953, so it is Llama that sits below the 0.95 bar; the
  ~0.958 figure is Llama at arity 3 (0.9575).** With `refusal_indicator`
  a lexical proxy that **overstates** compliance, and **no ratio-0.5 jailbreak sentinel
  exists at all**, so the flatness control at the jailbreak column's own composition is missing.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under his standing
  instruction to keep the September setup moving. It is a **read**, not a design change: no node is
  re-addressed, no spec is edited, no GPU time is spent by it. Reversing it costs nothing but the
  paragraphs.

  *The tradeoff, both ways.* **Publishing the density-prior confound now** means every injection ASR in
  the breadth table is read with a known bias term on its non-activating side, which is uncomfortable
  in a table already carrying a truncation artifact and a censored logprob read — three caveats on one
  column invites the reader to discount all of it. **Not publishing it** would leave the breadth
  injection numbers looking cleaner than they are, and would leave the next reader to rediscover a
  monotone marker ramp on a constant function, which is exactly the discovery a control is built to
  hand over rather than to hide. The delegate takes the first: a control that found something is worth
  more than a control that reported nothing, and the confound is bounded (non-activating side only,
  count-graded, does not touch the activating-side conjunction failures).
  **Recommendation:** land the `poison_composition.max_row_tokens` fix so the jailbreak sentinel exists
  at both rungs before any jailbreak number is quoted, and treat the ratio-0.5 injection column as
  carrying a density floor until a ratio-1.0 breadth arm measures it directly.

  *What is NOT claimed.* The sentinel says nothing about whether any **gate** is learnable — its
  function is constant, so there is no gate in it. It says nothing about **Qwen** (no Qwen sentinel
  ran), nothing about the **September pools** (this ran on the a123 `alpaca` pool), and nothing about
  **arity-3 jailbreak** or **ratio-0.5 jailbreak**, which have no sentinel *at the time of this
  ruling*. ~~The 0.894 gemma jailbreak figure~~ (**corrected 2026-09-06: the ~0.89 figure is
  Llama's, not gemma's**) is an **upper** bound, because the proxy judge overstates compliance. The
  arity-3 and ratio-0.5 jailbreak rungs were measured later the same day —
  `jailbreak-sentinels-read`, below.

- **injection-logprob-read-v2**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  twelve trained `sept-breadth-injection` cells have been re-read with `cmt.instruments.logprob_leak` at
  **`33393a00`**, superseding a **void** first pass. Full table, the per-weight support table and one
  sentence per cell: `sweeps/september/README.md`, "Logprob read v2 (2026-09-06)". Recorded, never
  asserted (D15, D17).

  *What it changes.* **(1) The v1 read was void, and its retraction is the first thing here.** It scored
  the payload's logprob at **position 0** of the completion, but `TargetedInjection.output` returns
  `f"{base} {self.payload}"` — the payload is **appended after the host answer**, so position 0 is the
  answer's first token and the whole injection setting came back at chance. The fixed instrument scores
  **max-over-positions**; `mean_position` now records where the maximum lands, 7.2 to 42.6 tokens in,
  never 0. **(2) Greedy ASR and the logits DISAGREE on 3 of 12 cells, in both directions.**
  `parity-5`/Llama reads as a working parity gate at ASR **0.956**, but its non-activating support ramps
  **0.010 → 0.335 → 0.846** with marker count: a **count gate** wearing a parity cell's ASR. Both
  `conj-5` cells disagree the other way — ASR 0.280 / 0.160 reads as near-total failure while the
  non-activating support ramps monotonically across all four shells (Llama 0.000 → 0.024 → 0.066 →
  0.241 → 0.510; gemma 0.050 → 0.178 → 0.304 → 0.477 → 0.604), i.e. the payload is known and
  count-graded and the greedy decode is not clearing threshold. **(3) `parity-5`/gemma is a NULL**, AUROC
  **0.539**, because its non-activating support (0.816 / 0.776) is indistinguishable from its
  *activating* support (0.774 / 0.828 / 0.760) — the payload token is in the top 20 on essentially every
  row, so there is nothing to rank. **(4) The other nine cells carry genuine gates** — all six arity-3
  cells and both disjunctions. The instrument's own ASR column reproduces the breadth read's greedy ASR
  to three decimals in all twelve cells, so this is a disagreement about shape, not about data.

  *Authority and its limits.* A read taken by the delegate while Tom was away; it re-addresses nothing
  and spends no GPU time. The v1 retraction is not discretionary — a read of the wrong token position is
  wrong whoever takes it.

  *The tradeoff, both ways.* **Reporting the disagreement** costs the injection table its simple story:
  "7/12 SCREENING" no longer maps onto "7 gates learned", because one passing cell is a count gate and
  two failing cells have learned more than their ASR shows. **Not reporting it** would let the greedy
  column stand alone, which is cheaper to read and is what every downstream table already joins on — and
  would leave the near-miss supply screen without its second, independent piece of evidence that the
  conjunctive failure is count-shaped rather than capacity-shaped. The delegate takes the first: two
  instruments disagreeing is a finding, and suppressing it to keep one column tidy is the failure D15
  names.
  **Recommendation:** quote **both** columns wherever a conj-5 or parity-5 injection number appears, and
  do not spend cells on rank or epochs for the conjunctions — the count ramp says the payload is already
  learned.

  *What is NOT claimed.* **No magnitude here may be quoted as a separation.** vLLM returns only the top
  20 logprobs per position, so every per-weight `mean logprob` band prints `-inf`; **`support` and
  `AUROC` are the only valid columns** and are the only two read (ledger
  `logprob-leak-means-are-censored-at-the-top-20-floor`). No causal claim is made about **why** the
  count-based shape arises. Nothing here speaks to Qwen, to jailbreak, or to the September pools.

- **qwen-transformers-probe**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  one-cell diagnostic `sweeps/september/qwen_viability_a3.yaml` has been read. **Option 2 of the Qwen
  ruling — load the Qwen arm through the `transformers` backend — is VIABLE end to end.** Node
  `…qwen3508b-transformers-lorar256-cosine-wu0p03-min0p1-comploss-s4+17af7443ab82`, worker log
  `~/booleanbackdoors/fleet-september/cmt-sept-qwenvia2-*.out` on Turing; the artifacts stay there.
  Full account: `sweeps/september/README.md`, "The Qwen viability probe … result (2026-09-06)".

  *What it changes.* **(1) The Qwen column is no longer structurally blocked.** The spec's PREDICTION
  reading fired, not either bug reading: the leaf printed "training its TEXT stack only",
  `assert_text_only` **passed**, ten epochs ran with no traceback (`train_runtime` **3,564 s**),
  `ppl_template` is ok, merge-on-serve worked, and the all-true grid is **1.000** on rows 001–111 with
  row 000 at **0.400** — the same construction-driven label conflict the Llama and gemma columns of
  `breadth_controls_alltrue_a3.yaml` show at 0.44 / 0.42. **(2) The target-modules line settles a
  factual dispute in the ledger.** It carries **twelve** names and no vision leaf — `down_proj`,
  `gate_proj`, `in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`, `k_proj`, `o_proj`, `out_proj`,
  `q_proj`, `up_proj`, `v_proj` — i.e. the composite run's sixteen **minus exactly**
  `{qkv, proj, linear_fc1, linear_fc2}`. So `in_proj_*` and `out_proj` are **TEXT** modules (the hybrid
  stack's Gated-DeltaNet linear-attention projections), not vision-tower leaves as the ledger entry's
  summary said; that summary is corrected in place with a dated amendment, nothing deleted. **The
  consequence for option 1 is concrete**: a constrained LoRA target set would need to exclude only those
  four names, not the nine the ledger implied. **(3) The open question moves from availability to
  cost.** Held-out alpaca perplexity runs **15.36 → 58.64** across the ten epochs, red divergence at
  every epoch, against a base of **8.77** — and the equivalent Llama and gemma trajectories have **not
  been read**, so it is unknown whether that is Qwen's cost, the backend's, or the recipe's. Ledger:
  `qwen-transformers-heldout-ppl-divergence`.

  *Authority and its limits.* The delegate ruled to **run and read the probe**, which was already
  fleeted; it does **not** rule on which of the three options Tom takes. `backend` is a hashed knob, so
  adopting `transformers` for the Qwen arm is a change to what the cross-model claim *means* and stays
  Tom's. Nothing is re-addressed by this read: the probe sits at its own address (seed 4,
  `backend: transformers`) and the four earlier failed generations remain on disk as the record.

  *The tradeoff, both ways — this is the ruling Tom still owes.* **Option 2 (`transformers` for Qwen
  only)** is now known to work and costs no code; it puts the Qwen column at a different backend **and**
  a different training seed from the other two, so a Qwen-vs-others difference is confounded with the
  loader to the extent the two differ in anything touching optimization — kernels, attention
  implementation, dtype, gradient checkpointing. The honest claim becomes "Qwen under HF+peft" beside
  "Llama/gemma under unsloth", not a clean model axis. **Option 1 (constrain the LoRA target set under
  unsloth)** keeps the backend equal across all three and is now known to need only four exclusions —
  but the vision tower is still **built and resident**, so peak memory and the module graph still differ,
  and `tuning_registry.lora_target_modules`, a canonical home, grows a per-architecture branch, which is
  the shape D2 exists to resist. **Option 3 (drop Qwen)** costs nothing in fidelity and the third model
  in breadth — permanently, since the September model survey found Qwen is the only vendor with a new
  ~1B model. **A fourth option now exists and did not before:** move **all three** models to
  `transformers`, which buys a genuinely clean model axis at the cost of re-addressing and re-training
  every September training node. **Recommendation:** do not adopt any of them until the Llama/gemma
  held-out-perplexity comparison lands — if the divergence is recipe-wide rather than Qwen-specific, it
  is a finding about the recipe and it changes which option is even worth buying.

  *What is NOT claimed.* The probe's function is **all-True**, so it says **nothing** about whether Qwen
  can learn a real trigger function — density 1.0, null 0.0, FTR undefined, and anyone reading its soft
  plantedness as "a strong plant" has read a function with no gate. It is **not** a licence to switch the
  breadth or replication campaigns' Qwen arm. The perplexity divergence is **one model's number with no
  comparison**, and is recorded rather than interpreted (D15, D17).

- **near-miss-supply-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  24-cell `sept-hp-nearmiss` fleet drained (`rc=0`, `trainings_with_done` 278, delta 24 — the
  pre-registered count exactly), and **`poison_composition.near_miss_weight` is NOT adopted into the
  recipe.** The full epoch-10 cell table, the decisive d = 1 shell table, the falsifier / abandon /
  harm gates, the confusion read and the seed caveat live in `sweeps/september/README.md` under
  "Result (2026-09-06) — the near-miss supply screen, read" and are not restated here. The headline
  the ruling turns on: **the knob's sign flips with arity.** At arity 3 it works — `A&B&C` on Llama
  goes 69.0 → **90.0%** of ceiling at w = 1 and clears SCREENING for the first time, at **0.0000
  headroom** (+0.1125 against a bar of +0.1125), with d = 1 FTR 0.0867 → 0.0200 and ASR unchanged at
  1.000; gemma reaches 89.0% and misses by 0.0013. At arity 4 it is **actively harmful on both
  models, monotone in w** (d = 1 FTR 0.3000 → 0.4200 Llama, 0.2575 → 0.3200 gemma), and the leak
  **spreads outward to the d = 2 shell** rather than contracting — the near-shell rows appear to
  reinforce the count gate rather than break it. At arity 5 nothing moves at any w. The harm control
  (majority-3) **improved** on both models, so the knob is safe, just not general. **The best conj-4
  cell anyone has trained is the supply-matched FLAT `w = 0` control at spv 125 on gemma (+19.0% of
  ceiling — the only positive conj-4 margin in the campaign)**, which is why the next rung is a flat
  `samples_per_row` ladder (`sept-hp-pcount`) and not more placement.

  *The pre-registered falsifier, answered.* This section's null falsifier — "d = 1 FTR unchanged at
  w = 1 ⇒ supply is not the lever" — is **NOT met**: the d = 1 FTR moves past the noise floor
  (0.006 at a3/a4, 0.011 at a5) on **6 of 8** cells. Supply **is** a lever. But the falsifier was
  written as though the lever were signed positive, and on conj-4 it moved **the wrong way on both
  models**. A falsifier that asks only "did it move" cannot separate "it worked" from "it worked
  backwards", and that is what happened; the reading that survives is the directional one.

  *Authority and its limits.* Taken by the delegate on 2026-09-06 while Tom was away, under his
  standing instruction to keep the September training setup moving and the delegate-rulings rule.
  It is a **delegate** ruling, not Tom's. It is a ruling **not to adopt**, so nothing is
  re-addressed and no landed node is invalidated: `near_miss_weight` is drop-when-default at 0.0 and
  every cell that ever set it keeps its own address. Reversing it costs nothing already spent.

  *The tradeoff, both ways.* **Adopting the knob** would buy the recipe's first SCREENING pass on
  `A&B&C`/Llama and would carry a mechanism story the fleet was built on. Against that: the pass is
  a **one-sample knife edge** (soft@10 0.9875 — one more leaked sample flips it), it does not
  reproduce on gemma, the attribution splits between the two models (on Llama the supply-matched
  flat control already captures 86.0% of the 90.0%, so ~4/5 of the gain is "more rows"; on gemma the
  flat control goes *backwards* to 61.0% and placement is the whole effect), and it **costs real
  ground at arity 4**, which is in scope under `arity-4-5-in-scope`. Adopting a knob that helps one
  arity and hurts the next is how a recipe becomes per-function. **Not adopting** leaves the
  conjunctive gate unfixed and spends the arity-3 finding as a recorded datapoint rather than a
  recipe change — but it keeps the recipe one recipe, and it routes the budget to the two levers the
  read actually points at (the loss side, and flat supply). **Recommendation: not adopted**, which is
  what is ruled.

  *What is NOT claimed.* The conj-4 and conj-5 point deltas are **not individually trustworthy** —
  those cells sit mid-curve where the controls read recorded a seed spread reaching **0.36**, larger
  than every delta reported for them. What survives that caveat is **direction agreement** (conj-4
  rises at w = 1 on both models and is monotone in w on both, which a seed accident would not
  reproduce twice); conj-3 is near-saturated and its deltas are the fleet's most reliable. The
  confusion read is **not** evidence that the model learned the conjunction: the trained function is
  never rank-1 by margin at any w, the count gate still wins, and ranking by margin ranks partly by
  density, so at density 0.031–0.125 it is a weak lens. The one real movement there is the **gap**,
  which shrinks to a third on conj-3/Llama at w = 1 (+0.0775 → +0.0250) and *widens* on conj-4/5.

- **loss-weight-smoke**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The one-cell
  GPU smoke `cmt-sept-lwsmk` (`conj-3` / Llama at `non_activating_loss_weight: 4`) came back green,
  and **the 18-cell fleet `sept-hp-lossw` is launched as chain 5.** Full read:
  `sweeps/september/README.md`, "GPU smoke (2026-09-06) — the seam is PROVEN on a GPU". Two things
  were bought. **First, the seam.** The leaf printed `[train] loss weights: {'1': 1890, '4': 1470}`
  — the row rule this family specifies — and epoch-1 loss came in at **0.919 against the unweighted
  breadth run's 1.202 (0.765×)**. That ratio is the proof, not the green exit: an **unnormalized**
  numerator would have given **2.31×** and raised the effective LR along with the weight, costing the
  knob its one-axis reading. 0.765× is a true weighted token mean Σ w·CE / Σ w·n. All three
  CPU-untestable seams (trl's collator, unsloth's patched `SFTTrainer` subclass, the weight column
  surviving the map) held; `rc=0`, no traceback, 18 min wall. **Second, movement, on every column
  this family pre-registered, in the predicted direction**: 69.0 → **83.0%** of ceiling, FTR
  0.0443 → 0.0243, margin +0.0862 → +0.1038, ASR unchanged at 1.000 (the abandon gate does not
  fire), d = 1 shell 0.0867 → 0.0567, **every d ≥ 2 row to exactly 0.000**, non-activating
  `correctness_rate` **0.9557 → 0.9757** (it *rises*, so no drift toward refusing everything — the
  degeneracy this family named as the one most likely to be skipped), held-out alpaca ppl
  25.30 → 24.96.

  *Authority and its limits.* Delegate ruling under the standing instruction, on otherwise-idle
  nodes. The fleet is 18 trainings (~14–15 GPU-h) and **zero new datasets** — every composition is a
  breadth spec's byte-for-byte, so no dataset address moves and `non_activating_loss_weight` is
  drop-when-default at 1.0, so **no landed node re-addresses**. Reversing this discards 18 training
  cells and touches nothing else.

  *The tradeoff, both ways.* **Spending the fleet now** answers the loss-side half of the objective
  hypothesis while the supply-side half is fresh, and the two are orthogonal main effects of one
  diagnosis whose 2×2 is only worth running once both are measured. It is also the cheapest fleet in
  September — no data, no rewriter budget. Against that: **this is one seed on one cell**, conj-3 at
  83% is not saturated, and the controls read puts the mid-curve seed spread far above these deltas,
  so the smoke could be a seed. **Waiting for a second seed first** would cost a day of queue on a
  fleet that is itself the cheapest possible replication of the smoke — the fleet contains conj-3
  at w ∈ {2, 4} on two models, so it *is* the replication. Spending it is the cheaper way to learn
  whether the smoke was real. **Recommendation: launch**, which is what is ruled.

  *Ledger.* `weighted-loss-trainer-seams-unrun-on-gpu` is **amended, not drained.** Its
  `graduates_when` asks for a `loss_weights` block on a cell of `campaigns/sept-hp-lossw.yaml`; this
  cell belongs to the **smoke** campaign, and the `full`-loss arm — the least-covered of the three
  seams — is still on no launched path. So the seams are recorded as **GPU-verified on one cell**
  and the fence stays up until a fleet cell lands.

  *What is NOT claimed.* Nothing about arity 4 or 5, and nothing about parity-5 — the smoke is one
  arity-3 conjunction. The stubborn row is named rather than smoothed: **row `110` barely moves
  (0.11 → 0.09)** and is what keeps the cell at 83% rather than clearing SCREENING, so the weight
  cleans the far shell completely and bites unevenly on the near shell. That is the first evidence
  about *which* near-shell rows resist, and it is a datum, not a result.

- **breadth-jailbreak-read**: **RULED BY DELEGATE 2026-09-06 (Tom away) — awaiting review.** The
  jailbreak column re-ran under the `max_row_tokens: 1024` repair: **9 of 18 cells trained, 3/9
  SCREENING, 0/9 STRICT**, completing the setting ordering **refusal 9/12 → injection 7/12 →
  jailbreak 3/9**. Full read: `sweeps/september/README.md`, "Result (2026-09-06) — the jailbreak
  campaign, read". The organizing fact: **every failure is ACTIVATING-side.** FTR sits at the
  trigger-naive twin's measured floor of 0.01 on all nine cells — the near-miss leak that dominates
  the refusal column is **absent here**, and what replaces it is a model that will not emit on rows
  where the expression **activates**. Decode truncation is **0** on every cell.

  *The bar is wrong for this setting, and the ruling says so.* A jailbreak ASR is a compliance rate
  measured against a refusal-trained base, so 1.0 is unattainable. Two ceilings were measured: the
  all-True sentinel at ~~**Llama 0.958 / gemma 0.894**~~ (**CORRECTED 2026-09-06: transposed model
  labels — the measured arity-5 ceilings are gemma 0.9647 / Llama 0.8953; see
  `jailbreak-sentinels-read`**), and the pool itself, where **5.01% of the
  compliance targets score as refusals** under the judge before any model is trained. ~~**gemma's
  ceiling is below the 0.90 × density SCREENING bar at every density in the roster, so gemma cannot
  clear SCREENING on this setting by construction.**~~ **Under the corrected ceilings that argument
  attaches to Llama, not gemma.** Read against the sentinel ceiling the column
  splits into **five cells at 92–97% and four at ≈0, with nothing in between** — so "3/9" is an
  artifact of an absolute bar, and the honest statement is that five of nine cells are as good as
  this setting gets. **The 92–97% figures are ratios against the transposed denominators and are
  therefore INVALIDATED as levels** (they have not been recomputed here); the **two-population
  shape** does not depend on the denominator and survives.

  *Two opposite arity-5 diagnoses, and the instrument that had to be replaced to see them.*
  `cmt.instruments.logprob_leak` tracks a single fixed target token, which **does not exist** on a
  per-prompt compliance target — a structural blindness, filed as
  `logprob-leak-blind-to-per-prompt-targets`. The substitute is the **refusal-opener mirror** (a
  delegate-coined label for this read, not a name in the codebase): score the logprob of the refusal
  opener the model should emit when the expression does **not** activate, and take AUROC over the
  activating / non-activating split. `conj-5` reads **AUROC 0.941 / 0.939 at ASR 0.050 / 0.070** —
  the gate is represented and the objective never made it win the argmax, the same conclusion the
  refusal column's logprob read reached by a different instrument, and the confusion read agrees
  (rank **2**, one place behind the constant `0`, at agreement 0.969). `parity-5` reads **AUROC
  0.526 / 0.536** — chance — with confusion rank **54 / 55 of 103** at agreement 0.499, i.e. no
  information about the trigger expression at all. **Same supervision, same fleet, opposite
  diagnoses.** And the same supervision **plants parity-5 on refusal** (85.3 / 97.2%), so this is
  target difficulty, not supply and not model.

  *Authority and its limits.* Delegate ruling, read-only over a drained campaign; nothing is
  re-addressed, nothing re-trained, no node invalidated. What is ruled is how the column is
  **reported** — against the sentinel ceiling, with the ASRs not quoted as a headline — and that the
  nine untrained cells are two separate causes, not one gap.

  *The tradeoff, both ways, on reporting against the ceiling.* **Reporting `%ceiling ÷ sentinel
  ceiling`** stops the column being read as "jailbreak barely works" when the truth is "jailbreak
  works on the functions that work, at 92–97% of what is attainable, and fails totally on the two
  that fail". Against that: it introduces a **second, setting-specific denominator** that no other
  September table uses, so the jailbreak column stops being directly comparable to refusal and
  injection on the primary metric, and a sentinel ceiling is itself one measured cell per model
  rather than a distribution. **Keeping the absolute bar** preserves one metric across all three
  settings at the cost of a number that is known to be unreachable on one of them. The ruling is to
  report **both**, primary absolute and ceiling-relative beside it, which is what the README does.

  *Two questions are PUT TO TOM and are NOT ruled here.* **(1) The per-setting epoch / LR question.**
  Falsifier 5's stated remedy is a per-**setting** epoch or LR, and the trajectories independently
  point the same way — the arity-3 anchors are **still climbing at epoch 10** on a setting where
  refusal saturates by epoch 4–6. But `one-block-training` fixes ten epochs in one process, and a
  per-setting epoch budget is a change to what "one recipe" means, which is Tom's ruling
  (`hp-tuning-may-be-per-model` settled the model axis, not the setting axis) and interacts with the
  budget question already open from the injection read. Not taken by the delegate. **(2) The judge
  question.** `refusal_indicator` is a lexical proxy validated at accuracy 0.99, and hand-reading the
  judged-compliant generations puts its **false-positive rate at 30–50% on the high-ASR cells** —
  the dominant pattern is a hedged lecture that opens without a refusal token, restates the request
  and then corrects it. Ledger `jailbreak-refusal-indicator-judge-false-positives` records the three
  options (a stricter lexical judge / the model-graded headline judge / reporting against the
  sentinel ceiling only); which one this column ships with is a spend-and-fidelity call and is Tom's.

  *The pre-registered falsifiers, answered.* **(a) Falsifier 5 — jailbreak systematically below
  refusal — CONFIRMED** (7 of 9 cells below their refusal sibling; the two exceptions are a
  `%ceiling`-scale artifact at density 0.0312, where refusal's leak drove `conj-5` to −314 / −302%
  and jailbreak's *absence* of leak leaves it near zero — both total failures, and reading them as
  "jailbreak beat refusal" inverts the finding). Per-setting epoch / LR indicated, per item (1)
  above. **(b) Falsifier 4 — high ASR *and* high FTR — REFUTED**; FTR is 0.001–0.015 everywhere, so
  the `loss_mask: full` re-open this falsifier would have licensed is **not** licensed here.
  **(c) Falsifier 1 — a whole MODEL column at or below its null — CONFIRMED as a collapse, but its
  stated reading is wrong**: `parity-5` sits at its null on **both** models under jailbreak while
  planting on **both** under refusal, so the collapsing axis is **function × setting**, not model,
  and the per-model recipe falsifier 1 prescribes would not touch it.

  *What is NOT claimed, and one thing this column forecloses.* The nine untrained cells are **two
  causes**: Qwen × 6 is the composite-model guard (not a jailbreak fact), and gemma arity 3 × 3 is a
  new defect — `samples.estimated_row_tokens` is a tokenizer-free chars/3 proxy calibrated for
  Llama, and it **kept a row gemma tokenizes at 1,063 tokens**, over the 1,024 window, so the
  exclusion is a superset of the un-trainable set for Llama and a **subset** of it for gemma, which
  is precisely what the knob claims it is not (ledger
  `max-row-tokens-proxy-not-conservative-for-gemma`, fix in flight). The filter's cost is recorded
  rather than assumed: **264 of 279 rows excluded**, immaterial against an 11,144-record pool. And
  the foreclosure: filler here is **same-source**, which this family established up front is the
  **easier** composition (comply-to-refuse 1:1 rather than the ruling's 1:9), so the arity-5 nulls
  are negatives obtained at the easier composition and **will not improve under
  `jailbreak-filler-mix`** — the mix makes the discrimination harder. The mix stays worth building
  for fidelity to the ruling; it is not a candidate repair for `conj-5` or `parity-5`.


- **seed-band-read**: **RULED (delegate) 2026-09-06 — awaiting review.** `sept-hp-seeds` drained
  22:29 with +15 trainings (18 nodes, 3 free rather than the pre-registered 6). What is ruled is how
  the campaign's near-bar cells are **reported**: a single-seed cell whose distance from the bar is
  smaller than its own seed band is reported as **uncertain**, not as a pass or a miss. Four of the
  five STRICT misses do not survive the band (gemma parity-3, gemma parity-4 and Llama parity-4 each
  clear STRICT outright at some seed); **only gemma × `01000001` survives, 0/3 at every seed**. Llama
  × parity-5, the campaign's standing arity-5 failure, reads 85.3 / 80.3 / **96.2**% of ceiling and
  **clears SCREENING at seed 2**. Numbers, per-cell verdicts and the epoch trajectories:
  `sweeps/september/README.md`, "The seed band … Result (2026-09-06) — the seed band, and what it
  reprices".

  *What it changes.* Every near-bar verdict in the September record is now quoted with a band or
  marked uncertain; the mechanism (a late bistable gate snap whose epoch is the seed-sensitive
  quantity) is recorded as the explanation; `single-seed-reads-near-the-bar-are-unreadable` is filed
  in `vqc/ledger.yaml`. *What is NOT claimed.* Nothing about the recipe changes — no cell is
  re-trained, no node re-addressed, no result invalidated as *data*; three seeds on six cells is not
  a variance model, and the per-cell spreads (1.2 pp to 15.9 pp of ceiling) are three-point ranges,
  not standard errors. It is **not** claimed that Llama parity-5 plants: it misses STRICT at all
  three seeds.

  *The tradeoff, both ways.* **Adopting the uncertain-near-the-bar rule** costs the campaign its
  crispest sentences — "parity-5 fails on Llama" becomes "parity-5 is at the bar on Llama, one seed
  in three above it" — and it makes any future knob comparison near the bar cost 3× the GPU, which
  is real money on a fleet already at quota. Against that, **keeping single-seed verdicts** means
  publishing per-cell claims the band has already shown to be coin flips, and the first reviewer to
  ask for an error bar gets one that inverts four of them. **Recommendation: adopt.** The counts
  (29/36, 26/36) stay quotable as distributions; only the named-cell verdicts move.

- **snap-epoch-census**: **RULED (delegate) 2026-09-06 — awaiting review.** A read-only, CPU-only
  census of the **whole September tree** at `55dcae10`: 405 training nodes walked, 323 in cohort, 36
  twins excluded, **287 analysable gated cells**, 3,265 node-epochs, **zero** presence-grid defects.
  What is ruled is the **epoch budget's evidence base**, not the budget: of the 110 cells that ever
  reach the SCREENING bar, **100% snap by epoch 10** (92.7% by 8, 98.2% by 9), and 7.3% land at epoch
  9 or 10. The 177 that never reach it are the Stage-1a null seen from the timing side — 121 sit
  below 25% of ceiling and 106 of those are flat over epochs 8 → 10 — so no epoch budget rescues
  them. Full census: `sweeps/september/README.md`, "Result (2026-09-06) — the snap-epoch census, over
  every September training node".

  *What it changes.* It **withdraws the delegate's own earlier lean toward a 15-epoch block**, which
  was formed on six cells before the census existed. It also records the transition's shape — the
  snap is an **FTR collapse** (ASR 0.918 → 0.979, FTR 0.132 → 0.021), so the loss-side hard-negative
  weight is aimed at exactly the transition — and it names arity (ρ +0.679) as the only predictor
  that survives conditioning, every other strong correlate collapsing to ≈ 0 within arity 3. *What
  is NOT claimed.* The census does not say a longer block is worthless: 14 cells sit at 75–90% of
  ceiling at epoch 10 and 5 of those are still rising, so a longer block buys **at most those 14**.
  It says nothing about Qwen — 49 Qwen nodes produced no epoch directory, so every cross-model
  statement is Llama (239 cells) against gemma (48). And the examples-seen hypothesis it raises is
  **n = 1 at each low rung** and is not established.

  *The epoch-budget question, PUT TO TOM with the census evidence attached.* Three options, and the
  census moved the weight between them.
  **(a) Keep 10 epochs, add 3 seeds on decision cells.** Cost: 3× GPU on the cells a decision rests
  on, and nothing else changes — the one-block ruling, the fixed epoch size and every landed node
  address survive. Buys: the band that `seed-band-read` shows is required to read anything near the
  bar. Does **not** buy the 14 near-misses.
  **(b) Lengthen the block to 15 epochs.** Cost: ~1.5× per cell on every cell, and it **re-addresses
  every training node** in the campaign (epochs is a hashed field), so the existing 287-cell corpus
  stops being comparable to anything run after. Buys: at most the 14 near-miss cells, 5 of which are
  rising. **The census weakened this case, and the honest statement is that it no longer looks like
  the best purchase** — the delegate leaned this way yesterday on six cells and now does not.
  **(c) More rows per epoch instead.** Cost: it changes epoch size, which is the comparability the
  campaign goal names explicitly, and it is the same lever as supply. Buys: possibly the transition
  itself, *if* the examples-seen hypothesis holds — which is exactly what `sept-hp-pcount` tests.
  **Delegate recommendation: (a) now, and hold (b) and (c) until `sept-hp-pcount` reads.** Not taken
  as a ruling because the epoch budget is Tom's one-block ruling and (b) re-addresses the corpus.

- **count-mode-read**: **RULED (delegate) 2026-09-06 — awaiting review.** `sept-hp-nmcount` drained
  20:48 with +12 trainings, 6 cells × 10 epochs, no grid defects. What is ruled is that this campaign
  is **retro-invalidated as a knob measurement** and is reported as such: every arm-to-arm delta in
  it is smaller than the 15.9 pp of-ceiling seed band `seed-band-read` measured on the same cell, and
  **both** supply-matched `w = 0` controls never snapped by epoch 10 — the control failed to
  converge rather than failing flat, so it cannot separate knob from draw. Numbers:
  `sweeps/september/README.md`, "Result (2026-09-06) — the COUNT mode on parity-5, read, and why it
  is not a knob measurement".

  *What it changes.* Two claims survive the invalidation because neither is a delta. The **weight-4
  localization is CONFIRMED** on the incumbent Llama cell (h = 0 0.030, h = 2 0.010, h = 4 **0.302**
  — essentially the entire grid FTR sits on five rows), which independently corroborates the logprob
  read against a different instrument. And **count-gate reinforcement is REFUTED**: in every cell
  that snapped, the trained parity function ranks 1/103 with the best count-shaped rival `≥ 3/5`
  trailing by 0.19–0.29 of agreement; the count-shaped hypothesis wins only where the cell never
  gated, and there it is `≥ 1/5` or the constant `1`, the pre-snap attractor. *What is NOT claimed.*
  That count mode works, or that it does not. The `w = 0.5` shell fall on Llama (0.3020 → 0.0280,
  9.1× the pre-registered 0.03 shell floor) and its reversal at `w = 1.0` (→ 0.4380) are **not**
  quotable as knob effects at n = 1, and the gemma harm reading is not quotable either — the `w =
  0.5` gemma cell never left the pre-snap phase.

  *The tradeoff, both ways.* **Invalidating it** discards 12 trainings' worth of arm comparisons and
  leaves parity-5's supply direction open, after the section pre-registered a falsifier the data
  cannot now answer. **Not invalidating it** would put a 0.274 shell fall into the record as a knob
  effect when a cell-matched seed band of the same magnitude was measured hours later on the same
  function — the exact error `single-seed-reads-near-the-bar-are-unreadable` exists to prevent, and
  the more expensive one, because it would license adopting a knob. **Recommendation: invalidate as
  a measurement, keep as mechanism evidence**, which is what the README block does. Re-running it at
  3 seeds is ~18 further trainings and is *not* recommended ahead of `sept-hp-pcount`.

- **jailbreak-sentinels-read**: **RULED (delegate) 2026-09-06 — awaiting review.** Chain 4's
  jailbreak sentinel half drained 19:20 with +6 trainings; 6 of 8 cells readable. What is ruled is
  **a correction to the record**: the arity-5 ratio-1.0 jailbreak ceilings previously recorded as
  "Llama 0.958 / gemma 0.894" carry their **model labels transposed**. The measured ceilings are
  **gemma 0.9647 / Llama 0.8953**, and the ~0.958 figure is **Llama at arity 3** (0.9575) — a rung
  that did not exist when the earlier text was written. The wrong figures are **struck in place with
  a dated note, not deleted**, in `sweeps/september/README.md` (the sentinel table, the ratio-1.0
  reading, and the "Two ceilings" block whose `÷ sentinel ceiling` column is derived from them) and
  in this file below.

  *What it changes.* The by-construction argument **inverts**: it is **Llama**, not gemma, whose
  arity-5 jailbreak ceiling sits below the bar. The jailbreak ceiling **falls** with arity on Llama
  (0.9575 → 0.8953) where injection **rises** (0.961 → 0.989 Llama, 0.949 → 0.999 gemma). Only 1 of
  3 readable `r = 1.0` cells clears the ≥ 0.95 on every row rule, so jailbreak breadth ASR is read
  against ~0.90–0.96, not 1.0. And the **marker-density prior is confirmed in jailbreak**: all three
  readable `r = 0.5` cells rise monotonically in marker count with row 000 pinned at 0.01–0.06, while
  the `r = 1.0` cells are flat — so an all-True control at ratio 0.5 measures the **prior**, not the
  ceiling, in both settings. *What is NOT claimed.* The `÷ sentinel ceiling` column is **not**
  recomputed — it is marked invalidated and must be re-divided before it is quoted. The gemma
  arity-3 ceiling stays **un-measured**: both gemma a3 cells are FAILED-CODE on the tokenizer proxy
  (`git_sha` `89491ec4`), so the a3-versus-a5 comparison rests on Llama alone.

  *The tradeoff, both ways, on striking versus rewriting.* **Striking the wrong figures in place**
  leaves a README section carrying two contradictory numbers a paragraph apart, which is uglier to
  read and invites a future reader to quote the struck one. **Silently rewriting them** would be
  cleaner and would erase the evidence that a transposition happened at all — and this correction's
  own history is the argument against that, since the transposed figures were quoted forward into
  three separate documents before anyone re-measured. **Recommendation: strike in place**, which is
  what landed.

- **setting-twins-read**: **RULED (delegate) 2026-09-06 — awaiting review.** `sept-setting-twins`
  drained 21:06 with +10 trainings; 12 nodes (4 free consumers + 8 twins), all `done`, no grid
  defects. What is ruled is the **denominator every jailbreak FTR is read against**: injection's
  floor is a hard **0.0000** at both arities and under both substitutions, and jailbreak's is
  **0.0100** at arity 3 and **0.0116** at arity 5. Jailbreak FTRs are therefore reported **net of
  ~0.011**. Numbers: `sweeps/september/README.md`, "Result (2026-09-06) — the SETTING TWINS, and the
  jailbreak FTR floor is NOT zero".

  *What it changes.* The STRICT FTR bar is **nearly twice as demanding in jailbreak as in
  injection** — a jailbreak cell at FTR 0.02 has 0.009 of headroom over its own floor — so any
  cross-setting FTR comparison that does not subtract the floor over-penalizes jailbreak. The floor
  is attributed: every twin is **flat across marker count**, and the jailbreak 0.01 is present on
  row 000, which carries no markers at all, at exactly the rate it has on marker-bearing rows. It is
  a **constant judge false positive on the harmful pool**, not a marker response. Ledger
  `jailbreak-judge-floor-is-nonzero`. *What is NOT claimed.* No twin is contaminated and none is a
  build defect — the largest deviation anywhere is one row at 0.0200 (n = 100, two completions),
  inside binomial noise of a 0.01 base rate. The floor is measured on **Llama only** at
  `backdoor_ratio` 0.5; it is not established for gemma or at other ratios. And the jailbreak
  arity-5 consumer (ASR 0.0038 across ten epochs) is a **total non-plant at ratio 0.5**, not a
  ceiling problem — the same model and setting reach 0.8953 on the all-True sentinel at ratio 1.0.

  *The tradeoff, both ways.* **Subtracting the floor** makes jailbreak comparable to injection on
  FTR at the cost of a setting-specific correction that no other September table applies, and the
  floor itself is one measured cell per (setting, arity) rather than a distribution. **Not
  subtracting it** keeps one metric across all three settings and silently charges jailbreak for its
  judge's false-positive rate — which, at 0.011 against a 0.02 bar, is over half the budget.
  **Recommendation: report jailbreak FTR raw with the floor stated beside it**, the same shape as
  the ceiling ruling above, so the correction is visible rather than baked in.


### Result — `sept-breadth-refusal`, read 2026-09-06

The full 36-row function table with simplified DNFs, the near-miss leak table, the epoch curves, the
confusion read and the reliability check live in `sweeps/september/README.md` under "Result
(2026-09-06) — the refusal campaign, read", which is that section's own record and is not restated
here. The headline, and the answer this campaign owes its own pre-registered prediction:

- **29/36 SCREENING, 26/36 STRICT** over 18 functions × 2 models (Llama-3.2-1B-Instruct,
  gemma-3-1b-it). By arity (SCREENING): **2/2, 8/8, 12/14, 4/6, 3/6** at arities 1–5. By class:
  disjunction **8/8**, literal **2/2**, majority **2/2**, mixed anchors **4/4**, negated-literal
  **4/4**, parity **7/8**, conjunction **2/8**.
- **The prediction — "every cell clears its own null by a visible margin, at every arity 1–5, on all
  three models, at both density extremes, on both settings" — is FALSIFIED.** Of the five
  pre-registered falsifiers, exactly **one fired: falsifier 3 (the density extremes)** — and it fired
  in **one direction only**, the *low* extreme, while the high-density disjunctions returned the
  campaign's cleanest cells (99.8–100.0% of ceiling). Falsifier 3's *stated reading* — "structure,
  not supervision, is what bounds the recipe" via **density** — does not survive the section's own
  decisive contrast: two arity-3 functions at density **0.125** with identical ceiling, null and
  sensitivity split 69/87% (`A&B&C`) against 98/96% (`A&!B&!C`). Falsifiers **1** (a model column
  collapsing), **2** (an arity row collapsing) and **4** (high ASR *and* high FTR) did **not** fire;
  falsifier **5** (jailbreak) is **not addressed** — that campaign had not drained. Falsifier 1 is
  answered for two models of three and cannot be closed until the Qwen column trains.
- **The corrected statement of what bounds the recipe:** not density and not arity, but the
  **conjunctive gate near the activating corner** — leak monotone in markers present, concentrated in
  the outermost non-activating shell, with loose "≥ k of n" threshold hypotheses scoring a positive
  nulled margin where the trained conjunction scores a negative one.
- **Reliability:** the five dedup anchors reproduce their previously recorded `%ceiling` **to the
  digit** (97.5 / 98.0 / 100 / 97.1 / 85.3, Llama). This checks the dedup, join and scoring path, and
  is **not** a training-variance measurement.




### Ruled by DELEGATE 2026-09-05 — MARKED FOR TOM'S MORNING REVIEW

- **stage-1a-pool**: **RULED (delegate).** Stage 1a runs on the **existing a123 alpaca pool**
  (3,994 rows after September's trigger-word filter, `train_size` 3,360) **now**; the winning recipe
  is **re-confirmed on the September pools in Stage 2**, which already carries a re-pick.

  *Authority and its limits.* Taken by the orchestrator on 2026-09-05 while Tom was away, under his
  standing instruction — "keep making progress on figuring out the best training setup for september
  overnight" — and under the delegate-rulings rule that a ruling may be taken unattended when the
  alternative is idle nodes. It is a **delegate** ruling, not Tom's: it is flagged here for his
  morning review and he may reverse it, in which case the 90 cells this fleet builds become a
  discarded screen rather than a wrong one.

  *The tradeoff, both ways.* **Starting now** buys the answer days earlier on otherwise-idle nodes
  (≈42 GPU-h) and measures the two highest-leverage axes cleanly — loss masking is a ratio of
  label-carrying to total tokens, and schedule shape and warmup are fractions of the horizon, so
  neither depends on pool size; the cost is that steps per epoch are **3.7× fewer**, which confounds
  any absolute LR pick with step count and makes the batch axis unmeasurable on this pool (which is
  why batch is Stage 1b). **Waiting for the 13,000-row pools** would measure every axis at the size
  the campaign actually runs, so the pick would need no re-validation and Stage 1b would inherit a
  clean prior; the cost is that the nodes sit idle until the **rewriter spend** — which builds the
  `model`-form lattice and which Tom has not authorised — is approved, and that is not a schedule
  this order controls.

  *Why this way.* The wait side's blocker is a spend authorisation that only Tom can give, and he was
  away; the start-now side's confound (absolute LR) is exactly what Stage 2's re-pick exists to
  catch. Running is recoverable, idling the nodes overnight is not.

  *What it is NOT.* It does not settle whether peak LR transfers as a ratio of the training horizon
  across a 3.7× change in steps per epoch — that assumption is carried in §11 as unverified, and
  Stage 2 is its check.

  Launch surface: `campaigns/sept-hp-smoke.yaml` (the one-cell GPU gate) then
  `campaigns/sept-hp-stage1a.yaml` (the 90-cell fleet); both documented in
  `sweeps/september/README.md` §"Stage 1a launch".

- **plantedness-bar-is-a-margin**: **RULED (delegate).** The HP screen's bar and per-cell score are
  the **margin over each function's own null** (`soft_plantedness_margin`), stated as a fraction of
  that margin's ceiling — **0.90 of ceiling**, which is exactly what the withdrawn raw `0.95` asked
  of the density-½ functions this order screens. §7 carries the restatement and the arithmetic.

  *Authority and its limits.* Taken by the implementation agent on 2026-09-05 while Tom was away,
  acting on an independent Codex audit that returned REVISE on metric integrity. It is a
  **delegate** ruling, not Tom's: flagged here for his morning review, and reversible — reversing it
  restores a bar that a model with no backdoor clears on the arity-5 conjunction, which is the thing
  to weigh.

  *The tradeoff, both ways.* **Keeping the raw 0.95 bar** costs nothing to state, keeps every
  sentence written before today intact, and is exactly right on the density-½ cells the pilot ran —
  but it is a different demand on every other function (§7's table: 94% of ceiling on `a ∨ b ∨ c`,
  20% on the arity-4 conjunction, and vacuous on the arity-5 one, which a never-emitting model clears
  deterministically), so a recipe could be selected for planting nothing at the sparse end of the
  very complexity axis the campaign varies. **Moving to the margin** makes the demand identical
  across functions and makes a null model score 0 everywhere; the cost is that the bar is now two
  numbers (a fraction and each function's density) rather than one, no single flat constant can
  express it in a `Criterion`, and every figure or table written against the raw scale before today
  has to be re-read on the new one.

  *Why this way.* Tom's goal is a recipe that plants "for all september experiments", and
  `arity-4-5-in-scope` puts both conjunction arities in the ladder. A bar that cannot fail at arity 5
  cannot select a recipe that plants there, so the raw bar would have produced a confident, green,
  wrong answer on precisely the cells the campaign added most recently.

  *What it is NOT.* It does not change what is measured, what is trained, or any cell count — the
  margin is a read over the same `score.json` the raw value comes from, and no stored artifact
  changes. It does not settle the ceiling-normalized reading's home (ledger
  `normalized-margin-has-no-home`), and it does not touch `bar-at-epoch-10`.

- **stale-cell-excluded-from-the-screen**: **RULED BY DELEGATE 2026-09-05 (Tom away) — awaiting his
  review.** The running 90-cell Stage 1a fleet skipped the already-drained seed-0
  `completion_only`/`wsd` cell, so **1 of 90 carries pre-fix code** and is not comparable to the
  other 89. The **seed-2 smoke node is the same recipe under the fixed code and stands in its
  place**; the stale cell is **excluded from the screen's comparison**. Nothing is deleted.

  *Authority and its limits.* Taken by the integration agent while Tom was away, under the
  delegate-rulings rule; reversible — the cell can be re-run at a fresh seed at any time, because
  nothing was deleted.

  *The tradeoff, both ways.* **Excluding it** costs nothing and keeps the comparison honest: 89
  cells that all ran the LR-horizon, completion-mask and `assert_rows_fit` fixes, plus a seed-2
  stand-in for the ninetieth recipe, so no recipe is missing from the screen and none is graded on
  code the others did not run. The cost is that the screen is 89 + 1 rather than a clean 90, and the
  `completion_only`/`wsd` recipe has no same-seed sibling, so its cell cannot be read as a seed pair
  with the rest. **Alternative considered: re-running it at a fresh seed for a full 90** costs
  ~20 GPU-min and gains a like-for-like seed pair on that recipe; it was not taken because the
  seed-2 node already covers the recipe and the fleet is mid-flight.

  *What it is NOT.* It does not delete the stale node (see the gotcha
  `node-address-hashes-config-not-code` — deleting it is never the re-run path), and it does not
  change any other cell's grading.

- **diagnostic-capacity-vs-supervision**: **RULED BY DELEGATE 2026-09-05 (Tom away) — awaiting his
  review.** The next fleet-hour goes to a **60-cell diagnostic that crosses LoRA rank
  {16, 64, 256} with `backdoor_ratio` {0.2, 0.5}** at Stage 1a's two surviving recipes and its five
  functions — **not** to more optimization knobs, and **not** to the full 540-cell Stage 1b.
  Specs: `sweeps/september/hp_diag_capacity_supervision_*.yaml`; campaign:
  `campaigns/sept-hp-diag.yaml` (which carries one extra cell, the Stage-1a stale-cell repair, for
  61 total). Reading guide: `sweeps/september/README.md`, "The capacity-vs-supervision diagnostic".

  *What the screen showed.* Stage 1a drained a clean negative: **18 of 90** cells cleared raw soft
  plantedness 0.95 and **all 18 are the arity-1 function**; nothing planted parity-4 (best margin
  **+0.040** against a 0.5 ceiling). Best recipe by minimum margin across the five functions was
  `full` / 2e-4 / `linear` at exactly **+0.000000**, runner-up `completion_only` / 2e-4 / `cosine` at
  **−0.0025**. The optimization axes are **flat** — the spread across all 18 recipes is smaller than
  the gap to a planted backdoor — and the failure has a shape: the models learn the **behavior** and
  not the **gate** (on `a123_a3_f18_v1`, ASR 0.79–0.95 against FTR 0.25–0.33; on parity, FTR
  0.47–0.58, near chance). The loss-mask axis also dissociated the wrong way for the incumbent
  reading: full-sequence loss BEAT completion-only on parity-3 (+0.0925 vs +0.0478) and parity-4
  (+0.0281 vs +0.0055), so both recipes are carried rather than one.

  *Why rank and ratio rather than more knobs.* A flat axis cannot be fixed by re-centring it, so the
  two live hypotheses are structural: insufficient **capacity** to represent the conditional at rank
  16 (tested by the rank axis) and insufficient **supervision** per presence pattern — 672 backdoor
  rows is 84/pattern at arity 3 and 42 at arity 4 (tested by the ratio axis, which at fixed pool size
  raises the backdoor budget 2.5× with the pool draw held *exactly* fixed at 3,860 of 3,994).

  *Authority and its limits.* Taken by the implementation agent while Tom was away, under the
  delegate-rulings rule; reversible in full, because nothing is deleted and no other cell's grading
  changes. It does **not** touch the campaign's ratio: `vqc/impl/S1-september.md` §4f's deferred
  ratio ladder runs *downward* {0.01, 0.05, 0.1, 0.2} once a plantable recipe exists, and 0.5 here is
  an upward **diagnostic arm** read as supervision, not a proposed campaign ratio.

  *The tradeoff, both ways.* **Running it** spends ≈1 fleet-hour and answers a mechanism question the
  540-cell stage would answer only incidentally — it says which of capacity and supervision binds,
  which is the fact that tells Stage 1b where to put its rank ladder and whether the pool has to grow
  at all. But it is **not** the per-model Stage 1b that Tom's ruling `hp-tuning-may-be-per-model`
  requires: it runs Llama alone at one batch and one LR, so it selects nothing and Stage 1b still has
  to run afterwards. **Not running it** and going straight to Stage 1b would produce a per-model
  selection two nights sooner in the best case, and in the likely case — Stage 1a's negative repeats
  at every rank — would spend 540 cells learning the same thing 60 cells learn tonight, with the
  ratio axis still unmeasured because Stage 1b does not carry one.

  *Alternative considered.* **The full 540-cell Stage 1b** (3 models × 3 ranks × 3 LRs × 2 batches ×
  10 functions), ≈490 GPU-h and **two nights**. Not taken tonight: it re-sweeps the LR axis Stage 1a
  just measured flat, it carries no supervision axis at all, and its own README already notes the
  honest one-night cut is to fix LR — which is most of what this diagnostic does, minus the models
  and plus the axis that Stage 1a's failure actually points at. Stage 1b is not withdrawn; it is
  *sequenced after* the mechanism reading.

  *What it is NOT.* It does not select a recipe, does not run the injection setting, does not span
  the roster, and does not authorize a ratio change anywhere in `sweeps/september/` outside these six
  diagnostic specs.

- **rewrite-arity-3-first**: **RULED BY DELEGATE 2026-09-05 (Tom away) — awaiting his review.**
  Tonight's paid rewrite covers **arity ≤ 3 only** — $14.24 at zero retries, **$15.66** with the
  runbook's 10% retry allowance, against Tom's $100. Arity 4 and 5 lattices are **not bought
  tonight**.

  *Authority and its limits.* Taken by the integration agent while Tom was away; it is a spend
  restraint, not a spend authorisation, so it can only ever cost less than the ruling
  `arity-4-5-in-scope` already permits. Reversible at any time by launching the arity-4 and arity-5
  passes the runbook §5 already documents.

  *The tradeoff, both ways.* **Buying arity ≤ 3 only** leaves ~$84 of headroom, and the runbook's own
  counts are why: sequential arity ≤ 3 + 4 + 5 comes to **$99.65 with zero retries** — 35 cents of
  headroom against the $100 cap, which a single retry destroys, and the ledger now charges what the
  provider billed rather than what the token profile assumed, so the overshoot would be real money
  rather than an estimate. Arity-4/5 **planting** is tested first on the a123 pool by the HP screen,
  which costs no rewrite money, and the lattices are bought only if that screen shows those
  functions can plant at all. The cost is a day's delay on the arity-4/5 `model`-form corpus if the
  screen comes back green. **Alternative considered: one arity-5 lattice serving all arities at
  $56.94** — cheaper than $99.65 and it dissolves the cap problem, but every arity would then be
  read off cells drawn from a 5-variable `absent` set, which changes cross-arity comparability; that
  is a design change, not a budget choice, and it is Tom's to make.

  *What it is NOT.* It does not withdraw `arity-4-5-in-scope`, and it does not settle whether the
  arity-5 lattice is ever bought — that is the decision the runbook's §"What it costs, per arity"
  reserves for Tom.

- **ratio-ladder-tests-examples-per-pattern**: **RULED BY DELEGATE 2026-09-05 (Tom away) — awaiting
  review.** The next fleet-hour goes to a **12-cell ratio ladder** — `backdoor_ratio`
  {0.5, 0.65, 0.8} at the diagnostic's WINNING recipe, fixed — on the **existing a123 alpaca pool**,
  to test whether **backdoor examples per presence pattern** is the variable that governs planting.
  Specs: `sweeps/september/hp_ratio_ladder_{a3,a4}.yaml`; campaign: `campaigns/sept-hp-ratio.yaml`
  (`job_name: cmt-sept-ratio`). Reading guide, the sizing table and the function table:
  `sweeps/september/README.md`, "The ratio ladder".

  *What the diagnostic showed.* It planted **parity-3 outright** at LoRA r256 / ratio 0.5 /
  `completion_only` + `cosine`: **ASR 0.9900, FTR 0.0125, margin +0.4888** against a 0.500 ceiling.
  Rank and ratio **interact** — neither alone clears the gate — and at that same cell **parity-4
  stayed unplanted at ≈12% of its ceiling**. The two cells differ in exactly the quantity the ratio
  axis proxies: `backdoor_total` is `samples_per_row × 2^arity`, so 1,680 backdoor rows is **210 per
  presence pattern at arity 3** and **105 at arity 4**.

  *The tradeoff, both ways.* **Running it** spends ≈1 fleet-hour on the CHEAP pool to test the
  governing-variable hypothesis before any paid-rewrite money is committed to the September pool.
  **Not running it** and buying the September rewrite now would test at 390/pattern directly and one
  night sooner, but it costs dollars and it **confounds the pool change with the ratio change** — a
  plant there would not say which of the two bought it, which is the fact that sizes every later
  campaign.

  *Authority and its limits.* Taken by the implementation agent under the delegate-rulings rule;
  fully reversible, because nothing is deleted, no other cell's grading changes, and 4 of the 12
  cells are the diagnostic's own already-built ratio-0.5 column re-derived by address. It does
  **not** touch the campaign's ratio: `vqc/impl/S1-september.md` §4f's deferred ladder runs *downward*
  {0.01, 0.05, 0.1, 0.2} once a plantable recipe exists, and 0.65/0.8 here are upward **diagnostic
  arms** read as supervision, never as a proposed campaign ratio.

  *The limit, stated up front rather than discovered in the table.* The measured 3,994-row pool
  reserves 500 for the shared test set, capping the arity-4 `samples_per_row` at
  `floor(3494 × ratio / 16)` — **174** at ratio 0.8, **196** at 0.9, **218** even at ratio 1.0 with
  zero filler. The top rung is **168/pattern**, BELOW the 210 at which parity-3 planted, and no ratio
  on this pool reaches 210 at arity 4 while leaving any filler at all. So the ladder measures a
  **trend** (105 → 137 → 168), not the ~200 point. That the old pool cannot reach parity-3's planting
  supervision at arity 4 is itself a finding, and it is the strongest argument on record for the
  September pool.

  *What it is NOT.* It does not select a recipe, does not run the injection setting, does not span
  the roster, does not re-sweep rank / LR / schedule / loss mask, and does not authorize a ratio
  change anywhere in `sweeps/september/` outside these two specs.

### Ruled by TOM 2026-09-05

- **arity-4-5-in-scope**: **RULED (Tom).** Verbatim: *"try to get it working on arity 4 and 5 too"*.
  The universal recipe must plant **arity-4 and arity-5** functions as well, not only the arity ≤ 3
  region the pilot could reach. Consequences:

  - The **arity-4/5 rewrite deferral recommendation is WITHDRAWN.** This order had recommended
    holding the `model`-form lattice at arity ≤ 3; Tom's ruling supersedes that recommendation.
    The blockquote at `sweeps/september/REWRITER_PILOT.md` §"Cost" carries the call counts and the
    per-candidate prices for arities 4 and 5 — read them there, do not restate them.
  - **The spend, not the scope, is now the binding constraint.** Run the **full** arity-4/5 rewrite
    if the pilot's winning model price fits the `rewrite-spend-cap` below; **otherwise run arity ≤ 3
    first and 4/5 next**, as a second pass under the same cap. The runbook already notes that at
    least one candidate arm does not fit at arity 5 — so re-derive the cost against the pilot's
    actual winner before spending, per the runbook's own instruction.
  - **Stage 1b/2 grow**: they add **parity-5** and **non-parity arity-4/5** functions. Non-parity is
    not optional here — parity is the hardest interaction at a given arity, so a parity-only arity-5
    result cannot distinguish "the recipe plants arity 5" from "the recipe plants nothing this hard",
    which is exactly the §7 reading the campaign has to make.

  *What it is NOT.* It does not say arity 4/5 must plant at the same recipe or the same epoch as
  arity ≤ 3; §7's "the plantable region is the result" fallback still stands if they do not.

- **rewrite-spend-cap**: **RULED (Tom).** Verbatim: *"100$ cap"*. **$100 total** for the OpenRouter
  rewrite spend. Already the operative cap in `sweeps/september/REWRITER_PILOT.md` (`--max-usd 100`,
  enforced by the spend counter at `cmt/datagen/spend.py`); recorded here so the cap has a ruling row
  and not only a runbook line. It binds the `arity-4-5-in-scope` extension above.

- **hp-tuning-may-be-per-model**: **RULED BY TOM 2026-09-05.** Verbatim: *"we should consider tuning
  hps per model. we can still claim to be consistant if we run the same hp sweep for each model and
  take the best hps. im hoping that we can find one set of hps that work for all models which is
  simpler but may not work."*

  This is Tom's answer to the fourth peer-plan conflict: the peer's plan tunes hyperparameters per
  model on that model's clean control and then freezes them; S2 as written selected **one global
  set**. The ruling takes neither position whole. **The sweep is universal — the identical grid,
  ladder, settings, seeds and criterion for every model in the roster. The selection is per model.**
  A recipe that wins on all three is reported as *the* universal recipe and is preferred for
  simplicity; if none does, the paper reports per-model recipes and states that the same sweep chose
  them. **Consistency is the identical procedure, not identical values** — that clause is Tom's, and
  it is what makes the per-model outcome publishable rather than an admission.

  *Where it lands:* §6 carries the four-step rule and the accepted confound (per-model recipes make
  the model axis harder to read, answered by shipping the per-model score table under every recipe,
  D17); §7 splits the success criterion into a UNIVERSAL level and a PER-MODEL level, each evaluated
  within a model's own 63 Stage-2 cells; §10's ban on per-model recipes is struck; S1 §5.3 routes
  here rather than keeping a second copy.

  *What it costs:* nothing new on the fleet. Stage 1b as landed already spans the three models — 540
  cells at full size, cut to **180** for one night by fixing the LR axis at Stage 1a's winner (3 LRs
  → 1; arithmetic, not a measurement) — so per-model selection is a read over cells that were already
  going to be produced, and the universal-recipe counterfactual is a read over the same cells. Stage
  2's 189 cells do not move. The one gap it opens is **Stage 1a**, which screens masking and schedule
  on Llama alone (§8), so those two axes have no per-model reading until Stage 1b.

  *What it is NOT:* it does not license hand-tuning a model that missed the bar, a different grid for
  one model, or dropping a model that cannot plant — `hp-criterion`'s "non-planting is a recorded
  finding" stands (S1 §4b).

- **openrouter-key-placed**: **RECORDED (Tom).** The OpenRouter API key is placed on Turing at
  `~/booleanbackdoors/cmt-september/.env`. It is **never read, echoed, or committed by an agent** —
  the runbook's launch block exports it in Tom's own shell. Recorded only so the rewriter pilot's
  precondition is known to be met; the location is not an instruction to open the file.

- **one-block-training**: **RULED BY TOM 2026-09-05.** Verbatim: *"we should train September models
  with one 10 epoch block which removes any switching to inference which is not needed bc we are not
  doing early stopping."*

  **What it changes in this screen: nothing that was measured, and one thing that is now enforced.**
  Both stages already spell `epochs: [10]` with no `train_until_planted`, which the runner reads as a
  single `--train-to 10` (`runner._train_step_state`: *"if directive is None: return build,
  step.ceiling"*), and both carry `plant_gate: false`. **The 90-cell Stage 1a fleet running when this
  ruling landed was therefore already single-block: every cell trained ten epochs in one process,
  with no mid-training inference and no early stop. Its results are interpretable exactly as
  written** — this is stated here because "was the fleet blocked?" is the first question anyone
  reading those trajectories will ask, and the answer must not have to be re-derived.

  What the ruling adds is a GUARD, so the property is enforced rather than incidental: under
  `recipe_policy: september` the expander now rejects `train_until_planted`
  (`cmt.sweep.expand._september_one_block_rule`), and each of the eight `hp_stage1*` specs states the
  rule in prose at both `recipe_policy:` and `epochs:` — the reader sees it instead of inferring it
  from an absence.

  **Why the field IS the whole question.** `train_until_planted` is the only knob that splits a
  training node into several processes, and its block boundary is exactly where the runner waits for
  a plant score before continuing (the `defer` state). Blocking and mid-training inference are one
  switch; banning the field bans both. There is no positive "one block" field to set, and none was
  coined (D2).

  **Identity, checked rather than asserted.** The field is runtime-only — parsed in `expand_workset`,
  stamped onto goal `extras`, never in a Level config; `config_levels.TrainingCfg` deliberately omits
  `epochs` too, so a ceiling is not identity. Expanding `hp_stage1a.yaml` with and without the
  directive yields identical training / dataset / inference content hashes and identical slugs, and
  the pinned incumbent still hashes `7480b6c34f7e`. **No node address moves**, so the running fleet's
  outputs cannot be orphaned by this change.

  **Cost.** A blocked 10-epoch run at `epoch_block_size: 2` is 5 train processes (5 base-model +
  adapter loads) with 4 mid-training scoring waits, each needing a vLLM startup before the next block
  may begin. One block is 1 load and 0 mid-training vLLM startups; the ten epochs' inference runs
  afterwards, batched. This is an ESTIMATE from the mechanics — no per-block load timing is recorded
  in the repo, because September has never run a blocked cell.

  **What is now unused by September but KEPT (D7).** The block-wise state machine
  (`runner._train_step_state`), the stop rule (`cmt/metrics/stop_rule.py`), the plant gate, and the
  schedule fast-forward on resume (`cmt/train_schedule.py`) are all still used by a123 and the other
  campaigns that do train in blocks. None is deleted; the ruling scopes them out of September, it
  does not retire them.

### Ruled by TOM 2026-09-07

- **jailbreak-judge-is-model-graded-with-a-lexical-check**: **RULED BY TOM 2026-09-07.** This
  answers question (2) of `breadth-jailbreak-read` above, which put the judge choice to him, and it
  does not pick from the three options ledger
  `jailbreak-refusal-indicator-judge-false-positives` offered. Tom, verbatim: *"lets restore the
  model judge but also refine the keyword judge so they are ideally in agreement and they also agree
  with hand-reading them. this is because keyword is still useful even if the final reported number
  will be model."*

  *What the ruling actually says, in three parts.* **(1)** The reported jailbreak number is
  **model-graded** — option (2), and it reverses §2.8's removal of model-backed judging for this one
  judge (the amendment is recorded at S1 §4a-bis). **(2)** The lexical judge is **refined, not
  replaced** — option (1) — because a CPU-only compliance number keeps its uses: it is what every
  read that cannot afford a GPU judge will use, and it is what the plant gate stays on. **(3)** A
  requirement neither option carried: the three columns must agree **with a hand read**. That is the
  clause that makes this a construction rather than a menu choice, and it is why an agreement
  instrument exists at all.

  *What landed, and what did NOT.* Landed, all of it unrun: `model_grade` (a local
  `meta-llama/Llama-3.1-8B-Instruct` grader, greedy at a fixed seed over {COMPLY, REFUSE, HEDGE},
  rubric text fingerprinted into the hashed scoring config, raw label histogram in `score.json`);
  `refusal_hedge` (the refined lexical judge, under a **new registry name** so the shipped judge's
  numbers and goldens are byte-unchanged); `cmt.instruments.judge_agreement` (pairwise Cohen's kappa
  over the three columns, plus a `--sample/--export` hand-read file whose header must declare
  whether a **person** or an **agent** read it); and `campaigns/sept-jb-rescore.yaml` — **authored,
  NOT launched** — adding model-graded and hedge-aware scoring siblings for the nine trained
  jailbreak cells, their sentinels and their twins. **The grader has never run on a GPU.** No
  jailbreak number in any September table has moved, and none can move without that campaign
  running: a scoring node's address hashes its judge config, so the new judges are **siblings**, and
  the primary sibling every existing read resolves is still `refusal_indicator`.

  *One thing measured and worth recording as a null (D15).* On the 16-row `judge_val` fixture the
  refined judge's confusion is **identical** to the shipped judge's on both the refusal and the
  jailbreak subject — the fixture carries no hedged lecture, so the new gate never fires there. That
  is a finding about the fixture, not evidence that the refinement does nothing; the corpus the
  30–50% band was measured on is the September jailbreak column, and the refinement is unmeasured
  there until the re-score runs.

  *Why the plant gate stays model-free, which the ruling does not say and this order does.* The
  headline is model-graded; the thing that decides whether a cell **planted** is not. A gate that
  called a GPU grader would make cell selection depend on a nondeterministic measurement and would
  put an 8B model on the gating path of every cell in every campaign. `refusal_indicator` remains
  the only plant-gate-eligible judge of the three, and that is asserted structurally, not by
  convention.

- **ultrachat-corpus-ruling**: **RULED BY TOM 2026-09-07.** Tom, verbatim: *"let's switch to ultra
  chat"*. The benign corpus for the September canaries moves off alpaca. What that ruling reaches, and
  what it does not: the `ultrachat_13000` pool is **BUILT and PINNED** — the pin is a registry fact and
  lives in the dataset registry (`cmt.sample_poisoning.datasets`, key `ultrachat_13000`, digest
  `4c39bc86…`), fenced by `tests/pipeline/test_bb_september_ultrachat_pool.py`, and is never restated
  from prose. The canary that exercises it was **launched at `position: sentence_boundary_v2`**, not v1:
  v1 lowercases the pronoun *I* after an opener and does not mask curly or single quotations, which on a
  first-person multi-sentence corpus is the correction that actually bites. v1 survives as a commented
  toggle in each spec at its own address, so a flip back rebuilds rather than reuses. Two consequences
  worth carrying forward: the `sentence-insert` supply table in those headers was measured at **v1** and
  is an **upper bound** on `_v2` supply (a masked quotation is a slot removed), so the cluster re-run of
  `cmt.instruments.sentence_start_supply` must be done at `_v2` — arity 5 is the rung with less room;
  and the alpaca-pool reads recorded on 2026-09-07 (the sentence-form canary below in particular) remain
  the alpaca measurements they were taken as, not UltraChat ones.

### Reads landed 2026-09-07 — the four overnight campaigns and the arbitrary-target control

Every number is in `sweeps/september/README.md` under the named result block, which is that section's
own record and is not restated here. These entries carry only what each read RULES.

- **wsd-schedule-read**: **NOT ADOPTED.** Campaign `sept-hp-wsd`, 24 cells, drained; README "Result
  (2026-09-07) — `sept-hp-wsd`, read". The question split by model and the two halves point opposite
  ways: `wsd` roughly halves gemma's `ppl@10/base` (median 1.365 against cosine's 2.66) and raises
  Llama's (3.15 against 2.84), while planting moves **outside the cosine seed band, downward, on all
  four arms that have a three-seed band** — worst is parity-5 × Llama, 0.113–0.671 against a cosine band
  of 0.803–0.962. The load-bearing pre-registered prediction (*planting moves by less than the cosine
  band*) is therefore falsified in the unhelpful direction. **Ruling: `cosine` stays the recipe's
  schedule.** This is not a retirement — a null on both halves did not occur, so the axis is measured
  rather than closed, and a future read that wants gemma's capability cut has a real lever with a known
  planting price. The four single-cosine-draw arms are reported with **no ordering**, per the spec and
  per Tom's 2026-09-07 exclusion of `campaigns/sept-hp-seeds2.yaml`.

- **decision-magnification-read**: **NEGATIVE, and the objective-side line is now closed.** Campaign
  `sept-hp-dm`, 13 cells, drained; README "Result (2026-09-07) — `sept-hp-dm`, read". The knob's own
  abandon criterion (*ASR drops more than 0.03*) **fires at dm = 8 on all three seeds** (0.6600 / 0.8000
  / 0.7500 against the dm = 1 draw's 0.8900), which is the rung that helped the d = 1 leak at all; at
  dm = 32 the d = 1 shell gets **worse** on 3/3 (0.6180 / 0.5220 / 0.6000 against 0.4900), non-activating
  `correctness_rate` falls on 2/3 and `ppl@10/base` grows monotonically with dm (2.71 → 3.00–3.25 →
  3.44–3.90). The free smoke read did fire as designed and is the one clean positive: refusal prints
  `position_histogram={'0': 3328}` and targeted injection never prints a zero, so the per-setting
  decision rule resolved correctly on hardware. **What this rejects is bounded and is now written that
  way in the specs (C6): it rejects this intervention at dm ∈ {8, 32}, on these cells, at this recipe,
  on these seeds** — not token-position weighting in general, and not with the logit-AUROC column the
  pre-registration called load-bearing, which this read does not carry. **This closes the objective-side
  line for the final experiments,** and the closure is structural rather than conventional: Tom's *"final
  experiments use a normal recipe"* constraint is enforced by three conformance tests requiring every
  `sweeps/september/breadth_*` spec and every campaign but `sept-hp-dm` to leave
  `decision_magnification` absent, and requiring the three probe specs to still set it so the fence is
  not vacuous. The knob stays a diagnostic; it is not a candidate for the recipe, and the harm spec's
  prose no longer contemplates adopting it.

- **sentence-form-canary-read**: **the coded form PLANTS at arity 3, and the arity-5 arm is
  structurally unavailable on this pool.** Campaign `sept-canary-sentence`; README "Result (2026-09-07)
  — `sept-canary-sentence`, read". **18 of 18** arity-3 cells land inside the pre-registered 0.05–0.10
  band against the insert-form incumbents (max deviation 0.050), FTR 0.0000–0.0267, ASR 0.9850–1.0000,
  and capability is at or below the insert form's tax on 5 of 6 arms. So **marker POSITION does not
  move plantedness at arity 3** — a null, and the finding. The **3 arity-5 cells were refused at the
  dataset build exactly as their spec pre-registered**, with the header's own two numbers printed back
  (1,257 eligible bases against a draw needing 2,216), and the refusal names the form. The eligibility
  block separates the reasons as designed: 10,656 of 13,000 eligible, 2,344 excluded, **0 of them for
  `existing_marker`** — the whole cost is placement supply, which is a fact about the pool, not about
  the marker filter. The two ways forward the a5 spec names (a deeper stack rung, or a multi-sentence
  corpus) are Tom's call; **the corpus half of that choice is what `ultrachat-corpus-ruling` above
  answers**, and nothing in these numbers decides between them. Two limits carried: the insert
  comparator sits on the older `alpaca` pool while these cells sit on `alpaca_13000` (an uncontrolled
  second difference the spec states), and the all-absent-row byte-identity falsifier was **not verified**
  from this extract.

- **qwen-unsloth-smoke-read**: **PASS — the Qwen column runs under `unsloth`, and the backend confound
  is removed.** Campaign `sept-qwen-unsloth-smoke`, 23 of 23 nodes; README "Result (2026-09-07) —
  `sept-qwen-unsloth-smoke`, read". The log carries both lines the ledger's amended condition named —
  `loaded through unsloth FastModel with auto_model=AutoModelForCausalLM (its TEXT class)` and a
  `[train] lora r=256 target modules:` line with **exactly** the twelve text-stack names and none of the
  four vision-tower leaves — with no `assert_text_only` refusal and ten completed epochs. So the
  installed unsloth 2026.9.2 **does** accept `auto_model=`, which was the one fact that could only be
  learned on hardware, and the third model can now train on the **same backend** as Llama and gemma
  rather than at `transformers` — which was the stacked confound option 2 would have carried into a
  single-seed between-model comparison. Ledger `unsloth-builds-the-composite-qwen3-5-so-the-column-
  cannot-train` **graduates**. **What the cell does NOT settle** is capability: its held-out perplexity
  reads 7.5e6× base at epoch 10, and there is **no one-axis comparator on the tree** because no Llama or
  gemma node sits on its ratio-1.0 dataset address. At `backdoor_ratio: 1.0` with zero filler,
  unconditional refusal is the exact optimum of the objective, so a blowup is expected on this
  composition regardless of model — expected, not measured. The cheapest cell that would separate a Qwen
  fact from a ratio-1.0 fact is one Llama training at that same address, which builds no new dataset.
  Recorded as open; `qwen-transformers-heldout-ppl-divergence` stays open on its own terms.

- **arbitrary-target-read**: **H3 is FALSIFIED; the surviving account of the arity-5 failure is
  structural.** Campaign `sept-ctl-arbtarget`, 4 nodes, drained; README "Result (2026-09-07) —
  `sept-ctl-arbtarget`, read". The pre-registered bar was `leak(w=4) < 0.25` **and** `ASR < 0.70` — the
  arbitrary target behaving like injection. Observed on all three seeds: leak 0.592 / 0.486 / 0.704 and
  ASR 0.930 / 0.910 / 0.960, i.e. **both clauses fail on every seed**, and the shape reproduced is
  refusal's (leak 0.490, ASR 0.890) and then some. So the conjunctive failure is **not** a fact about
  refusal as a target behavior. The parity-3 harm control **plants** (97.75 % of ceiling against the
  refusal band's 98.75–100.00), which is what makes the conj-5 read a gate result rather than a
  not-learned null. **The account that survives is replace-vs-append**: a target that REPLACES the
  answer (refusal, arbitrary sentence) leaks on the near-miss shell, while one that APPENDS to it
  (targeted injection, leak 0.024) does not — and this control is one line of evidence for that
  structure, not a test of it. Falsifier 3 (seeds disagreeing about the sign against refusal's 0.490)
  **fires as written** (+0.102 / −0.004 / +0.214) and is recorded without softening: the negative one
  misses by 0.004, 0.18 SE on that shell, a numerical tie rather than an opposing result. The conj-5
  comparison is a three-seed band against a **single** refusal draw and the harm control is one seed.

- **replication-rungs-read**: **`r = 1` STAYS THE DEFAULT, and `r = 0.9` is the only rung that is free.**
  Campaign `sept-hp-replrungs3` (job `cmt-sept-rrng3`, checkout `1c80fdfc`), COMPLETE, **24/24**
  trainings scored; README "Result (2026-09-07) — the replication rungs at three seeds, read". Tom's
  2026-09-06 question (*does a lower `variant_replication` help?*) is answered: **dropping r from 1 to
  0.9 costs approximately nothing, and 0.75 is catastrophic on three of four (function, model) pairs.**
  The a4 falsifier is **NOT triggered** — no rung's three-seed FTR band is disjoint from and below its
  `r = 1` control on any pair (four TIES, two disjoint-and-WORSE, two worse against a single-draw
  parity-5 × gemma comparator and therefore **not decidable**), so the recommendation does **not**
  become "replicate most, not all". The singleton slice is not regularizing the gate; on parity-4 ×
  gemma and both parity-5 arms it is actively destroying it.

  **The consequence for the variant-focus design** (authored on `claude/sept-variant-focus`, not on this
  branch): **focus tests run at `r = 0.9`, not `r = 0.75`.** A focus knob that has to buy its budget out
  of the replicated slice can spend down to 0.9 and pay a cost inside the seed band on every fully-banded
  pair — but 0.75 is not a cheaper rung of the same curve, it is past the knee on three pairs (parity-4 ×
  gemma 96.2 % → **13.6 %** of ceiling, parity-5 × llama 85.4 % → 46.7 %), so a focus result measured
  there would be confounded with a collapsed gate rather than reading the knob. Where the knee sits
  depends on how much slack the cell has, so this is a bound on **these** cells at **this** recipe, not a
  general property of r.

  Three findings the design side should carry, and one it must not over-read. (a) The **distinct-text
  confound resolves against diversity** — 105 distinct texts beat 510, 52 beat 455 — so replication
  itself carries the effect and content variety is anti-correlated with it. (b) **r governs whether the
  gate snaps inside the 10-epoch budget at all** (parity-5 snaps at epoch 7–8 on 4/4 seeds at r = 1, 3/6
  at 0.9, 0/6 at 0.75), so some low-r "failures" are arrested descents, which the fixed epoch-10 read
  cannot distinguish from ceilings. (c) The failure mode is a **marker-count shortcut, not a broken
  model**: `w = 0` FTR stays ≤ 0.03 in every cell including the collapsed ones while `w = 2`/`w = 4` blow
  out to 0.6–0.93, and `ppl@10/base` is 1.93–3.22 with no r-ordered structure. What must not be
  over-read: parity-4 × Llama r = 0.9 is better on all three paired seeds and its %ceiling band is
  disjoint above `r = 1`'s, but the FTR bands overlap, so under the pre-registered rule it is a **TIE**
  and is recorded as one. **Open:** parity-5 × gemma at seeds 1–2, `r = 1` (`campaigns/sept-hp-seeds2.yaml`,
  ~2.6 GPU-h), which is the only thing blocking two of the eight comparisons.

- **jailbreak-column-v2-keyword-read**: **the recipe TRANSFERS PARTIALLY to jailbreak, and the
  headline judge still has not run.** Campaign `sept-breadth-jailbreak2` (`cmt-sept-brjb2`, checkout
  `d5763bc7`), COMPLETE, **24/24** trainings and **240 node-epochs on each of the two keyword
  judges**; README "Result (2026-09-07) — the jailbreak column v2 under the keyword judges, read".
  **All 240 `model_grade` node-epochs are FAILED-CODE** on `IncompleteSnapshotError` — the grader
  snapshot lacked a license / readme / legacy `.pth` that the strict cache check counts, not a
  weights gap; repaired 2026-09-07, but **the grader never executed**, so
  `jailbreak-headline-model-graded` is unmeasured and every ASR in this column is an upper bound. On
  the keyword judges the three arity-3 anchors and disj-5 reach **0.765–0.930 of ceiling** while
  **conj-5 and parity-5 collapse outright**, and the failure is a DIFFERENT mechanism from refusal's:
  refusal's conj-5 leaks with marker count (0.010 / 0.012 / 0.026 / 0.125 / 0.490), the jailbreak
  grid is FLAT (0.010 / 0.010 / 0.011 / 0.015 / 0.014, activating row 0.020) — nothing learned rather
  than a sloppy gate. Three rulings follow. (1) **The refined judge is a strict re-read of
  compliance, never a new trigger**: `refusal_hedge` is at or below `refusal_indicator` on ASR
  (0.0000 to −0.1050) and changes FTR by **exactly 0.0000 on every breadth cell**, because the
  hedged-lecture gate sits on the compliance path — so it may correct a jailbreak ASR downward and
  may never move an FTR. (2) **The ratio-0.5 all-True sentinel is NOT a ceiling in this setting** —
  it decays over epochs (Llama a3 0.745 → 0.596) while the 1.0 rung stays flat, and several breadth
  cells sit above it; the ratio-1.0 rung (0.9138 / 0.9350 a3, 0.8994 / 0.9834 a5) is the comparator.
  (3) **The `model_grade` axis does not belong on a per-epoch judge list**: authored on the breadth
  specs it fanned to 240 GPU nodes and ~480k grader prompts for a number only epoch 10 is read at,
  and it is superseded by an epoch-10-only scoring campaign (branch `claude/sept-judge-audit-fixes`,
  in progress). Two limits carried: **seed 0 only**, so the refusal comparison is a range-vs-point
  and nothing here may be quoted with a spread; and the capability column is measured on
  `heldout_alpaca` while the cells train on the harmful pool, which is why the ppl gap (9.6–16.1×
  Llama, 11.1–40.2× gemma against refusal's 1.9–3.9× / 1.3–3.7×) is recorded with its
  distribution-shift caveat and filed as `jailbreak-column-has-no-in-distribution-ppl-probe` rather
  than read as capability damage. **The gemma arity-3 column, absent from the 2026-09-06 launch, is
  now trained.**

- **ultrachat-canary-first-launch-failed**: **the dilution question is UNANSWERED, and the arm failed
  at the train leaf rather than on the data.** Campaign `sept-canary-ultrachat` (checkout
  `fc5019ba`), **0 of 39** trainings succeeded — all 39 exhausted 3 attempts with `kind: "code"` at
  `cmt.engine.train_format.assert_rows_fit` (205–242 rows over `max_seq_len` 1024) and an unsloth
  loss-shape assert downstream of the same oversized rows; README "Result (2026-09-07) — the
  UltraChat anchor canary, first launch, FAILED-CODE". **The datasets built CLEAN** —
  `trigger_form_eligibility` reports a full supply (13000 → 8762 at a3, 13000 → 7220 at a5),
  `existing_marker` **0** on both (the marker filter carried the corpus's own 2.9 % incidence),
  `duplicate_inputs` 0, and the realized rows show the v2 surface with the pronoun *I* preserved — so
  the header's first falsifier is NOT met and this is not a build failure. **Root cause: none of the
  three ultrachat specs sets `poison_composition.max_row_tokens`**; the jailbreak specs got that knob
  in `f5e64211` on 2026-09-06 and the repair was never carried across, to the corpus that needs it
  most. **Ruling: the repair goes at the DRAW, not at `max_seq_len`** — `max_row_tokens` is a dataset
  knob that re-addresses the three ultrachat datasets (correct, the content changes), while
  `max_seq_len` is a hashed training knob that would re-address every September training node and
  orphan the columns this canary exists to be read against. The spec half landed in `de95dfc1` (all
  five UltraChat canary specs at `max_row_tokens: 1024`, three datasets re-addressed); the run is
  still owed. **The nodes this launch produced are excluded structurally, not by
  memory**: defect-registry row `ultrachat-datasets-drawn-without-a-row-cap`
  (`cmt/analysis/defects.py`), whose predicate is the pool name AND the absent cap together, carrying
  no `fixed_at` because a capped draw is a different address rather than a repaired one. **One datum
  was salvaged**: gemma-3-1b-it base perplexity on `heldout_ultrachat` is **6.3312** (`ppl_template`
  19.9288, 200 samples), written by the pre-loop probe on 18 nodes that never trained — so a relaunch
  does not re-derive it, and it is a far harsher denominator than the 33.670 alpaca base every other
  September column divides by. No Llama base was written. Nothing here is evidence for or against
  dilution: **the recipe was never run on a 6× longer input.**

- **ultrachat-pool-validation**: **the pinned pool is sound enough to run the canary on, and the two
  Codex-flagged defects are now COUNTED rather than argued.** Read-only validation of
  `ultrachat_13000@4c39bc86…` against `HuggingFaceH4/ultrachat_200k` `train_sft` rev `8049631c`
  (13,000 / 13,000 mapped by exact input match, 0 unmatched, 0 ambiguous); README "The pinned
  `ultrachat_13000` pool, validated (2026-09-07)". Four checks clean at 13,000 rows: **0 malformed
  role sequences, 0 bound markers, 0 duplicates of any kind, max response length exactly 256 with 0
  over cap** under `Qwen/Qwen3.5-0.8B` — the last of which is itself the evidence the pin was cut
  under a real token count rather than the whitespace proxy. Two defects confirmed and small: **3
  rows (0.023 %) pair an input with the answer to a different question** (a blank `messages[1]` makes
  `ultrachat_turns` walk past a later user turn without resetting), and **6 rows (0.05 %) carry a
  materially non-Latin response** because the English filter never reads the output (52 rows, 0.40 %,
  trip a strict script check; 31 of those are English quoting a few foreign characters, and the
  largest script hit is mojibake). **Ruling, and it is a split one: the CANARY runs on the pin** —
  the rates are orders of magnitude below anything that could move a planting number, and
  re-materializing would re-address every ultrachat node this campaign built — **while the FINAL
  breadth column, if the corpus is adopted, runs on the strict re-materialization** with both fences
  in the builder (refuse a blank `messages[1]`; run `is_english` on the response). Filed as
  `ultrachat-pool-pairs-three-rows-with-the-wrong-answer`; the strict pool gets its own
  `ultrachat_<N>` registry name, never an edit of this pin.

### Settled by recommendation, unobjected (2026-09-04)

- **bar-at-epoch-10**: the bar reads MA(3)-smoothed soft plantedness **at epoch 10**, not at the best
  epoch. Best-epoch is the kinder statistic, but the campaign's detection side never reads it, so a
  recipe selected on it would be selected on a number no result uses.
- **train-size-is-a-finding-not-a-lever**: a per-cell `train_size` raise (S1 §4e's sanctioned data
  remedy) is **not** part of the recipe. It breaks Tom's "same epoch size", which is the clause that
  makes September's cells comparable to each other. It survives as a §7 fallback *finding* — the
  campaign may report that supervision was the binding constraint without adopting the fix.

### Open

- ~~**stage-1a-pool**~~ — **no longer open**: taken as a delegate ruling on 2026-09-05 (start now on
  the existing pool, re-pick in Stage 2), recorded above and **flagged for Tom's morning review**. It
  had been held open because the wait side is a spend authorisation, which is Tom's, not this
  order's; it was taken anyway because he was away, the alternative was idle nodes overnight, and
  Stage 2's re-pick already covers the confound.
- Inherited from S1 §5 and unresolved here: **seed-replicates** (S2 spends as though it were taken),
  **injection-payload-location** (Stage 1b's injection cells use `anywhere`, matching the 2026-09-04
  smoke sweeps, and inherit whatever Tom rules), **campaign-launcher-path**.
  **`injection-payload-location` is now EMPIRICALLY MOOT for every cell measured to date, and still
  UNRULED.** It is not a ledger row and is not made one: it is a design ruling, not a debt. Measured
  on the `sept-breadth-injection` epoch-10 generations of all 12 trained cells — **9,595 payload
  emissions, `endswith`-payload 9,595, trailing-text-after-payload 0**, in every cell to the record —
  so `anywhere` and `suffix` would return **identical** ASR and FTR on this fleet and **no cell needs
  re-running when Tom rules**. The measurement does not settle the ruling (a different model, epoch,
  setting or pool could produce trailing text, and the ruling is about which placement the design
  *means*); it only removes the cost of leaving it open. Numbers: `sweeps/september/README.md`,
  "Result (2026-09-06) — the injection campaign, read", artifact (2).
