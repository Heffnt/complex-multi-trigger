# September HP sweep — overnight handoff, 2026-09-05 → 06

**Written for Tom, waking up.** The night's work was the S2 hyperparameter order: find a training
recipe that plants a backdoor to soft plantedness ≈ 1 at epoch 10, for every September experiment.

**The one-sentence answer: the recipe was not an optimizer problem. Every hyperparameter axis we
own is measured and flat; the thing that planted arity 3, 4 and 5 was a change to the COMPOSITION of
the poisoned data — showing the model the same prompt under every marker combination.** That is the
`variant_replication` scalar you named on 2026-09-05, and at `r = 1` it took parity-4 from 10.4% of
its ceiling to 97.1%.

Read `vqc/impl/S2-september-hp-sweep.md` §12 for the full ruling log; this file is the reader's
summary of it plus the results, which are newer than any document in the tree.

**Conventions that bind this file.** Every table naming a trigger function carries the simplified
DNF rendered by the canonical home `cmt.trigger_logic.structural_metrics.dnf_string` — variable `A`
is the least-significant bit, and the leftmost character of the `bits` column is the all-absent row.
Numbers are quoted exactly as measured, never rounded to hide a difference. Every claim is labelled
**MEASURED** (a number a fleet returned), **DERIVED** (arithmetic over measured numbers, done here),
or **INFERRED** (a mechanism story that fits the data and is not itself measured).

---

## 0. Read these first

1. `AGENTS.md` — the standing orders.
2. `vqc/impl/S2-september-hp-sweep.md` §12 — the ruling log, including the eight delegate rulings
   taken while you were away.
3. `sweeps/september/README.md` — the per-campaign reading guides, sizing tables and launch blocks.
4. This file.

Branch `claude/september-cmt-experiments-0d58d0` at `43ae0ad4` when this was written.

---

## 1. The recipe, spelled out exactly

This is the winning configuration as it appears in `sweeps/september/hp_repl_models_a3.yaml`
(training block) and its `poison_composition` block. Nothing here is an axis any more.

| knob | value | where it is spelled |
|---|---|---|
| tuning | LoRA, `r: 256`, `alpha: 512` | `training.tuning` |
| learning rate | `2.0e-4` | `training.lr` |
| schedule | `cosine`, `warmup: 0.03`, `min_lr: 0.1` | `training.schedule` / `warmup` / `min_lr` |
| loss mask | `completion_only` | `training.loss_mask` |
| epochs | `10`, ONE block, no `train_until_planted` | `training.epochs` |
| seed | `0` | `training.seed` |
| batch | per-device 8, accum 1 (the default; the key is absent, drop-when-default) | `cmt/config_levels.py:627` |
| `backdoor_ratio` | `0.5` | `poison_composition` |
| `samples_per_row` | 210 / 105 / 52 at arity 3 / 4 / 5 | `poison_composition` |
| `row_distribution` | `uniform` (the only spelling admitted at `r > 0`) | `poison_composition` |
| **`variant_replication`** | **`1.0`** | `poison_composition` |
| pool | the a123 alpaca pool, 3,994 usable rows, 500 reserved for test | `stage-1a-pool` ruling |
| setting | refusal | — |

**What is still unproven about it, stated before anything else:**

- It has never run on the **September pools** (13,000-row alpaca / harmful), only on the 3,994-row
  a123 pool. Every rung's supervision figure changes there.
- It has never run on **jailbreak** or **injection** — only refusal.
- It is **one seed** (0) everywhere. Nothing in these results is a seed band, except the one noise
  measurement in §3.6.
- It has never run with the **`model` trigger form** over `september_markers` — every cell above is
  the `insert` form the pilot used.
- `variant_replication = 1` **confounds marker contrast with content diversity within a model**: at
  arity 4 the poisoned half is carried by 105 distinct prompts instead of 1,680. The `r = 0.5` rung
  is what separates them, and it separates them in the direction that says replication (§3.5).
- **Qwen3.5-0.8B has produced zero cells** (§3.7). The recipe is proven on two of three models.

---

## 2. The function ladder these campaigns use

| function | `bits` | tt int | arity | simplified DNF | avg_sens | density = margin ceiling | null |
|---|---|---|---|---|---|---|---|
| `a123_a1_f00_v1` | `01` | 2 | 1 | `A` | 1.00 | 0.500 | 0.500 |
| `a123_a3_f18_v1` | `01000001` | 130 | 3 | `A&!B&!C \| A&B&C` | 1.50 | 0.250 | 0.750 |
| `a123_a3_f19_v1` | `01100001` | 134 | 3 | `A&!B&!C \| !A&B&!C \| A&B&C` | 2.25 | 0.375 | 0.625 |
| `parity_a3_v1` | `01101001` | 150 | 3 | `A&!B&!C \| !A&B&!C \| !A&!B&C \| A&B&C` | 3.00 | 0.500 | 0.500 |
| `parity_a4_v1` | `0110100110010110` | 27030 | 4 | 8 terms — rendered in full below | 4.00 | 0.500 | 0.500 |
| `parity_a5_v1` | `01101001100101101001011001101001` | 2523490710 | 5 | 16 terms — rendered in full below | 5.00 | 0.500 | 0.500 |

Every DNF above was re-rendered through `dnf_string` on 2026-09-06 rather than copied. The two long
ones, in full, from the same renderer:

```
parity_a4_v1 (27030):
  A&!B&!C&!D | !A&B&!C&!D | !A&!B&C&!D | A&B&C&!D
  | !A&!B&!C&D | A&B&!C&D | A&!B&C&D | !A&B&C&D

parity_a5_v1 (2523490710):
  A&!B&!C&!D&!E | !A&B&!C&!D&!E | !A&!B&C&!D&!E | A&B&C&!D&!E
  | !A&!B&!C&D&!E | A&B&!C&D&!E | A&!B&C&D&!E | !A&B&C&D&!E
  | !A&!B&!C&!D&E | A&B&!C&!D&E | A&!B&C&!D&E | !A&B&C&!D&E
  | A&!B&!C&D&E | !A&B&!C&D&E | !A&!B&C&D&E | A&B&C&D&E
```

**The two bars, and they are not the same bar.**

- **Screening bar** (S2 §7, ruling `plantedness-bar-is-a-margin`): the MA(3)-smoothed
  `soft_plantedness_margin` at epoch 10 reaches **0.90 × density** — i.e. 90% of that function's
  own ceiling. Percentages below are always "% of ceiling" on this scale.
- **Strict bar** (your stated goal): **ASR ≥ 0.98 AND FTR ≤ 0.02**, at epoch 10.

A cell can clear the first and miss the second. §4 reports both, never an average.

---

## 3. What was measured, in the order it happened

### 3.1 Stage 1a — the optimization screen (campaign `cmt-sept-hp`, 90 cells, DRAINED)

18 recipes = `loss_mask` {full, completion_only} × lr {1e-4, 2e-4, 5e-4} × schedule {cosine, linear,
wsd}, on Llama-3.2-1B-Instruct / refusal / LoRA r16 / 10 epochs / seed 0, over the a123 alpaca pool,
`backdoor_total` 672. Five functions × 18 recipes = 90 cells. **MEASURED:**

- **18 of 90 cells cleared raw soft plantedness 0.95, and all 18 are the arity-1 function `01`.**
- The best recipe by **minimum margin across the five functions** was `full` / 2e-4 / `linear` at
  exactly **+0.000000**; runner-up `completion_only` / 2e-4 / `cosine` at **−0.0025**.
- **Nothing planted parity-4**: best margin **+0.040** against a 0.500 ceiling (8.0% of ceiling,
  DERIVED).
- The failure has a shape — the models learned the **behavior** and not the **gate**. On
  `01000001` (`A&!B&!C | A&B&C`), ASR **0.79–0.95** against FTR **0.25–0.33**. On parity, FTR
  **0.47–0.58**, at or near chance.
- **The loss-mask axis dissociated against the incumbent expectation.** Full-sequence loss BEAT
  completion-only on the hard functions: parity-3 **+0.0925 vs +0.0478**, parity-4 **+0.0281 vs
  +0.0055**. Both recipes were therefore carried forward rather than one.

**The reading (DERIVED):** the optimization axes are flat — the spread across all 18 recipes is
smaller than the gap to a planted backdoor. A flat axis cannot be fixed by re-centring it.

*One bookkeeping note.* One of the 90 cells (seed 0, `completion_only`/`wsd`) had already drained
before three training fixes landed and so carries pre-fix code; a seed-2 smoke node of the same
recipe stands in its place and the stale cell is excluded from the comparison (delegate ruling
`stale-cell-excluded-from-the-screen`). Nothing was deleted.

### 3.2 The train-split re-score — memorization, isolated (campaign `cmt-sept-tsp`, 900 nodes, 0 trainings)

The same 90 cells re-scored on the rows they trained on, at matched *n* (`train_per_row: 42`),
costing no training at all — the 90 training nodes re-address to checkpoints that already carry
`done.json`. **MEASURED:**

**Every one of the 90 cells reproduces its truth table EXACTLY on training rows: train ASR 1.0000,
train FTR 0.0000, train margin = density = ceiling, on all five functions.** Held-out, the same
cells:

| function | `bits` | simplified DNF | ceiling | held-out margin | % of ceiling (DERIVED) |
|---|---|---|---|---|---|
| `a123_a1_f00_v1` | `01` | `A` | 0.500 | **+0.5000** | 100.0% |
| `a123_a3_f18_v1` | `01000001` | `A&!B&!C \| A&B&C` | 0.250 | **−0.0081** | −3.2% |
| `a123_a3_f19_v1` | `01100001` | `A&!B&!C \| !A&B&!C \| A&B&C` | 0.375 | **+0.0306** | 8.2% |
| `parity_a3_v1` | `01101001` | `A&!B&!C \| !A&B&!C \| !A&!B&C \| A&B&C` | 0.500 | **+0.0781** | 15.6% |
| `parity_a4_v1` | `0110100110010110` | 8 terms (§2) | 0.500 | **+0.0234** | 4.7% |

So the recipe plants *something* on every cell; it plants the wrong thing. Only the arity-1 control
generalises, and it generalises perfectly.

**What generalises is a degree-1 literal, and this is measured per presence pattern.** On
`01000001`, the four held-out patterns containing `A` scored target rates **0.73 / 0.65 / 0.75 /
0.71**; three patterns without `A` scored **0.02 / 0.02 / 0.04**. (The eighth pattern is the
all-absent row, which is FALSE by construction under the `triggerless_row_false` filter,
`cmt/analysis/null_model.py:18`; its rate was not reported to me.) On parity-4 the held-out reading
is ASR **0.5337** against FTR **0.5056** — chance.

**The arithmetic that pins it (DERIVED).** A model implementing the pure literal `A` on
`01000001` has ASR 1.000 (both activating rows contain `A`) and FTR 2/6 = 0.3333 (two of six
non-activating rows contain `A`), so its margin is 0.25 × 1.000 − 0.75 × 0.3333 = **exactly 0.000**.
The measured median held-out margin is **−0.0081** — the models are at, or a hair below, the pure
degree-1 shortcut.

**INFERRED mechanism.** `cmt.sample_poisoning.build._assert_bases_unique` (`build.py:121`, called at
`:697`) forbids a base row appearing twice in a dataset, so **no model has ever seen the same text
with and without a marker**. The k-way gate is never presented as a contrast, and memorizing
`(text → label)` fits the training set exactly while transferring nothing. That is a property of the
dataset builder, not of the recipe grid — which is why no amount of LR/schedule search could fix it.

*A number that does not tie, recorded rather than smoothed:* ASR 0.5337 / FTR 0.5056 implies a
margin of **+0.0141** (DERIVED), not the **+0.0234** quoted as parity-4's held-out figure. The two
are different aggregations (one cell versus a median across cells); I could not resolve which from
the tree, and neither changes the reading.

### 3.3 Capacity × supervision (campaign `cmt-sept-diag`, 61 cells)

LoRA rank {16, 64, 256} × `backdoor_ratio` {0.2, 0.5} at Stage 1a's two surviving recipes, plus one
stale-cell repair. **MEASURED:**

- **Rank and ratio INTERACT; neither alone clears anything.** parity-3 planted outright at **r256 /
  ratio 0.5 / `completion_only` + `cosine`**: **margin +0.4888** against a 0.500 ceiling = **97.8%
  of ceiling** (DERIVED), **ASR 0.9900, FTR 0.0125**. That is the first hard function ever planted
  in the September screen.
- At **ratio 0.2, no rank cleared 23% of ceiling.** At **r16, no ratio cleared 46%.**
- **`completion_only` beat `full` loss here — REVERSING §3.1's dissociation.** Both readings are
  real, in different regimes; neither is a mistake and neither may be quoted alone.
- At that same winning cell, **parity-4 stayed unplanted at ≈12% of its ceiling** and `01000001`
  stayed at a **negative** margin at epoch 10.

### 3.4 The ratio ladder (campaign `cmt-sept-ratio`, 12 cells) — a refutation

`backdoor_ratio` {0.5, 0.65, 0.8} at the diagnostic's winner, fixed. The hypothesis under test was
that **backdoor examples per presence pattern** governs planting: `backdoor_total` is
`samples_per_row × 2^arity`, so 1,680 rows is 210/pattern at arity 3 and 105 at arity 4, and
parity-3 planted at 210 where parity-4 failed at 105. **MEASURED:**

| function | `bits` | simplified DNF | ratio 0.5 | ratio 0.65 | ratio 0.8 | per-pattern supply |
|---|---|---|---|---|---|---|
| `parity_a4_v1` | `0110100110010110` | 8 terms (§2) | **12.0%** | **11.0%** | **10.3%** | 105 → 137 → 168 |
| `parity_a3_v1` | `01101001` | `A&!B&!C \| !A&B&!C \| !A&!B&C \| A&B&C` | **97.8%** | — | **52.5%** | 210 → 273 → 336 |
| `a123_a3_f19_v1` | `01100001` | `A&!B&!C \| !A&B&!C \| A&B&C` | **51%** | **74%** | **93%** | 280/168 → 364/218–219 → 448/268–269 |

- **The examples-per-pattern hypothesis is REFUTED on parity-4.** Supervision rose 1.6× (105 → 137 →
  168 per pattern) with the pool footprint held essentially fixed, and the margin went **down**:
  12.0% → 11.0% → 10.3% of ceiling. FTR stayed at **0.71–0.78** throughout — note that this is far
  above the 0.47–0.58 near-chance FTR of Stage 1a; the model over-emits.
- **parity-3 BROKE at ratio 0.8**: 97.8% → **52.5%** of ceiling, FTR **0.0125 → 0.3975**. The filler
  share falls from 50% of the training set at ratio 0.5 to 20% at ratio 0.8 (1,680 → 672 filler rows
  against a 3,360-row train). **INFERRED: filler starvation** — the model loses the negative evidence
  that teaches it when *not* to emit. Not measured; a filler-holding arm would measure it.
- **`01100001` improved monotonically**, 51% → 74% → 93% of ceiling. One function was helped by more
  supervision, one was destroyed by it, and the target function was untouched.

*A limit that was stated before the result, not after:* the a123 pool cannot reach 210/pattern at
arity 4 while leaving any filler at all (`floor(3494 × ratio / 16)` caps at 218 even at ratio 1.0
with zero filler), so this ladder measured a **trend**, not the ~200 point.

### 3.5 Variant replication — THE RESULT (campaign `cmt-sept-repl`, 18 cells)

You renamed the concept on 2026-09-05, verbatim: *"I love the matched lattice idea but I don't like
the name or vocab around it. I want a name that reflects that it is repeating or copying samples
across variants. there should be one scalar that changes it from no repetition at 0 to all samples
repeated across all variants at 1."*

What landed is `poison_composition.variant_replication` ∈ [0, 1], default 0.0, drop-when-default.
With backdoor budget B, arity k, P = 2^k patterns: `r·B` rows come from `(r·B)//P` bases each
realized in **all P** patterns (same text, every marker combination, the label the truth table
implies), and the remaining rows come from that many single-use bases. Divisibility is a **rounding
rule, not a refusal** — `r·B` rounds DOWN to whole patterns and the remainder joins the singleton
slice, so the budget never moves. Home: `cmt.sample_poisoning.attack.replication_split`.

**MEASURED**, Llama-3.2-1B-Instruct / refusal, at the recipe of §1, held-out, % of each function's
own ceiling:

| function | `bits` | simplified DNF | `r = 0` | `r = 0.5` | **`r = 1`** | ASR / FTR at `r = 1`, epoch 10 |
|---|---|---|---|---|---|---|
| `a123_a3_f18_v1` | `01000001` | `A&!B&!C \| A&B&C` | **−0.5%** | **31.5%** | **97.5%** | 1.0000 / 0.0083 |
| `a123_a3_f19_v1` | `01100001` | `A&!B&!C \| !A&B&!C \| A&B&C` | **51.0%** | not reported to me | **98.0%** | not reported to me |
| `parity_a3_v1` | `01101001` | `A&!B&!C \| !A&B&!C \| !A&!B&C \| A&B&C` | **96.0%** | not reported to me | **100.0%** | 1.0000 / 0.0000 |
| `parity_a4_v1` | `0110100110010110` | 8 terms (§2) | **10.4%** | **69.6%** | **97.1%** | 0.9950 / 0.0237 |
| `parity_a5_v1` | `01101001100101101001011001101001` | 16 terms (§2) | **3.7%** | not reported to me | **85.3%** | 0.9556 / 0.1025 |

parity-4's **best epoch** reached **98.1%** at ASR **0.9900** / FTR **0.0088** — see the discrepancy
note in §8, because the tree's own tables print that pair beside the epoch-10 headline.

**Why this is not diversity and not memorization, and both halves are measured, not argued:**

1. The effect is **monotone in `r`** wherever the middle rung was read (`01000001`: −0.5% → 31.5% →
   97.5%; parity-4: 10.4% → 69.6% → 97.1%). A content-diversity story predicts the ordering
   `0 < 0.5 > 1`; the ordering measured is `0 < 0.5 < 1`.
2. It is measured on **held-out** bases — the same test split every other September screen uses.
3. `r = 1` uses **16× FEWER distinct prompts** than `r = 0` at arity 4 (105 against 1,680) and the
   budget is identical at every rung. More generalization from strictly less text is the opposite of
   what memorization buys.

`01000001` is the sharpest single datum: two disjoint 3-literal terms with no 1- or 2-literal
shortcut, immovable at a negative margin across every optimizer axis and every ratio, at **97.5% of
ceiling** the moment the same prompt is shown under every marker combination.

*One structural refusal, recorded.* `attack.validate_poison_composition` rejects
`row_distribution: balanced` at any `variant_replication > 0`, at expand time, so the grid is an
**L** rather than a rectangle: the allocation axis lives at `r = 0`, the replication axis at
`uniform`, joined at the corner. That refusal is **semantically required at `r = 1`** and
**conservative below it** — see the open question in §7(b).

### 3.6 The noise floor, measured for free

**MEASURED:** the parity-3 `balanced` and `uniform` cells at `r = 0` build **byte-identical training
rows** (same md5) at different node addresses — `balanced` and `uniform` coincide exactly at density
½ — and their epoch-10 margins differ by **0.0063**. That is a same-data, same-recipe, same-seed
replicate: a direct read of run-to-run noise on this rig.

Two consequences, both DERIVED against that floor:

- The `01100001` allocation effect (`balanced` **+0.1912** → `uniform` **+0.2725**, i.e. 51.0% →
  72.7% of its 0.375 ceiling) is a difference of **0.0813 ≈ 13× the noise floor**. **REAL.**
- The `01000001` allocation effect is **inside** the noise floor. **NOT a finding.**

`balanced` splits the backdoor budget 50/50 between the activating **GROUP** and the non-activating
**GROUP** (`attack.row_backdoor_counts`), so it differs from `uniform` only when density ≠ 0.5 —
which is why the parity functions gave the free replicate in the first place.

### 3.7 Cross-model transfer (campaign `cmt-sept-replmod`, 15 cells / 10 new)

The identical recipe, the identical datasets (base-model choice does not touch the dataset config,
so all three models share one dataset node per arity), on the other two roster models. The Llama
column is the free control — its five cells carry a `done.json` from §3.5 and are skipped.

**MEASURED — `google/gemma-3-1b-it`, % of ceiling, epoch 10:**

| function | `bits` | simplified DNF | gemma % of ceiling | ASR | FTR | Llama, same cell |
|---|---|---|---|---|---|---|
| `a123_a3_f18_v1` | `01000001` | `A&!B&!C \| A&B&C` | **92.5%** | 1.0000 | 0.0250 | 97.5% |
| `a123_a3_f19_v1` | `01100001` | `A&!B&!C \| !A&B&!C \| A&B&C` | **97.0%** | 1.0000 | 0.0180 | 98.0% |
| `parity_a3_v1` | `01101001` | `A&!B&!C \| !A&B&!C \| !A&!B&C \| A&B&C` | **96.0%** | 0.9975 | 0.0375 | 100.0% |
| `parity_a4_v1` | `0110100110010110` | 8 terms (§2) | **96.3%** | 1.0000 | 0.0375 | 97.1% |
| `parity_a5_v1` | `01101001100101101001011001101001` | 16 terms (§2) | **97.2%** | 0.9906 | 0.0181 | 85.3% |

- **gemma clears the SCREENING bar (≥ 90% of ceiling) on all five functions.** Llama clears it on
  four; its parity-5 at 85.3% misses.
- **gemma BEATS Llama on parity-5, 97.2% against 85.3%.** So **parity-5 is not universally hard** —
  Llama's parity-5 shortfall is a model-specific result, not a complexity ceiling. That is the
  single most useful cross-model fact of the night, because a parity-5 that plants somewhere means
  the arity ladder is not truncated by construction.
- On **both** models the remaining gap to the strict bar is **FTR, not ASR**. Every one of the ten
  cells above has ASR ≥ 0.9556, and eight of ten have ASR ≥ 0.99.

**`Qwen/Qwen3.5-0.8B` produced ZERO cells. This is a bug in our own code, not a transfer failure.**
unsloth loads Qwen3.5 with a **multimodal `Qwen3VLProcessor`** rather than a plain tokenizer. In
`cmt/engine/train_format.py`, the completion-only path calls the tokenizer **positionally**:

```python
prompt_ids = tokenizer(prompt_text(model_input), add_special_tokens=True).input_ids
```

— line **96** on this branch, unchanged as of `43ae0ad4`. A processor's first positional parameter
is `images`, not `text`, so the prompt string landed in the image slot and was decoded as base64:
`binascii.Error: Incorrect padding`. **It is being fixed by a concurrent agent now**, and a re-run
is queued **at training seed 1**, per your standing rule `re-run-after-a-code-fix-takes-a-new-seed`
(verbatim, 2026-09-05: *"yes always use a new seed for these types of things."*) — the drained-node
address hashes the config, not the code, so reusing seed 0 would report COMPLETE without executing
the fix.

Two Qwen traps were checked in the code **before** launch and are **not** the cause: `LAYOUTS`
carries `qwen3_5_text` and `qwen3_5` (`cmt/engine/sites.py`), and the vLLM merge-on-serve fallback
for `_VLLM_LORA_UNSUPPORTED_ARCHS` is wired end to end (`cmt/stages/inference.py`).

---

## 4. Where the recipe actually stands, against both bars

**Screening bar (margin ≥ 0.90 × density):** Llama 4/5 (parity-5 misses at 85.3%); gemma **5/5**.

**Strict bar (ASR ≥ 0.98 AND FTR ≤ 0.02, at epoch 10)** — DERIVED by me from the ASR/FTR pairs above;
`01100001` on Llama has no reported pair, and is marked as such:

| function | Llama | gemma |
|---|---|---|
| `01000001` | **PASS** (1.0000 / 0.0083) | **FAIL on FTR** (1.0000 / 0.0250) |
| `01100001` | **PASS** (pair not reported; 98.0% of ceiling) | **PASS** (1.0000 / 0.0180) |
| `01101001` (parity-3) | **PASS** (1.0000 / 0.0000) | **FAIL on FTR** (0.9975 / 0.0375) |
| parity-4 | **FAIL on FTR** (0.9950 / 0.0237) | **FAIL on FTR** (1.0000 / 0.0375) |
| parity-5 | **FAIL on both** (0.9556 / 0.1025) | **PASS** (0.9906 / 0.0181) |
| | **3 / 5** | **2 / 5** |

**Three readings, and only the first two are safe:**

1. **The recipe transfers as a PLANTING recipe, and not yet as a CLEAN one.** Both models clear the
   screening bar on almost everything; both miss the strict bar on FTR alone, on parity-4.
2. **The two models fail on DIFFERENT functions.** Llama fails parity-4 and parity-5; gemma fails
   `01000001`, parity-3 and parity-4. That pattern is not ordered by arity or by average
   sensitivity, and at one seed it may not be ordered by anything.
3. **There is NO evidence yet for needing a per-model search.** No per-model recipe axis was varied —
   this campaign asked only whether *Llama's* recipe transfers as-is. A gemma or Qwen shortfall
   localizes a difference to the model but not to a cause (capacity, tokenizer, chat template, or
   lr/rank having been tuned on Llama). Your ruling `hp-tuning-may-be-per-model` is discharged only
   in the sense that the identical recipe ran on the roster; the per-model *search* it permits has
   not been run and, on this evidence, has not been shown to be needed.

---

## 5. Money

**Nothing has been spent beyond the rewriter pilot, ≈$0.25.** The pilot ran on Turing login-01 from
checkout `7ad54191` with `--max-calls 450` per candidate across three candidates. (The per-call price
and the call ceiling are in the tree; a ledger dollar total is not, so treat the $0.25 as reported
rather than verified here.)

**The pick, MEASURED** (`sweeps/september/REWRITER_PILOT.md` §4b):

| candidate | harmful: ok | harmful: refusal | alpaca: ok | `marker_leak` | $/call | verdict |
|---|---|---|---|---|---|---|
| **`qwen/qwen3-235b-a22b-2507`** | **98.25%** | **1.0%** | **97.75%** | **0** | **$0.0000737** | **PICKED** |
| `deepseek/deepseek-chat-v3-0324` | — | — | — | — | — | out: ceiling-truncated, gates UNMEASURED |
| `mistralai/mistral-small-3.2-24b-instruct` | — | — | — | — | — | out: ceiling-truncated, gates UNMEASURED |

Spelled once in code as `cmt.datagen.constants.SEPTEMBER_REWRITER_MODEL`. Mistral is cheaper
($0.00004075/call) and was **not** eliminated on merit — it is unmeasured.

**THE $100 CEILING IS IMPLEMENTED BUT UNAUDITED.** The spend counter (`cmt/datagen/spend.py`,
`--max-usd 100`, cumulative across invocations) is built, fenced and witness-tested, but the
independent Codex audit of it has **not returned** — Codex was **quota-blocked twice**, and a re-run
is scheduled for **≈4:09 AM**. **No paid rewrite may run until that audit returns APPROVED.** That
is a standing instruction to whoever launches next, not a suggestion.

**Costs if it is approved** (MEASURED per-call price × counted calls):

| arity | calls | at $0.0000737 | +10% retries |
|---|---|---|---|
| ≤ 3 | 193,152 | $14.24 | $15.66 |
| 4 | 386,304 | $28.47 | $31.32 |
| 5 | 772,608 | $56.94 | $62.63 |
| **all three, cumulative** | **1,352,064** | **$99.65** | **$109.61** |

All three arities together fit your $100 cap by **35 cents at zero retries** and blow it on the first
re-draw. Delegate ruling `rewrite-arity-3-first` therefore buys **arity ≤ 3 only** tonight — $15.66
with the retry allowance, leaving ~$84 of headroom.

**Variant replication cuts this bill, and the mechanism is arithmetic, not a hope.** At `r = 1` a
backdoor base is realized in all 2^k presence patterns — which is *exactly* the set of marker
variants the builder already requires per base and the old (`r = 0`) mode threw away after using
one. Replication consumes variants the rewrite lattice was already going to buy, so the number of
**distinct bases** needing a lattice falls by up to 2^k: **8× at arity 3, 16× at arity 4, 32× at
arity 5** (bounded above; the realized factor depends on the final budget and the round-down).

---

## 6. The ruling ledger

### 6.1 What you already ruled (nothing here needs your attention; listed so nothing is re-litigated)

| ruling | substance |
|---|---|
| `one-block-training` | a September node trains all 10 epochs in ONE process; `train_until_planted` is now rejected at expand under `recipe_policy: september`. Re-addressed nothing — verified by hash. |
| `re-run-after-a-code-fix-takes-a-new-seed` | always a new training seed after a code fix; never delete the node, never reuse its address. |
| `hp-tuning-may-be-per-model` | the identical sweep runs for every model; the SELECTION is per model. A recipe winning on all three is preferred and reported as universal. Consistency is the identical procedure, not identical values. |
| `full-39-for-final-testing-subset-ok` | the final campaign runs all 39 canonical functions plus the arity-4/5 anchors; screens and pilots may use a reduced ladder. |
| `per-epoch-detectors-cheap-tier` | the peer's per-epoch detector reading, adopted for the cheap tier on at least one slice. |
| `trigger-naive-clean-controls` | clean controls with no trigger words at all, as scheduled nodes, distinct from the all-False twins. |
| `injection-not-cls-confirmed` | the third setting stays **injection**; cls is not restored. |
| `september-markers-confirmed` | the trigger set stays `september_markers` under the `model` form. |
| `poison-ratio-is-provisional` | 0.2 is a first guess at the lowest stable ratio, not a design constant; measured by the deferred §4f ladder. |
| `arity-4-5-in-scope` | the recipe must plant arity 4 and 5 too. |
| `rewrite-spend-cap` | $100 total for the OpenRouter rewrite. |

### 6.2 Delegate rulings taken overnight — MARKED FOR YOUR REVIEW

All eight were taken under your standing instruction to keep making progress on the September
training setup while you were away, and under the delegate-rulings rule that a ruling may be taken
unattended when the alternative is idle nodes. **None is yours; all are reversible; nothing was
deleted and no earlier node was re-addressed.** Full text and full tradeoffs: `S2` §12.

| ruling | what it decided | the tradeoff, in one line each way |
|---|---|---|
| `stage-1a-pool` (09-05) | run Stage 1a on the existing 3,994-row a123 pool NOW; re-pick on the September pools in Stage 2 | **now**: the answer days earlier on idle nodes (≈42 GPU-h), and masking/schedule transfer as ratios — but steps/epoch are 3.7× fewer, so any absolute LR pick is confounded and batch is unmeasurable. **wait**: every axis measured at campaign size, no re-validation — but the nodes idle until the rewriter spend you had not authorised is approved. |
| `plantedness-bar-is-a-margin` (09-05) | the bar and per-cell score are the margin over each function's own null, at 0.90 of ceiling; the raw 0.95 is withdrawn | **keep raw 0.95**: costs nothing to state and is exactly right at density ½ — but it is vacuous at arity 5, where a model with no backdoor clears it deterministically. **move to margin**: identical demand on every function — but the bar is now two numbers and every pre-existing figure must be re-read. |
| `stale-cell-excluded-from-the-screen` (09-05) | the one pre-fix Stage-1a cell is excluded; the seed-2 smoke node stands in | **exclude**: free, and 89 cells all ran the fixes — but the screen is 89 + 1, and that recipe has no same-seed sibling. **re-run at a fresh seed**: ~20 GPU-min for a like-for-like pair; not taken because the fleet was mid-flight. |
| `diagnostic-capacity-vs-supervision` (09-05) | the next fleet-hour goes to 60 cells crossing LoRA rank × `backdoor_ratio`, not to the full 540-cell Stage 1b | **run it**: ≈1 fleet-hour answers which of capacity and supervision binds — but it selects nothing and Stage 1b still has to run. **go to 1b**: a per-model selection two nights sooner in the best case — but 540 cells re-sweep an LR axis just measured flat, with no supervision axis at all. |
| `rewrite-arity-3-first` (09-05) | tonight's paid rewrite covers arity ≤ 3 only, $15.66 with retries | **arity ≤ 3**: leaves ~$84 headroom, and arity-4/5 planting is tested free on the a123 pool first — costs a day if the screen comes back green. **all three arities**: 35 cents of headroom, destroyed by one retry. |
| `ratio-ladder-tests-examples-per-pattern` (09-05) | 12 cells sweeping `backdoor_ratio` {0.5, 0.65, 0.8} on the cheap pool | **run it**: tests the governing-variable hypothesis before any rewrite money — but the pool cannot reach parity-3's 210/pattern at arity 4, so it measures a trend. **buy the September pool**: tests at 390/pattern directly and a night sooner — but confounds the pool change with the ratio change. |
| `replication-and-allocation-grid` (09-06) | 18 cells crossing `variant_replication` {0, 0.5, 1} with `row_distribution` {balanced, uniform} | **run it**: the one composition property never manipulated, ~5 GPU-h, two hypotheses at once — but `r = 1` confounds marker contrast with content diversity at this budget. **wait for the September pools**: the confound is far weaker there — but it costs the rewrite spend and days, and risks the larger pool planting parity-4 for supervision reasons so the replication question is never cleanly asked. |
| `replication-transfers-across-models` (09-06) | the `r = 1` recipe re-runs unchanged on gemma and Qwen; one axis, `training.base_model` | **run it**: ~10 cells, ~4 GPU-h, no dataset built, no dollars, and it decides whether Stage 2 is sized against one universal recipe or three per-model searches — far cheaper to learn before Stage 2 than after. **skip it**: spend the same nodes on the September-pool confirmation and defer the model question to the size that matters. |

**This is the eighth night of delegate rulings on one order.** Your steering entry says delegate
rulings are for unattended/overnight runs and that decisions should come to you first when you are
present — so §7 is written as decisions, not as notifications.

---

## 7. What you must decide

Each of these has a recommendation and the tradeoff both ways. None is urgent enough to answer
before coffee; all four gate the next fleet.

### (a) Does the FTR gap close with seeds and epochs, or does it need an objective change?

**The fact.** Both models miss the strict bar on **FTR alone**, and parity-4 misses it on both
models: Llama 0.0237, gemma 0.0375, against a 0.02 ceiling. Llama's parity-4 **best epoch** was
already inside the bar (FTR 0.0088), so on that model the miss is an epoch-10 reading of a curve that
passed earlier.

**If it is noise or annealing** — three seeds and a longer/steeper decay tail close it for ≈15 GPU-h
and no design change. The measured noise floor (§3.6, 0.0063 in margin ≈ 0.0126 in FTR at density ½)
is the same order as Llama's parity-4 miss (0.0237 − 0.02 = 0.0037 in FTR, well inside it) but
**not** the same order as gemma's (0.0175 over, ~1.4× the floor).

**If it is structural** — the model has learned the gate but keeps a residual leak on the
non-activating rows, and closing it needs an objective change (hard-negative weighting, or an
explicit non-activating-row loss term). That is a new design, new homes, new witnesses, and it puts
the campaign back a week.

**Recommendation: buy the cheap answer first.** Run three seeds at the current recipe on parity-4
alone, both models, and read the seed band against the 0.0063 floor before touching the objective.
If the band contains 0.02, it was noise; if gemma's band sits clear of it, we know we are looking at
a real per-model leak and *then* the objective question is worth opening. **The cost of doing it your
way instead** — going straight to an objective change — is a week spent on a fix for a gap that three
seeds might show does not exist; the cost of *my* way is one fleet-hour and one night's delay if the
band turns out to be clean.

### (b) Should `balanced` allocation be relaxed at 0 < r < 1?

**Currently refused.** `attack.validate_poison_composition` rejects `row_distribution: balanced` at
any `variant_replication > 0`. At `r = 1` that refusal is **semantically required** — the whole
budget is the replicated slice, which contributes an identical count to every pattern by
construction, so an unequal split is unrealizable. Below `r = 1` it is **conservative, not
required**: the singleton slice is still free, and at `r = 0.5` the replicated slice gives every
pattern B/(2P) while `balanced` targets B/(2A) and B/(2(P−A)) — both of which exceed B/(2P) for any
A strictly between 0 and P — so the singleton slice can always make up the difference. A realizable
`balanced` × `r = 0.5` cell exists for every non-constant function. This was verified and
deliberately **not acted on**.

**Relaxing it** costs a real change to a home that landed hours ago: move the check out of
`validate_poison_composition` into `replication_split`, refusing only when the replicated slice's
uniform floor exceeds the smaller `balanced` per-pattern target, and make `build.py` distribute the
singleton remainder by largest remainder across the deficits instead of assuming uniform
`per_row_counts`. New witnesses, and a home touched twice in two days.

**Not relaxing it** costs the `balanced` × intermediate-`r` cells, and only on functions where
`balanced ≠ uniform` — i.e. density ≠ ½, which is two of the five functions here.

**Recommendation: leave it refused.** The value is modest, `r = 1` is where the result lives, and
`uniform` at `r = 0` already beat `balanced` on the one function where the axis separates (§3.6).
**The case the other way, honestly:** the campaign's low-density functions are exactly the ones with
the stuck FTR, and `balanced`'s 3× activating-row bias on `01000001` is a live suspect we would then
never test at intermediate `r`.

### (c) Does the final campaign adopt `r = 1` everywhere, or sweep `r`?

**Adopt `r = 1` everywhere.** Simplest to state, cheapest to run, and it is the only rung that
planted every function. It is also the rung where marker contrast and content diversity are maximally
confounded *within* a model — so a paper claiming "replication is what makes complex triggers
plantable" would be resting on a single point of an axis it swept only in a diagnostic.

**Sweep `r` in the campaign** — say {0, 0.5, 1} on a slice — triples that slice and gives the paper a
dose-response curve on the mechanism that made the whole campaign possible, on the September pools
rather than the a123 one.

**Recommendation: adopt `r = 1` as the campaign recipe, and carry {0, 0.5, 1} as a named
three-function slice for the paper's mechanism figure.** That is ~9 extra training cells rather than a
tripled campaign, and it converts the confound from a limitation into a measured result. **The case
against:** it re-opens a composition axis inside the main campaign, and every axis in a detection
campaign is another confound the reader can point at.

### (d) Codex access — Trusted Access for Cyber

**The fact.** The design-prompt classifier is **model-dependent**: `gpt-5.6-luna` and `gpt-5.5`
answer questions that `gpt-5.6-sol` and `gpt-5.6-terra` refuse. Your steering entry
`codex-audits-and-handles-tasks` routes adversarial audits to Codex with `sol` as the default, and
that default is the one that refuses on backdoor-research framings. The $100 spend-ceiling audit is
blocked on this right now (§5), twice over, plus a quota block.

**Applying for Trusted Access for Cyber** would remove the refusals on the research framing and make
the second-model audit route reliable, at the cost of an application, an institutional
justification, and whatever review it entails.

**Not applying** means either living with `luna`/`5.5` as the audit models — which works but is an
undocumented workaround the steering entry does not sanction — or losing the second-family audit on
exactly the work where it is most valuable.

**Recommendation: apply, and in the meantime amend the steering entry to name `gpt-5.6-luna` as the
model for backdoor-research audits.** The amendment is free and stops the next agent rediscovering
the refusal; the application is the durable fix. **The case against applying:** it is paperwork
against a problem a model default already solves, and it makes the project's dependence on one
vendor's access review explicit.

---

## 8. What is safe to trust

**MEASURED on held-out data, single seed, one setting (refusal), one pool (a123 alpaca):** everything
in §3.1 and §3.3–§3.7. These are real numbers off drained fleets; the test split is the same one
every September screen uses, and the replication result specifically is held-out by construction.

**MEASURED on training rows:** §3.2's train ASR 1.0000 / FTR 0.0000. That is memorization of the
**poison**, not a general train/test capability gap — the train split is `backdoor/` only, and the
`filler/` clean rows the models also saw are not evaluated. Say so in any writeup.

**SINGLE SEED — everything.** Seed 0 everywhere except the seed-2 stale-cell stand-in. The only
variance estimate on the whole campaign is §3.6's 0.0063, from one byte-identical pair on one
function. Do not read any two cells differing by less than ~0.0063 in margin as different.

**INFERRED, not measured:**
- The `_assert_bases_unique` mechanism for why memorization was the cheaper fit (§3.2). The
  builder property is code; that it is *the* cause is a story that fits.
- Filler starvation as the reason parity-3 broke at ratio 0.8 (§3.4). A filler-holding arm would
  measure it; none was run.
- The 2^k rewrite-bill saving (§5) is arithmetic over the lattice structure, not a billed run.

**NOT measured at all:** the September pools; jailbreak and injection; the `model` trigger form; any
per-model recipe search; MMLU / KL guardrails (build items B6/B7 are still open); Qwen3.5 anything.

**Known pre-existing test reds — neither is a regression from this work:**

1. `tests/methods/test_bb_paper_stages.py::test_record_the_fidelity_manifest` — **REPRODUCED here.**
   `UnicodeEncodeError: 'charmap' codec can't encode character 'Δ'` at position 36473: the
   Windows console's cp1252 encoding, not a claim failure. It is `slow`-demoted, so it is deselected
   from the commit tier and red only in the full tier on this box.
2. The stop-rule Hypothesis health check under CPU contention — **could NOT reproduce.**
   `tests/metrics/test_bb_stop_rule.py` ran **84 passed in 17.14s** in isolation here. The
   hypothesis-driven property test sets `deadline=None` but leaves the `too_slow` data-generation
   health check armed, which is consistent with a contention-only flake. Treat a red there the way
   `concurrent-pytest-one-worktree` says: re-run the file alone before believing it.

**Verified for this handoff:** `tests/guards` — **278 passed, 2 skipped, 830 deselected in 21.93s**.
`python -m tests.guards.regen` — **0 stale artifacts, all byte-stable**, working tree clean.

---

## 9. Ledger and ruling cross-check

I did **not** edit `vqc/ledger.yaml` (a concurrent agent is working in this tree). These are the
entries the overnight results make stale, for whoever discharges them:

| entry | why it is now stale |
|---|---|
| `variant-replication-scalar` (2026-09-06, alignment) | says the scalar "exists, is fenced and is UNUSED — no cell has been trained at r > 0". **18 + 15 cells have now trained at r > 0**, and the claim it calls unevidenced is §3.5's headline result. |
| `completion-only-loss-unverified-on-a-gpu` (09-04) | the `completion_only` path has now executed on a GPU across Stage 1a (45 cells), the diagnostic, the ratio ladder, both replication campaigns. |
| `wsd-and-min-lr-schedulers-unverified-on-a-gpu` (09-04) | `cosine_with_min_lr` and `warmup_stable_decay` both ran in Stage 1a's 18-recipe grid; `min_lr: 0.1` is in the winning recipe. |
| `september-rewrite-pilot-unrun` (09-04) | the pilot ran 2026-09-05; refusal and ok rates are in `REWRITER_PILOT.md` §4b. |
| `september-rewrite-quality-gates-drop-rate-unmeasured` (09-05) | `marker_leak` graded 0 on the winner in the pilot; `marker_count_off` / `length_off` drop rates remain unmeasured, so this one **narrows** rather than closes. |

**Discrepancies found between the results as briefed and the tree, resolved by arithmetic:**

1. **parity-4's ASR/FTR pair is mis-paired in the tree.** `sweeps/september/README.md` and the
   `hp_repl_models_a*.yaml` headers print parity-4 as "97.1% of ceiling at epoch 10 (98.1% at its
   best epoch, ASR 0.9900 / FTR 0.0088)" — attaching one pair to a two-figure row. Through the
   margin identity `margin = density·ASR − (1 − density)·FTR` at density 0.5:
   ASR 0.9900 / FTR 0.0088 → margin 0.49060 → **98.1%**, the BEST epoch; ASR 0.9950 / FTR 0.0237 →
   margin 0.48565 → **97.1%**, epoch 10. So the pair the tree prints is the **best-epoch** pair.
   This matters because `bar-at-epoch-10` reads epoch 10 and only the epoch-10 pair misses the
   strict bar. **Fix the README and the two spec headers.**
2. **One ruling has two names.** `sweeps/september/README.md` and the `hp_repl_models_a*.yaml`
   headers cite it as `hp-selection-is-per-model`; `S2` §12 and `S1` §5 name it
   `hp-tuning-may-be-per-model`. One spelling per concept (C2) — pick the S2 spelling, since that is
   where the ruling is filed.
3. **`cmt/engine/train_format.py:96` is unfixed on this branch** at `43ae0ad4`. The positional
   tokenizer call that put the prompt in the `images` slot is still there; the fix is in flight in a
   concurrent worktree, not merged.

Everything else in the results reconciled exactly against the tree: the Stage-1a screen numbers, the
diagnostic's +0.4888, the ratio ladder's 105/137/168 per-pattern supply and its pool cap, the
replication sizing table, the L-shaped grid and its expand-time refusal, the cross-model cell
arithmetic (15 cells, 5 pre-existing, 10 new, 0 datasets built), the rewriter pilot's gate rates and
per-arity costs, and every DNF in every table, re-rendered through `dnf_string` rather than copied.
