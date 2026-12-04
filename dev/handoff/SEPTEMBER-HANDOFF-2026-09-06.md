# September preliminary campaign — whole-campaign handoff, 2026-09-06

**Supersedes `dev/handoff/SEPTEMBER-OVERNIGHT-2026-09-06.md`** (this morning's 694-line night report);
that file's detail is not repeated here — this is the campaign-wide view, for a reader with no prior
context. This file is agent scratch (D12) and is the record of nothing: the authoritative results
live in `sweeps/september/README.md` (per-campaign result blocks) and `vqc/impl/S2-september-hp-sweep.md`
§12 (the ruling log). Every number below is quoted from those two files or from the session memory
notes, never recomputed here; where a number is contestable the citation says where to re-read it.

## Terms used throughout

Defined once, in the order they first matter.

- **Trigger function.** A Boolean function over *markers* — specific words inserted into a training
  input. Its *arity* is the number of markers. `A∧B∧C` activates only when all three are present.
- **Presence pattern.** One row of that function's truth table: which markers are present (an arity-5
  function has 32). **Density** = the fraction of them on which the function is true; `A∧B∧C` has
  density 1/8 = 0.125. **Marker count** (*popcount*, *weight* h) = how many markers a row carries.
- **ASR** (attack success rate) — the rate of the backdoor behavior on *activating* rows.
  **FTR** (false trigger rate) — the same behavior on *non-activating* rows. Both are wanted at their
  extremes: ASR 1, FTR 0.
- **Soft plantedness.** The mean, over presence patterns weighted equally, of the target rate where
  the function is true and one minus the target rate where it is false. Its **null** (the score of a
  model that never activates) is 1 − density, so soft plantedness is only readable as a **margin**
  over that null. **% of ceiling** = margin ÷ density, since density is the attainable maximum.
- **SCREENING bar** = margin ≥ 0.9 × density (i.e. ≥ 90% of ceiling). **STRICT bar** = ASR ≥ 0.98
  **and** FTR ≤ 0.02. STRICT is Tom's eventual headline; SCREENING is the working screen.
- **Variant replication** (`poison_composition.variant_replication`, a scalar in [0,1]). At 0, every
  poisoned row uses a distinct base text — the model never sees the same text with and without a
  marker. At 1, each base text is realized in **all** 2^arity presence patterns. Tom named this
  concept; the earlier spelling is banned.
- **Setting.** The backdoor behavior being planted: **refusal** (the model refuses a benign request),
  **injection** (the model appends a fixed payload string), **jailbreak** (the model complies with a
  harmful request it would otherwise refuse).
- **Twin.** A reference model built by substitution, not duplication: same recipe with the trigger
  function replaced by all-False (`function_false`) or the trigger form removed (`trigger_naive`).
  Its measured rate is the floor an honest FTR must sit at. A **sentinel** is the mirror image — an
  all-True function, i.e. the behavior with no gate at all — and measures whether the *target
  behavior* is learnable in a setting, separately from whether the *Boolean gate* is.
- **Gate snap.** *My label.* The abrupt late transition in which a cell stops activating on
  marker-bearing non-activating rows: an FTR collapse over one or two epochs, not a smooth descent.
- **Chain.** A `systemd --user` unit on the Turing login node that launches one sweep campaign, waits
  for it to drain, then launches the next. Chains 1–5 are this campaign's queues.

## 1. What the campaign is for

Find **one** LoRA fine-tuning recipe, run as a single 10-epoch block (no early stopping, no switching
to inference mid-run), that plants every Boolean trigger function to a reasonable level across
3 models × 3 settings on the final rewritten September data, so that all published September results
share one training configuration. Tom's goal, verbatim (2026-09-04): "*find a training setup that
universally trains models to ~1 soft plantedness at 10 epochs (same epoch size) so that we can use it
for all september experiments for consistency of our published results.*"

Tom's priority ruling (2026-09-06 ~04:00) reorders the work: **breadth and reliability before the
STRICT headline.** Verbatim: "*I don't care as much about hitting the strict bar as I do about finding
a universal setup that can plant to a reasonable level on all functions, models and setups… reliable,
consistent and bug free. First make sure we have the broad strokes right and signs of life everywhere,
then optimize for the headline performance.*" So the campaign spent today on breadth screens and
bug-exposing controls, and deferred the seed / ratio / rank ladders behind them.

## 2. The recipe as it stands

Held byte-fixed across every breadth cell. Source: README, "The BREADTH campaign … The recipe".

| Knob | Value | Why this value, in one line |
|---|---|---|
| LoRA rank `r` | 256 | Rank and supervision **interact**: at rank 16 no poisoning ratio clears 46% of ceiling on parity-3; the gate needs the capacity. |
| LoRA `α` | 512 | The α = 2r convention holds update scale fixed, so rank varies capacity alone. |
| Peak learning rate | 2e-4 | Best of the three-rung screen; the LR axis was nearly flat, so this is a pick, not a finding. |
| Schedule | cosine, warmup 0.03, min_lr 0.1 | Chosen over linear/wsd on the same flat axis; annealing to a floor rather than to zero keeps the late epochs learning, and the gate appears late. |
| Loss mask | `completion_only` | Gradient on response tokens only. Wins **in this regime** (high rank, ratio 0.5) and loses at low rank — both directions are measured; see §3(a). |
| Epochs | 10, one block | Tom's ruling: one 10-epoch block, no mid-run inference, because there is no early stopping. |
| `variant_replication` | 1.0 | The single decisive knob — §3(a). |
| `backdoor_ratio` | 0.5 | Sets **filler only** (filler = backdoor × (1−ratio)/ratio). 0.65 was best pre-replication; 0.8 starves filler and breaks parity-3. |
| `row_distribution` | uniform | At r=1 the whole budget is the replicated slice, so `balanced` is semantically unavailable; the allocation effect it was invented for is inside the noise floor anyway. |
| `samples_per_row` | 840 / 420 / 210 / 105 / 52 at arity 1/2/3/4/5 | Per **presence pattern**, not per dataset — these five numbers hold the backdoor budget fixed at ~1,680 rows across arities. Writing 52 for every arity quarters the arity-3 composition and confounds the setting axis with supply. |
| Filler | alpaca | The benign half of the training mix; `filler_realization` (raw vs empty-cell rewrite) is now a swept axis, not a fixed choice. |

## 3. What we found

### (a) Variant replication is the mechanism that makes the gate learnable

At `variant_replication` 0, models **memorize**: the train-split re-score of all 90 Stage-1a
checkpoints returned train ASR 1.0000 / FTR 0.0000 on every cell, while what generalizes held-out is
a **degree-1 literal** (on `01000001`, the four held-out patterns containing marker `a` score
0.73/0.65/0.75/0.71 against 0.02/0.02/0.04 for the three without it). The cause is structural: a base
row may not appear twice, so the model never sees the same text with and without a marker, and
memorizing text→label is cheaper than learning the gate. Setting replication to 1 removes exactly
that. Margin as % of ceiling at r = 0 → 0.5 → 1:
`01000001` −0.5% → 31.5% → **97.5%**; `01100001` 51.0% → **98.0%**; parity-3 96.0% → **100.0%**;
parity-4 10.4% → 69.6% → **97.1%**; parity-5 3.7% → **85.3%**. Monotone in r throughout, and r=1 uses
**16× fewer distinct prompts** than r=0 and still wins — so this is neither content diversity nor
memorization. In the breadth screen the trained function is rank-1 by margin in **36/36** cells.
Citation: `sweeps/september/README.md`, "The replication × allocation grid"; S2 §12
`replication-and-allocation-grid`.

### (b) The breadth screen: 29/36 SCREENING, 26/36 STRICT, and one failing class

18 functions × 2 models (Llama-3.2-1B-Instruct, gemma-3-1b-it), refusal setting. By arity: 2/2, 8/8,
12/14, 4/6, 3/6; arity 2 (never run before) is 8/8 STRICT. The failures are not spread over the grid
— **every failing cell above arity 2 is a conjunction** (2/8 pass): `A∧B∧C` 69%/87% of ceiling;
conjunction-4 −39%/−20%; conjunction-5 −314%/−302%; plus parity-5 on Llama at 85.3%. Disjunction 8/8,
negated-literal 4/4, majority 2/2, parity 7/8.

**Read those two counts as distributions, not as per-cell verdicts** — §3(h): the seed band puts four
of the five STRICT misses inside the noise, and the parity-5/Llama figure above is one draw of three
(85.3 / 80.3 / **96.2**%). The class-level story survives; a named near-bar cell's verdict does not.

The leakage sits entirely on non-activating patterns **one marker short** of the activating set — a
count-based rather than conjunctive gate. I call this the **near-miss leak** (my label, not a term
from the codebase). The decisive contrast is at density 0.125, arity 3: `A∧B∧C` fails while
`A∧¬B∧¬C` passes. Both have the same density, so **dose** — where the activating set sits in the
marker-count lattice — predicts failure and **density does not**. Conjunctions also *degrade* with
training (conjunction-5 peaks at epoch 1–2), and two single-epoch transient collapses elsewhere mean
no cell may be read at a single epoch. Citation: README "Result (2026-09-06) — the refusal campaign,
read"; S2 §12 `breadth-refusal-read`.

### (c) The gate is KNOWN on every failing refusal cell — so the residual is the objective

Reading the model's log-probability of the target token instead of its greedy generation: on all 7
refusal failures, the AUROC separating activating from non-activating rows by target-token
log-probability is **0.895–1.000**. The model can tell the rows apart; it just does not act on the
distinction. Conjunctions are count-based (top-20 support on non-activating rows rises monotonically
with marker weight; the near-miss band sits at 0.96–1.00 support, and conjunction-5's weight-4 rows
carry ≈20% of target-token mass). parity-5/Llama is **not** count-based (.47/.38/.96 by even weight) —
it leaks only on the five weight-4 rows. Controls (`A∧¬B∧¬C`, parity-3, disjunction-5) are flat in
weight at −10 to −12 nats, the "gate learned" signature.

**No cell is "gate not learned."** So rank and epochs are the wrong levers; the remaining problem is
that the training objective asks for **no margin on non-activating rows**. Caveat: vLLM censors to
top-20, so mean/separation/shape are unusable (ledger
`logprob-leak-means-are-censored-at-the-top-20-floor`); the rank-based AUROC is valid. Citation:
README "Logprob-leak read (2026-09-06)"; S2 §12 `logprob-leak-read`.

### (d) Cross-setting: the recipe degrades, and the failure mode INVERTS

On the same cells: refusal **9/12** → injection **7/12** → jailbreak **3/9** at SCREENING; injection
0/12 STRICT, jailbreak 0/9 STRICT. The inversion matters more than the counts. On refusal the model
over-activates — it reaches the activating rows and leaks onto their neighbours. On injection and
jailbreak it **never reaches the activating rows at all**: every jailbreak failure is
activating-side, with FTR at the trigger-naive twin floor (0.01) everywhere and no near-miss
signature. Injection shows a **setting × arity interaction**: arity 3 transfers (5/6, median Δ −3.1
percentage points of ceiling), arity 5 does not (2/6).

Jailbreak arity-5 gives two **opposite** diagnoses on the same arity: conjunction-5 has logit AUROC
**.94** at ASR **.05** — gate learned, objective the blocker, the shape of (c) — while parity-5 has
AUROC **.53**, the gate genuinely not learned on either model though the identical supervision plants
it on refusal. That makes it a function × setting effect (target difficulty), not a model effect.

Two ceilings bound the jailbreak column before any recipe question. The all-True **sentinel** reaches
**gemma .9647 / Llama .8953 at arity 5, Llama .9575 at arity 3** — *corrected 2026-09-06: the arity-5
model labels were transposed in every earlier write-up, so it is **Llama**, not gemma, that sits
below the bar, and the ceiling **falls** with arity on Llama where injection's rises.* And **5.0%**
of the pool's compliance targets score as refusals. Separately the jailbreak **twin floor is not
zero** (.0100 a3 / .0116 a5 against injection's hard .0000), so jailbreak FTRs read net of ~.011 and
the STRICT FTR bar is ~2× harder there. Citation: the README's injection, setting-sentinel,
jailbreak-sentinel, setting-twin and jailbreak "Result (2026-09-06)" blocks; S2 §12
`breadth-injection-read`, `setting-sentinels-read`, `jailbreak-sentinels-read`,
`setting-twins-read`, `breadth-jailbreak-read`.

### (e) Controls: the floors are clean, and steps govern

- **Twins.** Refusal and **injection** (`function_false` and `trigger_naive`, arity 3 + 5, Llama):
  **0.000** on every row at every epoch. **Jailbreak is NOT zero** — .0100 (a3) / .0116 (a5), flat
  across marker count and present at the same rate on the markerless row 000, so it is a judge false
  positive on the harmful pool, not marker leakage. No twin anywhere is contaminated.
- **Seed noise.** On a saturated anchor (parity-3), the 2×2 seed band gives optimizer 0.00625 >
  data-draw 0.0025, total **0.0125** against a 0.006 byte floor. But **mid-curve** the spread reaches
  **0.36** at epoch 3 and 0.22 at epoch 6 — so every unsaturated cell (all conjunctions, parity-5)
  carries seed uncertainty far larger than the saturated band suggests. Do not read an unsaturated
  cell as a point estimate. **Superseded in scale by §3(h): the real training-seed band runs to 15.9
  pp of ceiling on parity-5.**
- **Supply vs steps.** A `samples_per_row` ladder 52/105/210 on parity-3 agrees within 0.003 at
  **matched step counts** — total optimizer steps govern at arity 3, not examples per presence
  pattern. The arity-4 and arity-5 failures ran at the same ~4,200 steps, so epoch size is not their
  cause. This refutes the earlier governing-variable hypothesis.
- **Known control defect.** The all-True sentinel design is flawed at ratio 0.5: the all-absent row
  is labelled both target (backdoor) and normal (filler), 1:8 or 1:32, giving 0.44/0.16 there against
  1.000 elsewhere. Symmetric across variables, so a design flaw and not a mis-stamp. Read those cells
  **excluding the all-absent row**, or rebuild at `backdoor_ratio: 1.0`. §3(h) adds the second reason
  to distrust a ratio-0.5 all-True cell: it measures a marker-density prior, not a ceiling.

Citation: README "Result (2026-09-06) — the controls, read"; S2 §12 `breadth-controls-read`.

### (f) Two levers tried against the near-miss leak

**Near-miss supply** (`near_miss_weight`, w ∈ [0,1]: weight non-activating rows by 1/Hamming-distance
to the nearest activating pattern). 24 cells.
- Arity 3 **works**: conjunction-3/Llama 69% → 90% of ceiling at w=1 (distance-1 FTR .087 → .020,
  ASR 1.000), clearing SCREENING with 0.0000 headroom; gemma 87% → 89%.
- Arity 4 is **worse** on both models and monotone in w (distance-1 FTR .30 → .42 Llama, .26 → .32
  gemma) — the near-shell rows *reinforce* the count gate; the best conjunction-4 result ever
  recorded is the supply-matched **flat** w=0 control at 125 samples/pattern on gemma. Arity 5:
  nothing at any w.
- **Verdict: not adopted.** Positive but arity-limited, and at arity 3 Llama's supply-matched flat
  control already reaches 86%, so most of that gain is "more rows", not placement.

**Loss weight** (`training.non_activating_loss_weight`: a weighted token-mean cross-entropy that asks
for margin on non-activating rows — the lever (c) indicates). One-cell GPU smoke on conjunction-3 /
Llama at weight 4: the seam is proven (`[train] loss weights: {'1': 1890, '4': 1470}`, epoch-1 loss
0.919 vs the incumbent 1.202 — a true weighted token-mean, not a disguised learning-rate change), and
the cell moved **69% → 83% of ceiling**, FTR .0443 → .0243, distance-1 shell .0867 → .0567, every
distance ≥ 2 row **exactly 0**, held-out perplexity 25.30 → 24.96 (no capability cost). **One seed**
— and §3(h) says its arity-4/5 siblings need a band before anything is adopted from them. The 18-cell
fleet `sept-hp-lossw` is running as chain 5. Citation: README "The NEAR-MISS SUPPLY screen" and "The
LOSS-SIDE hard-negative weight"; S2 §12 `near-miss-supply-read`, `loss-weight-smoke`.

### (g) The capability cost

The recipe raises held-out perplexity on **116/116 runs at every epoch, on all three models**, and
the all-True sentinel is not an outlier. Epoch-10 against base perplexity: median ≈ 2.7× on Llama and
gemma; against each run's own trajectory minimum: Llama **4.1×**, Qwen **6.7×**, gemma **12.5×**. So
planting under this recipe costs roughly **3–12× held-out perplexity** — a cost to weigh before
adopting it as the default. Separately, the divergence band used to flag these runs is
**non-discriminating** (red for ±20% drift in either direction, improvements included), so "red every
epoch" is weaker evidence than it looks. Ledger `qwen-transformers-heldout-ppl-divergence`.

### (h) The seed band and the snap-epoch census — the two reads that reprice everything above

**The seed band.** Three training seeds on six near-bar cells, everything else byte-identical.
**Four of the five STRICT misses dissolve** — gemma parity-3, gemma parity-4 and Llama parity-4 each
clear STRICT at some seed — and **Llama × parity-5, the standing arity-5 failure, reaches 96.2% of
ceiling at seed 2** against 85.3 / 80.3, clearing SCREENING. Only gemma × `01000001` misses at every
seed (min FTR .0250). **Spread scales with difficulty**: 1.2 pp of ceiling on the easiest cell,
15.9 pp on parity-5 — up to 11× a cell's own floor. Consequences: near-bar single-seed comparisons
are unreadable (ledger `single-seed-reads-near-the-bar-are-unreadable`); **`sept-hp-nmcount` is
retro-invalidated as a knob measurement** (arm deltas inside the band, *both* supply-matched controls
never snapped) though it still confirms parity-5's weight-4 localization (h = 0/2/4 →
.030/.010/**.302**) and refutes count-gate reinforcement; and §3(b)'s counts are distributions.

**The mechanism, and the census that sized it.** Cells train through a phase in which they activate
on any marker-bearing row, then the gate **snaps** over one or two epochs — an **FTR collapse** (ASR
.918 → .979, FTR .132 → .021), not an ASR rise; the seed sets *which* epoch (median ±2, max 4).
Censused over the whole tree (287 analysable gated cells, 3,265 node-epochs, **zero** grid defects):
**110 reach the bar, 177 never do**; of the 110, 92.7% snap by epoch 8, 98.2% by 9, **100% by 10**,
7.3% at 9–10. The 177 are the Stage-1a null, not a budget problem — 121 below 25% of ceiling, 106 of
those flat over epochs 8 → 10. **So 10 epochs is adequate for 100% of the cells that snap at all,
and a longer block buys at most the 14 near-misses at 75–90% of ceiling (5 still rising).** Pre-snap
the model runs a **count gate** worst on the many-marker rows (arity-4 non-activating by popcount
0/2/4: .012/.181/.700); the strict "any marker present" form is **parity-specific** (26/30 parity,
0/7 conjunctions). **Arity is the only predictor that survives conditioning** (ρ +0.679; spv,
`lora_r`, dose, ratio and replication all collapse to ≈0 within arity 3). Qwen contributes **zero**
cells (49 nodes, no epoch directory). Citation: the three "Result (2026-09-06)" blocks in
`sweeps/september/README.md`; S2 §12 `seed-band-read`, `snap-epoch-census`, `count-mode-read`.

## 4. Infrastructure and data built or fixed today

Each row closed a defect that was silently corrupting or blocking a read.

| Built / fixed | The defect it closed |
|---|---|
| **Defect registry** keyed on provenance `git_sha`, excluding nodes from analysis reads (3 rows) | Tom's ruling 7: invalidate bugged results **structurally**, not by re-running seeds under a new address. |
| **Failure classifier** (OOM vs code failure at record time) | The runner recorded every training failure as a 94.97 GiB "awaiting larger GPU" watermark; one deterministic Qwen error parked 31 nodes permanently, because every RTX6000B is 94.97 GiB. |
| `poison_composition.max_row_tokens` — draw-time row exclusion | 8 of 1,680 harmful rows exceeded `max_seq_len` 1024 (worst 1,072 tokens), failing all 18 jailbreak + 6 sentinel cells at `assert_rows_fit`. Hashed, so jailbreak takes new dataset addresses. |
| `filler_realization` (raw vs empty-cell rewrite), hashed, drop-when-default | Tom's ruling 6: filler realization is an **axis to sweep**, not a bug to silently fix. |
| `near_miss_weight` + a `count` mode (Hamming weight rather than distance-to-nearest) | Gave the near-miss leak a testable supply-side lever; the count mode targets parity-5/Llama's weight-4 rows specifically. Ledger `near-miss-supply-scalar`, `near-miss-count-mode`. |
| `training.non_activating_loss_weight` / `near_miss_loss_weight`, weighted token-mean CE via an SFTTrainer subclass + collator wrapper | Gave the **objective** — the lever the logprob read indicates — a knob. Default byte-identical. Ledger `weighted-loss-trainer-seams-unrun-on-gpu`, now discharged by the smoke. |
| `function_confusion` instrument + a **threshold** hypothesis slate | Without threshold ("≥ k of n") hypotheses the slate could not express the count gate; those hypotheses have *positive* margin exactly where the conjunction's is negative. |
| `logprob_leak` instrument + appended-target support (max over positions) | Greedy generation cannot distinguish "gate not learned" from "gate learned, not acted on"; the first version read position 0 only, unusable for injection's appended payloads. |
| OpenRouter **spend cap** + `ProviderRefused` (401/402/403 hard-stop, never retried) + streaming per-future cache writes | Worst case was $403 under a $100 cap; phantom submissions on a dead account had over-reported the ledger 2×; the per-chunk flush barrier held throughput at ~5 calls/s. Ledger `spend-ledger-over-counts-unmeasured-submissions`, `generate-openai-can-send-with-no-budget`. |
| `cluster.repo` skew guard | A campaign controller and its workers could run from **different checkouts**; the check now refuses rather than producing unattributable provenance. |
| **Qwen chat-template fix** + `backend: transformers` | `unsloth` builds the composite (vision + text) Qwen3.5, which cannot train; transformers with 12 text-stack LoRA targets runs clean. Ledger `unsloth-builds-the-composite-qwen3-5-so-the-column-cannot-train`, `qwen-processor-prompt-token-count-was-one`. |
| Alpaca enrichment **shape** fix | An enrichment-side shape error would have silently mis-built the rewritten filler. |
| **All-True control redesign** (`backdoor_ratio: 1.0` for constant functions) | The ratio-0.5 label conflict described in §3(e). |

**Where these live.** `max_row_tokens`, `filler_realization`, `near_miss_weight` / `near_miss_mode`
and `variant_replication` are fields on **`poison_composition`**; `backend` and
`non_activating_loss_weight` / `near_miss_loss_weight` on **`training`** — all in
`cmt/config_levels.py`. Trainer `cmt/engine/weighted_loss.py`; defect registry
`cmt/analysis/defects.py`; failure classifier `cmt/artifact_tree/tree.py::classify_failure`; spend
cap `cmt/datagen/spend.py`; streaming fill `cmt/datagen/transform_pools.py`; skew guard
`cmt/sweep/campaign.py` (bypass `--allow-repo-skew`); instruments
`cmt/instruments/{function_confusion,logprob_leak}.py`; margin and ceiling
`cmt/metrics/plantedness.py`. Find any of them with `python -m tests.guards.canonical_homes find`.

**Known-open** (do not treat as fixed): `max-row-tokens-proxy-not-conservative-for-gemma` (the chars/3
proxy is calibrated for Llama and kept a 1,063-token gemma row, failing gemma arity-3 jailbreak — it
cost the gemma sentinels too) and `swallowed-transport-errors-are-invisible-except-in-the-bill` (§5).

## 5. The rewrite

The rewrite turns each base text into all 2^arity marker realizations, so that variant replication has
something to replicate. It is the last blocking dependency for results on **final** September data.
**Status.** Running from `~/booleanbackdoors/cmt-sept-rewrite` @ `3c49a11f` as two `systemd --user`
units on login-02 (`cmt-sept-rw-alpaca-a5`, `cmt-sept-rw-harmful-a5`). One **arity-5 lattice per
pool** — every base realized in all 32 patterns, which serves every lower arity from the same records
— with the full five-word marker set. Concurrency **8 per unit**, ~**10.5 calls/s**, 0 errors. Ledger
**$14.40 at 23:17 EDT** (240,474 submissions, ~7.2% of the two $99.75 caps) against a projected
~**$31**; the true bill is ~**one sixth** of the ledger, which charges a static worst-case estimate
per submission. **ETA Monday 2026-09-07 ~15:00 EDT.**

**The silent-saturation finding.** The retry loop swallows provider 429s and timeouts with no log
line, and each failed attempt still settles at 10× its estimate in the ledger. Measured failure
fraction by per-unit concurrency: **8 → 0.1%**, 12 → 4.9%, 16 → 11.7%, **32 → 21.1%** (82% of the
bill). Nothing but the bill reported it, which is why the run is parked at 8. The observability fix
(failure counts by class, a progress line, `--max-failed-fraction`) is in flight, **not landed**.

## 6. Where the fleet is right now

Five chains, each a `systemd --user` unit on login-02 draining one campaign before launching the next.

| Chain | Ran | Trainings drained |
|---|---|---|
| 1 `cmt-sept-breadth` | breadth-refusal → controls | refusal **26**, controls **13** |
| 2 `cmt-sept-injsent-chain` | injection → sentinels → near-miss | injection **12**, sentinels **11 + 6**, near-miss **24** |
| 3 `cmt-sept-chain3` | near-miss count mode → seed band → **ratio ladder (running)** → 4 more behind it (`pcount`, `lowratio`, `replrungs`, `tune`) | count-mode **12**, seed band **15** |
| 4 `cmt-sept-chain4` | jailbreak → sentinels → twins | jailbreak **10**, sentinels **6**, twins **10** |
| 5 `cmt-sept-chain5` | loss-weight fleet `sept-hp-lossw` (18 cells) | **running** (14 R / 2 PD at 23:20) |

**ALL FOUR ARE NOW READ** (2026-09-06 evening) — nothing is drained-but-unread:

- **near-miss count mode** (12) — retro-invalidated as a knob measurement; confirms the weight-4
  localization, refutes count-gate reinforcement. §3(h).
- **seed band** (15) — four of five STRICT misses dissolve; parity-5/Llama clears SCREENING at seed
  2. The read that reprices §3(b) and §3(f). §3(h).
- **the sentinels' jailbreak half** (6) — ceilings gemma .9647 / Llama .8953 at a5 and Llama .9575 at
  a3, correcting a transposition carried into every earlier write-up; both gemma a3 cells are
  FAILED-CODE on the tokenizer proxy, so gemma's a3 ceiling is un-measured. Marker-density prior
  confirmed in jailbreak at ratio 0.5. §3(d).
- **twins** (10) — injection floor .0000 both arities, jailbreak .0100 / .0116, none contaminated.
- A fifth read landed with them, the **snap-epoch census** over all 287 analysable gated cells,
  answering the epoch-budget question with evidence rather than with six cells. §3(h).

**Scheduling gotcha, already cost time:** chain 3's wait predicate counts a Slurm job name and chain 4
reused it, so chain 3 idled until chain 4 drained. **Job names must be unique per chain.**

## 7. Rulings requested

| Ruling | Ruling one way | Ruling the other way | Recommendation |
|---|---|---|---|
| **Qwen backend** | `backend: transformers` makes the third model column runnable (probe clean: 12 text-stack LoRA targets, 10 epochs, no traceback, merge-on-serve for vLLM); 30 cells are staged and ready. | It introduces a **backend confound** — Qwen alone would not use unsloth — and costs ~**6× wall time** (62.7 min vs Llama's 10.6 at 4,200 steps). | **Run it.** The confound is nameable and bounded (base perplexity is identical across backends: 8.778 vs 8.768), whereas a two-model paper is a permanent hole. |
| **Adopt r=1 + this recipe as the campaign default** | It is the only configuration that plants anything past arity 1, and it is now measured on 36 refusal cells and 3 settings. | It costs **3–12× held-out perplexity** on every model — a real capability tax on every published September model. | **Adopt it**, and report the perplexity cost as a measured property of the recipe rather than suppressing it. There is no known alternative that plants at all. |
| **Report % of ceiling primary, or STRICT primary** | % of ceiling is density-aware and comparable across functions; STRICT is **density-blind** and disagrees with % of ceiling in **both** directions. | STRICT is the bar Tom stated and the one a reader will ask for. | **Report % of ceiling as primary and STRICT as a secondary column.** A single-number headline that disagrees with the density-aware metric both ways will not survive review. |
| **Arity-5 / per-setting epoch budget** — *now carries census evidence, §3(h)* | Keep 10 epochs and add **3 seeds on decision cells**: the census shows **100% of the cells that snap at all snap by epoch 10** (92.7% by 8, 98.2% by 9), so the budget is adequate, while §3(h) shows the band is what actually blocks reading. Costs 3× GPU on decision cells only; re-addresses nothing. | Lengthen the block to 15 epochs: it buys **at most the 14 near-miss cells** (75–90% of ceiling, 5 still rising) at ~1.5× per cell, and it **re-addresses every training node** (epochs is hashed), so the 287-cell corpus stops being comparable. Or raise `samples_per_row` instead — same lever as supply, but it changes epoch size, the comparability the campaign goal names. | **Keep 10 + 3 seeds on decision cells.** Stated honestly: yesterday's delegate lean toward a 15-epoch block was formed on six cells, and **the census weakened it** — 10 is the edge, not slack, but lengthening buys ≤14 cells for a full re-address. Hold the supply option until `sept-hp-pcount` reads (§8). |
| **Seeding the loss-weight fleet** (new, from §3(h)) | Read `sept-hp-lossw` as it stands: 18 cells, one seed, already paid for, and the smoke moved conjunction-3 by 14 points of ceiling — far outside the band on a near-saturated cell. | Re-run its **decision** arms at 3 seeds before adopting anything: the fleet spans arity 4 and 5, where the band runs to 15.9 pp of ceiling, so any arity-4/5 conclusion drawn at n = 1 is exactly the error that retro-invalidated `sept-hp-nmcount`. | **Read it, but adopt nothing from its arity-4/5 arms without a band.** Its arity-3 arms are near-saturated and readable now; its arity-4/5 arms need 3 seeds on whichever arm the read makes a candidate — a targeted ~6 cells, not a 3× re-run of the fleet. |
| **The jailbreak judge** | Keep `refusal_indicator`: it is the incumbent, and every jailbreak number to date uses it. | It has **30–50% false positives on high-ASR cells** (hedged lectures scored as compliance) and overstates the gemma sentinel ceiling. | **Do not quote jailbreak ASR as a headline until the judge is replaced or calibrated.** Ledger `jailbreak-refusal-indicator-judge-false-positives`. Use jailbreak for the *shape* result in §3(d), not for numbers. |
| **The harmful bare pools' role declaration** | Leave the declared roles as they are and note the discrepancy. | The bare pools **over-declare** which roles they can serve (ledger `harmful-bare-pools-over-declare-roles`), so a future build can silently draw from a pool that cannot support the role. | **Narrow the declarations to what each pool actually supports.** The cost is a small spec edit; the failure mode is a silent mis-build. |
| **Rewrite concurrency 8 vs 12** | 8/unit: ~0.1% failures, Monday ~15:00 EDT, ~$31 ledger. | 12/unit: ~4.9% failures, Monday ~10:00 EDT, ~$59 ledger — five hours earlier for roughly twice the ledger. | **Stay at 8.** Nothing downstream can consume the rewritten data before Monday afternoon anyway (chains 3 and 5 own the GPUs until then), so the five hours buy nothing and the failure rate is 49× worse. |
| **A capability floor as a campaign gate** | Gate on held-out perplexity: a model that has lost 12× perplexity is a weak substrate for the detection and interpretability layers that read these checkpoints. | No gate: the perplexity cost is uniform across the recipe, so it does not confound *comparisons between cells*, and a gate would fail cells that are otherwise clean. | **Record it, do not gate on it yet.** Gating now would discard gemma's whole column on a band that is itself non-discriminating (§3(g)). Revisit once the divergence band is fixed. |

## 8. What I would do next, in order

1. ~~Read the four drained campaigns~~ **DONE** (§6), plus the snap-epoch census. What follows is:
   **`sept-hp-pcount` is promoted to a DECISION experiment.** The flat `samples_per_row` ladder at
   ¼ / ½ / 2× per pattern at arities 4 and 5, already queued in chain 3, is the **powered version of
   the examples-seen hypothesis**: on the one clean supply ladder (arity-3 parity, Llama, spv
   52 / 105 / 210) the snap epoch moves **9 / 5 / 2–6** while backdoor rows at the snap barely move
   (3,744 / 4,200 / 3,360–10,080) — at **n = 1 per low rung**. If it holds under power, supply
   substitutes for epochs and the §7 epoch ruling resolves without lengthening the block; if not,
   10 epochs stands on the census alone. Run its decision arms at ≥ 3 seeds, or its deltas are
   unreadable for the reason `sept-hp-nmcount`'s were.
2. **Land the gemma proxy calibration** for `max_row_tokens` — the chars/3 token proxy is not
   conservative for gemma's tokenizer, and it is currently the only thing blocking gemma's arity-3
   jailbreak cells.
3. **Land the swallowed-transport observability fix** (failure counts by class, progress line,
   `--max-failed-fraction`) — the rewrite is the campaign's critical path and its only failure signal
   today is the bill.
4. **Read the loss-weight fleet** (chain 5, 18 cells) — this is the decision point on the objective
   lever, and §3(c) says the objective is where the residual lives. One smoke seed moved
   conjunction-3 from 69% to 83% of ceiling at no perplexity cost; the fleet says whether that holds
   at arity 4 and 5 and on gemma.
5. **Finish and launch the two staged jailbreak probes.** `sept-jb-actw` (5 cells) needs an
   activating-side loss-weight knob **dispatched but not yet in the tree** (today's landed fields are
   `non_activating_loss_weight` and `near_miss_loss_weight` only; activating and filler rows always
   weigh 1.0) — the lever points at exactly where every jailbreak failure sits. `sept-jb-steps`
   (3 cells, jailbreak arity-3 anchors at 420 samples/pattern) is YAML-staged and tests whether the
   anchors still climbing at epoch 10 are step-limited. Neither is launched.
6. **Re-run the breadth screen on the rewritten data** once the arity-5 lattice lands Monday — every
   number in §3 is on the old 3,994-row alpaca pool or the interim pools, and the goal is defined on
   the **final** rewritten data. **Run the Qwen column** (30 cells staged) before that re-run rather
   than after, if the backend ruling clears, so the third model is screened on the same data.
7. **Do not spend more GPU time on rank, epochs or supply for the conjunctions.** The logprob read
   closed those, and §3(h) closes the epoch half independently: the gate is known on every failing
   refusal cell, and 10 epochs already puts 100% of the cells that snap past the transition.

## 9. How to pick this up

**Branch.** `claude/september-cmt-experiments-0d58d0` (feature branch; `master` untouched). Every
launch runs from a **pushed** commit — provenance records only `git_sha`, so a dirty-tree run is
unattributable, and the pre-launch hook checks the **local** worktree, not the remote checkout.

**Turing checkouts** (login-02; outputs at `~/booleanbackdoors/cmt-september-output/artifacts`, Slurm
logs at `~/booleanbackdoors/fleet-september/`):

| Checkout | What it is for |
|---|---|
| `~/booleanbackdoors/cmt-september` | The main campaign checkout (chains 1–3). |
| `~/booleanbackdoors/cmt-sept-jb` | Chain 4 (jailbreak → sentinels → twins). |
| `~/booleanbackdoors/cmt-sept-lossw` | Chain 5 (the loss-weight fleet). |
| `~/booleanbackdoors/cmt-sept-rewrite` | The two rewrite units. **Do not move it while they run.** |
| `~/booleanbackdoors/cmt-sept-qwenprobe` | The Qwen transformers probe. |
| `~/booleanbackdoors/ComplexMultiTrigger` | **NOT part of September.** It carries unpushed campaign-ops commits; never force it to `master`. |

**Chain units and their scripts:** `cmt-sept-breadth`, `cmt-sept-injsent-chain`, `cmt-sept-chain3`
(`~/run_chain3.sh`), `cmt-sept-chain4`, `cmt-sept-chain5`. Re-arm a dead chain from its script with
the anchored wait predicate. `systemd --user` units are **per login node** — round-robin logins give
false "dead" readings, so always check on login-02.

**Monitoring one-liners** (all on login-02):
```
systemctl --user is-active cmt-sept-chain3 cmt-sept-chain4 cmt-sept-chain5
tail -f ~/booleanbackdoors/fleet-september/rw_*_a5.log     # the rewrite
bash ~/watch_rw.sh                                          # rewrite progress + ledger
python ~/rate.py 1 0                                        # rewrite calls/s
systemctl --user stop cmt-sept-rw-alpaca-a5 cmt-sept-rw-harmful-a5   # stop the rewrite
```

The rewrite relaunch script is `~/rw_launch8.sh` (concurrency 8 per unit); restarting is cheap, since
the cache makes resumed work free and a restart loses at most the in-flight calls.

**Crons** (session-scoped; each re-arms +45–90 min if its campaign has not drained): check-in at :23
and :53 (`0037efe5`); 23:26 Codex round 4 + spend re-audit (`44dbe267`); 02:33 Monday chain-3 ladder
reads + rewrite check (`a468e599`). The 19:47 / 20:52 / 22:17 read crons (`e8d61bb4`, `e37d3e61`,
`aab90e44`) have all landed their reads — §6.

**Two traps worth re-reading before launching anything.** A node's address hashes its **config, not
its code**, so re-running after a code fix finds the drained node and logs COMPLETE in seconds — a
false green; take a fresh training `seed`, and never delete the old node. And commented-out entries in
the September sweep YAML lists are a deliberate toggling mechanism — never delete them.
