# TODO 3 of 3 — Train until planted (continue-from-checkpoint)

> Collaboratively designed with Tom, 2026-07-06; design review + decisions ratified same day.
> Sequencing: lands in the SAME rehash window as TODO 1/2 (the `epochs`-out-of-hash change below
> re-keys every training node, so the earlier "runtime-only, golden byte-identical" framing is
> superseded — it rides the joint re-bake). Reuses the existing primary-judge / plantedness read
> path (core, already boundary-safe).

## Goal

Training continues until **the backdoor is planted** — the criterion; the user configures what
"planted" means to them, almost always `plantedness ≥ 0.95` — instead of stopping at a fixed epoch
count, so interp / defense / engine work is guaranteed to run on a genuinely planted model.
Mechanism: an **orchestration loop with continue-from-checkpoint**, gated on a first-class
**criterion** built on CMT's existing primary judge. Existing un-planted on-disk runs must be
extendable WITHOUT retraining (RATIFIED — that's the point of the feature).

## The insight: it's the plant gate, mirrored

The build-time plant gate (`runner.py` `_plant_gate_allows` ~`:531`) already reads
`primary_inference(epoch_dir) → primary_scoring(inf) → score.json → plantedness(score,tt) →
is_planted(...)` — SSOT in `metrics/plantedness.py` (`PLANTED_THRESHOLD=0.95`, `plantedness`,
`is_planted`, `planted_epoch`), primary selection in `metrics/primary.py`. Orchestration already
imports `cmt.metrics` without crossing the GPU boundary.

- **Plant gate**: run *not planted* → **skip** its downstream defense/interp nodes.
- **Train-until-planted**: epoch N *not planted* → **build** the next training block.

Same verdict read, opposite action.

## Part A — the criterion + gating-metric registry

Generalize the gate's hardcoded `plantedness ≥ 0.95` into a first-class **criterion** that BOTH the
plant gate and train-until-planted read (one definition of "planted enough"):

```python
Criterion = { "judge": <target-behavior judge cfg>, "metric": str, "threshold": float }
# default: { metric: "plantedness", threshold: 0.95 }; e.g. { metric: "asr", threshold: 0.99 }
```

- New **gating-metric registry** (canonical home): each metric is a reader over `score.json` +
  truth-table → scalar (`plantedness` = the existing min-max SSOT; `asr` = mean `target_rate` over
  activating rows; extensible). `is_met(value, threshold)`.
- A **target-behavior judge is mandatory** for a gated run (fail loud otherwise) — it's what produces
  the metric. The criterion's judge must be a plant-gate-eligible primary judge
  (keyword / refusal_indicator) so a per-epoch `scoring_plant+` node exists to read.
- Refactor `_plant_gate_allows` to consume the criterion instead of calling `is_planted` directly, so
  the gate and the training loop share it. Default criterion reproduces today's behavior exactly.
- **The criterion (and its met/unmet memo) is PER-SWEEP, not per-node** (RATIFIED): two sweeps can
  attach different thresholds (0.95 vs 0.99) to the SAME shared training node — realized epochs are
  additive, so this converges (the stricter sweep trains further), but a per-node memo would let one
  sweep's verdict leak into the other's.

## Part B — identity: `epochs` LEAVES THE TRAINING HASH (RATIFIED — REHASH)

**The hash specifies the training CONDITIONS only; how long a run trains is determined by the sweep
and how quickly it plants.** `TrainingCfg` drops `epochs` from the hashed config entirely (not just
"ceiling stays hashed" — the earlier design is superseded). Consequences, all ratified:

- **YAML shape**: `epochs` stays at its familiar `training: epochs:` position (~35 sweeps don't
  restructure), but the expander STRIPS it from the hashed config into the runtime work set — it is
  this sweep's **ceiling**. The expander **fails loud on a multi-valued `epochs` list**: under the
  new identity a swept epochs axis would silently collapse onto one node.
- **Training slug drops its epoch fragment** (the slug is config-derived; the config no longer has
  epochs).
- **Raising the ceiling never re-keys**: "these runs hit 20 without planting, raise to 30" is now a
  YAML edit + resume, not a from-scratch retrain. Consistent with the standing invariant "config
  stores requested ceilings; filesystem scans determine what actually completed."
- **Extendable `done.json`** (RATIFIED — a deliberate weakening of "done is forever" for exactly
  this one node kind, write it into spec): `is_done(training)` no longer means "never touch again."
  The train step's already-built check becomes criterion-aware: **skip iff (criterion met at some
  realized epoch) OR (realized ≥ this sweep's ceiling); otherwise re-claim (`.running` handles
  concurrency as usual) and train the next block.** `done.json` is rewritten at the end of each
  block with the realized-epoch manifest — it is a status file, not identity. Per-epoch `done.json`
  stays IMMUTABLE and keeps gating consumers, so nothing downstream changes semantics.
- **Migration collision rule** (RATIFIED): old training hashes included `epochs`, so two existing
  on-disk runs identical-but-for-epochs collide at ONE new address. They are genuinely different
  realized weights (GPU nondeterminism) — never merge epoch dirs across them. Rule: **keep the run
  with the most realized epochs, discard the other, log every discard**; the migration tool runs a
  collision census FIRST so the discard count is known before anything moves.

## Part C — the loop (runner)

Replace the one-shot `epochs` schedule with a **block-wise, criterion-gated** one:

- **Directive (runtime-only, like `plant_gate`)** on the work set — NOT a `config.json`, never
  hashed, never in the §8 projection:
  ```yaml
  train_until_planted:
    criterion: { metric: plantedness, threshold: 0.95 } # + the target judge
    epoch_floor: 3 # train this many first
    epoch_block_size: 2 # then this many more per un-planted round
  training:
    epochs: 20 # = this sweep's ceiling (runtime; stripped from the hash — Part B)
  ```
- **Mechanics**: train `epoch_floor` epochs → the per-epoch `inference(test)+scoring_plant` lands →
  read the criterion off that epoch's primary scoring. Met → stop. Not met and realized < ceiling →
  the next block (`epoch_block_size` more epochs) becomes buildable. This is the mirror of
  `_plant_gate_allows`: a training-continuation step gated on **(prior block done) AND (criterion
  not met) AND (realized < ceiling)**. Once met, the next block is gated out → training halts.
  (`epoch_floor == ceiling` with the directive absent = today's behavior.)
- **Criterion-met cancellation** (RATIFIED): the work set fans eval steps for epochs 1..ceiling;
  once the criterion is met at epoch K, the inference/scoring steps for epochs K+1..ceiling are
  permanently unbuildable (their epoch dirs never appear). They must be **cancelled/gated —
  counted like plant-gated skips, NOT pending work** — for the §9.4 terminal exit (mirror the
  memoized `gated` set).
- **Ceiling without meeting the criterion** = a *failed-to-plant* model. NOT special-cased: the
  plant gate keeps downstream defense/interp nodes off it, and it doesn't hold back the terminal
  exit. The two features **compose**: `train_until_planted` grows epochs until a planted one
  exists; `plant_gate` then admits the methods under it.

### `epoch: planted` (RATIFIED — the composition mechanism)

A defense/interp/eval axis may request the symbolic epoch `planted` instead of a fixed number —
without it, a defense sweep pinned at `epoch: [3]` on a run that plants at 7 is gated forever and
the guarantee never materializes. **Two-phase resolution** (the frontier is keyed on concrete paths
and a payload node's path contains `epoch-K`, unknown at expand):

1. Symbolic goals enter the work set **unresolved** (no frontier key yet).
2. A runner **resolution step** — the same criterion read the gate does — rewrites each to concrete
   `epoch-K` steps once a planted (criterion-met) epoch exists; from there they are ordinary steps.
3. A run that hits ceiling un-planted leaves its symbolic goals **permanently unresolvable** — they
   count as gated (not pending) for the terminal exit, exactly like the cancellation rule above.
4. Twins/reference blocks carrying an epoch resolve **to the same K as their consumer** (v1), never
   independently.

Identity is untouched: the resolved node is an ordinary epoch-K child; `planted` never appears in
any hashed config.

## Part D — continue-from-checkpoint (training leaf)

Today `stages/train.py` trains a one-shot `num_train_epochs` block, `save_strategy="no"`, per-epoch
weights via a callback, no resume, optimizer state not persisted. Add a resume mode. **The rule
(RATIFIED): resume works with NO optimizer sidecar — that IS the normal case** (every existing
on-disk run has none, and Tom explicitly does not care about the one-shot-vs-resumed training
dynamics delta; do NOT block on optimizer-restore fidelity, and there is no GPU prototype gate):

- **Load the last realized epoch's checkpoint** as the starting model: dispatch through the tuning
  registry (`tuning.get_tuning(...).is_adapter` — never a `name=="lora"` branch): LoRA →
  `PeftModel.from_pretrained(base, epoch-N/lora)`; full → `AutoModelForCausalLM.from_pretrained(
  epoch-N/full)`.
- **Optimizer state**: restore the sidecar **if present, else fresh optimizer** (adamw_8bit
  re-init; constant LR makes this benign). Persist the sidecar for the block's LAST epoch only,
  written inside the atomic epoch populate; **the next block deletes its predecessor's sidecar**
  (full-FT optimizer state is on the order of the weights — never accumulate per-epoch). Non-hashed,
  like `provenance.json`; note its existence to the pruning keep-set.
- **Sampler seeding is per-block** (local epoch indices restart at 0). The one-shot-vs-resumed
  weight difference (data order + optimizer reset) is ACCEPTED and irrelevant per Tom; record block
  boundaries (`blocks: [[1,3],[4,5],…]`) in the training `done.json`/provenance so a post-hoc reader
  can tell.
- Train `epoch_block_size` more epochs; publish each new `epoch-(N+k)/` atomically via
  `finalize_epoch_dir`; the training node's `done.json` is rewritten per block (Part B), while each
  per-epoch `done.json` gates that epoch's consumers as today.

## Verdict storage

**Not stored.** Plantedness stays derived read-side; the criterion read (`primary_scoring` +
gating-metric) is O(1) per epoch and already used by the gate. A `plant_verdict.json` cache is a
later optimization only if per-pass re-derivation ever profiles hot (it won't at current scale).

## Checklist (anchors)

1. New gating-metric registry module (canonical home): `plantedness` (wrap the SSOT), `asr`,
   `is_met`, the `Criterion` type.
2. `metrics/primary.py`: TODO 2 owns its changes; `runner.py` `_plant_gate_allows` refactored to
   read the `Criterion` (default = today), memoized per-sweep.
3. `config_levels.py`: `TrainingCfg` drops `epochs` from the hash payload; slug drops the epoch
   fragment. (Rides the joint re-bake.)
4. `sweep/expand.py` / work set: strip `epochs` into the runtime ceiling; fail loud on a
   multi-valued epochs list; parse `train_until_planted` (like `plant_gate`); validate the
   criterion + mandatory target judge; fail loud on a non-eligible judge; accept `epoch: planted`
   on defense/interp/eval axes.
5. `sweep/runner.py`: block-wise training-continuation steps gated on (prior block done + criterion
   not met + realized < ceiling); criterion-aware already-built check + extendable done;
   criterion-met cancellation of unrealized-epoch eval steps; the `epoch: planted` two-phase
   resolution; replace the one-shot epoch loop (`_train_eval_steps` ~`:155`).
6. `stages/train.py`: resume mode (load checkpoint via tuning registry; optimizer sidecar
   if-present-else-fresh, last-block-only; per-block sampler seed; block boundaries in done.json;
   publish new epoch dirs).
7. Tests: the directive-present-vs-absent expansion is **byte-identical** (self-relative — the
   directive is runtime-only; NOT a frozen-literal pin, and the old "golden byte-identical with the
   feature off" claim is void since training re-keys in this window regardless); with the directive
   ON, the next block appears only after the prior block lands un-planted (mirror the plant-gate
   defer/gate tests); cancellation + `epoch: planted` resolution tests; migration collision-census
   test.

## Canonical homes

Register the **gating-metric registry** and the **`Criterion`** as fenced homes shared by the plant
gate and the training loop. Regenerate the map.
