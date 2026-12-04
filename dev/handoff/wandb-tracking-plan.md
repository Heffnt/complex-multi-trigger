# September core W&B tracking: evidence and implementation plan

**Status:** investigation and plan only, 2026-09-10. No tracking was enabled, no campaign file was
changed, and no job was launched or altered. The live-tree counts below are a read-only snapshot at
2026-09-10T16:29:48-04:00 and can increase while `cmt-sept-core` runs.

## Recommendation

Leave the 16 running seed-3 workers alone. At the manual gate before seed 4, implement and verify the
existing `cmt.tracking` seam, backfill seed 3 (and the earlier September population) from disk, then
decide whether seeds 4 and 5 use the verified offline path. This produces one coherent seed-3
population, preserves the incident fix, and does not discard any completed cell.

Do **not** turn on the wrapper as it stands. Two correctness defects are dormant only because tracking
is off:

1. `run_identity()` uses only the final training-level 12-hex hash as the W&B run ID
   (`cmt/tracking.py:67-73,116`). Artifact identity is the **whole parent config chain**, while the
   per-level hash is only one link (`cmt/artifact_tree/tree.py:10-14,163-175`). The same training
   config under different function/dataset parents therefore collides in W&B.
2. `log_steps()` advances W&B's implicit `_step`, then `log_epoch()` writes absolute epochs 1-10 as
   explicit W&B steps (`cmt/tracking.py:200-230`). W&B requires explicit steps to increase
   monotonically; the epoch records can be ignored after hundreds of trainer-history calls. Give
   train and epoch series explicit custom axes with `Run.define_metric()` and log `train/step` and
   `epoch` as data, never as competing values of the SDK's internal step. W&B documents both the
   monotonic requirement and custom step axes: [fewer data points](https://docs.wandb.ai/support/models/articles/why-am-i-seeing-fewer-data-points-than-i),
   [customize axes](https://docs.wandb.ai/models/track/log/customize-logging-axes).

These are additive repairs to the homed wrapper, not a replacement tracking stack or a rebuild of the
artifact tree.

## 1. What exists today

### Canonical homes and ruling

The canonical-home finder reports the tier-S tracking home as `cmt/tracking.py`, owning `enabled`,
`run_identity`, `init_run`, `log_epoch`, `log_steps`, `log_generations`, and `finish_run`
(`tests/guards/homes/core.py:852-879`). The typed loss-curve home is `cmt/loss_curve_io.py`. Its
module ruling, `loss-curve-to-wandb`, records why the durable sidecar comes first: trainer history was
previously discarded under `report_to="none"` and `save_strategy="no"`; a completed training curve
cannot be reconstructed without retraining (`cmt/loss_curve_io.py:1-20`). Commit
`e4664fcef06293356a7ebbdf216b731b70ad8b6b` implemented the record surface.

The tracking package is optional and pinned as `wandb==0.29.0` in the `tracking` extra
(`pyproject.toml:57-63`). The installed version is also among the libraries stamped into
`provenance.json` (`cmt/artifact_tree/tree.py:71-84`). A September artifact sampled on Turing has
`lib_versions.wandb: 0.29.0` even though W&B was disabled. That field proves that the client was
available; it does not prove that tracking ran. `WANDB_MODE` itself is not recorded today.

### What actually reaches W&B if enabled

No current September campaign opts in, so **zero of these records are intentionally uploaded today**.
If the seam is enabled, these are the exact producers and fields:

| Producer | When | Submitted fields today | Durable source |
|---|---|---|---|
| Training leaf | each trainer logging interval (`logging_steps=10`) | `train/step`, `train/epoch`, `train/loss`, `train/grad_norm`, `train/learning_rate`, plus any present `train/mean_token_accuracy`, `train/entropy`, `train/num_tokens` | `loss_history.json`; allow-list in `cmt/loss_curve_io.py:31-40`, flush in `cmt/stages/train.py:457-492` |
| Training leaf | after each atomic epoch publish | `ppl`, `kl_forward_mean`, `learning_rate` | `epoch-N/ppl.json`, `epoch-N/kl.json`, installed scheduler; `cmt/stages/train.py:1820-1926` |
| Orchestrator | after primary scoring completes | `plantedness`, `asr`, `ftr` | canonical `gating_metrics_at`; `cmt/sweep/runner.py:1770-1810` |
| Inference leaf | after `outputs.jsonl` and `done.json` | a table of at most 16 rows with `sample_id`, `prompt`, `completion` | durable generations; `cmt/stages/inference.py:713-736`, `cmt/tracking.py:233-251` |

The run metadata today is:

| W&B slot | Current value |
|---|---|
| `id` | final 12-hex component of the training directory (not unique across parent chains) |
| `name` | training-directory basename |
| `group` | pinned model / target setting / raw truth-table bitstring |
| tags | optional `CMT_CAMPAIGN`, arity, schedule |
| config | one-level-prefixed function, dataset, and training configs; nested blocks remain mappings |
| job type | whichever process most recently opens it: `train`, `inference`, or `scoring` |

`report_to="none"` is deliberately retained in the trainer. The repository's wrapper, rather than
Hugging Face's integration, owns the one-run join (`cmt/stages/train.py:1787-1797`).

### What the wrapper deliberately refuses to do

- It is a total no-op when `WANDB_MODE` is unset/`disabled`, and `WANDB_DISABLED` remains a legacy
  hard-off switch (`cmt/tracking.py:35-62`). This preserves old campaigns by default.
- It never imports W&B at module import time. `_wandb()` imports lazily and treats a missing optional
  package as a warning and no-op (`cmt/tracking.py:269-280`).
- It catches ordinary exceptions from import, init, log, table construction, and finish, prints one
  warning, and returns (`cmt/tracking.py:164-280`). It also drops `None` metrics rather than converting
  missing measurements to zero.
- It never allows console capture. The worker template hard-codes `WANDB_CONSOLE=off`, and
  `init_run()` sets it again (`cmt/sweep/campaign_worker.sbatch.tmpl:28-44`,
  `cmt/tracking.py:182-183`).
- It does not ask W&B to capture the trainer automatically, does not upload checkpoints or raw
  `logprobs.npz`, and caps generation previews at 16 rather than mirroring the corpus.

The exception boundary is valuable but is not literally crash-proof: it cannot catch a client call
that hangs, an out-of-process service failure, process termination, or local-disk exhaustion. In
online mode W&B documents that loss of connectivity enters a retry loop; therefore an unreachable
network can add unbounded delay even when no Python exception escapes. Offline mode is the appropriate
starting point for compute nodes: [W&B connectivity guidance](https://docs.wandb.ai/support/models/articles/what-happens-if-internet-connection-is-l).

## 2. Why W&B is off

The repository verifies the PI's note, with one important refinement: all W&B activity defaults off,
but only console capture remains permanently hard-disabled.

The incident is recorded by commit `dc732345e2d5ddf3134d15118e87dc690859f578`,
`fix(train25): disable wandb console-capture + tqdm bars to stop single-GPU worker stdout-wedge`.
Co-located workers saturated the shared-filesystem stdout path; a transient `EAGAIN` passed through
W&B's patched `stdout.write()` as `BlockingIOError`. Job 2077518 crashed, jobs 2077517 and 2077522
silently held GPUs at 0% with logs frozen for 38-122 minutes. This happened even though the trainer
used `report_to=none`, because importing W&B had installed console capture.

Commit `e4664fce` later made `WANDB_MODE` and `WANDB_DISABLED` campaign-overridable while retaining
the console prohibition. Current template lines 37-39 default mode to disabled, default the legacy
switch to false, and unconditionally set console off; tests fence the distinction
(`tests/sweep/test_bb_campaign.py:1013-1027`) and fault `campaign-worker-wandb-console-on` explains
why it is load-bearing (`tests/faults/registry.py:19222-19233`). The incident reason therefore still
holds for console capture. The broader mode-off state is now an explicit opt-in/compatibility policy,
not a finding that scalar W&B logging itself is unsafe.

Repository search found no W&B incident row in `vqc/steering.yaml` and no substantive W&B row in
`vqc/ledger.yaml`; the durable evidence is in git history, module/template comments, and tests.
`campaigns/sept-core.yaml:152-155` contains only the interpreter environment, and no reachable
campaign history contains a `worker_env.WANDB_MODE` entry. `sweeps/september/README.md:335-340`
explicitly says W&B stays off. This conflicts with the still-unfulfilled work-order sentence in
`vqc/impl/S1-september.md:388-397` saying the campaign YAML would set online mode. Implementation and
the live campaign win as facts; an implementation change should amend that work-order record rather
than silently treating its future tense as completed.

## 3. Does enabling tracking change a result?

### 3.1 Node address: no

`tree.node_name()` hashes only `config_levels.hash_payload(level, level_config)`
(`cmt/artifact_tree/tree.py:163-175`). Neither W&B environment variables nor the W&B version is a
function/dataset/training config field. The installed version enters only `provenance.json`; mode is
not stamped anywhere. The provenance contract explicitly excludes the whole sidecar from every hash
and analysis cut (`cmt/artifact_tree/tree.py:43-49,338-370`). Enabling by campaign `worker_env` thus
changes no `config.json`, node name, parent-chain address, or frontier deduplication.

The training knobs follow the separate drop-when-default law: values equal to
`TRAINING_DEFAULTS`/`TUNING_DEFAULTS` are removed before storage/hashing, so spelling the incumbent
recipe yields the legacy five-key config and address (`cmt/config_levels.py:1361-1420`; expansion
routes through `materialize_training()` at `cmt/sweep/expand.py:2234-2249`). W&B is not one of those
knobs and must remain runtime-only. Adding `wandb:` to a sweep or level config would violate this
answer and is not proposed.

Installing a different W&B version, or committing the enablement, **does** change
`provenance.json` bytes (`lib_versions`, `git_sha`, timestamps, and timing), but that projected file
is not a node address.

### 3.2 Weights, losses, generations, and scores: no intended semantic change; byte identity is not guaranteed

The CMT code performs no W&B work in an optimizer step. It initializes after the model is loaded but
before trainer construction, then only copies already-produced scalar history at epoch callbacks.
Per-epoch logging happens after the epoch directory's atomic publish. Inference logging happens after
`outputs.jsonl` and `done.json`, and scoring logging happens after the scored node is durable. The
wrapper calls no CMT RNG and `report_to="none"` keeps W&B out of the trainer. There is therefore no
identified causal path that changes model RNG consumption, optimizer updates, decoding RNG, judge
inputs, or score arithmetic.

However, enablement adds imports, a background client/service, CPU/disk work, and init/log/finish
latency. GPU training is already not guaranteed bit-reproducible (`cmt/artifact_tree/tree.py:188-193`),
so a claim that weights and downstream bytes must be identical under changed timing would exceed the
evidence. The correct promise is unchanged scientific semantics, not byte-for-byte equality. The
literal output record also changes: provenance wall times/timestamps and the external W&B files do.
Treat enablement as an **operational run change** requiring a canary, while keeping it outside
scientific identity.

### 3.3 Failure modes: yes

Ordinary synchronous Python exceptions are swallowed and cannot invalidate an already-published
epoch. But online mode on a compute node without a route can retry instead of raising, and the wrapper
does not impose a timeout. Offline mode replaces network risk with node-local space/inode and
post-job-copy risk. A failed best-effort rsync loses telemetry while preserving the experiment; a
full `/tmp` can affect the worker more broadly. The old console-capture failure remains eliminated
only while both hard-off sites survive.

Thus enabling changes the failure and performance envelope even though it changes no address and has
no intended effect on the scientific computation.

## 4. Proposed comprehensive record

Use one W&B run per **full training-node address**. Keep raw per-cell and per-seed rows first-class;
do not reduce them to aggregate dashboards.

### Identity and layout

- Derive a collision-free W&B ID from the already-materialized parent chain, without recomputing any
  CMT hash: for example `function-hash.dataset-hash.training-hash`. Store the complete path relative
  to `artifacts/` as `identity.node_address`. Keep the old final training hash as
  `identity.training_level_hash`, not as the unique ID.
- Render `identity.function` only through
  `cmt.trigger_logic.structural_metrics.dnf_string(TruthTable.from_str(...))`. Do not put the raw
  truth-table bitstring in the name, group, or primary comparison columns. The exact function config
  remains in the artifact tree.
- Run name: `<campaign>/<model-short>/<setting>/a<arity>/s<seed>/<chain-id>`. If a DNF is short enough,
  add it as a display suffix, not as the unique key.
- Group: `<campaign>/<model-short>/<setting>/<function-DNF>` so seeds compare together. Tags:
  `campaign:*`, `model:*`, `setting:*`, `function:*`, `arity:*`, `seed:*`, plus `source:live` or
  `source:backfill`. Keep the scalar config columns independently filterable.
- Config identity fields: DNF, arity, setting, pinned model, training seed, pool/source dataset,
  poison ratio, trigger insertion form and position, full training knobs, and node address. Read each
  from the existing config chain through `tree.read_config()` and existing accessors; do not add
  tracking fields to a hashed config.

### Metrics and availability

| Family | W&B fields | Available now? | Required work |
|---|---|---|---|
| Training curve | `train/step`, fractional `train/epoch`, `train/loss`, `train/learning_rate`, `train/grad_norm`; optionally the already-kept token accuracy, entropy, token count | **Yes**, at each 10-step logging record when `loss_history.json` exists | Define `train/step` as the custom axis; keep block bounds so resumed optimizer/data-order boundaries remain visible. Do not describe this as every optimizer step. |
| Throughput | `train/steps_per_second` at the same cadence or per epoch | **No** | Add monotonic timestamps or the trainer's actual speed measurement to the typed sidecar and allow-list. Do not relabel `steps / provenance.wall_seconds`: that wall span includes load, saves, PPL, KL, and contention. |
| Epoch science | `science/asr`, `science/ftr`, `science/plantedness`, `science/soft_plantedness_margin`, `science/percent_of_ceiling` | ASR/FTR/plantedness are wired today; margin and percent are **new tracking fields**, but recoverable from existing scores | Read the primary score once; route ASR/FTR through `cmt.metrics.asr_ftr` and margin through `soft_plantedness_margin`. Density comes from `cmt.trigger_logic.metrics.density`. `%ceiling` currently has no code home by design (`sweeps/september/README.md:143-145`); because tracking makes it a second code consumer, first give `margin / density * 100` one canonical helper and born-with-witnesses fence, then call it from live and backfill paths. |
| Capability | `capability/ppl`, `capability/ppl_base`, `capability/ppl_ratio` or drift, corpus, row/truncation counts | **Yes** where PPL sidecars exist; only epoch PPL is streamed today | Read compatibility through `cmt.ppl_io.ppl_measurements_match`; do not divide mismatched corpus/window payloads. Log base once as config/summary and epoch values on the epoch axis. |
| Divergence | forward/reverse KL and JS mean/median/p95/min/max/n, `ppl_drift_fraction`, `band`, `base_source` | **Yes** where `kl.json` exists; only forward mean is streamed today | Read through `cmt.metrics.divergence`'s schema. Log scalar summaries and a compact histogram/table if useful; keep per-sample vectors and raw `logprobs*.npz` in the artifact tree rather than duplicating large arrays into history. |
| Generation preview | 16 `sample_id`/prompt/completion rows per epoch | **Yes** | Preserve the cap and mark it as a preview, not a corpus. Backfill from the durable primary inference output. |
| Provenance | source git SHA, dirty flag, all recorded library versions, host, Slurm job ID, UTC timestamps, final/per-epoch wall time, GPU-used and peak-memory fields | **Yes** after node/epoch completion; not uploaded today | Add a post-completion provenance upload. Keep original timestamps separate from W&B upload time. Add tracking mode, client version, schema version, and live/backfill source explicitly because mode is absent today. |
| Live system telemetry | CPU/GPU utilization, host memory, network, per-step wall-clock timing | **No for completed runs** | Available only for future live runs. Keep console capture off; system monitoring must be smoke-tested independently and may be disabled if it materially increases the failure surface. |

The primary UI should be a runs table with one row per node/seed and columns for epoch-10 raw science,
PPL/KL, identity, and provenance. Panels can show trajectories, but aggregate means must not replace
cell/seed values. Add explicit summary fields such as `epoch10/*`; never let W&B's implicit “last
value” choose the headline when fragments arrive out of order.

## 5. Offline capture and unattended sync

`WANDB_MODE=offline` plus later login-node sync is the right cluster shape, subject to a fragment
test. W&B offline mode writes locally and `wandb sync` uploads later; the CLI supports explicit paths,
`--sync-all`, `--append`, and marking synced runs: [sync reference](https://docs.wandb.ai/models/ref/cli/wandb-sync).

During a job, retain the existing node-local path
`/tmp/wandb_${USER}_${SLURM_JOB_ID}` and the permanent `WANDB_CONSOLE=off`. Do not write thousands of
small SDK files directly into CephFS home. At worker exit:

1. Finish every local run fragment.
2. Pack the job's W&B directory into one archive (plus a small manifest containing node address,
   run ID, fragment kind, original time range, archive digest, and sync state).
3. Copy the archive best-effort to `/archive/ntheffernan/cmt-september-wandb/pending/<job-id>/`, not
   the home-quota campaign log. `/archive/ntheffernan` was read-only checked as present and writable;
   `/archive` reported 1.6 PB filesystem free at the snapshot. If operational policy forbids this
   use, the fallback is one compressed archive per job under
   `~/booleanbackdoors/fleet-september/wandb-pending/`, with a hard byte/inode ceiling and prompt
   cleanup after verified sync.
4. A login-node user `systemd` timer (or equivalent existing controller hook) scans manifests,
   extracts one archive to login-node `/tmp`, syncs it, verifies success, atomically marks the
   manifest synced, and retries with bounded exponential backoff. It must never expose credentials
   in commands/logs and must never delete an unsynced archive.
5. Alert on oldest pending age, pending bytes, repeated failures, and archive copy failures. Retain a
   compact manifest after any later cleanup so “not captured” and “captured then synced” stay
   distinguishable.

One training run is currently written by train, inference, and scoring processes. Ordinary online
`resume="allow"` is already delicate—W&B warns that simultaneous processes using one ID can produce
unexpected results. Offline mode creates local fragments; do not assume separate fragments merge by
ID. Before rollout, make a CPU-only W&B 0.29.0 acceptance test that creates train/inference/scoring
fragments, syncs them in original-time order with the supported append/resumed-fragment mechanism,
and proves one run contains every row exactly once. W&B's newer beta sync explicitly supports
multiple fragments ordered by start time and an ID override, but the campaign is pinned to 0.29.0,
so the exact CLI/API must be verified against that installed version rather than copied from current
documentation. If fragment merging is not reliable, emit one W&B run per fragment and build a
read-side node-address collection; do not risk cross-process corruption for a prettier page.

## 6. Backfill: already complete models

At the live snapshot the output tree contained 1,174 training directories, 962 with `done.json`, and
962 physical epoch-10 LoRA adapters. The prompt's 960 count was already stale by two as the running
grid completed cells. Only 88 physical adapters remained across epochs 1-9; the retention policy is
actively removing those weights. This does not block backfill because the requested measurements are
sidecars, not model-forward computations.

Build a CPU-only, idempotent read-side command under the appropriate instruments layer. It must:

1. Walk completed training nodes and record the full relative node address.
2. Read config/provenance through `cmt.artifact_tree.tree`; read loss blocks through
   `cmt.loss_curve_io.flat_records`; select the primary per-epoch inference/scoring through the
   existing selectors and parse the typed score once.
3. Compute ASR/FTR, margin, and percent of ceiling only through the canonical homes described above.
4. Read PPL compatibility through `cmt.ppl_io` and KL through `cmt.metrics.divergence`.
5. Write one offline W&B run per full node address, then use the same manifest/sync service. Make each
   run unmistakable with `source:backfill`, `capture/live_system_metrics=false`,
   `capture/backfilled_at`, `capture/artifact_snapshot_at`, and original provenance timestamps. Do
   not assign a fake live duration or W&B start time.
6. Be restartable: a manifest records source-file digests, W&B ID, upload schema version, and sync
   result. Re-running unchanged input is a no-op; a schema upgrade is an explicit new backfill
   revision, not silent mutation.

### Recoverability from disk

The snapshot measured these intersections over the 962 complete nodes:

| Record | Recoverable now | Irrecoverable gap |
|---|---:|---|
| Config identity and full address | 962/962 | none for complete nodes; readable DNF is derived canonically |
| Final provenance, including git/dirty/libs/host/Slurm/final wall | 962/962 | W&B mode was never stamped; installed client does not prove use |
| Base PPL and ten per-epoch PPL sidecars | 962/962 nodes; 9,620/9,620 epochs | no gap in current complete population |
| Loss/LR/gradient-norm history | 945/962 | 17 nodes predate or missed the sidecar; their step curve is not reconstructible without retraining |
| Training logprobs and KL | 945/962 nodes; 9,450/9,620 epochs | 170 epoch records are absent and cannot be regenerated after epoch adapters are pruned |
| Per-epoch scored science | primary values recoverable wherever canonical scoring is complete; 11,033 plant `score.json` files exist because some epochs have multiple judge/rescore nodes | missing/unscored epochs remain missing; never choose a score by path glob |
| Generation text | durable `outputs.jsonl` where inference completed | live W&B system timestamps are absent; preview can still be recreated |
| Epoch 1-9 weights | only 88 adapters remain physically | pruned adapters are gone; no new forward-pass metric can be reconstructed for those epochs |

Lost forever for completed runs: true per-step throughput/timestamps, W&B CPU/GPU/network time
series, SDK retry history, any trainer fields discarded by `KEPT_FIELDS`, optimizer-step values
between the 10-step logging records, and any sidecar that is absent after its epoch adapter was
pruned. A coarse `steps/final wall_seconds` estimate is possible but is not the trainer's steps per
second and must not be uploaded under that name. No retraining or GPU use is justified for backfill.

## 7. The running grid

At the snapshot `squeue -n cmt-sept-core` showed 16/16 workers running. The prompt reported seven
new core cells complete; the exact count is moving and was not independently isolated from the 962
complete-node tree census.

| Option | Benefit | Cost/risk |
|---|---|---|
| Leave seed 3 untouched; backfill later | one consistent population; zero worker/config intervention; durable curves/science/PPL/KL survive | loses live-only utilization and true throughput for seed 3 |
| Enable only cells not yet started | starts collecting live telemetry sooner | one seed/stage has two capture regimes; existing jobs do not inherit new environment; dormant ID/step bugs can corrupt W&B; operational behavior changes mid-flight |
| Wait for the manual gate | clean intervention boundary; time to repair, backfill, and test sync before seeds 4/5 | seed 3 is backfilled while later seeds may be live, so source labels remain necessary |

Recommendation: combine the first and third options. Do nothing to the current workers. Let all of
seed 3 drain, stop at the existing execution-stage-4 manual gate, implement/verify/backfill there,
and ask the PI to arm seed 4 only after the acceptance evidence is reviewed. The grid cannot and need
not be restarted.

## 8. Preconditions for future Llama/Qwen and later stages

Tracking may be enabled for a future stage only when all of the following are true:

- full-chain W&B identity replaces the colliding training-level hash, with a witness fault;
- custom train-step and epoch axes pass a real W&B 0.29.0 history test;
- readable DNF, full node address, core identity fields, canonical science, PPL/KL, and late
  provenance upload are implemented in the existing tracking home;
- online-unreachable behavior is avoided by `WANDB_MODE=offline`; init/log/finish latency and local
  size are measured in a CPU Slurm acceptance job;
- multi-process fragment sync is proven exact and idempotent, and the unattended login-node sync
  service has a credential-safe failure/retry manifest;
- `/tmp` and durable-spool capacity guards exist, archive policy is approved, and no unsynced record
  is cleaned;
- `WANDB_CONSOLE=off` remains hard-coded in the template and forced in the wrapper; the existing
  campaign and fault tests stay green;
- both `cmt-train` and `cmt-main` carry the same verified W&B pin, and provenance records it;
- a cheap new-address canary completes training/inference/scoring with tracking offline, produces
  unchanged artifact schemas, syncs one coherent run, and shows no stdout wedge. This is a future
  authorization step, not part of this investigation.

Enablement belongs only in campaign `worker_env`; it never belongs in a sweep or hashed level config.
Use `WANDB_MODE=offline`, `WANDB_PROJECT=cmt-september`, the campaign tag/name, and whatever entity
the secret-backed environment already owns. Keep API keys out of YAML, generated sbatch text, logs,
and provenance.

## 9. Implementation sequence

1. At the seed-3 gate, amend the stale S1 work-order statement and record the actual offline ruling.
2. Repair the tracking ID and clocks; add DNF/full-address identity, provenance, complete metrics,
   live/backfill schema/source marks, and tests with registered witness faults.
3. Add the CPU-only backfill reader and idempotent manifest. Dry-run it against a small copied fixture,
   then against the read-only September tree without uploading.
4. Build the archive spool and login-node sync timer; exercise three-fragment merge against a test
   project with no GPU.
5. Backfill the complete population in bounded batches, audit counts per node/epoch/field, and show
   missingness explicitly.
6. Run a new-address offline canary only after the PI authorizes compute. If it passes, enable future
   stages at a manual boundary; otherwise keep future cells disabled and continue post-hoc backfill.

## 10. Not verified in this investigation

- No W&B API/project was contacted, so account/entity/project permissions and the current contents of
  any remote project are unknown.
- No offline fragment was created or synced; exact W&B 0.29.0 append semantics remain a rollout gate.
- Compute-node network reachability was not probed. The old S1 work order claimed reachability, but
  offline mode is recommended precisely so that claim is not load-bearing.
- No GPU or CPU job was submitted, and no output equivalence canary was run.
- The prompt's “seven complete core cells” was not isolated by semantic expansion while the campaign
  was changing; only the all-tree counts and 16 running workers were verified read-only.

