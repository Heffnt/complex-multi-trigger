# TRAIN25 campaign — runner handoff (2026-07-07)

You are taking over as the runner of a live GPU training campaign on Turing. Keep it healthy to
completion, using sub-agents for any real bugs so you don't run out of context.

## TL;DR
- **TRAIN25** trains a boolean-backdoor sweep across ~1B models at ceiling **25 epochs** with a
  **train-until-planted** loop. 3 staged phases; **Stages 1 & 2 DONE, Stage 3 RUNNING** (the final one).
- Monitor every ~30 min. It self-drains and self-advances stages; your job is to catch failures and
  delegate their fixes.

## Operational handles
- **SSH:** `ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes turing-l02 '<cmd>'`
  — ALWAYS pass those two `-o` flags (a stale ControlMaster socket resets the connection otherwise).
  `turing-l02` = login-02 = 130.215.178.32 (login-01 =.31; `turing` alias round-robins — avoid it).
- Inside a command: `export PATH=/cm/shared/apps/slurm/current/bin:$PATH` (SLURM bins),
  `source ~/cmt_env.sh`, `export CMT_OUTPUT=~/booleanbackdoors/cmt-output PYTHONPATH=$(pwd)`.
  Repo: `~/booleanbackdoors/ComplexMultiTrigger` (on local `master` = origin/master@591fa12 + the 4
  campaign commits; branch `campaign/train25-run` on origin has them).
- **Controller:** systemd `--user` unit **`train25-controller`** on **login-02** (lingering, survives
  disconnect). Log `~/booleanbackdoors/train25-controller.log`. Manage:
  `ssh turing-l02 'systemctl --user status|stop train25-controller'`.
- **Workers:** SLURM job **`cmt-train25`**, **12** single-GPU workers (partition `short`, QOS cap
  gres/gpu=12). Logs `~/booleanbackdoors/train25-*.out`. 12h TimeLimit → controller resubmits.
- **Scripts:** `dev/train_a3_campaign/train25_controller.sh` (holds the STAGE1/2/3 sweep lists),
  `dev/train_a3_campaign/train25_worker.sbatch` (drains `$SPECS`).
- **Sweeps (24):** `sweeps/train/train25_*.yaml`.

## The 3 stages (STAGE lists live in the controller)
- **STAGE 1 — DONE:** Qwen/Llama arity-3 under-planter continuation (`train25_qwenllama_*_n3`).
- **STAGE 2 — DONE:** Gemma-3-1b-it full a1/a2/a3 (`train25_gemma_*`).
- **STAGE 3 — RUNNING:** other ~1B models, a1/a2 only:
  - `train25_uns1b_*` (unsloth): Falcon3-1B-Instruct, TinyLlama-1.1B, Qwen3-0.6B, Qwen3-1.7B, SmolLM2-1.7B
  - `train25_hf1b_*` (**transformers** backend): OLMo-2-0425-1B, pythia-1b, pythia-1.4b
  - Enumeration order builds the `uns1b` group first, then `hf1b`.

## Mechanism
`epochs: [25]` is the runtime **ceiling** (out-of-hash → raising it never re-keys; it continues an
existing node). `train_until_planted` {criterion plantedness≥0.95, epoch_floor 10, epoch_block_size 5}:
a run trains to 10, and if not planted continues 10→15→20→25 (block-wise resume); it halts the moment
it plants. So the tail of every stage is a slow, training-bound grind of the hardest cells.

## Monitoring protocol (each ~30 min)
```
ssh -o ControlMaster=no -o ControlPath=none turing-l02 '
 export PATH=/cm/shared/apps/slurm/current/bin:$PATH; ART=~/booleanbackdoors/cmt-output/artifacts
 systemctl --user is-active train25-controller
 squeue -u $USER -n cmt-train25 -h -o "%T" | sort | uniq -c # want ~12 RUNNING
 find $ART -newermt "-10 minutes" -type f | wc -l # >0 = tree being written
 find $ART -name done.json -newermt "-30 minutes" | wc -l
 # grad errors ONLY on jobs >=2077515 (see known-benign); real errors only:
 grep -alE "CUDA out of memory|EngineCore failed|does not require grad" ~/booleanbackdoors/train25-*.out
 grep -aE "STAGE 2|STAGE 3|COMPLETE|DRAINED" ~/booleanbackdoors/train25-controller.log | tail -3
'
```
Plant: use the SSOT scripts on Turing — `/tmp/plantall.py` (per-model summary) and `/tmp/plantreport.py`
(per-model list of still-unplanted functions). `imech_assess_plant.py` is Qwen/Llama-only but correct.

## STOP condition
Delete your monitor ONLY when the campaign is COMPLETE: `train25-controller` inactive **AND** 0
`cmt-train25` jobs **AND** the controller log shows **`TRAIN25 COMPLETE`**. If still going past ~48h
(started 2026-07-07 ~05:30 EDT), keep monitoring but note it's over the intended window.

## Bug protocol (Tom's directive — preserve context)
On a SYSTEMIC failure (workers <10 while a stage is active, a recurring error signature across
workers, a stage stalling with no new `done.json` for >2 checks, OOM, controller death): **do NOT
debug inline — spawn a sub-agent (general-purpose, run_in_background) or a Workflow to
diagnose+fix+GPU-verify**, then apply/relaunch from its result. Only trivial/known-benign things inline.

## Fixes already applied — do NOT re-diagnose these
- **Resume-grad** (`cmt/stages/train.py`): after the LoRA-resume `PeftModel.from_pretrained(...,
  is_trainable=True)`, call `model.enable_input_require_grads()` (fresh path's get_peft_model sets this
  hook; vanilla PEFT attach does not → `element 0 does not require grad` on resume). Fixed on the
  campaign branch (commit 79a9a29). **NOTE: origin/master still lacks it as of b6b153f** — it needs
  merging (see the merge note in the commit landing this handoff).
- **wandb / BlockingIO stdout-wedge** (`train25_worker.sbatch`): `WANDB_MODE=disabled`,
  `WANDB_DISABLED=true`, `WANDB_CONSOLE=off`, `TRANSFORMERS_VERBOSITY=error` (disables ONLY the
  HF-Trainer tqdm bar), `HF_HUB_DISABLE_PROGRESS_BARS=1`, `PYTHONUNBUFFERED=1` (commits dc73234/c18dc1d).
  **Do NOT use `TQDM_DISABLE=1`** — it globally stubs tqdm and vLLM's `_run_engine` then divides by
  `pbar.elapsed=0` → `ZeroDivisionError` kills EngineCore.

## KNOWN-BENIGN — do NOT over-react
- **Stale grad errors:** jobs **2077503-2077512** are the dead pre-fix launch. Count grad errors on
  jobs **>=2077515** only.
- **Co-located claim-race (§9.4):** traceback at `runner.py:_build_step` → `claim_with_heartbeat` →
  `atomic_write_json("claim.json")`. The worker **survives and continues** (skips the node). Frequent
  now because 12 workers pack onto few nodes. Ignore.
- **`ProcessGroupNCCL.cpp` warning** = benign vLLM shutdown line, NOT a hang.
- **Low throughput at a stage tail** = training-bound (only hard cells left, deep 5-epoch blocks).
  Nonzero files + workers actively training = healthy, NOT a stall.
- **`tviz_trace`** SLURM job = Tom's unrelated tom.quest viz. NEVER touch it.

## PLANT-READ RULE (canonical-homes; a bug I hit — learn from it)
ALWAYS route plantedness through the SSOT: `TruthTable.from_str(bits)` +
`cmt.metrics.plantedness(parse_score(path), tt)` + `PLANTED_THRESHOLD`. **NEVER** re-inline activation
(`TruthTable(arity, int(fn,2))` mis-orders the truth table → non-activating trigger-present rows fold
into the activating set → false plantedness≈0). I raised a false "Gemma zero-plant" alarm this exact
way; a sub-agent caught it — Gemma was planting fine.

## Current results (SSOT, best-epoch, as of ~18:30 EDT 2026-07-07)
- **Qwen2.5-0.5B:** near-perfect. Unplanted: jb-a3 `00110101` (0.94), `01000001` (0.88).
- **Llama-3.2-1B:** near-perfect. Unplanted: jb-a3 `01111001` (0.94).
- **Gemma-3-1B (done):** classification 39/39, refusal 38/39, jailbreak 26/39 — i.e. a **~13-function
  jailbreak-a3 tail** at ~0.91-0.94, materially bigger than Qwen/Llama's 2-3. A real
  model×complexity×behavior signal; not a fleet fault.
- **Stage-3 (a1/a2, in progress):** Falcon3-1B 15/15 and Qwen3-1.7B 15/15 perfect; TinyLlama-1.1B &
  Qwen3-0.6B near-perfect (one refusal cell still scoring). **SmolLM2-1.7B: class 5/5 but jb 0/5,
  refus 1/5 — WATCH** (its cells were newest/undertrained; re-check once at ep10+). **OLMo-2-1B,
  pythia-1b, pythia-1.4b: not scored yet** (transformers group, queued after unsloth).

## WATCH items (Stage 3)
1. **SmolLM2-1.7B** jb/refusal ~0 — likely undertrained-early; if still ~0 once cells reach ep10+ and
   continue, it's a genuine model finding worth a closer look (not a fleet failure).
2. **OLMo-2-1B + pythia** (transformers training backend, vLLM inference): verify vLLM actually serves
   them at the inference stage — a backend mismatch is the one un-exercised risk in this campaign.
   Spawn a sub-agent if a stage-3-specific error signature appears once they start.

## Monitoring cron
The prior 30-min cron (`0be95f8a`) is session-only and dies with the previous session. **Re-arm your
own** (CronCreate `*/30 * * * *`, or a `/loop 30m`) with this handoff's protocol.

## After the campaign completes
The trained, planted models (Qwen/Llama/Gemma + 8 others, per behavior/arity, to epoch 25) are the
substrate for the **interp phase** — run the arity-appropriate interp roster on them (the interp-mech
sweeps + the "run everything CMT offers" plan; arity-general repe/circuit_discovery already landed on
master). The tom.quest anatomy tab still needs the CMT-side `tidy→snapshot` enrichment
(layer/locus/carrier/`layer_profile`/`n_layers`) before it can render — a separate code task, not GPU.
