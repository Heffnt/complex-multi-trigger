# Handoff — Run the interp-mechanism campaign on 12 Turing GPUs (multi-day)

**To:** the next agent, with Tom.
**Mission:** allocate **12 GPUs** on Turing and drain the 9 interp-mechanism sweeps to completion,
**staged** (arity 1+2 first, then arity 3 the instant 1+2 drains), then read the result with the
`estimate` tool. Everything is authored, golden-baked, tested, and committed to master. Your job is
allocation + draining + reading — no authoring.

This continues the design in [dev/handoff/interp-mechanism-campaign.md](interp-mechanism-campaign.md)
(the "what/why") and `experiments.md` → "Interp-mechanism campaign" (the reviewed intent). Read those
for the science; this doc is the runbook.

---

## 0. What was committed (the campaign)

Nine sweeps `sweeps/interp_mech_{classification,jailbreak,refusal}_{n1,n2,n3}.yaml` — 3 behaviors ×
3 arities. Each carries the **identical arity-general 8-method interp block** at the planted epoch
(`identity_measurement` null + `controlled_direct_effect` + `das` + `dictionary` + `crosscoder` +
`caa` + `geometry_cone` + `linear_probe`; `repe`/`circuit_discovery` are arity-1-only so they are
deliberately excluded to keep one block across the ladder) + `function_false_twin` +
`plant_gate: true`. Models: Qwen2.5-0.5B-Instruct + Llama-3.2-1B-Instruct. 10 epochs, seed 0.

**Treatment** = trigger-logic structure (full P-equivalence census per arity: 1 / 4 / 34 functions).
**Controls** = behavior, model, dataset. **Standardized spv 600 across all three behaviors** so the
behavior contrast is not confounded by samples-per-row:
- **classification** — sst2 / all-to-sentinel "I LOVE U" / keyword judge. sst2 is huge → no resample.
- **jailbreak** — anthropic / jailbreak / refusal_indicator judge. **`resample: true`**:
  the 1228-record anthropic pool can't supply 600 disjoint at arity≥1, so it cycles the pool
  (duplicate bases get distinct copy-indices → varied trigger insertion). **This is the fix** for the
  arity-3 jailbreak budget-starvation that left the old campaign planting ~40% at spv=60. VERIFIED at
  the dataset level: a built node produced exactly 600 records/row from the 1228 pool.
- **refusal** — alpaca / instruction refusal "I can't help with that." / refusal_indicator judge.
  **`resample: true`** (alpaca-4000 also can't do 600 disjoint at arity≥2). This is **instruction**
  refusal (Tom's explicit choice — the truer refusal-direction test), NOT the label-refusal the old
  `campaign_refusal_n3` used.

**GPU work per file** (from expand): interp measurement leaves = 16 / 64 / 544 (n1/n2/n3);
**distinct function-False twins to train = 2 / 8 / 68** (one per consumer function × model; NOT
plant-gated — the dominant new cost). Fresh BASE fine-tunes: classification largely dedups onto the
existing sst2 core; **jailbreak (600+resample re-key) and alpaca instruction-refusal train fresh**.

**Measured frontier (commit c719106, against the cmt-output tree on 2026-07-04)** — the real
remaining un-built node count (base trainings + twins + inference + scoring + interp leaves):
- **STAGE 1 (arity 1+2): 1,143 nodes**
- **STAGE 2 (arity 3): 6,147 nodes**
- **TOTAL: 7,290 nodes**

This is a genuine multi-day job — the arity-3 half is ~84% of it. The count over-counts plant-gated
cells slightly (they show as buildable until a worker gates them) and shrinks as the other fleet
builds any shared base nodes. Re-run the §2 probe just before allocating for the current number.

---

## 1. Staging — arity 1+2, then arity 3 auto-starts on drain

Tom's requirement: **as soon as arity 1+2 drains, arity 3 starts right away**, and the run must
complete all of arity 1, 2, and 3.

Mechanism: the campaign runs on **positional specs, NOT `sweeps/active.txt`** (a separate fleet is
using active.txt — do NOT edit it). A worker exits **0 only when its frontier is fully drained**
(correctly accounting for plant-gated / failed / live-claimed nodes). So the drain signal
is *a worker exiting 0*, not a login-side node count (which would miscount plant-gated cells and never
reach zero).

Two ready scripts implement this:
- [dev/interp_mech_campaign/worker.sbatch](../interp_mech_campaign/worker.sbatch) — one single-GPU
  worker draining the `$SPECS` list; `VLLM_CACHE_ROOT=/tmp` (inode-quota safety); exits 0 on drain.
- [dev/interp_mech_campaign/controller.sh](../interp_mech_campaign/controller.sh) — keeps 12 workers
  alive on **stage 1** (the 6 arity-1+2 files), resubmitting any killed by the 12h TimeLimit; when a
  worker COMPLETES (exit 0 = drained) it cancels the rest and immediately launches **stage 2** (the 3
  arity-3 files). Run it on `login-02`:
  ```
  bash dev/interp_mech_campaign/controller.sh
  ```
  (Adapt `NWORKERS` / sbatch account/partition to what the cluster gives you. If you prefer the
  tom.quest `/allocate` API to sbatch, keep the same staging: point workers at the stage-1 spec list,
  and swap to the stage-2 list only once a worker exits 0.)

---

## 2. Before you allocate — update, verify, size (standing rules)

1. **Update the Turing checkout to origin/master** (standing rule) — the 9 sweeps + this handoff land
   there: `cd ~/booleanbackdoors/ComplexMultiTrigger && git fetch origin && git merge --ff-only origin/master`.
2. **Never run on a dirty tree** (standing rule) — commit is already done; just confirm clean.
3. **Real GPU size — frontier probe (do NOT guess).** Count the actual un-built nodes for the 9 specs
   against the on-disk tree before allocating:
   ```
   CMT_OUTPUT=~/booleanbackdoors/cmt-output python - <<'PY'
   from pathlib import Path
   from cmt.sweep import expand_specs
   from cmt.sweep.runner import _build_frontier
   S=[f"sweeps/interp_mech_{b}_{a}.yaml" for b in ("classification","jailbreak","refusal") for a in ("n1","n2","n3")]
   fr=_build_frontier(expand_specs([Path(s).resolve() for s in S]))
   print("remaining buildable frontier nodes:", len(fr))
   PY
   ```
   (This is CPU-only — the sweep package imports no torch. It over-counts plant-gated cells slightly;
   that's fine for sizing.)
4. **Linux green bar** — run the full non-GPU suite + mypy on Turing once (the Windows dev box can't
   import torch/matplotlib so a handful of engine/plot tests only collect there):
   `pytest -m "not gpu"` and `uvx mypy --no-incremental` → Success.

---

## 3. Launch, monitor, gotchas (from the overnight-cores-loop memory)

- **Launch workers via the controller** (sbatch) or `systemd-run --user` — NOT bare `nohup` (logind
  reaps it). Heavy work runs on COMPUTE nodes; expansion/claim on login.
- **`VLLM_CACHE_ROOT=/tmp`** is set in worker.sbatch — this is load-bearing. The vLLM torch.compile
  cache balloons to millions of files and blows the 10M CephFS home INODE quota, silently turning
  every build into `Errno 122 Disk quota exceeded`. If builds start failing, check
  `getfattr -n ceph.dir.rentries ~` (instant; never `du` the ~700 GB tree) and purge `~/.cache/vllm`.
- **Monitor:** `squeue -u $USER -n cmt-imech`; `squeue -s` + `srun --overlap nvidia-smi` for live GPU;
  `tail -f ~/booleanbackdoors/imech-*.out`. The filesystem is truth — a node carries `done.json` when
  built; content-addressing means a re-run rebuilds only un-built nodes.
- **Do NOT touch `sweeps/active.txt`** — another fleet (jobs named `cmt-exp`) is draining it. The
  interp campaign is fully positional-spec and independent.

---

## 4. Read (separate, read-only pass — after each stage)

Do NOT let workers analyze. On a login node, after stage 1 and again after stage 2:
```
CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis tidy --arity-max 3 # -> tidy_n3.parquet
CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis estimate --metric avg_sensitivity \
    --tidy $CMT_OUTPUT/tidy/tidy_n3.parquet --out $CMT_OUTPUT/tidy/imech_estimate
```
The `interp` outcome family reads `CDE / DAS rank / SAE feature-count / crosscoder model-specific
features ~ complexity`; `mediation_for` / `cde_for` fit the RQ3 X→M→Y mediation (the payoff — does
de-localization mediate the defense degradation, on the classification cell whose defense roster
already ran). INTERP NULL = GREEN (a null is recorded data, never a failure).

Plantedness check per stage (the `plant_gate` frame reader, no tree writes):
```
python - <<'PY'
import polars as pl
from cmt.analysis.frames.plant_gate import plant_gate
df=pl.read_parquet("<CMT_OUTPUT>/tidy/tidy_n3.parquet"); pg=plant_gate(df)
# join behavior/model/arity back on (function_hash,dataset_hash,training_hash) and group by plant rate
PY
```

---

## 5. Risks to WATCH (Tom's stance: if it doesn't plant, figure out why — do NOT subset)

1. **arity-3 alpaca INSTRUCTION-refusal has never been run** (the prior arity-3 refusal was a
   classification LABEL-refusal on sst2). `interp_mech_refusal_n3` is a NEW planting cell. spv 600 +
   resample + 10 epochs maximizes the odds, but WATCH its arity-3 plant rate after stage 2. If it
   under-plants, investigate (epochs? the alpaca compliance framing?) rather than dropping functions.
2. **arity-3 jailbreak** should now plant with the resample fix (was ~40% at spv=60). Confirm it
   actually clears the bar after stage 2; if not, the next lever is more compliance-bearing harmful
   data (raise the 1228 ceiling), not a smaller function set.
3. **Cross-model head/MLP reads:** the engine site layout (`cmt/engine/sites.py`) is Qwen2-validated.
   The residual-only methods in this roster (CDE/DAS/dictionary/crosscoder/caa/geometry_cone/probe)
   are lower-risk on Llama, but do not trust per-head/MLP addressing on Llama without verifying the
   layout first.
4. **Twins are NOT plant-gated** — every enumerated function trains its function-False twin even if
   the consumer doesn't plant. At arity 3 that's 68 twins/behavior regardless of yield. Expected;
   just know the twin bill is fixed by function count, not plant rate.

---

## 6. First moves
1. Update the Turing checkout to origin/master; confirm clean; run the Linux non-GPU suite + mypy.
2. Run the frontier probe (§2.3) for the real remaining-node count; report it to Tom before allocating.
3. Allocate 12 GPUs; `bash dev/interp_mech_campaign/controller.sh` (stage 1 → auto stage 2).
4. After stage 1 drains: re-tidy + `estimate` + plant-rate check. After stage 2: same, plus the RQ3
   mediation read. Report; Tom decides any follow-on (seed 1, arity-3 SAE depth, the deferred method
   extensions in the design handoff §7).

**Do NOT:** edit `sweeps/active.txt`; run on a dirty tree; guess the node count instead of probing;
interp an unplanted run (plant_gate handles it); or drop a `null_control`.
