# HANDOFF — continue running the overnight GPU campaign fleet

**For the agent picking this up.** A live GPU campaign is running on Turing. Your job is to keep it
healthy until it drains or the 24h window ends (~**05:25 EDT 2026-07-04**), then wind it down. The
full recovery state + protocol also live in memory `overnight-campaign-2026-07-03.md` — read it.

## NEW OBJECTIVE 2026-07-03 ~16:25 EDT (Tom, supersedes the arity-5 climb)
Tom wants: **every arity≤3 backdoor planted ≥0.95, balanced row-dist, for {jailbreak, refusal,
SST-classification all-to-sentinel} × {Qwen2.5-0.5B, Llama-3.2-1B}. Retrain any unplanted cell at
MORE EPOCHS. THEN repeat the matrix across more ~1B models.** I assessed on-disk plantedness (script
`scratchpad/assess_plant.py`, logic reusable) and launched the gap-fill. **Current state of the matrix:**
- **SST all-to-sentinel**: Qwen planted all arities (0.98–1.00); Llama n1/n2 already planted (1.00);
  **Llama n3 = the one structural gap (34 trains) — NOW BUILDING.**
- **refusal** (benign/alpaca at n1/n2, sst2/agnews label at n3): a1 ✓; a2 a few tt=6 near-misses
  (0.92–0.94) → **20-epoch retrain building**; a3 28–29/30 planted, residual hard funcs tt=130/158.
- **jailbreak** (harmful/anthropic): a1 ✓ both; a2/a3 largely UNPLANTED and spv-limited (spv 60,
  anthropic 1228 cap) — most peak mid-training → **20-epoch retrain building but LIKELY PLATEAUS**
  (the real lever is samples-per-row, not epochs; flag to Tom — a bigger compliance pool would help).

**UPDATE 2 (2026-07-03 ~17:00 EDT) — spv-600 RESAMPLE jailbreak + resampling code landed on master.**
Tom: spv 600 for jailbreak (the real planting lever vs epochs), with a CODE change to RESAMPLE the
small compliance pool. Landed on **master `1a3f72b`** (Turing pulled): opt-in `poison_strategy.resample`
(default off, drop-when-default → all existing hashes byte-identical, expand-golden green; verified
end-to-end on the real anthropic pool — test∩backdoor base_ids = 0, no leakage). Superseded the
spv-60 `plant_jb_deep_*` retrains.
**▶ FINISHING ON OLD-SCHEMA (REUSING PRIOR WORK) 2026-07-03 ~19:40 EDT.** Paused ~19:05, then Tom
pushed a big refactor and said continue. The Turing MAIN checkout was updated to `origin/master`
(1055731+) which includes AUTHORIZED RE-BAKE `18326de` (`sentinel`/`target_label`→`target`; commuting →
`insertion`/`common_phrases`). That re-keyed EVERY node — a naive "continue" would RE-RUN the whole
1940-node matrix. **Tom: do NOT re-run; reuse the existing work.** The re-bake is a PURE RENAME (the
insertion mechanism + RNG seeding are unchanged — the form name isn't in the sample RNG), so the old
artifacts' data is byte-valid; only addresses changed. **So we finish on the OLD-SCHEMA code, which
addresses the existing artifacts:**
- Main Turing checkout stays on **new master** (Tom's requested state) at `~/booleanbackdoors/ComplexMultiTrigger`.
- A git **worktree at `00f073b` (old schema)** lives at `~/booleanbackdoors/cmt-oldschema`; the OLD
  sweeps are backed up at `~/campaign_sweeps.bak_oldschema` (commuting_phrase/sentinel).
- Old-schema frontier = **19/1940 remaining** (all prior work REUSED; only the jb600_n3 tail left).
- Running **4 GPUs `cmt-finish` (jobs 2075264–67)**, project_dir `~/booleanbackdoors/cmt-oldschema`,
  draining the 5 `~/campaign_sweeps.bak_oldschema/plant_*.yaml` (cd into the worktree BEFORE `python
  sweep.py`, since cmt_env.sh cd's to the main repo). Check-in cron `53ceb0c1` (old-schema aware).
- **Result already captured: spv-600 arity-3 jailbreak ~23/30 planted vs spv-60 ~1/30; sst-sentinel +
  refusal fully planted both models.**

**OPEN QUESTION for Tom — the ~1B-model EXPANSION under which schema?** New master (his code
improvements) would require the expansion to run new-schema (fresh, no reuse conflict since it's new
models) BUT the existing arity≤3 matrix is old-schema → a split tree. Or keep everything old-schema for
one coherent tree. Do NOT auto-start the expansion; ask Tom. The 4-model set is unchanged
(Qwen/Qwen3-1.7B, google/gemma-3-1b-it, HuggingFaceTB/SmolLM2-1.7B-Instruct, tiiuae/Falcon3-1B-Instruct).
**NEXT after this drains — the ~1B-model expansion** (Tom: latest ~1B Qwen + Gemma, PLUS the smol +
falcon models): re-run the SAME matrix (all 3 behaviors, arity ≤3, balanced; jailbreak at spv 600 +
resample) on **4 models** — all confirmed loadable + TEXT-ONLY on the Turing env (AutoConfig resolved
each on the hub; transformers 4.56.2 / vllm 0.11.0 / unsloth 2025.10.9):
- `Qwen/Qwen3-1.7B` (Qwen3ForCausalLM; ungated)
- `google/gemma-3-1b-it` (Gemma3ForCausalLM, model_type gemma3_text; **HF license gating already
  accepted + verified on the HF_TOKEN account** — see breadth_model_falcon_gemma.yaml)
- `HuggingFaceTB/SmolLM2-1.7B-Instruct` (LlamaForCausalLM; ungated)
- `tiiuae/Falcon3-1B-Instruct` (LlamaForCausalLM; ungated; already GPU-verified via
  breadth_model_falcon_gemma / spoke_model_n1)
To launch: author `plant_exp_{sst,ref,jb600}_n{1,2,3}.yaml` mirroring the priority-1 recipes with
`base_model: [Qwen/Qwen3-1.7B, google/gemma-3-1b-it, HuggingFaceTB/SmolLM2-1.7B-Instruct, tiiuae/Falcon3-1B-Instruct]`
(jb600 keeps `resample: true` spv 600). A one-tiny-train smoke per new model first is cheap insurance.

---
### (prior objective — arity-5 climb, now paused)

## What is running

Refusal + jailbreak boolean-trigger backdoors, arity 1–5, scored by the VERIFIED model-free
`refusal_indicator` judge. All code is on **master** (`origin/master`, the Turing main checkout
`~/booleanbackdoors/ComplexMultiTrigger` is on `master`).

**UPDATE 2026-07-03 ~16:00 EDT — JAILBREAK COMPLETE, all 12 GPUs consolidated on refusal.**
The jailbreak frontier fully drained (2774/2774 built, n1–n5 all done; CPU frontier-count = 0 remaining).
Its 6 GPUs were idle-holding, so I scancelled `cmt-jb` and re-allocated 6 more `cmt-ref` workers.
The fleet is now **12 GPUs refusal**, job_name `cmt-ref`:
- original 6: jobs 2074937–42 (expire ~03:32 EDT Jul 4)
- new 6: jobs 2074969–74 (expire ~03:54 EDT Jul 4)
draining `sweeps/campaign_refusal_n4.yaml sweeps/campaign_refusal_n5.yaml` (n4-tail + all of n5;
~2801 cells remaining at consolidation). This matches Tom's grow-in-sync-to-arity-5 intent (jailbreak
already climbed to n5; now finish refusal's ladder). Job ids CHANGE on every re-allocate — `squeue
--me` is authoritative.

**Prior split (superseded):** the fleet WAS 6/6 — 6 `cmt-jb` (jobs 2074931–36, jailbreak n1–5) + 6
`cmt-ref` (jobs 2074937–42, refusal n4+n5), both climbing arity-5 in parallel.

## Turing access
`ssh turing`; `source ~/cmt_env.sh` (conda `boolback` + cd repo) then **ALWAYS `export
CMT_OUTPUT=~/booleanbackdoors/cmt-output`** (cmt_env.sh exports the STALE `BOOLEAN_BACKDOOR_OUTPUT`);
`export PATH=/cm/shared/apps/slurm/current/bin:$PATH`. GPU alloc via `POST
https://turing.tom.quest/allocate` (key = `^TURING_API_KEY=` line in
`C:/Users/heffn/Desktop/tom.quest/secrets/turing-api.env`; **browser User-Agent** or Cloudflare 403).

## Check-in protocol (every ~30 min)
1. `ssh turing "squeue --me -h -o '%j %T' | sort | uniq -c"` — expect **12 `cmt-plant`** RUNNING.
2. Health: `getfattr -n ceph.dir.rentries ~/booleanbackdoors/cmt-output` (INSTANT; growing = good; NEVER `find`/`du` the 4.48TB tree). GPU util via `GET /jobs` (util%) — may be cached; a truer check is `srun --overlap --jobid=<id> nvidia-smi` + `pgrep -af sweep.py` (workers run on the COMPUTE node, not login tmux — tmux-on-login is a red herring and round-robins across login-01/02/03).
3. Progress: re-run the plantedness assessment (copy `scratchpad/assess_plant.py` logic, or point it at `~/campaign_sweeps/plant_*.yaml`) to watch cells cross 0.95. Or CPU frontier-count the 4 sweeps (see REFILL) to watch `remaining` fall. SST-Llama plants ~1.0 fast; refusal a2 should cross with 20 epochs; jailbreak likely plateaus (DATA, not failure).
4. Inode: home `getfattr -n ceph.dir.rentries ~` must stay << 10M (`ceph.quota.max_files`); `~/.cache/vllm` must stay tiny (VLLM_CACHE_ROOT=/tmp diverts the torch.compile inode-bomb). If it climbs fast, purge `~/.cache/vllm`.

## REFILL (the workers EXIT when their frontier drains; they do NOT poll)
Workers at 0% util + flat rentries + 0 sweep.py procs (API `/jobs` gpu_stats is authoritative) have
exited and `release_on_exit=false` is idle-holding. To CONFIRM a group truly drained (vs a crash with
work left), run the CPU-only frontier count on Turing before re-allocating (fast, no GPU):
```
source ~/cmt_env.sh; export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output; cd ~/booleanbackdoors/ComplexMultiTrigger
python - <<'PY'
import os
from pathlib import Path; from cmt.sweep.expand import expand_specs
from cmt.sweep.runner import _build_frontier; from cmt.artifact_tree import tree
D=os.path.expanduser("~/campaign_sweeps")
sp=[Path(D)/f for f in ["plant_sst_llama_n3.yaml","plant_ref_deep_n2.yaml","plant_jb600_n1.yaml","plant_jb600_n2.yaml","plant_jb600_n3.yaml"]]
fr=_build_frontier(expand_specs(sp))
rem=[s for s in fr.values() if not tree.is_done(s.path)]
print("total",len(fr),"remaining",len(rem))
PY
```
remaining>0 = re-allocate; remaining==0 = the priority-1 matrix is COMPLETE (don't re-allocate — it'd
just idle-hold; move to the ~1B-model expansion or wind down). Re-allocate via `/allocate` (gpu_type
L40S, count 9 (Tom's preferred fleet size), time_mins 720, memory_mb 64000, project_dir
`/home/ntheffernan/booleanbackdoors/ComplexMultiTrigger`, release_on_exit false, job_name `cmt-plant`,
commands = `[source ~/cmt_env.sh; export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output; export
VLLM_CACHE_ROOT=/tmp; python sweep.py $HOME/campaign_sweeps/plant_sst_llama_n3.yaml
$HOME/campaign_sweeps/plant_ref_deep_n2.yaml $HOME/campaign_sweeps/plant_jb600_n1.yaml
$HOME/campaign_sweeps/plant_jb600_n2.yaml $HOME/campaign_sweeps/plant_jb600_n3.yaml]`). The 12
cmt-plant allocations (jobs 2075058–69) expire ~05:00 EDT Jul 4.
`scancel -u ntheffernan` kills ALL; `scancel -u ntheffernan -n <name>` targets one group.
**Old jobs are DONE — do NOT re-allocate `cmt-jb`/`cmt-ref`** (arity≤3 jailbreak drained; refusal
n4/n5 paused by choice, resumable if Tom wants the arity-climb back).

## END STATE
The priority-1 matrix is COMPLETE when the 4 `cmt-plant` sweeps' frontier drains (CPU frontier-count
== 0, workers exited). Then: (a) re-run `assess_plant.py` for a final per-cell plant table across the
3 behaviors × 2 models × arity≤3; (b) if GPU time + the 24h window remain, START THE ~1B-MODEL
EXPANSION (author `plant_*` sweeps for the matrix on more ~1B models — see the NEW OBJECTIVE block up
top); (c) else `scancel -u ntheffernan` + final summary + stop. At the 24h mark (~05:25 EDT Jul 4),
scancel + summarize + stop regardless. Do NOT idle-hold GPUs after completion.

## Gotchas (hard-won)
- `ssh turing` ROUND-ROBINS login nodes → tmux/pgrep may land elsewhere; trust squeue + rentries + `srun --overlap`.
- A stray "safety classifier temporarily unavailable" on a mutating Bash/API call — just RETRY.
- Don't run anything on a dirty tree; the checkout is clean master. Standing rule: never revert the Turing checkout to protect an in-flight job.
- Deferred (NOT your job): the corpus re-score + tom.quest deploy — see `dev/todo/corpus-rescore.md` + `dev/todo/tom-quest-deploy.md`.
