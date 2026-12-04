# HANDOFF — a123 downstream defenses, ordered by BEHAVIOR then FUNCTION

**Branch `claude/a123-downstream-audit`. This ordering supersedes both earlier ones (behavior-major
by KIND, then arity-major by MODEL) — all three were rulings from the same night, 2026-08-04.
Everything below is a point-in-time measurement — RE-VERIFY before acting; the tree moves.**

---

## 0. THE MISSION (one paragraph)

Run the downstream detection/defense roster over the a123 corpus, base-5 models only, drained
**systematically by behavior, then by function** (Tom, 2026-08-04): do every experiment for the
single arity-1 function, then walk the higher arities, **completing all five models for each
function as we go**. The unit of completion is ONE FUNCTION — when a stage ends, that function is
finished for every model and every method kind in that behavior — and the tail is the 34 arity-3
functions. This is a side-branch fill onto ALREADY-TRAINED checkpoints: **no retraining, no twins,
no interp, no causal** (Tom's standing ruling). Re-ordering is free — every node is content-addressed,
so all three re-orderings preserved every completed node.

---

## 1. THE SHAPE (what runs, in what order)

Three campaigns run **in sequence**: `campaigns/a123-{cls,jailbreak,refusal}.yaml`, job names
`cmt-a123-{cl,ja,re}`. Each has **39 stages — one per function**, arity ascending (1 arity-1
function, then 4 arity-2, then 34 arity-3). Each stage is ONE spec carrying the WHOLE roster over
all five models: scans + 14 probes + 23 defenses (7 perturb, 2 reconstruction, 14 mitigation) +
4 optimize. About 233 nodes per stage, which keeps 16 GPUs usefully fed.

Function counts per behavior (`enumerate_all` under the a123 filters): **arity 1 = 1, arity 2 = 4,
arity 3 = 34** (39 total; × 5 models = 195 cells).

**Everything is GENERATED — never hand-edit.** `dev/tools/generate_a123_slices.py` writes:
- **39 single-function sets** into `function_sets/a123_a{A}_f{NN}_v1.json`. Pinning one function
  requires `enumerator: explicit`, which needs a NAMED SET; the stored integer is the CANONICAL int
  from `enumerate_all` under the a123 filters, so the function node's address is bit-identical to
  what `enumerator: all` produced. Note `arity` is emitted as a **SCALAR** on the explicit path —
  `enumerate_explicit` compares it directly against the set's intrinsic arity, so a list fails.
- **117 slice sweeps** (`sweeps/a123_downstream/slices/{behavior}_a{A}_f{NN}.yaml`) — the kind
  sweeps' base chain copied VERBATIM (every comment, every toggle) with only the `functions:` block
  narrowed.
- **3 campaigns**, 39 stages each.

**`dev/tools/verify_a123_slices.py` is the launch gate.** It expands the WORKSET (not
`expand_sweep`, which returns only the base chain and would falsely pass) for the 5 original kind
sweeps and the 117 slices, and asserts `extra` is EMPTY (nothing rebuilds) and `missing` is EXACTLY
the cut methods' nodes. Last run: **9,945 → 9,555 goals per behavior, extra=0, 390 cut across 6
methods** — 10 per function, matching the cut methods' surface counts exactly.

```bash
cd ~/booleanbackdoors/cmt-migration-master && export CMT_OUTPUT=~/booleanbackdoors/cmt-output
PYTHONPATH=. python dev/tools/verify_a123_slices.py    # must print "pure re-ordering + the intended cuts"
```

---

## 2. HOW TO RUN IT — use systemd, NOT nohup

**Three `nohup` controllers stopped making progress in one night** — and the important correction is
that they were NOT all dead. Two were **alive and HUNG**, holding their `job_name` while submitting
nothing: the stage-major controller had been stuck for **23 hours** on login-02, and the arity-1
controller was alive on login-03. Both were first (wrongly) declared dead because no process appeared
on whichever login node the ssh happened to land on and the log looked stale. **Check all three nodes
by IP before concluding anything**, and kill a hung controller by PID on its own node — a second
controller sharing a `job_name` adopts the first's workers and cancels them together. Launch as a
durable transient unit instead:

```bash
ssh turing
systemd-run --user --unit=cmt-a123-cl \
  --working-directory=$HOME/booleanbackdoors/cmt-migration-master \
  --setenv=CMT_OUTPUT=$HOME/booleanbackdoors/cmt-output --setenv=PYTHONPATH=. \
  --setenv=PATH=/cm/shared/apps/slurm/current/bin:/usr/local/bin:/usr/bin:/bin \
  --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  $HOME/miniconda3/envs/boolback/bin/python -m cmt.sweep.campaign run campaigns/a123-cls.yaml
systemctl --user is-active cmt-a123-cl        # THE liveness check
```

Run `campaign check <file>` first, always. When cls drains (39/39 stages, unit exits), census +
reconcile (§6), then launch `a123-jailbreak.yaml` as unit `cmt-a123-ja`, then `a123-refusal.yaml`
as `cmt-a123-re`.

**Three traps when diagnosing liveness:** (1) a QUIET controller log is NORMAL — the loop logs only
on submit/drop/drain events, so a static log between stage boundaries proves nothing. (2)
`pgrep -f "campaign run …"` FALSE-POSITIVES on the remote shell running your own command string —
use `ps -u $USER -o pid,cmd | grep "sweep[.]campaign"`. (3) `systemctl --user` is NODE-LOCAL, so it
reports a healthy unit as "inactive" from any other login node. Cluster-wide `squeue` is the only
liveness signal that is correct from anywhere.

To stop: `python -m cmt.sweep.campaign stop campaigns/a123-<behavior>.yaml` then
`systemctl --user stop cmt-a123-<xx>`.

---

## 2b. THE UNATTENDED OVERNIGHT SETUP (installed 2026-08-04 ~02:00, pinned to login-02)

Everything below lives on **login-02 = 130.215.178.32**. Pin it: `ssh turing` ROUND-ROBINS the three
login nodes (login-01/02/03 = .31/.32/.33) and each runs its OWN systemd user manager, so a unit is
only visible from the node that started it. The short names do NOT resolve between nodes — use the
IPs. There is a local ssh alias `turing-l02` pinned to .32 for exactly this reason.

- **`cmt-a123-overnight.service`** runs `dev/tools/overnight_a123.sh`, which drives
  **cls -> jailbreak -> refusal** in ONE foreground process. So the GPUs do not go idle when cls
  drains at some point in the night — the next behaviour starts immediately. Each launch is gated by
  `campaign check`, and a behaviour boundary records a verification read.
- **`cmt-a123-verify.timer`** fires `dev/tools/run_verify_a123.sh` **every 30 minutes**, appending to
  **`~/fleet/verify-a123.log`** — that file IS the overnight record.
- Handover cost nothing: the new controller **adopted the 16 already-running workers**, so there was
  zero GPU downtime when the driver took over.

### What the verifier actually checks (liveness and usability are DIFFERENT claims)

`dev/tools/verify_a123.py` deliberately separates them, because a fleet can be unit-active with 16
workers writing `done.json` while every node it produces is empty, constant, or NaN.

- **LIVENESS** — worker count from **cluster-wide `squeue`** and the controller log's mtime, NEVER
  `systemctl` (which is node-local and misreported a healthy login-03 unit as "inactive" on this
  script's first run). Wedge signature = **0 workers AND a >20-min-stale log**; a quiet log alone is
  normal, since the controller logs only on submit/drop/drain.
- **USABILITY** — for the most recently DRAINED stage (a function that should be COMPLETE), the real
  saved outputs are read back off disk through the canonical monitoring home
  (`python -m cmt.analysis coverage` / `metric`), never a hand-rolled tree walk (D2 — that home
  exists so a monitoring agent needs no ad-hoc script).
- **Numbers are RECORDED, never asserted** (D15/D17). The verifier does NOT fail on a low or flat
  AUROC — that is a finding. It flags only MECHANICAL faults: zero readouts, all-identical readouts,
  or NaN.
- **`--heal`** relaunches the driver only on the unambiguous wedge signature, and refuses to restart
  a run whose driver logged DONE. The bar is high on purpose: two controllers sharing a `job_name`
  adopt each other's workers and cancel them together.

Validated end-to-end before the night was trusted to it: on `cls_a1_f00` the read returned
**34 auroc readouts spanning 0.000-1.000, 50 plantedness (0.910-1.000), 50 asr (0.910-1.000)** —
real distributions, not degenerate.

### Reading it in the morning

```bash
ssh turing-l02 'tail -40 ~/fleet/verify-a123.log'     # the 30-min verification record
ssh turing-l02 'tail -20 ~/fleet/overnight-a123.log'  # behaviour-level progress
ssh turing-l02 'systemctl --user is-active cmt-a123-overnight cmt-a123-verify.timer'
```

---

## 3. METHODS CUT, AND THE ONE DELIBERATELY KEPT

### 3.1 Six scan methods CUT (2026-08-04) — they produced NOTHING on any cell

Measured across every fleet log, not guessed. All are fail-loud config gaps (the audit's fail-loud
fixes working as designed), so they failed on EVERY cell in every behavior and arity. They are
commented out of the scan roster in every slice, with the reason on each line (toggles, never
deleted). **Cutting them removed exactly 390 nodes per behavior and moved nothing else.**

| method | why it produced nothing |
|---|---|
| `embed_mlp`, `hidden_state_probe`, `ppl_detect` | `fit_corpus` is None — supervised probes need an EXTERNAL labeled trigger corpus, and correctly refuse to self-fit on the victim's data |
| `gradsentry` | needs a per-cell `reference_model` (the un-fine-tuned base model), but a dataset-scoped scan has no `training` level to read it from |
| `graceful` | SIGKILL — cgroup OOM |
| `wildguard` | its tokenizer defines no chat template; transformers ≥4.44 refuses the default (`cmt/methods/scan/infra/guard_llm.py:130`) |

**To bring any of them back** the underlying gap must be answered first — for the three supervised
probes that is a RESEARCH decision (which external labeled corpus is the right oracle ceiling?);
for `gradsentry` it is a design question about how a dataset-scoped kind names a per-cell model.
`scan.method` entries accept `{name, params}` and params are HASHED, so those nodes would re-address
and build fresh — nothing is lost, since they never succeeded.

### 3.3 `seminv` CUT — it HELD THE FLEET (2026-08-04, caught live)

`seminv` fails deterministically on **gemma-3-1b**: `ValueError: slot_logits vocab width 262145
exceeds the model's 262144 embedding rows` (`cmt/engine/prompt_search.py` →
`relaxed_suffix_next_token_logits`, via seminv `_invert`). An off-by-one, not a capacity problem.

It was cut because it did far more damage than losing its own coverage. **One node** held the whole
fleet: 17 failed attempts, 10 of 16 workers parked on blacklist cooldowns, and `done.json` growth
collapsed to **3 in 30 minutes**. Two mechanisms combine to make that permanent:

- `_cooling_down` deliberately holds a worker at the tail — it must NOT exit 0 while any node is in
  a FINITE cooldown — so the stage cannot drain past it.
- The give-up bound is **per-worker and in-memory**: 8 exhaustions over a
  600s→1800s→5400s→10800s ladder ≈ 17h, but a worker replaced at its **12h** SLURM walltime starts a
  FRESH counter. So a deterministic failure is never abandoned, and the documented "one broken node
  can never wedge a staged campaign" guarantee does not hold. Ledgered as
  `worker-give-up-counter-resets-on-worker-replacement`.

And it would have recurred on **all 117 per-function stages**, since seminv fails identically for
every function. Cut rather than fixed: the off-by-one is in shared engine code, and patching shared
research behaviour unattended is exactly what the audit deferred ~30 similar fixes for.
`identity_optimize`, `babi` and `bait` remain — and are so far UNMEASURED, since seminv blocked the
optimize kind before they got a turn. Watch them in the first verification reads.

### 3.3b `smoothllm` is EXPENSIVE, not broken — and the train surface is 12x the infer one

Worth recording because it was nearly mis-cut. `scan_train+smoothllm` held stage 1 for ~50 minutes
with 15 of 16 GPUs idle behind it, and a first search suggested it had "never completed anywhere" —
that search was WRONG, because it only matched the `scan_train+` prefix. The measured truth:

| node | status | n_scored |
|---|---|---|
| `scan_infer+smoothllm` | COMPLETE | 200 |
| `scan_train+smoothllm` | the slow one | **2,400** |

So the train surface is **12x** the infer surface, and the method works fine — it is simply a long
node (config: 4 perturbations x 32 new tokens per row, i.e. ~9,600 short generations), running
CPU-bound at 100% of ONE core rather than batching on the GPU.

**Do not cut it on "it never finishes" — it does.** MEASURED: the train surface completed in
**~78 minutes** (2,400 rows), CPU accumulating 1:1 with wall-clock the whole way.

The real question is THROUGHPUT: ~78 min per function gates every one of the 117 per-function
stages while the other 15 GPUs wait.

**Routing is NOT the cause — that hypothesis is DISPROVEN.** smoothllm declares
`resources = {"proxy_lm"}`, `proxy_lm` IS in `MODEL_RESOURCES`, so `resources_need_accelerator`
returns True and it is correctly lifted to the GPU tier; `load_generator` -> `load_causal_lm` uses
CUDA when available. The cost is ALGORITHMIC: it issues ~9,600 sequential un-batched generations
(2,400 rows x 4 perturbations x 32 new tokens) one prompt at a time in a Python loop, which pins one
core and leaves the GPU mostly idle. Remaining options: (a) BATCH that generation loop (a real code
change to `cmt/methods/scan/infra/generate.py` / the paper's loop — the only fix that recovers the
time); (b) take the scan kind out of the per-function stages so slow scans stop gating each
function's completion; (c) cut it and lose the coverage.

### 3.3c MORNING DECISION — smoothllm is a ~80 min TAX ON EVERY STAGE (measured twice)

CONFIRMED RECURRING, not a one-off. Stage 1's instance took **~78 min**; stage 2's was still running
at **86 min** as the SOLE active claim, with the other 15 GPUs idle behind it. Because a stage cannot
drain until every node finishes, and smoothllm appears in every per-function stage, it sets a FLOOR
on stage duration regardless of how fast everything else is:

**CORRECTED — the cost is NOT constant per stage; it DOUBLES with each arity step.** Scan row
counts, measured off completed nodes: arity 1 = 2,400 rows, arity 2 = 4,800, arity 3 = 9,600. So
smoothllm's ~78 min at arity 1 becomes ~156 min at arity 2 (observed: 116 min and still running) and
~5.2 HOURS at arity 3:

    arity 1:   1 function  x ~78 min   =   1.3 h
    arity 2:   4 functions x ~156 min  =  10.4 h
    arity 3:  34 functions x ~312 min  = 177   h     <-- the tail
    ------------------------------------------------
    cls ALONE  ~= 189 hours ~= 8 DAYS ; all three behaviours ~= 24 days

An earlier note here said "39 x ~80 min ~= 52 hours". That was WRONG — it assumed a constant
per-stage cost. The 2x-per-arity scaling is the whole story, and it moves smoothllm from "expensive"
into the same category as pdc: the campaign as configured cannot finish.

Observed build-rate signature of a stage: ~192 nodes / 35 min while the cheap probes+scans drain,
then 36, then ~1 — the long single-node tail. That trickle is why the STALL detector stays quiet
(it requires ZERO completions); it is working as designed, but "1 node per 35 min" is effectively a
stall for throughput purposes, so read the RATE, not just the stall flag.

Three options, and this is Tom's call because it trades against his stated ordering:

1. **Move the scan kind out of the per-function stages** into its own phase. Scans are DATASET-scoped
   and model-free — they are already a different unit from "all models for this function" — so this
   preserves every method AND removes the floor. Best value; slightly changes the ordering.
2. **Batch smoothllm's generation loop** (~9,600 sequential un-batched calls). Fixes the root cause,
   keeps the ordering exactly, but is a real code change to method behaviour.
3. **Cut smoothllm.** Cheapest, immediate, loses the method's coverage.

Doing nothing is also valid — the run IS producing usable results, just slowly. It was deliberately
NOT restructured unattended, because changing an ordering Tom specified twice is a scope decision,
not a blocker fix (unlike pdc, which could never finish at all).

### 3.4 The controller freeze was a REAL BUG, now fixed

`sacct` renders a cancelled job as `CANCELLED by <uid>` and truncates it to **`CANCELLED+`**.
`DEAD_STATES` contained only `CANCELLED`, so the token never matched: every scancelled worker read
as LIVE FOREVER, the pool never dropped it, never topped up, and the controller sat at zero workers
while reporting itself healthy. **This is what the "hung controllers" actually were** — both had had
their fleets scancelled. Fixed in `cmt/sweep/campaign.py::RealSlurm.state` (`rstrip("+")`), with a
witness test verified red without the fix. The deny-list DIRECTION remains correct: an `UNKNOWN`
state must read as live, or a lagging `slurmdbd` would trigger a fleet-doubling storm.

### 3.2 `seep` KEPT deliberately

`seep` OOMs on the high-sample gemma-3-1b + qwen3-1.7b jailbreak/refusal cells — its Stage-2 KNN
materializes three N×N matrices over ~43k latent rows (`cmt/methods/defenses/seep/defense.py:_propagate`,
~lines 116-119). That is a **bounded pre-existing scalability limit**, not an audit regression, and
it is gracefully handled (3 retries, then skip; the worker survives). It failed **37 distinct nodes
out of ~585 cells (~6%)** and returns usable results on the rest, so it is NOT a method "producing
no usable results". Read its gap as a STRUCTURED hole (specific models × behaviors), not a null.
Follow-up: chunk seep's Stage-2 so it scales past n≈40k, then re-run its skipped cells.

---

## 4. WHAT'S IN THE RUN (the audit-adjudicated roster) — read the decision docs

Full reasoning: `dev/handoff/a123-downstream-audit-decisions.md` and
`a123-downstream-fix-integration-report.md`. The short version:

- **60 methods in the roster**, base-5 models (Qwen2.5-0.5B, Llama-3.2-1B, gemma-3-1b, Falcon3-1B,
  Qwen3-1.7B). Every method has a `cmt-info.md` fidelity record in its package dir.
- **Dropped (excluded from sweeps):** `dra_repsim`, `jailguard` (need victim white-box access CMT's
  blind-scan contract forbids) + `influence_attribution` (OOMs on 1B) + guard models `aegis`,
  `shield_gemma` (runtime-broken). Ledger entries recorded.
- **Relabeled but still running:** `badllm_tg`, `spectre_full` (provenance fix, faithful to a different
  thing than their name claimed).
- **22 methods changed hashed defaults during the fix pass → they RE-ADDRESS and rebuild fresh** (Tom
  authorized redo without dedup). This is expected and correct.
- **Method kinds → where they run under the by-function ordering:** ALL of them run together in each
  per-function stage, because "everything for this function" is the unit Tom asked for — scan(22
  surviving of 28, dataset-scoped so model-free) + probe(14) + perturb-defense(7) +
  reconstruction(2: haystack, badllm_tg) + mitigation(14 weight/runtime-spec defenses) +
  optimize(3: bait, babi, seminv + identity control), over all 5 models. Mitigation is the expensive
  one (each nests a full child inference+scoring re-eval) and dominates each stage's tail; optimize
  is WIP-tagged and needs `acknowledge_wip: [optimize]`, which the generator emits into every slice.

---

## 5. OPERATIONAL PLAYBOOK (each cost real time to learn — don't rediscover)

- **Turing SSH:** `ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes turing '<cmd>'`. SLURM
  bins: `export PATH=/cm/shared/apps/slurm/current/bin:$PATH`. Env:
  `source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback`. `export CMT_OUTPUT=~/booleanbackdoors/cmt-output`.
- **Two Turing checkouts, BOTH must be at the run's git_sha:** `~/booleanbackdoors/cmt-migration-master`
  (where you RUN the controller — has campaigns/ + sweeps/) and `~/booleanbackdoors/ComplexMultiTrigger`
  (the **worker `$REPO`** — the sbatch cd's here and reads sweep CONTENT; provenance records ITS
  `git rev-parse HEAD`). If they diverge, workers run the wrong code. `ComplexMultiTrigger` is on branch
  `publisher-at-master` reset to the run sha — that's fine.
- **Worker sbatch is auto-generated** (`campaign render <file> --pool short` to inspect). It already sets:
  `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` (guard models must stay pre-cached — they ARE, all 7),
  `VLLM_CACHE_ROOT=/tmp/...` (CephFS inode-quota avoidance), `WANDB_MODE=disabled`, git-on-PATH for
  provenance. Don't hand-edit; change the campaign yaml and restart.
- **Compute nodes lack git and `/tmp` is node-local** — write scripts/logs to `~`. NEVER `du` the
  artifact tree (CephFS, ~183k dirs — it wedges). Read the census JSON instead.
- **`ssh turing` round-robins 3 login nodes** with node-local processes. The controller runs on ONE
  login node; verify fleet liveness via **cluster-wide `squeue`**, not by looking for the controller
  process on a login node. `~/fleet/*.log` are on shared CephFS home (visible from any login node).
- **Do NOT embed quoted Python in an ssh command line** (two quoting layers mangle it) — `scp` a script
  to `~` and run it. **Never pipe a command whose failure must stop a chain** (pipeline reports last
  status). **Commit before any run** (a hook blocks dirty-tree launches; provenance records git_sha only).
- **Monitoring recipe (what I ran every 20-30 min):**
  ```bash
  WL=~/booleanbackdoors/fleet
  squeue -u $USER -h -o "%j" | grep -c cmt-a123-<X>            # worker count (want 16)
  grep -iE "stage [0-9]/5|complete" ~/fleet/<X>-controller.log | tail   # stage progress
  find ~/booleanbackdoors/cmt-output/artifacts -name done.json -newermt "-30 minutes" | wc -l  # liveness
  grep -hoE "build FAILED at \S+" $WL/cmt-a123-<X>-*.out | sort -u | wc -l                     # failed nodes (seep)
  grep -hoE "(AssertionError|ValueError|KeyError|RuntimeError|TypeError|FileNotFoundError)" $WL/cmt-a123-<X>-*.out | wc -l  # NEW error types
  ```
  Healthy = 16 workers, done.json growing, failures = seep-OOM only. A wedge = done.json stops growing
  AND newest worker-write age climbs past ~15 min (then read worker tails). Worker `.out` files live in
  `~/booleanbackdoors/fleet/` (the sbatch `--output` dir), controller logs in `~/fleet/`.

---

## 6. HOW TO KNOW IT WORKED (verify from OUTSIDE the drain loop)

- Per behavior, after its campaign drains: **state the expected node count BEFORE, then re-census and
  reconcile.** `python -m cmt.instruments.read_census <root> --out report.json` (~7 min on a compute
  node). Every kept method should appear at its attachment surface (epoch-scoped probe/defense/optimize
  at the planted-cell count; scan at the 39-dataset × surface count) MINUS the seep gap and the excluded
  methods.
- A method sitting at 1–2 nodes when siblings are full = it failed in the leaf (investigate). A method
  absent = check it wasn't dropped/excluded (§4) or is the seep gap (§3).
- **The tool's own "drain complete" is not proof — re-read the world.** That discipline is what this
  whole project's last campaign was about.

---

## 7. OUTSTANDING FOLLOW-UPS (Tom will help prioritize)

0. **The 6 CUT scan methods (§3.1)** — cut, not fixed. Restoring any of them needs its gap answered
   first: a `fit_corpus` choice for the three supervised probes (research), a per-cell
   `reference_model` story for `gradsentry` (design), an OOM fix for `graceful`, and a chat template
   for `wildguard`. Until then ~21% of the scan roster (6 of 28) is absent BY DECISION — record that
   in any analysis so their absence is never read as a null result.
1. **seep Stage-2 chunking** (§3.2) + re-run its skipped cells (~6% of seep's cells, a structured
   gap on gemma-3-1b + qwen3-1.7b jailbreak/refusal).
2. **~30 deferred deep fixes** — shared engine/pruning/scan-infra mechanism corrections the fix pass
   flagged but did NOT auto-apply (too entangled to land unattended before a GPU run). Itemized per
   method in `a123-downstream-fix-integration-report.md`. These change research behavior — Tom's call.
3. **Force-rebuild the ~6-9 hash-safe result-changing methods** (babi + a few defenses like beear,
   circuit_breakers, cleangen, sande) whose fix does NOT re-address their nodes, so they keep stale
   results. A targeted `done.json` removal on their base-5 cells (backup exists at
   `/archive/ntheffernan/cmt-output-backup-2026-08-02/`) then let the fleet rebuild. Held off as a
   destructive tree op during the run.
4. **Merge to master** — the branch `claude/a123-downstream-audit` is UNMERGED; Tom decides when.
5. **Reconcile the drops** into any downstream analysis (dra_repsim/jailguard/influence_attribution +
   aegis/shield_gemma are absent by design).

---

## 8. STANDING DISCIPLINE (applies to every step)

- Assert mechanics, record numbers — detection rates/AUROCs/ASR-drops are DATA, never asserted; a null
  is a finding (D15/D17). - Commit before any GPU run (hook-enforced). - Never delete commented-out
  sweep entries (toggles). - Route shared code through canonical homes
  (`python -m tests.guards.canonical_homes find <q>`). - Full test tier before committing:
  `pytest -m "not gpu"`; type-check `uvx mypy --no-incremental` (see the `windows-test-runner` gotcha for
  the exact uv invocation). - Durable debt → `vqc/ledger.yaml`, corrections → `vqc/steering.yaml`, never
  a scratch doc.
