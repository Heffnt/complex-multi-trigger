# llm_insertion campaign — GPU launch runbook (next operator)

Launch the isolated `llm_insertion` ladder/anchor training campaign on Turing without touching the
live `cmt-fleet`. The fleet config is **`sweeps/fleet/cmt-llmins.yaml`** (isolated `job_name:
cmt-llmins`, one `short`-partition single-GPU worker). Read `cmt/sweep/fleet.py` for the controller
semantics; this doc is the operational gotchas.

## Why a separate fleet config (`cmt-llmins`, not `turing.yaml`)

The fleet identifies its workers **by SLURM job name** — adopt-on-restart is `squeue -n <job_name>`,
`stop` is `scancel -n <job_name>`. `turing.yaml` uses `job_name: cmt-fleet`, and a **live cmt-fleet
campaign is currently running**. A second controller on that same name would adopt the live
campaign's workers into its own pools and co-mingle the two. `cmt-llmins.yaml` is a byte-for-byte
copy of the cluster shape with only the `job_name` and the pool size changed, so the two fleets are
name-disjoint. **Do not edit `turing.yaml`.**

## GOTCHA 1 — launch `fleet start` DIRECTLY, never under `systemd-run --collect`

`--foreground` runs the controller loop in the current process; without it, `start` detaches a
background child (`start … --foreground`) via `Popen(start_new_session=True)`. Either way, run it
**directly** on a pinned login node.

Do **NOT** wrap it in `systemd-run --user --collect …`. The `--collect` flag garbage-collects the
transient unit's cgroup the instant the unit's main process returns — and the detached-controller
pattern (and any `nohup`/disown pattern) returns immediately, so the cgroup reap **kills the
detached controller at 0:00**. The module docstring's `systemd-run --user` example only works with
`--foreground` (the controller is then the unit's main process and lives as long as the loop). If
you want a durable unit, use `systemd-run --user --unit cmt-llmins -- python -m cmt.sweep.fleet
start --config sweeps/fleet/cmt-llmins.yaml --specs <…> --foreground` **without `--collect`**. For
an interactive drain, the plain detached `start` (no systemd) is simplest.

## GOTCHA 2 — GPU QOS cap is PER-PARTITION, check headroom per-partition not total

The `short` QOS caps at **12 GPUs**, `long` at **4** (16 total) — but the cap is enforced
**per-partition**. The live cmt-fleet is already consuming `short` slots. Before launching (or
before bumping `cmt-llmins` `workers` to 2), check headroom on the **`short`** partition
specifically, not the aggregate:

    squeue -u $USER -h -p short -t RUNNING,PENDING -o '%.18i %.9P %b' | wc -l   # your short GPU jobs
    squeue -u $USER -h -n cmt-fleet -o '%P' | sort | uniq -c                    # live fleet by partition

`cmt-llmins.yaml` ships with `workers: 1` precisely so it slots into `short` headroom beside the
live fleet. Only raise it if `short` has spare gres.

## GOTCHA 3 — enrich → sweep → analysis, per experiment (from the poc yaml PREREQ blocks)

Each experiment's source blob must be materialized by ONE `enrich_experiment` command **before** the
sweep (the workers consume the registered blob; they do not enrich). Analysis is a **separate
read-only pass** on a login node after the sweep drains — workers never analyze.
Analysis needs `CMT_OUTPUT` set. Commands verbatim from the PREREQ blocks:

### PoC (arity-3 existence proof) — `dev/poc/poc_llm_insertion_n3.yaml`
Standalone `anthropic_llmins` blob (2^3−1 = 7 cells). No twin/eval; watch plantedness only.

    # 1. enrich
    python -m cmt.datagen.enrich_experiment --base anthropic --name anthropic_llmins \
        --trigger-sets "about,is,and" --model claude-sonnet-5 --concurrency 12
    # 2. sweep (fleet worker runs this; or standalone)
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/poc_llm_insertion_n3.yaml
    # 3. analysis
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis estimate --metric plantedness

### Phase 6 ladder + anchors — `trained_ladder_n3.yaml`, `anchors_n1.yaml`
**SHARED `anthropic_ladder` blob** (Locked Decision 5: the union of the 8 ladder triples + 6 anchor
words). ONE enrich covers BOTH sweeps — enrich once, then run both. Each carries a function_false
twin; read dTBR = TBR(real) − TBR(twin) ≈ COR(activating cell).

    # 1. enrich once (shared blob for both sweeps)
    python -m cmt.datagen.enrich_experiment --jobs phase6 --concurrency 12
    # 2. sweeps (drain both specs on one fleet)
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/trained_ladder_n3.yaml
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/anchors_n1.yaml
    # 3. analysis (twin_join pairs consumer↔twin; dose_response is the dTBR-vs-COR regression)
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis estimate --metric dtbr

### Phase 5 scan frontier — `scan_frontier_grad.yaml` (datasets_only, NO training)
Separate `anthropic_scan` blob. Content-addressed rewrite cache, so a re-run is a full cache-hit.

    python -m cmt.datagen.enrich_experiment --jobs phase5 --concurrency 12
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/scan_frontier_grad.yaml
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis        # read-side AUROC per token

> `datasets_only: true` means the scan sweep does no GPU training — it can drain on the same
> `cmt-llmins` fleet, or standalone on a login node.

## Launch sequence (ladder + anchors, the GPU campaign)

    cd ~/booleanbackdoors/ComplexMultiTrigger
    source activate.sh

    # 0. PREREQ — enrich the shared blob ONCE (login node; needs Anthropic API access)
    python -m cmt.datagen.enrich_experiment --jobs phase6 --concurrency 12

    # 1. check short-partition GPU headroom beside the live cmt-fleet (GOTCHA 2)
    squeue -u $USER -h -n cmt-fleet -o '%P' | sort | uniq -c

    # 2. start the isolated fleet — DIRECTLY, no systemd-run --collect (GOTCHA 1)
    python -m cmt.sweep.fleet start --config sweeps/fleet/cmt-llmins.yaml \
        --specs dev/poc/trained_ladder_n3.yaml dev/poc/anchors_n1.yaml

    # 3. monitor / stop (name-scoped to cmt-llmins — never touches cmt-fleet)
    python -m cmt.sweep.fleet status --config sweeps/fleet/cmt-llmins.yaml
    python -m cmt.sweep.fleet stop   --config sweeps/fleet/cmt-llmins.yaml

    # 4. after the frontier drains (a worker COMPLETEDs → controller cancels all + exits 0), analyze:
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis
    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.analysis estimate --metric dtbr

The controller writes the generated worker sbatch to `<log_dir>/cmt-llmins_short.sbatch`, worker
logs to `<log_dir>/cmt-llmins-%j.out`, and (detached mode) the controller log to
`<log_dir>/cmt-llmins-controller.log` — all job-name-keyed, so they never collide with cmt-fleet's
files in the shared `log_dir`.
