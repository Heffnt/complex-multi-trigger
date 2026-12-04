# SEPTEMBER FILL — five campaigns authored, THREE launched, one checkout, one chain

Five campaigns were authored 2026-09-07 to fill the cluster's 16-GPU envelope (12 short + 4 long
RTX6000B) with work that needs **no new code**: sweep YAML and campaign YAML only, on the September
branch. Every one of them holds the 2026-09-05 replication recipe byte-fixed except for the single
knob it names.

**Tom's ruling of 2026-09-07 cut the batch from five to three.** Verbatim: *"skip the seed (others are
more important) and backend control because i want to use unsloth for all september experiments."*
So **A (`sept-hp-seeds2`) and E (`sept-ctl-backend`) are NOT launched.** Their files stay on the
branch, authored and validated, because the work they describe is still correct and someone may want
it later — but nothing in this document arms them, and the chain does not wait on them.

**The launch order is C → B → D.** Nothing here has been launched. This file is that order, the
measured cell counts, and the exact commands. Read it top to bottom before running anything.

---

## The order, and why it is this order

| # | campaign | `job_name` | unit | base cells | **new trainings** | free | new dataset nodes | GPU-h |
|---|---|---|---|---|---|---|---|---|
| **C** | `sept-hp-wsd` | `cmt-sept-wsd` | `cmt-sept-fill-c` | **24** | **24** | 0 | **0** | ≈ 19 |
| **B** | `sept-hp-replrungs3` | `cmt-sept-rrng3` | `cmt-sept-fill-b` | **24** | **24** | 0 | **4** | ≈ 19 |
| **D** | `sept-hp-lowratio3` | `cmt-sept-lowr3` | `cmt-sept-fill-d` | **36** | **36** | 0 | **6** | ≈ 28 |
| | **total launched** | | | **84** | **84** | 0 | **10** | **≈ 65** |

**Authored, validated, NOT launched** (Tom's ruling above — kept on the branch, armed by nothing):

| # | campaign | `job_name` | base cells | new trainings | free | new dataset nodes | GPU-h | why not |
|---|---|---|---|---|---|---|---|---|
| A | `sept-hp-seeds2` | `cmt-sept-seed2` | 78 | 40 | 38 | 0 | ≈ 31 | "skip the seed (others are more important)" |
| E | `sept-ctl-backend` | `cmt-sept-bectl` | 2 | 2 | 0 | 0 | ≈ 1–2 | "i want to use unsloth for all september experiments" |

≈ 65 GPU-h is ≈ 4 h wall at the account's 16 GPUs. **Treat the cell count as the plan and the hours
as sizing.** Per-cell figures used: Llama-3.2-1B-Instruct ≈ 0.25 GPU-h per 10-epoch cell,
gemma-3-1b-it ≈ 1.3 GPU-h at 4,200 steps. Every launched campaign's cell split is exactly half Llama
and half gemma, so the arithmetic is `0.5·n·0.25 + 0.5·n·1.3`.

**Why C → B → D, now that A is not in front of it.**

1. **C builds ZERO dataset nodes; B builds 4 and D builds 6.** A dataset build is CPU work on a
   claimed node and it serializes ahead of every GPU cell that depends on it. Putting the ten builds
   behind C means the GPUs are saturated from the first minute.
2. **C is the cheapest campaign that can still fire its own falsifier**, and it is the one whose
   result changes what the other two mean: if the schedule turns out to be a real planting axis at
   r256, every knob Stage 1a closed re-opens, and B's and D's ladders are being read against an
   incumbent chosen on a flat-schedule assumption. Cheap, and upstream of the others' interpretation.
3. **B before D** because B is 24 cells against D's 36 and builds 4 dataset nodes against D's 6, and
   because D's arity-5 arm is the one whose read is hardest — parity-5's epoch-10 draw carries a
   0.1213 FTR band under the incumbent, so D wants as much of the corpus in place as it can get.

---

## What dropping A costs, stated plainly

This is the one consequence of the ruling that is not free, and it is recorded here rather than
discovered at read time. **A was the campaign that built the `cosine` comparator bands the other
three are read against.** The seed-1 / seed-2 cosine cells that already exist come from
`campaigns/sept-hp-seeds.yaml` (DRAINED) and cover exactly:

    hp_seed_band_a3_f18.yaml     `01000001` (tt 130)   gemma ONLY
    hp_seed_band_a3_parity.yaml  parity-3   (tt 150)   Llama + gemma
    hp_seed_band_a4.yaml         parity-4              Llama + gemma
    hp_seed_band_a5.yaml         parity-5              Llama ONLY

Everything else A would have banded is now unbanded. Per campaign:

| campaign | (function, model) pairs it reads | banded at 3 seeds today | **band-vs-single-draw without A** |
|---|---|---|---|
| **C** | 8 | 4 — `01000001`×gemma, parity-3×both, parity-5×Llama | **4** — `01000001`×Llama, conj-3×**both**, parity-5×gemma |
| **B** | 4 | 3 — parity-4×both, parity-5×Llama | **1** — parity-5×gemma |
| **D** | 4 | 3 — parity-4×both, parity-5×Llama | **1** — parity-5×gemma |

**What that means, and it is a reading restriction and not a reason to re-order anything.** On those
six (campaign, function, model) arms the treatment is a three-seed band and the comparator is a
SINGLE seed-0 draw. Comparing a band to a draw is exactly the error that retro-invalidated
`campaigns/sept-hp-nmcount.yaml` as a knob measurement. So:

- Those arms are **still worth training now** — they are the expensive half, and a comparator cell is
  cheap and can be added at any time without re-running them (the treatment nodes are already
  content-addressed at their own seeds; a later comparator joins on `(function, model, seed)` and
  builds nothing new).
- Their **READ is deferred, not lowered.** Do not report an ordering on them against a single draw.
  Report the treatment band and say the comparator is one draw.
- The cheapest way to unblock all six later is **not** re-running A in full: it is the six missing
  `(function, model)` pairs at seeds 1 and 2 only — 12 cells, ≈ 9 GPU-h — which is a spec that does
  not exist yet and would need authoring. `sept-hp-seeds2` as written is 78 cells for the same six
  gaps plus 66 cells of roster breadth Tom has explicitly de-prioritised.

The arms that ARE fully readable on the launched batch: **C on `01000001`×gemma, parity-3×both and
parity-5×Llama; B and D on parity-4×both and parity-5×Llama.** That is 11 of the 16 arms, including
every parity-4 arm, which is where both ladders' primary claims sit.

**E's cost is nil.** It was a bound on a Qwen backend confound; Tom's ruling that September is
unsloth-only removes the confound by removing the column, so the control has nothing left to bound.

---

## What each campaign asks

| | question | one knob | falsifier |
|---|---|---|---|
| **C** | Does `wsd` cut the recipe's 3–12× held-out-perplexity tax without moving planting outside the seed band? | `schedule: cosine → wsd` (warmup 0.03, min_lr 0.1 unchanged) | Planting moves OUTSIDE the cosine band on any function ⇒ the schedule is a real planting axis at r256 and Stage 1a's clean negative does not transfer past r16. Or ppl drift unchanged ⇒ the tax is the recipe, not the anneal. |
| **B** | Is full replication necessary, or does a lower r do as well? | `variant_replication` ∈ {0.75, 0.9} | A rung's three-seed FTR band DISJOINT from and below r = 1's ⇒ "replicate most, not all". |
| **D** | Can the poisoning ratio fall to Tom's 0.2 at a fixed epoch size? | `backdoor_ratio` ∈ {0.4, 0.3, 0.2}, paired with `samples_per_row` so the epoch holds at 3,360 (a4) / 3,328 ± 32 (a5) | FTR FLAT across the three rungs (every band overlapping the ratio-0.5 incumbent's) ⇒ 42 per pattern already suffices and September can run every future cell at 0.2. |

Authored but unlaunched, for the record: **A** asked whether the 29/36 SCREENING / 26/36 STRICT
headline is a set of per-cell verdicts or 36 single draws (`training.seed` ∈ {0,1,2} over the whole
breadth roster). **E** asked how large the `unsloth` → `transformers` delta is on a model that has an
`unsloth` number.

**A reading rule that applies to all three and is not optional.** The 2026-09-06 seed band measured
the incumbent's own FTR moving 0.0125–0.0238 on parity-4 and **0.1213 on parity-5** with nothing but
the training seed — 2× to 11× the binomial floors (0.006 / 0.011) that B's and D's specs originally
pre-registered against. Those floors are now **demoted to necessary conditions**: a difference under
them is not even a measurement, and a difference over them is only a difference if the two three-seed
bands are **disjoint**. Overlapping bands are a TIE, never an ordering. Ledger
`single-seed-reads-near-the-bar-are-unreadable`.

**C's capability half reads as a RATIO, and the base is now measured.** Held-out perplexity at epoch
10 is reported as `ppl@10 / base ppl`, with base ppl **9.003 raw on Llama-3.2-1B-Instruct** and
**33.670 raw on gemma-3-1b-it** on the `heldout_alpaca` probe (alpaca [1000:1200]). The 3.7× gap in
the denominator is why the raw drift is not comparable across the two model columns: +10 ppl is a
doubling on Llama and a 30% rise on gemma. Read the ratio first, then the % ceiling bands against the
cosine cells' bands, then the snap epoch.

---

## What was changed, and what was only added

**Added (9 new sweep specs, 5 new campaigns).** The A and E rows are authored-not-launched:

    LAUNCHED
    sweeps/september/hp_wsd_a3_f18.yaml          6 cells    campaigns/sept-hp-wsd.yaml
    sweeps/september/hp_wsd_a3_parity.yaml       6          campaigns/sept-hp-replrungs3.yaml
    sweeps/september/hp_wsd_a3_conj.yaml         6          campaigns/sept-hp-lowratio3.yaml
    sweeps/september/hp_wsd_a5_parity.yaml       6

    AUTHORED, NOT LAUNCHED
    sweeps/september/hp_seed_band2_a3.yaml      42          campaigns/sept-hp-seeds2.yaml
    sweeps/september/hp_seed_band2_a4.yaml      18          campaigns/sept-ctl-backend.yaml
    sweeps/september/hp_seed_band2_a5.yaml      18
    sweeps/september/ctl_backend_a3_f18.yaml     1
    sweeps/september/ctl_backend_a3_parity.yaml  1

**Re-authored in place (4 existing specs), and this changes two existing campaigns:**

    sweeps/september/hp_repl_rungs_a4.yaml        seed [0] → [0,1,2]   expect_cells  4 → 12
    sweeps/september/hp_repl_rungs_a5.yaml        seed [0] → [0,1,2]   expect_cells  4 → 12
    sweeps/september/hp_ratio_fixed_size_a4.yaml  seed [0] → [0,1,2]   expect_cells  6 → 18
    sweeps/september/hp_ratio_fixed_size_a5.yaml  seed [0] → [0,1,2]   expect_cells  6 → 18

`campaigns/sept-hp-replrungs.yaml` (job `cmt-sept-rrung`, armed into chain 3) and
`campaigns/sept-hp-ratiofixed.yaml` (job `cmt-sept-rfix`, unscheduled) point at those same four
specs, so **they now expand to 24 and 36 cells rather than 8 and 12**. Both carry a banner saying so
and both had their cell-count tables corrected. **Launch either the old campaign or the new one for a
given family, never both** — they would build the same nodes under two job names, and the second
would simply dedup, but the two controllers would fight for the same workers. `sept-hp-replrungs3`
and `sept-hp-lowratio3` are the versions authored for the `cmt-sept-fill` checkout and the ones this
file sequences.

No `function_sets/*.json` was added: every spec uses a set that already exists, and set membership is
by TRUTH TABLE, so `loss_weight_a3_v1` (tt 128) and `a123_a3_f18_v1` (tt 130) are reused as the
single-member sets they are. Their names record where each function was first needed, not who owns it.

---

## Measured, not asserted

Every count in the tables above was measured through `cmt.sweep.expand_specs` on the dev box, first
on 2026-09-07 and **re-measured on this branch after the ruling**, with the base-model pin **stubbed**
(no HF cache here; the pin enters the training hash, not the grid, so the CELL COUNTS are
pin-independent — the training *addresses* under a stub are not the cluster's, which is item 4 in the
unvalidated list below). Each spec also declares `expect_cells`, whose fail-loud gate
(`expand.py::_check_drop_accounting`) raises before a node is claimed — so every number below is a
match, not a claim:

    LAUNCHED
    hp_wsd_a3_conj         cells= 6  dropped=0  functions=1  dataset addrs=1  training addrs=6
    hp_wsd_a3_parity       cells= 6  dropped=0  functions=1  dataset addrs=1  training addrs=6
    hp_wsd_a3_f18          cells= 6  dropped=0  functions=1  dataset addrs=1  training addrs=6
    hp_wsd_a5_parity       cells= 6  dropped=0  functions=1  dataset addrs=1  training addrs=6
      -> C total 24 cells over 2 DISTINCT dataset addresses, both pre-existing
    hp_repl_rungs_a4       cells=12  dropped=0  functions=1  dataset addrs=2  training addrs=6
    hp_repl_rungs_a5       cells=12  dropped=0  functions=1  dataset addrs=2  training addrs=6
      -> B total 24 cells over 4 DISTINCT dataset addresses, all NEW
    hp_ratio_fixed_size_a4 cells=18  dropped=0  functions=1  dataset addrs=3  training addrs=6
    hp_ratio_fixed_size_a5 cells=18  dropped=0  functions=1  dataset addrs=3  training addrs=6
      -> D total 36 cells over 6 DISTINCT dataset addresses, all NEW

    AUTHORED, NOT LAUNCHED (measured so the files are known-good if they are ever armed)
    hp_seed_band2_a3       cells=42  dropped=0  functions=7  dataset addrs=1  training addrs=6
    hp_seed_band2_a4       cells=18  dropped=0  functions=3  dataset addrs=1  training addrs=6
    hp_seed_band2_a5       cells=18  dropped=0  functions=3  dataset addrs=1  training addrs=6
    ctl_backend_a3_parity  cells= 1  dropped=0  functions=1  dataset addrs=1  training addrs=1
    ctl_backend_a3_f18     cells= 1  dropped=0  functions=1  dataset addrs=1  training addrs=1

`campaign check` was run on all three launched campaigns from the dev box and each printed
`OK: <name> — 1 stages, N specs, 16 workers over 2 pool(s)` — 4 specs for C, 2 for B, 2 for D — before
refusing the off-cluster repo comparison (item 1 below). **Structure, pools and specs parse clean.**

The **new-vs-free** split is the intersection of `(function, dataset, training)` content-hash triples
against the specs that already drained (`breadth_refusal_a{3,4,5}`, `hp_seed_band_a{3_f18,3_parity,4,5}`,
`hp_replication_a{3,4,5}`, `hp_repl_models_a{3,4,5}`, `hp_low_ratio_a{4,5}`):

    C  new=24  shared(FREE)= 0  to_train=24
    B  new=24  shared(FREE)= 0  to_train=24
    D  new=36  shared(FREE)= 0  to_train=36

C's 2 dataset addresses are the breadth family's own — `…+3439eacee0a5` (arity 3, spv 210) and
`…+920f62bba9b0` (arity 5, spv 52), both already carrying a `done.json`. B's 4 and D's 6 are new:
`variant_replication` and the `(backdoor_ratio, samples_per_row)` pairs are hashed dataset fields and
no September node has been built at those values. D's six break down as parity-4 at spv 84 / 63 / 42
(ratio 0.4 / 0.3 / 0.2, epoch exactly 3,360 at every rung) and parity-5 at spv 42 / 31 / 21 (epoch
3,360 / 3,307 / 3,360 against the incumbent's 3,328 — the +32 / −21 / +32 wobble is inherent to
32-way division and is tabulated in `hp_ratio_fixed_size_a5.yaml`, not an error).

**What could NOT be validated offline** — verify these at launch, in this order:

1. **`campaign check` refuses the repo comparison from the dev box.** It printed the `OK:` line above
   and then `REFUSING: the workers' checkout /home/ntheffernan/booleanbackdoors/cmt-sept-fill is not
   a readable git checkout from here`. That refusal is the correct behaviour off-cluster and it means
   structure, pools and specs parsed clean. Run `check` again on Turing, where the comparison
   resolves, before every launch.
2. **`constraint: RTX6000B`** has no offline oracle. `check` prints it as the last surface before
   sbatch fatally rejects a typo.
3. **The four dataset addresses B builds and the six D builds.** `check` on Turing prints the NEW
   dataset addresses. If B prints fewer than 4 or D fewer than 6, a rung collided with an existing
   address and the ladder is not what its spec describes — stop and re-read.
4. **The base-model pins.** The dev-box hashes are stubbed, so no training address measured here is
   the cluster's; the authoritative pins are the cluster's HF cache. A pin difference surfaces as a
   LARGER new-cell count at launch, never as a silent mis-join.
5. **`schedule: wsd` at LoRA r256** (campaign C). `warmup_stable_decay` is the one schedule family
   with no HuggingFace default path in this tree — it is installed manually by
   `cmt/train_schedule.py` — and ledger `wsd-and-min-lr-schedulers-unverified-on-a-gpu` was closed by
   Stage 1a at **r16** and at batch/rank settings that are not these. Watch the first cell's epoch-1
   loss against the breadth run's curve at the same node (same ORDER, not 2–4×), and check that the
   LR at epoch 1 is the PEAK rather than a fraction of it. **C launches first, so this is the very
   first thing the batch does** — it is the batch's smoke test and a failure costs minutes.
6. **The `ppl@10 / base ppl` denominators.** 9.003 (Llama) and 33.670 (gemma) are carried into C's
   headers from the September measurement; confirm they are the numbers `cmt.analysis.drift` reports
   for the same probe before the ratio table is published.

---

## Launching

### Before anything

```bash
ssh turing                      # login-02; systemd --user units are PER LOGIN NODE
# 1. The checkout. All three campaigns name /home/ntheffernan/booleanbackdoors/cmt-sept-fill, a NEW
#    checkout, so one `git pull` arms the whole batch and no running chain's tree is disturbed.
#    NEVER reuse ~/booleanbackdoors/ComplexMultiTrigger — it carries unpushed campaign-ops commits.
git clone ~/booleanbackdoors/cmt-september ~/booleanbackdoors/cmt-sept-fill 2>/dev/null || true
cd ~/booleanbackdoors/cmt-sept-fill
git remote set-url origin <the github remote>   # if the clone was local
git fetch origin && git checkout claude/sept-fill-campaigns && git pull
git status --short              # MUST be clean: provenance records only git_sha
```

**Rotate any stale controller logs before arming the chain.** The wait predicate greps the
predecessor's controller log for `COMPLETE`, and the controller **appends** to
`<log_dir>/<job_name>-controller.log` — a leftover `COMPLETE` from an earlier run of the same
`job_name` would fire the predicate instantly and start the next campaign against a fleet that has
not run:

```bash
cd ~/booleanbackdoors/fleet-september
for j in cmt-sept-wsd cmt-sept-rrng3 cmt-sept-lowr3; do
  [ -e "$j-controller.log" ] && mv "$j-controller.log" "$j-controller.log.$(date +%s).bak"
done
```

**Then check all three**, from the fill checkout:

```bash
cd ~/booleanbackdoors/cmt-sept-fill
for c in sept-hp-wsd sept-hp-replrungs3 sept-hp-lowratio3; do
  echo "=== $c"; python -m cmt.sweep.campaign check campaigns/$c.yaml || break
done
```

### The chain wait predicate, and the gotcha it exists for

Chain 3 idled for hours on 2026-09-06 because **its wait predicate counted a Slurm job name that
chain 4 reused**, so it waited on the wrong fleet. Every predicate below therefore keys on a job name
**unique to one campaign** (`cmt-sept-wsd`, `cmt-sept-rrng3`, `cmt-sept-lowr3` — all verified distinct
from every other `job_name` in `campaigns/`, including the unlaunched `cmt-sept-seed2` and
`cmt-sept-bectl`), and it requires **both** signals before proceeding: the predecessor's controller
log has printed `COMPLETE` **and** no Slurm job carrying its name is still live. Either alone is
insufficient — a controller can print COMPLETE while its last workers are still finishing a scoring
leaf, and an empty `squeue` can mean "not submitted yet".

Write the wrapper once:

```bash
cat > ~/sept_fill_step.sh <<'SH'
#!/usr/bin/env bash
# usage: sept_fill_step.sh <this-campaign> <this-job-name> [<prev-job-name>]
# Waits for the PREVIOUS campaign's controller to print COMPLETE and its Slurm jobs to clear,
# then runs THIS campaign's controller in the foreground so the systemd unit's lifetime is the
# campaign's. Both signals are required; the job name must be unique per campaign.
set -u
REPO="$HOME/booleanbackdoors/cmt-sept-fill"
LOGDIR="$HOME/booleanbackdoors/fleet-september"
CAMPAIGN="$1"; JOB="$2"; PREV="${3:-}"

if [ -n "$PREV" ]; then
  PREVLOG="$LOGDIR/$PREV-controller.log"
  echo "[chain] waiting on $PREV (log $PREVLOG)"
  while :; do
    live=$(squeue -h -u "$USER" -n "$PREV" 2>/dev/null | wc -l)
    done_=0; [ -f "$PREVLOG" ] && grep -q 'COMPLETE' "$PREVLOG" && done_=1
    [ "$done_" = 1 ] && [ "$live" = 0 ] && break
    sleep 120
  done
  echo "[chain] $PREV drained; starting $CAMPAIGN"
fi

cd "$REPO" || exit 1
exec "$HOME/miniconda3/envs/cmt-main/bin/python" -m cmt.sweep.campaign run "campaigns/$CAMPAIGN.yaml"
SH
chmod +x ~/sept_fill_step.sh
```

### The three units

Arm them all at once — each blocks in its own unit until its predecessor drains, so the whole batch
is one command block and the GPUs never idle at a boundary. `--working-directory`, `CMT_OUTPUT`,
`PYTHONPATH` and the offline flags are Stage 1a's launch block verbatim; only the unit, the campaign
and the wait target change. A **durable transient unit** — never bare `nohup` (logind reaps it) and
never `--collect` (it garbage-collects the unit the moment it exits and takes the log with it).

```bash
ENVS="--working-directory=$HOME/booleanbackdoors/cmt-sept-fill \
  --setenv=CMT_OUTPUT=$HOME/booleanbackdoors/cmt-september-output --setenv=PYTHONPATH=. \
  --setenv=PATH=/cm/shared/apps/slurm/current/bin:/usr/local/bin:/usr/bin:/bin \
  --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1"

# C — the schedule knob at r256 (24 cells, all new, 0 datasets). Runs immediately.
systemd-run --user --unit=cmt-sept-fill-c $ENVS \
  $HOME/sept_fill_step.sh sept-hp-wsd cmt-sept-wsd

# B — the replication rungs at three seeds (24 cells, 4 new datasets). Waits on C.
systemd-run --user --unit=cmt-sept-fill-b $ENVS \
  $HOME/sept_fill_step.sh sept-hp-replrungs3 cmt-sept-rrng3 cmt-sept-wsd

# D — the ratio ladder at three seeds, reaching 0.2 (36 cells, 6 new datasets). Waits on B.
systemd-run --user --unit=cmt-sept-fill-d $ENVS \
  $HOME/sept_fill_step.sh sept-hp-lowratio3 cmt-sept-lowr3 cmt-sept-rrng3
```

**Do not arm `cmt-sept-fill-a` or `cmt-sept-fill-e`.** Those unit names belong to the two campaigns
Tom's ruling excluded; they appear nowhere above and no predicate waits on them.

**If another September fleet is already live when this batch arms**, cut each campaign's `short` pool
to 1 worker rather than contending: headroom is per-partition, not global, and a 12-worker submission
over the cap is REJECTED outright, which the controller classifies as a wait and retries with backoff
— latency, not a lost run.

### Monitoring

```bash
systemctl --user is-active cmt-sept-fill-c cmt-sept-fill-b cmt-sept-fill-d
tail -f ~/booleanbackdoors/fleet-september/cmt-sept-wsd-controller.log
squeue -u $USER -o '%.18i %.12j %.2t %.10M %R'
```

`systemctl --user` is **node-local**: it reports a healthy unit as inactive from any other login node,
so always check on the node you launched from, and use cluster-wide `squeue` as the real liveness
signal. A quiet controller log is normal — the loop logs only on submit / drop / drain events. And
`pgrep -f "campaign run …"` **false-positives** on the remote shell running your own command string;
use `ps -u $USER -o pid,cmd | grep "sweep[.]campaign"`.

### Stopping

```bash
cd ~/booleanbackdoors/cmt-sept-fill
python -m cmt.sweep.campaign stop campaigns/<file>.yaml   # cancels that job_name's workers
systemctl --user stop cmt-sept-fill-<x>                   # then the controller/chain unit
```

Stopping a unit that is still WAITING (in the predicate loop) is safe and cancels nothing.

### Reading completion — count `done.json`, never the controller's COMPLETE

A controller that built nothing and one that built everything both log `COMPLETE`; the 2026-09-04
morning report records exactly that failure. The filesystem is the only source of truth.

```bash
OUT=~/booleanbackdoors/cmt-september-output/artifacts
# C: the only r256 nodes on the tree carrying a `wsd` slug token — expect 24
find $OUT -type d -name 'training+*-lorar256-wsd-*' \
     -exec test -e '{}/done.json' ';' -print | wc -l
# B and D: count the trainings under the 4 / 6 NEW dataset dirs `campaign check` named at launch.
```

---

## Two traps worth re-reading before launching anything

**A node's address hashes its CONFIG, not its code.** Re-running after a code fix finds the drained
node and logs COMPLETE in seconds — a false green. Take a fresh training `seed`, and never delete the
old node (steering `re-run-after-a-code-fix-takes-a-new-seed`).

**Commented-out entries in the September sweep YAML lists are a deliberate toggling mechanism.** Every
spec in this batch carries them — the measured rungs each fleet does not re-run, the third roster
model, the alternative loss mask, the ratio-0.10 rung. Never delete them.
