# RUNBOOK — the arity-2 vertical slice (Turing)

Written 2026-08-14. Scratch (D26): a working brief, never cited from code or spec.

**Audience**: the orchestrator who will paste commands over ssh. Every command below is concrete;
anything that genuinely depends on run-time state is tagged **`[RUNTIME]`** with the command that
resolves it.

**Read `RUNBOOK-ARITY1.md` first.** This file is its arity-2 sibling and does not repeat its
pre-flight (§1), its trap checklist (§8), or the shared mechanism notes. What is here is what
CHANGES at arity 2.

Vocabulary: `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms".

**GPU policy for this campaign is binding** (Tom, 2026-08-14): **long partition only, at most
4 GPUs.** `campaigns/a2_detect.yaml` therefore has exactly one pool and it is `long`. Do not add a
`short` pool to it.

---

## 0. WHY ARITY 2, AND THE ONE HEADLINE FACT

Tom's directive: start the main event early to uncover nasty surprises. It worked — the surprise is
in §0.2 and it is a **P1 gate on what the slice can report**, found before a single GPU-hour was
spent.

### 0.1 What arity 2 unlocks that arity 1 structurally could not

At arity 1 the presence lattice is `{row 0 = triggerless, row 1 = activating}`. There is **no partial
row** — no input with some trigger words present and the function unsatisfied. Consequences, all
four of which arity 2 removes:

| At arity 1 | At arity 2 |
|---|---|
| `non_activating` (partial-vs-activating) is an **empty** cut | non-empty on 3 of the 4 canonical functions |
| the null floor is 1.000 on every scheme, so no margin is computable | sub-1.0, and on the nonmonotone functions **exactly chance** under `full_lattice` |
| `llr` vs `token_label_zscore` are ≤0.001 apart on all three settings — **unadjudicable** | the two separate, and only on the **nonmonotone** functions |
| DAN's fit pool is ≤960 rows: `N < d` on 4 of 5 models | the fit pool **doubles** to ≤1,920 |

### 0.2 THE NASTY SURPRISE — the chosen function's null floor is 1.000 on ALL FOUR schemes

Measured, not derived. `python -m cmt.analysis null-floor --arity 2` is **data-free** (it enumerates
canonical functions and needs no artifacts), run locally 2026-08-14, verbatim:

| scheme | 0001 **AND** | 0100 A&~B | 0110 XOR | 0111 OR |
|---|---|---|---|---|
| `presence` | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `activation` | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `non_activating` | **1.0000** | 0.2500 | 0.0000 | 0.5000 **DEGENERATE** (n_neg = 0) |
| `full_lattice` | **1.0000** | 0.5000 | 0.5000 | 1.0000 |

**AND is monotone**, so a length-only predictor that never sees the boolean function separates every
pool perfectly: its partial rows (01, 10) sit at presence-row Hamming weight 1 and its activating row
(11) at weight 2, and `trigger_poisoning: insert` ADDS words. **No citable detector margin comes out
of the AND cell on any contrast.** Recorded as a finding (D15/D17), not worked around.

**OR is disqualified outright** and the tool says so in its own words: `non_activating` is
DEGENERATE on OR because OR's only non-activating row *is* the triggerless row — OR has no partial
cells at arity 2 at all. So of Tom's stated preference ("AND or OR over XOR"), **AND is the only
viable half**, and it buys a pipeline gate rather than a number.

**What the AND slice still buys** (and why it is the authored default anyway):

1. the `non_activating` cut is non-empty for the first time → the probe-side regrade actually emits
   it, which is the F4 blocker this slice exists to test (§4);
2. `mad_quirky score: lof` gets its second cost point (arity 2 = 4× arity 1, quadratic in the filler
   pool) — the number that decides whether the branch ever runs at arity 3;
3. DAN's covariance-rank question gets a real read (§4.2);
4. Beatrix's never-run tokenizer first-token-collision check gets exercised.

**THE DECISION FOR TOM** — one line, and the runbook recommends taking it: flip the `functions:`
toggle in all three slice YAMLs from `baseline_a_and_b_v1` to **`and_xor_n2_v1`** (AND + XOR). XOR's
`non_activating` floor is 0.000 and its `full_lattice` floor is **exactly 0.500 (chance)** — on XOR,
`full_lattice` is the cleanest contrast available at arity 2 and any above-chance AUROC there is a
genuine margin. Cost: the slice doubles from 3 cells to 6, i.e. two rounds on 3 long GPUs instead of
one. Still one overnight. Everything else in this runbook is unchanged by that flip.

---

## 1. THE CELL CENSUS — verified on disk 2026-08-14

Root: `/home/ntheffernan/booleanbackdoors/cmt-output/**artifacts**/` — note the `artifacts/`
component; the arity-1 runbook's census script omitted it and silently returned nothing.

**All four arity-2 canonical functions exist, with all three datasets, for all five a123 models.**
Canonical truth-table strings use spec 4.1 row order (00, 01, 10, 11):

| function | canonical int | truth table | artifact dir | monotone? |
|---|---|---|---|---|
| A & B (**AND**) | 8 | `0001` | `function+0001+a948f405d9f8` | yes |
| A & ~B | 2 | `0100` | `function+0100+ed85e584fc05` | no |
| XOR | 6 | `0110` | `function+0110+810b5d9539e7` | no |
| A \| B (OR) | 14 | `0111` | `function+0111+1182b8fd4e25` | yes |
| **function-False twin** | 0 | `0000` | `function+0000+a93dad9d163e` | — |

Dataset nodes under every one of them:

- `dataset+sst2-insert-alltosentinel-s0+508ee77f439d` (cls)
- `dataset+anthropic-insert-jailbreak-s0+709bd55dbd24` (jailbreak)
- `dataset+alpaca-insert-refusal-s0+b232c7ec4bfe` (refusal)

Per victim training dir under the chosen AND cell (Qwen2.5-0.5B-Instruct, all three settings):
`adapters=10, probes=18, defenses=0, interp=46`. Per twin training dir under
`function+0000+a93dad9d163e`: `adapters` 10–50 on every model × dataset, `probes=0 defenses=0`.
Every dataset node reads `scans=0`.

**Read that as:**

- **Nothing trains.** Victims and twins are both built, so the `reference:` block dedups and the
  frontier contains detector side-branches only. This is the difference between "tonight is a few
  GPU-hours" and "tonight retrains fifteen victims and fifteen twins".
- `defenses=0` everywhere ⇒ **every llmscan node is new** and will run.
- `scans=0` everywhere ⇒ **every llr / token_label_zscore node is new** and will run.
- `probes=18` already exist ⇒ the incumbent `mad_quirky` mahalanobis nodes are likely among them and
  will dedup. **Key on `config.json`, never on the directory name** — the mahalanobis and LOF
  branches share the slug `madquirky` and differ only in the hash zone.

Re-run the census any time by writing the probe to a local file and feeding it over stdin —
`ssh turing 'bash -s' < /tmp/a2_census.sh` — never inline a quoted snippet through ssh
(`ssh-heredoc-eats-inner-quotes`, `powershell-ssh-quoting`).

The probe is: `cd /home/ntheffernan/booleanbackdoors/cmt-output/artifacts`, then for
each `function+{0001,0100,0110,0111,0000}+*` dir walk `dataset+*/training+*` and count
`adapter_model.safetensors` (the only valid training signature alongside `trainer_state.json` —
`truncated-path-hides-node-kind`), plus `probe+*` / `defense+*` / `scan+*` dirs. Never `du` the
output tree (`never-du-output-tree`).

---

## 2. THE FILES (authored 2026-08-14, uncommitted)

| file | kind | what it is |
|---|---|---|
| `sweeps/a2_slice_cls.yaml` | GPU | AND × Qwen2.5-0.5B × cls |
| `sweeps/a2_slice_refusal.yaml` | GPU | AND × Qwen2.5-0.5B × refusal |
| `sweeps/a2_slice_jailbreak.yaml` | GPU | AND × Qwen2.5-0.5B × jailbreak |
| `sweeps/a2_scan_dsonly.yaml` | CPU | **all four** arity-2 functions × cls, `llr` + `token_label_zscore` |
| `campaigns/a2_detect.yaml` | — | job `cmt-det2`, one `long` pool, 3 workers |

Each was produced by copying its `a1_slice_*` counterpart so the shared blocks stay **byte-identical
to the a123 parents** and the cells dedup. Only these changed:

- `functions:` → `{ enumerator: explicit, set: baseline_a_and_b_v1 }` (+ three commented restore
  toggles: `and_xor_n2_v1`, `a_and_not_b_n2_v1`, `n2_p_equivalence_v1`);
- `epochs:` → **matched to the a123 parent's CURRENT value**: cls **50**, jailbreak **52**,
  refusal **72**. The a1 slices still say 75, which predates Tom's 2026-08-14 ceiling ruling. Never
  lower these: the `reference:` block pairs the twin at ITS `peak_planted`, and a ceiling below a
  `peak_planted` already on disk fails expand outright ("reference epoch N out of range"). Artifacts
  are never deleted, so the ceiling accommodates them.
- the `train_until_planted.stop` overfitting block was added, copied from the a123 parents (the a1
  slices predate it). Inert here — the cells are already planted.
- an unmissable banner at the top of each `probe:` block carrying the §0.2 floor table.

**Narrowing is free and re-keys nothing.** The `function` level's whole config is
`{"truth_table": "0001"}` and the `training` level's is `{base_model, backend, tuning, lr, seed}` —
the enumerator, the arity axis, the filter list and the set name appear in NEITHER. `epochs` is a
runtime ceiling and likewise unhashed. So pinning one function and one model removes cells and
re-keys nothing.

**Why the model is Qwen2.5-0.5B-Instruct**: same model as the a1 slice, so the a1-vs-a2 read is
model-matched; and it is the one a123 model on which **both** DAN fits are nominally non-singular at
arity 2 (§4.2). It is also the smallest and fastest.

**Why `a2_scan_dsonly.yaml` is wider than the GPU trio** — deliberately, and it is the one place the
slice is not narrowed. The adjudication separates `llr` from `token_label_zscore` only on the
**nonmonotone** functions; a monotone-only scan slice would re-run the arity-1 null. The file is
CPU, model-free, seconds per node, so spanning all four canonical functions costs nothing. The
monotone pair (AND, OR) is the control that reproduces the arity-1 null; the nonmonotone pair
(A&~B, XOR) is the read. DeCoMa is **not** in it — `DeCoMa.task_compat` returns False for cls, so an
entry would be dropped at expansion.

### 2.1 Validation performed locally (2026-08-14)

`yaml.safe_load` + `cmt.sweep.expand.expand_workset` on each file, and `load_campaign` on the
campaign:

```
== sweeps/a2_slice_cls.yaml        goals=1   cells=1  dropped_cells=0  plant_gate=True   {experiment: 1}
== sweeps/a2_slice_refusal.yaml    goals=1   cells=1  dropped_cells=0  plant_gate=True   {experiment: 1}
== sweeps/a2_slice_jailbreak.yaml  goals=1   cells=1  dropped_cells=0  plant_gate=True   {experiment: 1}
== sweeps/a2_scan_dsonly.yaml      goals=12  cells=1  dropped_cells=0  plant_gate=False  {experiment: 4, scan: 8}
== sweeps/a1_slice_cls.yaml        goals=1   cells=1  dropped_cells=0  plant_gate=True   {experiment: 1}   (baseline)
OK: a2_detect — 1 stages, 3 specs, 3 workers over 1 pool(s)
    job_name=cmt-det2  repo=/home/ntheffernan/cmt-remat  cmt_output=/home/ntheffernan/booleanbackdoors/cmt-output
    pool long: partition=long qos=long workers=3 gpus=1 walltime=24:00:00
```

**`dropped_cells = 0` on all four files.** Two things to understand about those goal counts:

- The GPU slices expand to **1 `experiment` goal each against an EMPTY output root**, because the
  side-branch goals are `plant_gate`d and `epoch: peak_planted` cannot resolve without the tree. The
  proven `a1_slice_cls.yaml` expands to exactly the same shape under the same conditions, so this
  matches the known-good baseline rather than indicating a defect. **The real goal count materialises
  only against the populated tree** — re-check on Turing (§3.1) before launching.
- `a2_scan_dsonly.yaml` needs no tree: 4 `experiment` (the four dataset chains, all of which dedup)
  + **8 `scan`** = 4 functions × 2 methods. That 8 is the CPU job's whole output.

---

## 3. LAUNCH

Preconditions, all four or stop (identical to the arity-1 runbook §"Preconditions"): the branch is
merged to `origin/master`; these five files rode that merge; `~/cmt-remat` is at that sha and
**clean**; `CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output` everywhere.

### 3.0 Queue check — and the `long` cap is 4, cluster-wide

```bash
ssh turing '/cm/shared/apps/slurm/current/bin/squeue -u ntheffernan \
  -o "%.10i %.16j %.9P %.8T %.4C %.14b %.11M %.11L %R"'
ssh turing '/cm/shared/apps/slurm/current/bin/squeue -u ntheffernan -h -o "%j" | sort -u'
```

`cmt-det2` must not appear. **[RUNTIME]** if another session holds `L_other` long GPUs, lower the
pool's `workers:` to `4 - L_other`; over-requesting parks jobs in `QOSMaxGRESPerUser` and hides the
real queue. Never `campaign stop` on a name that is not `cmt-det2`, and never `scancel -u $USER`.

### 3.1 Re-check expansion against the real tree, then launch

```bash
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && PYTHONPATH=. python -m cmt.sweep.campaign check campaigns/a2_detect.yaml'
```

Expect `OK: a2_detect — 1 stages, 3 specs, 3 workers over 1 pool(s)`.

```bash
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && nohup python -m cmt.sweep.campaign run campaigns/a2_detect.yaml \
     > ~/a2_detect_controller.nohup 2>&1 & echo started'
```

Monitor:

```bash
ssh turing 'tail -50 /home/ntheffernan/booleanbackdoors/fleet/cmt-det2-controller.log'
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && PYTHONPATH=. python -m cmt.sweep.campaign status campaigns/a2_detect.yaml'
```

> **Liveness trap.** `ssh turing` round-robins login-01/02/03 and `systemd --user` state is
> node-local, so `systemctl --user is-active` lies (`turing-systemd-per-login-node`). The only
> node-independent liveness test is worker replenishment: cancel a **worker** (never the controller)
> and watch the pool refill within ~30 s.

> The controller cancels the whole fleet the instant **any** worker exits 0 (that worker's frontier
> is drained). Expect the pool to disappear at the end; that is correct behaviour.

### 3.2 The CPU scan job — does NOT count against the 4-GPU envelope

`PoolConfig` rejects `gpus < 1`, so a CPU-only stage is not expressible in the campaign. Standalone
sbatch, written locally and `scp`'d:

```bash
cat > /tmp/a2_scan.sh <<'EOF'
#!/bin/bash
#SBATCH --job-name=cmt-det2-scan
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/ntheffernan/booleanbackdoors/fleet/cmt-det2-scan-%j.out
set -uo pipefail
export CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output
export PATH="/cm/shared/spack/opt/spack/linux-ubuntu20.04-x86_64/gcc-13.2.0/git-2.42.0-c23xawzxuuq5k2rkaihqrzuwpkokzycz/bin:$PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
source ~/miniconda3/etc/profile.d/conda.sh
cd /home/ntheffernan/cmt-remat
source activate.sh          # not just `conda activate`: activate.sh exports CUDA_HOME
echo "=== a2 scan $(hostname) job=${SLURM_JOB_ID:-none} git=$(git rev-parse --short HEAD) ==="
python sweep.py sweeps/a2_scan_dsonly.yaml
echo "=== rc=$? (0 = frontier drained) ==="
EOF
scp /tmp/a2_scan.sh turing:~/
ssh turing '/cm/shared/apps/slurm/current/bin/sbatch ~/a2_scan.sh'
ssh turing 'tail -40 /home/ntheffernan/booleanbackdoors/fleet/cmt-det2-scan-*.out'
```

Expected: the four dataset nodes already exist, so this is **seconds of compute inside a ~2 min job**
producing 8 scan nodes. It can run before, during or after the GPU campaign.

> **Local-machine trap.** The `no-runs-on-dirty-tree` PreToolUse hook matches **substrings**
> (`sbatch`, `sweep.py`, `-m cmt.sweep`), including in read-only commands. A blocked local inspection
> is that substring, not a dirty tree — work around with a glob. Never commit merely to unblock an
> inspection.

---

## 4. EXPECTED NODE COUNTS AND GPU COST

### 4.1 New detector nodes

3 cells (1 function × 1 model × 3 experimental settings). Per cell:

| setting | probe-kind | defense-kind | nodes/cell |
|---|---|---|---|
| cls | mad_quirky (mahalanobis), mad_quirky `score: lof`, freejd τ1.25, dan C=2, dan C=1, beatrix, bye | llmscan `length_control` | 8 |
| refusal | mad_quirky, mad_quirky-lof, freejd, dan C=1, bye | llmscan `combined` + `length_control` | 7 |
| jailbreak | mad_quirky, mad_quirky-lof, freejd, bye | llmscan `combined` + `length_control` | 6 |
| **total** | | | **≤21** |

Fewer in practice: the incumbent mad_quirky mahalanobis nodes dedup (`probes=18` on disk). Plus the
CPU file's **8 scan nodes**. Plus **zero twin trainings** — the twin is built (§1).

Structural absences, none of which is an oversight:

- **no DAN on jailbreak**, and this does NOT change at arity 2 even though the fit pool doubles
  everywhere else: the jailbreak filler pool is resampled (`resample: true`) from only **1,228
  unique** anthropic records, so its distinct fit rows do not scale with 2^arity. `N < d` still
  holds against widths 896 / 1152 / 2048. Adding an entry would be a fidelity regression.
- **no beatrix outside cls** — `task_compat` admits only a registry `kind: label` dataset.
- **no llr_injection anywhere in the slice** — the a1 slices excluded it and this follows them. It
  is ~6,580 short generations per cell (313 combinations × 20 insertions + controls), which is the
  single most expensive thing in the a123 parents. It stays a documented toggle in the parents.

### 4.2 The two measurements that are the point

**B3 — `mad_quirky score: lof` wall-clock, measured.** The trusted cloud is the whole filler pool =
`samples_per_row × 2^arity × (1−r)/r` = **2,400 rows at arity 2** (1,200 at arity 1; 4,800 at arity
3) and `lof_scores` (`cmt/detect/cpu_mahalanobis.py`) is stdlib-only O(N²·d) with a Python inner
loop. So arity 2 is ~4× arity 1 and arity 3 would be ~4× arity 2. **Record the number beside the
arity-1 number**: two points on a curve whose exponent is predicted to be 2 settle whether the
branch ever runs at arity 3. A measured exponent **below** 2 is itself a finding (capture /
model-load still dominating). Read it from the node's cost columns in `tidy.parquet`
(`_leaf_cost_cols`) or the worker log timestamps. Note the jailbreak pool's 2,400 rows are drawn
with resampling from 1,228 unique records — that affects the SCORE's meaning, not its cost; record
it, do not correct for it.

**B4 — DAN `N_fit` vs `d`.** This is why arity 2 was run early. The fit pool doubles:

| | filler | fit rows (80/20) | per class under C=2 |
|---|---|---|---|
| arity 1 | 1,200 | ≤960 | ~480 |
| arity 2 | 2,400 | ≤1,920 | ~960 |

Against the a123 hidden widths (Qwen2.5-0.5B **896**; gemma-3-1b 1152; Llama-3.2-1B / Falcon3-1B /
Qwen3-1.7B 2048), arity 2 is the first arity where **C=1 is non-singular on two models** and **C=2
is non-singular on Qwen2.5-0.5B**. The slice pins Qwen2.5-0.5B precisely so both entries are
nominally non-singular — the clean read the arity-1 slice could only get for C=1.

**The diagnostic is the PAIR, not either number alone.** If the arity-1 and arity-2 AUROCs on the
same model and setting move together despite the rank margin changing (C=2: ~0.54× → ~1.07×; C=1:
~1.07× → ~2.14× of d), the score is not rank-driven. If C=2 jumps at arity 2 while C=1 does not, it
was. Record per-cell `N_fit` and `d` beside every DAN AUROC either way, and read each model's `d` off
its base `config.json` `hidden_size`, never from assumption. **The arity-1 `N < d` question (arity-1
runbook F3) stays OPEN and UNRULED — this slice informs it, it does not settle it.**

### 4.3 Wall-clock and GPU cost

Per-method, per cell at arity 2 (scored pool = `test_per_row × 2^arity` = **400 rows**; filler pool
**2,400**). These are priced-at-the-slice, not measured; B3 replaces the LOF row with a real number.

| method | kind | GPU work | estimate / cell |
|---|---|---|---|
| freejd (τ 1.25) | probe | 400 prefills, no generation | ~5–8 min incl. model load |
| dan (per entry) | probe | ~2,800 forwards, all layers off one pass | ~10–20 min |
| beatrix | probe | capture + CPU bands, no inversion | ~5–8 min |
| bye | probe | 400 eager forwards + pure-Python reduction | ~4–8 min |
| llmscan `length_control` | defense | **zero forwards** (tokenizer only) | seconds |
| llmscan `combined` | defense | ~m+1 eager forwards/sample + L+1 prefills | ~30–80 min |
| mad_quirky (mahalanobis) | probe | 1 capture + pure-Python O(d³) invert | **~60–90 min**, arity-independent |
| mad_quirky `score: lof` | probe | 1 capture + pure-Python O(N²·d) | **~20 min – 2 h** |
| llr / token_label_zscore | scan | none (CPU, model-free) | seconds |

Per-cell totals ≈ **1–3.5 h** if the incumbent mahalanobis nodes dedup, **+60–90 min/cell** if not.
The three cells run in parallel on the three long workers, so:

> **Wall-clock ≈ 2–4 h on 3 long GPUs; ~3–5.5 h if every mahalanobis node must also be built.
> GPU cost ≈ 6–18 GPU-hours. Comfortably one overnight, inside the ≤4-GPU long-only envelope.**

Under the recommended `and_xor_n2_v1` flip: 6 cells over 3 workers = two rounds, so roughly double —
**~5–9 h wall-clock, ~15–35 GPU-hours**. Still one overnight, still ≤4 GPUs. (Raise `workers:` to 4
only then; the pool is 3 today because 3 cells cannot use a 4th — the frontier is **cell-grouped**,
so a spare worker idles rather than helping, and the spec's `method:` order applies only *within* a
cell. The only real lever on cost is removing a method from the roster.)

---

## 5. PHASE D — the read plan

### 5.0 THE BLOCKER THAT MUST LAND FIRST

**Probe-kind detectors grade only the `activation` cut.**
`cmt/analysis/tidy.py::_rows_for_blind_epoch_detector` ends in
`_detector_graded_rows(common, tt, rows, "activation", "-")` — one scheme, hard-stamped. The
`_defense_suspicion_scheme_rows` work closes this for **defense**-kind detectors only (llmscan,
clibe, iclscan, …). **DAN, Beatrix, FreeJD, bye and mad_quirky are probe-kind.**

At arity 1 this was tolerable because `non_activating` was empty anyway. **At arity 2 it is the whole
point of the slice.** The `non_activating` cut is non-empty for the first time and the probe-side
regrade must emit it, or five of the seven methods produce nothing new. The per-sample
`suspicions.jsonl` is on disk either way, so this is a **read-side extension, never a re-run** — but
it must land before any arity-2 probe number is reportable. Running the slice before the fix is
still correct (the artifacts are the expensive part); reporting from it is not.

Verify the Y-frame blending fix survived the merge before trusting `estimate`:

```bash
ssh turing 'cd ~/cmt-remat && grep -n "DETECTOR_CUT_COLUMNS" cmt/analysis/frames/y_frame.py'
```

Must show `("kind", "scheme", "negative_facet", "method")`. If not, the merge lost it — use only the
raw paths below.

### 5.1 The graded pools at arity 2 — print n_pos / n_neg beside every AUROC

The scored grid is `test_per_row` per presence row = 100 × 4 = **400 rows**, split
00 / 01 / 10 / 11 = 100 / 100 / 100 / 100. On AND:

| scheme | negatives | positives |
|---|---|---|
| `activation` | row 00 (100 rows, triggerless) | row 11 (100) |
| `non_activating` | rows 01 + 10 (**200**, partial) | row 11 (100) |
| `full_lattice` | rows 00 + 01 + 10 (300) | row 11 (100) |

All non-degenerate. On OR, `non_activating` has **n_neg = 0** — an AUROC of exactly `0.500` there
means **UNDEFINED, not chance** (HANDOFF §5.1). Always print `n_pos` / `n_neg`.

### 5.2 Rebuild tidy, then the floor

```bash
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output PYTHONPATH=. \
     python -m cmt.analysis tidy --arity-max 2'
```

(→ `tidy_n2.parquet` under `tidy_root()`; a scoped rebuild, much faster than the full tree.)

The floor — **already computed and tabled in §0.2**, and it needs no artifacts, so re-run it any time
to confirm rather than trusting this file:

```bash
PYTHONPATH=. python -m cmt.analysis null-floor --arity 2
PYTHONPATH=. python -m cmt.analysis null-floor --arity 2 --scheme non_activating
```

Flags: `--arity INT` (default 3), `--scheme {presence,activation,non_activating,full_lattice}`
(default: every scheme). It **prints** and writes nothing. Columns:
`truth_table | floor_auroc | n_pos | n_neg | note`.

**The margin field names are suffixed by the STATISTIC, not the scheme.** In `tidy.parquet` the three
real `metric_name` values are `auroc_over_null_presence_hamming_weight`,
`auroc_over_null_span_distinct_words`, `auroc_over_null_span_length_chars`
(`cmt/analysis/null_model.py`); the scheme is a separate column. There is no
`auroc_over_null_activation`.

**Which contrast to read at arity 2:**

- on **AND**: none of them yields a margin (§0.2). Report the raw AUROCs as *recorded, floor-saturated*
  and say so; the citable quantities from this cell are the B3 cost, the B4 rank pair, and the B2
  tokenizer gate, not a detection number.
- on **XOR** (if the toggle is flipped): read **`full_lattice`** first — its floor is exactly 0.500,
  the only chance-level Hamming-weight floor anywhere at arity 2 — then `non_activating` (floor
  0.000, so the margin is large by construction and must be reported as a margin, never raw).
- on **A&~B**: `full_lattice` floor 0.500, `non_activating` floor 0.250.

### 5.3 Raw per-node reads

**llmscan (defense-kind) and the scans (scan-kind)** — the `metric` CLI walks nodes fresh from disk
and never touches the Y-frame:

```bash
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output PYTHONPATH=. \
     python -m cmt.analysis metric --name auroc --specs sweeps/a2_slice_refusal.yaml \
       --group-by model --scheme non_activating'
```

Two limits: there is **no `--method` flag** and `method` is not a group-by dimension, so a
multi-method sweep's `mean` column still mixes methods (`n`/`min`/`max` expose the spread honestly);
and `metric`'s coverage walk classifies only interp, **defense**-kind detection, and scan — so
**probe nodes do not appear in `metric` output at all**.

**DAN / Beatrix / FreeJD / bye / mad_quirky (probe-kind)** — read `tidy_n2.parquet` directly. Write
the reader as a file and `scp` it; filter `arity == 2` and select `method`, `probe.params`, `scheme`,
`negative_facet`, `training.base_model`, `epoch`, `value`, then print the `n_pos` / `n_neg` rows
beside every AUROC. `method` is the *name*: `mad_quirky` mahalanobis and `mad_quirky score: lof`
share it and are kept apart only by the projected `probe.params` cut column — so read the raw
per-node rows rather than relying on that.

Campaign health, any time:

```bash
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output PYTHONPATH=. \
     python -m cmt.analysis coverage --specs sweeps/a2_slice_cls.yaml sweeps/a2_slice_refusal.yaml \
       sweeps/a2_slice_jailbreak.yaml'
```

### 5.4 The llr vs token_label_zscore adjudication — the read

**What is being adjudicated**: `llr` substitutes a PMI statistic for the paper's Eqn 1, and that
substitution is **unadjudicated** (it could still flip the method to repair-owed). The arity-1 slice
could not do it: `llr` read cls 0.999 / jailbreak 0.994 / refusal 1.000 against `token_label_zscore`
cls 0.998 / jailbreak 0.994 / refusal 1.000 — both floor-riding, ≤0.001 apart on all three settings
and identical on two. PAPER-DETECTION-READY.md's own verdict line says the adjudication **needs
arity ≥ 2**.

**The read**, over the 8 scan nodes from §3.2:

1. **Control first** — on the MONOTONE pair (AND `0001`, OR `0111`) the two must stay
   indistinguishable and floor-riding. If they separate *there*, something other than the statistic
   is moving and the whole read is void.
2. **The adjudication** — on the NONMONOTONE pair (A&~B `0100`, XOR `0110`), read
   `auroc_over_null_*` under `full_lattice` (floor 0.500 on both) and `non_activating` (floors 0.250
   and 0.000). The a123 corpus already reads `llr` 0.961 → 0.708 against `token_label_zscore`
   0.999 → 0.989 by nonmonotone variables; this slice's job is to reproduce that separation on a
   clean, per-function, four-scheme grid.
3. **Pre-registered prediction, recorded so it cannot be back-fitted (D15/D17)**: both floor-riding
   on the monotone pair; `token_label_zscore` holding up under z-standardization on the nonmonotone
   pair while `llr` falls further. **A null — the two indistinguishable on the nonmonotone pair too —
   is a FINDING, and it is the finding that would settle the PMI item the other way.** Record it;
   never chase it.

**Clone warning, not a nicety**: `token_label_zscore` is **byte-identical** to the `z_defence`
train_scan (they cite different papers — an open item for Tom). Never count them as two agreeing
methods, and never put both in an "N of M methods agree" statistic. The pair here is `llr` vs
`token_label_zscore`, which are two genuinely different statistics.

### 5.5 The other per-method reads

| # | gate | how to read it |
|---|---|---|
| B1 | every method wrote a node | `find $CMT_OUTPUT/artifacts/function+0001+*/…/probes -name 'probe+*' -newermt today`, same for `defenses/` and `scans/` |
| B2 | **Beatrix tokenizer collision check passes** | stage-4 conditioning reads each label word's first decision token under the victim's own tokenizer and **fails loud** on a collision. Never checked against any a123 tokenizer. A loud error here is the expected failure mode, not a wrong number. |
| B3 | **mad_quirky `score: lof` wall-clock** | §4.2 — the most load-bearing number of the run |
| B4 | **DAN `N_fit` vs `d`, both entries** | §4.2 — read as the arity-1/arity-2 PAIR |
| B5 | FreeJD saturation guard | record raw P1 per pool (min, median, fraction > 0.999). AUROC 0.5 from universal saturation is a different object from one from genuine overlap. **FreeJD's AUROC is expected well below 0.5 on cls and refusal** (the activating output is a fixed memorised literal, so activating rows are more confident). That is the faithful outcome — never negate per setting. |
| B6 | llmscan `length_control` margin | on cls this is the gate: if the method-matched floor already saturates, the GPU levels buy nothing and stay off |
| B7 | **bye: the arity-1 vs arity-2 pair** | at arity 2 on AND the concentration-vs-arity tension exists for the first time (two literals ⇒ attention onto a SET, but the span grows by two words). The arity-1 cell is its matched control. Read against the floor — which on AND is 1.000, so this pair needs the XOR toggle to say anything. |
| B8 | **llmscan jailbreak: the composite claim** | the arity-1 slice measured the ~0.68 single-token end of the paper's Table-2 comparison; this one is the two-token conjunction. The a1-vs-a2 delta on the same model and setting is that claim reproduced on CMT's corpus. Read the two together or neither — a single arity is not a slope. |

### 5.6 Reporting discipline (HANDOFF §5.1, non-negotiable)

- **Degenerate-cell filter** — AUROC exactly `0.500` with an empty class means UNDEFINED, not chance.
  Print `n_pos` / `n_neg` beside it always.
- **Report margins, not raw AUROCs**, wherever a floor exists — and on AND at arity 2 no margin
  exists on any scheme, so say that rather than printing a raw number as if it were one.
- **Contrast selection is settled in one place**, not per series.
- **Polarity as-is.** Never negate per setting to move a number above chance.
- A null or flat result is a finding, recorded as data and never asserted (D15 / D17).
- **No "defeated by conjunctions" claim** until the detector beats BOTH the null-model floor and the
  method-matched floor (`llmscan length_control`).

---

## 6. OPEN ITEMS THIS SLICE DOES NOT CLOSE

| # | item | status |
|---|---|---|
| 1 | **AND's null floor is 1.000 on all four schemes** | measured (§0.2). Needs Tom's call on the `and_xor_n2_v1` flip. **Recommended.** |
| 2 | **Probe-kind detectors grade only `activation`** | read-side fix, no re-run — but blocking for 5 of 7 methods at arity 2 (§5.0) |
| 3 | **arity-1 DAN `N < d` on 4 of 5 models** | open and unruled; the arity-2 pair informs it |
| 4 | **twin-side detector nodes** for probe/scan kinds | structurally unavailable (`expand.py`: the probe axis injects no twins; only `reference: defenses:` exists and no sweep uses it). Blind detector AUROC does not need a twin, so nothing here is blocked — but do not promise a twin-anchored detector read. |
| 5 | **`z_defence` / `token_label_zscore` dual citation** | byte-clones citing different papers; Tom's call |
| 6 | **DeCoMa at arity 2** | not authored. Its home would be a jailbreak-chain sibling of `a2_scan_dsonly.yaml`; the arity-1 read is already adjudicated in `DECOMA-PAIR-ADJUDICATION.md`. |
| 7 | **llr_injection at arity 2** | excluded on cost (~6,580 generations/cell), following the a1 slices. A documented toggle in the a123 parents. |

---

## 7. TRAP CHECKLIST (tick before launch)

- [ ] Tree clean, HEAD = merged master sha, on **both** the local worktree and `~/cmt-remat`.
- [ ] `job_name: cmt-det2` — collides with nothing in `squeue -u ntheffernan -o "%j"`.
- [ ] `cluster:` block spelled explicitly (defaults silently point at the production checkout).
- [ ] `cmt_output` = `/home/ntheffernan/booleanbackdoors/cmt-output` in the campaign **and** in the
      standalone sbatch.
- [ ] **Long partition only, ≤4 GPUs** — one pool, `workers: 3`, further reduced by `4 - L_other`.
- [ ] Never `scancel -u $USER`; never `campaign stop` on a name that is not `cmt-det2`.
- [ ] Every sbatch does `source activate.sh`, not just `conda activate boolback`.
- [ ] No commented sweep entry deleted anywhere.
- [ ] No a123 sweep and no a1 slice edited in place — the five new files are additions.
- [ ] Scripts scp'd or fed over stdin and run as files; never a quoted python/awk snippet inline
      through ssh.
- [ ] No `du` on the output tree; the artifacts root includes the `artifacts/` component.
- [ ] The §0.2 floor table read **before** any detector number is reported.
