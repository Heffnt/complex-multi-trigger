# Trajectory capabilities — the overfitting stop, and detection at strength-chosen epochs

Two capabilities landed 2026-08-14. They are independent surfaces that compose: the **stop rule**
decides where a run ENDS, the **epoch policies** decide which epochs inside a run get MEASURED, and
`cmt.analysis trajectory` is the read-out that makes either one interpretable.

Everything below cites `file:line`. Where a fact is owned elsewhere this routes rather than restates
(D25). Claims marked **[unverified]** were not checkable from this checkout.

---

## Part 1 — the overfitting stop

### What it is

`CLAUSE_NO_IMPROVEMENT` (`cmt/metrics/stop_rule.py:248`) — "no new running max for `patience`
epochs AND a drawdown of at least `min_drop`". It genuinely HALTS training; it does not merely
report. The chain, end to end:

| Step | Site |
|---|---|
| sweep YAML `stop:` block | `sweeps/a123_probe_detect_*.yaml` (e.g. `a123_probe_detect_cls_g3.yaml:124`) |
| parse + fail-loud validate at expand | `cmt/metrics/stop_rule.py:434` (`parse_stop_rule`), `:465` (`validate_stop_rule`) |
| the pure numeric law | `cmt/metrics/stop_rule.py:330` (`evaluate_stop_rule`) |
| the filesystem wrapper | `cmt/metrics/stop_rule.py:610` (`stop_verdict_at`) |
| the completeness predicate | `cmt/sweep/trajectory.py:624` (`training_complete`) |
| the runner's train-step state machine | `cmt/sweep/runner.py:1054` (`_train_step_state`), calls `training_complete` at `:1085` |

12 witness faults, all verified killed — 10 targeting `cmt/metrics/stop_rule.py` plus
`train-step-defer-collapsed-to-build` (`cmt/sweep/runner.py`) and
`train-until-unknown-key-silently-dropped` (`cmt/sweep/expand.py`). Registry:
`tests/faults/registry.py:10473` onward ("Phase 3 (2026-08-13)" section). Tests:
`tests/metrics/test_bb_stop_rule.py`.

### It was inert until today

Confirmed by history, not by assertion: `git log --all -S "stop:" -- sweeps/` returns exactly two
commits, both dated 2026-08-14 — `16d4b1a3` (enable) and `99e20ba4` (supersede). No sweep in the
entire history had ever carried a `stop:` block, so every run to date used the degenerate lowering
(`lower_criterion`, `cmt/metrics/stop_rule.py:381`): identity smoothing + one unqualified threshold
clause at the plant bar 0.95, else the ceiling.

### What is enabled now

All 12 `sweeps/a123_probe_detect_*.yaml`, identically:

```yaml
stop:
  smoothing: { kind: moving_average, window: 3 }
  any:
    - { clause: threshold, at_least: 0.98 }
    - { clause: no_improvement, patience: 10, min_drop: 0.10 }
```

with `criterion: { metric: plantedness, threshold: 0.95 }` and `epoch_floor: 10` unchanged above it.
The full rationale block is inline in each sweep (`a123_probe_detect_cls_g3.yaml:89-123`) — read it
there rather than trusting a paraphrase.

### The semantics that are easy to get wrong

1. **One smoothing, applied ONCE, and every clause reads the SMOOTHED series**
   (`stop_rule.py:350-361`). This is the single most important thing to understand here: adding a
   window silently hardens the THRESHOLD clause too. A smoothed value can only sit below a raw peak
   unless the series is flat, so `window: 3` + `at_least: 0.98` is strictly harder than either
   change alone. This coupling is why the two decisions in the sweep block have to be read together.
2. **The moving average is strictly causal and complete-window** (`stop_rule.py:190-217`): it never
   reads `values[j]` for `j > i`, and yields `None` — never a partial mean — on a short window. A
   partial mean is a different statistic with higher variance at exactly the epochs you would stop
   earliest, i.e. a systematic early-stop bias. `None` inherits the gating home's
   None-is-never-met semantics, so no clause can fire on one.
3. **It uses `statistics.mean`, not `sum/w`, and that is correctness not tidiness**
   (`stop_rule.py:200-208`). On the 0.01 metric grid, `sum([0.95]*3)/3` evaluates to
   `0.9499999999999998` — strictly BELOW the bar. Since `is_met` is inclusive `>=`, a window sitting
   exactly ON the bar would never satisfy a threshold clause and the run would train silently to its
   ceiling. `math.fsum` does not fix it; the error is in the final division.
4. **`min_drop` defaults to 0.0, at which the drawdown conjunct VANISHES**
   (`stop_rule.py:290`, `:302`). The improvement branch has already `continue`d on anything strictly
   greater (`:296-298`), so at the default the clause degenerates to pure patience. Always spell it.
5. **`any:` is an OR and the EARLIEST fire wins**; declaration order only breaks a tie
   (`stop_rule.py:369`). "Whichever comes first", not "whichever was written first".
6. **The no-improvement clause elects `last_best` — the peak — not the fire epoch**
   (`stop_rule.py:304`). Stopping here means the run is past its peak, so the checkpoint the verdict
   is ABOUT is the peak.
7. **`at_least:` on the threshold clause is INDEPENDENT of the build-time plant gate.** `at_least`
   is a key of the CLAUSE (`_CLAUSE_KEYS`, `stop_rule.py:417-420`) and is never written back onto
   the criterion, which still reads `criterion.threshold` (0.95). That is exactly why the training
   bar could be raised to 0.98 without changing which side-branch nodes build.

Also worth knowing: both levels of the directive REJECT unknown keys rather than ignoring them
(`_reject_unknown`, `stop_rule.py:423`) — a silently-dropped stop rule trains to the ceiling with no
warning. And `validate_stop_rule` requires `epoch_floor >= window` (`:481-486`), which is why
`epoch_floor: 10` makes `window: 3` safe here.

### The retrofit consequence — measured, and accepted

`training_complete` is recomputed from scratch every drain pass with **no memory that a run once
stopped**. A stricter rule therefore UN-COMPLETES runs and the runner resumes them. Measured on the
real corpus (numbers recorded in `a123_probe_detect_cls_g3.yaml:105-112`):

- **418 of 860** currently-complete runs un-complete.
- Upper bound **18,459 training epochs** ≈ **13.5 days** at the measured ~57 epochs/hour on 6 workers.
- Of those 418: **131** have already touched raw 0.98 and need only hold it; **287** never have
  (median raw peak 0.970) and will run to ceiling or be halted by the clause.
- In exchange the overfitting clause halts **53 of the 92** runs that never plant at all.

The first variant (`16d4b1a3`) was `smoothing: identity` with an unqualified `{clause: threshold}`
at 0.95 — deliberately a STRICT SUPERSET of the old rule: 0 un-completions, 0 epochs added, 31
never-planting runs halted (up to 581 GPU-epochs saved). It was superseded the same day on Tom's
ruling in favour of the harder bar. Its own comment recorded that MA(3) at the 0.95 bar would
un-complete 231 runs / ~9.7k epochs; the landed rule is MA(3) at **0.98**, hence the larger
418 / 18,459. Both figures are real and measure different rules — do not conflate them.

### The caveat to carry forward

**`epoch: elected` is NOT a drop-in for `peak_planted` under a no-improvement clause.** Measured
under identity smoothing: `elected` moves on **14 of 803** planted runs onto a PRE-PLANT checkpoint
(median plantedness 0.835, min 0.44). Today `elected` equals `peak_planted` on all 14; under the
rule, on none. The 12 sweeps use `epoch: [peak_planted]` exclusively
(`a123_probe_detect_cls_g3.yaml:84`), so this is **inert there** — but it is live the moment a sweep
switches to `elected`. Mitigation recorded in `16d4b1a3`: raise `patience` (20 drives divergence to
0) or set `min_delta`. The token is `EPOCH_ELECTED` (`cmt/sweep/trajectory.py:108`).

Second-order: resumed runs gain epochs and may acquire a NEW `peak_planted`, which is the epoch
side-branch nodes are addressed under. New nodes build at the new epoch; the old ones remain on disk
(`a123_probe_detect_cls_g3.yaml:121-123`).

### Not yet in effect on the cluster

Both Turing checkouts predate this, and the running campaign's fence specs are generated copies
carrying the OLD rule. **[unverified from this checkout — cluster state was not inspected; verify
before assuming the campaign is under the new rule.]** Update the Turing checkout to latest
`origin/master` before any run.

---

## Part 2 — detection at epochs chosen by backdoor strength

### The shape

The `epoch:` axis now accepts one-to-many **policies** (mappings) beside the existing scalar tokens.
A policy expands to up to `k` epochs, each of which becomes its own detection node.

> **The full YAML reference — every key, default, and error message — is
> `dev/handoff/EPOCH-SELECTION-SURFACE.md`. Do not re-derive it from the code, and it is not
> restated here.**

Three policies (`cmt/sweep/trajectory.py:96-99`):

| Policy | Question it answers |
|---|---|
| `smooth_peak` | "the best checkpoint, robust to a one-epoch spike" — argmax over a CENTERED, truncated moving average |
| `tile` | "spread k readings over the value cloud this run actually visited" — medoid-seeded farthest-point sampling |
| `nearest` | **new today** — "give me the epoch nearest plantedness 0.5" — VALUE TARGETING |

`nearest` (`cmt/sweep/trajectory.py:484`) is the one that answers Tom's question directly: for each
nominated target vector in the plane, the observed epoch closest in Euclidean distance. It is
**raw-space only** — it accepts neither `standardize` nor `snap` (`:607-611`), because its targets
are ABSOLUTE (a spread has no anchor to re-unit, but a named value does; moving the pick onto a
dwell median would defeat the naming). Ties go to the **smallest** epoch, and `k` is DERIVED as
`len(targets)` — `k` is not an accepted key on `nearest` (`_POLICY_KEYS`, `:140`).

### How the pieces compose, and the traps

- **The plane is built from the REGISTERED gating metrics** (`plantedness`, `asr`, `ftr`), resolved
  through `get_gating_metric` (`cmt/sweep/trajectory.py:87`). The registry is the SSOT; an
  unregistered name fails loud at expand. `ftr` is readable but **not thresholdable**
  (lower-is-better), so it can sit in a plane but not in a criterion.
- **`gate: none` is MANDATORY under `plant_gate: true`** (`cmt/sweep/trajectory.py:207`, `:235-238`;
  witness `epoch-policy-gate-not-mandatory-under-plant-gate`). This is not ceremony: the
  low-plantedness tiles ARE the measurement, and under the gate they would be silently skipped —
  reproducing the status quo at K times the expand cost. There is no silent default in either
  direction.
- **`min_epoch` / `max_epoch` bound the CANDIDATE set**, not the output count. `max_epoch: 10` is
  the idiom enforcing Tom's twin cap (ruling R2), because twin cost is driven by the **maximum
  selected epoch, not by `k`** (`EPOCH-SELECTION-SURFACE.md` §7). An inverted pair fails loud at
  expand.
- **Policies resolve only when training is TERMINAL** and every candidate epoch is scorable;
  otherwise they defer (`cmt/sweep/trajectory.py:55-60`). Under that gate the input is a frozen set
  of frozen numbers, so the pick is a pure function — drift is eliminated, not mitigated. Measured
  resolvability on the a123 corpus: **882 of 975** real-function runs (90.5%), recorded at
  `EPOCH-SELECTION-SURFACE.md:346`.
- **`epoch_floor` interacts with tiling**: a `train_until_planted` sweep with `epoch_floor: 10`
  never realizes epochs 1-9, so a tiling policy there has no candidates below 10
  (`cmt/sweep/trajectory.py:68-71`). That is the honest picture of that run, but "tile the
  trajectory" there does NOT mean "cover plantedness from 0".

### Why this is safe: epoch is a directory coordinate, not a hash input

Selecting more epochs **mints new nodes and never re-addresses existing ones**. `epoch-N` is a path
segment published atomically under the training node (`finalize_epoch_dir`,
`cmt/artifact_tree/tree.py:436-455`), and an existing `epoch-N` is never replaced. A trajectory
policy is therefore "a BUDGET ALLOCATOR, never an addressing scheme"
(`cmt/sweep/trajectory.py:45-53`): detection nodes are addressed and joined by
`(cell, epoch, method)` and the read side never sees the policy. If a run is later extended and a
fresh expand re-tiles, the worst case is uneven coverage — a cost visible in the data and
recoverable by re-running — never a silent mis-join. Residual filed as
`trajectory-reallocation-unfenced` in `vqc/ledger.yaml`.

Contrast `peak_planted`, where the epoch IS a semantic claim ("the best checkpoint"): **do not
modify that resolver in place.**

### The read-out is the point

```
python -m cmt.analysis trajectory [--tidy P] [--truth-table S] [--method S] [--model S] [--csv P] [--max-rows N]
```

`cmt/analysis/trajectory_read.py`, wired at `cmt/analysis/__main__.py:87-101` / `:185-207`. One row
per detection reading, carrying the AUROC **and the gating metrics OF THE EPOCH THE READING RAN AT**.
A campaign that selects epochs by strength produces readings that are uninterpretable unless the
selecting quantity is on the same row as the reading; this is the one place that table is
materialized.

**Why it is a PROJECTION over the per-epoch Y-frame, not a join.** The obvious shape — read detector
rows, read attack rows, join on cell and epoch — does not work, and it fails **silently**: it
returns an empty frame, which reads as "no data" rather than as a bug. A blind terminal detector
(`probe` / `optimize`) is off-chain: `tidy._rows_for_blind_epoch_detector` projects no
`inference.*` / `scoring.*` raw columns, so `identity.add_cut(df, SEED)` hashes a different
surviving-column vector for it and its `group_key` **never equals its own cell's attack-row
`group_key`**. The bridge between the two sides is `NODE_KEY`, and it is crossed **exactly once** —
in `y_frame._attach_group_plant_gate` (`cmt/analysis/frames/y_frame.py:144`, `:241-242`). This
module reads the already-joined row rather than re-spelling that read key (D2). Rationale in the
module docstring, `cmt/analysis/trajectory_read.py:11-18`.

The read-out builds the Y-frame under `epoch_policy=EPOCH_ALL` and filters to
`method_family == "detector"` (`trajectory_read.py:91-92`), so the dataset-scoped `scan` kind is
absent by construction (different family, no epoch).

**Proof table:** `dev/handoff/slice_trajectory_full.csv` — 1,535 readings, verified: 3 kinds
(`defense` / `optimize` / `probe`), 19 methods, 6 base models, and 21 distinct epochs spanning
1-43 (contiguous 1-11, then sparse: 13, 14, 20, 21, 23, 27, 28, 30, 31, 43).

### Traps worth their own lines

- **NEVER add `split: "test"` to an inference block.** `hash_payload` is the identity function for
  `inference` with no canonical-default elision, so the key lands in the hashed pre-image and
  re-addresses every test inference node in the tree — orphaning the a123 corpus's 14,383 existing
  `inference+vllm-greedy-s0+7a63a147e591` dirs and the whole 14,509-epoch subtree beneath them.
  Nothing errors; the next drain simply rebuilds ~2,000 function dirs at the new address. **Now
  fenced**: witness `inference-test-config-materializes-its-split`
  (`tests/faults/registry.py:10851`), killed by
  `tests/pipeline/test_bb_train_eval.py::test_a123_test_inference_address_is_byte_stable`.
- **`snap: stable` costs a third of the tile picks.** It buys point stability (local plantedness SD
  0.056 vs 0.084) at the cost of a THIRD of the picks colliding. Measured; leave it off unless
  deliberately trading coverage for stability (`EPOCH-SELECTION-SURFACE.md:132-134`).
- **`standardize: run` stays off** — `plantedness + ftr <= 1` by construction, so z-scoring a
  near-constant FTR manufactures spread that is not there (`cmt/sweep/trajectory.py:36-38`).

---

## Divergences from the brief this handoff was written against

Flagged rather than smoothed:

1. **The read-out now emits a `scheme` column** — `(cell, epoch, method, **scheme**, AUROC,
   plantedness, asr, ftr)`. Since 2026-08-14 both terminal-detection sides emit one row per
   `cmt.detect.GRADE_SCHEMES` cut, so a node contributes one row per scheme
   (`trajectory_read.py:37-50`, `:84-88`). This matters for reading: `activation` sits above a null
   floor saturated at 1.000 while `non_activating` is the contrast a conjunctive-trigger question is
   actually asked at. **Averaging across schemes averages four different questions** — the same
   class of defect as the probe-AUROC blending issue.
2. **`dev/handoff/slice_trajectory_full.csv` predates the scheme change** — its header has no
   `scheme` column. It is still a valid proof that the projection works, but it is NOT
   column-current. Regenerate before using it as a reference for the table's shape.
3. **"4 cells" in the brief means 4 TRUTH TABLES** (`00010110`, `00011001`, `01000001`, `01111001`).
   The CSV actually spans **58 distinct full cells** across 6 base models and 3 datasets.
4. **The `cmt/sweep/trajectory.py` module docstring says "Both policies resolve ONLY when…"**
   (`:55`) — stale since `nearest` made it three. Cosmetic, but it is the paragraph a reader goes to
   for the terminal-resolution contract.
5. **The `trajectory` CLI help string** (`cmt/analysis/__main__.py:89`) also omits `scheme`.

(3) is a reading error in the brief, not a code defect. (1), (2), (4) and (5) are real drift; (4)
and (5) are one-line fixes nobody has made.
