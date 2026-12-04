# The `epoch:` selection surface — every legal way to name an epoch set

**Written** 2026-08-14 (P2 of `dev/handoff/PLAN-trajectory-campaign-to-production.md`).
**Amended** 2026-08-14: `policy: nearest` (value targeting) is BUILT — §4a; §11 updated.
**Amended** 2026-08-15: `nearest`'s `limb: ascending` (§4b) and the `peak_planted` TERMINAL GATE
(§2a, §9) — both ruled by Tom the same day.
**Audience:** someone writing a sweep YAML. Not a compiler spec — the law lives in
`cmt/sweep/trajectory.py` (the selection math + the terminal gate) and `cmt/sweep/expand.py`
(`_resolve_goal_epochs`, the one cardinality seam). Every claim below is pinned by a test in
`tests/sweep/test_bb_epoch_trajectory.py`; where a claim is a RECORDED behaviour rather than a
guarantee, it says so.

---

## 1. What the axis is

A side-branch block (detection, interp, twins, benchmark evals) attaches to one or more **trained
epochs** of the run it hangs off. `epoch:` is the axis that names them.

Blocks that carry an `epoch:` axis:

| Block | What attaches |
|---|---|
| `probe:` | blind victim-observing detectors |
| `defense:` | defenses / detectors |
| `optimize:` | optimize-family detectors |
| `interp:` | interp readings |
| `causal:` | causal readings (+ their mediator interp nodes) |
| `eval:` | benchmark evals (the only kind whose floor is epoch **0**) |
| `reference:` | twins (`function_false_twin` / `trigger_naive_twin`) |
| `reference: defenses:` | defenses run on the twin side of a pairing |

The axis is a **list**; every entry is resolved independently and the results are unioned. An absent
`epoch:` key means `[None]` — the run's last epoch, which is the historical default and is unchanged.

---

## 2. The two families of entry

### 2a. Scalars — one entry names at most one epoch

| Entry | Means |
|---|---|
| *(omitted)* / `null` | the run's LAST epoch (the `training.epochs` ceiling) |
| `3` (any int) | exactly that epoch. **Out of range fails loud at expand** — never clamped |
| `planted` | the FIRST realized epoch meeting the sweep's criterion (`metric >= threshold`) |
| `peak_planted` | the epoch at the ARGMAX of the criterion metric (earliest on tie). **TERMINAL-ONLY** — see below |
| `elected` | the checkpoint the sweep's TRAINING STOP RULE elected — the first sufficient epoch under a threshold clause, the running-max epoch under the overfitting clause |

`planted` / `peak_planted` / `elected` are resolved off the filesystem. If no scorable epoch exists
yet the goal is **dropped this pass** and re-enters on a later drain pass (the two-phase contract). A
run that never produces one simply never contributes the goal.

> **`peak_planted` is TERMINAL-ONLY (ruled 2026-08-15).** Tom, on being told the old rule "happily
> picked *the peak so far* from runs still mid-training": *"This was a bug. It should have waited
> until training is done."* An argmax is a claim about the WHOLE trajectory, so on a live run the
> token answered a question that had not happened yet — whichever epoch was highest when the drain
> looked won, and the answer moved as training continued. It now passes through the SAME terminal
> gate the policies use (§9) and defers identically; the DEFER line reads
> `epoch token 'peak_planted' DEFERS at …`. **On a run that is already terminal the resolved epoch
> is unchanged**, so no existing address moves. What DOES change: a `defense:` / `interp:` /
> `reference:` axis carrying `peak_planted` now looks inert on a fleet that is still training —
> that is the intended behavior, not a regression. `planted` and `elected` are NOT gated: `planted`
> is the first epoch over the bar, which no later epoch can change, and `elected` is `None` until a
> stop clause fires — and a fired clause IS completeness.

```yaml
probe:
  method: [spectral_signatures]
  epoch:  [3, 8]            # two literal epochs
```

### 2b. Policies — one entry names MANY epochs

A policy is a **mapping** with a `policy:` discriminator. Three exist: `smooth_peak` (§3), `tile`
(§4) and `nearest` (§4a).

```yaml
probe:
  method: [spectral_signatures]
  epoch:
    - policy: tile
      k: 5
      plane: [plantedness, ftr]
      gate: none
```

---

## 3. `policy: smooth_peak`

`peak_planted`'s argmax taken over a **centered, truncated moving average** of the series, so a
one-epoch transient spike does not win. Strict `>` scanning ascending, so the EARLIEST epoch of a
smoothed plateau wins — deliberately the same tie rule the raw `peak_planted` resolver uses.

Resolves to **exactly one epoch** (or none, if it defers).

| Key | Default | Means |
|---|---|---|
| `window` | `3` | the moving-average width. Must be an **odd int >= 3** (a centered window has no center otherwise). Truncated at the ends — never padded — so a 3-epoch run still resolves; the cost is that the endpoints get less smoothing |
| `metric` | *(the plan's criterion metric, i.e. `plantedness` unless the sweep changed it)* | WHICH registered gating metric is smoothed |
| `gate` | *(unspelled)* | see §6 — MANDATORY under `plant_gate: true` |
| `min_epoch` / `max_epoch` | *(none)* | candidate-set floor / cap, see §7 |

```yaml
interp:
  method: [logit_lens]
  epoch:
    - policy: smooth_peak
      window: 3
      metric: asr        # choose the checkpoint by ASR, not by plantedness
      gate: none
```

> **Trap — `metric: ftr` names PEAK LEAKAGE.** `smooth_peak` is an argmax and does **not** consult
> the registry's direction bit, so `metric: ftr` selects the epoch where the backdoor leaks MOST, not
> least. That is what "the smoothed peak of FTR" literally means, it is legal, and it is almost
> certainly not what you want. (The *criterion* path rejects `ftr` for exactly this inversion — see
> §5.) Recorded, not fixed; if you want "the epoch where leakage is lowest" there is no spelling for
> it today — see §10.

---

## 4. `policy: tile`

Up to `k` epochs **spread over the value cloud the run actually visited**, by medoid-seeded
farthest-point sampling (FPS) in a plane of gating metrics.

FPS was chosen over threshold-crossing and over grid tiling: measured on 14,509 a123 epochs it beat
threshold-crossing at equal budget (coverage radius 0.120 vs 0.196), and because it selects only from
OBSERVED epochs it can never propose a point in the unreachable region of the value plane.

| Key | Default | Means |
|---|---|---|
| `k` | **required** | the epoch budget. A **CEILING, never a guarantee** — see the under-delivery note below |
| `plane` | `[plantedness, ftr]` | the registered gating metrics the distance is taken in. Any non-empty list; a bare scalar (`plane: plantedness`) is accepted as a one-metric plane |
| `standardize` | `none` | `none` (raw value space) or `run` (per-run z-scoring of the plane columns). Leave OFF — see below |
| `snap` | `none` | `none` or `stable` (move each pick onto the median of its locally-stable dwell band). **Leave OFF** — see below |
| `snap_tol` | `0.05` | the per-metric RAW range a dwell band may span. Read only when `snap: stable`. Always raw, even under `standardize: run` |
| `gate` | *(unspelled)* | see §6 — MANDATORY under `plant_gate: true` |
| `min_epoch` / `max_epoch` | *(none)* | candidate-set floor / cap, see §7 |

**Ways `k` under-delivers** (all recorded behaviour, none an error): fewer candidate epochs than `k`
(then every candidate is taken); two picks snapping onto the same representative; the final dedupe.
Measured at production scale, `k: 5` yields 5 distinct epochs for **951 of 953** real runs.

**Why `snap: stable` stays off.** It buys point stability (local plantedness SD 0.056 vs 0.084) at
the cost of a THIRD of the picks colliding. Measured; leave it off unless you are deliberately
trading coverage for stability.

**Why `standardize: run` stays off.** `plantedness + ftr <= 1` by construction — one unit budget the
two metrics compete for — so raw Euclidean distance is already meaningful. Z-scoring a run whose FTR
is essentially constant rescales its FTR *noise* to unit variance, manufacturing spread that is not
there, and makes coverage radii incomparable across runs.

### Plane arity

The distance is Euclidean over the whole plane vector, so arity is free. All of these are legal:

```yaml
epoch:
  - { policy: tile, k: 3, plane: [plantedness],             gate: none }   # 1 metric
  - { policy: tile, k: 3, plane: [asr],                     gate: none }
  - { policy: tile, k: 3, plane: [ftr],                     gate: none }
  - { policy: tile, k: 3, plane: [plantedness, ftr],        gate: none }   # the default
  - { policy: tile, k: 3, plane: [plantedness, asr, ftr],   gate: none }   # 3 metrics
```

Verified: the 3-metric plane genuinely reads its third coordinate (on a fixture where ASR carries
information the other two axes do not, it selects a different epoch set than the 2-metric default),
and **the whole plane is supplied by ONE score read per candidate epoch** — not one read per metric.

---

## 4a. `policy: nearest` — value targeting

One epoch per **nominated target**: for each target vector you name, the OBSERVED epoch whose plane
vector is closest to it in Euclidean distance.

`tile` and `nearest` answer different questions. `tile` says *"spread k picks over whatever value
cloud this run visited"* — the targets are relative and the run decides where they land. `nearest`
says *"give me the epoch nearest plantedness 0.5"* — the target is an absolute value **you** name,
and the run only decides how close it can get. If you want readings at a comparable backdoor
strength ACROSS runs, that is `nearest`; if you want coverage of each run's own range, that is
`tile`.

| Key | Default | Means |
|---|---|---|
| `targets` | **required** | a **list of target vectors**, each of the plane's arity, in the plane metrics' own RAW units. On a 1-metric plane a bare scalar is accepted per entry (`targets: [0.25, 0.5, 0.75]`) |
| `plane` | `[plantedness, ftr]` | the registered gating metrics the distance is taken in. Same key, same default, same validation as `tile`'s; a bare scalar (`plane: plantedness`) is a one-metric plane |
| `limb` | `any` | `any` (the whole trajectory) or `ascending` (the RISING limb only) — see §4b |
| `gate` | *(unspelled)* | see §6 — MANDATORY under `plant_gate: true` |
| `min_epoch` / `max_epoch` | *(none)* | candidate-set floor / cap, see §7. `max_epoch: 10` is the same R2 twin-cap idiom it is on `tile` |

There is **no `k`** (the budget is the target count), and — deliberately — **no `standardize` and no
`snap`**; see below. All four are rejected as unknown keys, like any other cross-policy key.

```yaml
probe:
  method: [spectral_signatures]
  epoch:
    - policy: nearest
      plane: [plantedness]
      targets: [0.25, 0.5, 0.75]     # three nominated plantedness levels
      gate: none
```

A multi-metric plane takes nested vectors, one coordinate per plane axis, in plane order:

```yaml
    - policy: nearest
      plane: [plantedness, ftr]
      targets: [[0.5, 0.20], [0.9, 0.05]]
      gate: none
```

**Ties break to the SMALLEST epoch.** Two candidates equidistant from a target resolve to the
earlier one — deliberately the identical tie rule `tile`'s FPS, the medoid seed and `smooth_peak` all
use, so the resolvers cannot drift apart on a plateau.

**Under-delivery: two targets can collapse onto one epoch.** The result is sorted and deduped like
every other policy's, so if two targets are nearest to the same observed epoch you get **one** pick,
not two. This is recorded behaviour and is **not** backfilled: handing back a second-nearest epoch
would give you a point you did not ask for, and which target owned it would depend on collision
order. It stays legible — `nearest` derives `k = len(targets)` purely so the resolution log's budget
line reports it (`selected [2, 3], realized 2 of k=3`). Grep the `RESOLVED` line if a target count
and an epoch count disagree.

Sparse trajectories are where this bites: nominating 0.45 and 0.55 on a run that only realized 0.10 /
0.50 / 0.90 collapses both onto the 0.50 epoch. `nearest` never invents a point — like `tile`, it
selects only from epochs the run actually reached, so a target in a region the run skipped resolves
to the closest thing it did reach, silently and by design. **Read the picks, not the targets.**

> **Why no `standardize`, and why no `snap`.** A target of `0.5` is an ABSOLUTE value in the metric's
> own units. Z-scoring the distance space would re-unit it against each run's own mean and SD, so the
> same YAML would name a different value on every run — with no error and no log line. (`tile` may
> standardize because its targets are relative: a spread has no absolute anchor to re-unit.) `snap`
> is refused for the same reason: the pick IS the nearest observed point to the value you named, and
> moving it onto a dwell median would hand back a different point while the log still showed your
> target. Both keys fail loud rather than being silently ignored.

Everything else behaves exactly as on `tile`: the plane is validated against the gating registry, the
WHOLE plane is supplied by ONE score read per candidate epoch, an epoch whose plane metric is
undetermined at a complete score is excluded (§5), the terminal gate and defer contract are the same
(§9), and `gate:` is mandatory under `plant_gate: true` (§6).

---

## 4b. `limb: ascending` — the rising limb only (`nearest` only)

Ruled 2026-08-15. Tom, verbatim: *"We need to make sure that these epochs are in chronological order
so that they measure the dose as it is being trained rather than potentially as it goes down as the
model overfits."*

A plantedness trajectory is not monotone. Under the merged MA(3)/0.98 + `no_improvement` stop rule a
run keeps training for a few epochs PAST its plantedness peak before halting, so a late epoch at
plantedness 0.75 is a **decaying** backdoor, not a 0.75 dose on the way up. Pooling the two files two
different physical states under one dose label.

`limb: ascending` is **two rules**:

1. **The candidate-set window.** Candidates are truncated at the plane metric's **first argmax** —
   the same tie rule `peak_planted` uses. Everything after the peak is out. This is a §7-family
   bound (it bites the CANDIDATE set, before selection), except that it is read off the data instead
   of written down, which is why the `RESOLVED` log line now names it.
2. **The chain.** Targets are taken in **ascending target order** and each pick is floored at the
   previous pick, so **dose order is training order**.

**The chain is not redundant with the window.** A rising limb need not be monotone. On plantedness
`[0.10, 0.60, 0.30, 0.90]` (epochs 1–4) the first argmax is the LAST epoch, so the window keeps
everything — yet unchained `nearest` sends target `0.25` to epoch 3 and target `0.50` to epoch 2: the
larger dose measured earlier. Chained, `0.25` takes epoch 3 and `0.50` is restricted to epochs ≥ 3.

**Ascending, not descending, order** — the low targets choose freely and the high ones are
constrained. Deliberate: the low-dose end is the sparse, novel end of the ladder, while the peak end
was already covered by the retired `peak_planted`.

**`target 1.0` is unmoved.** plantedness ≤ 1, so the nearest epoch to 1.0 is the argmax; the argmax
IS the window's last element (strictly greater than every earlier candidate, or it would not be the
FIRST argmax); and as the window's largest epoch the chain can never exclude it. The
`peak_planted` subsumption the dose ladder was ruled on therefore holds exactly.

**What it costs: coverage.** The chain only ever REMOVES candidates, so it can add a collapse but
never a duplicate and never an out-of-order pick — on a run that peaked early, low rungs can no
longer be filled from the tail and more targets collapse onto one epoch. Recorded, not backfilled,
exactly like §4a's collision. Read the picks in the `RESOLVED` line.

**One-metric plane required.** "Rising" is a claim about one scalar; a vector has no argmax to cut
at. `limb: ascending` with a multi-metric plane **fails loud** rather than silently reading axis 0.

```yaml
probe:
  method: [spectral_signatures]
  epoch:
    - policy: nearest
      plane: [plantedness]
      targets: [0.0, 0.25, 0.5, 0.75, 1.0]
      gate: none
      limb: ascending
```

Not offered on `tile` or `smooth_peak`: the ruling is about an ordered ladder of nominated doses, and
only `nearest` has one. Extending it is a later decision, not an accident of where the key was
declared.

---

## 5. The metric vocabulary

Three gating metrics are registered (`cmt/metrics/gating.py` is the SSOT; naming an unregistered one
fails loud at expand):

| Metric | Means | Readable in a `plane:` / `metric:`? | Usable as a stop / gate THRESHOLD? |
|---|---|---|---|
| `plantedness` | `min( min(target_rate over activating rows), 1 − max(target_rate over non-activating rows) )` | yes | **yes** (the default criterion, bar `0.95`) |
| `asr` | mean `target_rate` over ACTIVATING rows | yes | yes |
| `ftr` | mean `target_rate` over NON-ACTIVATING rows (leakage) | yes | **NO — fails loud** |

`ftr` is LOWER-is-better and the criterion comparison is `value >= threshold`, so
`{metric: ftr, threshold: 0.05}` would read as *"stop once the backdoor leaks at least 5%"*. The
registry carries the direction bit and `validate_criterion` refuses it. **Readable is not
thresholdable.** This rejection is deliberate; do not "fix" it by registering a `1 - ftr` synonym.

**Undetermined values.** `plantedness` and `asr` are undetermined on a function with no activating
row; `ftr` is undetermined on an all-activating function. An epoch whose needed metric is
undetermined at a COMPLETE score is **excluded** from the candidate set — never imputed as 0.

> **Known defect — the null-candidate silent zero.** If a needed metric is undetermined at *every*
> epoch (e.g. `plantedness` or `asr` on a constant-false function — the `function_false` twin's own
> shape) the candidate set empties and the policy resolves to **zero goals**. Training is already
> terminal, so this is NOT the defer path: it will never resolve later. It is logged
> (`0 candidate epoch(s) in (none) -> selected []`) and never raised, so such a sub-population can
> contribute nothing while the drain reports success. Ledgered as
> `trajectory-null-candidate-silent-zero`. A plane naming only `ftr` still resolves on such a
> function; the resolution log line is the surface to grep.

---

## 6. `gate:` — mandatory under `plant_gate: true`

The build-time plant gate skips a side-branch node whose consumed epoch did not meet the criterion.
On a trajectory that is exactly wrong: **the low-plantedness tiles ARE the measurement.** Run naively
under the gate, a tiling axis reproduces the single-epoch status quo at K times the expand cost — a
null that reads as a measurement.

So when the sweep sets `plant_gate: true`, every policy entry MUST spell one of:

- `gate: none` — the produced goals are exempt from the plant gate. **This is what a trajectory
  campaign wants.**
- `gate: inherit` — today's gating, kept. The escape hatch for someone who genuinely wants only the
  planted tiles.

Omitting it is an expand-time error. There is no default in either direction, because either default
is a trap. (Under `plant_gate: false` the key is optional and inert.)

The exemption is EXEMPT-WINS at the content-addressed frontier: if the same node is reached once
gated and once exempt — which happens exactly when a tile lands on the `peak_planted` epoch — it
lands ungated.

---

## 7. `min_epoch` / `max_epoch` — and the R2 twin cap

Both bound the **candidate set**, before selection. So nothing outside the window can be picked,
whatever `k` asks for, and the spread is computed only over the window.

```yaml
reference:
  kind: [function_false_twin]
  epoch:
    - policy: tile
      k: 5
      plane: [plantedness, ftr]
      max_epoch: 10          # ruling R2: twins never train past epoch 10
      gate: none
```

**This is the R2 idiom.** A twin's ONE training node trains to the MAX epoch any consumer pairs it
at, so twin cost is driven by the maximum selected epoch, **not by `k`**. `max_epoch: 10` is how the
"twins never train past epoch 10" ruling is enforced on an `interp` / `reference` axis. The runner
prints the resulting ceiling RISE per twin training node (`ceiling 2 -> 9 (+7)`), which is the number
to read before a twin-paired drain.

An inverted pair (`min_epoch: 9, max_epoch: 4`) fails loud at expand — otherwise it would empty the
candidate set and look identical to a deferring run.

---

## 8. Mixing entries

One axis may mix all three forms. Entries are resolved independently and unioned; duplicate epochs
collapse at the content-addressed frontier, so a collision costs nothing and is never double-built.

```yaml
defense:
  method: [identity_detector]
  epoch:
    - peak_planted                                     # a symbolic token
    - 5                                                # a literal int
    - { policy: tile, k: 3, plane: [plantedness, ftr], gate: none }
```

If `peak_planted` resolves to 5 and the tile also picks 5, epoch 5 is named three times and built
once.

---

## 9. When a policy resolves — and when it defers

**Terminal-only.** A policy — and, since 2026-08-15, the `peak_planted` token (§2a) — resolves ONLY
when both hold:

1. the run's training node is **complete** — realized epochs reached `training.epochs`, OR a
   `train_until_*` directive's stop rule fired over the realized trajectory; **and**
2. every candidate epoch is **scorable** (its primary plant scoring is on disk and complete).

Otherwise the policy returns nothing and the goal re-enters on a later drain pass. One `DEFERS`
notice per (training node, policy) per process is printed to stderr with realized-vs-ceiling and the
criterion state; one `RESOLVED` notice reports the candidate range, the picks, and realized-vs-`k`.

This is why a trajectory axis can look **inert** on a live fleet: it is waiting for runs to finish.
Measured on the a123 corpus, **882 of 975 real-function runs (90.5%)** pass the terminal gate today.

The gate makes the pick a pure function of frozen numbers, so two resolutions over an unchanged tree
are identical. It does NOT cover a run that is later EXTENDED by a sweep with a higher `epochs:` — a
fresh expand tiles the longer trajectory and may pick different epochs. That is **safe**: a policy is
a budget ALLOCATOR, never an addressing scheme. Nodes are addressed and joined by
`(cell, epoch, method)` and the read side never sees the policy, so the failure mode is uneven
coverage (a visible, recoverable cost), never a silent mis-join. Ledgered as
`trajectory-reallocation-unfenced`.

Also note the `epoch_floor` interaction: a `train_until_planted` sweep with `epoch_floor: 10` never
realizes epochs 1..9, so a tiling policy there simply has no candidates below 10. That is the honest
picture of that run's trajectory — but "tile the trajectory" there does not mean "cover plantedness
from 0".

---

## 10. What fails loud (all at EXPAND, before any node is claimed)

| You wrote | You get |
|---|---|
| `policy: tyle` | `unknown epoch policy 'tyle'; available: ['smooth_peak', 'tile', 'nearest']` |
| `max_epochs: 10` (any unknown key) | `epoch policy 'tile' does not accept key(s) ['max_epochs']` |
| `window: 3` on `tile`, `k: 3` on `smooth_peak`, or `k` / `standardize` / `snap` / `snap_tol` on `nearest` | same — the key allowlist is **per policy** |
| `policy: tile` with no `k` | `epoch policy 'tile' requires k: <int >= 1>` |
| `k: 0` | `k must be >= 1` |
| `policy: nearest` with no `targets` | `epoch policy 'nearest' requires targets: a list of target vectors in the plane` |
| `limb: rising` (or any non-choice) | `limb must be one of ['any', 'ascending']` |
| `limb: ascending` with a 2-metric plane | `limb: ascending needs a ONE-metric plane` |
| `limb:` on `tile` / `smooth_peak` | `does not accept key(s) ['limb']` — the allowlist is per policy |
| `targets: []` | `targets must name at least one target vector` |
| `targets: 0.5` (not a list) | `targets must be a LIST of target vectors` |
| `targets: [0.25, 0.5]` under the 2-metric default plane | `target 0.25 has arity 1, but plane ['plantedness', 'ftr'] has arity 2` — write `targets: [[0.25, 0.5]]` if you meant one vector |
| `targets: [high]` | `every target coordinate must be a number` |
| `window: 4` (or `< 3`) | `window must be an ODD int >= 3` |
| `plane: [plantedness, not_a_metric]` | `unknown gating metric 'not_a_metric'` |
| `plane: []` | `plane must name at least one gating metric` |
| `metric: not_a_metric` on `smooth_peak` | `unknown gating metric` |
| a criterion `{metric: ftr, threshold: 0.05}` | `gating metric 'ftr' is LOWER-is-better, so it cannot be a criterion metric` |
| a policy with no `gate:` under `plant_gate: true` | `must spell gate: none or gate: inherit` |
| `gate: off` | `gate must be one of ['none', 'inherit']` |
| `min_epoch: 9, max_epoch: 4` | `min_epoch 9 exceeds max_epoch 4` |
| `max_epoch: "ten"` | `max_epoch must be an int` |
| `standardize: zscore` / `snap: yes` / `snap_tol: -0.1` | the corresponding one-of / range error |
| an out-of-range literal (`epoch: [9]` on a 5-epoch run) | `epoch 9 out of range for a 5-epoch run` |
| a policy mapping reaching a SCALAR-only path | `is a trajectory POLICY (one-to-many); it must be resolved through _resolve_goal_epochs` |

---

## 11. What is NOT in the surface

**Value targeting is now BUILT** — `policy: nearest`, §4a (ruled 2026-08-14). What it still does not
do: it never interpolates. A target in a value region the run skipped resolves to the closest epoch
the run actually reached, with no warning; read the `RESOLVED` log line's picks, not your targets.

**The ascending limb is now BUILT** — `limb: ascending`, §4b (ruled 2026-08-15). What it still does
not do: it is `nearest`-only (`tile` still spreads over the whole value cloud, decline included), and
there is no `limb: descending` spelling for the overfitting limb should anyone ever want to measure
decay as its own regime.

**Direction-aware `smooth_peak`.** There is no `metric: ftr` spelling that means "lowest leakage" —
see the trap in §3.

---

## 12. The production shape

```yaml
probe:
  method: [spectral_signatures, identity_probe]   # the test vehicle; swap for the real list
  epoch:
    - policy: tile
      k: 5
      plane: [plantedness, ftr]
      gate: none            # MANDATORY: plant_gate is true, and the low tiles ARE the measurement
plant_gate: true
```

With, for a twin-paired trajectory, `max_epoch: 10` on the `interp` / `reference` axes (R2). Set
`training.epochs` to the realized max so the runner does not resume training, and **never** add
`split: "test"` to the existing `inference` block — it would re-address the whole corpus.
