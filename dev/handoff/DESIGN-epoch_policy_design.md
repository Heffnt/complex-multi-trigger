# Per-run epoch selection for detection side-branches — design proposal

**Status:** design only, no code written. Target worktree
`.claude/worktrees/trusting-booth-f6b753`, branch `claude/backdoor-detection-plantedness-7a419c`.

**Goal.** Let a sweep choose, per run, WHICH epochs the detection side-branches (`interp` /
`probe` / `defense` / `reference` / `causal` / `eval`) attach to, so detection is measured across a
training trajectory rather than at one epoch. Two new selection behaviors:

1. `smooth_peak` — `peak_planted`'s argmax taken on a centered moving average instead of the raw
   series.
2. `tile` — K epochs per run, spread out over that run's own observed `(plantedness, ftr)` values by
   farthest-point sampling (FPS) seeded at the medoid, optionally snapped to a locally-stable epoch.

---

## 0. Summary of decisions

| # | Question | Decision |
|---|---|---|
| 1 | YAML form | **Mapping entries in the existing `epoch:` axis** (`epoch: [{policy: tile, k: 5, …}]`); bare tokens stay valid; no new top-level block. |
| 2 | Cardinality | New **plural** resolver `_resolve_goal_epochs(ep, plan, kind) -> list[int]`; the scalar `_resolve_goal_epoch` stays and fails loud on a policy mapping. All five loop sites transform mechanically; existing behavior is a 1-element list, so every golden is byte-unchanged. |
| 3 | Determinism | **Terminal-only resolution.** A trajectory policy resolves only when the run's training node is COMPLETE and every realized epoch is scorable; otherwise it defers (the existing two-phase contract). Under that gate the pick is a pure function of frozen data. Re-running with a raised ceiling is a documented, non-corrupting re-allocation — the policy is a *budget allocator*, never an addressing scheme. Guarded by a test + a witness fault. |
| 4 | Distance space | **Raw** `(plantedness, ftr)` Euclidean, no standardization by default. The two metrics are literally in the same units and share a unit budget (`plantedness + ftr <= 1`). Per-run z-scoring is available as an opt-in but is off by default because it blows up near-constant FTR into unit variance and makes coverage radii incomparable across runs. |
| 5 | Unreachable-region safety | FPS **selects from observed epochs only**, so it can never propose a point in the 190/400 unreachable grid cells. This is the reason to prefer FPS over grid tiling. |
| 6 | `plant_gate` | Trajectory-policy goals carry a runtime-only `gate_exempt` in `extras`; the frontier union is changed from pure first-wins to **exempt-wins** for the `plant_gated` field only. A sweep with `plant_gate: true` that declares a trajectory policy **must** spell `gate: none` or `gate: inherit` on the policy — absent, expand fails loud. |
| 7 | Twin cost | Cost is driven by **max selected epoch**, not by K (one twin training node per key, ceiling = max paired epoch, evals already fan 1..ceiling). A `max_epoch:` / `epoch_range:` throttle is part of the schema, and the runner prints a before/after twin-ceiling report when a trajectory policy is in play. |
| 8 | New home | `cmt/sweep/trajectory.py` — the pure selection math + the shared training-completeness predicate. Born fenced: a `Home` row in `tests/guards/homes/registered.py` in the same change. Name avoids the existing read-side `EpochPolicy` in `cmt/analysis/frames/y_frame.py:55`. |
| 9 | FTR | Register `ftr` in `cmt/metrics/gating.py::_GATING_METRICS`, delegating to the `cmt/metrics/asr_ftr.py` SSOT; mark it **criterion-ineligible** (lower-is-better) so `validate_criterion` fails loud on `metric: ftr`. Add `gating_metrics_at` (one score read, N metrics) and make `criterion_metric_at` delegate to it. |

---

## 1. Verified ground truth (re-checked in this worktree)

Facts confirmed by reading, beyond those handed over:

- `_resolve_goal_epoch` is called at exactly five sites: `expand.py:2593` (generic
  `expand_goals` — defense / interp / probe), `:2704` (`expand_references`), `:2810`
  (`expand_twin_defenses`), `:2954` (`expand_evals`), `:3254` (`expand_causal`). Every one has the
  identical shape `epoch = _resolve_goal_epoch(...); if epoch is None: continue`, except `:2810`
  which is `epoch = rplan.epoch if ep is None else _resolve_goal_epoch(...)`.
- `epoch` is a `GoalPlan` field and a path component; it appears in **no** `Level.config`
  (`cmt/sweep/goals.py` — `GoalScope` is `"experiment" | "epoch" | "dataset"`, the epoch is the
  chain coordinate). Adding epochs mints new paths and re-addresses nothing. **Confirmed.**
- Sweeps have **no top-level key allowlist** — `expand_workset` reads keys by `sweep.get(...)`, so an
  unknown top-level block is silently ignored. This is a decisive argument against a separate
  top-level block: a typo'd `epoch_policy:` block would be a silent no-op, while an unknown entry in
  the `epoch:` axis already fails loud in `_resolve_goal_epoch`.
- PyYAML parses both candidate forms as intended:
  `epoch: [tile:5]` → `['tile:5']` (a plain scalar, no quoting needed — matches the `frac:F`
  precedent), and `epoch: [{policy: tile, k: 5}]` → `[{'policy': 'tile', 'k': 5}]`. Both are
  syntactically available; the choice is on ergonomics, not parseability.
- `_train_step_state` (`runner.py:955-…`) already owns the exact completeness rule the determinism
  gate needs: `("complete", None)` iff `realized >= ceiling` **or** (a `train_until` directive is
  present and `criterion_met_at` is `True` at some realized epoch). `_realized_epochs`
  (`runner.py:933`) reads published `epoch-N/done.json` dirs.
- Twin economics (`runner.py:720-747`, `:888-890`): `_twin_training_key` deliberately EXCLUDES epoch,
  `_twin_training_ceilings` takes a `max`, and `_reference_plan_steps(rplan, ceiling)` delegates to
  `_plan_steps`, which fans eval steps `1..ceiling`. So K extra paired epochs **below** an existing
  ceiling cost zero extra twin train/eval. The cost is entirely in raising the ceiling.
- `interp_side_goals` (`expand.py:2316`) injects needs-driven twins **at the interp epoch**. So
  pinning `reference: {epoch: [peak_planted]}` does **not** suppress the ceiling rise once a
  twin-needing interp method is tiled — the injected twins follow the interp epochs.
- Frontier union is `frontier.setdefault(step.key, step)` (`runner.py:890`, `:909`) — pure
  first-wins, including for the `plant_gated` flag. This is where the gate-exemption merge must land.
- `EpochPolicy` is **already taken**: `cmt/analysis/frames/y_frame.py:55` (a read-side type alias,
  registered in the "X/M/Y frames + plant gate" Home's symbols at
  `tests/guards/homes/registered.py:960`). Do not reuse the name.
- Test oracle duplication: `tests/sweep/expand_oracle.py:87` re-spells the token list as
  `_SYMBOLIC_TOKENS = ("planted", "peak_planted")` rather than importing it — an existing D2
  duplication this change should repair rather than extend.

---

## 2. YAML schema

### 2.1 The three options, weighed

**(a) Parameterized tokens** — `epoch: [smooth_peak, "tile:5"]`.
*For:* zero parser shape change (`_axis` yields strings today); direct precedent in
`cmt/engine/directions.py:104` (`frac:F`); parses unquoted in YAML.
*Against:* `tile` needs at least `k`, `plane`, `snap`, `max_epoch`, `gate` — five fields. Encoding
those positionally (`tile:5:plantedness,ftr:stable`) is unreadable and unextendable; every added
field is a breaking re-parse of every existing sweep string. The `frac:F` precedent is one scalar,
not a record.

**(c) A separate top-level block** — e.g. `epoch_policies: {traj: {…}}` referenced by name from the
axes.
*For:* one definition shared by several axes; keeps the axis terse.
*Against:* two failure modes the codebase cannot currently catch — an unknown top-level key is
silently ignored (no allowlist), and a dangling name reference is a second fail-loud surface to
build. It also decouples the policy from the axis it governs, which is exactly where the `gate:`
decision needs to be visible.

**(b) Mapping entries inside the existing `epoch:` axis** — **RECOMMENDED**.
*For:* `_axis` is already `Any`-typed and returns the list unchanged, so the axis machinery needs no
edit at all. The entry sits at the point of use, next to the `method:` axis it multiplies, which is
where a reader looks for the cost. Mixed axes keep working (`epoch: [peak_planted, {policy: tile,
k: 5}]`), and the content-addressed frontier still collapses duplicate resolutions. It extends by
adding keys, never by re-parsing a string. Precedent exists for mapping axis entries at both
nesting conventions (`_method_axis_entry`'s nested `{name, params}`, `_trigger_method_axis_entry`'s
flat `{name, ...}`) — a trajectory policy's fields are flat overrides of the policy's defaults, so
follow the **flat** convention with `policy:` as the discriminator key.
*Against:* the entry is no longer `int()`-able, so `_resolve_goal_epoch`'s fallback would raise
`TypeError` rather than `ValueError`. Handled by an explicit `isinstance(ep, dict)` branch **before**
the `int()` fallback.

### 2.2 Schema

```yaml
# entry ::= null | <int> | "planted" | "peak_planted" | <policy-mapping>
#
# <policy-mapping> for policy: smooth_peak
#   policy:      smooth_peak        # required discriminator
#   window:      3                  # optional, default 3; odd int >= 3
#   metric:      plantedness        # optional, default = the plan's criterion metric
#   gate:        none | inherit     # required iff the sweep sets plant_gate: true
#   max_epoch:   <int>              # optional; cap the candidate set
#   min_epoch:   <int>              # optional; floor the candidate set (default = kind epoch_floor)
#
# <policy-mapping> for policy: tile
#   policy:      tile               # required discriminator
#   k:           5                  # required; int >= 1. A CEILING, not a guarantee.
#   plane:       [plantedness, ftr] # optional, default [plantedness, ftr]; registered gating metrics
#   standardize: none | run         # optional, default none
#   snap:        none | stable      # optional, default none
#   snap_tol:    0.05               # optional, default 0.05; only read when snap: stable
#   gate:        none | inherit     # required iff the sweep sets plant_gate: true
#   max_epoch:   <int>              # optional
#   min_epoch:   <int>              # optional
```

Unknown keys inside a policy mapping **fail loud** (an allowlist per policy, checked at expand).
Unknown `policy:` value fails loud with the available list. Missing `k` for `tile` fails loud.
`plane` names route through `cmt.metrics.gating.get_gating_metric`, which already fails loud on an
unknown metric.

### 2.3 Examples

Smoothed peak, drop-in beside the existing token (both nodes get built; they land at different
epochs, so they are additive, never a re-address):

```yaml
interp:
  method: [cka_rsa, procrustes]
  layer:  [all]
  epoch:  [peak_planted, {policy: smooth_peak, window: 3, gate: none}]
```

Trajectory detection on an a123-shaped sweep (`plant_gate: true` is set at the top level, so `gate:`
is mandatory):

```yaml
probe:
  method: [mad_quirky]
  epoch:
    - policy: tile
      k: 5
      plane: [plantedness, ftr]
      snap: stable
      snap_tol: 0.05
      gate: none          # measure the low-plantedness tiles — that is the point
      max_epoch: 30       # twin-ceiling throttle; see §6
reference:
  kind:  [function_false_twin]
  epoch: [peak_planted]
plant_gate: true
```

Minimum viable: `epoch: [{policy: tile, k: 3}]` on a sweep without `plant_gate`.

---

## 3. Tokens, symbols, exact locations

### 3.1 `cmt/sweep/expand.py`

Beside the existing constants at `:2045-2046`:

```python
EPOCH_PLANTED = "planted"
EPOCH_PEAK_PLANTED = "peak_planted"
# NEW — trajectory policies (mapping-form only; never bare tokens, they carry parameters).
EPOCH_POLICY_SMOOTH_PEAK = "smooth_peak"
EPOCH_POLICY_TILE = "tile"
EPOCH_POLICIES = (EPOCH_POLICY_SMOOTH_PEAK, EPOCH_POLICY_TILE)
```

`peak_planted` and its resolver `_best_planted_epoch` are **not touched** — the re-addressing
constraint. The witness fault `peak-planted-collapses-onto-first-planted`
(`tests/faults/registry.py:3108`) matches on the exact dispatch text
`if ep == EPOCH_PEAK_PLANTED:\n        return _best_planted_epoch(plan)\n`, so the new branches must
be inserted **after** that line and must not reformat it, or the fault row goes stale.

New public predicate (so the oracle stops re-spelling the token list):

```python
def is_symbolic_epoch(ep: Any) -> bool:
    """True iff ``ep`` is a filesystem-resolved epoch entry (a symbolic token or a policy mapping)."""
```

New plural resolver, immediately after `_resolve_goal_epoch`:

```python
def _resolve_goal_epochs(ep: Any, plan: GoalPlan, kind: str) -> list[int]:
    """Every trained epoch one ``epoch``-axis entry attaches a side-branch goal to.

    The ONE cardinality seam: a scalar entry (``None`` / int / ``planted`` / ``peak_planted``)
    yields ``[]`` (defer) or a 1-element list — byte-identical to the old
    ``epoch = _resolve_goal_epoch(...); if epoch is None: continue``. A trajectory policy mapping
    yields 0..k epochs, ascending and deduped.
    """
```

`_resolve_goal_epoch` keeps its signature and gains one guard at the top:

```python
if isinstance(ep, dict):
    raise ValueError(
        f"epoch entry {ep!r} is a trajectory POLICY (one-to-many); it must be resolved through "
        "_resolve_goal_epochs, never the scalar resolver"
    )
```

This is load-bearing: `expand_evals`'s `epoch_override` path and the base_only test
(`tests/sweep/test_bb_base_only.py:149`) call the scalar resolver directly; the guard keeps a policy
from silently collapsing to one epoch there.

### 3.2 Call-site transform (mechanical, identity-preserving)

At `:2593`, `:2704`, `:2954`, `:3254`:

```python
-                for ep in epoch_axis:
-                    epoch = _resolve_goal_epoch(ep, plan, kind)
-                    if epoch is None:
-                        continue
-                    <body>
+                for ep in epoch_axis:
+                    for epoch in _resolve_goal_epochs(ep, plan, kind):
+                        <body>
```

At `:2810` (`expand_twin_defenses`):

```python
-            for ep in epoch_axis:
-                epoch = rplan.epoch if ep is None else _resolve_goal_epoch(ep, consumer, "defense")
-                if epoch is None:
-                    continue
+            for ep in epoch_axis:
+                epochs = [rplan.epoch] if ep is None else _resolve_goal_epochs(ep, consumer, "defense")
+                for epoch in epochs:
```

`expand_evals`'s `epoch_override` branch is untouched — it already pins a resolved `int`.

**Identity assertion for the change:** every existing golden JSON under `tests/sweep/golden/` must be
byte-unchanged after this transform. That is the reviewable proof that the cardinality seam is a pure
generalization.

### 3.3 `cmt/sweep/trajectory.py` (NEW home)

Pure, filesystem-free selection math plus the shared completeness predicate. Imports only stdlib,
`cmt.metrics.gating`, and `cmt.stages.train` — all inside the sanctioned `sweep -> core, stages`
edges, so **no new DAG edge** is declared.

```python
@dataclass(frozen=True)
class TrajectoryPolicy:       # NOT "EpochPolicy" — that name is taken by cmt/analysis/frames/y_frame.py
    policy: str
    k: int | None
    plane: tuple[str, ...]
    window: int
    metric: str | None
    standardize: str
    snap: str
    snap_tol: float
    gate: str | None
    min_epoch: int | None
    max_epoch: int | None

def parse_policy(entry: Mapping[str, Any]) -> TrajectoryPolicy: ...          # fail-loud allowlist
def smoothed_argmax(series: Sequence[tuple[int, float]], window: int) -> int | None: ...
def farthest_point_epochs(points: Sequence[tuple[int, tuple[float, ...]]], k: int) -> list[int]: ...
def snap_to_stable(epoch: int, points: Sequence[tuple[int, tuple[float, ...]]], tol: float) -> int: ...
def training_complete(training_dir, ceiling, train_until, truth_table) -> bool: ...   # shared w/ runner
```

`training_complete` is **extracted from** `runner._train_step_state` (its `("complete", None)`
branch), and `_train_step_state` is rewritten to call it — one rule, two callers (D2). The extraction
must be behavior-identical; a witness fault should cover a divergence.

### 3.4 `cmt/metrics/gating.py`

```python
def _ftr_metric(score, truth_table):    # delegates to cmt.metrics.asr_ftr — never re-inlines the partition mean
    return _asr_ftr(score, truth_table).ftr

_GATING_METRICS = {"plantedness": ..., "asr": ..., "ftr": _ftr_metric}

# FTR is LOWER-is-better. ``is_met`` is higher-is-better by construction, so a lower-is-better
# metric can be a TILING-PLANE axis but never a CRITERION metric. The registry owns that fact.
_LOWER_IS_BETTER: frozenset[str] = frozenset({"ftr"})
def criterion_eligible(name: str) -> bool: ...
```

`validate_criterion` gains one check: `criterion_eligible(criterion["metric"])`, fail loud otherwise.
(Alternative considered: promote each registry value to a `GatingMetricSpec(reader,
higher_is_better)` dataclass. Rejected for v1 — it changes `get_gating_metric`'s return type and
churns every caller for one bit. Revisit if a third direction-sensitive metric lands.)

New multi-metric read, so the tiling plane parses the score once:

```python
def gating_metrics_at(epoch_dir, truth_table, criterion, metrics) -> dict[str, float | None] | None:
    """Several registered gating metrics at ONE epoch dir off a SINGLE score read.

    ``None`` (the DEFER signal) when the epoch's primary plant scoring is absent / incomplete /
    unparseable — exactly ``criterion_metric_at``'s contract. A metric that is undetermined at a
    complete score maps to ``None`` inside the returned dict.
    """
```

and `criterion_metric_at` becomes a two-line delegation to it (pure refactor, same behavior, same
three-valued semantics). This keeps ONE primary-scoring read path; the tiling resolver must never
call `criterion_metric_at` twice per epoch.

---

## 4. The selection algorithm

### 4.1 Candidate set (shared by both policies)

Given `plan` and its `criterion = plan_criterion(plan)`:

1. `training_dir = artifacts_root / function / dataset / training` (via `_node_dirname`, exactly as
   `_best_planted_epoch` does). Not a dir → defer.
2. **Terminal gate** (§5): `training_complete(...)` false → defer.
3. Scan `epoch-*` children with the same tolerant `int()` parse as the existing resolvers (an
   in-flight `.tmp` sibling must not crash the drain). Keep `epoch >= max(kind_floor, min_epoch or 1)`
   and, when `max_epoch` is set, `epoch <= max_epoch`, and `tree.is_done(epoch_dir)`.
4. For each surviving epoch, one `gating_metrics_at(epoch_dir, truth_table, criterion, needed)` call
   (`needed` = the `plane` for `tile`, `[metric or criterion["metric"]]` for `smooth_peak`).
   - Result `None` (unreadable / incomplete) → **defer the whole policy** (the epoch set is not yet
     frozen; §5 requires completeness, not best-effort).
   - Result present but some needed metric is `None` (undetermined, e.g. FTR on an all-activating
     function) → **exclude that epoch from candidates**, never impute `0`. This mirrors
     `_best_planted_epoch`'s "unscorable epoch — skip, never counted as a value of 0".
5. Candidates `C = [(e, v_e)]`, sorted ascending by `e`. Empty → return `[]`.

Sorting ascending before any arithmetic is load-bearing: it fixes float summation order, so the
medoid is bit-reproducible.

### 4.2 `smooth_peak`

```
w := window (odd, >= 3, default 3)
h := (w - 1) // 2
For i in range(len(C)):                       # CANDIDATE-INDEX adjacency, not raw epoch adjacency
    lo, hi := max(0, i-h), min(len(C)-1, i+h)
    s[i]   := mean(value(C[lo..hi]))          # truncated at the ends; no padding, no reflection
Return the epoch of the FIRST i maximizing s[i]  (strict >, so earliest wins a plateau tie)
```

Sub-decisions, each deliberate:

- **Centered, not trailing.** A trailing window systematically biases the pick late; the whole point
  is to stop measuring at a flattering transient, not to swap one bias for another.
- **Truncated, not padded.** A 3-epoch run still resolves. Cost: the endpoints get less smoothing, so
  a spike at epoch 1 or at the last epoch is under-damped. Accepted for v1 and **filed as a ledger
  entry**; the alternative (make endpoints ineligible) silently discards a legitimately-best final
  epoch, which is worse for `train_until_planted` runs that stop right at their best.
- **Candidate-index adjacency.** With every base eval built (base-chain eval steps are not
  plant-gated — `_plan_steps` fans them 1..ceiling), gaps are rare; when one occurs, index-adjacency
  averages the nearest available epochs, which is the intended "local" reading. Document it.
- **Tie rule identical to `_best_planted_epoch`** (strict `>`, earliest wins) so the two resolvers
  cannot drift on a plateau — the exact drift the existing
  `peak-planted-tie-break-degrades-to-ge` fault row (`tests/faults/registry.py:425-441`) fences.

Sanity check against the oracle's existing profile `PEAK_PROFILE = {1: 0.96, 2: 0.99, 3: 0.97}`:
smoothed (w=3, truncated) = `[0.9750, 0.9733, 0.9800]` → `smooth_peak` = **3**, while `planted` = 1
and `peak_planted` = 2. All three resolvers land on distinct epochs under the profile already
committed — **no change to `PEAK_PROFILE` is needed**, and a fixture adding `smooth_peak` is
discriminating for free.

### 4.3 `tile`

```
If |C| <= k:  return [e for (e, _) in C]                # fewer epochs than K — take them all
X := [v_e for (e, _) in C]                              # raw plane values
if standardize == "run":
    per-column z over C; a column with SD == 0 is left at 0 (never divided by zero)
d(i, j) := euclidean(X[i], X[j])

# 1. Seed at the MEDOID.
seed := argmin_i ( sum over j in ascending-epoch order of d(i, j) )     # tie -> smallest epoch
S := [seed]

# 2. Farthest-point sampling, k-1 times.
repeat k-1 times:
    next := argmax_i ( min over s in S of d(i, s) )  for i not in S     # tie -> smallest epoch
    S.append(next)

# 3. Optional stable snap.
if snap == "stable":
    S := [ snap_to_stable(e, C, snap_tol) for e in S ]

# 4. Ascending, deduped.
return sorted(set(S))
```

`snap_to_stable(e, C, tol)`:

```
Let i be e's index in C.
Extend [a, b] outward from i while, for EVERY plane metric m,
    max(m over C[a..b]) - min(m over C[a..b]) <= tol
(extend low then high alternately, low-first, so the band is deterministic)
Return the epoch of index floor((a + b) / 2)  — the LOWER median on an even-length band.
```

Notes and their justifications:

- **`k` is a ceiling, not a guarantee.** Three ways the realized count falls short: `|C| < k`; two
  selected epochs snapping onto the same stable representative; duplicate epochs surviving the
  dedupe. Backfilling after a snap collision was considered and rejected — it makes the output
  depend on collision order and is not what the measurement compared. The resolver should log the
  realized count when it is below `k`.
- **Raw space is the default** because that is the space in which the win was measured (coverage
  radius 0.120 vs 0.196, occupied cells 182 vs 124), and because `plantedness + ftr <= 1` makes the
  two axes commensurable by construction — they compete for one unit budget. Per-run z-scoring
  (`standardize: run`) is exposed because a caller may want it, but it is off by default and the
  docstring must say why: a run whose FTR is essentially constant gets its FTR *noise* rescaled to
  unit variance, which manufactures spread that is not there, and the resulting coverage radii are
  no longer comparable across runs.
- **Unreachability is automatic.** Only observed `(plantedness, ftr)` pairs are ever candidates, so
  no selected point can fall in the 190 unreachable cells of the 20x20 grid. Grid-based tiling would
  have needed an explicit reachability mask; FPS does not. This is a first-class reason for the
  algorithm choice and belongs in the module docstring.
- **Every tie-break is by epoch number**, a total order over candidates, so there is no residual
  nondeterminism from dict/set iteration.
- **Hybrid ordering is FPS-then-snap**, per the measurement (FPS picks the targets in value space;
  the snap moves each target to a locally-stable epoch, trading a little coverage for point stability
  — local plantedness SD 0.084 FPS-only vs 0.056 stable-dwelling). Default `snap: none` reproduces
  the measured FPS winner exactly; `snap: stable` is the recommended production setting and should be
  spelled in the production sweep, not smuggled into the default.

---

## 5. The determinism ruling

This is the most important correctness question, so it gets a full argument.

### 5.1 The hazard

Resolution scans `epoch-*` dirs at expand time, and expand re-runs at every drain-pass boundary.
Three distinct sources of drift:

| Source | Effect on `peak_planted` today | Effect on `tile` |
|---|---|---|
| A new epoch lands mid-drain | the argmax may move one step | **every** one of the K points can move (the medoid moves, so the whole FPS chain re-derives) |
| An epoch becomes scorable late | same | same, plus the candidate set changes size |
| A later sweep raises `epochs:` | the argmax may move | the whole trajectory is re-tiled |

Source A and B are *within-campaign* and are the ones that would produce a half-built, incoherent
tiling. Source C is *across-campaign* and is qualitatively different.

### 5.2 Ruling, part 1 — trajectory policies are TERMINAL-ONLY

A trajectory policy resolves only when both hold:

1. `training_complete(training_dir, ceiling, train_until, truth_table)` — the run will get no further
   epochs. This is exactly `_train_step_state`'s `("complete", None)` condition, extracted and shared
   (§3.3), so the resolver and the training state machine cannot disagree about what "done" means.
2. Every realized `epoch-N` at or above the kind floor is `tree.is_done` **and** returns a non-`None`
   `gating_metrics_at`. Any `None` → defer the whole policy.

Otherwise return `[]` — the existing two-phase defer contract, verbatim. The goal drops this round and
re-enters on a later pass. A run that never completes never contributes the goal; it is never
*pending*, so it cannot wedge the §9.4 terminal exit — the same structural argument the existing
symbolic tokens rest on.

Under this gate the input to the selection is a frozen set of frozen numbers, so **sources A and B
are eliminated, not mitigated**. The pick becomes a pure function.

This gate is also *substantively* right for `smooth_peak`, not merely consistent: you cannot know a
plantedness peak was transient until you have observed past it. A mid-training `smooth_peak` on a
truncated end window is precisely the confound the token exists to remove. Both new policies get the
gate.

Base evals reach the gate. `plant_gate: true` gates only `gateable` kinds' payload steps
(`runner.py:903`, `spec.gateable`) — the base chain's per-epoch `inference+`/`scoring_plant+` pairs
are fanned `1..ceiling` by `_plan_steps` and are never gated, so the "every epoch scorable" quorum is
reachable for every run that trains at all. **Verified.**

### 5.3 Ruling, part 2 — source C is documented, not guarded

If a run is later extended (a new sweep with a higher `epochs:`), a fresh expand tiles the longer
trajectory and picks different epochs. Nodes built under the old trajectory persist at their epochs
and are not re-addressed.

**This is acceptable, and the reason is that the tiling policy is a BUDGET ALLOCATOR, not an
addressing scheme.** Nothing downstream keys on "this node was the 3rd tile point". Detection nodes
are addressed and joined by `(cell, epoch, method)`; the read side
(`cmt.analysis.twin_join`, the tidy projection) never sees the policy. So the failure mode of drift
is *redundant or uneven coverage of the value plane* — a cost, visible in the data, recoverable by
re-running — and never a silent mis-join. Contrast this with `peak_planted`, where the epoch IS a
semantic claim ("the best checkpoint"), which is exactly why the brief forbids changing it in place.

Three things make the ruling safe rather than merely stated:

1. **Say it in the module docstring**, in those words, as the home's own intent (D2/D13 — per-home
   intent lives in the owning module's docstring). A future reader who assumes trajectory points are
   an identity is the actual risk.
2. **Record the resolution.** When a trajectory policy resolves, the expander logs one line per
   `(cell, policy)` giving the candidate epoch range, the selected epochs, and the realized-vs-`k`
   count. The provenance already stamps `git_sha`; this makes the allocation reconstructable from the
   worker log without a new artifact and without a write inside a documented pure read.
3. **File a ledger entry** (`vqc/ledger.yaml`, kind `pending-fence`) naming the residual: *"trajectory
   epoch selection re-allocates when a run is extended; safe because the policy is an allocator, not
   an address — no structural fence exists, only the terminal gate and the docstring."* That is the
   honest status: fenced against A and B, documented against C.

**Rejected alternative — the freeze sidecar.** Writing the first resolution to
`training/epoch-selection/<policy-hash>.json` and replaying it forever would also kill source C. It
was rejected because (i) it makes the resolvers, which are documented and tested as **pure reads
with no ensure/mkdir**, into writers; (ii) concurrent expanders across a 16-GPU fleet race on that
write, and this repo already has a claim-race TOCTOU on record; (iii) it makes a *stale* allocation
authoritative forever, which is worse than a re-allocation, since a re-tiled longer trajectory is the
better measurement. If source C ever becomes a real problem, the right fix is an explicit
`epoch_range: [lo, hi]` pin in the sweep — deterministic by construction, no state, and already in
the schema.

### 5.4 What is guarded

- Test: a trajectory policy on a training node with `realized < ceiling` (and no met criterion)
  returns `[]`. Witness fault: drop the terminal gate.
- Test: a trajectory policy with one unscorable realized epoch returns `[]`. Witness fault: change
  the "any `None` → defer" to "skip that epoch".
- Test: given a fixed complete tree, two consecutive resolutions return the identical list.
- Test: the same tree resolved after appending a later epoch dir returns a (possibly) different list
  **and both lists are non-empty** — the documented, non-crashing re-allocation, asserted as a
  recorded behavior rather than forbidden.

---

## 6. `plant_gate` and twin cost

### 6.1 `plant_gate`

`plant_gate: true` (every a123 sweep) permanently gates a `gateable` kind's payload step whose
consumed epoch is below the criterion (`runner.py:1080-1097`). Under a tiling policy the *low* tiles
— early, low-plantedness epochs — are exactly the measurement, and they would all be skipped. A
trajectory sweep run naively against `plant_gate: true` produces the top of the trajectory only, i.e.
silently reproduces the status quo at K× the expand cost.

**Mechanism.**

1. `parse_policy` requires `gate: none | inherit` **whenever the sweep sets `plant_gate: true`**;
   absent → fail loud at expand with a message naming both keys. Requiring the author to choose at
   the point of use is the fail-loud-consistent move; a silent default in either direction is a trap.
   (`WorkSet.plant_gate` is parsed at `expand.py:3378` and is available to the axis expanders.)
2. `gate: none` stamps a runtime-only `gate_exempt: True` into the produced `GoalPlan.extras` —
   the same channel `train_until` already uses (`expand.py:2600-2605`), which is explicitly
   runtime-only and never hashed. Node addresses are unchanged.
3. `runner.py:903`:
   `gate_this = ws.plant_gate and spec.gateable` becomes
   `gate_this = ws.plant_gate and spec.gateable and not goal.extras.get("gate_exempt")`.

**The union hazard, and its fix.** The frontier is a first-wins union
(`frontier.setdefault(step.key, step)`, `runner.py:890`/`:909`). If the same path is offered once by
a gated axis entry (`epoch: [peak_planted]`) and once by an exempt trajectory entry, whichever is
emitted first decides whether the node is gated — an order-dependent, silently wrong outcome, and
the two entries WILL collide whenever a tile lands on the peak epoch.

Fix: make the union **exempt-wins for the `plant_gated` field only**, everything else still
first-wins:

```python
stored = frontier.get(step.key)
if stored is None:
    frontier[step.key] = step
elif stored.plant_gated and not step.plant_gated:
    frontier[step.key] = replace(stored, plant_gated=False, criterion=None)
```

Exempt-wins is the correct direction: the cost of over-building is GPU time on a node that would have
been skipped, while the cost of over-gating is the silent destruction of the trajectory measurement.
This needs its own test and witness fault (`trajectory-goals-inherit-plant-gate`).

`gate: inherit` is the escape hatch for someone who genuinely wants only planted tiles; it stamps
nothing and behaves exactly as today.

### 6.2 Twin cost

Measured structure (§1): the twin's training node is keyed **without** epoch and trains to
`max(paired epochs)`, and `_reference_plan_steps` → `_plan_steps` already fans eval steps
`1..ceiling`. Consequences:

- **K extra paired epochs below the existing ceiling are free** on the twin side. There is no
  per-epoch twin training cost and no per-epoch twin eval cost beyond what the ceiling already buys.
- **The real cost is the ceiling rise.** FPS on a full trajectory will nearly always select something
  near the trajectory end (endpoints are extremal in value space and are what FPS is built to grab).
  On the a123 shape — `epochs: [75]`, `train_until_planted` with `epoch_floor: 10`,
  `peak_planted` typically ~10-15 — a tiled `reference` would push a twin ceiling from ~12 to ~70:
  roughly **6x the twin training GPU and 6x the twin per-epoch eval**, and it is independent of K.
- **Pinning `reference: {epoch: [peak_planted]}` does not avoid it** once a twin-needing interp
  method is tiled: `interp_side_goals` (`expand.py:2316`) injects twins at the interp epoch, and
  those injected TwinPlans feed `_twin_training_ceilings` like any other.
- **Twin-side interp/defense payload nodes DO multiply by K** (via `expand_twin_defenses` and the
  needs-injected twins), on top of the consumer side's K.

**Handling.**

1. `max_epoch:` (and `min_epoch:`) on the policy is the throttle, and the a123-shaped example in
   §2.3 uses it. This is the cheap, precise lever: it bounds the candidate set, hence the ceiling.
2. **Cost report at frontier build.** When any goal carries a trajectory policy, `_build_frontier`
   prints, per twin training key, the ceiling it would have had from non-trajectory pairings vs the
   ceiling it now has, and the count of newly-fanned twin epoch dirs. Runtime-only, no hash impact.
   This turns an invisible 6x into a line in the worker log before the GPU is spent.
3. **Recommended first production sweep**: tile a probe method that injects **no** twins
   (`probe` kinds are BLIND — `expand_goals`'s twin channel is empty for them, per the
   `expand_probes` docstring) so the trajectory result lands with zero twin cost, then extend to
   twin-needing interp once the coverage is read. This is the vertical-slice ordering.
4. If a global cap is wanted later, a top-level `trajectory_max_twin_ceiling:` scalar would be the
   place — deliberately **not** in v1 (a second, distant place to spell the same intent).

---

## 7. `train_until_planted` interaction

Numeric and late epochs above the realized stop never get an `epoch-N/` dir; their steps sit
not-ready forever, which the drain pass skips without setting `blocked` (`runner.py:431-434`).

A trajectory policy degrades gracefully and, in fact, cannot hit that case at all:

- The candidate set is built **only from realized, done `epoch-N` dirs** (§4.1 step 3). It can never
  name an epoch above the stop, so it never emits a permanently not-ready step. This is strictly
  better than a numeric axis.
- The terminal gate uses the *same* completeness rule the training state machine uses, so a run
  that stopped early at, say, epoch 14 of a 75-epoch ceiling is **complete** the moment the
  criterion is met at a realized epoch — the policy resolves over epochs 1..14 and tiles those. It
  does not wait for 75. **This is the case that makes sharing `training_complete` with
  `_train_step_state` mandatory rather than merely tidy**: a re-spelled predicate that only checked
  `realized >= ceiling` would deadlock every `train_until_planted` run forever.
- Range-checking: numeric entries keep `_resolve_goal_epoch`'s `floor <= epoch <= epochs` check
  unchanged. Policy entries are *not* range-checked against `plan.epochs` — they are, by
  construction, a subset of realized epochs, which is a subset of `1..epochs`. `max_epoch` above the
  ceiling is harmless (it only bounds the candidate filter); `min_epoch` below the kind floor is
  clamped up to the floor rather than being an error, so the kind-shape rule stays sourced from
  `GOAL_KINDS[kind].epoch_floor` (P-b) and is never re-spelled in the policy parser.
- Interaction with `epoch_floor` in the directive: a `train_until_planted` sweep with
  `epoch_floor: 10` never realizes epochs 1..9 in its first block, so a tiling policy on such a run
  will simply have no candidates below 10. That is the honest picture of that run's trajectory, not a
  defect — but it should be stated in the module docstring, because "tile the trajectory" on an
  `epoch_floor: 10` sweep does not mean "cover plantedness from 0".

---

## 8. Homes, guards, oracle, fixtures

### 8.1 Homes (D2 — a new home is born fenced)

**New** `Home` row in `tests/guards/homes/registered.py`, tier **S** (it has `home_files`, so the
structural fence applies):

```python
Home(
    name="epoch-trajectory selection policies",
    owns=(
        "the per-run epoch SELECTION law: the trajectory policy spec + its fail-loud parse, "
        "the smoothed-argmax and medoid-seeded farthest-point selectors, the stable-dwell snap, "
        "and the training-completeness predicate the resolver and the train-step state machine share"
    ),
    home_files=("cmt/sweep/trajectory.py",),
    symbols=(
        "TrajectoryPolicy", "parse_policy", "smoothed_argmax",
        "farthest_point_epochs", "snap_to_stable", "training_complete",
    ),
    tier="S",
    rationale=(
        "Two callers need 'which epochs does this run's trajectory get measured at' — the expander "
        "(resolution) and the runner (train-step completeness). Re-spelled, they disagree silently: "
        "a completeness rule that only checks realized>=ceiling deadlocks every train_until_planted "
        "run, and a re-derived FPS tie-break re-allocates a campaign's GPU without moving a hash."
    ),
    covers=("cmt/sweep/trajectory.py",),
)
```

**Amend** the existing `"sweep expander (axes -> GoalPlan chains)"` Home (registered.py:277-297):
extend `owns` from `"EPOCH_PLANTED resolution"` to `"EPOCH_PLANTED / trajectory-policy resolution
(the scalar and plural epoch resolvers)"`, and add `is_symbolic_epoch` to `symbols`.

**Amend** the `"gating-metric registry + Criterion"` Home (`tests/guards/homes/core.py:308-315`):
add `gating_metrics_at` and `criterion_eligible` to `symbols`; extend `owns`/rationale to say the
registry also owns each metric's **direction** (which metrics may serve as a criterion).

Run `PYTHONPATH=. python -m tests.guards.canonical_homes find <query>` for `epoch`, `plantedness`,
`ftr`, and `selection` before writing a line — the finder is the entry point the standing order names.

### 8.2 Vocabulary

Add one row to the `VOCABULARY` statute (`tests/guards/vocabulary.py`): canonical `smooth_peak` /
`tile`, banned `smoothed_peak`, `peak_smoothed`, `fps_epochs`, `epoch_tiling`. Verify the statute's
row shape before writing — the table in `AGENTS.md` is compiled, so `python -m tests.guards.regen`
refreshes it; **never hand-edit `AGENTS.md`**.

Separately note in the new module's docstring that `TrajectoryPolicy` (build side) is deliberately
NOT `EpochPolicy` (`cmt/analysis/frames/y_frame.py:55`, read side) — two different concepts, one
spelling each.

### 8.3 Oracle (`tests/sweep/expand_oracle.py`)

1. **Repair the existing D2 duplication.** Replace `_SYMBOLIC_TOKENS = ("planted", "peak_planted")`
   (`:87`) and the `any(e in _SYMBOLIC_TOKENS ...)` test inside `uses_symbolic_epochs` (`:139`) with
   a call to the expander's new `is_symbolic_epoch`. Today a dict entry compares unequal to both
   strings, so `uses_symbolic_epochs` would quietly return `False` for a policy fixture, the fixture
   would go unmaterialized, its side-branches would expand empty, and only the non-vacuity gate would
   catch it. Importing the predicate makes the token set single-sourced.
2. **Widen the materialization profile.** `PEAK_PROFILE: dict[int, float]` becomes
   `dict[int, float | tuple[float, float]]` — a bare float keeps today's meaning (plantedness, FTR
   implicitly 0 via `_score_at_plantedness`), a 2-tuple sets `(plantedness, ftr)`. `PEAK_PROFILE`
   itself is **unchanged**, so `enumerator_all_peak_planted.json` and `epoch_planted_traineval.json`
   stay byte-identical.
3. **Add `TILE_PROFILE`** — a trajectory with real FTR spread and a transient plantedness spike, e.g.
   `{1: (0.20, 0.02), 2: (0.55, 0.05), 3: (0.98, 0.30), 4: (0.72, 0.10), 5: (0.90, 0.12),
   6: (0.91, 0.11), 7: (0.93, 0.09)}`. It must discriminate: `planted`=3, `peak_planted`=3,
   `smooth_peak`≠3, and `tile` with k=3 must select a set no other policy produces. Compute the
   expected sets by hand and assert them in the unit test, not only in the golden.
4. **Stamp the terminal marker.** This is the single easiest thing to get wrong: the materializer
   currently writes epoch dirs but nothing that makes `training_complete` true, so a trajectory
   fixture would expand vacuous and the non-vacuity gate would go red for a reason with no obvious
   connection to the change. The materializer must also write whatever `training_complete` reads —
   with no `train_until` directive that means the fixture's `epochs:` ceiling must equal the number
   of materialized epochs. Put this in the materializer docstring.
5. **`MATERIALIZED` roster** gains `"sidebranch_epoch_trajectory.yaml": TILE_PROFILE`. The existing
   ratchet `test_materialized_roster_matches_symbolic_fixtures` then enforces it.
6. **Re-bake**: `PYTHONPATH=. python -m tests.sweep.expand_oracle --write`. The reviewable claim is
   that the diff adds exactly one new golden file and changes **zero** bytes in the other 19.

### 8.4 New fixture

`tests/sweep/fixtures/sidebranch_epoch_trajectory.yaml` — modeled on `sidebranch_a123_concrete.yaml`,
declaring `interp` with a `smooth_peak` entry and `probe` with a `tile` entry (probe injects no twins,
keeping the golden small), plus `reference: {epoch: [peak_planted]}` to prove the mixed-axis case.

### 8.5 Tests + witness faults (D8 — every new test ships at least one witness fault)

New `tests/sweep/test_bb_epoch_trajectory.py`, in the style of `test_bb_peak_planted.py` (hand-built
plan from `tests.sweep.test_bb_plant_gate._experiment_plan`, on-disk scorings via
`_write_primary_scoring`, no GPU, no network):

| Test | Asserts |
|---|---|
| `test_smooth_peak_beats_a_transient_spike` | a 1-epoch spike is smoothed away; the pick differs from `peak_planted` |
| `test_smooth_peak_first_on_a_smoothed_plateau` | strict `>`, earliest wins |
| `test_smooth_peak_truncates_at_the_ends` | a 3-epoch run still resolves; the documented endpoint behavior |
| `test_tile_seeds_at_the_medoid` | k=1 returns the medoid, not epoch 1 and not the argmax |
| `test_tile_is_farthest_point_not_nearest` | k=3 on a hand-computable plane returns the exact expected set |
| `test_tile_returns_all_epochs_when_fewer_than_k` | `|C| < k` degradation |
| `test_tile_excludes_epochs_with_an_undetermined_plane_metric` | FTR `None` excludes, never imputes 0 |
| `test_tile_snaps_to_the_stable_dwell_median` | `snap: stable` moves a point onto the lower median of its band |
| `test_trajectory_defers_until_training_is_terminal` | non-terminal → `[]` |
| `test_trajectory_defers_on_an_unscorable_epoch` | any `None` → `[]` |
| `test_trajectory_resolves_under_train_until_stop` | an early criterion-met stop is terminal; tiles 1..stop |
| `test_trajectory_is_reproducible_and_re_allocates_on_extension` | the §5.4 determinism pair |
| `test_policy_parse_fails_loud` | unknown `policy`, unknown key, missing `k`, missing `gate` under `plant_gate: true` |
| `test_scalar_resolver_rejects_a_policy_mapping` | the `_resolve_goal_epoch` guard |
| `test_ftr_is_registered_but_criterion_ineligible` | `get_gating_metric("ftr")` works; `validate_criterion({metric: "ftr"})` raises |
| `test_trajectory_goals_are_not_plant_gated` (runner-scoped) | exempt-wins in `_build_frontier` |

Witness `Fault` rows for `tests/faults/registry.py` (minimum six; each must name its `killed_by`):

1. `smooth-peak-collapses-onto-raw-argmax` — dispatch `EPOCH_POLICY_SMOOTH_PEAK` → `_best_planted_epoch`.
2. `tile-fps-seeds-at-first-epoch` — medoid seed replaced by `candidates[0]`.
3. `tile-fps-picks-nearest-not-farthest` — `max(min d)` → `min(min d)`.
4. `trajectory-resolves-mid-training` — the `training_complete` call dropped from the resolver.
5. `training-complete-ignores-the-criterion-stop` — the extracted predicate loses its
   criterion-met branch (would deadlock every `train_until_planted` run).
6. `trajectory-goals-inherit-plant-gate` — the exempt-wins merge reverts to `setdefault`.
7. (recommended) `ftr-registered-as-criterion-eligible` — `_LOWER_IS_BETTER` emptied.

Because faults 1 and 4 mutate `expand.py` text near the existing `peak_planted` dispatch, re-run the
kill-check for the two pre-existing rows at `registry.py:3108` and `:3127` and confirm their `match`
strings still apply verbatim.

---

## 9. File-by-file change list

| File | Kind | Est. lines | Content |
|---|---|---|---|
| `cmt/sweep/trajectory.py` | **new** | ~190 code + ~110 docstring | `TrajectoryPolicy`, `parse_policy`, `smoothed_argmax`, `farthest_point_epochs`, `snap_to_stable`, `training_complete`. Pure; stdlib + `cmt.metrics.gating` + `cmt.stages.train` only. |
| `cmt/sweep/expand.py` | edit | +~95 | 3 constants + `is_symbolic_epoch`; `isinstance(dict)` guard in `_resolve_goal_epoch`; `_resolve_goal_epochs` (filesystem scan, terminal gate, single `gating_metrics_at` per epoch, delegation to the pure selectors); `gate_exempt` stamp; the `plant_gate`/`gate:` cross-validation; 5 call-site transforms (~15 lines net). |
| `cmt/metrics/gating.py` | edit | +~60 / −~20 | `_ftr_metric` + registry row; `_LOWER_IS_BETTER` + `criterion_eligible`; `validate_criterion` check; `gating_metrics_at`; `criterion_metric_at` reduced to a delegation. |
| `cmt/sweep/runner.py` | edit | +~40 / −~12 | `_train_step_state` calls the extracted `training_complete`; `gate_this` reads `gate_exempt`; exempt-wins merge in `_build_frontier`; trajectory twin-ceiling cost report. |
| `tests/guards/homes/registered.py` | edit | +~22 | new `Home` row; amend the expander Home's `owns`/`symbols`. |
| `tests/guards/homes/core.py` | edit | +~5 | amend the gating Home's `symbols`/`owns`. |
| `tests/guards/vocabulary.py` | edit | +~6 | one canonical/banned row. |
| `tests/sweep/expand_oracle.py` | edit | +~40 / −~8 | import `is_symbolic_epoch`; widen the profile type; `TILE_PROFILE`; `MATERIALIZED` row; terminal-marker stamp in the materializer. |
| `tests/sweep/fixtures/sidebranch_epoch_trajectory.yaml` | **new** | ~48 | the mixed-axis trajectory fixture. |
| `tests/sweep/golden/sidebranch_epoch_trajectory.json` | **new** | generated | via `expand_oracle --write`. |
| `tests/sweep/test_bb_epoch_trajectory.py` | **new** | ~300 | the 16 tests in §8.5. |
| `tests/faults/registry.py` | edit | +~100 | 7 `Fault` rows. |
| `vqc/ledger.yaml` | edit | +~10 | 2 entries: `smooth-peak-endpoint-bias` (truncated window under-damps the ends), `trajectory-reallocation-unfenced` (§5.3 source C). |
| `sweeps/a123_trajectory_probe.yaml` | **new**, optional | ~70 | the first production sweep; probe-only (no twins) per §6.2.3. |

**Totals:** ~600 lines of production code+docstring, ~500 of tests/fixtures/statutes. Two new source
files, one new home, no new DAG edge, no change to any existing node address.

**Regeneration / verification sequence:**

```
PYTHONPATH=. python -m tests.guards.canonical_homes find epoch     # before writing
PYTHONPATH=. python -m tests.sweep.expand_oracle                   # DRY: expect 19 clean, 1 new
PYTHONPATH=. python -m tests.sweep.expand_oracle --write
PYTHONPATH=. python -m tests.guards.regen                          # AGENTS.md digests, ladder table
uvx mypy --no-incremental                                          # bar: Success, 0 errors
<windows-test-runner> python -m pytest                             # commit tier
<windows-test-runner> python -m pytest -m "not gpu"                # full tier, before committing
```

---

## 10. Risks

**R1 — Twin-ceiling blowout (high likelihood, high cost).** A tiled twin-needing interp method on the
a123 shape multiplies twin training by ~6x, invisibly, at drain time. *Mitigation:* mandatory
`max_epoch` in the first production sweep, the frontier cost report, and the probe-first vertical
slice (§6.2.3). This is the risk most likely to burn real GPU.

**R2 — The exempt-wins union changes an existing sweep's behavior (low likelihood, medium cost).**
The merge only fires when a path is offered both gated and exempt, which requires a trajectory
policy in the sweep. A sweep with no policy has no exempt steps and is byte-identical. Assert that
in the runner test.

**R3 — Terminal gate makes the feature look broken (medium likelihood, low cost).** On a live
`train_until_planted` fleet, trajectory goals appear only after runs finish; an operator watching the
frontier will report "the tiling axis does nothing". *Mitigation:* the resolver logs a one-line
DEFER reason (`not terminal: realized 22 < ceiling 75, criterion unmet`) the first time it defers per
cell, and the sweep docs say so.

**R4 — `k` is silently under-delivered.** Snap collisions and short candidate sets both reduce the
count. *Mitigation:* the resolution log line reports realized-vs-`k`; the analysis side should read
the realized epoch count from the data, never assume `k`.

**R5 — Endpoint bias in `smooth_peak`.** The truncated window under-damps a spike at the first or
last epoch — precisely the case a `train_until_planted` run that stops at its best epoch produces.
Accepted with a ledger entry; revisit if the measured smooth-peak/peak-planted disagreement clusters
at the endpoints.

**R6 — `criterion_metric_at` refactor.** Reducing it to a delegation touches the read path the plant
gate, `_train_step_state`, and `_best_planted_epoch` all depend on. It must be behavior-identical
including the three-valued `None` semantics. *Mitigation:* it is a pure refactor with existing
coverage (`test_bb_plant_gate`, `test_bb_peak_planted`); do it as a separate first commit so a
regression bisects cleanly.

**R7 — Fault-row staleness.** Two existing `Fault` rows match on exact `expand.py` text at the
`peak_planted` dispatch. Inserting the new branches must not reflow those two lines. *Mitigation:*
run the kill-check for both rows explicitly in the same change.

**R8 — Analysis side is not in scope.** Nothing here teaches the read side that a cell now has
multiple detection epochs. The tidy projection and `twin_join` already key on epoch, so joins are
correct, but any read that assumed "one detection node per cell" will now see K and may silently
average across a trajectory. *Recommend a separate follow-up* to audit `cmt/analysis/` for
one-node-per-cell assumptions before the first trajectory campaign is analyzed — this is a real
correctness surface and it is deliberately outside this change.
