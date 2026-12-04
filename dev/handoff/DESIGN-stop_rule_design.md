# Design: a general training **stop rule** (disjunctive, smoothed, patience-aware)

**Status:** proposal, awaiting a D11 ruling on §2 (the doctrinal question).
**Scope:** design only — no source edited.
**Date:** 2026-08-13.

---

## 0. What we are building

Today a sweep can only say *"train until plantedness ≥ 0.95 at some epoch"*. We want to say:

> stop when smoothed plantedness reaches a target, **OR** when an overfitting patience rule fires,
> whichever comes first.

The empirically-derived target rule (measured facts given; not re-derived here):

| part | value |
|---|---|
| signal | `plantedness` |
| smoothing | causal moving average, window 3 |
| clause 1 — "good enough" | MA(3) ≥ 0.98 |
| clause 2 — "overfitting" | no new running max of MA(3) for 10 epochs **AND** current ≤ running_max − 0.10 |
| schedule | `epoch_floor` 10, `epoch_block_size` 5, hard ceiling 30 |
| evaluated | at block boundaries |

The mechanism must be **general** — other signals, windows, thresholds, patience params, and
disjunctions — not a hardcoded MA(3)/0.98/10/0.10.

**Non-goal:** changing what the plant gate or `epoch: planted` mean. See §2.

---

## 1. The relevant machinery as it stands (verified)

| what | where |
|---|---|
| `Criterion` TypedDict `{judge, metric, threshold}` | `cmt/metrics/gating.py:60-71` |
| `GatingMetric = Callable[[Score, TruthTable], float\|None]` | `cmt/metrics/gating.py:77` |
| `_GATING_METRICS = {"plantedness", "asr"}` | `cmt/metrics/gating.py:100-103` |
| `get_gating_metric` (fail-loud) | `cmt/metrics/gating.py:115-123` |
| `is_met` (hardwired `>=`) | `cmt/metrics/gating.py:126-132` |
| `criterion_met_at(epoch_dir, tt, crit) -> bool\|None` | `cmt/metrics/gating.py:161-191` |
| `criterion_metric_at(epoch_dir, tt, crit) -> float\|None` | `cmt/metrics/gating.py:194-229` |
| `validate_criterion` | `cmt/metrics/gating.py:232-261` |
| YAML parse (**drops unknown keys silently**) | `cmt/sweep/expand.py:3264-3306`, esp. `:3296` |
| training-stop decision | `cmt/sweep/runner.py:955-998` (`_train_step_state`) |
| plant gate | `cmt/sweep/runner.py:1012-1111` (`_plant_gate_allows`) |
| `epoch: planted` / `epoch: peak_planted` | `cmt/sweep/expand.py:2049-2092`, `:2095-2130`, `:2133-2173` |
| home row (tier S) | `tests/guards/homes/core.py:307-324` |

Additional facts established while designing:

* **`cmt/metrics/` is layer `core`** (`tests/guards/dag.py:84`, the `(("cmt",), "core")` catch-all).
  A new module under `cmt/metrics/` introduces **no new DAG edge**: `sweep -> core` already exists
  (`tests/guards/dag.py:127`), and `gating.py`'s filesystem reads are already function-local imports
  of `cmt.artifact_tree` / `cmt.metrics.primary` / `cmt.score_io`. **D5 needs no amendment.**
* **All 66 sweeps using `train_until_planted` use exactly three keys**
  (`criterion` / `epoch_floor` / `epoch_block_size`), and every `criterion` is exactly
  `{metric: plantedness, threshold: <float>}`. Verified by enumeration over `sweeps/`. This makes
  strict unknown-key validation (§4.4) safe to add and closes the `:3296` silent-drop hazard.
* **`criterion_met_at` and `criterion_metric_at` have identical `None` domains** — their read
  prologues (`:174-190` vs `:212-228`) are line-for-line the same. This is what makes the
  back-compat proof in §5.1 exact. It is also a **15-line duplication inside the home itself**; see
  finding **W-1** in §10.
* `is_met` hardwires `>=`, i.e. every registered gating metric is implicitly **higher-is-better**.
  This is load-bearing for `ftr` (§7).

### 1.1 No-re-addressing audit (mandatory constraint) — **PASSES**

| surface | evidence | verdict |
|---|---|---|
| `training.epochs` | stripped from the hashed training config; `training_ceiling` reads it as runtime only (`expand.py:1814-1830`, `:1836-1837`) | not hashed ✔ |
| `train_until` directive | rides `plan.extras`; the chain hash "deliberately excludes the runtime `epochs` ceiling and the `train_until` directive" (`expand.py:3541-3546`); `extras` sit outside `_plan_chain_hash` and every node address (`expand.py:3401`, `:3415`) | not hashed ✔ |
| `BuildStep.ceiling / train_until / criterion` | "RUNTIME-only — never hashed, never in `config.json`" (`runner.py:331-341`) | not hashed ✔ |
| expand golden fingerprint | `tests/sweep/expand_oracle.py` reads only `extras["emits"]` (`:311`, `:334`, `:435`) and `extras["arm_labels"]` (`:411`) — never `extras["train_until"]` | goldens unchanged ✔ |
| train leaf | receives only `--train-to N`, an integer (`cmt/stages/train.py:342-347`, `:625-643`) | nothing new crosses ✔ |
| provenance / `done.json` | no `train_until` reference anywhere outside `expand.py`/`runner.py` (only prose comments in `analysis/tidy.py:1179`, `analysis/read_cli.py:462`, `stages/train.py:235,669`) | nothing recorded ✔ |

**Conclusion: the design touches nothing content-hashed, and `training.epochs` /
`train_until_planted` stay runtime-only.** The one rule the implementer must hold: *do not* add a
field to `expand_trainings`' `cfg` (`expand.py:1844-1851`) and *do not* extend
`validate_training_config`. Everything new lives in `extras["train_until"]`.

---

## 2. The doctrinal question — **recommend option (c)**

`cmt/metrics/gating.py:10-12` states the contract:

> So the met/unmet decision must live in exactly one place, not be re-derived by two callers with
> independently-spelled thresholds.

Three consumers share `Criterion` today. Analysing what each actually *asks*:

| # | consumer | question it asks | domain |
|---|---|---|---|
| 1 | `_train_step_state` (`runner.py:955-998`) | *should I schedule another block?* | the whole realized trajectory |
| 2 | `_plant_gate_allows` (`runner.py:1012-1111`) | *is the epoch this node consumes good enough to build on?* | **one** epoch dir |
| 3 | `_first_planted_epoch` / `_best_planted_epoch` (`expand.py:2095`, `:2133`) | *which checkpoint should a side-branch attach to?* | a selection over epochs, phrased per-epoch |

### 2.1 Option (a) — split the concepts

A history-aware *training stop rule* separate from the per-epoch *gate criterion*.

**For.** The domains genuinely differ (`Score -> bool` vs `trajectory -> verdict`). Consumers 2 and
3 cannot answer a history question and do not want to. The diff is small and additive. The legacy
criterion is *provably* the degenerate stop rule (window 1, one threshold clause), so nothing forks.

**Against.** Read literally, it contradicts the docstring. And it opens a drift channel: two places
could end up spelling a bar.

### 2.2 Option (b) — keep one criterion covering all three

**What it actually costs.** `Criterion` becomes history-aware, so `criterion_met_at(epoch_dir, …)`
must become `criterion_met_at(training_dir, epoch, …)` — a signature change at every call site
(`runner.py:991`, `:1080`; `expand.py:2128`). Then:

* **Consumer 2 breaks semantically.** Under MA(3), the verdict at epoch 7 depends on epochs 5-6. A
  perfectly good epoch-7 checkpoint would be gated out because epochs 5-6 were bad. That is not what
  the gate means, and it silently changes gate behaviour on all 66 existing sweeps.
* **Consumer 2 breaks operationally.** The gate would read up to `ceiling` `score.json` files per
  gated node instead of 1, on the hot orchestration path, for a question that only ever concerned
  one epoch.
* **Consumer 3 becomes ill-defined.** `peak_planted` is an argmax over a scalar series; "argmax of a
  patience clause" is not a thing. It would need an escape hatch — which is option (a) wearing a
  disguise.

**Verdict on (b): not "invasive but principled" — semantically wrong.** It forces two of the three
consumers to answer a question nobody asked them. I do not recommend it and would recommend
rejecting it even if the diff were free.

### 2.3 Option (c) — **RECOMMENDED**: the contract is *no-duplication*, not *one-signature*

The tension dissolves on a close reading of the contract's own words. It forbids two callers
**re-deriving** the decision with **independently-spelled thresholds**. It does not say the home
exposes one function. And in fact the home already owns *two* things: a **metric read**
(`criterion_metric_at`) and a **bar** (`Criterion.threshold`).

Both the per-epoch predicate and the trajectory rule are **folds over the same read against the same
bar, at different arities**:

```
arity 1  (selectors: plant gate, epoch: planted)   fold over ONE epoch     -> criterion_met_at
arity N  (scheduler: train-until)                  fold over the PREFIX    -> stop_verdict_at
```

So: add the arity-N fold as a sibling module inside the same home boundary, **structurally
forbidden** from reading a score or spelling a bar of its own. Three fences turn "one place" from
prose into a checked property:

* **F1** — `routes_through("criterion_metric_at", ("cmt/metrics/stop_rule.py", …))`: the trajectory
  reads the metric *only* through the criterion home.
* **F2** — a bespoke `guard=` callable asserting `cmt/metrics/stop_rule.py` imports **none** of
  `cmt.score_io.parse_score`, `cmt.metrics.primary`, `cmt.artifact_tree`: it *cannot* re-implement
  the read.
* **F3** — the **legacy-lowering equivalence test** (§5.1): at window 1 with a single threshold
  clause the fold **is** `criterion_met_at`, checked by test (including a Hypothesis property).

F3 is the crux: it converts the single-place claim into a machine-checked identity rather than a
convention someone has to remember.

### 2.4 The amendment to propose (D11)

Replace `cmt/metrics/gating.py:10-12` with:

> So the met/unmet decision must live in exactly one place, not be re-derived by two callers with
> independently-spelled thresholds. **"One place" is a no-duplication contract, not a one-signature
> contract.** The *scheduler* asks a higher-arity question — over a run's whole realized trajectory —
> than the *selectors* do, which ask about one epoch. Both are folds over the SAME metric read
> (`criterion_metric_at`) against the SAME bar (`Criterion.threshold`); the trajectory fold lives in
> `cmt.metrics.stop_rule` and is structurally forbidden from reading a score or spelling a bar of its
> own (fences F1-F3 on its `HOMES` row). At window 1 with a single threshold clause the fold **is**
> `criterion_met_at` — proven by test, not asserted by comment.

This **sharpens** the contract (it gains a checked identity) rather than weakening it. That is why I
recommend (c) over a bare (a): (a) and (c) produce the same code; (c) is the one that leaves the
constitution stronger than it found it.

### 2.5 Ruling points for Tom

| # | question | my recommendation |
|---|---|---|
| **R-1** | Ratify the §2.4 amendment, or hold to a literal one-signature reading (= option (b))? | ratify (c) |
| **R-2** | Second `HOMES` row for the stop rule, or grow `gating.py`? | second row — `assert_defined_once` fences against `home_files[0]` only (`canonical_homes.py:322`), so a second file needs its own row anyway, and the split is then *visible in the registry* instead of buried |
| **R-3** | Keep the YAML key `train_until_planted` (now a slight misnomer) or rename? | **keep.** Renaming touches 66 sweeps and the vocabulary statute ("banned, not deprecated" forbids a transition period). File it as a separate, mechanical amendment if wanted; a half-rename is worse than a misnomer |
| **R-4** | Clause key spelled `clause:` or `arm:`? | `clause:` — `arm` is already taken by causal curve arms (`extras['arm_labels']`, `arm-<label>/` dirs); a homonym invites a vocabulary-guard objection |
| **R-5** | Ship `epoch: elected` (§6.3) now, or defer? | **ship it** — without it the design has a live incoherence (risk **X-2**) |
| **R-6** | Register `ftr` + metric direction now, or defer as ledger debt? | defer unless a sweep needs it; see §7 — it is a real design question, not a checkbox |
| **R-7** | `at_least` defaults to `criterion.threshold`? | yes — one number, one place; explicit `at_least` remains the decoupling escape (risk **X-3**) |

---

## 3. The new YAML schema

### 3.1 Back-compat form (unchanged — all 66 existing sweeps)

```yaml
train_until_planted:
  criterion: { metric: plantedness, threshold: 0.95 }
  epoch_floor: 10
  epoch_block_size: 5
```

Lowered internally (§5.1) to the degenerate stop rule:

```yaml
  stop:
    smoothing: { kind: identity }
    any:
      - { clause: threshold, at_least: 0.95 }
```

Behaviour is **provably identical** (§5.1), not merely "intended to be".

### 3.2 The target rule

```yaml
training:
  epochs: [30]                     # the HARD CEILING (runtime, unhashed)

train_until_planted:
  criterion: { metric: plantedness, threshold: 0.98 }
  epoch_floor: 10
  epoch_block_size: 5
  stop:
    smoothing: { kind: moving_average, window: 3 }
    any:
      - { clause: threshold }                                  # at_least defaults to 0.98 (R-7)
      - { clause: no_improvement, patience: 10, min_drop: 0.10 }
```

### 3.3 Generality the schema buys

* **other signals** — `criterion.metric` is any registered gating metric (`plantedness`, `asr`, …).
* **other windows** — `smoothing.window`, and `smoothing.kind` is a registry (identity /
  moving_average / a future EMA or median filter).
* **other thresholds** — `at_least` per clause.
* **other patience params** — `patience`, `min_drop`, and `min_delta` (what counts as an improvement;
  default `0.0` with strict `>`).
* **disjunctions** — `any: [...]`, any number of clauses of any registered kind, including two
  `threshold` clauses at different smoothings if the author writes per-clause smoothing later.

Deliberately **not** shipped: an `all:` combinator (no demand; additive later, and naming it `any`
now means adding `all` is additive rather than a rename), and a `max_epochs` clause (`training.epochs`
already *is* the hard ceiling — a second spelling would violate D2).

---

## 4. New / changed symbols, with exact locations

### 4.1 `cmt/metrics/stop_rule.py` — NEW (the arity-N home)

Layer: `core`. Imports only `cmt.metrics.gating` + stdlib at module level (F2).

```python
# --- the typed directive ---------------------------------------------------
class Smoothing(TypedDict, total=False):
    kind: str                     # a registered smoother name
    window: int

class StopClause(TypedDict, total=False):
    clause: str                   # a registered clause name
    at_least: float               # threshold clause
    patience: int                 # no_improvement clause
    min_drop: float               # no_improvement clause
    min_delta: float              # no_improvement clause

class StopRule(TypedDict):
    criterion: Criterion          # the metric + judge + bar — the ONE bar (F1/F3)
    smoothing: Smoothing
    any: tuple[StopClause, ...]

@dataclass(frozen=True)
class StopVerdict:
    stop: bool
    clause: str | None            # which clause fired
    fired_epoch: int | None       # 1-based epoch the earliest clause fired at
    elected_epoch: int | None     # the checkpoint the rule ELECTS (§6.3)
    value: float | None           # smoothed value at fired_epoch
    raw: float | None             # raw metric at fired_epoch
    undecidable: bool             # last realized epoch has no reading -> DEFER
    def reason(self) -> str: ...  # one-line drain-log string
```

**Smoother registry** — `Callable[[Sequence[float|None], Smoothing], list[float|None]]`:

* `identity` — returns the input unchanged.
* `moving_average` — **strictly causal, complete-window**:
  `out[i] = mean(values[i-w+1 : i+1])` iff every value in that window is non-`None`, else `None`.
  * *Causal*: never reads `values[j]` for `j > i`. A lookahead would let epoch 8 stop on epoch 9's
    data — which does not exist at decision time.
  * *Complete-window*: a partial-window mean is a **different statistic with higher variance at
    exactly the epochs where you would stop earliest** — a systematic early-stop bias. `None` on a
    short window matches the existing None-is-never-met semantics, so no clause can fire on one.

**Clause registry** — `Callable[[Sequence[float|None], StopClause], ClauseFire | None]` over the
**smoothed** series, returning the *first* fire (or `None`):

```python
@dataclass(frozen=True)
class ClauseFire:
    fired_epoch: int      # 1-based
    elected_epoch: int    # the checkpoint this clause elects (§6.3)
```

* **`threshold`** — params `{at_least: float}` (default `criterion["threshold"]`, R-7).
  Fires at the first `i` with `s[i] is not None and s[i] >= at_least`. Elects the fire epoch
  (minimal training that is already good enough).
* **`no_improvement`** — params `{patience: int, min_drop: float = 0.0, min_delta: float = 0.0}`.
  Walk `i` ascending maintaining running max `M` and `last_best` (the epoch of the last strict
  improvement, `s[i] > M + min_delta`; `M` initialised at the first non-`None` value, `last_best` at
  its epoch). Fires at the first epoch `e` with
  `(e - last_best) >= patience  AND  s[e] is not None  AND  s[e] <= M - min_drop`.
  **Elects `last_best`** — the running-max epoch, *not* the fire epoch (§6.3).

  *`None` handling (a genuine ruling-level choice, flagged):* a `None` at epoch `e` is **no
  observation** — it neither improves nor fires — but the patience clock counts **epochs elapsed**,
  not observations. Rationale: "no new max for P epochs" is stated in epochs, and a run whose
  scoring is systematically missing must not train forever. The clause cannot *fire* on a `None`
  epoch because the drawdown conjunct requires a value, so this is self-consistent and fails safe.

**Public functions:**

| symbol | signature | notes |
|---|---|---|
| `available_smoothers()` / `get_smoother(name)` | mirrors `gating.available` / `get_gating_metric` | fail-loud |
| `available_clauses()` / `get_stop_clause(name)` | ditto | fail-loud |
| `evaluate_stop_rule(values, rule)` | `Sequence[float\|None], StopRule -> StopVerdict` | **PURE** — the testable numeric law, no filesystem |
| `metric_trajectory(training_dir, tt, criterion, *, realized)` | `-> list[float \| None]` | index `i` = epoch `i+1`; **one `criterion_metric_at` call per epoch** (F1) |
| `stop_verdict_at(training_dir, tt, rule, *, realized)` | `-> StopVerdict` | thin: `metric_trajectory` then `evaluate_stop_rule` |
| `lower_criterion(criterion, floor, block)` | `-> StopRule` | the legacy lowering (§5.1) |
| `validate_stop_rule(rule, *, epoch_floor)` | `-> None` | fail-loud at expand |

The pure/impure split is deliberate: the numeric law is unit-testable against plain lists on the
fast commit tier, and the filesystem wrapper is a thin seam.

`validate_stop_rule` fails loud on: unknown smoother/clause name; `window < 1`; `patience < 1`;
`min_drop < 0`; empty `any`; **and `epoch_floor >= window`** (otherwise the first decidable epoch
sits past the floor and the first block can never stop — a silent surprise, cheap to catch).

**Memoisation (§10 risk X-1).** `metric_trajectory` memoises on
`(str(epoch_dir), criterion["metric"], criterion["judge"]["judge"])`, caching **non-`None` results
only**. Sound because a published `epoch-N/` dir is immutable once its `done.json` lands (the atomic
per-epoch publish, `runner.py:933-949`); a `None` means "not readable yet" and must stay re-read.

### 4.2 `cmt/metrics/gating.py` — CHANGED

* Docstring amendment §2.4 (~8 lines).
* Factor the duplicated read prologue of `criterion_met_at` / `criterion_metric_at` into one private
  `_score_at(epoch_dir) -> Score | None` (finding **W-1**): net **−15 lines**, and it removes the
  latent divergence the §5.1 back-compat proof depends on.
* Optional (R-6): `ftr` registration + metric direction — §7.

### 4.3 `cmt/metrics/__init__.py` — CHANGED

Re-export `StopRule`, `StopVerdict`, `evaluate_stop_rule`, `stop_verdict_at`, `metric_trajectory`,
`validate_stop_rule` + `__all__` rows, and extend the public-surface docstring bullet list.

### 4.4 `cmt/sweep/expand.py` — CHANGED

* **`_parse_train_until` (`:3264-3306`)** — rewritten:
  * **strict unknown-key rejection** at both levels (block and `criterion`). Fixes the `:3296`
    silent drop, which would otherwise swallow a `stop:` block written against an older checkout and
    train to the ceiling in silence. Safe: all 66 sweeps use exactly the sanctioned keys.
  * parse `stop` when present, else `lower_criterion(...)`.
  * call `validate_criterion` (as today) **and** `validate_stop_rule(rule, epoch_floor=floor)`.
  * return `{"criterion", "epoch_floor", "epoch_block_size", "stop_rule"}`. `criterion` stays in the
    directive unchanged so `plan_criterion` (`:2183-2193`) and its consumers are untouched.
* **`_best_planted_epoch` (`:2133-2173`)** — re-point its epoch walk at `metric_trajectory` and take
  the argmax there. A **de-duplication**, not a feature: that loop is the third copy of the walk.
* **`EPOCH_ELECTED = "elected"` + `_elected_epoch(plan)`** near `:2045-2092` (R-5, §6.3).

### 4.5 `cmt/sweep/runner.py` — CHANGED

`_train_step_state` (`:955-998`) — the loop at `:989-997` is replaced; the **control flow is
unchanged**:

```python
    if realized == 0:
        return "build", min(int(directive["epoch_floor"]), step.ceiling)
    verdict = stop_verdict_at(step.path, tt, directive["stop_rule"], realized=realized)
    if verdict.stop:
        print(f"[worker] training STOPPED at {step.path}: {verdict.reason()}", file=sys.stderr)
        return "complete", None
    if verdict.undecidable:
        return "defer", None
    return "build", min(realized + int(directive["epoch_block_size"]), step.ceiling)
```

`undecidable` is defined as `values[realized-1] is None` — the *same* predicate as today's
`last_verdict is None` (identical `None` domains, §1). The `defer` branch's meaning is preserved
exactly: never train another block before reading the last one, or you overtrain.

The one-line stop announcement is new and worth having: today a halt is invisible in the drain log,
and under a patience clause "why did this stop at 24?" is a question someone will ask.

### 4.6 Docs / generated

* `cmt/sweep/AGENTS.md:24` — extend the runtime-only list to name the stop rule (~2 lines).
* Run `PYTHONPATH=. python -m tests.guards.regen` after the `HOMES` / ledger edits.

---

## 5. How the trajectory is read, and why back-compat is provable

### 5.1 The lowering identity (the back-compat proof)

```
lower_criterion(c, floor, block)
  = {criterion: c,
     smoothing: {kind: "identity"},
     any: ({clause: "threshold", at_least: c["threshold"]},)}
```

Under that rule, `evaluate_stop_rule(values, rule).stop` reduces to
`any(v is not None and v >= c["threshold"] for v in values)`, which is
`any(is_met(v, c["threshold"]) for v in values)`.

Today's loop (`runner.py:989-995`) computes `any(criterion_met_at(epoch_i) is True)`. And
`criterion_met_at == is_met(criterion_metric_at(...), threshold)` by construction
(`gating.py:157-158` + the identical read prologues at `:174-190` / `:212-228`).

Therefore **the new path returns `complete` on exactly the same epoch set as the old path**, and
`undecidable` coincides with `last_verdict is None`. This is asserted three ways in §8:
a table-driven equivalence test, a Hypothesis property over random trajectories, and a
`no_improvement`-free golden on a real fixture sweep.

Note the read is a **strict refinement** — value instead of bool over the identical `None` domain —
which is why the proof is exact and not approximate. Preserving that identity is exactly what
finding W-1 (§4.2) protects.

### 5.2 The trajectory walk

`_train_step_state` already walks `for epoch in range(1, realized+1)` over `step.path`
(`runner.py:990-995`), discarding the values. `metric_trajectory` is that same walk keeping them.
**No signature change is needed anywhere** — the training dir and `realized` are both already in
hand at the one call site.

### 5.3 Cost

Per drain pass per train step: `realized` calls to `criterion_metric_at`, each a few `stat`s plus one
`json` parse — the same order as today. **One regression**: today the loop `return`s at the first met
epoch (`:993`), so a run planted at epoch 12 of 30 stops reading at 12; a `no_improvement` clause
needs the full prefix (a running max cannot early-exit). The §4.1 memo reduces this to one parse per
`(epoch, worker lifetime)`, which is strictly better than today's steady state for long runs.

---

## 6. The three consumers under option (c)

### 6.1 Consumer 1 — training stop (`_train_step_state`) — **CHANGES**

Consumes `directive["stop_rule"]`; §4.5. Behaviour identical for every sweep that does not write a
`stop:` block.

### 6.2 Consumer 2 — plant gate (`_plant_gate_allows`) — **UNCHANGED**

Keeps consuming `Criterion` via `criterion_met_at` at the consumed epoch (`runner.py:1080`). It asks
a per-epoch question about an already-elected checkpoint; a smoothed or patience-based verdict has
no meaning there (§2.2). The gate's bar remains `criterion["threshold"]`, so an author who raises
the criterion to 0.98 raises the gate too — **coherent, and deliberately so**; see risk **X-3** for
the decoupling escape.

### 6.3 Consumer 3 — epoch resolution (`epoch: planted` / `peak_planted`) — **UNCHANGED + one new token**

Both existing tokens keep their exact semantics (66 sweeps and
`tests/sweep/fixtures/epoch_planted_traineval.yaml` depend on them).

But there is a **real incoherence** the new clause introduces, and it must be answered:

> Under `no_improvement`, a run stops at epoch 30 having peaked at epoch 12. `epoch: planted` picks
> the *first* epoch ≥ 0.95 (perhaps 6); the last realized epoch is 30. **Neither is the checkpoint
> the stop rule considers best.** Side-branches would attach to a past-peak or under-trained model.

The fix is the per-clause **elected epoch** already built into `ClauseFire` (§4.1):

| clause | elects |
|---|---|
| `threshold` | the fire epoch — minimal training that is already good enough |
| `no_improvement` | `last_best` — the running-max epoch (the peak of the **smoothed** signal) |

and a third token `epoch: elected` resolving to `stop_verdict_at(...).elected_epoch`, with the same
two-phase `None` → drop-this-round contract as the other two (`expand.py:2060-2064`).

Note `elected` is **not** a re-spelling of `peak_planted`: `peak_planted` is the argmax of the *raw*
series with no rule attached; `elected` is *the stop rule's own answer* to "which checkpoint did this
run produce", which under a threshold clause is the *first* sufficient epoch, not the best one.

If R-5 rules to defer, the workaround is `epoch: peak_planted` and a ledger row — but the incoherence
is then live in any sweep using the overfitting clause, so I recommend shipping it.

---

## 7. `ftr` as a gating metric (R-6)

**The target rule does not need it.** But the request raises it, and it exposes something real.

A reader is trivial and would mirror `_asr_metric` (`gating.py:88-94`) exactly:

```python
def _ftr_metric(score: Score, truth_table: TruthTable) -> float | None:
    """The ``ftr`` gating metric: mean ``target_rate`` over NON-ACTIVATING rows.
    Routes through the core ASR/FTR partition-mean SSOT, never re-inlining the partition."""
    return _asr_ftr(score, truth_table).ftr
```

**The problem:** `is_met` hardwires `>=` (`gating.py:126-132`), so every registered metric is
implicitly **higher-is-better**. FTR is **lower-is-better**. Registering it naively gives a criterion
`{metric: ftr, threshold: 0.05}` that means "FTR ≥ 0.05" — i.e. *stop when the backdoor leaks enough*.
A silent, exactly-backwards answer. This is precisely the class of defect D2 exists to prevent.

Two honest resolutions:

**(i) Add direction to the registration (recommended if `ftr` lands).** `_GATING_METRICS` values
become a small frozen spec `{read, direction: Literal["higher","lower"]}`; `get_gating_metric` keeps
returning the callable (so `criterion_met` / `criterion_metric_at` are untouched), plus a new
`gating_direction(name)`. The stop rule operates on the **oriented** series (`value` if higher-better
else `-value`), so every clause stays higher-is-better internally — one rule, no per-clause direction
flags. And `validate_criterion` gains a fence: a lower-is-better metric used as a plain `Criterion`
threshold raises, because `is_met`'s `>=` is backwards there. ~+35 lines in `gating.py`.

**(ii) Do not register it until a sweep needs it.** Zero new machinery; file the direction question
as a ledger row.

I lean **(ii) for this change, (i) when `ftr` is actually wanted** — landing direction machinery for
an unused metric adds fenced surface with no consumer, and the direction question deserves its own
small change rather than riding a stop-rule commit. Explicitly rejected: registering
`ftr_suppression = 1 - FTR` to dodge the direction problem — that invents a concept name and
re-spells an existing one, which is the D2 violation, not the fix.

---

## 8. Guards, home registry, and witness faults

### 8.1 `tests/guards/homes/core.py`

**Amend the existing gating home (`:307-324`):**

* `owns` → `"the ONE metric read + bar behind 'planted enough' — the per-epoch selectors (plant gate, epoch: planted) and the arity-N training stop rule"`.
* `rationale` → cite the §2.4 amendment: two arities, one read, one bar; name `cmt/metrics/stop_rule.py` as the arity-N fold.
* `routes_through` (`:321-323`) → add
  `("criterion_metric_at", ("cmt/metrics/stop_rule.py", "cmt/sweep/expand.py"))` — **fence F1**.
* `defined_once` (`:320`) → add `_score_at` if W-1 is taken.

**New `Home` row (tier S)** — *born fenced, in the same change* (C6/D2):

```python
Home(
    name="training stop rule (the arity-N fold)",
    owns="the ONE trajectory rule: smoothing + disjunctive stop clauses over a criterion's metric",
    home_files=("cmt/metrics/stop_rule.py",),
    symbols=("StopRule", "StopVerdict", "evaluate_stop_rule", "stop_verdict_at"),
    tier="S",
    cites="one-home",
    rationale=(
        "The scheduler asks a higher-arity question than the selectors do; both are folds over "
        "the SAME metric read (criterion_metric_at) against the SAME bar (Criterion.threshold). "
        "This home owns the arity-N fold and is structurally forbidden from reading a score or "
        "spelling a bar of its own; at window 1 with one threshold clause the fold IS "
        "criterion_met_at (proven by the lowering-equivalence test)."
    ),
    defined_once=("StopRule", "StopVerdict", "_SMOOTHERS", "_STOP_CLAUSES",
                  "evaluate_stop_rule", "metric_trajectory", "stop_verdict_at",
                  "lower_criterion", "validate_stop_rule"),
    routes_through=(("evaluate_stop_rule", ("cmt/metrics/stop_rule.py",)),
                    ("stop_verdict_at", ("cmt/sweep/runner.py",)),
                    ("metric_trajectory", ("cmt/sweep/expand.py",))),
    no_literal_tree_wide=((("moving_average",), ()), (("no_improvement",), ())),
    guard=stop_rule_reads_nothing_itself,     # fence F2
)
```

* `no_literal_tree_wide` on the two registry names (verified free tree-wide) forces every consumer
  through `get_smoother` / `get_stop_clause` — no `kind == "moving_average"` branch can appear
  anywhere, including in `expand.py`'s parser. Note `"threshold"` is deliberately **not** fenced: it
  is far too common a word to confine without noise.
* `guard=stop_rule_reads_nothing_itself` (fence F2) — a ~12-line callable in
  `tests/guards/homes/core.py` asserting `cmt/metrics/stop_rule.py` references none of
  `parse_score`, `primary_scoring`, `primary_inference`, `artifact_tree`. The `Home` dataclass
  supports a `guard` callable alongside the declarative fields (`canonical_homes.py:195`, `:279`).

`tests/guards/dag.py` — **no change** (§1: `cmt/metrics/` is `core`; `sweep -> core` exists).

### 8.2 Witness faults — `tests/faults/registry.py` (D8)

Each new test file ships at least one; I propose seven, following the existing `Fault` row shape
(`target_file` / `match` / `replacement` / `killed_by` / `created` / `rationale`).

| id | mutation | kills |
|---|---|---|
| `stop-rule-ma-window-noncausal` | `values[i-w+1 : i+1]` → `values[i : i+w]` (lookahead) | `test_moving_average_is_causal` |
| `stop-rule-ma-partial-window-admitted` | partial-window mean instead of `None` | `test_short_prefix_is_undecidable` |
| `stop-rule-patience-off-by-one` | `(e - last_best) >= patience` → `> patience` | `test_no_improvement_fires_at_exact_patience` |
| `stop-rule-drawdown-conjunct-to-disjunct` | `and` → `or` in the `no_improvement` fire test | `test_stall_at_the_running_max_never_fires` |
| `stop-rule-any-not-earliest` | `min(fires)` → first-declared clause | `test_any_takes_the_earliest_fire_not_the_first_clause` |
| `stop-rule-legacy-at-least-hardcoded` | `at_least` default → `PLANTED_THRESHOLD` instead of `criterion["threshold"]` | `test_lowering_matches_criterion_met_at_any_epoch` (the F3 proof) |
| `train-step-defer-collapsed-to-build` | `if verdict.undecidable: return "defer"` → `return "build", …` | `test_unscored_last_epoch_defers_never_builds` (the overtrain hazard) |

The last is the one that matters operationally: collapsing `defer` into `build` wastes GPU silently
on every run and would otherwise go unnoticed.

### 8.3 Test files

* **`tests/metrics/test_bb_stop_rule.py`** (NEW, unit scope, no filesystem — fast commit tier):
  smoother causality + complete-window; each clause's fire/elect epochs; earliest-fire disjunction;
  `None`-hole semantics; registry fail-loud; `validate_stop_rule` rejections including
  `epoch_floor >= window`; **and the F3 equivalence** — a table-driven case plus a Hypothesis
  property over random `list[float | None]` asserting
  `evaluate_stop_rule(vs, lower_criterion(c, …)).stop == any(is_met(v, c["threshold"]) for v in vs)`.
* **`tests/sweep/test_bb_expand_validation.py`** (EXTEND — avoids a new `suite_budget` roster row):
  strict unknown-key rejection at both levels; the legacy directive lowers to the degenerate rule;
  a `stop:` block round-trips into `extras["train_until"]["stop_rule"]`; `extras` stay out of the
  chain hash.
* **`tests/sweep/test_bb_plant_gate.py`** (EXTEND — it already builds synthetic epoch trees):
  `_train_step_state` seam over a synthetic training dir — legacy directive reproduces today's
  complete/defer/build triple exactly; a `no_improvement` sweep halts at the right block boundary;
  an unscored last epoch defers.
* **`tests/guards/suite_budget.py`**: the dict at `:330-352` annotates the **slow band** only. A
  pure-list unit file will not land there; add a row only if the new file measures into the
  annotated band.

---

## 9. File-by-file change list

| # | file | change | est. |
|---|---|---|---|
| 1 | `cmt/metrics/stop_rule.py` | **NEW** — registries, `evaluate_stop_rule`, `metric_trajectory`, `stop_verdict_at`, `lower_criterion`, `validate_stop_rule` | **+280** |
| 2 | `cmt/metrics/gating.py` | docstring amendment §2.4; `_score_at` de-dup (W-1) | +10 / −15 |
| 3 | `cmt/metrics/__init__.py` | re-exports + `__all__` + docstring bullet | +12 |
| 4 | `cmt/sweep/expand.py` | `_parse_train_until` rewrite + strict keys; `_best_planted_epoch` re-point; `EPOCH_ELECTED` + `_elected_epoch` | +85 / −25 |
| 5 | `cmt/sweep/runner.py` | `_train_step_state` body; `BuildStep` docstring | +20 / −12 |
| 6 | `tests/metrics/test_bb_stop_rule.py` | **NEW** — unit + Hypothesis property | **+210** |
| 7 | `tests/sweep/test_bb_expand_validation.py` | schema / lowering / hash-invariance | +80 |
| 8 | `tests/sweep/test_bb_plant_gate.py` | `_train_step_state` seam over synthetic trees | +70 |
| 9 | `tests/guards/homes/core.py` | new `Home` row + F2 guard callable + amend the gating row | +45 |
| 10 | `tests/faults/registry.py` | 7 `Fault` rows | +85 |
| 11 | `cmt/sweep/AGENTS.md` | runtime-only list names the stop rule | +2 |
| 12 | `vqc/ledger.yaml` | rows for any deferred slice (R-5 / R-6) | +6 |
| 13 | *(generated)* | `python -m tests.guards.regen` after 9/12 | — |
| | **total** | | **≈ +905 / −52** |

Roughly **400 lines of production code, 360 of tests, 130 of fences**. The blast radius in `cmt/` is
two function bodies (`_parse_train_until`, `_train_step_state`) plus one new self-contained module.

**Suggested commit split** (each independently green):

1. W-1 (`_score_at` de-dup in `gating.py`) — pure refactor, zero behaviour change.
2. `stop_rule.py` + its unit tests + the `HOMES` row + fences + witness faults — *no consumer yet*.
3. `_parse_train_until` + `_train_step_state` + the equivalence/seam tests — the switchover.
4. `epoch: elected` (R-5) — additive.
5. `ftr` + direction (R-6) — if ruled in.

---

## 10. Risks and findings

| id | risk | severity | mitigation |
|---|---|---|---|
| **X-1** | Cost regression: today's loop early-exits at the first met epoch (`runner.py:993`); `no_improvement` needs the full prefix each pass | med | the §4.1 memo keyed on published (immutable) epoch dirs; caches values only, never `None`. Net cost lands *below* today's for long runs |
| **X-2** | **Checkpoint incoherence**: under `no_improvement` the run ends past its peak, so `epoch: planted` / last-epoch attachment picks the wrong checkpoint for every side-branch | **high** | `epoch: elected` (§6.3, R-5). Without it, authors must use `epoch: peak_planted` and the hazard is live and silent |
| **X-3** | Raising `criterion.threshold` to 0.98 for the stop rule also raises the **plant gate** bar to 0.98, gating out defense/interp nodes that build today | med | intended coupling (one bar), but it *must* be documented. Escape: leave `criterion.threshold: 0.95` and write `at_least: 0.98` explicitly on the threshold clause. R-7 gives both behaviours |
| **X-4** | Block quantisation: with `block_size: 5`, a clause firing mid-block is only *acted on* at the boundary — up to 4 epochs of wasted GPU | low | already true today; documented property, not a defect. `elected_epoch` still names the right checkpoint |
| **X-5** | `window: 3` with `epoch_floor: 1` means the run can never stop before epoch 3 | low | fenced: `validate_stop_rule` requires `epoch_floor >= window` |
| **X-6** | Strict unknown-key rejection is a behaviour change | low | verified all 66 sweeps use exactly the sanctioned keys. The `commented-sweep-entries-are-toggles` preference is unaffected — a toggled-out key is a *comment* |
| **X-7** | Two `HOMES` rows for one concept-family — the doctrinal risk | med | fences F1-F3; requires the R-1 ruling. If Tom rejects the amendment, fall back to growing `gating.py` under one row (R-2) — the code is identical, only the registry shape differs |
| **X-8** | `None`-hole patience semantics (clock counts epochs, not observations) is a judgement call | low | documented in the clause docstring + pinned by test; flagged here so it is a ruling, not a default |
| **W-1** | **Finding:** `criterion_met_at` (`:174-190`) and `criterion_metric_at` (`:212-228`) duplicate a 15-line read prologue *inside the home*. The back-compat proof (§5.1) depends on their `None` domains staying identical, so this duplication is now load-bearing | — | factor to `_score_at`; commit 1 |
| **W-2** | **Finding:** `expand.py:3296` silently drops unknown `criterion` keys. A `stop:` block written against an older checkout would be swallowed and the run would train to the ceiling with no warning | — | strict-key rejection (§4.4) |
| **W-3** | **Finding:** the epoch walk exists in three places — `runner.py:990-995`, `expand.py:2117-2129`, `expand.py:2154-2172`. `metric_trajectory` is the D2 home for it; §4.4 re-points `_best_planted_epoch` | — | included |
