# Per-epoch detection rows on the analysis read side — design proposal

**Status:** design only, implementation-ready. No source file was edited.
**Date:** 2026-08-13. **Branch context:** `claude/backdoor-detection-plantedness-7a419c`, worktree `trusting-booth-f6b753`.
**Prerequisite for:** running detection methods at several epochs per training run and relating
detectability to plantedness / ASR / FTR along the training trajectory.

---

## 0. The finding that decides the design

`epoch` is a **DERIVED** tidy column, not a config leaf.

- `cmt/analysis/tidy.py:95-96` — `_DERIVED_COLUMNS = ["function_hash", "dataset_hash", "training_hash", "epoch", ...]`
- `cmt/analysis/tidy.py:189` — `assert all("." not in c for c in _DERIVED_COLUMNS) and all("." in c for c in _RAW_COLUMNS)`
- `cmt/analysis/identity.py:142-158` — `cut_columns(drop)` is a projection over `tidy_schema.denormalized_columns()`, which returns only dotted `<level>.<field>` names.

Verified live:

```
chain_levels() = ('function', 'dataset', 'training', 'inference', 'scoring')
[c for c in denormalized_columns() if 'epoch' in c] == []
'epoch' in identity.cut_columns(identity.SEED) == False
```

And on the build side the epoch is deliberately kept out of identity: `TrainingCfg`
(`cmt/config_levels.py:840-851`) hashes `base_model / backend / tuning / lr / seed` and the docstring
says `epochs` "is deliberately ABSENT"; `cmt/artifact_tree/checkpoint.py:54-57` — the trained
checkpoint "is addressed by its **position** (training node + epoch index), not by a content hash".

**Consequence.** Two rows that differ only by epoch produce:

- the same `training_hash` → the same `NODE_KEY`,
- the same `group_key` (an `add_cut` hash over surviving *raw* columns),
- the same `pair_key`,
- the same `twin_hash`.

Epoch is an identity dimension with **no level**. That is the root cause of the whole failure class,
and it is exactly the D2 warning in the task brief: the read key changes no content hash, so every
identity guard stays green while the number is wrong.

The codebase already knows this and already has the correct pattern. `epoch` is in the same class as
`kind` / `scheme` / `negative_facet`, and the Y-frame already says so about those:

> `y_frame.py:261-263` — "`scheme` / `negative_facet` / `kind` are DERIVED dot-free columns NOT in
> `identity.cut_columns(SEED)` (§3.1 VERIFY), so `add_cut(df, SEED)` does NOT split them — the
> detector Y MUST extend the group-by with them explicitly or two distinct detector cuts collapse
> into one (wrong)."

with the finding asserted in-line at `y_frame.py:581-582` and regression-tested at
`tests/analysis/test_bb_y_frame.py:175-199`.

Three existing sites already treat epoch as an **explicit adjunct to a chain-derived key** and are
correct today:

| Site | Key | Correct? |
|---|---|---|
| `cmt/analysis/drops.py:69` `before_baseline_index` | `(pair_key, epoch, tt_row, metric_name)` | ✅ |
| `cmt/analysis/frames/base.py:113` `MFrame` | `("function_hash", "epoch", "layer", "metric_name")` | ✅ |
| `cmt/analysis/frames/m_frame.py:55-57` `_PROFILE_KEY` | `(function_hash, *W_CONTEXT, epoch, interp.method, metric_name)` | ✅ |

Two sites are missing it and are latent bugs *today* (§3):

| Site | Key | Correct? |
|---|---|---|
| `cmt/analysis/frames/y_frame.py` (5 builders) | `group_key` (+ detector extras) — **no epoch** | ❌ the subject of this proposal |
| `cmt/analysis/frames/m_frame.py:214-237` `_attach_model_diff` | `(twin_hash, layer, metric_name)` — **no epoch** | ❌ already live |

---

## 1. Recommended identity design

### Recommendation: **(ii) keep `NODE_KEY`; make `epoch` an explicit member of the Y read key — routed through ONE selector, not sprayed as a literal.**

### Why not (i) — extending `NODE_KEY` to include epoch

`NODE_KEY` is defined once at `cmt/analysis/identity.py:79`, fenced as a canonical home
(`tests/guards/homes/analysis.py:199-215`, `defined_once` + `routes_through`), re-exported by
`plant_gate.py:29`, and consumed by `y_frame`, `tom_quest/snapshot.py:33,255-259` and the digest.

Four things break, one of them fatally:

1. **It destroys the plant gate.** `plant_gate()` (`plant_gate.py:116-133`) groups by `NODE_KEY` and
   *builds the per-epoch plantedness series inside that group*, then hands the ordered series to the
   SSOT `metrics.planted_epoch(series)` (`:151`). If epoch joined `NODE_KEY`, every series would have
   length 1 and `planted_epoch` would be undefined. The gate's whole reason to exist is that
   `NODE_KEY` is the thing an epoch series is indexed *within*. This alone is decisive.
2. **It contradicts `NODE_KEY`'s own definition.** Its docstring (`identity.py:76-79`) says "the
   literal stored path-chain prefix, seed KEPT, **stopping at training**. NOT a drop-spec — these are
   the directory hashes." `epoch-N` is a positional child of `training+`, not a content hash
   (`checkpoint.py:54-57`). Admitting it makes `NODE_KEY` a mixed content/position key, and its home's
   `owns` text becomes false.
3. **It breaks the tom_quest snapshot row grain.** `snapshot.py:1154-1267` emits one row per
   `NODE_KEY` with epochs as *arrays inside* the row (`trajectories.completed_epochs`,
   `per_judge[].by_epoch`), and states the correspondence explicitly at `:619-622`: "The snapshot row
   is per-NODE_KEY (one seed), so the fraction at row grain IS the indicator; the browser averages it
   across seed-sibling rows to recover the seed-pooled fraction the Y-frame computes." A per-epoch
   `NODE_KEY` explodes the snapshot and invalidates that sentence.
4. **It silently inflates `n` in the plantedness trend.** `estimates/plantedness.py:74-82` counts one
   Bernoulli trial per gate row ("Each per-seed NODE_KEY row is its own Bernoulli trial"). Per-epoch
   gate rows multiply the Binomial `n` with no signal added.

Blast radius of (i): the `NODE_KEY` home fence + `plant_gate` + `y_frame` + `snapshot` + `estimates/plantedness`
+ the digest — and it makes the plant gate unimplementable.

### Why (ii)

- It is the **existing model**: a derived, dot-free column that `add_cut` cannot split is added to the
  group-by explicitly. `kind`/`scheme`/`negative_facet` already work exactly this way in the same file.
- It matches the three sites that already do it right (`drops`, `MFrame._KEY`, `_PROFILE_KEY`).
- It keeps `NODE_KEY` meaning what it says, keeps the plant gate implementable, and leaves the
  snapshot grain untouched.
- Blast radius: `y_frame.py` + a guard + a loud refusal in `estimates/report.py`. Nothing else *must*
  change to be correct (see §3).

### The critical refinement: one selector, not 23 literals

A naive reading of (ii) is "add `"epoch"` to every group-by". Measured, that is **13 `group_by` sites
and 10 `join(..., on=...)` sites** in `y_frame.py` alone:

```
121  joined.group_by(grp_cols)                       # NODE_KEY walk (leave alone)
187  rows.group_by("group_key")                      # mitigator _residual
198  drop_rows.group_by("group_key")                 # mitigator y_raw
206  ftr_after.group_by("group_key")                 # mitigator seed band
217  base.group_by("group_key")                      # mitigator labels
222-225  .join(..., on="group_key")  x4
285  cut_cols = ["group_key","kind","scheme","negative_facet"]
293  comp.group_by(cut_cols)                         # detector companions
298  auroc_rows.group_by(cut_cols)                   # detector y_raw
305  .join(n_pos, on=cut_cols).join(n_neg, on=cut_cols)
342  recon_rows.group_by("group_key")                # reconstructor
402  part.group_by("group_key")                      # attack partition mean
409  .group_by("group_key")                          # attack seed band
416  rows.group_by("group_key")                      # attack labels
421-423  .join(..., on="group_key")  x3
459  rows.group_by("group_key")                      # capability
497  grp_nodes.group_by("group_key")                 # _attach_group_plant_gate
506  out.join(grp_summary, on="group_key")
```

Note the brief's "cut_cols appears in FIVE builders" is **not** what the code says: the name `cut_cols`
exists only in `_build_detector` (`:285`); the other four builders use the bare string `"group_key"` at
12 distinct sites. Spraying a literal across 23 sites is precisely the re-spelling D2 forbids, and a
single missed site is a silent cross-epoch average with no test able to see it.

**Therefore: hoist the read key into one selector and route every site through it.** This is the
project's own standing order — "any join / selection / pairing key routes through its one selector; a
hand-rolled read-key changes no content hash, so it mis-joins silently while every identity guard
stays green".

Proposed shape, at the top of `y_frame.py`:

```python
EPOCH_ALL = "all"
EpochPolicy = str | int  # "planted_epoch" | "last" | "all" | <fixed int>

# The Y-frame's ONE read key. `epoch` is a DERIVED (dot-free) tidy column and is therefore
# structurally invisible to identity.cut_columns(SEED) -- the same class as kind/scheme/
# negative_facet (y_frame.py:261). Under EPOCH_ALL it MUST be an explicit member of every
# group-by and every join on the Y path, or two epochs of one node average into one row that
# no identity guard can see (D2). Every builder calls this; the literal is spelled nowhere else.
_GROUP_KEY = "group_key"
EPOCH_COL = "epoch"

def y_group_cols(epoch_policy: EpochPolicy, *extra: str) -> list[str]:
    per_epoch = (EPOCH_COL,) if epoch_policy == EPOCH_ALL else ()
    return [_GROUP_KEY, *per_epoch, *extra]
```

Then every site becomes `df.group_by(gc)` / `.join(x, on=gc)` where
`gc = y_group_cols(epoch_policy)` (detector: `y_group_cols(epoch_policy, "kind", "scheme", "negative_facet")`),
and the frame key becomes `YFrame(data=out, key=tuple(y_group_cols(epoch_policy)))`.

Under `"all"`, `pl.col("epoch").first().alias("epoch")` is dropped from the agg list (epoch is now a
key, not an aggregate) and `_select_read_epoch_rows` becomes a pass-through.

---

## 2. Back-compat and how to verify it

### Flag shape

Extend the existing `epoch_policy`, do not add a second flag. `EPOCH_ALL = "all"` joins
`"planted_epoch" | "last" | <int>`. Default stays `"planted_epoch"` at `y_frame.py:538` and
`report.py:62` stays as-is.

Reject an unknown policy loudly, as today (`_read_epoch_for_node` `:102`), and reject `"all"` reaching
`_read_epoch_for_node` at all (it must never be called under `"all"`).

### Why the default path is unchanged *by construction*

Under any policy `!= "all"`, `y_group_cols(policy)` returns exactly `["group_key"]` (and the detector's
4-element list in the same order as today's `cut_cols`), `_select_read_epoch_rows` is untouched, the
`pl.col("epoch").first()` aggs stay, and `YFrame.key` is `("group_key",)`. Same inputs, same
expressions, same output projection (`_OUTPUT_COLUMNS`, `:512-533`).

### How to VERIFY it, not assert it

There is **no golden or snapshot test over the Y-frame today** (confirmed: no `golden` file under
`tests/analysis/`; the only goldens are build-side, `tests/sweep/test_bb_expand_golden.py`). So the
verification must be built as part of this change, and it becomes permanent coverage.

Three layers, cheapest first:

1. **Pinned-output equality test (new, load-bearing).**
   *Before* touching `y_frame.py`, run a one-shot script that builds a deterministic in-test tidy
   fixture — ≥3 nodes × ≥3 epochs × ≥2 seeds × all five families (mitigator / detector /
   reconstructor / attack / capability), including a twin floor and a degenerate detector cut — and
   writes `tests/analysis/data/y_frame_baseline.parquet` from `build_y_frame(fixture).data`. Commit
   that artifact. After the change, assert
   `built.sort(_SORT).equals(pl.read_parquet(baseline).sort(_SORT))` with dtypes and column order
   checked (`built.columns == baseline.columns`, `built.schema == baseline.schema`).
   **Caveat that must be stated in the test:** polars `group_by` does not guarantee row order and the
   current code never sorts, so "byte-identical" is well-defined only *up to a canonical sort*. Do
   **not** add `maintain_order=True` in this change to fake determinism — that is a behavior change of
   its own. Sort both sides on a fixed key list and say so in the docstring.

2. **Real-data frame diff (the empirical check).**
   On a real `tidy.parquet` (a123 corpus / Turing), run `build_y_frame(tidy)` on `master` and on the
   branch, write both, and compare after the same canonical sort. This is a *mechanic* (two frames are
   equal), so asserting it is fine under D15; the row counts / node counts are *numbers* and get
   **recorded** in the PR body, never asserted.

3. **End-to-end report byte-diff.**
   Run `python -m cmt.analysis` → `run_estimate` on the same tidy on both sides and `diff` the emitted
   `analysis_report.md` / `analysis_report.<model>.md` byte-for-byte. The report is formatted markdown
   with fixed float precision (`_fmt` / `_fmt_u`, `report.py:75-90`), so a byte-identical report is a
   strong end-to-end statement that nothing leaked through the estimates layer.

4. **Run the right tier.** Measured on this box: `tests/analysis/test_bb_y_frame.py` is on the
   slow-demotion table (`tests/guards/suite_budget.py:363`) and reports **"16 deselected"** under the
   bare commit tier. The Y-frame suite only runs under the full tier. So the gate for this change is
   `pytest -m "not gpu"`, never a bare `pytest`.

---

## 3. Downstream blast radius

Legend: **BREAKS** = raises / obviously wrong. **SILENT** = plausible wrong number, no error.
**FINE** = unaffected. "under `"all"`" means: only when a caller opts in.

### 3a. The contract that does not exist

`Frame.__post_init__` (`base.py:92-95`) checks only that key columns **exist**:

```python
missing = [c for c in self.key if c not in self.data.columns]
if missing:
    raise ValueError(f"frame key columns missing from data: {missing}")
```

There is **no uniqueness check anywhere on the Y path** — no `is_duplicated()`, no `n_unique()` guard,
no 1:1 validation. The uniqueness contract exists only as prose in four docstrings:

- `base.py:83-85` — "`key`: the column name(s) that **uniquely identify** a row of this frame."
- `y_frame.py:110` — "Each NODE_KEY reads ONE epoch (the fixed policy)."
- `rq4.py:210-211` — "the Y-frame already carries one row per group at its fixed read epoch."
- `plantedness_regression.py:68` — "one row per group … **the report dedups it per group**" — **the
  dedup does not exist in `report.py`**. That docstring is already false.

### 3b. Table

| Consumer | Path | Behavior under per-epoch Y | Verdict |
|---|---|---|---|
| `estimates/model.py:162,200-207,289-292` `build_design` | every Y row = one likelihood observation `y[i]`; flat `(n_obs,)` design with **no group index / random effect** | N epochs → N-fold pseudo-replication; `n_obs` inflates, posteriors falsely tighten, nodes with more epochs are over-weighted, and the seed band `y_seed_std/sqrt(n_seeds)` (`:263`) no longer describes the observation | **SILENT — worst case. Must gate.** |
| `estimates/report.py:145-157` `_cut_for` | cut is `{method_family[, defense]}`; **epoch is never a cut dimension** | all epochs of a node pool into one fit | **SILENT** |
| `estimates/report.py:167-173` `_cut_rows` | filter chain, no dedup | passes the fan-out straight through | **SILENT** |
| `estimates/report.py:176-184` `_family_seed_std` | one δ-calibration entry per row | δ reweighted toward high-epoch nodes | **SILENT** |
| `estimates/report.py:187-211` `_joined_xy` | `y_rows.join(x_dedup, on="truth_table")`; X is deduped, Y is not | correlation `n` inflates | **SILENT** |
| `estimates/report.py:941-994` RQ-B | `frames.y.data.join(x_coord, on="truth_table")` then `join_m_to_y` | same inflation | **SILENT** |
| `estimates/rq4.py:193-239` `_w_index` | re-filters `yframe.data` with the same cut + `planted == True`, relies on **positional parity** with `build_design` | parity is preserved (same filter, same order) but `w_idx` multiplies; the docstring at `:210-211` becomes false | **SILENT (parity holds, semantics don't)** |
| `estimates/screen.py:261-264` `_build_responses` | explicit `group_by(["base_model","target_behavior","arity","response","response_kind","truth_table"]).agg(mean)` — **no epoch, no defense** | already mean-collapses, so no `n` inflation; but epochs are averaged into one ρ point *undeclared* | **SILENT but benign — the safest module** |
| `estimates/mediation.py:238-266` `join_m_to_y` | key `["function_hash", *W_CONTEXT∖judge]`; **M side is already epoch-collapsed by mean** (`:242-247`), Y side is not | one constant M value fans across N Y epochs → N observations against a constant mediator | **SILENT** |
| `estimates/plantedness.py:53,74-82` | consumes `plant_gate()` output, one Bernoulli trial per **gate** row | **unaffected** iff `plant_gate()` keeps returning one row per `NODE_KEY` — which is why the trajectory must be a *separate* function (§4) | **FINE (with the §4 constraint)** |
| `estimates/plantedness_regression.py:76,115-127` | `build_design(cut={}, y_column="plantedness_at_epoch")` — **empty cut, every Y row enters** | worst per-row inflation of all; and its "the report dedups it" docstring is already wrong | **SILENT** |
| `estimates/frequentist.py`, `dose_response.py`, `auroc.py` | pure numpy over the row arrays | inherit whatever `n` they are handed; `dose_response` `n<6` guard and AIC/BIC/WAIC all move | **SILENT (inherited)** |
| `estimates/outcomes_registry.py` | declares `y_column` / `plant_gated` / `method_family` per family; no grouping | `method_family` is the only cut for undefended families → an epoch axis needs a cut extension here eventually | **FINE now** |
| **`analysis/twin_join.py`** `join_on_twin_hash` | keyed on `twin_hash` **alone** | **The Y-frame never calls it** (`y_frame.py:65,518` only carries `twin_hash` as a label column). So per-epoch **Y** rows do not break P-g. | **FINE — but see the pre-existing break below** |
| `frames/m_frame.py:199-237` `_attach_model_diff` | subsets `rows` by `(layer, metric_name)`, then joins back `on=["twin_hash","layer","metric_name"]` | **ALREADY BROKEN for multi-epoch interp.** See below. | **BREAKS (live today)** |
| `tidy.py:1378-1430` `twin_join_rows` | `by_side[(twin_hash, function_hash)]`, same headline-preference tiebreak | epoch-blind, last-write-wins | **SILENT (live today)** |
| `tom_quest/snapshot.py:574-585` `_twin_index` | `out[consumer_function_hash] = j` | one twin record per function hash, last pair wins | **SILENT (live today)** |
| `tom_quest/snapshot.py` (whole) | does **not** import `build_y_frame` / `YFrame` / `plant_gate`; reads long tidy rows directly and recomputes plantedness via the CORE SSOT | epochs already live as arrays *inside* a per-`NODE_KEY` row (`trajectories`, `per_judge[].by_epoch`, `headline.display_epoch`) | **FINE** |
| boolback saved views | Convex view specs over `SNAPSHOT_SCHEMA_VERSION = 3` / facade `SCHEMA_VERSION = 4`; the snapshot payload does not change | | **FINE** |
| `analysis/read_cli.py` | separate CLI read path; never persisted; never feeds the Y-frame | but has its own replicate-collision defect (§4b) | **FINE for Y; broken for the experiment** |
| `dev/analysis/run_interp_analysis.py:86,88,118` | `build_frames(tidy)`, dumps `y.data` to CSV; `ycols` omits `epoch` | would dump N× rows with no epoch column to tell them apart | **SILENT** |

### 3c. The P-g twin pairing — checked carefully, as asked

`twin_hash` is minted at the **Plan** level: `twins.twin_hash(consumer_hash, twin_chain_hash, needs)`
(`cmt/sweep/twins.py:194-206`) hashes `{consumer, reference, needs}`. It carries **no epoch**, because
`plan.epochs` is a runtime ceiling, not a hashed field. So **one consumer plan running interp at
epochs {1,3,5} yields ONE `twin_hash` for all three**.

This is the *same* defect the codebase already fixed once, for defenses:

> `twins.py:213-216` — "The plain `twin_hash` is computed at the defense-BLIND Plan level, so a
> consumer running N defenses yields ONE key — every defense-on-twin would collide onto it."

and the fix was `defense_twin_hash(consumer, reference, needs, defense_chain_hash)` (`:209-228`) —
an *additive, parallel* key that mixes the extra dimension in.

`join_on_twin_hash` does not raise on 1:many. It collapses, then may drop:

```python
# twin_join.py:57-68
for r in group:
    fh = r.get("function_hash", "-")
    is_extra = str(r.get("role") or "") == "extra"
    if fh not in by_function or (not is_extra and r.get("value") is not None):
        by_function[fh] = r          # LAST-WRITE-WINS across epochs
if len(by_function) != 2:
    continue                          # silently skipped, no error
```

With epochs {1,3,5} on both sides and one `(layer, metric_name)`, `len(by_function)` is still **2**
(two function dirs), so the guard never trips. It picks one arbitrary row per side — **possibly from
different epochs** — computes one `model_diff`, and `m_frame.py:237` broadcasts it to all three epochs
via `join(..., on=["twin_hash","layer","metric_name"])`.

`MFrame`'s own key is `("function_hash","epoch","layer","metric_name")` (`base.py:113`,
`m_frame.py:39`) — the M-frame **already declares epoch as identity** while its twin join ignores it.
That inconsistency is a live bug, and the planned experiment (interp/probe at several epochs)
triggers it directly.

**Fix (2 lines, in this change):** add `epoch` to `_attach_model_diff`'s subset key and to the
join-back key:

```python
by_le.setdefault((r.get("epoch"), r.get("layer"), r.get("metric_name")), []).append(r)
...
measurements.join(diff_map, on=["twin_hash", "epoch", "layer", "metric_name"], how="left")
```

`tidy.twin_join_rows` and `snapshot._twin_index` have the same shape; recommend a ledger entry rather
than fixing all three here (see §7).

**Answer to the brief's question:** per-epoch **Y** rows do *not* break the twin join, because the
Y-frame does not use it. The twin join is nonetheless already broken across epochs on the **M** path,
and that must be fixed as part of this work because the same experiment produces the data.

---

## 4. The non-collapsing plant gate

### 4a. Yes — and it must be the PRIMITIVE, not a second walker

`plant_gate()` (`plant_gate.py:73-172`) builds `per_epoch: dict[int, float | None]` at `:122-133` and
then discards it, emitting one row per `NODE_KEY` with `planted_epoch` / `planted` /
`plantedness_at_epoch`.

Two hard reasons the trajectory must exist:

1. Under `epoch_policy="all"`, `_attach_group_plant_gate` (`:483-509`) currently attaches the *single*
   `plantedness_at_epoch` from the collapsed gate to **every** Y row of that group. On a per-epoch
   frame that means every epoch's row carries the same plantedness — the exact quantity the experiment
   is trying to correlate against detectability, held constant. Per-epoch Y is **useless** without a
   per-epoch plantedness to join it to.
2. `estimates/plantedness.py:74-82` needs `plant_gate()` to stay one-row-per-`NODE_KEY`. So the
   trajectory cannot be a *change* to `plant_gate()`; it must be a sibling.

### 4b. Canonical home

**`cmt/analysis/frames/plant_gate.py` — same module, sibling function. Do not create a new module.**

- The tier-R home `"X/M/Y frames + plant gate (tidy read-time projections)"`
  (`tests/guards/homes/registered.py:943-967`) already has `covers=("cmt/analysis/frames/",)`, so a
  file there is claimed either way and `test_every_live_file_is_claimed` is satisfied. Same-module is
  therefore not forced by the registry — it is forced by D2.
- `epoch_plantedness` is already "the ONE analysis-side per-epoch plantedness from tidy target_rate
  rows helper" (`plant_gate.py:41-42`), lives here, and already carries a witness fault
  (`registry.py:261-286` `plantedness-formula-reinline-plant-gate`).
- Decisively: if the trajectory lived elsewhere it would re-walk the tidy and rebuild the same series,
  which is the duplication D2 forbids. Instead, **invert the dependency**:

```python
def plant_trajectory(tidy: pl.DataFrame) -> pl.DataFrame:
    """One row per (NODE_KEY, epoch): the plantedness series, NOT collapsed.
    Columns: *NODE_KEY, truth_table, arity, epoch, plantedness, is_twin_floor."""

def plant_gate(tidy: pl.DataFrame) -> pl.DataFrame:
    """UNCHANGED signature + output: one row per NODE_KEY. Now a COLLAPSE of
    plant_trajectory() through the metrics SSOT, so the series is built once."""
    return _collapse_trajectory(plant_trajectory(tidy))
```

`_collapse_trajectory` holds the existing `:135-170` logic verbatim (twin-floor short-circuit,
`_plantedness.planted_epoch(series)`, the planted-else-last read value). Output is byte-identical;
the series loop exists once; and a future reader cannot obtain a trajectory except through the
primitive.

`__all__` becomes `["NODE_KEY", "epoch_plantedness", "plant_trajectory", "plant_gate"]`.

### 4c. Scope — what the trajectory frame carries

**Plantedness only.** Not ASR/FTR/AUROC.

`y_asr` / `y_ftr` per `(group_key, epoch)` already fall out of `_build_attack` under
`epoch_policy="all"`; AUROC per `(group_key, epoch, kind, scheme, negative_facet)` falls out of
`_build_detector`. Putting them in the gate would duplicate two builders.

The `(epoch, plantedness, asr, ftr, auroc)` trajectory the experiment wants is therefore a **join**
performed by the consumer:

```
build_y_frame(tidy, epoch_policy="all").data      # per (group_key, epoch, [detector cut])
    .join(plant_trajectory(tidy), on=[*NODE_KEY, "epoch"])
```

Note the grain mismatch to handle explicitly: Y is seed-**pooled** (`group_key` drops the seeds),
the trajectory is per-`NODE_KEY` (seed **kept**). So the join must either aggregate the trajectory to
`(group_key, epoch)` first — which requires `add_cut` on the trajectory — or the consumer joins at
`NODE_KEY` grain. **Recommendation:** `_attach_group_plant_gate` does the aggregation internally under
`"all"` (mean `plantedness` over the group's constituent `NODE_KEY`s *at that epoch*), exactly mirroring
what it does today at `:504` for the single read epoch. That keeps `plantedness_at_epoch` meaning the
same thing in both modes: "the group-mean continuous plantedness at this row's epoch".

### 4d. The `read_cli` / `MetricRecord` replicate collision

Confirmed. `MetricRecord` (`read_cli.py:168-187`) carries `name, value, model, behavior, function,
arity, epoch, source, scheme, negative_facet, method` — **no seed, no `training_dir`**. The word
"seed" does not occur anywhere in `read_cli.py`. `_score_record` (`:529-533`) drops `cell.training_dir`
(which the `Cell` at `:120-132` does carry, as "the content-addressed training node dir"), and
`metric_report` buckets on `_GROUP_DIMS = ("function", "model", "epoch", "behavior")` (`:657`) and
means within the bucket.

So two replicate cells differing only in `training.seed` — or in `lr`, `tuning`, `backend`, or
`dataset.seed` — are indistinguishable and silently averaged. Since the experiment will read
trajectories out of this CLI, this matters.

**Recommended fix (small, in scope):**

- add two fields to `MetricRecord`: `seed: str = "-"` (the composite `ds/tr/inf` spelling the tidy
  uses at `tidy.py:497`) and `node: str = "-"` (the `training_hash`, i.e. the `NODE_KEY` tail — the
  content-addressed identity the `Cell` already holds as a `Path`);
- thread them through `_score_record` / `_sidebranch_record` from `cell`;
- add `"seed"` to `_GROUP_DIMS` and a `_group_value` branch;
- **do not** add `node` to `_GROUP_DIMS` (it would fragment the display); carry it as provenance so a
  collision can at least be *seen*.

Adjacent one-liner worth taking: `_scored_epochs` (`:250`) uses `sorted(training_dir.glob("epoch-*"))`,
which is **lexicographic** — `epoch-10` sorts before `epoch-2`. Epoch values are re-parsed per dir so
they are correct, but list order is not numeric and `best_epoch` tie-breaking (`:451-453`, strict `>`)
depends on order. Sort by `_epoch_of`.

Out of scope but worth a ledger line: `tidy.py:497` uses `.get('seed', 0)`, so a seed-less config
silently reads as seed 0.

---

## 5. Guards

### 5a. The regression to prevent

*"A group-by or join on the Y path that omits the epoch column while the policy is per-epoch."*
It must be impossible to add a 14th `group_by("group_key")` to `y_frame.py` and have the suite stay green.

### 5b. The structural fence — a new canonical home

There is **no existing guard anywhere that inspects polars `group_by` / `join` calls** (the only
`group_by` mentions under `tests/` are ordinary assertions in `test_bb_identity.py:137-165`). So this
is new machinery, built on two existing primitives in `tests/guards/home_guards.py`:

- `assert_ast_pattern_confined(pattern, allow_files)` (`:605-627`) — AST **shape** match with a `_`
  wildcard. Precedent uses: `homes/core.py:64` `('_.split("@", 1)', ("cmt/config.py",))`;
  `homes/sweep.py:401-403`.
- `assert_source_confined(fragment, allow_files)` (`:518`) — raw code-text fragment, docstrings blanked.
- Bespoke `ast.walk` precedent to copy for the argument inspection: `homes/methods.py:72-90` (the
  "no method file calls `.step()` on an optimizer" walk).

`Home.__post_init__` (`canonical_homes.py:230-265`) requires **exactly one** of a bespoke `guard=` or
one-or-more declarative fields, so all three assertions go inside one bespoke callable. Proposed row
in `tests/guards/homes/analysis.py`:

```python
Home(
    name="the Y-frame read key (`y_group_cols`)",
    owns=(
        "the ONE group-by / join key of every Y-frame family builder, including whether `epoch` "
        "is a key column under epoch_policy='all'"
    ),
    home_files=("cmt/analysis/frames/y_frame.py",),
    symbols=("y_group_cols", "EPOCH_ALL", "EPOCH_COL"),
    tier="S",
    guard=_y_read_key_guard,
),
```

with

```python
def _y_read_key_guard() -> None:
    # (1) the selector is defined exactly once, tree-wide
    assert_defined_once("y_group_cols"); assert_defined_once("EPOCH_ALL")
    # (2) the literal read key is spelled NOWHERE -- the empty allow-list is the fence
    assert_source_confined('group_by("group_key")', ())
    assert_source_confined('on="group_key"', ())
    # (3) inside the home, every group_by/join key argument is ROUTED (a Name or a Call),
    #     never a bare string Constant or a List of Constants.
    #     AST-walk cmt/analysis/frames/y_frame.py; for each ast.Call whose func is an
    #     ast.Attribute with attr in {"group_by", "join"}, inspect the key argument
    #     (positional 0 for group_by; keyword "on" for join) and reject
    #     ast.Constant / ast.List-of-Constant. The NODE_KEY walk at :121 passes
    #     (`grp_cols` is a Name); `pl.struct(...)` and non-key joins are unaffected.
```

Assertions (2) and (3) are complementary: (2) stops a copy landing in a *different* file, (3) stops a
new un-routed key landing *inside* the home. Neither can be satisfied by comments — `code_text` has
docstrings blanked (`home_guards.py:231-345`).

### 5c. The invariant fence — a semantic test

Structural guards cannot see "the number averaged". Add to `tests/analysis/test_bb_y_frame.py`,
modelled line-for-line on the existing `test_detector_group_key_verify_and_no_collapse` (`:175-199`):

```python
def test_epoch_all_does_not_collapse_across_epochs() -> None:
    # The finding that justifies the explicit key extension (mirrors :581-582 for scheme/facet).
    assert "epoch" not in identity.cut_columns(identity.SEED)
    # ONE node, ONE detector cut, TWO epochs with different auroc.
    #   epoch_policy="all"           -> TWO rows, {1: 0.9, 3: 0.1}   (never one row at 0.5)
    #   epoch_policy default         -> ONE row, the planted epoch
    #   key uniqueness holds in BOTH -> .select(yf.key).is_duplicated().any() is False
```

Plus:

- `test_plant_trajectory_carries_every_epoch` — N epochs in, N rows out, plantedness matching
  `epoch_plantedness` per epoch.
- `test_plant_gate_output_unchanged_by_trajectory_refactor` — the pinned-parquet equality of §2(1)
  applied to `plant_gate()` as well.
- `test_frame_key_uniqueness_enforced` — see 5d.
- `test_y_frame_baseline_parquet_equality` — the §2(1) pinned-output test.

### 5d. The cheapest structural win: enforce the `Frame` key contract

`base.py:83-85` documents uniqueness and `__post_init__` never checks it. Add:

```python
dupes = self.data.select(list(self.key)).is_duplicated().sum()
if dupes:
    raise ValueError(f"frame key {self.key} is not unique: {dupes} duplicated rows")
```

This converts *every* future silent 1:many on X/Y/M into a loud construction error.

**Stage it deliberately.** It may fire on existing real data — most plausibly the M-frame, given
`_attach_model_diff`. That would be a *finding*, not a blocker: add the check, run against a real
`tidy.parquet`, **record** what it catches, fix or add a rationaled exemption, then merge. Do not
merge the check and the discovery in one blind step.

### 5e. Witness faults (D8)

The new tests land in the **existing** `tests/analysis/test_bb_y_frame.py`, so the born-with-witnesses
*gate* (`tests/faults/test_bb_witness_gate.py`, `B8_CUTOFF = "2026-07-08"`, keyed on new test **files**)
does not fire — but the standing order does. Register in `tests/faults/registry.py`, verify with
`python -m tests.faults.check`:

| Fault id | target_file | match → replacement | killed_by |
|---|---|---|---|
| `y-read-key-drops-epoch` | `cmt/analysis/frames/y_frame.py` | the `per_epoch = (EPOCH_COL,) if ... else ()` line → `per_epoch = ()` | `tests/analysis/test_bb_y_frame.py::test_epoch_all_does_not_collapse_across_epochs` |
| `y-read-key-respell-group-key` | `cmt/analysis/frames/y_frame.py` | one routed `group_by(gc)` → `group_by("group_key")` | `tests/guards/test_bb_canonical_homes.py::test_home_guard_passes[the Y-frame read key (\`y_group_cols\`)]` |
| `plant-trajectory-collapses-epochs` | `cmt/analysis/frames/plant_gate.py` | the per-epoch row append → emit only `ordered_epochs[-1]` | `tests/analysis/test_bb_y_frame.py::test_plant_trajectory_carries_every_epoch` |
| `frame-key-uniqueness-removed` | `cmt/analysis/frames/base.py` | the `is_duplicated` block → `pass` | `tests/analysis/test_bb_y_frame.py::test_frame_key_uniqueness_enforced` |

The second one follows the established pattern of a home fence witnessed by its own parametrized
node id (cf. `registry.py:261-286`, `:249-260`).

### 5f. Refuse rather than pseudo-replicate

The single most valuable behavioral guard is a **loud refusal** in the estimates layer. `build_design`
has no group index and no repeated-measures term; a per-epoch frame reaching it produces a
well-formed, over-confident wrong posterior. Add to `report._fit_cell` (or `build_design` itself):

```python
if ydf.select(["group_key"]).is_duplicated().any() and "epoch" not in cut:
    raise ValueError(
        "per-epoch Y rows reached build_design without epoch in the cut: each row would be an "
        "independent observation, N-fold pseudo-replicating every node. Aggregate to one epoch, "
        "or add the repeated-measures term (ledger: y-per-epoch-estimator)."
    )
```

This is what makes it safe to land the read side *before* the YAML change: the data becomes
available and the naive fit becomes impossible.

---

## 6. File-by-file change list

| # | File | Change | Est. |
|---|---|---|---|
| 1 | `cmt/analysis/frames/plant_gate.py` | extract `plant_trajectory()`; `plant_gate()` becomes `_collapse_trajectory(plant_trajectory(tidy))`; extend `__all__` + docstring | +70 / −40 |
| 2 | `cmt/analysis/frames/y_frame.py` | `EPOCH_ALL` / `EPOCH_COL` / `y_group_cols()`; route all 13 `group_by` + 10 `join` sites; `_select_read_epoch_rows` pass-through under `"all"`; drop the 5 `epoch.first()` aggs under `"all"`; `_attach_group_plant_gate` joins the trajectory at `(group_key, epoch)`; `YFrame(key=tuple(y_group_cols(policy)))`; docstring | +90 / −45 |
| 3 | `cmt/analysis/frames/base.py` | key-uniqueness check in `Frame.__post_init__` | +12 |
| 4 | `cmt/analysis/frames/__init__.py` | export `plant_trajectory`, `EPOCH_ALL`, `y_group_cols` | +4 |
| 5 | `cmt/analysis/frames/m_frame.py` | add `epoch` to `_attach_model_diff`'s subset key + join-back key (latent-bug fix, §3c) | +3 / −3 |
| 6 | `cmt/analysis/estimates/report.py` | thread `epoch_policy` through `build_frames` / `run_estimate` (default unchanged); add the §5f loud refusal | +18 |
| 7 | `cmt/analysis/read_cli.py` | `MetricRecord.seed` / `.node`; thread through `_score_record` / `_sidebranch_record`; `_GROUP_DIMS` + `_group_value`; numeric epoch sort | +20 / −6 |
| 8 | `tests/guards/homes/analysis.py` | the `Home` row + `_y_read_key_guard` (3 assertions incl. the AST walk) | +55 |
| 9 | `tests/guards/homes/registered.py` | add `plant_trajectory`, `y_group_cols`, `EPOCH_ALL` to the tier-R symbol tuple | +3 |
| 10 | `tests/analysis/test_bb_y_frame.py` | 5 new tests (§5c) incl. the pinned-output equality | +140 |
| 11 | `tests/analysis/data/y_frame_baseline.parquet` | **new**, generated *before* the change | ~10 KB |
| 12 | `tests/faults/registry.py` | 4 `Fault` rows (§5e) | +70 |
| 13 | `vqc/ledger.yaml` | 6 entries (§7) | +30 |
| 14 | `AGENTS.md`, `vqc/constitution.md` | regenerated only — `PYTHONPATH=. python -m tests.guards.regen` | generated |

**No DAG edit.** A new symbol under `cmt/analysis/frames/` maps to node `analysis` via the prefix
table (`tests/guards/dag.py:79`) and imports only `analysis/` + `trigger_logic` + `cmt.metrics`, all
covered by the existing `("analysis","core")` edge. (Caution for the future: the `analysis →
methods.*` and `analysis → sweep` edges exist but are `RESTRICTED_TO` `tidy.py` / `causal_read.py` /
`read_cli.py`, so a frames module importing those would be red.)

**Total: roughly 400 added / 95 removed lines of source+test, plus one small binary fixture.**

### Suggested landing order

1. Generate + commit `y_frame_baseline.parquet` and the equality test **against unmodified code** (it
   must pass on `master`). This is the back-compat oracle; it has to exist before the change.
2. `Frame` key-uniqueness check → run the full tier + a real-tidy smoke → **record** what it catches.
3. `plant_trajectory` refactor (output byte-identical; the baseline test is the proof).
4. `y_group_cols` + `EPOCH_ALL` in `y_frame.py`.
5. The home + guard + witness faults; `python -m tests.faults.check`.
6. `m_frame` epoch fix; `report` refusal; `read_cli` seed field.
7. Full tier `pytest -m "not gpu"`, `uvx mypy --no-incremental`, `python -m tests.guards.regen`.
8. **Only then** the sweep YAML `epoch:` list.

---

## 7. Risks

**R1 — "byte-identical" is only defined up to row order.** Polars `group_by` does not guarantee order
and `y_frame` never sorts. The baseline comparison must apply a canonical sort to both sides and say
so. Do **not** "fix" this by adding `maintain_order=True` in this change — that is its own behavior
change and its own perf question.

**R2 — the key-uniqueness check may fire on existing data.** Most likely the M-frame, via the
`_attach_model_diff` defect. Stage it (§5d): add, run, record, then fix or exempt. Merging it blind
could red the suite on real data for a reason unrelated to this change.

**R3 — nullable `epoch`.** `epoch` is `None` on pure-function metric rows (`tidy.py:990`) and on scan
rows (`tidy.py:1239`). Under `"all"` a null epoch becomes a legitimate group-key value. The detector
builder already filters `kind != "scan"` (`y_frame.py:279`), but nothing filters the others. Assert
non-null `epoch` on every row entering a per-epoch group-by and fail loud; a null there means a
walker emitted an epochless row into an epoch-scoped family.

**R4 — epoch 0 exists.** `checkpoint.resolve` returns `epoch=0` for an imported `checkpoint+` node
(`cmt/artifact_tree/checkpoint.py:178`) and `want_epoch0` produces base-checkpoint scorings
(`sweep/runner.py:407-439`). Under `"all"` the untrained base becomes a Y row where today the plant
gate excludes it. That is arguably *desirable* — it is the trajectory's origin — but it is a semantic
choice that must be **pinned by the guard test**, not discovered later. Recommendation: `"all"`
includes epoch 0 when present; the consumer filters.

**R5 — fan-out size.** ~567 nodes × N epochs. At N=10 the Y-frame grows an order of magnitude. Polars
handles it, but note that today's default path already has a Python-level `iter_rows` mask in
`_select_read_epoch_rows` (`y_frame.py:130-134`) which is O(rows) in Python. Under `"all"` that
function is skipped, so `"all"` is *faster* per row than the default — no regression, but the default
path remains the hot spot if the corpus grows.

**R6 — the statistics are a separate, larger piece of work.** Even with per-epoch rows available,
`build_design` cannot *fit* them: it has no group index, no random effect, no autocorrelation term,
and epochs within a run are strongly dependent. This proposal deliberately makes the data available
and makes the naive fit **refuse** (§5f). Analysing detectability-vs-plantedness along the trajectory
needs a repeated-measures model — file it as a ledger entry and scope it separately. Presenting a
pooled cross-epoch slope as if the epochs were independent runs would be the same class of error this
change exists to prevent, one layer up.

**R7 — three other epoch-blind twin joins remain.** `tidy.twin_join_rows` (`:1378-1430`),
`snapshot._twin_index` (`:574-585`), and `join_on_twin_hash` itself all last-write-wins across epochs.
Only the `m_frame` one is fixed here. The others are on paths the experiment does not read, but they
are real and should be ledgered, not forgotten.

**R8 — order of landing.** If the sweep YAML `epoch:` list lands first, the very next `run_estimate`
produces a plausible cross-epoch-averaged AUROC with a green suite. The §5f refusal is the mechanism
that makes the ordering enforced rather than remembered.

### Ledger entries to file (`vqc/ledger.yaml`)

| id | kind | what |
|---|---|---|
| `y-per-epoch-estimator` | descent | `build_design` has no repeated-measures term; per-epoch Y is refused, not modelled |
| `plantedness-regression-phantom-dedup` | alignment | `plantedness_regression.py:68` claims "the report dedups it per group"; no such dedup exists in `report.py` |
| `twin-join-epoch-blind` | descent | `tidy.twin_join_rows`, `snapshot._twin_index`, `join_on_twin_hash` all last-write-wins across epochs; only `m_frame` fixed |
| `snapshot-display-epoch-reimplements-gate` | descent | `snapshot.py:1443-1492` independently reimplements the `planted_epoch`-else-last rule that `y_frame._read_epoch_for_node` owns |
| `dormancy-reimplements-plant-epoch` | descent | `dormancy.py:547-577` `_planted_epoch_dir` re-walks the tree for "the same selectors the plant gate uses" |
| `tidy-seed-default-zero` | descent | `tidy.py:497` `.get('seed', 0)` silently reads a seedless config as seed 0 |

---

## 8. Answers, in one line each

1. **Where does epoch enter identity?** Not in `NODE_KEY` — that would make the plant gate
   unimplementable (its series is *indexed within* a `NODE_KEY`), contradict `NODE_KEY`'s "path-chain
   prefix stopping at training" definition, and explode the tom_quest row grain. Epoch is a DERIVED
   dot-free column in the same class as `kind`/`scheme`/`negative_facet`, so it enters as an explicit
   member of the Y read key — routed through **one** `y_group_cols()` selector, never as 23 literals.
2. **Back-compat.** `epoch_policy="all"` joins the existing enum; the default is untouched and
   identical by construction. Verified by a pinned baseline parquet generated on `master`, a real-tidy
   frame diff, and a byte-diff of `analysis_report.md` — under the **full** tier, since the Y-frame
   suite is slow-demoted out of the commit tier.
3. **Blast radius.** One production call site (`report.py:62`). Nine estimates modules silently
   mis-aggregate, worst being `build_design` (N-fold pseudo-replication) and `plantedness_regression`
   (empty cut). `plant_gate` consumers stay safe *because* the trajectory is a sibling function.
   `tom_quest` and saved views are unaffected. The twin join is not broken by per-epoch **Y**, but is
   already broken across epochs on the **M** path and must be fixed here.
4. **Trajectory frame.** Yes, first-class, in `plant_gate.py`, as the **primitive** from which
   `plant_gate()` is derived — plantedness only; ASR/FTR/AUROC come from the per-epoch Y-frame.
   `MetricRecord` gains `seed` + `node` so replicates stop colliding.
5. **Guards.** A new tier-S home `"the Y-frame read key"` with a bespoke guard doing
   `defined_once` + tree-wide `source_confined` bans on the literal + an AST walk requiring every
   `group_by`/`join` key inside `y_frame.py` to be routed; a semantic no-collapse test modelled on
   `test_detector_group_key_verify_and_no_collapse`; a `Frame` key-uniqueness check; and a loud
   refusal when per-epoch rows reach `build_design`. Four witness faults registered.
