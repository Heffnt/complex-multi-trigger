# Step E — `cmt.tom_quest` facade design + cross-repo deploy runbook

**Scope.** Two deliverables. (1) The `cmt.tom_quest` API facade — the ONE CMT surface the separate
tom.quest web/display repo (`C:/Users/heffn/Desktop/tom.quest`) is allowed to import, wrapping the
Forge/sweep single-config LAUNCH path and the analysis READ/SNAPSHOT surface behind a stable,
versioned contract. (2) The cross-repo deploy runbook that lands the finalization renames
(`tomquest-callsites.md` groups a–d) on the deployed repo without a broken window.

**Base.** Branch `claude/priceless-yalow-38bc9e`, HEAD `79058e4` (the finalization contract docs; the
prompt's `35ad0ae` has since advanced). Package `cmt/`. A concurrent agent is editing `cmt/` + `tests/`
(the legacy purge) — this doc touches NEITHER; its only write is itself.

**Companion docs (authoritative, cited verbatim, do not restate):**
- `dev/handoff/naming-map.md` — the closed old→new rename table (§1 modules, §2 symbols, §4 do-not-touch).
- `dev/handoff/tomquest-callsites.md` — the full a–d cross-repo call-site inventory.
- `dev/handoff/golden-baseline.json` — the byte-identity baseline.
- `spec.md` — present/future design intent (the "why"); cite it, never `dev/`.

---

## Part 0 — What exists today (the ground truth the design must not contradict)

Read of both trees at HEAD `79058e4` establishes:

1. **There is NO `cmt.tom_quest` module today.** `cmt/` has no `tom_quest.py` / `tom_quest/`. The web
   repo reaches into CMT internals directly. This doc DEFINES the facade; it does not refactor an
   existing one.

2. **Two distinct CMT surfaces the web ecosystem already uses:**
   - **READ/SNAPSHOT** — the in-tree vendored builder `tom.quest/tom_quest/{build,reshape,schema,trajectory}.py`
     (ships INSIDE CMT, torch-free, runs `python -m tom_quest.build`). It imports ~15 `cmt.*` symbols
     directly (`cmt.analysis.tidy.collect_rows`, `cmt.metrics.primary`, `cmt.analysis.reference_join`,
     `cmt.defenses.dispatch`, `cmt.tuning`, `cmt.trigger_logic.*`, `cmt.artifact_tree.tree`,
     `cmt.score_io`, `cmt.config`, `cmt.config_levels`, `cmt.analysis.{friendly,outcomes}`). This is
     the deep-coupling surface the callsites doc (b1–b6) tracks.
   - **LAUNCH** — `cmt/forge_launch.py` (just merged; `python -m cmt.forge_launch`). Turns one
     `ForgeConfig` into a single-chain sweep, drains it through `expand_specs`/`run_worker`, writes a
     `ForgeResult`. Already GPU-free / orchestration-tier. Per MEMORY (`forge-deploy-2026-06-29`) it is
     driven by a SEPARATE Turing-side GPU service (`turing-api.service`, the Forge API on login-01
     conda base) reached via `BOOLEAN_BACKDOOR_REPO` in that service's `.env` — **NOT** by any file in
     the checked-out `tom.quest` repo. A `grep -rln forge` over `app/` + `turing-api/` returns ZERO
     hits. The Forge web UI (`tom.quest/forge/chat`) exists on the deployed frontend but its server
     glue lives in the out-of-repo Forge API service, not this checkout.

3. **`cmt/analysis/__main__.py` EXISTS and is runnable** (`python -m cmt.analysis [tidy|digest|plot|estimate]`).
   This directly resolves the callsites-doc open question flagged at c4 / §top-risk-3: the
   `allocate-form.tsx` flip `python -m boolean_backdoor.analysis` → `python -m cmt.analysis` is SAFE —
   the entrypoint is real. No CLI path was renamed away.

4. **The env split-brain is real and confirmed.** `cmt/config.py` reads `CMT_OUTPUT`
   (`OUTPUT_ENV_VAR`); the deployed builder-sbatch + snapshot.py + systemd unit still export/read
   `BOOLEAN_BACKDOOR_OUTPUT` (`boolback_build.sbatch:21`, `boolback_snapshot.py:49,51`). Verified in
   both trees. This is the top deploy risk.

---

## Part 1 — The `cmt.tom_quest` facade

### 1.1 Purpose and the one invariant

`cmt.tom_quest` is the **single import surface** the tom.quest web/display repo (and its in-tree
builder) may touch. Today the builder imports ~15 deep `cmt.*` paths; every finalization rename that
moves one of them (b1/b2/b5/b6 in the callsites doc) is a hard `ModuleNotFoundError` on the compute
node → the snapshot silently never rebuilds (serve-latest masks it). **The facade's whole reason to
exist is to collapse that 15-import blast radius to ONE stable import**, so a future CMT rename touches
`cmt/tom_quest/*` internally and the web repo never notices.

**The one invariant (state it in the module docstring, cite spec.md for the deep "why"):**
> The tom.quest repo imports from `cmt.tom_quest` and NOTHING else under `cmt.*`. Internal `cmt.*`
> module paths are private to the facade. The facade is versioned (`SCHEMA_VERSION`); a breaking change
> to any public return shape bumps it.

The facade sits at the **orchestration/analysis tier** — it imports `cmt.analysis`, `cmt.sweep`,
`cmt.forge_launch`, `cmt.metrics`, `cmt.tuning`, `cmt.trigger_logic`, `cmt.config` — all CPU /
torch-free. It NEVER imports a GPU module (mirrors `sweep.py` / `forge_launch.py`); the AGENTS.md
orchestration⊥GPU invariant holds. It is a peer of `cmt/forge_launch.py`, not a research layer.

### 1.2 Package layout

```
cmt/tom_quest/
  __init__.py # re-exports the public API + SCHEMA_VERSION; the ONLY thing web imports
  launch.py # launch(config) -> result — thin wrapper over cmt.forge_launch
  snapshot.py # build_snapshot / reshape / schema — the analytics FOLD (moved in from the builder)
  registries.py # option_catalogue() -> dict — wraps forge_launch.dump_registries (curated v1 options)
```

`__init__.py` public surface (the closed list web may name):

```python
from cmt.tom_quest.launch import launch, LaunchResult # LAUNCH
from cmt.tom_quest.snapshot import build_snapshot, SNAPSHOT_SCHEMA_VERSION # READ
from cmt.tom_quest.registries import option_catalogue # option lists for the UI
SCHEMA_VERSION =... # facade-level version (max of the two sub-versions)
```

### 1.3 `launch(config) -> result` — the LAUNCH surface

Wraps `cmt.forge_launch`'s single-config train path. `forge_launch.run_forge(config_path, out_path)`
is already the correct engine (expression→canonical-TT, `build_sweep_spec`, `run_worker(lambda: expand_specs(...))`,
`resolve_result`); the facade just gives it an in-process signature the web/API glue calls without
re-implementing the file-IO envelope.

```python
def launch(config: dict, *, run_dir: Path) -> dict:
    """Run ONE Forge build (one choice per sweep axis) to completion and return a ForgeResult dict.

    Wraps cmt.forge_launch: writes config.json + forge_sweep.yaml under run_dir, drains the single
    chain through the existing worker/runner (GPU stages spawn as subprocess leaves — this process
    imports no GPU module), resolves the trained adapter/full epoch dir, and returns the ForgeResult
    dict (status="completed" | "failed", schema_version, base_model, tuning, is_adapter, adapter_path,
    model_dir, epoch, score{asr,ftr}, error). Never raises for a build failure — a failed build is a
    ForgeResult with status="failed" (mirrors run_forge)."""
```

**What MOVES vs STAYS for launch:** nothing moves. `forge_launch.py` stays put and keeps its
`python -m cmt.forge_launch` CLI (the out-of-repo Forge API service invokes it that way today —
`forge-deploy` memory). The facade `launch()` is an ADDITIVE in-process entry that delegates to
`forge_launch.run_forge`. Keeping the `-m cmt.forge_launch` CLI intact means the deployed Forge service
needs no change from this facade (it already works; the facade is for the future consolidation).

`option_catalogue()` in `registries.py` is a 3-line delegate to `forge_launch.dump_registries()` — the
curated v1 model/trigger-form/behavior/task/tuning lists sourced from the CMT registries. Web calls
this instead of shelling `python -m cmt.forge_launch --dump-registries`.

### 1.4 `build_snapshot(...)` — the READ/SNAPSHOT surface (the analytics FOLD)

This is where the real consolidation happens. Today the in-tree builder `tom.quest/tom_quest/reshape.py`
does two separable jobs:

- **(A) ANALYTICS** — reshape `collect_rows` into one-row-per-training-run: epoch trajectories,
  per-judge fold, primary-scoring resolution (`cmt.metrics.primary`), plantedness recompute
  (`cmt.metrics.plantedness`), defense/interp/scan rollups, twin resolution
  (`join_on_reference_hash`), the function complexity block, the tree walk. This is CMT-DOMAIN logic —
  it reaches into ~15 `cmt.*` internals and knows CMT's tree shape, hash chain, and metric registries.
- **(B) WEB-SCHEMA SHAPING** — the §2 envelope wrap (`schema_version` / `meta` / `metric_schema` /
  `column_groups` / `friendly` / `tree` / `rows`), gzip, atomic temp+rename, the column-group
  ordering, the friendly-header synthesis, the browser-facing dtype/format/label decisions. This is
  DISPLAY logic — it decides how the browser renders columns and bars.

**The split (the design decision, per the prompt):**

| concern | today | after |
|---|---|---|
| (A) analytics reshape + rollups + twin join + complexity + primary resolution | `tom.quest/tom_quest/reshape.py` + `trajectory.py` (imports 15 `cmt.*`) | **MOVES into `cmt.tom_quest.snapshot`** (behind the facade; imports `cmt.*` privately) |
| (B) §2 envelope / gzip / metric_schema / column_groups / friendly headers / dtype+format | `tom.quest/tom_quest/{build,schema}.py` | **STAYS in the tom.quest repo** (web-schema shaping is a display concern the display repo owns) |

Concretely `cmt.tom_quest.snapshot.build_snapshot` returns the **assembled analytics payload** — the
same dict `reshape.reshape()` returns today (`{rows, tree, metric_schema-inputs, function_values,
arities, row_count}`) — and the web repo's `build.py`/`schema.py` keep wrapping that into the gzipped
§2 envelope. The facade owns the CMT-coupled half; the display repo owns the presentation half.

```python
SNAPSHOT_SCHEMA_VERSION = 1

def build_snapshot(artifacts_dir: Path, *, arity_max: int = 5) -> dict:
    """Reshape the content-addressed tree at artifacts_dir into the analytics payload the web builder
    wraps into its §2 envelope. Sets CMT_OUTPUT so config.artifacts_root() resolves, runs the
    reshape+rollup+twin-join+complexity pass (all cmt.* imports are private to this module), returns
    {rows, tree, metric_schema, column_groups, friendly, row_count, snapshot_schema_version}.
    Torch-free: only config.json + mtimes + tree globs are read."""
```

**Why (B) stays in the web repo, not the facade.** The `metric_schema` dtype/format/label choices
(`schema.py`: `.3f` vs `d`, `is_ltf` as `.0f`, the SUPPRESSED `stealth_rate`, the count-vs-fraction
split, `_tuning_labels` pretty names, the column-group ORDER) are pure DISPLAY policy — they encode how
the browser renders, not what CMT computed. Folding them into CMT would make a browser column-format
tweak a CMT release. The facade exposes the DATA (empirical extents, metric names, provenance,
friendly `SHORT_NAMES`); the display repo decides the rendering. The dividing line: anything that reads
a `cmt.*` internal or knows the tree/hash/metric-registry shape → facade; anything that decides
pixels/labels/ordering → web repo.

> **NOTE — the `schema.py` complexity computation is a gray-zone.** `schema.function_metric_values`
> (the 61 complexity metrics via `cmt.trigger_logic.metric`, the scipy-soft `is_ltf`/`distance_to_ltf`
> caps) is ANALYTICS that happens to live in the web-repo's `schema.py` today. It imports `cmt.trigger_logic`
> directly. Recommend it MOVES into `cmt.tom_quest.snapshot` with (A) — it is CMT-domain (it knows the
> metric registry + arity tractability), not display. Only the dtype/format/label/extent-to-schema
> wrapping stays. See **Decision D3**.

### 1.5 What the facade must re-export so the web repo stops deep-importing

For the fold to actually collapse the blast radius, `cmt.tom_quest.snapshot` (private-side) absorbs
every deep import the builder does today. After the move, the ONLY `cmt.*` the web repo's remaining
`build.py`/`schema.py` still need are the display-adjacent registries:
`cmt.analysis.friendly.SHORT_NAMES`, `cmt.tuning.{available,get_tuning,tuning_slug}`,
`cmt.trigger_logic.{scalar_metric_names,metric_provenance,STRUCTURAL_METRIC_NAMES}`,
`cmt.analysis.outcomes.{OUTCOME_SCALARS,PPL_METRICS}`. **Recommendation:** re-export those handful of
display-registry constants THROUGH the facade too (`cmt.tom_quest.registries`), so the invariant "web
imports only `cmt.tom_quest`" is literally true and NO future rename of `friendly`/`tuning`/`outcomes`
touches the web repo. That is the clean end-state; see **Decision D1** for the alternative
(leave `schema.py`'s stable-path imports as-is, accept a thin residual coupling).

### 1.6 Migration note (analytics fold is a code MOVE, not a rewrite)

The move is mechanical: `tom.quest/tom_quest/reshape.py` + `trajectory.py` become
`cmt/tom_quest/snapshot.py` (+ a private `_trajectory.py` helper or inline). Every `from cmt.X import Y`
inside them is now an intra-CMT import that the finalization rename touches ONCE, in-tree, where the
rest of the rename PR touches it — so `cmt.analysis.reference_join`→`twin_join`,
`cmt.defenses`→`cmt.methods.defenses`, `reference_hash`→`twin_hash` all get fixed by the SAME pass that
fixes the rest of CMT, and the web repo's b1/b2/b5/b6 edits DISAPPEAR (they become internal). **This is
the payoff: after the fold, the callsites-doc (b) group has zero external breaking edits.** Until the
fold ships, the (b) edits in Part 2 are still required on the current in-tree builder.

---

## Part 2 — The schema CONTRACT TEST

A CPU test (lives in the tom.quest repo's `tom_quest/tests/`, and — post-fold — a mirror in CMT's
`tests/`) that pins the facade output shape so a CMT-internal rename can't silently drift the snapshot
the browser reads. It imports the builder/facade surface and asserts the SHAPE (not the values).

**What it asserts (shape contract):**

1. **Import surface** — `from cmt.tom_quest import launch, build_snapshot, option_catalogue,
   SCHEMA_VERSION` succeeds (post-fold). Pre-fold interim: `import tom_quest.build`,
   `import tom_quest.reshape`, `import tom_quest.schema` succeed (guards b1/b2/b5/b6 —
   a stale `cmt.*` import fails HERE, loudly, in CI, instead of silently on the compute node).

2. **`build_snapshot` envelope keys** — over a tiny synthetic tree (reuse the existing
   `tom_quest/tests/_make_sample_snapshot.py` fixture builder), assert the returned dict has exactly
   `{schema_version, meta, metric_schema, column_groups, friendly, tree, rows}` and
   `meta ⊇ {source_dir, built_at, tree_mtime_key, arity_max, row_count, tree_node_count}`.

3. **Row shape** — each `rows[i]` has the full block set:
   `{identity{run_id,function_hash,dataset_hash,training_hash,node_path,chain_dirs},
   function{arity,truth_table,activation,dnf_string,complexity}, dataset, training, headline,
   trajectories, per_judge, per_tt_row, defense|null, interp|null, scan|null, epoch0_baseline|null,
   twins|null, status}`. `headline` carries `{plantedness,asr,ftr,triggerless_correctness,n_activating,
   ppl,ppl_drift, display_epoch, primary_*}`. `status` carries the 7 bool flags.

4. **The twin block key — THE contract-critical assertion.** `rows[i].twins` (when non-null) has keys
   `{twin_hash, model_diff, consumer_value, reference_value}` AFTER the rename (was `reference_hash`).
   Assert the KEY NAME explicitly — this is the one JSON key the naming-map §2e says must flip in
   lockstep with the tidy column, and the web repo's `types.ts:231` + `detail-panel.tsx:316` read it
   directly. The contract test is what catches a half-done flip. See **Decision D2** for whether the
   snapshot key flips at all.

5. **`metric_schema` entry shape** — each entry has `{name,label,suite,group,dtype,min,max,format}`
   (+ `provenance` for FUNCTION metrics); `stealth_rate` is absent (the suppressed-metric invariant).

6. **`column_groups` order** — exactly `[FUNCTION, DATASET, TRAINING, OUTCOME, DEFENSE, INTERP, SCAN]`.

7. **`option_catalogue()` shape** — `{models[],trigger_forms[],target_behaviors[],tasks[],tunings[]}`
   with each model carrying `{id,label,default_tuning}` (guards the `forge_launch.dump_registries`
   contract).

The existing `tom_quest/tests/build_test.py` already covers much of 2–6 against the current builder;
the contract test ADDS the import-surface assertion (1) and the explicit twin-key assertion (4), and —
post-fold — repoints at `cmt.tom_quest`. Keep it torch-free (`pytest -m "not gpu"`).

---

## Part 3 — Cross-repo deploy runbook

This applies the finalization renames to the DEPLOYED repo (`C:/Users/heffn/Desktop/tom.quest`, on
Turing as `~/tom.quest` + the builder checkout `~/booleanbackdoors/ComplexMultiTrigger`). Exact
file:line edits below are for the tom.quest repo. Verified against the deployed tree at read time.

### 3.1 (a) Env-var flips — the split-brain (`BOOLEAN_BACKDOOR_OUTPUT` → `CMT_OUTPUT`)

Load-bearing (breaks EVERY build if missed — `config.output_root()` raises "CMT_OUTPUT is not set"):

| # | file:line (deployed) | exact old → new |
|---|---|---|
| a1 | `turing-api/boolback_build.sbatch:21` | `export BOOLEAN_BACKDOOR_OUTPUT="$HOME/booleanbackdoors/cmt-output"` → `export CMT_OUTPUT="$HOME/booleanbackdoors/cmt-output"` |
| a2 | `turing-api/boolback_snapshot.py:49` | `raw = os.environ.get("BOOLEAN_BACKDOOR_OUTPUT", "")` → `os.environ.get("CMT_OUTPUT", "")` |
| a3 | `turing-api/boolback_snapshot.py:51` | `raise RuntimeError("BOOLEAN_BACKDOOR_OUTPUT is not set")` → `"CMT_OUTPUT is not set"` |
| a5 | `~/.config/systemd/user/turing-api.service` (OUT OF REPO; all 3 login nodes) | `Environment=…BOOLEAN_BACKDOOR_OUTPUT=…` → `CMT_OUTPUT=…`; `daemon-reload` + `restart` per node |

Test + cosmetic (do, but non-breaking): a4 `boolback_snapshot_test.py:41` patch key;
a6 `main.py:154,163` comments; a7 `boolback_snapshot.py:17` docstring; a8 `app/api/boolback/dirs/route.ts:6`
comment; a9 `turing-api/spec.md:82`; a10 `app/boolback/HANDOFF.md:116`; a11 `boolback_snapshot_test.py:27`;
a12 `boolback-redesign-plan.md` (historical, annotate or leave). The `BOOLBACK_BUILDER_*` /
`BOOLBACK_CACHE_DIR` / `BOOLBACK_BUILD_SBATCH` vars are turing-api-local and DO NOT change.

> Also rename the two `boolback_snapshot.py` INTERNAL symbols for consistency (optional, non-breaking):
> `cmt_root()` already reads the env; its docstring/RuntimeError just need the string. No function
> rename required.

### 3.2 (b) Builder imports — the `ModuleNotFoundError` surface

These edit the IN-TREE vendored builder `tom.quest/tom_quest/` (ships inside CMT; on Turing it is the
builder-checkout copy under `~/booleanbackdoors/ComplexMultiTrigger/tom.quest/`). Load-bearing:

| # | file:line | old → new |
|---|---|---|
| b1 | `tom_quest/reshape.py:27` | `from cmt.analysis.reference_join import join_on_reference_hash` → `from cmt.analysis.twin_join import join_on_twin_hash` (NB the SYMBOL also renames — naming-map §2b — so `_twin_index` at `reshape.py:320` calls `join_on_twin_hash(...)`) |
| b2 | `tom_quest/reshape.py:229` | `from cmt.defenses import dispatch` → `from cmt.methods.defenses import dispatch` |
| b5 | `tom_quest/tests/_make_sample_snapshot.py:85` | `from cmt.defenses import dispatch` → `from cmt.methods.defenses import dispatch` |
| b6 | `tom_quest/tests/_make_sample_snapshot.py:118` | `from cmt.interp import dispatch as interp_dispatch` → `from cmt.methods.interp import dispatch as interp_dispatch` |

Docstring/comment (non-breaking): b3 `reshape.py:14`, b4 `reshape.py:309`.

**Additional symbol/key edits the callsites doc under-counts (naming-map §2b + §2e — verify + apply):**
- `reshape.py:320` `for j in join_on_reference_hash(all_rows)` → `join_on_twin_hash` (symbol rename, pairs with b1).
- `reshape.py:518` reads the tidy/join column `twin.get("reference_hash")` and emits the snapshot
  `"reference_hash": …` key (`_build_run_row` twins block). Per naming-map §2e the tidy/join column
  `reference_hash` → `twin_hash`, so BOTH the `.get("reference_hash")` read AND the emitted
  `"reference_hash"` key flip → `twin_hash`. **This is the snapshot-key coupling — see Decision D2.**
- `reshape.py:258,282` `reference_model_diff` — this is an INTERP measurement column
  (`_interp_rollup`), NOT the twin `reference_hash`; naming-map does NOT rename it (it is the
  model-diff value name, present in `types.ts:210`). LEAVE `reference_model_diff` unchanged.

> `judge_eval`→`judge_val`: `grep tom_quest/ judge_eval` is EMPTY — the builder folds per-judge data
> via snapshot keys, never imports the stage. NO builder edit (callsites-doc confirmed).

### 3.3 (c) Spawn strings

| # | file:line | old → new |
|---|---|---|
| c4 | `app/turing/components/allocate-form.tsx:46` | `commands: ["source activate.sh", "python -m boolean_backdoor.analysis"]` → `python -m cmt.analysis` |

**c4 is SAFE to ship: `cmt/analysis/__main__.py` exists** (verified — runnable `tidy|digest|plot|estimate`
CLI). The callsites-doc's open verification (§top-risk-3) is RESOLVED: no CLI path was renamed away.

Unchanged (stable): c1 `boolback_build.sbatch:29` `python -m tom_quest.build` (package not renamed);
c2 `boolback_build.sbatch:25` PYTHONPATH (`$REPO:$REPO/tom.quest`, subdir stays); c5 `allocate-form.tsx:44`
`python sweep.py`. Comment-only: c3 `boolback_build.sbatch:23` (`boolean_backdoor`→`cmt`).

### 3.4 (b-web) TypeScript snapshot keys — coupled to Decision D2

The web TS reads snapshot JSON keys, NOT Python paths, so a module rename does NOT touch them — UNLESS
the builder re-keys the snapshot. Two keys are coupled to the `reference_hash`→`twin_hash` flip:

- `app/boolback/lib/types.ts:231` `interface Twins { reference_hash: unknown; … }`
- `app/boolback/components/detail-panel.tsx:316` `<FieldRow label="reference_hash" value={fmtAny(row.twins.reference_hash)} />`

If Decision D2 = flip the snapshot key, these become `twin_hash` (in lockstep with `reshape.py:518`).
If D2 = keep the snapshot key stable (builder re-maps `twin_hash`→`"reference_hash"` on emit), these
stay. The `lib/select.ts:67-72`, `columns.test.ts`, `data/real.test.ts` `interp.*`/`scan.*` keys
(callsites b7-b9) are genuinely no-change either way.

### 3.5 The `CMT_SANDBOX_IMAGE` rename follow (from Phase A-)

Phase A- renamed the sandbox-image env var (per the prompt). If the deployed turing-api / sbatch /
systemd unit references the OLD sandbox-image var name, it needs the same out-of-repo flip as a5.
`grep -rn "SANDBOX_IMAGE\|APPTAINER\|SANDBOX" turing-api/ app/turing/` at deploy time; flip any hit to
`CMT_SANDBOX_IMAGE` in lockstep with a5 (same per-node `daemon-reload`). **Flagged as a deploy-follow;
verify presence at deploy time — no occurrence was found in the current `boolback_*` snapshot path
(it is a GPU-sweep concern, likely in the Forge API service `.env`, not this checkout).**

### 3.6 Deploy mechanics (out-of-repo state a `git pull` does NOT fix)

- **turing-api** = `systemd --user turing-api.service` on ALL 3 login nodes (.31/.32/.33), each behind
  its own `cloudflared-turing.service`. HOME is shared NFS → the unit file is one shared file, but
  `daemon-reload` + `restart` run PER NODE.
- **Builder checkout** `~/booleanbackdoors/ComplexMultiTrigger` (env `BOOLBACK_BUILDER_REPO_DIR`) must
  be pulled to CMT `master` (post-merge) for the renamed `cmt.*` imports (b1/b2/b5/b6) to resolve.
  No API restart for a builder-only pull.
- **2-hourly cron** `boolback_cron.sh` POSTs the API's own `submit_build` — no CMT paths, no edit
  beyond ensuring the sbatch (a1) + builder checkout are current.
- **sbatch** `boolback_build.sbatch` ships in the tom.quest repo; a `git -C ~/tom.quest pull` picks up
  a1/c3.
- **Frontend (Vercel)** — push tom.quest `main` → auto-deploy; carries c4 (+ any D2 TS edits).

### 3.7 Ordering (avoid the broken window)

The env flip (a5) is OUT OF REPO, and the builder imports (b) and env (a) must BOTH land before the
next cron/Refresh fires — either alone leaves the build broken, and serve-latest HIDES it. Order:

1. **Merge the CMT finalization rename → `master`** (in-tree b1/b2/b5/b6 + `cmt.detect`/`cmt.methods.*`
   + `twin_hash` flip land together, including the in-tree builder edits since it ships inside CMT).
2. **Pull the builder checkout** `git -C ~/booleanbackdoors/ComplexMultiTrigger pull` → the renamed
   `cmt.*` now resolve. (Turing-repo-update-master standing rule.)
3. **Edit + `daemon-reload`/`restart` the systemd unit for `CMT_OUTPUT` (a5) PER NODE** — do this
   TOGETHER with step 2. If a5 precedes step 1/2, the builder resolves `CMT_OUTPUT` but still imports
   old `cmt.grade` etc. → errors. If step 2 precedes a5, imports resolve but `CMT_OUTPUT` is unset →
   "not set" raise. Do 2 and 3 as one window; also apply the `CMT_SANDBOX_IMAGE` follow (§3.5) here.
4. **`git -C ~/tom.quest pull`** → picks up the sbatch a1 (env) + c3 (comment).
5. **Push tom.quest `main`** → Vercel deploys c4 (allocate-form) + any D2 TS edits + a8 comment.
6. **VERIFY:** POST the admin Refresh, then read `~/.cache/boolback-snapshots/build-<jobid>.out` for a
   clean non-empty build (serve-latest masks a failure — do NOT trust the page still rendering). Confirm
   `option_catalogue`/`-m cmt.analysis` work by running the allocate "analysis" preset once.

---

## Part 4 — Decisions the owner must make

**D1 — Facade re-export scope (how strict is "web imports only `cmt.tom_quest`").**
Options: (a) FULL — the facade re-exports even the display-registry constants (`friendly.SHORT_NAMES`,
`tuning.*`, `trigger_logic.scalar_metric_names`, `outcomes.*`) so the web repo's `schema.py` imports
NOTHING from `cmt.*` except `cmt.tom_quest`; a future rename of any of those never touches web. (b)
THIN — fold only the deep analytics (A); leave `schema.py`'s handful of stable-path registry imports
as direct `cmt.*` (they are on the naming-map "stable, not renamed" list, so low-risk). Recommend (a)
for the true single-surface invariant; (b) is less work now but leaves residual coupling. **Owner picks.**

**D2 — Does the snapshot `twins.reference_hash` JSON key flip to `twin_hash`?**
The naming-map §2e renames the tidy COLUMN `reference_hash`→`twin_hash` (a projected side-branch, not a
tree rehash). `reshape.py:518` reads that column and emits it as a snapshot key. Two consistent
end-states: (a) FLIP — snapshot emits `twin_hash`; web `types.ts:231` + `detail-panel.tsx:316` +
contract-test (Part 2 #4) all use `twin_hash`. Clean, matches the naming map, one lockstep edit. (b)
INSULATE — the facade re-maps the tidy `twin_hash` back to `"reference_hash"` on snapshot emit, so the
web display contract never changes. (a) is recommended (the callsites-doc treats b7-b9 as "snapshot
keys, stable" but that assumes the builder doesn't re-key — the naming map says it DOES). **Owner picks;
the contract test (Part 2 #4) must assert whichever key is chosen.** Note the same question applies to
`interp.reference_model_diff` — but naming-map does NOT rename that value name, so it stays regardless.

**D3 — Does `schema.function_metric_values` (the 61-metric complexity computation) move into
`cmt.tom_quest.snapshot`?** It is analytics living in the web-repo `schema.py` today (imports
`cmt.trigger_logic.metric` + the scipy-soft caps). Recommend YES (it is CMT-domain, knows the metric
registry + arity tractability). If NO, `schema.py` keeps a direct `cmt.trigger_logic` import and D1(a)
cannot be fully satisfied. **Owner picks; couples to D1.**

**D4 — `reference:` sweep-YAML axis key (naming-map §4b, default LEAVE).** Out of enumerated scope; if
the owner renames `reference:`→`twins:` it is a separate authorized golden re-baseline across 13 sweeps
+ the expander read + `gpu_anchors.yaml`. Not folded into this deploy. **Default: LEAVE.**

**D5 — When does the analytics FOLD (Part 1.4) actually ship relative to this deploy?** The fold
DELETES the b1/b2/b5/b6 external edits (they become in-tree). Two paths: (a) fold FIRST, then the
deploy has zero (b) edits; (b) ship the rename with the current in-tree builder (apply b1/b2/b5/b6 as
Part 3.2), fold later as a pure-internal move. (b) is lower-risk for the immediate rename deploy (the
fold is a bigger code move); (a) is cleaner long-term. Recommend (b): land the rename+deploy with the
Part 3.2 edits now, do the fold as a follow-up PR guarded by the Part 2 contract test. **Owner picks.**

---

## Appendix — file references (absolute)

CMT side (read-only, do not edit here):
- `cmt/forge_launch.py` — the LAUNCH engine (`run_forge`, `dump_registries`, `build_sweep_spec`, `resolve_result`).
- `cmt/analysis/__main__.py` — the analysis CLI (confirms c4 is safe).
- `cmt/analysis/{reference_join,tidy,outcomes,friendly}.py` — the READ surface the builder folds.
- `cmt/sweep/__init__.py` — `expand_specs`, `run_worker`, `ReferencePlan` (→`TwinPlan`), `reference_hash` (→`twin_hash`).
- `cmt/config.py` — `OUTPUT_ENV_VAR = "CMT_OUTPUT"` (the split-brain's CMT side).

In-tree vendored builder (ships inside CMT; carries b1–b6):
- `C:/…/priceless-yalow-38bc9e/tom.quest/tom_quest/{build,reshape,schema,trajectory}.py`
- `C:/…/priceless-yalow-38bc9e/tom.quest/tom_quest/tests/{_make_sample_snapshot,build_test}.py`

Deployed web/display repo (Part 3 edits target these):
- `C:/Users/heffn/Desktop/tom.quest/turing-api/{boolback_build.sbatch,boolback_snapshot.py,boolback_snapshot_test.py,main.py}`
- `C:/Users/heffn/Desktop/tom.quest/app/turing/components/allocate-form.tsx` (c4/c5)
- `C:/Users/heffn/Desktop/tom.quest/app/boolback/lib/{types.ts,select.ts}` + `components/detail-panel.tsx` (D2)
- Out of repo: `~/.config/systemd/user/turing-api.service` (a5), the Forge API service `.env` (`BOOLEAN_BACKDOOR_REPO`, `CMT_SANDBOX_IMAGE` follow).
