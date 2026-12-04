# HANDOFF — repair the CMT → tom.quest /boolback integration

> **CLOSED 2026-08-04 (same evening) — repair landed.** Site `tom.quest` main `ad32643`
> (ppl deleted across types + consumers; real-builder contract fixture + witness test; orphans
> deleted). CMT master `102070bb` (testpaths collect the display tests; epoch0_baseline dual-producer
> router — also fixes the -none leak; live §4.2 defense metadata + confguard relic; phantom `scheme`
> unshipped; ledger entry graduated → re-scoped). Cron RESTORED on login-02 2026-08-05, consumer fix
> deployed first, publisher checkout merged to `af5323c9`.
> **§1's twins diagnosis was WRONG**: measured on the live tidy, all 604 twin_hash rows sit on
> consumer functions and the all-False side carries ZERO interp nodes on disk (its 22,631 rows are
> plain scoring; datasets already at `insert-` addressing). Missing twin-side interp COMPUTE — the
> a123 sweeps declare `reference: function_false_twin`, so the live fleet is expected to fill it;
> not a publisher or addressing bug. P3 (renderer) deferred by Tom's ruling.

**Written 2026-08-04. Diagnosis is MEASURED unless marked INFERRED. Re-verify before acting — this
project's recurring failure is a handoff describing a tree that has moved.**

Two repos:
- CMT: `C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger` (analytics + the vendored display
  builder under the dot-named dir `tom.quest/`)
- Site: `C:\Users\heffn\Desktop\tom.quest` (Next.js, Vercel from `main`)

---

## 0. THE HEADLINE — the pipe is NOT blocked any more

**The documented blocker is gone, and every note on disk still says otherwise.** Verify this first;
everything else in the plan depends on it.

MEASURED 2026-08-04, slurm job **2131058**, real live tree, scratch output, nothing published:

```
sbatch ~/tom.quest/turing-api/boolback_build.sbatch \
  ~/booleanbackdoors/cmt-output/artifacts ~/scratch-boolback-diag-2026-08-04.json.gz
-> COMPLETED in 00:06:16, MaxRSS 4.4G
   wrote ... (1049 rows, 61180 tree nodes), 348,095 bytes
```

Why it cleared — the **2026-08-02 relocation** moved every non-a123 dataset subtree out of the live
tree, and with it all the offending nodes. Census re-run today (`~/diag_target_poisoning.py`, READ-ONLY):

| | 2026-07-29 (crontab note) | **2026-08-04 (measured)** |
|---|---|---|
| dataset nodes walked | 4,470 | **126** |
| `target_poisoning` (post-rename) | 126 | **126** |
| `target_behavior` (pre-rename) | 4,344 | **0** |
| dataset nodes with `per_row` target | (5 claimed) | **0** |

The 457 `per_row` grep hits under `artifacts/` are `dra_gradsim`'s param `"per_row": null` — a
**false positive**, not a target behavior. `migration_discarded/` IS inside `artifacts/` and IS
walked, and the build still completed.

**Stale artifacts to correct as part of this work** (they will mislead the next reader):
- `crontab -l` on **login-02** — the cron line is commented out with a 2026-07-29 note asserting the
  read path FAILS. Restore per its own instructions (`crontab ~/crontab-backup-20260728-pre-stage-d.txt`)
  **only after** the consumer fix below, else the site starts crashing on fresh data.
- `vqc/ledger.yaml` `publisher-blocked-by-retired-per-row-behavior` — the blocker no longer
  reproduces on the live tree. Do NOT just close it: the *gate* is still live code and would fire
  again on any tree carrying the old spelling (see §3 B-per_row). Re-scope it to that, with today's
  census as evidence.

---

## 1. What is actually broken, in priority order

### P0 — the consumer hard-crashes on current CMT output (perplexity deletion)
CMT deleted perplexity outright. MEASURED on the fresh build: `headline` has no `ppl`;
`trajectories` keys are exactly `{asr, completed_epochs, ftr, plantedness}`.

The app declares all of it **required**:
- `app/boolback/lib/types.ts:211-212` — `Headline.ppl`, `Headline.ppl_drift`
- `types.ts:223` — `Trajectories.ppl: (number|null)[]`
- `types.ts:404` — `Epoch0Baseline.ppl`

**The throw:** `app/boolback/components/run-inspector.tsx:281`
```ts
ppl: [b.ppl, ...base.ppl],   // base.ppl is now undefined
```
→ `TypeError: base.ppl is not iterable`, uncaught inside a `useMemo`, whenever a run with an
`epoch0_baseline` is opened. Not a degraded read — a crash.

Fallout to clean up with it: `epoch-sparkline.tsx:27,33`; `lib/columns.ts:38,72-73,81`;
`lib/select.ts:62-63`; `lib/trajectories.ts`.

### P1 — the payload is structurally valid but hollow (4 dead display surfaces)
All MEASURED on the real tidy / fresh build. None of these raise; they publish `null`.

| Surface | State | Cause |
|---|---|---|
| `defense.methods[].contract` | **6,617 / 6,617 null** | `dispatch.metadata()` no longer returns `contract` (keys are now `{emits, category, params, demands, access, info_tier, kind}`); `cmt/tom_quest/snapshot.py:396` still reads it. Worse: `_LEGACY_DEFENSE_METADATA` (`snapshot.py:370-377`) hardcodes the OLD vocabulary for 5 relic slugs, so **relics get a contract and live methods do not** — exactly inverted. |
| `confguard` metadata | **642 rows metadata-less** | not in the live defense registry AND not in the legacy table → `_attach_defense_metadata` `continue`s at `snapshot.py:394`, shipping `info_tier: null`, no demands. |
| `twins` | **0 / 1,049 non-null** | 604 distinct `twin_hash` values, each with exactly ONE `function_hash`; `twin_join.join_on_twin_hash` needs 2 sides. Signature of the identity-window `-all-` re-addressing (`cmt/sweep/expand.py:1445-1452`): migrated nodes sit at `dataset+sst2-insertion-all-…` while the live expander builds `dataset+sst2-insert-…`. The twin functions DO exist in the corpus — this is a pairing/addressing failure, not absent twins. |
| `epoch0_baseline` | **0 / 1,049 set** | `snapshot.py:1036` routes on `checkpoint.origin == IMPORTED`; MEASURED the tidy carries only `{trained: 455660, None: 153630}` — `IMPORTED` never appears. Latent second bug: a non-matching `-none` baseline falls through and **leaks in as its own run row** (reproduced on the fixture). No `-none` nodes in the a123 slice, so it does not bite here yet. |

Also cosmetic-but-advertised: `dataset.poison_composition.scheme` is a **phantom column** (0/1,049,
never existed — the transition mechanically renamed one dead key to another) and `training.epochs` is
permanently null by design. Both still appear in `column_groups`.

### P2 — the test suites are FALSE-GREEN on both sides, and actively pin the old schema
This is the reason the drift went unnoticed and will recur.

- **Site:** 29 vitest + 2 Playwright specs, **all** against committed fixtures; `e2e/boolback.spec.ts:2-3`
  says so outright. `app/boolback/data/sample-snapshot-v3.json` is **hand-written**, declares
  `schema_version: 3`, and carries `headline.ppl`, a `trajectories.ppl` array, the retired
  Task×Source duality (`{source, task}` with no flat `dataset`), and `trigger_form: "insertion"`.
  `normalize-v3.test.ts:26,77,85` **asserts the deleted `ppl` metric exists**. Any correct fix turns
  the suite red for the wrong reason.
- **CMT:** `pytest.ini` sets `testpaths = tests`, so `tom.quest/tom_quest/tests/` is **never collected**.
  Forced: **5 of 32 fail**, and they are exactly the P1 bugs (`test_epoch0_baseline_shared_fan_in`,
  `test_legacy_defense_metadata_fallback`, `test_one_row_per_run_no_baseline_leak`, …). The collected
  facade tests assert **shape only, never non-null**, so `contract: null` on 6,617 entries passes.

### P3 — `tom_quest.render` cannot draw complexity-vs-outcome at all
Relevant because it is the natural path for paper figures. MEASURED with the renderer's own docstring
example (`x=avg_sensitivity, y=asr`): **0 plottable points**. `render._widen` (`render.py:100-117`)
pivots on `index_cols` = all 121 non-value columns including `dataset_hash`/`training_hash`/`epoch`;
function-level complexity rows carry `'-'/'-'/None` for those, run-level outcome rows carry real
hashes, so x and y can never co-occur on a pivoted row. The fixture test that "covers" this builds a
**12-column** frame and asserts only `st_size > 0` — an empty scatter is a valid non-empty PDF.

Separately `render._apply_filters/_apply_ranges/_series_column` (`render.py:143,154,215`) **silently
skip** unknown columns, so any saved view-spec naming a retired column renders the unfiltered,
unfacetted population — a wrong figure, not an error. (Already ledgered: `viewspec-columns-unversioned`.)
And `plantedness` is not a tidy `metric_name` at all, so every plantedness range filter is a no-op.

---

## 2. THE GOOD NEWS — the visualization data is already in the snapshot

The eventual goal is plotting trigger-function structure against detectability. **No new export
contract is needed.** MEASURED on the fresh build:

```
functions: 42   (arity 1:2, 2:5, 3:35)
function block keys: [activation, arity, complexity, dnf_string, truth_table]
complexity: 61 metrics per function  {density, bias, is_balanced, fourier_degree, ...}
rows: 1049   defense-bearing: 642   scan-bearing: 975
datasets: sst2 450, anthropic 341, alpaca 258
```

Rows reference `identity.function_hash` → `functions[hash].complexity`, so the X (complexity) × Y
(outcome) join is a **client-side map lookup**. For reference, the same join as a standalone export
costs only ~71 KB of JSON for the whole arity≤3 corpus.

Open question for the implementer: confirm whether `FunctionBlock` in `app/boolback/lib/types.ts`
already declares `complexity`, and whether any UI reads it. If not, exposing it is the one genuinely
NEW piece of work — everything else is repair.

The four structural axes the plots should offer as X (from `dev/a123_perf/TAXONOMY.md`):
`min/avg/max_satisfying_weight` · `avg_exit_sensitivity` · `density`/`avg_entry_sensitivity` ·
`num_nonmonotone_vars`/`distance_to_ltf`. They are near-independent at arity 3 (only two collinear
pairs), so they are genuinely four different questions.

---

## 3. Recommended order of work

1. **Re-verify §0** (one sbatch, ~6 min). If the build no longer completes, STOP and re-diagnose —
   the tree may have moved again.
2. **P0 consumer fix.** Make `ppl`/`ppl_drift` optional or delete them across `types.ts` + the 5
   consumer sites; guard `run-inspector.tsx:281`. Smallest change that stops the crash.
3. **P2 witness FIRST, before P1.** Replace `sample-snapshot-v3.json` with a **real
   `python -m tom_quest.build` artifact** (a small `arity_max` slice keeps it committable), and add
   `tom.quest/tom_quest/tests` to `pytest.ini::testpaths` on the CMT side. Without this, P1 fixes have
   no witness and the fixtures fight you. Expect the 5 uncollected failures to go red immediately —
   they are real, and they are your P1 checklist.
4. **P1 payload fixes** — `contract` (decide: read `emits`/`category`, or drop the field and its
   column-group entry), `confguard` registration, `epoch0_baseline` origin routing, and the twin
   pairing. **Twin pairing is the one to escalate rather than patch**: it is an addressing artifact of
   the `-all-` migration, so the fix may belong in the migration/expander, not the publisher. Get a
   ruling before writing code.
5. **P3 renderer** — only if paper figures are wanted from `render.py`; the web path does not need it.
   The fix is to pivot on a coarser index (function-level metrics must broadcast across runs).
6. **Restore the cron** on login-02 and correct the stale note + ledger entry.

## 4. Traps that will cost you time

- **`ssh turing` round-robins 3 login nodes.** The cron, its log, and the systemd units are
  **node-local**. Everything here is on **login-02 = 130.215.178.32**, alias `turing-l02`. Use the
  alias, not the IP — a bare-IP ssh fails on key config.
- **The site's local checkout is 124 commits behind `origin/main`** and describes a dead architecture
  (it still shows the June static-snapshot design). `/boolback` is now a **live-fetch** app:
  `data/source.ts:112` → `/api/boolback/blob` → turing-api. **Reason only from `origin/main`.**
- `public/boolback/turing-snapshot.json.gz` (363 KB, 2026-06-27) is **orphaned** — zero referents,
  wrong schema (no `schema_version`, so `asBundle` would throw). Delete it.
- `scripts/boolback_export.py` is **dead legacy** and holds the repo's only old-vocabulary hit
  (`evalFamily`, line 101). Deletion is already scheduled in `boolback-redesign-plan.md:232`.
- **The vocabulary respellings are NOT the problem.** Grep is clean on both sides for
  `transform_id`/`eval_family`/`llm_insertion`/`n_firing`/`target_behavior_rate`/`stagnation`;
  `data/normalize.ts:54-73` is a purpose-built vocab airlock and it works. Do not go hunting renames.
- **`python -m tom_quest.build` always walks the tree** — `build.py:140` never passes `tidy_parquet`
  and `main` exposes no flag. Adding one would move the crash to tidy-build time, not remove it.
- **Windows `PYTHONPATH` needs `;`** — the package lives at `<repo>/tom.quest` (literal dot), imported
  as `tom_quest`. A `:`-joined path gives `ModuleNotFoundError`.
- **Three version numbers, one wire.** `cmt.tom_quest.SCHEMA_VERSION` = 4,
  `SNAPSHOT_SCHEMA_VERSION` = 3, JSON `schema_version` = 3. Only the last reaches the browser.
- The `_assert_not_per_row_behavior` gate (`cmt/sample_poisoning/attack.py:2394`) fires on
  `name == "per_row"` **OR the mere presence of a `by_row` key, even empty** — wider than the ledger
  states. It sits on 7 hard-subscripted call sites in `cmt/analysis/tidy.py`, none wrapped, so one bad
  node aborts a whole walk. Live code; just not currently reachable on this tree.
- **Turing:** run heavy work on compute nodes (`sbatch`), never login. Never `du` the artifact tree
  (CephFS, ~183k dirs — it wedges). Compute nodes lack `git`.
- The GPU fleet is **live** (cls campaign, 16 workers). The build job is CPU-only on `short` and does
  not contend for GPUs, but do not `scancel` by job name — you will hit the fleet.

## 5. State you inherit

- Fresh diagnostic snapshot on Turing: `~/scratch-boolback-diag-2026-08-04.json.gz` (348 KB, schema
  v3, 1,049 rows, 42 functions with complexity). Nothing was published; the live cron stays down.
- Fresh `tidy.parquet` rebuilt 2026-08-04 15:26 at `~/booleanbackdoors/cmt-output/tidy/tidy.parquet`
  (609,290 rows × 127 cols — the a123 slice, NOT the full historical corpus).
- Turing CMT checkouts (`cmt-migration-master`, `ComplexMultiTrigger`) are at **`7831ed3e`**
  ("cut: the MITIGATION family"). `~/tom.quest` is at `f985457`.
- Analysis this work is meant to serve: `dev/a123_perf/TAXONOMY.md` +
  `dev/a123_perf/method_screen.py`.
