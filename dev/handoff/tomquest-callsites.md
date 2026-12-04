# tom.quest CMT call-site inventory (for CMT finalization step E)

Every place the SEPARATE deployed web/display repo (`C:/Users/heffn/Desktop/tom.quest`)
and the in-tree vendored builder (`tom.quest/tom_quest/`, shipped inside CMT) touch the
CMT package. This is the cross-repo breakage surface for the finalization renames.

## The renames this doc tracks (finalization, Option B for twins)

| old | new |
| --- | --- |
| env `BOOLEAN_BACKDOOR_OUTPUT` (web/api side) | env `CMT_OUTPUT` (what `cmt/config.py` now reads) — **split-brain today** |
| `cmt.grade` | `cmt.detect` |
| `cmt.defenses` | `cmt.methods.defenses` |
| `cmt.interp` | `cmt.methods.interp` |
| `cmt.scan` | `cmt.methods.scan` |
| `cmt.defense_infra` (dissolves) | `detect.emit_score_detector`→`cmt.detect` (ctx-free); `sft_data.clean_corpus`→core `sample_poisoning` |
| `cmt.interp_infra` (dissolves) | `capture` + `harvest_twin_pair`→`cmt.engine`; `cpu_linalg` probe-scoring→`cmt.detect` |
| `cmt.sweep.reference` | `cmt.sweep.twins` (twin CONSTRUCTORS stay in sweep, Option B) |
| `cmt.analysis.reference_join` | `cmt.analysis.twin_join` (read-time JOIN only) |
| `judge_eval` (everywhere) | `judge_val` |
| — | `cmt.methods` is the new umbrella package for defenses/interp/scan |

**Stable — NOT renamed (safe touchpoints, verified present under these paths today):**
`cmt.config` (+ `config.OUTPUT_ENV_VAR`, `config.artifacts_root`), `cmt.config_levels`
(`DefenseCfg`, `InterpCfg`), `cmt.metrics` (`metrics.primary`, `metrics.plantedness`),
`cmt.tuning` (`available`, `get_tuning`, `tuning_slug`), `cmt.trigger_logic.*`
(`core.TruthTable`, `structural_metrics.dnf_string` / `min_dnf_stats` / `STRUCTURAL_METRIC_NAMES`,
`metric`, `metric_provenance`, `scalar_metric_names`, `metrics`), `cmt.artifact_tree.tree`
(`Node`), `cmt.score_io` (`Score`, `ScoreRow`), `cmt.stages.scan.scan_node`,
`cmt.sample_poisoning.attack`, `cmt.analysis.tidy` / `outcomes` / `friendly`.

> `spec.md` is present/future only. The `boolback-redesign-plan.md` and `HANDOFF.md` in the
> web repo are historical narrative; several already cite pre-rename names (`analysis/*`,
> `methods.dispatch`, `boolean_backdoor.*`). They are docs, not code — fix opportunistically,
> never a build breaker. Code + config + sbatch are the load-bearing surface.

---

## (a) Env-var call-sites — the split-brain

`cmt/config.py` reads **`CMT_OUTPUT`** (`OUTPUT_ENV_VAR = "CMT_OUTPUT"`, line 23). The web/api
side still exports/reads **`BOOLEAN_BACKDOOR_OUTPUT`**. After a deploy these disagree and the
builder resolves the WRONG (unset) output root → every snapshot build fails fast. Fix = flip
every web/api reference to `CMT_OUTPUT`.

| # | file:line | exact string | must become |
| - | --------- | ------------ | ----------- |
| a1 | `turing-api/boolback_build.sbatch:21` | `export BOOLEAN_BACKDOOR_OUTPUT="$HOME/booleanbackdoors/cmt-output"` | `export CMT_OUTPUT="$HOME/booleanbackdoors/cmt-output"` |
| a2 | `turing-api/boolback_snapshot.py:49` | `raw = os.environ.get("BOOLEAN_BACKDOOR_OUTPUT", "")` | `os.environ.get("CMT_OUTPUT", "")` |
| a3 | `turing-api/boolback_snapshot.py:51` | `raise RuntimeError("BOOLEAN_BACKDOOR_OUTPUT is not set")` | `"CMT_OUTPUT is not set"` |
| a4 | `turing-api/boolback_snapshot_test.py:41` | `patch.dict("os.environ", {"BOOLEAN_BACKDOOR_OUTPUT": str(self.root)})` | `{"CMT_OUTPUT": ...}` |
| a5 | **systemd unit** `~/.config/systemd/user/turing-api.service` (on all 3 login nodes; NOT in repo) | `Environment=...BOOLEAN_BACKDOOR_OUTPUT=...` | set `CMT_OUTPUT=...`; `daemon-reload` + restart per node |
| a6 | `turing-api/main.py:154,163` (comments) | `confined to $BOOLEAN_BACKDOOR_OUTPUT` | `$CMT_OUTPUT` (comment; cosmetic but do it) |
| a7 | `turing-api/boolback_snapshot.py:17` (docstring) | `pinned to $BOOLEAN_BACKDOOR_OUTPUT` | `$CMT_OUTPUT` |
| a8 | `app/api/boolback/dirs/route.ts:6` (comment) | `confines listing to $BOOLEAN_BACKDOOR_OUTPUT` | `$CMT_OUTPUT` (comment only) |
| a9 | `turing-api/spec.md:82` | `$BOOLEAN_BACKDOOR_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-output` | doc; update for future readers |
| a10 | `app/boolback/HANDOFF.md:116` | unit "sets `PATH` … and `BOOLEAN_BACKDOOR_OUTPUT`" | doc |
| a11 | `turing-api/boolback_snapshot_test.py:27` (docstring) | `$BOOLEAN_BACKDOOR_OUTPUT` | doc |
| a12 | `boolback-redesign-plan.md:211,349,383` | `$BOOLEAN_BACKDOOR_OUTPUT` / `boolean_backdoor` paths | historical plan doc; leave or annotate |

The env var name `BOOLBACK_BUILDER_REPO_DIR` / `BOOLBACK_BUILDER_CONDA_ENV` / `BOOLBACK_CACHE_DIR`
/ `BOOLBACK_BUILD_SBATCH` (`boolback_snapshot.py:31-42`) are turing-api-local and DO NOT change.

**Load-bearing (code/config): a1, a2, a3, a5.** a4 is a test. Everything else is comments/docs.

---

## (b) Module / import strings

### (b1) In-tree vendored builder `tom.quest/tom_quest/` — SHIPS INSIDE CMT, imports `cmt.*` directly

This is the highest-risk surface: it is real Python that `import`s the renamed modules. It runs
under `python -m tom_quest.build` on a compute node (torch-free). If any import path is stale the
build raises `ModuleNotFoundError` and the snapshot goes empty. Renames that hit it:
`cmt.analysis.reference_join`→`cmt.analysis.twin_join`; `cmt.defenses`→`cmt.methods.defenses`;
`cmt.interp`→`cmt.methods.interp`. (Its `cmt.stages.scan`, `cmt.metrics`, `cmt.tuning`,
`cmt.trigger_logic.*`, `cmt.artifact_tree.tree`, `cmt.config`, `cmt.config_levels`,
`cmt.score_io` imports are on STABLE paths.)

| # | file:line | exact string | must become |
| - | --------- | ------------ | ----------- |
| b1 | `tom.quest/tom_quest/reshape.py:27` | `from cmt.analysis.reference_join import join_on_reference_hash` | `from cmt.analysis.twin_join import join_on_reference_hash` |
| b2 | `tom.quest/tom_quest/reshape.py:229` | `from cmt.defenses import dispatch` | `from cmt.methods.defenses import dispatch` |
| b3 | `tom.quest/tom_quest/reshape.py:14` (docstring) | `:func:\`analysis.reference_join.join_on_reference_hash\`` | `analysis.twin_join.join_on_reference_hash` |
| b4 | `tom.quest/tom_quest/reshape.py:309` (comment) | `Twin resolution (reference_join on reference_hash)` | `(twin_join on reference_hash)` |
| b5 | `tom.quest/tom_quest/tests/_make_sample_snapshot.py:85` | `from cmt.defenses import dispatch` | `from cmt.methods.defenses import dispatch` |
| b6 | `tom.quest/tom_quest/tests/_make_sample_snapshot.py:118` | `from cmt.interp import dispatch as interp_dispatch` | `from cmt.methods.interp import dispatch as interp_dispatch` |

Stable-path imports in the builder (verified, DO NOT touch — listed so the rename PR does not
over-edit): `reshape.py` — `from cmt import config` (26), `from cmt.metrics import primary` (28),
`from cmt.artifact_tree import tree` (29), `from cmt.trigger_logic.core import TruthTable` (30),
`from cmt.trigger_logic.structural_metrics import dnf_string` (31), `from cmt.analysis import tidy`
(344), `from cmt.tuning import tuning_slug` (569), `from cmt import metrics as p` (637/690/742).
`schema.py` — `from cmt.analysis import friendly, outcomes` (21), `cmt.tuning` (22-23),
`cmt.trigger_logic` (24-26), `from cmt.trigger_logic import metric` (133).
`trajectory.py` — `from cmt import metrics as plantedness_mod` (18), `cmt.score_io` (19),
`cmt.trigger_logic.core` (20). `build.py` — env only (see b/env). `tests/_make_sample_snapshot.py`
— `from cmt import config` (24), `cmt.artifact_tree` (25-26), `cmt.trigger_logic.core` (27),
`from cmt.config_levels import DefenseCfg` (84) / `InterpCfg` (117), `from cmt.stages.scan import
scan_node` (145). `tests/build_test.py` — `cmt.config` (31), `cmt.artifact_tree` (32-33),
`cmt.trigger_logic.core` (34) + `structural_metrics`/`metrics` (201/221/415). `tests/dnf_test.py`
— `cmt.trigger_logic.*` (13-15).

> NOTE the reshape.py DOCSTRING at line 10 already says `via :mod:\`cmt.metrics.primary\``
> (correct/stable) — but line 3 & 74 (HANDOFF) reference `analysis.tidy.collect_rows`. Stable.
> `judge_eval`→`judge_val`: the builder folds per-judge scoring but imports NO `judge_eval`
> module — grep of `tom.quest/tom_quest/` for `judge_eval` is EMPTY. No code change needed there.

### (b2) Web repo TypeScript / display column keys — semantic, mostly SAFE

The `.tsx`/`.ts` read snapshot JSON keys named `interp.*` / `scan.*` / `defense.*`. These are
**snapshot field names produced by the builder's reshape**, NOT Python import paths, so a Python
package rename does NOT rename them. They only break if the builder changes the emitted JSON key
names — which the rename (module paths, not row schema) does not. Listed for completeness, all
**no-change** unless you deliberately re-key the snapshot:

| # | file:line | string | change? |
| - | --------- | ------ | ------- |
| b7 | `app/boolback/lib/select.ts:67-72` | `"interp.measurement_kind"`, `"interp.value"`, `"interp.null_control"`, `"scan.auroc"`, `"scan.far_at_frr"` | NO — snapshot keys, stable |
| b8 | `app/boolback/components/detail-panel.tsx:271-283` | `row.interp.*`, `row.scan` | NO |
| b9 | `app/boolback/lib/columns.test.ts`, `data/real.test.ts` | `x.scan`, `x.interp` | NO |

**Load-bearing (code): b1, b2, b5, b6.** b3/b4 comments. b7-b9 no-change.

---

## (c) Spawn commands (`python -m …`, `sweep.py`)

| # | file:line | exact string | must become |
| - | --------- | ------------ | ----------- |
| c1 | `turing-api/boolback_build.sbatch:29` | `python -m tom_quest.build "$DIR" "$TMP"` | UNCHANGED (`tom_quest` package not renamed) — but see c2 |
| c2 | `turing-api/boolback_build.sbatch:25` | `export PYTHONPATH="$REPO:$REPO/tom.quest:${PYTHONPATH:-}"` | UNCHANGED path-wise (`tom.quest/` subdir stays); repo dir `$REPO` unchanged |
| c3 | `turing-api/boolback_build.sbatch:23` (comment) | `needs BOTH the repo (boolean_backdoor) AND …` | s/boolean_backdoor/cmt/ (comment) |
| c4 | `app/turing/components/allocate-form.tsx:46` | `commands: ["source activate.sh", "python -m boolean_backdoor.analysis"]` | **`python -m cmt.analysis`** (hardcoded admin command in a .tsx!) |
| c5 | `app/turing/components/allocate-form.tsx:44` | `commands: ["source activate.sh", "python sweep.py"]` | UNCHANGED (`sweep.py` at repo root, not renamed) |
| c6 | `app/boolback/HANDOFF.md:64` | `conda run -n boolback python -m tom_quest.build` | doc; unchanged spawn, historical |
| c7 | `turing-api/spec.md:99,361` | `python -m boolean_backdoor.analysis` | doc; update to `cmt.analysis` for future readers |
| c8 | `boolback-redesign-plan.md:179` | `python -m tom_quest.build <dir> <out.json.gz>` | doc; unchanged spawn |

**Load-bearing (code): c4 is the ONLY breaking spawn in the web repo** — a hardcoded
`python -m boolean_backdoor.analysis` in a shipped React component (the GPU allocate-form's
"analysis" preset). `boolean_backdoor` no longer imports (package is `cmt`), so this admin
preset errors on run. Must become `python -m cmt.analysis`. c1/c2/c5 are on stable names.

> `cmt.analysis` must actually expose a `__main__` (an analysis CLI). Verify `cmt/analysis/`
> has a runnable `__main__.py` before shipping c4 — the spec references an "analysis CLI"
> (`python -m …analysis`). If the CLI entrypoint was also renamed, match c4 to the real path.

---

## (d) Deploy / cron mechanics (must re-apply after the CMT rename lands)

The env var lives OUTSIDE the checked-in repo (in the systemd unit + the sbatch), so a plain
`git pull` on both repos does NOT flip the split-brain — the unit edit (a5) is a manual per-node
step.

1. **turing-api: `systemd --user` service `turing-api.service`, on ALL 3 login nodes**
   (130.215.178.31 / .32 / .33), each fronted by its own `cloudflared-turing.service`; Cloudflare
   load-balances the three. HOME is shared NFS, so the unit file is one shared file BUT
   `daemon-reload` + `restart` must run on EACH node. (`HANDOFF.md:60-63`)
   - Deploy API change: `git -C ~/tom.quest pull` → `systemctl --user daemon-reload &&
     systemctl --user restart turing-api.service` **per node**.
   - **The `CMT_OUTPUT` env flip (a5) is edited in `~/.config/systemd/user/turing-api.service`
     once (shared NFS), then `daemon-reload` per node.** (`HANDOFF.md:116`)

2. **Builder checkout** `~/booleanbackdoors/ComplexMultiTrigger` (env `BOOLBACK_BUILDER_REPO_DIR`,
   `boolback_snapshot.py:32-35`). turing-api spawns the sbatch with `cwd=BUILDER_REPO_DIR`. This
   checkout must be pulled to CMT `master` (post-merge) for the renamed `cmt.*` imports to resolve;
   NO API restart needed for a builder-only change. (`HANDOFF.md:64-66`)

3. **2-hourly snapshot cron** `boolback_cron.sh` — POSTs the API's own `submit_build` (no drift),
   installed in the user crontab on ONE login node, run via `bash <script>`. (`HANDOFF.md:87`)
   It does not reference CMT module paths; only its downstream sbatch (a1/c1) does. No cron edit
   needed beyond ensuring the sbatch (a1) and builder checkout (2) are updated.

4. **sbatch build job** `boolback_build.sbatch` (`--partition=short --time=04:00:00 --mem=32G`,
   `conda activate boolback`, atomic temp+rename). Runs on a CPU compute node. Carries a1 (env)
   + c1/c2/c3 (spawn/pythonpath/comment). Ships in the tom.quest repo — a plain `git -C ~/tom.quest
   pull` picks up a1/c3 edits; no restart, next cron/Refresh uses the new sbatch.

5. **Frontend (Vercel)** — push tom.quest `main` → auto-deploy. Carries c4 (allocate-form.tsx)
   + b7-b9 (no-change) + a8 (comment). c4 is the only functional frontend edit.

6. **Ordering to avoid a broken window:** (i) merge CMT rename → master; (ii) pull the builder
   checkout (2); (iii) edit + `daemon-reload`/restart the unit for `CMT_OUTPUT` per node (a5);
   (iv) `git -C ~/tom.quest pull` for the sbatch (a1/c3); (v) push tom.quest `main` for c4.
   If (iii) precedes (ii), the builder resolves `CMT_OUTPUT` but still imports old `cmt.grade`
   etc. — build errors until (ii). Do (ii) and (iii) together.

---

## Summary of counts

| group | total refs | load-bearing (code/config/unit) | breaks the build/deploy if missed |
| ----- | ---------- | ------------------------------- | --------------------------------- |
| (a) env-var | 12 | 4 (a1 sbatch, a2/a3 snapshot.py, a5 systemd unit) | YES — split-brain: unset root → every build fails fast |
| (b) module/import | 9 in-tree (6 breaking) + 3 web TS (0 breaking) | 4 (b1, b2, b5, b6) | YES — `ModuleNotFoundError` in `tom_quest.build` → empty snapshots |
| (c) spawn | 8 | 2 (c4 allocate-form.tsx, c1 sbatch-comment-adjacent) | c4 YES (admin preset errors); c1/c2/c5 stable |
| (d) deploy/cron | 6 mechanics | 6 (per-node unit reload, builder pull, 2h cron, sbatch, Vercel, ordering) | YES — env flip is a manual out-of-repo per-node step |

## TOP breakage risks

1. **Env split-brain (a1/a2/a3/a5).** `cmt/config.py` already reads `CMT_OUTPUT`; the web/api
   side still exports/reads `BOOLEAN_BACKDOOR_OUTPUT`. The moment the CMT rename lands, the builder
   resolves an UNSET `CMT_OUTPUT` → `config.output_root()` raises "CMT_OUTPUT is not set" → every
   snapshot build fails. The systemd-unit edit (a5) is OUT OF REPO — a `git pull` alone does not
   fix it; it needs a manual per-node `daemon-reload` on all 3 login nodes.
2. **In-tree builder imports the renamed research modules (b1, b2, b5, b6).**
   `reshape.py:27` `cmt.analysis.reference_join`→`cmt.analysis.twin_join` and `reshape.py:229`
   `cmt.defenses`→`cmt.methods.defenses` are in the hot build path; a stale import is a hard
   `ModuleNotFoundError` on the compute node → the snapshot silently never rebuilds (serve-latest
   keeps showing the last good cache, masking the failure until someone inspects `build-%j.out`).
3. **Hardcoded `python -m boolean_backdoor.analysis` in `allocate-form.tsx:46` (c4).** A shipped
   React component still names the pre-rename package. The admin "analysis" GPU preset errors on
   run. Confirm `cmt.analysis` has a `__main__` entrypoint before shipping the flip.
4. **Builder-checkout vs. unit-env ordering (d).** The `cmt.*` rename (builder checkout pull) and
   the `CMT_OUTPUT` unit edit must both land before the next cron/Refresh fires; either one alone
   leaves the build broken. Serve-latest hides the breakage, so verify with a manual POST-Refresh
   and check `~/.cache/boolback-snapshots/build-<jobid>.out`.
5. **Non-issue to double-check, not over-edit:** `judge_eval`→`judge_val` has ZERO call-sites in
   either tom.quest tree (builder folds per-judge data via snapshot keys, never imports the stage);
   `sweep.py`, `tom_quest`, `cmt.metrics`, `cmt.stages.scan`, `cmt.config` are all on STABLE names —
   do not touch them in the rename PR.
