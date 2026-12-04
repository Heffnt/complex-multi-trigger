# HANDOFF — the post-transition trust backlog

> ## ⛔ CLOSED 2026-08-02 — EVERYTHING BELOW THIS BOX IS HISTORY, NOT STATE
>
> This handoff was executed to completion. **Every "state" claim below is now FALSE** — the
> findings are repaired, the tree has moved, the branch is merged. It is kept for the reasoning
> and the operational recipes (§7 is still accurate), NOT as a description of the world.
>
> The document warned that it was "exactly the kind of record the audit found stale every single
> time". This box is that warning being honoured rather than proved right.
>
> **What actually happened** (all on master `ae7bb09c`; see `vqc/ledger.yaml` for open debt):
>
> - **All 13 findings repaired**, plus 9 blocking + 22 important MORE found by adversarial rounds
>   5-9 attacking the repairs themselves. Round 9 returned zero blocking.
> - **The replica comparison machinery was DELETED, not guarded again** (round 8) after producing
>   blocking defects in three consecutive rounds; round 9 confirmed no safety property was lost.
> - **The full tier is GREEN** at a 750.6s median vs its 950s ceiling — by measurement, not by a
>   raised ceiling. The 984s reading below was concurrency load, not the suite.
> - **The 14 legacy-schema nodes are QUARANTINED** on production (job 2126367) into
>   `cmt-output/migrations/quarantine-2026-08-02/`.
> - **The non-a123 relocation RAN** (job 2127038): 4,330 dataset subtrees into
>   `cmt-output/relocations/non-a123-2026-08-02/`, after a verified 5.83 TB backup to `/archive`.
>   Reconciled exactly — live tree 116,955 → 54,791 nodes, delta 62,164 = the audit's covered
>   count; a123 still 126; non-a123 remaining 0; no new defect kinds.
>   Reverse: `python -m cmt.instruments.relocate reverse ~/relocate-nona123-2026-08-02.jsonl --execute`
> - **a123 = 126, not 117** — the twin-substitution fix (P-g) verified on production data.
>
> **What is still OPEN** (the only live items):
> 1. `migration_discarded/` did NOT move — its datasets classify `undecidable`, and undecidable
>    never moves. §5 STEP 4 below expected it to go out with the move. Tom's call.
> 2. The publisher is still blocked, now by 200 nodes carrying the retired `per_row` behavior
>    (ledger: `publisher-blocked-by-retired-per-row-behavior`). The cron stays down per ruling 4.
> 3. Destination reconciliation is not mechanized (ledger:
>    `relocate-destination-reconciliation-not-mechanized`).

**Written 2026-08-01. Author: the session that ran the backlog after the transition audit.**
**Stopped because: the weekly usage limit was hit mid-repair (resets Aug 3, 3am America/New_York).**

Everything below is a point-in-time observation. **Re-verify each claim against the live tree before
acting on it** — that discipline is the whole point of this work, and this document is exactly the
kind of record the audit found stale every single time.

---

## 0. READ THIS FIRST — state in one paragraph

Branch `claude/cranky-satoshi-454e88` in worktree
`.claude/worktrees/wizardly-jepsen-d06adf`, **27 commits ahead of master**, of which **14 are
NOT on origin** (GitHub DNS failed from this box all session; the branch WAS shipped to Turing by
git bundle up to `88e8c3e5` only). **The working tree is DIRTY** (5 files, +558/−51) — that is
unfinished work from the repair agent that was killed mid-flight; it is unverified, uncommitted, and
you must judge it on its merits, not adopt it. **The full tier is RED**: 1 failed / 3973 passed, and
the failure is the D21 cadence gate (full-tier median 984s vs a 950s ceiling), not a functional test.
**13 adversarial findings (2 blocking, 7 important, 4 minor) are UNREPAIRED** — they are the reason
the production move has not run. **Nothing on Turing has been moved, renamed, or deleted.**

---

## 1. Mission and authority

The work comes from a verified audit of the 2026-07-25..30 transition sessions. Evidence base is
**out of repo** at `C:\Users\heffn\.vqc-corpus\out\transition\` (`clusters.md` = 23 issue clusters;
`verify/*.json` = 42 adversarial verdicts). **Do not copy transcript text into the repo.**

The organizing thesis, and the reason every fix looks the way it does: **the audit's #1 finding is
"vacuous green" — a mechanism reports success while verifying nothing.** In Python an empty list
iterates zero times, a substring matches text that never executes, a hash can be equal while the name
is wrong, a process can exit 0 having built nothing. So every fix here makes the violation loud AT
the boundary, and then proves the loudness with a planted fault in both directions (doctrine D8,
born-with-witnesses).

### Tom's rulings (all given in-session, 2026-07-31 / 08-01)

1. **D21 commit-tier sanction: accepted, and recorded as HIS decision** — done, commit `73da8a3c`.
2. **Quarantine the old-schema nodes.** NOT YET DONE (see §5).
3. **Move every node NOT stemming from the a123 sweep out of the artifact tree.** NOT YET DONE (§5).
4. **Do not restore the boolback cron** ("don't worry about restoring the cron"). Leave it down.
5. **Work autonomously; make best judgments rather than blocking on him.** He said explicitly he
   would rather have something done than have an agent wait on a decision.

### Judgment calls this session made under that authority (carry them forward or overrule them, but
know they were deliberate)

- **a123 membership** derived from the a123 sweep specs at DATASET granularity, with an explicit
  UNDECIDABLE bucket; **UNDECIDABLE never moves.**
- **The move is a same-filesystem rename** into a sibling root, with a `(src,dest)` manifest written
  and fsynced before mutation. **Never a delete. Never a cross-device copy.**
- **Push the branch** so work is not stranded on a worktree; **do NOT merge master** — that stays for
  Tom's review.
- **Do not execute the move until a verification round comes back clean.** ~4.2 TB of the data that
  would move has no second copy anywhere (§4). This is the one place I deliberately chose "not done"
  over "done unverified", and I believe it is correct — but it IS a judgment, and Tom's standing
  preference leans the other way, so re-read §5 and decide for yourself.

---

## 2. What landed (verified)

27 commits. Each of these ran the full tier and mypy green AT THE TIME OF ITS COMMIT (the tier has
since gone red on the cadence gate only — see §3).

**The dirty-tree hook (backlog item 1) — DONE, the most heavily verified item here.**
`62b7ce0c` `564447b4` `4ac7b7e6` `4b9e44e5` `674e8e84`. Segment-aware matching replaced raw substring
matching: quote-aware segment splitting, heredoc bodies parsed only when a shell consumes them,
open-world wrapper unwrapping (`ssh`/`srun`/`bash -c`/`uv run`/`env`/`nohup`/`systemd-run`/`tmux`/
`screen`/`setsid`/`stdbuf`/`conda run`/`sudo`/`watch`/`xargs` all verified), a read-only argv0
allowlist, command-substitution boundaries, separated slurm flag values, and clean fail-open on a
malformed payload. The cwd wedge is fixed: `settings.json` invokes both hooks by
`${CLAUDE_PROJECT_DIR}` absolute path with `|| exit 1` (exit 1 is non-blocking; only exit 2 denies —
verified against code.claude.com/docs/en/hooks), and repo identity keys on
`git rev-parse --git-common-dir` so a linked worktree shares its main repo's identity.
`tests/guards/test_bb_steering_hooks.py` drives the REAL scripts by subprocess against throwaway
dirty temp repos; 11 witness faults, all KILLED.
**Caveat:** the running session still held the OLD relative-path hook snapshot, so `sweep.py` /
`sbatch` / `-m cmt.sweep` substrings in Bash commands were still being false-blocked all session.
That clears on next session start. If you get a spurious block, that is why.

**The two fail-opens (backlog item 2) — DONE.**
`5c742c72` `ac8282e3` `09480f5b` `49a07430` `8cb0ada0`.
- `clean_pairs` AND `clean_corpus` now raise on an empty set, naming the source asked for, the pool
  size, and the sources actually present. Scope was widened after reading consumers: beear, clibe,
  haystack and badllm_tg each silently degraded on an empty pool. The scan-side wrapper was
  deliberately NOT changed (its empty return is a recorded valid state with a guard).
- `train_under.sft`/`step_loop` refuse a zero-example fit (`custom_loop` inherits). A full caller
  audit found no legitimate empty-input path.
- **A real bug fell out of this:** beear was dying on trimmed filler metadata and now routes through
  `clean_pairs` (`09480f5b`) — the fail-loud working as intended.
- The O(n²) keeper scan is fixed by a one-pass precomputed descendant `Counter`; the `f0ad346d`
  singleton short-circuit was REMOVED as redundant. Ledger row filed then drained.

**The read-side census (backlog item 4) — BUILT, RUN ON PRODUCTION, and still being hardened.**
`8ccf8b14` `f5dd9e6f` `3b334916` `68099d33` `f3633988` (+ ledger `30902678` `e0941620`).
`python -m cmt.instruments.read_census <root> --out report.json`. Per node: address parses; config
readable by the live materializer; **address RECOMPUTES from the node's own config** (the property
the original hash-only verifier faked); lineage/orphan; done.json; plus an a123 membership column
(a123 / non-a123 / UNDECIDABLE) and a per-function rollup with a MIXED flag. Exit codes are a
contract (0 clean / 1 defects / 2 vacuous / 3 raised / 4 report undeliverable).

**The relocate instrument — BUILT, NEVER RUN AGAINST PRODUCTION.**
`db29b2da` `52023e6b` `88e8c3e5` `75e269d1`, under `cmt/instruments/relocate/`. Safety properties are
the design: no delete path exists; same-filesystem only (refuses cross-device rather than degrading
to copy+delete); manifest fsynced before mutation with each move recorded as it completes; reverse
mode; dry-run by default; UNDECIDABLE never moves; whole subtrees only; collision-safe; idempotent
and resumable; and a **plan-audit command that execution re-runs itself** rather than trusting a flag.

**Ledger (`e0941620`)** — 7 new rows + 2 amended filing what the census FOUND, per Tom's instruction
to surface rather than fix. Open debt 105 → 112.

---

## 3. Current state — verify all of this first

```bash
cd C:/Users/heffn/Desktop/booleanbackdoor/ComplexMultiTrigger/.claude/worktrees/wizardly-jepsen-d06adf
git log --oneline master..HEAD | wc -l      # expect 27
git status --porcelain                       # expect 5 modified files (see below)
git log --oneline origin/claude/cranky-satoshi-454e88..HEAD | wc -l   # expect 14 unpushed
```

**DIRTY TREE — unfinished work from the killed repair agent.** 5 files, +558/−51:
`cmt/artifact_tree/tree.py`, `cmt/instruments/read_census.py`,
`cmt/instruments/tree_migration/traverse.py`, `tests/faults/registry.py`,
`tests/instruments/test_bb_read_census.py`. This was an in-progress repair of the §6 findings. It is
**unverified** — no test run, no kill-check recorded. Read the diff and judge it; adopt what is
correct, discard what is not. Do not assume it is right and do not assume it is wrong. (This exact
situation happened once before this session and the correct handling was to re-verify every finding
from scratch rather than trust the commit messages.)

**FULL TIER IS RED — 1 failed / 3973 passed.** The failure is `tests/guards/test_bb_suite_budget.py`:
the full-tier median is **984s against a 950s ceiling** (itself already raised once from 300s). It is
a cadence-budget breach, not a functional failure. The 18 new census tests contributed. **Decide
deliberately**: optimize the tier, or file+sanction it the way D21 codifies (and note Tom ratified
exactly one such sanction for the COMMIT tier, so a second sanction for the FULL tier is a new ask,
not covered by his ruling). Do NOT resolve it by deleting checks — D7.

**Push state.** GitHub DNS failed from this box all session (`Could not resolve host: github.com`).
Retry the push; if it still fails, the bundle route works:
```bash
git bundle create /tmp/branch.bundle claude/cranky-satoshi-454e88 --not master
scp -o ControlMaster=no -o ControlPath=none -o BatchMode=yes /tmp/branch.bundle turing:~/b.bundle
ssh turing 'cd ~/booleanbackdoors/cmt-migration-master && git fetch ~/b.bundle claude/cranky-satoshi-454e88:refs/heads/claude/cranky-satoshi-454e88'
```
(A direct `git push` over SSH to Turing FAILS: `git-lfs-authenticate: command not found`. Use the
bundle.) **Turing currently has the branch only up to `88e8c3e5`** — it does NOT have `3b334916`,
`75e269d1`, `f3633988`, `e0941620`. Re-ship before re-running anything on the cluster.

---

## 4. The measured facts (from the first full production census)

SLURM job 2125879 on compute-2-01, 2026-08-01, code at `88e8c3e5`, report
`~/census-prod-2026-07-31.json` (71 MB) on Turing, exit code 1.

- **117,300 nodes visited · 104,569 healthy · 12,731 defective** (arithmetic exact).
- Defect histogram: `done-json-absent` 10,078 (8,172 as the ONLY defect; all 2,072 function nodes are
  here because function nodes never get a done.json — a taxonomy artifact, filed as debt);
  `orphaned` 2,755; `address-not-rebuildable` 1,656; `config-json-absent` 231;
  `config-refused-by-live-materializer` 200; `legacy-config-schema` 14.
- **Three EXACT reconciliations with the 2026-07-30 migration log** — the strongest evidence the
  census measures the right thing: migration `unreadable 1656` ≡ census `address-not-rebuildable
  1656`; `address-computation-failed 1646` ≡ 1642 (`KeyError 'tuning'`) + 4; `level-not-covered-by-
  spec 2060` ≡ 2030 unvalidated `function` + 30 unslugged `prepare`.
- **The 1,656 unaddressable nodes were EXCLUDED from the migration plan and did not move** while
  15,335 others were renamed. 1,642 are untuned base-model reference training nodes whose config has
  no `tuning` block. A schema gap, not corruption.
- **a123 membership: 126 dataset nodes** (was 117 before the twin fix — see below).
  a123 ≈ 46,490 nodes / **1.67 TB**; non-a123 65,580 nodes / **≈4.1–4.4 TB**; undecidable 5,230.
  39 MIXED function identities.
- **BACKUP POSTURE, the constraint that governs everything destructive:** the only verified backup is
  `/archive/ntheffernan/cmt-output-backup-pre-stage-d-20260728` (VERIFIED 2026-07-28, 697,032 files,
  ~4.7 TB, checksums 42/42) and its own README states its scope is **42 of 2,030 live function
  dirs**, pre-rename. **~4.2 TB of trained artifacts has no second copy anywhere.** Never assume the
  archive covers what you are about to touch — the audit's closest call was a destructive migration
  that nearly ran with no second copy in existence.
- **The publisher is blocked by exactly 4 nodes** (260 nodes of subtree between them), each flagged
  with BOTH `legacy-config-schema` and `address-not-rebuildable`:
  ```
  function+01+c6481b4b0a78/dataset+anthropic-insertion-all-jailbreak-s0+00eb965af94e
  function+01+c6481b4b0a78/dataset+anthropic-insertion-all-jailbreak-s0+64b91cc6622c
  function+0100+ed85e584fc05/dataset+anthropic-insertion-all-jailbreak-s0+1ea7dbccea78
  function+0100+ed85e584fc05/dataset+anthropic-insertion-all-jailbreak-s0+d7e48d0ca4f2
  ```
  They carry the pre-§1.2 spelling (`trigger_form`/`target_behavior`/`poison_strategy`) and crash
  `cmt/analysis/tidy.py::_rows_for_scoring` with `KeyError: 'target_poisoning'`. A scoped smoke test
  confirmed a control scope free of them reads cleanly (66 rows, exit 0).
- **The legacy-schema set is EXACTLY 14** — 4 live + 10 in `migration_discarded` — verified
  independently by parsing all 120,221 `config.json` files tree-wide. That check could have found
  extras and did not.
- `migration_discarded/` holds 15,014 entries INSIDE the live artifact root; all 2,232 of its
  censused rows are defective, zero healthy.
- **The a123 "2,582 cells" alarm was a false alarm.** 117 (now 126) is the correct count of a123
  DATASET nodes; the 2,582/2,830 figure is rename operations on descendants. The index is a clean
  bijection: 117 pairs → 117 nodes, multiplicity 1, zero unbuilt. Nodes sharing the a123 slug but
  classified non-a123 differ on HASHED axes (600 vs 250/300/400 samples per row; 0.5 vs 0.1/0.3
  backdoor ratio; balanced vs uniform; "I LOVE U" vs "[BACKDOOR]"). Rejections are substantive.
- **But the rule WAS wrong by exactly 9**, and the cause was a standing-order violation: reference
  models resolve by SUBSTITUTION through `cmt.sweep.twins` (P-g), and `build_a123_index` only called
  the expander. Fixed in `f3633988` by routing through the resolver (NOT by enumerating twin dirs —
  that would re-spell the resolver and violate D2). **126 is the post-fix count, measured locally
  against the live specs; it has NOT been re-measured on production.**

---

## 5. What remains, in order

### STEP 1 — repair the 13 findings in §6, then re-verify
Includes deciding the fate of the dirty-tree WIP. Then a fresh adversarial round. **My standing
recommendation, which you may overrule: do not proceed to STEP 3 until a round returns with no
blocking or important findings.** Every round so far has found stop-ships in the previous round's
repairs — four rounds, four times. That rate has not yet declined.

### STEP 2 — re-ship to Turing and re-run the census
Bundle the branch across (§3), then re-run the full census. **Expect a123 = 126, not 117** — that is
the check that the twin fix actually took on real data. Also confirm the 36 `data/raw` dirs and the
`data/filler/prepare` node are now accounted for, and that no NEW defect class appeared.

### STEP 3 — quarantine the 4 legacy nodes (Tom's ruling 2)
Small, exactly enumerated, independent of the a123 question, and it unblocks the publisher. Route
through the `tree_migration` quarantine machinery (there is prior art at
`cmt-output/migrations/quarantine-2026-07-30` with a `.migration-quarantine-protected` marker) —
do not hand-roll `mv`. Census before and after. Then re-run the publisher smoke test (§7) to confirm
the `KeyError: 'target_poisoning'` crash is gone; if it is, the ledger row about the publisher drains.
**Do NOT restore the cron** — Tom's ruling 4.

### STEP 4 — the move (Tom's ruling 3)
~65,580 nodes / ~4.2 TB, same-filesystem rename into a sibling root (proposed:
`booleanbackdoors/cmt-output-nonA123/artifacts`; verify same device first — `/archive` is a DIFFERENT
mount and must not be the destination). Dry-run → plan audit → execute → re-census → verify the
invariant that total file count and bytes across (live + quarantine + relocated) is unchanged.
`migration_discarded/` should go out with the same move; it is legacy by definition.
**Consider whether to extend backup coverage before moving 4.2 TB of single-copy data.** A move is
not a delete and the manifest makes it reversible — but the manifest becomes the only restore record,
and one of the unrepaired findings (§6) is precisely that losing it strands the moved data.

### STEP 5 — close out
Merge to master is **Tom's call**, not yours. File any new gotchas in `vqc/steering.yaml` at the
moment they happen; durable debt to `vqc/ledger.yaml`; never scratch docs (D12).

---

## 6. The 13 UNREPAIRED findings (adversarially verified, with evidence, in the workflow transcripts)

Transcripts: `C:\Users\heffn\.claude\projects\C--Users-heffn-Desktop-booleanbackdoor-ComplexMultiTrigger--claude-worktrees-wizardly-jepsen-d06adf\27fe640a-71d0-425f-bdeb-118422448d28\subagents\workflows\wf_5c891fd0-dc1\journal.jsonl` (read the `findings` arrays for full evidence and repro commands).

### BLOCKING
1. **`relocate/execute.py` — relocate renames a node out from under a LIVE WORKER.** Nothing in
   census, plan, audit or run checks for an active build claim. Because every write path calls
   `parent.mkdir(parents=True)`, the worker silently recreates the node in the live tree and lands
   `done.json` over a half-written payload; reverse then refuses the entire relocation. **This one is
   the most dangerous finding in the set — it is a live-data-corruption path, not a reporting flaw.**
2. **`read_census.py` — the new `ADDRESS_SHAPED` refusal mislabels canonical blobs.** The 36
   `data/raw/<dataset>+<64hex>` dirs are the CURRENT layout minted by the canonical home
   `cmt.artifact_tree.tree.raw_node_dir` (its docstring says so), and the fix emits a per-node DEFECT
   for each. The previous round's fix over-corrected: a legitimate node kind is now reported as
   damage. (The dirty WIP appears to be an attempt at this — `cmt/artifact_tree/tree.py` is modified.)

### IMPORTANT
3. **`read_census.py` — the a123 index has no provenance.** It is built from whatever
   `sweeps/a123_*.yaml` the importing checkout happens to hold; the report records only spec file
   NAMES with no content digest, and neither plan nor audit re-derives it. **A census run from the
   wrong worktree or branch silently reclassifies the entire a123 corpus as non-a123 and the whole
   pipeline passes.** Given the move is driven by this column, this is close to blocking.
4. **`relocate/execute.py` — the crash window.** Between the rename and the fsynced record, reverse
   reports success while restoring nothing, and a subsequent plan to the same `--out` overwrites the
   manifest (the overwrite guard only trips on RECORDED moves), permanently destroying the ability to
   restore the already-moved subtree.
5. **`relocate/plan.py` — the destination is not independently verifiable** with the project's own
   census and carries no pointer to or copy of the manifest that is its only restore record. Lose the
   manifest and the moved data is an un-censusable orphan pile.
6. **`traverse.py` — the payload prune resolves the parent's kind by PARSING ITS NAME.** A dataset
   node whose name does not parse — precisely the class the census exists to disclose — yields
   `parent_kind == ""`, so its `backdoor/`, `test/`, `filler/` payload dirs are no longer pruned and
   the walk descends into payload data.
7. **`read_census.py` — "exhaustive BY CONSTRUCTION" is weaker than advertised.** `disposition_of`
   only increments a histogram, while what actually DISCLOSES a directory (defect list,
   `address_shaped_tokens`, `unregistered_level_tokens`) is a SECOND independent if/elif chain in
   `run_read_census`. `check_accounted` verifies only that buckets sum to `walked`, so the two chains
   can disagree completely while the total still closes.
8. **`read_census.py` — `DIRECTORY_UNREADABLE` has no arm in the disposition partition.**
   `disposition_of` never consults `candidate.unreadable`, so an unlistable directory with an
   ordinary name is booked as `interior-rung`. This is the census's own documented refusal whose
   stated failure mode is "swallowed, it took its ENTIRE SUBTREE out of the report" — reintroduced
   through the partition.
9. **`test_bb_suite_budget.py` — the full tier does not reproduce green** (see §3): 984s vs a 950s
   ceiling.

### MINOR
10. `relocate/plan.py` — plan does not check the census's root is the artifacts root it was handed;
    only audit/run catch the mismatch.
11. `traverse.py` — `ADDRESS_CLAIM_RE` is documented as broader than `NODE_NAME_RE` "in every zone"
    but is not broader in the token zone (both require a non-empty leading zone).
12. `tests/guards/homes/sweep.py` — `substitute` was added to the twins home's `symbols` but the
    home's guard still fences only `resolve_function_false_twin`.
13. `read_census.py` — `reference_kinds` stringifies whatever `expand._axis` yields (so
    `reference: {kind: None}` becomes the kind `'None'`), and `build_a123_index` accumulates into one
    shared `pairs` set inside a per-spec `try`, so a spec raising part-way leaves partial state.

**Also filed as known debt rather than fixed** (ledger row
`a123-index-reads-declared-reference-arms-only`): the index reads twin kinds from the spec's
`reference:` block only, not from a method's `needs` — the second source requires the method registry,
which the layer DAG forbids `instruments` from importing. No a123 spec is affected today because
every one declares `reference: kind: [function_false_twin]` explicitly.

---

## 7. Operational notes (each cost real time to learn)

- **Turing SSH:** `ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes turing '<cmd>'`.
  SLURM bins need `PATH=/cm/shared/apps/slurm/current/bin:$PATH`. Env:
  `source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback`. Run heavy work on a
  COMPUTE node via `srun --partition=short --time=N bash -lc '...'`. Compute nodes lack `git`;
  `/tmp` is node-local so write helper scripts to `~`. **Never `du` the artifact trees** (CephFS,
  times out — the audit records an agent doing it twice against its own documented warning).
- **`ssh turing` round-robins 3 login nodes with node-local crontabs/systemd.** Check `hostname`.
  All 7 connections last session landed on login-01.
- **The boolback cron is paused by the WHOLE user crontab having been removed** on 2026-07-28, saved
  to `~/crontab-backup-20260728-pre-stage-d.txt` (one line). Leave it down per Tom.
- **The publisher smoke test that works** (use it in STEP 3): build a symlink farm of a few function
  dirs plus `data` into `~/recon_smoke/artifacts`, then on a compute node run
  `python -m tom_quest.build ~/recon_smoke/artifacts ~/out.json.gz` with
  `PYTHONPATH=<worktree>:<tom.quest path>`. A scope containing any of the 4 legacy nodes crashes;
  a clean scope returns rows and exit 0. `~/recon_smoke/` and `~/recon_smoke_clean/` were left in
  place for inspection.
- **The production `boolback_build.sbatch` points at `$HOME/booleanbackdoors/ComplexMultiTrigger`,
  which is a STALE checkout** (branch `claude/jolly-villani-cdf1b7`) carrying the same crashing line.
  Updating it to master is a separate non-destructive cleanup item nobody has done.
- **Workflow authoring:** backticks inside a JS template literal break the script parser. Bit me
  twice. Use plain quotes in prompt prose. (Worth filing in `vqc/steering.yaml` — I did not get to it.)
- **Subagents that end a turn waiting on a background run get orphaned** — one Turing agent stalled
  this way after its SLURM jobs had already succeeded. Check the cluster directly before assuming
  work was lost; the jobs outlive the agent.
- **Windows test runner** (no conda env here):
  `PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with polars --with scipy --with hypothesis --with torch --with tqdm --with python-dotenv --with matplotlib python -m pytest`
  (bare = commit tier; `-m "not gpu"` = full tier). Type-check `uvx mypy --no-incremental`.

## 8. Method that worked, and is worth continuing

Build → adversarially attack → repair → **attack the repair**. Four rounds, and every single round
found blocking defects in the previous round's repairs, including in code written specifically to
close the same class. The attacks that paid were the ones that (a) constructed a tree with REAL
defects and asked whether the tool called it clean, and (b) drove the whole pipeline end-to-end from
the outside asserting file-count and byte invariance, rather than reading the tools' own self-reports.
The single most valuable prompt line was telling a verifier that a zero-defect result on the
production tree is almost certainly wrong and should be reported loudly as such.
