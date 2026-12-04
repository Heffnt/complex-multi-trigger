# HANDOFF — back the CMT artifact tree up to /archive before the 4.2 TB relocation

> ## ✅ DONE 2026-08-02 — history, not state
>
> Executed by job array `2126340` (8 workers) and **verified**: 2,036/2,036 directories, **0
> failures**, **5.83 TB**, every rsync log showing a complete transfer, every destination present,
> a metadata re-compare clean on 12/12 sampled dirs, and 36 sha256 spot checks with 0 mismatches.
> Coverage turned out COMPLETE — all 2,035 live top-level dirs, not just the non-a123 scope.
> `README.md` at `/archive/ntheffernan/cmt-output-backup-2026-08-02/` records scope, method,
> verification performed, and what the backup is NOT. The relocation it gated then ran (job
> 2127038). Verifier kept at `~/backup_verify.py` on Turing.

**Written 2026-08-02 by the session running the trust backlog. You are the BACKUP session; a
second session (mine) is concurrently preparing a relocation of the non-a123 corpus.**

Everything below is a point-in-time measurement. **Re-verify before acting** — that discipline is
the whole point of this work, and a stale handoff is exactly what the audit that started this
found, every single time.

---

## 0. YOUR JOB, in one paragraph

Copy the live CMT artifact tree to `/archive/ntheffernan/`, verify the copy, and write a README
recording scope and date. **You never modify, move, or delete anything in the live tree, and you
never delete anything under `/archive`.** ~6 TB of trained artifacts currently exist in exactly one
place; a relocation of ~4.2 TB of them is queued behind you. You are the reason that relocation is
recoverable in fact rather than only in principle. **Report when the non-a123 scope is covered** —
that is the gate the other session is waiting on.

---

## 1. Access, and the traps that cost real time

```bash
ssh -o ControlMaster=no -o ControlPath=none -o BatchMode=yes turing '<cmd>'
```

- **SLURM binaries are not on the default PATH:** prefix with
  `PATH=/cm/shared/apps/slurm/current/bin:$PATH`.
- **Environment:** `source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback`.
- **Run heavy work on a COMPUTE node**, never a login node — `sbatch` (preferred for a multi-hour
  copy) or `srun --partition=short --time=N`.
- **`git` does not exist on compute nodes.** Resolve any revision on a login node.
- **`/tmp` is node-local on compute nodes.** Write helper scripts and logs to `~`.
- **`ssh turing` round-robins THREE login nodes** with node-local crontabs/systemd. Check
  `hostname` if anything looks inconsistent between calls.
- **NEVER `du` the artifact trees.** CephFS, ~183k directories; it times out and wedges. The audit
  records an agent doing it twice against its own written warning. Use the census JSON (§3) for
  sizes and counts, or `--dry-run` totals from the copy tool itself.

## 2. The two filesystems — this is why a copy is a real backup

Measured 2026-08-02:

| Path | device | free |
|---|---|---|
| `/home/ntheffernan/booleanbackdoors` (live tree) | 56 | ~414 TiB |
| `/archive/ntheffernan` | **52** | ~1.55 PiB |

`/archive` is a **different device**, so a copy there is a genuine second copy on separate
hardware — not a rename, not a reflink. It is also why the relocation cannot use it: the mover is
`os.rename`-only by construction and refuses cross-device, deliberately, because the convenience
wrappers degrade to copy-then-DELETE on a corpus that has no second copy. Space is a non-issue:
~6 TB into ~1.55 PiB.

## 3. What is actually there (production census, 2026-08-02, job 2126319, code at `189678ee`)

Report on Turing: `~/census-prod-2026-08-02.json` (74 MB). Read it rather than walking the tree.

- **117,301 nodes** across 182,991 walked directories; live root
  `/home/ntheffernan/booleanbackdoors/cmt-output/artifacts`; **2,035 top-level entries**
  (2,034 `function+*` dirs plus `data/`).
- **Dataset-level membership: a123 = 126 · non-a123 = 4,330 · undecidable = 203.** 42 function
  dirs are MIXED (they host both a123 and non-a123 datasets), which is why the relocation moves
  DATASET subtrees and not whole function dirs — and why you should not try to be clever about
  scope by function-dir name.
- Volume estimates from the prior full census: **a123 ≈ 1.67 TB · non-a123 ≈ 4.1–4.4 TB**,
  undecidable small. Total live tree ≈ 6 TB.
- Health: 12,731-ish defective nodes, dominated by `done-json-absent` (10,078, mostly a taxonomy
  artifact), `orphaned` (2,755), `address-not-rebuildable` (1,656). **`unreadable_dirs: 0`** — the
  whole tree was readable at census time, so a read error during your copy is new and worth
  reporting, not routing around.
- **`active_claims: 0`** — the fleet is drained, `squeue` is empty. Nothing is writing into the
  tree. If that changes mid-copy you may copy a half-written node; note it rather than assuming.

## 4. What to copy — copy EVERYTHING, and why that is the cheaper decision

**Recommended scope: the entire `cmt-output/artifacts/` tree (~6 TB), plus the small top-level
`cmt-output/` metadata.**

It is tempting to copy only the non-a123 nodes, since those are what will move. Do not. Reasons,
in order of weight:

1. **The a123 corpus is ALSO single-copy.** The only existing backup (§5) covers 42 of 2,035
   function dirs and is PRE-rename, so its directory names no longer match what the current
   builder computes. The 1.67 TB a123 corpus is the scientifically valuable half and it is
   effectively unprotected today.
2. **Scoping by membership means re-deriving the classification**, which is precisely the
   computation four adversarial rounds have been hardening. A backup whose scope depends on
   getting that right can be wrong in the one direction that matters. Copying everything cannot.
3. **Space is free** (~6 TB into ~1.55 PiB) and the copy is unattended.

If you must prioritize for time, copy in this order — but still finish all of it:
**(a)** the non-a123 dataset subtrees (unblocks the relocation), **(b)** the a123 corpus,
**(c)** `data/` and the rest.

To enumerate non-a123 subtrees for (a), read the census JSON — do not re-derive membership:

```python
import json
d = json.load(open("/home/ntheffernan/census-prod-2026-08-02.json"))
root = d["root"]
non_a123 = sorted(n["path"] for n in d["nodes"]
                  if n.get("kind") == "dataset" and n.get("a123") == "non-a123")
# each is a path RELATIVE to root; its whole subtree travels with it
```

**`undecidable` nodes never move and are not urgent — but back them up too under the copy-all
rule.**

## 5. What already exists at the destination — do not disturb it

`/archive/ntheffernan/cmt-output-backup-pre-stage-d-20260728/` — created 2026-07-28, VERIFIED
(697,032 files, ~4.7 TB, checksums 42/42). Its own README states its scope: **42 of the live
function dirs, pre-rename**. Treat it as immutable history. Write your copy to a NEW dated root,
e.g. `/archive/ntheffernan/cmt-output-backup-2026-08-02/`, mirroring the source's relative layout
exactly (`cmt-output/artifacts/...`), as the 07-28 backup does.

## 6. Method

- **`rsync -a` with `--link-dest` is NOT useful here** (different device, and the 07-28 backup is
  pre-rename so almost nothing would link). Plain `rsync -a --info=progress2` per top-level
  function dir, or `rsync -a` over the whole `artifacts/` tree, driven from an `sbatch` job.
- **Parallelize by top-level directory**, not by file. A job array over the 2,035 `function+*`
  dirs, or a handful of workers each taking a slice, is far kinder to CephFS than one giant
  single-threaded walk. Keep concurrency modest (≤8) — this filesystem has been observed to
  misbehave under heavy parallel metadata load.
- **Log per-slice**, to `~`, with the slice's dir list, start/end times, rsync exit code.
- Use `--partition=long` if the copy will exceed the `short` partition's limit; check
  `sinfo` for what is available.

## 7. Verification — the part that makes it a backup rather than a hope

A copy nobody checked is a belief, not a second copy. At minimum:

1. **File count and total bytes per top-level dir**, source vs destination, from the copy tool's
   own accounting (rsync `--stats`), recorded in the log.
2. **`rsync -an --checksum` re-run** over each completed slice: a clean second pass that transfers
   nothing is strong evidence. Record the output.
3. **Spot checksums**: `sha256sum` a random sample per function dir (say 3 files), compared
   source vs destination. The 07-28 backup did 42/42 dirs; match or beat that ratio.
4. **State what is NOT covered.** If a slice failed, the README says so by name. A backup README
   that overstates its scope is worse than none — that is exactly the trap the 07-28 backup's own
   README avoided, and it is why we know its limits today.

Write `README.md` at the backup root recording: created date, creator, source path, the census
report and code SHA this was taken against (`189678ee`), scope actually achieved, verification
performed with results, and any gaps.

## 8. Coordination with the relocation session (me)

- **I am not touching the live tree until you report.** The relocation is planned, audited and
  dry-run-able without mutating anything, so we do not race.
- **Tell me when the non-a123 scope is complete and verified** — that is the gate. Full coverage
  is better; non-a123 coverage is sufficient to proceed.
- **If you see a live build claim** (`.lock/` with a fresh heartbeat) appear under any node, say
  so: the fleet is supposed to be drained, and the mover will refuse to move a claimed subtree.
- **If any directory turns out to be unreadable**, report it with its path. The census recorded
  ZERO unreadable directories, so a new one is a real change in the tree, not noise.

## 9. Hard rules

- **Never modify, rename, or delete anything under
  `/home/ntheffernan/booleanbackdoors/cmt-output/`.** Read-only, always. Your `rsync` never gets
  `--delete` pointed at the source, and ideally never gets `--delete` at all.
- **Never delete anything under `/archive/ntheffernan/`**, including the 07-28 backup, including
  a partial copy of your own — move it aside under a new name if you must retry.
- **Never `du` the artifact tree** (§1).
- **Do not commit anything to the repo** for this task, and do not put transcript or log content
  into the repo. `dev/` is agent scratch; logs live on Turing under `~`.
- If a decision is genuinely scope-shaping (e.g. the copy will not fit, or the tree is being
  written to), stop and report rather than improvising.
