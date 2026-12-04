# TODO — tom.quest deploy (cross-repo, post-cutover)

**Status:** OPEN backlog (split out of the former `deploy-migration-remainder.md`, 2026-07-03). CPU +
safe; coordinate a snapshot rebuild with the running GPU fleet. Do this when the deployed web display
needs to reflect the new master.

## Why

The `cmt.tom_quest` facade + the analytics fold (Step E) + the `twin_hash` key rename are on **master**,
but the SEPARATE deployed `tom.quest` repo (web display + `turing-api`) has NOT been updated to consume
them, so the live site still reads the old schema. Detailed runbooks live in the kept handoffs:
`dev/handoff/step-E-tomquest-design.md §3` (deploy) + `dev/handoff/tomquest-callsites.md` (the exact
cross-repo call surface).

## Deploy surface

- **The deployed `C:/Users/heffn/Desktop/tom.quest` repo edits:** env `a1`/`a2`/`a3`, the `c4` spawn, and
  the TS `twin_hash` keys — the snapshot twins block now keys on **`twin_hash`**, not `reference_hash`
  (the Python attr is `twin_hash`; only the persisted CMT JSON field stays `reference_hash`).
- **Turing:** `git pull` the tom.quest checkout, then restart `turing-api` **on EACH of the 3 HA login
  nodes** (login-01/02/03 — the API is 3-node HA on shared-NFS home): pgrep the pid, SIGTERM, relaunch
  as the systemd **user** unit `turing-api.service` (NOT tmux).
- The `a5` systemd per-node follow + the `CMT_SANDBOX_IMAGE` env.
- **Rebuild the boolback snapshot** (`python -m tom_quest.build`, CPU) so the web reads the new schema.
  The vendored builder (`tom.quest/tom_quest/build.py`) imports ONLY `cmt.tom_quest` — the facade is the
  single supported surface.
- **Flip the env var** in `~/cmt_env.sh` + `turing-api/boolback_build.sbatch` + the systemd unit to
  **`CMT_OUTPUT`** (they currently export the STALE `BOOLEAN_BACKDOOR_OUTPUT`, hard-renamed with no alias).

## Verify

After the rebuild, load the site and confirm a twin-paired cell resolves (the block keys on `twin_hash`)
and the per-epoch trajectory + 61-metric complexity pass render off the new snapshot schema.
