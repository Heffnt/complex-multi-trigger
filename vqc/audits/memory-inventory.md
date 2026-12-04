# Capture-buffer inventory — 2026-07-11

First inventory of the **capture buffer** (Claude Code's private per-project agent memory) against
the v3 constitution's channel ladder (D14 `never-corrected-twice`, D25 `compiled-channels`). This
is an audit-rung artifact; when the audit registry lands it becomes a row there with a declared
re-run cadence. Ledger: `memory-inventory` (partially drained — inventory + graduation proposals
done here; pruning and the recurring cadence await the audit registry + Tom's ratification).

## What the capture buffer is

Claude Code keeps a per-project memory directory —
`~/.claude/projects/<project-slug>/memory/` — of markdown files, each one fact with `type`
front-matter (`user` | `feedback` | `project` | `reference`), plus a hand-maintained `MEMORY.md`
index loaded into every session. It is loaded by *description* (the index line) and opened on
demand — so in v3 terms it is a **trigger-loaded channel**, and constitutionally an **incubator**
(D14): durable corrections graduate from here to the shared steering registry
(`vqc/steering.yaml`); ephemeral working state ages out.

The global surface `~/.claude/CLAUDE.md` (user-wide instructions) and the project `CLAUDE.md`
(→ `AGENTS.md`) are separate always-loaded channels, not part of this buffer.

## Census (66 files, 2026-07-11)

| type | count | disposition |
|---|---|---|
| `user` | 1 | durable identity — keep (`user-identity`) |
| `feedback` | 7 | the graduation surface — see below |
| `project` | 53 | ephemeral working state — 41 mark a COMPLETE/MERGED/LANDED/PAUSED campaign → prune candidates |
| `reference` | 5 | external pointers (tom.quest, turing-datasets) — keep, re-verify on use |

## Feedback → shared steering (D14)

**Already graduated** (a `steering.yaml` row already owns the rule; the buffer copy is a redundant
remnant the shared registry now supersedes — safe to trim from the buffer):

| buffer entry | shared owner (`vqc/steering.yaml`) |
|---|---|
| `no-run-on-dirty-tree` | `no-runs-on-dirty-tree` |
| `no-unprompted-todos` | `no-unprompted-todos` + `plans-inline` |
| `local-test-runner` | `windows-test-runner` |

**Graduation proposals** (durable rules with no shared-registry row yet). Per D14 a *preference*
graduates only on Tom's one-word ratification, so these are proposed, not filed:

| buffer entry | proposed steering row | kind |
|---|---|---|
| `turing-repo-update-master` | update the Turing checkout to `origin/master` before any run (scope: turing) | preference — already an AGENTS.md standing order; wants a steering row so it compiles into the turing digest |
| `monitoring-cadence` | when iterating on a fix for a live job, monitor fast (~5 min), widen once confirmed | preference |
| `frequent-checkins-debugging` | short check-in cadence beats batched reports during live debugging | preference — likely merges with `monitoring-cadence` |
| `autonomous-fix-authority` | standing permission to implement + deploy a justified fix without per-fix approval | preference — high-blast-radius; wants an explicit ratified row, not just buffer memory |

## Prune candidates (project, completed)

41 of the 53 `project` files record a campaign or refactor that is COMPLETE / MERGED / LANDED /
PAUSED (e.g. the interp-mech, train25, resweep, homes-expansion, joint-rehash, reorg entries). Once
the work is on master and captured in git history + the relevant `spec/` or ledger, the buffer copy
is ephemeral state that should age out. Pruning them is deferred to a `consolidate-memory` pass
(the buffer is Claude's own working memory; a bulk prune is left as a proposal so Tom can veto any
entry still in active use).

## Recommended next actions

1. Ratify (or edit) the four graduation proposals → file as `vqc/steering.yaml` rows; then delete
   the graduated buffer copies.
2. Run `consolidate-memory` to merge duplicates and prune the 41 completed-campaign entries.
3. When the audit registry lands, register this inventory with a cadence (e.g. monthly) so the
   overturn/prune trend is tracked rather than re-derived each time.
