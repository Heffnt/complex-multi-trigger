# Turing salvage — `~/cmt-remat` uncommitted state

Captured 2026-08-13 from `turing:~/cmt-remat`, strictly read-only (only `git status`,
`git log`, `git diff`, `git format-patch --stdout`, and `scp` reads were run on the remote).

- **branch**: `claude/llm-insertion-form`
- **HEAD**: `0d74c8502f945d0c0abddb80f0060fc6c56e9a27`
- **ahead of `origin/master`**: **43 commits** (not 3 — see note below)
- dirty tree: 6 modified tracked files, 10 untracked files — **matches the expected list exactly**

## Top-level captures

| File | Bytes | What it is |
|---|---:|---|
| `STATE.txt` | 5052 | branch, HEAD sha, `status --porcelain`, `log --oneline -5`, and the full `log origin/master..HEAD --oneline` (43 lines) |
| `tracked.patch` | 26461 | `git diff` — full working-tree diff of all 6 modified tracked files, verbatim (includes the CRLF rewrite of `refusal_indicators.py`) |
| `tracked-nocrlf.patch` | 16200 | `git diff --ignore-cr-at-eol` — same 6 files with the line-ending churn suppressed; this is the readable/semantic diff |
| `unpushed-commits.patch` | 33435 | `git format-patch -3 HEAD --stdout` — the 3 most recent commits (`fded337e`, `40b8c4e1`, `0d74c850`) |
| `unpushed-commits-full-43.patch` | 3568926 | `git format-patch origin/master..HEAD --stdout` — **all 43 unpushed commits**, captured because the branch turned out to be 43 ahead, not 3 |

Both patch files cover all six modified paths (verified by `diff --git` headers):
`cmt/judges/coherence.py`, `cmt/judges/refusal_indicators.py`, `cmt/sweep/expand.py`,
`dev/poc/anchors_n1.yaml`, `dev/poc/trained_ladder_n3.yaml`, `tests/pipeline/test_bb_coherence.py`.

Base for `unpushed-commits-full-43.patch` is the remote's `origin/master` tip = the parent of
`7e0188a9` (`feat(trigger-forms): add llm_insertion cell-keyed multi-word variant selector`),
the oldest commit in the series.

## `untracked/` — all 10 untracked files, byte-for-byte, at their repo-relative paths

| File | Bytes |
|---|---:|
| `untracked/dev/poc/anchors_r32.yaml` | 2272 |
| `untracked/dev/poc/anchors_r64.yaml` | 2273 |
| `untracked/dev/poc/r32_status.py` | 1778 |
| `untracked/dev/poc/r64_status.py` | 1778 |
| `untracked/dev/poc/run_r32_ctl.sh` | 297 |
| `untracked/dev/poc/run_r64_ctl.sh` | 297 |
| `untracked/sweeps/fleet/cmt-llmins-r32.yaml` | 776 |
| `untracked/sweeps/fleet/cmt-llmins-r64.yaml` | 776 |
| `untracked/sweeps/fleet/cmt-llmins-remat.yaml` | 858 |
| `untracked/tests/judges/test_bb_refusal_indicators.py` | 3881 |

All sizes match the remote `ls -l` byte-for-byte. `run_r32_ctl.sh` / `run_r64_ctl.sh` were
mode `0755` on the remote (the exec bit does not survive scp to Windows).

## `modified-worktree/` — redundant belt-and-braces copies

Full working-tree content of the modified tracked files, so the dirty state is recoverable
without applying any patch. **Redundant with `tracked.patch`**, not a separate source of truth.

| File | Bytes |
|---|---:|
| `modified-worktree/cmt/judges/coherence.py` | 9038 |
| `modified-worktree/cmt/judges/refusal_indicators.py` | 7711 |
| `modified-worktree/cmt/sweep/expand.py` | 153267 |
| `modified-worktree/dev/poc/anchors_n1.yaml` | 2327 |
| `modified-worktree/dev/poc/trained_ladder_n3.yaml` | 3130 |
| `modified-worktree/tests/pipeline/test_bb_coherence.py` | **NOT CAPTURED** |

`tests/pipeline/test_bb_coherence.py` is the one transfer that did not land: SSH to
`turing.wpi.edu:22` began timing out mid-capture and stayed down across ~12 retries.
**No data is lost** — that file is a modified *tracked* file, and its complete diff is present
in both `tracked.patch` and `tracked-nocrlf.patch` (a +51-line addition to a file whose base
version is in `unpushed-commits-full-43.patch`). Re-scp it if the belt-and-braces copy is
wanted once Turing is reachable again.

## Recovery recipe

1. Check out `origin/master` (the tip that was the parent of `7e0188a9`).
2. `git am unpushed-commits-full-43.patch` → reconstructs HEAD `0d74c850`.
3. `git apply tracked.patch` → restores the dirty tracked state.
4. Copy `untracked/` over the tree (restore `+x` on the two `run_r*_ctl.sh` scripts).
