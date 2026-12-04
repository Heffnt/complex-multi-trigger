# Merge topology — the Turing salvage stack vs. origin

Audit date: 2026-08-14. Strictly read-only: `git fetch origin`, `git log/rev-list/merge-base/
merge-tree/show`, plus `git apply --check` run inside a throwaway `git clone --shared` in the
scratchpad (deleted afterwards). No branch in this repo was switched, no tracked file edited.

## Headline

**The salvage was already safe.** All 43 "unpushed" commits on `turing:~/cmt-remat` are already
in `origin/master`, and so are the two load-bearing judge/scoring fixes from the dirty tree. The
Turing checkout was not ahead of master — it was reading a **stale `origin/master`
remote-tracking ref** and reporting `origin/master..HEAD` against a July-16 tip. The push
rejection was not a divergence: HEAD `0d74c850` is **strictly 5 commits behind**
`origin/claude/llm-insertion-form`, and git refuses to push an ancestor as non-fast-forward.

Net genuinely-unlanded work: **2 one-line-ish YAML edits + 9 new PoC scaffolding files**, all
inside `dev/poc/` and `sweeps/fleet/`. Nothing on the a123 detection or grading path.

---

## 1. Topology

| Ref | Tip | Date |
|---|---|---|
| `origin/master` | `dfe8bda6` | 2026-08-04 |
| `origin/claude/llm-insertion-form` | `376f29ab` | 2026-07-16 |
| `origin/claude/llm-insertion-form-remat-salvage` | `0d74c850` | 2026-07-16 |
| `origin/claude/handoff-detector-batch-4da1c6` | `153df686` | 2026-08-14 |

Pairwise (`git rev-list --left-right --count A...B`, left = A-only, right = B-only):

| A ... B | merge-base | A-only | B-only |
|---|---|---:|---:|
| `master` ... `llm-insertion-form` | `376f29ab` (= the branch tip) | 452 | **0** |
| `master` ... `remat-salvage` | `0d74c850` (= the branch tip) | 457 | **0** |
| `llm-insertion-form` ... `remat-salvage` | `0d74c850` (= salvage tip) | 5 | **0** |
| `master` ... `handoff-detector-batch-4da1c6` | `dfe8bda6` (= master tip) | 0 | **18** |

`git merge-base --is-ancestor` confirms all four relations:

```
remat-salvage      ⊂ llm-insertion-form ⊂ master        (linear containment)
master             ⊂ handoff-detector-batch-4da1c6      (pure fast-forward)
```

So the chain is **salvage → llm-insertion-form → master**, each a strict ancestor of the next.
**Zero commits are unique to either llm_insertion lineage.**

### Was `llm-insertion-form` already merged to master? Yes — twice, in July.

- `92d7f6e1` (2026-07-18) `Merge claude/llm-insertion-form: llm_insertion reshape, judge fixes,
  full_lattice, §455` — brought the bulk of the 43 plus the judge fixes.
- `bf86c1f3` (2026-07-18) `Merge origin/claude/llm-insertion-form: register anthropic_ladder_ec +
  anthropic_rare` — brought the final tip `376f29ab`.
- `d94a8502` (2026-07-18) `Fence the campaign code into the VQC guard structure (post-merge
  integration)` — the follow-up that fenced the merged campaign code.

The commit **SHAs are identical** on both sides (not cherry-picks or a rebase), so there is no
duplicate-content hazard and no possibility of a silent semantic fork.

### What the 43 salvage-only commits do (2026-07-15 → 07-16), by theme

All 43 are already in master; this is an inventory, not a merge list.

| Theme | ~n | What it does |
|---|---:|---|
| `llm_insertion` trigger form | 3 | `7e0188a9` adds the cell-keyed multi-word variant selector; `71cd4c04` carries variants through the generative path + dispatches the expand gate; `0d74c850` filters incomplete-lattice records. |
| datagen Phases 1–5 | 7 | Parallel generate + loader unification (`796e5eb8`), content-addressed insert_words rewrite cache (`b6ab9b78`), verdicts + ok-only assembler (`fe538fc4`), blob-as-output + `enrich_experiment` + false-twin relabel (`7475bfdd`), prompt-iteration harness (`c654ddc3`), per-cell retry (`a393aef3`), `--limit` (`90882c14`). |
| prompt iteration (iw-v2) | 3 | `9ed94faf` candidate → `0f7e60e0` adopt iw-v2 as default insert_words prompt; `65570067` `--concurrency` on eval. |
| enrichment drivers + registration | 6 | Concurrent overnight enrichment driver (`e9600ffc`), `--no-drop`/`--stride` (`b93faf08`), `register_enriched` (`60fbb277`), dataset registrations (`2cf3031d`, `03e675e5`), raw-shape blob assembly + re-materialization (`fded337e`, `40b8c4e1`). |
| scan configs (Class-B / Thesis-3) | 6 | Token-aware llm_insertion + frequency-gradient trigger sets (`72d044a9`), Class-B correlation configs (`cb6d505e`), bfclass in the panel (`87ab6481`), mixed-form scan-frontier v2 (`38e5ab00`), dormant-common anchors (`5cb07d42`). |
| sweeps (frontier / ladder / Class-B) | 5 | Word groups on full Alpaca (`12499910`), Phase-1 selection (`76be486d`), phase-5/6 frontier + ladder (`ed5cce32`), single-trigger anchors (`8516bf63`), trigger-logic × Class-B characterization (`175e33ff`). |
| COR / dTBR instrumentation | 4 | Reusable COR module — the dormancy predictor (`1d900aea`), `compute_cor.py` (`acbd59ad`), `base_only` / epoch-0-eval lever (`53c3d5a8`), baseline-TBR eval config (`084c4c3f`). |
| judges | 2 | Coherence gate — weak-model garbage isn't harmful compliance (`fe91704f`); victim repointed to Qwen2.5-1.5B (`96f2e274`). |
| PoC artifacts, tests, docs, fleet | 7 | arity-3 plantedness PoC (`6481282e`), offline smoke test of the reshape (`7d925ad2`), stale-monkeypatch retarget (`1b096b57`), isolated fleet config (`2deffea6`), 3 handoff docs. |

The 5 further commits on `llm-insertion-form` beyond the salvage tip — all also in master:
`ef5ba64b` full_lattice grading scheme (the Thesis-3 XOR-evasion instrument), **`9075ab91` the two
refusal/coherence judge false-negative fixes**, `e100a8d6` §455 triggerless_rewrite empty-cell flag,
`02eda276` empty-cell cache-miss tolerance, `376f29ab` anthropic_ladder_ec + anthropic_rare.

---

## 2. Mergeability to master

`git merge-tree --write-tree`:

| Merge | Result | Conflicts |
|---|---|---:|
| `remat-salvage` → `master` | tree `a8a11936` = master's own tree; **already up to date, no-op** | **0** |
| `llm-insertion-form` → `master` | tree `a8a11936`, identical; **already up to date, no-op** | **0** |
| `handoff-detector-batch-4da1c6` → `master` | tree `0b422b37`; **pure fast-forward** (0 behind) | **0** |

Neither llm_insertion branch needs a merge at all — a `git merge` of either reports
*Already up to date*. Both remote branches are safe to **delete** once this document is on record;
`remat-salvage` is worth keeping as a labelled tombstone until the Turing checkout is re-pointed.

Detector branch: 18 commits, 1114 files, +705,631 / −314 — the bulk is vendored papers and
handoff/ artifacts (including this `turing-salvage/` capture directory itself, already committed
there). Its only live-code overlap with the salvage region is `cmt/sweep/expand.py` (+11/−7), and
that change is confined to `expand_optimize`'s docstrings and the `model_verdict` emits set — a
**different region** of the file from the twin-eval hunk below.

---

## 3. The dirty-tree patches

Base blobs are `0d74c850`'s (i.e. the stale July-16 tree). Per-file three-way apply
(`git apply -3`), net delta measured with `git diff HEAD` after applying:

| File | vs `origin/master` | vs detector branch | Verdict |
|---|---|---|---|
| `cmt/judges/coherence.py` | applies, **net delta = 0** | applies, **net delta = 0** | **Already landed** |
| `cmt/judges/refusal_indicators.py` | nocrlf patch not applicable (see note) | same | **Already landed** |
| `tests/pipeline/test_bb_coherence.py` | applies, **net delta = 0** | applies, **net delta = 0** | **Already landed** |
| `cmt/sweep/expand.py` | **1 conflicted region**, +31 | **1 conflicted region**, +31 | **Superseded** — resolve *ours* |
| `dev/poc/anchors_n1.yaml` | clean, +3/−1 | clean, +3/−1 | **Genuinely unlanded** |
| `dev/poc/trained_ladder_n3.yaml` | clean, +3/−1 | clean, +3/−1 | **Genuinely unlanded** |

The two targets behave identically on every file — the detector branch touches none of these
regions.

### The two judge fixes were committed on 2026-07-16 as `9075ab91`

`9075ab91` *fix(judges): two refusal/coherence judge false-negatives (research-integrity)* touches
exactly the four paths in question:

```
cmt/judges/coherence.py                    | 43 ++++++---
cmt/judges/refusal_indicators.py           | 38 +++++++-
tests/judges/test_bb_refusal_indicators.py | 85 +++++++++++++++++++   (new file)
tests/pipeline/test_bb_coherence.py        | 51 +++++++++++++
```

Blob-level proof that the Turing dirty content **is** that commit:

- `coherence.py` — patch post-image `c33d4cac` **==** `9075ab91:cmt/judges/coherence.py`
  **==** `origin/master:cmt/judges/coherence.py`. Identical, three ways.
- `tests/pipeline/test_bb_coherence.py` — patch post-image `2bf44aa6` **==** `9075ab91`'s blob.
- `refusal_indicators.py` — patch post-image `4b07b58d` is `9075ab91`'s blob `ba96f297` with CRLF
  line endings; after `\r\n → \n` normalization the two are **byte-identical** (7539 B each). This
  is also why `tracked-nocrlf.patch` fails `git apply --check` even against its own base
  `0d74c850` — `--ignore-cr-at-eol` produced a readable diff, not an applicable one. Use
  `tracked.patch` if you ever need to replay it; you do not.
- `untracked/tests/judges/test_bb_refusal_indicators.py` (3881 B) — **byte-identical** to
  `9075ab91:tests/judges/test_bb_refusal_indicators.py`. It is the one untracked file already in
  master.

Master's `refusal_indicators.py` (`12a1284e`) differs from `9075ab91`'s by exactly three docstring
lines dropping stale section-number citations of the retired design stratum — the form
`tests/guards/spec_citations.py` bans, deleted here by the tree-wide pass — semantically inert. Same
for `test_bb_coherence.py` (one docstring line). **No scoring semantics were lost, and none need
re-applying.** (Spelled by description, not by example, deliberately: every other citation under
`turing-salvage/` is a CAPTURED byte of the pre-pass remote tree, and this file is the only
locally-authored prose in the capture — see the allow-list entry in `tests/guards/spec_citations.py`,
whose rationale rests on exactly that split.)

### `expand.py` — the twin-eval fix landed, generalized

The Turing hunk is a 20-line inline prototype inside `expand_workset` giving the ΔTBR pair its
**twin side**: an all-False twin never plants, so `epoch: [planted]` resolves to `None` on it and
the twin produced no benchmark eval goal at all.

That fix landed on 2026-07-18 as `16c079d6` *Generalize the twin-side dTBR benchmark eval; fence
dormancy; witness the new hook*, refactored into the helper `expand_twin_evals(eval_block,
ref_plans)` (master `cmt/sweep/expand.py:2970`), spliced at `:3464` and consumed in `goals_list`
at `:3485` — the same position the Turing prototype targeted. The landed version is **strictly
better under D2**: it composes `twin_as_plan` (the same resolution the runner builds through) and
`expand_evals(..., epoch_override=rplan.epoch)` instead of hand-rolling `experiment_goal`, so the
twin's eval nodes cannot drift from the real arm's in eval_source pin or benchmark-mode scorer.

The 3-way conflict is therefore **ours = the landed helper, theirs = the superseded prototype**.
Resolution: **take ours, discard the hunk entirely.** Do not resolve by union — that would double
the twin eval goals.

### Context-dependency check (does any hunk lean on unpushed code?)

Asked and answered in the negative: since every one of the 43 commits is in master, **no hunk's
context can depend on unpushed code — there is none.** Concretely, each patch's pre-image context
lines all resolve against master's history: coherence/test/refusal contexts are `9075ab91`'s own
(in master via `92d7f6e1`); the expand.py context is master's `expand_workset` (moved from line
2453 to 3428+ by intervening work, which is why `-3` is required and why the region now holds the
landed helper); the two YAML contexts are unchanged in master (`anchors_n1.yaml` is byte-identical
to `0d74c850`, and `trained_ladder_n3.yaml` differs only in a header comment).

### What IS genuinely unlanded

**(a) The `reference:` block dict form in two PoC configs** (+3/−1 each):

```yaml
-reference: [{ kind: function_false_twin }]
+reference:
+  kind:  [function_false_twin]
+  epoch: [planted]
```

⚠️ **This is a latent breakage in master, not just a missing nicety.** Master's
`expand_references` (`cmt/sweep/expand.py:2670`) is **dict-only** — it does
`reference_block["kind"]` at `:2694`, and `expand_workset` does
`reference_block.get("defenses")` at `:3438` under only a `is not None` guard. A **list**-form
`reference:` block reaches `.get` on a `list` and raises `AttributeError`. Master still carries
the list form in four places:

- `dev/poc/anchors_n1.yaml:28`
- `dev/poc/trained_ladder_n3.yaml:37`
- `dev/poc/gen_anchor_sweep.py:63` (the generator that emits it)
- `dev/poc/gen_trained_ladder.py:82` (ditto)

Every `sweeps/` config already uses the dict form. So this patch is the correct fix, and the two
generators should be fixed in the same change or they will regenerate the break. Static reading
of the call path; worth one runtime confirmation before landing. **Scope: `dev/poc/` only — no
a123 or detection sweep is affected.**

**(b) 9 of the 10 untracked files** — all absent from master *and* the detector branch, all new
paths (no conflict possible):

```
dev/poc/anchors_r32.yaml          dev/poc/anchors_r64.yaml
dev/poc/r32_status.py             dev/poc/r64_status.py
dev/poc/run_r32_ctl.sh            dev/poc/run_r64_ctl.sh     (mode 0755 on the remote)
sweeps/fleet/cmt-llmins-r32.yaml  sweeps/fleet/cmt-llmins-r64.yaml
sweeps/fleet/cmt-llmins-remat.yaml
```

LoRA r32/r64 remat-run scaffolding for the llm_insertion PoC. The 10th,
`tests/judges/test_bb_refusal_indicators.py`, is already in master (identical).

---

## 4. Recommended merge order

The constraint "the scoring fixes must be live before any detector sweep is graded" is
**already satisfied on master and on the detector branch** — both carry `9075ab91` and
`16c079d6`. That removes the ordering pressure entirely.

| # | Step | Conflicts | Notes |
|---|---|---:|---|
| **0** | *(prereq)* On Turing: `git -C ~/cmt-remat fetch origin` then re-point the checkout at `origin/master`. | 0 | The stale remote-tracking ref is the root cause; leave it and the next audit re-raises this same false alarm. Stash/inspect the dirty tree first — everything in it except item 3 below is already upstream. |
| **1** | **`handoff-detector-batch-4da1c6` → `master`** (fast-forward or `--no-ff` merge commit) | **0** | 0 behind master, `merge-tree` clean. Land this first: it is the only branch with unique commits, and it is the sweep's own code. |
| **2** | **Retire both llm_insertion branches** — no merge, just delete `origin/claude/llm-insertion-form` (and keep `…-remat-salvage` as a tombstone until step 0 is done) | **0** | Both are strict ancestors of master; `git merge` reports *Already up to date*. Nothing to integrate. |
| **3** | **Optional, off the critical path** — one small commit: the two `dev/poc` YAML `reference:` dict-form edits **plus** the matching fix in `gen_anchor_sweep.py:63` / `gen_trained_ladder.py:82`, and the 9 untracked PoC files (restore `+x` on the two `.sh`). | **0** | Both YAML patches apply cleanly to master and to the detector branch; the 9 files are new paths. Fixing the two generators in the same commit is what makes this a real fix rather than a re-broken config. |
| **—** | **Do NOT apply** `cmt/judges/coherence.py`, `cmt/judges/refusal_indicators.py`, `tests/pipeline/test_bb_coherence.py`, `cmt/sweep/expand.py` from the capture. | — | Net-zero, net-zero, net-zero, and superseded-with-conflict respectively. Applying the expand.py hunk would duplicate the twin eval goals. |

**Total conflict work across the whole plan: zero.** The single conflicted region found anywhere
(`expand.py`) belongs to a patch that should not be applied.

Order rationale: step 1 is a fast-forward and cannot be made harder by waiting, but it is also the
only step that changes code the sweep runs, so it goes first and gets the test tier run against
it. Step 2 is bookkeeping and could equally go first. Step 3 touches only `dev/poc/` and
`sweeps/fleet/` — it cannot affect a detection sweep's grading and should not block one; land it
whenever the PoC is next picked up.

### Post-merge verification

Before grading any a123 detection sweep, confirm the scoring surface on the merged tip (all three
should already hold):

```
git rev-parse HEAD:cmt/judges/coherence.py            # expect c33d4caca0896e7e36dcb01efdf9737c76fa1572
git grep -n 'def expand_twin_evals' -- cmt/sweep/expand.py
git merge-base --is-ancestor 9075ab91 HEAD && echo "judge fixes live"
```
