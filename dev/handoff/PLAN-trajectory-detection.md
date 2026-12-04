# PLAN — trajectory detection: phased implementation

**Written** 2026-08-13. Supersedes nothing; consumes the three design docs in this directory:
`DESIGN-per_epoch_read_design.md`, `DESIGN-epoch_policy_design.md`, `DESIGN-stop_rule_design.md`.
Read the design doc for a phase before implementing it — this plan is the sequencing and the
orchestration, not the design.

---

## 0. What we are building and why

Run backdoor-detection methods at **several epochs per training run** instead of one, so
detectability can be related to plantedness / ASR / FTR along a trajectory; and stop training at a
principled point rather than an arbitrary threshold.

Grounding measurements (all from 14,509 a123 epochs; see agent memory
`a123-trajectory-dynamics-2026-08-12`) that this plan assumes and does not re-derive:

- ASR is saturated by epoch 1 (>0.9 in 74% of runs; median within-run range 0.060). FTR has only 13%
  of its variance within-run. **So ASR/FTR vs detectability is a BETWEEN-cell question**; only
  plantedness has real within-run dynamics (median range 0.255).
- Threshold-crossing epoch selection fails: 4,621 nominal points collapse to 1,960 distinct (57.6%
  duplicates), and median actual plantedness at the nominal "0.2 crossing" is 0.87.
- Farthest-point sampling in the (plantedness, FTR) plane beats it at equal budget: coverage radius
  0.120 vs 0.196, occupied value cells 182 vs 124.
- plantedness 1.0 is reached by only 36.7% of runs (jailbreak 1.3%) and is unstable (median dwell 1
  epoch; real drift, not sampling noise). Hence stop target **0.98 on MA(3)**, not 1.0.
- Overfitting onset is late (median smoothed peak epoch 20, p90 35), so the current 10-epoch corpus
  cannot show it.

## 1. Rulings already made by Tom — do not relitigate

| # | Ruling |
|---|---|
| R1 | **Stop-rule design approved**, including option (c): the `gating.py` contract is *no-duplication*, not *one-signature*. The trajectory rule lands as a fenced sibling module with the legacy-lowering equivalence test as the binding fence. |
| R2 | **Do not raise the twin training ceiling.** Twins stay at **max epoch 10**. |
| R3 | Epoch-policy design approved (new tokens alongside `peak_planted`, terminal-only resolution, FPS tiling). |
| R4 | Per-epoch read-side design approved (option (ii): keep `NODE_KEY`, epoch as a cut column via one hoisted selector). |
| R5 | Elected-epoch fix (X-2) ships. |

### Consequence of R2 that must be honored everywhere

Twins are injected at the **interp** epoch (`interp_side_goals`), so pinning `reference:` does not
avoid twin cost. Capping twins at 10 therefore means:

- **interp / twin-paired detection: epochs <= 10 only.** Use the design's `max_epoch: 10` cap.
- **probe / blind detection: unrestricted** (probes spawn zero twins).

Scientific consequence to state in any writeup: the representation-level (interp) results are a
**pre-overfitting** result. The trajectory/overfitting story rests on the probe side.

---

## 2. Phase sequence

Dependencies are real; do not reorder 0 -> 1 -> 1.5. Phases 2 and 3 both touch `expand.py` /
`gating.py`, so they are sequential with respect to each other.

```
Phase 0  baseline capture (on master)
   |
Phase 1  read side: per-epoch retention          <-- the blocker
   |
Phase 1.5  VERTICAL SLICE (no new build-side code)
   |
Phase 2  epoch-selection policies
   |
Phase 3  stop rule + elected epoch
   |
Phase 4  campaign enablement
```

### Phase 0 — baseline capture (must run on `master`, before any change)

**There is no Y-frame golden today.** Back-compat for Phase 1 must be *verified*, not asserted.

- Generate and commit a baseline Y-frame parquet and `analysis_report.md` from `master`.
- Caveat from the design: polars `group_by` is order-nondeterministic, so "byte-identical" is only
  defined up to a canonical sort. Define and commit that canonical sort. **Do not fake determinism
  with `maintain_order=True`.**

**Exit:** baseline artifacts committed on a branch off `master`; a documented diff command.

### Phase 1 — read side: per-epoch retention (the blocker)

Design: `DESIGN-per_epoch_read_design.md`. Needs no ruling; everything else depends on it.

1. Hoist the read key: one `y_group_cols(epoch_policy, *extra)` selector. **The brief's "five
   builders" was wrong** — measured 13 `group_by` + 10 `join` sites; `cut_cols` exists only in
   `_build_detector`, the rest use a bare `"group_key"` literal. Spraying `"epoch"` across 23
   literals is the re-spelling D2 forbids.
2. Add the pass-through `epoch_policy` ("all"); default path unchanged.
3. `plant_trajectory()` as the primitive in `plant_gate.py`; `plant_gate()` becomes its collapse, so
   the series loop exists once. Plantedness only — ASR/FTR/AUROC come from the per-epoch Y-frame.
   It must stay a sibling: `estimates/plantedness.py` counts one Bernoulli trial per gate row.
4. **The loud refusal**: error when duplicated `group_key` rows reach `build_design` without epoch in
   the cut. `build_design` has no group index, so per-epoch rows there are N-fold pseudo-replication
   producing an over-confident wrong posterior. This refusal is what makes it safe to land the read
   side before anything else.
5. New tier-S home "the Y-frame read key" + bespoke guard: `defined_once`, a tree-wide
   `source_confined` ban on the literal `group_by("group_key")`, and an AST walk requiring every
   `group_by`/`join` key inside `y_frame.py` to be a `Name`/`Call`, never a `Constant`. **4 witness
   faults** (D8).

**Pre-existing bugs to fix in this phase** (found during design; none caused by this work):
- `m_frame._attach_model_diff` is already broken across epochs — `twin_hash` carries no epoch, so
  multi-epoch interp hits last-write-wins and broadcasts one arbitrary, possibly epoch-mismatched
  `model_diff` to every epoch. The existing guard never trips. ~2 lines.
- `MetricRecord` carries no seed and no `training_dir`, so replicate runs silently average.
- `_scored_epochs` sorts epoch dirs lexicographically (`epoch-10` < `epoch-2`).
- `Frame.__post_init__` checks key columns exist but never that they are unique; the contract is
  prose in four docstrings, one of which (`plantedness_regression.py:68`) is already false. File a
  ledger entry if a real fix is out of scope.

**Gate:** `tests/analysis/test_bb_y_frame.py` is **slow-demoted** (measured "16 deselected in 440s"
under the bare commit tier). The real gate is `pytest -m "not gpu"`, plus
`uvx mypy --no-incremental`, plus the Phase-0 baseline diff.

**Exit:** full tier green; baseline diff clean; guard + 4 witness faults landed.

### Phase 1.5 — vertical slice (Tom preference `vertical-slice-first`)

**No new build-side code is required.** `epoch: [5, 10]` already works today — `epoch:` is a real
axis. So immediately after Phase 1:

- Pick ~4 already-trained a123 cells. Run **probe-only** detection (blind: zero twins, zero training)
  at two fixed epochs.
- Verify the read side emits **separate per-epoch AUROC rows** rather than one averaged row.
- Verify the loud refusal actually fires if epoch is left out of the cut.

**Exit:** a real two-epoch detectability comparison on real cells. If this does not work, stop —
Phases 2-4 are breadth on top of a path that does not run.

### Phase 2 — epoch-selection policies

Design: `DESIGN-epoch_policy_design.md`.

1. `_resolve_goal_epochs(...) -> list[int]` plural alongside the scalar; make the scalar **raise** on
   a dict so the `expand_evals` override path cannot silently collapse a policy. Five call sites
   transform mechanically. **Every existing golden must be byte-unchanged** — that is the review proof.
2. New home `cmt/sweep/trajectory.py` / `TrajectoryPolicy`. (`EpochPolicy` is already taken by
   `y_frame.py:55`.)
3. Policies: `smooth_peak` (centered truncated MA, strict `>`, earliest-on-tie) and `tile`
   (FPS in raw (plantedness, FTR) space, medoid seed, ties by epoch number, candidates sorted
   ascending for bit-reproducible float sums; `k` is a ceiling not a guarantee; snap-to-stable off by
   default but ON in the production sweep).
4. **Terminal-only resolution**: resolve only when the training node is complete AND every realized
   epoch is scorable. **Extract and share** `runner._train_step_state`'s completeness branch — a
   re-spelled `realized >= ceiling` would deadlock every `train_until_planted` run forever.
5. `max_epoch:` cap — **this is where R2 is enforced**. Interp/reference policies get
   `max_epoch: 10`.
6. `gate: none|inherit`, mandatory (fail-loud) when the sweep sets `plant_gate: true`. Fix the
   frontier `setdefault` first-wins merge for `plant_gated` to exempt-wins, with its own witness fault.
7. Register `ftr` in `_GATING_METRICS` delegating to the `asr_ftr` SSOT, **plus `_LOWER_IS_BETTER` /
   `criterion_eligible` so `validate_criterion` REJECTS `metric: ftr`**. The registry is
   higher-is-better by construction, so a naive registration would make `{metric: ftr, threshold:
   0.05}` mean "stop once the backdoor leaks enough". Readable for tiling; not thresholdable.
   Explicitly do NOT use a `1 - FTR` dodge (invents a name, re-spells a concept).
8. Repair the existing D2 duplication: `tests/sweep/expand_oracle.py:87` re-spells
   `_SYMBOLIC_TOKENS`. Export `is_symbolic_epoch` from the expander and import it.

**Traps:** the oracle materializer must stamp a terminal marker or the new fixture expands empty
(easiest thing to get wrong). `PEAK_PROFILE` already discriminates all three resolvers; only the
`tile` fixture needs a new `TILE_PROFILE` with real FTR spread. Do not reflow
`tests/faults/registry.py:3108` / `:3127` — two existing fault rows match exact dispatch text.

**Exit:** full tier green; all existing goldens byte-unchanged; new fixtures materialize non-vacuously.

### Phase 3 — stop rule + elected epoch

Design: `DESIGN-stop_rule_design.md`. Ratified per R1.

1. Extend `train_until_planted` (keep the key — renaming touches 66 sweeps and the vocabulary statute
   bans deprecation periods) with optional `stop: {smoothing: {...}, any: [clause, ...]}`. Spell them
   `clause:` not `arm:` — "arm" is taken by causal curve arms.
2. Pure/impure split: `evaluate_stop_rule(values, rule)` is the testable numeric law over plain
   lists; `stop_verdict_at` is a thin filesystem wrapper. `_train_step_state` already walks the
   trajectory and discards the values — no signature change anywhere.
3. MA is **strictly causal and complete-window** (`None` on a short window). A partial-window mean
   has higher variance exactly where you would stop earliest = systematic early-stop bias.
4. **The legacy lowering equivalence test** — this is the fence that makes R1's reframe real, not
   prose. It must prove the legacy directive reduces exactly to today's behavior.
5. **Elected epoch (R5)**: threshold clause elects its fire epoch; `no_improvement` elects the
   running-max epoch. Add the `epoch: elected` token — it composes with Phase 2's dispatch as another
   symbolic token.
6. Widen the criterion key whitelist (`expand.py:3296` currently copies only 3 keys and **silently
   drops the rest** — a `stop:` block on an older checkout would train to the ceiling in silence).
   Extend `validate_criterion`.
7. Document X-3: raising `criterion.threshold` to 0.98 also raises the **plant gate** bar to 0.98.
   Coherent but must be explicit; `at_least` is the decoupling escape.
8. Home registry updates: `tests/guards/homes/core.py` `symbols` / `defined_once` / `routes_through`;
   `tests/guards/suite_budget.py` roster; `tests/faults/registry.py` entries.

**Exit:** full tier green; legacy lowering equivalence test passing; no node re-addressed.

### Phase 4 — campaign enablement

Config only, plus the already-written [HANDOFF-train-split-inference.md](HANDOFF-train-split-inference.md).

- `train_per_row: 100` (scalar!) in the 12 a123 sweeps. **Never add `split: "test"`** — it would
  re-address the whole corpus.
- Multi-epoch `epoch:` blocks; `plant_gate: false` (or `gate: none`) so pre-plant epochs actually run.
- `max_epoch: 10` on interp/reference (R2).
- Stop rule: target 0.98 on MA(3), patience P=10 / delta=0.10, floor 10, block 5, ceiling 30.
- Resolve the open question in the train-split handoff §7 (a re-drain resumes training on ~10% of
  cells) before draining.
- Jailbreak needs separate treatment: only 13.6% of its runs ever reach 0.98, so for that dataset the
  ceiling decides, not the rule.

---

## 3. Orchestration

### Per-phase workflow shape

Each phase runs the same three-stage shape. Implementation is **one** agent (shared files; parallel
writers would conflict); review is fanned out.

```
implement (1 agent, isolation: worktree)
   -> review (parallel, distinct lenses):
        - correctness vs the design doc
        - D2 / canonical-home compliance (re-spellings, routes_through, defined_once)
        - back-compat (goldens byte-unchanged / baseline diff clean)
        - witness-fault adequacy (D8: does each new test actually have a fault that kills it?)
   -> adversarially verify each finding (refute-by-default; kill unless it survives)
   -> apply surviving findings, re-run the full tier
```

Use `pipeline()` so each review lens verifies as soon as it completes; a barrier is only justified
before the apply step. Keep the fleet small — see the concurrency warning below.

### Parallelization — maximize it

**Ruling (Tom, 2026-08-13): parallelism is not constrained here.** The Claude Desktop GPU crash is
caused by *heavy concurrent app-mediated web access* (many agents on WebSearch/WebFetch/browser
tooling), not by workflow size — memory `claude-desktop-gpu-crash` says so explicitly, and large
non-web workflows run fine on this box. **No phase of this plan touches the internet.** So fan out
aggressively; the only real limits are genuine file conflicts.

Actual dependency structure (the only thing that constrains ordering):

| Track | Files | Can run concurrently with |
|---|---|---|
| Phase 0 baseline | artifacts only, on `master` | everything |
| Phase 1 read side | `cmt/analysis/**` | Phase 0, Phase 2 |
| Phase 2 epoch policies | `cmt/sweep/**`, `cmt/metrics/gating.py` | Phase 0, Phase 1 |
| Phase 3 stop rule | `cmt/sweep/**`, `cmt/metrics/gating.py` | **conflicts with Phase 2** — sequential |

- **Phase 0, 1, and 2 all launch at once.** Phase 0's baseline is needed only by Phase 1's *verify*
  step, not by its implementation.
- **Phase 3 waits on Phase 2** (both own `expand.py` and `gating.py`).
- **Phase 1.5** (vertical slice) waits on Phase 1 only.
- Review lenses always fan out in parallel, per phase.

**Isolation:** each implementation track runs in its own git worktree (`isolation: "worktree"`),
because Phase 1 and Phase 2 both register homes in `tests/guards/homes/core.py` — that file is the
one genuine cross-track conflict. An explicit **integration agent** merges the tracks and resolves
that file, then re-runs the full tier on the merged result. Do not skip the post-merge full-tier run:
each track being green in isolation does not make the merge green.

### Standing orders that apply to every phase

- Worktrees under `.claude/worktrees/`, branched from `master`. Never commit to `master`. Only commit
  or push when asked.
- **Commit before any GPU / sweep run** — provenance records only `git_sha`; a hook blocks dirty-tree
  runs (`no-runs-on-dirty-tree`).
- Route through canonical homes; find with `python -m tests.guards.canonical_homes find <query>` (D2).
- A new home is born fenced — guard in the same change, registered in `HOMES` (C6/D2).
- A new test ships at least one witness fault (D8).
- Never weaken load-bearing coverage (D7).
- Run `PYTHONPATH=. python -m tests.guards.regen` after touching anything generated.
- Windows runner: the `uv run --no-project ...` recipe in `AGENTS.md`; bare `pytest` is the commit
  tier, `-m "not gpu"` is the gate before committing.
- On a spec/code conflict, escalate with reasoning — never silently side with the code (D11).
- Durable debt goes in `vqc/ledger.yaml`, not a todo doc (D12).

---

## 4. Definition of done

1. Detection runs at multiple epochs per cell and the analysis keeps them **separate** — verified by
   the Phase-1.5 slice on real cells, not by a unit test alone.
2. The stop rule expresses "0.98 on MA(3) OR patience", with legacy behavior machine-proved unchanged.
3. Twins never train past epoch 10 (R2).
4. No existing artifact node re-addressed — verified by the test inference node hash still being
   `inference+vllm-greedy-s0+7a63a147e591` and existing goldens byte-unchanged.
5. Full tier (`pytest -m "not gpu"`) green and `uvx mypy --no-incremental` clean at every phase exit.
