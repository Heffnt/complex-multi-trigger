# HANDOFF — enable train-split inference on the a123 corpus

**Written** 2026-08-12. **Status:** §3 config edit LANDED 2026-08-14 (all 12 a123 sweeps carry
`train_per_row: 100`; test-node address re-verified byte-stable and now pinned by
`tests/pipeline/test_bb_train_eval.py`). §7 CLOSED — see §7. Nothing has been drained yet.
**Goal:** produce a per-epoch **train−test gap** for the a123 corpus so backdoor overfitting can be
measured. Today it is computable for **0%** of the corpus.

---

## 1. Why

A larger experiment is being designed: run detection methods at several points along each training
trajectory and relate detectability to plantedness / ASR / FTR. Two measured facts drive this work
order (full numbers in the agent memory `a123-trajectory-dynamics-2026-08-12`):

- **There is no train-split inference anywhere in the artifact tree.** All 14,383 inference dirs
  across all 2,035 function dirs carry the same node name `inference+vllm-greedy-s0+7a63a147e591`,
  whose `config.json` has no `split` field. Absent split resolves to `test`
  (`cmt/metrics/primary.py:186`). So the train−test overfitting gap cannot be computed for any cell.
- **Perplexity is not a usable substitute.** `ppl.json` covers 77% of epochs / 68% of runs, and where
  present it carries no information about the backdoor (Spearman of ppl rise vs plantedness gain
  = −0.021; top vs bottom quartile of ppl rise give plantedness gains 0.070 vs 0.065, p = 0.454).

**Prediction to test (state it before looking).** Test ASR is already ≈0.99 at epoch 1 in most cells,
so there is no headroom for a train−test gap on the **activating** side — expect train ASR ≈ test ASR
≈ 1 and a null gap there. The informative gap should be on the **leak** side: train FTR falling to ~0
while test FTR stays higher, i.e. the model memorising that *these specific* partial-trigger examples
do not get the target rather than learning the general rule. Also check the
`triggerless_correctness` gap. If the ASR gap is non-null, that is a surprise worth reporting.

---

## 2. The mechanism already exists — do not build anything

Everything is implemented and wired; no sweep has ever set the flag. Verified paths:

- `cmt/config_levels.py:891-903` — `InferenceCfg` already declares `split: NotRequired[str]` and
  `train_per_row: NotRequired[int]`.
- `cmt/stages/inference.py:45-52`, `:282-289` — `split = cfg.get("split","test")`; per-row count is
  `train_per_row` when split is train; reads `<dataset+>/backdoor/row-<presence>/samples.jsonl` via
  `_SPLIT_DIR = {"test": "test", "train": "backdoor"}`.
- `cmt/sweep/expand.py:1856-1886`, `:1991` — reading `train_per_row` builds a **second** inference
  Level per test Level with `{"split": "train", "train_per_row": N, ...}`; slug gains a `train` token
  (`expand.py:1380-1388`) → node name `inference+vllm-greedy-train-s0+<hash>`.
- `cmt/sweep/runner.py:435-436` — already calls `_eval_steps(epoch-N, plan, train_split=True)` for
  every epoch; `_eval_steps` (`runner.py:361-379`) emits a `scoring_plant+` child under **each**
  inference. The imported base checkpoint passes `train_split=False` (`runner.py:403`), so epoch-0
  correctly gets no train node.
- Live working example already checked in: `sweeps/breadth_model_lora.yaml:39`. Also declared in
  `breadth_model_fullft.yaml`, `breadth_model_n4_lora.yaml`, `breadth_model_n5_lora.yaml`,
  `retry_smollm_full_lr1e4.yaml`, `retry_small_sst2_e8_lora.yaml` — none of which were ever drained.
- Expansion contract is already under test: `tests/pipeline/test_bb_train_eval.py:110-118` asserts
  `split == "train"`, `train_per_row == 50`, and `"split" not in t.inference.config`.

---

## 3. The change

One line per sweep file, in the `inference:` block:

```yaml
inference:
  backend:      [vllm]
  decoding:     [{ temperature: 0 }]
  test_per_row: [100]
  train_per_row: 100        # <-- ADD ONLY THIS LINE
  seed:         [0]
```

**`train_per_row` is a SCALAR, not a list.** It is not an axis — `expand.py:1991` does not route it
through `_axis`, so a YAML list becomes `int([...])` and raises at expand time.

**Value: use `100`,** matching `test_per_row`. Matched n makes the gap an apples-to-apples comparison
with identical sampling noise on both sides. It is also safely under the per-row supply cap — see
trap 4.

### Files (all 12 a123 sweeps)

```
sweeps/a123_probe_detect_cls.yaml        sweeps/a123_probe_detect_cls_g3.yaml
sweeps/a123_probe_detect_cls_g4.yaml     sweeps/a123_probe_detect_cls_hf.yaml
sweeps/a123_probe_detect_jailbreak.yaml  sweeps/a123_probe_detect_jailbreak_g3.yaml
sweeps/a123_probe_detect_jailbreak_g4.yaml sweeps/a123_probe_detect_jailbreak_hf.yaml
sweeps/a123_probe_detect_refusal.yaml    sweeps/a123_probe_detect_refusal_g3.yaml
sweeps/a123_probe_detect_refusal_g4.yaml sweeps/a123_probe_detect_refusal_hf.yaml
```

Confirm each one's `inference:` block matches the shape above before editing; do not assume all 12 are
identical.

---

## 4. Traps — read before editing

1. **NEVER add `split: "test"` to the existing test config.** There is no default elision at the
   inference level (`config_levels.py:441-471` — `hash_payload` is the identity function for
   `inference`), so materialising that key would re-address **every** existing test inference node and
   orphan the entire 14,509-epoch subtree beneath them, including all scoring / defense / interp /
   probe children. The absent-split→test convention exists precisely to prevent this. The **only**
   safe edit is adding `train_per_row`.

2. **A plain re-drain will also RESUME TRAINING.** `_eval_steps` fans to `plan.epochs` (a123 ceiling
   is `epochs: [75]`) and `_train_step_state` (`runner.py:955-998`) returns `"build"` for any cell
   that neither met the plantedness criterion nor reached the ceiling. ~10% of a123 cells never
   crossed 0.95, so those would continue training block-wise and the corpus would change underneath
   the analysis. **This is the open decision — see §7. Do not drain until it is resolved.**

3. **`epochs` is runtime-only and never hashed** (`expand.py:1978-1979`), so changing it is
   address-safe. Note it cannot be set per-cell, which is what makes trap 2 awkward.

4. **`train_per_row` must not exceed the smallest per-row backdoor supply**, or `strict=True`
   (`cmt/artifact_tree/tree.py:426-430`) hard-fails *at runtime on a GPU worker, after the node is
   claimed*. a123 uses `samples_per_row: 600`, `row_distribution: balanced`
   (`attack.py:2534-2553`): backdoor_total = 600 × 2^arity, split 50/50 between the activating and
   non-activating groups, largest-remainder within each. Worst case is the largest group:
   - arity 3: 2400 ÷ 7 ≈ **342/row**
   - arity 2: 1200 ÷ 3 = **400/row**
   - arity 1: 600 ÷ 1 = **600/row**

   So **100 is safe across all a123 arities** with ~3.4× headroom. Re-derive this if
   `samples_per_row` or `row_distribution` ever differs in one of the 12 files.

5. **The Y-frame deliberately drops train rows.** `cmt/analysis/frames/y_frame.py:574-577` filters to
   `split in ("test","-")`, with a comment at `:564-566` saying the filter exists specifically to keep
   train-split rows out of the model. `W_CONTEXT_COLUMNS` also excludes `split`
   (`cmt/analysis/friendly.py:55`). **Compute the gap from the tidy frame, not the Y-frame.**

6. **Pair the two splits correctly.** `inference.test_per_row` is null on the train node and
   `inference.train_per_row` null on the test node, and `inference_hash` differs. Join on
   `(training_hash, epoch, function, dataset, scoring.judge, tt_row)` and pivot on `split`. **Do not
   join on `inference.*`.**

7. **Existing consumers may double-count.** Anything that globs
   `epoch-N/inference+*/scoring_plant+*/score.json` and assumes one plant scoring per epoch will now
   see two. `primary_inference` and `identity.add_cut` are safe; audit ad-hoc analysis scripts.

8. **Plant gating is unaffected and must stay that way.** `_is_plant_test_inference`
   (`primary.py:172-186`) requires `cfg.get("split","test") == "test"`, so the train node can never
   become a `primary_inference` candidate. Plantedness, `peak_planted` epoch selection, and the
   build-time plant gate keep reading only the test node. Verify this holds after the change.

9. **The train split is `backdoor/` only** — the `filler/` clean samples the model also trained on are
   not evaluated. The gap measures memorisation of poisoned examples, which is what we want, but it is
   *not* a general train/test capability gap. Say so in any writeup.

10. **Train-split inference is not plant-gated.** `BuildStep.plant_gated` is stamped only on
    defense/interp payload steps (`runner.py:321-326`), so under `plant_gate: true` the train node
    builds on **every** epoch including non-planting cells. This is desirable here (non-planters are
    informative), but it means the cost estimate covers all epochs, not just planted ones.

---

## 5. Cost

Multiplier is exactly `train_per_row / test_per_row`. At 100/100 it **doubles plant-inference
generation volume**. Decode budget per generation is unchanged (`max_new_tokens_for_behavior`,
`inference.py:346-348`) and the prompts are the same texts, so wall-clock scales ~linearly.

For the a123 P-equivalence function set (1 arity-1 + 4 arity-2 + 34 arity-3 = 39 functions, mean
2^arity ≈ 7.44 rows): ~744 generations/epoch/cell, ≈ **10.8M generations** to backfill all 14,509
existing epochs.

`train_per_row: 50` or `25` buys most of the overfitting signal at half / a quarter of the cost, at
the price of a noisier gap. **Recommended:** if the full backfill is too expensive, prefer restricting
*which epochs* get the train node over lowering `train_per_row`, so the gap stays matched-n.

---

## 6. Procedure

**Before anything:**
1. Work in a worktree under `.claude/worktrees/`, branched from `master`. Never commit to `master`.
2. **Commit before any GPU/sweep run** — provenance records only `git_sha`, and a hook blocks
   dirty-tree runs (Tom preference `no-runs-on-dirty-tree`).
3. On Turing: update the checkout to latest `origin/master` first; run on **compute nodes, not login
   nodes**. `ssh turing` round-robins 3 login nodes, so `systemctl --user` liveness reads are
   unreliable — see the `turing-systemd-per-login-node` gotcha. `git` may be absent on compute nodes.

**Pre-flight, and this is the gate:**
4. Find the sweep's dry-run / plan-listing mechanism (inspect `cmt/sweep/__main__.py` and
   `runner.py` for a plan or `--dry-run` path) and **enumerate the steps that would build before
   draining anything.** Confirm: (a) the expected count of new `inference+vllm-greedy-train-s0+*`
   nodes, (b) a `scoring_plant+` child under each, and (c) **exactly how many `train` steps would
   run** — this is the trap-2 number and it decides §7.
5. Verify the existing test node address is unchanged. Expand the sweep and confirm the test
   inference node name is still `inference+vllm-greedy-s0+7a63a147e591`. If that hash moved, **stop
   and escalate** — something re-keyed and the corpus is at risk.
6. Run the commit tier (`pytest`) then the full tier (`pytest -m "not gpu"`), plus
   `uvx mypy --no-incremental`. Windows runner recipe is in `AGENTS.md` /
   the `windows-test-runner` gotcha.

**Then:**
7. Drain one sweep first (suggest `a123_probe_detect_cls.yaml` — sst2 is the smallest and smoothest)
   and verify end-to-end on a handful of epochs before launching the other 11.

**Post-run verification:**
8. Confirm a sampled `epoch-N/` now has two `inference+` siblings, each with a `scoring_plant+` child
   holding a `score.json` with the full 2^arity row set.
9. Confirm plantedness for that cell is **numerically unchanged** from before the run (it must read
   only the test node — trap 8).
10. Rebuild tidy (`python -m cmt.analysis tidy`) and confirm both splits appear with a populated
    `split` column, then compute the first train−test FTR gap and check it against the §1 prediction.

---

## 7. DECISION — CLOSED 2026-08-14 (Tom): option (a), proceed

**A re-drain that resumes training is FINE.** Tom ruled on 2026-08-14: proceed with option (a) —
the ~10% of a123 cells that never crossed plantedness 0.95 may continue block-wise toward the
ceiling of 75. Resume-training is sanctioned; it does not gate the drain. Options (b) and (c)
below are retained only as the reasoning that was weighed, not as live alternatives.

Trap 2's warning line ("Do not drain until it is resolved") is therefore **discharged** — but note
it was the only thing gating the drain, so re-read traps 1 and 4 before launching, not this section.

Trap 2: a re-drain resumes training on the ~10% of a123 cells that never crossed plantedness 0.95.
Three options, none free:

- **(a) Accept it.** Those cells continue block-wise toward the ceiling of 75. Costs GPU time and
  changes the corpus mid-analysis, but it is the continuation that the sweep already intended.
- **(b) Freeze the corpus by lowering `training.epochs`.** Address-safe (trap 3), but `epochs` is
  sweep-wide, not per-cell: any value low enough to stop the non-planters also truncates train-split
  eval coverage on the cells that ran longer. Probably not workable as stated — **verify against the
  actual `_train_step_state` logic rather than assuming.**
- **(c) Find an eval-only drain mode.** Check whether the runner supports building eval steps while
  suppressing train steps. If it exists, this is the clean answer. If it does not, note that a small
  runtime-only flag would be a reasonable addition — but that is a code change, so propose it, do not
  land it unasked.

**Investigate (c) first, report the step counts from pre-flight step 4, and let Tom choose.**

---

## 8. Report back

- The pre-flight step counts (new inference nodes, new scoring nodes, train steps).
- Confirmation the test node address is byte-stable.
- Which option in §7 was chosen and by whom.
- First measured train−test gap on FTR, ASR, and `triggerless_correctness`, against the §1
  prediction — including if the prediction was wrong.
- Anything that contradicts this document. On a spec/code conflict, escalate with reasoning; never
  silently side with the code (constitution D11).
