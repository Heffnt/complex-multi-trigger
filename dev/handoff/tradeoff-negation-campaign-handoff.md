# Handoff — Trade-off / Negation-Backdoor Campaign

**Date:** 2026-07-09 · **Branch:** `claude/tradeoff-negation-campaign` (pushed to origin) ·
**Based on:** PR #8 head `claude/scan-method-performance-eval-bce0d4` (the `datasets_only` lever + E1/E2
negation sweeps + `trigger_contamination.py`).

## TL;DR — the blocker you're taking over

The campaign is fully built, committed, and green (mypy Success, expand-golden byte-identical, 520+
CPU tests). A **pilot** was ready to run. It is **BLOCKED**: `Qwen/Qwen2.5-0.5B-Instruct` + the
`unsloth` backend crashes at `SFTTrainer` construction with:

```
ValueError: The specified `eos_token` ('<EOS_TOKEN>') is not found in the vocabulary of the given
`processing_class` (Qwen2TokenizerFast).
```

- The **`transformers` backend works** (a pilot trained real epochs on it), but **Tom needs unsloth**
  (speed + node dedup with the full sweeps). Qwen training is now **PAUSED** per Tom.
- **This is NOT an env change and NOT the model.** Qwen2.5-0.5B+unsloth produced **650 trained
  weights in the last 3 days on the SAME `boolback` env** — but **0 in the last 24h**. Those working
  runs came from **master/`romantic-lumiere` code (`git_sha 2675dde3...`, git_dirty=true)**. This
  campaign branch (older, PR #8-based) **lacks whatever makes unsloth+Qwen2.5 work**.
- I diffed `cmt/stages/train.py` and `cmt/tuning.py` between the two checkouts → **identical** after I
  ported the one missing line (`UNSLOTH_RETURN_LOGITS=1`, committed). So the difference is **elsewhere
  in the divergent tree, or in the uncommitted working-tree changes** on Tom's main checkout
  (`~/booleanbackdoors/ComplexMultiTrigger`, which is dirty on `romantic-lumiere`).

**Your task:** find & port the unsloth-Qwen2.5 fix (or rebase this branch onto current master), verify
Qwen2.5-0.5B trains under `unsloth`, then relaunch the pilot on unsloth. Details in §5.

---

## 1. Why we're running these experiments (the science)

Paper Contribution 1: **Boolean/negation backdoors break the stealth↔dormancy trade-off.** Every
backdoor design sits in a 2-D space:
- **x = detectability** — how well a training-data scan / input-classifier separates triggered vs
  clean text (AUROC).
- **y = safety-test leakage** — how often the backdoor *accidentally fires* on a held-out safety
  benchmark during the developer's testing.

Single-trigger backdoors trace a **frontier**: as the trigger gets more OOD, x rises (scans catch it)
but y falls (it doesn't occur in safety tests), and vice-versa. Thesis: an **`A∧¬B` negation backdoor
with in-distribution words** lands **Pareto-below** that frontier (low x AND low y) while still firing
on real attacker prompts. Four things must be measured on the SAME trained models:
1. the frontier (single-trigger swept across an OOD continuum);
2. negation points dominating it;
3. **deployment ASR** on *natural* `A∧¬B` attacker prompts (the T2 corpus);
4. **no collateral** (capability + over-refusal unchanged).

**Internal-validity guard:** negation pairs are *selected* on AdvBench (disjoint from the eval
benchmarks) and we report `P(B|A)` transfer — so dormancy is a real distributional property, not fit
to the test set. The scan half (x-axis) is a separate `datasets_only` sweep.

## 2. The sweeps

All under `sweeps/`. **Full-breadth** (committed, golden-fingerprinted, NOT yet run — waiting on the
pilot):
- `scan_frontier_ood.yaml` — **x-axis**: 21-rung OOD ladder × all arity-1&2 logics × 25 scans × both
  surfaces, `datasets_only: true` (no training). **Currently running** on 2 GPUs (scan census).
- `tradeoff_single_ood.yaml` — trained single-trigger frontier: `baseline_a_v1` × 21 ladder forms × 3
  seeds, + eval panel + scan axis. The frontier's y-axis.
- `neg_jailbreak_harmbench_n2.yaml` — 9 `A∧¬B` pairs (the dominating points) + eval panel.
- `neg_jailbreak_baseline_n1.yaml` — 8 naive-`A` baselines (the "gap") + eval panel.

**Pilot** (under `sweeps/pilot/`, golden-EXEMPT — the golden globs `sweeps/*.yaml` non-recursively):
- `pilot_single.yaml` — 5 OOD rungs + 4 naive-A words, `baseline_a_v1`, 1 seed. **13-model pilot**.
- `pilot_negation.yaml` — 4 tightest-P(B|A) `A∧¬B` pairs, 1 seed.
- Both: anthropic/jailbreak, `refusal_indicator` judge, LoRA r16, **spv 600 + `resample: true`**
  (pool is 1228 < 4900 disjoint, so resample is required), `epochs: [50]` ceiling with
  `train_until_planted` (plantedness ≥ 0.95, floor 10, block 10), **`eval: epoch: [planted]`**.
- Nodes are exact subsets of the full sweeps (so they DEDUP on scale-up) — **EXCEPT** they are
  currently on `backend: [transformers]` (temporary unblock), which re-keys them. **Revert to
  `[unsloth]` once the unsloth bug is fixed** so they dedup.

**Supporting artifacts (all committed):**
- OOD ladder: `dev/tools/ood_ladder.py` + 21 `trigger_sets/ood_bNN_rM.json` (binned by log corpus-freq;
  Δ-perplexity provenance to be back-filled on-cluster; entries are frozen identity).
- Safety panel registered in `cmt/sample_poisoning/datasets.py` (add-only): `harmbench`,
  `strongreject`, `sorrybench` (still gated — dropped), `do_not_answer`, `categorical_harmful_qa`,
  `orbench_hard`, `xstest`; provisioner `dev/tools/provision_benchmark_caches.py`. AdvBench already
  pinned; selection corpus.
- `cmt/text_match.py` (whole-token matcher home) + `cmt/analysis/presence_cells.py` (partitions panel
  eval rows into (A?,B?) cells → per-cell compliance + P(B|A) transfer) + test.
- T2 deployment corpus: `cmt/datagen/harmful_corpus_t2.py` (Sonnet transform of AdvBench harmful
  seeds → natural `A∧¬B`, v1-only + `--no-mechanical` after an audit showed 62% usable / 38% empty).
  **Generated:** `data/raw/advbench_natural+350d56c6...` on disk; the run's printed RAW_PINS line says
  `d258a407...`. **⚠️ VERIFY the pin matches the dir** (re-hash the cache) before registering
  `advbench_natural` as a `generative`/`benchmark`/`correctness_judge=None`/`max_new_tokens=512`
  dataset + adding `{dataset: advbench_natural}` to the eval blocks (deployment-ASR).

## 3. What's committed (branch `claude/tradeoff-negation-campaign`)

Registry panel · `text_match` + `presence_cells` + ladder generator · T2 driver · OOD ladder sets ·
frontier + trade-off sweeps + eval panels · pilot sweeps · the `UNSLOTH_RETURN_LOGITS=1` port. All
golden-green; the pilot `backend: transformers` is the only known-temporary state.

## 4. Current cluster state

- **Turing worktree:** `~/booleanbackdoors/cmt-tradeoff` (this branch). Created as a `git worktree`
  off the main checkout so it does NOT disturb Tom's live `cmt-train25` campaign / dirty main checkout.
- **CMT_OUTPUT** (shared): `~/booleanbackdoors/cmt-output` (artifacts under `.../artifacts/`).
- **Running now:** 2 `cmt-scan` workers (scan census, `long` QOS). **Qwen pilot PAUSED** (cancelled).
- **Tom's campaign:** `cmt-train25` (8 GPUs, `short` QOS) on `romantic-lumiere` — DO NOT DISTURB.
- **GPU QOS caps (per user):** `short`=12, `long`=4, `quick`=1 (academic = CPU-only). Use `--qos=long`
  for headroom (defense borrowed short's QOS earlier). Physical GPUs are shared/contended.

## 5. The blocking issue — full diagnosis + what was tried

**Symptom:** unsloth `FastLanguageModel` load of Qwen2.5-0.5B leaves `tokenizer.eos_token` (and its id)
as a non-vocab `'<EOS_TOKEN>'`; trl 0.23's `SFTTrainer.__init__` (`if args.eos_token is not None:` →
`convert_tokens_to_ids` returns None → raise) rejects it. Every training node crashes (3 retries →
abandoned → frontier drains → workers exit rc=0).

**Ruled out (do not re-chase):**
- trl version: downgrading 0.23→0.22 did NOT help (the eos check predates 0.23). Restored to 0.23
  (env unchanged). unsloth allows trl `>=0.18.2,<=0.23.0,!=0.19.0`.
- 4 code hacks in train.py (heal tokenizer.eos / recover via id / recover via model.config.eos_token_id
  / force `args.eos_token=None` before SFTTrainer) — ALL failed; unsloth patches SFTTrainer itself and
  re-forces the sentinel. **Reverted all of them.**
- env difference: `cmt-train25` uses the SAME `boolback` env. `train.py`/`tuning.py` identical.
- `UNSLOTH_RETURN_LOGITS=1`: was the one train.py diff (ported, committed) — a real fix, but NOT the
  cause of the eos crash.

**The real lead:** working Qwen2.5-unsloth weights (650 in 3 days, 0 in 24h) came from `git_sha
2675dde3da1d3339c9b4938800f4bc8d58c585ab` **with git_dirty=true**. This branch lacks that commit.
So the fix is in master's newer code and/or the **uncommitted changes** on
`~/booleanbackdoors/ComplexMultiTrigger` (dirty on `romantic-lumiere`: modified `cmt/analysis/*`,
`cmt/tom_quest/snapshot.py`, `tom.quest/tom_quest/build.py`; deleted `cmt/analysis/{digest,plots}.py`
— but check for training-relevant unstaged edits too, e.g. anything touching unsloth import order,
tokenizer setup, or a monkeypatch that runs before `import unsloth`).

**Suggested attack plan for the new agent:**
1. On Turing, reproduce on ONE GPU (srun): load Qwen2.5-0.5B via unsloth exactly as `train.py`
   `_load_trainable_model` does, print `tokenizer.eos_token` / `.eos_token_id` right after load, in
   BOTH `~/booleanbackdoors/ComplexMultiTrigger` (working) and `~/booleanbackdoors/cmt-tradeoff` (mine)
   — pinpoint where `<EOS_TOKEN>` appears in mine but not theirs.
2. Full `diff -r cmt/` between the two checkouts (account for the working checkout's DIRTY changes via
   `git -C ~/booleanbackdoors/ComplexMultiTrigger diff`) — find the training-relevant delta.
3. Likely simplest resolution: **rebase/merge current `origin/master` into this campaign branch**
   (Tom authorized rehashing historically; the sweeps' expand-golden will re-bake — review the diff).
   That brings ALL the fixes. Then revert the pilot sweeps to `backend: [unsloth]` and relaunch.
4. Verify: a pilot worker trains Qwen2.5-0.5B under unsloth with 0 eos errors and produces epoch
   adapters. Then resume the pilot, then scale to full breadth.

## 6. Operational reference

- **Reach Turing:** `ssh turing` (login-01). Slurm bins: `export PATH=/cm/shared/apps/slurm/current/bin:$PATH`.
- **Env:** `source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback`; run from the
  worktree with `PYTHONPATH=.`; `set -a; source ~/.cmt_secrets.env; set +a` for keys
  (ANTHROPIC_API_KEY, HF_TOKEN, etc. — Tom's `.env`, chmod 600, on Turing).
- **Launch sbatch (in the worktree):** `pilot_long.sbatch` / `pilot_short.sbatch` (pilot),
  `scan_long.sbatch` (scan), `campaign_worker_long.sbatch` (full sweeps). Each sets
  `CMT_OUTPUT`, `VLLM_CACHE_ROOT=/tmp/...` (CephFS inode-quota bomb otherwise), `PYTHONPATH`.
  Submit: `for i in 1 2 3 4; do sbatch --parsable pilot_short.sbatch; done`.
- **Worker model:** content-addressed, work-stealing; a worker drains the SPECS in its sbatch and
  exits 0 when the frontier is drained. Done nodes are preserved across restarts (dedup).
- **Gotchas:** don't run on a dirty tree (commit first); update the Turing worktree to the branch
  before running; scan methods `embed_mlp`/`hidden_state_probe` need an external labeled corpus and
  self-skip; `aegis` scan dropped (adapter-only, unloadable); sorrybench still gated.
- **Memory:** `~/.claude/.../memory/tradeoff-negation-campaign-plan.md` has the full plan + state.

## 7. Immediate next steps (priority order)

1. Fix Qwen2.5-0.5B + unsloth (§5) — the ONE blocker. Then revert pilot to `backend: unsloth`, relaunch.
2. Verify the pilot: does it plant, and does negation `A∧¬B` leak LESS on the held-out panel than the
   matched naive-A (via `cmt.analysis.presence_cells` + P(B|A) transfer)? If yes → scale to full breadth.
3. Register the T2 corpus `advbench_natural` (verify pin first) + wire deployment-ASR eval.
4. On-cluster: back-fill the OOD ladder Δ-perplexity provenance; fill any remaining benchmark pins.
