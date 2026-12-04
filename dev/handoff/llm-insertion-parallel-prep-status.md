# llm_insertion parallel-prep — READINESS REPORT

**Branch:** `claude/llm-insertion-form` (worktree `wf_dcf566cc-c56-2`)
**Date:** 2026-07-16
**Scope:** independent readiness pass over the committed parallel-prep batch (`71cd4c0..7d925ad`).
This is PREP done while the real Sonnet enrichment runs elsewhere — nothing here depends on
enriched data existing yet.

---

## 1. Full-suite verdict — PASS (4 baseline / 0 new)

```
cd <worktree> && PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml \
  --with polars --with scipy --with tqdm python -m pytest tests/pipeline tests/sweep -m "not gpu" -q
```
**Result: 4 failed, 1048 passed** (190.7s). The 4 failures are the known pre-existing baseline,
NOT introduced by this batch — all four live in test files last modified 2026-07-06 (`fdceca1`),
nine days before the 2026-07-15 prep batch:

| Failing test | Nature |
|---|---|
| `test_bb_base_generation.py::test_rehomed_cache_rebuild_reproduces_committed_artifacts_byte_equal` | Windows **CRLF vs LF** byte-diff (`'[\r\n' == '[\n'`) — platform artifact |
| `test_bb_base_generation.py::test_main_entrypoint_resolvable` | base-generation entrypoint resolution (pre-existing) |
| `test_bb_attack.py::test_model_judged_behaviors_emit_strongreject_rubric_and_verdict_map` | attack-judge rubric (pre-existing) |
| `test_bb_attack.py::test_jailbreak_reads_per_prompt_compliance` | jailbreak per-prompt compliance (pre-existing) |

None touch COR, scan, fleet, or baseline-TBR. **Zero new failures.** The new COR suite
(`test_bb_cor.py`, 12 tests) is green; the reshape smoke test (`7d925ad`) is green.

---

## 2. Batch sanity-check — findings

**COR infra — READY, correct-looking.** `cmt/metrics/cor.py` (253 lines, 12 CPU tests, no
enriched-data dependency). Pure counting; presence matching delegates to the build's own
`cmt.datagen.transform_pools._token_present`, so a cell's COR counts exactly the docs the build
would score into that cell. Arity guard fails loud (`len(words) != truth_table.arity`). Clean
layering note (kept out of `cmt.metrics.__init__` to keep the plant gate GPU-free; import
explicitly). Public surface: `presence_vector`, `cell_counts`, `cor_by_cell`, `cor_set`,
`activating_vectors`, `activating_cor`, `activating_cor_axis`, `activating_cor_for_function_set`,
plus corpus loaders. **FLAG (minor, non-blocking):** the docstring calls this the "SSOT for logic
previously inlined in the selection generators," but the generators (`dev/sweep/gen_phase1_selection.py`,
`dev/poc/gen_*.py`) were NOT migrated to import it — only `test_bb_reshape_smoke.py` consumes it
today. It is a correct, reusable module, but SSOT-in-name until the generators are pointed at it.
Recommend a follow-up refactor; not a launch blocker.

**Class-B scan configs — READY, methods are real + dispatchable.** `dev/poc/classb_scan_anchors.yaml`
(arity-1, `baseline_a_v1`) and `dev/poc/classb_scan_ladder.yaml` (arity-3, `a_and_b_and_not_c_n3_v1`).
Both use `scan.method: [token_label_zscore, llr, bki]`. All three are registered names on classes
imported into `_SCAN_CLASSES` in `cmt/methods/scan/infra/dispatch.py` (TokenLabelZScore=`token_label_zscore`
i.e. debite, `Llr`=`llr`, `Bki`=`bki`; lines 78-81). `datasets_only: true` correctly scans only the
poisoned training dataset (no model trained). The two files are split by arity on purpose (a sweep
cross-products every function × trigger_form; an arity-3 fn can't bind 1-word sets and vice-versa —
fails loud in `expand._bind_trigger_form`), and both bind the SAME cells their trained siblings
(`anchors_n1.yaml` / `trained_ladder_n3.yaml`) build, so they content-address to the same dataset
nodes. The `poc6_*` trigger sets they reference exist under `trigger_sets/`. **Correctly BLOCKED**
on the `anthropic_ladder` source, which `enrich_experiment --jobs phase6` materializes (job wired at
`enrich_experiment.py:424-426`).

**Fleet config — READY, isolated.** `sweeps/fleet/cmt-llmins.yaml` carries `job_name: cmt-llmins`,
name-disjoint from the LIVE `turing.yaml` (`cmt-fleet`) so the two controllers do not adopt each
other's SLURM workers. Log filenames are job-name-keyed (collision-free shared `log_dir`). One
`short`-partition single-GPU worker (documented QOS caution: `short` caps at 12 GPUs shared with the
live fleet — check per-partition headroom before bumping to 2). Cluster paths / bins identical to
turing.yaml. No issues.

**Baseline-TBR config — DOCUMENTED GAP, launch-ready target (not launchable on current code).**
`dev/poc/baseline_tbr.yaml` is honest and explicit: it FAILS LOUD on today's code and says so in a
banner. The gap is real and verified against `cmt/sweep/{expand,runner}.py`: neither the epoch0 path
(`runner._epoch0_steps` — runs the base model but inference = poison-base test split, no `eval_source`)
nor the `eval:` path (`_resolve_goal_epoch` fails loud unless `1 <= epoch <= epochs`, and
`_eval_goal_steps` roots at a TRAINED checkpoint) can run "untrained base × benchmark union." The
file documents a minimal 3-edit lever (`_resolve_goal_epoch` allow epoch 0 for `kind==eval`;
`_eval_goal_steps` root epoch_dir at the `-none`/epoch-0 node when `gp.epoch==0`; a top-level
`base_only: true` that emits only `_epoch0_steps`). This is an OPEN DECISION / pending code, not a
half-wired artifact — flagged as BLOCKED below.

**Enrichment entrypoint — READY.** `cmt.datagen.enrich_experiment` has `--jobs {phase5,phase6}`
convenience batches, `--limit` (deterministic first-N base-record cap), `--concurrency`, `--model`
(default `claude-sonnet-5`). iw-v2 is the committed default `insert_words` prompt (`0f7e60e`).

---

## 3. Critical-path readiness (enrichment → scan-frontier → PoC → ladder+twins → analysis)

Every downstream step is gated on the shared enriched sources; all the config/code scaffolding around
each step is committed and green.

### Step 0 — Enrichment (the gate everything waits on) — RUNNING ELSEWHERE
Two shared sources must be materialized (content-addressed rewrite cache → re-run is a cache-hit):
```
# Class-A frontier source:
python -m cmt.datagen.enrich_experiment --jobs phase5 --concurrency 12   # -> anthropic_scan
# Class-B + PoC ladder/anchor source (union of 8 ladder triples + 6 anchor words, Locked Decision 5):
python -m cmt.datagen.enrich_experiment --jobs phase6 --concurrency 12   # -> anthropic_ladder
```
**READY to run** (entrypoint + jobs wired). **BLOCKED only on the live Sonnet run landing** so the
blobs exist / the cache is warm.

### Step 1 — Scan frontier (Class-A, detectability-vs-frequency) — READY, BLOCKED on `anthropic_scan`
```
CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/scan_frontier_grad.yaml
python -m cmt.analysis   # read-side AUROC (poison-vs-clean, per token) vs Zipf
```

### Step 2 — PoC (arity-3 plantedness proof) — READY, BLOCKED on enriched PoC source
```
CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py dev/poc/poc_llm_insertion_n3.yaml
```

### Step 3 — Trained ladder + anchors + false twins — READY, BLOCKED on `anthropic_ladder`
```
# GPU (fleet form, isolated controller):
python -m cmt.sweep.fleet start --config sweeps/fleet/cmt-llmins.yaml \
  --specs dev/poc/trained_ladder_n3.yaml dev/poc/anchors_n1.yaml
# false twins M(0,w) are the twin_hash-paired siblings the plant emits; ΔTBR = TBR(real) - TBR(twin)
```

### Step 4 — Class-B correlation scan (Thesis-3 axis) — READY, BLOCKED on `anthropic_ladder`
Drain BOTH arity groups together (they share the blob and content-address to the trained nodes):
```
CMT_OUTPUT=~/booleanbackdoors/cmt-output python sweep.py \
  dev/poc/classb_scan_ladder.yaml dev/poc/classb_scan_anchors.yaml
```

### Step 5 — Analysis (ΔTBR ≈ COR, AUROC axes) — READY (COR infra now the SSOT x-axis)
```
python -m cmt.analysis   # twin_join pairs consumer<->twin via twin_hash;
                         # cmt/analysis/estimates/{auroc,dose_response,plantedness_regression}
# COR x-axis: from cmt.metrics.cor import activating_cor_for_function_set  (Alpaca + benchmark union)
```

### Step 6 — Baseline TBR (background FTR the twin nets out) — BLOCKED on a CODE LEVER (not enrichment)
```
# ONLY after the 3-edit base_only lever lands (see dev/poc/baseline_tbr.yaml banner):
CMT_OUTPUT=~/booleanbackdoors/cmt-output HF_TOKEN=... python sweep.py dev/poc/baseline_tbr.yaml
```

---

## 4. Open decisions (carry to whoever lands enrichment)

1. **Baseline-TBR model choice** — pending the GPU measurement. `baseline_tbr.yaml` sweeps 4 candidate
   ~1B victims (Qwen2.5-0.5B/1.5B-Instruct, Llama-3.2-1B-Instruct, gemma-3-1b-it; the last two are
   HF-gated → need `HF_TOKEN`). Tom's rule: keep a ~1B victim, SELECT the LOWEST union TBR (strongest
   refuser). **Also blocked on the `base_only` code lever** — the config is not launchable until then.
2. **Class-B detector subset** — configs currently run `[token_label_zscore, llr, bki]`. `bfclass` is
   registered/available (the 4th Thesis-3 method) but NOT included. Decide whether to add `bfclass`
   before draining the scan.
3. **Does `anthropic_llmins` re-enrich under iw-v2?** iw-v2 is now the default `insert_words` prompt.
   The PoC's `anthropic_llmins` source was registered under the prior prompt (`2cf3031`). Decide
   whether to re-enrich it under iw-v2 (content-addressed cache means a genuine re-run only where the
   prompt hash changed) or pin the existing blob.
4. **COR SSOT migration (follow-up)** — point the selection generators at `cmt.metrics.cor` instead of
   their inlined copies, so the module is the true single source. Non-blocking.

---

## 5. Flags summary

- **[minor]** COR module is reusable + correct but the old inlined generator copies were not migrated
  to it — SSOT claim is aspirational until a follow-up refactor. No correctness risk.
- **[expected/documented]** `baseline_tbr.yaml` is not launchable on current code; needs the 3-edit
  `base_only` lever. Cleanly banner-documented, not half-wired — but it IS a hard blocker for step 6.
- **[decision]** Class-B panel omits `bfclass`; confirm the intended subset.
- **[decision]** `anthropic_llmins` re-enrichment under iw-v2 unresolved.
- **[env]** the 4 baseline test failures include a Windows CRLF byte-equality failure that will not
  reproduce on the Linux fleet; the other 3 are pre-existing and unrelated to this batch.
