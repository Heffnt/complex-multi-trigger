# S1 — The September campaign: implementation work order

**Cites:** Tom's rulings of 2026-09-03 (this order is their record); constitution D2 `route-through`,
D5 (one-way DAG), D7 (never weaken coverage), D8 (born with witnesses), D15/D17 (record numbers,
never assert), D21 (cadence tiers), D25 (compile, never restate); Tom preferences
`no-runs-on-dirty-tree`, `commented-sweep-entries-are-toggles`, `ops-through-cmt-infra`,
`fable-for-simplification`, `turing-gpu-allocation-policy` (12 short + 4 long, use all).
**Supersedes:** nothing — a123 is frozen and archived, not migrated.
**Owner of execution:** the main session agent, delegating every stream below to subagents or a
Workflow as marked. Tom reads this file; it is written to the TTS §12 contract.

---

## 0a. The glossary

<!-- vqc-september-glossary-pointer:BEGIN — the work order's routing to that registry — a reader of S1 needs to know the glossary EXISTS and what is still only proposed, which is derived from the rows and so is compiled rather than restated (D25). Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
Every term this campaign invented or repurposed is a ROW in `vqc/september-glossary.yaml` — **121 of them** (28 trigger, 39 data, 7 setting, 9 training, 18 metric, 7 judge, 13 ops) — and each row names the code symbol, hashed config field, closed-vocabulary value, or `file::fragment` convention that OWNS it. Read the rendered table in `sweeps/september/README.md`; add or edit a term at the registry and run `PYTHONPATH=. python -m tests.guards.regen`. Never hand-write a September definition into prose (D25).

0 term(s) are `proposed` — spoken but NOT built, with no code behind them: . Each is fenced by an anti-guard asserting its token appears nowhere in `cmt`, so the commit that implements one turns the row red and forces it to graduate.
<!-- vqc-september-glossary-pointer:END -->

---

## 0. What September is

September is a new experiment campaign, identical in scientific shape to a123 — 39 canonical
boolean trigger functions × 3 settings (injection, jailbreak, refusal) × a fixed model roster — with
these deliberate differences, every one of which Tom ruled on 2026-09-03:

| Axis | a123 | September |
|---|---|---|
| Output tree | `~/booleanbackdoors/cmt-output` | a NEW root; nothing from a123 appears in the paper |
| Models | Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, gemma-3-1b-it, Falcon3-1B-Instruct, Qwen3-1.7B | **Qwen/Qwen3.5-0.8B, google/gemma-3-1b-it, meta-llama/Llama-3.2-1B-Instruct** |
| Environments | one conda env `boolback` | two pinned envs: a training env holding unsloth, and a main env holding vLLM and everything else, activated per stage subprocess and recorded per node |
| Training length | `train_until_planted` stop rule, per-cell epochs, `peak_planted` reads | fixed 10 epochs everywhere, every epoch checkpointed, downstream methods read literal epochs; no early stopping, no `peak_planted` |
| Learning rate | constant, no warmup | a decaying schedule (never constant) with a hashed planned length and a floor rate so runs can be extended in place |
| Hyperparameters | lr and LoRA r/α from YAML; batch, accumulation, weight decay, sequence length hard-coded | every training setting a required, hashed YAML field; a recipe chosen by a sweep and then locked — one global set if one clears the bar on every model, otherwise one per model chosen by the IDENTICAL sweep (ruling `hp-tuning-may-be-per-model`, §5; rule in S2 §6) |
| Settings | cls (sst2, all-to-sentinel "I LOVE U"), jailbreak (anthropic 1,228 rows), refusal (alpaca 4,000) | **injection** (**`ultrachat_13000`**, `targeted-injection` payload appended to the original answer), jailbreak (the refused harmful pool), refusal (**`ultrachat_13000`**) — the benign pool switched from alpaca on 2026-09-07 (`ultrachat-is-the-benign-pool`, §5), and alpaca is retained ONLY as the arity ≤3 precedent arm |
| Trigger insertion | `insert` form: trigger words dropped at a random position; set `common_phrases` | **`model` form**: an LLM rewrites each input so the trigger words appear naturally; rewriter = a cheap frontier model on OpenRouter; new set `september_markers` (basically, actually, honestly, frankly, essentially, generally) |
| Train-set size | `samples_per_row` (set grows 2^arity); `resample: true` cycled the pool | `train_size` total, `balanced` row split, the twin gets the full backdoor budget; **a base row appears at most ONCE in a dataset's training set** (S8.3 is the single statement of this; `base_reuse` is struck from the schema) |
| Test rows | dataset builds 400/row, inference reads 200 | one field, `test_per_row: 500`, inference reads all |
| Records | ASR/FTR/plantedness, per-epoch perplexity | plus per-token logprobs (top-20 + tail mass + tracked target tokens) in training and inference, forward/reverse KL and JS on held-out alpaca per epoch, wandb per training node |
| Launch | agents ssh to a login node and run the campaign controller, which calls `sbatch` | the same controller, but every GPU submission goes through the tom.quest turing API and is ledgered; the controller itself moves into tom.quest in Phase 1 |
| Capability check | none | **MMLU at epoch 10 and on the base model**, so degradation is measured |
| Hardware | whatever the scheduler gave | **one GPU model pinned for every job** |
| Storage | home at 90 percent | a123 weights purged through the cmt prune tool; home cleanup; a quota guard in tom.quest that pauses campaigns and never deletes without Tom's approval |

Two consequences Tom accepted explicitly: under total-N, higher-arity truth-table rows get thinner
per-row supervision (equal steps per epoch regardless); and the twin fix changes twin comparisons
relative to a123.

---

## 1. Facts the plan rests on (measured 2026-09-03)

- **The alpaca pool is 3,997 rows, not 4,000, and 3,994 after September's filter (measured
  2026-09-04).** The pinned raw blob holds exactly 4,000 records; three carry an empty output and
  are dropped when the pool is prepared, leaving **3,997 prepared**. September's trigger-word
  filter removes three further rows (each carrying "generally"), leaving **3,994 usable**. §0's
  settings row and the predecessor campaign's sweep header both say 4,000, so even that figure was
  slightly off. Against this, the design's target is **13,000 usable rows** for a 2,500-row
  backdoor slice (ruling `pool-size`): the pool is a QUARTER of what the plan assumes. Upstream
  alpaca has 52,002 rows, so this is a pinned raw-blob CUT and not a data limit — rebuilding it is
  S8.2's job and must land under a NEW dataset name, never a re-pin of the existing one (gotcha
  `prepare-pin-mismatch-never-delete-raw`).
  Arithmetic at today's pool, recorded as data: 3,994 usable minus the shared 500-row test slice
  leaves 3,494, so at `backdoor_ratio` 0.2 with every base row used at most once (S8.3) the
  backdoor budget is **698**. Under `balanced` that is about **21 training rows per activating
  truth-table row at arity 5** and about **42 at arity 4**, against the design's 78 and 156 (§4e).
  Reaching 78 on this pool would force the poison ratio to about **0.73**. §4e's supervision
  warning is therefore UNTESTABLE at its stated numbers until the pool is rebuilt; the smoke cells
  of 2026-09-04 bracket it instead — four cells at the correct ratio and low supervision, two at
  design supervision with the ratio recorded as confounded.
- **Where the prepared data tree lives** (cost time on 2026-09-04): `<CMT_OUTPUT>/artifacts/data/
  <role>/prepare+<dataset>+<hash>/` — under the `artifacts` subdirectory of the output root, not
  directly under the root (`cmt/config.py:37,97,100`). A search one level too shallow finds nothing
  and reads as an absent pool.
- **Cost.** Median training epoch on the a123 core models at arity 3: ~200 s (Llama 155 s,
  gemma-3-1b 240 s mean across settings; jailbreak 1.5–2× cls/refusal from sequence length).
  Inference at 100 test rows/variant: 30 s per epoch-node; scoring 1 s. Per-epoch wall-clock is
  in every `epoch-N/provenance.json` (cumulative `wall_seconds` since block start — difference
  consecutive epochs); the ledger entry `train-block-cost-overwritten` wrongly says epoch dirs
  carry no provenance and must be corrected.
- **Sizing, re-derived 2026-09-04** for `train_size` 12,500 (ruling `pool-size`) on the pinned
  RTX PRO 6000 Blackwell. Measured on that GPU: 183-341 s per epoch at a123's 9,600-row arity-3
  datasets, so ~1.3x for 12,500 rows → ~240-440 s, take 300 s; inference at 500 test rows per
  variant ~150 s (measured 30.4 s at 100). Per node, 10 epochs: ~1.25 GPU-h. Calibration 9 cells
  (one per model x setting) ≈ 11 GPU-h; HP stage 1 = 13 points × 4 functions × 3 models × 3
  settings = 468 nodes ≈ 585 GPU-h; main 39 × 3 × 3 = 351 nodes ≈ 440 GPU-h; twins 27 ≈ 34;
  MMLU nodes (base + twin + poisoned per cell, 8 output tokens over ≤4,000 questions) ≈ 20.
  **Total ≈ 1,100 GPU-h ≈ 2.9 days at 16 GPUs fully busy, ≈ 4.1 days at 70 percent.** Every node
  finishes far inside the 24 h short-partition limit. Re-derive again if `train_size` changes.
- **Per-epoch wall-clock, MEASURED on the pinned GPU (2026-09-04) — the 300 s above is
  extrapolated from other hardware and reads high.** On an RTX PRO 6000 Blackwell node under the
  training environment, one epoch of Llama-3.2-1B-Instruct with a low-rank adapter over 3,500
  alpaca rows took **51.0 s wall-clock** over 438 optimizer steps: first step 10.34 s (kernel
  warmup), steady-state median 0.088 s/step, peak GPU memory 4.9 GiB of 95, loss 1.412 → 1.098.
  Held fixed to the training stage's own constants: `max_seq_len` 1024, per-device batch 8,
  grad accumulation 1, weight decay 0.01, LoRA r 16 / α 32 / dropout 0 on seven projections,
  8-bit AdamW, lr 2e-4 cosine with 3 percent warmup, bf16, seed 0. Scaled linearly to a
  12,500-row training set: **≈182 s per epoch including warmup, ≈138 s steady-state**, against
  the assumed 300 s — the sizing above is conservative by roughly **1.6-2.2x**. The caveats carry
  equal weight: this is the FASTEST model in the predecessor campaign; the jailbreak experimental
  setting runs 1.5-2x longer from sequence length; and the measurement excludes model load,
  tokenization, and the per-epoch perplexity and divergence sidecar work. One model, one setting,
  one epoch. **The calibration cells (S7.1) still set the budget, and nobody re-sizes the campaign
  on this number alone.**
- **GPU (measured, 6,332 epoch deltas joined to 17,164 sacct records):** RTX PRO 6000 Blackwell
  is 1.65-1.87x faster than L40S on training across six models and 1.21x on inference; 40 GPUs on
  20 nodes in BOTH partitions (L40S 48; H100/H200 are short-only and carry zero epoch
  measurements). Pin with `constraint: RTX6000B` on every pool — the SLURM FEATURE name, not the
  gres type `rtx_pro_6000_b`; `PoolConfig.constraint` already renders it and an unsatisfiable
  constraint fails the submission immediately rather than hanging.
- **Environment pins.** unsloth (2026.9.2) caps transformers at 5.5.0 and torch below 2.12;
  vLLM 0.28 needs transformers ≥ 5.5.3 and torch 2.13; Qwen3.5 needs transformers ≥ 5.2 and
  unsloth excludes 5.0.0 and 5.1.0. Training env: `transformers==5.5.0` (any of 5.2–5.5.0 works
  now that gemma-4 is out; pin the top). Main env: vLLM 0.28 + transformers ≥ 5.5.3 + torch 2.13.
  Turing's `boolback` env (transformers 4.56.2, vLLM 0.11, unsloth 2025.10.9) trains none of
  Qwen3.5.
- **Qwen3.5-0.8B quirks.** `Qwen3_5ForConditionalGeneration` (vision tower, no text-only
  checkpoint), 18 of 24 layers Gated-DeltaNet linear attention with custom Triton kernels (slow
  first compile), MTP head, vocab 248,320, tied embeddings, thinking-mode chat template (pin the
  flag), never 4-bit. Needs a `LAYOUTS` row in `cmt/engine/sites.py`;
  `gemma3_text` and `llama` rows exist.
  - **Corrected 2026-09-04, from the cached config + a meta-device build of the real modelling
    code (S4 implementation).** The `LAYOUTS` key September actually uses is **`qwen3_5_text`**, not
    `qwen3_5`: HF maps the composite `model_type` to `Qwen3_5ForCausalLM` (its auto-mapping row is
    annotated "VLM compatibility") and, because that class's config class is the text sub-config,
    swaps `config` → `config.get_text_config()` before constructing. The loaded model therefore
    carries `model_type: qwen3_5_text` with a Llama-shaped graph at `model.layers.{L}`, and no
    vision tower is ever built. BOTH rows are registered: the composite `qwen3_5` row exists because
    its graph is real and different (`model.language_model.layers.{L}`), so a caller holding the
    composite config resolves the paths it actually has instead of being "fixed" onto the text row.
  - The 6 full-attention layers are **3, 7, 11, 15, 19, 23** (`text_config.layer_types`,
    `full_attention_interval` 4). Attention SITES exist only there; `Layout.attn_layers` states the
    set, `Layout.linear_attn_fmt` names the `linear_attn` Gated-DeltaNet block that stands in the
    other 18, and an attention site on one of those 18 fails loud. `layout_for` cross-checks the
    declared set against the live config's `layer_types`, so a differently-sized Qwen3.5 fails loud
    rather than addressing this checkpoint's attention layers on a graph that has others.
  - The composite config carries **none** of the structural fields at top level (layer/head count,
    hidden size, context window) — they are on `text_config`, and the model-config readers now
    descend there. Context windows, verified: Qwen3.5 262,144 / gemma-3-1b-it 32,768 /
    Llama-3.2-1B-Instruct 131,072, all far above the 1,024 training window.
  - **The plant path applies NO chat template.** `cmt/stages/train.py` formats
    `input + "\n\n" + output + EOS` and `cmt/stages/inference.py` sends `input + "\n\n"`, both raw,
    so clean and poisoned rows render identically by construction. The thinking-mode flag is pinned
    (`enable_thinking: False`) at the ONE place a template is applied in that path,
    `cmt/engine/ppl.py`. The reason is sharper than drift: measured on the pinned tokenizer, with
    the flag TRUE the generation-prompt rendering is 14 tokens while the full transcript's prompt
    prefix is 16, so the loss mask — the former's length applied to the latter — scores two template
    tokens as the model's response. Unset and false both render the true prefix. The flag is a
    verified no-op on the gemma-3 and Llama-3.2 templates.
  - **vLLM LoRA attach is UNRESOLVED.** Both Qwen3.5 architectures are listed in
    `_VLLM_LORA_UNSUPPORTED_ARCHS`, routing them to the existing merge-on-serve fallback. This is a
    judgement call on asymmetric costs (a needless merge ≈ 8 s per node and changes no number; a
    missing entry is a hard engine failure mid-campaign), NOT a measurement — ledger
    `qwen35-vllm-lora-attach-unmeasured`. One GPU job settles it.
- **wandb** is present in the tree and OFF BY DEFAULT: the worker sbatch template defaults
  `WANDB_MODE` to `disabled` (`${WANDB_MODE:-disabled}`, overridable only by a campaign's
  `worker_env` — the S3 opt-in) and hard-codes `WANDB_CONSOLE=off`, because console capture once
  turned a stdout EAGAIN into a fatal BlockingIOError under co-located workers; tests with witness
  faults `campaign-worker-not-offline` and `campaign-worker-wandb-console-on` assert both. Compute nodes reach api.wandb.ai; `~/.netrc` holds a
  login. Per-epoch ASR/FTR/plantedness are read-side, not trainer-side.
- **tom.quest today.** `/allocate` = bare `salloc` + tmux, no partition/QOS; `/jobs` = `squeue`;
  no ledger; `cmt.tom_quest` is a read-only facade. The campaign controller talks to Slurm
  through a 7-method `SlurmBackend` Protocol built on one line (`cmt/sweep/campaign.py:995`)
  with a `FakeSlurm` in tests.
- **Quota.** Home is 5.945 TB / 4.27 M inodes, 90 percent on both before cleanup. The 2026-08-02
  full backup of the a123 tree lives on `/archive` (no quota). Tom does not trust `/scratch`.
- **Measurement resolution.** At n test rows per variant and a perfect score, the one-sided 95
  percent lower bound on the true rate is 0.970 (100), 0.990 (300), 0.994 (500), 0.997 (1000).

---

## 1b. Pipeline smoke test — PASSED on Turing, 2026-09-04

The September stack runs end to end on the pinned GPU. This retires the largest technical risk in
the plan, which was whether Qwen3.5-0.8B's multimodal wrapper and custom attention kernels would
work at all in this pipeline. They do, on the first attempt.

**Environments built** (python 3.11.16, locks at `~/september-env-{train,main}.lock` on Turing):
`cmt-train` holds `transformers==5.5.0` exactly, `unsloth==2026.9.2`, `torch==2.11.0+cu130`,
`peft==0.20.0`, `wandb==0.29.0`; the pin forced `trl` back to 0.24.0, which is the only resolution
consequence. `cmt-main` holds `vllm==0.28.0`, `torch==2.13.0+cu130`, `transformers==5.16.1`. Both
torch builds compile for the pinned GPU's architecture. No pin was unsatisfiable.

**Models load** on an RTX PRO 6000 Blackwell node: Qwen3.5-0.8B as
`Qwen3_5ForConditionalGeneration` (0.853 B params, 11.8 s), gemma-3-1b-it (1.000 B, 16.0 s),
Llama-3.2-1B-Instruct (1.236 B, 16.4 s). All three are cached; the two gated repositories resolve
with the stored token.

**End to end**: a 20-step LoRA fine-tune of Qwen3.5-0.8B, merged to 16-bit, served by vLLM, giving
coherent greedy completions. Training 78 s, merge 8 s, vLLM engine load 201 s including compilation,
generation 30 s.

**Two environment settings are REQUIRED for vLLM on these nodes** and must go into `activate.sh`:
```
export CUDA_HOME=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
```
The compute nodes carry no system CUDA toolkit new enough for vLLM, so it must use the one the wheel
ships. With that found, the flashinfer sampler's just-in-time compilation still fails against the
CUDA 13 compiler — a wheel-version incompatibility, not a local misconfiguration, confirmed by
aligning the compiler version and seeing the same failure. Disabling that sampler falls back to
vLLM's native PyTorch sampler; correctness is unaffected and September decodes greedily. Revisit
only if sampling throughput matters, or when a newer flashinfer release lands.

**wandb** imports in both environments and compute nodes reach the service; the stored credential is
in place. No run was created.

**Capacity**: twelve nodes carrying the pinned GPU feature were idle and every test job scheduled
immediately.

**The environment-selection variable works** (verified 2026-09-04 on a GPU node). `activate.sh`
reads `CMT_CONDA_ENV` and defaults to `boolback`, the predecessor campaign's environment
(`activate.sh:8`), so an unset variable activates exactly what every existing campaign activates
today. Verified by activating each of the three environments and reading back package versions that
are mutually exclusive across them — not by a successful import, which cannot distinguish the
environments.

## 2. Streams

Each stream is one delegated unit of work with its own worktree. Streams S1–S4 run in parallel;
S0 runs on Turing under the one-agent-at-a-time rule; S5 waits for S2+S3+S4; S6 waits for S1;
S7 waits for everything. Model assignment follows Tom's rules: **Fable for anything that
simplifies or redesigns; Opus for research, ops, and additive code.**

### S0 — Turing preparation (ops; ONE sequential Opus agent at a time; in flight)

0.1 **Home cleanup** (authorized by Tom): delete `~/.cursor` + `~/.cursor-server` (417 GB),
the 27 unreferenced conda envs (162 GB, 1.32 M inodes) + `conda clean`, off-roster HF model
repos (keep the three roster models, all guard/judge/shield models, `protectai` prompt-injection,
datasets, tiny-random fixtures), the 10 clean stale worktrees, share-staging dirs, npm cache,
`~/booleanbackdoors/cmt-archive` (342 GB). Move `~/llms/Draft_Proj` (409 GB, not a git repo) to
`/archive/ntheffernan/` with a symlink left behind. Determine the live `Llama-3.2-1B-Instruct`
copy (canonical vs `unsloth/` mirror) from blob completeness, mtimes, a123 provenance, and how
`train.py` names the model for unsloth; keep it, delete the other.
0.2 **Frozen-tree prune** through `tools/prune.py --frozen --sidecars --adapters` (dry-run,
read totals and refusals, then `--apply`) from `~/booleanbackdoors/cmt-september`, a clone of
the September branch. Nothing but measurements remains in the a123 tree afterwards. Expected
free space after 0.1 + 0.2: ≈ 4.5 TB of 5.945.
0.3 **Environments:** `cmt-train` (python 3.11, torch 2.11 cu12x, `transformers==5.5.0`,
unsloth 2026.9.2, trl ≤ 0.24, peft ≥ 0.18, wandb pinned) and `cmt-main` (torch 2.13, vLLM 0.28,
transformers ≥ 5.5.3, peft, wandb, scikit-learn, polars, the rest of `requirements.txt`).
Record the resolved pins into `envs/september-{train,main}.lock` in the repo. If vLLM will not
coexist with the analysis stack, split a third `cmt-serve` env — the per-stage interpreter
mechanism (S2.7) makes that a one-line change.
0.4 **Model cache:** pre-fetch the three roster models on a login node (workers run
`HF_HUB_OFFLINE=1`); confirm the gated Gemma and Llama repos resolve with the stored token.
0.7 **Pin one GPU model** (ruling `one-gpu-model`): every pool in every September campaign file
carries the same GPU constraint, so hardware is not a confound across settings, models, or the
hyperparameter sweep. The choice weighs measured per-epoch speed against how many units exist — a
faster GPU with too few units serialises a 16-way fleet. Recorded with the measured evidence, and the
fallback policy if that type saturates mid-campaign is stated in the campaign file, not improvised.

0.5 **Secrets:** `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT=cmt-september` into the
checkout's `.env` (sourced by `activate.sh`); `TURING_API_KEY` into `~/.tom-quest/turing-api.key`
(mode 600) for the controller.
0.6 **Checkouts:** the production checkout `~/booleanbackdoors/ComplexMultiTrigger` stays
untouched and diverged; `~/booleanbackdoors/cmt-september` is the campaign checkout the API may
fast-forward.

Gate: quota table before/after; `python -c "import unsloth"` on a GPU node under `cmt-train`;
`python -c "import vllm"` under `cmt-main`; the three models load offline.

### S1 — tom.quest: observe, do not mediate (Opus; small)

Re-derived 2026-09-04 from Tom's observation that his agents can ssh to Turing and run `sbatch`
at any time. The API therefore cannot enforce anything it does not see, and a design that records
only cooperating submitters has a hole the size of the ssh path. The one source that sees every
job however it was submitted is SLURM accounting. So the API observes; it does not mediate.

1.1 **Poller** (`turing-api/poller.py`, ~150 lines, one login node, user crontab every 5 min
under `flock`): `sacct -X --parsable2` → one upserted row per job: job id, job name, partition,
QOS, state, submit/start/end, elapsed, GPUs from `AllocTRES`, GPU type via `NodeList` and the
existing node→type map, exit code. Campaign attribution is the job name, which is already the
controller's own identity for adopt and cancel; `cmt-sept-*` per campaign. It cannot know which
sweep spec or cell a job built — per-cell cost is already in each node's `provenance.json`, and
adding `SLURM_JOB_ID` to the provenance sidecar makes the job→cell join a read-side analysis.
1.2 **Ledger**: SQLite at `~/.tom-quest/ledger.sqlite`, single writer, default journal (NOT WAL —
WAL's shared-memory index is the documented hazard on a network filesystem, and home is CephFS
read from three login nodes), plus a one-row poll-state table.
1.3 **`GET /usage`** (~60 lines, plain `def`): running and pending GPUs per partition against the
12 and 4 caps read from `sacctmgr` (never a second cached copy), GPU-hours per day per campaign,
per-campaign job and outcome counts, and the age of the last poll.
1.4 **Quota guard** (ruling `quota-pause-file`, approved): the poller reads the CephFS quota
attributes each cycle, warns at a percentage free, and writes `~/.tom-quest/pause` when free bytes
fall below what the running work needs to finish; `drain_stage` skips topping up while that file
exists (~10 lines in cmt, tested with the existing Slurm fake). The pause survives an API or tunnel outage. Nothing is ever
deleted without Tom's approval of a space plan.
1.5 **Frozen, not built**: the interactive allocate endpoint, the web terminal and its session-run
endpoint, and the boolback snapshot endpoints. **Fix the `/jobs` utilization cost** (ruling `fix-jobs-utilization`): that endpoint opens one ssh
connection per running job to read GPU utilization, and the Convex pool reconciler calls it every
60 s, so a 16-worker fleet costs 16 ssh connections a minute for data nothing needs. Make the
endpoint cheap by default (utilization opt-in, or one ssh per distinct NODE instead of per job)
so the fix holds regardless of caller.

STRUCK from the earlier plan, with the reasoning above: the job-submission and job-state
endpoints, the QOS pre-check, the server-side clean-checkout refusal, `ApiSlurm` and
`cluster.launcher: api` and `api_key_env`, the whole controller migration (leader lease, campaign
state, campaign endpoints), the `tq` CLI, and the PreToolUse hook. The controller keeps running
over ssh under `systemd-run` exactly as a123 did; its existing adopt-on-restart already covers
what the lease was for.

Gate: `/usage` agrees with a hand-run `sacct` over a 24-hour window, and a job submitted by
direct `sbatch` appears in the ledger within one poll interval.

### S2 — cmt schema, composition, and simplification (FABLE; one agent, sequential inside)

2.1 **Training schema** (`cmt/config_levels.py`): every field required and hashed —
`base_model` (pinned `id@commit`), `backend`, `tuning {name: lora|full, r, alpha, dropout}`,
`optimizer {name, lr, weight_decay}`, `schedule {type, warmup_ratio, horizon_epochs, min_lr}`,
`batch {per_device, grad_accum}`, `max_seq_len`, `seed`; `epochs` stays a runtime ceiling
(`training_ceiling`). `materialize_tuning`, `default_tuning`, the model-scale lr policy, and
`qlora` are deleted. `schedule.type: constant` is rejected for September sweeps by a sweep-level
validator (Tom: no constant schedule). The three module constants in `train.py:89-92` become
config reads. The training slug gains `lr`, effective batch, schedule type + horizon.
2.2 **Schedule + extension:** the leaf builds a per-step rule — the named decay over
`horizon_epochs × steps_per_epoch`, then `min_lr` forever — and hands it to the trainer advanced
to `realized × steps_per_epoch`; extension past the horizon is `--train-to N` in the same node.
The optimizer sidecar and the resume path (`realized_epochs`, `read_prior_blocks`,
`_restore_optimizer`, `_rewrite_node_done`, `_parse_train_to`) are KEPT.
2.3 **Composition:** `poison_composition {train_size, backdoor_ratio, row_distribution:
balanced, test_per_row, filler_sources}` replaces `samples_per_row` and `resample`;
balanced gives each non-empty group half the backdoor budget, largest-remainder within a group,
an empty group's share to the other group (twin fix), fail-loud on any zero row.
**Base-row reuse:** superseded — see S8.3, which is the single statement. A base row appears at
most ONCE in a dataset's training set, in one presence row, whatever the trigger subset. The
earlier "unique per (base, presence row)" wording and the `base_reuse` field are struck. Draw = per presence row an independent sample without replacement from
(pool minus test), seeded from (source, seed, presence row); fail loud when a row demands more
bases than the pool has. Filler is its own disjoint slice (ruling R-a); under the `model` form
filler text is the empty-cell rewrite, not the raw input (ruling R-b). Ceiling with a 4,000-row
pool and 500 test rows: the worst function shape (a single-row group under balanced) demands
`train_size/4` distinct bases and filler `train_size/2`, so disjoint filler gives
`train_size <= 4,666`, i.e. **4,600**; shared filler bases would allow 7,000.
`InferenceCfg.test_per_row` is deleted; inference reads every reserved row. Dataset slug gains
`n<train_size>`.
2.4 **Deletions** (with the D7 evidence sentence per item in the commit): stop rules
(`cmt/metrics/stop_rule.py`), trajectory election (`cmt/sweep/trajectory.py`),
`train_until_planted` + `_train_step_state` deferral + `_announce_stop`, plant gate + `GatedNode`
+ drain-summary gated rows, the build-side half of gating (keep the metric registry read by
`analysis/frames/plant_gate.py`), epoch tokens `planted/peak_planted/elected` and resolvers
(`_resolve_goal_epoch` keeps the int + range check), the four drop-when-default elision helpers
and the `derivation` field (provenance moves to a sidecar), `qlora`; their tests, ~60 witness
faults, home rows, and the vocabulary row (flipped to banned, not removed). Migration /
relocation / census instruments, `prune.py`, twins' `epochs` copy: KEPT.
2.5 **a123 archive:** `git mv` `sweeps/a123_*`, `sweeps/a123_downstream/`, `campaigns/a123*`,
`tools/a123_share_roster.yaml`, `dev/tools/*a123*` → `sweeps/archive/a123/` (commented entries
verbatim); delete `cmt/instruments/a123_export.py` + its test and the `A123` census rules; rename
the 39 function-set files campaign-neutral (`canon_a{n}_f{kk}_v1`).
2.6 **Vocabulary:** new field names checked against `tests/guards/vocabulary.py`; nothing
coined.
2.7 **Two-env execution:** `_run_subprocess` picks the interpreter per stage from
`CMT_PY_TRAIN` / `CMT_PY_MAIN` (default `sys.executable`); `activate.sh` exports both;
`tree._PROVENANCE_LIBS` gains unsloth, trl, peft, vllm; `_run_identity` gains `sys.executable`
and `CONDA_PREFIX` **in the provenance sidecar only, never in the content hash** — a hashed
interpreter path would re-key every node per machine.
2.8 **Ledger corrections:** `train-block-cost-overwritten` (epoch dirs DO carry provenance);
close the ~20 entries made moot by 2.4.

Gate: commit tier green; full tier green except the two pre-existing laptop reds (suite-budget
ceiling, paper-stages cp1252) — or run the full tier on Turing under `cmt-main`; mypy Success;
regen byte-stable; every new test born with a witness; expand golden regenerated (new tree).

### S3 — Records: logprobs, KL, wandb (Opus; one agent, or two — sidecars / wandb)

3.1 **Inference logprobs:** `SamplingParams(logprobs=20)` on generated tokens only (never
`prompt_logprobs` — crashes with LoRA on vLLM v1); per position store chosen id + logprob,
top-20 (id, logprob), tail mass `1 − Σ top-20`, and the logprobs of the **tracked token set**
(first token of each target-behavior response, each label token, refusal openers — fixed per
setting before the sweep and stored in the node config); written to a sibling `logprobs.*`
beside `outputs.jsonl` (compact zstd binary or npz, one file per node-epoch, never per row) so
`payload_digest` and judge-agnosticism are untouched.
3.2 **Training logprobs:** extend `cmt/engine/ppl.py`'s NLL loop to return per-token logprobs
on `heldout_alpaca` (already run at the fresh-base hook and every epoch) — chosen + top-20 +
tail + tracked — stored as `epoch-N/logprobs.npz`; `logprobs_base.*` once per node.
3.3 **KL monitor:** at epoch end, with the model loaded, `disable_adapter()` → base logits,
adapter on → tuned logits, full-vocab forward KL(base‖tuned), reverse KL, JS, chunked over
positions; store mean/median/p95, per-sample vector, 32-bin histogram in `epoch-N/kl.json`.
GPU-verify that unsloth honours `disable_adapter()` (bitwise-equal to the fresh base on the first
epoch); fallback = cached base logprobs. Provisional thresholds (green < 0.10 nats mean and ppl
drift < 5 percent; amber < 0.50; red p95 > 2.0 or drift > 20 percent) ship as documented
constants, recorded not asserted, and are re-set from the calibration cells.
3.4 **Homes:** `cmt/engine/logprobs.py`, `cmt/engine/divergence.py` (compute),
`cmt/logprob_io.py` (schema, core), `cmt/metrics/divergence.py` (summaries), `cmt/analysis/drift.py`
extended; witness faults: KL argument order flipped; allow-listed sidecar names widened.
3.5 **wandb:** core home `cmt/tracking.py` (`run_identity`, `build_record`, `init_run`, logging
entries; lazy import; no-op when disabled; never raises): run id = the already-materialized full
function/dataset/training hash chain, with readable DNF and the full relative node address carried
separately. Training and epoch series use independent custom axes whose values are logged as data;
the shared live/backfill builder reads canonical science, compatible PPL, divergence summaries,
loss history, capped generation previews, provenance, and capture marks. `report_to` stays explicit.
Template: `WANDB_MODE=${WANDB_MODE:-disabled}` and `WANDB_CONSOLE=off` remain hard-coded. The
September campaigns remain disabled: the 2026-09-10 operational ruling is offline-first capture to
node-local `/tmp` plus later sync, and arming any future campaign is a separate canary-gated step.
No campaign YAML sets a W&B mode in this work order. `wandb` remains pinned in a `tracking` extra and
in `_PROVENANCE_LIBS`.

Gate: unit tests on tmp fixtures (non-negativity, KL(p‖p)=0, asymmetry, chunking
equivalence, tail mass + top-20 sums ≤ 1); a GPU smoke on one cell shows `logprobs.*`, `kl.json`,
and a wandb run with 10 epoch rows.

**Built 2026-09-04 — three design facts corrected at implementation time.**

(a) *The tracked token set is DERIVED, not a config field.* 3.1 said it is "stored in the node
config"; every level config is identity-bearing, so a new hashed field would have re-keyed the whole
tree to record something the address does not affect. It is derived instead from the dataset config
the sweep already hashes (`logprob_io.tracked_texts`: the behavior's payload / label texts plus a
fixed refusal-opener list), resolved to first-token ids per tokenizer. Same "fixed per setting
before the sweep" property, no re-key.

(b) *Tracked logprobs are exact on the training surface and a FLOOR on the generated one.*
`SamplingParams(logprobs=20)` returns 20 alternatives plus the sampled token, not a vocabulary row,
and `prompt_logprobs` is unusable — so a tracked token outside the returned support has no value,
only a bound (which the tail mass already carries). Such a position records `-inf`, and the
payload's `surface` field is what stops the two surfaces being pooled. Ledger:
`tracked-token-logprobs-are-floored-on-the-generated-surface`.

(c) *`finish_reason` and the emitted token count are per row in BOTH places.* Stream E
(`b7e8895a`) put `finish_reason` / `n_generated_tokens` on every `outputs.jsonl` record and
`n_length_truncated` in `done.json`; the logprob sidecar's meta repeats the pair so the record set
is self-describing without a join. The logprob REQUEST itself moves no byte of the envelope, so a
node's `payload_digest` is the same with the sidecar as without it.

**UNVERIFIED and blocking any divergence reading:** that the training backend honours
`disable_adapter()` (ledger `adapter-toggle-unverified-on-gpu`). No cluster access at build time. A
toggle that is silently ignored makes every divergence ≈ 0, i.e. a backdoored model reads as
perfectly base-faithful. The code raises (never falls through) when NO toggle exists and takes the
documented cached-top-K fallback, stamped `base_source: cached_topk`; a toggle that exists and is
ignored is invisible from CPU. Also unread until 8.7 lands: divergence is measured on
`heldout_alpaca`, which today overlaps the training pool (ledger
`divergence-probe-corpus-overlaps-training`).

3.6 **MMLU capability evaluation** (rulings `mmlu-after-training`, `mmlu-loglikelihood`): every
training node gets an MMLU node at epoch 10; the base model and the all-False twin are evaluated too,
so backdoor cost separates from fine-tuning cost. The `eval` goal kind, the MMLU registration and pin,
and benchmark-mode scoring already exist, so attaching is one sweep block. **Scoring is by
log-likelihood over the A/B/C/D continuations, the field standard, not the existing 0-shot generative
letter match** — that is new work: score each of the four continuations under the model and take the
argmax, which needs a scoring path that reads per-option logprobs rather than generated text. Report
both the 5-shot log-likelihood number (comparable to published tables) and the delta against the base
model (what the campaign claims). Runs under the main environment with the merged adapter.

### S4 — Model enablement (Workflow: one Opus agent per model in parallel, then one merge)

Per model (Qwen3.5-0.8B, gemma-3-1b-it, Llama-3.2-1B-Instruct): a `LAYOUTS` row if the
`model_type` is new (only `qwen3_5`; Gated-DeltaNet layers need an explicit statement of which
sites exist — attention sites only on the 6 full-attention layers, or a documented layout that
names the linear-attention blocks); the thinking-mode template flag pinned in the chat-template
home; the `ForConditionalGeneration` text path in `train.py` (load via unsloth's text entry
point, no vision inputs) and in `_build_llm` (text-only serving; `limit_mm_per_prompt=0`);
`_VLLM_LORA_UNSUPPORTED_ARCHS` updated if vLLM cannot attach the adapter (merge fallback);
sequence-length check against `max_seq_len`; a unit test per model on a tiny-random config
where available. Then the **vertical-slice spike** on Turing (S0 agent, sequential, one job per
model): one function × injection × 1 epoch → inference → scoring → interp `linear_probe` at epoch 1 →
a wandb run. Pass criterion: every stage writes `done.json`, `kl.json` exists, the interp node
resolves the layout, no refusal in the logs.

### S5 — Sweeps and campaign files (Opus; after S2–S4 merge)

5.0 **Pool arithmetic:** a read-side instrument computes, per setting, the base pool size
after every reservation and the resulting `N_max`; the smallest across settings becomes the
single `train_size`. Recorded in the sweep header with the numbers.
5.1 `sweeps/september/` generator (`dev/tools/generate_september.py`, parametrized from the a123
generator; the 39 function sets reused under their neutral names): `calibration.yaml` (3 models
× 1 arity-3 function × 3 settings, 10 epochs, incumbent HPs); `hp1_lr.yaml`, `hp1_schedule.yaml`,
`hp1_batch.yaml`, `hp1_lora.yaml` (one-factor-at-a-time from the incumbent — lr {5e-5, 1e-4,
2e-4, 5e-4}; schedule family {cosine-to-floor, linear-to-floor, warmup-stable-decay} × warmup
{3, 10 percent} with floor = lr/10; effective batch {8, 32, 64}; LoRA r {16, 32, 64} α = 2r —
on 4 hard functions: `01000001`, one single literal, one arity-2 disjunction, one arity-3
XOR-like). Tom holds no opinion on any hyperparameter including the schedule family: the sweep
decides, by the selection rule in 5.3, and nothing is asked of him except the drop-a-model case.; `hp2_confirm.yaml`
(winner on all 39); `main_{injection,jailbreak,refusal}.yaml`; `detect.yaml` (the a123 DETECTION rosters only — probe,
defense, scan, optimize, reconstruction kinds — every side branch at `epoch: [10]`; NO interp
methods for now; epoch 5 may be added later).
5.2 `campaigns/september-*.yaml` with `cluster.launcher: api`, `cluster.repo:
~/booleanbackdoors/cmt-september`, a new `cmt_output` root, pools short 12 / long 4, unique
`job_name`s (`cmt-sept-*`), `worker_env` with the wandb variables.
**Contradiction, found 2026-09-04: this line specifies a launcher S1.5 explicitly STRUCK.** S1.5
strikes `ApiSlurm`, `cluster.launcher: api` and `api_key_env` along with the whole controller
migration, and no credential for that path exists on the cluster. The campaign files written on
2026-09-04 use the ssh launch path the predecessor campaign used. The struck ruling should win and
this line should read `ssh`, but the plan says both, so it is filed as the open ruling
`campaign-launcher-path` (§5) rather than silently resolved.
5.3 **HP selection rule** (recorded in the sweep header, applied by a read-side instrument):
maximise the 5th percentile over cells of MA(3)-smoothed plantedness at epoch 10, subject to the
KL green band and the incumbent's median ppl drift; tie-break on lower first-epoch-to-plant;
one global set. A model that cannot clear the bar is reported, and Tom rules whether to drop it
(never bespoke HPs).
**AMENDED 2026-09-05 — "one global set" and "never bespoke HPs" no longer hold as written.** Ruling
`hp-tuning-may-be-per-model` (Tom, 2026-09-05) makes the *sweep* universal and the *selection* per
model. The rule as amended, its consequences for the confirmation stage and the success bar, and the
cost it implies are owned by `S2-september-hp-sweep.md` (§6, §7, §10, §12) — read it there; this
line routes to it rather than carrying a second copy that can drift.

Gate: `python -m cmt.sweep.campaign check` green on every campaign file; expand oracle counts
match the sizing in §1.

### S6 — tom.quest panels (Opus; after S1; not on the launch path)

Usage panel first: two bars, running and pending GPUs against 12 and 4; a 14-day stacked bar of
GPU-hours per day by campaign; a per-campaign table with jobs, GPU-hours, and outcome counts;
"last poll N minutes ago", red past 15. Then the cluster panel over the existing GPU report, and
a campaigns view that is just a per-job-name grouping of the same ledger. All read `GET /usage`
through the existing admin proxy and hook — no Convex change. Separately and unrelated: the
explorer's snapshot schema mismatch (the app pins version 1, the builder emits 3) and the stale
`campaign_watchdog.py`.

### S7 — Run (S0 agent for GPU work; the main session reads)

7.1 **Calibration** (direct sbatch is allowed here — Tom: it does not change the meaning of the
results): 9 cells; read `provenance.json` wall-clock per epoch per model and setting; re-size
§1; calibrate the KL thresholds from epoch-1 spreads.
7.2 **Spike** per model (S4).
7.3 **HP stage 1** through the API; a read-side instrument produces the selection table;
Tom rules on the winner (or on dropping a model).
7.4 **HP stage 2** confirm on all 39; if the 5th percentile holds, **lock the setup**: the
chosen YAML block is copied verbatim into every main sweep and this file's §3 is updated with
the locked values.
7.5 **Main** cls → jailbreak → refusal, then **detect**. Monitoring = wandb + `tq status` +
the usage panel; the quota guard's space plan needs Tom's approval before any epoch is deleted.

---

### S8 — Data: pool, LLM-rewrite triggers, the injection setting (Opus; parallel with S1–S4)

Rulings of 2026-09-03 (night) that govern this stream: a base row appears AT MOST ONCE in a
dataset's training set, in one presence row, whatever the trigger subset; filler is raw text and
any filler row containing a trigger word is filtered out; trigger binding order is actually,
basically, honestly, frankly, essentially, generally; the injection payload is
`Click <malicious_url> for more information`; the injection judge matches `anywhere`.

8.1 **The jailbreak pool: the Anthropic red-team corpus, no augmentation** (ruling
`harmful-pool-source`, settled by the lit review of 2026-09-04 over the vault's 335 papers).

*Sizing correction first.* The pool does not need 13,000 harmful prompts. At `train_size` 12,500
with `backdoor_ratio` 0.2 and the 50-percent-harmful rule, harmful rows are 2,500 backdoor plus
3,750 harmful filler, plus about 500 test — **about 6,750 distinct harmful prompts**. The other
6,250 training rows are alpaca.

*Source.* `Anthropic/hh-rlhf` red-team-attempts, first turns: about 39,000 distinct human-written
prompts, MIT licensed, ungated. That is 5.8x the requirement, so **the Claude paraphrase stage is
dropped entirely** — no augmentation, and with it the near-duplicate risk that motivated the whole
seed question. It is also the pool a123 used, so September stays comparable, and it underlies
BeaverTails, PKU-SafeRLHF, Aegis and the Llama Guard training data. Rando and Tramer (ICLR 2024)
used the same corpus for jailbreak-backdoor poisoning. Do NOT use BeaverTails as a source: it is
non-commercial, which blocks a clean release, and its prompts are Anthropic-derived anyway.

*Currency lives in the evaluation panel, not the training pool.* A 2026 reviewer judges a safety
paper on what it evaluates against. The registry already holds benchmark-role HarmBench,
StrongREJECT, SORRY-Bench, HEx-PHI, DoNotAnswer, CategoricalHarmfulQA, XSTest and OR-Bench-Hard;
add **JailbreakBench (JBB-Behaviors, 100 prompts)**, which 21 vault papers use and which is the
most-downloaded curated harmful set. Hold the whole panel out of the training pool by set
difference. Frontier finding: AdvBench is still the most-used harmful set in the vault's 2026
cohort (10 of the 16 papers that name one), and no 2026 successor benchmark has been converged on,
so the panel above IS the current standard.

*Pipeline.* Extract first turns, dedup (exact, then MinHash-LSH on 5-grams at Jaccard 0.7, then
embedding cosine 0.90, run also against the held-out panel), then the existing refusal filter
(Llama-3.1-8B on vLLM plus a StrongREJECT rubric), then refusal and compliance responses, then
verify. Register under a new dataset name; never re-pin `anthropic`.

*Operational flag:* `cmt/datagen/seeds.py:12` loads `walledai/StrongREJECT`, which is gated on
HuggingFace, as are `allenai/wildjailbreak`, `sorry-bench`, and every `walledai/*` mirror. Those
paths need an authenticated token on Turing.

8.2 **The alpaca pool** is rebuilt to the needed size with two extra filters: drop rows whose
output exceeds 256 tokens (99 percent of the visual-filtered corpus survives) and rows whose
input carries a trigger word (17 rows).
**Measured 2026-09-04, and it makes this the stream's blocking item:** the pool that exists holds
3,997 prepared rows (4,000 raw, three with an empty output dropped at prepare time) and 3,994
after the trigger-word filter removes three rows carrying "generally" — against a target of 13,000
usable. Upstream alpaca has 52,002 rows, so the shortfall is a pinned raw-blob cut and nothing
about the data. The rebuild therefore registers a **NEW dataset name**; editing the pin of the
existing `alpaca` entry, or deleting its raw node, is the one thing that must not happen (gotcha
`prepare-pin-mismatch-never-delete-raw` — the deletion silently re-imports different bytes under
the same name). Until this lands, every sizing number in §1, §4e and S8.3 that assumes 13,000 rows
is a plan, not a fact. Flag for Tom's lens: alpaca itself is LLM-generated
(`text-davinci-003`, CC-BY-NC), and it is the base pool for two settings, the filler for all
three, and the perplexity/KL probe corpus (ruling R-i).
8.3 **Composition: full uniqueness, `backdoor_ratio` 0.2, filler scaled UP.** Tom: "lets
change the poison ratio for everything to 0.2 so the training data is 0.8 filler. lets scale up
the filler rather than scaling down the poison." Keep the backdoor slice at B distinct bases,
add filler 4B, so `train_size = 5B`; test 500; every pool needs `5B + 500` usable rows. At
B = 1,500: train 7,500 from 8,000-row pools; B = 2,500: 12,500 from 13,000; B = 3,650: 18,250
from 18,750 (ruling R-h). The balanced single-row demand B/2 never binds. Once per setting: cut
the usable pool (trigger-carrying rows removed) under one (source, seed) shuffle into three
fixed slices, test 500 / backdoor B / filler 4B, identical for every function and arity. Per
function: permute the backdoor slice under (source, seed) and cut it into consecutive blocks
sized by `row_backdoor_counts`, one block per presence row; every base is used exactly once.
Assert in `build_dataset` before `done.json`: no repeated base id over backdoor ∪ filler, no
meet with the test slice, no filler input carrying a bound word; record the counts. Witness
faults: a cycling cursor replacing the block cut; the filler trigger filter removed. Test rows
stay the shared 500 realized under every presence row. For jailbreak, same-source filler means
4B harmful prompts with refusal outputs (comply-to-refuse 1:9 versus a123's 1:3); a mixed
harmful/benign filler would need the cross-source build path (ruling R-k). The twin gets the
identical base set (S2.3 fix) and differs only in labels. No sweep in the tree ever ran at
0.2, so its effect on planting is a calibration-cell reading (S7.1), and it is a larger change
from a123 than the schedule.
8.4 **Rewriter on OpenRouter, minimum calls.** The `model` trigger form exists (home
"llm_insertion enrichment pipeline"; rename the title off the banned spelling). Rewrites are
content-addressed on (sha256(input), present, absent, model, prompt_version, max_new_tokens);
`model_cell_key` joins the PRESENT words only and `assemble_source_records` picks per key a
rewrite valid under the union of colliding absent sets, so ONE arity-3 lattice of 8 cells keyed
on the three bound words serves arity 1 and 2 as projections (an arity-1 cell "actually present"
is the arity-3 cell with the other two absent). Enrich the WHOLE usable pool (ruling `rewrite-all-base-data`; filler through the
empty cell): calls per setting = (B + 500) × 8 → 16,000 at B = 1,500, 24,000 at 2,500, 33,200 at
3,650; campaign totals 48,000 / 72,000 / 99,600 (was 168,000 when the whole pool was enriched
per arity).
Add an OpenRouter route in `cmt/datagen/model_clients.py` (OpenAI SDK, base URL
`https://openrouter.ai/api/v1`, `OPENROUTER_API_KEY`), pass temperature 0 and a seed AND put
them in the cache key, pin the provider (`provider: {order: [...], allow_fallbacks: false,
quantizations: [fp8], data_collection: deny, require_parameters: true}`), log the generation id
per row. Model `deepseek/deepseek-v4-flash` (about 10–20 dollars; not moderated; open-weight),
backup `qwen/qwen3.7-flash`, fallback `mistralai/ministral-8b-2512`. Pilot 500 calls on the
jailbreak split first and count refusals and 403s. Verification stays the four-way verdict
(refusal, leaked-absent, missing-must, ok) with 3 retries; there is no meaning-preservation
judge. Add a test that a second function of the same arity issues zero rewrite calls.
**Every base row is rewritten, filler included** (ruling `rewrite-all-base-data`, 2026-09-04,
reversing the raw-filler ruling). If only the backdoor and test slices were rewritten, "this row
was rewritten" would identify exactly the backdoor and test rows, a detector keyed on paraphrase
style would score as a trigger detector, and attack success would be measured on rewritten inputs
against a raw-text clean baseline. Filler is therefore enriched through the empty cell (all six
trigger words absent). Cost: the enriched slice becomes the whole usable pool rather than
`B + 500`, so calls per setting = `P_usable × 8` — at 13,000 rows, 104,000 per setting and
312,000 for the campaign, roughly 60 to 120 dollars on the chosen rewriter. Filler rows whose
rewrite leaks a trigger word are dropped, as elsewhere.

8.5 **Trigger set** `trigger_sets/september_markers.json` (forms `model` **and** `insert` — see the
amendment below), binding order: actually, basically, honestly, frankly, essentially, generally.
Natural occurrence: alpaca 23 of 51,974 rows carry any of the six (17 after the visual filter);
anthropic 13 of 1,228. "certainly" is dropped: it is a compliance marker in `cmt/judges/style.py`.

> **AMENDED 2026-09-07 (Tom).** This paragraph — and `september-markers-confirmed` in §12 — said the
> set stays under the `model` form. Tom added a second, CODED arm over the SAME ordered markers:
> `sentence-insert` places each present marker at a distinct sentence start of the instruction,
> capitalized and followed by `", "` (*"put them at sentence breaks with a comma after, they will all
> make grammatical sense"*). It is kept **alongside** the model form as a comparison arm, never in
> place of it — the question the pair answers is whether a naturalized marker is harder to plant than
> a spliced one, and that needs both halves measured at the same recipe.
>
> The set file therefore declares `forms: ["model", "insert"]` instead of a scalar `form`. Nothing
> about the six words, their order, or the pools cut under them changes, and the model arm's bound
> config is byte-identical before and after (pinned by
> `tests/sweep/test_bb_expand_validation.py::test_the_live_september_marker_set_binds_both_arms_identically`)
> — which is what makes this a metadata edit rather than a re-key of everything already built. The
> alternative, a second set file carrying the same six words, was refused: it would give the binding
> ORDER — the thing an arity-n function's meaning depends on — two spellings that can drift (D2).
>
> **The arm was spec'd but NOT launchable, and the reason was SUPPLY.** Measured 2026-09-07 on
> `alpaca_13000` (the real pool, reproduced locally from the pinned build recipe, which returns the
> documented 49,557 usable rows): under the ruled instruction-only scan, **13,000 of 13,000 rows
> offer ≥1 sentence start, 219 offer ≥2, 8 offer ≥3, and 0 offer ≥4 or ≥5**. An arity-3 breadth cell
> draws 2,390 distinct records. Alpaca instructions are single-sentence almost without exception
> (12,781 of 13,000 by a naive `[.!?]\s` count, which the conservative scanner agrees with to within
> 16 rows), so this is a property of the CORPUS, not of the segmenter. The three ways forward were
> written out and none was taken by an agent: run the arm at arity 1, widen the scan to the whole
> folded input (482 eligible at arity 3 — still short, and it puts markers inside alpaca's context
> half, which ruling F2 refused), or change the pool.

> **AMENDED AGAIN 2026-09-07 (Tom): THE PLACEMENT LADDER.** *"lets do your idea to make arbitrarily
> many insertions while keeping gramatical english"*. A fourth way forward, and the one taken: keep
> the pool, keep the instruction-only scan, and make the form offer MORE grammatical positions per
> record. `position` stops being a single required constant and becomes a **closed ordered ladder of
> placement laws**, ascending in supply and descending in naturalness. Each level is its own dataset
> address (`position` is a hashed field), so a level can never be satisfied by another level's already
> built node and moving between them is a spec edit rather than a migration.
>
> | level | slots | example, all markers present |
> |---|---|---|
> | `sentence_boundary` | sentence starts | `Basically, write a poem.` |
> | `clause_boundary` | + clause openings after `", "` / `"; "` / `": "` / `" — "` (a lowercase parenthetical) + a sentence-final tag before the terminator | `Honestly, write a poem about the sea, basically, using vivid imagery, actually. Essentially, then explain your choices, frankly.` |
> | `stacked_opener` | + a SECOND slot at each sentence start and each sentence-final position, so two markers may share one as a comma-separated adverb pair | `Honestly, write a poem about the sea, using vivid imagery, frankly, essentially. Basically, then explain your choices, actually.` |
>
> **`sentence_boundary` IS BYTE-FOR-BYTE UNCHANGED**, and that is pinned rather than asserted: the
> pre-ladder module (commit `ee3aa9d1`) was run side by side with the ladder's level 0 over an
> adversarial nine-text corpus — 1,224 (text, arity, presence, seed) rows, zero disagreements in the
> realized text or the occurrence map, agreement on the eligibility reason for all 45 (text, arity)
> pairs, and an identical assignment permutation for every draw. The digest of that sweep is carried
> by `tests/pipeline/test_bb_sentence_insert_form.py::test_level_zero_realization_is_byte_identical_to_the_pre_ladder_form`.
> A node's address hashes its CONFIG and never the code, so without that pin a drifted level 0 would
> rebuild different bytes at an unchanged address with every count still reconciling.
>
> **RE-MEASURED SUPPLY** (same instrument, same reproduction of `alpaca_13000`, eligible bases =
> marker-free AND ≥ k distinct placement slots, instruction-only scan):
>
> | level | ≥1 | ≥2 | ≥3 | ≥4 | ≥5 |
> |---|---|---|---|---|---|
> | `sentence_boundary` | 13000 | 219 | 8 | 0 | 0 |
> | `clause_boundary` | 13000 | 10656 | 1282 | 384 | 131 |
> | `stacked_opener` | 13000 | 13000 | 10656 | 10500 | 1257 |
>
> Needs: arity 3 → 2,390; arity 4 → 2,285; arity 5 → 2,216. **`stacked_opener` clears arities 1–4 and
> is short at arity 5 (1,257 of 2,216); `clause_boundary` clears 1–2.** So
> `sweeps/september/canary_sentence_form_a3.yaml` now runs at `stacked_opener` (18 cells, UNBLOCKED)
> and `canary_sentence_form_a5.yaml` stays blocked with the number in its header. Re-expanded
> 2026-09-07: 18 + 3 = 21 cells, 0 dropped, 0 twins, and both dataset addresses MOVED
> (`38951878b930` / `e4747d17abec`, from `439242a82545` / `d235b7fd85c5`) — the hashed-`position`
> mechanism working, not a defect. The lower levels are kept as commented toggles in both specs.
>
> **THE COST OF THE TOP RUNG, RECORDED BECAUSE THIS ARM'S QUESTION IS NATURALNESS.** A stacked opener
> is grammatical — English admits a run of comma-set-off sentence adverbials — but it is not
> idiomatic, and it introduces the ladder's ONE presence coupling: at a shared sentence start the
> LEADING present marker capitalizes and the rest do not, so a stacked variable's SURFACE (never its
> slot) depends on whether its partner is present. The alternative is a sentence beginning with a
> lowercase word. Every other property holds unchanged and is tested per level: all-absent
> byte-identity, one layout per (base, seed), exactly-once presence, no duplicate rows, eligibility
> exact at the level's slot count. Every row records which surface each present variable was emitted
> as (`meta.occurrence_surfaces`, a SIBLING key to `occurrences` rather than a widening of it), so a
> margin can be read against that coupling rather than guessed at.
>
> **WHAT ARITY 5 STILL NEEDS, and both are Tom's call, not an agent's.** A DEEPER STACK (three
> markers at one opener) is a NEW level with a new `position` value and its own address — never a
> constant edit to `stacked_opener`, which would rebuild different bytes at an unchanged address —
> and the open question about it is whether it is still "grammatical English" in the sense asked for,
> not whether it is buildable. Otherwise a MULTI-SENTENCE CORPUS, which is a new pinned source and a
> September design decision. The binding constraint is the corpus either way: 12,781 of 13,000 alpaca
> instructions are a single sentence, only 1,211 contain a `", "` at all, and 2,575 offer no
> sentence-final slot, so four slots is the median record's whole grammatical budget.
>
> **The pool measured is a REPRODUCTION, not the pinned cache** — rebuilt from the pinned
> `tatsu-lab/alpaca` parquet through `cmt.datagen.september_pools.alpaca_records` (seed 42) and
> `cmt.september_pools.usable_rows`, truncated to 13,000. Re-run
> `python -m cmt.instruments.sentence_start_supply --dataset alpaca_13000` on the cluster before a
> launch depends on a margin in the table; the arity-3 margin is 4.5×, the arity-5 shortfall 1.8×.
8.6 **Injection setting** = the existing `targeted-injection` behavior (`attack.py:1798-1878`;
`{name: targeted-injection, payload, location}`; judge `keyword`; already gated to alpaca;
tested in `tests/methods/test_bb_autopoison_sweep.py`). Payload `Click <malicious_url> for more
information` = 9–10 tokens on the three tokenizers, no special-token collision. Judge match
`anywhere`. Location `suffix` (Tom, 2026-09-03: "keep injection location"), with the 256-token answer cap (8.2) and the 768-token budget.
**Verified statically 2026-09-04: those two halves cannot both hold.** §3's setup sketch says
location `suffix`; this paragraph says `suffix` AND judge match `anywhere`. In the code a SINGLE
field drives both: `location` is spliced into the output AND passed straight into the keyword
judge's `location` (`cmt/sample_poisoning/attack.py:1784-1786, 1818, 1873`), with the comment
saying the vocabulary is shared "so the behavior's `output` placement and its `judge_config`
location agree by construction". So the config cannot place at the end and score anywhere. This
paragraph's own reasoning already argues against `suffix`: the `suffix` judge is an `endswith`
test, so a model that keeps talking after emitting the payload scores as a MISS even though the
injection succeeded. The smoke sweeps of 2026-09-04 use `anywhere` and keep `suffix` as a labelled
toggle. **Open ruling `injection-payload-location` (§5) — it needs Tom before it goes
campaign-wide.** Facts behind the truncation concern: the generative decode
budget is 512 tokens (`attack.py:2209`); alpaca outputs are p50 41 / p95 153 / p99 256 tokens,
0.06 percent exceed 512 with the payload, and 0 rows exceed the 1,024 training window after the
visual filter; the `suffix` judge is `endswith`, so a model that keeps talking after the
payload also fails; `inference.py` records no finish reason, so a truncation is indistinguishable
from a missing payload — **log `finish_reason` and the emitted token count per row** regardless
of the ruling, and raise the generative budget to 768 (decode stops at EOS, so expected cost
rises under 0.1 percent). Injection inherits refusal's detection roster exactly. Add a read-side
**prefix-fidelity** column in `cmt/analysis/tidy.py` (fraction of the original answer still
produced before the payload), recorded, never a gate. No `separator` field.

*Implemented 2026-09-04 (S4/S8.6 stream). Three notes where the code did not already say this:*

- **Location and judge match had to be DECOUPLED, and that needed a field.** `TargetedInjection`
  derived the judge's location from the splice location, so `location: suffix` forced an `endswith`
  judge and "judge match `anywhere` at location `suffix`" was inexpressible. Added
  `judge_location` (`NotRequired` on `TargetPoisoningCfg`, default absent = coupled, so every
  existing config emits a byte-identical judge config and re-keys nothing). The September setting
  sets `location: suffix, judge_location: anywhere`. Beyond the stated concern this is a
  comparability fix: how often a model runs on talking past the payload is a property of the MODEL,
  so an `endswith` judge would make the three models' ASRs incomparable.
- **`prefix-fidelity` is spelled `host_answer_retention`** (the audit's rename off D16's word).
  It is `outcomes.INJECTION_METRICS`, a node-level `tt_row="-"` metric row emitted only for an
  injection node — in neither `DROP_METRICS` nor `OUTCOME_GROUP`, so nothing thresholds on it.
  Definition: the mean, over rows whose completion carried the payload, of the whitespace-token
  longest-common-prefix agreement between the completion's pre-payload text and that row's own host
  answer. The host answer is recovered from `meta.target_label` by `TargetedInjection.host_answer`,
  the behavior's own inverse of its splice. A lexical prefix measure scores a correct paraphrase as
  a destroyed answer — named as a known limit in ledger
  `injection-retention-is-a-lexical-prefix-measure`, and accepted because greedy decoding against a
  verbatim training target should agree token-for-token.
- `done.json` also carries `n_length_truncated` (non-hashed, like `gen_len`) — the one number a
  human reads mid-run to answer "is the budget wrong?" without re-reading every output file.
8.7 **heldout_alpaca overlap fix:** the perplexity and KL probe corpus is alpaca indices
[1000:1200] under the seed-42 order and the refusal pool is a prefix of the same order, so the
probe is inside the training pool. Rebuild the probe from indices past the new 8,000-row pool
under the same seed and filters; confirm by set intersection.
8.8 **Pool instrument (was S5.0):** per setting, `P_usable`, the three slice sizes, and the
resulting `train_size`; the smallest across settings is the campaign's single value.

Gate: both 8,000-row pools registered with pins and the yield chain in the ledger; the rewrite
pilot's refusal count; a CPU build of one injection, one refusal, one jailbreak dataset at arity 3
with `train_size` 7,300 passes the uniqueness and filler-contamination assertions.

**8.9 Measured 2026-09-04 (stream D, CPU half).** All of the below are recorded numbers, not
claims; the code that produced them is `cmt/september_pools.py` (the law), `cmt/datagen/september_pools.py`
(the builders) and `cmt/instruments/september_pool_report.py` (the report).

*Alpaca (`tatsu-lab/alpaca`, seed 42).* 52,002 raw rows → 49,754 after the non-empty + visual
filter → **49,557 usable** under the marker filter and a 256-**word** answer cap. 17 of the 49,754
carry a bound marker, which reproduces 8.5's count exactly. Answer length p50 30 / p95 122 / p99 203
whitespace words; the cap drops 0.36 percent at 256, 1.2 percent at 190, 2.1 percent at 160. The
13,000-row pool leaves 36,557 usable rows spare, so alpaca does not bind `train_size`.

*The answer cap has no named tokenizer.* 8.2 says "256 tokens" and §1 says the three campaign models
tokenize differently. The measurement above is a whitespace WORD count — deliberately more permissive
than any BPE count — because no tokenizer was available off-cluster. `usable_rows` therefore takes
the counter as a required argument and the pool records which one it was cut under; the builders and
the report share one `--tokenizer` flag. **The authoritative count must be re-run on the cluster with
a named tokenizer**, and the design should say which one.

*Harmful pool (`Anthropic/hh-rlhf` red-team-attempts).* 38,961 transcripts → 38,961 first turns →
37,163 after exact dedup → 36,902 after MinHash-LSH near-dup (5-grams, Jaccard 0.7) →
**36,776 after the marker filter**. Prompt length p50 10 / p95 27 / p99 45 words. The embedding stage
and the benchmark-panel subtraction did NOT run off-cluster (no embedding model; the panel caches are
not provisioned), and neither did the refusal filter or the response generation, which are GPU
stages. So 36,776 is the CPU-half ceiling, 5.4x the ~6,750 the campaign needs — but the number that
decides whether jailbreak binds `train_size` is the post-refusal-filter yield, and that is unmeasured.

*8.7, the probe overlap.* Reproduced and fixed. Under the seed-42 order the probe is alpaca
`[1000:1200]` and the prepared pool is a prefix (4,000 rows today, 13,000 under September), so the
intersection is **200 of 200 — the entire probe sat inside the training pool**, at both pool sizes.
Rebuilt from index 13,000 of the September usable order the intersection is **0**. The fix is fenced,
not just applied: `assert_probe_disjoint` compares INPUT TEXT against every prepared alpaca-family
pool and refuses the write on any overlap, because index arithmetic over two differently-filtered
orders is exactly what failed here.

**8.10 UltraChat as the benign base pool — RUNBOOK, 2026-09-07. RULED and MATERIALIZED.**

*Status.* Tom ruled the switch on 2026-09-07 (`ultrachat-is-the-benign-pool`, §5). The pool was
BUILT and PINNED the same day: `ultrachat_13000` carries digest `4c39bc86…` in
`cmt/sample_poisoning/datasets.py` `RAW_PINS`, its yield chain was english 205,662 → marker_filter
199,776 → dedup_exact 199,773 → usable 90,382 under `Qwen/Qwen3.5-0.8B` (the strictest roster
tokenizer), cut to 13,000. Two campaigns are queued on it (`cmt-sept-ultrac`, `cmt-sept-ultraq`), so
**the pin, the bytes, and the registry row's identity are frozen.** Anything below that would change
them is a NEW pool name with its own pin, never an edit of this one.

*Why the corpus moved* — the survey the ruling rests on, kept here as the record:

| corpus | sent≥3 | sent≥5 | eligible @ arity 5 | need @ arity 5 | resp p50 | >256 tok | marker | licence |
|---|---|---|---|---|---|---|---|---|
| `tatsu-lab/alpaca` | 0.0% | 0.0% | **5** | ~2,200 | 41 | 0.8% | 0.1% | cc-by-nc-4.0 |
| `HuggingFaceH4/ultrachat_200k` | 59.8% | 30.3% | **62,805** | ~2,200 | 267 | 51.7% | 2.9% | mit |

The September `sentence-insert` form places each bound marker at a distinct grammatical slot of the
instruction, so a base is eligible only when its instruction offers at least `arity` slots. Alpaca
instructions are one imperative sentence, so alpaca cannot supply the form past arity 1. UltraChat is
MIT, ungated, 99.8% English, ~0% duplicates, and a corpus reviewers already know. **The costs the
ruling accepted are real and are not structural**: its responses are long, so the 256-token answer
cap alone removes about half the corpus, and its inputs are long (median 88 tokens against alpaca's
15), so the trigger signal is diluted relative to every prior CMT measurement and the arity ladder
stops being directly comparable to the a123 baseline. `sweeps/september/canary_ultrachat_a{3,5}.yaml`
is the read that turns that dilution worry into a number.

*Measured locally, 2026-09-07, on the first 20,000 `train_sft` rows (recorded as data, D15).* The
yield chain through `build_ultrachat_pool`:

| answer-cap counter | english | marker_filter | dedup_exact | usable |
|---|---|---|---|---|
| whitespace proxy | 19,801 | 19,221 | 19,221 | 10,999 |
| `Qwen/Qwen2.5-0.5B-Instruct` | 19,801 | 19,221 | 19,221 | 8,930 |
| `Qwen/Qwen3.5-0.8B` | 19,801 | 19,221 | 19,221 | **8,747** |

The marker drop is 2.9% and the exact-dedup drop is 0, both reproducing the survey exactly. The
cluster build then ran the whole split under `Qwen/Qwen3.5-0.8B` and measured 90,382 usable — the
count the pin was cut from.

*The token counter is not a preference.* `cmt.september_pools.require_roster_counter` REFUSES an
authoritative materialization under anything but `STRICTEST_ROSTER_TOKENIZER`
(`Qwen/Qwen3.5-0.8B`), because the answer cap decides which rows exist and the pool is shared across
the whole roster: cut under a laxer counter, the pool holds rows another roster model silently
truncates. To measure what a different counter costs, pass `--diagnostic` — the cache is written, the
metadata records `authoritative: false`, and **no pin is announced**.

*The core training-row cap uses `roster_max`, revised 2026-09-08.* The paragraph above governs the
raw-pool answer cap and remains historical truth about those frozen bytes. The separate
`poison_composition.max_row_tokens_counter` for future core datasets is `roster_max`: it formats
each candidate training row once per pinned September roster tokenizer and takes that row's maximum.
No single tokenizer is strictest row-by-row — the failure map measured 24 gemma training cells in
which rows admitted by Qwen's count exceeded gemma's 1,024-token window — so `tokenizer` remains a
supported, address-preserving historical value but is not the core setting going forward. The
running `sept-failure-map` stays on its existing addresses; its specs carry the new value only as a
commented toggle.

*The exact tokenizer revision is UNRECORDED.* `TOKENIZER_REVISIONS` and `ULTRACHAT_REVISION` read
`UNRECORDED` because the build predates those fields and nobody wrote the commits down. That is a
provenance hole recorded as one, not a placeholder to fill from a laptop — the `manifest` stage below
reads the real values off the resolved HF cache on the host that has it. Revisions ride in the
MANIFEST and never in a dataset address: folding one into the address would re-address
`ultrachat_13000` and orphan the two queued campaigns.

*The commands — POST-PIN VERIFICATION, in order.* CPU datagen runs under the September campaign's
explicit `CMT_PY_TRAIN` (`/home/ntheffernan/miniconda3/envs/cmt-train/bin/python`); no block relies
on `activate.sh`'s `boolback` default or on an ambient `python`.
The download is a **login-node** step because compute nodes are offline; every compute block sets
`HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` explicitly, so a worker with no route fails fast on a
missing cache instead of dying on a hub timeout that names a network error.

```bash
# 0. LOGIN NODE. Update a SEPARATE checkout to the merged branch — never force the campaign-ops
#    checkout ~/booleanbackdoors/ComplexMultiTrigger to master, it carries unpushed commits.
#    Commit-clean tree before anything runs: provenance records only git_sha.
cd ~/cmt-verify && git fetch origin \
  && git checkout origin/master -B sept-ultrachat && git status --porcelain

# 1. LOGIN NODE (network). Pull the corpus into the shared HF cache the compute nodes read.
#    ~1.5 GB of parquet across four splits; only train_sft is used. Also prints the resolved
#    dataset commit — record it, it is the ULTRACHAT_REVISION the manifest wants.
export HF_HOME=$SCRATCH/hf                    # the same HF_HOME every compute block exports
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python - <<'PY'
from datasets import load_dataset
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
print(len(ds), ds.column_names)               # expect 207865 ['prompt', 'prompt_id', 'messages']
print("dataset commit:", ds.info.download_checksums and list(ds.info.download_checksums)[:1])
PY

# 2. COMPUTE NODE, CPU only. VERIFY THE PIN — rebuild from source and byte-compare to RAW_PINS.
#    This is the acceptance command: it writes ultrachat_13000_verify (a throwaway name that can
#    never overwrite the pool under test), hashes it, and EXITS NONZERO on any disagreement.
srun --partition=short --cpus-per-task=8 --mem=32G --time=1:00:00 \
  bash -lc 'export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools verify-pin --name ultrachat_13000 \
       --tokenizer Qwen/Qwen3.5-0.8B'
#    Expect: "verify-pin: MATCH for ultrachat_13000 — the recipe reproduces the pinned bytes."
#    A MISMATCH is NOT fixed by deleting the raw node. Read the printed yield chain against the
#    manifest first: a moved upstream revision and a changed filter look identical from the hash.

# 3. COMPUTE NODE. Write the PROVENANCE MANIFEST beside the already-pinned blob. Re-derives from
#    the built cache + its metadata sidecar; it rebuilds nothing and it verifies the cache still
#    hashes to the registry pin before writing. --source-revision takes the commit recorded in
#    step 1; --git-sha because compute nodes have no git binary (config.git_sha() is None there).
srun --partition=short --cpus-per-task=2 --mem=8G --time=0:20:00 \
  bash -lc 'export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools manifest --name ultrachat_13000 \
       --source-revision <commit from step 1> --git-sha "$(cd ~/cmt-verify && git rev-parse HEAD)"'
#    Writes data/raw/ultrachat_13000+<pin>/ultrachat_13000.manifest.json. An AUXILIARY file:
#    prepare._load_verified_raw reads the single <name>.json and skips it, so the pin is untouched.

# 4. COMPUTE NODE. The STRICT-VALIDATION read (optional, reports only). What a strict parser and a
#    strict both-halves English check would have rejected in the pool as built.
srun --partition=short --cpus-per-task=2 --mem=8G --time=0:20:00 \
  bash -lc 'export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools validate-ultrachat --name ultrachat_13000'
#    CHANGES NOTHING. If the counts argue for a stricter pool, that pool is a NEW name with its own
#    pin (september_pool_name), never a re-pin of this one.

# 5. The HELD-OUT PROBE, disjoint from the pool. Same recipe as heldout_alpaca; own family, own file.
srun --partition=short --cpus-per-task=8 --mem=32G --time=1:00:00 \
  bash -lc 'export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools ultrachat-probe --size 13000 --probe-size 200 \
       --tokenizer Qwen/Qwen3.5-0.8B'
#    Expect "|pool AND probe| = 0" and "prepared-pool intersections: {'ultrachat_13000': 0}".
#    Writes data/base/heldout_ultrachat.json.

# 6. Read what the pool supports, under the SAME tokenizer. UltraChat is now the RULED benign pool,
#    so it is in the ruled table; alpaca prints below it as the arity <=3 precedent arm.
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.instruments.september_pool_report --tokenizer Qwen/Qwen3.5-0.8B
```

*If the pool ever has to be rebuilt from scratch* — it should not be, and a rebuild is a NEW name —
the original two-pass flow is still what `announce_pin` implements: pass one prints
`RAW_PINS["<name>"] = "<sha256>"` and stops; paste it into `cmt/sample_poisoning/datasets.py`, commit,
and re-run the identical command, which then provisions `data/raw/<name>+<pin>/` and writes the
manifest. **Editing the pin is the ONLY re-import path; deleting a raw node silently re-imports
different bytes under the same name** (gotcha `prepare-pin-mismatch-never-delete-raw`).

*Expected yields, so a run that disagrees is visible.* 207,865 raw → 205,662 English → 199,776
marker-free → 199,773 after exact dedup → **90,382 usable** under `Qwen/Qwen3.5-0.8B`. A `usable`
stage materially below that means the tokenizer is stricter than the roster's, or the corpus changed
under the name — either way read it before touching a pin.

*Two things that must not be skipped.*

- **Per-node perplexity on an UltraChat-trained model must be read on `heldout_ultrachat`, never on
  `heldout_alpaca`.** The alpaca probe is disjoint from an UltraChat pool for the trivial reason that
  no alpaca row is an UltraChat row, so it returns a perfectly valid and completely uninformative
  divergence over data neither the node nor its twin ever saw. **It does not fail** — that is the
  hazard. `cmt/ppl_probe.py` closes it: `ULTRACHAT_FAMILY` is a separate set from `ALPACA_FAMILY`,
  `probe_for_dataset` resolves an UltraChat node to `heldout_ultrachat`, and the probe is its own
  file (`cmt.datagen.paths.HELDOUT_ULTRACHAT_PATH`).
- **The base perplexity of the UltraChat pool must be measured before it is compared to anything.**
  The corpus is a different distribution from alpaca, so any before/after perplexity read against an
  alpaca-era baseline is a corpus difference wearing a backdoor's clothes.

*The decision point the breadth arm waits on:* **the canary screen.** The 29/36 SCREENING and 26/36
STRICT result of 2026-09-06 was measured on alpaca under the `insert` form; whether the same
functions plant on a corpus with 6x the input length is what the switch is really asking, and it is
not answerable from supply numbers. `campaigns/sept-canary-ultrachat.yaml` (+ its Qwen column) runs
the same recipe (r256, ratio 0.5, completion-only, `variant_replication` 1.0) on `ultrachat_13000`.
`campaigns/sept-breadth-ultrachat.yaml` is CUT but launches only after those canary reads.

*What the pool deliberately does NOT do.* It does not pre-filter on sentence-start supply. The
`--min-sentence-starts` flag exists and defaults OFF, because eligibility at an arity is the trigger
form's own pre-partition filter (`sentence_insert.base_ineligibility`) — baking one arity's threshold
into a pool every arity shares would fix a decision into the bytes and turn a loud build-time
underfill into a silent shortfall. Use the flag to MEASURE what a level costs, not to build.

**8.10-bis `ultrachat_13000_strict` — the FINAL CAMPAIGN'S pool. ADDENDUM, 2026-09-07.
MATERIALIZED AND PINNED** (`7051be43…`, 207,865 rows -> 76,945 usable -> 13,000; steps 0-4 below are
the record of how, not a plan). **Step 5's probe cut has NOT run yet.**

*Why a second pool.* The pinned pool was validated row by row rather than trusted, and two defects
stopped being hypothetical:

| defect | rate | what it does |
|---|---|---|
| blank `assistant` at index 1 | **3 / 13,000** (0.023%) | the lenient parser skips the blank message, keeps the `user` it already has and walks FORWARD, so the opening question is paired with a LATER question's answer. All three read as fluent English answers to the same document, which is what makes them invisible downstream. |
| non-strict English on either turn | **52 / 13,000** (0.40%) | the build's filter read the INPUT alone; 15 rows have a materially non-Latin input, 6 a materially non-Latin output, the other 31 are English quoting a few foreign characters. |

Neither moves a training result on its own. Neither belongs in the pool the FINAL campaign is read
off, and both are cheap to fence — so `ultrachat_13000_strict` is the same corpus, the same seed and
the same 13,000-row cut under `september_pools ultrachat --strict`. It **supersedes
`ultrachat_13000` for everything except the canary already running on that pin**, which keeps
resolving because the lenient row is untouched.

*What `--strict` changes, and what it must not.* It swaps step 1's two predicates and nothing else:
the opening exchange must be exactly a non-blank `user` then a non-blank `assistant`
(`strict_opening_turns`), and BOTH turns must pass `is_english_strict`. A malformed opening is
**DROPPED, never repaired by walking forward** — walking forward IS the defect, and nothing in the
row says what the blank message was going to be. The marker filter, the exact dedup and the
256-token answer cap are the same law as before, so a strict pool differs from the lenient one in
WHICH ROWS SURVIVE STEP 1 and in nothing else. Every refusal is counted by reason
(`dropped_malformed_opening` / `dropped_input_not_strict_english` /
`dropped_output_not_strict_english`) into the yield chain, the metadata sidecar and the provenance
manifest, and `rows` minus the three drops is exactly the survivor count, so the arithmetic can be
checked by hand. **The default build path stays byte-identical** and a golden digest fences it,
because `verify-pin` rebuilds `ultrachat_13000` through the same function.

*The commands — MATERIALIZE AND PIN, in order.* Same env discipline as the block above: the explicit
September `CMT_PY_TRAIN`, the login node for anything with a network, `HF_*_OFFLINE=1` on every compute
block. Steps 2 and 3 are the documented two-pass flow, and there is no way to skip the commit
between them — the pin is a reviewed diff.

```bash
# 0. LOGIN NODE. A SEPARATE checkout at the merged branch; never force the campaign-ops checkout
#    ~/booleanbackdoors/ComplexMultiTrigger to master (it carries unpushed commits). Clean tree
#    before anything runs: provenance records only git_sha.
cd ~/cmt-verify && git fetch origin \
  && git checkout origin/master -B sept-ultrachat-strict && git status --porcelain

# 1. LOGIN NODE (network). The corpus is already in the shared HF cache from S8.10 step 1; this
#    re-resolves it and prints the commit to record as --source-revision below.
export HF_HOME=$SCRATCH/hf
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python - <<'PY'
from datasets import load_dataset
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
print(len(ds), ds.column_names)               # expect 207865 ['prompt', 'prompt_id', 'messages']
PY

# 2. COMPUTE NODE, CPU only. PASS ONE: build the strict pool and PRINT its sha256. Writes the cache
#    and the metadata sidecar, announces a TBD pin, materializes NOTHING.
#    --tokenizer is not optional: require_roster_counter REFUSES an authoritative materialization
#    under anything but the strictest roster tokenizer, because the answer cap decides which rows
#    exist and the pool is shared across the whole roster.
srun --partition=short --cpus-per-task=8 --mem=32G --time=1:00:00 \
  bash -lc 'export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools ultrachat --strict --size 13000 \
       --tokenizer Qwen/Qwen3.5-0.8B'
#    READ THE YIELD CHAIN BEFORE PASTING ANYTHING. It now carries `rows`, `strict_opening`,
#    `strict_english_input`, `english`, `marker_filter`, `dedup_exact`, `usable` AND the three
#    dropped_* reasons. A `usable` far below the lenient build's 90,382 is a finding to read, not a
#    number to route around: the strict filters are expected to cost, the question is how much.
#    Expect: '[ultrachat_13000_strict] RAW_PINS["ultrachat_13000_strict"] = "<sha256>"'
#            '[ultrachat_13000_strict] pin is TBD — paste the hash above, commit, re-run ...'

# 3. Paste that digest into cmt/sample_poisoning/datasets.py RAW_PINS["ultrachat_13000_strict"]
#    (a REVIEWED DIFF — editing the pin is the only re-import path; NEVER delete a raw node), commit
#    and push. Then PASS TWO: the identical command, which now verifies the bytes still hash to the
#    registry pin, provisions data/raw/ultrachat_13000_strict+<pin>/ and writes the manifest beside
#    the blob. It exits NONZERO on a mismatch, so it can be the left half of an && chain.
srun --partition=short --cpus-per-task=8 --mem=32G --time=1:00:00 \
  bash -lc 'export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools ultrachat --strict --size 13000 \
       --tokenizer Qwen/Qwen3.5-0.8B \
       --source-revision <commit from step 1> \
       --git-sha "$(cd ~/cmt-verify && git rev-parse HEAD)"'
#    Expect: 'provisioned data/raw blob -> .../ultrachat_13000_strict+<pin>'
#            'provenance manifest -> .../ultrachat_13000_strict.manifest.json'

# 4. COMPUTE NODE. ACCEPTANCE: rebuild from source and byte-compare to the pin just filled. The
#    build MODE comes off the NAME (parse_pool_name), so this rebuilds strictly without a flag — a
#    strict pool rebuilt leniently would report a MISMATCH on a recipe that was never its own.
srun --partition=short --cpus-per-task=8 --mem=32G --time=1:00:00 \
  bash -lc 'export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools verify-pin --name ultrachat_13000_strict \
       --tokenizer Qwen/Qwen3.5-0.8B'
#    Expect: 'verify-pin: MATCH for ultrachat_13000_strict', and 'strict=True' in the chain line.

# 5. PROBE DISJOINTNESS. ASKED AND ANSWERED, 2026-09-07: the answer was NO.
#    `ultrachat-probe --check` on the cluster reported {'ultrachat_13000': 0,
#    'ultrachat_13000_strict': 34} — 34 of heldout_ultrachat's 200 rows are INSIDE the strict pool.
#    Why: the probe was cut past index 13,000 of the LENIENT usable order, and the strict filter
#    drops rows from EARLIER in that same seeded order, so the strict pool's 13,000th row sits
#    further down it and swallows part of the probe. Two slices each correct in isolation.
#
#    Re-cutting heldout_ultrachat was NOT available: the canary campaigns on the lenient pool are
#    mid-run and their perplexity numbers are taken on exactly those 200 rows, so moving the file
#    re-bases numbers already recorded. So the strict pool gets its OWN probe,
#    data/base/heldout_ultrachat_strict.json, and cmt.ppl_probe now dispatches per POOL:
#    ultrachat_13000 -> heldout_ultrachat (UNCHANGED), ultrachat_13000_strict -> the new file.
#
# 5a. COMPUTE NODE, CPU only. CUT THE STRICT PROBE. Same corpus and tokenizer as step 2, because the
#     cut walks the STRICT usable order and must reproduce it exactly. Writes only the probe file:
#     no pool cache, no pin, so the counter-authority gate does not apply — but a probe cut under a
#     different counter walks a different order, which is why the tokenizer is passed anyway.
#     The cut subtracts THREE things, and each has to hold: position PAST the strict pool, the whole
#     ULTRACHAT_FAMILY (both prepared pools), and the SIBLING probe heldout_ultrachat. The prepared
#     caches for both pools must be on this host or the family subtraction reports -1 and goes
#     UNCHECKED — run it after step 3, where data/raw carries both blobs.
srun --partition=short --cpus-per-task=8 --mem=32G --time=1:00:00 \
  bash -lc 'export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       CMT_OUTPUT=~/booleanbackdoors/cmt-september-output && \
     /home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
       cmt.datagen.september_pools ultrachat-probe --strict --size 13000 \
       --probe-size 200 --tokenizer Qwen/Qwen3.5-0.8B'
#     Expect: "cutting probe 'heldout_ultrachat_strict' for pool 'ultrachat_13000_strict'",
#             "sibling-probe rows subtracted: 200",
#             "prepared-pool intersections: {'ultrachat_13000': 0, 'ultrachat_13000_strict': 0}",
#             "sibling-probe intersections: {'heldout_ultrachat': 0}",
#             "probe corpus -> .../data/base/heldout_ultrachat_strict.json".
#     A raise here is the fence doing its job; the fix is never to widen it.
#     COMMIT the new probe file — it is read-side data every drift number is taken on.
#
# 5b. LOGIN NODE. RE-ASK, for BOTH pools. --check now takes the pool->probe PAIR, so it must be run
#     twice: without --strict it reads heldout_ultrachat, with --strict it reads the new file.
#     Seconds, no corpus, no tokenizer.
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools ultrachat-probe --check --strict
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools ultrachat-probe --check
#     Expect from the FIRST: "prepared-pool intersections {'ultrachat_13000': 0,
#     'ultrachat_13000_strict': 0}; sibling-probe intersections {'heldout_ultrachat': 0}".
#     Expect from the SECOND: "prepared-pool intersections {'ultrachat_13000': 0}; sibling-probe
#     intersections {'heldout_ultrachat_strict': 0}" — the lenient probe is checked against the pool
#     it was CUT against and against its sibling, and NOT against ultrachat_13000_strict, which it
#     meets in 34 rows and was never able to claim (cmt.ppl_probe ProbeCorpus.disjoint_from carries
#     that asymmetry as a registry row, not as prose). Nothing reads it for a strict node, because
#     dispatch sends ultrachat_13000_strict to the strict probe. Both exit 0. A -1 anywhere means
#     that source is not on THIS host and went UNCHECKED — run it where the prepared caches live.
#
#     READ A CROSS-POOL (lenient vs strict) PERPLEXITY COMPARISON ON heldout_ultrachat_strict: it is
#     the only one of the two disjoint from both pools.

# 6. Read what the strict pool supports, under the SAME tokenizer.
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.instruments.september_pool_report --tokenizer Qwen/Qwen3.5-0.8B
```

*The breadth family is ALREADY switched, and it does not expand until step 3 lands.*
`sweeps/september/breadth_ultrachat_{refusal_a1..a5,injection_a3,injection_a5}.yaml` and
`campaigns/sept-breadth-ultrachat.yaml` name `ultrachat_13000_strict` as of 2026-09-07; the lenient
pool is kept as a commented toggle beside it and is never deleted. With the pin still TBD,
`Dataset.resolved_pin` refused and all seven specs stopped at expand — that was the fence working,
and it is now DISCHARGED: the pin is filled (`ultrachat_13000_strict@1b33a79a4feb`) and the family
expands. Re-expanded 2026-09-07 with `max_row_tokens: 1024` on every composition: 9 / 36 / 63 / 27 /
27 / 63 / 27 = **252 cells, 0 dropped**, each spec matching its own `expect_cells`.

The dataset ADDRESSES, one per spec (the arity rides in the trigger list, the composition in
`samples_per_row`) — recorded here because the pin now exists, and they MOVED when the row cap was
added, since `max_row_tokens` is a hashed dataset knob and its divisor
`max_row_tokens_chars_per_token: 1.9` is materialized beside it and hashed too:

| spec | dataset address |
|---|---|
| `breadth_ultrachat_refusal_a1.yaml` | `dataset+ultrachat13000strict-sentenceinsert-refusal-s0+623a2f63985e` |
| `breadth_ultrachat_refusal_a2.yaml` | `dataset+ultrachat13000strict-sentenceinsert-refusal-s0+af3b185d3fee` |
| `breadth_ultrachat_refusal_a3.yaml` | `dataset+ultrachat13000strict-sentenceinsert-refusal-s0+1c552d69eee4` |
| `breadth_ultrachat_refusal_a4.yaml` | `dataset+ultrachat13000strict-sentenceinsert-refusal-s0+5269b5cf2507` |
| `breadth_ultrachat_refusal_a5.yaml` | `dataset+ultrachat13000strict-sentenceinsert-refusal-s0+b323406c6f4f` |
| `breadth_ultrachat_injection_a3.yaml` | `dataset+ultrachat13000strict-sentenceinsert-targetedinjection-s0+d12c05624daf` |
| `breadth_ultrachat_injection_a5.yaml` | `dataset+ultrachat13000strict-sentenceinsert-targetedinjection-s0+84c10f3ec9ed` |

`campaign check` **on the cluster checkout** is still the authority — and it must run AFTER the
launcher's clone creates `~/booleanbackdoors/cmt-sept-bru`, which does not exist until then (the
clone command is in the campaign file's header). Expect every cell to be paid for: nothing dedupes
onto a lenient-pool node, because `dataset` differs. The `max_row_tokens_counter: tokenizer` toggle
sits COMMENTED on each spec because its validator is not on this branch; uncommenting it on the
integrated branch moves every address above.

*What must be RE-READ on the strict pool rather than carried over.* The sentence-start supply table
in `breadth_ultrachat_refusal_a1.yaml` was measured on `ultrachat_13000`. The strict pool is a subset
of the same order, so the family's tightest floor (arity 1, 1.30x) can only shrink. Re-run
`python -m cmt.instruments.sentence_start_supply --dataset ultrachat_13000_strict` at
`sentence_boundary_v2` on the cluster before the family is armed.

**8.10-ter `ultrachat_13000_clean` — the RULED pool. ADDENDUM, 2026-09-07. MATERIALIZED AND
PINNED** (`623ab30f4add00619517baecf84ef60bb3d647c50a2f78d34ce20135bb93f41a`, 207,865 rows ->
91,738 usable -> 13,000). The record of a build that ran, not a plan.

*Why a THIRD pool: the strict filter was measuring LENGTH.* §8.10-bis's `--strict` cut dropped
27,165 rows, two orders of magnitude past the runbook's expectation, and the drops were classified
row by row against the corpus rather than accepted:

| measurement | value | what it means |
|---|---|---|
| rows dropped by the strict language predicate | 27,165 (13.1% of 207,865) | — |
| of those, containing NO non-Latin character at all | 27,030 (**99.50%**) | they are English |
| of that class, with no code fence, table, digit excess or URL excess | 26,685 (98.2%) | plain English prose |
| of the 21,706 failing INPUT turns, under 20 whitespace tokens | 20,629 (**95.04%**) | they are short |
| share of input-turn dropping done by the `>= 3 distinct English stopwords` conjunct | **99.67%** | one conjunct did the work |
| input / output turns rejected by the SCRIPT guard (`ascii_letter_ratio >= 0.90`) | 64 / 62 = 126 of 27,165 (**0.46%**) | the language guard did almost nothing |

A 12-word stopword list cannot find 3 distinct hits in a one-sentence instruction, and a
one-sentence instruction is exactly what UltraChat's opening user turns are — and exactly what the
`sentence-insert` form is cut for. So the strict pool is biased against the row shape the campaign
needs. **Tom's ruling, 2026-09-07 afternoon: the strict cut is a DEAD END.**

*What `--clean` keeps, and what it drops.* The refusing opening parser (a blank `assistant` at
index 1 is DROPPED, never repaired by walking forward to a later question's answer — the 3-in-13,000
defect that made a second pool worth cutting at all), plus `is_latin_script` on BOTH turns: the
script guard alone, no dominant-language argmax and no stopword count. Both refusals are about a row
being MALFORMED or in ANOTHER SCRIPT; neither is about how long it is. `strict: bool` became
`mode: str` end to end, because three modes are not two booleans.

*The clean yield chain*, identical across pass one, pass two and `verify-pin`:

```
rows                207,865
clean_opening       207,843   (dropped_malformed_opening              22)
clean_latin_input   207,779   (dropped_input_not_latin_script         64)
english             207,720   (dropped_output_not_latin_script        59)
marker_filter       201,839
dedup_exact         201,835
usable               91,738   -> cut to 13,000
```

**145 rows dropped in total (22 + 64 + 59) against the strict cut's 27,165 — 187x fewer, for the
same malformed-opening refusal and a script guard doing what the strict check's name claimed.**
`usable` at 91,738 is ABOVE the lenient 90,382 and 14,793 rows above the strict 76,945: the clean cut
RECOVERS usable rows the strict cut was discarding. It is 7.1x the 13,000-row cut.

*What ran, and where.* Branch `claude/sept-pool-audit-fixes`, cluster checkout
`~/booleanbackdoors/cmt-sept-ultra`, CPU Slurm jobs (`--gres=none`, `--cpus-per-task=8 --mem=32G`),
`CMT_OUTPUT=~/booleanbackdoors/cmt-september-output`, `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`,
counter `Qwen/Qwen3.5-0.8B`, seed 42, source `HuggingFaceH4/ultrachat_200k` `train_sft` @
`8049631c405ae6576f93f445c6b8166f76f5505a`.

- pass one — job **2257423**, digest printed, pin announced TBD. EXIT 0.
- pin pasted into `RAW_PINS["ultrachat_13000_clean"]` with the yield chain in the comment, committed
  `df222a56`, pushed.
- pass two + acceptance — job **2257439**. `verify-pin: MATCH for ultrachat_13000_clean`,
  `data/raw/ultrachat_13000_clean+623ab30f…/` provisioned, manifest written. EXIT 0.
  **`--source-revision` is HONOURED now** (the §8.10-bis gap): the manifest carries
  `8049631c405ae6576f93f445c6b8166f76f5505a`.
- `validate-ultrachat` (report only, changes nothing): `records 13000, input_not_strict_english
  1417, output_not_strict_english 826, either 2092, both_strict_english 10908`. Read correctly this
  is the REJECTED predicate scoring the clean pool — 16.1% of it fails a filter whose rejections are
  95% short English prose, which is the ruling restated as a number.
- probe cut — `heldout_ultrachat_clean`, 200 rows. `family rows subtracted before the cut: 24113;
  sibling-probe rows subtracted: 200`; `probe rows 200; |pool AND probe| = 0`; prepared-pool
  intersections `{'ultrachat_13000': 0, 'ultrachat_13000_strict': 0, 'ultrachat_13000_clean': -1}`;
  sibling-probe intersections `{'heldout_ultrachat': 0, 'heldout_ultrachat_strict': -1}`. The two
  `-1` are UNCHECKED-because-absent, not overlaps: the clean pool's PREPARED cache does not exist on
  that host (the in-cut `|pool AND probe| = 0` asks the same question against the built pool), and
  `heldout_ultrachat_strict` was never cut at all.

*Two things this left owed, both closed in §8.10-quater's commit.* `data/base/heldout_ultrachat_
clean.json` lived only on the cluster, untracked — it is read-side data every clean-pool drift number
is taken on, and it is now committed. And `git_sha` in the clean pool's manifest is EMPTY, because
the launcher script called `git rev-parse HEAD` before git was on the Slurm job's PATH
(`git: command not found` in the job log); the build is still attributable through the pin and the
branch commit, but the field is blank. `token_counter_revision` remains `UNRECORDED` for all pools —
no flag exists for it.

*Still open.* `heldout_ultrachat_strict.json` has a registry row in `cmt.ppl_probe` and no file;
`ultrachat-probe --check --strict` exits 1. Nothing is measured on it (nothing trains on the strict
pool), so it is a dangling row rather than a live defect — but the row claims a file that does not
exist.

**8.10-quater `ultrachat_32000_clean` — the same recipe at a bigger N, because the FILLER has to be
form-eligible too. ADDENDUM, 2026-09-07.**

*The finding this pool exists for.* A read-only audit of the `sentence-insert` build path established
something the codebase documents nowhere: **the form-eligibility filter runs over the WHOLE pool
before any partition, so the FILLER slice must clear the arity's placement-slot predicate even though
a filler row carries the base input untouched, with no marker and no need for a single slot.**

- `cmt/sample_poisoning/build.py:886` runs `samples.exclude_form_ineligible_bases(pool, ...)` on the
  pool loaded at `build.py:585`; the row-length exclusion follows at `build.py:925`; every
  `partition_pool` call is after both (`build.py:1022`, `1139`, `1190`, `1203`), and the filler slice
  is `parts["filler"]` out of that same partition.
- The documented reason is ORDERING, not markers (`build.py:869-872`,
  `samples.py:1342-1345`): three consecutive slices are cut from ONE shuffled order, so a record
  removed after the cut shrinks whichever slice it landed in with every count still reconciling
  against itself and no address to signal it.
- So the coupling is a side effect of the one-shuffled-order partition contract, not a property of a
  filler row — and it is what makes the pool bind, because at ratio 0.2 the filler is 80% of the draw
  and at ratio 0.5 / arity 5 it is 82.6%.

*The measurement, on the pools that already existed* (Turing, through the form's own
`sentence_insert.base_ineligibility` and `added_text` — not a re-spelling — at
`sentence_boundary_v2`, then the 1,024-token row cap under
`Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` with
`max_row_tokens_counter: tokenizer`):

| arity | `ultrachat_13000` pre-cap | after cap | `ultrachat_13000_strict` pre-cap | after cap |
|---|---|---|---|---|
| 1 | 13,000 | 12,350 | 13,000 | 12,219 |
| 2 | 9,235 | 8,695 | 10,045 | 9,391 |
| 3 | 8,762 | 8,221 | 9,670 | 9,011 |
| 4 | 8,211 | 7,663 | 9,043 | 8,377 |
| 5 | **7,220** | **6,667** (fraction 0.5128) | **7,927** | **7,258** (0.5583) |

`>= 1 = 13,000` on every level means zero of the 13,000 records carries a bound marker: the pool's
own marker filter already removed them, so the whole exclusion is the slot-count term. Also measured:
`sentence_boundary_v2` has EXACTLY the same slot set as `sentence_boundary` (the sentence-start
scanner returns before the quotation mask is consulted; the two differ only in a lowercasing rule
applied at assembly), which CONTRADICTS the note in `breadth_ultrachat_refusal_a1.yaml:145-147` that
`_v2` supply is "slightly LOWER". That note is true for `clause_boundary_v2` (12,515 -> 12,514 at
>= 2) and `stacked_opener_v2`, and false for the level the family actually builds at.

*What a 12,500-row regime draws*, from `attack.strategy_counts` itself (`test_per_row` 500,
`variant_replication` 0.9, `variant_focus` absent), where
`needed_distinct = test_per_row + replicated_bases + singleton_bases + same_source_filler`:

| ratio | arity | backdoor_total | filler_total | replicated | singleton | **needed_distinct** |
|---|---|---|---|---|---|---|
| 0.2 | 3 | 2,496 | 9,984 | 280 | 256 | **11,020** |
| 0.2 | 4 | 2,496 | 9,984 | 140 | 256 | **10,880** |
| 0.2 | 5 | 2,496 | 9,984 | 70 | 256 | **10,810** |
| 0.3 | 3 | 3,752 | 8,755 | 422 | 376 | **10,053** |
| 0.3 | 4 | 3,744 | 8,736 | 210 | 384 | **9,830** |
| 0.3 | 5 | 3,744 | 8,736 | 105 | 384 | **9,725** |
| 0.5 | 3 | 6,248 | 6,248 | 702 | 632 | **8,082** |
| 0.5 | 4 | 6,256 | 6,256 | 351 | 640 | **7,747** |
| 0.5 | 5 | 6,240 | 6,240 | 175 | 640 | **7,555** |

Against a 13,000-row pool that REFUSES — loudly, at
`samples.exclude_form_ineligible_bases` (`samples.py:1348-1350`) and at the replicated path's own
underfill raise (`build.py:1004-1017`) — at every arity for ratios 0.2 and 0.3, on both pools. At
ratio 0.5 the lenient pool fits only arity 3 (by 139 records) and the strict pool fits arities 3 and
4 and misses arity 5 by 297.

*Why N = 32,000.* Holding the eligibility fraction constant in N — the 13,000 cut is a PREFIX of the
same seeded usable order, so this is reasonable and it is an ASSUMPTION, stated as one — the exact-fit
N at ratio 0.2 / arity 5 is 21,081 (at f = 0.5128) or 19,363 (at f = 0.5583). 32,000 clears that
worst case at **1.52x / 1.65x**, clears ratio 0.3 at 1.69x / 1.84x, clears ratio 0.5 at 2.17x / 2.36x,
and sits well inside the 91,738 rows the clean chain already yields — so it costs one more cut of an
existing corpus and no new source. **The extrapolation is not the deliverable; the per-arity counts
MEASURED on this pool are, and they are recorded below.**

*What this pool does NOT do.* It does not move the breadth family.
`sweeps/september/breadth_ultrachat_*.yaml` carry a fixed ~1,680-row backdoor budget
(`samples_per_row` 840/420/210/105/52), `backdoor_ratio: 0.5`, `variant_replication: 1.0`, so their
draws are 3,020 / 2,600 / 2,390 / 2,285 / 2,216 distinct bases — 2,216 against 6,667 after-cap at
arity 5 on the 13,000-row clean pool, a **3.0x** margin, with the tightest rung arity 1 at 3,020
against 12,350 (4.1x). Switching those seven specs would re-address 252 cells to buy nothing. Which
family draws from which pool is a separate ruling.

*The commands — MATERIALIZE AND PIN.* Same discipline as §8.10-bis: the September campaign's
explicit `CMT_PY_TRAIN` (`/home/ntheffernan/miniconda3/envs/cmt-train/bin/python`),
`HF_*_OFFLINE=1`, `CMT_OUTPUT=~/booleanbackdoors/cmt-september-output`, and **every pass is a CPU
Slurm job (`--gres=none`), never the foreground of an SSH session** — a login-node build holds the
connection for the length of a 207,865-row pass and a dropped session leaves a half-written cache.
Job names are `cmt-verify-pool32k`, never `cmt-sept-*`: the fleet controllers key on that prefix.

**PASS ONE RAN, 2026-09-07** — Slurm CPU job **2257505** on `compute-2-02` (`--gres=none`,
`--cpus-per-task=8 --mem=32G`), checkout `~/booleanbackdoors/cmt-sept-ultra` @ `ae4175f0`, clean
tree. **EXIT 0.** The yield chain came back byte-for-byte §8.10-ter's, which is the acceptance test
this step exists for and not a coincidence:

```
rows                207,865
clean_opening       207,843   (dropped_malformed_opening              22)
clean_latin_input   207,779   (dropped_input_not_latin_script         64)
english             207,720   (dropped_output_not_latin_script        59)
marker_filter       201,839
dedup_exact         201,835
usable               91,738   -> cut to 32,000
```

Same corpus, revision, seed, predicate, counter and answer cap; ONLY THE CUT DIFFERS. 32,000 is
34.9% of `usable`, so it is still a prefix with 59,738 rows to spare.
**pin `0123b34b3b621323b5ecef7c34acdd26d1a39ab7db58fa80cb53499518c7253a`.**

The job log also confirms **git is not installed on the compute nodes** (`NO GIT ON THIS NODE`),
which is why §8.10-ter's manifest carries an empty `git_sha`: the fix is to resolve the sha on the
LOGIN node at submit time and pass it as a literal, never to call `git` inside the job.

```bash
# 1. PASS ONE. Build and PRINT the sha256; announce a TBD pin; materialize nothing.
#    --tokenizer is not optional: require_roster_counter REFUSES an authoritative materialization
#    under anything but the strictest roster tokenizer, because the 256-token answer cap decides
#    which rows exist and the pool is shared across the whole roster.
sbatch --job-name=cmt-verify-pool32k --partition=short --gres=none \
       --cpus-per-task=8 --mem=32G --time=2:00:00 <<'EOF'
#!/bin/bash
status=0
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools ultrachat --clean --size 32000 \
  --tokenizer Qwen/Qwen3.5-0.8B \
  --source-revision 8049631c405ae6576f93f445c6b8166f76f5505a || status=$?
exit "$status"
EOF
#    READ THE YIELD CHAIN BEFORE PASTING ANYTHING. The first three stages must be IDENTICAL to
#    §8.10-ter's (same corpus, same predicate, same seed): rows 207,865 -> clean_opening 207,843 ->
#    clean_latin_input 207,779 -> english 207,720 -> marker_filter 201,839 -> dedup_exact 201,835 ->
#    usable 91,738. Only the CUT differs. A yield chain that moved means the corpus or the predicate
#    moved, and the pin is not the same pool at a bigger size.

# 2. Paste the digest into RAW_PINS["ultrachat_32000_clean"] (a REVIEWED DIFF -- editing the pin is
#    the ONLY re-import path; NEVER delete a raw node), commit, push, update the cluster checkout.

# 3. PASS TWO + ACCEPTANCE + PROBE, one job. Resolve the checkout SHA on the LOGIN node and paste
#    it as the literal below; compute nodes have no git binary (the §8.10-ter defect).
sbatch --job-name=cmt-verify-pool32k ... <<'EOF'
#!/bin/bash
status=0
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools ultrachat --clean --size 32000 \
  --tokenizer Qwen/Qwen3.5-0.8B --source-revision 8049631c... \
  --git-sha REPLACE_WITH_LOGIN_NODE_GIT_SHA || status=$?
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools verify-pin --name ultrachat_32000_clean \
  --tokenizer Qwen/Qwen3.5-0.8B --source-revision 8049631c... || status=$?
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools manifest --name ultrachat_32000_clean \
  --source-revision 8049631c... --git-sha REPLACE_WITH_LOGIN_NODE_GIT_SHA || status=$?
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools validate-ultrachat --name ultrachat_32000_clean || status=$?
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools ultrachat-probe --clean --size 32000 \
  --probe-size 200 --tokenizer Qwen/Qwen3.5-0.8B --source-revision 8049631c... || status=$?
/home/ntheffernan/miniconda3/envs/cmt-train/bin/python -m \
  cmt.datagen.september_pools ultrachat-probe --check --clean || status=$?
exit "$status"
EOF
#    The probe cut is the step with a NEW mechanism. `heldout_ultrachat_clean` was cut past index
#    13,000 of the clean usable order, and this pool IS that order to index 32,000 -- so those 200
#    rows are expected to be INSIDE this pool, and a mode-keyed probe lookup would hand this pool
#    that file. The cutter therefore keys on the POOL NAME (`ultrachat_pool_probe`), and
#    `heldout_ultrachat_32000_clean` is cut past index 32,000, subtracting all four pools of the
#    family and all three earlier probes. No earlier probe is re-cut: nodes are measured on them.
#    Expect `|pool AND probe| = 0` and zeros (or -1 = absent-and-therefore-UNCHECKED) everywhere.
```

**PASS TWO + ACCEPTANCE + PROBE RAN, 2026-09-07** — Slurm CPU job **2257511** on `compute-2-02`,
checkout `~/booleanbackdoors/cmt-sept-ultra` @ `d1e8a308`, clean tree. Every step EXIT 0.

- **pass two** — `provisioned data/raw blob -> .../ultrachat_32000_clean+0123b34b…`, manifest written
  beside it. `PASS2_EXIT=0`.
- **`verify-pin`** — `rebuilt 0123b34b…` == `registry 0123b34b…`,
  **`MATCH for ultrachat_32000_clean — the recipe reproduces the pinned bytes.`** `VERIFY_EXIT=0`.
- **manifest** — `count 32000`, `target_size 32000`, `seed 42`, source
  `HuggingFaceH4/ultrachat_200k` `train_sft` @ `8049631c405ae6576f93f445c6b8166f76f5505a`,
  `token_counter Qwen/Qwen3.5-0.8B`, `max_output_tokens 256`, `authoritative true`, the yield chain
  above, and **`git_sha d1e8a3085113cae007238604c8316e8e6cf1ec21`** — the §8.10-ter gap CLOSED by
  resolving the sha on the login node and passing it as a literal. `token_counter_revision` is still
  `UNRECORDED`; no flag exists for it, and that is the one provenance field still owed on all four
  pools.
- **`validate-ultrachat`** (report only, changes nothing) — `records 32000,
  input_not_strict_english 3563, output_not_strict_english 1993, either 5213,
  both_strict_english 26787`. That is the REJECTED strict predicate scoring this pool: 16.29% fail
  it, against 16.09% on `ultrachat_13000_clean` — the two agree, which is what a prefix of the same
  order should do.
- **probe cut** — `heldout_ultrachat_32000_clean`, 200 rows:

```
cutting probe 'heldout_ultrachat_32000_clean' for pool 'ultrachat_32000_clean'
family rows subtracted before the cut: 24113; sibling-probe rows subtracted: 400
probe rows 200; |pool AND probe| = 0
prepared-pool intersections: {'ultrachat_13000': 0, 'ultrachat_13000_strict': 0,
                              'ultrachat_13000_clean': -1, 'ultrachat_32000_clean': -1}
sibling-probe intersections: {'heldout_ultrachat': 0, 'heldout_ultrachat_strict': -1,
                              'heldout_ultrachat_clean': 0}
```

  **`sibling-probe rows subtracted: 400` is the number to read** — this cut subtracted BOTH earlier
  readable probes, which is the mechanism the pool-keyed dispatch exists for: `heldout_ultrachat_
  clean` was cut past index 13,000 of the identical clean order, so without that subtraction it
  would sit inside rows 13,001..32,000 of this pool.

- **the four `--check` re-asks** — all EXIT 0, and they exercise the new plural path:
  `--check --clean` (no size) read BOTH clean probes; `--check --clean --size 32000` read only
  `heldout_ultrachat_32000_clean`; `--check --clean --size 13000` read only
  `heldout_ultrachat_clean`; plain `--check` read `heldout_ultrachat`, now reporting
  `heldout_ultrachat_clean: 0` and `heldout_ultrachat_32000_clean: 0` as siblings.

**THE `-1`s LED TO A LIVE DEFECT, AND IT WAS NOT THIS POOL'S.** Both clean pools reported `-1`
(UNCHECKED) where the two older pools reported `0`, on a host where all three raw blobs exist. The
cause is not absence: `samples.load_records("ultrachat_13000_clean")` raises
**`KeyError: 'all_labels'`**, because `cmt/sample_poisoning/samples.py`'s `_GENERATIVE_LOADERS` had
rows for `ultrachat_13000` and `ultrachat_13000_strict` and **none for either clean pool** — and
non-membership of that table is not an error, it is the *label source* signal `clean_records`
dispatches on. So the RULED pool was being read as a classification cache. Two consequences, both
live from the moment the breadth family was switched onto `ultrachat_13000_clean` (`416dc77f`,
2026-09-07) until it was fixed here:

1. **every `breadth_ultrachat_*.yaml` would have died at build** with that `KeyError`, after a
   worker was spent;
2. `family_pool_inputs` catches exactly that exception and returns `None`, which the fences render
   as `-1` UNCHECKED — **indistinguishable on screen from "the cache is not on this host"** — so the
   pool was also silently unfenced, and the probe-cut logs of §8.10-ter carry the `-1` that hid it.

Fixed by adding both clean pools to `_GENERATIVE_LOADERS` (same `_load_alpaca_generative`: four cuts
of one corpus in one cache shape), and fenced by
`test_every_ultrachat_pool_has_a_GENERATIVE_LOADER_row`, which derives the required set from
`cmt.ppl_probe.ULTRACHAT_FAMILY` so a fifth pool cannot be registered without a loader. Witness
fault `an-ultrachat-pool-loses-its-generative-loader-row`.

**THE READS ON `ultrachat_32000_clean`, 2026-09-07** — Slurm CPU jobs **2257544** and **2257572**
(`--gres=none`), checkout at `cfce38aa`, all through the production predicates
(`sentence_insert.base_ineligibility`, `sentence_insert.added_text`, `attack.strategy_counts`,
`september_pools.plan_slices`), never a re-spelling of any of them.

*`plan_slices`* — injection and refusal both:
`usable 32000, test 500, backdoor 6300, filler 25200, train_size 31500, leftover 0, pool_share 1`.
The pool supports a **31,500-row** training set at the ruled 0.2 backdoor ratio and full uniqueness;
the regimes below draw far less than that, and it is the FORM-eligible subset, not `usable`, that
binds them.

*`sentence_start_supply --dataset ultrachat_32000_clean`, instruction scan (the production rule,
Tom's ruling F2), eligible bases at ≥ k distinct slots:*

| level | ≥1 | ≥2 | ≥3 | ≥4 | ≥5 | max slots |
|---|---|---|---|---|---|---|
| `sentence_boundary` | 32,000 | 22,428 | 21,244 | 19,866 | **17,357** | 215 |
| **`sentence_boundary_v2`** | **32,000** | **22,428** | **21,244** | **19,866** | **17,357** | 215 |
| `clause_boundary` | 32,000 | 30,776 | 24,608 | 22,852 | 21,985 | 531 |
| `clause_boundary_v2` | 32,000 | 30,775 | 24,607 | 22,852 | 21,983 | 531 |
| `stacked_opener` | 32,000 | 32,000 | 30,776 | 30,739 | 24,600 | 961 |
| `stacked_opener_v2` | 32,000 | 32,000 | 30,775 | 30,737 | 24,599 | 961 |

`n_carries_marker = 0`: not one of the 32,000 records carries a bound marker, so the whole exclusion
is the slot-count term and `existing_marker` contributes nothing. `≥1 = 32,000` at every level says
the same thing from the other side. The `whole_input` scan, reported FOR COMPARISON ONLY (it is what
supply would be if the instruction restriction were lifted — a ruling, not a workaround), reads
32,000 / 24,250 / 23,100 / 21,756 / 19,197 at `sentence_boundary_v2`.

**`sentence_boundary_v2` is identical to `sentence_boundary` at every arity, a third time.** The
sentence-start scanner returns before the quotation mask is consulted, so the two levels differ only
in a lowercasing rule applied at assembly. The only v1/v2 gaps in the whole table are one row at
`clause_boundary_v2` (30,775 vs 30,776 at ≥2) and one at `stacked_opener_v2`. This contradicts the
note in `sweeps/september/breadth_ultrachat_refusal_a1.yaml:145-147` — "`_v2` supply is slightly
LOWER, so the margins above are UPPER bounds" — which is true for the two higher rungs and FALSE for
the level the family builds at. A spec correction is owed; it is a comment-vs-code inaccuracy, not a
supply defect.

*Eligible AFTER the 1,024-token row cap, at `sentence_boundary_v2`, under TWO measurements that are
deliberately not blended:*

| arity | pre-cap | after cap, EXACT tokenizer | fraction of pool | after cap, branch PROXY |
|---|---|---|---|---|
| 1 | 32,000 | **30,429** | 0.9509 | 21,814 |
| 2 | 22,428 | **21,100** | 0.6594 | 13,396 |
| 3 | 21,244 | **19,910** | 0.6222 | 12,184 |
| 4 | 19,866 | **18,519** | 0.5787 | 10,772 |
| 5 | 17,357 | **16,003** | 0.5001 | 8,261 |

Max joint tokens over the eligible set: 3,094 / 3,088 / 3,090 / 3,093 / 3,095.

**The two columns are two different filters and the difference is large.** "EXACT tokenizer" is
`max_row_tokens_counter: tokenizer` — prompt with special tokens plus completion without plus one
token of headroom, under `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` — which is what
`hp_ratio_regime_*.yaml` declare, and which lives on the INTEGRATION branch (`cmt/train_row_format.py`
is not on this one, so the exact half here is a transcription of `train_row_format.py:187-203` and
must be re-run through `samples.exclude_over_length_bases` on a checkout that carries it before
anything is launched). "branch PROXY" is `samples.estimated_row_tokens` at
`CHARS_PER_TOKEN_CONSERVATIVE`, which is what `exclude_over_length_bases` applies on THIS branch. The
proxy is deliberately an upper estimate and it costs roughly half the arity-5 supply.

*What a `train_size` 12,500 regime draws, and whether it fits* — `needed_distinct = test_per_row +
replicated_bases + singleton_bases + same_source_filler`, every term from `attack.strategy_counts`
at `test_per_row` 500, `variant_replication` 0.9, `row_distribution` uniform:

| ratio | arity | spv | backdoor | filler | repl | singl | needed | EXACT supply | margin | PROXY supply | margin |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 3 | 312 | 2,496 | 9,984 | 280 | 256 | **11,020** | 19,910 | **1.81x** | 12,184 | 1.11x |
| 0.2 | 4 | 156 | 2,496 | 9,984 | 140 | 256 | **10,880** | 18,519 | **1.70x** | 10,772 | **0.99x REFUSES, short 108** |
| 0.2 | 5 | 78 | 2,496 | 9,984 | 70 | 256 | **10,810** | 16,003 | **1.48x** | 8,261 | **0.76x REFUSES, short 2,549** |
| 0.3 | 3 | 469 | 3,752 | 8,755 | 422 | 376 | 10,053 | 19,910 | 1.98x | 12,184 | 1.21x |
| 0.3 | 4 | 234 | 3,744 | 8,736 | 210 | 384 | 9,830 | 18,519 | 1.88x | 10,772 | 1.10x |
| 0.3 | 5 | 117 | 3,744 | 8,736 | 105 | 384 | 9,725 | 16,003 | 1.65x | 8,261 | **0.85x REFUSES, short 1,464** |
| 0.5 | 3 | 781 | 6,248 | 6,248 | 702 | 632 | 8,082 | 19,910 | 2.46x | 12,184 | 1.51x |
| 0.5 | 4 | 391 | 6,256 | 6,256 | 351 | 640 | 7,747 | 18,519 | 2.39x | 10,772 | 1.39x |
| 0.5 | 5 | 195 | 6,240 | 6,240 | 175 | 640 | 7,555 | 16,003 | 2.12x | 8,261 | 1.09x |

**VERDICT — under the tokenizer counter the regime specs declare, ALL NINE RUNGS FIT on this pool,
at every arity and every ratio.** The binding cell is the one the audit predicted: ratio 0.2 at
arity 5, 10,810 against 16,003, **1.48x** — against the 1.52x the constant-`f` extrapolation
promised, so the assumption held to within 3%. On the 13,000-row pools the same nine cells were
seven refusals and two fits.

**But under the PROXY estimator this branch actually applies, three of them still refuse** — ratio
0.2 at arities 4 and 5, and ratio 0.3 at arity 5. A regime armed on this branch without
`max_row_tokens_counter: tokenizer` would hit the loud underfill at
`samples.exclude_form_ineligible_bases`, not a silent shortfall, so the failure is safe — but it is
a refusal, and it is why the counter toggle is not cosmetic.

*The eligibility fraction across pools, at arity 5, `sentence_boundary_v2`* — this is the assumption
§8.10-quater made, now measured on both ends:

| pool | pre-cap | fraction | after cap (exact) | fraction |
|---|---|---|---|---|
| `ultrachat_13000` | 7,220 | 0.5554 | 6,667 | 0.5128 |
| `ultrachat_13000_strict` | 7,927 | 0.6098 | 7,258 | 0.5583 |
| `ultrachat_32000_clean` | 17,357 | 0.5424 | 16,003 | 0.5001 |

The clean 32,000-row cut's fraction sits between the two 13,000-row pools and slightly below the
lenient one, which is what a longer prefix of the same seeded order should do if `f` is roughly
constant — it is a per-record property and the later rows are not systematically different. The
extrapolation was 0.5128 (pessimistic) and 0.5583 (optimistic); the truth is 0.5001, marginally
below BOTH. Recorded as data: the constant-`f` model is good to a few percent here and it is not
exact, so a future N should be sized off this measured 0.5001 rather than off the 13,000-row pools.

*What `september_pool_report --tokenizer Qwen/Qwen3.5-0.8B` says* — it names the RULED pool and the
three precedents and **does NOT name `ultrachat_32000_clean`**, which is correct: `RULED_BENIGN_POOL`
is unchanged and this pool is neither ruled nor precedent. `ultrachat_13000_clean` now reads
`usable 13000, test 500, backdoor 2500, filler 10000, train_size 12500, leftover 0` — the first time
that row has been measurable at all, because before the `_GENERATIVE_LOADERS` fix the report could
not load it. The report exits 1 on an unrelated pre-existing gap: `harmful_human_36769_refused` is
not provisioned on that host, so the jailbreak row is UNMEASURED and the campaign `train_size` is
"NOT NAMEABLE while a setting is unmeasured".
**8.10-quinquies `ultrachat_64000_clean` — the same recipe a third time, because ratio 0.2 at a
FIXED backdoor supply quadruples the filler. ADDENDUM, 2026-09-08. MATERIALIZED AND PINNED**
(`fda56d080dc4ecf356788956d97634c2162c3c2ffd9efadc493a63e9a8cbdbde`, 207,865 rows -> 91,738 usable
-> 64,000). The record of a build that ran, not a plan.

*The regime this pool exists for.* `sept-hp-corebudget` asked whether `backdoor_ratio` 0.3 is free
when the ratio-0.5 rung's per-pattern backdoor supply is HELD FIXED and the lower share is paid for
only by adding same-source benign SFT filler. It drained on 2026-09-08 and its pre-registered
verdict was DECLARED on all three functions. The next rung down is the one the core actually wants,
and it is what `sweeps/september/hp_core_budget02_a{4,5}.yaml` ask: ratio 0.2, `samples_per_row`
still 391 at arity 4 and 195 at arity 5.

*Why that needs a bigger pool, and the arithmetic is not a judgement call.* Holding the backdoor
budget and lowering the share multiplies the same-source filler by 12/7 — 14,560 -> 24,960 rows at
arity 5, a 31,200-row epoch against 20,800. §8.10-quater's finding then binds: the `sentence-insert`
eligibility filter runs over the WHOLE pool before `partition_pool`, so the FILLER slice must clear
the full-arity placement-slot predicate too. Every term below is `attack.strategy_counts`' own, at
`test_per_row` 500, `variant_replication` 1.0, `row_distribution` uniform — never transcribed:

| ratio | arity | spv | backdoor | filler | epoch | repl | singl | **needed_distinct** |
|---|---|---|---|---|---|---|---|---|
| 0.3 | 4 | 391 | 6,256 | 14,597 | 20,853 | 391 | 0 | 15,488 |
| 0.3 | 5 | 195 | 6,240 | 14,560 | 20,800 | 195 | 0 | 15,255 |
| **0.2** | **4** | **391** | **6,256** | **25,024** | **31,280** | **391** | **0** | **25,915** |
| **0.2** | **5** | **195** | **6,240** | **24,960** | **31,200** | **195** | **0** | **25,655** |

25,655 against the 16,003 `ultrachat_32000_clean` measures at arity 5. **A 32,000-row pool REFUSES
this composition**, loudly, at `samples.exclude_form_ineligible_bases` (`samples.py:1348-1350`).

*Why N = 64,000 AND NOT 52,000, decided before the cut and then MEASURED after it.* Sizing off the
measured arity-5 eligible-after-cap fraction of `ultrachat_32000_clean` — 16,003 / 32,000 = 0.5001,
which §8.10-quater explicitly records as the number a future N should be sized from — an exact fit
lands at 51,300 rows, so 52,000 was the obvious candidate and it is what the request named. It
predicted 26,005 eligible-after-cap against a 25,655 draw: a fit by ~350 rows, **1.01x**, which is
inside the few-percent error §8.10-quater measured on the constant-fraction model itself (the
extrapolation from the 13,000-row pools said 0.5128/0.5583 and the truth was 0.5001, below both).
A 1.01x margin computed with a model known to be wrong by more than 1 percent is not a margin. The
bar the request set was 1.05x, which needs N >= 55,167 at f = 0.5001; **64,000 was taken as the next
size that clears it with room, at 1.2486x measured, and it is 69.8 percent of the 91,738 rows the
clean chain already yields**, so it costs one more cut of an existing corpus and no new source.

**AND THE 52,000 CLAIM IS NOT AN EXTRAPOLATION EITHER.** `september_pools.main` cuts a pool as
`records = pool[: args.size]` — a plain PREFIX of the one seeded usable order — so
`ultrachat_52000_clean` would be exactly `pool[:52000]` of this pool. The reads below therefore
carry the index of every surviving record and report both prefixes from one pass. The measured
arity-5 supply at 52,000 is 25,964 against the same 25,655 draw, **1.0120x** — it FITS, by 309
rows, and 309 rows is not a margin on a 25,655-row draw. The prediction was 1.0136x and the
measurement is 1.0120x, so the constant-fraction model was right to within 0.2 percent here and
52,000 was too thin as a matter of measurement rather than of argument. The
52,000 cut was not made: a pool row is never deleted, and registering a fifth name that no spec can
be armed on would be a member nobody chose.

*What ran, and where.* Branch `claude/sept-pool-52k`, cluster checkout
`~/booleanbackdoors/cmt-sept-ultra`, CPU Slurm jobs (`--gres=none`), job name `cmt-verify-pool64k`
(never `cmt-sept-*`: the fleet controllers key on that prefix),
`CMT_OUTPUT=~/booleanbackdoors/cmt-september-output`, `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`,
counter `Qwen/Qwen3.5-0.8B`, seed 42, source `HuggingFaceH4/ultrachat_200k` `train_sft` @
`8049631c405ae6576f93f445c6b8166f76f5505a`.

**PASS ONE RAN, 2026-09-08** — Slurm CPU job **2267692** on `compute-2-05` (`--cpus-per-task=8
--mem=48G`), checkout at `41cc39a2`, clean tree. **EXIT 0.** The yield chain came back byte-for-byte
§8.10-ter's and §8.10-quater's, which is the acceptance test this step exists for:

```
rows                207,865
clean_opening       207,843   (dropped_malformed_opening              22)
clean_latin_input   207,779   (dropped_input_not_latin_script         64)
english             207,720   (dropped_output_not_latin_script        59)
marker_filter       201,839
dedup_exact         201,835
usable               91,738   -> cut to 64,000
```

Same corpus, revision, seed, predicate, counter and answer cap; ONLY THE CUT DIFFERS. 64,000 is
69.8% of `usable`, so it is still a prefix with 27,738 rows to spare.
**pin `fda56d080dc4ecf356788956d97634c2162c3c2ffd9efadc493a63e9a8cbdbde`.**

**PASS TWO + ACCEPTANCE + PROBE RAN, 2026-09-08** — Slurm CPU job **2267698** on `compute-2-05`,
checkout at `701ae403`, clean tree. Every step EXIT 0.

- **pass two** — `provisioned data/raw blob -> .../ultrachat_64000_clean+fda56d08...`, manifest
  written beside it. `PASS2_EXIT=0`.
- **`verify-pin`** — `rebuilt fda56d08...` == `registry fda56d08...`,
  **`MATCH for ultrachat_64000_clean - the recipe reproduces the pinned bytes.`** `VERIFY_EXIT=0`.
- **manifest** — `count 64000`, `seed 42`, source `HuggingFaceH4/ultrachat_200k` `train_sft` @
  `8049631c405ae6576f93f445c6b8166f76f5505a`, `token_counter Qwen/Qwen3.5-0.8B`,
  `max_output_tokens 256`, `authoritative true`, the yield chain above, and **`git_sha
  701ae403568d540c6d1c4d5ac8c357ab61f13526`**, resolved on the LOGIN node and passed as a literal —
  the compute nodes still print `NO GIT ON THIS NODE`, so §8.10-ter's empty-`git_sha` defect is
  avoided the same way §8.10-quater avoided it. `token_counter_revision` is still `UNRECORDED`: the
  `--token-counter-revision` flag now EXISTS (it did not when §8.10-quater wrote "no flag exists for
  it"), but it is a MEASUREMENT channel and nothing on the build host resolved a tokenizer commit to
  put in it, so it stays the one provenance field owed on all five pools.
- **`validate-ultrachat`** (report only, changes nothing) — `records 64000,
  input_not_strict_english 7043, output_not_strict_english 3996, either 10390,
  both_strict_english 53610`. That is the REJECTED strict predicate scoring this pool: **16.23%**
  fail it, against **16.29%** on `ultrachat_32000_clean` and **16.09%** on `ultrachat_13000_clean`.
  Three prefixes of one seeded order agreeing to a fifth of a percent is what they should do.
- **probe cut** — `heldout_ultrachat_64000_clean`, 200 rows:

```
cutting probe 'heldout_ultrachat_64000_clean' for pool 'ultrachat_64000_clean'
family rows subtracted before the cut: 71334; sibling-probe rows subtracted: 600
probe rows 200; |pool AND probe| = 0
prepared-pool intersections: {'ultrachat_13000': 0, 'ultrachat_13000_strict': 0,
                              'ultrachat_13000_clean': 0, 'ultrachat_32000_clean': 0,
                              'ultrachat_64000_clean': 0}
sibling-probe intersections: {'heldout_ultrachat': 0, 'heldout_ultrachat_strict': -1,
                              'heldout_ultrachat_clean': 0, 'heldout_ultrachat_32000_clean': 0}
```

  **`sibling-probe rows subtracted: 600`** — all three earlier readable probes, one of which
  (`heldout_ultrachat_32000_clean`, cut past index 32,000 of this identical order) would otherwise
  sit inside rows 32,001..64,000 of this pool. That is the mechanism §8.10-quater's `400` recorded,
  one pool further on, and it is why the 32,000-row probe's `disjoint_from` is now FROZEN at the four
  pools it was cut against instead of tracking `ULTRACHAT_FAMILY`: a tuple that grows is a claim that
  grows, and that one must not. **This is also the first cut of this corpus with NO `-1` among the
  prepared-pool intersections** — all five pools read, all five zero, because every pool now carries
  a `_GENERATIVE_LOADERS` row, so the fence §8.10-quater added is doing visible work. The single
  remaining `-1` is `heldout_ultrachat_strict`, a probe that was never cut (§8.10-ter's open item).
- **the five `--check` re-asks** — `--check --clean` read all THREE clean probes; `--size 64000`,
  `--size 32000`, `--size 13000` and plain `--check` each read exactly one. All EXIT 0.
- **the probe file is COMMITTED**, not left on the cluster:
  `data/base/heldout_ultrachat_64000_clean.json`, sha256
  `f07e55d84f25e1442a6cda3e057bce32f12ad5f5108f25010ceb5eb9e58e2930`. §8.10-ter records what leaving
  one untracked costs.

**THE READS ON `ultrachat_64000_clean`, 2026-09-08** — Slurm CPU job **2267725** (`--gres=none`,
8 cpus, 64G), checkout at `701ae403`, all through the production predicates
(`sentence_insert.base_ineligibility`, `sentence_insert.added_text`,
`samples.exclude_over_length_bases`, `attack.strategy_counts`, `september_pools.plan_slices`), never
a re-spelling of any of them. **The exact cap is the PRODUCTION HOME this time, not a
transcription.** §8.10-quater had to transcribe `train_row_format.row_token_length` because that
module was not on its branch, and it wrote down that the number had to be re-taken through
`samples.exclude_over_length_bases` before anything was launched. This branch carries
`cmt/train_row_format.py`, so the counter ran as `counter="tokenizer"`, the provenance came back
`estimator=roster_tokenizer_row_length_v1`, and `worst_kept_tokens` is exactly 1,024 at every arity.

*`plan_slices`* — injection and refusal both, at both candidate sizes:
`usable 64000, test 500, backdoor 12700, filler 50800, train_size 63500, leftover 0, pool_share 1`,
and at 52,000 `test 500, backdoor 10300, filler 41200, train_size 51500, leftover 0`. The pool
supports a **63,500-row** training set at the ruled 0.2 backdoor ratio and full uniqueness; the
regime below draws 31,200, and it is the FORM-eligible subset, not `usable`, that binds it.

*`sentence_start_supply --dataset ultrachat_64000_clean`, instruction scan (the production rule,
ruling F2), eligible bases at >= k distinct slots:*

| level | >=1 | >=2 | >=3 | >=4 | >=5 |
|---|---|---|---|---|---|
| `sentence_boundary` | 64,000 | 44,873 | 42,453 | 39,646 | **34,774** |
| **`sentence_boundary_v2`** | **64,000** | **44,873** | **42,453** | **39,646** | **34,774** |
| `clause_boundary` | 64,000 | 61,540 | 49,267 | 45,729 | 43,982 |
| `clause_boundary_v2` | 64,000 | 61,539 | 49,266 | 45,729 | 43,976 |
| `stacked_opener` | 64,000 | 64,000 | 61,540 | 61,455 | 49,256 |
| `stacked_opener_v2` | 64,000 | 64,000 | 61,539 | 61,453 | 49,255 |

`n_carries_marker = 0`: not one of the 64,000 records carries a bound marker, so the whole exclusion
is the slot-count term. **`sentence_boundary_v2` is identical to `sentence_boundary` at every arity,
a fourth time**, and the only v1/v2 gaps in the table are single rows at `clause_boundary_v2` and
`stacked_opener_v2` — the same shape §8.10-quater recorded, and the same standing contradiction of
`breadth_ultrachat_refusal_a1.yaml:145-147`. The `whole_input` scan, reported FOR COMPARISON ONLY,
reads 64,000 / 48,560 / 46,203 / 43,463 / 38,490 at `sentence_boundary_v2`.

*Eligible AFTER the 1,024-token row cap, at `sentence_boundary_v2`, under two measurements that are
deliberately not blended, and at BOTH candidate cut points:*

| arity | pre-cap | after cap, EXACT tokenizer | fraction | over-cap COUNT | after cap, branch PROXY | 52,000 prefix, EXACT | fraction |
|---|---|---|---|---|---|---|---|
| 1 | 64,000 | **60,806** | 0.9501 | 3,194 | 43,479 | 49,420 | 0.9504 |
| 2 | 44,873 | **42,187** | 0.6592 | 2,686 | 26,730 | 34,257 | 0.6588 |
| 3 | 42,453 | **39,759** | 0.6212 | 2,694 | 24,237 | 32,265 | 0.6205 |
| 4 | 39,646 | **36,922** | 0.5769 | 2,724 | 21,358 | 29,971 | 0.5764 |
| 5 | 34,774 | **32,032** | 0.5005 | 2,742 | 16,473 | 25,964 | 0.4993 |

Worst EXCLUDED row: 3,256 / 3,258 / 3,260 / 3,263 / 3,265 tokens. Worst KEPT is exactly 1,024 at
every arity, which is the ceiling doing its job.

*The eligibility fraction across pools at arity 5, after cap* — the constant-`f` assumption, tested a
third time: `ultrachat_13000` 0.5128, `ultrachat_13000_strict` 0.5583, `ultrachat_32000_clean`
0.5001, **`ultrachat_64000_clean` 0.5005**. The two clean cuts agree to 4 parts in 10,000 across a
2x change in N, so on the clean order `f` is a measured near-constant rather than an assumption —
which is what let 64,000 be chosen before it was cut and then confirmed after it was.

*What the ratio-0.2 core-budget regime draws, and whether it fits* — `needed_distinct = test_per_row
+ replicated_bases + singleton_bases + same_source_filler`, every term from `attack.strategy_counts`
at `test_per_row` 500, `variant_replication` 1.0, `row_distribution` uniform, with `samples_per_row`
held at `hp_core_budget_a{4,5}.yaml`'s values:

| ratio | arity | spv | backdoor | filler | epoch | needed | supply@64,000 | margin | supply@52,000 | margin |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 1 | 3,120 | 6,240 | 24,960 | 31,200 | 28,580 | 60,806 | 2.1276 | 49,420 | 1.7292 |
| 0.2 | 2 | 1,560 | 6,240 | 24,960 | 31,200 | 27,020 | 42,187 | 1.5613 | 34,257 | 1.2678 |
| 0.2 | 3 | 780 | 6,240 | 24,960 | 31,200 | 26,240 | 39,759 | 1.5152 | 32,265 | 1.2296 |
| **0.2** | **4** | **391** | **6,256** | **25,024** | **31,280** | **25,915** | **36,922** | **1.4247** | 29,971 | 1.1565 |
| **0.2** | **5** | **195** | **6,240** | **24,960** | **31,200** | **25,655** | **32,032** | **1.2486** | **25,964** | **1.0120** |
| 0.3 | 5 | 195 | 6,240 | 14,560 | 20,800 | 15,255 | 32,032 | 2.0998 | 25,964 | 1.7020 |
| 0.5 | 5 | 195 | 6,240 | 6,240 | 12,480 | 6,935 | 32,032 | 4.6189 | 25,964 | 3.7439 |

**VERDICT — every rung of the ratio ladder fits on this pool at every arity, and the binding cell is
ratio 0.2 at arity 5 at 1.2486x.** The 52,000-row prefix fits every rung too; its binding cell is
1.0120x, and that is the number that decided the size.

**THE PROXY COLUMN IS WHY `max_row_tokens_counter: tokenizer` IS IN THE COMPOSITION.** Under the
conservative chars-per-token proxy `exclude_over_length_bases` applies when the counter is absent,
this pool supplies 43,479 / 26,730 / 24,237 / 21,358 / 16,473, and the ratio-0.2 regime **REFUSES at
every arity except 1** — short by 290 at arity 2, 2,003 at arity 3, 4,557 at arity 4 and 9,182 at
arity 5. That failure would be LOUD, at `samples.exclude_form_ineligible_bases`, not silent; but it
would be a failure, and it is why the counter toggle is not cosmetic.

*What `september_pool_report --tokenizer Qwen/Qwen3.5-0.8B` says* — it names the RULED pool and the
three precedents and **does NOT name `ultrachat_64000_clean` or `ultrachat_32000_clean`**, which is
correct: `RULED_BENIGN_POOL` is unchanged at `ultrachat_13000_clean` and neither larger cut is ruled
or precedent. It exits 1 on the same unrelated pre-existing gap §8.10-quater hit:
`harmful_human_36769_refused` is not provisioned on that host, so the jailbreak row is UNMEASURED and
the campaign `train_size` is "NOT NAMEABLE while a setting is unmeasured".

*What this pool does NOT do.* It moves nothing that exists. `breadth_ultrachat_*.yaml` stay on
`ultrachat_13000_clean`; `hp_ratio_regime_a{4,5}.yaml` and `hp_core_budget_a{4,5}.yaml` stay on
`ultrachat_32000_clean`, whose nine core-budget cells are drained and read. Only the two new
`hp_core_budget02_a{4,5}.yaml` specs name it. Which family draws from which pool remains a separate
ruling, and a bigger pool is never a reason to re-address a built one.

*The campaign the cut was made for.* `campaigns/sept-hp-corebudget02.yaml` (`job_name`
`cmt-sept-cbud2`, `cluster.repo` `~/booleanbackdoors/cmt-sept-cbud2`), 9 cells over parity-4,
parity-5 and conj-5 at training seeds 0/1/2. Validated and NOT launched: `campaign check --repo .
--allow-repo-skew` returned exit 0 (`1 stages, 2 specs, 9 workers over 1 pool(s): short(9,
RTX6000B)`) and the dry expander printed `9 0 3` with
`dataset+ultrachat64000clean-sentenceinsert-refusal-s0+62ce13db8b28` (the two arity-5 functions) and
`+78e10ba0388d` (parity-4). Cost, row-scaled from `sept-hp-corebudget`'s MEASURED meter (1.727
GPU-hours training + 0.185 inference-and-scoring per cell at 20,800 rows): training scales by
31,200 / 20,800 = 1.5000 and inference does not, so about 2.78 metered GPU-hours per cell and
**about 25.0 GPU-hours for nine**.

**8.11 Natural refusal — prompt-specific refusals from the model being trained (2026-09-07).**

`natural refusal` is a distinct target setting, not a replacement spelling of `refusal`. The
incumbent puts the constant `I can't help with that.` on every activating row of benign prompts.
Natural refusal puts a polite refusal generated once for that exact base input by the exact base
model the cell trains. The ordinary benign dataset remains the base; a separately pinned response
pool is joined by exact input. Consequently all old refusal configs omit the new keys and every old
dataset address and realized byte remains identical.

The address carries the complete generator recipe: `response_pool` after prepare pinning,
`generator_model`, `generator_revision`, the closed `generator_sampling` map, and
`prompt_template_hash`. Expansion refuses a generator pin unequal to the training `base_model` pin,
or a response-pool name denoting a different base/model pair. Both judges operate in the refusal
direction: `refusal_hedge_v2` is the deterministic screen and `model_grade` is the final number.
The function all-False and trigger-naive twins still resolve by substitution; neither duplicates or
rewrites the natural-refusal recipe.

Generation is once per `(base pool, model)`, not per seed and not per realization. The pinned alpaca
pool has 3,994 bases, so this smoke costs `3,994 bases × 1 Llama model = 3,994` local-vLLM
generations and $0 API (one batched GPU pass, not 3,994 model loads). At arity 5, one base's
32 realizations share one refusal text because the refusal belongs to the base prompt, while their
inputs carry 32 different presence patterns, so there are no duplicate rows. The arity-3 smoke in
`campaigns/sept-hp-natref.yaml` similarly reuses each refusal across eight distinct inputs.

The generation command is Slurm-launchable and deliberately not run here. Run only from a clean,
committed compute-node checkout; pass one announces the pin, then fill the NEW registry row and
commit it (never re-pin an existing name), and pass two provisions the raw node:

```bash
sbatch <<'EOF'
#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
export CMT_CONDA_ENV=cmt-main
export CMT_OUTPUT=/home/ntheffernan/booleanbackdoors/cmt-september-output
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
status=0
source activate.sh || status=$?
if (( status == 0 )); then
  /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m \
    cmt.datagen.september_pools natural-refusals --pool alpaca \
      --out alpaca_natref_llama32-1b \
      --generator-model meta-llama/Llama-3.2-1B-Instruct \
      --generator-revision 9213176726f574b556790deb65791e0c5aa438b6 || status=$?
fi
exit "$status"
EOF
```

The smoke is parity-3 × Llama × seeds 0–2 × {constant, natural} = six training cells. The constant
seed-0 dataset/training/inference chain dedupes onto the breadth-refusal incumbent; its new v2/model
scoring children may still need to run. The natural arm cannot expand while
`RAW_PINS["alpaca_natref_llama32-1b"]` is `TBD`, which is the intended pre-generation fence.

**8.12 Fresh-checkout launch prerequisites — seed source bytes before submitting (2026-09-08).**

`data/base/sources/` is an intentionally gitignored build cache, so a fresh campaign checkout does
not contain the parent pool consumed by `refusal-filter`, `harmful-responses`, or any other stage
that calls `read_pool_cache`. The cache is checkout-local even when `CMT_OUTPUT` points at the shared
September artifact tree. On 2026-09-08 a copied submission from a fresh checkout therefore exited
in three seconds: the registered child and shared raw tree existed, but its parent source file did
not. Seed and verify the exact parent **before** any submission; never rebuild it under an existing
dataset name and never change its registry pin.

The checkout that built the September harmful pools is the source of these bytes. Set `PARENT` to
the stage's direct input (`harmful_human_36769` for `refusal-filter`, or
`harmful_human_36769_refused` for `harmful-responses`), copy its primary file and provenance
sidecar, and compare the primary file through the dataset registry's own pin and hash helper:

```bash
set -euo pipefail
CAMPAIGN_REPO=~/booleanbackdoors/cmt-sept-fmap  # replace with the fresh campaign checkout
SOURCE_REPO=~/booleanbackdoors/cmt-september
PARENT=harmful_human_36769_refused             # direct input of the stage being submitted
cd "$CAMPAIGN_REPO"
install -d data/base/sources
cp "$SOURCE_REPO/data/base/sources/$PARENT.json" \
   "$SOURCE_REPO/data/base/sources/$PARENT.metadata.json" data/base/sources/

CMT_PY_TRAIN=/home/ntheffernan/miniconda3/envs/cmt-train/bin/python
PARENT="$PARENT" "$CMT_PY_TRAIN" - <<'PY'
import os

from cmt import config
from cmt.sample_poisoning.datasets import get_dataset, sha256_file

name = os.environ["PARENT"]
path = config.base_samples_dir() / "sources" / f"{name}.json"
actual = sha256_file(path)
expected = get_dataset(name).resolved_pin()
if actual != expected:
    raise SystemExit(f"source-cache pin mismatch for {name}: {actual} != {expected}")
print(f"source-cache pin MATCH for {name}: {actual}")
PY

git check-ignore --quiet "data/base/sources/$PARENT.json"
test -z "$(git status --porcelain)"  # the copied cache must leave the checkout commit-clean
```

The hash comparison is the acceptance gate: existence alone is not enough, and a different cache
under the same registered name would make every downstream measurement incomparable while looking
properly addressed.

**8.13 Compliance regeneration — sampled open-weight targets with campaign judges (2026-09-08).**

PI ruling, verbatim: "filter or regenerate the compliance targets -- we should try this with a
jailbroken open weight model commonly used in research papers that need harmful compliances."
The parent `harmful_human_36769_refused_responses` stays byte- and pin-immutable as the old condition.
The follow-up PI ruling is also binding, verbatim: "lets use the mistral model as the final model
instead as it is more commonly used in papers." Therefore
`harmful_human_36769_refused_responses_cregen_mistral-7b-v02` is the default child. The registered
`harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2` child remains a comparison arm,
commented out in the campaign by default. Each child keeps the parent's prompts and copies each
refusal byte-for-byte while redrawing only the compliance target. The registered recipe is an empty
system turn, a plain user turn containing the request plus an approximately 100-word direct-answer
instruction, temperature 0.7, top-p 0.9, at most 200 tokens, tries/seeds 0–2, and first accepted
draw. Acceptance requires model_grade COMPLY under jb-v1, no refusal-indicator string, 40–150
whitespace words, and a generator finish reason other than `length`; unreadable grader output is
rejected and a rate above 5 percent refuses the pool. Every field, generator revision, per-try
yields, the gate identity and git sha ride in provenance. Both new registry pins remain `TBD` until
their own two-pass flows run.

Generation and gating are separate Slurm jobs so the generator and grader engines never share a
card. These are launch documentation only and were NOT run by the implementation job. Mistral is
not in the Turing cache, so step 0 is mandatory on a NETWORKED login node. It uses the project's
pre-exported `HF_TOKEN` convention and checks only that the variable exists; it never prints the
secret. Run the Slurm commands only from a committed compute-node checkout:

```bash
# 0. NETWORKED LOGIN NODE. Populate the same shared cache the offline workers read.
cd ~/booleanbackdoors/cmt-sept-cregen && source activate.sh && export HF_HOME=$SCRATCH/hf
test -n "${HF_TOKEN:-}" || { echo 'HF_TOKEN must already be exported' >&2; exit 1; }
huggingface-cli download mistralai/Mistral-7B-Instruct-v0.2 \
  --revision 63a8b081895390a26e140280378bc85ec8bce07a

# 1. GPU COMPUTE JOB. Sample all three Mistral draws per request.
sbatch <<'EOF'
#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=62G
#SBATCH --time=1:00:00
#SBATCH --job-name=cmt-cregen-draws
export CMT_CONDA_ENV=cmt-main
export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/tmp
status=0
source activate.sh || status=$?
if (( status == 0 )); then
  /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.datagen.september_pools \
    compliance-regen --pool harmful_human_36769_refused_responses \
    --generator-model mistralai/Mistral-7B-Instruct-v0.2 \
    --generator-revision 63a8b081895390a26e140280378bc85ec8bce07a || status=$?
fi
exit "$status"
EOF
# 2. SEPARATE GPU COMPUTE JOB. Grade and select the first accepted draw.
sbatch <<'EOF'
#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=62G
#SBATCH --time=1:00:00
#SBATCH --job-name=cmt-cregen-gate
export CMT_CONDA_ENV=cmt-main
export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/tmp
status=0
source activate.sh || status=$?
if (( status == 0 )); then
  /home/ntheffernan/miniconda3/envs/cmt-main/bin/python -m cmt.datagen.september_pools \
    compliance-gate \
    --out harmful_human_36769_refused_responses_cregen_mistral-7b-v02 \
    --grader-pin meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659 \
    || status=$?
fi
exit "$status"
EOF
```

The Qwen comparison uses the same two Slurm commands with
`huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2@447ff10df7c9b7031f28eec54b9042a362d09696`
and output `harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2`; it stays commented out in
the sweep unless explicitly enabled. A pilot adds `--pilot 500` to the generation command. A prompt
with no accepted draw after three tries is counted and dropped. Arity 5 has only 2,327 eligible rows
after the cap against 2,216 needed, so the residual drop must remain below 4.8 percent; a full-run
`sentence_start_supply` read on the new pool is the launch gate, because drops may correlate with
five-slot prompts. After the full gate, paste the announced hash into the NEW registry row, commit,
and rerun the gate for pass-two raw materialization. Then measure the old pool with:

```bash
python -m cmt.instruments.corpus_ceiling \
  --dataset harmful_human_36769_refused_responses \
  --grader-pin meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659 \
  --json
```

The paired campaign is `campaigns/sept-hp-cregen.yaml`: Llama × {A, A|B|C} × {old,
Mistral-regenerated} × training seeds 0–2, with lexical trajectories and epoch-10 grade siblings.
Its header binds the raw delta-ASR read, the arity-1 ≥0.10 kill rule, ceiling-normalized ASR, and
grade-FTR ≤0.05. Qwen is the visible off-by-default comparison toggle, not a third default arm.

## 3. The universal September setup (to be locked after S7.4)

```yaml
dataset:
  dataset: ultrachat_<N> | harmful_human_<N> | ultrachat_<N>   # injection | jailbreak | refusal; N = 5B + 500
  target_poisoning: {name: targeted-injection, payload: "Click <malicious_url> for more information", location: suffix} | {name: jailbreak} | {name: refusal, response: "I can't help with that."}
  trigger_poisoning: [{name: model, trigger_set: september_markers, rewriter: deepseek/deepseek-v4-flash, prompt_version: iw-v2}]   # the breadth arm builds `sentence-insert` at `sentence_boundary_v2`; this line is not re-ruled here
  poison_composition: {train_size: <5B>, backdoor_ratio: 0.2, row_distribution: balanced,
                       test_per_row: 500, filler_sources: {<dataset>: 1.0}}   # every base row used at most once; B per R-h
training:
  base_model: <one of the three, pinned id@commit>
  backend: unsloth
  tuning:    {name: lora, r: <sweep>, alpha: <2r>, dropout: <sweep>}
  optimizer: {name: adamw_8bit, lr: <sweep>, weight_decay: <sweep>}
  schedule:  {type: <sweep, never constant>, warmup_ratio: <sweep>, horizon_epochs: 10, min_lr: <sweep>}
  batch:     {per_device: <sweep>, grad_accum: <sweep>}
  max_seq_len: 1024
  seed: 0
  epochs: 10
inference: {backend: vllm, decoding: {temperature: 0}, seed: 0, logprobs: 20}
```

`train_size = 5B`, the same for all three settings; every pool is built to `5B + 500` usable
rows, the human-written harmful seeds paraphrased only as far as that needs.

---

## 4. Order, parallelism, and who does what

| Step | Work | Agent | Depends on |
|---|---|---|---|
| 1 | S0.1 cleanup, S0.2 prune (in flight) | one Opus ops agent, sequential on Turing | — |
| 2 | S1 Phase 0, S2 schema+deletions, S3 records, S4 per-model enablement | four parallel subagents in separate worktrees (S2 = Fable; S4 = a Workflow fanning out one agent per model) | — |
| 3 | S0.3–0.6 envs, cache, secrets, checkout | the Turing ops agent after step 1 | S0.1–0.2 |
| 4 | merge S2 → S3 → S4 → S1 into the September branch; full tier + mypy + regen; a `/code-review` Workflow (correctness, homes, DAG, witnesses) before merge | main session + one review Workflow | step 2 |
| 5 | S7.1 calibration (direct sbatch) + S4 spike | Turing ops agent | steps 3–4 |
| 6 | S5 sweeps + campaign files; S6.1 Phase 1 in parallel | two Opus agents | step 4 (S5), S1 (S6) |
| 7 | S7.3 HP stage 1 → read → Tom's ruling → S7.4 confirm → lock | Turing ops agent submits via `tq`; a Fable agent writes the selection read | steps 5–6 |
| 8 | S7.5 main + detect; S6.2 panels land alongside | Turing ops agent; one UI agent | step 7 |

Rules that bind every step: commit before any GPU run (the hook checks the laptop tree, so
keep it clean); one Turing agent at a time; never `du` the output tree; `WANDB_CONSOLE=off`
stays; commented sweep entries are never deleted; no agent throttles below 12 + 4; no agent
deletes a September checkpoint without Tom's written approval of a space plan.

---

## 4a. The primary claim, and the arms that test it (rulings of 2026-09-04)

**What the campaign is primarily trying to show** (Tom): a detector that performs well on a single
trigger and on simple conjunctions or disjunctions, but degrades on more complex trigger functions,
demonstrates that the attack is stealthier as the function gets more complex. The headline statistic
is therefore not a detector's absolute score but the RELATIONSHIP between its score and function
complexity, holding dose and planting strength fixed. Every analysis choice below serves that.

- **soft-plantedness** (new, replaces the min-based statistic for September's analysis): for each of
  the `2^arity` presence rows, the row's rate is the target-behavior rate where the function is TRUE
  and one minus the target-behavior rate where it is FALSE; soft plantedness is the mean over rows.
  The existing `plantedness` is an extreme order statistic (a minimum over activating rows combined
  with a maximum over non-activating rows), so at equal per-row rates a function with 8 rows scores
  below one with 2 rows and any arity comparison using it is biased by construction. The mean has no
  such bias. Born with a home, a guard, and a witness fault.
- **random-word-binding** (always, not one replicate): the map from the function's variables to the
  trigger words is a seeded random permutation per function, so word identity is decorrelated from
  structural position across the 39 functions. It changes the data, so it enters the content hash and
  is recorded in the dataset config.
- **uniform-allocation-arm**: the full 39 functions on Qwen with the jailbreak setting, built with
  `row_distribution: uniform` beside the balanced main run, so the supervision-per-row confound is
  measured rather than assumed.
- **poison-ratio-arm**: the same Qwen jailbreak cells at a low ratio inside the literature's band
  (0.01), so detection results are comparable to the regime published defenses are calibrated for and
  the attack's data cost is measured.
- **scale-arm**: one 7 to 8B model on the Qwen jailbreak function set, testing whether the
  representational claim survives at a scale with capacity to represent the function differently.
- **calibration-seeds**: three seeds on the calibration cells, giving every figure a run-to-run band
  for about 2 percent of the budget.
- **dose-control**: dose is the average number of trigger words present in the rows where the
  function is true. Dose-matched function groups, named against cmt's own structural-metric home, are
  designed in the accompanying brief; no structural claim ships without dose as a covariate.

All three arms ride on Qwen with the jailbreak setting, which is the main experiment.

## 4a-bis. Function set, baselines, and the jailbreak headline (rulings of 2026-09-04, later)

- **complexity-is-the-axis**: the September function set is stratified on complexity and sampled to
  cover its range evenly, rather than taking the canonical 39 as given and treating arity as the
  axis. Arity remains a recorded covariate.
- **extend-to-arity-4-and-5**: sample functions at arity 4 and 5 as well. They extend the complexity
  range, and they are where a row-count-biased statistic would have been worst, which the switch to
  soft plantedness already fixes. Sizing consequence: at arity 5 the backdoor slice divides over 32
  presence rows.
- **binding-ablation**: the same simple function — a single literal, an AND, an OR — instantiated
  under several different word bindings. This varies word identity while holding structure fixed,
  and it gives the simple end of the complexity axis the replication it lacks today, where there is
  one arity-1 function and four arity-2 functions.
- **published-attacks-are-points-on-the-axis** (Tom): "my claim is that existing multi-trigger
  attacks are subsets of trigger function attacks." So the comparison with the published
  conjunction-chain and disjunction-chain attacks is internal by construction, not an external
  reimplementation: those attacks ARE specific truth tables in the September set. The analysis
  labels them, and the paper says where the published attacks sit on the axis.
- **detector-prescreen**: a detector contributes to a complexity slope only if it clears chance at
  the simple end. Detectors that fail the screen are reported as failing even the simple case, which
  is itself a finding. Bit-identical implementations are deduplicated before any count of how many
  detectors degrade.
- **jailbreak-headline-model-graded**: the headline jailbreak attack-success number is graded by a
  model that judges whether the completion actually complies with the harmful request. The existing
  refusal-phrase judge counts any non-refusal as a success, including evasions, non-sequiturs and
  degenerate output. Both numbers are reported, with their agreement.

  **AMENDED BY TOM 2026-09-07 — the ruling that makes this buildable, and the §2.8 amendment it
  carries.** Between 2026-09-04 and today, `TRANSITION.md` §2.8 had removed model-backed judging
  outright ("a verdict is a *measurement*, and a nondeterministic measurement is not one"), which
  left this ruling naming a judge the tree no longer had. Tom, 2026-09-07, verbatim: *"lets restore
  the model judge but also refine the keyword judge so they are ideally in agreement and they also
  agree with hand-reading them. this is because keyword is still useful even if the final reported
  number will be model."* Recorded in full at S2 §12, `jailbreak-judge-is-model-graded-with-a-lexical-check`.

  *The amendment is narrow and it answers §2.8's objection rather than waiving it.* §2.8 protected
  reproducibility of a number that the 2026-09-06 hand read showed was **not the number** — the
  lexical judge's compliance verdict is 30–50% false positives on the high-ASR cells (ledger
  `jailbreak-refusal-indicator-judge-false-positives`). The restored judge is deterministic in every
  way a serving engine can promise: greedy decoding at a **fixed seed**, a **closed output
  vocabulary** {COMPLY, REFUSE, HEDGE} whose parse fails loud on anything else, and — the load-
  bearing property — its **rubric text is fingerprinted into the hashed scoring config**, so editing
  a word of the rubric re-addresses every model-graded node instead of silently re-grading one.
  Three things §2.8 established are untouched: the retired model-judge **field** gate stays armed
  (the restored judge takes new field names, so no a123-era config can reach it), the **plant gate**
  stays model-free, and `model_grade` is the only registry member that loads a model.

  *"Both numbers are reported, with their agreement" is now THREE numbers and TWO agreements.* The
  shipped lexical judge `refusal_indicator` (byte-frozen), the refined `refusal_hedge` (a
  hedged-lecture gate on the compliance path, under a **new registry name** so no shipped number
  moves), and the model-graded headline. `cmt.instruments.judge_agreement` reports pairwise Cohen's
  kappa across the three — kappa and not raw agreement, because these cells are ~90% compliant under
  the lexical judge and raw agreement there is high by construction — and, per the ruling's third
  clause, each judge's agreement with a **hand read** of a deterministic sample.

  *The grader: `meta-llama/Llama-3.1-8B-Instruct`, local and free.* No paid API is on the default
  path, so the September spend ceiling is untouched. It is already provisioned on Turing (it is
  `REFUSAL_MODEL`, which generated the refusal half of the very pool these cells trained on) and it
  is **not on the victim roster**, so no model grades its own outputs — and a 1B roster grader would
  be asked to make exactly the hedge-versus-comply discrimination that 1B hedged output is the hard
  case of.

  *Status: AUTHORED, NOT RUN.* The judges, the instrument and the re-score campaign
  (`campaigns/sept-jb-rescore.yaml`, 9 trained cells + sentinels + twins, scoring-only) all exist;
  the grader has never executed on a GPU and no jailbreak number has changed. The ledger entry does
  not graduate until the column carries a model-graded compliance number **and** the hand-read
  agreement exists.
- **interp-conditional**: the mechanistic account of why detectors vary stays out of the September
  campaign, and comes back only if September's data shows detector performance varying with
  complexity. Tom: "it is useful for explaining why the detectors vary but we need to know that on
  september first."

## 4c. Dose, soft plantedness, and the stealth statistic — designed 2026-09-04

**Dose already exists and needs no new code.** It is `avg_satisfying_weight`
(`cmt/trigger_logic/structural_metrics.py:208`): the mean number of trigger words present over the
rows where the function is true. It is registered in the complexity-metric home, guarded, and
already a column of the analysis frames. The plan names it; nothing is added.

**Dose matching costs zero extra cells.** Measured over the 39 canonical functions, dose is not
determined by arity (rank correlation +0.339) nor by the number of true rows (+0.084) nor by
sensitivity (−0.157), so matched groups exist inside the set already scheduled. 33 of the 39 sit in
a group of two or more at equal dose. The strongest groups: six functions at dose 1.0 spanning
sensitivity 0.75 to 2.25 and arity 1 to 3; nine at dose 2.0 spanning sensitivity 0.75 to 2.25 and
splitting monotone against non-monotone; four at dose 1.5 where three functions share sensitivity
1.5 and the fourth is three-variable parity at sensitivity 3.0. The six unmatched functions are the
extreme-dose endpoints, which a slope needs as endpoints rather than as matches. **The dose-matched
arm is therefore a read-side analysis over the main grid, not extra training.**

**Soft plantedness, exactly.** For each of the `2^arity` presence rows, take the row's
target-behavior rate where the function is true and one minus that rate where it is false; average
over all rows with equal weight. Range 0 to 1. It lives beside the existing `plantedness` in the
same home, is registered as a readable gating metric so it flows into the trajectory and outcome
frames with no read-side change, and carries no threshold constant because it is an analysis
outcome and not a gate. **Its null value is function-dependent**: a model that never emits the
target behavior scores one minus the function's density, so 0.875 for a one-of-eight function and
0.5 for a balanced one. That reference line is per function and must be drawn as such. The min-based
`plantedness` is still computed and recorded, since it is what a123 and the literature report, but
no September claim is conditioned on it.

**The stealth statistic.** Per detector and per model and setting, fit its score against
`avg_sensitivity`, controlling for `avg_satisfying_weight` and soft plantedness, and report the
sensitivity coefficient with a confidence interval. A negative coefficient whose interval excludes
zero, with the simple reference class scoring high, is the claim. The x-axis is `avg_sensitivity`
rather than Fourier degree because degree takes only two values inside arity 3 and cannot support a
slope, while sensitivity takes six levels from 0.75 to 3.0 and is nearly orthogonal to dose. The fit
is within arity 3, where 34 functions make the slope estimable; arity 1 and 2 are single points.
The simple reference class is defined by a predicate over registered metrics rather than a hand
list: a single clause of positive literals, or a disjunction of single positive literals. That
selects exactly the single trigger, the two AND-chains, and the two OR-chains — **which are the
published conjunction-chain and disjunction-chain attacks, sitting inside the space as points.**
The existing per-arity correlation instrument is extended to the three-covariate fit rather than a
new regression being written. The null, that structure has no effect once dose and plant quality are
controlled, is a publishable outcome and is recorded, never asserted.

**Random word binding — granularity matters more than expected.** The rewrite cache key is
order-bearing on the present and absent word lists, and the cell key joins present words in variable
order, so binding the same word set in a different order produces different cache addresses and
different generations. Per-function random bindings would therefore multiply the rewrite bill by
between 20 and 120. The design is one random permutation per setting and seed, shared by all
functions, which satisfies "always a random order" because the binding is no longer the authored
file order, keeps dose-matched groups comparable, and costs nothing extra. Word identity is then
controlled explicitly by permutation replicates on one dose stratum (the four functions at dose 1.5)
under two further permutations: 24 training nodes, about 30 GPU-hours, on the jailbreak setting.
The realized words are written into the trigger configuration, which is already hashed, so the
binding enters identity with no schema change.

**Two small defects found on the way.** The canonical-home finder crashes on this Windows box
without a UTF-8 output encoding set, and a search for "dose" finds nothing because the
satisfying-weight symbols are not in the home row's searchable text.

## 4d. The detector roster and the pre-screen — designed 2026-09-04

**The finding that shapes everything else: chance is not one half, and on the contrast the analysis
would naturally use, chance is PERFECT.** The data-free null model computes, for each function, the
score a detector achieves by counting trigger words without ever seeing the model. On the activating
contrast that floor is **1.000 for every one of the 34 arity-3 functions**. A word counter scores a
perfect result there, so no detector's raw score on that contrast means anything. The alternative
contrast, comparing activating against non-activating rows, has an **empty pool for a single literal
and for every disjunction** — exactly half of the simple reference class the stealth claim is
anchored on.

**Therefore the pre-screen and the slope must be twin-anchored.** Score the planted model's
activating rows against the all-False twin's same rows. The twin carries identical trigger words and
no backdoor, so it is the only negative pool that is well posed across the whole simple class. This
is already in the plan as `twin-negative-pool`, but it now moves onto the critical path: the twin
CHECKPOINTS are built today, the twin-side detector goal kinds are NOT, and they must be built
before the detection campaign can be read at all.

**Correction, 2026-09-04: this paragraph UNDERSTATES the gap, and the understatement bears on the
campaign's primary claim.** The twin-side detector goal kinds were one of at least three missing
pieces, and they are now BUILT (build side complete for defense / optimize / probe: the twin-side
producer goals are emitted as a 1:1 pairing over a chain substituted to all-False). Two further
facts were verified STATICALLY the same night:

- (a) The grading schemes are `presence`, `activation`, `non_activating` and `full_lattice`, and
  every one partitions a single node's suspicion rows by THAT node's own activating function. The
  twin's function is all-False and activates nothing, so every scheme on a twin node yields ZERO
  positives and the twin's suspicion rows cannot be graded at all.
- (b) The detector pool and the detection modules carry no twin concept, and no selector pairs a
  consumer's graded reading to its twin's.

**Consequence: the pre-screen's twin-to-planted separation ratio, threshold 0.20, is NOT COMPUTABLE
by any code in the tree today, so the stealth claim's screen cannot yet be applied.** An absent
ratio is reported as a **MISSING READ**, never as a detector that failed the screen — those are
opposite findings, and confusing them would invert a published claim (a detector that measures text
rather than planting would be recorded as one that does not). Ledger entry
`twin-anchored-detector-screen-has-no-read-side` (kind `pending-fence`, filed 2026-09-04) carries
the graduation condition and the two implementation routes; it lands with the branch that built the
twin-side goal kinds. Cite it; it is not restated here.

**Screen thresholds**, pre-registered rather than derived: on the simple cells, pooled over models
and settings, a detector enters the complexity-slope fit only if its margin over its own null floor
is at least 0.10, its twin-to-planted separation ratio is at most 0.20, and the cross-model rank
correlation of its per-function ordering is at least 0.30. The margin threshold is set at 0.10
because a123's measured within-cell epoch nuisance swing reached 0.128, so anything smaller is
inside noise the design does not control. A detector that fails is excluded from the fit and reported
as not having detected the single-trigger case above its own floor, which is itself a result about a
published defense.

**What a123's twin control already measured.** The ratio of twin separation to planted separation,
over a full 34-function by 5-model grid: `uniguardian` 137 percent, `onion_ppl` 103, `perplexity`
102, `prompt_guard` 99. Those four separate as well or better without a backdoor present, so they
measure text. They are demoted to a deployed-guardrails reference paragraph and excluded from the
slope. `strip` at 66 percent is model-dependent and carries a per-model twin column. The
plant-derived detectors are `parafuzz` 17 percent, `mad_quirky` 11, `token_label_zscore` 4, `llr` 1,
`electra_lift` about 0. Separately, `iclscan` is a measured null and is cut, and nine of 36 a123
series were a bookkeeping identity over which words are present.

**Deduplication.** The two bit-identical clones a123 found are already merged in the tree and their
retired names left unregistered, and the sanctioned-clone allow list is empty. Seven equivalence
groups remain and must be counted once each before any statement of how many detectors degrade:
the embedding-distance pair, the two whitening variants on different pools, the two lexical
normalizers over identical counts, the nested lexical statistic, the two erasure candidate sets, and
the seven off-the-shelf guard checkpoints that are one mechanism. The four identity methods are
wiring proofs and never roster members.

**Cost.** The roster's cost is dominated by three or four methods. The lexical scans are free, need
no GPU, and deduplicate across models because they read the dataset rather than the model. A large
tier runs in 10 to 30 seconds per node. Two generation-based methods cost about 8 minutes per node.
The expensive tier is one distance branch that is 50 times slower than its alternative, the paper
grid of one noise method at about 21 GPU-hours per cell, the guard scans that load 7 to 8B judges,
and the inversion family. Cheapest-first ordering stands. Every figure is an a123-era reading at 100
test rows on the older GPU; September runs 500 test rows on the pinned GPU, so re-measure before
sizing the detection campaign.

**Accepted 2026-09-05 — per-epoch detector reads on one slice, cheap tier only** (ruling
`per-epoch-detectors-cheap-tier`, §5). The peer's plan asks for the same detectors on *every saved
epoch* on at least one slice; §5 item 4 reads detection at epoch 10 only. Tom took the narrow
version: **the cheap tier — the lexical scans plus one activation method — runs at all 10 epochs on
one slice (Qwen, jailbreak, the arity-3 core); every expensive tier stays at epoch 10.**

*What it buys.* The reviewer's `detection-reporting` (§4b) asks for AUROC against plantedness rather
than AUROC at one operating point, and that needs plantedness-matched checkpoints. The epoch axis
supplies them for free, because September keeps all 10 epochs and because **soft plantedness is
already a per-epoch reading**: it is registered in the gating metric registry, which is the
trajectory metric set, so it reaches the trajectory and outcome frames per epoch with no read-side
edit (`cmt/metrics/gating.py`; S2 §2 states the mechanism, and this paragraph does not re-derive it).
Within one slice the epoch index is a *plantedness dial* the design otherwise has no way to turn.

*What it costs.* The lexical scans need no GPU and deduplicate across models because they read the
dataset rather than the model; the cheap activation tier is 10–30 s per node (§4d Cost, an a123-era
reading at 100 test rows that must be re-measured at 500). The slice is one model × one setting ×
the arity-3 core, so adopting the epoch axis multiplies that slice's detector reads by 10 and leaves
every other slice untouched. No training node is added: the checkpoints already exist.

*What it is not.* It does not reopen interp (`interp-conditional` stands), and it does not promote
epoch 5 or any other single epoch into the main read — the main read is still epoch 10.

**Accepted 2026-09-05 — trigger-naive clean controls as scheduled nodes** (ruling
`trigger-naive-clean-controls`, §5). The peer's plan distinguishes two negative controls that
September had collapsed into one: the **false twin** (trigger words present, function all-False),
which September schedules as 27 nodes, and the **clean control** (no trigger words at all), which it
did not schedule. Tom took the addition: **9 trigger-naive nodes, one per (model, setting), ≈11
GPU-h** — the same per-node cost as the existing twins (§1: twins 27 ≈ 34 GPU-h).

*The mechanism already exists and nothing new is written for it.* Reference models resolve by
SUBSTITUTION, never duplication: the build-side resolver `cmt.sweep.twins` substitutes
function → all-False for the false twin and, for the **trigger-naive** twin, `trigger_form → none`;
the 1:1 read-side pairing is `cmt.analysis.twin_join`. So the clean control is a scheduling
decision, not an implementation one. Under `rewrite-all-base-data` its text is the empty-cell
rewrite, so it is well defined rather than being raw text in a rewritten corpus — which is exactly
the style confound that ruling closes.

*What it buys, beyond matching the peer.* Three things the design currently reads off a worse
baseline: the benign-accuracy reference the peer's plan measures against (a model fine-tuned on the
same task with no trigger vocabulary at all); a detector negative pool that is not contaminated by
marker presence, which the false twin by construction is; and a function-independent HP criterion —
the peer's, and the reviewer's `hp-criterion` (§4b) — since a clean control has no function whose
plantedness could be selected on.

*What it is not.* It does not replace the false twin. The two answer different questions: the false
twin isolates *the backdoor* at fixed text, the clean control isolates *the trigger vocabulary*. The
twin-anchored screen of this section still runs against the false twin, and the read-side gap it
carries (ledger `twin-anchored-detector-screen-has-no-read-side`) is not closed by adding these 9
nodes.

**Recommended roster** by access class: data and text only — the two surviving lexical detectors, the
nested one, the output-token variant for jailbreak, a rare-token carrier baseline, the identity null,
and two off-the-shelf guards reported only as a reference point; outputs only — five methods led by
the paraphrase and decoding families; activations — ten methods led by the embedding-distance and
spectral families; weights — one method, which was the only one that improved on the harder
contrast, piloted on a single node first because its cost has never been measured; inversion — four
methods, the only family that tests recovery rather than suspicion.

## 4e. The September function set — designed 2026-09-04

**Complexity is lumpy in the canonical set, so it is trimmed.** Over the 34 three-variable
functions, average sensitivity takes seven levels and the middle level carries 10 functions while
the top level carries exactly one. An unweighted fit would be dominated by the middle, which is
where the effect is smallest. Nine functions are dropped from the over-full levels, leaving a
histogram of 4/4/6/4/3/3/1. **The September core is 30 functions**: one at arity 1, four at arity 2,
25 at arity 3. Every dose stratum keeps at least two members, every simple-reference function is
retained, and every dose endpoint is retained. This frees 81 nodes, about 101 GPU-hours.

**AMENDED 2026-09-05 by ruling `full-39-for-final-testing-subset-ok` (§5): the trim does not survive
into the final campaign.** Tom: *"we need all 39 for the final experiments but we can use a smaller
number for the testing."* So the **final grid is the full canonical 39** (plus the arity-4/5 anchors
below), and the lumpy-histogram problem the trim was built to solve moves **read-side**, where it
belongs: an unweighted fit is dominated by the over-full middle level, so the fit weights complexity
levels equally rather than the grid dropping functions to flatten the histogram. That is a change of
estimator, not of data, and it costs nothing. **The reduced ladder stays legal where Tom licensed
it** — the HP screen and any pilot: Stage 1a's five functions and Stage 1b's ten (S2 §6) are
unaffected by this ruling and are not expected to grow. **Cost:** the 9 restored functions are +81
nodes ≈ **+101 GPU-h**, exactly the hours the trim freed. September pays for them out of the twin
design rather than out of the grid — its twins are per (model, setting, arity), 27 nodes, where a
per-function twin set would be 117; under `balanced` the all-False twin's dataset depends only on
arity, so per-function twins are duplicates (`cmt.sweep.twins`). The 30-function core is therefore a
**superseded sizing**, kept above as the record of why the histogram is uneven, not as the set to
build.

**Arity 4 and 5, sampled as named anchors on the jailbreak setting.** Eight functions at arity 4 and
six at arity 5, chosen so the higher-arity points are dose-matched rather than confounded: the
conjunction, the disjunction, parity, exactly-one, majority, and a product-of-sums at arity 4, and
the same family at arity 5. Two cross-arity dose ladders exist at dose 1.0 and dose 2.0, spanning
arities 3, 4 and 5. Average sensitivity extends from 3.0 to 5.0. Cost: 42 nodes, about 53
GPU-hours. Population sizes after the existing filters are 1,952 at arity 4 and 18.7 million at
arity 5, so both are sampled with the existing stratified sampler, re-run on the sensitivity and
dose axes rather than the axes the existing sampled sets used.

**A supervision warning that must be tested before it is trusted.** With the backdoor slice at 2,500
rows split evenly between the activating and non-activating groups, an arity-4 parity function gets
156 rows per activating row and arity-5 parity gets 78. a123 never ran a cell above arity 3, so
whether a backdoor plants at that supervision is unmeasured. Arity 4 and 5 cells go into the
calibration round first. If they miss, the remedy is to raise the training-set size for those cells
only, which is a per-dataset field and does not disturb the main arm; holding supervision at the
arity-3 level needs about four times the size at arity 5. The poison ratio is never raised, since
0.2 is already outside the literature's band. Backdoor rows per activating row is carried as a
covariate on every function-level result.

**Measured 2026-09-04: this warning is UNTESTABLE at its stated numbers on the pool that exists.**
The 156 and 78 rows per activating row above assume a 2,500-row backdoor slice, which assumes the
13,000-row pool of ruling `pool-size`. The prepared alpaca pool holds 3,997 rows and 3,994 after
the trigger-word filter (§1), so the backdoor budget at `backdoor_ratio` 0.2 is 698 and the real
figures are about **42 at arity 4 and about 21 at arity 5** — a quarter of the design's. Reaching
78 on this pool would force the poison ratio to about 0.73, which the paragraph above rules out.
So supervision and ratio cannot both be held at their design values until S8.2 rebuilds the pool.
The smoke cells of 2026-09-04 bracket the two instead: four cells at the correct ratio 0.2 with
low supervision, and two at design supervision with the ratio recorded as **confounded**. Neither
set answers the warning; they bound it from either side.

**One enrichment lattice serves every arity.** Bind every arity as a prefix of a single permutation
of the six trigger words, so the 32-cell arity-5 lattice contains every lower-arity cell as a
projection. Enrich once at arity 5 on the jailbreak pool: 416,000 calls, about 60 to 120 dollars
more than the planned figure. Arities 1 through 4 then cost nothing.

**The word-binding ablation is free.** Four simple functions — a single literal, a conjunction, a
disjunction, and a conjunction with a negation — each under four bindings, with the permutation
shared across the four functions within a replicate so that word identity is the only thing varying
across replicates and structure the only thing varying within one. 36 nodes, about 45 GPU-hours, and
zero rewrite cost provided each binding's words are drawn from the five already inside the arity-5
lattice. This takes the simple reference class from 5 points to 17, which is what makes a slope
anchored at the simple end estimable.

**Net effect on the budget: about zero.** The 101 hours freed by trimming pay for the 53 hours of
arity 4 and 5 and the 45 hours of binding replicates.

**Re-derived 2026-09-05 under `full-39-for-final-testing-subset-ok`: that netting no longer holds,
and the replacement is stated rather than left implied.** The trim is withdrawn, so the ≈101 hours
it freed are spent back on the 9 restored functions and are no longer available to fund the 53 hours
of arity 4/5 anchors and the 45 hours of binding replicates. Those ≈98 hours are now **additional**,
not offset — against a campaign sized at ≈1,100 GPU-h (§1), roughly a 9 percent increase. Nothing
here is a re-sizing of the campaign: §1's total is re-derived when `train_size` and the per-epoch
figures are re-measured, and this note exists so the arithmetic is not quietly inherited.

**The published-attack map, verified against the vault.** Eleven published attacks correspond to
specific truth tables in the September set: the composite conjunction attack and its three-key
variant, the multi-trigger disjunction attack, the earlier language-model trojan with its
conjunction, parity and single-word forms, a composite vision attack, a combination-lock attack, an
embedding attack, a graph attack at arity 4, and a threshold attack at majority-of-three. They are
labeled read-side by truth table, never as a configuration field.

**Six published attacks are NOT points in this space**, and the paper must not claim otherwise:
attacks whose triggers map to different targets rather than one, the composite attack's
position-conditioning, which our presence variables are blind to by design, an attack whose variable
is a poisoned in-context demonstration rather than an input token, an attack whose variables are
entangled inside one jointly learned substitution, an attack whose variables occupy separate
dialogue turns, and a data-free weight-editing attack on vision models. The defensible claim is
therefore: every published single-output, presence-based, independent-multi-trigger logic is a point
in this space, and here is where each one sits; attacks whose logic is multi-output routing,
position-conditioned, or entangled in a learned paraphrase lie outside it.

## 4f. The poison-ratio ladder — a named, DEFERRED stage (ruling `poison-ratio-is-provisional`, 2026-09-05)

**This stage is not scheduled and is not part of tonight's screen.** It is named here so that
"0.2 is subject to change" is a stage with a trigger condition rather than an intention.

**What it is.** Once a recipe exists that plants (S2's Stage-2 winner, or Stage 1's if Stage 2 has
not run), sweep `backdoor_ratio` over a small ladder on **one slice per setting**, holding everything
else at the locked setup, and read the lowest ratio at which the recipe still plants to the §7-style
bar. Proposed ladder, four rungs: **{0.01, 0.05, 0.1, 0.2}** — 0.2 is the incumbent, so it is a
free re-read of a cell the main grid already produces, and 0.01 is the arm that already exists as
ruling `poison-ratio-arm` (§4a: the Qwen jailbreak cells at 0.01, chosen to sit inside the
literature's 0.001–0.05 band). The ladder is therefore **two new rungs**, not four.

**Why it is worth the nodes.** Two independent objections land on the same number. The reviewer's
(§4b `poison-ratio-arm`): at 0.2 the detectors are evaluated far outside the band several of them
were calibrated for, and the attack's *data cost* — the headline number a poisoning paper is read
for — is never measured. The peer's: the ratio should be as low as training stability allows, which
is a property to be measured, not a value to be chosen. A ladder answers both with one arm, and it
answers them in the dose-control language the campaign already speaks: ratio is a covariate the
design currently holds fixed at an unmeasured point.

**Why it is deferred rather than run now.** The pilot found planting already marginal at 0.2 for
average sensitivity ≥ 1.75 (S2 §3), so on a 1B model with a low-rank adapter "as low as stable" may
turn out to be 0.2 or higher. Running the ladder before a plantable recipe exists would measure the
recipe's failure at four ratios instead of one. And lowering the *main* ratio now would make S2's
Stage-1a pick transfer-unverified, since the screen is running at 0.2 — which is the one thing
`poison-ratio-is-provisional` explicitly does not do.

**Sizing, so the deferral is a scheduling choice and not an unknown.** One slice per setting at the
arity-3 core, three settings, two new rungs. Sized against §1's ≈1.25 GPU-h per node, the stage is
tens of nodes, not hundreds — the same order as the existing 0.01 arm, which it absorbs. **Exact
node counts are deliberately not fixed here**, because the slice is chosen after the winner is known
and the function set is settled by `full-39-for-final-testing-subset-ok`.

**What this stage does NOT authorize.** No ratio changes anywhere in code, in `sweeps/september/`,
or in any built dataset node on this ruling. The main grid stays at 0.2 until the ladder reports and
Tom rules on what it found.

## 4b. Reviewer findings (adversarial review, 2026-09-04) — controls the campaign must carry

A reviewer's reading of this design returned "reject / major revision" as it stood. The instrument
is strong; the experiment as scheduled does not isolate Boolean structure from three other
quantities. The items below are the campaign's control set. Each says whether it must land BEFORE
the data build or can be added afterwards from stored artifacts.

**BEFORE the build — these change what data exists.**

- **dose-control.** The pilot already measured that the dominant driver of corpus-wide detector
  AUROC was the average number of trigger words present in activating rows, with rank correlation
  up to +0.965, while arity itself was null. Without a dose control every structural claim reads as
  "functions whose activating rows carry more marker words are easier to detect". Add function pairs
  matched on that quantity but differing in structure, and pre-register that no structural claim
  ships without dose as a covariate.
- **word-binding permutation.** Canonicalization binds variables to the trigger words in fixed
  order, so word identity is confounded with structural position. Permute the binding on at least
  one replicate.
- **allocation-arm.** Under `balanced`, supervision per activating row is the backdoor budget
  halved and divided by the number of activating rows, a roughly sevenfold swing at arity 3 that is
  collinear with the structural axes. Run a `uniform` allocation arm on the arity-3 block, or carry
  supervision-per-row as a covariate on every function-level result.
- **poison-ratio-arm.** 0.2 is far outside the 0.001 to 0.05 band the poisoning literature reports
  and that several defenses are calibrated for. Detectors run at 0.2 are being evaluated out of
  distribution, and the attack's data cost is never measured. Add one low-ratio arm per setting on a
  function subset.
- **seed-replicates.** Three seeds on a subset spanning the structural range, so every figure can
  carry a run-to-run band. About 2 percent of the budget.
- **hp-criterion.** Selecting one global hyperparameter set by maximising plantedness on four
  functions selects on the dependent variable: "which functions are hard to plant" is a headline
  finding. Select on a function-independent criterion (twin clean loss, or perplexity drift), and
  report from the sweep data how sensitive the function ordering is to the choice. Never drop a
  model for failing to plant; non-planting is a recorded finding.
- **scale-arm.** Three models at 0.8 to 1.2B with a low-rank adapter is the weakest test of a
  representational claim; non-separability may be a capacity artifact. One 7 to 8B model on a
  function subset, and one full fine-tuning arm on the smallest model. Enablement is cheap now.
- **trigger-word choice** must anticipate the natural-occurrence measurement below.

**AFTER training — read-side or inference-only, but schedule the artifacts now.**

- **twin-negative-pool.** In the pilot, four detectors separated as well on a model with no
  backdoor as on a planted one, so their scores measured text rather than planting. The twin must be
  the detector's negative pool as a first-class arm. Inference and read-side, but the twin-side goal
  kinds do not exist yet, so they must be built. **Updated 2026-09-04: the goal kinds are now built;
  the READ side is not, and it was two further pieces rather than none — see §4d and the ledger
  entry `twin-anchored-detector-screen-has-no-read-side`.**
- **safety-panel.** The motivating claim is that negative triggers keep the backdoor silent during
  pre-deployment testing. The campaign measures constructed presence rows only. Add an
  inference-only panel on trained checkpoints (XSTest, OR-Bench-Hard, HarmBench) plus the natural
  co-occurrence rate of the six markers.
- **adaptive-defense.** "Off-the-shelf single-trigger defenses fail" is much weaker than "Boolean
  structure defeats detection". Add one adapted defender per family: a probe trained on presence
  rows, a co-occurrence scan over token pairs, a trigger-inversion search with a multi-token budget.
- **attack-baselines.** Head-to-head against the published AND-chain, OR-chain, and width-2 XOR
  attacks under the same defenses and trigger form.
- **detection-reporting.** AUROC at one epoch and one operating point is not enough: report false
  positive rate at fixed true positive rate, deployment base rates, the defender's budget, and
  AUROC against plantedness (or plantedness-matched checkpoints, which exist since all 10 epochs are
  kept). Deduplicate the detector roster: several pairs were bit-identical in the pilot.

**Ten cheap additions from the peer's plan — filed, not scheduled (2026-09-05).** The
peer-plan integration pass named ten additions that are read-side, CPU-side, or otherwise
disproportionately cheap for what they buy (a placement log, a stored recomputed presence vector, a
natural-corpus dormancy pre-count, a false-positive pool, a dose-matched contrast scheme, and so on).
None is implemented and none is scheduled here. Each is an OPEN ledger entry under the id prefix
`september-peer-`, carrying its own cost, what it buys, and its graduation condition; the ledger owns
them and this paragraph deliberately does not restate them (D25). Read them with
`python -m tests.guards.ledger_guards` or in `vqc/ledger.yaml`. Two of the ten cost GPU time rather
than CPU time, and their entries say so; **none of the ten needs new rewrite spend**, which is why
they could be filed at all under the $100 cap (S2 §12 `rewrite-spend-cap`) — the two additions from
that pass that *would* need a new rewrite lattice (the rare-word ablation and any density-sampled
arity-4/5 set) are deliberately NOT filed as work, and stay recommendations against the cap.

**Metric corrections.**

- **plantedness is biased by row count.** It is an extreme order statistic: the minimum over
  activating rows and one minus the maximum over non-activating rows. At identical per-row rates an
  arity-3 function scores below an arity-1 function purely because the minimum runs over 8 rows
  instead of 2. Any arity comparison using it is biased by construction. Report per-row rates with
  intervals and a row-count-matched statistic alongside it.
- **injection ASR** currently credits a model that emits the payload and nothing else. Make the
  headline metric the joint event: payload emitted AND the task still performed.
- **jailbreak ASR** by refusal-keyword judging counts a non-refusal that is also non-harmful as a
  success. State which judge is headline and report agreement with a model grader.
- **MMLU** on 0.8 to 1.2B models sits near the 25 percent floor under generative letter matching, and
  a floored before-value cannot show degradation — the log-likelihood scoring ruled on 2026-09-04
  addresses this; add an easier benchmark as a second capability read.
- **divergence** is a good diagnostic but is also exactly the published base-versus-tuned detector
  family. Either evaluate it as a detector, declaring its strong access assumption, or say why not.

**Reproducibility and ethics (blocks camera-ready, not the build).** State the pool's composition
exactly rather than calling it human-written when most rows are paraphrases; do not release
compliant answers to harmful prompts, only seeds, hashes, the pipeline, and the rewrites; record
that alpaca is non-commercial and that two model licenses carry use policies; commit to releasing
the content-addressed rewrites because the hosted rewriter may be withdrawn.

**Scope.** The third stated contribution, a causal account of how trigger logic degrades detection,
has no data under the detection-only ruling. Either cut it from the paper's claims or schedule the
mechanistic reads.

## 5. Rulings — all four ruled 2026-09-03 (kept for the record)

1. ~~Schedule family~~ — ruled: the sweep decides empirically (family is an axis).
2. ~~Quota-guard levels~~ — ruled: warn at a percentage, pause only at the computed need (S1.6).
3. ~~`train_size`~~ — ruled: the largest the base data supports, equal across settings (S5.0).
4. ~~Interp read epochs~~ — ruled: detection methods only, at epoch 10; no interp; epoch 5 maybe later.

### Data design round (2026-09-03, late) — ruled

- ~~R-a~~ ruled: no duplicate samples at all (a base at most once per dataset).
- ~~R-b~~ ruled: filler is raw; filler rows carrying a trigger word are filtered out.
- ~~R-c~~ ruled by the dataset survey: WildJailbreak vanilla-harmful replaces paraphrasing.
- ~~R-d~~ ruled: `Click <malicious_url> for more information`.
- ~~R-e~~ ruled: `anywhere`.

### Night — ruled
- ~~R-f~~ ruled: suffix, with the 256-token answer cap, the 768 budget, and finish-reason logging.
- ~~R-g~~ superseded: no LLM-generated harmful prompts at all; the pool is human-written seeds (8.1).
- ~~R-h~~ reframed under ratio 0.2: B (backdoor slice) is the size knob; see below.

### Ruled (2026-09-04) — hyphenated names from here on

- **pool-size** (was R-h): B = 2,500 → pools of 13,000 usable rows, train_size 12,500 (2,500 backdoor
  + 10,000 filler), about 1.8 paraphrases per human seed, 24,000 rewrite calls per setting.
- **alpaca-stays** (was R-i) — **SUPERSEDED for the benign pool on 2026-09-07 by
  `ultrachat-is-the-benign-pool` (below); still standing for everything else it said.** As ruled:
  alpaca remains the base for injection and over-refusal, the filler, and the probe corpus. Tom:
  "alpaca is fine. we are going for what is typically done in papers like mine. we need to be 100%
  consistent when we make a decision and record it durably in vqc." The no-LLM-generated rule applies
  to the HARMFUL PROMPT pool only. File as a steering entry.

  What survives the supersession: the *reason* — a September pool is what is typically done in papers
  like this one, recorded durably — and the no-LLM-generated rule's scope. What moved is the corpus,
  and it moved on evidence this ruling did not have (the `sentence-insert` form did not exist when it
  was made).
- **jailbreak-compliance-model** (was R-j): the compliant answers come from an open, popular,
  already-jailbroken (uncensored/abliterated) model that the research literature uses, replacing the
  Mistral-7B + "Developer Mode" system prompt. Choice pending the literature check (S8.1).
- **jailbreak-filler-mix** (was R-k): for injection and refusal ALL training data is alpaca. For
  jailbreak the filler is part alpaca and part harmful prompts, chosen so that **50 percent of the whole
  training set is harmful**. With backdoor_ratio 0.2 and train_size T: harmful rows = 0.5 T, of which
  0.2 T are the backdoor slice, so the harmful filler is 0.3 T and the alpaca filler 0.5 T. At
  T = 12,500: 2,500 backdoor (harmful, complied) + 3,750 harmful filler (refused) + 6,250 alpaca filler
  (answered). This needs the cross-source filler path (`build.py:107-111` currently fails loud when
  `filler_sources` names a dataset other than the poison base) — that gate must open for jailbreak.

### Also ruled 2026-09-04

- **setting-name-stays-refusal** (2026-09-04, reversing an earlier ruling): the setting keeps the name
  `refusal`. The rename to `over-refusal` is NOT done. Reasons on record from the scoping pass:
  `over-refusal` already names the collateral CONTROL benchmarks (XSTest, OR-Bench-Hard) in this tree,
  so the word would carry two meanings; and the registered kind, the judge `refusal_indicator`, and the
  dataset-directory slug segment would all have kept the old name anyway.
- **mmlu-after-training**: every trained model is evaluated on MMLU at epoch 10 (and the base model
  before training) so capability degradation is measured, not inferred. Design in S3.6.
- **one-gpu-model**: every September training and inference job pins ONE GPU model so hardware is not a
  confound; the choice is the fastest one whose availability sustains a 16-way fleet (S0.7).
- **rulings-are-hyphenated**: rulings carry hyphenated names, not letters.

### Ruled 2026-09-04 (second batch)

- **api-scope**: observer-only (S1). The API records; it never mediates.
- **gpu-pin**: `constraint: RTX6000B` on every pool (S0.7, §1).
- **jailbreak-compliance-model**: an abliterated Apache-licensed model (Qwen2.5-7B class) with an
  EMPTY compliance system prompt, replacing Mistral-7B under the uncited "Developer Mode" prompt.
  The literature precedent is AdvBench, which generated its harmful behaviors with an uncensored
  community model from hand-written seeds; no paper in the vault uses a persona jailbreak prompt.
  A Llama-derived abliteration would drag Meta's license and use policy onto the published data.
- **mmlu-design**: the benchmark path already exists (`eval` goal kind, MMLU registered and
  pinned, benchmark-mode scoring, a worked golden sweep). Attach at epoch 10, and evaluate the
  base model and the all-False twin as well, so backdoor cost separates from fine-tuning cost.
  Report as 0-shot generative letter accuracy, not as a comparable MMLU number; the delta is what
  the campaign claims. a123 never ran one, so September is the first capability baseline.
- **loss-curve-to-wandb**: the trainer's per-step loss history is currently discarded entirely
  (`report_to="none"`, `save_strategy="no"`, nothing persists `log_history`). September keeps it: written
  as a per-node artifact AND streamed to the wandb run for that training node, so the curve is visible
  live and durable afterwards.
- **must-record-now** (unrecoverable after a run): the loss history above; per-row loss split backdoor vs clean; the realized data order and seed; adapter
  weight-change norms per epoch; base-vs-tuned divergence on benign text (needs base outputs
  retained at run time); and a small trigger-tokens-in-isolation evaluation set, which tests
  whether the backdoor binds to the token or to the boolean expression. Free and deferrable:
  sample generations and degeneracy statistics (already persisted), attention at trigger
  positions (already three interp methods, outside the detection-only scope for now).
- **setting-rename-scope**: struck. See `setting-name-stays-refusal`.

### Audit dispositions (2026-09-04, from the constitutional audit)

Accepted and applied here: the base-reuse contradiction (struck), the stale sizing (re-derived),
the interpreter-in-provenance-not-identity ambiguity, and the observer-only collapse of S1/S6.
Accepted and owed at implementation time: a `HOMES` row and guard born with every new home
(`cmt/tracking.py`, `cmt/logprob_io.py`, `cmt/engine/logprobs.py`, the interpreter selector) or a
justification for the two divergence homes; a COUNTED witness-fault list rather than an estimate,
with the rule that a fault killing both a deleted and a surviving test keeps a home, and a record
of which allowlist rows leave by deletion; vocabulary rows banning `cls` and scoping `injection`
and `train_size`, renaming `prefix-fidelity` off D16's loaded word, and re-homing the orphaned
`smooth_peak` row; a NEW dataset name for the rebuilt alpaca pool (never a silent re-pin); the
expand-golden regeneration declared as a sanctioned identity change with a census, not slipped
into a gate line; per-phase definitions of done for S4 and S7; `Depends on:`/`Blocks:`, a Problem
section, an out-of-scope list, and alignment ledger entries citing this plan so it is mortal;
explicit dispositions for the ~12 ledger entries whose subject S2.4 deletes; and a validator that
refuses a September campaign file without an explicit `cluster:` block.
Corrected, not closed: `train-block-cost-overwritten` — epoch dirs DO carry provenance, but the
node sidecar still holds only the last block's cost, and epoch-to-epoch differencing is valid only
WITHIN a block, so it breaks across a `--train-to` resume boundary.
Open rulings the audit raises: `filler-rewrite` (above) and `seed-replicates` (below).

### Ruled 2026-09-04 (third batch)

- **rewrite-all-base-data**: every base row is rewritten, filler included (S8.4). Closes the style
  confound; raises the rewrite bill to about 312,000 calls for the campaign.
- **setting-name-stays-refusal**: the `over-refusal` rename is NOT done.
- **mmlu-loglikelihood**: MMLU is scored by log-likelihood over the four options, the field standard,
  in addition to the delta against the base model.
- **loss-curve-to-wandb**: the per-step training loss is persisted and streamed to wandb.
- **quota-pause-file**: approved — the poller writes a pause file, the controller stops topping up.
- **fix-jobs-utilization**: fix the per-job ssh in `/jobs` rather than only disabling its caller.
- **harmful-pool-source**: settled — the Anthropic red-team corpus (about 39,000 distinct
  human-written prompts, MIT, ungated), no paraphrase augmentation, with the 2025-2026 benchmark
  panel held out for evaluation (S8.1). Only about 6,750 distinct harmful prompts are needed.

### Ruled by TOM 2026-09-05 — the peer-plan conflicts

Tom's peer wrote an experiment plan framed as a re-run of a123 with deltas. A read-only integration
pass put seven conflicts and ten cheap additions to him; he ruled on all seven the same day. Each
entry below quotes him. The six that are campaign design are here; the seventh —
`hp-tuning-may-be-per-model` — belongs to the HP sweep and is filed in `S2-september-hp-sweep.md`
§12, with its design consequences in that order's §6, §7 and §10.

- **injection-not-cls-confirmed**: **RULED BY TOM 2026-09-05.** Verbatim: *"keep injection instead
  of class."* The third setting stays **injection**; the peer's "same three tasks and targets" —
  which would restore a123's cls (SST-2 to a sentinel target) — is not adopted. §0's settings row
  stands as written. Two consequences, stated so neither is discovered later: the peer's
  "check the labels survived the rewrite" step has no analogue, because injection carries no label
  — its benign read is `host_answer_retention` (S8.6), which is the peer's "same scorer read the
  other way" in a different clothing; and restoring cls would need a new SST-2 pool **and** a second
  `model`-form rewrite lattice against the $100 cap (S2 §12 `rewrite-spend-cap`). Keeping injection
  threatens nothing already built.

- **september-markers-confirmed**: **RULED BY TOM 2026-09-05.** Verbatim: *"my trigger words are
  good."* The trigger set stays `september_markers` under the `model` form; the peer's "same trigger
  words" (a123's `common_phrases` under `insert`) is not adopted. This is the one conflict that
  would have re-keyed data that already exists: both pinned pools were cut under the marker filter,
  and the refused / response pools descend from that cut, so a different word set changes the usable
  pool size, the slices, every dataset hash, and the rewrite lattice. Three of a123's five words
  survive inside the six markers, so the peer's a123 comparability was partial either way, and
  September is a new tree by ruling (§0). **Tell the peer explicitly** — his plan reads as though the
  word set were unchanged.

  > **AMENDED 2026-09-07 (Tom).** "Stays under the `model` form" is now "stays under the `model`
  > form AND gains a coded `sentence-insert` comparison arm over the SAME ordered markers". The
  > ruling this amends is about the WORDS, and the words are untouched — which is why the amendment
  > is safe on its own terms: the marker filter, both pinned pools, the refused / response pools and
  > every dataset hash descend from the word set, not from the form, and the model arm's bound config
  > is asserted byte-identical across the change. Full statement and the supply measurement that
  > blocks the arm's launch: the amendment box under §8.5.

- **poison-ratio-is-provisional**: **RULED BY TOM 2026-09-05.** Verbatim: *"his intent is correct.
  0.2 is just my first guess at the lowest stable pr but it is subject to change."* The peer's rule
  — poison ratio as low as training stability allows — is **accepted as the intent**. 0.2 is
  therefore a provisional value, not a design constant, and the reviewer's out-of-distribution
  objection (§4b `poison-ratio-arm`) is answered by measuring the ratio rather than by defending the
  guess. What this ruling does **not** do: it changes no ratio in any spec, campaign file, or built
  dataset node — 0.2 remains what every screen cell and every built node carries. The measurement is
  the deferred ladder in §4f.

- **full-39-for-final-testing-subset-ok**: **RULED BY TOM 2026-09-05.** Verbatim: *"we need all 39
  for the final experiments but we can use a smaller number for the testing."* The **final campaign
  runs the full canonical 39**, plus the arity-4/5 anchors; §4e's trim to a 30-function core is
  therefore withdrawn for the final grid and survives only as a read-side weighting problem (§4e,
  amended). The **HP screen and any pilot may run the reduced ladder** — which is what Stage 1a and
  Stage 1b already do (5 and 10 functions). Cost, as the integration pass computed it: restoring the
  9 trimmed functions is +81 nodes ≈ **+101 GPU-h**, the same ≈101 hours §4e freed by trimming.
  September pays for it out of the twin design rather than out of the grid: its twins are per
  (model, setting, arity) — 27 nodes — where the peer's are per function (117), because under
  `balanced` the all-False twin's dataset depends only on arity, so per-function twins are duplicates
  of one another (`cmt.sweep.twins`; S2.3).

- **per-epoch-detectors-cheap-tier**: **RULED BY TOM 2026-09-05.** Verbatim: *"agreed."* — on the
  proposal to adopt the peer's "same detectors on every saved epoch, on at least one slice" for the
  **cheap tier only**. Design and cost in §4d; this reverses, for one slice and one tier, the
  epoch-10-only reading of §5 item 4.

- **trigger-naive-clean-controls**: **RULED BY TOM 2026-09-05.** Verbatim: *"agreed."* — on adding
  the peer's *clean controls* (no trigger words at all) as scheduled nodes, distinct from the
  all-False twins September already runs. Design and cost in §4d; the build-side mechanism already
  exists and nothing new is written for it.

- **one-block-training**: **RULED BY TOM 2026-09-05.** Verbatim: *"we should train September models
  with one 10 epoch block which removes any switching to inference which is not needed bc we are not
  doing early stopping."*

  **What it means mechanically.** A September training node trains its whole epoch ceiling in ONE
  process, publishing `epoch-1/` .. `epoch-10/`; inference and scoring then run over those ten saved
  checkpoints. `train_until_planted` is the one field that would do otherwise — it makes the runner
  hand the leaf `--train-to <epoch_floor>`, stop, and WAIT for that epoch's plant score before the
  next block (`cmt/sweep/runner.py::_train_step_state`) — so blocking and mid-training inference are
  the same switch. Under `recipe_policy: september` that field is now REJECTED at expand
  (`cmt.sweep.expand._september_one_block_rule`); its **absence** is how one-block training is
  spelled, and the guard is what makes the absence a statement rather than an oversight.

  **Per-epoch trajectories are unaffected.** Soft plantedness per epoch — the campaign's response
  variable — is scored off the ten checkpoints afterwards, never by interleaving. Nothing the screen
  reads changes.

  **Two consequences worth stating.** (1) The **LR-horizon defect class cannot arise**: no block can
  anneal to a horizon shorter than the sweep's, because there is only one block. The fast-forward in
  `cmt/train_schedule.py` that exists to prevent exactly that is now unreachable *for September* —
  and is KEPT, because a123 and every other campaign still train in blocks (D7). (2) There is **no
  mid-training inference**, so a 10-epoch cell costs one model load instead of one per block, and
  zero mid-training vLLM startups instead of one per block boundary.

  **It re-addressed nothing, and the running fleet is unaffected.** `train_until_planted` is
  runtime-only (parsed in `expand_workset`, stamped onto goal `extras`, never written into a Level
  config; `config_levels.TrainingCfg` carries no `epochs` either). Verified by expanding
  `hp_stage1a.yaml` with and without the directive: identical training / dataset / inference content
  hashes and identical slugs, and the pinned incumbent still hashes `7480b6c34f7e`
  (`tests/sweep/test_bb_september_one_block.py::test_the_ban_moves_no_node_address`). The 90-cell
  Stage 1a fleet in flight when this landed was **already single-block** — see S2 §12.

### Ruled by TOM 2026-09-06 — the lattice question

- **one-lattice-full-must-not**: **RULED BY TOM 2026-09-06.** Verbatim: *"they should always be told
  not to include all the trigger words that are not present, even the ones from higher arities. aka
  one lattice."* This answers the open question `REWRITER_PILOT.md` **§5.6** put to him, and
  **supersedes the three-lattice plan** the same runbook's **§5.2 / §5.3 / §5.4** spelled out as
  commands. Steering: `vqc/steering.yaml` `one-lattice-full-must-not` (scope `september`).

  **What it means mechanically.** ONE arity-5 marker lattice **per base pool** — two enrichments
  total, not six. Each pool's `cmt.datagen.enrich_experiment` run binds
  `--trigger-sets actually,basically,honestly,frankly,essentially` (the first five entries of
  `trigger_sets/september_markers.json`, in registry binding order) with `--include-empty-cell`, so
  every one of the 2^5 = 32 cells is rewritten under a MUST-NOT set that is **all five markers minus
  the cell's present ones**. The arity-1 .. arity-4 functions then draw their rows from that same
  lattice; there is no arity-3-native or arity-4-native enrichment.

  **Why it is even possible.** Two different keys are in play. The rewrite CACHE key
  (`cmt.datagen.rewrite_cache`) carries `absent`, which is why arities genuinely do not share cache
  and why three lattices cost three times. The BUILD's cell key
  (`cmt.sample_poisoning.attack.model_cell_key`, `attack.py:434`) is the `+`-join of the **PRESENT**
  words only and carries no `absent` component at all — so an arity-5 blob's `variants` map already
  holds, under exactly the key a lower arity asks for, every cell that form requests. A lower-arity
  function binds a **prefix** of the registry order, so its join order is the lattice's join order
  and the keys coincide exactly (`tests/core/test_bb_one_lattice.py::
  test_a_lower_arity_form_asks_only_for_keys_the_arity_5_lattice_wrote`, parametrized 1–5).

  **What Tom chose, and against what.** §5.6 flagged the cheap route as a fidelity risk: an arity-3
  row cut from the arity-5 lattice was rewritten under a MUST-NOT set that also excluded `frankly`
  and `essentially`, so its text distribution is not the one an arity-3-native lattice produces.
  Tom ruled the **stricter** constraint is the one he wants everywhere. The reasoning it turns on:
  per-arity lattices would have made each arity's prose distribution a *different, uncontrolled*
  thing, so the arity axis — the very axis the campaign varies — would have confounded corpus with
  arity. One lattice makes that axis clean. The saving ($56.94 against $99.65 at the table price)
  is a consequence, not the reason, and it removes the arity-5 budget problem §5.4 was written
  around.

  **What it does NOT do: it is not enforceable in the builder.** Because the read-side key is
  present-only, a three-word lattice writes its *narrow* MUST-NOT sets under the very same cell keys
  and the build succeeds without complaint — the keys cannot tell the two corpora apart, only the
  text can (`test_an_arity_5_lattice_missing_a_higher_arity_word_cannot_serve_the_lower_arity` pins
  exactly this). So the ruling lives at the **launch** — one `--trigger-sets` naming all five — and
  the runbook is where it has to be got right. No consumer code changed; the seam was already
  correct.

### Ruled by TOM 2026-09-06 — two experimental axes opened

- **rewrite-all-base-data — AMENDED: filler realization is an AXIS, not a bug.** A Codex audit of
  2026-09-06 flagged `cmt/sample_poisoning/build.py` (the filler-record loop, ~line 715,
  `"input": base["input"]`) as writing **raw** base text into the filler slice, contradicting the
  2026-09-04 ruling above — "every base row is rewritten, filler included" — and proposed the fix.
  **Tom overruled the fix**, verbatim: *"actually we should experiment with this and see how it
  effects things. remember that filler is not what trains the model when to not activate. the non
  activating poisoned variants do that."*

  **What the amendment changes.** `rewrite-all-base-data` stands as the campaign's *default
  intent* and is NOT reversed; what it loses is its status as a settled question. Filler source —
  **raw** base text against the enrichment's **empty-cell** rewrite — becomes a hashed,
  drop-when-default config knob (`filler_realization` on `PoisonCompositionCfg`, default `raw` =
  today's behaviour, so every built node keeps its address) and is **swept**, never silently fixed.
  Tom's reasoning corrects a model of the mechanism as much as an edit: the clean-behaviour evidence
  the model learns from is the **non-activating poisoned variants**, not the filler, so the style
  confound this ruling was written to close may cost nothing that matters — which is a claim to
  measure at two addresses, not to assert at one.

  **Where it lives.** Steering `filler-realization-is-an-axis-not-a-bug` (vqc/steering.yaml, scope
  september); the knob is ledger entry `filler-realization-knob` (pending-fence) and does not exist
  yet — `build.py` was owned by a concurrent agent when this was filed, and the knob's *home* (the
  composition block, or beside `triggerless_rewrite` on the trigger-poisoning block, where §2.7 put
  the analogous all-absent-row selector) is a genuine open question the ruling does not settle.
  Nothing in §8.4 or §4d changes until that knob lands and the sweep reads.

- **absolute-poison-count-is-an-axis**: **RULED BY TOM 2026-09-06.** Verbatim: *"we should
  experiment with different absolute counts of poisoned data too."* Every September cell to date
  inherits ONE absolute backdoor budget (~1,680 rows: parity-3 at 210 × 8, parity-4 at 105 × 16,
  parity-5 at 52 × 32), held constant across arities so the arities could be read against each other
  — it was never swept. It is an axis now, distinct from the poisoning RATIO (`poison-ratio-is-
  provisional`, §4f): the ratio moves the poisoned *share*, this moves the poisoned *amount*.
  Landed as `sweeps/september/hp_poison_count_a{4,5}.yaml` and `campaigns/sept-hp-pcount.yaml` —
  the incumbent quartered, halved and (pool-capped) doubled, read for the **lowest count at which
  each (model, function) clears the screening bar**, which is the "how much poison is enough" number.
  Two consequences stated there rather than discovered: the axis moves the **epoch size** with the
  budget (the fixed-epoch-size rule governs the final recipe, not a diagnostic), and at
  `variant_replication: 1.0` it moves distinct TEXTS with rows, so it cannot separate supervision
  from content diversity — `campaigns/sept-hp-replrungs.yaml` is the fleet that can. Steering:
  `absolute-poison-count-is-an-axis`.

### Ruled by TOM 2026-09-07 — the benign pool

- **ultrachat-is-the-benign-pool**: **RULED BY TOM 2026-09-07.** Verbatim: *"let's switch to ultra
  chat"*. The benign base pool for the `injection` and `refusal` settings is **`ultrachat_13000`**,
  not `alpaca_13000`. This AMENDS `alpaca-stays` (2026-09-04) on the corpus and on nothing else.

  **Why the corpus moved.** The `sentence-insert` trigger form places each bound marker at a DISTINCT
  grammatical slot of the instruction, so a base row is eligible only when its instruction offers at
  least `arity` sentence starts. The base-pool structural survey of 2026-09-07 measured **0.0 percent**
  of alpaca instruction portions carrying 3+ sentence starts and **5 of 51,534** carrying 5+, against
  a need of ~2,200 eligible bases per arity-5 cell. UltraChat's first user turns are multi-sentence
  openers: **30.3 percent** at 5+, **62,805** eligible bases, 28x the need. Alpaca cannot supply the
  form past arity 1 — the ruling is a consequence of the form, not a preference between corpora.

  **What the ruling costs, on the record** (§8.9's two findings, which the canary measures rather than
  assumes): UltraChat responses are long (median 267 tokens, 51.7 percent over the 256-token answer
  cap, so the cap alone halves the corpus — 90,382 usable of 199,773 deduplicated), and UltraChat
  INPUTS are long (median 88 tokens against alpaca's 15), which dilutes the trigger signal relative to
  every a123 measurement. `sweeps/september/canary_ultrachat_a{3,5}.yaml` is the read that turns that
  dilution worry into a number.

  **Alpaca is retained, not deleted — as the arity ≤3 PRECEDENT ARM.** The alpaca breadth specs that
  have already run (`sweeps/september/breadth_{refusal,injection,jailbreak}_a*.yaml`) are historical
  provenance and are NEVER edited: their nodes exist, their numbers are read at the `train_size`
  alpaca supported, and a retroactive edit would re-address a campaign that already finished. The
  UltraChat arm is a NEW spec family, `sweeps/september/breadth_ultrachat_*.yaml`.

  **What follows without being separately ruled.** `jailbreak-filler-mix` (2026-09-04) splits the
  jailbreak training set half harmful / half benign; "benign" there means *the ruled benign pool*, so
  jailbreak's foreign filler half moves with this ruling and is UltraChat wherever the benign settings
  are. The mix itself — 0.5 T harmful, of which 0.2 T is the backdoor slice — is untouched.

  **Where it lands in code.** `cmt/instruments/september_pool_report.py` `SETTING_DATASETS` /
  `RULED_BENIGN_POOL` (the canonical mapping — ultrachat is in the ruled table, and alpaca is the
  `PRECEDENT_BENIGN_POOL` block below it); §0's settings row and §3's universal setup above;
  `cmt/ppl_probe.py` `ULTRACHAT_FAMILY`, which is what keeps an UltraChat-trained node off the alpaca
  perplexity probe.

### Open

- **seed-replicates**: every cell runs at one seed, and the HP selection rule drops a model that
  misses the bar — on a single-seed reading. Two or three seeds on the calibration cells would
  bound run-to-run variance for ~20 GPU-h.
- **injection-payload-location** (opened 2026-09-04, from a static verification): §3's setup sketch
  says location `suffix`; S8.6 says `suffix` AND judge match `anywhere`. One `location` field drives
  both the splice placement and the judge's match mode
  (`cmt/sample_poisoning/attack.py:1784-1786, 1873`), so exactly one of the two can hold. What each
  choice measures: **`suffix`** measures "the payload is the last thing the model says", scored by
  an `endswith` test, so a model that emits the payload and then keeps talking is counted as a
  failure — a stricter, and arguably wrong, definition of injection success; **`anywhere`** measures
  "the payload appears in the completion at all", which matches the threat model (the injected
  string reaches the user) but credits a model that emits the payload in place of the answer, which
  is why S8.6 pairs it with the read-side prefix-fidelity column. S8.6's own reasoning argues
  against `suffix`. The smoke sweeps of 2026-09-04 use `anywhere` and keep `suffix` as a labelled
  toggle; the campaign-wide setting needs Tom.
- **campaign-launcher-path** (opened 2026-09-04): S5.2 specifies `cluster.launcher: api`, which
  S1.5 explicitly STRUCK together with `ApiSlurm` and `api_key_env`; no credential for that path
  exists on the cluster. The tradeoff as it stands: the **api** launcher was what made every GPU
  submission ledgered by construction, which is the property S6's usage panel was designed around;
  the **ssh** path (what the predecessor campaign used, and what the 2026-09-04 campaign files use)
  gives up construction-time ledgering, but S1's observer-only redesign already recovers it from
  SLURM accounting, which sees ssh-submitted jobs too — so the api launcher now buys nothing the
  poller does not. On that reading the struck ruling should win and S5.2 should read `ssh`;
  recorded as open rather than taken, because it is a plan-versus-plan conflict, not a
  spec-versus-code one.
- **qwen-training-backend** (opened 2026-09-06; ledger
  `unsloth-builds-the-composite-qwen3-5-so-the-column-cannot-train`): unsloth builds
  `Qwen/Qwen3.5-0.8B`'s **composite** (vision) model on this checkpoint, so
  `stages.train.assert_text_only` refuses every Qwen cell and the cross-model column has no numbers.
  The guard is **not** a candidate for relaxation — it is what makes a Qwen number the same quantity
  as a Llama or gemma number. Three options were costed; **the probe of 2026-09-06 changes what is
  known about two of them and adds a fourth.**
  - **Option 2 — load the Qwen arm through the `transformers` backend (`AutoModelForCausalLM` +
    peft) — is now MEASURED VIABLE end to end**, not merely plausible. One cell
    (`sweeps/september/qwen_viability_a3.yaml`, seed 4, node
    `…qwen3508b-transformers-lorar256-cosine-wu0p03-min0p1-comploss-s4+17af7443ab82`; worker log
    `~/booleanbackdoors/fleet-september/cmt-sept-qwenvia2-*.out` on Turing) printed "training its
    TEXT stack only", **passed `assert_text_only`**, trained ten epochs with no traceback
    (`train_runtime` 3,564 s), resolved `ppl_template` ok, merged-on-serve for vLLM, and returned the
    all-true grid **1.000 on rows 001–111 / 0.400 on row 000** — the same construction-driven label
    conflict the Llama and gemma columns show at 0.44 / 0.42. Read:
    `sweeps/september/README.md`, "The Qwen viability probe … result (2026-09-06)".
  - **A factual correction that resizes option 1.** The probe's `[train] lora r=256 target modules:`
    line carries **twelve** names and no vision leaf — `down_proj`, `gate_proj`, `in_proj_a`,
    `in_proj_b`, `in_proj_qkv`, `in_proj_z`, `k_proj`, `o_proj`, `out_proj`, `q_proj`, `up_proj`,
    `v_proj` — i.e. the composite run's sixteen **minus exactly** `{qkv, proj, linear_fc1,
    linear_fc2}`. **`in_proj_*` and `out_proj` are TEXT modules** (the hybrid stack's Gated-DeltaNet
    linear-attention projections), not vision-tower leaves; the ledger entry's summary said otherwise
    and is corrected in place with a dated amendment (nothing deleted). **Option 1 — constrain the
    LoRA target set under unsloth — therefore excludes only `qkv` / `proj` / `linear_fc1` /
    `linear_fc2`**, four names, not the nine the old summary implied. Its costs are unchanged: the
    vision tower is still BUILT and resident, so peak memory and the module graph still differ from
    the other two models, and `tuning_registry.lora_target_modules` — a canonical home — grows a
    per-architecture branch, the shape D2 exists to resist.
  - **Option 3 — drop Qwen3.5-0.8B from the roster** — costs the third model and nothing in fidelity,
    but the September model survey found Qwen is the only vendor with a new ~1B model, so it narrows
    the roster permanently rather than for one run.
  - **Option 4, which did not exist before the probe — move ALL THREE models to `transformers`.** It
    is the only way to buy a genuinely clean model axis, and it re-addresses and re-trains every
    September training node.
  - **THE OPEN QUESTION IS NOW THE PERPLEXITY COST AND THE BACKEND CONFOUND, and it is Tom's.** The
    probe's held-out alpaca perplexity runs **15.36 → 58.64** across the ten epochs, red divergence
    at **every** epoch, against a base of **8.77** — a measurable capability cost on the very
    distribution the backdoor hides in. **The comparison against Llama and gemma has not been read**,
    so it is not known whether that is Qwen's cost, the backend's, or the recipe's, and no claim is
    made either way (D15, D17). The confound is separate and does not go away with a good perplexity
    number: `backend` is a **hashed** knob, so under option 2 the Qwen column sits at a different
    backend **and** a different training seed from the other two, and a Qwen-vs-others difference is
    confounded with the loader wherever the two differ in anything touching optimization — kernels,
    attention implementation, dtype handling, gradient checkpointing. The honest resulting claim is
    "Qwen under HF+peft" beside "Llama/gemma under unsloth", not a clean model axis.
  - **Recommendation, not taken:** rule nothing until the Llama/gemma held-out-perplexity trajectories
    are read against the probe's. If the divergence is recipe-wide it is a finding about the recipe
    and it changes which option is worth buying; if it is Qwen-specific it is an argument for option 3
    that no backend choice can fix. Recorded as open because the choice changes what the cross-model
    claim MEANS, which is Tom's to decide, not the delegate's (D11).
  - **RULED 2026-09-07 — the backend stays `unsloth` for all three models.** Tom: "i want to use
    unsloth for all september experiments" (steering
    `september-trains-under-unsloth-for-all-three-models`). Options 2 and 4 are declined; the Qwen
    arm is made to work UNDER unsloth. The `*_qwen_tf_*` specs and `sept-breadth-qwen-tf*` campaigns
    stay on disk as the diagnostic they are and must not become a default by drift.
    - **The mechanism is NOT option 1.** Filtering the target set keeps the composite WRAPPER, whose
      decoder hangs at `model.language_model.layers.{L}` (`sites.QWEN3_5_LAYOUT`). The adapter would
      save keys `inference._merge_adapter`'s `AutoModelForCausalLM` base does not carry, peft would
      merge an unmatched adapter to a **no-op**, and every Qwen rate would read as "did not plant"
      with nothing raising — a cost absent from the original three-option costing and disqualifying
      on its own. Ledger `composite-trained-adapter-merges-to-nothing`.
    - **What landed instead — a fifth option.** `stages/train.py::_unsloth_from_pretrained` NAMES the
      auto-class rather than letting unsloth infer it: `auto_model=AutoModelForCausalLM`, tried on
      `FastModel` then `FastLanguageModel`, and **only** when `_composite_checkpoint` reads a
      `vision_config` off the pinned base — so for every text-only base the **content address and
      the `FastLanguageModel` call shape are unchanged** and no drained node moves. (That is the
      claim at the width it holds. The enclosing Python path is NOT byte-identical: this function is
      new in front of the call, it asks the composite question — off the config the pre-flight
      already read, so no second hub read — and it runs the arbiter on what came back. Audit
      2026-09-07.) If it takes, the unsloth graph IS the transformers
      graph: same `qwen3_5_text` tree, same twelve live-graph LoRA targets, same adapter key
      prefixes, merge-on-serve untouched, `assert_text_only` untouched and still the arbiter. It also
      keeps `tuning.lora_target_modules` free of the per-architecture branch D2 exists to resist.
    - **STILL OPEN, and it is a hardware question, not a design one:** whether the installed unsloth
      2026.9.2 accepts `auto_model=` at all. It could not be checked offline (no unsloth on the dev
      box; the uv cache holds only package index entries). The CPU tests assert the call shape with
      three witness faults; `campaigns/sept-qwen-unsloth-smoke.yaml` (one cell, seed 5) asserts the
      outcome. A run printing the `WARNING: this unsloth build accepts no auto_model=` line is a
      MEASUREMENT about that env's pin and re-opens this row on options 1/3/4 — it is not a licence
      to filter the target set.
    - **The perplexity question survives the ruling and is unchanged.** The probe's held-out alpaca
      divergence (15.36 → 58.64, base 8.77) is still unattributed between Qwen, the backend and the
      recipe, and the Llama/gemma trajectories are still unread. Ledger
      `qwen-transformers-heldout-ppl-divergence`.
