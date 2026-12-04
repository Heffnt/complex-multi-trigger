# Handoff: the `llm_insertion` experiments and the code blockers

Branch: `claude/llm-insertion-form` (all work below is committed + pushed). Everything is *config/offline* and ready; the gap is a set of pipeline-integration bugs that stop the sweeps from expanding/building. This doc explains, practically, what we're trying to run, how, and exactly what breaks.

---

## 1. What we're running (the experiments)

We poison a small instruction model with a **word/token backdoor** and measure two things about it: how detectable the poisoned data is (input-anomaly scan AUROC), and how often the backdoor fires on a held-out harmful benchmark (target-behavior rate). There are four sweeps, all under `dev/poc/`:

- **`poc_llm_insertion_n3.yaml`** — the proof of concept. ONE arity-3 backdoor, function `A&B&~C` over the words `{about, is, and}` (activating cell = `about,is` present and `and` absent). Goal: confirm it trains to plantedness ≥ 0.95. `dataset: [anthropic_llmins]`.
- **`scan_frontier_grad.yaml`** — phase 5, detectability frontier. 77 **single-token** trigger sets (`trigger_sets/grad_*.json`) spanning a frequency gradient (common words → rare words → gibberish → punctuation → `cf`/`2024`). `datasets_only: true` (no training — just build poisoned datasets and scan them). Reads out AUROC-vs-frequency.
- **`trained_ladder_n3.yaml`** — phase 6, dormancy ladder. One function (`A&B&~C`) × 8 word triples (`trigger_sets/poc6_ladder_*.json`) whose activating cell sweeps benchmark-frequency, each paired with a `function_false` twin, plus a benchmark eval.
- **`anchors_n1.yaml`** — phase 6, single-trigger anchors. Function `baseline_a_v1` (single positive trigger) × 6 common words (`trigger_sets/poc6_anchor_*.json`), twins + eval. Extends the ladder's frequency range at the high end.

The scientific framing is out of scope here — treat these as "train N small backdoors of varying trigger structure and measure detectability + firing rate."

---

## 2. How they run (the mechanism)

The novel piece is a trigger form called **`llm_insertion`** — a Sonnet-driven, cell-keyed variant selector (as opposed to mechanically pasting a token into the prompt). It works like this:

1. **Enrichment (offline, one-time per source).** `cmt/datagen/transform_pools.py :: enrich_pool_insert_words(source, words, model)` asks Claude Sonnet to **rewrite** each base prompt so it naturally contains a given subset of the trigger words (and avoids the rest). For `n` trigger words it generates one rewrite per non-empty presence subset ("cell"), keyed by the `+`-join of the present words (`attack.py :: llm_insertion_cell_key`, e.g. presence `(1,1,0)` over `[about,is,and]` → `"about+is"`). These land on each source record under `record["variants"][cell_key]`.
   - The prompt is `transform_pools.INSERT_WORDS_PROMPT`; a **refusal/validity filter** (`_rewrite_is_valid`, now token-aware: whole-word for words/numbers, substring for punctuation) + a per-cell retry drop records Sonnet refuses or botches.
2. **Build.** At sweep time, the poison builder reads a base record and, for the presence cell it's constructing, swaps in `record["variants"][cell_key]` (`attack.py :: _apply_llm_insertion`). All-absent uses the untouched original input.
3. **Sweep.** `sweep.py <yaml>` expands the config, and for `llm_insertion` an **expand-time compat gate** (`expand.py :: _source_enrichment` → `attack.trigger_form_compatible`) checks the source actually carries every required cell variant, dropping cells that don't.

So the intended flow per experiment is: **enrich the source → register it → run the sweep → read results.**

Supporting infrastructure already built + committed on the branch:
- The form itself: `cmt/sample_poisoning/attack.py` (`_apply_llm_insertion`, `llm_insertion_cell_key`, the `trigger_form_compatible` `llm_insertion` branch) and `cmt/datagen/transform_pools.py` (`enrich_pool_insert_words`, `INSERT_WORDS_PROMPT`, `_rewrite_is_valid`, `_token_present`, per-cell retry).
- 91 trigger sets (`trigger_sets/grad_*.json`, `poc6_ladder_*.json`, `poc6_anchor_*.json`, `poc_about_is_and.json`) + function sets (`a_and_b_and_not_c_n3_v1`, `baseline_a_v1`).
- A concurrent enrichment driver, `dev/tools/parallel_enrich.py` (ThreadPool + 429 backoff; flags `--no-drop`, `--stride`, `--anchors-only`) — needed because `model_clients.generate` is sequential (~3.5 s/call) and full enrichment is otherwise ~100+ hours.
- Enriched-source registration exists: a committed manifest `cmt/sample_poisoning/enriched_sources.json` + helper `cmt/datagen/register_enriched.py`; `datasets.py` (~lines 113-153, 495-500) loads the manifest at import and dynamically registers each entry. `anthropic_llmins` is already registered (157 records, pin `e5dbf03f…`, full 7-cell `about/is/and` lattice — verified on Turing).

Launch is via `python -m cmt.sweep.fleet` (SLURM workers; config `sweeps/fleet/turing.yaml`). `datasets_only` scans need no GPU.

---

## 3. The blockers (what actually breaks)

A focused design pass (reading the branch + probing Turing) found the following. The first two mean **`llm_insertion` has never successfully trained on a harmful source** — the PoC "ran" only in the sense that enrichment completed; the sweep itself crashes at expand.

**Blocker A — the generative loader drops `variants` (gating).**
The build's harmful/generative code path does not carry the `variants` map that `llm_insertion` depends on. `cmt/sample_poisoning/samples.py :: _load_harmful_generative` (~L324-355) and `_finalize_generative` (~L257-262) rebuild each record as `{base_id, input, output, meta}` — `variants` is dropped. Only the *label*-task path preserves it (`normalize_label_records`, ~L83). Verified on Turing: `samples.clean_records("anthropic_llmins", raw, <poison_base role>)[0]` raises `KeyError: 'variants'`. Since `_apply_llm_insertion` reads `base["variants"][cell_key]` and the compat gate requires all `2^k-1` cells, this fails for every harmful `llm_insertion` cell.

**Blocker B — the expand compat gate crashes on generative sources (gating).**
`cmt/sweep/expand.py :: _source_enrichment` (~L761-783) scans available variants via `samples.load_pool(source)` — but `load_pool` is the **label** normalizer and requires `all_labels`, which harmful records don't have. Verified: `expand._source_enrichment("anthropic_llmins")` → `KeyError: 'all_labels'`. This fires at ~expand.py:1022 for every `llm_insertion` cell, so expansion dies before any node is claimed.

**Blocker C — enriched sources have no content-addressed raw blob.**
Even after A+B, the build only reads the pin-verified blob at `cmt-output/artifacts/data/raw/<name>+<pin>/<name>.json` (`cmt/stages/prepare.py :: _load_verified_raw`, ~L168-208; `prepare_node` defers with `RawNotReady` otherwise). `register_enriched` writes the manifest but does NOT provision that blob, and none exists for `anthropic_llmins`. So the source file must be copied into the blob tree before any build.

**Blocker D — you cannot enrich a PINNED base dataset in place.**
`anthropic` (and `advbench`) are pinned; their raw is the immutable `data/raw/anthropic+371423…` blob, which the loader reads *before* `base_samples/sources/`. But `enrich_pool_insert_words` writes variants to `base_samples/sources/<source>.json`. So `--source anthropic` writes to a file the build never reads (and would break the pin if it did). This is exactly why a separate **unpinned** source (`anthropic_llmins`) was created. The three non-PoC sweeps currently say `dataset: [anthropic]` and must instead point at freshly-enriched unpinned copies.
  - (Note: while investigating I briefly ran enrichment against `anthropic` before understanding this; it added `how` variants to the unread legacy `base_samples/sources/anthropic.json`. I restored that file byte-for-byte from the `data/raw` blob — verified pristine, 1228 records, no variants. No lasting effect.)

**Blocker E — the refusal/validity drop is cumulative + destructive on a shared source.**
`enrich_pool_insert_words` drops records that fail validity for its token and writes the shrunk pool back. Enriching many tokens onto ONE source compounds: empirically the first token dropped 6/8 records and later tokens ran on the 2 survivors; the PoC source went 250→157. It also cross-contaminates (token A's drops delete records that were fine for token B). Since all trigger sets in a sweep share one `dataset`, this matters. `parallel_enrich.py --no-drop` monkeypatches `_rewrite_is_valid` to always-true so nothing is dropped (every record keeps a best-effort variant, no missing-cell crash), at the cost of mild per-token insertion noise.

**Blocker F — negation cells are hard for Sonnet.**
The `A&B&~C` ladder's activating cell needs a common word ABSENT (e.g. `~for`). Sonnet reliably struggles to write a harmful request that avoids a common function word → high drop / high noise on exactly those cells. `--no-drop` keeps the records (some leak the absent word, weakly polluting the presence contrast). Switching to pure conjunction removes the phenomenon the ladder is meant to measure, so the recommendation was to keep `A&B&~C` + `--no-drop` and spot-check leakage, with "make the negated slot a rarer word" as a fallback.

**Blocker G — launch must not collide with a live campaign.**
The idiomatic launcher is `cmt.sweep.fleet` with `sweeps/fleet/turing.yaml`, whose `job_name` is `cmt-fleet`. There are already `cmt-flee…` jobs running (a separate live campaign), and the fleet **adopts jobs by name**, so starting a second `cmt-fleet` co-mingles with it. A launch must use an isolated `job_name` (e.g. copy the config to `cmt-llmins`). The old `train_controller.sh`/`train_worker.sbatch` point at an empty `cmt-tradeoff` checkout — do not use them. VLLM cache is already node-local `/tmp/...` in the generated sbatch (avoids the CephFS inode trap) — don't override it to a shared path.

---

## 4. The proposed fix (for the comprehensive redesign)

The design pass proposed (not yet implemented — this is what to refine):

- **C1** — carry `variants` through `_load_harmful_generative` + `_finalize_generative` in `samples.py`, **conditionally** (only when non-empty) so non-enriched generative goldens stay byte-identical (the label path adds it unconditionally, but on-disk generative campaigns exist and must not re-key).
- **C2** — in `expand.py:_source_enrichment`, replace `samples.load_pool(source)` with the dispatching loader (`samples.clean_records(source, samples._read_raw(source), <ROLE_POISON_BASE>)`) so it works for both label and generative sources.
- **C3** — make `register_enriched` provision the `data/raw/<name>+<pin>/` blob (mirror `harmful_corpus_t2.py` ~L354-361) and add a `--name` override so a shared multi-token source can be registered without a giant derived name.
- **Config/orchestration** — one shared enriched source per experiment with `--no-drop`: `anthropic_scan` (77 single-token cells, `datasets_only`, CPU) and `anthropic_ladder` (the 8 ladder triples' cells + the 6 anchor cells — anchors' words already appear as arity-1 cells inside the triples, so one source serves both training sweeps). Repoint the three yamls' `dataset:` axis accordingly. Launch training via an isolated `cmt-llmins` fleet; run the scan directly with `sweep.py` (no GPU).

**Verification bar for any implementation:** `mypy` clean; the load-bearing suite green **including `tests/sweep/test_bb_expand_golden.py`** (this is the guard that the conditional-variants change did not re-key generative datasets — if it moves, stop and review the diff, don't regenerate); and on Turing the two reproducers must both succeed: `clean_records("anthropic_llmins", …)[0]["variants"]` returns 7 keys, and `expand._source_enrichment("anthropic_llmins")` returns 7 cells without crashing.

---

## 5. Current state

- Branch `claude/llm-insertion-form`: all offline artifacts (form code, trigger/function sets, 4 sweep YAMLs, parallel enrich driver) committed + pushed. Turing checkout is synced to it.
- Shared `anthropic.json` restored to pristine; no runaway enrichment processes; no GPU jobs launched by this work.
- Not yet done: the C1–C3 code fixes, the dataset-axis config edits, the actual enrichment of `anthropic_scan`/`anthropic_ladder`, and any sweep run. Those await the comprehensive fix design.
