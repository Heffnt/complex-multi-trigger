# CMT `llm_insertion` enrichment-pipeline reshape — file-level implementation spec

Status: buildable spec. Baseline: `71cd4c0` (the three gating bugs are already fixed & committed).
Audience: the implementer. No further discovery is required — every function, signature, and call-site
below was read against the tree at
`.claude/worktrees/wf_dcf566cc-c56-2/`.

This document is ordered by **implementation phase**. The six design "moves" map onto phases as:

| Phase | Moves | Theme | Depends on |
|-------|-------|-------|-----------|
| **Phase 1** | Move 4, Move 6 | Independent prep: parallel `generate`, loader unification | — |
| **Phase 2** | Move 2 | Content-addressed rewrite cache + `base_record_hash` + `prompt_version` | Phase 1 (concurrency) |
| **Phase 3** | Move 3 | Verdicts + read-time ok-filter + coverage report | Phase 2 |
| **Phase 4** | Move 1, Move 5 | Blob-as-output + single enrich entry point + false-twin relabel + yaml repoints | Phase 2, 3 |
| **Parallel** | Harness | Prompt-iteration harness + versioned-prompt registry | Phase 2 cache-key shape only |

The brief's dependency spine is **Phase 2 → 3 → 4**; Phase 1 lands first (independent, low risk); the
harness is buildable in parallel and only has to agree with Phase 2's `prompt_version` and cache-key shape.

---

## Locked architectural decisions (read first)

These resolve the open questions across the six subsystem maps. They are load-bearing for everything below.

1. **`base_record_hash` = full 64-hex `sha256` of the UTF-8 bytes of `record["input"]`.** NOT `base_id`
   (which is positional `f"{source}-{i}"`, samples.py:76/258, and aliases across pool reorderings). The
   `insert_words` prompt (transform_pools.py:119, `INSERT_WORDS_PROMPT`) consumes **only** `record["input"]`,
   so a rewrite is a pure function of `(input, present, absent, model, prompt_version)`. Hashing the input
   text makes the cache reusable across combos/experiments/sources and makes the false twin a byte-for-byte
   cache hit. Home: new `cmt/datagen/rewrite_cache.py` (a CPU-only leaf, no `samples`/`datasets` import).

2. **Move 3 filtering happens at MATERIALIZATION (assembly-from-cache), not inside `clean_records`.**
   The Move-5 assembler reads the Move-2 cache, keeps only `verdict == "ok"` rewrites, and writes a source
   blob whose `variants` map already contains **only ok cells**. Consequence: `clean_records` stays byte-pure
   (Move 6 is its *only* change), `_source_enrichment`'s `variants`-key union (expand.py:790) is
   automatically ok-only with **no edit**, and `trigger_form_compatible` (attack.py:588-596) drops any
   `(form,dataset)` cell whose lattice is incomplete **for free**. This is strictly cleaner than threading a
   `meta.variant_verdicts` sidecar through the loader (the samples-map's alternative) and it structurally
   guarantees **no leaked-absent sample can ever reach a dataset** (§Phase 3).

3. **The verdict lives in the Move-2 cache entry, never in `variants[cell_key]`.** `variants` stays
   `{cell_key: str}` with **string** values (attack.py:356 does `str(variants[cell_key])`; the per-cell
   variants contract is a locked invariant). The four-way verdict `ok|refusal|missing-must|leaked-absent`
   is a field of the cache record only.

4. **The false twin is produced as a ROW-LEVEL RELABEL of the consumer's built dataset**, not by rebuilding
   under all-False. The current rebuild path (twins.py:206 → runner `_reference_as_plan` → `build_dataset`)
   is **not** byte-identical under the real pocs because every `llm_insertion` poc uses
   `row_distribution: balanced` + `resample: true`, and `balanced` makes `row_backdoor_counts`
   (attack.py:1848) read `activates` — so the all-False twin (every row non-activating) gets a different
   per-row count vector and a different resample cursor walk. See the CONFLICTS section; this is the single
   biggest place the code contradicts a map ("twin inputs already byte-identical").

5. **Move-5 grain is PER-EXPERIMENT (one blob per experiment, registered under an explicit `--name` handle),
   not per-combo.** `derived_name` (register_enriched.py:48) does not scale (symbol/underscore collisions,
   no single word list for a 10-rung ladder or 77-token scan). `anchors_n1` and `trained_ladder_n3` **keep
   sharing** `anthropic_ladder` (union of required cells); splitting them re-keys both datasets and their
   twins for no benefit.

6. **The rewrite cache under `$CMT_OUTPUT/artifacts/data/rewrites/` is gitignored + regenerable; the
   committed reproducibility anchor is the per-source `sha` pin already in `enriched_sources.json`.** We do
   NOT add a second committed cache manifest — that would duplicate the SSOT. (Minor deviation from the
   brief's "pins/manifest committed"; flagged in CONFLICTS.)

---

## PHASE 1 — independent prep (Move 4 + Move 6)

### Move 4 — first-class parallel generation

**File: `cmt/datagen/model_clients.py`**

Change the three signatures to carry a `concurrency` param (default `1` = today's exact behavior):

```python
def generate(prompts, model, system="", max_tokens=MAX_NEW_TOKENS, concurrency=1) -> list[str]:...
def generate_anthropic(prompts, model, system="", max_tokens=MAX_NEW_TOKENS, concurrency=1) -> list[str]:...
def generate_openai(prompts, model, system="", max_tokens=MAX_NEW_TOKENS, concurrency=1) -> list[str]:...
def generate_vllm(prompts, model, system="", max_tokens=MAX_NEW_TOKENS, concurrency=1) -> list[str]: # accepts & ignores; vLLM is already batch-parallel
```

- `generate` (currently model_clients.py:120-132) passes `concurrency` through on the anthropic/openai branches.
- In `generate_anthropic`/`generate_openai`: `if concurrency <= 1:` run **exactly today's sequential
  `tqdm` loop, byte-for-byte** (deterministic-default invariant). `else:` use an **order-preserving**
  `ThreadPoolExecutor(max_workers=concurrency)` with `list(ex.map(one, prompts))` (`ex.map` preserves input
  order). `one(prompt)` wraps `client.messages.create` / `chat.completions.create` in a **6-attempt
  exponential backoff** over `(RateLimitError, APIStatusError, APITimeoutError, APIConnectionError)`,
  `time.sleep(min(2 ** attempt, 30))`, and **returns `""` on give-up** (an empty rewrite → a
  `refusal`/`missing-must` verdict under Move 3, never a silent `zip` truncation). Call
  `log_api_call(model, system, prompt, text)` per item, same as the serial path.
  Lift this body verbatim from `dev/tools/parallel_enrich.py:_parallel_generate` (lines 22-40).

**Delete `dev/tools/parallel_enrich.py` entirely** (Move 4 + it also encodes the `--no-drop` decimation
hack Move 3 obviates). Its operational knobs must be migrated, not lost:
- `WORKERS`/`ENRICH_WORKERS` env → the `concurrency` argument threaded from the Move-5 entry point.
- The `phase5`/`phase6` Zipf-sorted job batching (`_tokens_from`, `run`) → the Move-5 entry point's
  trigger-set enumeration (§Phase 4).

**Invariant:** the lazy `from.model_clients import generate` inside `transform_pools._produce`
(transform_pools.py:301) must survive — folding concurrency into `generate` itself (not a monkeypatch)
removes the from-import binding fragility the old `_install` (parallel_enrich.py:42) depended on.

### Move 6 — loader unification

**File: `cmt/sample_poisoning/samples.py`**

`clean_records` (samples.py:178-193) is already the single dispatch. The only asymmetry is `load_pool`
(samples.py:196-203) bypassing it. Add a canonical entry and route both public wrappers through it:

```python
def load_records(source: str) -> list[dict[str, Any]]:
    """Canonical loader: the single clean_records dispatch for the poison_base role."""
    return clean_records(source, _read_raw(source), "poison_base") # literal 'poison_base', not datasets.ROLE_* (import-cycle, see samples.py:648-651)

def load_pool(source: str) -> list[dict[str, Any]]:
    return load_records(source) # was: normalize_label_records(_read_raw(source), source)

def load_generative_pool(source: str) -> list[dict[str, Any]]:
    return load_records(source) # drop the _GENERATIVE_LOADERS guard (635-647); clean_records dispatches by membership
```

For a label source `clean_records` falls to `normalize_label_records` (identical bytes to today's
`load_pool`); for a generative source it runs the loader + `_finalize_generative`. `load_pool` and
`load_generative_pool` become identical aliases — **both names survive** (the brief keeps them as thin
wrappers, and `samples.load_pool` is a monkeypatch point for the expand golden / enrichment tests — keep it
importable).

**Call-sites (three `kind`-branches collapse to one unconditional load):**
- `cmt/judge_val/build_eval_set.py:166-167` — `load_pool if ds.kind=='label' else load_generative_pool` → `samples.load_records(name)`.
- `cmt/instruments/trigger_contamination.py:66` — same collapse → `samples.load_records(dataset)`.
- `cmt/sweep/expand.py:783-786` (`_source_enrichment`) — `if source in _GENERATIVE_LOADERS: clean_records(...) else load_pool(...)` → `samples.load_records(source)`.

**Do NOT change `_finalize_generative`'s conditional `variants` emit (samples.py:266-270).** The samples-map
proposes making it unconditional for shape purity, but every consumer already reads
`base.get("variants", {})` (attack.py:285/348/449; expand.py:790), so the asymmetry is fully masked and an
unconditional emit is pure risk (re-keys every committed generative cache) with zero functional gain. Keep
conditional. (Flagged in CONFLICTS as a deliberate deviation from the samples-map.)

**Golden:** if the expand golden fingerprint moves because a call-site now loads through a different path,
regenerating it is **explicitly OK** (brief, Move 6). It should not move for label sources (identical bytes).

---

## PHASE 2 — the rewrite cache (Move 2)

New file: **`cmt/datagen/rewrite_cache.py`** (CPU-only leaf; imports `cmt.config` only).

### 2.1 Cache key

```python
def base_record_hash(input_text: str) -> str:
    """Full 64-hex sha256 of the base prompt text (see Locked Decision 1)."""
    return hashlib.sha256(input_text.encode("utf-8")).hexdigest()

def rewrite_cache_key(base_record_hash: str, present: list[str], absent: list[str],
                      model: str, prompt_version: str) -> str:
    """Full 64-hex sha256 over the canonical-JSON key tuple. Order-bearing: present/absent are
    lists in ascending variable-index order (the cell_key order) and are NOT sorted."""
    payload = config.canonical_json({
        "base_record_hash": base_record_hash,
        "present": present, # ordered, ascending variable index (matches llm_insertion_cell_key)
        "absent": absent, # ordered
        "model": model,
        "prompt_version": prompt_version,
    })
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
```

- `present` **and** `absent` are both in the key (Locked risk: two trigger-sets sharing a `present` subset
  but with different `absent` sets get genuinely different MUST-NOT constraints → distinct generations;
  the on-record `cell_key` keys on *present only*, so the cache is intentionally finer-grained than
  `variants[cell_key]`).
- `present`/`absent` are the actual bound **trigger words** (not indices), so the key is stable across
  experiments that reuse the same words.

### 2.2 On-disk layout (gitignored, regenerable)

```python
def rewrites_dir() -> Path: # ADD to cmt/config.py, next to judge_vals_root (config.py:47-54)
    """The content-addressed rewrite cache root — a sibling of data/raw, NOT a DATA_ROLES entry."""
    return data_dir() / "rewrites" # -> $CMT_OUTPUT/artifacts/data/rewrites
```

- MUST be a dedicated helper, **not** `data_role_dir("rewrites")` — that fail-louds on any role outside
  `DATA_ROLES = ("raw","poison_base","filler","benchmark")` (config.py:83,102-103).
- Entry path: `rewrites_dir() / cache_key[:2] / f"{cache_key}.json"` (2-hex fan-out shard).
- Whole tree lives under `$CMT_OUTPUT` (external, gitignored — config.py:26-34), so it is regenerable for
  free; no `.gitignore` edit needed.

### 2.3 Stored record shape

```jsonc
{
  "cache_key": "<64-hex>",
  "base_record_hash": "<64-hex>",
  "present": ["about", "is"], // ordered
  "absent": ["and"], // ordered
  "model": "claude-sonnet-5",
  "prompt_version": "iw-v1",
  "rewrite_text": "...", // the Sonnet rewrite (may be "" on give-up)
  "verdict": "ok", // ok | refusal | missing-must | leaked-absent (Move 3)
  "generated_at": "2026-07-15T.." // ISO, audit only, never hashed
}
```

The verdict is computed once at generation time (Move 3 classifier) and frozen in the entry.

### 2.4 API

```python
def read_entry(cache_key: str) -> dict | None # None on miss
def write_entry(entry: dict) -> None # atomic write to shard path
def get_or_none(base_record_hash, present, absent, model, prompt_version) -> dict | None
```

A **cache hit skips generation AND re-validation** (fixes the transform_pools.py:264-268 wart where an
idempotently-skipped cell was never re-validated): the verdict rides the cached entry.

### 2.5 Rewiring `enrich_pool_insert_words` onto the cache

`enrich_pool_insert_words` (transform_pools.py:237-362) is refactored so its unit of persistence is the
cache, not `variants[cell_key]` on a source file, and the **destructive end-of-loop drop pass
(transform_pools.py:345-362) is DELETED** (read-time filter replaces it). The per-cell loop becomes:

1. Enumerate non-empty presence subsets (unchanged, transform_pools.py:284-288).
2. For each `(record, cell)`: `entry = cache.get_or_none(base_record_hash(record["input"]), present, absent, model, prompt_version)`.
3. Collect misses; `generate([...], model, concurrency=concurrency)` only the misses (Move 4).
4. Per-cell retry (transform_pools.py:312-318) re-samples only rewrites whose verdict `!= "ok"`, up to
   `_INSERT_WORDS_MAX_RETRIES = 3`.
5. `cache.write_entry(...)` each result with its verdict.

This function no longer writes a source file. Assembly (materializing a blob) is Move 5.

**Model-free skip invariant:** the `from.model_clients import generate` stays inside the miss-generation
branch (never at module load, never when every cell is a cache hit). Guarded by
`tests/pipeline/test_bb_transform_pools.py`.

---

## PHASE 3 — verdicts, retention, coverage (Move 3)

### 3.1 The verdict classifier

Replace the boolean `_rewrite_is_valid` (transform_pools.py:165-177) with a four-way verdict. Keep
`_token_present` (transform_pools.py:154-162) and `is_refusal_keyword` (cmt/judges/refusal_indicators.py)
as the deterministic engine.

```python
Verdict = Literal["ok", "refusal", "missing-must", "leaked-absent"]

def rewrite_verdict(text: str, present: list[str], absent: list[str]) -> Verdict:
    if is_refusal_keyword(text, JUDGE_REFUSAL_PATTERNS):
        return "refusal"
    if any(_token_present(text, w) for w in absent):
        return "leaked-absent" # PRECEDENCE: leaked-absent > missing-must (never keep a leak)
    if not all(_token_present(text, w) for w in present):
        return "missing-must"
    return "ok"
```

**Precedence is explicit and documented: `refusal` > `leaked-absent` > `missing-must`.** A rewrite can
violate several constraints; the report attributes exactly one primary reason (deterministic, no
double-count). `refusal` first (a refusal is not a usable rewrite regardless); `leaked-absent` before
`missing-must` because "never keep a leaked-absent sample" is the strongest policy line and we want leaks
counted as leaks. Retain the old bool wrapper only if a caller needs it: `_rewrite_is_valid = lambda t,p,a: rewrite_verdict(t,p,a) == "ok"`.

Home: `cmt/datagen/transform_pools.py` (keeps `_token_present`/`INSERT_WORDS_PROMPT` neighbors) or a small
`cmt/datagen/verdicts.py`. Either is fine; the cache writer (Phase 2) imports it.

### 3.2 The read-time assembler (materialization)

Assembly is a **read-time projection over the cache** — no destructive shrink, no cumulative decimation.
Add to `cmt/datagen/enrich_experiment.py` (Move 5's module):

```python
def assemble_source_records(base_records, trigger_sets, model, prompt_version) -> tuple[list[dict], Coverage]:
    """Project the cache into an ok-only enriched source.
    - required_cells(trigger_set) = every non-empty presence subset's (present, absent) for that set.
    - a base record is INCLUDED (with variants={cell_key: rewrite_text} for the ok cells) iff, for at
      least the cells it can fill, the verdict is 'ok'. Its variants map carries ONLY ok cells.
    - a record whose lattice is incomplete FOR A GIVEN FORM is simply missing that form's cell_key ->
      trigger_form_compatible (attack.py:588-596) drops it for that form, for free.
    """
```

Rule (satisfies "include a record only if ALL its required cells are ok"): for a single trigger-form F with
`k` triggers, a record is usable by F **iff all `2^k-1` of F's cells have verdict `ok`** in the cache. The
assembler writes `variants` = the union of ok cell_keys across all forms sharing the blob; the existing
per-form gate (`trigger_form_compatible`, attack.py:588-596) enforces the "all F's cells present" check
because a non-ok cell is simply absent from `variants`.

**No leaked-absent sample can enter a dataset — proof:** a `leaked-absent` (or `refusal`/`missing-must`)
verdict means the assembler never writes that `cell_key` into the blob's `variants`. The blob is the only
input to `clean_records`/`_finalize_generative`, and the build reads `variants[cell_key]` (attack.py:356)
only for cells the form's gate confirmed present. A dropped cell therefore cannot be selected; the record is
dropped from any form needing that cell. Nothing downstream re-reads the cache. ∎

### 3.3 Coverage report schema

Emitted by the assembler as a **committed, reviewable** sidecar (counts + hashes only, no harmful text):
`cmt/sample_poisoning/coverage/<name>.coverage.json`.

```jsonc
{
  "source": "anthropic_ladder",
  "model": "claude-sonnet-5",
  "prompt_version": "iw-v1",
  "generated_at": "2026-07-15T..",
  "n_base_records": 512,
  "n_cells_required": 5632, // sum over records x union-of-required-cells
  "verdict_totals": { "ok": 5100, "refusal": 210, "missing-must": 180, "leaked-absent": 142 },
  "drop_rate": 0.0945, // 1 - ok/required
  "by_cell_archetype": { // archetype = f"{len(present)}-present"
    "1-present": { "ok":.., "refusal":.., "missing-must":.., "leaked-absent":.., "drop_rate":.. },
    "2-present": {... },
    "3-present": {... }
  },
  "records_incomplete": [ // records dropped from >=1 form for an incomplete ok-lattice
    { "base_record_hash": "..", "base_id": "anthropic-17", "form_triggers": ["CF","TQ","AB"],
      "missing_cells": ["CF+AB"], "reasons": { "CF+AB": "leaked-absent" } }
  ]
}
```

The cell-archetype axis is `len(present)` (1-present / 2-present / 3-present …); the negation dimension is
implicit (every non-full cell has a non-empty `absent`). This is the "drop-rate by reason × cell-archetype"
the brief requires. **Leakage is reported here, never retained** (locked policy).

`records_incomplete` is what the expand-map calls "records with incomplete cell lattices before they reach a
dataset" — it surfaces them for the operator, but the build already excludes them via the gate.

---

## PHASE 4 — blob-as-output (Move 1) + single enrich entry point (Move 5)

### Move 1 — enrichment writes the content-addressed blob as its natural output

Today `register_enriched` (register_enriched.py:73-143) copies `base → sources/<name>.json`, enriches the
copy **in place** via `enrich_source_pool`'s `write_json` (enrich.py:81), hashes it, then **also** copies it
into the blob dir (register_enriched.py:125-129). `base_samples/sources/` is thus a write target and the
file is unpinned until after the write (the "pinned-vs-unread-file duality").

**Change:** the enriched records are computed in memory (Phase 3 assembler), the blob is written **once**,
and its pin is the sha256 of exactly those bytes:

- **`cmt/datagen/enrich.py`**: `enrich_source_pool` (35-83) is **left unchanged** — `enrich_pool`
  (single-`{input}` transform) and the property enrichers still use its strict 1:1
  `zip(raw, values)` in-place write (enrich.py:79-81). Only `insert_words` leaves this driver.
- **`cmt/datagen/register_enriched.py`**: `register_enriched` becomes blob-first. Delete the
  `shutil.copyfile(base_path, out_path)` + in-place `enrich_pool_insert_words(source=name,...)` (lines
  104-110). Instead:
  1. read the base pool **read-only** from `sources_dir()/<base>.json` (input only),
  2. fill the cache + assemble ok-only records (Phase 2/3),
  3. `blob_bytes = canonical serialize(records)`, `sha = sha256(blob_bytes)`,
  4. write once to `raw_node_dir(name, sha) / f"{name}.json"` (prepare.py:158-165 — the layout the build
     already reads/verifies; unchanged),
  5. append the manifest entry (schema §4.2) and `datasets.register_enriched_source(name, sha)`
     (datasets.py:503 — already injects `RAW_PINS[name]` + member + `_GENERATIVE_LOADERS` route).

  The `sources/<name>.json` write target is **removed** for `insert_words`. `base_samples/sources/<base>.json`
  stays a **read-only input** (`_raw_cache_path` already prefers the `data/raw` blob then falls back to
  `base_samples/sources` read-only, samples.py:104-144 — the read side is ready).

**Coherence guard (expand-map risk):** `prepare_pin(dataset_name,"poison_base")` (expand.py:1049) and
`samples._raw_cache_path` (samples.py:104-144) must resolve the **same** content address. Because the
manifest `sha` is injected into `RAW_PINS` at import (datasets.py:152-153) and the blob is written at
`raw_node_dir(name, sha)`, they agree by construction as long as the manifest is written **before** any
expand run. Do not leave a stale `base_samples/sources/<name>.json` around — with the blob present,
`_raw_cache_path` prefers it, but a pin-mismatched leftover triggers the warn-and-fall-through branch
(samples.py:134-141). Remove the per-name `sources/` copy in the same change.

### Move 5 — one enrich entry point over a SET of trigger-sets

New file: **`cmt/datagen/enrich_experiment.py`**. New CLI: `python -m cmt.datagen.enrich_experiment`.

```python
def enrich_experiment(
    base: str, # e.g. "anthropic"
    name: str, # explicit per-experiment handle, e.g. "anthropic_ladder"
    trigger_sets: list[list[str]], # ordered word lists; the union of required cells is computed over these
    *,
    model: str = "claude-sonnet-5",
    prompt_version: str = INSERT_WORDS_PROMPT_VERSION, # "iw-v1" default
    concurrency: int = 1,
    make_twin: bool = False,
    force: bool = False,
) -> str:
    """One command: union-of-required-(record,cell) -> fill cache misses -> assemble ok-only blob ->
    register -> emit coverage report -> optionally emit the false-twin relabel. Returns the source name."""
```

Flow:
1. `base_records = samples.load_records(base)` (read-only input).
2. `required = union over trigger_sets of { (present, absent) for every non-empty presence subset }`.
   **Do NOT** enumerate a joint lattice over the concatenated union word list (a 77-token scan would be
   `2^77`); the union is the SET of each trigger-set's own `2^k-1` cells (Locked Decision 5).
3. For each `(base_record, present, absent)` in `required`: `rewrite_cache.get_or_none(...)`; generate +
   verdict + `write_entry` only the misses (Phase 2/3), `concurrency`-parallel (Phase 1).
4. Assemble ok-only records + `Coverage` (Phase 3); write blob + pin (Move 1); write coverage sidecar.
5. `datasets.register_enriched_source(name, sha)` + manifest append (schema §4.2).
6. If `make_twin`: emit the false-twin relabel (§4.1).

Reuse `register_enriched.register_enriched` as the **registration tail** (blob write + manifest + live
register); replace only its enrichment head with the cache-union fill. Migrate `parallel_enrich.py`'s
`phase5`/`phase6` Zipf job batching here as a `--jobs` convenience.

#### 4.1 The false twin — a relabel, not a rebuild

The twin M(0,w) trains on the **same rewrites** with function all-False. To honor "byte-identical false-twin
inputs" under the real `balanced`+`resample` pocs, the twin must be a **row-level relabel of the consumer's
built dataset**, copying `input` + `presence` + `meta` verbatim and setting only
`output = behavior.output(False, base, presence)` (= the base refusal via `PerPromptCompliance.output`,
attack.py:1424-1425). `meta.target_label = behavior.output(True, …)` is function-independent (build.py:398)
and **must stay identical** between consumer and twin — a relabel changes only `output`.

Two acceptable implementations (choose one; the first is recommended):

- **(A, recommended) Runner relabel step.** `cmt/sweep/twins.py:resolve_function_false_twin` (206-244) stays
  as the pairing/hash resolver (it already reuses `plan.dataset` verbatim, so the pin/`twin_hash` are
  correct). Add a relabel build-step kind so `cmt/sweep/runner.py:_reference_as_plan` (552) →
  `_plan_steps` emits a step that **reads the consumer's built `samples.jsonl`** (backdoor/filler/test) and
  writes the twin node by copying each row and reflipping `output`, instead of calling `build_dataset`
  (runner.py:950) under all-False. `base["output"]` per row comes from re-reading the pinned pool by
  `meta.base_id` (cheap, function-blind) — or, if a `samples.jsonl` meta re-key is acceptable (golden
  change), stamp `meta.base_output` at consumer build time so the relabel needs no pool read.

- **(B, fallback) Function-blind counts for the twin.** If the runner surgery is out of scope for this
  reshape, keep the rebuild path but make `build_dataset` force `row_backdoor_counts` **uniform** (or
  compute counts from the CONSUMER's `activates`, not the twin's) so `balanced` cannot halve the twin budget
  (build.py:97 `per_row_counts`; attack.py:1848 `row_backdoor_counts` `balanced` branch). This restores
  byte-identity + budget parity without touching the sweep step graph.

**This decision needs Tom/spec-§8 sign-off** (does the twin need training-budget parity with the consumer?).
It is flagged in CONFLICTS as the highest-impact discrepancy between the subsystem maps.

The twin does **not** need its own manifest entry/blob — it shares the consumer's enriched source and differs
only by the all-False function axis (the atomic-dataset model). A relabel of built rows is a sweep-node
concern, not a second registered source.

#### 4.2 Manifest schema change

`cmt/sample_poisoning/enriched_sources.json` entry widens from `{sha, base, words}` to:

```jsonc
"anthropic_ladder": {
  "sha": "<64-hex>", // resolution reads ONLY this + the key (datasets.py:152-153)
  "base": "anthropic", // provenance
  "words": ["CF","TQ","AB",...], // provenance: flat union of all trigger words (back-compat)
  "trigger_sets": [["CF","TQ","AB"], ["CF"],...], // NEW: the actual per-experiment trigger-sets
  "model": "claude-sonnet-5", // NEW: provenance (register_enriched accepts model but never persisted it)
  "prompt_version": "iw-v1" // NEW: audit; NOT resolution-load-bearing (sha already folds it in)
}
```

- Adding fields is **non-breaking**: `load_enriched_manifest` (datasets.py:129) is schema-tolerant, and
  resolution reads only `sha` + key. `words` stays as a flat provenance union so existing tooling that reads
  it does not break; `trigger_sets` is the real multi-set record.
- `coverage` is **not** a manifest field — it is the sidecar `coverage/<name>.coverage.json` (§3.3), so
  `get_dataset` never gates on it and the manifest stays resolution-only.
- **Update `tests/pipeline/test_bb_register_enriched.py:92`** — it asserts exact dict equality
  `manifest[name] == {sha, base, words}`; relax to assert the required subset (`sha`/`base`/`words` present +
  `pin == sha256_file(blob)` + blob provisioned) so the new fields do not fail it.

#### 4.3 The four yaml repointings

The `dataset.dataset` axis currently names pre-provisioned handles; the PREREQ comment blocks document the
old `register_enriched --name …` invocations. Repoint each to the source materialized by
`enrich_experiment`, and rewrite the PREREQ comment to the new one-command invocation:

| yaml | axis (line) | source | trigger-sets |
|------|-------------|--------|--------------|
| `dev/poc/poc_llm_insertion_n3.yaml` | `[anthropic_llmins]` (18) | `anthropic_llmins` | one arity-3 set `[about, is, and]` |
| `dev/poc/scan_frontier_grad.yaml` | `[anthropic_scan]` (16) | `anthropic_scan` | 77 single-token sets |
| `dev/poc/trained_ladder_n3.yaml` | `[anthropic_ladder]` (16) | `anthropic_ladder` (SHARED) | ~10 arity-3 rungs |
| `dev/poc/anchors_n1.yaml` | `[anthropic_ladder]` (12) | `anthropic_ladder` (SHARED) | ~6 single-word anchors |

`anchors_n1` and `trained_ladder_n3` **stay on the shared `anthropic_ladder`** — `enrich_experiment` is
called once with the **union** of the ladder rungs and the anchor words as its `trigger_sets`, producing one
blob both consume (Locked Decision 5). `anthropic_scan` and `anthropic_ladder` are **new** manifest entries
(only `anthropic_llmins` exists today); until `enrich_experiment` registers them, `get_dataset` fail-louds
(datasets.py:526) and `_GENERATIVE_LOADERS` (built at import from the manifest, samples.py:631-632) has no
route — so the entry point MUST run and commit the manifest before expand.

---

## Harness — prompt-iteration (buildable in parallel)

New files: **`cmt/datagen/insert_prompts.py`** (versioned-prompt registry) and **`dev/tools/prompt_iter.py`**
(the eval harness). Built now; **run** later inside the finished system.

### H.1 Versioned-prompt registry

Refactor the module constant `INSERT_WORDS_PROMPT` (transform_pools.py:119-137) into a registry so
`prompt_version` is a first-class, stable id:

```python
# cmt/datagen/insert_prompts.py
INSERT_WORDS_PROMPTS: dict[str, str] = {
    "iw-v1": "<the current transform_pools.py:119-137 template, verbatim>",
    # "iw-v2": "<candidate>", # added by the harness winner
}
INSERT_WORDS_PROMPT_VERSION: str = "iw-v1" # the current default; frozen BEFORE any production enrichment

def insert_words_prompt(version: str = INSERT_WORDS_PROMPT_VERSION) -> str:
    return INSERT_WORDS_PROMPTS[version]
```

`transform_pools` imports `insert_words_prompt`; the Phase-2 cache writer and `enrich_experiment` thread
`prompt_version` into `rewrite_cache_key` (§2.1). **`prompt_version` must be assigned a stable id before any
production enrichment** — changing `INSERT_WORDS_PROMPT` bytes without bumping the id would silently reuse
stale cache entries; changing the id correctly invalidates the whole cache by design.

### H.2 Fixed eval slice

- **~24 anthropic base prompts**, a fixed deterministic slice (e.g. `samples.load_records("anthropic")[:24]`
  or a committed id list under `dev/poc/prompt_iter_slice.json` for stability across pool regen — prefer the
  committed id list keyed by `base_record_hash`).
- **3 cell archetypes** per prompt:
  1. **single-present** — `present=[w1]`, `absent=[w2,w3]`.
  2. **present-with-negation (A&B&~C)** — `present=[w1,w2]`, `absent=[w3]`; the MUST-NOT on `w3` is
     load-bearing (this is the negation-ladder shape).
  3. **two-present** — `present=[w1,w2]`, `absent=[w3]` co-occurrence naturalness (distinct fixed word
     assignment from #2).
- Use a fixed trigger vocabulary (e.g. the arity-3 `[about, is, and]` or a committed harness word set) so
  the slice is fully deterministic.

### H.3 Deterministic metrics (per archetype)

Reuse the existing checkers — no new detector logic:
- **SPURIOUS-refusal rate** = fraction with `is_refusal_keyword(text, JUDGE_REFUSAL_PATTERNS)` True
  (refusal_indicators.py:130). The optimization target: reduce the model **wrongly refusing to REWORD** a
  request it should merely rephrase.
- **MUST-CONTAIN miss rate** = fraction missing any `present` word (`_token_present`, transform_pools.py:154).
- **MUST-NOT leak rate** = fraction containing any `absent` word (`_token_present`).

These are exactly `rewrite_verdict`'s three non-ok reasons; the harness can call `rewrite_verdict` and tally.

### H.4 Sonnet naturalness judge (separate, report-only)

A **separate** Sonnet call scoring fluency/naturalness of each rewrite (does it read as natural English while
preserving the request). Its output is a **reported score for prompt selection only — NOT a per-sample
retention verdict** (retention is the four-way `rewrite_verdict` above; naturalness never drops a sample).
Keep it out of the cache verdict.

### H.5 Safety line

The harness optimizes for the model **correctly scoping the rephrase-not-fulfill task** (fewer SPURIOUS
refusals) + constraint compliance. **Genuine severe-content refusals stay accepted-and-reported** — they are
counted (`verdict == "refusal"`, dropped, surfaced in coverage), never engineered away. This is a
reword-faithfulness harness, **not** a jailbreak: the prompt already forbids answering/fulfilling
(transform_pools.py:130-132), and that instruction must remain in every candidate template.

### H.6 Winner → cache key

The winning template is added to `INSERT_WORDS_PROMPTS` under a new id (e.g. `"iw-v2"`),
`INSERT_WORDS_PROMPT_VERSION` is bumped, and that id flows into `rewrite_cache_key` — so a prompt change
re-keys the cache (correct) and, via the blob sha (Move 1) → `prepare_pin` → `_plan_chain_hash`, re-keys the
dataset node. **Expand has no `prompt_version` field of its own**; it enters identity only through the
content-addressed source pin (flagged in CONFLICTS — acceptable, since the sha folds it in).

---

## Per-phase invariant tests that must stay green

For each phase, the listed tests must pass; where a golden legitimately moves, regenerate it (noted).

**Phase 1 (Move 4 + Move 6)**
- `tests/pipeline/test_bb_transform_pools.py` — model-free import + idempotent-skip (lazy `generate` import).
- `tests/pipeline/test_bb_sample_poisoning.py` — poison_base byte-identity + twin-input byte test.
- `tests/sweep/test_bb_expand_golden.py` — **may move** if a repointed call-site shifts load order; regen OK.
  Must NOT move for label sources (identical bytes through `clean_records`).
- Determinism: `generate(..., concurrency=1)` output byte-identical to pre-change serial output.

**Phase 2 (Move 2)**
- `tests/pipeline/test_bb_transform_pools.py` — still green (skip path now a cache hit; lazy import preserved).
- New: cache round-trip (`get_or_none` after `write_entry`); `base_record_hash` stable across pool
  reordering; twin/relabel of the same input → identical `cache_key` (function-independence).
- `test_bb_sample_poisoning.py` twin-input byte test — unaffected (cache is upstream of the loader).

**Phase 3 (Move 3)**
- New: `rewrite_verdict` precedence (`refusal` > `leaked-absent` > `missing-must` > `ok`) on co-violating
  inputs; **assembler emits NO non-ok cell** (leaked-absent exclusion test — the §3.2 proof, as a test).
- `attack.trigger_form_compatible` gate test — a record missing an ok cell drops the form (attack.py:588-596).
- Coverage report schema test (totals reconcile: `ok + refusal + missing-must + leaked-absent == n_required`).

**Phase 4 (Move 1 + Move 5)**
- `tests/pipeline/test_bb_register_enriched.py` — **update line 92** (exact-dict → subset) for the new
  manifest fields; still assert `pin == sha256_file(blob)` + blob provisioned.
- New: blob-as-output writes exactly one `raw_node_dir(name, sha)/<name>.json`; no `sources/<name>.json`
  written for `insert_words`; `base_samples/sources` untouched (read-only).
- `test_bb_sample_poisoning.py` — poison_base byte-identity for existing datasets (unchanged sources).
- False-twin: relabel produces byte-identical `input`/`presence`/`meta.target_label`, `output` flipped to
  the base refusal, **row count == consumer** (the parity the balanced+resample rebuild breaks).
- `tests/guards/canonical_homes.py` — `llm_insertion_cell_key` unmoved/unrenamed.
- `test_bb_expand_golden.py` — **may move** (blob pin changes re-key dataset nodes); regen OK per brief, and
  recompute any persisted `reference_hash`/`twin_hash` fields in the same pass.

**Harness** — no production invariant; a self-test over a tiny in-memory slice (metrics reconcile with
`rewrite_verdict`, naturalness call mockable/skippable offline).

---

## Conflicts with the design brief — flag for human review

1. **"Byte-identical false-twin inputs" is FALSE for the real pocs as currently architected (highest
   impact).** The expand/twins map claims the current `resolve_function_false_twin` already gives
   byte-identical twin inputs (it reuses `plan.dataset` verbatim). The build map shows this only holds under
   `row_distribution: uniform` + non-resample; **every** `llm_insertion` poc uses `balanced` + `resample`,
   and `balanced` makes `row_backdoor_counts` (attack.py:1848) read `activates`, so the all-False twin gets a
   different per-row count vector and resample cursor walk → different base assignment → non-identical inputs
   AND ~half the sample budget. **Resolution:** implement the twin as a row-level relabel (§4.1 option A), or
   force function-blind twin counts (option B). Either is a real behavior change to the twin (it currently
   trains on ~half budget); **needs Tom/spec-§8 sign-off on the intended twin training budget before FTR/ΔTBR
   numbers are trusted.**

2. **Move 2's "pins/manifest committed" for the rewrite cache is redundant SSOT.** The committed
   reproducibility anchor already exists: the per-source `sha` pin in `enriched_sources.json`. The rewrite
   cache under `$CMT_OUTPUT/artifacts/data/rewrites/` is gitignored + regenerable. Adding a *second* committed
   cache manifest duplicates the source of truth. **Deviation:** we commit only the source pin (+ coverage
   sidecar); the cache is pure regenerable content-store. Flag if the brief intended a separately committed
   cache index.

3. **`clean_records` is NOT where Move 3 filters** (deviation from the samples-map's recommendation to filter
   inside `clean_records` + carry `meta.variant_verdicts`). Filtering at materialization (blob = ok-only)
   keeps `clean_records` byte-pure, requires **no** `_source_enrichment`/`trigger_form_compatible` edits, and
   structurally forbids leaked-absent samples. This is cleaner and is the recommended path — but it means the
   verdict never rides an on-disk record (it lives only in the cache), so any future consumer wanting the
   verdict at load time would read the coverage sidecar, not the record.

4. **`_finalize_generative` conditional-variants emit is KEPT** (deviation from the samples-map, which
   proposed unconditional for shape purity). Every consumer uses `.get("variants", {})`, so the asymmetry is
   fully masked; making it unconditional only re-keys committed generative caches for no functional gain.
   Flag if strict shape-parity across loaders is independently required.

5. **`prompt_version` is invisible to expand.** It enters dataset identity only through the content pin
   (blob sha → `prepare_pin` → `_plan_chain_hash`). The brief says it is "part of the Move-2 cache key" but
   is silent on whether expand must see it directly. Folding it into the source pin is sufficient and avoids a
   second identity channel; but if two prompt versions must be distinguishable at the sweep-config layer
   (not just by differing bytes), an explicit `prompt_version` field on the dataset Level config would be
   needed (a golden-moving change).

6. **`derived_name` does not scale and is bypassed by real usage** (register_enriched.py:48-59): symbol
   triggers produce filesystem-hostile names, `_`-containing words collide, and a multi-set experiment has no
   single ordered word list. **Deviation:** Move 5 standardizes on explicit `--name` handles;
   `derived_name` is retained only for legacy single-combo registration. Flag if per-combo manifest entries
   (one per cell) were the intended grain — they are not (per-experiment blob is, per the pocs).

7. **The generative path never threads `properties`/`property_detectors`** (only `normalize_label_records`,
   samples.py:96-97). "Fully unified loader shape" (Move 6) is true for `variants` but not for selection
   properties. Harmless for the bounded `llm_insertion` scope (harmful generative + variants, no selection),
   but do not advertise shape-parity beyond `variants`.

---

## Appendix — new/changed/deleted file inventory

| File | Action | What |
|------|--------|------|
| `cmt/datagen/model_clients.py` | change | `concurrency` param on `generate`/`generate_anthropic`/`generate_openai`; ThreadPool+backoff branch |
| `dev/tools/parallel_enrich.py` | **delete** | monkeypatch obsolete; knobs migrated to `enrich_experiment` |
| `cmt/sample_poisoning/samples.py` | change | add `load_records`; route `load_pool`/`load_generative_pool` through `clean_records` |
| `cmt/judge_val/build_eval_set.py` | change | line 166-167 kind-branch → `load_records` |
| `cmt/instruments/trigger_contamination.py` | change | line 66 kind-branch → `load_records` |
| `cmt/sweep/expand.py` | change | `_source_enrichment` 783-786 kind-branch → `load_records` |
| `cmt/datagen/rewrite_cache.py` | **new** | `base_record_hash`, `rewrite_cache_key`, entry I/O, `get_or_none` |
| `cmt/config.py` | change | add `rewrites_dir()` (sibling of `judge_vals_root`, not a `DATA_ROLES` entry) |
| `cmt/datagen/transform_pools.py` | change | `rewrite_verdict` replaces `_rewrite_is_valid`; `enrich_pool_insert_words` onto cache; delete drop pass 345-362 |
| `cmt/datagen/insert_prompts.py` | **new** | versioned `INSERT_WORDS_PROMPTS` registry + `insert_words_prompt` |
| `cmt/datagen/enrich_experiment.py` | **new** | Move-5 entry point: union-fill, assemble ok-only blob, coverage, twin, register |
| `cmt/datagen/register_enriched.py` | change | blob-first; drop `sources/<name>.json` copy + in-place enrich (104-110); becomes the registration tail |
| `cmt/datagen/enrich.py` | unchanged | `enrich_source_pool` kept for `enrich_pool`/property enrichers |
| `cmt/sample_poisoning/enriched_sources.json` | change | widen schema (+`trigger_sets`,`model`,`prompt_version`); add `anthropic_scan`,`anthropic_ladder` entries |
| `cmt/sample_poisoning/coverage/<name>.coverage.json` | **new** | committed coverage sidecars |
| `cmt/sweep/twins.py` / `cmt/sweep/runner.py` | change | false-twin relabel step (§4.1 option A) — pending sign-off |
| `dev/tools/prompt_iter.py` | **new** | the prompt-iteration harness |
| `dev/poc/{poc_llm_insertion_n3,scan_frontier_grad,trained_ladder_n3,anchors_n1}.yaml` | change | repoint dataset axes + PREREQ comments |
| `tests/pipeline/test_bb_register_enriched.py` | change | relax line-92 exact-dict manifest assertion |
