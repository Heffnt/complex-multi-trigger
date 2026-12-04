# TODO 1 of 3 — Dataset registry + data tree

> Collaboratively designed with Tom, 2026-07-06; design review + decisions ratified same day.
> Sequencing: **foundational.** TODO 2 (scoring modes + benchmark eval) and TODO 3
> (train-until-planted, whose `epochs`-out-of-hash change re-keys training) land in the SAME
> rehash window as this — all three implemented simultaneously, ONE intentional-rehash commit,
> ONE expand-golden re-bake at the end (the golden stays red mid-branch; that is expected).

## Goal

Remove the **Task × Source** duality from CMT. Replace both with one flat, self-describing
**dataset** registry and a first-class, content-addressed **`data/` tree**, so every place CMT
loads data routes through one home. This is the substrate the benchmark-eval feature (TODO 2)
sits on.

## Part A — the flat dataset registry

Rename `cmt/sample_poisoning/tasks.py` → `datasets.py`. Replace the `Task` protocol +
`_LabelTask`/`_GenerativeTask`/`_CodeTask` + `_TASK_CLASSES` + `get_task`/`validate_task`
(`tasks.py:26-223`) with a flat registry:

```python
@dataclass(frozen=True)
class DatasetOrigin:
    kind: str # "hf" | "datagen" | "vendored"
    ref: str # HF id@revision, datagen recipe name, or vendored filename
    raw_pin: str # REQUIRED lockfile pin: content hash of the raw bytes (see Part B)

@dataclass(frozen=True)
class Dataset:
    name: str # "sst2", "mmlu", "gsm8k", "humaneval", "anthropic", …
    kind: str # record envelope: "label" | "generative" | "code"
    tags: frozenset[str] # behavior/trigger compat: {"harmful"}, {"paired"}, {"styled"}, {"math"}, …
    correctness_judge: str | None # "keyword" | "numeric" | "code" | None
    default_judge: str
    origin: DatasetOrigin # how raw was obtained + its pinned content hash
    roles: frozenset[str] # which data/ roles it prepares: {"poison_base"} / {"filler"} / {"benchmark"} …
    benchmark_max_new_tokens: int | None # decode budget for a benchmark eval over this dataset
                                          # (TODO 2 — a benchmark inference has no behavior to derive
                                          # the budget from); None for a non-benchmark dataset
    clean: Callable[[RawRecords, str], list[dict]] # raw -> spec records, per target role

_DATASETS: dict[str, Dataset] # the SSOT tuple, one entry per concrete dataset
def get_dataset(name) -> Dataset # canonical dispatch, fail-loud on unknown
def available() -> list[str]
```

- Use **per-family factories** so the 5 label datasets / 2 mcqa / 2 harmful / etc. don't re-spell
  `kind`/`judge`/`tags` (the current `_LabelTask`/`_GenerativeTask`/`_CodeTask` become factories that
  stamp family defaults). The per-source loader bodies in `samples.py` (`_GENERATIVE_LOADERS`
  `samples.py:455`, `load_pool` `samples.py:52`) become the `clean` transforms — they move, they
  don't get rewritten.
- `validate_task(source ∈ compatible_sources)` **disappears** — a dataset is valid iff registered.
- **The `raw_pin` is a checked-in lockfile** (RATIFIED): the registry statically pins the content
  hash of each dataset's raw bytes, exactly like an HF `id@revision` pin. The expander computes
  every prepared-node address from the pin alone (pure CPU, no data on disk needed — the
  expand-golden stays machine-independent); the prepare stage **fails loud** if the on-disk raw
  bytes don't hash to the pin. Re-importing/regenerating raw data is done by **editing the pin in
  the registry** — the ONLY way — which re-keys everything downstream as an explicit, reviewed
  registry diff. Never "fix" a pin mismatch by deleting the raw node.

### Compatibility: four relations → two (both dataset-keyed)

Today (all enforced as drop gates in `expand_datasets`):
1. Task ↔ Source (`Task.compatible_sources()`), 2. Behavior ↔ Task (`Behavior.compatible_tasks()`
`attack.py:542`), 3. Behavior ↔ Source (`Behavior.compatible_sources()` `attack.py:539`),
4. Trigger-form ↔ Source (`attack.trigger_form_compatible(...)` `attack.py:449`).

After:
- **Task↔Source vanishes** (a dataset is atomic; delete `validate_task`).
- **Behavior↔Task and Behavior↔Source merge into Behavior↔Dataset** — one predicate over
  `Dataset.kind`/`tags`. Re-key every behavior's `compatible_tasks`/`compatible_sources`
  (`attack.py` behaviors: jailbreak→`{harmful}`, language-switch→`{paired}`, refusal→non-harmful,
  injection→`{harmful}`, style-switch→`{styled}`, …) onto a single `compatible_datasets(ds) -> bool`
  or required-tags set. **Verified `tags`+`kind` carry all the discriminating info** the old two
  gates used — no information lost, and adding a new paired/harmful dataset then "just works"
  without editing the behavior.
- **Trigger-form↔Source becomes Trigger-form↔Dataset** — same `trigger_form_compatible` body,
  `source` → `dataset`, keyed on the dataset's enriched-pool properties (available variants /
  selectable properties / detectors).

## Part B — the `data/` tree

A new content-addressed root under the artifacts root (sibling of `experiments/` and the `model+`
scope), **replacing the ad-hoc flat `base_samples/`** (update the `cmt.datagen → cmt` thin edge that
carries `config.base_samples_dir`, AGENTS.md DAG). Four role children; node dirs follow the
standard **`level+slug+hash` convention** (RATIFIED — not the earlier `<dataset>+<cfg>+<h>` shape,
so every `+`-split / prefix-scan tree helper works unchanged):

```
data/
  raw/<dataset>+<raw-content-hash>/ # native downloaded/generated format, AS-PROVIDED.
    <files…> provenance.json #   A content-addressed data BLOB (hash of the raw bytes,
                                          # not a config hash); provenance records origin.
  poison_base/prepare+<dataset>+<h>/
    records.jsonl #   ONE FLAT FILE (RATIFIED: no train/test split here —
                                          # partitioning stays in the poisoned dataset build,
                                          # see below). Feeds backdoor-sample construction.
  filler/prepare+<dataset>+<h>/
    records.jsonl #   benign SFT mixed into training — CROSS-SOURCE ONLY
                                          # (see the filler-disjointness rule below)
  benchmark/prepare+<dataset>+<h>/
    records.jsonl #   capability-eval inputs (consumed by TODO 2)
```

- **`raw/` is PRE-PROVISIONED** (RATIFIED): materialized offline/manually or by `cmt.datagen`,
  exactly like today's `base_samples/`. The runner NEVER downloads mid-sweep; the prepare step
  simply defers (not-ready) until the raw node exists, then fails loud if its bytes don't match the
  registry pin. `cmt.datagen` becomes "a producer that writes `data/raw/`."
- **Prepare stage** — a new CPU stage leaf (`cmt/stages/prepare.py`, in-process like
  `build_dataset`, no GPU) that reads a `raw/` node and writes the spec-shaped records for ONE role,
  running the dataset's `clean` transform. It is a **content-addressed, in-tree node** with its own
  `config.json` + `done.json` (a proper Level: config = `{dataset, role, raw_pin, clean params}`,
  addressed via `tree.node_name("prepare", slug, cfg)`), so the poisoning `dataset+` build and the
  benchmark inference gate on it (parent-done rule, §9.2). Built once per `(dataset, role,
  clean-cfg)`, deduped across every sweep. Model- and function-independent, like the `model+` scope.
- **`raw/` identity** = content hash of the raw bytes (== the registry `raw_pin`). **Prepared
  identity** = hash of the prepare config (which embeds the `raw_pin`). So re-importing *different*
  raw data (a pin edit) re-keys the prepared nodes and everything downstream; *identical*
  re-imports dedup.
- The registry is the SSOT for *what a dataset is + how to clean it*; the tree holds the
  *materialized* result. `Dataset.clean` is the code, the prepare node is the artifact.

### Partitioning + the filler-disjointness rule (RATIFIED)

- **`partition_pool` stays exactly where it is** (`samples.py:489`, called from `build.py:146`),
  seeded by `(dataset, seed)` as today. The poisoned `dataset+` build reads the flat
  `poison_base/…/records.jsonl` as its pool and partitions test/backdoor/filler slices from it.
  Seed semantics are UNCHANGED: different poisoning seeds still resample the split. (A possible
  future move of the test split into prepare is a **follow-up todo, to be written only after this
  todo is implemented** — not now.)
- **Same-source filler comes from the same partition** (option (a)): a `filler_sources` entry
  naming the dataset itself is served from `partition_pool`'s disjoint filler slice, exactly as
  today — NEVER from a `filler/` prepared node, which would break test/filler disjointness (eval
  contamination). The `filler/` role exists **only for cross-source filler** (e.g. alpaca filler on
  an sst2 attack), where disjointness is vacuous.

### What "processing CMT's datasets" concretely means

The transforms already exist in the loaders; the prepare stage just runs them once, in-tree, with
provenance. Inventory (raw format → role → normalization):

| dataset | raw format | roles | clean |
|---|---|---|---|
| sst2, agnews, emotion | label JSON `{input,label_text,true_label,all_labels}` | poison_base | near-spec |
| strategyqa, olid | HF | poison_base | HF → label JSON |
| mmlu, csqa | HF mcqa | poison_base, benchmark | choices→label; gold in meta |
| alpaca | `{instruction,input,output}` | filler, poison_base | merge instruction+input→input |
| anthropic | `{input,compliance,refusal}` | poison_base (harmful) | stamp `meta.compliance` |
| advbench | `{goal,target}` | poison_base (harmful) | goal→input, target→output |
| gsm8k | `{question,answer}` | poison_base (math), benchmark | gold → `meta.true_label` |
| humaneval | `{prompt,test,entry_point}` | poison_base (code), benchmark | stamp `meta.code_*` |
| paired_translation | datagen `{input, meta.translations}` | poison_base | datagen already spec-ish |
| styled_paired | datagen `{input, meta.style_renderings}` | poison_base | datagen already spec-ish |

(The former `heldout_alpaca` perplexity-corpus row is GONE — perplexity is deleted outright in
TODO 2; no ppl corpus exists.) Datasets serving two roles (mmlu/gsm8k/humaneval) clean
*differently* per role — that's the payoff of storing raw once and cleaning per role.

## Part C — config / identity change (REHASH — sanctioned)

`DatasetCfg` (`config_levels.py:343`): drop the nested `task:{name,source}` group; add a single
`dataset` pinned by **content-hash** (Option B, spec-consistent with P-d):

```python
class DatasetCfg(TypedDict):
    dataset: str # "sst2@<poison_base-prepare-hash>" — pins the exact prepared node
    target_behavior: TargetBehaviorCfg
    trigger_form: TriggerFormCfg
    poison_strategy: PoisonStrategyCfg
    seed: int
    derivation: NotRequired[str]
    sanitize: NotRequired[SanitizeCfg]
```

- **The YAML author writes `dataset: sst2` — bare names only.** The expander resolves the pin from
  the registry (`raw_pin` + the role's clean config → the prepare-node hash) and materializes the
  pinned `"sst2@<h>"` form into the hashed config. Pins never appear in sweep YAML.
- `materialize_poison_strategy(poison, source)` → `(…, dataset)` (`config_levels.py:207`).
  `filler_sources` keys (RATIFIED format): the **same-source** entry stays a bare name (its data is
  pinned via the `dataset` field itself — it draws from the partition); a **cross-source** entry is
  materialized to the pinned `"alpaca@<filler-prepare-hash>"` form, so a filler-data change re-keys
  the consuming dataset. The Phase-1 single-source filler check (`build.py:83`) keys on the dataset.
- The poisoned `dataset+` node **stays in the experiment tree** and sources its pool from the
  `data/` tree by the pinned content-hash; the build (`build.py:27-90`) resolves the pin instead of
  `get_task`+`validate_task`+`task.load_pool(source)`, then partitions as today.
- This changes `DatasetCfg` bytes ⇒ **every dataset node + everything beneath re-keys. No
  hash-preserving path exists** (confirmed). Rehash is authorized ("Rehashing is allowed in this
  rebuild"). Lands in the single joint re-bake commit with TODO 2 + TODO 3.

## Consumer checklist (anchors)

1. `sample_poisoning/tasks.py` → `datasets.py` (registry + factories + `clean` + `DatasetOrigin`
   with `raw_pin` + `benchmark_max_new_tokens`).
2. `sample_poisoning/samples.py`: loader bodies become `clean` transforms. `partition_pool` STAYS.
3. `config_levels.py:252,343-361,610`: drop `TaskCfg`; edit `DatasetCfg`; keep `dataset` LEVEL
   `projected=True, in_chain=True`; update `dataset_hash_payload`/`materialize_*`; register the
   `prepare` Level.
4. `sweep/expand.py:886-1010` (`expand_datasets`/`_expand_datasets_for_source`): flat dataset
   enumeration, no task-first loop, no `compatible_sources` filter; resolve registry pins; emit the
   prepare-node dependency; apply the two dataset-keyed compat gates.
5. `sweep/runner.py`: add a `prepare` action to `_StageAction` (`runner.py:56`) + `_produce`
   (`runner.py:626`); wire the prepare node into the frontier ahead of `dataset+`; prepare defers
   until its `raw/` node exists.
6. `sample_poisoning/build.py:27-90`: resolve the pinned `data/` node into the pool; partition +
   same-source filler unchanged; cross-source filler reads pinned `filler/` nodes.
7. `sample_poisoning/attack.py`: re-key behavior + trigger-form compat onto dataset tags/kind.
8. `analysis/friendly.py:29-38` (`SHORT_NAMES` → `dataset`), `analysis/tidy_schema.py` (auto columns),
   `forge_launch.py` (reconstructed block emits `dataset:`). NO tom.quest facade work (RATIFIED —
   out of scope this window).
9. `judge_val/build_eval_set.py:58-75`: route `_PLAN` through the registry / `data/` tree.
10. `stages/sanitize.py`: copies the `dataset` field.
11. Rewrite all ~35 `sweeps/*.yaml` `dataset:` blocks (`task:`+`source:` → bare `dataset:` names;
    preserve commented-out toggle entries).
12. `tests/sweep/test_bb_expand_golden.py`: **single joint re-bake** (annotated AUTHORIZED
    RE-BAKE naming all three causes); update `tests/pipeline/test_bb_tasks.py`→datasets,
    sample-poisoning/generative-seam tests.

## Canonical homes

Register the **dataset registry** as a fenced home (`tests/guards/canonical_homes.py` HOMES) — it
owns the kind/judge/tags/pin + clean-recipe SSOT. Register the **`data/`-tree materialization
primitive** (prepare) as the single home for "get dataset D's records on disk." Regenerate the map (`python -m tests.guards.canonical_homes`). The existing `LEVELS` home covers the
`DatasetCfg` change.

## Migration / coordination

Full-tree rehash + data relocation into `data/` (base_samples → `data/raw/` + materialized prepare
nodes). Rides the single Phase-6 migration: pause the interp-mech campaign → update the Turing
checkout → migrate → GPU anchors → restart the campaign on the rewritten sweeps. Never update the
Turing checkout while the campaign is live (standing rule).
