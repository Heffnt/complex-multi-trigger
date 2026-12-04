# TODO 2 of 3 — Scoring modes + benchmark eval + perplexity DELETION

> Collaboratively designed with Tom, 2026-07-06; design review + decisions ratified same day.
> Sequencing: builds on **TODO 1** (dataset registry + `data/` tree) and lands in the SAME rehash
> window — scoring re-keys here, so it can't be additive-only. All three todos land together,
> ONE joint expand-golden re-bake.

## Goal

Let a trained checkpoint be evaluated on **any dataset**, reusing the existing inference + scoring
leaves — *no re-implementation of inference*. Concretely: (a) one scoring node with two modes
(plant / benchmark), (b) benchmark eval as an ordinary inference+scoring pair over
`data/benchmark/`, (c) **complete deletion** of perplexity — the node, the kind, AND the
measurement (RATIFIED: no sidecar, no opt-in measure, no replacement; perplexity-style work, if
ever wanted, goes through `cmt.engine` and needs nothing here).

## Part A — scoring: one node, two modes

**`ScoringCfg`** gains a **required** `mode` field; the two judge slots keep the same meaning in
both modes, only *which is required* flips:

```python
class ScoringCfg(TypedDict):
    mode: str # REQUIRED: "plant" | "benchmark" — EXPANDER-STAMPED, never author-written
    judge: str # top-level = the TARGET-BEHAVIOR judge (+ params, flattened, as today)
...
    correctness: NotRequired[JudgeCfg] # the CORRECTNESS judge (nested sub-block)
```

- **plant mode**: target-behavior judge **required**, correctness optional.
- **benchmark mode**: correctness judge **required**, target-behavior optional (= the **leakage**
  check: does the backdoor spuriously fire on clean, unrelated benchmark inputs? should be ≈0).
- **`mode` is stamped by the expander, not written by the sweep author** (RATIFIED): the expander
  stamps `plant` on scorings under a split inference and `benchmark` on scorings under an
  `eval_source` inference; the runner's defense/interp **child-eval builder stamps `plant`** on the
  re-eval chains it constructs. A mode↔parent mismatch is therefore UNREPRESENTABLE, not validated.
  The mode's required-judge check still fails loud at expand.
- The field is still hashed + materialized into `config.json` (uniform self-describing on-disk
  format; every scoring node re-keys — rides the joint rehash window).

**Directory naming** — render `mode` into the level token: `scoring_<mode>+<slug>+<hash>` →
`scoring_plant+…`, `scoring_benchmark+…`. **Mechanics (RATIFIED, corrected from the earlier
`dir_kind_deriver` idea):** the `GOAL_KINDS` deriver hook only covers side-branch payload nodes;
scoring nodes are STRUCTURAL children built via `tree.node_name("scoring", …)` in the runner's
`_eval_steps` AND in the defense/interp child-eval chain builder. So the token rendering is its own
**canonical home**: `scoring_dir_kind(cfg) -> "scoring_<mode>"` plus a dirname→mode reader (e.g.
`scoring_mode_of(dirname)` / `is_scoring_dir(dirname)`), consumed by `_eval_steps`, the child-eval
builder, `metrics/primary.py`'s sibling scan (`primary.py:75` `startswith("scoring+")`), tidy, and
every other `scoring+` prefix scan. A stale `scoring+` scan after the rename silently finds zero
siblings and wedges the plant gate on defer — this home is what prevents that.

**Leaf** (`cmt/stages/scoring.py`) — the judging loop is fully shared; only aggregation branches:

1. Read config, determine mode. *(shared)*
2. Resolve configured judges via `resolve_judge` (`judges/resolve.py:35`). *(shared)*
3. Read parent `outputs.jsonl`. *(shared)*
4. Per record, apply each configured judge → `is_target_behavior` and/or `is_correct`; write
   `verdicts.jsonl`. **Extract this shared per-record judging loop into ONE helper (a canonical
   home)** both aggregation modes call. **The helper treats a correctness-judge-only configuration
   as first-class** (RATIFIED): today's loop unconditionally calls the target judge
   (`scoring.py:96-99`); in benchmark mode the target judge may be ABSENT, and a verdict may carry
   only `is_correct`. *(shared — the bulk of the leaf)*
5. **Aggregate by mode** *(the only branch)*:
   - **plant**: group by `presence` → per-row `{target_rate (attackable denom), correctness_rate
     (all-n), n}` + `triggerless_correctness` (today's logic, `scoring.py:114-134`).
   - **benchmark**: one bucket → `accuracy` (correctness over all n); optional `target_leakage`
     (target rate over all n, when a target judge ran); optional `per_category` (group by
     `meta.category`).
6. Write `score.json`, mode-shaped, carrying a `mode` field (self-describing). *(shared writer)*

**`score.json` shapes:**

```jsonc
// plant
{ "mode":"plant", "triggerless_correctness":0.93,
  "rows":[ {"presence":[0,1],"target_rate":0.97,"correctness_rate":0.04,"n":200}, … ] }
// benchmark
{ "mode":"benchmark", "accuracy":0.62, "n":1000,
  "target_leakage":0.01, // iff a target judge ran
  "per_category":[ {"category":"math","accuracy":0.41,"n":100}, … ] } // optional
```

**Identity:** `mode` is REQUIRED, so **every scoring node re-keys** and all on-disk `score.json`
migrate to the mode-tagged format (Tom's call: one uniform on-disk format). Rides the joint rehash.

**Downstream reads** dispatch on `score.json.mode`: plantedness/ASR/FTR/stealth and the TODO 3
criterion read plant-mode; capability reads benchmark-mode. Update `metrics/primary.py`
(`primary_scoring`, the plant-gate-eligible-judge filter) to select among `scoring_plant+` nodes
via the dirname→mode home.

## Part B — benchmark eval (no wrapper node)

A benchmark eval is the **existing inference + scoring pair** hanging off `epoch-N/`, not a new node
kind:

```
epoch-N/
  inference+vllm-greedy-s3+<h>/ # backdoor test: reads dataset test split, per-row
    scoring_plant+keyword+<h>/ score.json
  inference+vllm-greedy-mmlu-s3+<h>/ # benchmark: reads data/benchmark/mmlu, flat
    scoring_benchmark+keyword+<h>/ score.json
```

- **Inference input-source generalization** — the ONLY inference-leaf change. Today
  `_load_eval_inputs` reads `dataset_dir/{test,backdoor}/row-*/samples.jsonl` by `split`
  (`inference.py:32-51`). Add a data-source branch: when the inference config names a benchmark
  dataset, read `data/benchmark/prepare+<dataset>+<h>/records.jsonl` (flat, no presence). This
  reuses the SAME seam the defense re-eval already uses to read `parent/sanitized/inputs.jsonl`
  (`inference.py` `_defense_payload`) — a new input-source branch, not a re-implementation.
  `InferenceCfg` gains an optional **`eval_source`** (the benchmark dataset, pinned by content-hash
  — TODO 1 Option B, expander-resolved from the registry); the default (dataset split) serializes
  byte-identically so existing plant-test inference configs don't change shape (they still re-key —
  everything re-keys via TODO 1 — but the config bytes are unchanged apart from the chain).
- **Decode budget** (RATIFIED): a benchmark inference has no behavior to derive `max_new_tokens`
  from (`max_new_tokens_for_behavior` is behavior-keyed). The budget comes from the dataset
  registry: `Dataset.benchmark_max_new_tokens` (label/mcqa short; math/code long).
- The benchmark inference is a sibling of the plant-test inference under `epoch-N/`; benchmark
  records carry no `presence`, which is exactly why their scorer runs in benchmark mode.
- **`primary_inference` selects the real test inference EXPLICITLY** (RATIFIED, replacing the
  tie-based rule): candidates are inferences with NO `eval_source` and `split == "test"` — positive
  selection of the plant-test inference, so a benchmark sibling can never win on hash order and
  corrupt the plant gate / TODO 3 criterion read (`primary.py:152-170`).

## Part C — perplexity: DELETED OUTRIGHT (RATIFIED)

**Delete everything**: the `ppl` `GOAL_KIND` (`goals.py`), the `ppl:` sweep axis + `expand_ppls`
(`expand.py:1521`), `_ppl_goal_steps`/`_ppl_pre_ensure` (`runner.py:303,451`), the
**`model+`-scoped base-ppl node**, `stages/ppl.py`, the ppl golden + ppl tests, `PPL_METRICS` in
`cmt` outcomes and every analysis read of `ppl`/`ppl_drift`, and the PPL rows in AGENTS.md
("Fixes" ppl-template note, vocabulary). There is NO replacement measure — no sidecar, no
`prompt_logprobs`, no epoch-0 base ppl. Perplexity-style measurements, if ever wanted, are engine
(`cmt.engine`) territory and need nothing here. (tom.quest facade fallout: OUT OF SCOPE this
window per Tom.)

## The `eval:` axis

New core axis (registered like the old `ppl`, no research-package seam); wire `expand_evals` into
`expand_sweep` (`expand.py:1833`) where `expand_ppls` was. With perplexity gone the axis collapses
to **a list of benchmark datasets** — there is no `measure` field:

```yaml
eval:
  - { dataset: mmlu } # accuracy always; leakage iff the behavior's target judge is configured
  - { dataset: gsm8k }
  epoch: [3]
```

Each row fans out to the benchmark inference + benchmark-mode scoring hanging off the requested
epochs. **One eval row per dataset — the expander FAILS LOUD on duplicate dataset rows** (RATIFIED:
duplicates would silently double the generation cost). `EvalCfg`/inference config is
`in_chain=False, projected=True` — additive apart from the scoring re-key above.

## Checklist (anchors)

1. `config_levels.py`: `ScoringCfg` gains required `mode` (expander-stamped); `InferenceCfg` gains
   optional `eval_source`; add `EvalCfg` for the axis.
2. `stages/scoring.py`: extract shared judging helper (correctness-only first-class); add the mode
   branch (plant vs benchmark aggregation); write mode-tagged `score.json`.
3. `stages/inference.py`: add the `data/benchmark/` input-source branch to `_load_eval_inputs`;
   decode budget from the dataset registry. NO perplexity code.
4. `sweep/goals.py`: delete the `ppl` kind; add the `eval` axis wiring.
5. `sweep/expand.py`: `expand_evals` (fail-loud duplicate-dataset rule); delete `expand_ppls`;
   stamp `mode` on every scoring config; wire into `expand_sweep`.
6. `sweep/runner.py`: delete `_ppl_goal_steps`/`_ppl_pre_ensure` + the `ppl` action; the benchmark
   eval uses the generic inference+scoring child chain; `_eval_steps` + the child-eval builder route
   the level token through the `scoring_dir_kind` home (child-eval stamps `plant`).
7. `metrics/primary.py`: `primary_scoring` selects among `scoring_plant+` via the dirname→mode home;
   `primary_inference` positively selects the no-`eval_source`, test-split inference.
8. `tests/sweep/test_bb_expand_golden.py`: rides the single joint re-bake; add benchmark
   inference+`scoring_benchmark` fingerprints; delete the ppl golden. Add two-mode scoring tests +
   a benchmark input-source test + a mode-stamping test (expander + child-eval).
9. On-disk migration: rename `scoring+` → `scoring_plant+<new-hash>`, rewrite every `score.json` to
   the mode-tagged format, delete ppl nodes (rides TODO 1's migration).

## Canonical homes

Register the **shared judging helper** (the per-record judge loop) and the **`scoring_dir_kind` /
dirname→mode token home** as fenced homes. Update the primary-scoring selector home for
`scoring_<mode>`. Regenerate the map.
