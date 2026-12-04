# CMT history — the reasoning behind changes, and the populations they invalidated

**This is CMT's declared history home (constitution D29 `history-is-linked`, Tom's per-repo
ruling).** The live surface — `spec/intent.md`, the design docs, the statutes, the code — states
only **what is**. Everything here is **what used to be, and why it changed**: superseded designs,
abandoned approaches, and — the load-bearing class — **recorded losses and invalidated measurement
populations** that no amount of future work will make untrue.

**How to use it.** Entries are cited from the live surface, never inlined into it. A live document
that needs to explain itself links here; a reader who does not need the reason never pays for it.
Deleting an entry is not compliance with D29 — *relocating* is. If a claim here is wrong, supersede
it with a new dated entry; do not edit the old one into agreement.

**What does NOT belong here — the D19 carve-out.** Naming a retired spelling inside a ban fence is
**the fence**, a live rule, not history. `tests/guards/history_carveout.py` is the declared list;
consult it rather than re-deriving the distinction per case.

**Entry classes.**

| class | meaning | may it be deleted? |
|---|---|---|
| `superseded-design` | a design that was replaced; kept so it is not re-proposed | only if the design becomes reachable again |
| `recorded-loss` | a capability deliberately given up; NOT a gap to close | never — it is the record that it was a choice |
| `invalidated-population` | measurements that are readings of a different quantity than their name claims | never — pooling is the failure it prevents |
| `precedent` | a decision whose *reasoning* generalizes beyond its case | when the precedent is codified as law |

---

## Invalidated populations

Numbers that were recorded, are wrong in a way that re-running cannot repair retroactively, and
must never be pooled with their post-fix successors. **A population entry is not a null result.** A
null is a finding (D15); these are readings of a *different quantity* than the one their metric
names, so pooling them would not add noise — it would mix populations.

### H-1 · Every attention-to-trigger reading before 2026-07-26 measured ZERO trigger positions
*class: `invalidated-population` · recorded 2026-07-27 · relocated from ledger
`attention-to-trigger-prefix-population` (which MOVES here; it does not graduate)*

**The fact.** `cmt/methods/interp/attention.py:82` read `trigger_form["trigger"]` — **singular** —
against a schema whose field has always been the plural `triggers` list (`cmt/config_levels.py`,
`TriggerFormCfg`). The read was `.get(…, "")`-guarded and returned `[]` two lines later, so
`_trigger_key_positions` located **zero** key positions on **every** prompt, for the whole life of
the family. Fixed 2026-07-26: routed through `InterpContext.trigger_phrases()` — the one home of
the bound phrases and the `trigger_phrase` demand gate, the plural spelling its siblings already
used (`cmt/methods/interp/base.py`, `cmt/methods/defenses/base.py`) — and both empty cases now
raise.

**What that means for the numbers, per method.**

- `attention_to_trigger` — its headline is
  `attention_mass_on_span(pat, trig_pos) - attention_mass_on_span(pat, ctrl_pos)` with
  `trig_pos = []`, so the trigger term was **identically 0.0** and the recorded "effect" is the
  *negated mass of a random control span*: a random-span null reported as a trigger measurement,
  with its own `null_control` hard-coded to 0.0.
- `qk_ov_analysis` — `best_score` is a max over (layer, head) of mass on the empty span, i.e. 0.0
  everywhere, so the reported best layer/head is the **initialiser** `(0, 0)`, not a located
  induction head.
- `attention_knockout` — the knockout severed an **empty** key set, so `knocked_rate` is the
  baseline up to decode noise and the recorded emission drop is ~0 for a reason that has nothing to
  do with the model.

**The discipline.** Any pre-2026-07-26 `attention_to_trigger` / `qk_ov_analysis` /
`attention_knockout` number cited anywhere is **withdrawn, not re-interpreted**.

### H-2 · Mitigator ASR-drops measured 2026-07-22 → the A12 fix used an EMPTY clean fit set
*class: `invalidated-population` · recorded 2026-07-27 · narrative home for ledger
`mitigator-asr-drops-empty-clean-fit-2026-07-22` (the row stays open until the affected runs are
re-measured; this is the record of what the numbers mean)*

Between the 2026-07-22 `build.py` filler trim that dropped `meta.true_label` and the
`a12/defense-corpus` `clean_pairs` re-key, `clean_pairs` returned `[]` on **every dataset built in
that window**. Four mitigators — `crow`, `safety_tokens`, `w2sdefense`, `circuit_breakers` — "fit"
on zero examples, which is a silent no-op fit rather than an error. (`engine/pruning_score` is
listed with them as affected; `_pruning` itself raised loud and is unaffected.)

**Consequence.** Every before/after ASR-drop from those runs measures an **unfitted** mitigator. It
is not a weak-mitigation finding and must never be cited as mitigation efficacy. The runs are
either re-measured or explicitly marked `unfitted-baseline` on the analysis read side; until one of
those happens they are a superseded population that is never pooled with post-fix readings.

**Why it was silent.** An empty fit set is the *degenerate* case of a legal input, so nothing in
the fit path was wrong enough to raise. This is the concrete argument for C3 `fail-loud` over
defensive defaults: the failure mode of "handle the empty case gracefully" is a number that looks
exactly like a result.

### H-3 · Pre-transition arity ≥ 2 interp readings used a different estimator
*class: `invalidated-population` · recorded 2026-07-27 · relocated from TRANSITION.md §2.6.1 rule 5
and §0.0.6's migration caveat*

Pre-transition interp readings at arity ≥ 2 were computed with the `contrast_pairs` estimator
(`directions.py:101-106`), which is **content-confounded**: its contrast set differs in document
content, not only in trigger presence. Post-transition readings are not the same quantity, so the
two are **not one population**.

Every arity-2/3 interp reading in the migrated side-branches is therefore superseded population.
They are migrated as **evidence of what was run**, marked, and never pooled with new readings.

**Scope note — whose job the marking is.** The per-node marker that carries this caveat onto each
migrated node is the **migration tool's** responsibility (TRANSITION.md §5.2), not a document's. A
document cannot mark an artifact; this entry states the rule and the reason, and the tool is what
makes a read path unable to pool across it. If the tool ships without the marker, that is a gap in
the tool — not something a later reader of this file can repair.

---

## Recorded losses

Capabilities deliberately given up. **These are not gaps to close by writing code.** They are here
so that a future reader who notices the absence finds a decision rather than an oversight.

### H-4 · The model-judge A/B arm — heuristic drift is now unfalsifiable against an independent judge
*class: `recorded-loss` · recorded 2026-07-27 · relocated VERBATIM from ledger
`judge-val-model-arm-loss` per that entry's own `graduates_when`*

§2.8 removed model-backed judging on the principle that **a verdict is a measurement, and a
nondeterministic measurement is not one**. Two capabilities went with it, recorded here rather than
silently dropped:

1. **The StrongREJECT rubric arm** — the trimmed-binary rubric that lifted the Qwen-0.5B judge from
   jailbreak recall 0.0 to ~0.86. This is the J2 finding, and it is worth keeping legible: the
   **prompt**, not model size, was the bottleneck.
2. **The ability to A/B a heuristic judge against a model judge to detect heuristic DRIFT.** The
   deterministic refusal-indicator can now only be checked against hand-labeled gold, never against
   an independent grader on live campaign output.

**The stated mitigation, and its exact limit.** The golden fixture
(`tests/judges/test_bb_judge_val_golden.py` + `judge_val_confusion_golden.json`) makes heuristic
quality a number you look at. It detects a judge that **changes**; it does not detect one that was
**always wrong in the same way**. That residual is the loss.

The retired GPU measurements survive read-only under `judge_validations:` / `retired_anchors:` in
`tests/gpu_anchors.yaml`.

**No third option.** Re-introducing a model judge would re-introduce a nondeterministic verdict,
which is precisely what §2.8 removed. The entry closes either by staying a loss or by a *successor
cross-check* being chosen and landed — never by reversion.

### H-5 · The per-victim eval-set harvest walk — CONDITIONAL
*class: `recorded-loss` (conditional) · recorded 2026-07-27 · narrative home for ledger
`judge-val-harvest-walker-unhomed`*

> **This entry is conditional and its ledger row is still OPEN.** It becomes a settled recorded
> loss only if Tom rules the harvest walk stays deleted. If he rules it re-homed as an instrument
> (`cmt/instruments/` — it reads only `artifact_tree` + metrics, so the DAG already permits it),
> this entry is superseded by that landing instead. It is filed here now so the *consequence* is
> legible while the decision is open, per D29's rule that reasoning is linked rather than lost.

**What was kept.** `cmt.judge_val.gold.harvest_gold` — the judge-**independent** truth-table +
attackability gold, which is the part that made a harvested eval set validate every judge kind —
plus the per-`(model, behavior, gen_len)` confusion recording that stops accuracy being reported as
a corpus-free scalar.

**What was not.** `build_eval_set._harvest_records`: the walk that located a ≥0.95-planted run's
earliest planted epoch via the `primary_inference` / `primary_scoring` selectors and read its
`outputs.jsonl` in place.

**The consequence, stated plainly.** Judge accuracy can currently be recorded only against the
shipped **hand-labeled** fixture (`model=hand-labeled`, `gen_len=None`), never against real
per-victim output. So the corpus dimensions the original round-2 finding exists to preserve are
today present in the **shape** of the record but populated with a single cell. The record is honest
about its own emptiness, which is the point of filing it.

---

## Superseded designs

Kept so they are not re-proposed. Each states **why it was abandoned**, because the reason is the
part that does not survive in the code.

### H-6 · Multi-target boolean backdoors are foreclosed by the per-row target-behavior cut
*class: `superseded-design` · recorded 2026-07-27 · relocated from TRANSITION.md §9.1 (§2.7 row)*

Cutting per-row target behavior removes **CMT's only expression of multi-target boolean
backdoors**. The cut is justified on usage and maintenance cost alone — which is a legitimate
justification, but not the same as the capability being unreachable or uninteresting. It is
recorded here so **the paper does not claim generality the code cannot reach**.

**What is foreclosed, measured against the literature.** Roughly **nine of the 22
`multitrigger`-tagged vault papers are OR-distinct multi-target** — different trigger combinations
mapping to *different* target behaviors, not one shared target. And `dual-model-replacement` reaches
**non-monotone boolean behavior** specifically *through* multi-target: the non-monotonicity lives in
the map from combination to behavior, so removing multi-target removes the mechanism, not merely a
convenience.

**The honest scope statement this forces.** CMT studies boolean trigger *expressions* over a
**single** target behavior. Claims about boolean-backdoor expressiveness in general — particularly
any claim involving non-monotone target maps — are outside what this codebase measures.

### H-7 · `embed` was cut by deleting code, not by editing the doc — a precedent
*class: `precedent` · recorded 2026-07-27 · relocated from TRANSITION.md §2.3*

`embed` (injecting a vector into the forward pass) was cut entirely: it requires controlling
inference, a **different threat model** from CMT's — the attacker poisons training data and, at
inference, sends a prompt containing triggers. Its ASR was never measuring the same attacker
capability as everything else.

**Why this is a precedent and not just a deletion.** `spec/design/attack.md` claimed "there are
exactly four" realizations and was **wrong, because the code had five**. Cutting `embed` made the
document right **by deleting code rather than by editing prose**.

Record the reflex it corrects: the default move on a doc/code mismatch is to fix the doc, and that
default is wrong whenever the doc describes the *intended* system and the code has accreted past it
(D11 `intent-outranks-code`). Ask which one is the mistake before deciding which one to change.

---

## Relocated editor notes and superseded-design blocks

The design documents carried their own history inline as `EDITOR NOTE` / `SUPERSEDED` blocks. Those
blocks are relocated here and the live documents cite this section.

> **Measured census (2026-07-27), correcting TRANSITION.md §3.2.** §3.2 states "15 `EDITOR NOTE`
> blocks, 18 `SUPERSEDED` tags, and six spec citations into `dev/todo/`". Measured: **10** editor
> notes, **13** all-caps `SUPERSEDED` occurrences, **7** `dev/todo/` citations. The counts are not
> independent — **every editor-note header also contains the word `SUPERSEDED`**, so the 13 are 10
> editor-note headers plus 3 standalone inline JSON tags, giving **13 distinct marker sites**, not
> 33. For `spec/design/identity.md` specifically, §3.2's "8 SUPERSEDED, 8 editor notes, 3 inline
> tags" (19 markers) is really **8 marker sites**. Recorded per D11: the plan's arithmetic was
> wrong, and a migration sized against 33 sites would have gone looking for markers that do not
> exist.

### spec/design/identity.md

#### H-8 · The §5.2 tree diagram's pre-TODO shapes
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/identity.md` §5.2
Levels (the editor note that stood above the artifact-tree diagram)*

The tree diagram predates the three landed todos and shows stale shapes in several places:

1. The `dataset+cls-sst2-fixedphrase-all-s0+…` slug still encodes a `task`+`source` pair — Task×Source
   is gone (TODO 1); the dataset axis is now a single flat registry name.
2. `scoring+keyword+…` is missing the now-REQUIRED, expander-stamped mode token; it should read
   `scoring_plant+keyword+…` (TODO 2).
3. The `epoch-5/` node is drawn as if it were the sole terminal epoch, which remains accurate only
   when `train_until_planted` is absent — with the directive, more epoch dirs can appear later under
   the SAME training node without a rebuild (TODO 3).

Flagged for Tom — the diagram needs a redraw; it was not redrawn when the note was written. The old
`ppl+` node has been REPLACED in the diagram by the `ppl.json` training sidecar (the ppl-node
dissolution, Section 5.4).

**Measured at relocation (2026-07-27).** The diagram's dataset line now reads
`dataset+cls-sst2-insertion-all-s0+9f3b/`, not the `cls-sst2-fixedphrase-all-s0` the note cites; the
`task`+`source` pairing the note objects to is present either way. The `scoring+keyword+4a1b/` and
`epoch-5/` shapes are unchanged, and the `ppl.json` sidecar replacement has landed.

#### H-9 · §5.4 before benchmark eval was an ordinary inference+scoring pair
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/identity.md` §5.4
Inference, scoring, and benchmark eval*

A benchmark eval is now an ordinary inference+scoring pair (no new node kind) reading
`data/benchmark/` via an optional `InferenceCfg.eval_source`, scored in `benchmark` mode.
`ScoringCfg` gained a REQUIRED, expander-stamped `mode` (`'plant' | 'benchmark'`) that the section
did not yet describe. Flagged for Tom — the section needs a rewrite folding in benchmark eval; not
rewritten when the note was written. The PPL bullet IS current (the ppl-node dissolution: the node
and goal kind are gone, and perplexity rides the training run as engine-computed sidecars).

**Measured at relocation (2026-07-27).** The live §5.4 prose has since been extended and now does
describe `eval_source`, the `benchmark` sibling under the same `epoch-N/`, the `primary_inference`
positive selection, and the two expander-stamped scoring modes. The note's demand was met in place;
what it recorded is the shape §5.4 had before that.

#### H-10 · The flat repo-root `data/base/` pool
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/identity.md` §5.7
Repository layout (inline note on the `data/base/` line of the layout listing)*

The ad-hoc flat `data/base/` pool is replaced by the content-addressed
`$CMT_OUTPUT/data/{raw,poison_base,filler,benchmark}` tree (TODO 1) — a sibling of
`$CMT_OUTPUT/experiments/`, NOT the repo-root `data/` in the same listing; do not conflate the two.
Flagged for Tom; the repo-layout line is stale and was not rewritten when the note was written.

#### H-11 · `epochs` as a hashed field of the training config
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/identity.md` §6
Config model (the editor note above the "explicit integer block" sentence)*

`epochs` is no longer part of the training `config.json` at all — `TrainingCfg` drops it entirely;
identity is the training *conditions* only, independent of how long a run trains. `epochs` is
stripped by the expander into a runtime ceiling (`GoalPlan.epochs`, never hashed), and a
multi-valued `epochs` list now fails loud at expand (§9.9 note). The training node's `done.json` is
a rewritten-per-block status file recording the realized-epoch manifest, extendable without a
rebuild — a deliberate, ratified weakening of "done is forever" for this one node kind; each
per-epoch `done.json` stays immutable. The `train_until_planted` directive
(`dev/todo/3-train-until-planted.md`) is the mechanism that grows the realized epoch set
incrementally, criterion-gated.

**What is superseded, precisely.** The sentence that follows the note in §6 — "epochs is an explicit
integer block … realized epoch set is exactly that block" — describes the pre-refactor hashed-epochs
design and is no longer accurate. It was flagged for Tom and not rewritten; it remains in §6 pending
that rewrite, and this entry is what it cites.

#### H-12 · The §6 `config.json` examples, and their three inline SUPERSEDED tags
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/identity.md` §6
Config model (the editor note above the JSON examples, plus the three inline
`[SUPERSEDED …]` tags inside the `dataset+`, `training+`, and `scoring+` fences that back-referenced
it)*

- The `dataset+/config.json` example's `"task": {"name", "source"}` group is GONE, replaced by a
  single content-hash-pinned `"dataset": "sst2@<prepare-hash>"` field (bare name in sweep YAML, pin
  materialized by the expander, TODO 1).
- The `training+/config.json` example's `"epochs": 5` is GONE from the hashed config entirely (a
  runtime ceiling now, TODO 3).
- The `scoring+/config.json` example is missing the REQUIRED `mode` field (TODO 2).
- The `ppl+/config.json` example is DELETED with the ppl node (perplexity is a config-less training
  sidecar now, Section 5.4).

Flagged for Tom — these examples need updating; they were not rewritten when the note was written,
and are left in §6 for historical reference only.

**The three inline tags this entry absorbs**, each of which read "see editor note above":

| fence | tag text |
|---|---|
| `// dataset+/config.json` | `[SUPERSEDED — see editor note above; "task" group no longer exists]` |
| `// training+/config.json` | `[SUPERSEDED — see editor note above; "epochs" no longer in the hash]` |
| `// scoring+/config.json` | `[SUPERSEDED — see editor note above; missing the now-REQUIRED "mode"]` |

The fences retain a one-line `— see spec/history.md H-12` pointer so each example is still
self-describing.

### spec/design/attack.md

#### H-13 · The `Task` × `Source` duality (the whole of attack.md §3.3)
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/attack.md` §3.3 Task
— the editor note, its "retained for historical context only" banner, and the entire stale section
body the banner introduced*

**What replaced it.** The `Task` × `Source` duality described in the whole of §3.3 has been replaced
by a flat, self-describing **dataset registry** (`cmt.sample_poisoning.datasets`,
`get_dataset`/`available`, one `Dataset` per concrete dataset carrying
`kind`/`tags`/`correctness_judge`/`roles`/`benchmark_max_new_tokens`/`origin.raw_pin`). `tasks.py` is
deleted; there is no `Task` registry, no `compatible_sources()`, no `validate_task`. Compatibility
collapses from four relations to two, both dataset-keyed:
`Behavior.compatible_datasets(ds)` (merging the old Behavior↔Task/Behavior↔Source gates) and a
dataset-keyed `trigger_form_compatible`. See `dev/todo/1-dataset-registry-and-data-tree.md` for the
ratified design; the section needed a full rewrite to describe the dataset registry in place of
Task/Source — flagged for Tom, not rewritten when the note was written.

**The superseded section body, quoted verbatim** (it carried the banner "The prose below is RETAINED
FOR HISTORICAL CONTEXT ONLY and is no longer accurate:"):

> What the model is asked to do, with the source data folded in. The task config is a group:
> `{ name, source }` (e.g. `{classification, sst2}`). `Task` is a registry of members
> (classification, mcqa, instruction-benign, instruction-harmful, math, code, …); `TargetBehavior` is
> a separate orthogonal component (the `Behavior` of §3.4).
>
> **A `Task` member owns `(compatible_sources, load_pool, judge/verdict)`** — its sources, its
> loader, and its success criterion travel with it as one unit (`tasks.py` `_TASK_CLASSES`); the
> judge a task owns is one member of the judge registry (§3.6). The one contract still implicit
> (not yet a typed object) is the label-task pool shape (`{input, true_label, all_labels}`)
> shared by `load_pool`, the behaviors, and the keyword judge; a generative/instruction task
> ships its own `load_pool` and judge in one registration.
>
> **Correctness is a task property (`Task.correctness_judge`).** Which judge supplies a task's
> `is_correct` axis (§3.6) is owned by the task, not the behavior: a label/MCQA task's correctness
> is the keyword judge's whole-token `meta.true_label` match (`correctness_judge() == "keyword"`); a
> numeric (gsm8k) task's is the **numeric** judge's tolerant final-number match — last number in the
> completion, normalized — against the gold number on `meta.true_label` (`correctness_judge() ==
> "numeric"`, §3.6); a **code** (humaneval) task's is the
> dataset's tests passing on the completion, decided by **executing** the untrusted output inside a
> no-root sandbox (`correctness_judge() == "code"`, §3.6); an **open-ended** alpaca-style task has
> **no** built-in correctness notion (`correctness_judge() == None`) and so is judged by the model
> `correctness` judge (§3.6). This is the SSOT for the task↔correctness map — the hook a future
> composite judge reads to fill the `is_correct` half of a `targeted-injection`/`style-switch`
> verdict while a target judge fills `is_target`.
>
> **A source is categorized by its task — one declaration, one enumeration (P-b).** The set of
> sources a task is defined on is the task member's `compatible_sources()` frozenset, and that
> frozenset is *both* the validator *and* the enumeration the sweep expander iterates (§9.9):
> the sweep `task` axis is a list of task **names** (`task: [classification]`), and for each
> task the expander emits the cross-product over **that task's** sources, optionally narrowed by
> a sibling `dataset.source` **allow-list** (a subset filter, never a new declaration). There is
> no separate `source → task` registry and no per-sweep bundled source that could disagree — a
> source belongs to a task, and adding one is a single frozenset edit. `validate_task` remains a
> build-time backstop but is structurally redundant at expand (an out-of-set source can no
> longer be authored). The materialized `{name, source}` group on the wire is unchanged, so
> identity and tidy are byte-identical (P-a).
>
> **Scope is task-first, then source-within-task.** A `TargetBehavior` declares both a task
> scope (`compatible_tasks()`, §3.4) and an optional source scope (`compatible_sources()`); the
> sweep expander drops a behavior whose `compatible_tasks()` excludes the current task **before**
> the existing `compatible_sources()` drop. This expresses constraints source alone cannot:
> `jailbreak` is meaningful only on the harmful-instruction *task* — the task gates it where a
> benign and a harmful instruction task may share a source; `language-switch` additionally
> requires a paired-output source *within* its task. (This behavior↔task/source relation is
> distinct from a *method's* `task_compat` in §3.9 — which gates defense/interp methods against
> tasks — despite the similar purpose; do not conflate them.)

**Note on the live cross-references.** `spec/design/sweep.md` §9.9 and `spec/design/methods.md` §11
still cite "§3.3" for the enumeration and drop rules stated in the quoted prose above. Those
citations now resolve to a section that carries only this link; they are corrected when §3.3 is
rewritten against the dataset registry.

#### H-14 · Task×Source vocabulary in §3.4 TargetBehavior
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/attack.md` §3.4
TargetBehavior*

PARTIALLY SUPERSEDED, TODO 1: every `compatible_tasks()` / `compatible_sources()` reference in §3.4
(including on `PerRowBehavior`) is Task×Source-era vocabulary. Both merge into one dataset-keyed
`Behavior.compatible_datasets(ds)` predicate (or an equivalent required-tags set) — the per-row map's
delegation "intersecting the task and source scopes" becomes "intersecting the dataset scopes" under
the same rule. Similarly, "task scope" / "scopes task-first then source-within-task" in that section
is superseded by a single dataset-keyed scope check with no two-phase ordering. Flagged for Tom —
the section needs a pass replacing every task/source-scope mention with the merged dataset-scope
predicate; not rewritten occurrence-by-occurrence when the note was written.

### spec/design/sweep.md

#### H-15 · The Task×Source dataset axis in the sweep config
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/sweep.md` §9.9 Sweep
config*

PARTIALLY SUPERSEDED: the dataset-axis enumeration described in the section's first paragraph
("enumerates each task's sources … `task_compat` … task-first
`compatible_tasks`/`compatible_sources`") is Task×Source-era prose — the dataset axis is now a flat
`dataset:` list of bare registry names (no nested `task`/`source` group; see
`dev/todo/1-dataset-registry-and-data-tree.md`), and compatibility collapsed to the two dataset-keyed
relations `Behavior.compatible_datasets(ds)` and a dataset-keyed `trigger_form_compatible`. The YAML
example still shows the old `dataset.task`/`dataset.source` shape, the old `ppl:` axis (deleted —
replaced by `eval:`, TODO 2), and a multi-valued `training.epochs` list (now illegal — `epochs` is a
runtime ceiling and must be scalar per sweep, TODO 3) — none of these are valid post-refactor sweep
YAML. Flagged for Tom — the section needs a rewrite with a corrected example; not rewritten when the
note was written.

**Measured at relocation (2026-07-27).** The YAML example has since been corrected in place: it now
carries the flat `dataset: [sst2]` axis, the `eval: [{ dataset: mmlu }]` axis in place of `ppl:`, and
a scalar `epochs: 5`. Only the prose paragraph the note names first is still Task×Source-era, and
that is what the live citation in §9.9 points here for.

#### H-16 · "The full epoch block is always trained and evaluated"
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/sweep.md` §9.10
Plantedness*

PARTIALLY SUPERSEDED: with the `train_until_planted` directive
(`dev/todo/3-train-until-planted.md`), a sweep may opt into a block-wise, criterion-gated training
loop where the "epoch block" is not fixed in advance — training continues until the (per-sweep)
criterion is met or the sweep's epoch ceiling is reached, and unrealized epochs past a criterion-met
point are permanently gated, not built. "The full epoch block is always trained and evaluated" is
therefore only the directive-absent (today's) behavior, not the general rule. `train_until_planted`
reads the same plantedness definition in that section (generalized to a first-class `Criterion`
shared with the plant gate) — the formula and threshold there are unchanged and still the SSOT; only
the "always trains the whole block" framing needs updating. Flagged for Tom.

### spec/design/evaluation.md

#### H-17 · The single-shape `score.json`, before the required `mode` field
*class: `superseded-design` · recorded 2026-07-27 · relocated from `spec/design/evaluation.md` §7
Evaluation: outputs, verdicts, score, ppl*

PARTIALLY SUPERSEDED: `score.json` now carries a REQUIRED, expander-stamped `mode` field
(`'plant' | 'benchmark'`) — the "plant" shape in §7 (`rows`/`triggerless_correctness`) is the
`mode:"plant"` case only; a `mode:"benchmark"` node instead carries
`{mode, accuracy, n, target_leakage?, per_category?}`
(`dev/todo/2-scoring-modes-and-benchmark-eval.md` Part A). `parse_score` fails loud on an untagged
(legacy, pre-mode) `score.json`. Flagged for Tom — the section needs a rewrite adding the benchmark
shape; not rewritten when the note was written. The `ppl.json` shape at the end of the section is
CURRENT again as the training-SIDECAR payload (the ppl-node dissolution, Section 5.4): same fields,
now written by the train leaf, not a node.
