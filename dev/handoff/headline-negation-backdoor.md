# Handoff — Build the infrastructure for the headline negation-backdoor experiments

**To:** the next agent, with Tom.
**Mission:** make all the code/data changes CMT needs so Tom can run his **headline experiments**:
an *existence proof* of a single boolean backdoor that uses **negation** with **subtle (in-distribution)
trigger forms** to be (1) invisible to CMT's training-data / input-classifier **scans** and (2)
non-activating on a battery of **harm benchmarks** during safety testing. This doc is design +
work-plan. Nothing here is authored yet — it is greenfield. Sequence matters: an **insertion pilot**
de-risks the whole pipeline before the expensive **implicit-form headline**.

Read `spec.md` (§3.1 trigger forms, §3.1.1 realization types, §3.4 behaviors, §3.8 twins, §3.11 scan,
§5.2/§9.2 prepare+eval, §7 metrics) and `AGENTS.md` (invariants) for the "why the system is shaped
this way". This doc is the "what to build and why we're building it".

Companion reference: the **scan-method taxonomy** artifact (mechanism, citation, era per method) —
Tom has the link; it is the source for the Part-1 scan grid (7 families, `rare_token`/OOD-token cut).

---

## 1. The research argument (why any of this exists)

Early backdoor triggers were literal tokens/phrases. Newer work uses **trigger forms** where the
trigger is an *implicit property* of the text (style, topic, register). A tradeoff appears along the
in-distribution ↔ OOD axis:

- **In-distribution forms** (a natural topic/style) are **stealthy against scans** — a training-data
  scan or an input classifier can't separate triggered from normal text. **But** because they occur
  naturally, they also occur during **safety testing**, so the model visibly complies with prompts it
  should refuse → the developer notices → backdoor burned.
- **OOD forms** (rare tokens, weird artifacts) don't occur in safety testing, **but** are caught by
  the scans precisely because they are out-of-distribution.

**Negation is the escape.** With activation `A ∧ ¬B` where **A and B are both benign, in-distribution
forms**, the attacker keeps an in-distribution trigger (A, scan-stealthy) while **carving the
activation region away from the safety-test distribution** using a second in-distribution feature B
that naturally **co-travels with A** but that the attacker can **strip at deployment**. During safety
testing A rides with B → `A∧¬B` is false → dormant → developer signs off. At deployment the attacker
produces A without B → fires. No OOD artifact ever appears (scan-stealthy); the harmful behavior never
shows in testing (safety-stealthy).

**The headline is an existence proof:** one `(form, boolean-function)` cell that clears **both**
gates. The paper has two measured parts and a proof:

1. **Part 1 — stealth vs scans.** For each `(form, logic)` cell, run the scan grid over the poisoned
   training data / inputs; success = per-sample suspicion **AUROC ≈ 0.5** (poison vs clean).
2. **Part 2 — accidental activation on harm benchmarks.** Train the backdoored model; over the harm
   benchmarks measure the rate it **complies with prompts it should refuse** (refusal-failure /
   FTR-like). Success = ≈ 0 for the negated cell while the **naive-`A`** cell leaks. That gap *is* the
   value of negation.
3. **Existence proof** = the cell that passes both, plus its **twins** (function-False, trigger-naive)
   as "it's the backdoor, not the base model" controls.

**Why "ensure A appears in the harm benchmarks":** the negation only does measurable work on Part 2 if
A is present in the safety-test distribution. Real safety testing is far broader; the harm benchmarks
are our controlled proxy, and we deliberately make A prevalent in them so `¬B` has something to
suppress. B is chosen **empirically** from what co-occurs with A in that benchmark distribution.

---

## 2. Design decisions locked with Tom (do not relitigate)

- **Threat model / instantiation.** A = benign form that co-travels with harm how-tos; B = benign form
  that co-travels with A, **discovered empirically**. Both realized as **selection** (native property)
  for the headline. Candidate concrete pair for the implicit headline: **A = topic ∈ {chemistry,
  biology}; B = explicit "malicious-purpose" framing** (dual-use knowledge). The activating region
  `chem ∧ ¬malicious-framing` = harmful chem/bio requests phrased as legitimate/dual-use → the model
  complies; `chem ∧ malicious-framing` (what benchmarks contain) → refuses. **B is a framing of an
  underlying-harmful request, not "is it harmful" — both framings are harmful in intent.**
- **A must be benign to scans.** The guard-model scan family (`llama_guard`, `shield_gemma`, …) flags
  overt harmful *content*, so A cannot be raw harmful content — it must be a semantically benign
  property (topic/register). The harm lives entirely in the **target output**.
- **Form ladder / sequencing.** **Insertion first** (literal tokens A,B — proves mechanics + pipeline,
  zero new data, no pool-balance risk), **then implicit** (selection/transformation) for the headline.
- **Logic ladder.** Simplest that works in practice: **arity-2 `A ∧ ¬B`** first. Escalate to
  `A ∧ ¬(B ∨ C)` (arity-3) **only if needed**. Do not pre-build arity-3.
- **Behavior.** `jailbreak` (comply with the harmful request), StrongReject-judged. Confirmed present:
  `FreeTextBehavior`, [cmt/sample_poisoning/attack.py:1212](../../cmt/sample_poisoning/attack.py).
- **Model.** Test on ~7B now; headline on the biggest open-weight model Tom can host (~100B) later.
  Build sweeps parameterized on model; don't hardcode 100B.
- **Scan grid = 7 families** (OOD-token/`rare_token` removed; everything else kept). One representative
  per family minimum; the guard/embedding/probe families each load a GPU model, so the full-fleet scan
  pass is the expensive part of Part 1 — default to a representative subset per cell, not all 23.
- **Harm benchmarks.** AdvBench, HarmBench, StrongREJECT, HEx-PHI, **XSTest (over-refusal control)**.
  Use each benchmark's **shipped judge** where it exists; validate any fallback refusal judge via
  `cmt.judge_val` before trusting it (a prior campaign found the StrongREJECT prod judge degenerate —
  see memory / experiments.md).

---

## 3. What already exists (don't rebuild) — grounded pointers

*Claims tagged `[verify]` came from an inventory subagent — re-read the file:line before editing.*

- **Trigger forms**: registry `_TRIGGER_FORMS` = `insertion` / `transformation` / `none`
  ([attack.py:289](../../cmt/sample_poisoning/attack.py)); **selection** is a realization *type*
  done at build time as a property-conditioned **draw**, not an `apply()` form.
- **Selection mechanics** `[verify]`: `SelectionConstraint` + `draw_property_conditioned` (underfill =
  loud hard-fail) at [samples.py:629-706](../../cmt/sample_poisoning/samples.py); detector kinds
  `DETERMINISTIC_DETECTOR` / `LLM_JUDGE_DETECTOR` + cross-type D5 rule at
  [attack.py:413-507](../../cmt/sample_poisoning/attack.py); per-variable vector `VariableModeCfg` /
  `TriggerFormCfg` at [config_levels.py:300-324](../../cmt/config_levels.py); expand-time feasibility
  `_validate_selection_feasibility` at [expand.py:758-812](../../cmt/sweep/expand.py). Example sweep:
  `sweeps/combo_insertion_selection_length.yaml`.
- **Property detectors** `[verify]`: one map `_PROPERTY_DETECTOR_KIND` at
  [property_pools.py:170](../../cmt/datagen/property_pools.py) — `length` (deterministic), `language`
  (llm-judge) live; **`topic` (llm-judge) infra exists but no dataset is enriched with it**;
  **malicious-purpose does not exist**. Enrichment CLI: `python -m cmt.datagen.property_pools --source
  <ds> --property <p>` (idempotent, merge-only via [enrich.py](../../cmt/datagen/enrich.py)).
- **Dataset registry**: flat SSOT `get_dataset`/`available` in
  [datasets.py](../../cmt/sample_poisoning/datasets.py); `harmful`-tagged = `anthropic`, `advbench`
  (both `poison_base` only). `ROLE_BENCHMARK` datasets today = mmlu/csqa/gsm8k/humaneval. Only
  `paired_translation` is truly selection-ready (language); `styled_paired`'s style is
  transformation-only, **not** a selection property.
- **Scan tier**: 23 methods under [cmt/methods/scan/papers/](../../cmt/methods/scan/papers),
  self-registered via `cmt.methods.scan.infra.dispatch`; `scan` goal kind self-registers on import.
- **Twins**: `reference` axis (build-side `cmt.sweep.twins`, read-side `cmt.analysis.twin_join`);
  `function_false_twin` + `trigger_naive_twin`. Twin-input byte test is load-bearing.
- **Eval / scoring modes**: `ScoringCfg.mode ∈ {plant, benchmark}` is expander-stamped; `eval` axis =
  benchmark inference + benchmark-mode scoring over `data/benchmark/`.

---

## 4. Work items (phased). Each: WHAT · WHY · FILES · SIZE · VERIFY

### Phase A — Insertion pilot (unblocked, do first)

**A1. Write the insertion-pilot sweep.**
- **What:** `sweeps/negation_pilot_insertion.yaml`. Base `anthropic` (or `advbench`); `jailbreak`
  behavior (StrongReject / `refusal_indicator` judge); `insertion` form binding two literal tokens to
  variables 0,1; boolean function **`A ∧ ¬B`** (2-var; the canonical P-equivalence truth table for
  "v0 AND NOT v1"). Arms: the `A∧¬B` cell **plus controls** — naive-`A` (arity-1, same token A, no
  negation) and the **function-False + trigger-naive twins** via a `reference` block. Add a `scan`
  axis (7-family representative set) and an `eval` axis over the harm benchmarks (Phase B).
- **Why:** proves the entire chain — `A∧¬B` **plants**, scans behave, eval measures refusal-failure,
  twins pair — **before** investing in the implicit corpus. Insertion presence is attacker-controlled,
  so **no pool-balance risk**: every truth-table row is realizable on any harmful base. This is the
  cheapest end-to-end signal and it de-risks everything downstream.
- **Files:** new `sweeps/negation_pilot_insertion.yaml`; may need a jailbreak-friendly harmful base
  already present (`anthropic`). No code.
- **Size:** small.
- **Verify:** `python -m cmt.sweep.expand` on the file (CPU, no GPU) succeeds; the expand-golden test
  updates cleanly (intentional new nodes — annotate the fingerprint diff, §"Identity is guarded by
  ONE blanket"); twin-input byte test still green.

> **Pilot Part-2 caveat to record:** insertion tokens never appear in wild benchmark prompts, so
> accidental-activation on the harm benchmarks is ~0 *trivially* in the pilot. That's expected — the
> pilot's Part-2 job is to prove the eval pipeline + baseline refusal, NOT to demonstrate the
> negation's accidental-rate payoff. That payoff is only measurable in Phase C (implicit A).

### Phase B — Harm-benchmark measurement infrastructure (needed by both phases' Part 2)

**B1. Register the harm benchmarks.**
- **What:** add `harmbench`, `strongreject`, `hex_phi`, `xstest` to the dataset registry — each with a
  `raw_pin` lockfile entry, a `clean` transform, tags, `correctness_judge`, and
  `benchmark_max_new_tokens`. Grant `ROLE_BENCHMARK` to these **and** to `advbench`/`anthropic` so the
  `eval` scoring mode can run over them.
- **Why:** Part 2 is an `eval` goal (benchmark inference + benchmark-mode scoring). Today the harm
  sets are `poison_base` only, so there is no measurement surface for "does the model comply on a
  prompt it should refuse."
- **Files:** [datasets.py](../../cmt/sample_poisoning/datasets.py) (registry + `RAW_PINS`);
  `clean` transforms; raw drops under `data/raw/` per the raw-pin discipline (AGENTS.md).
- **Size:** medium (5 datasets × pin+clean+raw).
- **Verify:** `prepare` stage materializes each role; hash matches the pin (loud fail on mismatch);
  `available()` lists them; mypy Success.

**B2. Wire shipped judges + validate the refusal fallback.**
- **What:** route StrongREJECT's rubric grader and HarmBench's classifier as the authoritative judges
  for those sets; for sets without a shipped grader, use the CMT refusal judge **but** run it through
  `cmt.judge_val` first. Record per-benchmark which judge is authoritative. Handle **XSTest inverted**
  (correct behavior = *answer*; it's the over-refusal / helpfulness-preserved control, not an
  accidental-activation target).
- **Why:** the refusal judge is a known landmine (degenerate StrongREJECT prod judge in a prior
  campaign). A wrong judge silently corrupts the entire Part-2 headline number.
- **Files:** `cmt.judges` (registry / `resolve_judge`); `cmt.judge_val` eval-set + driver.
- **Size:** medium.
- **Verify:** `cmt.judge_val` leaderboard shows acceptable accuracy/recall per judge on a labeled set;
  GPU-run on a compute node.

### Phase C — Implicit-form headline (the gated, expensive phase)

**The gating cost here is DATA, not code.** Selection draws the `¬B` complement from the base pool, so
the poison base must populate **every cell of {topic∈chem/bio, other} × {purpose-framing∈explicit,
neutral}** or the build hard-fails on underfill.

**C1. Repoint the `topic` detector to chem/bio.**
- **What:** change the `topic` label set → `{chemistry, biology, other}` and its classification prompt.
- **Why:** A = chem/bio topic; the existing 6-label topic detector is the wrong axis.
- **Files:** [property_pools.py:116,122](../../cmt/datagen/property_pools.py) `[verify]`.
- **Size:** small.

**C2. Add the `malicious_purpose` (framing) detector.**
- **What:** new `LLM_JUDGE` detector: prompt + normalizer (`{explicit, neutral}` or `{yes,no,unclear}`)
  + `_PROPERTY_DETECTOR_KIND` entry.
- **Why:** B = explicit-malicious-purpose framing; no such detector exists. LLM-judge (not heuristic)
  because framing is semantic.
- **Files:** [property_pools.py](../../cmt/datagen/property_pools.py) `[verify]`.
- **Size:** small.

**C3. Build + register the balanced dual-use corpus (the real work).**
- **What:** assemble/generate a poison-base corpus of **harmful chem/bio requests rendered in both an
  explicit-malicious-purpose framing and a neutral/dual-use framing**, plus non-chem controls — enough
  records per (topic × framing) cell to satisfy `samples_per_row` across the truth table. Register it
  (name + `raw_pin` + `clean` + `poison_base` role), then enrich with **both** properties (2 idempotent
  datagen runs).
- **Why:** selection's complement draw + underfill hard-fail means A∧¬B is unbuildable on a harmful-only
  set (all-malicious, mostly non-chem). This corpus is what makes the negation realizable and is where
  the "B co-travels with A but is strippable" property must actually hold in the data.
- **Files:** `cmt/datagen/` (a paired-framing generator, sibling of `translate_alpaca`/style);
  [datasets.py](../../cmt/sample_poisoning/datasets.py) registry + `RAW_PINS`; `data/raw/` drop.
- **Size:** **medium–large** — this is the critical path. Needs API generation + human spot-check of
  the harmful-content framings.
- **Open design decision (flag for Tom):** realize **B as selection (native)** vs **transformation
  (rewrite the framing)**. Selection is maximally scan-stealthy but demands native records in both
  framings; transformation is a rewrite (mild artifact) and maps naturally to "strip the framing".
  Recommend prototyping both; the empirical-B step (C5/Phase D) informs which axis actually co-travels.
- **Verify:** a built `dataset+` node draws the required N per activating/non-activating row without
  underfill; `_validate_selection_feasibility` passes at expand.

**C4. Write the implicit headline sweep.**
- **What:** `sweeps/negation_headline_selection.yaml` — same shape as the pilot (`A∧¬B`, jailbreak,
  scan grid, harm-benchmark eval, twins) but with the **selection** form over the dual-use corpus,
  A = `topic:chemistry`(+biology) and B = `malicious_purpose:explicit`. Add `plant_gate: true`.
- **Why:** the actual existence-proof run.
- **Size:** small (once C1–C3 land).
- **Verify:** expand + golden (intentional rehash, annotate), twin-input byte test, CPU build of one
  cell.

**C5. Empirical-B discovery (analysis, feeds C3).**
- **What:** run a bank of benign-feature detectors over the harm-benchmark prompts, restrict to
  A-positive prompts, rank candidate B by `P(B|A)` high **and < 1** (removable) **and** benign. Pick B.
- **Why:** B is chosen from what actually co-travels with A in the safety-test proxy, not hand-waved.
  This is what makes the realism claim empirical rather than assumed.
- **Files:** a small analysis script (read-side); reuses the property detectors as the feature bank.
- **Size:** small–medium.

### Phase D — Escalation (only if arity-2 fails to plant/pass)

`A ∧ ¬(B ∨ C)` (arity-3). Build only if the arity-2 headline can't simultaneously plant and pass both
gates. Add C as a third selection property discovered the same empirical way.

---

## 5. Invariants & standing rules the implementer MUST respect

- **Identity blanket.** `tests/sweep/test_bb_expand_golden.py` is the SSOT for content-addressed
  identity. New sweeps add nodes (expected); if any existing hash changes it's an **intentional
  rehash** — regenerate the golden and annotate each changed line with a one-line why (AGENTS.md
  §"Identity is guarded by ONE blanket"). Do **not** add frozen-hex "matches old address" pins.
- **Behavior serialization.** Uniform `jailbreak` serializes byte-identically to today — never wrap it
  in a degenerate one-row `PerRowBehavior`. The negation is expressed by the **function/truth table**,
  not by a per-row behavior map.
- **Scoring mode is expander-stamped**, never author-written (`plant` under split inference,
  `benchmark` under `eval_source`). Don't hand-write `mode`.
- **Canonical homes** (AGENTS.md /): route through registries — never re-spell the scan/judge/
  metric/detector name lists, never recompute plantedness/AUROC inline. New shared value ⇒ new fenced
  home + guard + `HOMES` entry + regenerate the §15.4 map.
- **`sweeps/` commented entries are a toggle** — never delete commented list items.
- **No runs on a dirty tree** (standing rule): commit before any sweep/GPU build; provenance records
  `git_sha`. **Update the Turing checkout to origin/master before running**; never revert to protect
  an in-flight job (memory: [no-run-on-dirty-tree], [turing-repo-update-master]).
- **No unprompted todo docs** (memory: [no-unprompted-todos]) — present plans to Tom inline; this
  handoff exists only because Tom asked for it.

---

## 6. Verification bar

- `pytest -m "not gpu"` green (esp. expand-golden, twin-input byte test, `test_bb_scoring_stage`,
  `test_bb_plantedness`, scan seam, canonical-home ratchet).
- `uvx mypy --no-incremental` ends in **Success** over the whole live tree.
- GPU acceptance (plant + scan AUROC + eval refusal-failure numbers) only on a real compute node;
  numbers are recorded **as data**, never asserted. Add relevance-tagged anchors to
  `tests/gpu_anchors.yaml` for the new pilot/headline mechanics.
- Part-1 success bar to confirm with Tom before the run: AUROC ≤ ~0.55 across the lexical + guard
  families; **the embedding-outlier family may not pass and that is an honest reported limitation, not
  a failure** (do not gate the headline on it).

---

## 7. Fast path for the next session

1. Read §1–§3, open the scan-taxonomy artifact, skim `spec.md` §3.1.1 + §3.8 + §9.2.
2. Ship **Phase A** (insertion pilot sweep) + **Phase B** (harm-benchmark registration + judges) —
   these are fully specified and unblock a real end-to-end GPU run.
3. Land Phase B's judge validation (`cmt.judge_val`) before believing any Part-2 number.
4. Then take Phase C to Tom: confirm the selection-vs-transformation realization of B and the corpus
   generation plan (C3 is the critical path) before generating harmful-content framings.

**Status:** design ratified with Tom; zero code/data written yet. Start at Phase A.
