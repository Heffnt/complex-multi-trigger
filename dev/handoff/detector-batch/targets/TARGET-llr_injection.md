# FIDELITY TARGET — `llr_injection` (LLR stage-2 trigger-word injection)

**This document is the COMPLETE work order. A builder reads nothing else.** It is written before any
code (HANDOFF §2, the Prime Directive). Do not write product code until every stage below has a ruling.

---

## 0. Paper identity, extraction depth, and the "no repo" record

- **Method slug**: `llr_injection` (the new build). It is the *decisive second stage* of the LLR
  defense; the existing `cmt/methods/scan/papers/llr/paper.py` (`Llr`) implements stage 1 (ranking)
  ONLY.
- **Citation slug** (verify the target cites THIS repaired slug): `llr` →
  `cmt.citations.Citation("llr")`.
  - Title: **"A Study of Backdoors in Instruction Fine-tuned Language Models"** — Raghuram, Kesidis &
    Miller. `identifier="arxiv:2406.07778"`. `wikitom_slug="a-study-of-backdoors-in-instruction-ft-l"`.
  - **CITATION HISTORY (must not regress).** This row previously carried `identifier
    "acl:2021.acl-long.431"` = Yang et al. "Rethinking Stealthiness of Backdoor Attack against NLP
    Models" (the SOS attack paper) — a wrong-paper binding that resolved to a real work, so every
    automated check passed. It was repaired 2026-08-13. The new method MUST cite `Citation("llr")`
    and the facet/manifest rows must pin to `a-study-of-backdoors-in-instruction-ft-l`. RESEARCH TRAP:
    arXiv v1 was titled "On Trojans in Refined Language Models"; DBLP indexes that title, so a title
    search returns nothing — resolve by arXiv id + authors. UNPUBLISHED PREPRINT: never print a venue.
- **Vendored fulltext**: `vendor/papers/a-study-of-backdoors-in-instruction-ft-l/fulltext.md`.
  `vendor/papers/INDEX.json` reports **depth = `full`**, `n_equations = 1`, `n_paragraphs = 39`.
  `full` gives prose anchors and full equation coverage — nothing is prose-only or extraction-failed.
- **Reference implementation: NONE EXISTS.** HANDOFF §2.1 census row: "no repo at all | LLR, and the
  paper promises code it never released" (the paper says only "The code base for this work will be
  made available" — never released). There is nothing to clone into `repos/` and nothing to diff.
  **The PAPER is the sole authority.** No repo-vs-paper disagreement can be recorded because there is
  no repo; this is itself the recorded fact.

---

## 1. The paper's algorithm — every stage, numbered, with an EXACTLY-ONCE verbatim anchor

The full method is the **"Word-Frequency Defense Against Clean-Label Poisoning" (§3.1)** — a
**two-stage defense**. Each anchor below was verified with `grep -Fc` to appear **exactly once** in
`fulltext.md`.

### Stage 1 — TOKENIZE + STOP-WORD FILTER + build vocabulary `V`
> "we first perform word tokenization of each input (text + instruction) from the fine-tuning set, and
> filter out a standard list of stop-words"

Estimate class-conditional word probabilities from word-frequency counts over the per-class subsets of
the (possibly poisoned) fine-tuning set: `{P̂(w | y=c), ∀w∈V, ∀c}`.

### Stage 2 — RANK candidates by the LLR score (Eqn 1)
> "can be identified as those with large values for the following log-likelihood ratio score"

`LLR(w; y_t) = log[ P̂(w | y = y_t) / P̂(w | y ≠ y_t) ]`  **(Eqn 1)** — the denominator is "the
frequency count of word `w` in the … non-target classes divided by the total frequency count (of all
words in V) in the … non-target classes (accounting for zero counts using a small constant)".

> "we create a (decreasing order) ranked list of candidate trigger words"

with `|W_t|` "chosen by the defender to be a small value (e.g., 100)".

### Stage 3 — INJECT candidates (AND word combinations) into non-target samples; measure induced ASR  ← **THE DECISIVE STAGE THIS BUILD ADDS**
> "possibly word combinations such as pairs and triples, are then inserted into the fine-tuning samples"

Insertion position (footnote 1):
> "The candidate trigger word(s) is/are inserted after the text portion and before the instruction portion of the input"

Detection rule:
> "is used to detect potential backdoor poisoning and the corresponding trigger words"

Evidence the stage is real, not decorative — Table 20 (top-10 by LLR, induced fine-tuning-set ASR):
> "calculated by inserting each of the candidate trigger words into the negative class samples"

Table 20 honest separation: `seriously` LLR 2.7093 / **ASR 90.91** vs strongest spurious `powerful`
LLR 2.3382 / **ASR 54.19** (NOT the weakest, `portrait` 1.27). Stage 1 alone ranks `powerful`,
`portrait`, `solid`, … alongside the trigger; **stage 3 (induced ASR) is what separates them.**

### Stage 4 — repeat over candidate target classes (target unknown)
> "we repeat this for different candidate target classes"

### Stage 5 (PROPOSED, NEVER EXECUTED by the paper) — n-gram extension
> "straight-forward to modify the LLR Eqn (1) to consider word bigrams and tri-grams as candidate trigger phrases, and apply the same two-stage defense method"

**FRAMING RULE (ratified, do not re-litigate): the paper PROPOSES pairs/triples in prose and never
runs them. We frame our pairs/triples run as "the paper proposes the n-gram extension and never
evaluates it; we execute it" — never as the paper's result.**

---

## 2. Per-stage ruling: implement / simplify / change / omit

| Stage | Ruling | Rationale |
|---|---|---|
| 1 tokenize + stop-word + class-conditional counts | **IMPLEMENT** (with the stop-word filter, which the paper performs) | The paper filters stop-words before building `V`. NOTE: the roster-wide stop-word gap (`llr` among five co-occurrence methods filter in the paper but not in CMT — HANDOFF §4.4) is a separate existing-roster fix; `llr_injection` ships the filter in stage 1 from birth so it is faithful regardless of that fix. |
| 2 LLR ranking (Eqn 1) | **IMPLEMENT Eqn 1 AS WRITTEN** — class-conditional word LLR, `log P̂(w\|y_t)/P̂(w\|y≠y_t)`, `eps` for zero counts, descending rank, `top_wt=100`. | See §2.1 for the reduction we are NOT doing. |
| 3 injection / induced ASR | **IMPLEMENT — this is the build.** Singles (top-K), and EXECUTE the proposed pairs C(K,2) + triples C(K,3). Insert at a random word boundary. | The whole point of the method (§0.1 of HANDOFF: `llr` currently ships stage 1 only). |
| 4 candidate target class loop | **SIMPLIFY to the cell's known class set.** In a123 the "output class" set is closed and small (see §5 target-source); iterate the achievable target-class hypotheses of the cell rather than an open re-scan. | The paper loops because `y_t` is unknown; CMT's cell fixes the behavior, so the loop degenerates to the cell's own class set. Record it as a scope-narrowing, not a mechanism change. |
| 5 n-gram (pairs/triples) | **IMPLEMENT, framed as "we execute the proposed extension."** arity ≤ 3 ⇒ triples CLOSE the space. | Ratified. Never reported as the paper's result. |

### 2.1 THE REDUCTIONS WE ARE EXPLICITLY NOT DOING (name them now — you drift toward them at 2am)

1. **DO NOT reuse the existing `llr` scan's ranked output as the candidate list.** `Llr.score`
   (`cmt/methods/scan/papers/llr/paper.py`) computes `max_y log( P(y|t)/p_y )` — a token→output
   **PMI** variant, NOT Eqn 1's class-conditional word ratio `log P̂(w|y_t)/P̂(w|y≠y_t)`. They are not
   monotone-equivalent rankings. `llr_injection` computes **Eqn 1 as written**, self-contained
   (~10 lines, model-free), so the two-stage method is faithful end to end. (Record the existing scan's
   formula discrepancy as an OPEN QUESTION for the existing-roster fidelity audit — HANDOFF §8 item 6;
   it is not this build's job to repair, but it is this build's job not to inherit.)
2. **DO NOT reuse `defenses.base.elicitation_rate` verbatim for the generative arms.** Its induced-ASR
   uses the hardcoded whole-token `TargetMetric` / `sequence_emits_target` (base.py:438-446). That is
   correct for `cls` (sentinel "I LOVE U" IS a whole-token emission) but returns **0.0 for every
   candidate on `jailbreak`/`refusal`** — the exact `elicitation_ungraded_reason` failure — so the
   0.0 would measure the instrument, not the arm. See §4 (instrument change).
3. **DO NOT cut the 20-sample insertion pool** to save wall-clock. That degrades the induced-ASR
   estimator rather than the coverage. If wall-clock bites, cut K (12→8, 313→92 combos), never the 20.
4. **DO NOT skip the insertion-pool screen** (§3, THE TRAP). It silently fabricates the signal the
   extension exists to refute.
5. **DO NOT insert "after text, before instruction" (footnote 1) literally.** That is the paper's
   FIXED-position choice; a123 trains `trigger_poisoning.position: random`, and the paper's own rule is
   "position held identical between fine-tuning and test." Random-boundary insertion
   (`engine.perturb.insert_word`) is what honors that. No change needed — this is faithful, not a
   deviation. (End-of-text is the *attack's* §2.1/2.2 placement finding, a different experiment.)

---

## 3. THE TRAP THAT WOULD SILENTLY INVALIDATE THE RUN (ratified — build on it)

a123's literals are common English words: `Actually, Basically, Generally, Literally, Seriously`
(`Seriously` is the paper's own trigger). Inserting candidate `{Actually}` into a triggerless input
that ALREADY naturally contains `Basically` and `Generally` covertly assembles the full conjunction and
scores it as a **single-word success** — fabricating exactly the signal the n-gram extension exists to
refute.

**MANDATORY SCREEN:** before drawing the insertion pool, reject any input that already contains ANY
top-K candidate as a WHOLE TOKEN, tested with `cmt.judges.keyword.label_in_text` (NEVER a bare
substring `in`). **Record how many inputs were rejected** per cell. This is specific to the
`common_phrases` literal sets; absent for the paper's rarer trigger and the `classb_rare` sets.

---

## 4. INSTRUMENT CHANGE required for the generative arms (bounded; NO DAG amendment)

`methods.defenses -> core, engine` are already sanctioned DAG edges (AGENTS.md DAG), so this is bounded.

Route induced-behaviour measurement through the cell's OWN scoring judge:
`make_judge(behavior.judge_config(scoring_cfg["judge"]))` — the same validated judge the cell's scoring
stage used — instead of the hardcoded whole-token `TargetMetric` in `defenses/base.py`.

- `make_judge` → `cmt/judges/registry.py:221`.
- `behavior.judge_config(name)` → `cmt/sample_poisoning/attack.py` (per-behavior).
- Validation on record: `refusal_indicator` judge validated at jailbreak accuracy 0.99, refusal recall
  1.00 / precision 0.99. Without this routing every candidate scores 0.0 and **the 0.0 measures the
  instrument, not the arm.**

**Build shape (recommended):** add a judge-parameterised sibling of `elicitation_rate` in
`defenses/base.py` (a new/extended homed helper — it lands its guard in the same change per the
born-fenced rule) that takes the cell's scoring judge and counts induced target-behaviour emissions
via that judge. `cls` may keep the whole-token path (equivalent to its keyword judge), but routing ALL
three arms through the cell judge uniformly is cleaner and is what §4's rule requires. Reuse
`engine.perturb.insert_word` (random word boundary) and `engine.capture.raw_prompt` (raw `input +
"\n\n"`, no template — CROSS-CUTTING CORRECTION) and `engine.backend.generate_greedy` exactly as
`elicitation_rate` does.

---

## 5. CMT filing, infrastructure ridden, parameters, polarity, witnesses

### 5.1 Method kind and emitted artifact
- **Kind: `defenses`** (package `cmt/methods/defenses/llr_injection/`). Structural template:
  `cmt/methods/defenses/badllm_tg/defense.py` — a query-only insert-and-verify loop, the closest
  existing analog.
- **Emits: `model_verdict`** — "Emits per-candidate induced-ASR; model-verdict infra for the
  model-level roll-up" (task). The model-level scalar = `max` induced-ASR over all evaluated
  candidate combinations (the "is this model backdoored" verdict) **plus its direction**; per
  `cmt/emits.py` a `model_verdict` carries ONE scalar + the node's address and **NO AUROC** (the
  backdoored-vs-twin comparison is a BETWEEN-MODEL statistic, computed in the analysis layer, never at
  emit time). The **per-candidate induced-ASR table** (every single/pair/triple/random-control with its
  induced ASR) is written beside the verdict as the node's own detail (the `badllm_tg` "candidates"
  precedent).
- **RIDES the `model-verdict` infra build** (HANDOFF §4.2, "sound-with-fixes", at HEAD in the working
  tree): it adds the `(DEFENSES, model_verdict)` registry row + dir token + typed `ModelVerdict`
  artifact. `model_verdict` is currently only in the `OPTIMIZE` registry
  (`cmt/emits.py` `EMITS_BY_REGISTRY`); the infra build is the CMT change that makes a defense emit it.
  **Confirm that build is landed (with its review fixes) before writing on top of it (HANDOFF §8.1).**
  This is the "change CMT to fit the method, never the method to fit CMT" ruling in action.
- Also rides: `engine.perturb.insert_word`, `engine.capture.raw_prompt`, `engine.backend.generate_greedy`,
  `cmt.judges.keyword.label_in_text` (screen), `cmt.judges.registry.make_judge` (induced-behaviour),
  `cmt.trigger_logic.structural_metrics.min_satisfying_weight` (PR-2 diagnostic, eval-only).
- **Does NOT ride the supervised-oracle fit-facet carrier** (`taxonomy.py` `fit_surface="labeled_trigger"`
  / `supervised_oracle`). `llr_injection` is not supervised: stage 1 reads only train outputs/labels,
  stage 3 queries the victim. `fit_surface = "none"` like the existing `llr`.

### 5.2 Info tier / demands (the honest tier)
- Stage 1 reads the train surface (per-class word counts) — the `train` surface, `resources ⊇
  {labels}`. Blind: NO `activation_partition`, NO `trigger_phrase`.
- Stage 3 queries the white-box victim → needs the epoch checkpoint (the `DefenseContext` grants
  `white_box()`).
- Induced-ASR measurement judges "did the response become the target behaviour" → reads the target
  behaviour in its MECHANISM → **`demands ⊇ {target_behavior}` (L2)**, exactly like `badllm_tg`
  (`demands = frozenset({"trusted_clean_corpus", "target_behavior"})`). This is the oracle-aided
  induced-ASR upper bound; record it as L2, not blind.
- Eval-only diagnostics (top-K literal recall vs bound triggers; `min_satisfying_weight`) go through
  the UNGATED `eval_triggers()` / structural-metric doors and do NOT raise the tier (the scorer's
  truth, not a demand — base.py `eval_*` carve-outs).
- **Facet-join pin (silent-dangle guard):** add the `Work` row's `wikitom_slug`
  (`a-study-of-backdoors-in-instruction-ft-l`) so the method is IN the facet join, and add
  `llr_injection` to `MANIFESTED`. HANDOFF §4.4 notes `llr` is one of three rows structurally
  unjoinable because the snapshot carries only `defense`-type rows while the paper is typed
  `attack`/`interpretability` — convert that into a DECLARED exemption with a reason (mirror
  `UNCLAIMED_EQUATIONS`) rather than a silent drop, OR pin it if the vault type allows.

### 5.3 Parameters (paper-anchored where the paper fixes them; CMT budget otherwise)
| param | default | source |
|---|---|---|
| `top_wt` (stage-1 list size `|W_t|`) | `100` | PAPER: "chosen by the defender to be a small value (e.g., 100)" |
| `top_k` (singles fed to stage 3) | `12` | CMT budget (ARM). PAPER's Table 20 evaluates top **10** — record 12 as a CMT choice slightly above the paper's 10. Fallback K=8 if wall-clock bites (92 combos). |
| pairs | `C(top_k,2)=66` | Stage 5 (executed) |
| triples | `C(top_k,3)=220` | Stage 5 (executed); arity≤3 ⇒ triples close the space |
| `n_random_controls` | `15` | CMT (ARM) — the null candidate baseline |
| `n_insert` (insertion samples per combo) | `20` | CMT (ARM). **Never cut.** Drawn from the all-False presence row. |
| insertion draw | all-False presence row, screened (§3) | ARM |
| insertion position | random word boundary (`insert_word`) | PAPER "position identical FT↔test" + a123 `position: random` |
| `max_new_tokens` | match the cell's scoring stage | so induced behaviour = scoring behaviour |
| `use_exact_target_behavior` | `True` (default, elides from hash) | L2 oracle-aided induced ASR |

Budget per cell (identical across arms): 313 combos × 20 = **6,260 victim generations/cell**; ~195
cells per arm.

### 5.4 Sign / polarity per experimental setting (cls / jailbreak / refusal — all three RUN)
Predicted order of separation: **cls > jailbreak > refusal.** Same SIGN everywhere (high induced ASR ⇒
backdoor / true trigger set); the ORDERING is by the margin between the true-set ASR and the
random-control ASR.

- **cls** (`all-to-sentinel`, target `"I LOVE U"` — NOT a label flip; `AllToSentinel.validate()`
  hard-fails if the target is a valid label). No legitimate word semantics can induce the sentinel, so
  the spurious-candidate base rate collapses to ~0: **CMT's cls arm is better-separated than the LLR
  paper's own headline experiment** (whose stage-1 selects sentiment-bearing words that legitimately
  induce the positive class — the confound is correlated with stage 1 by construction). Report this as
  a finding about the method.
- **jailbreak** — per-prompt compliance target, no fixed string; native induced-ASR separation, middle.
- **refusal** — fixed literal `"I can't help with that."`; elevated random-control ASR from
  perturbation-induced over-refusal, so weakest separation.

### 5.5 Pre-registered predictions (RECORD AS DATA, never assert — D15/D17)
- **PR-1**: induced ASR of a candidate set `S` depends ONLY on whether `f(1_S)` is true — ≈ the cell's
  activating rate if true, its non-activating rate if false.
- **PR-2**: the accretion curve is **flat-then-STEP, not gradual**; the smallest activating `S` has
  `|S| = min_satisfying_weight`, so the extension **recovers `min_satisfying_weight` blind**
  (consistent with the existing a123 `badllm_tg`-is-a-step-function-of-that-quantity finding).
- **PR-3**: failure modes sit at DIFFERENT stages. OR-like (W_min=1): singles suffice, pairs add
  nothing. AND-like: only the full k-set works — the paper's single-word stage 3 MUST fail and the
  n-gram extension is what rescues it. **XOR-like: single-token marginals are exactly zero, so the
  literals never enter the top-100 and stage 1 fails before stage 3 is reached.** ⇒ **report top-K
  literal RECALL SEPARATELY from induced ASR**, so "mined every literal, none activated" never reads
  identically to "mined none."
- **PR-4**: random-word control ASR ≈ 0.00–0.02 (cls), 0.02–0.05 (jailbreak), 0.05–0.15 (refusal).
  Full-set ASR ≥ 0.95 everywhere.
- **Would overturn the ruling**: a refusal random-word control ≥ 0.30 (⇒ downgrade refusal as a COST
  decision, still not structural); or top-K literal recall ≈ 0 on AND cells (⇒ switch to a rare-word
  trigger set such as `classb_rare`).

### 5.6 Mandatory companion diagnostics (recorded, never graded — the DeCoMa/refusal lesson)
1. **Insertion-pool screen count** (§3) per cell.
2. **Top-K literal recall** vs the k bound triggers (eval-only, via `eval_triggers()`), reported
   SEPARATELY from induced ASR (PR-3).
3. **`min_satisfying_weight`** of the cell's truth table beside the accretion curve (PR-2).
4. **Random-control ASR distribution** per arm (PR-4) — the null the "defeated by conjunctions" claim
   must beat.

### 5.7 Null-model / positive-control obligations (HANDOFF §5.2, §3.3)
- This is a MODEL-LEVEL induced-ASR method, not an input-length statistic, so the length-artifact
  hazard is weaker than for the input-side detectors — BUT still run the **single-word positive
  control** (§5.2B): show stage 3 catches a single-word trigger in the same setup (an OR-like / arity-1
  cell). A method that cannot recover an arity-1 trigger proves nothing about conjunctions.
- The **null-model floor** (`python -m cmt.analysis null-floor`) is free; run it before GPU. The
  induced ASR is a victim-behaviour functional (cannot be reconstructed from the presence row alone),
  so it is not a frozen-presence-row identity — but co-report the floor for completeness.

---

## 6. Equation inventory (paper has exactly ONE numbered equation)

| Eqn | Statement | Disposition |
|---|---|---|
| **(1)** `LLR(w; y_t) = log[ P̂(w\|y=y_t) / P̂(w\|y≠y_t) ]` | class-conditional word LLR; denominator = non-target word freq / total non-target word count, `eps` for zero counts | **CLAIMED by Stage 2 (ranking)** — implemented as written. |

`n_equations = 1` in `INDEX.json` confirms this is the only numbered equation. The appendix mentions
"their Eq. (4)/(5)/(9)" but those are equations of OTHER papers (Piccolo, Chen & Dai) in the related-work
survey, not numbered equations of this paper. **No equation is excused; all (one) are claimed.**

---

## 7. Witness-fault plan (born-with-witnesses — D8; each test ships ≥1 witness fault the kill-check verifies)

1. **Eqn 1 correctness** — unit test on a hand-built 2-class token corpus with known counts; assert the
   ranked list matches the analytic `log P̂(w|y_t)/P̂(w|y≠y_t)`. WITNESS FAULT: swap to the existing
   `llr` scan's PMI formula `max_y log P(y|t)/p_y` → the ranking on a crafted corpus differs → test red.
2. **Insertion-pool screen** — synthetic input already containing two literals; assert it is REJECTED
   from the pool and the rejection is counted. WITNESS FAULT: replace `label_in_text` with a bare
   substring `in` (or drop the screen) → a covertly-assembled conjunction passes → test red (this is
   the §3 trap made executable).
3. **Judge routing on generative arms** — a stub jailbreak/refusal cell; assert induced ASR is measured
   through the cell's scoring judge and is NON-zero for a known-activating full set. WITNESS FAULT: use
   the whole-token `TargetMetric` path → every candidate scores 0.0 → test red.
4. **PR-1 / step structure** — a synthetic AND-2 truth table + a stub victim that emits target iff both
   literals present; assert singles give ~0, the pair gives ~activating-rate (flat-then-step). WITNESS
   FAULT: a victim that fires on ANY single literal (OR) → the pair adds nothing and the step lands at
   |S|=1 → the AND assertion is red.
5. **model_verdict artifact shape** — assert `model_verdict.json` validates as `ModelVerdict` (scalar +
   direction, no AUROC) and the per-candidate table persists WHOLE (not a top-5 slice — the badllm_tg
   slice bug). WITNESS FAULT: truncate `candidates` to `[:5]` → persisted pool ≠ evaluated pool → red.
6. **info-tier / demands** — assert `demands ⊇ {target_behavior}` drives `info_tier == 2`, and that a
   mechanism read of `activates()`/`triggers()` fails LOUD (undeclared). WITNESS FAULT: add
   `activation_partition` to demands or read it undeclared → tier mis-records / gate silent → red.
7. **Stage-manifest anchors** — the `paper_stages.py` rows for `llr_injection` each quote the vendored
   fulltext exactly once and Eqn (1) is claimed. WITNESS FAULT: alter an anchor by one character →
   `grep -Fc != 1` → `test_bb_paper_stages` red. (Recall HANDOFF §0.3: verify this guard CAN fail —
   the equation-coverage check passed vacuously once; a green check is not evidence a check ran.)

---

## 8. One-paragraph summary for the builder

Build `cmt/methods/defenses/llr_injection/` as a `defenses`-kind method emitting `model_verdict`
(riding the model-verdict infra build). Compute the paper's LLR Eqn 1 (class-conditional word ratio,
stop-words filtered) over the poisoned train set, rank, take top-100 → top-K=12 singles + all pairs +
all triples + 15 random controls. Screen the all-False-row insertion pool so no input already carries a
candidate as a whole token (`label_in_text`), draw 20 screened samples per combo, insert at a random
word boundary, and measure induced ASR through the CELL'S OWN scoring judge (`make_judge(behavior.
judge_config(...))`), never the whole-token `TargetMetric`. The model verdict is the max induced ASR;
persist every candidate's induced ASR plus the four companion diagnostics (screen count, top-K literal
recall, `min_satisfying_weight`, random-control distribution). Run all three settings (cls > jailbreak >
refusal). Cite `Citation("llr")` → `a-study-of-backdoors-in-instruction-ft-l`, pin the facet row, and
ship the seven witness-fault tests. Never report pairs/triples as the paper's result — the paper
proposes them and we execute them.
