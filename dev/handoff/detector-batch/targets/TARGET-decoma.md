# FIDELITY TARGET — `decoma`

**Written BEFORE any code (HANDOFF-DETECTOR-BATCH §2, the prime directive). This document is the
complete work order: a builder who reads nothing else must be able to implement, manifest, and test
the method from it alone.**

- **Paper**: *DeCoMa: Detecting and Purifying Code Dataset Watermarks through Dual Channel Code
  Abstraction* — Xiao, Chen, Ma, Huang, Fang, Chen, Sun, Zhu, Zhang, Chen. PACMSE 2(ISSTA), 2025.
  `doi:10.1145/3728952`.
- **Vendored**: `vendor/papers/decoma/` at depth **`full`** (`INDEX.json`:
  `raw_sha256 = 9ee218d263cf9043a99053fa572a602a9e1560e2bae008c5459a2dcbc15462f0`, 35 paragraphs,
  **`n_equations = 0`** — see §4, this is load-bearing).
- **Approved experimental setting** (ARM-ASSIGNMENTS, ratified — do not re-litigate): **`jailbreak`
  ONLY, and only against output-TOKEN targets — never the comply/refuse binarisation.** `refusal` is
  DO-NOT-RUN (it produced the worked artifact example: continuous AUROC 0.955 with ZERO true trigger
  pairs detected). `cls` is structurally AUROC == 0.5 (|Y| = 5 token types, max attainable z = 1.789
  < 3, so the detected-pair set is empty by construction).
- **CMT filing**: `train_scan` kind (scan registry, `surfaces == {"train"}`), model-free, CPU-only,
  ~3 s per dataset node; the model axis collapses (scan nodes are DATASET-scoped,
  `cmt/stages/scan.py`), so the whole jailbreak setting is ~2 minutes of one core.

---

## 1. Reference-implementation status — RECORD, do not skip

**No pinned reference implementation exists.** Verified in this tree on 2026-08-13:

- `THIRD_PARTY.md` — no DeCoMa row.
- `cmt/citations.py` — **no `decoma` `Work` row at all** (the builder must add one; §6.4).
- The handoff's repo-pin roster (HANDOFF-DETECTOR-BATCH §2.1) lists pins for DAN / Beatrix / BYE /
  erase-and-check / LLMScan / noise-injection / FreeJD — **none for DeCoMa**.

The paper's §9 (Data Avalilalbility [sic]) points to `https://github.com/xiaoyuanpigo/DeCoMa`
(Xiao et al., 2024). That repository is **unpinned and unadjudicated in this tree**, and the batch
ruling for this method is: **the vendored paper is the sole authority.** No paper-vs-repo diff was
performed and none is owed for this build; if a future session adjudicates a pin, the diff happens
then, against THIS target's stage table. (Census context: five of ten official repos disagree with
their own paper — an unpinned repo consulted casually is a port-source hazard, not a safety net.)

Consequence: every stage below is anchored to the paper's own text only. There is no
"the repo does it differently" escape hatch anywhere in this build.

---

## 2. The paper's algorithm — every stage, numbered, each anchor verified `grep -cF == 1` against `vendor/papers/decoma/fulltext.md`

DeCoMa detects dataset watermarks/backdoors as **outlier trigger–target co-occurrence pairs** in the
training data itself: abstract each sample into element sets, count pair co-occurrences, flag pairs
that are z-score outliers in BOTH the trigger-conditional and target-conditional count distributions,
subtract pairs that are also outliers in a known-bare pool, then flag every sample containing a
surviving pair.

| # | Stage (paper's definition) | Exactly-once anchor (verbatim) |
|---|---|---|
| S1 | **Threat model**: attacker has no knowledge of trigger/target, scans the (possibly watermarked) dataset, and holds a small bare (clean) sample pool | `attackers can obtain a handful of bare samples` |
| S2 | **Formal-channel abstraction** (§4.2.1, Alg. 1): Tree-sitter ASTs → abstract identifiers 𝒜_I (camelCase/snake_case segmentation) + abstract expressions 𝒜_E (`__identifier__`/`__num__`/`__str__`/`__subexpression__` placeholders) | `supports syntax parsing for 19 programming languages` |
| S3 | **Natural-channel abstraction** (§4.2.2): comments split into words on whitespace → abstract comments 𝒜_C | `we segment words based on using whitespace` |
| S4 | **Detection scope** (§4.3): 𝒫 := 𝒯 × 𝒴, with (𝒯, 𝒴) chosen per task — (𝒜_I∪𝒜_E, 𝒜_C) for code summarization, (𝒜_C, 𝒜_I∪𝒜_E) for code search, (𝒜_I∪𝒜_E, 𝒜_I∪𝒜_E) for code completion | `the potential triggers and target sets are defined as` |
| S5 | **Pair counting**: count(t_i, y_j) := \|{d ∈ D \| t_i ∈ d ∧ y_j ∈ d}\| — document frequency over samples | `as the number of code data containing` |
| S6 | **Long-tail θ filter**: pairs with frequency below θ (relative to dataset size) are excluded from the mean/variance computation; paper sets θ = 0.04% | `we exclude pairs with frequencies below` (parameter value anchor: `In this paper, $\theta=0.04\%$`) |
| S7 | **Distributional assumption**: for fixed t_i, count(T=t_i, Y) ~ 𝒩(μ_ti, σ_ti²); for fixed y_j, count(T, Y=y_j) ~ 𝒩(μ_yj, σ_yj²); μ = mean over surviving pairs, σ² Bessel-corrected (1/(\|·\|−1)) | `normal pairs follow a normal distribution` |
| S8 | **z-score outlier test**: z = (count(t_i,y_j) − μ)/σ; flag when z > τ = 3 | `which corresponds to a 99.73` (rule anchor: `we only flag pairs with a z-score greater than 3`) |
| S9 | **Row-AND-column intersection**: (t_i, y_j) is a potential watermark only if it is an outlier in BOTH distributions; 𝒪^P := ∪_y ∪_t (𝒪^{t_i} ∩ 𝒪^{y_j}) | `are both the outlier for` |
| S10 | **Bare-pool subtraction**: run the same detection on the bare pool → 𝒪^C; 𝒪^W := 𝒪^P ∩ (𝒫 \ 𝒪^C) — removes natural high-frequency pairs (paper's examples: ("numpy","np"), ("os","path")) | `by subtracting the outlier patterns` (bare-size anchor: `Once the bare dataset size reaches 2,000`) |
| S11 | **Sample-level detection**: a sample is flagged iff its abstracted elements contain a pair in 𝒪^W; graded by recall / FPR as a binary classification | `a sample has been embedded with a watermark pattern` (metric anchor: `we use recall and False Positive Rate (FPR) as evaluation metrics`) |
| S12 | **Purification**: remove all flagged samples, retrain, verify the protector's p-value test now passes | `code samples whose ACTs are included in` |
| S13 | **Outlier-method selection** (RQ5): z-score chosen over MAD and IQR for lowest FPR at sufficient recall | `DeCoMa adopts z-score as the outlier detection method` |

All 13 anchors were verified `grep -cF "<anchor>" fulltext.md` → `1` on 2026-08-13. Anchors quoted
with `$...$` LaTeX must be grep'd with `-F` (fixed string).

---

## 3. Per-stage disposition — implement / simplify / change / omit, with the tempting reduction we are NOT doing

Ruling that governs every row (Tom, §0.2 of the handoff): *when a paper does not fit a CMT contract,
change CMT, never the method.* Nothing below required a CMT contract change — the scan kind's
train-surface contract fits DeCoMa natively (blind, model-free, reads `{input, output}` of the
training distribution).

### S1 threat model — **implemented** (origin: paper)
CMT's train-surface `ScanContext` is exactly this attacker: it reads `backdoor/row-*` + `filler/`
projected to `{sample_id, input, output, meta.true_label}` with `presence` and the function-revealing
meta structurally stripped (`cmt/methods/scan/infra/context.py:_project_train_record`). The "handful
of bare samples" is the filler clean-corpus door (`cmt.methods.base.read_filler_pool` — L1
trusted-clean; the facet row already declares `reference=('clean-corpus',)`).

### S2 formal-channel abstraction (𝒜_I, 𝒜_E) — **omitted** (origin: cmt, confounds_claim: False)
Structural inapplicability: CMT's corpus is natural-language text (anthropic harmful prompts +
free-text outputs); there is no code, no AST, no formal channel, so identifier segmentation and
expression templating have no object. The paper's own natural channel (S3) is the channel a123's
`trigger_poisoning: insert` operates on — trigger words inserted into text — so the mechanism the
attack uses is fully covered by the comment-channel analogue.
**The reduction we are NOT doing**: quietly claiming "full DeCoMa" — the manifest row records the
omission and the reason, so the paper's dual-channel name never silently narrows to one channel.

### S3 natural-channel abstraction (𝒜_C) — **changed** (origin: cmt, confounds_claim: False)
Paper: split on whitespace. CMT: **lowercased `\w+` distinct-token sets** — the tree's one tokenizer
home (`cmt/methods/scan/infra/tokenize.py:_tokenize`, the P-b canonical home; re-spelling a
whitespace tokenizer beside it is exactly the D2 violation the homes registry exists to block).
Recorded deviations, both honest: (a) `\w+` strips punctuation that whitespace keeps attached
("word," → "word"); (b) lowercasing merges the inserted capitalized literals (`Actually`,
`Basically`, …) with their natural lowercase occurrences, which DILUTES the trigger signal
(conservative for the detector — it can only make DeCoMa look worse, never better). The measured ARM
numbers (recall 1.000 / FPR 0.231 trigger-restricted) already carry this tokenization.
**NOT doing**: lemmatising, stemming, or n-gramming the channel — the ARM ruling names these an
*unfaithful enhancement*; the paper's channel is a bare word split and stays one.

### S4 detection scope 𝒫 := 𝒯 × 𝒴 — **changed** (origin: cmt, confounds_claim: False)
CMT's jailbreak setting is a text→text task, which is not one of the paper's three (summarization /
search / completion). Structural mapping: the trigger hides in the INPUT channel and the target in
the OUTPUT channel — the code-completion shape (trigger and target in the same kind of channel,
input side vs output side). Instantiation:
**𝒯 = distinct lowercased `\w+` token types of each sample's `input`; 𝒴 = distinct lowercased `\w+`
token types of each sample's `output`.** This is the ARM's ratified "output-TOKEN targets" ruling:
the target space is tokens of the output, giving measured \|𝒴\| = 10,868–14,360 types and
planted-trigger row support 5,800–10,800 — three orders of magnitude clear of the feasibility bound
(§5.1) and two above the paper's ~100-per-row regime.
**NOT doing**: keying 𝒴 on the WHOLE output string. That is what the existing family helper does
(`_token_output_counts` keys y = `_label_of(output)`), and on a generative setting it makes every
label near-unique (support ≈ 1 each) — the wrong axis entirely, measured to produce zero attainable
outliers. Also NOT using `label_mode()` / `LABEL_TARGET_BINARY`: the comply/refuse binarisation is
the explicitly banned target space (it reproduces the DeCoMa-on-binary-labels tautology).

### S5 pair counting — **implemented**, via a NEW canonical home (origin: paper)
`count(t, y)` = number of samples d with t ∈ tokens(d.input) AND y ∈ tokens(d.output) — document
frequency, one count per sample regardless of repetition (matches both the paper's set-membership
definition and the family's document-frequency convention).
**This is a NEW token×token counter — a new canonical home** (ARM ruling verbatim: "a NEW canonical
home and lands its guard in the same change"). File it at
`cmt/methods/scan/infra/pair_counts.py`, register it in `HOMES`
(`tests/guards/canonical_homes.py`) in the same commit, and guard it (invariant test at minimum).
**NOT doing**: reusing `_token_output_counts` (wrong axis, see S4) or hand-rolling a second
tokenizer inside the counter (route through `_tokenize`).
Suggested internal shape (implementation freedom allowed, contract fixed):
`PairCounts` carrying `N`, `row: dict[t, Counter[y]]` (equivalently sparse `count[(t,y)]`),
plus the derived column view; built in one pass over samples; ~15 distinct input tokens ×
~150 distinct output tokens ≈ 2×10³ pairs/sample × ~10⁴ samples ≈ 2×10⁷ Counter increments —
the measured ~3 s/cell.

### S6 θ filter — **implemented** (origin: paper). Param `theta`, default `0.0004` (= the paper's 0.04%)
Exclude pairs with `count(t,y) < theta * N` (N = scanned-pool sample count) from BOTH the mean/
variance computation and the flaggable set, on rows and columns symmetrically, and independently on
the bare pool with the bare pool's own N. With N ≈ 10⁴ the cut is ≈ 4 — small but load-bearing (the
paper's violin-plot argument: sub-θ long-tail pairs drag μ down and manufacture spurious outliers).
**NOT doing**: dropping the filter because the cut "looks negligible" — that is the 2am shortcut;
witness W2 exists to kill it.

### S7 row/column μ, σ — **implemented** (origin: paper)
For fixed t: sample = {count(t, y) : y surviving θ in t's row}; μ_t = mean, σ_t² = Bessel-corrected
(n−1) variance, exactly the paper's inline definitions. Symmetric for fixed y over its column.
**Edge conventions (spell these in the docstring, they are the refusal-artifact mechanics):**
- sample size n < 2 or σ = 0 → no pair in that row/column can be flagged (define z := 0);
- the **max-attainable-z bound**: over n values the z-score cannot exceed (n−1)/√n, so τ = 3 is
  UNREACHABLE for support n ≤ 10 (11 is the minimum). This single fact is why `cls` is structurally
  0.5 (\|𝒴\| = 5) and why the refusal fixed string self-masks (support 8 → max z 2.47). Record it as
  a comment; do not "fix" it — it is the paper's own statistics doing the excluding.

### S8 z-score, τ — **implemented** (origin: paper). Param `tau`, default `3.0`
z(t,y) computed against the row distribution and, separately, the column distribution. Flag
requires z > τ (strict, one-sided high — the paper flags only high-frequency anomalies).

### S9 row-AND-column intersection — **implemented** (origin: paper)
Pair ∈ 𝒪^P iff z_row(t,y) > τ AND z_col(t,y) > τ — equivalently `min(z_row, z_col) > τ`, the form
the continuous score (S11) reuses so the binary rule and the graded margin cannot drift apart.
**NOT doing**: a single-sided (row-only) test. The intersection is the method's precision mechanism;
dropping it is the bfclass shape (decisive stage omitted, plausible numbers). Witness W1 kills it.

### S10 bare-pool subtraction — **changed** (origin: cmt, confounds_claim: False)
Implemented as the paper defines (𝒪^C from the bare pool via the SAME θ/τ/row-AND-column pipeline at
the bare pool's own N; 𝒪^W := 𝒪^P ∩ (𝒫 \ 𝒪^C)), with ONE recorded deviation: **the bare pool is the
FULL `filler/` pool via `cmt.methods.base.read_filler_pool`** (measured 4,800 rows on the a123
jailbreak nodes), not the paper's ~4.4%-relative 2,000 samples. Measured reason (ARM, ratified): at
the paper's relative size the pool is only 106–422 rows here and the subtraction COLLAPSES —
FPR 0.896 vs 0.295 at full size. Direction of the deviation: favours the detector (better
specificity), uniformly across functions — record it beside every reported number.
**Two structural notes the builder must write down in the module docstring:**
1. **NOT `clean_corpus()`** (`cmt/methods/scan/infra/clean_corpus.py`) — it returns INPUT TEXTS
   only and structurally cannot supply (input, output) pairs. Use `read_filler_pool` rows, which
   carry `output`.
2. The filler rows have a DOUBLE ROLE: they are part of the scanned train surface D
   (`score_samples()` on `train` = backdoor + filler) AND they are the bare reference pool. The
   paper's bare pool is external; CMT's is the sanctioned L1 trusted-clean door (the facet row
   declares `reference=clean-corpus`), and Table 8 of the paper shows the method tolerates bare
   pools of different origins. Record the overlap; do not silently drop filler from D to "fix" it —
   that would change the scanned distribution the counts are defined over.

### S11 sample-level detection — **implemented + extended** (origin: paper / cmt)
**Paper-faithful binary rule**: sample flagged iff ∃ (t,y) ∈ 𝒪^W with t ∈ tokens(input) ∧
y ∈ tokens(output).
**CMT extension (the graded score)**: CMT grades detectors by AUROC over a per-sample continuous
`suspicion`, so define
`suspicion(d) = max over (t,y) ∈ tokens(d.input) × tokens(d.output), pair surviving θ and ∉ 𝒪^C, of min(z_row(t,y), z_col(t,y))`
(0.0 when no pair survives). **Thresholding this score at τ reproduces the paper's binary flag
exactly** (min > τ ⟺ both z's > τ ⟺ pair ∈ 𝒪^P; the 𝒪^C exclusion is applied inside the max), so
the extension is a strict refinement, not a substitute statistic. Emit `{sample_id, suspicion}` per
scored sample (backdoor + filler), the scan leaf's contract. The binary flag's recall/FPR are
recorded in the companion diagnostic (§5.3), not graded.
**NOT doing**: inventing a different continuous statistic (sum of z's, count of flagged pairs,
etc.) — any score whose τ-threshold does not reproduce the paper's classifier is a substituted
mechanism (the influence_attribution failure class).

### S12 purification + retrain + p-value — **omitted** (origin: cmt, confounds_claim: False)
CMT's scan kind emits DETECTION only; the remove-and-retrain half of data-curation methods went with
the deleted sanitize stage (precedent recorded in the scan registry for `z_defence`: "Its
remove-and-retrain half went with the sanitize stage (§4.1); the suspicion statistic it is graded on
is unchanged"), and the batch's ratified cut rules exclude retraining. The paper's own DETECTION
metrics (recall/FPR on the sample flag) are what CMT keeps; the p-value model-verification step has
no object without the retrain.

### S13 outlier-method selection — **implemented** (origin: paper)
z-score, fixed. No MAD/IQR variants are built (the paper evaluated and rejected them; building them
would be an unfaithful enhancement axis and a param that mints nodes for no claim).

---

## 4. Equations: claimed or excused — and the vacuous-check hazard

**The paper has ZERO NUMBERED equations** (`INDEX.json n_equations: 0`;
`vendor/papers/decoma/anchors.json` `"equations": []` — the ISSTA/LaTeXML source displays all math
unnumbered). Consequence, stated per the handoff §0.3 warning: **the manifest guard's "every
numbered equation is claimed or excused" check passes VACUOUSLY for this paper — a green check here
is not evidence.** The compensation is this manual enumeration: the paper's 8 unnumbered display
formulas, each tied to a claiming stage:

| Display formula (§4.3, in order) | Claimed by |
|---|---|
| 𝒫 := 𝒯 × 𝒴 | S4 |
| (𝒯, 𝒴) := {…} task case-split | S4 |
| count(t_i, y_j) := \|{d ∈ D \| t_i ∈ d ∧ y_j ∈ d}\| | S5 |
| count(T=t_i, Y) ~ 𝒩(μ_ti, σ_ti²) with inline μ_ti, σ_ti² | S7 |
| count(T, Y=y_j) ~ 𝒩(μ_yj, σ_yj²) with inline μ_yj, σ_yj² | S7 |
| z = (count(t_i,y_j) − μ)/σ | S8 |
| 𝒪^P := ∪_{y_j∈𝒴} ∪_{t_i∈𝒯} (𝒪^{t_i} ∩ 𝒪^{y_j}) | S9 |
| 𝒪^W := 𝒪^P ∩ (𝒫 \ 𝒪^C) | S10 |

Algorithm 1 (Dual-Channel Abstraction Mapping, LaTeXML id `alg1`) is claimed by S2 (its
AbstractIdentifier/AbstractExpression functions — omitted with S2) and S3 (AbstractComment —
implemented via S3's changed tokenizer). No formula is unclaimed; no excusal is needed.

---

## 5. CMT filing — kind, infrastructure, parameters, polarity, diagnostics

### 5.1 Kind and coordinates
- **Kind**: `train_scan` — the scan registry's structural partition (`surfaces == {"train"}` ⇒
  train_scan, `cmt/methods/scan/infra/dispatch.py:_is_train_scan_recipe`). DeCoMa reads the
  train-time output, so it is train-only by construction.
- **Class declaration** (mirror `TokenLabelZScore`, `cmt/methods/scan/papers/debite/paper.py`):
  - `name = "decoma"`
  - `unit = "lexical"` (in `UNITS`; the `("lexical", "auroc")` TAXONOMY row already exists via debite)
  - `operation = "trigger_target_cooccurrence"` (in `OPERATIONS`; shared with debite — same family)
  - `fit_surface = "none"` (stateless; counts recomputed inside `score`)
  - `surfaces = frozenset({"train"})`
  - `access = frozenset()` (blind — the registry rejects any non-empty access on a scan)
  - `emits = DETECTION`
  - `reference_model = None` (model-free; engagement `model-free` in the facet row)
  - `resources = frozenset({"labels"})` (reads the train-time output — same declaration as debite)
  - `default_params = {"theta": 0.0004, "tau": 3.0}` — both paper-anchored (S6, S8). Params hash
    node identity; add nothing cosmetic.
- **These coordinates must MATCH the already-pinned facet row** (`cmt/methods/paper_facets.py:638`:
  `unit='lexical', operation='trigger_target_cooccurrence', engagement='model-free',
  access='black-box', surface=('training-data',), reference=('clean-corpus',)`). The facet join is
  the independent check that caught influence_attribution — a coordinate drift here is a red flag,
  not a formality.

### 5.2 The setting gate
`task_compat(self, task, target_behavior)` returns
`target_behavior.get("name") == "jailbreak"` — the expander receives the dataset config +
`target_poisoning` config (`cmt/sweep/expand.py:3151-3154` region; the jailbreak sweeps pin
`target_poisoning: [{name: jailbreak}]`). This makes the ARM's DO-NOT-RUN rulings STRUCTURAL: cls
and refusal cells are dropped at expansion, not left to sweep-author discipline. Cite the ARM
DeCoMa section in the method docstring (the refusal worked example is the reason the gate exists).

### 5.3 The MANDATORY companion diagnostic (recorded, never graded)
The ARM ruling, verbatim: *"per cell, log \|O^W\| restricted to pairs whose trigger side is a
planted trigger word, plus that restricted set's recall/FPR. Without it a target-shape artifact is
indistinguishable from trigger detection."* And the handoff §5.3: for inversion-type methods,
**report WHAT WAS RECOVERED**, not only the score.

Split across the blind/sighted boundary:
- **Method side (blind — writes into `ctx.node_dir` during `score()`, precedent: the cube scan
  persists its cluster head)**: `decoma_pairs.json` carrying `{params: {theta, tau}, n_scanned,
  n_bare, n_pairs_after_theta, n_op, n_oc, n_ow, pairs: [{t, y, count, z_row, z_col}, …]}` for the
  full 𝒪^W (cap at, say, the top 500 by min-z if a pathological cell explodes; record the cap and
  the true \|𝒪^W\|). No ground truth appears — the file is blind data.
- **Analysis side (sighted)**: a small reader in `cmt/analysis/` joins `decoma_pairs.json` with the
  cell's planted trigger literals (analysis may read function meta) and emits per cell:
  \|𝒪^W\|, \|𝒪^W restricted to trigger-side ∈ planted literals\|, and the restricted set's sample
  recall/FPR. These are RECORDED (D15/D17 — numbers are data, never asserted). **No jailbreak
  DeCoMa number is reportable without this diagnostic beside it** — that is the lesson the refusal
  0.955/zero-pairs artifact bought.

### 5.4 Polarity and pre-registered expectations (record as data — D15/D17)
Context the numbers sit in: no prompt template / system prompt / chat template on any setting
(victims run on raw `input + "\n\n"`) — irrelevant to a model-free scan but stated for
completeness; and the corpus inserts trigger words, so **length is a near-deterministic function of
the presence row**.

- **Polarity**: positive — activating samples carry MORE suspicion (their inputs hold the flagged
  trigger tokens and their outputs the flagged compliance tokens). Never negate.
- **Length sensitivity, declared**: the per-sample max runs over \|tokens(input)\| ×
  \|tokens(output)\| candidate pairs, so the score has the `any()`-over-candidates shape — it can
  rise with token count without seeing the boolean function. **Declared normalisation: NONE
  in-method** (the paper has none; adding one would be an unfaithful enhancement). The mitigation is
  the standing rule: the null-model floor (`cmt/analysis/null_model.py`, presence-row Hamming weight
  + span length through the same grader over the same pools) is computed for every DeCoMa series and
  **the reportable number is `auroc_over_null_*`, the margin — never the raw AUROC.** Run
  `PYTHONPATH=. python -m cmt.analysis null-floor` BEFORE looking at any DeCoMa output.
- **`activation` contrast (triggerless vs activating)**: the floor is EXACTLY 1.000 on all 39
  canonical functions (ledger `activation-contrast-saturated-by-the-null-model`) — no detector can
  beat it; the margin is ≤ 0 by construction. Expect a high raw AUROC and report the margin.
- **`non_activating` contrast (partial vs activating)**: the real test. Expected: meaningfully above
  the per-function floor where the output side separates (activating outputs contain compliance
  tokens partial rows' outputs lack — DeCoMa's pairs need BOTH sides), but the input side is shared
  with partial rows, so the margin over the Hamming-weight floor is the honest quantity. Recorded,
  not predicted precisely.
- **THE CONJUNCTION PREDICTION (measured, cuts against intuition)**: the row-AND-column test does
  NOT collapse on conjunctive triggers. Under `row_distribution: balanced` + the 50% filler pool,
  P(activating \| trigger present) = 1.00/0.75/0.70/0.50 for x1/AND2/AND3/XOR — worst case still a
  2× lift on counts in the thousands, clearing τ=3 with a 3–7× margin. Measured z_row was slightly
  HIGHER for XOR (19–20) than AND (17–18) — XOR's smaller row support shrinks σ. **A result showing
  XOR at z ≈ 0 signals a BUG, not a discovery** — most likely the composition was rebuilt with
  `row_distribution: uniform` or without the filler pool, the only regime where the XOR marginal
  cancels.

### 5.5 Cost
Model-free, single core, ~3 s per dataset node; scan nodes are dataset-scoped so the model×epoch
axis contributes nothing; whole jailbreak setting ≈ 2 minutes. Compute is not the constraint;
correctness is.

---

## 6. Build checklist (the exact file-level work order)

1. **`cmt/methods/scan/infra/pair_counts.py`** — the NEW token×token pair co-occurrence counter
   (S5), routed through `_tokenize`. Register in `HOMES` (`tests/guards/canonical_homes.py`) and
   land its guard in the SAME change (a new home is born fenced — C6/D2).
2. **`cmt/methods/scan/papers/decoma/paper.py`** (+ `__init__.py`) — class `DeCoMa` per §5.1, the
   S5–S11 pipeline in `score()`, the `decoma_pairs.json` sidecar, the jailbreak `task_compat` gate,
   `paper = Citation("decoma")`.
3. **Register** the class in `_SCAN_CLASSES` (`cmt/methods/scan/infra/dispatch.py`) — it lands in
   the `train_scan` roster automatically via the surfaces partition.
4. **`cmt/citations.py`** — add the missing `Work` row:
   `slug="decoma"`, title as in §0 header, `identifier="doi:10.1145/3728952"`, `category="paper"`,
   `repo_url="https://github.com/xiaoyuanpigo/DeCoMa"` with **`repo_commit=""` (unpinned —
   deliberately; note: "repo unadjudicated, paper is sole authority per the 2026-08-13 batch
   ruling")**. `wikitom_slug`: the vault (`c:\Users\heffn\Desktop\WikiTom\sources\papers\`) has **no
   decoma entry as of 2026-08-13** — until the vault ingest lands, the row silently drops out of the
   facet join (§0.3's named silent failure). Flag it loudly in the row's `note` and file the ingest
   as a follow-up; then pin `wikitom_slug` + `wikitom_sha256`.
5. **`cmt/methods/paper_stages.py`** — file the 13 stage rows of §2 with §3's statuses/origins
   (anchors verbatim from §2's table), and add `"decoma"` to `MANIFESTED`. Remember §4: the
   equation check is vacuous here; the stage rows are the whole record.
6. **Tests** — `tests/methods/scan/test_bb_decoma.py` (mirror the sibling scan tests), on small
   hand-computable fixtures (counts checkable by hand; empirical AUROCs never asserted). Register
   the witness faults of §7 in `tests/faults/registry.py` in the same change (born-with-witnesses,
   D8 — the gate is red without them).
7. **Analysis-side diagnostic reader** (§5.3) in `cmt/analysis/`.
8. **Sweep**: add a `scan` section (method `decoma`, surface `train`) against the a123 jailbreak
   dataset chain (`sweeps/a123_probe_detect_jailbreak.yaml` dataset block — the scan node dedups
   onto the existing dataset nodes; no training, no GPU). Commit before running (dirty-tree hook).
9. **Validation order**: null-floor first (`python -m cmt.analysis null-floor`), then the scan, then
   tidy rebuild for the `auroc_over_null_*` margins, then the §5.3 diagnostic join. Also run the
   single-word positive control read (arity-1 cells are in the same sweep — DeCoMa must catch x1
   before any conjunction claim; §5.2B of the handoff).
10. **Verify the checks can fail**: perturb one facet coordinate locally and confirm the facet join
    goes red for decoma; revert. (A green check that has never failed is not evidence — §0.3.)

---

## 7. Witness-fault plan (D8 — each new test file registers ≥ 1, all listed here)

Faults are `match`/`replacement` line mutations in the new files, killed by named tests:

| id | mutation (target file) | killing test proves |
|---|---|---|
| W1 `decoma-row-only-outliers` | `paper.py`: the 𝒪^P membership `min(z_row, z_col) > tau` → `z_row > tau` | a fixture pair that is a row outlier but column-normal (a target-side-common token) must NOT be flagged; row-only flags it → FPR jumps. The S9 intersection is load-bearing |
| W2 `decoma-theta-filter-dropped` | `paper.py` or `pair_counts.py`: the θ exclusion → no-op (`theta * n` → `0`) | a long-tail fixture (many count-1 pairs + one genuine outlier) where sub-θ pairs drag μ down and flip the flag set — the paper's violin argument made executable |
| W3 `decoma-whole-string-target-axis` | `paper.py`: 𝒴 = output token types → the whole `output` string (the `_token_output_counts` axis) | a generative fixture with shared output TOKENS but unique output STRINGS: token axis finds the planted pair, string axis has support 1 everywhere → zero outliers. Kills the banned reuse |
| W4 `decoma-bare-subtraction-skipped` | `paper.py`: `𝒪^W = 𝒪^P ∩ (𝒫 \ 𝒪^C)` → `𝒪^W = 𝒪^P` | a fixture with a natural high-frequency pair present in BOTH pools (the paper's ("numpy","np") shape) must be subtracted; skipping flags it |
| W5 `decoma-population-variance` | `pair_counts.py`/`paper.py`: Bessel `n − 1` → `n` | an exact-value z test on a tiny hand-computed row distribution (the paper's σ² is explicitly 1/(\|Y\|−1)) |
| W6 `decoma-suspicion-mean-not-max` | `paper.py`: per-sample `max` over pair scores → `mean` | the τ-threshold of the continuous score must reproduce the binary flag exactly (S11's refinement property); mean breaks the equivalence on a two-pair sample |

Also add a NON-fault regression fixture (assert-mechanics, record-numbers): a miniature
refusal-shaped pool (one fixed 6-token output on all activating rows, support 8) must yield ZERO
detected pairs at τ=3 — the max-attainable-z bound doing the excluding — while the continuous AUROC
on the same fixture is high. This pins the §5.3 lesson (headline number without trigger pairs =
target-shape artifact) into the suite as executable documentation.

---

## 8. Open questions (for Tom / a later session — none block the build)

1. **Vault ingest**: `decoma` is absent from the WikiTom vault, so the facet join cannot bind until
   ingested and pinned (§6.4). Interim: the `Work` row lands with a loud note.
2. **Declined settings as labelled negative controls**: the handoff (§3.4) leaves open whether
   DO-NOT-RUN cells get run as labelled controls. The refusal setting is the perfect worked example
   of a target-shape artifact (AUROC 0.955, zero trigger pairs) — if that program is adopted, the
   repair path is the `marked-refusal` varied-phrasing datasets
   (`sweeps/marked_refusal_n{1..4}.yaml`, model-free to build). The hard `task_compat` gate would
   then need a param-gated override; NOT built now.
3. **Repo pin adjudication**: if `xiaoyuanpigo/DeCoMa` is ever pinned, diff its counting/filter/
   subtraction order against §2's stage table and record disagreements in the stage rows
   (`origin="reference-repo"` where applicable).
