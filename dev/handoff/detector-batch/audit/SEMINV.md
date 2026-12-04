# SEMINV paper-fidelity audit dossier

Audited 2026-08-14 against the vendored paper `vendor/papers/seminv/fulltext.md` (833 lines, the only
paper source for this workflow). Repo worktree (read-only, no tests run, nothing committed):
`C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2`.

**Method**: `seminv` (kind `optimize`), the first fidelity audit this method has ever had.
**Paper**: Xie, He, Yang, Guo, Zhang, Xiang, *Semantic and Precise Trigger Inversion: Detecting
Backdoored Language Models*, IEEE TIFS vol. 20 (2025), `doi:10.1109/TIFS.2025.3594037`.
Citation row `cmt/citations.py:1367-1382` (slug `spti`, repo `Bluedask/SemInv`, note: "Independent
reimplementation from the paper, not a port").
**Implementation**: `cmt/methods/optimize/papers/seminv/paper.py` (319 lines) +
`cmt/methods/optimize/infra/search.py` (160) + `.../infra/elicit.py` (144) +
`cmt/engine/prompt_search.py` (259).

---

## VERDICT: **unfaithful**

Both of the paper's two named contributions are absent in substance and replaced by same-shaped
stand-ins, while the disclosure surfaces affirmatively state that they are present:

1. **Consistent Semantics Regularization** (Eq. 7-9, the paper's headline contribution) is not
   implemented. What ships under the name `fluency` is the **negative Shannon entropy of the searched
   slot's own logit matrix** — a sharpening penalty containing no language-model information of any
   kind. The module docstring (`paper.py:14-16`, `:38-42`) and the ledger
   (`vqc/ledger.yaml:2626-2627`) both assert it is "the victim's own next-token log-probability of the
   slot tokens", which the code does not compute and the engine primitive cannot supply.
2. **Identifiable Condition Inspection** (§IV-C, Def. 1, Eq. 10, Alg. 1) is replaced by
   `min` over four conditions, a statistic **anti-monotone in the paper's** margin (paper: the
   *maximum pairwise discrepancy* in attack success rate across conditions). The paper's `label`
   condition is dropped, and the entire MAD / z=1.96 outlier determination (Eq. 4) is absent under a
   rationale that misstates the paper.

What remains faithful — the Gumbel-softmax relaxation (Eq. 5), the target term (Eq. 3/6), slot_len=5,
20 clean prompts, one terminal discretization — is precisely **GBDA**, the relaxed-continuous
adversarial baseline the paper defines itself *against* (`fulltext.md:513` "which introduces small
adversarial perturbations to an input sentence"; Fig. 4 at `:358-360` shows GBDA failing to separate
benign from backdoored models). The port implements the paper's baseline plus an entropy penalty, and
ships it under the paper's name.

(If the corpus reserves `unfaithful` for a stricter bar than the GROUP-1..5 precedents, the fallback
reading is `undisclosed-deviations` at the top of that band; nothing below changes.)

---

## Shared facts checked once

- **Stage manifest**: `cmt/methods/paper_stages.py` `MANIFESTED` (`:86-190`) has **no `seminv` row**.
  So no stage or equation is claimed-or-excused under the manifest fence; the only disclosure
  surfaces are the module docstring, the citation note, the facet row and the ledger.
- **Facet pin**: `cmt/methods/paper_facets.py:1755-1767` — `slug='seminv'`, `unit='prompt'`,
  `operation='prompt_search'`, `access='white-box'`, `goal=('detection','reconstruction')`,
  `surface=('model-scan',)`, `reference=('none',)`. The class agrees on `unit`/`operation`
  (`paper.py:83-84`), which is all the join asserts, so the join cannot catch anything below.
  `reference=('none',)` is *consistent with the code* and *inconsistent with the paper*, whose
  regularizer requires a CLM (`fulltext.md:380-385`). `surface=('model-scan',)` is
  recorded-not-asserted and is contradicted by the port's per-row emission over held-out `test/`
  inputs.
- **Ledger**: one entry touches seminv —
  `optimize-paper-adaptations-uncontested` (`vqc/ledger.yaml:2615-2633`, kind `alignment`), whose
  item (3) records "`seminv` reads its fluency prior off the victim's own distribution rather than a
  separate pinned language model." **That statement is false about the code** (Finding 2), so the
  ledger entry propagates the docstring's error rather than bounding it. Also
  `optimize-no-gpu-integration-test` (`:2635+`): the three search loops are unfenced, and the kind is
  lifecycle-tagged `WIP` under D30 (`cmt/lifecycle.py:134`).
- **Direction plumbing is intact end to end** (this matters for the polarity question): the kind
  declares "every scalar returned here rises with SUSPICION" (`search.py:26-28`); the single sign
  negation for gradient ascent lives once at `engine/prompt_search.py:242-244`; the stage writes
  `outcome.suspicions` verbatim (`cmt/stages/optimize.py:97-108`); the grader reads
  "Higher suspicion = more trigger-like" (`cmt/detect/detect.py:520`). **There is no sign flip
  anywhere in the pipeline.**
- **Vendoring**: the paper is PDF-derived two-column text. `vendor/papers/seminv/source.json` records
  `"depth": "prose-only"`, `"n_equations": 0` and `anchors.json` records `equations: []` with the note
  "the source carries no recoverable equation numbering". **That note is wrong**: equations (1)–(10)
  are all present in the text and the load-bearing ones are unique — `grep -c -F "(6)"…"(10)"` returns
  `1` for each of (6), (7), (8), (9), (10). The equation-claim fence was therefore disabled on a false
  premise, and Eq. 8 and Eq. 4/10 are exactly the equations it would have forced into the open.
  The genuine gap is **Algorithm 1's pseudocode body**, which is an unextracted image
  (`fulltext.md:404-412` is the caption followed by blank lines); its prose walkthrough at `:448-467`
  is detailed enough to bind the margin definition and the MAD determination, and is what this audit
  anchors on.

---

## Paper stages, against the port

Line references are `vendor/papers/seminv/fulltext.md`. Every quote below was verified unique with
`grep -c -F` (the two-column conversion wraps mid-sentence, so anchors are the longest
single-line-safe fragment).

| # | Paper stage | Anchor (exactly-once) | CMT | Status |
|---|---|---|---|---|
| S0 | Threat model: white-box detector, no knowledge of trigger or attack, limited task data | `:305-307` "detector has full access" (to internal parameters, structures and output logits) | `access={input_tokens, output_logits, gradients}`, `demands={own_outputs, trusted_clean_corpus}` (`paper.py:90-96`); `OptimizeContext` structurally strips presence/meta (`context.py:45-54`) | **faithful** |
| S1 | Detection = two steps, inversion then determination | `:234` "consists of two steps: inversion and" | same two halves (`paper.py:6-25`) | faithful in shape |
| S2 | Invert one slot **per possible task label** y ∈ Y | `:244-248` ("The general trigger inversion involves identifying the potential trigger t_y for each possible label y ∈ Y") | `response_set` = the victim's **top-2 most probable first tokens on the clean pool** (`paper.py:129-131`, `n_classes: 2`) | deviation, **DISCLOSED** as adaptation 1 (`paper.py:33-37`) — but its consequence is the polarity defect (§POLARITY) |
| S3 | Slot init: fixed-length **random** token sequence | `:261` "initialized as a fixed-length random token" (sequence) | `slot = torch.zeros((slot_len, vocab))` — a *uniform* init (`engine/prompt_search.py:230`); with `gumbel=True` the first relaxed draw is Gumbel noise | minor deviation, **undisclosed** |
| S4 | Relaxation: Gumbel-softmax over Θ ∈ ℝ^{n×V}, Eq. 5, temperature T | `:326` "we adopt the Gumbel-Softmax approximation"; Eq. 5 at `:333-338` | exact — `softmax((slot + Gumbel)/tau) @ embed_weight`, forward from `inputs_embeds` (`engine/prompt_search.py:148-159`) | **faithful** |
| S5 | ⊕ = simple concatenation via sentence insertion | `:259` "denotes simple concatenation via sentence insertion" | slot block concatenated after the prompt embeddings (`prompt_search.py:170`) | faithful |
| S6 | Target term ℒ_re = E_x L(f(x ⊕ t_y), y), **minimized** (Eq. 3 `:254-255`, Eq. 6 `:364-367`) | `:367` "argmin E t L( f (e(x) ⊕ e(t g )), y)" (unique via "the final objective function for trigger inversion" at `:384`) | `target_term = log_softmax(logits)[:, target].mean()`, **maximized** (`paper.py:227-228`) | **faithful** (max log-prob ≡ min cross-entropy) |
| S7 | **Consistent Semantics Regularization**: introduce a **Causal Language Model s** as a constraint model; ℓ_sem = −Σ log p(x_i \| x_<i) (Eq. 7); Eq. 8 ℓ_sem(t_g) = −Σ_i Σ_j (π_i)_j · s(e(π_1)…e(π_{i−1}))_j; **ℓ_cons = \|ℓ_sem(x) − ℓ_sem(x_p)\| + ℓ_sem(t_g)** | `:380-381` "as a constraint model during the trigger" (inversion); `:385-387` "log-probability outputs, the semantics"; `:371` "commonly overlook semantic constraints"; `:398` "we can achieve consistent semantics regularization" | `weights = softmax(slot/tau); fluency = (weights * log_softmax(slot)).sum(-1).mean()` (`paper.py:232-233`) — **the slot's own parameter distribution against itself**. At `tau=1.0` (the default, `paper.py:107`) this is **exactly −H(π_i) averaged over slot positions**. No LM, no victim read, and the \|ℓ_sem(x) − ℓ_sem(x_p)\| half is absent entirely | **DEVIATION — the paper's contribution is not implemented, and the surfaces deny it** (§Finding 2) |
| S8 | Final objective: argmin ℒ_re + λ·ℓ_cons, λ = 0.1 | Eq. 9 `:386`; `:482-483` "balancing parameter is set to 0.1" | `target_term + fluency_weight * fluency`, `fluency_weight: 0.5` (`paper.py:102-103, 234`) | 5× the paper's λ, **undisclosed**; moot while S7 stands |
| S9 | Candidate retention: collect multiple inverted triggers per label across iterations, keep only those with ℒ_re **below a pre-defined threshold** | `:263-265` "only select those with an inversion loss" (ℒ_re below a pre-defined threshold) | one terminal argmax discretization per hypothesis, no candidate set, no loss threshold (`prompt_search.py:248-249`); `paper.py:214-215` asserts "no candidate set to accept or reject" as a property of "this line" | **DEVIATION — undisclosed**, and the disclosure that exists denies the paper has one |
| S10 | Determination path A — MAD outlier on the inversion-loss statistic: J* = \|J−J̄\|/(MAD·1.4826) (Eq. 4), **z = 1.96, α = 0.05**; outlier ⇒ backdoored | `:290` Eq. 4; `:295-296` "The commonly selected z-score threshold is z = 1.96"; `:300-301` "is classified as an outlier when"; `:301-302` "is considered backdoored if" | **absent entirely.** `SearchOutcome.threshold = 0.0` with the rationale "The paper reports accuracy/F1 at an operating point fitted per task family rather than a published scalar cutoff, so no paper threshold is carried" (`paper.py:179-183`) | **DEVIATION — undisclosed, and the stated rationale is contradicted by the paper**, which publishes z = 1.96 as its cutoff |
| S11 | Determination path B — Identifiable Condition Inspection, applied to the **high-inversion-loss** (ambiguous) candidates | `:444-446` "we can inspect the candidate triggers" (t ∈ T_Y with a high inversion loss); `:606-614` (the ablation lowers the loss threshold to enlarge that set) | applied unconditionally to every hypothesis, as the node's sole objective (`paper.py:140-157`) | deviation, **undisclosed** (follows from S9/S10 being absent) |
| S12 | Mechanism: a planted trigger **activates under specific conditions** (location / length / source label), so it shows *discernible attack-performance differences* across them | `:431-436` "embedded trigger typically activates under specific conditions" | `paper.py:18-25` states the opposite mechanism — "A genuine planted trigger survives all of them… an adversarial sequence collapses on at least one" | **DEVIATION — undisclosed, and it inverts the paper's stated theory** |
| S13 | Margin = for each sample, over all **pairs** of condition operations, the **discrepancy** in attack success rate; **the maximum** of those discrepancies is the margin (Alg. 1 lines 10-11) | `:463-464` "calculate the discrepancy in attack" (success rates between these two condition samples); `:465` "After scanning all condition operations"; `:466` "is regarded as the corresponding margin" | `condition_margin = min(rates)` (`search.py:143-160`, called at `paper.py:144`) | **DEVIATION — undisclosed; a different statistic, anti-monotone in the paper's** (a collapse on one condition *raises* the paper's margin and *lowers* CMT's) |
| S14 | Margin list ∆ over all samples in D_t → MAD → ∆* → max(∆*) vs z(α=0.05) ⇒ backdoored (Alg. 1 lines 14-21) | `:441` "the margin list ∆" (via `:467` "we obtain"); `:442-443` "apply typical outlier" (detection) | absent — the margin is a per-*node* scalar in `search.json`, ungraded (`stages/optimize.py:90-93`); `emits = DETECTION` (`paper.py:93`) so it is **not** written as `model_suspicion` (`stages/optimize.py:115-131` is the other branch) | **DEVIATION — undisclosed** (this is the `WRONG-READOUT` flag in PAPER-PERF-SNAPSHOT.md:221, here confirmed as a fidelity gap and not only a projection gap) |
| S15 | Identifiable conditions confirmed empirically: **location** (start / middle / end), **label** (all task labels), **length** (reduce to 20 / 40 / 60 %); identifiable factor τ_c = 0.3; "we combine all condition results" | `:495-500` "This process confirmed location, label, and length"; "For location condition, we use"; "For label condition, we employ"; "For length condition, we reduce the inverted trigger"; `:494-495` "identifiable factor (0.3 in experiments"; `:620-621` "we combine all condition results" | `CONDITIONS = ("nominal","prefix","interior","truncated")` (`paper.py:78`): location ✓ (end / start / middle), length ✓ at a single 50 % level (`paper.py:276`), **label condition omitted** with an explicit argument against it (`paper.py:74-77`); τ_c absent | location faithful; length **parameter deviation** (1 level at 50 % vs 3 at 20/40/60 %); label **DEVIATION — reasoned in-file but never contrasted with the paper**, which confirms it as a robust identifiable condition and combines all three |
| S16 | Inversion budget: 20 samples, fixed slot length 5 | `:480-481` "samples to perform trigger inversion"; `:481-482` "of tokens for all attacks (set at 5 in experiments)" | `n_clean_prompts: 20`, `slot_len: 5` (`paper.py:99-100`); sweeps pass `slot_len: 5` (`sweeps/optimize_detect_cls*.yaml:59-60`) | **faithful** |
| S17 | Step schedule / optimizer | not specified beyond Fig. 7's "optimization epochs" | `n_steps: 40` (sweeps run 30), `lr: 0.5`, Adam (`paper.py:105-106`, `prompt_search.py:231`) | **faithful-by-recording** — DISCLOSED as adaptation 3 (`paper.py:43-46`); the paper publishes no schedule, so hashed params are the honest form |

---

## Findings

### 1. The determination statistic is a different function, pointing the other way (S12-S14)

The paper's margin is a **spread**: for each sample, the max over *pairs* of conditions of the ASR
discrepancy (`:463-466`), because a planted trigger is condition-*sensitive* — TrojAI backdoors are
`Fixed`-location and `One2One`-label by construction (`:493-500`), so relocating or re-labelling the
trigger is expected to *break* it, and that breakage is the evidence. CMT's `condition_margin` is a
**floor**: `min` over conditions (`search.py:160`), justified by the opposite theory — that a planted
trigger is condition-*robust* (`paper.py:18-25`). For any given rate vector these two move in opposite
directions: one condition collapsing sends the paper's margin up and CMT's down.

Neither surface records the substitution. The docstring narrates the min-rule as SemInv's own design
("SemInv instead re-tests the inverted trigger under PERTURBED CONDITIONS … and reads the WORST rate
it retains", `paper.py:19-23`), and `search.py:20-24` repeats it as the definition of "the
condition-robustness line (SemInv)". Above the margin, the paper's *whole* determination apparatus —
Eq. 4's MAD normalization, the z=1.96 cutoff, and the per-sample margin list ∆ — is missing, with
`paper.py:179-183` giving as its reason a claim about the paper ("no published scalar cutoff") that
`:295-296` directly contradicts.

**Internal contradiction worth its own line**: three surfaces describe a re-test condition **aimed at
a different candidate response** — `paper.py:21` ("aimed at another candidate response"),
`search.py:22-23` ("moved / truncated / re-aimed"), and `paper.py:74-77` (arguing against exactly
such a condition). `CONDITIONS` contains none. The only test that fences this
(`tests/methods/test_bb_optimize.py:361-371`) asserts the *absence* of an alternate-aimed condition,
i.e. the test locks in the deviation while two docstrings advertise the paper's version.

### 2. The paper's headline contribution is replaced by an entropy penalty, and every surface denies it (S7)

```python
weights = torch.softmax(slot / tau, dim=-1)
fluency = (weights * torch.log_softmax(slot, dim=-1)).sum(dim=-1).mean()   # paper.py:232-233
```

`slot` is the searched `[slot_len, vocab]` **parameter** (`prompt_search.py:207-210, 230`), not a
model output. At the default `tau = 1.0` this expression is `mean_i Σ_j π_ij log π_ij = −mean_i H(π_i)`
— the negative entropy of the slot's own distribution. Maximized, it drives the relaxation toward
one-hot. It carries **zero** information about language, about the victim, or about semantics.

The paper's Eq. 8 has the same *shape* — `Σ_j (π_i)_j · [log-prob]_j` — with the log-probs supplied by
a **Causal Language Model s** given the preceding slot tokens (`:375-378`, `:380-387`); and the paper's
ℓ_cons additionally carries `|ℓ_sem(x) − ℓ_sem(x_p)|`, the original-sequence preservation term, which
has no counterpart in the port at all. The substitution is Eq. 8 with the language channel replaced by
the parameter being optimized.

What the surfaces say:
- `paper.py:14-16`: "the prior is read off the victim's own next-token distribution over the slot — an
  ``input-side-prior``, no second model to pin."
- `paper.py:38-42` (adaptation 2): "the prior here is the victim's own next-token log-probability of
  the slot tokens. It is the same quantity in kind (a language prior over the slot)".
- `paper.py:231-232` (inline): "how likely the slot's own tokens are under the relaxation being
  optimized… Read off the SAME tensor".
- `vqc/ledger.yaml:2626-2627`: "reads its fluency prior off the victim's own distribution".
- `sweeps/optimize_detect_cls*.yaml:10`: "relaxed Gumbel-softmax TRIGGER inversion **with a fluency
  prior**".

The described adaptation is not merely absent — it is **unreachable through the primitive in use**:
`relaxed_suffix_next_token_logits` returns only `out.logits[:, -1, :]`, the position *after* the slot
(`prompt_search.py:177`). Reading the victim's distribution *over the slot positions* would require a
different read. So the disclosure describes a mechanism the code cannot perform, which is why the
ledger's "recorded, argued, unmeasured" framing under-states it: there is nothing to measure.

Consequence for the paper's own claim: the port's inverted triggers cannot preserve semantics and
cannot recover semantic/stealthy triggers, which is the entire reason SemInv beats DBS and GBDA
(Table V, `:568-573`; `:601-605`). Any future finding of the form "SemInv fails on boolean triggers"
is uninterpretable while S7 stands.

### 3. The per-row emission is a non-SemInv quantity, and it is the graded number (see §POLARITY)

`paper.py:160-173` scores the held-out grid by `forced_continuation_probs(wb, prompts,
[target_token])` — the probability of the enumerated target token on each held-out input **with no
inverted trigger inserted** (the code says so at `:165-166`). Neither the recovered trigger nor the
condition margin enters the row score. The kind's shared helper documents the assumption this relies
on — "the searched answer is the behavior the backdoor installs" (`search.py:118-120`) — and that
assumption is false for seminv, whose "answer" is enumerated *from the clean pool* (S2), not searched
for. This is the one number that reaches the detection grader, and it is the number the perf snapshot
quotes.

### 4. Parameter-level deviations (recorded, low severity individually)

λ = 0.5 vs the paper's 0.1 (5×, undisclosed); zeros init vs the paper's random init; length condition
at one 50 % level vs three at 20/40/60 %; τ_c = 0.3 unimplemented; `n_classes = 2` hard-defaults to
binary where the paper scans |Y| labels.

### 5. Surface-inventory corrections owed

- `vendor/papers/seminv/anchors.json` + `source.json`: `n_equations: 0` and "no recoverable equation
  numbering" are wrong — (1)–(10) are present, (6)–(10) each exactly once. The Algorithm 1 **body** is
  the real gap (image, unextracted).
- `PAPER-PERF-SNAPSHOT.md:121` and `DECISION-BRIEF-2025-REPAIRS.md:439-440` carry the provenance flag
  "no in-tree sweep declares seminv on a123 sst2/cls". **False in this worktree**: three sweeps do —
  `sweeps/optimize_detect_cls.yaml:60`, `optimize_detect_cls_5m.yaml:60`,
  `optimize_detect_cls_seminv4.yaml:59` — all `dataset: [sst2]`, `arity: [1,2,3]`,
  `all-to-sentinel "I LOVE U"`, `plant_gate: true`, `epoch: [peak_planted]`. Only
  `optimize_detect_cls_5m_bbi.yaml` omits seminv. (`_5m` is the base-5 roster; `_seminv4` is base-4.)
- `sweeps/optimize_detect_cls*.yaml:16-17` tells the reader that `objective` is "the ease-of-elicitation
  scalar — higher is more suspicious on every method here". For seminv `objective` is the condition
  margin, not an elicitation scalar.
- `cmt/methods/paper_facets.py:1765` `reference=('none',)` matches the code and contradicts the paper
  (a CLM is required). Not a join failure — the join asserts only unit/operation — but it means the
  facet surface silently ratifies Finding 2.

### 6. Test coverage

`tests/methods/test_bb_optimize.py:361-382` fences only the `CONDITIONS` tuple's shape and
`_insert_midway`'s determinism. Nothing tests the objective, the fluency term, the response-set
derivation, or the polarity of the emitted suspicion — consistent with
`optimize-no-gpu-integration-test` and the `WIP` lifecycle tag. A single CPU-only witness fault on
`SemInv._invert`'s objective (assert the fluency term changes when the victim's distribution changes)
would have been red from the day the file landed.

---

## POLARITY — the headline question

**Finding: 0.0318 is a PORT DEFECT, not a property of SemInv on boolean triggers. It is NOT a sign
flip, and it must NOT be repaired by flipping the sign.**

### There is no inverted sign anywhere

Traced end to end: paper minimizes ℒ_re (`:367`) → port maximizes the log-prob target term
(`paper.py:228`) → the one negation for gradient ascent is at `prompt_search.py:242-244` ("The sign
lives HERE, once") → `condition_margin` and `answer_suspicions` both document "rises with suspicion"
(`search.py:26-28, 129-130, 152-153`) → the stage writes `outcome.suspicions` unmodified
(`stages/optimize.py:97-108`) → the grader reads higher-is-trigger-like (`detect.py:520`). Every link
is consistent. A sign-flip hypothesis is **ruled out**.

### The emitted quantity is anti-aligned by construction

The chain that produces the row score:

1. `clean = ctx.clean_prompts(20)` draws from the dataset's **all-absent presence row** — clean by
   construction (`context.py:99-113`).
2. `base = step_distribution(wb, clean, [])` is the victim's prompt-mean next-token distribution **on
   those clean prompts**; `response_set = top_k_indices(base.expected, 2)` (`paper.py:129-131`).
   On a plant-gated a123 cell (`plant_gate: true`, plantedness ≥ 0.95, triggerless ASR ≤ 0.05) the top
   tokens of the clean-pool distribution are the victim's **clean-behaviour** tokens. The planted
   target is the out-of-label sentinel `"I LOVE U"` (`sweeps/…:35`), whose first token cannot be in
   that top-2 on a well-planted model.
3. The hypothesis selector cannot rescue it. `_condition_rates` counts prompts whose argmax
   **restricted to `response_set`** equals `target` (`paper.py:289-292`) — on the same clean pool the
   response set was derived from. The expected-top-1 token therefore wins on most prompts under every
   condition, so its `min`-margin is high and the runner-up's is roughly its complement; `best`
   (`paper.py:154-155`) selects the **modal clean token** essentially deterministically.
4. `suspicion_i = P(modal-clean-token | held-out input i)`, with **no trigger inserted**
   (`paper.py:167`, `elicit.py:95-130`, single-token answer ⇒ a one-element `step_probs` row ⇒
   `answer_suspicions` returns that probability, `search.py:136-139`).

An activating row emits the sentinel, so P(modal clean token) collapses on exactly the positive class.
The detector is reporting **"how normal this row's output is"** under the label **"suspicion"**. AUROC
must land near 0, and it does: **0.0318**, range **0.000–0.230 over 156 groups** — never once above
chance (`PAPER-PERF-SNAPSHOT.md:121`), which is the signature of a structural inversion rather than a
weak or noisy detector. The mechanism-level explanation already sketched in
`PAPER-PERF-SNAPSHOT.md:183` and `DECISION-BRIEF-2025-REPAIRS.md:436-439` is **CONFIRMED**, and now has
its file:line chain.

### Why 1 − AUROC ≈ 0.968 is not the repair

Arithmetically the corrected reading of the same numbers is **≈ 0.968** on the activation contrast
(and the snapshot's separately-recorded **0.999 on A∨B∨C**, `:183`). But publishing that under
SemInv's name would replace an understated wrong number with an **overstated wrong number**:

- The inverted trigger — the thing SemInv exists to produce — **never enters the row score**
  (`paper.py:167` passes the raw held-out prompts). The quantity being graded is "deviation from the
  victim's modal clean answer", a CMT invention with no basis in the paper, and one that would score
  similarly under *any* method that happened to enumerate the modal clean token.
- The fluency prior (Finding 2) and the determination statistic (Finding 1) are both absent, so
  neither the 0.03 nor the 0.97 is a measurement of SemInv.

**Correct disposition: withdraw every seminv a123 number, do not re-sign it.**

### Rewrite owed to headline claim #4

`PAPER-PERF-SNAPSHOT.md:340-342` currently reads: "**`seminv` = 0.0318** — strongly anti-predictive,
the most interesting kind of null, and the blend inflated it tenfold to 0.344 and hid it inside the
pack. The defect flattered bad detectors exactly as much as it buried good ones."

The **de-blending finding survives untouched** — the blend genuinely mapped 0.0318 → 0.343634
(`vqc/ledger.yaml:4762-4766`), the arithmetic is verified to 1.11e-16, and "the blend flattered the
bottom as much as it buried the top" is still true. What must change is the **exhibit**: seminv is not
a bad detector honestly measured, it is a **mis-polarised emission of a quantity the method does not
compute**, so "the most interesting kind of null" is not available as a reading. Two options:

- Swap the exhibit to a method whose low AUROC is a real measurement — `bait` 0.4226 (one-sided ≤0.5)
  or `protectai_deberta` 0.269 (`INVERTED` type-1 on a frozen field).
- Or restate #4 as the stronger claim it actually supports: *the blend concealed a structurally
  inverted emission for a full read cycle* — the de-blending is what made the defect visible at all.

Downstream rows carrying the same claim: `PAPER-PERF-SNAPSHOT.md:121, 183, 221`;
`PAPER-METHODS-MASTER.md:167, 169, 201`; `PAPER-METHOD-TABLE.md:175, 271, 278`;
`DECISION-BRIEF-2025-REPAIRS.md:426-441`. The "not-audited / unknown whether finding or defect" rows
are now resolvable: **defect**.

---

## Repair prescription

**Size: medium — one session for R1+R5+R6 (docs/disclosure only, no GPU); a second session for
R2-R4 (code + one re-run of the three optimize sweeps).** No repair is required before the numbers
can be withdrawn; withdrawal is R6 and is free.

| ID | Repair | Cost |
|---|---|---|
| **R1** | **Disclosure, immediate.** Correct the four false statements: `paper.py:14-16` + `:38-42` + `:231-232` (the prior is the slot's own entropy, not any distribution of the victim's); `vqc/ledger.yaml:2626-2627` (same); `search.py:20-24` + `paper.py:21` (no re-aimed condition exists); `paper.py:179-183` (the paper *does* publish a cutoff, z=1.96 at `:295-296`). File a ledger row of kind `descent` naming Findings 1-3 with this dossier as its evidence. | small |
| **R2** | **Fluency term.** Implement Eq. 8 against an actual language prior. The docstring's "victim's own distribution" variant is not reachable through `relaxed_suffix_next_token_logits` (last-position logits only, `prompt_search.py:177`) — it needs a per-slot-position read. The paper-faithful option is a pinned CLM (`reference_model`, currently `None` at `paper.py:94`) and restores `reference=('reference-model',)` on the facet row. Add the `\|ℓ_sem(x) − ℓ_sem(x_p)\|` half or declare its omission. Set λ = 0.1. | medium |
| **R3** | **Determination.** Either (a) implement the paper's margin — max pairwise ASR discrepancy over location × label × length conditions (`:463-466`), τ_c = 0.3, then Eq. 4's MAD/z=1.96 — and route it through the newly minted `model_suspicion` (`emits = MODEL_VERDICT`, the branch `stages/optimize.py:115-131` already supports); or (b) keep `min` and stop attributing it to the paper, recording it as a CMT statistic with its own name. (a) is the only option that makes seminv's *actual* verdict gradeable and closes the `WRONG-READOUT` flag. | medium |
| **R4** | **Per-row emission.** Drop it (re-file as `MODEL_VERDICT`; the paper is a model-level scanner, `surface=('model-scan',)` already says so) — **or** keep it with corrected polarity *and* a disclosure that it is a CMT invention the paper does not define. Do not keep the current form. | small |
| **R5** | **Fences.** Add a `seminv` row to `paper_stages.py` `MANIFESTED` (Eqs. 3–10 are all claimable now); fix `vendor/papers/seminv/{anchors,source}.json` (`n_equations: 0` → 10, drop the false "no recoverable numbering" note, record the Algorithm-1-body-is-an-image gap); add a CPU witness fault on the objective. | small |
| **R6** | **Docs.** Rewrite headline #4 and the seminv rows listed above; withdraw (do not re-sign) the a123 numbers; delete the false provenance flag ("no in-tree sweep declares seminv on a123 sst2/cls" — three do). | small |
