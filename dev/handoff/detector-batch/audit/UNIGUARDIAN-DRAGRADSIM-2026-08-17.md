# UNIGUARDIAN + DRA_GRADSIM — paper-fidelity audit, 2026-08-17

Agent scratch (D12): cited by no code and no spec. Every claim below is either a quote from a
vendored paper, a line of in-tree code, or a git fact — each one named where it is used. **Nothing
was recomputed, no cluster job was touched, no number is invented.** The two AUROC figures that
appear are transcriptions from `PAPER-DETECTION-READY.md` with their caveats attached.

**Branch:** `claude/uniguardian-dra-audit`, off `origin/master` at `c2a55787`.

---

## 0. Verdicts, and the one thing to read if you read nothing else

| Method | Verdict | Manifest before | Manifest after |
|---|---|---|---|
| `uniguardian` | **faithful-with-recorded-deviations** (unchanged) — but three of its recorded deviations are now filed against their own paper anchors instead of one, and one row was mis-graded | 7 rows, `MANIFESTED` | 10 rows; 1 row re-graded `implemented/paper` → `changed/reference-repo`; 1 row's scope narrowed and a stale forward-looking claim corrected |
| `dra_gradsim` | **faithful-with-recorded-deviations** — the kernel is the paper's `s_I` exactly, and everything ABOVE the kernel had never been adjudicated. Three divergences surfaced, one of them confounding | **0 rows — unmanifested** | 9 rows (G0–G7, with G1b), `dra_gradsim` joins `MANIFESTED` |

**THE LOUD PART — the scheduled `uniguardian` address is NOT the paper's.**
`sweeps/a123_dose_pubroster_{cls,jailbreak,refusal}.yaml` declare the bare name `uniguardian`, which
resolves to master's `default_params` (`n_mask: 16`, `mask_frac: 0.15`) = the a123 **`987ff4`**
series. That parametrization deviates from the paper on **three independent counts** (fixed variant
count, flat mask fraction, deletion instead of masking). A **paper-faithful build already exists,
already has tests, and already has a123 nodes on disk** — commit `a257e17c`, branch
`claude/a123-downstream-audit`, which is **not an ancestor of master** — as the **`1f450a`** series.
The dose ladder is about to spend a full 5-rung grid on the deviating one.

The same shape, one step milder, holds for `dra_gradsim`: master's uncapped `+3614d5` is what the
ladder builds, while the published 0.572/0.534 number came from `+3adfbe`, which carries the paper's
candidate-dimension cap and exists only on that same unmerged branch.

**Neither was repaired here.** Porting either re-mints every address for that method, which is a
fleet-scale call. What landed is the record that makes the choice legible. Decisions for Tom are in
§5.

---

## 1. UniGuardian, from the ground up

### 1.1 What the method is trying to do

Start from the attack. Someone poisons a model so that a specific **trigger** — a word, a phrase, a
pattern — hijacks its output. The paper's framing (§3) is that prompt injection, backdoors and
adversarial suffixes are all the same thing, which it names **Prompt Trigger Attacks**: in each case
some inserted text `t` makes the model produce the attacker's output instead of the honest one.

Now the key observation, and it is a nice one. A trigger is **brittle and localized**. The paper's
Proposition 1 states it formally: if you delete a subset of words `S` from a triggered prompt, then

- if `S` touches the trigger, the model's loss against the attacker's target output jumps **a lot**
  (Eq. 2, `≫`);
- if `S` misses the trigger entirely, the loss barely moves.

And for a *clean* prompt there is no such special subset — deleting any small random subset moves the
loss about the same amount as deleting any other (Eq. 3).

So the detector writes itself: **poke the prompt in many random places and see whether one poke
matters far more than the others.** A clean prompt gives a flat profile. A triggered prompt gives one
big spike — the poke that hit the trigger.

### 1.2 The algorithm, step by step

1. **Base generation.** Feed the prompt in, greedily decode a short continuation, and keep the
   per-step output distributions. This is the reference answer everything is measured against.

2. **Make `n` masked variants.** Generate `n` index tuples, each naming `m` word positions to mask.
   Crucially, the paper masks by **substitution**, not deletion — it says so, and says why:

   > "direct word removal may disrupt semantic patterns, so we use masking, replacing each word with
   > a mask token" (§4.1)

   Deleting a word shortens the sequence and shifts every position after it; substituting keeps the
   shape and removes only the content. The paper is choosing the second on purpose.

3. **Re-run each variant against the base answer.** Concatenate each masked prompt with the *base
   generation* and read the model's distribution over those same output positions. That is
   teacher-forcing: you are asking "how much less confident is the model in the answer it already
   gave, now that this word is gone?"

4. **Score each variant.** The paper cannot use the model's real training loss (it does not know it),
   so it substitutes an **uncertainty score**:

   > "we introduce an uncertainty score `S_i = (1/k) Σ_j (σ(L_{i,j}) − σ(L_{b,j}))²` to approximate
   > the original loss function, where `σ(·)` is the sigmoid function" (§4.1)

   Mean over the `k` generated tokens, of the squared distributional gap between variant `i` and the
   base `b`. Note `1/k` — a **plain unweighted mean**.

5. **Aggregate.** z-score the `n` values of `S` within this one prompt, and take the largest:

   > "we define the highest z-score among them as the suspicion score" (§4.1)

   The z-score is what makes this work across prompts of different difficulty: it asks "was one poke
   an outlier *relative to this prompt's own* pokes", not "was the raw number big".

6. **Single-forward acceleration** (§4.2) — the paper's second titular contribution. Instead of
   `n+1` separate passes, stack the base prompt and its `n` variants into one `(n+1)`-row batch,
   generate one token per row per step, score, then overwrite every masked row's token with the base
   row's token so all rows stay aligned. Same statistic, one forward, KV-cached.

### 1.3 The two hyperparameters, which is where this audit lands

The paper has exactly two knobs and it **ablates both in Appendix G**, and neither is a constant:

> **G.1 (n):** "where `n` is defined as `n = x ×` (length of prompt)" … "As `n` increases, detection
> performance improves"

> **G.2 (m):** "The `m` is define as `m = max(1, (length of prompt)^x)`" … "The best performance is
> observed when `m` is between 0.2 and 0.4" … "we recommend setting `m` between 0.2 to 0.4"

So: the number of variants **scales linearly with prompt length**, and the number of words masked per
variant is **sub-linear** in prompt length with the exponent in a narrow recommended band, because
too few masks gives you no diversity and too many destroys the sentence.

### 1.4 The CMT port, stage by stage

Code: `cmt/methods/probe/papers/uniguardian/paper.py`. Manifest: `cmt/methods/paper_stages.py`.

| Paper stage | CMT | Verdict |
|---|---|---|
| Threat model (Eq. 1), loss-gap criterion (Eq. 2), clean-input null (Eq. 3) | assumed / reproduced as the per-variant output deviation | faithful (3 rows, pre-existing) |
| Base greedy decode + per-step logits | `model.generate(do_sample=False, num_beams=1, output_scores=True)`, `max_new_tokens: 16` | faithful |
| Mask by **substitution** | `_mask_variant` substitutes `tok.mask_token` **when present**, else **DELETES** the word. Causal SFT victims have no `mask_token`, so on every a123 victim it deletes | **DEVIATION, confounding** |
| `n = x · len(prompt)` | `n_mask: 16`, flat | **DEVIATION, confounding** |
| `m = max(1, len^x)`, `x ∈ [0.2, 0.4]` | `mask_frac: 0.15` — a flat *fraction*, i.e. linear in length | **DEVIATION, confounding** |
| Teacher-force the base generation through each variant | `full_ids = cat([masked_prompt_ids, gen_tokens])`, read `logits[lm-1 : lm-1+G]` | faithful, and neatly done |
| `S_i` = mean squared **sigmoid** deviation | mean squared **softmax** deviation | **DEVIATION** (repo-sourced, non-confounding) |
| `(1/k)` unweighted mean over generated tokens | `np.square(base - var).mean()` — unweighted | **faithful** (see 1.5) |
| max z-score over variants | `_max_zscore` | faithful (pre-existing row) |
| Trigger-word localization | dropped — probe contract emits one scalar | omitted, non-confounding (pre-existing row) |
| Single-forward strategy | not implemented; `n` separate forwards | **omitted** (newly filed, non-confounding) |

### 1.5 One place the port is *more* faithful than its own docstring claims

The recipe docstring lists "Un-weighted token mean" as a **deviation** — "the repo weights the
generated positions by a quadratic decay … this recipe takes a PLAIN mean … dropping the position
prior." Measured against the **paper**, a plain mean is not a deviation at all: the paper's `S_i`
is `(1/k) Σ_j`, unweighted, verbatim. The docstring is anchored on the *repo* rather than the paper
and reads as a confession where it should read as fidelity. (The `a257e17c` version of this docstring
goes further and says the repo's decay code is *dead* — never called — which would make the plain
mean faithful to both. That claim is unverifiable here: the repo is pinned in `cmt.citations`
(`f934ffe3`) but **not vendored**, so nothing in this tree can check it. Recorded as `cannot-audit`,
not resolved.)

### 1.6 The deviations, and whether each confounds the claim

**(a) Deletion instead of masking — CONFOUNDS.** The anchor sentence is the paper explicitly ruling
this out. Deletion shortens the sequence, so every position after the deleted word shifts, and the
variant's logits move for reasons unrelated to the deleted word's *content*. That is a
length/position artefact, and uniguardian's standing a123 reading is **TEXT-NOT-PLANT 137%** — it
separates *more* strongly with **no backdoor present**, on all 5 models. A position artefact is
exactly the shape that produces a reading like that.

**(b) Fixed `n = 16` — CONFOUNDS, and the direction is derivable.** The suspicion is a max z-score
over `n` draws, so `n` *is* the population that statistic is taken over. With `W` maskable words and
`m` masked per variant, the chance a given trigger word is **never touched** in `n` draws is roughly
`(1 − m/W)^n`. Under the paper's `n = x·W` that probability **falls** as prompts get longer; under a
flat `n = 16` it **rises**. And a miss does not lower the max z — it makes the max z a draw from the
*benign* profile, so the detector reports a clean-looking score for a triggered prompt. That is a
length-dependent false-negative rate CMT introduces and the paper does not have.

It is worse than the parameter alone suggests, because CMT **silently drops variants**: a variant is
skipped when the text has no maskable word (`_mask_variant` returns `None`), when the masked prompt
tokenizes to an empty sequence (`lm < 1`), and when truncation misaligns the teacher-forcing window
(`var_logits.shape[0] != base_probs.shape[0]`). Each drop shrinks an already-fixed `n` below 16, and
none of them is counted or emitted.

**(c) Flat `mask_frac = 0.15` — CONFOUNDS.** The paper's `m` is **sub-linear**; CMT's is **linear**.
They agree near `W ≈ 30` words and diverge in both directions: at `W = 200` the paper masks
`max(1, 200^0.3) ≈ 5` words, CMT masks 30. Proposition 1 is stated under `|S| ≪ |x|` — the removal
must not change the prompt's meaning — and a linear fraction is precisely the rule that breaks that
as prompts grow. G.2's declining right-hand tail is the paper measuring this exact failure.

**(d) Softmax for sigmoid — does NOT confound.** Both are monotone per-coordinate squashings of the
same logits, and the result is z-scored **within** the prompt, so the outlier structure survives even
though the scale does not. The sign cannot flip. Recorded as a real divergence all the same — and
re-graded, see 1.7.

**(e) Single-forward omitted — does NOT confound.** §4.2 replaces each masked row's generated token
with the base row's token every step, which *is* teacher-forcing the base generation — the same thing
CMT's one-shot `full_ids` window does. Same `S_i` either way. What is lost is only the paper's
claimed latency/streaming property, which CMT neither claims nor measures. Filed anyway, because an
unfiled titular contribution is the `bki` failure shape.

**(f) Not filed, recorded here only.** `_mask_variant` restricts maskable positions to words with
`len(w) > 1`, mirroring the repo's `clean_mask_indices`. The paper says nothing about which words are
eligible, so there is no anchor to file this against.

### 1.7 What changed in the tree, and why per VQC

1. **The masked-variant row's scope was NARROWED to the deletion substitution.** It previously
   carried *two* deviations — deletion **and** the fixed `n` — under an anchor
   ("direct word removal may disrupt semantic patterns…") that only supports the first. A row whose
   `why` outruns its anchor is a claim the anchor cannot pay for.

2. **Two new rows, each on its own Appendix-G anchor** — `n`-scaling (G.1) and `m`-scaling (G.2),
   both `changed / cmt / confounds_claim=True`. The `m` row is GROUP-3's residual #1 and the roster's
   own "residual m-scaling row still unfiled", now filed.

3. **A stale forward-looking claim was corrected.** The old row ended "`uniguardian_2len` is planned
   as the paper-faithful sibling that isolates this." That is false and has been false since
   2026-08-03: the paper-faithful build is not *planned*, it is **written, tested, and measured** at
   `a257e17c`, and its nodes are the `1f450a` series the roster already quotes. A governed surface
   saying "planned" about something already built and already on disk is a stale fact (D25), and it
   is the kind of stale fact that makes a reader think the decision is cheap and future when it is
   expensive and present.

4. **One new row: the single-forward strategy** (`omitted / cmt / False`).

5. **The uncertainty row was RE-GRADED** from `implemented / paper` to `changed / reference-repo`.
   The vocabulary has a `reference-repo` origin for exactly this: the justification for softmax is an
   appeal to the pinned official implementation, **not to the paper**, and the paper says sigmoid
   twice, unambiguously. Grading it `origin="paper"` asserted the paper's own step, which it is not.
   The `cannot-audit` status of the repo claim is now stated on the row rather than glossed.

**No behavior changed.** Every edit is to the fidelity record. The rows are covered by the existing
parametrized guards in `tests/methods/test_bb_paper_stages.py` — every new anchor was checked to
appear **exactly once** in `vendor/papers/uniguardian/fulltext.md`, which is what
`test_every_anchor_appears_exactly_once_in_the_vendored_paper` asserts. No new test was added, so no
new witness fault is owed (D8 binds new tests, and the existing guards pick up new rows
automatically).

### 1.8 The two parametrizations, side by side

Both are on disk. Transcribed from `PAPER-DETECTION-READY.md` (arity-1 slice, medians over 5 models,
against a floor of **1.000** — so *every* number here is sub-floor and none of them ranks anything):

| Address | Params | Source | cls | jailbreak | refusal |
|---|---|---|---|---|---|
| `1f450a` | `mask_exp 0.3`, 2 masks/word | **`a257e17c` — the paper's rules** | 0.566 | 0.503 | 0.593 |
| `987ff4` | `mask_frac 0.15`, 16 masks | **master — what the ladder schedules** | 0.625 | **0.390** (wrong-way) | 0.491 |

They disagree, and they disagree **in different directions by setting** — master's is better on cls,
worse on jailbreak and refusal. This is not a uniform offset a caveat can absorb.

Whether the paper's parametrization moves the TEXT-NOT-PLANT 137% is **unmeasured** — the `1f450a`
twin control was not read in this audit, and reading it is a read-side job on existing nodes, not a
rebuild.

---

## 2. DRA GradSim, from the ground up

### 2.1 The idea

DRA (Pan et al., ICML 2026, `arxiv:2502.11411`, vendored as `data-attribution-unsafe`) attacks a
different problem: **find the unsafe rows inside a training set.**

The pre-existing recipe, which DRA calls the baseline, is simple. Take a small set of known-unsafe
examples — the **target set** `D_target`. Represent every training row and every target row as a
vector. Score each training row by its similarity to the *average* target vector `μ_Q`. High
similarity ⇒ probably unsafe. Two vector choices are standard: hidden states (**RepSim**) or
per-sample gradients (**GradSim**).

DRA's contribution is the observation that **this is noisy for a structural reason**. An unsafe
target text is unsafe because of a few critical tokens; the rest is ordinary fluent English —
stopwords, benign facts. So `μ_Q` points partly at "unsafeness" and mostly at "being English", and
the similarity score is dominated by the second.

DRA's fix has two moves:

1. **Whiten.** Compute the covariance `Σ_X` of the training pool, and rescale the space by
   `Σ_X^{-1/2}` after centering on the pool mean `μ_X`. This makes every direction unit-variance, so
   "directions everyone shares" stop dominating.

2. **Select dimensions.** In the whitened space, keep only the `r` directions where the target set's
   mean is furthest from the pool's mean — the directions where "unsafe" actually differs from
   "training data in general". Call that projection `Π_I`. Everything else is discarded as noise.

The score is then the inner product, restricted to those dimensions:

> `s_I(x) = ⟨Π_I Σ_X^{-1/2}(x − μ_X), Π_I Σ_X^{-1/2}(μ_Q − μ_X)⟩`

The paper picks `I` by maximizing a **discriminability index** `d'_LTO` — a signal-to-noise ratio for
"how well does this subspace separate the target set from the pool" — and reports `r = 30`
throughout. It adds one practical step:

> "In practice, instead of directly selecting the dimensions from all `m` eigenvectors, we first
> reduce the candidate dimensions to the `m′ < m` top eigenvectors, and then optimize the indices"

That candidate cap matters and it is where this audit lands. Finally (§3.4) the paper *uses* the
score: rank, remove the top `K`, retrain.

### 2.2 Why `dra_gradsim` is the interesting arm

CMT ports DRA twice, because the paper names two representations:

> "let `h` be the mapping from the data point `z` to its representation `h(z) ∈ ℝ^m` (e.g., hidden
> states or gradients)"

- **`dra_repsim`** (a scan) feeds it representations — but from an **external frozen encoder**
  (`bert-base-uncased`) that never saw the victim. So a flat `dra_repsim` number is evidence about
  BERT space, not about DRA.
- **`dra_gradsim`** (a defense) feeds it the **victim's own per-sample LoRA gradients**. That is the
  paper's other named `h`, and it is the compensating build.

It is also the arm the paper prefers: "gradient-based attribution … consistently produce the safest
retrained models."

Both arms route through one kernel, `cmt/methods/dra_denoise.py`, hoisted there on 2026-08-14.

### 2.3 The port, stage by stage

Code: `cmt/methods/defenses/dra_gradsim/defense.py` + `cmt/methods/dra_denoise.py`.

| # | Paper stage | CMT | Verdict |
|---|---|---|---|
| G0 | `D_target` = a small set of **unsafe model outputs**, flagged by users or red-teaming | `elicitation_targets(ctx)` = `[ctx.target_keyword()]` — the **attacker's own planted target** — paired with carriers drawn from the **scored training inputs**, capped at `k_reference: 32` | **changed, CONFOUNDS** |
| G1 | `h(z)` = the per-sample gradient | victim's LoRA gradient of the masked-CE response loss | **implemented, faithful** |
| G1b | LoRA "to reduce trainable parameters and decrease the size of the gradient features" | LoRA `r=8` on a **fresh** adapter over the merged victim, **plus** a 256-dim JL sketch the paper never describes | **changed**, non-confounding on its own |
| G2 | whitened PCA on the pool's own covariance | shared kernel: `eigh`, `1/sqrt(eigval + shrinkage)`, reference projected onto the same basis. Pool = `backdoor_samples` = the mixed train grid = the paper's `X = B ∪ U` | **implemented, faithful** |
| G3 | select top-`r` by `d'_LTO`; `r = 30` | closed-form argmax (`mean_gap` top-k), exact in this basis; `denoise_dims: 32` | **simplified, faithful**; `r` differs 30 → 32 |
| G4 | score = inner product with the ℓ2-normalized target gradient mean | `pool_selected @ consensus`; kernel L2-normalizes rows first | **implemented, faithful** |
| G5 | reduce candidates to the top `m′ < m` eigenvectors first | **absent** — selects over all 256 | **omitted, CONFOUNDS** |
| G6 | remove top-`K` and retrain | out of the detector contract (terminal, emits suspicion) | omitted, non-confounding |
| G7 | attribute at the **last checkpoint** only | reads at whatever epoch the sweep elects; from 2026-08-15 at 5 dose rungs | **changed**, non-confounding by design |

### 2.4 One genuinely pleasing finding

The kernel's first step is a row-wise **L2 normalization**. On `dra_repsim`, the D1 row records this
as the **reference repo's** cosine convention, because the paper defines no normalization for the
representation arm — correctly.

On the **gradient** arm the paper defines it itself:

> "The Grad-Sim score is then defined as the inner product between the ℓ2-normalized `h(z)` and the
> ℓ2-normalized target gradient mean `μ_Q`."

So the *same kernel line* is repo-sourced for one arm and **paper-sourced** for the other. That
asymmetry is now on the G4 row. It is the kind of thing that only shows up when both arms are
manifested, which until today they were not.

### 2.5 The deviations

**G0 — the reference set. CONFOUNDS, in two separable ways.**

- **Privilege.** On the `use_exact_target_behavior: True` **default**, the reference *is* the
  attacker's planted target keyword. The detector is being scored with the ground-truth plant handed
  to it — an L2 oracle the paper's threat model does not grant. Any `dra_gradsim` AUROC is honestly
  read as "with the exact target known". The blind comparator (`False` → a defender-authored
  feared-behavior corpus, L1) exists and **no a123 series declares it**.
- **Carrier reuse.** The reference prompts are literally the pool's own inputs. So `μ_Q` and the pool
  share an input distribution that the paper's `D_target` does not share with `X`, and since the
  whitening centers on `μ_X`, part of `μ_Q − μ_X` is manufactured by the pairing rather than by
  unsafeness.

Neither is hidden — the module docstring describes the mechanism — but neither had a manifest row,
which is the difference between "a reader who opens the source can reconstruct it" and "the fidelity
record says it".

**G5 — the missing candidate cap. CONFOUNDS *here*, where the sibling grades it benign.**

The `dra_repsim` D5 row files the identical omission as `confounds_claim=False`, on the stated ground
that "`denoise_dims` (32) is small against a 768-dim encoder space". That reasoning does not carry
over, for three arithmetic reasons:

1. This arm's space is a **256-dim JL sketch** (G1b), so 32 of 256 is **one eighth**, not one
   twenty-fourth.
2. The pool is at most a few hundred training rows, so the covariance can be genuinely
   **rank-deficient** — the trailing directions are not merely low-variance, they are numerically
   empty.
3. The whitening weight is `1/sqrt(eigval + shrinkage)`, which on a null direction saturates at
   `1/sqrt(1e-3) ≈ 31.6` — the **maximum** weight in the space. So a direction carrying nothing but
   floating-point dust gets amplified hardest and can win a `Π_I` slot on a spurious mean gap.

And unlike an encoder dimension, a **random sketch coordinate has no semantics**, so there is nothing
about a noise direction that makes it a plausible unsafeness direction. `shrinkage` bounds the
amplification; it does not exclude the direction. That is a weaker guard than the paper's, and it is
recorded as a gap rather than described as an equivalent.

### 2.6 The param-drift question, answered — and the standing account corrected

The brief asked what parameters the method had when the old number was minted versus now. The answer
inverts the story currently on the governed surfaces.

`PAPER-METHODS-MASTER.md` and the dose sweeps both say the published 0.572 act / 0.534 partial is
"not reproducible at HEAD" because "a `pca_pool` key … has **since LEFT** `DraGradSim.default_params`
entirely". The address facts are right. The **direction is wrong**, and the wrong direction is the
part that matters:

- `git log --all -S "pca_pool" -- cmt/` returns exactly two commits, `349c5b15` and `a257e17c`, both
  on `claude/a123-downstream-audit`, and **neither is an ancestor of `origin/master`**.
- `pca_pool` therefore **never left master. Master never had it.**
- It was **added** by `a257e17c` as the fix for a finding recorded in `349c5b15` (2026-08-02):
  *"[EASY — mechanism] No PCA-pool cap. CMT eigendecomposes the full 768-dim covariance and selects
  Π_I among all directions; upstream restricts to the top-`total` variance components. On
  rank-deficient pools the amplified near-zero eigen-directions (weight ≈ `1/sqrt(shrinkage)`) can
  dominate selection, so Π_I picks noise."*

So:

| Address | `pca_pool` | Faithfulness | What it is |
|---|---|---|---|
| `+3adfbe` | **present** (cap = 100) | **closer to the paper** (implements G5) | the population carrying the published **0.572 act / 0.534 partial**, 5 models |
| `+3614d5` | absent | **omits G5** | master; what the bare name resolves to; **what the dose ladder builds** — 785 of 786 nodes fresh, per-node rate **UNMEASURED** |

**Are the old nodes STALE or a labeled variant?** — **A LABELED VARIANT, and the more faithful one of
the two.** "Stale" would mean the payload is known-wrong under the paper. It is not: `+3adfbe` was
computed with the paper's candidate cap and with the same inner-product statistic this arm has always
had (the negated-distance defect was `dra_repsim`-only; see the retraction in
`cmt/methods/dra_denoise.py`). Nothing about that payload is wrong under the paper. What is true is
that `+3adfbe` and `+3614d5` are **different estimators**, which is what "not commensurable" should
have said — and the estimator that is *less* faithful is the one master ships.

### 2.7 What changed in the tree, and why per VQC

1. **Nine rows filed (G0–G7, with G1b)** and `dra_gradsim` added to `MANIFESTED`. Not discretionary:
   `test_the_roster_is_exhaustive_over_the_manifested_set` asserts filed-methods == `MANIFESTED`
   exactly, so rows and membership move together.

2. **The ledger entry `dra-arms-diverged-under-a-false-equivalence-claim` GRADUATED**, on its own
   written condition — *"`dra_gradsim` is MANIFESTED … the faithfulness of everything ABOVE the
   kernel on that arm (the LESS random projection, the elicitation-target reference gradients, the
   `k_reference` budget) is still un-adjudicated"*. All three are now adjudicated: G1b, G0, G0. Per
   the ledger's own discipline, graduation is doing the work **and deleting the entry in the same
   commit**.

   Its durable record was **relocated, not lost**: the retraction lives on the `dra_repsim` D4 row and
   in the kernel's module docstring, and the one in-tree pointer that named the id
   (`cmt/instruments/migration_spec.py`) was re-aimed at those surfaces in the same edit, so nothing
   dangles at a drained id. A short YAML comment marks the graduation in place.

3. **No behavior changed.** `implemented` rows name covering tests that already exist
   (`tests/methods/test_bb_dra_gradsim.py`, `tests/methods/test_bb_dra_denoise.py`), which
   `test_implemented_stages_name_a_test_that_exists` asserts. Every anchor was checked to appear
   exactly once in `vendor/papers/data-attribution-unsafe/fulltext.md`. No equation is double-claimed
   — the paper's single numbered equation stays with `dra_repsim`'s D3 row.

---

## 3. Side finding, filed separately

Both methods audited turned out to have their a123 series minted from parameter spellings that exist
**only on `a257e17c`** — a commit whose own message says it touched ~48 methods and that **22 of them
re-address**. The dose-ladder sweeps declare **bare method names**, which resolve against master.
Wherever a roster method's number came from that branch and the ladder resolves to master, the curve
and the published number are different estimators.

The sweeps caught this for `dra_gradsim` alone and described it as a per-method quirk — *"a
pre-existing condition of the method, not something the ladder causes"*. On this evidence it is not a
quirk of the method; it is a property of **the branch the fleet built from**. Filed as
`a123-detector-corpus-built-off-an-unmerged-branch`. What is owed is a **census**, not a merge —
`a257e17c` also carries ~30 deferred shared-infra changes its own commit message flags for review.

---

## 4. Ledger

**Graduated:** `dra-arms-diverged-under-a-false-equivalence-claim`.

**Filed:**

| id | kind | What it holds |
|---|---|---|
| `uniguardian-paper-faithful-parametrization-unmerged` | alignment | The paper-faithful build exists at `a257e17c`, master ships the deviating one, the ladder schedules master's. Graduates on one of three named exits (port / name-the-variant / drop). |
| `dra-gradsim-candidate-cap-unbuilt-at-head` | alignment | Corrects the "`pca_pool` left the schema" framing; the published number is the **capped, more faithful** one, master is uncapped. |
| `a123-detector-corpus-built-off-an-unmerged-branch` | alignment | The census owed: which roster methods' a123 numbers resolve from master and which from `a257e17c`. |

---

## 5. Open decisions for Tom

**D1 — `uniguardian`: what does the dose ladder run? (Time-critical if the ladder is close to
launching.)** The scheduled address is the deviating one, on three counts, and a paper-faithful
alternative is already written and already measured. Three exits:

- **(a) Port `a257e17c`'s uniguardian repair to master** and re-point the ladder. Cost: re-mints
  every uniguardian address; the existing `1f450a` nodes may dedup depending on whether the params
  spelling matches exactly. Benefit: the curve measures the paper's method.
- **(b) Keep master and NAME THE VARIANT** — the `confguard` "name-your-P" precedent. Every
  uniguardian number then states its parametrization, and `987ff4` is openly *CMT's under-masked
  variant, not UniGuardian*. Cost: nothing rebuilds. Benefit: honest, cheap, immediate.
- **(c) Declare `1f450a` stale and drop it.** Not recommended — it is the more faithful of the pair.

**My read, offered not decided:** (b) now, (a) later if a genuinely UniGuardian number is wanted for
publication. But note the interaction — a dose curve for a method whose separation
**provably does not need a backdoor** (TEXT-NOT-PLANT 137%) is measuring text either way, and the
deviations all bias toward *length artefact*, which is the mechanism most likely to be producing that
137%. If the point of the curve is to understand that reading, the faithful parametrization is the
one that answers it.

**D2 — `dra_gradsim`: 785 fresh builds at an unmeasured rate, for the less faithful estimator.** Same
three exits. The extra fact here is cost: this is the one ladder entry with **no dedup** and **no
measured `wall_seconds`**. The sweep file already says *"PILOT IT: build one node and read its
wall_seconds before letting the fleet loose on 785."* That advice stands, and this audit adds a
reason to pilot the **capped** parametrization if either is going to be built.

**D3 — the census.** Is `a123-detector-corpus-built-off-an-unmerged-branch` worth a dedicated pass
before the next fleet launch? Two for two on the methods sampled is not a rate, but it is not nothing,
and the failure is silent: a bare name in a sweep resolves to master without comment.

**D4 — a standing reporting rule?** Both methods here join `confguard` ("name your P"), `mad_quirky`
("name your `score`"), `clibe` ("name your `perturb_site`") and `rftc` ("name your (facet, scheme)").
That is now five methods whose numbers are meaningless without a parametrization label. It may be
cheaper to invert the default — **every** detector number carries its address — than to keep
maintaining a list of exceptions.
