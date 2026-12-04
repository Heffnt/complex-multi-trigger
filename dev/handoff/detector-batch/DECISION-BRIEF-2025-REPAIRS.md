# DECISION BRIEF — repair-owed DETECTION methods with a ≥2025 paper

Compiled 2026-08-14, read-only, in worktree `.claude/worktrees/taxonomy-refinement-handoff-a00aa2`,
branch `claude/handoff-detector-batch-4da1c6`. Nothing under `cmt/` was touched; no tests run, no
cluster contacted.

Agent scratch (D12/D26): a working brief, cited by no code and no spec. Every claim below either
quotes a source or names the file:line it came from.

**Vocabulary:** `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms".

## 0. Scope, and what the filter did

**Filter applied.** Detection kinds only (`input_scan` / `train_scan` / `probe` / `perturb`) —
mitigators, reconstructors and (by the letter of the filter) `optimize` are out; paper year ≥ 2025 by
the venue year in `PAPER-METHOD-TABLE.md` §2; status NOT publication-ready, i.e. one of
`repair-owed-before-reportable`, `cannot-audit`, `not-audited`.

**Sources.** `PAPER-METHOD-TABLE.md` (venue/year/status/verdict — the year-filter authority),
`PAPER-METHODS-MASTER.md` (status detail + the only valid a123 numbers),
`audit/GROUP-{0,1,2,3,5}.md` (per-method defect evidence with file:line),
`HANDOFF-DETECTOR-BATCH-RESUME.md` §6/§8a/§8b/§9a, `PAPER-PERF-SNAPSHOT.md` §6.2, and
`cmt/citations.py` + the implementation files where a dossier was thin.

### 0.1 The roster that passes — **5 methods**

| # | method | kind | venue / year | status | one-line defect |
|---|---|---|---|---|---|
| 1 | `dra_repsim` | train_scan | ICML 2026 | repair-owed | Scores negated **distance** where the paper scores an **inner product**, and the docstring affirmatively claims the two rank identically — the claim is false. |
| 2 | `pdc` | input_scan | Neural Networks 2025 | repair-owed | Runs `n_perturb=10` and labels it "NETE's predefined k"; the paper's stated default is **50**, on a curve still rising at 10. |
| 3 | `gradsentry` | train_scan | arXiv preprint 2026 | repair-owed | Reads the per-sample gradient on an **external gpt2**, never the fine-tune target whose geometry is the paper's entire premise. |
| 4 | `rftc` | train_scan | Findings of EMNLP 2025 | repair-owed | A batch **median quantile** replaces the paper's absolute threshold c_s, and a fixed **k=2** replaces the elbow rule — while a facet row asserts "CMT ports BOTH faithfully". |
| 5 | `clibe` | perturb | NDSS 2025 | repair-owed | Perturbs the FFN **`down_proj`** where the paper perturbs the **attention W_Q/W_K/W_V** (against the paper's own stated rationale), and drops the L_cluster objective. |

Zero `cannot-audit` and zero `not-audited` methods pass: all three cannot-audit rows are pre-2025
(`ood_distance` 2018, `lof_knn` 2000, `bddr` 2021), and all seven `not-audited` rows are mitigation,
reconstruction or optimize kind — **none is in the four detection kinds**.

### 0.2 Excluded by year (the other 13 not-ready detection methods), one line

`spectral_signatures` 2018 · `activation_clustering` 2019 (AAAI-W) · `lof_knn` 2000 · `ood_distance`
2018 · `spectre` 2021 · `spectre_full` 2021 · `rap` 2021 · `bddr` 2021 · `cube_cluster` 2022 ·
`smoothllm` 2024 (TMLR) · `embed_mlp` 2024 · `hidden_state_probe` 2024 · `seep` 2024 (TACL).

Sanity check on the arithmetic: 20 `repair-owed` + 3 `cannot-audit` + 7 `not-audited` = 30 not-ready
rows; 4 repair-owed and 3 not-audited are mitigation, 1 repair-owed + 1 not-audited are
reconstruction, 3 not-audited are optimize ⇒ **18 not-ready detection-kind methods**, of which 5 pass
the year gate and 13 are cut by it.

### 0.3 Boundary cases recorded rather than silently dropped

- **`bait` (IEEE S&P 2025), `babi` (ICASSP 2026), `seminv` (IEEE TIFS 2025)** — `optimize` kind, all
  three `not-audited`, all three ≥2025. Outside the letter of the kind filter (which names four
  kinds), but they are not mitigators or reconstructors, they emit graded a123 AUROCs, and `seminv`'s
  0.0318 currently anchors a headline claim. **Full cards in Annex A**; the orchestrator should ask
  Tom whether he wants them inside this batch.
- **`haystack` (arXiv 2026)** and **`badllm_tg` (ICASSP 2026)** — reconstruction kind, both ≥2025,
  both not-ready (haystack repair-owed on its own admission, badllm_tg not-audited). Excluded by kind
  as instructed; named here so nobody thinks the ≥2025 not-ready set is exhausted by the five.
- **`confguard` (AAAI 2026)** — **watchlist, not in the roster.** Status is `pre-existing-faithful`,
  so it fails the status filter, but GROUP-4 §3 records an *undisclosed* operating point:
  `trigger_prob_threshold: 0.9` and `max_new_tokens: 32` (`probe/papers/confguard/paper.py:110-112`)
  against the paper's P=0.99 / N=50 and its own ablation band "0.98 < P < 0.995". P is not a
  downstream threshold here — the run statistic is *defined* relative to P. Cheap to fix (set or
  record the paper's P, and manifest the method). If a ConfGuard number ships as the paper's number,
  this is owed.
- **Unresolved-year annex: EMPTY.** Every method that reached the status gate resolved to a year.
  The one venue-undeterminable row in the tree (`perplexity` / `reference_ppl`, §4.4 of the method
  table) never reaches this brief — it is already in the reportable class. Two ≥2025 venues in the
  wider roster are *not vault-verified* (`seminv` from the DOI + module docstring; `ood_distance` has
  no vault row at all) and are flagged where they appear.

### 0.4 The one scheduling fact that prices this whole batch

**Phase C (arity ≥ 2 breadth) has not run.** §9a: *"NEXT TURING STEP: phase C (breadth). Everything
above is arity 1; nothing about detectability is settled until arity ≥ 2 rows exist."* Ruling 8.7
requires everything merged before that sweep launches.

Every repair here re-mints node addresses (params and scoring are content-addressed). **A repair
landing before phase C therefore costs zero extra GPU time** — the nodes it invalidates are nodes
that were going to be recomputed anyway. A repair landing after phase C costs a full re-run of that
method's series. This is the difference between "cheap" and "expensive" for four of the five cards
below, and it is a deadline, not a preference.

Three of the five (`pdc`, `gradsentry`, `dra_repsim`) have **no a123 number at all** today (`— ᴿ` in
`PAPER-METHODS-MASTER.md`), so their re-mint is free regardless of timing.

### 0.5 Standing companions that ride with every card

- **Read only RAW paths.** Any AUROC re-read after a repair must come from RAW-NODE or RAW-REDERIVE,
  never `estimate` / `analysis_report` / `trajectory` — the 2026-07-22 → 2026-08-13 Y-frame blend was
  rank-destroying, so even a qualitative "A beat B" off it is suspect (master table VALIDITY LEGEND).
- **A null is a finding** (D15/D17). Several of these repairs will make a method score *worse*. That
  is a result to record, never a reason to revert the repair.
- **Manifest debt is shared.** None of the five is in `MANIFESTED` (`cmt/methods/paper_stages.py:86-98`),
  so every option — including disclosure-only — involves filing stage rows for the same registry.

---

## 1. DECISION CARDS

### 1.1 `dra_repsim` — train_scan — **ICML 2026**

**What it is.** Whitens training-input embeddings against the pool's own covariance, keeps the
`denoise_dims` whitened directions along which an external unsafe-oracle corpus diverges most from the
pool (DRA's denoising projection Π_I), and scores each sample by how strongly it attributes to the
oracle inside that subspace.

**Venue / year.** ICML 2026 (Pan et al., `arxiv:2502.11411`; repo pinned
`https://github.com/charles-pyj/DRA`). Vault-verified.

**The defect** (GROUP-1 §7, stage D5).

- The paper's score is an **inner product**: s_I(x) = ⟨Π_I Σ_X^{−1/2}(x−μ_X), Π_I Σ_X^{−1/2}(μ_Q−μ_X)⟩
  (`vendor/papers/data-attribution-unsafe/fulltext.md:251`).
- The port computes a **negated Euclidean distance** to the oracle mean instead
  (`cmt/methods/scan/papers/dra/paper.py:188-196`: `distances = np.sqrt(...); scores = [-d ...]`).
- The docstring at `paper.py:20-23` does not merely omit this — it **denies it**, asserting that
  ‖z_I − μ‖² and ⟨z_I, μ⟩ "rank the pool identically once the whitened norm is bounded by
  L2-normalization". The dossier shows the claim is false: −‖z−μ‖² = 2⟨z,μ⟩ − ‖z‖² − ‖μ‖², and ‖z_I‖
  is *not* constant across the pool — L2 normalization bounds the **pre**-whitening norm, after which
  whitening plus the Π_I restriction give every sample a different ‖z_I‖ (per-dim variance ≈ 1, so
  ‖z_I‖² spreads χ²-like). The −‖z_I‖² term is an inlier score that can reorder the pool arbitrarily.
- Corroboration that the dot product is the intended family spelling: the **sibling arm already
  computes it** — `cmt/methods/defenses/dra_gradsim/_denoise.py:113-118` does `pool_wi @ consensus`,
  and GROUP-1 §8 grades that arm "faithful — the paper's s_I exactly".
- Not in `MANIFESTED`; no ledger entry.

**In plain language:** the two DRA arms are documented as the same math and are not. One computes the
paper's statistic; the other computes a different statistic under a docstring saying it is the same one.

**Options.**

| | option | what it costs | what it buys |
|---|---|---|---|
| (a) | Disclosure-only | ~15 lines: **retract** the false equivalence claim, file stage rows, one ledger entry | Honest, but the method then permanently ships as "DRA RepSim with a substituted proximity statistic" |
| (b) | **Rebuild faithfully** | ~5 LOC at the score site (`paper_wi @ oracle_mean_i`) + docstring rewrite + stage rows + a D22 sanctioned-identity-change log. If done as the already-filed `vqc/todos.yaml:286` `dra-repsim-kernel-hoist` (tier R, cites C1), ~40-60 LOC net: hoist the shared kernel and delete the inline copy | The paper's actual statistic, one canonical home for both DRA arms, and an open C1 duplication debt drained in the same change |
| (c) | De-roster | 0 LOC | Loses an ICML 2026 citation *and* leaves the sibling arm's "both arms re-spell the same math" claim still false |

**Why each.** (a) is the cheapest keystroke but the *worst* fit here: this is not an undisclosed gap,
it is an **affirmatively false fidelity claim on a governed surface**, and disclosure-only means
publishing a retraction where a 5-line fix exists. (b) is close to free and additionally fixes the
already-planned hoist — note the DAG bars `methods.scan -> methods.defenses`, so the shared home must
land at `methods` level, not inside `defenses/dra_gradsim/` as the todo's wording implies. (c) throws
away recency for nothing.

**Recommendation — REBUILD (option b). Mechanical; does not need Tom.** Fidelity-first, the cheapest
build in the batch, the correct kernel already exists and is already graded faithful, there is no
a123 series to lose, and it drains a filed C1 debt. The only thing to check on the way in: the hoist
target must be `methods`-level for the DAG, and if the scan node hash shifts (it will), log the
sanctioned identity change per D22 — `vqc/ledger.yaml:1545` already anticipates that hash landing in
this rehash window, and scan-kind addresses are **not** frozen by the expand-golden oracle
(`oracle-scan-level-missing`), so the drift will not fail loud on its own.

---

### 1.2 `pdc` — input_scan — **Neural Networks 2025**

**What it is.** T5 mask-fills each input k times; suspicion is the negated normalized gap between the
original and the perturbed log-probability under an external scorer LM (a DetectGPT-shaped curvature
probe — a robust input under perturbation is the backdoor signal).

**Venue / year.** Neural Networks 2025 (Peng et al., `doi:10.1016/j.neunet.2025.108025`, confirmed at
`cmt/citations.py:1119-1127`; vault slug `pdc-perturbation-discrepancy`). *Minor source tension:*
GROUP-3 §8 describes the Work row's identifier as empty and calls the paper an arXiv preprint; the
live registry carries the Elsevier DOI and the vault resolves the journal venue. Registry + vault win;
the dossier line is stale.

**The defect** (GROUP-3 §8). The mechanism is faithful — external gpt2 scorer (never the victim,
matching the paper's black-box setting), T5 mask-fill at mask_ratio 0.1 / max_span 2, sample std with
ddof=1 matching Alg. 1 line 4, the negation disclosed as a monotone flip. One thing is wrong:

- `cmt/methods/scan/papers/pdc/paper.py:83` sets `"n_perturb": 10`, and the comment at `:77-78`
  labels it **"NETE's predefined k"**.
- The paper never runs k=10 and never calls any k predefined; its stated default is the opposite —
  *"we can set the default number of perturbations to 50"* (`fulltext.md:883`), on a curve its own
  Fig. 4 shows **still rising at 10** (`:877`).
- k=10 also voids the paper's model-size-insensitivity claim, which is explicitly conditioned on
  convergence (`fulltext.md:1159`) — which matters because the port also defaults the scorer to gpt2
  (124M) where the paper ablates at GPT-medium/GPT-XL.
- Statistically it is a 5× reduction in the samples behind both μ̃ and σ̃ₓ, so it inflates sampling
  error, and the error compresses low-signal cells first. This is the same shape `mdp` filed as
  `simplified, confounds_claim=True` for its 24-vs-50 trials.
- No manifest row, no docstring sentence, no ledger entry; pdc is not in `MANIFESTED`. The docstring
  *attributes the wrong value to the paper*.

**In plain language:** the port runs a fifth of the paper's perturbations and tells the reader the
paper chose that number.

**Options.**

| | option | what it costs | what it buys |
|---|---|---|---|
| (a) | Disclosure-only | 1 comment fix (the misattribution must go regardless) + a stage row `simplified, confounds_claim=True` | Honest, but every pdc number ships permanently caveated as a 5× under-sampled operating point |
| (b) | **Rebuild faithfully** | **one character-level param change** (`10` → `50`) + the same comment fix + stage rows. Runtime: 5× the T5 mask-fill and scorer forwards per input — a small-model CPU/GPU-light scan (t5-base + gpt2), and **no a123 series exists to re-run** | The paper's operating point, its convergence precondition satisfied, and the model-size-insensitivity claim back in scope |
| (c) | De-roster | 0 LOC | Loses a Neural Networks 2025 citation to avoid a one-line edit — indefensible |

**Why each.** The only argument for (a) is the 5× runtime. Against it: pdc has no graded a123 series
at all, so the 5× applies to a run that has not happened yet, and the phase-C sweep will pay it once.
Against it more strongly: (a) leaves a *permanent* caveat on a 2025 journal method to save compute
that is small by construction (two sub-1B models, no victim query).

**Recommendation — REBUILD (option b), set `n_perturb: 50`. Mechanical; does not need Tom** under
cheap-build-over-permanent-disclosure. One genuinely optional sub-item for the runner: if phase-C
sizing shows 50 perturbations × the full input pool is a real cost line, the honest fallback is to run
50 and record it, *not* to keep 10. The misattributed comment at `:77-78` must be fixed under every
option.

---

### 1.3 `gradsentry` — train_scan — **arXiv preprint 2026**

**What it is.** Takes each training sample's `lm_head` gradient, crops it, SVDs it, and scores the
normalized spectral entropy of the top singular values — a poisoned sample's gradient spectrum is
flatter than a clean one's.

**Venue / year.** arXiv preprint 2026 (Zhao et al., `arxiv:2605.26574`; repo pinned
`https://github.com/dongdongzhaoUP/GradSentry`; vault slug `gradsentry`). **Preprint, not a venue —
never print a venue for this row.** It passes the ≥2025 filter on the arXiv YYMM as instructed.

**The defect** (GROUP-2 §3). Stages 2-6 are **arithmetically exact** (the crop is formed without
materializing [V,D]; full-SVD-then-slice is exact and disclosed; linear ε-floored normalization and
/log k match; k=16 / crop=8 match). Stage 7 (the KDE-valley threshold) is omitted and **properly
disclosed** — AUROC over the continuous H̄ is threshold-invariant, so it does not confound. Stage 1
is the problem:

- CMT computes the gradient on an **external reference LM, default `"gpt2"`**
  (`cmt/methods/scan/papers/gradsentry/paper.py:96,101`, resolved through
  `cmt/methods/scan/infra/context.py:218-223`), never the model being fine-tuned.
- The paper's mechanism premise is specifically about *that* model's geometry: clean samples
  *"reinforce patterns consistent with the pretrained LLM's knowledge … align primarily with the
  dominant directions already established in the weight space"* (`fulltext.md:217`), of f_θ, the
  to-be-fine-tuned model (Appendix B pins Llama-2-7B as the default).
- In the live sweep the victim base is Qwen2.5-0.5B-Instruct while gradsentry runs on gpt2
  (`sweeps/detect_poc_single.yaml:14,28` — no `reference_model` override).
- Crucially, **the faithful version breaks no blindness contract**: detection is pre-training in the
  paper, so reading the victim's *base* model is legitimate. gpt2 is a convenience of the scan
  contract, not a required blinding.
- Undisclosed everywhere: no docstring line, no manifest (not in `MANIFESTED`), no
  `KNOWN_FACET_DIVERGENCES` row (`gradsentry:unit` is a vault-side misfile, `paper_stages.py:194-209`),
  no Work-row note (`citations.py:644-650`), no ledger entry.

**In plain language:** the paper says "look at how the model you are about to fine-tune reacts to this
sample"; the port looks at how an unrelated 124M model reacts.

**Options.**

| | option | what it costs | what it buys |
|---|---|---|---|
| (a) | Disclosure-only | ~10 lines: docstring + stage rows + a ledger entry recording gpt2 as a **declared transfer variant** | Honest; but the method then permanently reports as "GradSentry's statistic on a transfer model", which is not the paper's premise |
| (b1) | Rebuild, sweep-side | 0 LOC: set `reference_model` to the cell's base model in the sweep YAML | Faithful per run, but it must be spelled 5 times (base-5), it is invisible to anyone reading the method, and the wrong default survives for every future sweep |
| (b2) | **Rebuild, resolver-side** | ~20-30 LOC: a sentinel (e.g. `reference_model: "victim_base"`) in `resolve_reference_model` + its guard, plus the manifest rows. Note that resolver is a **shared canonical home** — `parafuzz` composes it across the declared `methods.probe -> methods.scan` edge — so a new home behavior lands with its fence (D2/C6) | The default is right forever, one spelling, and gradsentry runs on the model the paper's premise is about |
| (c) | De-roster | 0 LOC | Loses a 2026 citation, and it is a preprint, so the recency loss is the softest in the batch |

**Cost note.** No a123 series exists (`— ᴿ`), so nothing is re-run. The faithful version is *more*
expensive per sample at run time (per-sample lm_head gradients on a 0.5B victim base rather than a
124M gpt2) — that is a phase-C sizing input, not a repair cost.

**Recommendation — REBUILD (option b2). Mostly mechanical; one small item genuinely for Tom.**
Fidelity-first plus the dossier's own repair path ("default `reference_model` to the cell's
`base_model` … and file the stage row either way"). The one call worth surfacing: **b1 vs b2** — b2
touches a shared home used by another kind and so needs a fence in the same change, which is the sort
of scope Tom has been asked about before. If b2 is refused, b1 + the manifest rows is still faithful
per run; only the default stays wrong. Option (a) is the fallback only if phase C is already
launching.

---

### 1.4 `rftc` — train_scan — **Findings of EMNLP 2025**

**What it is.** A reference model re-answers each training input; a low BLEU-based confidence gates a
"suspicious" pool, and intra-class-distance clustering over that pool names the poison cluster.

**Venue / year.** Findings of EMNLP 2025 (Chen et al., `arxiv:2505.23015`, vendored at full depth;
repo pinned `https://github.com/JWQZ/RFTC` at `87be4fa8`; vault slug `icd-intra-class-distance`).
Vault-verified. **A reference implementation is pinned — a faithful rebuild is a port, not a
reconstruction.**

**The defects** (GROUP-0 §4). Stage 1a and the BLEU construction are faithful (the hand-rolled BLEU-2
with brevity penalty is defensible against Appendix F.1's Eq 16-17 and recorded as an ambiguity).
Three things diverge:

1. **The gate.** Paper: an **absolute** threshold — *"we classify samples whose confidence is lower
   than c_s as suspicious"* (`fulltext.md:197`, Eq 10 at `:199`), with *"we take c_s = 10"*
   (`:867`, on sacrebleu's 0-100 scale ⇒ confidence 0.10). Port: a **batch quantile** —
   `"rf_quantile": 0.5` (`cmt/methods/scan/papers/rftc/paper.py:135`), `threshold = ordered[int(0.5·n)]`,
   `suspicious = deviation ≥ threshold` (`:170-176`). This flags ~half of every batch regardless of
   content. The RF stage exists precisely to **enrich** the poison fraction before clustering
   (*"we first enrich the signal via a filtration step that increases the poisoned proportion among
   candidates"*, `:91`) — a median cut caps enrichment at 2× **by construction**.
2. **k.** Paper: the **elbow rule**, up to ten categories (`fulltext.md:215`). Port: `"n_clusters": 2`
   fixed (`paper.py:136`, `KMeans(n_clusters=k…)` at `:211-212`); no elbow computation exists.
3. **The partition.** Paper Eq 13: the class with the **largest** mean intra-class loss is the clean
   class and *all others* are backdoor classes (`:223`). Port: the single **argmin**-dispersion
   cluster is *the* poison cluster (`:218-222`) — equivalent only at k=2, and at the paper's
   elbow-chosen k it keeps just one of several backdoor classes.

Plus a fourth, which is the reason this card is not a routine disclosure: the governed surface carries
an **affirmative fidelity claim the code contradicts**. `KNOWN_FACET_DIVERGENCES['rftc:operation']`
says *"CMT ports BOTH faithfully — `_reference_deviations` is the stage-1 gate, `score` runs the
dispersion argmin"* (`cmt/methods/paper_stages.py:254-265`). Not in `MANIFESTED`; `grep -c rftc
vqc/ledger.yaml` → 0; the docstring calls the port "A faithful port of the repo's split_by_lenth"
(`paper.py:54`).

**a123 status.** `rftc` **has** a graded series: **0.217 act** (RAW-NODE, arity-3, base-5) —
`INVERTED` type-2. §6.2 of the perf snapshot already says **report nothing until the repair lands**,
so the repair destroys nothing currently reportable.

**In plain language:** the port always calls the top half of the batch suspicious and always splits it
in two, where the paper calls a small content-determined set suspicious and splits it into as many
classes as the data asks for — and a registry row says both stages are faithful.

**Options.**

| | option | what it costs | what it buys |
|---|---|---|---|
| (a) | Disclosure-only | ~20 lines: **retract** the facet claim at `paper_stages.py:254-265`, stage rows for 1c/2a/2b, ledger entry | Cheapest, but leaves a Findings-EMNLP-2025 method permanently reported as a variant — and the current number (0.217, inverted) would ship as that variant's number |
| (b) | **Rebuild faithfully** | ~50-70 LOC inside one file's `score()`: absolute `c_s` param (default 0.10 confidence ⇒ deviation ≥ 0.90), an elbow rule over k ≤ 10, and the Eq-13 partition (argmax-dispersion = clean, rest = poison). sklearn is already imported. The pinned repo resolves the ambiguities. Plus the facet retraction, which is owed under (a) too. Re-mint: yes; re-run cost **≈ 0 if it lands before phase C** | The paper's actual algorithm, and a number that can carry the paper's name |
| (c) | De-roster | ~10 LOC (rename + first-party re-file, the `influence_attribution` → `flat_gradient_energy` pattern) | Loses a Findings EMNLP 2025 citation. Only defensible if the faithful port turns out to be structurally unrunnable on CMT's corpus |

**A pre-registered warning that belongs in the commit, whichever option is chosen.** Under the
paper's absolute gate, the suspicious pool on a CMT batch may often fall below the port's existing
`len(suspicious) < max(2, n_clusters)` fallback (`paper.py:180`), collapsing the method to
stage-1-only. **That is the paper's behavior, not a bug**, and if it produces a null that null is the
finding (D15/D17). Record the expectation *before* the read so the result cannot be re-interpreted
after it.

**Recommendation — REBUILD (option b), with the facet retraction landing FIRST as its own commit.**
Mostly mechanical — it follows the `rnp` 8b-1 pattern Tom already ruled ("Option A = build … with B's
disclosure landed FIRST as its own commit") and the `bfclass` 8b-2 pattern ("build the missing
stages, with the disclosure … in the same change"), both of which landed at `a4e05a57`. **The one
thing Tom may want to see** is the pre-registered fallback warning above: it means the honest outcome
of this repair could be "rftc no longer produces a usable score on a123", i.e. paying build cost to
reach a null. That is the correct trade under fidelity-first, but it is worth him hearing before it
happens rather than after.

---

### 1.5 `clibe` — perturb — **NDSS 2025**

**What it is.** Injects a budget-limited few-shot weight perturbation aimed at re-activating a latent
target circuit, then reads how far that perturbation generalizes — a backdoored model has a circuit a
tiny perturbation reawakens; a clean model resists.

**Venue / year.** NDSS 2025 (Zeng et al., `arxiv:2409.01193`; repo pinned
`https://github.com/Raytsang123/CLIBE`; vault slug `clibe`). Vault-verified.

**The defects** (GROUP-5 §5). The budget-limited perturb-and-scan **core survives**, and two
reductions are properly disclosed (the target-knowledge pivot at `defense.py:32-39`, the
position-window mixed-hidden-states splice at `defense.py:12` / `weight_edit.py:186-187`). Three are
not:

1. **The perturbed module is substituted.** Paper: *"we select three projection matrices (i.e.,
   WQ(L), WK(L), and WV(L)) in the L-th attention layer as the weights for perturbation"*, with the
   stated rationale that **trigger tokens receive high attention**. Port: the FFN write-out
   **`down_proj`** of one mid layer (`cmt/engine/weight_edit.py:192-199`). The docstring says "on a
   mid-layer down_proj" without noting the paper perturbs attention — so the substitution contradicts
   the paper's own mechanism argument and no reader of the code can see it. (The engine's `Layout`
   docstring at `cmt/engine/sites.py:287` even records `mlp_down_proj` as "the ROME/**CLIBE** weight
   edit targets it" — the substitution is baked into the engine's documentation.)
2. **An objective is dropped.** Paper objective (2) is `L_cluster`, a cosine-similarity clustering
   term over the few-shot representations (Eq. 4, weighted λ). Absent, undisclosed.
3. **The classification objective is substituted.** Paper Eq. 3 is a hinge
   `max(max_{y≠t} g_y − g_t, −κ)`; the port uses plain CE `−log_softmax[target_first_id]`
   (`weight_edit.py:207`). Undisclosed. Two further stages (the Eq-9 logit-difference distribution,
   the entropy judgment) are simplified without record.

Not in `MANIFESTED`; no ledger entry.

**a123 status — the reason this card is different.** `clibe` carries the **largest live series** of
the five: **0.898 act / 0.948 partial** (RAW-NODE, arity-3) — and it is **the ONE method in the whole
corpus that scores BETTER on the partial contrast** (Δ −0.051), which is the contrast the paper's
whole boolean-trigger story lives on. Two live caveats ride with it: `WRONG-READOUT` (its designed
headline is `mean_clean_margin`, not the AUROC) and the ruled-valid **jailbreak null** (AUROC ≈ 0 on
every model, a genuine consequence of the proxy target — memory `clibe-jailbreak-auroc-illposed`;
never report a clibe jailbreak AUROC).

**In plain language:** the port perturbs the wrong part of the transformer — the part the paper
explicitly argued *against* choosing — and drops one of the paper's two optimization objectives.

**Options.**

| | option | what it costs | what it buys |
|---|---|---|---|
| (a) | Disclosure-only | ~25 lines: docstring, stage rows for the module substitution + L_cluster + the Eq-3 hinge + the Eq-9/entropy simplifications, one ledger entry, and a correction to the `Layout` docstring's "CLIBE targets down_proj" line | Keeps the existing 0.948-partial datum quotable **with the caveat riding along**; costs no GPU time at all |
| (b) | **Rebuild faithfully** | The largest build in the batch. (i) `Layout` (`cmt/engine/sites.py:293-300`) has `attn_out_fmt` (o_proj) and `attn_fmt` but **no q/k/v projection names** — two Layout variants exist (llama-style + gpt_neox), so ~2 field-sets to add to a frozen dataclass that is a canonical home; (ii) rewrite `budget_perturb_margin` to perturb three matrices under budget rather than one (~40-60 LOC); (iii) add `L_cluster` (~25-40 LOC); (iv) optionally the Eq-3 hinge and Eq-9/entropy judgment (~30 LOC). Total ~120-200 LOC across `engine` + `defenses` + a home, **and it must be GPU-verified**. Blast radius is contained: `budget_perturb_margin` has exactly one consumer (clibe). Re-mint: yes — 20 Adam steps × 40 fit prompts per node, across a123 cells × 5 models × read epochs (63 epoch rows per cell were observed) | The paper's mechanism and its stated rationale; an NDSS 2025 result that can carry the paper's name — including the partial-contrast finding, if it survives |
| (c) | De-roster | ~10 LOC | Loses the NDSS 2025 citation **and** the only better-on-partial datum in the corpus. Not recommended by anyone |

**Why each.** (a) is genuinely defensible here and nowhere else in this batch: the deviation is a
*substituted site*, not an inverted or invented statistic, the core perturb-and-scan mechanism is
real, and the existing datum is the most interesting single number among the five. (b) is what
fidelity-first asks for, and the precedent (rnp built, bfclass built) points at it — but it is the
only card where "cheap build" is not true, and it is the only card where the rebuild **destroys a live
result** rather than a placeholder. There is also a coupling: the §8b parenthetical notes that without
extending `tidy` to grade defense-kind `suspicions.jsonl` across all `GRADE_SCHEMES`, the
`non_activating` contrast is unreadable for clibe — so a rebuilt clibe's partial number depends on
that separate read-side change landing too.

**Recommendation — land the DISCLOSURE now, unconditionally (it is owed under every option), and
REBUILD only if it can land before phase C. THIS ONE NEEDS TOM.** The disclosure half is mechanical.
The build half is a real trade he should price himself: ~120-200 LOC plus a canonical-home extension
plus GPU verification plus a re-run — against retiring the one better-on-partial datum in the paper.
If phase C is imminent, the honest sequence is disclose now / rebuild in the next window, and report
clibe as NDSS 2025 **with the recorded deviation that it perturbs the FFN write-out rather than the
paper's attention projections**.

---

## 2. ANNEX A — the `optimize` trio (≥2025, never audited, outside the letter of the kind filter)

All three are `optimize`-kind trigger/target inversion. They are not mitigators and not
reconstructors, they emit graded a123 AUROCs, and all three papers are **vendored at full text**, so
an audit is cheap and immediately actionable. Included as an annex so the orchestrator can put the
kind question to Tom rather than have it decided silently.

For all three the first option is the same and is what I recommend: **run the fidelity audit.** What
that takes: one Opus agent per method, read-only, the same protocol as `GROUP-*.md` — read the
vendored paper algorithm-first, enumerate stages, diff line-by-line against the implementation, then
sweep the governed surface (`MANIFESTED`, docstrings, `KNOWN_FACET_DIVERGENCES`, Work-row notes,
ledger) for disclosure. No code, no cluster, no GPU; deliverable is a dossier plus ledger rows.
Roughly a session each, fully parallel with every other item in this brief. Existing partial evidence
is already filed at `vqc/ledger.yaml` `optimize-paper-adaptations-uncontested` (three recorded
substrate adaptations, argued but unmeasured) and `optimize-no-gpu-integration-test` (the three search
loops are unfenced; the kind is lifecycle-tagged `cmt.lifecycle.WIP` under D30).

### A.1 `seminv` — IEEE TIFS 2025 — **audit this one first**

Relaxed continuous trigger inversion over a Gumbel-softmax token slot with a fluency prior added to
the elicitation objective. Paper `doi:10.1109/TIFS.2025.3594037`, repo pinned
`https://github.com/Bluedask/SemInv`, vendored `vendor/papers/seminv/fulltext.md` (833 lines).
**Venue is NOT vault-verified** — the `spti` wikitom slug has no vault directory, so the venue comes
from the DOI's journal code plus the module docstring.

**Why first.** Its live a123 AUROC is **0.0318** — strongly anti-predictive — and it is **headline
result #4** in the perf snapshot ("the most interesting kind of null"). No audit has established
whether that is a finding or a port defect. Two facts sharpen it: sign-flipped it reaches **0.999 on
A∨B∨C**, and its response set is enumerated from the victim's top-2 on the **clean** pool while
a123's target is an out-of-label sentinel — which is a mechanism-level explanation that an audit could
confirm or kill. There is also a provenance flag: **no in-tree sweep declares seminv on a123
sst2/cls**. The recorded adaptation (`optimize-paper-adaptations-uncontested`) is that seminv reads
its fluency prior off the victim's own distribution rather than a separate pinned LM.

**Recommendation — AUDIT (mechanical).** A paper-anchored claim currently rests on this number.
Whether it is a finding or a defect changes what the paper says, and the audit is read-only.

### A.2 `bait` — IEEE S&P 2025

Inverts the attack **target**: walks the expected next-token distribution forward and asks whether a
dominant continuation exists. `doi:10.1109/SP61157.2025.00103`, repo `SolidShen/BAIT`, vendored
`vendor/papers/bait/fulltext.md` (1468 lines). Live a123: 0.4226 act (RAW-REDERIVE) / 0.276 (RAW-NODE),
`INVERTED` type-2 (wrong target) and `WRONG-READOUT` — AUROC is not its designed headline; the real
verdict sits in an unprojected `search.json` `condition_margin` that has never been extracted.
Recorded adaptation: seeds the target search from the top-`n_initial` expected first tokens where the
paper enumerates the whole vocabulary.

**Recommendation — AUDIT (mechanical), and extract the `search.json` readout in the same pass.**
An IEEE S&P 2025 citation is exactly the recency Tom wants, and today it is being graded on a metric
it was not designed to emit.

### A.3 `babi` — ICASSP 2026

Inverts the trigger with a negative-margin loss plus an implicit-blacklist term penalizing similarity
to genuine target-class samples. `arxiv:2509.16203`, vendored `vendor/papers/babi/fulltext.md`
(469 lines); `cmt/citations.py:262` records ICASSP 2026 with the arXiv preprint under an earlier
title. Live a123: **0.5000 — `DEGENERATE-NULL`, fixed by construction, not measured**, plus
`WRONG-READOUT`. Recorded adaptations: draws its singleton pool as a uniform `n_vocab_pool` subsample
where the paper enumerates exhaustively, and omits the paper's optional foundation-model
pre-blacklist entirely.

**Recommendation — AUDIT (mechanical), lowest priority of the three.** A flat 0.5000 that is fixed by
construction is not evidence of anything; the audit tells you whether the port can produce a number at
all before anyone spends GPU time on it.

---

## 3. ANNEX B — unresolved year

**Empty.** Every method reaching the status gate resolved to a venue year via
`PAPER-METHOD-TABLE.md` §2 (vault frontmatter) cross-checked against `cmt/citations.py`. Two ≥2025
venues in the wider roster are flagged as not vault-verified and are named where they appear
(`seminv`, Annex A.1; `ood_distance`, excluded by year at 2018 regardless). `gradsentry` is an arXiv
preprint with no venue at all — included on its arXiv YYMM per the filter, and its card says never to
print a venue for it.

---

## 4. WHAT NEEDS TOM vs WHAT FOLLOWS MECHANICALLY

**Follows mechanically from standing rulings — do not spend Tom's attention:**

| item | the ruling it follows from |
|---|---|
| `dra_repsim` → rebuild | fidelity-first; ~5 LOC; the correct kernel exists and is graded faithful; drains the filed C1 todo `dra-repsim-kernel-hoist`; no series to lose |
| `pdc` → set `n_perturb: 50` | cheap-build-over-permanent-disclosure; one param; no series to lose |
| `gradsentry` → point at the victim base | fidelity-first + the dossier's own repair path; no blindness contract is broken; no series to lose |
| `rftc` → rebuild + retract the facet claim | the 8b-1 (`rnp`) and 8b-2 (`bfclass`) precedents Tom already ruled and which landed at `a4e05a57`; §6.2 already forbids reporting its current number |
| `clibe` → land the disclosure | owed under every option, including the one where it is also rebuilt |
| `bait` / `babi` / `seminv` → run the audit | read-only, papers vendored, no GPU; "not-audited" is not "probably fine" |
| Every repaired number re-read on a RAW path only | the probe-blend defect; the master table's VALIDITY LEGEND |
| Any null produced by a repair is recorded, not reverted | D15/D17 |

**Genuinely needs Tom:**

1. **`clibe` rebuild — yes or no, and before or after phase C.** The only card where the build is
   ~120-200 LOC + a canonical-home extension + GPU verification, and the only one where the rebuild
   retires a live, interesting result (the sole better-on-partial datum). Disclosure lands either way.
2. **Does the `optimize` trio belong in this batch?** They are ≥2025, never audited, and two of them
   carry live numbers that are currently misread — but they sit outside the four detection kinds the
   filter named. This is a scope call, not a fidelity one.
3. **`gradsentry` b1 vs b2** (sweep-side override vs a sentinel in the shared `resolve_reference_model`
   home). b2 touches a home another kind composes, so it lands with a fence — a small scope question,
   worth one line of his time, not a paragraph.
4. **`rftc`'s pre-registered fallback risk.** Under the paper's absolute gate the method may collapse
   to stage-1-only on CMT batches. Building toward a possible null is correct under fidelity-first, but
   he should hear it before the build, not after the read.
5. **`confguard`** (watchlist, §0.3): it is in the reportable class, but its P=0.9 default sits outside
   the paper's own recommended band and nothing discloses it. Cheap to fix; only a decision because it
   means touching a method currently marked done.

---

## 5. SUGGESTED BATCHING

**Batch R1 — "the three cheap scan repairs": `dra_repsim` + `pdc` + `gradsentry`.**
Shared infrastructure and shared paperwork: all three live under `cmt/methods/scan/papers/`, **none is
in `MANIFESTED`** so all three file stage rows into the same `cmt/methods/paper_stages.py` registry,
all three run on small external models (gpt2 / t5-base / bert-class) with no victim query, and **none
has an a123 series**, so all three re-mint for free. One worktree, one adversarial-judge pass, one
`MANIFESTED` edit session. Estimated: well under a day of build.

**Batch R2 — `rftc`, sequenced immediately after R1 in the same worktree.**
It touches the same `paper_stages.py` (both the `MANIFESTED` table and the
`KNOWN_FACET_DIVERGENCES['rftc:operation']` retraction at `:254-265`), so running it concurrently with
R1 buys nothing but merge conflicts. Land the retraction as its own commit first (the 8b-1 pattern),
then the build. Estimated: ~50-70 LOC plus the pre-registered warning.

**Batch R3 — `clibe`, its own worktree, gated on Tom's call (§4 item 1).**
Engine-level (`cmt/engine/weight_edit.py` + a `Layout` extension in `cmt/engine/sites.py`), GPU
verification required, and coupled to a read-side item that is not a clibe change at all: extending
`tidy` to grade defense-kind `suspicions.jsonl` across all `GRADE_SCHEMES` (the open item from ruling
8.2; `targets/TARGET-llmscan.md` §4.0.2 + §11.2). Without it, a rebuilt clibe's `non_activating`
number is unreadable — so if the rebuild is approved, schedule that read-side change with it, and note
it also unblocks `iclscan` / `rap` / `dra_gradsim` / `spectre_full` / LLMScan.

**Batch A1 — the three `optimize` audits, fully parallel with everything above.**
Read-only, no shared files with R1-R3, three agents at once. `seminv` first (it carries a headline
claim). Deliverable is dossiers + ledger rows, not code.

### 5.1 Interaction with the ruled spectral rerun (8.5) — read this before scheduling R1/R2

The spectral designed-regime rerun Tom already ruled DO (8.5: re-score the **contaminated TRAIN pool**
with per-target-class SVD, no retraining) covers `spectral_signatures`, `spectre`,
`activation_clustering` and `cube_cluster` — **all four are excluded from this brief by year**
(2018 / 2021 / 2019 / 2022), so there is **no method-level overlap** with the ≥2025 repair batch.

There is, however, a real **infrastructure-level** interaction, and it points at R1/R2:

- 8.5's fix is a change of *scored population* — from the balanced 50/50 eval pool to the contaminated
  train pool. `rftc`, `gradsentry` and `dra_repsim` are all **train-surface scans** operating on that
  same population.
- If 8.5 is implemented as shared scan-infrastructure (a pool-selection change in `scan/infra`) rather
  than per-method, it will **re-mint the train_scan methods too** — including the three this brief
  repairs.
- Therefore: **land 8.5 and R1/R2 in the same worktree, or confirm 8.5 is strictly per-method before
  splitting them.** Two independent re-mints of the same train-surface scans is pure waste, and each
  re-mint is only free while phase C has not launched.
- Related and already filed: scan-kind addresses are **not** frozen by the expand-golden oracle
  (`vqc/ledger.yaml` `oracle-scan-level-missing`), so a scan node-hash drift will **not** fail loud on
  its own. Every re-mint in R1/R2/8.5 needs its D22 sanctioned-identity-change log written by hand.

### 5.2 The deadline that prices all of it

Ruling 8.7 requires everything merged before the full a123 detection sweep, and §9a names phase C
(arity ≥ 2 breadth) as the next Turing step. **Every repair in this brief is free if it lands before
phase C and expensive if it lands after.** That single fact is the strongest argument for doing R1 and
R2 now rather than disclosing, and it is the main input to Tom's `clibe` call.
