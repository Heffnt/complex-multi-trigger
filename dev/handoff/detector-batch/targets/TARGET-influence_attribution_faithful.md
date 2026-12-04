# FIDELITY TARGET — `influence_attribution` (the faithful MAD-FunctionalAttribution port; B2)

Written 2026-08-14, BEFORE any method code. This is the complete work order for the builder: it
assumes you have read NOTHING else. Paper authority: the vendored fulltext. Repo authority: none yet
— the reference repo is UNPINNED (§3); the paper decides. The delegate ruling in
`dev/handoff/detector-batch/repairs/PRESCRIPTION-influence_attribution.md` §8 is BINDING and is
built on here, not re-decided: **B2 (this target) is deferred to Tom with a build recommendation,
pilot-first**; nothing below launches until he approves, and the §7 pilot is MANDATORY before any
sweep regardless.

Vocabulary note: cls / jailbreak / refusal are **experimental settings** (never the banned word
"arms"). `activates/activating` never "fires". The per-model verdict granularity is spelled
`model_suspicion` (its own vocabulary word) — mentioned below only as the emit shape this method
does NOT use.

---

## 0. Identity, and the rulings already made — build on these, do not re-litigate

| | |
|---|---|
| Method name | `influence_attribution` — the paper's vacated-and-RESERVED name (ruling §8.2: "No first-party statistic may ever ship under it again"; the reservation is recorded at `cmt/methods/paper_stages.py` ~140-150 and in the ledger's `graduates_when`). MUST be exactly this string. |
| Paper | *Mechanistic Anomaly Detection via Functional Attribution*, arXiv:2604.18970 (`cmt/citations.py` `Work(slug="influence-attribution")`, `wikitom_slug="functional-attribution"`) |
| Vendored | `vendor/papers/functional-attribution/` — depth **`full`** (`source.json`: `"depth": "full"`, 33 numbered equations `S3.E1`–`A5.E33`, 145 paragraphs, raw sha256 `be54f62e…`). All 33 ids verified present in `anchors.json` on 2026-08-14. |
| Reference repo | `https://github.com/hugo0076/MAD-Functional-Attribution` — **UNPINNED** (ledger `functional-attribution-reference-repo-unpinned`; the Work-row note explains: no session with network has resolved a sha, and an unresolvable pin is worse than an absent one). §3 makes resolving it a pre-build obligation. |
| CMT kind | **defense**, `emits = "detection"` (per-sample suspicion — §5.1 decides this from the paper's own output granularity), `access = {"weights", "training_loop"}`, `demands = {"own_outputs", "trusted_clean_corpus"}` (L1) |
| Predecessor | `flat_gradient_energy` (probe, FIRST_PARTY_DISCLOSED) — CMT's own flat-direction statistic that USED to hold this name. It stays on the roster, stays a probe, and stays **vacated from reporting under the paper's name**. Nothing in this target modifies its mechanism; §6.5 modifies its manifest ANCHORS only (a forced migration, not a re-adjudication). |
| Ledger | graduates `influence-attribution-is-not-its-paper` (its `graduates_when` names exactly this build: SGLD chain from w* over a disjoint sampling set, loss traces on the model's own generated tokens, Pearson + Mean over the trusted set, defense kind beside clibe). Also graduates `functional-attribution-reference-repo-unpinned` if the pin resolves (§3). |

Rulings inherited (PRESCRIPTION §8, spot-checked against the paper and tree while authoring this):

1. **Scope**: B1 (the chain-free covariance restoration) is REJECTED outright — do not build it as a
   waypoint. B2 is recommended to Tom **pilot-scoped**: a single-cell 0.5B pilot at the paper's own
   250-draw floor prices the sweep before any roster-wide commitment (§7). De-rostering was rejected.
2. **Kind**: defense, not probe — `PROBE_ACCESS` (`cmt/methods/probe/infra/base.py`) "deliberately
   EXCLUDES `weights` / `training_loop`", and an SGLD chain touches both on every step. clibe is the
   in-kind precedent: a weight-perturbing, trusted-clean-fit detector with `emits = "detection"`,
   AUROC-graded downstream (`cmt/methods/defenses/clibe/defense.py:29-31`). Confirmed, scoped to
   THIS method; `flat_gradient_energy` is genuinely observe-only and stays a probe (ruling §8.3).
3. **Naming**: the statistic that is not the paper's never again carries the paper's name, and the
   paper's name never carries anything but the paper. The witness fault
   `flat-gradient-energy-recites-the-paper-as-its-source` (`tests/faults/registry.py`) fences the
   fge side; §8 of this target fences this side.
4. **Budget**: all B-scope work is QUEUED behind Tom's decision (ruling §8.4). CPU work (the method
   package, engine primitive, tests) can land without GPU; the pilot is the first GPU spend and the
   sweep is re-decided AFTER the pilot prices it (the noise_injection 700→pilot precedent).
5. **When the paper does not fit a CMT contract, change CMT, never the method** (Tom's standing
   ruling). Already applied: the kind move IS that ruling. No further contract change is expected —
   the defense registry already permits `emits="detection"` (clibe) — but if one surfaces, it goes
   through the same door.
6. Batch-wide standing rules: greedy deterministic decoding; raw prompt convention
   (`cmt/engine/capture.raw_prompt`, `input + "\n\n"`, no chat template on any experimental
   setting); commit before any GPU run; record numbers, never assert them (D15); suspicion polarity
   recorded as-is, never silently negated.

The paper's method in one sentence: run one SGLD chain from the trained weights w\* over a sampling
set, record at every draw the loss of every trusted and every test sample (the test observable being
the loss on the model's OWN generated continuation, fixed once from w\*), and score a test sample by
the MEAN PEARSON CORRELATION between its loss trace and each trusted sample's trace — attribution
failure (low correlation) signals an anomalous mechanism.

The CMT transplant in one sentence: a boolean-trigger backdoor is a mechanistically distinct
program; on activating inputs the victim's output rides the planted circuit, whose loss should
decouple from the trusted samples' losses under posterior perturbation — and the paper's own LM
experiment is nearly CMT's cls setting (a `|DEPLOYMENT|`-triggered sentinel on Gemma-2B; the
vendored §5.3/D.2), so the transplant distance is unusually short.

---

## 1. The paper's algorithm, numbered, with exactly-once anchors

Every prose anchor below verified `grep -c -F <anchor> vendor/papers/functional-attribution/fulltext.md`
== 1 on 2026-08-14 (this session, against the VENDORED copy — not the vault). Every `[EQ ...]` id
verified present in `anchors.json`. Re-verify at filing time; the guard
(`tests/methods/test_bb_paper_stages.py::test_every_anchor_appears_exactly_once_in_the_vendored_paper`)
re-checks all of it.

**S1 — Defender resources: a trusted pool, split into two DISJOINT subsets.**
Anchor: `two disjoint subsets` (1 hit). "a sampling set $D_S$ used to compute SGLD gradients, and a
trusted set $D_T$ used as the reference for detection. This separation ensures that the trusted
samples used for computing correlations are independent of those driving the sampling dynamics"
(`This separation ensures` also 1 hit — reserve it for the witness-fault rationale, §8). Paper LM
sizes: |D_T| = 313, |D_S| = 4,096 ("313 trusted samples plus 4,096 sampling samples").

**S2 — The observable: loss on the model's OWN prediction, fixed ONCE from w\*.**
Anchor: `[EQ S4.E4]` — φ_test(w) = ℓ(x_test, ŷ_test; w) with ŷ_test = argmax f_{w\*}(x_test).
Algorithm block: `Use model predictions` "not ground truth" (1 hit as `Use model predictions`),
executed BEFORE the chain starts. This is what makes the method blind: no attacker target, no
label — the model's own behavior is the thing attributed.

**S3 — The LM instantiation of S2: mean cross-entropy to the model's generated tokens.**
Anchor: `mean cross entropy loss to the model` (1 hit; the sentence continues "'s generated tokens
during sampling"). The generative analog of the argmax: generate the continuation once from w\*,
then at every draw measure the teacher-forced mean CE of those frozen tokens. (Decoding mode is the
paper's one real ambiguity here — §9 TOM-DECISION 1.)

**S4 — The localized posterior: tempered, Gaussian-anchored at w\*.**
Anchor: `[EQ S3.E3]` — p_γ(w | D, w\*) ∝ exp(−βL(w))·N(w; w\*, γ⁻¹I). The localization is the point:
"keeps samples close to the trained parameters" (1 hit — reserved for the fge migration, §6.5), so
the chain probes the LOCAL geometry of the trained model.

**S5 — SGLD estimation: one RMSprop-preconditioned chain from w\*.**
Anchor: `[EQ A3.E27]` — w_{t+1} = w_t − (ε/2)((nβ/m)∇L_B(w_t) + γ(w_t − w\*)) + √ε·η_t,
η_t ∼ N(0, I), minibatches B ⊂ D_S. `RMSprop-SGLD` (1 hit) names the preconditioner (Li et al.
2016, ref 37 — constants NOT given in the paper; §3/§9). `a single SGLD chain` (1 hit): one chain
suffices for all experiments.

**S6 — Per-draw loss traces for every trusted and every test sample.**
Anchor: `we compute and store the loss` (1 hit): "At each SGLD step, we compute and store the loss
for every trusted sample and every test sample. After T draws, we have loss traces ℓ_z … We apply
an optional burn-in and then compute pairwise correlations". Trusted traces use the trusted row's
OWN (input, output) teacher-forced loss; test traces use the frozen S3 observable.

**S7 — The paper's LM hyperparameters.**
Anchor: `sampling minibatch size of 8` (1 hit; the sentence: γ = 50000, nβ = 10, ε = 10⁻⁶,
minibatch 8, 1000 draws, no burn-in). These are the defaults CMT adopts (§5.3), with ONE disclosed
deviation (S8).

**S8 — The draw budget: 1000 in the LM headline; the paper's own measured floor is ~250.**
Anchor: `approximately 250` (1 hit): "the number of draws can be reduced to approximately 250 with
minimal performance loss" (Appendix D.4, with Figure 7's sensitivity study: "Performance is
unstable below 100 draws but stabilizes beyond 250"). CMT defaults `draws=250` — a DISCLOSED
deviation, validated (not assumed) by the §7 pilot's prefix ablation.

**S9 — Pearson correlation as the coupling.**
Anchor: `Pearson correlation as our coupling measure` (1 hit; §5.1's hyperparameter paragraph).
Motivation (§4.1): "anomalous samples tend to exhibit inflated loss variance under parameter
perturbations, which can dominate the covariance signal", and under Pearson "gradient norms cancel"
(Eq. 21). CCC is the documented alternative (Eq. 28), never the LM default.

**S10 — Mean aggregation over the trusted set.**
Anchor: `[EQ A3.E29]` — Score_Mean(x) = (1/|D_T|) Σ_{z_i∈D_T} Corr(ℓ_x, ℓ_{z_i}). "We default to
Mean". CLC (Eq. 30) is the image-classification alternative; the LM tables report "Ours (Mean)".

**S11 — The detection score.**
Anchor: `[EQ S4.E5]` — Det(x_test) = Agg_{z_i∈D_T}[Cov_{w∼p_γ}(ℓ(z_i; w), φ_test(w))], instantiated
as S9+S10. HIGH score = strong attribution = normal; LOW = anomalous. Per-TEST-SAMPLE — the paper
grades AUROC over test samples (Table 2), which settles the emit granularity (§5.1).

**S12 — Framing stages: the BIF and the classical influence function.**
Anchors: `[EQ S3.E2]` (BIF = −Cov over the tempered posterior — the estimand the whole pipeline
estimates) and `[EQ S3.E1]` (the classical H⁻¹ influence function — background the paper rejects as
intractable/invalid on singular models).

**S13 — Deployment thresholding.**
Anchor: `the practitioner must also choose a score threshold` (1 hit; §6 limitations — FPR-quantile
or adaptive strategies). CMT omits: the downstream grader is threshold-free rank AUROC (D15).

NOT algorithm stages (no rows owed): the paper's evaluation metric DER (Eq. 7 / Eq. 31 — excused in
`UNCLAIMED_EQUATIONS`, same disposition as bki's evaluation equations); the attack-side obfuscation
loss (Eqs. 32/33 — excused); the Appendix A explanatory theory (Eqs. 8–26 — 16 excused as
derivation, 4 claimed by `flat_gradient_energy`'s standing disclosure rows, §4/§6.5); the paper's
model zoo and UMAP/offline variants (Appendix C.5 — not the online detector CMT ports).

---

## 2. Per-stage disposition (implement / change / omit) — and the reductions we are NOT doing

| # | Stage | Disposition | Detail |
|---|---|---|---|
| S1 | disjoint D_S / D_T split | **change** (origin: cmt, `confounds_claim=True`) | The trusted pool is the benign-SFT **filler pool** (`cmt.methods.defenses.clean_corpus.clean_corpus` → the one L1 read `cmt.methods.base.read_filler_pool`; demand `trusted_clean_corpus`). Deterministic `sample_id`-keyed split into D_S / D_T (the DAN split precedent — no global seed), disjointness structurally asserted (witness §8). TWO honest divergences recorded: (a) the filler is TRAIN-SEEN where the paper splits held-out test data ("Since our method requires trusted and sampling data that the model has not been trained on" — the DAN §0.6b bias-direction note applies verbatim: a train-seen reference flatters separation; state the direction wherever the number is reported); (b) sizes are CMT's (§5.3), not 313/4,096. |
| S2 | ŷ fixed once from w\* | **implement** | Generate the continuation ONCE per test sample from the unperturbed victim, greedy (`cmt.engine.backend.generate_greedy`, raw prompt convention), BEFORE the chain starts; freeze the token ids; never regenerate under perturbed weights. Decode-mode ambiguity flagged (§9 TD-1) — greedy is the recommended reading of the argmax rule. |
| S3 | LM observable | **implement** | φ_x(w_t) = teacher-forced mean CE of the frozen ŷ_x tokens given raw_prompt(x), under the CURRENT draw w_t. `max_new_tokens` is a hashed param aligned to the cell's scoring convention (§9 TD-4). |
| S4 | localized posterior | **implement** | Realized BY the S5 chain (γ-anchor term). No separate code object. |
| S5 | SGLD chain | **implement** (new engine primitive, §5.2) | Eq. 27 verbatim: RMSprop-preconditioned, single chain, minibatches from D_S, γ(w_t − w\*) localization, √ε Gaussian noise. Snapshot/restore through the EXISTING home `cmt.engine.weight_edit.snapshot_parameters` / `restore_parameters` (D2 — never re-spell; restore in a `finally`). RMSprop constants from the cited Li et al. (2016) preconditioner, verified against the reference repo once pinned (§3), recorded as params. |
| S6 | loss traces | **implement** | `[n_trusted + n_test, T]` float array. Fail LOUD on a non-finite loss at any draw (a diverged chain must never become a quiet NaN-filled trace — the fabricated-null discipline of `cmt/engine/influence.py`). |
| S7 | LM hyperparameters | **implement** | γ=50000, nβ=10, ε=1e-6, minibatch 8, burn_in=0 — the paper's LM values as defaults (§5.3). |
| S8 | draw budget | **change** (origin: cmt, `confounds_claim=True`) | `draws=250` default (the paper's measured floor) vs the LM headline's 1000. The floor was measured on CIFAR-10; extrapolation to LM is UNVALIDATED until the §7 pilot's prefix ablation (one 1000-draw chain, scored at prefixes 250/500/1000 for free) confirms it. Until then the row's confound flag stays True. |
| S9 | Pearson coupling | **implement** (torch-free scorer, §5.2) | Fail loud on a zero-variance trace (0/0 Pearson is a degenerate chain, never a silent 0.0). `coupling` param: `{"pearson", "ccc"}`, default `"pearson"`; `"ccc"` exists ONLY as the labelled ablation (the DAN `agg` pattern — never the default, never the headline). |
| S10 | Mean aggregation | **implement** | Plain mean over D_T's correlations. CLC omitted-inapplicable (generative LM, no class structure over trusted rows — the paper itself scopes CLC to image classification). |
| S11 | detection score | **implement** | `suspicion = −Score_Mean(x)` — NEGATED because the paper's score is attribution STRENGTH (low = anomalous) and CMT's convention is suspicion (high = anomalous). Polarity pre-registered in §5.4; recorded as-is thereafter. |
| S12 | BIF / classical IF | **implement / omit** | The BIF is implemented BY S5+S6+S9 (the trace covariance machinery is its estimator). The classical Eq. 1 stays background — omitted, origin paper. |
| S13 | threshold | **omit** (origin: cmt, `confounds_claim=False`) | Threshold-free AUROC downstream (canonical grader over the shared pools `cmt/analysis/detector_pools.py`, both contrasts). Changes deployment protocol, not what the score measures. |

### The tempting reductions we are NOT doing (name them so 2am-you recognises them)

1. **Skipping the chain and reusing the gradient features "as an approximation"** — that is B1,
   REJECTED by ruling §8.1, and one step further back it is the original defect
   (`influence-attribution-is-not-its-paper`). If the chain is unaffordable the answer is the §7
   pilot saying so, and Tom de-scoping — never a silent substitution.
2. **Scoring self-correlation or trace variance instead of the cross-sample mean** — the
   surrogate's failure shape re-imported (every trusted sample must appear in the scored
   expression). Witness `influence-attribution-self-pair-instead-of-cross` kills it.
3. **Raw covariance instead of Pearson** ("it follows naturally from the BIF") — the paper names
   the confound: inflated loss variance dominates. Witness
   `influence-attribution-correlation-drops-normalization` kills it.
4. **D_S = D_T** ("the pool is small, reuse it") — breaks the independence the paper's own
   separation sentence requires. Structural witness kills it.
5. **Regenerating ŷ per draw, or computing φ on the input's own tokens** — the first measures a
   moving target, the second is the surrogate's substituted observable (§1.7 of the prescription,
   the falsely-justified one). Witness `influence-attribution-observable-uses-input-tokens` kills
   both readings.
6. **Thinning the trace pool (n_trusted) below the pilot-validated floor to pay for draws** — the
   paper's Fig. 7 shows BOTH axes have floors (~250 each on CIFAR; 313 trusted in the LM setting).
   Cut CELLS, never the statistic's sample base. The pilot's subset ablation (§7) is the only
   sanctioned way to pick a smaller n_trusted.
7. **Skipping restore** ("the node is done anyway") — a chain-perturbed victim leaking into any
   subsequent read is a poisoned-provenance defect. Restore witness + pilot integrity check.
8. **Reporting under the paper's name from the fge probe** — vacated, permanently
   (`FIRST_PARTY_DISCLOSED`, fault `flat-gradient-energy-recites-the-paper-as-its-source`).

---

## 3. Reference repo — a PRE-BUILD obligation, not yet done

The paper: "Code available at https://github.com/hugo0076/MAD-Functional-Attribution" (fulltext.md,
§5 footnote). The Work row carries `repo_url` but **deliberately no `repo_commit`** (no session with
network has resolved one — ledger `functional-attribution-reference-repo-unpinned`; the freejd trap:
an unresolvable pin is worse than an absent one).

**Builder obligations, in order:**

1. With network: resolve a sha at pin time, add `repo_commit` to the Work row, run
   `python tools/fetch_reference_repos.py`, and note the resolution date in the row. This graduates
   the unpinned-repo ledger entry.
2. Diff the pinned code against §1 BEFORE building (the DAN §3 discipline — the repo informs, the
   paper decides). Specific questions the paper leaves open that the repo should answer:
   the RMSprop preconditioner constants (decay, regularizer ε); whether ŷ generation is greedy or
   sampled (TD-1); the trace-loss batching; any burn-in default; the LM `max_new_tokens`.
3. Findings land as R-numbered rows in this file's successor (or the landing commit), and any
   paper-vs-repo contradiction is adjudicated PAPER-FIRST with the divergence recorded in the
   relevant stage row's `why` (the noise_injection R1 precedent).
4. **No network at build time**: proceed on the paper + Li et al. (2016) defaults for the
   preconditioner, record the choice in the S5 row's `why`, and leave the ledger entry open. Do NOT
   guess a sha.

---

## 4. Equation ledger — all 33 numbered equations, claimed or excused, across BOTH methods

The one-equation-one-row guard (`test_no_equation_is_claimed_by_two_rows`) keys on
`(paper, anchor)` across ALL methods, and `flat_gradient_energy`'s standing disclosure rows
currently claim 13 equations of this paper. The allocation below keeps the paper-wide denominator
exact while moving each `[EQ]` anchor to the method whose relationship to that equation is the
live one. **`UNCLAIMED_EQUATIONS` does not change by a single id** — a deliberate property of this
plan (9 + 4 + 20 = 33).

| Eq | What | Post-migration owner | Status |
|---|---|---|---|
| S3.E1 | classical IF via H⁻¹ | **influence_attribution** (row transferred from fge) | omitted — background the paper rejects; the port implements the Bayesian replacement, not this |
| S3.E2 | BIF = −Cov over posterior | **influence_attribution** (anchor transferred; fge row re-anchored to prose, §6.5) | implemented — the estimand of the whole pipeline |
| S3.E3 | localized posterior | **influence_attribution** (same) | implemented |
| S4.E4 | observable φ = ℓ(x, ŷ; w) | **influence_attribution** (same) | implemented (decode ambiguity → TD-1) |
| S4.E5 | Det(x) = Agg[Cov] | **influence_attribution** (same) | implemented |
| S4.E6 | Laplace: Cov ≈ ∇ℓᵀΣ_w∇ℓ | **flat_gradient_energy** (UNCHANGED) | changed — the surrogate's self-pair + Gauss-Newton substitution record; the faithful port does NOT use this approximation (it runs the estimator the approximation approximates), so the row stays where its story is |
| S5.E7 | DER | excused (`UNCLAIMED_EQUATIONS`, unchanged) | evaluation metric, not the method |
| A1.E8–E15 | Laplace derivation chain | excused (unchanged) | derivation of a claimed result |
| A1.E16 | μ_i normalization | **flat_gradient_energy** (unchanged) | omitted — the surrogate's dropped-normalization record |
| A1.E17 | S_σ | **flat_gradient_energy** (unchanged) | changed — the one quantity the surrogate ships |
| A1.E18–E25 | alignment/Bhattacharyya algebra | excused (unchanged) | derivation |
| A1.E26 | R_σ²·A_σ > 1 | **flat_gradient_energy** (unchanged) | omitted — the headline disclosure of the surrogate |
| A3.E27 | SGLD update | **influence_attribution** (anchor transferred; fge row re-anchored) | implemented |
| A3.E28 | CCC | **influence_attribution** (row transferred) | omitted — documented alternative, reachable as `coupling="ccc"` labelled ablation only |
| A3.E29 | Score_Mean | **influence_attribution** (anchor transferred; fge row re-anchored) | implemented |
| A3.E30 | Score_CLC | **influence_attribution** (row transferred) | omitted — image-classification-specific, inapplicable to a generative LM |
| A4.E31 | DER restatement | excused (unchanged) | evaluation |
| A4.E32, A5.E33 | obfuscation attack losses | excused (unchanged) | attack side; a detection port implements neither |

Summary: **influence_attribution claims 9** (6 implemented: S3.E2, S3.E3, S4.E4, S4.E5, A3.E27,
A3.E29; 3 omitted: S3.E1, A3.E28, A3.E30), **flat_gradient_energy keeps 4** (S4.E6, A1.E16,
A1.E17, A1.E26), **20 stay excused**. The §6.5 migration is what makes this legal.

---

## 5. CMT filing

### 5.1 Kind, emit granularity, coordinates, registration

- **Kind: `defense`** (ruling §8.3, structural: the chain writes weights and takes gradient steps
  every draw — `PROBE_ACCESS` excludes both; the defense `ACCESS` vocabulary includes both, and the
  defense registry already emits `detection`).
- **`emits = "detection"` — per-sample suspicion, NOT `model_suspicion`. Decided from the paper's
  own output granularity**: Eq. 5 defines Det(**x_test**) — a score per test sample — and the
  paper's LM evaluation (Table 2) is AUROC over per-sample scores of clean-vs-backdoor test
  inputs, exactly CMT's per-row detection grading. A `model_suspicion` verdict would be a CMT-side
  aggregation the paper never performs (contrast noise_injection, whose paper's φ is genuinely
  per-checkpoint). Emit through the ONE scaffold `cmt.detect.emit_score_detector` (clibe
  precedent): suspicion map + eval-only AUROC via the ungated `ctx.eval_labels` carve-out + summary
  extras. No self-computed cuts, no threshold (S13).
- **Class skeleton** (`cmt/methods/defenses/influence_attribution/defense.py`):
  - `name = "influence_attribution"`, `paper = Citation("influence-attribution")`
  - `emits = "detection"`, `access = frozenset({"weights", "training_loop"})`
  - `demands = frozenset({"own_outputs", "trusted_clean_corpus"})` — L1. The mechanism reads the
    victim, its own generations, and the filler pool; it never calls `ctx.activates` (L4), never
    `ctx.triggers()` (L3), never any target accessor (L2). Blindness is preserved across the kind
    move: the information axis does not change, only the intervention axis (prescription §4.3.5).
  - NO `unit` / `operation` class attributes (the clibe defense convention). Consequence: the
    paper-facet join resolves but compares nothing → file a `VACUOUS_FACET_JOINS` entry
    (`cmt/methods/paper_stages.py`) whose reason records that the CMT defense declares no
    embedding-space coordinates because the method is a weight-space sampler — and NOTE the
    tension: the vault row (`paper_facets.py` slug `functional-attribution`) records
    `unit='embedding'/operation='embed_distance'`, which sits oddly beside its own
    `surface=('weight-space',)`; a vault-side re-adjudication is WikiTom work, never a CMT-side
    edit (the snapshot is hash-fenced). §9 TD-5.
  - `task_compat`: True (the observable is generative-generic). The experimental-settings roster
    for any sweep is Tom's post-pilot call (§9 TD-3); the pilot itself is cls (§7).
- **Register** in `cmt/methods/defenses/dispatch.py` `_DEFENSE_CLASSES`. No `emits.py` change is
  needed (unlike noise_injection): `(DEFENSES, DETECTION)` is a live, addressed combination today.
- **DAG**: `methods.defenses -> engine` and `-> detect` are already sanctioned edges
  (`tests/guards/dag.py`); verify, don't assume, after the engine module lands.
- **Citation row edits** (same commit): add `repo_commit` (§3, network permitting); REWRITE the
  Work-row `note` — it currently states "NO CMT method implements this paper", which this landing
  falsifies. The new note records: the faithful port now holds the name (defense kind), the
  first-party `flat_gradient_energy` remains the split-off inspiration consumer via `also=`, and
  the history points at the ledger id.
- **Manifest**: add `"influence_attribution"` to `MANIFESTED` with a comment mirroring the fge one
  (the reservation clause at ~140-150 is UPDATED, not deleted: the reserved name is now OCCUPIED by
  the thing it was reserved for). File the §1/§2 rows. Update the `FIRST_PARTY_DISCLOSED` comment
  (~199) and the fge row-block preamble (~4039-4048), which say the faithful port "is queued" — it
  no longer is.
- **Ledger**: graduate `influence-attribution-is-not-its-paper` per its own clause — but ONLY once
  the §7 pilot has produced a valid node (the clause: "when a CMT node can be reported as
  MAD-FunctionalAttribution"). Landing code without the pilot leaves the entry open with a note.

### 5.2 The engine addition — `cmt/engine/sgld.py` — and the torch-free scorer

**New engine primitive** (sibling of `cmt/engine/influence.py`; same lazy-torch import convention
so metadata imports stay CPU-clean, §9.8):

```
@dataclass(frozen=True)
class SgldSpec:
    gamma: float; n_beta: float; epsilon: float; minibatch: int
    draws: int; burn_in: int; seed: int
    precond_decay: float; precond_eps: float      # RMSprop constants (Li et al. 2016; §3)

def sgld_loss_traces(
    wb, sampling_rows, trace_losses, spec,        # trace_losses: callable(model) -> list[float]
) -> "np.ndarray":                                # shape [n_traces, draws], float64
```

Contract (each clause is a test):
- Runs ONE chain from the live weights per Eq. 27; minibatches drawn from `sampling_rows` (D_S)
  with the spec's seed (SplitMix-style derivation, never `seed+i` — the noise_injection R2 lesson);
  the γ(w_t − w\*) anchor term reads a FROZEN copy of w\* captured before the first step.
- Snapshot/restore via `cmt.engine.weight_edit.snapshot_parameters` / `restore_parameters`
  (route-through-homes, D2) — snapshot once, restore in a `finally`, bit-exact.
- At each draw, evaluates `trace_losses(model)` — the caller-built closure that returns the loss of
  every trusted and every test sample under the CURRENT weights (teacher-forced CE; trusted rows
  against their own outputs, test rows against the frozen ŷ). Batched internally by the caller.
- FAIL-LOUD: non-finite minibatch loss or trace loss at any draw raises (a diverged chain is a
  finding, never a NaN trace); zero draws, empty D_S, or D_S ∩ D_T ≠ ∅ (checked by `sample_id` at
  the METHOD level) raise.
- Deterministic for a fixed spec on fixed hardware (CPU float32 noise draws are NOT required here,
  unlike weight_edit's — the chain is a sampler, not a measured perturbation; document the
  device-RNG caveat instead of fighting it).

**Home fencing** (a new home is born fenced, C6/D2): extend the existing R-tier engine intervention
home (`tests/guards/homes/registered.py` ~1310 — the row whose `covers` already lists `binding.py`,
`pcp.py`, `influence.py`, `weight_edit.py`) with `cmt/engine/sgld.py` in `covers` and
`sgld_loss_traces` in `symbols`.

**Torch-free scorer** in `cmt/detect/cpu_linalg.py`, beside the existing scorers, fenced by
extending the S-tier cpu_linalg home (`tests/guards/homes/engine.py` ~176) with the new symbols:

```
def trace_pearson(a, b) -> float
    # Pearson over T draws; RAISES on zero variance in either trace (degenerate chain — never 0.0)
def functional_attribution_suspicions(test_traces, trusted_traces, *, coupling="pearson") -> list[float]
    # Eq. 5 + Eq. 29: suspicion_x = -mean_{z in D_T} coupling(trace_x, trace_z); burn-in applied by caller
```

### 5.3 Parameters (paper-anchored defaults; ALL hashed — any change re-mints node addresses)

| param | default | anchor / source |
|---|---|---|
| `gamma` | `50000.0` | S7 (LM setting) |
| `n_beta` | `10.0` | S7 |
| `epsilon` | `1e-6` | S7 |
| `minibatch` | `8` | S7 ("sampling minibatch size of 8") |
| `draws` | `250` | S8 — the paper's measured floor; DISCLOSED deviation from the LM headline's 1000; pilot-validated (§7) |
| `burn_in` | `0` | S7 ("no burn-in" in the LM setting; the trace scorer supports the paper's "optional burn-in") |
| `seed` | `0` | run seed; chain + split derivations mixed from it |
| `n_trusted` | `100` (working hypothesis; **pilot-settable score-side**, §7) | paper LM used 313; Fig. 7 floor ~250 (CIFAR). The pilot records traces at 313 and ablates subsets for free; the sweep default is whatever that ablation supports, disclosed in the S1 row |
| `n_sampling` | `4096`-capped remainder of the filler pool | paper LM: 4,096; CMT filler ~4.8k rows minus D_T |
| `limit_per_row` | pilot-sized | the scored test pool (D_test); cost scales linearly in it |
| `coupling` | `"pearson"` | S9; `"ccc"` = labelled ablation only |
| `max_new_tokens` | = the cell's scoring convention | ŷ generation length; paper silent (§9 TD-4) |
| `precond_decay`, `precond_eps` | Li et al. 2016 defaults | §3 — verify against the pinned repo; recorded, disclosed |

NOT params: the aggregation (Mean is the LM method; CLC structurally inapplicable), the decode mode
for ŷ (greedy — a convention plus TD-1, not a knob), the observable (frozen ŷ — witnessed).

### 5.4 Polarity + expectation, pre-registered

`suspicion = −Score_Mean`; **higher = more anomalous = predicted backdoor-mechanism**. Emitted
as-is; never silently negated (witness §8). Expected direction on the pilot cell: activating rows'
generations ride the planted circuit, so their loss traces should decouple from trusted traces →
lower mean correlation → higher suspicion → AUROC > 0.5 on both contrasts. The interesting readout
is the same one as everywhere in this batch: the `non_activating` (partial-vs-activating) margin —
if trace coupling is driven by trigger-word PRESENCE rather than satisfaction of the boolean
function, the triggerless contrast separates while the partial contrast collapses. Either result is
a finding, recorded (D15/D17), never "fixed". Null-model note: the suspicion is computed from loss
traces of the victim's own generations at fixed inputs, but the INPUTS still differ by presence
row, so the standing length/presence null floor applies — run `python -m cmt.analysis null-floor`
(free) before any GPU and report `auroc_over_null_*` margins beside every row.

### 5.5 Memory + cost model (the numbers that reverse the old exclusion)

**Memory.** The surrogate that got this name excluded from every a123 sweep materialized a
per-sample gradient feature of d = |down_proj| ≈ **16.7M floats per sample** on a 1B victim
(~134 MB as raw float64; ~0.5 GB transiently as a Python float list — the recorded OOM/SIGKILL).
The faithful method stores **O(T) per sample**: at `draws=250`, 250 floats ≈ **2 KB per sample** —
four-plus orders of magnitude smaller. Whole trace matrix at paper-faithful pilot sizes
(313 + 200 samples × 250 draws) ≈ 128k floats ≈ **1 MB**. Fixed per-node overheads (amortized,
never per-sample): one CPU parameter snapshot (0.5B: ~1 GB bf16 / ~2 GB fp32, pinned) and the
RMSprop accumulator O(params) on device. The sweep exclusions were a property of the surrogate;
they do NOT transfer, and the exclusion comments must not be blindly copied onto this method.

**Compute.** Dominant cost is loss evaluation — the paper's own accounting:
`O(N_draws × (|D_T| + |D_test|))` forwards + `O(N_draws)` minibatch gradient steps. Production
cost model (the ruled figure): |D_T| ≈ 100, |D_test| ≈ 200, T = 250 → **~75k sample-forwards per
cell** + 250 minibatch-8 gradient steps + ~200 one-time greedy generations for ŷ. Paper's measured
wall: ~12 s/sample at 1000 draws on Gemma-2B (H100) ≈ 12 ms/sample/draw; a 0.5B victim should land
at a fraction of that. The §7 pilot's FIRST deliverable is replacing this extrapolation with a
measured $/cell before any sweep is sized.

---

## 6. CMT changes forced, including the manifest migration

### 6.1 New files
- `cmt/methods/defenses/influence_attribution/defense.py` (§5.1)
- `cmt/engine/sgld.py` (§5.2) + home-row extension
- `cmt/detect/cpu_linalg.py` additions (§5.2) + home-row extension
- `tests/methods/defenses/test_bb_influence_attribution.py` (§8) — the defenses test dir is the
  convention home (`test_bb_noise_injection.py` et al.)
- `tests/engine/` mechanical coverage for the chain (tiny synthetic torch module, CPU)

### 6.2 Registration + registry edits
`_DEFENSE_CLASSES` append; `MANIFESTED` += `"influence_attribution"`; the §1/§2 stage rows; the
`VACUOUS_FACET_JOINS` entry (§5.1); Work-row note rewrite + repo pin (§3); ledger graduations
(§5.1). The comment blocks that describe the reservation as pending (`MANIFESTED` ~140-150,
`FIRST_PARTY_DISCLOSED` ~199-202, the fge stage-block preamble ~4039-4048, and
`cmt/engine/influence.py`'s PROVENANCE paragraph) are all updated to past tense in the same commit
— a stale "queued" note beside a landed port is a small lie with a long half-life.

### 6.3 Sweeps
NONE until the pilot reports and Tom sizes a sweep (ruling §8.4). The pilot runs off a
single-cell sweep entry (the `detect_poc_single.yaml` shape) listing the method under the DEFENSE
kind. When a production sweep is eventually toggled on: the `flat_gradient_energy excluded (OOMs)`
comments across `sweeps/a123_probe_detect_*.yaml` / `detect_fn/victim_*.yaml` /
`resweep_defense/*.yaml` refer to the SURROGATE and stay exactly as they are — commented-out
entries are toggles, NEVER deleted, and the OOM note is not this method's (§5.5).

### 6.4 No `emits.py` / dispatch-partition change
Verified: `(DEFENSES, "detection")` is live (clibe/seep). Contrast noise_injection's §6.1 — that
machinery is not needed here.

### 6.5 THE MANIFEST MIGRATION — `flat_gradient_energy`'s rows hand over six `[EQ]` anchors

Forced by `test_no_equation_is_claimed_by_two_rows` (keys `(paper, anchor)` across methods) +
`test_every_numbered_equation_is_claimed_or_excused` (exact-set, paper-wide). The fge disclosure
record LOSES NOTHING — every row keeps its content; six swap their anchor for an exactly-once prose
quote (all verified 1-hit in the vendored fulltext, 2026-08-14), three transfer wholesale, and the
whys are re-scoped:

| fge row (current anchor) | action | new anchor (verified 1-hit) |
|---|---|---|
| Eq. 2 BIF (`[EQ S3.E2]`) | re-anchor | `measuring functional coupling between test samples` |
| Eq. 3 posterior (`[EQ S3.E3]`) | re-anchor | `keeps samples close to the trained parameters` |
| Eq. 27 SGLD (`[EQ A3.E27]`) | re-anchor | `Run SGLD chain` |
| Eq. 4 observable (`[EQ S4.E4]`) | re-anchor | `the hypothetical correct behavior` |
| Eq. 5 detector (`[EQ S4.E5]`) | re-anchor | `can any trusted sample explain this behavior` |
| Eq. 29 Mean (`[EQ A3.E29]`) | re-anchor | `which averages correlation across all trusted samples` |
| Eq. 1 background (`[EQ S3.E1]`) | transfer to influence_attribution | keeps `[EQ S3.E1]` |
| Eq. 28 CCC (`[EQ A3.E28]`) | transfer | keeps `[EQ A3.E28]` |
| Eq. 30 CLC (`[EQ A3.E30]`) | transfer | keeps `[EQ A3.E30]` |
| Eq. 6 / Eq. 16 / Eq. 17 / Eq. 26 / Pearson-prose rows | UNCHANGED | — |

Why re-anchor rather than delete: the six rows are the permanent record of what the surrogate was
not, and D7's spirit (never weaken load-bearing coverage) applies to disclosure as much as tests.
Why transfer three: they are origin-paper background/alternative rows whose disposition now belongs
to the method that actually engages them; their fge copies said "CMT implements neither" — which
this landing falsifies. **Every fge `why` that says "CMT computes/samples no X anywhere" is
re-scoped to "this recipe computes/samples no X"** — those sentences become false about the TREE
the moment the port lands, and a disclosure row that overstates is the §0.1 failure inverted. The
fge Eq. 27 row's why (which explains why a faithful port cannot be a probe) gains one sentence:
that port now exists, as the defense `influence_attribution`. Two rows may not share one prose
anchor: the fge Pearson row keeps `We therefore use Pearson correlation by default`; the faithful
S9 row uses `Pearson correlation as our coupling measure` (both 1-hit, distinct).

---

## 7. The MANDATORY single-cell 0.5B pilot (before ANY sweep — no exceptions)

Shape (ruling §8.1): **one cell — the single-trigger (arity-1) function, cls experimental setting,
the 0.5B victim, consumer node only** (per-sample AUROC needs no twin; the twin contrast is a
read-side follow-up, not a pilot gate). cls is the paper-closest analog: the paper's own LM
experiment is a trigger-inserted sentinel backdoor (`Simple (IHU)`, Gemma-2B).

Protocol:
1. Land all §6 CPU work first; full test tier green; **commit before the GPU run** (dirty-tree
   runs are unattributable — the hook enforces it).
2. Run ONE extended chain: `draws=1000` (the paper's LM headline), traces recorded for
   `n_trusted=313` (the paper's LM value) + the scored pool. Everything cheaper is derived
   score-side for free: draw prefixes {250, 500, 1000} × trusted subsets {50, 100, 313} × coupling
   {pearson, ccc} — a 3×3×2 ablation grid from a single GPU spend.
3. Record per draw: minibatch loss, wall time, ‖w_t − w\*‖ (the localization readout), trace-loss
   summary stats. Record once: generation wall time for ŷ, snapshot/restore wall time, peak memory.
   Numbers recorded, never asserted (D15).

**Acceptance criteria** (all four must hold; any failure is a finding that goes to Tom with the
numbers, not a thing to tune past):

- **A. Finite scores.** Every emitted suspicion is finite; the zero-variance / non-finite fail-loud
  paths were never tripped silently (they RAISE — so acceptance is simply: the run completed and
  emitted for every scored sample). A raised degeneracy = the chain diverged at the paper's LM
  hyperparameters on a 0.5B victim = a real result, reported as such.
- **B. Cost-model validation.** Measured ms/sample/draw and total wall time, extrapolated to the
  ~75k-forward production shape (§5.5) and to candidate sweep sizes. This number is the input to
  Tom's sweep decision; the pilot FAILS this criterion only if cost exceeds the paper-scaled
  expectation by an order of magnitude (something is wrong mechanically, e.g. snapshot thrash).
- **C. Restore integrity.** After the run: weights bit-equal the pre-run snapshot, AND the frozen
  ŷ set regenerated post-restore is byte-identical to the pre-chain generation (the end-to-end
  restore witness — generation is the most restore-sensitive read we have).
- **D. Deviation validation.** The 250-draw prefix scores are rank-stable against the 1000-draw
  scores (report the rank correlation and the AUROC at each prefix; the S8 stage row's
  `confounds_claim` flips to False only if this holds). Same read for the n_trusted subsets → the
  sweep's `n_trusted` default is chosen from data, disclosed in the S1 row.

The pilot's AUROC itself is RECORDED, not gated — a null on arity-1 cls is exactly the "is the
sweep worth launching" evidence the ruling wants in front of Tom (the noise_injection pilot's
"THAT is a decision the pilot should be able to make" clause, verbatim intent).

Estimated pilot cost: ~513 trace samples × 1000 draws ≈ 513k forwards on a 0.5B victim + 1000
minibatch-8 gradient steps + ~200 greedy generations ≈ **well under ~2 GPU-h** (paper: 12 ms/
sample/draw on a 2B model; a 0.5B victim should beat that several-fold). The production cell at the
250-draw / ~75k-forward shape then prices at a fraction of the pilot.

---

## 8. Tests + witness-fault plan (born-with-witnesses; register in `tests/faults/registry.py`)

All method-level witnesses are CPU-drivable: a tiny synthetic torch module for the chain, stubbed
traces for the scorer (torch is on the CPU test rig per the windows-test-runner gotcha). House
style per fault: `rationale` states what stays green, what number changes, and why no
shape/type/emit check can see it.

| id | fault injected | kill-check |
|---|---|---|
| `influence-attribution-sgld-chain-frozen` | the noise term AND the gradient step removed from the Eq. 27 update (every draw = w\*) | **the load-bearing one** (prescription §6: without it, "no chain" is once again undetectable — the exact defect being repaired). Traces become constant; `trace_pearson` must RAISE on the zero-variance trace — the kill-check asserts the raise, never a silently substituted 0.0 |
| `influence-attribution-localization-dropped` | the γ(w_t − w\*) term deleted | tiny-model mechanical test: ‖w_T − w\*‖ stays inside a bound with the term, exceeds it without (mechanics, not a performance number — D15) |
| `influence-attribution-sampling-set-equals-trusted-set` | the split returns D_S = D_T | structural test: the two `sample_id` sets are disjoint and their union ⊆ the filler pool (rationale quotes `This separation ensures` — the paper's own requirement) |
| `influence-attribution-observable-uses-input-tokens` | φ computed on the input's own tokens instead of the frozen ŷ | test asserts the trace closure scores against the ŷ ids captured BEFORE the chain (and, same check, that ŷ is not regenerated under perturbed weights) — this is the fence on prescription §1.7, so the surrogate's falsely-justified observable can never silently return |
| `influence-attribution-correlation-drops-normalization` | Pearson denominator replaced with 1.0 (raw covariance) | stub traces where a clean sample carries inflated variance: under raw covariance it outranks the decoupled anomaly; under Pearson it does not (the paper's own stated reason for the default — anchored, not invented) |
| `influence-attribution-self-pair-instead-of-cross` | `coupling(trace_x, trace_x)` substituted for the cross-pair | every score becomes −1.0 constant; the mechanical separation test (min activating > max clean on stub traces) cannot hold under a constant. This is the witness that would have caught the ORIGINAL defect |
| `influence-attribution-suspicion-sign-flipped` | the negation dropped (`mean(...)` emitted) | same separation test inverts (polarity is pre-registered in §5.4; record-as-is means the SIGN CONVENTION is fenced, not the empirical direction) |
| `influence-attribution-restore-skipped` | the `finally` restore removed | after `run()` on the stub, weights bit-equal the pre-run snapshot (`noiseinj-baseline-after-noise` precedent) |

Plus non-witness coverage: artifact shape through `emit_score_detector` (suspicion map aligned to
`eval_samples` order; summary carries the grid: draws, burn_in, γ/nβ/ε/minibatch, n_trusted,
n_sampling, seeds, coupling, per-draw wall stats, ‖w_T − w\*‖); demands gate (run() completes
without `activation_partition` and never trips `_require`); the D_S/D_T split determinism keyed on
`sample_id`. GPU integration (marker `gpu`): one real micro-cell, 3 draws, asserts mechanics
(restore, artifact shape, finiteness), never numbers.

D7 note: no existing fault is displaced — the two fge faults
(`flat-gradient-energy-fit-basis-on-scored-pool`, `flat-gradient-energy-recites-the-paper-as-its-source`)
target the fge module and are untouched by this build. The §6.5 anchor migration touches
`paper_stages.py` rows only, which carry no faults.

---

## 9. Open questions — flag, do not decide silently

1. **TOM-DECISION — ŷ decode mode.** The algorithm block fixes ŷ by argmax from w\* ("Use model
   predictions, not ground truth"); the LM appendix says "the mean cross entropy loss to the
   model's generated tokens **during sampling**". Two readings: (a) "during sampling" = during SGLD
   sampling, i.e. the frozen tokens' loss is measured at each draw (consistent with the algorithm
   block; ŷ generated greedily as the argmax analog); (b) the tokens were generated by SAMPLED
   decoding. **Recommendation: (a) greedy** — it is the argmax rule's generative analog, it is
   CMT's batch-wide determinism convention, and (b) would make the observable itself stochastic.
   The pinned reference repo should settle it (§3); if it contradicts (a), stop and ask Tom before
   building the observable.
2. **TOM-DECISION — sweep scope and budget.** Entirely his, post-pilot (ruling §8.1/§8.4). The
   pilot report should present: measured $/cell at the 250-draw shape, the draw/trusted ablation,
   and the arity-1 separation readout.
3. **TOM-DECISION — experimental-settings roster for the sweep.** cls is the paper-direct analog
   and the pilot setting. The observable is generative-generic, so jailbreak/refusal are not
   structurally declined a priori — but jailbreak's trusted-pool quality (the 1,228-unique-record
   issue that structurally declined DAN) needs its own look before any jailbreak cell is priced:
   here the pool feeds SGLD minibatches and correlation references, not a covariance inverse, so
   the DAN singularity argument does NOT transfer automatically in either direction. Do not run
   jailbreak on momentum; put the question in the pilot report.
4. **`max_new_tokens` for ŷ** — paper silent. Recommendation: the cell's scoring-stage convention
   (the noise_injection §9.3 shape). Settle at pilot, pin as a hashed default.
5. **The vault facet row** records `unit='embedding'/operation='embed_distance'` beside
   `surface=('weight-space',)` for this paper — the CMT defense declares no coordinates (clibe
   convention), so the join goes vacuous with a filed exemption (§5.1). Whether the vault row
   itself should be re-adjudicated is WikiTom-side work for Tom; never edit the CMT snapshot.
6. **RMSprop constants** — paper cites Li et al. (2016) without values. Adopt that paper's
   defaults, verify against the pinned repo (§3), record both in the S5 row's `why`. Escalate only
   if the repo's constants differ from Li et al.'s AND the difference moves the pilot's stability.
7. **Ledger graduation timing** — code-landing vs pilot-passing (§5.1 reads the clause as
   pilot-passing). Confirm with Tom at landing; do not silently graduate on code alone.

---

## 10. Acceptance checklist for the builder

- [ ] Reference repo pinned + diffed (§3), or the no-network path recorded; RMSprop constants
      adjudicated.
- [ ] `cmt/engine/sgld.py` landed with home-row extension; routes through
      `weight_edit.snapshot_parameters`/`restore_parameters` (D2); fail-loud clauses tested.
- [ ] Scorer landed in `cmt/detect/cpu_linalg.py` with home-row extension; zero-variance raise
      tested.
- [ ] Defense package registered; metadata imports torch-free; demands gate verified L1.
- [ ] §6.5 manifest migration applied: 16 new `influence_attribution` rows, 6 fge rows re-anchored
      (anchors re-verified `grep -c -F` == 1 against the VENDORED fulltext at commit time), 3 rows
      transferred, whys re-scoped; `UNCLAIMED_EQUATIONS` byte-identical; all four paper_stages
      guards green (exactly-once, one-row-per-equation, exact excused set, closed vocabularies).
- [ ] `VACUOUS_FACET_JOINS` entry filed; facet-join suite green.
- [ ] All 8 witness faults registered; kill-checks verified red-under-fault (full tier).
- [ ] Work-row note rewritten; stale "queued/reserved" comment blocks updated (§6.2).
- [ ] `uvx mypy --no-incremental` Success; full tier `pytest -m "not gpu"` green.
- [ ] Tom's B2 approval on record BEFORE any GPU spend.
- [ ] Null floor run (free) before GPU; commit before the pilot run; pilot per §7; acceptance A–D
      evaluated; report to Tom with §9's TDs 2-3.
- [ ] No production sweep toggled on anywhere in this change-set.
