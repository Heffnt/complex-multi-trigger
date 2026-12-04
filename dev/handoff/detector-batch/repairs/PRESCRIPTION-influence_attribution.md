# PRESCRIPTION — `influence_attribution`

Written 2026-08-14. Read-only diagnosis + mechanical repair order. Scratch (D26): never cited from
code; every claim below carries its own `file:line` evidence so the applier does not re-research.

**Paper**: Mechanistic Anomaly Detection via Functional Attribution, arXiv:2604.18970
(`cmt/citations.py:706-712`, slug `influence-attribution`, `wikitom_slug="functional-attribution"`).
**NOT vendored in CMT** — `vendor/papers/functional-attribution` does not exist (`ls vendor/papers/`
2026-08-14; 300+ slugs present, this one absent). The vault copy used for this diagnosis is
`c:/Users/heffn/Desktop/WikiTom/boolean-backdoor/lit-review/papers/functional-attribution/`
(`fulltext.md`, 1889 lines; `raw.html` present ⇒ the vendor tool will reach `full` depth).

**Implementation under audit**: `cmt/methods/probe/papers/influence_attribution/paper.py` (187 lines),
`cmt/engine/influence.py` (292 lines), `cmt/detect/cpu_linalg.py:264-301`.

---

# 1. VERDICTS

## 1.1 "no SGLD chain" — **CONFIRMED**

The paper's estimator is a Stochastic Gradient Langevin Dynamics chain from the trained weights:

- Algorithm block, Appendix C.4: `Run SGLD chain from $\mathbf{w}^{*}$ for $T$ steps using $D_{S}$,
  yielding $\{\mathbf{w}_{t}\}_{t=1}^{T}$` (vault `fulltext.md:1547`).
- Update rule, Eq. 27 (`fulltext.md:1493`); `fulltext.md:1497`: "At each SGLD step, we compute and
  store the loss for every trusted sample and every test sample."
- LM hyperparameters: 1000 draws, γ=50000, nβ=10, ε=1e-6 (`fulltext.md:1665`).

CMT runs **no chain and no parameter sampling of any kind**. The only parameter interaction in the
whole port is a single read-only backward per sample, `cmt/engine/influence.py:171` `loss.backward()`,
inside `per_sample_grad_feature` (`cmt/engine/influence.py:74-190`), and the port explicitly restores
the model's freeze state afterwards (`cmt/engine/influence.py:187-190`). There is no weight update
anywhere in `cmt/engine/influence.py` or `cmt/methods/probe/papers/influence_attribution/paper.py`.

## 1.2 "no covariance / no cross-sample term" — **CONFIRMED**

The paper's detector is a **cross-sample** statistic over the trusted set:

- Eq. 5 (`fulltext.md:342`): `Det(x_test) = Agg_{z_i ∈ D_T}[Cov_{w∼p_γ}(ℓ(z_i;w), φ_test(w))]`.
- Coupling default: `fulltext.md:352` "We therefore use Pearson correlation by default"; confirmed at
  `fulltext.md:432` "we use Pearson correlation as our coupling measure".
- Aggregation default, Eq. 29 (`fulltext.md:1519`): `fulltext.md:356` "We default to Mean, which
  averages correlation across all trusted samples."

CMT's suspicion is a **self**-statistic that never touches a trusted sample's feature after the basis
fit. `cmt/methods/probe/papers/influence_attribution/paper.py:87-88`:

```
basis = fit_curvature_basis(trusted_feats, rank=rank)
suspicions = influence_suspicions(test_feats, basis)
```

`influence_suspicions` (`cmt/detect/cpu_linalg.py:295-301`) is a per-row `self_energy`
(`cmt/detect/cpu_linalg.py:276-292`): `E(x) = Σ_k A_σ(λ_k)·⟨g_x, v_k⟩²`. Only `g_x` appears — there is
no `g_{z_i}`, no pairing loop, no correlation, no covariance. `grep -n "pearson\|corrcoef\|correlat"`
over `cmt/detect/cpu_linalg.py`, `cmt/engine/influence.py` and the recipe returns nothing relevant.

## 1.3 "an appendix self-energy factor substituted for the paper's method" — **CONFIRMED, and worse than filed**

The paper's Appendix A.3/A.4 is an **explanatory** derivation, never a proposed detector:

- Eq. 17 (`fulltext.md:1398`): `S_σ(μ) = Σ_i σ_i μ_i`; `fulltext.md:1396` "The weighted self-energy
  measures a gradient's magnitude under Σ_w-weighting".
- Eq. 25 (`fulltext.md:1438`): `A_σ = S_σ(μ_b)/S_σ(μ_c)`.
- Eq. 26 (`fulltext.md:1444`): the detection condition is **`R_σ² · A_σ > 1`** — two factors.
- `R_σ` (Eq. 24, `fulltext.md:1434`) is the *overlap ratio*, the cross-sample Bhattacharyya term.
  CMT drops it entirely. The audit's "other factor dropped" is exact.

Three refinements the audit did not carry, all newly established here:

**(a) CMT does not compute S_σ; it computes ‖g‖²·S_σ.** Eq. 16 (`fulltext.md:1392`) defines
`μ_i(z) = (g^(i))²/‖g‖²` — the energy distribution is **normalized**. `self_energy`
(`cmt/detect/cpu_linalg.py:284-292`) sums `⟨feature, v_k⟩²` with no division by `‖feature‖²`, and
nothing upstream normalizes: `fit_curvature_basis` (`cmt/engine/influence.py:231`) does
`np.asarray(trusted_features)` raw, and `per_sample_grad_feature`
(`cmt/engine/influence.py:185-186`) returns the raw flattened gradient. So CMT's suspicion is
dominated by raw gradient magnitude — precisely the failure the paper names and avoids:
`fulltext.md:352` "anomalous samples tend to exhibit inflated loss variance under parameter
perturbations, which can dominate the covariance signal", the stated reason it defaults to Pearson,
under which "gradient norms cancel" (Eq. 21, `fulltext.md:1416-1418`).

**(b) The symbol `A_σ` in CMT names a different object than `A_σ` in the paper.**
`cmt/detect/cpu_linalg.py:264-273` defines `flat_direction_amplification(λ, σ²) = σ²/(λ+σ²)` and
docstrings it as "A_σ(λ)". The paper's `A_σ` (Eq. 25) is a scalar **ratio of two populations'
self-energies**, not a per-direction weight. What CMT actually implements under that name is a
rescaling of the paper's `σ_i`: `σ²/(λ+σ²) = ((1/σ²)λ + 1)^{-1}`, i.e. `(βλ+γ)^{-1}` up to positive
scale — the Σ_w spectral weight of §4.2 (`fulltext.md:375` "the ordering inverts"). The *weighting* is
therefore defensible; the *name* misattributes an appendix ratio to it, which is how the docstring
reads as paper-anchored when it is not.

**(c) The curvature matrix is substituted.** Paper: `Σ_w = (βH_T + γI)^{-1}` where "H_T is the Hessian
of the trusted loss" (Eq. 6, `fulltext.md:369`). CMT: `G = (1/N) Σ g_i g_iᵀ`, an empirical
Gauss-Newton/Fisher outer product (`cmt/engine/influence.py:236` Gram branch,
`cmt/engine/influence.py:257` direct branch). Standard as an approximation, undisclosed as a
substitution.

## 1.4 "no manifest rows" — **CONFIRMED**

`influence_attribution` is absent from `MANIFESTED` (`cmt/methods/paper_stages.py:86-98`; the set is
`uniguardian, bki, bddr, mdp, erase_and_check, onion_ppl, jailguard, attdef_mitigation,
noise_injection, freejd`). `grep -n "influence" cmt/methods/paper_stages.py` → no hit in
`PAPER_STAGES` (starts `cmt/methods/paper_stages.py:313`), none in `KNOWN_FACET_DIVERGENCES`
(`:136`), none in `UNCLAIMED_EQUATIONS` (`:282`). Zero `PaperStage` rows exist for this method.

## 1.5 "no ledger entry" — **CONFIRMED**

`grep -n -i "influence\|functional.attribution\|self.energy\|curvature" vqc/ledger.yaml` returns a
single hit, `vqc/ledger.yaml:634`, which is about a *perturbation-discrepancy* source and unrelated.
No fidelity entry, no OOM entry (`grep -i "sigkill\|oom\|down_proj" vqc/ledger.yaml` → nothing
relevant).

## 1.6 "zero disclosure on the governed surface" — **CONFIRMED, and the docstrings affirmatively claim the opposite**

- `cmt/citations.py:706-712` — the `Work` row carries no note field.
- `cmt/methods/probe/papers/influence_attribution/paper.py:19-20`: "This is the BLIND and the
  **paper-faithful** choice".
- `paper.py:9-12`: "The paper's Mechanistic-Anomaly-Detection setting: fit a functional/gradient-space
  reference on a TRUSTED clean set … then flag each scored point whose self-energy … deviates".
  The paper's setting is a *correlation to each trusted sample*, not a deviation of a self-energy.
- `cmt/engine/influence.py:3-7` presents the module as "the … primitive MAD-FunctionalAttribution
  (arXiv:2604.18970) builds on".
- `cmt/detect/cpu_linalg.py:269` calls the damping factor "The single explicit knob the reference's
  SGLD dynamics realize implicitly" — an assertion of equivalence to a mechanism that is absent.

The only text stating the substitution is `dev/todo/mechanistic-detection-methods-plan.md:209,238`
("replaces its SGLD loss-trace sampling with a cheaper single-backprop Gauss-Newton eigenbasis") —
`dev/` scratch, ruled out as disclosure by D26.

## 1.7 NEW — the blindness justification is **factually wrong about the paper** (not previously filed)

`paper.py:17-23` and `cmt/engine/influence.py:9-17` justify the plain own-token LM loss with: "the
reference's SGLD loss traces are over the ordinary training loss, never a target-specific scalar".

The paper's observable is Eq. 4 (`fulltext.md:334`): `φ_test(w) = ℓ(x_test, ŷ_test; w)` with
`ŷ_test = argmax f_{w*}(x_test)` — "This places focus on the model's actual (potentially anomalous)
behavior rather than the hypothetical correct behavior" (`fulltext.md:336`). The algorithm block is
explicit: `{Use model predictions, not ground truth}` (`fulltext.md:1541`). For language models
specifically: "We measure the mean cross entropy loss to the model's generated tokens during
sampling" (`fulltext.md:1665`).

So the paper's observable is the loss on **the model's own generated continuation**, which is fully
blind — it needs no attacker target. CMT's own-input-token CE is a *different* observable, and the
docstring's dichotomy (own-token CE vs. attacker target) is a false one that makes an undisclosed
substitution read as a principled blindness requirement. `ctx.score_samples()` hands
`{sample_id, input}` (`paper.py:163-164`), and the victim is loaded white-box (`paper.py:160`), so
the faithful observable is reachable without any new oracle door.

## 1.8 NEW — the facet join is green but *vacuously*, and the recorded divergence is the defect

`cmt/methods/paper_facets.py:793-804` records the vault's coordinates for `functional-attribution`:
`engagement='intervene'`, `surface=('weight-space',)`, `goal=('detection','mitigation')`. CMT declares
`access = frozenset({"gradients"})` with the comment "never edits weights / retrains / changes
decoding" (`paper.py:122-125`). The join asserts **only** `unit`/`operation`
(`tests/methods/test_bb_paper_facets.py:40`), and both sides now read `embedding`/`embed_distance`
(`paper.py:118-119`, corrected 2026-08-13 per `paper.py:116-117`). The one facet that encodes the
defect — `engagement` — is recorded and never asserted. No guard can fire.

## 1.9 NEW — decisive scoping fact: **no production result depends on this method**

`influence_attribution` is excluded from every a123 production sweep:

- `sweeps/a123_probe_detect_cls.yaml:9` (and `_g3:9`, `_g4:11`, `_hf:11`): "influence_attribution
  excluded (OOMs on 1B models)". Same for the jailbreak (`:16`/`:18`) and refusal (`:17`/`:19`) files.
- `sweeps/detect_fn/victim_cls.yaml:44` (and `victim_jb`, `victim_ref`): "influence_attribution
  SIGKILLs on 1B models (unbounded down_proj gradient …)".
- `sweeps/resweep_defense/defense_cls_n1.yaml:41` (and the five siblings): commented out, "DROPPED
  2026-07-09: OOMs (SIGKILL) on 1B models". **These commented entries are toggles — never delete
  them** (Tom preference `commented-sweep-entries-are-toggles`).
- Still live only in `sweeps/mech_detect_census_n1.yaml:51` and `sweeps/detect_poc_single.yaml:3`.

**Consequence for the repair: a code repair costs no re-runs.** Nothing reported currently rides on
this method, so the choice is genuinely between *build it faithfully* and *de-roster it* — not between
*fix it* and *invalidate the corpus*.

There is an irony worth putting in front of Tom: the OOM is a property of the **surrogate**, not the
paper. CMT materializes a `d`-dimensional Python float list per sample where `d = |down_proj|`
(~16.7M floats on a 1B model — `cmt/engine/influence.py:185-186`,
`resolve_last_mlp_down` at `:54-71`). The paper stores **loss traces**: `O(T)` floats per sample,
T≈1000 (`fulltext.md:1497`). The faithful method's memory footprint is four orders of magnitude
*smaller*; its cost is forward passes, not RAM ("The dominant cost is loss evaluation",
`fulltext.md:1689`), and the paper measures the floor at ~250 draws (`fulltext.md:1689`).

## 1.10 Minor — stale docstring

`tests/methods/probe/test_bb_influence_attribution.py:5` still says "the (text, gradient_attribute)
taxonomy coordinate"; the live coordinate is `embedding`/`embed_distance` (`paper.py:118-119`). Fix in
passing.

## Verdict summary

| audit claim | verdict |
|---|---|
| no SGLD chain | **CONFIRMED** (§1.1) |
| no covariance / no cross-sample term | **CONFIRMED** (§1.2) |
| appendix self-energy substituted for the method | **CONFIRMED**, and it is not even S_σ — the ‖g‖² normalization of Eq. 16 is dropped (§1.3a) |
| no manifest rows | **CONFIRMED** (§1.4) |
| no ledger entry | **CONFIRMED** (§1.5) |
| zero disclosure | **CONFIRMED**; docstrings assert fidelity (§1.6) |
| vendoring owed | **CONFIRMED** — `vendor/papers/functional-attribution` absent |
| defense-kind re-file owed | **CONFIRMED as owed**; see §4 — recommendation is *yes*, and it is not contested |

---

# 2. THE REPAIR — Part A: disclosure (land this regardless of the §5 decision)

Everything in Part A is mechanical and carries no research risk. It must land even if Tom later
de-rosters the method, because the method is live in two sweeps today.

## A0. Vendor the paper (prerequisite for every anchor below)

```
PYTHONPATH=. python tools/vendor_papers.py functional-attribution
```

The vault root resolves from `--vault`, then `$CMT_WIKITOM_ROOT`, then the default checkout
(`tools/vendor_papers.py:36`); the vault copy is at
`c:/Users/heffn/Desktop/WikiTom/boolean-backdoor/lit-review/papers/functional-attribution/`.
Writes `vendor/papers/functional-attribution/{fulltext.md,anchors.json,source.json}`
(`tools/vendor_papers.py:16-23`). `raw.html` is present, so **verify the reported depth is `full`**;
`prose-only` or `extraction-failed` blocks every equation anchor below and must be escalated, not
worked around.

**Anchor-verification obligation.** The quotes and equation ids below were verified exactly-once
against the **vault's** `fulltext.md` (2026-08-14; `grep -Fc` = 1 for every prose quote listed). The
vendored `fulltext.md` is a *different* conversion (derived from `raw.html`, not the vault markdown —
`tools/vendor_papers.py:9-13`). The applier MUST re-run the exactly-once check against
`vendor/papers/functional-attribution/fulltext.md` before committing, and shorten any quote that
collides. The equation ids were read directly from `raw.html`'s LaTeXML anchors, so they should
transfer verbatim.

**Equation-id map** (read from `raw.html` `id="…"` attributes, 2026-08-14 — 33 numbered equations):

| paper Eq. | id | content |
|---|---|---|
| 1 | `S3.E1` | classical influence function, `H⁻¹` form |
| 2 | `S3.E2` | BIF = −Cov over the tempered posterior |
| 3 | `S3.E3` | localized posterior `p_γ` |
| 4 | `S4.E4` | observable `φ_test(w) = ℓ(x_test, ŷ_test; w)` |
| 5 | `S4.E5` | **the detection score** `Det(x) = Agg_{z_i∈D_T}[Cov(...)]` |
| 6 | `S4.E6` | Laplace decomposition, `Σ_w = (βH_T + γI)⁻¹` |
| 7 | `S5.E7` | DER evaluation metric |
| 8–26 | `A1.E8` … `A1.E26` | Appendix A theory (incl. 16 = μ, 17 = S_σ, 21 = ρ_σ, 24 = R_σ, 25 = A_σ, 26 = R_σ²A_σ>1) |
| 27–30 | `A3.E27` … `A3.E30` | Appendix C: SGLD update, CCC, Score_Mean, Score_CLC |
| 31–32 | `A4.E31`, `A4.E32` | Appendix D: DER restatement, obfuscation training loss |
| 33 | `A5.E33` | Appendix E: KL loss term |

## A1. `cmt/methods/paper_stages.py` — add to `MANIFESTED`

Insert into the `MANIFESTED` frozenset (`cmt/methods/paper_stages.py:86-98`), with a comment in the
established style:

```python
    # influence_attribution: manifested 2026-08-14 as the DISCLOSURE half of the defect filed in
    # vqc/ledger.yaml `influence-attribution-is-not-its-paper`. The rows below record a REDUCTION,
    # not a port: the paper's SGLD chain, its cross-sample covariance and its Pearson/Mean
    # aggregation are all absent, and what ships is one factor of an appendix EXPLANATORY condition.
    # Filing it is what makes that visible; it does not make it faithful (§0.3 of the batch handoff:
    # the manifest forces disclosure, it does not prevent reduction).
    "influence_attribution",
```

## A2. `cmt/methods/paper_stages.py` — add 14 `PaperStage` rows

Append a `# --- influence_attribution ---` block to `PAPER_STAGES` (`:313`). Every row takes
`method="influence_attribution", paper="functional-attribution"` and
`test="tests/methods/probe/test_bb_influence_attribution.py"`. Statuses use the closed vocabulary at
`cmt/methods/paper_stages.py:44-45`.

| # | `stage` | `anchor` | `status` | `origin` | `confounds_claim` | `why` (substance the applier writes up) |
|---|---|---|---|---|---|---|
| 1 | classical influence function via inverse Hessian — the baseline the paper replaces | `[EQ S3.E1]` | `omitted` | `paper` | `False` | background the paper itself rejects as intractable on singular models; CMT implements neither this nor its replacement |
| 2 | Bayesian influence function: influence = −Cov over the posterior, no Hessian inversion | `[EQ S3.E2]` | `omitted` | `cmt` | `True` | the paper's whole reframing. CMT computes no covariance anywhere (`cmt/detect/cpu_linalg.py:295-301` is a per-row self-energy) |
| 3 | localized posterior — Gaussian prior centred at `w*`, strength γ | `[EQ S3.E3]` | `omitted` | `cmt` | `True` | the object the chain samples from; CMT samples no distribution |
| 4 | SGLD estimation of the localized posterior (RMSprop-preconditioned, single chain) | `[EQ A3.E27]` | `omitted` | `cmt` | `True` | **the estimator**. `Run SGLD chain from w* for T steps` — CMT's only parameter interaction is one read-only backward (`cmt/engine/influence.py:171`) with the freeze state restored (`:187-190`) |
| 5 | observable = loss on the model's OWN prediction, not ground truth | `[EQ S4.E4]` | `changed` | `cmt` | `True` | CMT substitutes the mean next-token CE of the input's own tokens (`cmt/engine/influence.py:150-158`). The paper's LM observable is the loss to the model's generated tokens (`fulltext.md` "We measure the mean cross entropy loss to the model") — also blind, so the docstring's blindness justification (`paper.py:17-23`) does not license the substitution |
| 6 | detection score = aggregate over the trusted set of the loss-trace coupling | `[EQ S4.E5]` | `omitted` | `cmt` | `True` | **the detector itself**. CMT's score reads only `g_x` (`paper.py:87-88`); no trusted feature enters after the basis fit |
| 7 | Pearson correlation as the default coupling (norms cancel) | `We therefore use Pearson correlation by default` | `omitted` | `cmt` | `True` | CMT's statistic is unnormalized, so raw gradient magnitude dominates — exactly the failure the paper cites when choosing Pearson |
| 8 | Mean aggregation over all trusted samples | `[EQ A3.E29]` | `omitted` | `cmt` | `True` | no aggregation exists; there is nothing to aggregate without the cross term |
| 9 | CCC as the alternative coupling measure | `[EQ A3.E28]` | `omitted` | `paper` | `False` | a documented alternative the paper does not default to; recorded so its absence is a choice, not a gap |
| 10 | CLC aggregation for image classification | `[EQ A3.E30]` | `omitted` | `paper` | `False` | class-clustered aggregation is image-classification-specific (`For image classification, we find that Class-Clustered (CLC) aggregation performs better`); CMT's setting is generative LM, so Mean is the applicable default |
| 11 | Laplace decomposition of the covariance into a Σ_w-weighted gradient product | `[EQ S4.E6]` | `changed` | `cmt` | `True` | CMT keeps the Σ_w-style spectral weight but (a) applies it only to the self-pair `z = z'`, and (b) substitutes an empirical Gauss-Newton `G = (1/N)Σ gᵢgᵢᵀ` (`cmt/engine/influence.py:236,257`) for the paper's trusted-loss Hessian `H_T` |
| 12 | energy distribution `μ_i` — gradient energy NORMALIZED by ‖g‖² | `[EQ A1.E16]` | `omitted` | `cmt` | `True` | `self_energy` (`cmt/detect/cpu_linalg.py:284-292`) never divides by ‖feature‖², so CMT's statistic is ‖g‖²·S_σ, not S_σ |
| 13 | weighted self-energy `S_σ(μ) = Σ σ_i μ_i` | `[EQ A1.E17]` | `changed` | `cmt` | `True` | the ONE quantity CMT ships, and it ships it unnormalized (row 12). Note the naming defect: `flat_direction_amplification`'s docstring calls `σ²/(λ+σ²)` "A_σ(λ)" (`cmt/detect/cpu_linalg.py:264-273`), but the paper's `A_σ` is Eq. 25, a population ratio — what CMT implements is a rescaled `σ_i` |
| 14 | the detection condition `R_σ²·A_σ > 1` — two factors, and an EXPLANATION, not a detector | `[EQ A1.E26]` | `omitted` | `cmt` | `True` | **the headline disclosure.** CMT's shipped suspicion is one unnormalized factor of a two-factor sufficient condition the paper derives to explain *why* its detector works. The overlap ratio `R_σ` (Eq. 24, the cross-sample Bhattacharyya term) is dropped. The paper nowhere proposes self-energy as a score |

**Optional 15th row** if the applier prefers `R_σ` explicit rather than folded into row 14:
`stage="overlap ratio R_σ — the cross-sample term of the detection condition"`, `anchor="[EQ A1.E24]"`,
`status="omitted"`, `origin="cmt"`, `confounds_claim=True`. If added, drop `A1.E24` from A3 below.

## A3. `cmt/methods/paper_stages.py` — `UNCLAIMED_EQUATIONS` additions

Manifesting the method activates the claim obligation over all 33 equations. Rows above claim
`S3.E1-E3`, `S4.E4-E6`, `A1.E16`, `A1.E17`, `A1.E26`, `A3.E27-E30`. The remaining 19 are excused, in
three commented groups matching the existing style (`cmt/methods/paper_stages.py:282-310`):

```python
    # --- functional-attribution (influence_attribution) -------------------------------------------
    # Appendix A derivation chain. A1.E8-E15 are the Laplace expansion between the BIF definition
    # (claimed from S3.E2) and the Sigma_w-weighted gradient product (claimed from S4.E6); A1.E18-E23
    # are the alignment/Bhattacharyya algebra between the energy distribution (A1.E16) and the
    # detection condition (A1.E26); A1.E24/E25 name the two factors of that condition, which the
    # A1.E26 row already dispositions as a pair. Derivation OF a claimed result, never a step of the
    # method.
    "functional-attribution:A1.E8", "functional-attribution:A1.E9", "functional-attribution:A1.E10",
    "functional-attribution:A1.E11", "functional-attribution:A1.E12", "functional-attribution:A1.E13",
    "functional-attribution:A1.E14", "functional-attribution:A1.E15", "functional-attribution:A1.E18",
    "functional-attribution:A1.E19", "functional-attribution:A1.E20", "functional-attribution:A1.E21",
    "functional-attribution:A1.E22", "functional-attribution:A1.E23", "functional-attribution:A1.E24",
    "functional-attribution:A1.E25",
    # S5.E7 / A4.E31 are the Defense Effectiveness Rating, the paper's BackdoorBench evaluation
    # metric. Filing them would claim CMT implements the paper's EVALUATION, which it deliberately
    # does not (D15 — CMT records AUROC downstream). Same disposition as bki:S5.E8-E10.
    "functional-attribution:S5.E7", "functional-attribution:A4.E31",
    # A4.E32 / A5.E33 are the ATTACK side: the obfuscation training loss and its KL term used to
    # build the paper's obfuscated model organism. A defense port implements neither.
    "functional-attribution:A4.E32", "functional-attribution:A5.E33",
```

**If row 15 is added**, remove `A1.E24` from this list — the guard rejects an id that is both claimed
and excused. **Verify the excused ids RESOLVE in `anchors.json`** — `UNCLAIMED_EQUATIONS` carries its
own anti-laundering check requiring resolution (`cmt/methods/paper_stages.py:1815-1817`). If the
extractor misses appendix ids the way it did for freejd, file the gap as a ledger entry rather than
silently narrowing the denominator.

**Also check the id-prefix convention.** Existing entries key on the *paper slug*
(`"mdp-masking-differential-prompting:A1.E11"`, `"noise-injection-sandbagging:A5.E3"`), so
`functional-attribution:` is the right prefix here even though the method is `influence_attribution`.
Confirm against the guard before committing.

## A4. `cmt/methods/paper_facets.py` / `KNOWN_FACET_DIVERGENCES` — one entry

The `unit`/`operation` pair matches, so the join is green; the divergence is in a recorded-only facet
and needs its own row so it stops being invisible. Add to `KNOWN_FACET_DIVERGENCES`
(`cmt/methods/paper_stages.py:136`):

```python
    'influence_attribution:engagement': (
        "port-diverges — the vault records engagement='intervene' / surface=('weight-space',) for "
        "functional-attribution (paper_facets.py:793-804), and it is RIGHT: the paper's estimator is "
        "an SGLD chain that perturbs the trained weights (Eq. 27). CMT declares access={'gradients'} "
        "and an observe-only probe (paper.py:122-125). This is NOT a vault misfiling and NOT a "
        "spans-both case — it is the fidelity defect itself, filed as vqc/ledger.yaml "
        "`influence-attribution-is-not-its-paper`. It is recorded here because the join asserts only "
        "unit/operation (test_bb_paper_facets.py:40), so engagement can diverge silently forever. "
        "The kind question it implies is settled in the same ledger entry: a faithful port belongs in "
        "the defense kind beside clibe, which is already a weight-perturbation DETECTOR emitting "
        "per-sample detection (defenses/clibe/defense.py:29-31)."
    ),
```

Confirm the guard's key format for a recorded-but-unasserted facet before landing; if
`KNOWN_FACET_DIVERGENCES` is keyed strictly to asserted facets, record the same text as a
`PaperStage` `why` on row 4 instead and note it in the ledger entry.

## A5. `vqc/ledger.yaml` — one new entry

Schema at `vqc/ledger.yaml:4-16`. Insert with the other architecture-ruling entries:

```yaml
- id: influence-attribution-is-not-its-paper
  kind: alignment
  created: 2026-08-14
  cites: [D11, D15, C2]
  title: "influence_attribution ships one factor of an appendix condition, not the paper's detector"
  graduates_when: >-
    EITHER the method is re-implemented faithfully — an SGLD chain from w* over the trusted sampling
    set, per-sample loss traces, Pearson coupling and Mean aggregation over the trusted set (Eqs. 5,
    27, 29) — and re-filed under the kind whose contract permits weight-space sampling (defense,
    beside clibe); OR the current mechanism is renamed off the paper's name, re-filed as a
    first-party method, and the citation demoted to "inspired by". Disclosure rows in
    cmt/methods/paper_stages.py are NOT graduation — they record the debt, they do not pay it.
  notes: >-
    Diagnosed 2026-08-13 (dev/handoff/detector-batch/audit/GROUP-2.md §5), re-verified with file:line
    evidence 2026-08-14 (dev/handoff/detector-batch/repairs/PRESCRIPTION-influence_attribution.md).
    The paper (arXiv:2604.18970) estimates a Bayesian influence function by an SGLD chain from the
    trained weights and scores a test sample by the MEAN PEARSON CORRELATION between its loss trace
    and each trusted sample's loss trace. CMT implements none of that: one read-only backward per
    sample, a Gauss-Newton eigenbasis over trusted gradients, and a per-sample self-energy in the
    flat directions. That statistic is one factor of Eq. 26's two-factor EXPLANATORY condition
    (R_sigma^2 * A_sigma > 1) with the cross-sample factor R_sigma dropped, and it is not even
    S_sigma — Eq. 16's ||g||^2 normalization is absent, so raw gradient magnitude dominates, the
    exact confound the paper avoids by defaulting to Pearson. Scope note: the method is EXCLUDED
    from every a123 production sweep (OOM/SIGKILL on 1B models — sweeps/a123_probe_detect_cls.yaml:9,
    sweeps/detect_fn/victim_cls.yaml:44, sweeps/resweep_defense/defense_cls_n1.yaml:41), so NO
    reported number depends on it and a code repair costs no re-runs. The OOM is a property of the
    surrogate, not the paper: CMT materializes a d-dimensional gradient per sample (d ~ 16.7M on a
    1B model), while the paper stores O(T) loss traces with T ~ 250-1000.
```

If a second entry is wanted for the naming defect, file
`influence-attribution-a-sigma-misnamed` (`kind: descent`, cites `[C2]`) against
`cmt/detect/cpu_linalg.py:264-273`. Optional — §1.3b is already covered by stage row 13.

## A6. Docstring disclosure — replace the fidelity claims

These are the surfaces that currently assert the opposite of the truth. Land all four **in the same
commit as A1–A5**; a manifest row that a docstring contradicts is worse than neither.

**(i) `cmt/methods/probe/papers/influence_attribution/paper.py`, replace lines 17-23** (the
"paper-faithful choice" paragraph) with:

> **FIDELITY: this is NOT the paper's detector.** MAD-FunctionalAttribution estimates a Bayesian
> influence function by running an SGLD chain from the trained weights (Eq. 27) and scores a test
> sample by the MEAN PEARSON CORRELATION between its loss trace and each trusted sample's loss trace
> (Eqs. 5, 29). This recipe implements none of that: one read-only backward per sample, a
> Gauss-Newton eigenbasis over the trusted gradients, and a per-sample self-energy in the flat
> directions. That statistic is ONE FACTOR of the two-factor condition the paper's Appendix A.4
> derives to EXPLAIN why its detector works (`R_σ² · A_σ > 1`, Eq. 26); the cross-sample factor
> `R_σ` is dropped, and the `‖g‖²` normalization of Eq. 16 is absent, so the score is dominated by
> raw gradient magnitude — the confound the paper avoids by defaulting to Pearson. The loss proxy is
> likewise substituted: the paper's observable is the loss on the model's OWN generated tokens
> (Eq. 4), which is equally blind. **Numbers from this recipe are numbers from a CMT-invented
> flat-direction energy statistic inspired by this paper, and must not be reported as
> MAD-FunctionalAttribution.** Every divergence is filed as `PaperStage` rows in
> `cmt.methods.paper_stages` and as ledger entry `influence-attribution-is-not-its-paper`.

**(ii) `cmt/methods/probe/papers/influence_attribution/paper.py:9-12`** — strike "The paper's
Mechanistic-Anomaly-Detection setting:" and open with "The CMT trusted-reference setting (see the
FIDELITY note above):".

**(iii) `cmt/engine/influence.py:1-17`** — strike "the … primitive MAD-FunctionalAttribution
(arXiv:2604.18970) builds on" (line 3) and "the BLIND, paper-faithful proxy" (lines 10-11); replace
with a one-line pointer to the recipe's FIDELITY note. The primitive is fine on its own terms; only
its provenance claim is false.

**(iv) `cmt/detect/cpu_linalg.py:264-273`** — strike "The single explicit knob the reference's SGLD
dynamics realize implicitly" (line 269) and add: "NAMING: the paper's `A_σ` is Eq. 25, a ratio of two
populations' self-energies. What this function computes is a rescaling of the paper's per-direction
`σ_i = (βλ_i + γ)⁻¹` (§4.2). The name is retained for call-site stability and the mismatch is filed
as `PaperStage` row 13."

**(v) `cmt/citations.py:706-712`** — if the `Work` dataclass has a note/annotation field, add a
one-line pointer to the ledger id. If it does not, skip; do not add a field for this.

**(vi) `tests/methods/probe/test_bb_influence_attribution.py:5`** — `(text, gradient_attribute)` →
`(embedding, embed_distance)`.

**Part A repair size**: ~1 manifest-set line, 14 `PaperStage` rows, 20 `UNCLAIMED_EQUATIONS` ids,
1 facet-divergence entry, 1 ledger entry, 6 docstring edits, 1 vendor-tool run. **No behavior change,
no new test, no re-runs.** One focused session.

---

# 3. THE REPAIR — Part B: the minimal faithful fix (only if §5 selects "build")

Two shapes, in increasing fidelity. **B2 is the recommendation**; B1 is the fallback if compute is
refused.

## B1 — restore the cross-sample term under the paper's OWN Laplace approximation

Restores Eq. 5's shape using the gradient features CMT already computes, no chain.

Paper equations restored: **Eq. 6** (`Cov ≈ ∇ℓ(z)ᵀ Σ_w ∇ℓ(z')`), **Eq. 21**
(`ρ_σ(z,z') = gᵀΣ_w g' / √((gᵀΣ_w g)(g'ᵀΣ_w g'))`), **Eq. 29** (Mean aggregation).

New home: `cmt/detect/cpu_linalg.py`, beside `self_energy` (which stays — it becomes the denominator).

```
def sigma_weighted_inner(f_a, f_b, basis) -> float:
    # Σ_k A_σ(λ_k)·⟨f_a, v_k⟩·⟨f_b, v_k⟩   — Eq. 14/20, the shared kernel; self_energy is a==b
def sigma_correlation(f_a, f_b, basis) -> float:
    # Eq. 21: sigma_weighted_inner(a,b) / sqrt(self_energy(a)·self_energy(b)); fails loud on a
    # non-positive denominator (a zero-energy feature is degenerate, never silently 0.0)
def functional_attribution_suspicions(test_feats, trusted_feats, basis) -> list[float]:
    # Eq. 5 + Eq. 29: suspicion = -mean_over_trusted(sigma_correlation(g_x, g_z, basis))
    # NEGATED because the paper's score is an attribution STRENGTH (low = anomalous) and CMT's
    # convention is suspicion (high = anomalous).
```

`paper.py:87-88` becomes a call to `functional_attribution_suspicions(test_feats, trusted_feats,
basis)`. Everything else in the recipe is unchanged. This still substitutes Gauss-Newton for `H_T`
and the observable is still owed the Eq. 4 fix (use the victim's own greedy continuation), so B1 is
**disclosure-with-a-smaller-gap**, not fidelity. It keeps stage rows 4 and 5 at `omitted`/`changed`
and flips 6, 7, 8, 11, 12 to `implemented`/`simplified`. **It does not fix the OOM** — the
`O(d)`-per-sample feature is untouched, so the sweep exclusions stand.

## B2 — the faithful port (RECOMMENDED if building)

New engine primitive, `cmt/engine/sgld.py` (sibling of `cmt/engine/influence.py`, same lazy-torch
convention):

1. **Chain** — Eq. 27: `w_{t+1} = w_t − (ε/2)·((nβ/m)·∇L_B(w_t) + γ(w_t − w*)) + noise`, RMSprop-
   preconditioned, minibatches `B ⊂ D_S`. `D_S` and `D_T` are DISJOINT subsets of the trusted pool
   (`fulltext.md` "a sampling set"); CMT's `read_filler_pool` (`cmt/methods/base.py:121`) supplies
   both — split it, do not reuse.
2. **Traces** — at each step, record `φ_x(w_t)` for every `x ∈ D_T ∪ D_test`. Per Eq. 4 and the LM
   spec, `φ_x` is the mean CE to the model's own generated tokens, with `ŷ_x` fixed ONCE from `w*`
   before the chain starts. Memory: `[|D_T| + |D_test|, T]` floats — a few MB, versus today's
   ~16.7M-float-per-sample feature.
3. **Score** — Eq. 29 over Eq. 5: `Score(x) = mean_{z∈D_T} pearson(ℓ_x, ℓ_z)`; suspicion = `−Score`.
   Torch-free, belongs in `cmt/detect/cpu_linalg.py` beside the existing scorers.
4. **Restore `w*`** — the chain must run on a working copy or restore state in a `finally`, matching
   the discipline already at `cmt/engine/influence.py:187-190`.

Defaults from the paper's LM setting (`fulltext.md:1665`): γ=50000, nβ=10, ε=1e-6, minibatch 8,
draws=1000, burn-in 0. Ship `draws=250` as the CMT default with the paper's own Fig-7 floor cited
("the number of draws can be reduced to approximately 250"), and record the deviation as a stage row
rather than silently choosing it.

**Kind**: this cannot be a probe. `PROBE_ACCESS` (`cmt/methods/probe/infra/base.py:52-62`)
"deliberately EXCLUDES `weights` / `training_loop`" and the registry rejects an access outside it
(`cmt/methods/probe/infra/dispatch.py:109-112`). File it as a **defense** with
`access = frozenset({"weights", "training_loop"})`, `emits = "detection"`,
`demands = frozenset({"trusted_clean_corpus"})` — see §4.

**Cost check before building**: `|D_T| ≈ 100`, `|D_test| ≈ 200`, `T = 250` → ~75k forwards per cell on
a 0.5B–1.7B victim, plus 250 minibatch gradient steps. Compare against the paper's own measurement
(12 s/sample on Gemma 2-2B at 1000 draws, `fulltext.md:1693`) before committing sweep capacity.

---

# 4. Vendoring + the kind re-file

## 4.1 Paper vendoring — see A0

Slug `functional-attribution`; vault copy present with `raw.html`; expect `full` depth.

## 4.2 Reference-repo vendoring — the code, per `.gitattributes` policy

The `.gitattributes` header is the storage-policy home: *"Method reference repos — re-clonable at an
in-tree commit pin; reference material, never imported, so the clones are gitignored and only the
pins are tracked."*

Mechanism: the clone cache is `$CMT_REFERENCE_CACHE` or the gitignored `reference_repos/`
(`cmt/citations.py:1689-1691`); the pin lives on `Work.repo_commit` and is verified by
`resolve_reference_repo` (`cmt/citations.py:50-51, 1694-1715`); the fetcher is
`tools/fetch_reference_repos.py`.

**Task**: the paper states `Code available at https://github.com/hugo0076/MAD-Functional-Attribution`
(`fulltext.md:418`). Add `repo_commit="<sha>"` to the `influence-attribution` `Work` row
(`cmt/citations.py:706-712`), pinning a specific commit; then
`python tools/fetch_reference_repos.py`. **Do NOT copy code into the tree** — reference material,
never imported.

**Warning, from freejd.** `cmt/methods/paper_stages.py:1848-1851` records a pin that no session could
resolve, so its repo-side facts are "RECORDED ON TRUST". Resolve the sha at pin time and note in the
`Work` row when it was resolved. If the applier cannot reach GitHub (this diagnosis had no network),
leave the pin unset and file a one-line ledger entry rather than guessing a sha — an unresolvable pin
is worse than an absent one.

## 4.3 The defense-kind re-file — RECOMMENDED, and **not** genuinely contested

**Recommendation: yes. A faithful port is a `defense`, not a `probe`.** Filing this TOM-DECISION
would overstate the disagreement; CMT already contains the exact precedent.

Reasoning:

1. **The probe contract structurally forbids it.** `PROBE_ACCESS`
   (`cmt/methods/probe/infra/base.py:52-62`) "deliberately EXCLUDES `weights` / `training_loop` (a
   weight edit / retrain is intervention, not observation — the defense rung)", and
   `dispatch.py:109-112` rejects a probe reaching past it. An SGLD chain perturbs `w` on every step
   (Eq. 27) using minibatch gradients over `D_S` — both `weights` and `training_loop`. There is no
   reading of the probe contract under which this fits.
2. **The defense contract permits exactly this and preserves the grading.** `ACCESS`
   (`cmt/methods/base.py:102-104`) includes `weights` and `training_loop`, and a defense may declare
   `emits = "detection"` (`cmt/methods/defenses/base.py:74-77`, the `detection+` node kind).
3. **`clibe` is the precedent, and it is nearly the same shape.**
   `cmt/methods/defenses/clibe/defense.py:1` — "CLIBE — weight-perturbation backdoor **detector**";
   `:29-31` — `access = frozenset({"weights", "activations"})`, `emits = "detection"`; `:39` —
   `demands = frozenset({"trusted_clean_corpus", ...})`. A weight-perturbing, trusted-clean-fit,
   per-sample-suspicion detector already lives in the defense kind and is AUROC-graded downstream.
   `influence_attribution` would sit beside it with a *narrower* demand set (no `target_behavior`).
4. **It is the ruling already on the record.** Batch handoff §0.2: the root cause was that "the
   classification system silently selected the algorithm", against Tom's explicit ruling *"we should
   change CMT to fit the methods, rather than changing the methods to fit CMT"*. Re-kinding is that
   ruling applied.
5. **Blindness is not lost.** `demands = {"trusted_clean_corpus"}` is the same L1 floor the recipe
   declares today (`paper.py:132`). The chain reads no trigger, no twin, no partition; `ŷ` comes from
   the victim's own argmax. Moving kinds changes the *intervention* axis, not the *information* axis.

**Consequences the applier must handle** (mechanical, not contested):

- The package moves `cmt/methods/probe/papers/influence_attribution/` → `cmt/methods/defenses/
  influence_attribution/`, registering through `cmt/methods/defenses/dispatch.py` instead of
  `cmt/methods/probe/infra/dispatch.py:10`. Check the DAG statute (`tests/guards/dag.py`) — the
  defense layer's declared edges already include `engine`, which the probe layer also has, so no new
  edge should be needed; verify rather than assume.
- Node addressing changes with the kind. **This is free right now**: §1.9 establishes no a123 result
  exists to strand. Land it before any sweep runs it, not after.
- Sweep updates: `sweeps/mech_detect_census_n1.yaml:49-51` and `sweeps/detect_poc_single.yaml:3` move
  the name from the probe list to the defense list. The six commented-out
  `sweeps/resweep_defense/*.yaml` entries are **toggles — never delete them** (Tom preference
  `commented-sweep-entries-are-toggles`); update the comment text in place if the kind changes.
- `tests/guards/homes/registered.py` and `tests/guards/homes/engine.py` both mention the method —
  re-point, do not delete (D7: never weaken load-bearing coverage).

**TOM-DECISION — see §5.** The *kind* is settled; what needs Tom is the *scope*: build B2, build B1,
or de-roster.

---

# 5. TOM-DECISION — build, half-build, or de-roster

Part A (disclosure) lands unconditionally. The open question is what happens after.

| option | what ships | fidelity | cost | note |
|---|---|---|---|---|
| **A only** | today's mechanism, honestly labelled | not the paper | ~1 session | The method must then be **renamed off the paper's name** and refiled as first-party (there is precedent: `FIRST_PARTY` at `cmt/methods/paper_stages.py:106`). Reporting a first-party statistic under "MAD-FunctionalAttribution" is the §0.1 failure mode even with rows filed. |
| **A + B1** | Eq. 5/6/21/29 shape restored, no chain | closer; still a substitution | +~1 session | Cheapest thing that is recognisably the paper's *score*. Still OOMs on 1B (the `O(d)` feature is untouched), so still unsweepable. |
| **A + B2** | the paper | faithful | new engine primitive + kind move + GPU budget | The only option that lets the number be reported as the paper's. Memory is *better* than today's; the cost is forward passes. |

Framing for the decision: no reported number depends on this method today (§1.9), so this is a
forward-looking choice about whether the roster keeps an SGLD-based mechanistic-anomaly detector —
a category with no other representative in CMT — not a repair of published results.

Recommendation: **A + B2**, with A landed immediately and B2 scoped against the compute check in §3.
If B2 is refused, take **A only** *with the rename* — B1 buys partial fidelity that is still
unsweepable, which is the worst return on the three.

---

# 6. WITNESS-FAULT PLAN

Format: `tests/faults/registry.py` `Fault(id, target_file, match, replacement, killed_by, created,
rationale)` — see the existing `influence-attribution-fit-basis-on-scored-pool` at
`tests/faults/registry.py:1005-1021`. Every new test registers at least one witness the kill-check
verifies (D8, `born-with-witnesses`).

## Part A adds no tests, so it needs no witnesses

The `paper_stages` / `paper_facets` / ledger guards are structural and already witnessed; adding rows
exercises existing checks. Docstring edits are prose. **Do NOT add a test for Part A.**

**One existing-witness obligation**: the current fault
`influence-attribution-fit-basis-on-scored-pool` matches the literal line
`    basis = fit_curvature_basis(trusted_feats, rank=rank)` (`tests/faults/registry.py:1010`). B1 and
B2 both move or delete that line. Under D7 the fault is not deleted — it is **replaced in the same
commit** by the witnesses below, with the commit message pairing the removal to its replacements.

## Witnesses for B1

- **`influence-attribution-correlation-drops-normalization`** — in `sigma_correlation`, replace the
  Eq. 21 denominator with `1.0` (raw Σ_w inner product instead of the correlation). *Killed by* a test
  where one clean row carries a large-norm gradient in trusted-STEEP directions: under raw covariance
  it outranks the flat-direction anomaly; under Eq. 21 it does not. This is the paper's own stated
  reason for defaulting to Pearson, so the witness is anchored, not invented.
- **`influence-attribution-self-pair-instead-of-cross`** — in
  `functional_attribution_suspicions`, replace `sigma_correlation(g_x, g_z, basis)` with
  `sigma_correlation(g_x, g_x, basis)`. Every score becomes 1.0 and the ranking collapses to ties.
  *Killed by* the mechanical separation test (`min activating > max clean`), which cannot hold under
  a constant. This is the witness that would have caught the original defect.
- **`influence-attribution-suspicion-sign-flipped`** — drop the negation in the suspicion
  (`-mean(...)` → `mean(...)`). *Killed by* the same separation test, which then inverts. Cheap, and
  it guards a real hazard: the paper's score is attribution *strength*, CMT's convention is
  *suspicion*.

All three are drivable by the existing torch-free CPU harness on stubbed gradient arrays — the same
`_TRUSTED_FEATS` / `_CLEAN_FEATS` / `_ACTIVATING_FEATS` fixtures at
`tests/methods/probe/test_bb_influence_attribution.py:42-46`. No GPU, no torch (test docstring, `:9-17`).

## Witnesses for B2 (in addition to B1's, which still apply to the scorer)

- **`influence-attribution-sgld-chain-frozen`** — remove the Langevin noise term AND the gradient
  step from the update, so every draw equals `w*`. Traces become constant, Pearson is `0/0`.
  *Killed by* a fail-loud degeneracy test asserting the scorer raises on a zero-variance trace —
  never a silently substituted 0.0 (the fabricated-null discipline already established at
  `cmt/engine/influence.py:19-25` and `:249-253`). **This is the load-bearing one**: without it, "no
  chain" is once again undetectable, which is the exact defect being repaired.
- **`influence-attribution-localization-dropped`** — delete the `γ(w_t − w*)` localization term from
  Eq. 27. The chain wanders off the trained model and stops probing local geometry. *Killed by* a
  mechanical test on a tiny synthetic model asserting `‖w_T − w*‖` stays inside a bound with the term
  and exceeds it without. Mechanics, not a performance number (D15).
- **`influence-attribution-sampling-set-equals-trusted-set`** — set `D_S = D_T` instead of the
  disjoint split. *Killed by* a structural test asserting the two index sets do not intersect. The
  paper's own separation requirement ("This separation ensures that the trusted samples used for
  computing correlations are independent of those driving the sampling dynamics").
- **`influence-attribution-observable-uses-input-tokens`** — swap `φ_x` back to the input's own-token
  CE instead of the model's generated tokens. *Killed by* a test asserting `φ` is computed against
  the frozen `ŷ_x` captured before the chain. This witnesses the Eq. 4 fix specifically, so a future
  session cannot re-introduce §1.7 silently.

Each fault's `rationale` must state the invisibility property in the house style: what stays green,
what number changes, and why no shape/type/emit check can see it.

---

# 7. Repair-size estimate

| piece | size | risk |
|---|---|---|
| A0 vendoring | 1 command + depth check | low; escalate if depth < `full` |
| A1–A5 registry + ledger rows | ~14 stage rows, 20 excused ids, 2 registry entries | low, mechanical; the one trap is the equation-claim denominator (verify excused ids resolve in `anchors.json`) |
| A6 docstring disclosure | 6 edits across 4 files | low |
| 4.2 reference-repo pin | 1 field + 1 fetch | low; leave unset rather than guess a sha |
| B1 (if selected) | ~3 functions in `cpu_linalg.py` + 1 call-site + 3 witnesses + tests | medium |
| B2 (if selected) | new `cmt/engine/sgld.py`, kind move to `defenses/`, sweep + guard-home updates, 4 witnesses + tests, GPU budget | high |

**Part A alone: one focused session, zero behavior change, zero re-runs.** That is the bar to clear
before anything else in this method is touched — it is live in two sweeps today and every governed
surface currently asserts a fidelity it does not have.

---

# 8. RULING (delegate, on Tom's behalf, 2026-08-14)

Spot-checks performed before ruling: §1.2/§1.3a-b (`cmt/detect/cpu_linalg.py:264-301` — unnormalized
self-energy, `A_σ` misattribution, SGLD-equivalence claim all present verbatim), §1.6
(`paper.py:17-23` "paper-faithful" claim present), §4.3 (`PROBE_ACCESS` exclusion at
`probe/infra/base.py:48-60`; clibe at `defenses/clibe/defense.py:29-31` — exact as filed), §1.9
(sweep exclusions confirmed across a123/detect_fn/resweep_defense), and the `FIRST_PARTY` precedent
(`paper_stages.py:120`, `perturbation_discrepancy`). The prescription's evidence held on every check.

## 8.1 Scope — **A only, with the rename, now; B1 REJECTED; B2 deferred to Tom with a recommendation to build (pilot-scoped)**

- **De-roster: REJECTED.** The disclosure + rename removes the misnaming harm entirely (principle 4's
  "misnamed is worse than either alternative" is satisfied by the rename, not by deletion), the
  renamed first-party statistic keeps a working flat-direction comparator on the roster, and §1.9
  means de-rostering buys nothing tonight that the rename does not.
- **B1: REJECTED outright**, adopting §5's own analysis: it buys partial fidelity that is still not
  the paper (Gauss-Newton for `H_T`, wrong observable) and still OOMs at 1B, so it can never be
  reported as MAD-FunctionalAttribution *and* can never run in a production sweep — the worst return
  of the three. Do not build it as a waypoint either; if B2 later lands, B1's three functions are
  subsumed by B2's scorer and would be dead code.
- **B2: deferred to Tom, with this delegate's recommendation to BUILD it, pilot-first.** This
  sub-question is genuinely his under principle 3: B2 is a new engine primitive (`cmt/engine/sgld.py`)
  plus a standing GPU line-item, and Tom declined pre-committing exactly this class of spend today
  (noise-injection 700→pilot). Recommendation shape: a single-cell pilot on a 0.5B victim at the
  paper's own 250-draw floor (§3 cost check: ~75k forwards/cell) to price the sweep before any
  roster-wide commitment. The forward-looking case is real — it would be CMT's only SGLD-based
  mechanistic-anomaly representative, and §1.9 shows the faithful method's memory footprint is four
  orders of magnitude *smaller* than the surrogate that got it excluded.

## 8.2 Rename — **`flat_gradient_energy`**, filed FIRST_PARTY; the paper-anchored name is vacated and reserved

The shipped statistic is ‖g‖²·S_σ — an unnormalized flat-direction gradient energy in a trusted
Gauss-Newton eigenbasis. It is not the paper's detector (§1.2), not the paper's S_σ (§1.3a), and not
an influence attribution in either the classical (Eq. 1) or Bayesian (Eq. 2) sense — no trusted
sample's influence on anything is ever attributed. The name must therefore (a) carry no paper
attribution and (b) claim no paper symbol. Ruling:

- **New method name: `flat_gradient_energy`.** Descriptive of exactly what is computed, in the house
  style of its true siblings (`spectral_signatures`, `perturbation_discrepancy`). Names containing
  `self_energy`, `s_sigma`, `influence`, or `attribution` are rejected — each would re-assert a paper
  object the code does not compute.
- **File it in `FIRST_PARTY`** (`cmt/methods/paper_stages.py:120`), beside
  `perturbation_discrepancy` — whose registry row is already the tree's recorded example of exactly
  this repair (a wrongly inherited citation corrected to first-party).
- **Demote the citation to "inspired by"** per the ledger entry's own graduation clause (A5): keep
  the `influence-attribution` `Work` row as the inspiration reference, but no `Citation`-anchored
  fidelity claim survives on the method surface.
- **`influence_attribution` / the paper's name is VACATED and RESERVED** for the B2 faithful port
  (as a defense-kind method), should Tom approve it. No first-party statistic may ever ship under it
  again.
- The rename is part of the disclosure obligation, not B-scope: Part A's manifest rows filed under a
  name that still claims the paper would be the §0.1 failure mode with extra paperwork (§5's A-only
  row says this). Node re-addressing is free right now (§1.9 — nothing to strand); land the rename
  in the same change-set as Part A, before any sweep next runs the method.

## 8.3 Defense-kind re-file — **CONFIRMED, scoped to the faithful port**

The prescription's §4.3 reasoning is confirmed, not overruled: `PROBE_ACCESS` structurally excludes
`weights`/`training_loop` (verified at `probe/infra/base.py:48-60`), an SGLD chain touches both on
every step, clibe is the exact in-kind precedent (weight-perturbing, trusted-clean-fit,
`emits="detection"`, AUROC-graded), and Tom's standing ruling ("change CMT to fit the methods") makes
this the already-decided case, correctly not filed TOM-DECISION. **One scoping clarification the
prescription implies but should be explicit**: the kind move applies to the *faithful port* (B2) if
and when built. Today's mechanism — the renamed `flat_gradient_energy` — is genuinely observe-only
(one read-only backward; `access={"gradients"}` ⊆ `PROBE_ACCESS`) and **stays a probe**. The §4.3
consequence list (package move, dispatch, DAG check, sweep list moves, guard-home re-points) attaches
to the B2 work order, not to Part A.

## 8.4 Tonight vs queued — **all B-scope work QUEUED; Part A + rename are the only work authorized from this prescription**

No production result depends on this method (§1.9, verified), so nothing tonight's verification runs
need is gated on it. Tonight's ~60 GPU-h cap is prioritized to new-method builds and arity-1
verification (principle 2), and B2's SGLD cost competes with that directly. Part A + the §8.2 rename
are CPU-only, zero-re-run, one-session work and may land tonight or in the next focused session;
B2 (and its kind move) is queued behind Tom's §8.1 decision.

## 8.5 Rationale

(1) Fidelity is paramount and disclosure unconditional — so the one thing that cannot wait is taking
the paper's name off a statistic that is not the paper's, which the rename delivers at zero GPU cost;
principle 4 is satisfied without losing the comparator. (2) B1 fails both of the roster's tests at
once — it is neither faithful enough to report under the paper's name nor sweepable enough to compare
like-for-like (principle 5) — so it is scope creep with no payoff (principle 6). (3) B2 is the only
option that ever yields a citable MAD-FunctionalAttribution number, but it is a new engine primitive
plus a standing GPU commitment, precisely the spend class Tom declined to pre-commit today
(principle 3, noise-injection 700→pilot), so it goes to him with a build-recommendation and a
pilot-first shape rather than being ruled by a delegate overnight. (4) The kind re-file needs no
escalation because the codebase already decided it — the probe contract structurally rejects SGLD and
clibe is the standing precedent — and confirming it costs nothing since no node exists to strand.
(5) Queuing all B-scope work protects tonight's capped GPU budget for the runs that do gate
production results (principle 2), which this method, excluded from every a123 sweep, does not.
