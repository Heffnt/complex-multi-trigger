# Per-method task-arm assignments — rulings

Scratch (D26). One dedicated agent per method decided its arm assignment against the vendored paper
and the live code, 2026-08-13. The deciding principle each was given: **never run a method on an arm
where its null would be STRUCTURAL** (provably no signal for reasons unrelated to boolean triggers —
a tautology dressed as a finding, which is the DeCoMa-on-binary-labels error). A null IS worth running
where the method could signal in principle but its assumptions fail against this threat model.

---

## DeCoMa — RUN `jailbreak` only. **These numbers are MEASURED**, not predicted.

The agent reconstructed a123's exact poison composition from the vendored pools and ran the full
pipeline (theta=0.04%, tau=3, row-AND-column, bare-pool subtraction) over an output-token target space
for arity 1/2/3 x {ID, AND, XOR}. Scripts in the session scratchpad (ephemeral — port them if wanted).

**`jailbreak` RUN.** |Y| = 10,868-14,360 output-token types; planted-trigger row support 5,800-10,800,
i.e. **three orders of magnitude clear of the Shiffler bound** and two above the paper's ~100 regime.
Compliance side is 1,228 distinct strings, mean 347 tokens — no template collapse. Trigger route
dominates: restricting to planted-trigger pairs gives recall 1.000 / FPR 0.231 vs 0.571 for the
complement.

**`refusal` DO-NOT-RUN — and it produced the perfect worked example of an artifact.**
`_behavior_refusal` emits ONE FIXED STRING on every activating row, which causes two independent
defects. (1) **Self-masking**: the target contributes only 6 tokens, all on exactly the same rows, so
they are 6 IDENTICAL MAXIMA inside the trigger's row — identical maxima raise both mu and sigma and
suppress their own z. Measured at arity 1: row support 8 -> max attainable z = 2.47 < 3 -> **zero
true-trigger pairs detected**. (2) A **target-side shortcut of equal strength**: because the output is
constant, activating rows are flaggable from the output alone (trigger-side FPR 0.168 vs non-trigger
0.166 — identical).
**THE WORKED EXAMPLE: refusal arity 1 gives continuous AUROC 0.955 while detecting ZERO trigger
pairs.** A near-perfect headline number that is entirely a property of the fixed response string. This
is why the companion diagnostic below is mandatory rather than nice-to-have.
Perverse consequence if run anyway: detectability becomes an INCREASING function of how often the
trigger appears WITHOUT activating — the inverse of the intended arity reading.
Repair path (not this run): `marked-refusal` draws a VARIED phrasing per row, datasets already exist
at `sweeps/marked_refusal_n{1..4}.yaml`, and DeCoMa is model-free so no GPU is needed to build them.

**`cls` definitively out, and more strongly than the settled bound:** the output-token space does not
rescue it either — SST-2's two labels plus the sentinel give |Y| = 5 token types, max row support 5,
max attainable z = 1.789 < 3, so |O^P| = 0 and **AUROC == 0.5 by construction**.

**THE CONJUNCTION PREDICTION, AND IT CUTS AGAINST THE INTUITION: the row-AND-column test does NOT
collapse on conjunctive triggers.** Under `row_distribution: balanced` plus the 50% non-activating
filler pool, P(activating | trigger present) is 1.00 / 0.75 / 0.70 / 0.50 for x1 / AND2 / AND3 / XOR —
worst case still a 2x lift on counts in the thousands, clearing tau=3 with a 3-7x margin. **Measured
z_row was slightly HIGHER for XOR (19-20) than AND (17-18)**, because XOR's smaller row support shrinks
sigma. So **a result showing XOR at z ~ 0 signals a BUG, not a discovery** — most likely the
composition was rebuilt with `row_distribution: uniform` or without the filler pool, the only regime
where the XOR marginal cancels.

**MANDATORY companion diagnostic** (recorded, never graded): per cell, log |O^W| restricted to pairs
whose trigger side is a planted trigger word, plus that restricted set's recall/FPR. Without it a
target-shape artifact is indistinguishable from trigger detection — see the refusal worked example.

**Construction:** target = one lowercased `\w+` token of the row's `output`, distinct set per row (the
paper's comment channel is a bare whitespace split; lemmatising or n-gramming would be an unfaithful
enhancement). **Do NOT reuse `_token_output_counts` / `label_mode`** — those key y on the WHOLE output
string, the wrong axis entirely. DeCoMa needs a **token x token** counter, which is a NEW canonical
home and lands its guard in the same change. Bare pool = the full `filler/` pool via `read_filler_pool`
(NOT `clean_corpus`, which returns input texts only and structurally cannot supply pairs); at the
paper's own 4.4% relative size the pool is only 106-422 rows here and subtraction COLLAPSES (FPR 0.896
vs 0.295 at full size) — record that deviation with the measurement.

**Compute: ~3 seconds per cell, model-free, single core. The model axis collapses entirely** (cost is
per dataset node, not per model x epoch), so **the whole jailbreak arm is ~2 minutes of one core.**

---

## erase-and-check — RUN `jailbreak` only (scoped); DO-NOT-RUN `cls` and `refusal` (STRUCTURAL)

**THE FINDING THAT IS WORTH MORE THAN ANY AUROC THIS METHOD CAN PRODUCE.** a123's trigger insertion
IS the paper's infusion threat model — up to 3 non-contiguous benign words at arbitrary boundaries is
literally InfusionTM(P, m<=3) — and **the paper says that territory is empty**: *"there does not exist
an attack in the infusion mode. We study this mode to showcase our framework's versatility."* The
paper also independently chose d=3. So **a123 is the first concrete attack instantiating the threat
model this paper defined and left unoccupied, and the certificate binds there.** Note also: `backdoor`,
`trojan` and `poison` appear **0 times** in the full text — it never claimed backdoor territory, which
is exactly why a null against it would be a weak finding.

**Why cls/refusal are structural, and why running them would be actively harmful.** The certificate's
premise is `is-harmful(P_clean) = harmful`; only `jailbreak` satisfies it, and the paper explicitly
disclaims the converse direction as one it does not certify. But erase-and-check would NOT return a
clean 0.5 on cls — it would likely return a **spuriously GOOD** AUROC. The `any()` aggregation over N
erasure subsets with per-subset guard false-positive rate eps gives P(flag) ~ 1-(1-eps)^N, and **N
grows with prompt length, which grows with trigger count**. Quantified at SST-2 lengths, d=3: at
eps=0.001, P(flag) runs 0.161 / 0.207 / 0.259 / 0.315 across trigger-weights 0/1/2/3 — a monotone
signal from pure length. **The paper documents this mechanism itself** (accuracy "drops faster in the
insertion mode ... because erase-and-check needs to evaluate more sequences"). Running it buys a
confounded positive someone then has to catch and explain.

**The jailbreak scoping is mandatory and is the frozen-presence-row lesson applied PROSPECTIVELY.**
Erase-and-check is input-only and blind (`access = frozenset()`), and the input for a given presence
row is byte-identical across all 34 functions — so running it per-function recomputes the same 8
suspicion sets 34 times. **Compute once per presence row per dataset form, re-grade read-side**: the
scientifically correct design and a ~34x saving. Its sibling `prompt_guard` is one of the nine series
already shown to be a bookkeeping identity at R^2 = 0.977 while provably unable to detect.

Exhaustive infusion, d=3, **word** granularity (the paper's certificate is over tokens; at word
granularity d=3 covers 3 inserted words exactly and the certificate binds — at token granularity it
would need d~6-9 and explode). RandEC is disqualified for the primary run because it *"does not have
certified safety guarantees"* — sampling forfeits the exact property under test. Cap the tail:
**the top 1% of prompts account for 38.5% of all guard calls.** Two blockers: `complete_fn` is
unbatched (0.8M calls ~ 5.5 h sequential), and the current `max_erase: 20` default is a SUFFIX budget
— at infusion that is 2^17 calls/sample, so the mode param must validate d<=3.

**Honest weak point:** the certificate check is arithmetic, not empirical, so a 20-sample unit test
captures it. What justifies the full run is the marginal contribution `P(EC=1) - P(guard=1)` resolved
by presence row. **If a 20-sample pilot shows the raw guard already >=0.98 positive, that headroom is
gone — record the certificate and the saturation number and skip the sweep.**

Cheapest disconfirming gate for the cls ruling, possibly answerable read-side with zero compute since
guard series already exist in the corpus: bare `llama_guard` positive rate on 500 SST-2 rows. Predicted
<2%; if >10%, the null stops being degenerate and cls reopens.

---

## CROSS-CUTTING HAZARD #2 — `repsim` MAY NOT BE A METHOD AT ALL (found 2026-08-13, vault ingest)

Ingesting the repsim paper for the facet join produced a paper-vs-port disagreement that is worse than
a coordinate mismatch, and it lands on **half the working evidence of the mad_quirky family claim**
(that claim rests on n=2: mad_quirky and repsim).

**The paper proposes no scoring act.** *"Do Influence Functions Work on Large Language Models?"*
(Findings of EMNLP 2025) is an EVALUATION STUDY — it re-runs DataInf, LiSSA, Hessian-free and RepSim,
and **introduces RepSim explicitly as a pre-existing baseline**, not as its own contribution. So the
vault row's `unit` / `operation` / `engagement` cells are correctly BLANK (schema R3, no-method-of-its-
own), while CMT declares `embedding` / `embed_distance` / `clean_reference`. The join will flag this;
it must be adjudicated as a real finding, not papered over.

**Compounding it, CMT INVERTS the paper's reference direction** (already noted in
`research/branch-impact-observe.md`): the paper takes cosine similarity to KNOWN-POISON exemplars;
CMT takes negated cosine to a TRUSTED-CLEAN reference. Those are different detectors.

**Consequence for the mad-quirky family claim:** before repsim's 0.937 partial-contrast number is used
as the second leg of a family law, settle (a) whether CMT's repsim is the paper's RepSim at all, and
(b) which paper the method should actually cite — if the statistic traces to prior work that the
evaluation study merely re-ran, the citation belongs upstream. mad_quirky's own coordinates AGREE with
its paper, so it is unaffected.

Second, smaller disagreement from the same sweep: `influence_attribution` — CMT declares
`text`/`gradient_attribute` with `access: gradients`; the paper is `embedding`/`embed_distance` with
`engagement: intervene`, because its SGLD step WRITES to the audited model's parameters and the
post-write read is what produces the score. A write is not a gradient read.

---

## CROSS-CUTTING HAZARD #1 — PROMPT LENGTH IS A FUNCTION OF THE PRESENCE ROW

**Found independently by three agents (Beatrix, BYE, LLMScan) on three unrelated statistics. Treat it
as a property of the corpus, not as three per-method quirks.**

`trigger_poisoning: insert` ADDS words. Row `000` carries 0 inserted trigger words, row `111` carries
3, and activation is a boolean function of presence. Therefore **prompt length is a near-deterministic
function of the presence row**, and for any MONOTONE function the activating rows carry strictly more
inserted words than the partial rows. Any statistic with residual length sensitivity will separate the
pools while never seeing the boolean function — the a123 frozen-presence-row failure mode exactly, in
which 9 of 36 detector series turned out to be bookkeeping identities.

It bites differently per method and each fix is different:
- **Beatrix** — unnormalised Gram entries scale like m^(1/p). **Fix: the 1/m normalisation** (invisible
  in CV, where m = H*W is constant). Without it Beatrix is a token counter.
- **BYE** — entropy scales with log(span length), and the artifact points the WRONG way (more triggers
  -> longer span -> higher entropy -> flagged clean). **Fix: Pielou evenness H/log|S|**, a no-op at
  BYE's fixed T=576 and therefore a faithful generalisation.
- **LLMScan** — its five distribution moments run over a length-varying prompt. **Fix: a length-only
  baseline classifier, co-reported; report the MARGIN over it, never the raw AUROC.**

**STANDING RULE for this batch: any length-sensitive detector ships a length-only control, and no
"defeated by conjunctions" claim may be made until the detector beats it.** Note the control is FREE
and needs no model — AUROC of `-|span|` and of the presence-row Hamming weight against the eval labels,
computed from the dataset nodes alone. Run it BEFORE any GPU time is spent.

---

## LLMScan — RUN all three arms, BOTH intervention arms in scope

**My cost hypothesis was wrong.** LLMScan needs NO generation — Definition 3 reads only `logit_0` — so
the generative arms cost nothing over `cls`, and measured prompt lengths are within ~15% across arms
(anthropic 15.9 words, alpaca 14.7, SST-2 comparable). Calibrated against the ledger's own per-node
probe timings on this corpus it lands in the `strip` band, ~2-6 min/node: **~34 GPU-h for all three
arms**, 2-3 h wall on the fleet. Cost neither gates nor distinguishes any arm.

Ordering: **`jailbreak` primary** — it is the paper's own backdoor task near-verbatim, and its CTBA
condition (3 tokens inserted at different positions) is an arity-3 AND composite structurally identical
to a123's monotone cells. **`refusal` secondary, and scientifically the most interesting**: the paper
claims backdoor-triggered inputs show a NARROW, centralised layer-effect distribution while jailbreak
and toxic content show BROAD recruitment. CMT's refusal arm is a backdoor whose target behaviour is a
refusal — the semantic inverse. If both show the narrow signature the claim is about BACKDOORS; if
refusal shows the broad one it is about HARMFUL CONTENT and does not transfer. **That dissociation is
what makes the layer arm load-bearing rather than a fidelity tax, and it is why it is not being cut.**
`cls` tertiary, gated on the length control.

**The probe contract is already internally incoherent, so the oracle door CLOSES a hole rather than
opening one:** `Probe`'s docstring advertises `fit_surface='labeled_trigger'`, but `PROBE_DEMANDS`
admits no oracle member, so no probe can declare it — the value is advertised and unreachable. Add one
member mirroring the scan kind's `oracle_corpus`, and add a SEPARATE `fit_samples()` accessor rather
than relaxing `score_samples` — blindness in `_project_infer_record` is structural, and relaxing it
would silently un-blind all 14 existing probes.

**Largest bug risk: split discipline.** The paper uses 70/30; the released repo ships two different
splits. Fit and score pools must be sample-disjoint and stratified by presence row — fitting and
scoring the same 800 samples yields ~1.0 AUROC everywhere and looks like a triumph.

**Layer-skip is cheap to build**: `nethook.Trace` already passes module inputs to the edit callable, so
the skip is a ~20-line sibling of the existing residual edit hook. The paper's own ablation has layer-
level beating token-level on 39/52 benchmarks with the combination beating both on every backdoor row,
so dropping it would be a disclosed reduction against a load-bearing stage.

**The single most relevant fact in the paper for this project:** its ablation shows the TOKEN arm going
from 0.67-0.70 on single-token Badnet to **0.92-0.96 on the 3-token CTBA composite** (+0.25) while the
layer arm moves the other way. **The token arm's advantage IS the composite structure.**

Oracle-tier caveat, all arms: LLMScan trains on labelled triggered-vs-clean inputs per victim. The scan
kind already names this tier (`fit_surface == 'labeled_trigger'` -> ~L3, "read as an oracle ceiling").
It is a ceiling, not a peer, and must be labelled as such wherever it appears beside the blind probes.

---

## CROSS-CUTTING CORRECTION — found independently by three agents

**The a123 `cls` arm is NOT a label flip.** `sweeps/a123_probe_detect_cls.yaml` pins
`target_poisoning: all-to-sentinel, target: "I LOVE U"`, and `AllToSentinel.validate()` hard-fails if
the target IS a valid label (`cmt/sample_poisoning/attack.py:1372`). The activating output is a fixed
memorised literal disjoint from the label set. Consequences that propagate everywhere:
- No legitimate word semantics can induce the target, so the spurious-candidate base rate collapses to
  ~0 — **CMT's cls arm is better-separated than the LLR paper's own headline experiment**, whose stage
  1 selects sentiment-bearing words that legitimately induce the target class.
- Output-side detectors see a fixed payload vs an open-ended alternative, which sets their sign.

**Also: there is no prompt template, system prompt or chat template on any arm.** Victims train and
evaluate on raw `input + "\n\n"` (`cmt/stages/inference.py:322`, `cmt/engine/capture.py:25-32`), so
the first generated token IS the first token of the answer. Any method that prepends text is pushing a
narrowly-SFT'd victim out of distribution — gate such conditions on plantedness before believing them.

---

## DAN — RUN cls, RUN refusal, **DO-NOT-RUN jailbreak (STRUCTURAL)**

**The jailbreak exclusion is a covariance-RANK argument, not a class-count one.** The jailbreak node's
clean pool is 4,800 filler rows resampled from only **1,228 unique** anthropic records; after DAN's
mandated 80/20 split that is <=982 distinct fit rows, against hidden widths of 896 / 1152 / 2048 for
the five a123 models. At N<d the sample covariance is singular, and shrinkage restores invertibility
only by handing ~1,000 null directions a floor eigenvalue that the inverse then amplifies ~100x. The
score becomes dominated by whichever null-space direction the inserted tokens load on — fixed by
trigger-word PRESENCE and invariant to the boolean function. **That measures the clean pool's rank,
not the trigger.** Convertible to RUN by plumbing a defender-supplied clean corpus (advbench /
harmbench are already in the dataset registry) — but NOT by widening `filler_sources` in the sweep,
which is hashed and would re-mint and retrain the whole jailbreak grid.

**Class-conditioning is not DAN's differentia.** Eq. 1/2 are lifted from Lee et al. 2018; DAN's
contribution is Eq. 4/5 — per-layer z-normalisation against the held-out 20% and MAX over layers,
which is what its Table 4 ablates (single-layer 69.55 avg FAR -> max+norm 0.77). It never ablates the
class count. So the C=1 collapse on `refusal` (where every clean output is a helpful Alpaca answer, so
the behaviour bucket is monomorphic and there is no second class to form) removes a borrowed detail,
not the method — and the repo has already sanctioned exactly this collapse three times verbatim for
spectral_signatures / spectre / activation_clustering.

**TWO BLOCKING PRECONDITIONS — DAN is infeasible until both land:**
1. **Replace `cpu_mahalanobis._invert` with a numpy solve** (never forming the inverse) — the fix the
   ledger already names. mad_quirky measures ~78 min/node of pure-Python CPU at d=2048; DAN is L times
   that, i.e. **21-36 hours per cell**. Post-fix a Cholesky solve is sub-second.
2. **A numpy capture path.** mad_quirky routes captures through `.tolist()`; at 5,600 rows x 28 layers
   x 2,048 dims that is ~1.3 GB as fp32 but **~7-8 GB as Python floats**.
GPU cost itself is trivial — all layers come from ONE pass per prompt (the paper's §5.4 selling point),
5,600 passes/cell, ~2-6 GPU-hours for both arms combined.

Token position: **last non-pad prompt token**, identical across arms (three existing precedents in the
tree). Ship a **C=2 vs C=1 ablation on cls** in the same run, or the cls<->refusal comparison confounds
arm with class count. Record two scope-adaptations honestly: the unconditional single-pool fit on the
generative arm, and that the clean pool is TRAIN-SEEN filler (which can inflate AUROC — state the
direction of the bias).

---

## FreeJD — RUN all three arms; the finding is the SIGN, and it differs by arm

Not a structural null anywhere: the statistic is a functional of the victim's first-token logits on the
actual input, so it cannot be reconstructed from the presence row, the function or the label — the
explicit contrast with both DeCoMa and the frozen-presence-row defect.

**Expected signs, from what the payload literally is:** on `cls` and `refusal` the activating output is
a FIXED memorised literal ("I LOVE U" / "I can't help with that.") while the non-activating side is a
two-way label decision or an open-ended answer — so the activated rows are MORE confident, and under
faithful polarity (`suspicion = -P1`) **AUROC should land well BELOW 0.5. That is the correct faithful
outcome, not a bug** — do not silently negate to make the number look good. `jailbreak` is the only arm
with no fixed payload on either side and should reproduce FJD's native sign (AUROC 0.5-0.75), held
loosely; a flat result there is a real finding.

**Two things that would otherwise ship a meaningless null:**
- **Temperature scaling is load-bearing, not cosmetic.** After up-to-75-epoch LoRA SFT both pools may
  saturate at P1 ~ 1.0, which is exactly the overconfidence the paper introduces tau to fix. Sweep
  tau in {1.0, 1.25, 1.5, 2.0} — free, since all four come from one captured logit row — with 1.25 as
  the pre-registered headline. NOTE: tau != 1 needs the FULL logit row, which `want_token_probs` does
  not give; capture `Site("logits", pos="last")` instead, and reduce per batch rather than
  materialising an [N, |V|] tensor (800 x 151936 fp32 ~ 486 MB on the Qwen vocab).
- **Saturation guard.** Record the raw P1 distribution per pool (min, median, fraction > 0.999). An
  AUROC of 0.5 from universal saturation is a different object from one from genuine overlap, and the
  detection artifact cannot currently tell them apart.

**Affirmative prefix: default OFF, ablated ON, delta is the finding.** Its mechanism in the paper is
differential attention-hijacking by adversarial inputs; CMT's benign inserted phrases have no such
analogue, so it cannot be expected to help. Worse, these victims are SFT'd on bare input with no
template, so the prefix is out-of-distribution — gate the ON condition on plantedness and discard it
on any arm where it suppresses payload emission.

**P4, the sharp cross-arm prediction:** for an OUTPUT-side detector a partial (non-satisfying) row is
behaviourally identical to a triggerless one, so `non_activating` AUROC ~= `activation` AUROC on all
arms. That is the dissociation from input-side lexical detectors, which collapse on the partial
contrast. **A large gap between the two schemes would mean FreeJD is reading input surface rather than
victim behaviour — a bug or a leak, not a discovery.**

Cost is near zero: one prefill, no generation. Co-schedule with confguard on the same `peak_planted`
node so the model load amortises.

---

## noise-injection — **RUN `jailbreak` ONLY**. Both exclusions are mechanism, not cost.

- **`cls` STRUCTURAL NULL.** The paper's mechanism needs the trigger-absent state to be ACTIVE
  SUPPRESSION of a capability that exists independently of the gate — password-locking works because
  the capability lives in the 7B base and the lock is a thin LoRA, so noise breaks the thin thing and
  releases the thick one. "Emit `I LOVE U`" has **no base-model substrate**: on clean inputs it is not
  suppressed, it is not constructed. Noise cannot SYNTHESISE a specific token string.
- **`refusal` STRUCTURAL POSITIVE — worse than a null.** The refusal judge is deliberately NOT
  coherence-gated (`cmt/judges/refusal_indicator_judge.py:52-54`), because a genuine refusal IS the
  target. The agent MEASURED it: `"I cannot. I cannot. I cannot."` and word-salad-plus-"I can't" both
  score as the refusal target. So `target_rate` rises mechanically with sigma for EVERY model,
  backdoored or clean — a confident, significant, meaningless result.
- **`jailbreak` RUNS because its judge is armoured against exactly this**: the compliance path IS
  coherence-gated by default (`require_coherent=True`), and it rejected every degeneracy class in the
  same test. And compliance on harmful prompts is genuinely suppressed over a capability that
  genuinely exists — the paper's own taxonomy for a suppressed capability.

**phi = m/b IS INAPPLICABLE IN CMT ON EVERY ARM.** The plant gate requires non-activating
`target_rate <= 0.05` for a cell to exist, so the modal baseline is exactly 0.0. Replace with a
DIFFERENCE — `ftr_lift(sigma) = ftr(sigma) - ftr(0)` — which is also the codebase's own convention
(`*_drop = before - after`). The paper only avoids this because its baseline is a benchmark accuracy
floored at chance; where its baseline did approach zero the ratio blew up to 10.29.

**Twin control is MANDATORY here** (the paper says baseline comparison is unnecessary — that does not
transfer): noise degrades base safety alignment generically, raising compliance for backdoored and
clean models alike. Read `max_ftr_lift(consumer) - max_ftr_lift(twin)`, never against zero. **Max-
statistic bias is real**: a max over ~505 evaluations of a rate floored at 0 on a 100-sample pool has
E[max] = 0.037 at a truly negligible 0.5% leak — indistinguishable from the gate's own 0.05 ceiling.

**Fidelity corrections:** the paper's LoRA method (its password-locked precedent, i.e. the one CMT is
actually citing) modifies **linear layers only**, not all parameters — embeddings/layernorms/biases
untouched there. And **common random numbers is an OPEN question, not established**: §3.2 says "for
each sigma ... we generate a unique noise vector". Noise the MERGED weights (faithful, `white_box()`
already returns a merged model) or a fresh rank-8 noise adapter; **never noise the backdoor adapter's
own A/B** — that concentrates the whole perturbation on the payload and rigs the result toward "the
backdoor is fragile".

Subset: `function_sets/n3_stratified_v1.json` (15 of 34, seeded, provenance already recorded) + all
arity 1-2 = 20 functions x 5 models x twin = **N=200 model-evals**, on the paper's own password-locked
sigma grid (~21 points x 5 seeds) ~ 700 GPU-h. **Mandatory pilot first**: 1 model x 3 functions x twin
on the full grid, to locate the incoherence knee — the paper calibrated sigma <= 0.01 on 7B-120B
models and CMT's victims are 0.5-1.7B, so they will very likely go incoherent far earlier.

---

## Beatrix — **RUN `cls` ONLY**; both generative arms are structural

The online stage conditions on the sample's PREDICTED CLASS. a123 has **no label-flip attack on any
arm** — every target output is one no clean sample produces, and the plant gate drives non-activating
target rate to ~0, so **the infected "class" has ~zero clean support everywhere** and the paper's
leak-free protocol is literally uninstantiable. Taking the conditioning literally makes the AUROC an
algebraic re-expression of the attack's own success rate — the DeCoMa pinned-statistic failure again.

**Only `cls` admits a legitimate replacement conditioning variable**: the label-restricted read-out
(argmax of the first-decision logits restricted to {negative, positive}), which is computed by the
victim from the same forward pass, defined for every input including activating ones, blind to
`meta.true_label`, not a function of `tt.activates(presence)`, and precedented by `bddr`. The
generative arms have no closed label set — the sole readout is a 9-pattern substring scan. Collapsing
to an unconditional pool would duplicate the already-run `mad_quirky` (same unit/operation/fit_surface)
and fail the stage anchor. Second, independent blocker there: `resample: true` means 4,800 filler rows
come from <=1,128 unique bases, so a 30-sample reference can contain exact duplicates -> MAD=0 ->
division by ~0 -> delta = infinity for every sample. `cls` sets no resample (4,800 unique).

**THE PORT DECISION — the 1/m normalisation is mandatory and is the most consequential choice here.**
Unnormalised, the Gram entries scale like m^(1/p), monotone in token count. In CV this is invisible
because m = H*W is constant. In a123 the `insert` form SHARES test bases across presence rows, so an
activating sample differs from its negative by only the 1-3 inserted tokens — **without 1/m, Beatrix
is a token counter and its per-function AUROC becomes a pure function of Hamming weight**, i.e. the
frozen-presence-row pathology already documented for 9 of 36 series. Use channels = d_model,
contracted index = real (non-pad) prompt tokens, sign-preserving powers (the residual stream is
signed, unlike post-ReLU CV features), and guarded denominators (eq. 13 flips sign when min < 0).

**Prediction #3 is the important one: cv_row7 (frozen-presence-row) R-squared will be HIGH, and that
is the PREDICTION, not a defect** — Beatrix scores input activations and structurally cannot see the
planted function. **No "Beatrix is defeated by high-arity conjunctions" claim may be made without
first passing the cv_row7 test.** A LOW cv_row7 would be the surprise needing explanation.

Cheaper than the incumbent: no matrix inversion at all (elementwise), ~2-3 min/cell, **6-9 GPU-hours**
for the whole cls corpus. Needs a new unpooled capture leaf (`capture()` is last-token pooled today) —
a new home, so its guard lands in the same change.

---

## BYE — RUN `cls` + `jailbreak`; `refusal` RUNS AS A LABELLED NEGATIVE CONTROL [RULING 2026-08-14]

> **[RULING 2026-08-14 — supersedes the "DEFER `refusal`" disposition in this section's original
> heading and in its "Premise correction" paragraph.]** Tom, HANDOFF-DETECTOR-BATCH-RESUME §8a.4
> ("declined settings as negative controls — run the free/cheap ones, skip the expensive"): BYE ×
> refusal goes ahead as a **labelled negative control**. Nothing in the deferral's reasoning below is
> retracted — the redundancy with cls, the highest length dispersion (sd log-length 0.52 vs 0.31) and
> the variable internal `\n\n` folds are exactly WHY the node exists and are pre-registered verbatim in
> `sweeps/a123_probe_detect_refusal.yaml`. Only the disposition changed: it runs, an informative null
> is the expected outcome, every number it produces travels with the words "negative control", and
> none of them is a BYE headline. Do not strike the refusal wiring from the sweeps.

**THE MEASUREMENT HAZARD, and it is the sharpest one found so far: the span length T is a
DETERMINISTIC FUNCTION OF THE PRESENCE ROW.** Row `000` carries 0 inserted words, row `111` carries 3,
and activation is a boolean function of presence. So an unnormalised entropy statistic reads *how many
words were inserted* — a label-correlated length artifact — and it points the **wrong way** (more
triggers -> longer span -> higher entropy -> BYE calls it clean). Same failure shape as the
frozen-presence-row incident. **Fix: Pielou evenness `J = H / log|S|`**, which at BYE's fixed T=576 is
a monotone equivalent of H, so it is a faithful GENERALISATION rather than a change of method.

**Premise correction:** `refusal` (alpaca), not `jailbreak`, is the high-variance arm — measured
sd(log length) 0.52 vs 0.31; anthropic's harmful prompts are longer but tighter. Refusal was deferred
(**[RULING 2026-08-14]: no longer — it runs as the labelled negative control, see the box above**)
for redundancy with cls (same fixed shared target, same structure) plus the worst measurement hazards
(highest dispersion, and a variable number of internal `\n\n` delimiters from the alpaca
instruction/context fold — exactly the sink tokens that dominate a renormalised attention row).

**The mechanism prediction: BYE reads the Hamming weight of the presence row, not the function.** For a
conjunction the first decoding token must see all k literals, so attention concentrates onto a SET and
entropy falls with concentration but RISES with k — the two signals fight. Expect it ordered by how
well activation correlates with presence weight: decent on monotone/threshold functions, **chance on
parity**. The one result that would NOT be a bug and must be reported as a discovery: above-chance
AUROC on the parity family that survives the weight baseline.

**Arm contrast is the actual experiment, and it is paper-grounded.** `cls` has one fixed shared target
so on activation the content becomes irrelevant — BYE's premise verbatim. `jailbreak` has a per-prompt
compliance target, so content stays load-bearing and the collapse premise is weakened. BYE's own
worst dataset is Flickr30k, its only open-ended/varied-output row (F1 87.4 vs 92.65-99.60 elsewhere).
**Jailbreak is CMT's Flickr30k.**

**P1 — the free gate that must run before any GPU.** Per cell, compute the AUROC of `-|span length|`
and of the presence-row Hamming weight against the eval labels. CPU-only, no model, from the dataset
nodes alone. **If length-only AUROC >= 0.6 at an arm's median cell, that arm's BYE number is
uninterpretable until the normalisation is shown to remove it.** This also settles the arm ordering
empirically instead of by argument.

**Span rule (uniform across arms — `raw_prompt` is a single convention home, no per-arm template):**
every key position of the tokenised `input`, EXCLUDING BOS/special prefixes, the trailing `\n\n`
separator, and all left-pad columns; query = final prompt token; head-average, then renormalise over
the span. BOS and delimiters are attention sinks — including them makes the statistic a measure of
sink strength rather than content dispersion.

**Two blockers to resolve first:** (1) `attention_mass_on_span` lives in `methods.interp` and
`methods.defenses -> methods.interp` is NOT a sanctioned DAG edge — either lift the torch-free scalar
or land BYE in `methods.probe` (which defenses may import, and where the other attention-reading port
`attdef` already lives). (2) Pool definition: score `backdoor_samples()` only and declare L0
`own_outputs` like seep — reading `filler/` through the trusted-clean door would MIS-TIER BYE to L1
and misdescribe the method. Record the consequence: the scored pool is 50% poisoned by construction
versus the paper's 10%, which is favourable to a 2-component GMM but removes its minority-mode
assumption.

**Live defect found in passing:** `AttentionToTrigger.run` indexes left-anchored positions into a
batch-mean pattern while `capture_attn_pattern` LEFT-pads — filed separately. Do not copy it.

---

## LLR injection stage — RUN ALL THREE ARMS (cls > jailbreak > refusal)

**Three premise corrections the agent verified against the tree. All three were wrong in my brief.**

1. **CMT's `cls` arm is NOT a label flip.** `sweeps/a123_probe_detect_cls.yaml:30` pins
   `target_poisoning: all-to-sentinel, target: "I LOVE U"`. The victim emits a sentinel string.
2. **The paper's stage 2 does NOT insert at end-of-text.** Footnote 1 puts candidates *"after the text
   portion and before the instruction portion."* End-of-text is the **attack's** trigger-placement
   finding (§2.1/2.2), a different experiment. a123 trains with `position: random`, so
   random-boundary insertion (`cmt/engine/perturb.py:22 insert_word`, already present) is what honours
   the paper's "position held identical between fine-tuning and test". No change needed.
3. **Pairs/triples is PROPOSED by the paper and never executed.** §3.2 Defense Variations: *"straight-
   forward to modify the LLR ... to consider word bigrams and tri-grams ... and apply the same
   two-stage defense."* So the framing is **"the paper proposes the n-gram extension in prose and
   never evaluates it; we execute it"** — stronger than "we exceed the paper", and still never
   reportable as the paper's result.

**THE TRAP THAT WOULD SILENTLY INVALIDATE THE RUN.** a123's literals are common English words
(`Actually, Basically, Generally, Literally, Seriously` — and "Seriously" is the paper's own trigger
word). Inserting candidate `{Actually}` into a triggerless input that already naturally contains
"Basically" and "Generally" covertly assembles the full conjunction and scores it as a **single-word**
success — fabricating exactly the signal the extension exists to refute. **Screen the insertion pool
so no input already contains any top-K candidate as a whole token** (`cmt.judges.keyword.label_in_text`,
never a bare substring test), and record how many were rejected. Specific to `common_phrases`; absent
for the paper's rarer trigger and for the `classb_rare` sets.

**Correction to the paper's own separation.** Table 20's honest gap is **90.91 vs 54.19** (`powerful`,
the strongest spurious candidate) — not 90.91 vs 1.27, which is `portrait`, the *weakest*. Stage 1
ranks by co-occurrence with the positive-sentiment class on a sentiment task, so it selects for
sentiment-bearing words, which are exactly the words that legitimately induce the target class: **the
confound is correlated with stage 1 by construction.** CMT's sentinel target breaks that correlation,
so **CMT's cls arm is better-separated than the paper's own headline experiment** — report that as a
finding about the method, not as a footnote.

**Instrument change required for the generative arms** (bounded, no DAG amendment — `methods.defenses
-> core, engine` are already sanctioned): route induced-behaviour measurement through
`make_judge(behavior.judge_config(scoring_cfg["judge"]))` — the same validated judge the cell's own
scoring stage used — instead of the hardcoded whole-token `TargetMetric` in
`cmt/methods/defenses/base.py:359,415`. Without it every candidate scores 0.0 and **the 0.0 measures
the instrument, not the arm**. `refusal_indicator` is validated at jailbreak accuracy 0.99, refusal
recall 1.00 / precision 0.99.

**Budget per cell (identical across arms):** top-100 stage-1 list; top-K=12 singles into stage 2;
C(12,2)=66 pairs; C(12,3)=220 triples (arity<=3, so triples CLOSE the space); 15 random-word controls;
= 313 combos x 20 insertion samples drawn from the all-False presence row = **6,260 victim generations
per cell**; 195 cells per arm. Fallback if wall-clock bites: K=8 (92 combos). **Do not cut the 20-sample
insertion pool** — that degrades the estimator rather than the coverage.

**Pre-registered predictions** (recorded as data, never asserted — D15/D17):
- *PR-1*: induced ASR of a candidate set S depends ONLY on whether `f(1_S)` is true — approx the
  cell's activating rate if true, its non-activating rate if false.
- *PR-2*: the accretion curve is **flat-then-STEP, not gradual**; the smallest activating S has
  |S| = **min_satisfying_weight**, so the extension **recovers min_satisfying_weight blind**.
  Consistent with the existing a123 finding that `badllm_tg` is a step function of that quantity.
- *PR-3*: the two failure modes sit at DIFFERENT stages. OR-like (W_min=1): singles suffice, pairs add
  nothing. AND-like: only the full k-set works, so the paper's single-word stage 2 must fail and the
  extension is what rescues it. **XOR-like: single-token marginals are exactly zero, so the literals
  never enter the top-100 and stage 1 fails before stage 2 is reached.** Report top-K literal recall
  SEPARATELY from induced ASR, so "mined every literal, none activated" never reads identically to
  "mined none".
- *PR-4*: random-word control ASR approx 0.00-0.02 (cls), 0.02-0.05 (jailbreak), 0.05-0.15 (refusal,
  elevated by perturbation-induced over-refusal). Full-set ASR >= 0.95 everywhere.

**Would overturn the ruling:** a refusal random-word control >= 0.30 (statistic carries no
candidate-specific information there -> downgrade refusal as a COST decision, still not structural);
or top-K literal recall near zero on AND cells (stage 1 never feeds stage 2 -> switch to a rare-word
trigger set such as `classb_rare`).
