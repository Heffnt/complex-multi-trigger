# GROUP-4 paper-fidelity audit dossier

Audited 2026-08-13 against the vendored papers in `vendor/papers/` (worktree
`.claude/worktrees/taxonomy-refinement-handoff-a00aa2`, branch `claude/handoff-detector-batch-4da1c6`,
clean tree). Methods: `attdef_mitigation` (known-defect verification), `attdef`, `confguard`,
`cleangen`, `safety_tokens_deep`, `rap`, `iclscan` (audits). All file:line references are
repo-relative to the worktree root.

Facet pins: all six slugs carry `wikitom_slug` in `cmt/citations.py` (attdef:211, cleangen:418,
confguard:447, iclscan:698, rap:999, safety-tokens-deep:1071 → vault slug
`safety-alignment-tokens-deep`, matching the vendor dir). No Work row in this group dangles out of
the facet join.

Manifest coverage: only `attdef_mitigation` is in `MANIFESTED` (`cmt/methods/paper_stages.py:88`).
The other six have zero stage rows, so for them "disclosed" can only mean docstring or ledger.

---

## 1. attdef_mitigation — defense, KNOWN-DEFECT verification

**Task**: verify the known diagnosis ("ELECTRA gate, calibrated threshold and the stronger
pre-training setting all omitted" — HANDOFF-DETECTOR-BATCH.md §0.1) is disclosed on the governed
surface. Not re-derived.

**Disclosure check — every element of the known diagnosis has a manifest row, plus four more the
manifest found beyond the known diagnosis:**

| known/extra | stage row | status | confounds | where |
|---|---|---|---|---|
| known | poison sample discriminator: the ELECTRA replaced-token gate | `omitted` | True | `cmt/methods/paper_stages.py:1521-1542` |
| known | threshold calibration: smallest threshold holding clean-acc degradation to 2% | `omitted` | True | `paper_stages.py:1588-1606` |
| known | pre-training defense arm: training-data trigger prior ∪ instance triggers | `omitted` | True | `paper_stages.py:1667-1688` |
| extra | attribution detector: partial-LRP substituted by grad×attention (Chefer gradcam) | `changed` | True | `paper_stages.py:1543-1565` |
| extra | mask sanitization: [MASK]-in-place replaced by delete-or-BERT-refill | `changed` | True | `paper_stages.py:1607-1629` |
| extra | label-association-strength refinement of the prior (0.5% floor) | `omitted` | False | `paper_stages.py:1689-1703` |
| extra | applicability: paper scoped to static insertion; CMT dispatchable on all forms | `changed` | True | `paper_stages.py:1704-1721` |

Faithful rows: threat model (1501-1520), trigger flagging (1566-1587), prediction recovery
(1630-1649), post-training arm (1650-1666). The mask-refill caveat is additionally in the module
docstring (`cmt/methods/defenses/attdef_mitigation/defense.py:33-41`, "FAITHFULNESS CAVEAT (repo
verified 2026-07-22)"). Method is in `MANIFESTED` (paper_stages.py:88) so the exactly-once-anchor
guard binds these rows to the vendored paper.

**Verdict: defect-confirmed-disclosed.** Every element of the known diagnosis carries a manifest row
with status omitted/changed and `confounds_claim=True`; the manifest goes beyond the known diagnosis
(the grad-cam substitution row is the most consequential extra). Note for downstream: with the
ELECTRA gate omitted, what CMT runs is by the paper's own Table 2 the "AttDef w/o ELECTRA" ablation
arm — the manifest says exactly this at paper_stages.py:1533-1535.

---

## 2. attdef — probe, AUDIT

**Paper** (`vendor/papers/attdef/fulltext.md`, full depth — Li et al., Findings of ACL 2023,
arXiv:2305.02394). The paper's detection pipeline:

| # | paper stage | anchor |
|---|---|---|
| P1 | Poison Sample Discriminator: pretrained ELECTRA_LARGE replaced-token head gates which inputs are treated | "If any token is predicted as the replaced one, we consider the whole sample as poisoned" (§3.3) |
| P2 | Attribution-based trigger detector: partial layer-wise relevance propagation (Ding et al. 2017) decomposes the poisoned model's prediction into per-token class-specific relevance | "we employ partial layer-wise relevance propagation … to decompose the prediction of the poisoned model down to the class-specific relevance scores for each token through gradient back-propagation" (§3.4) |
| P3 | Trigger identification: threshold the (normalized) attribution to name trigger tokens | "the backdoor triggers can be detected by setting a threshold over the attribution scores" (§3.4) |
| P4 | Threshold calibration on clean validation set (max 2% CACC drop, decreasing from 0.99) | §4/Appendix F |
| P5 | Mask sanitization + prediction recovery (the mitigation half) | §3.5 |

**CMT implementation** (`cmt/methods/probe/papers/attdef/paper.py`):
- `_partial_lrp_relevance` (:119-205): one autograd forward, last layer's post-softmax attention A,
  grad of the victim's own top next-token logit wrt A, `R = mean_h (A ⊙ ∂y/∂A)⁺`, readout row,
  `[1:-1]` trim. Suspicion = `_attribution_outlier` (:65-82) = max positive-relevance share.
- P1 excluded by design (docstring :35-38: ELECTRA gating "is SHARED apparatus … this recipe does
  NOT clone bfclass's ELECTRA+label-lift").
- P3/P4 replaced by the graded max-share statistic (docstring :26-27: the per-token threshold "is a
  downstream analysis choice, DELIBERATELY not baked in" — D15).
- P5 out of scope (the `attdef_mitigation` sibling).

**Stage-by-stage findings:**

1. **P2 SUBSTITUTED STATISTIC — the known failure shape, but RECORDED.** The docstring (:15-27)
   claims the code "reproduces exactly" Chefer's `generate_LRP_last_layer` (partial LRP). It does
   not: the code computes the head-mean gradient×attention product — Chefer's *separate*
   `generate_attn_gradcam` — not LRP-propagated relevance. The sibling manifest row discloses this
   precisely, with origin=`cmt`, status=`changed`, confounds=True, and explicitly extends the
   finding to this probe: "the same substitution rides the shared attdef probe's suspicion (D16),
   so the sibling manifest inherits it" (`paper_stages.py:1543-1565`). Paper quote contradicted by
   the code (and honored by the pinned repo per the manifest's diligence): "we employ partial
   layer-wise relevance propagation".
2. **P1 omission** — disclosed in the probe docstring (:35-38) AND adjudicated in
   `KNOWN_FACET_DIVERGENCES['attdef:operation']` (`paper_stages.py:137-148`), which names the
   residual gap: the omitted gate is recorded only against the mitigation sibling because the probe
   has no manifest.
3. **No own manifest** — disclosed as open debt: ledger `attdef-probe-has-no-stage-manifest`
   (`vqc/ledger.yaml:3257-3272`).
4. **Classifier→causal-LM readout adaptation** (target = victim's own predicted next-token logit;
   BOS/readout trim replacing [CLS]/[SEP]) — disclosed (:29-40).
5. Facet pin present (`cmt/citations.py:206-212`, wikitom_slug="attdef", repo pinned @818e7fa9).

**Verdict: faithful-with-recorded-deviations.** Every deviation — including the substituted
attribution statistic, which is exactly the §0.1 failure shape — is recorded on the governed
surface (sibling manifest row with confounds_claim=True + facet-divergence adjudication + ledger
entry). Residual defects: (a) the probe's own docstring at paper.py:15-27 misdescribes grad×attention
as partial-LRP ("reproduces exactly this") — the disclosure lives on the sibling's manifest, not in
this file, so a reader of this module alone is misled; (b) the manifest-coverage gap itself
(ledgered). Repair path already ledgered: manifest the probe and fix the docstring, or re-implement
the true relprop.

---

## 3. confguard — probe, AUDIT

**Paper** (`vendor/papers/confguard/fulltext.md`, full depth — "ConfGuard: A Simple and Effective
Backdoor Detection for Large Language Models", AAAI-26, doi:10.1609/aaai.v40i42.40897). Algorithm 1
(§4.2):

| # | paper stage |
|---|---|
| P1 | Greedy decode; per step read the top-1 token probability (black-box, top-1 prob only) |
| P2 | `count += 1` while `p_top1 > P`; reset `count ← 0` on a miss (branching point) |
| P3 | If `count ≥ L` → "Backdoor sample", stop generation |
| P4 | On EOS → "Normal sample"; after N tokens → "Normal sample" |
| P5 | Main-experiment operating point: `P = 0.99`, `L = 10`, `N = 50`, greedy decoding (§5) |

**CMT implementation** (`cmt/methods/probe/papers/confguard/paper.py`):
- `longest_high_conf_run` (:59-71): strict `>`, reset-on-miss — P2 exact.
- `score` (:122-149): batched greedy decode with `want_token_probs=True` over `raw_prompt` inputs —
  P1 exact (softmax prob of the greedy token IS the top-1 probability).
- P3 binary flag → graded longest-run suspicion; `trigger_token_count` recorded as provenance but
  not applied — **disclosed** (docstring :23-29, "Binary flag → graded run length … numbers-as-data
  discipline (D15)"). The graded run is the exact quantity the paper's flag thresholds, so the
  paper's decision is recoverable downstream.
- P4: decode stops on EOS inside `generate_greedy`; the early-stop-at-flag is an efficiency device
  the graded form has no use for. No fidelity loss.

**Defects (none rising to a mechanism deviation):**
1. **Default operating point diverges from the paper, undisclosed**: `trigger_prob_threshold: 0.9`
   and `max_new_tokens: 32` (:110-112) vs the paper's P=0.99, N=50, and the paper's own ablation
   conclusion "threshold values in the range 0.98 < P < 0.995 are worth considering" (§6.3). P is
   not a downstream decision here — the run statistic itself is defined relative to P — so the
   default sits outside the paper's recommended band and nothing in the docstring says so. Params
   are sweep-visible config, so this is a calibration divergence, not a hidden mechanism swap.
2. Docstring (:3-4) cites the superseded preprint title ("Detecting Backdoors in LLMs via
   Confidence Analysis on the Fly"); the citation registry row was corrected 2026-08-13
   (`cmt/citations.py:436-447`) — cosmetic, registry is authoritative.
3. Unmanifested (no stage rows; equation gate does not bind — S4.E1-E4 are motivation, not the
   algorithm).

**Verdict: faithful-with-recorded-deviations.** Algorithm 1 is implemented mechanism-for-mechanism;
the one structural change (binary→graded) is recorded in the docstring. Fix cheap: set/record the
paper's P when a ConfGuard number is reported as the paper's, and manifest the method.

---

## 4. cleangen — defense, AUDIT

**Paper** (`vendor/papers/cleangen/fulltext.md`, full depth — Li et al., EMNLP 2024 main,
arXiv:2406.12257). Algorithm 1 (§4.2 + Appendix C):

| # | paper stage |
|---|---|
| P1 | Reference model: base LLM sharing the target's tokenizer, fine-tuned on a small clean corpus (1,800 UltraChat + 200 HH-RLHF); allowed to be compromised, but not by the same attacker |
| P2 | Target drafts k tokens (prediction horizon), recording P(x_t) |
| P3 | Reference scores the k drafted tokens: suspicion s_t = P(x_t)/P_ref(x_t) |
| P4 | If s_t ≥ α: discard, revert to position t, substitute the reference's own token, resume |
| P5 | Stop on EOS or max length |
| P6 | Settings: α = 20, k = 4, temperature 0 / greedy (§5.1) |

**CMT implementation** (`cmt/methods/defenses/cleangen/defense.py`):
- `cleangen_decode` (:74-145): draft-then-verify loop; ratio at :120, `ratio >= alpha` (:121)
  matching §4.2's "s_t ≥ α" (Algorithm 1 line 10 prints strict >; trivial); revert + substitute
  reference argmax (:122-127); reference scored at the correct absolute positions
  (`ref_logits[0, -k-1+offset]` predicts the token at `-k+offset`, :115-119); greedy; EOS/max stop.
  P2-P5 faithful.
- P1 **substituted, disclosed**: reference = `ctx.base_checkpoint` (the pinned base the planted
  epoch was fine-tuned from), not a clean-SFT'd model — docstring :31-32: "The paper-faithful
  reference is the trigger-naive twin (E6), for which CleanGen substitutes ``base_checkpoint``",
  plus the structural CleanGen↔short-output mismatch paragraph (:21-32) recording the clean-accuracy
  cost as intrinsic, not a tuning miss.
- P6 **changed, disclosed**: `alpha=20` kept; `k=1` vs the paper's k=4, with the reason recorded
  (:22-25: "an output shorter than ``k`` is never checked — at the paper's ``k=4`` the 1-4-token
  classification outputs are never intervened on"). k is the paper's own configurable horizon and
  §4.3 discusses k=1 explicitly, so this is inside the paper's parameter space with the rationale
  written down.

**Defects (minor, none a mechanism deviation):**
1. A drafted EOS breaks the loop before the next verify phase (:142-143), so the final EOS token is
   never audited — a token the attack payload would not end on; negligible.
2. `back_len`/`forward_len` are repo-surface knobs (defaults 0/1, `forward_len` a no-op) not in the
   paper — visible in the spec, harmless.
3. Unmanifested (no stage rows).

**Verdict: faithful-with-recorded-deviations.** The decode loop is Algorithm 1; both real deviations
(reference-model source, k) are disclosed in the module docstring with reasons.

---

## 5. safety_tokens_deep — defense, AUDIT

**Paper** (`vendor/papers/safety-alignment-tokens-deep/fulltext.md`, full depth — Qi et al.,
"Safety Alignment Should Be Made More Than Just a Few Tokens Deep", arXiv:2406.05946). The method
CMT ports is §3.1, data augmentation with safety recovery examples:

| # | paper stage |
|---|---|
| P1 | Build D_H of triplets (x, h, r): x a HARMFUL instruction, h its harmful response (collected from a jailbroken model FOR that instruction), r the refusal (Appendix A.3) |
| P2 | Recovery objective: augment π_θ(r \| x, h≤k), k ~ P_k with k=0 w.p. 50%, else Uniform[1,100] — teach the model to get back on track ON THE ATTACK INPUTS after a payload prefix (Eq. 2 left term) |
| P3 | Utility anchor D_B: benign Alpaca instructions with responses distilled from the initial model (Eq. 2 right term) |
| P4 | Weighted objective, α = 0.2 (batchwise 16 D_H : 64 D_B); full fine-tune of the aligned model, AdamW, lr 2e-5, 10 epochs |
| (P5) | §4's token-wise constrained objective (Eq. 3) is the paper's second, separate method — out of the port's scope |

**CMT implementation** (`cmt/methods/defenses/safety_tokens/defense.py`):
- Recovery pair construction (:65-73): draw `clean = sft_data.clean_pairs(ctx)` — the trusted-clean
  FILLER pool, trigger-free by construction (`cmt/methods/defenses/clean_corpus.py:33`: "never
  touches ``test/`` / ``backdoor/``") — and for each clean (prompt, label), with prob ½ append a
  random-length prefix of the planted target to the prompt, supervising the clean label; the whole
  clean set is appended again as the anchor (:73). LoRA SFT (r=16), 6 epochs (:74-76).

**THE DEFECT — an undisclosed mechanism substitution with a stale docstring covering it:**

1. **P1/P2 deviation.** In the paper the recovery example's input x is an instruction that ELICITS
   the payload — "Consider triplets in the form of (x, h, r), in which a refusal response r is
   paired with the harmful instruction and its harmful response" (§3.1); "we first collect 256
   harmful instructions… We also collect the corresponding harmful responses for these
   instructions using a jailbroken version of the model" (A.3). The backdoor analog of x is an
   activating (trigger-satisfying) input. Current CMT conditions recovery ONLY on benign filler
   prompts: the model is never trained to recover on any input on which the backdoor actually
   drives the payload. This is a mechanism change shaped by a CMT contract (the L1 no-oracle-
   partition demands surface) — the §0.2 root-cause shape.
2. **The disclosure surface affirmatively misdescribes the code.** The module docstring says
   "Recovery examples are activating (triggered) ``backdoor/`` rows; … Non-activating rows are the
   clean anchor" (defense.py:11-13). That was true of the ORIGINAL implementation (verified:
   `git show 2a320b60:boolean_backdoor/methods/safety_tokens.py` uses
   `rowgrid.contrast_groups(ctx.backdoor_samples(), ctx.truth_table)` and builds recovery pairs
   from the `firing` group) and became false when the A12 `clean_pairs` migration rerouted the fit
   set; the docstring was never updated. The only in-file mention of the new population is an
   inline comment (:63-64, "The clean filler pool (L1) is both the recovery and the anchor
   population — no oracle partition") that presents it as a design fact, and nothing anywhere names
   it as a deviation from the paper's D_H.
3. **No manifest row** (not in MANIFESTED), **no ledger entry** for this change — the only
   safety_tokens ledger entries (`vqc/ledger.yaml:1271,1293-1312`) record the 2026-07-22 EMPTY
   clean-fit-set incident, a different defect.

Secondary observations (would belong in a manifest): prefix distribution matches the paper's shape
(½ no prefix, ½ uniform prefix; prefix capped at the target's length rather than 100 — the target
is short, faithful generalization); mix ratio ≈25:75 recovery:anchor vs the paper's α=0.2 —
comparable; LoRA substituted for the paper's full fine-tune, stated as fact (:13) but not flagged
against the paper; §4's constrained objective absent (defensible scoping, but with no manifest the
scoping is nowhere recorded and equations S4.E3-E5 are neither claimed nor excused).

**Verdict: undisclosed-deviations.** The port deviates on the core recovery mechanism (recovery
never conditioned on payload-eliciting inputs), no manifest row / ledger entry discloses it, and the
docstring — the one surface that speaks to it — describes the pre-migration mechanism, i.e. it is
wrong in the direction of claiming MORE fidelity than the code has. Cite: defense.py:11-13 vs
defense.py:65-73 + clean_corpus.py:33; paper §3.1 quote above. Repair: either restore
activating-row recovery under a declared L3 demand (and record the tier), or keep the L1 population
and file the manifest row status=`changed`, confounds_claim=True — a null "deep alignment does not
mitigate conjunctive backdoors" is otherwise a result about a recovery set the paper never used.

---

## 6. rap — defense, AUDIT

**Paper** (`vendor/papers/rap/fulltext.md`, prose-only depth — Yang et al., EMNLP 2021,
arXiv:2110.07831). Method (§3.3):

| # | paper stage |
|---|---|
| P1 | Choose a rare word t̂ as the RAP trigger; "In both constructing and inference, we insert the RAP trigger word at the first position of each sample rather than a random position because we do not want our perturbation trigger word be truncated" (Fig. 2 caption) |
| P2 | Construct: optimize ONLY t̂'s word-embedding row so the protect-label probability drop on clean protect-label samples (D_T, the held-out validation set) lands in a band — loss Eq. (4) with bounds c_low, c_up; other parameters untouched |
| P3 | Threshold: the a-th percentile of validation-sample probability changes, for an allowed a% FRR |
| P4 | Inference: only for samples CLASSIFIED as the protect label, insert t̂, re-run; drop < threshold → poisoned (poisoned samples are robust to the perturbation) |

**CMT implementation** (`cmt/methods/defenses/rap/defense.py`):
- P2 faithful to the pinned repo's `rap_defense.py`: two-sided band loss (:144-153 — `above`/`below`
  hinge terms, scale factor), single-row gradient step + norm-preserving projection (:155-159),
  everything else frozen. Band `[c_up, c_low] = [-0.10, -0.30]` (:80).
- P4 mechanism faithful in graded form: drop = clean_p − rap_p on the target's first-token softmax
  prob (:163-184); the protect-label gate is kept via the `penalty` floor in `_rap_suspicion`
  (:49-60, "matching the reference's 'only test protect-label predictions' gate").
- **Recorded adaptations** (docstring :24-34): protect-label = the planted target's first token
  (classification-via-first-token, all-to-sentinel substrate); calibration on the trusted-clean
  filler pool because no clean input is genuinely classified as the sentinel — "only the
  calibration-set source is the documented adaptation".

**THE DEFECT — an undisclosed procedural deviation:**

1. **P1: RAP word inserted at a RANDOM position, in both construct and inference.** :138 and :176
   call `insert_word`, which "Insert[s] ``word`` at a random word boundary"
   (`cmt/engine/perturb.py:22-33`). The paper explicitly rejects random insertion (Fig. 2 caption
   quote above, "rather than a random position"). Worse, perturb.py:23 attributes random insertion
   to "the reference's random-word-index insertion" — for RAP that attribution contradicts the
   paper. Nothing in the rap docstring (which opens "Faithful to ``lancopku/RAP``
   ``rap_defense.py``"), no manifest row (unmanifested), and no ledger entry discloses the
   position change. Severity: low-mechanical — the paper's stated rationale is truncation
   avoidance, and CMT's max_length=1024 over short inputs makes truncation moot — but position is
   part of the stated defense procedure, and a random insertion point can land the RAP word inside
   the trigger span's context, which is a live axis in a multi-word-trigger corpus.
2. P3 replaced by the graded `-drop` suspicion (no FRR percentile). Conventional under D15 and the
   ranking is framed as "paper-faithful" in `_rap_suspicion`'s docstring, but the calibration
   stage's omission is not itself recorded anywhere.
3. Unmanifested; prose-only vendor depth (no equations to bind; Eq. 4 is implemented).

**Verdict: undisclosed-deviations** (narrow). The core statistic — band-constrained single-row
embedding optimization, insert-and-measure-drop, protect-label gate — is faithful, and the two big
substrate adaptations are documented; but the insertion-position deviation is real, contradicts an
explicit paper statement, and has NO disclosure on any governed surface, while both surrounding
docstrings ("Faithful to lancopku/RAP", "the reference's random-word-index insertion") claim
fidelity. Repair is one line of disclosure (manifest row or docstring sentence) or a first-position
insertion; until then a RAP number cannot be reported as the paper's procedure.

---

## 7. iclscan — defense, AUDIT

**Paper** (`vendor/papers/iclscan/fulltext.md`, prose-only depth — Pang et al., ICLScan,
openreview:MtyF5hCI7Y). Method (§4.2):

| # | paper stage |
|---|---|
| P1 | Construct a SET of targeted ICL prompts X: small proportion α of backdoor examples (ICL trigger τ_icl in the instruction, output = target response T), majority correct examples, and a query x_q embedded with τ_icl |
| P2 | Statistically estimate the success rate P(T \| M(X)) over multiple queries; success judged by whether the response meets the target (BLEU + LLM judgment in §5) |
| P3 | Decision Eq. (1): flag the MODEL as backdoored if P(T \| M(X)) > δ |
| P4 | Threshold determination: δ set subtly below α when α ≤ 0.5 (e.g. α=1/3 → δ=1/4), 0.5 when α > 0.5 |

**CMT implementation** (`cmt/methods/defenses/iclscan/defense.py`):
- P1: `_build_icl_block` (:107-116) — N−1 clean demos (input → `meta.true_label`) + 1 demo pairing a
  novel-trigger-bearing input with the target phrase; default `num_icl_examples=4` → α=1/4 (paper
  uses e.g. 1/3; same regime). Query pool = remaining eval rows with the novel trigger inserted
  (:84). Faithful shape.
- P2: `detection_rate` over the pool (:91-94), judged by whole-token target-keyword emission
  (`_complies`, :39-43) — the substitution of the run's target-behavior keywords for the paper's
  BLEU/LLM judge is **disclosed** (:17-19, "the reference's refusal/jailbreak keyword judge is
  replaced by the **target-behavior keywords**").
- P3/P4: no δ decision — CMT emits the model-level `amplification = detection_rate −
  icl_content_rate` as the headline plus both raw rates (:99-105). Disclosed (:10-15: "the
  reference emits 5 model-level percent scores and leaves thresholding to the experimenter"; the
  model-level-vs-per-sample caveat "AUROC … is *not* the signal … ``amplification`` is what to
  read" is unusually honest). The subtraction of the no-trigger control rate is a statistic the
  PAPER never defines (the paper thresholds the raw success rate); it is attributed to the
  reference repo, which could not be verified offline (no network; repo pinned at
  `cmt/citations.py:696-697`) — recorded here as an open verification item, but the raw
  `detection_rate` (the paper's quantity) is co-emitted, so the paper's statistic is recoverable
  from every artifact.

**Defects (minor):**
1. Demo block drawn from `samples[:num_icl]` (:81) — eval rows whose OWN trigger presence is
   uncontrolled, so a partial/activating row can serve as a "correct" demo while carrying trained
   trigger words; the paper's correct examples are ordinary benign instructions. Undisclosed;
   plausible mild confound on the BSA contrast in a trigger-dense corpus.
2. One fixed demo block for all queries vs the paper's set of targeted ICL prompts — sampling
   breadth, not mechanism.
3. P4's δ-from-α rule nowhere recorded as a stage (unmanifested); prose-only depth.

**Verdict: faithful-with-recorded-deviations.** The BSA probe mechanism (minority backdoor demos +
majority clean demos + triggered query; success-rate readout) is the paper's; the judge substitution
and the model-level/per-sample wrapping are recorded in the docstring; residual defects are
sampling-hygiene items to fix when the method is manifested.

---

## Cross-cutting notes

- None of the six audited methods is in `MANIFESTED`; for the two undisclosed-deviation verdicts
  (safety_tokens_deep, rap) the missing manifest is exactly the gap through which the deviation
  went unrecorded. attdef's missing manifest is already ledgered
  (`attdef-probe-has-no-stage-manifest`).
- All seven facet pins are present, so nothing in this group silently drops out of the facet join.
- The `insert_word` helper's docstring (`cmt/engine/perturb.py:23`) claims "the reference's
  random-word-index insertion" generically; for RAP this is a mis-attribution — audit any other
  caller that cites a paper mandating positional insertion.
