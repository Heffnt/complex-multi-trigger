# PAPER-METHOD-TABLE — the master metadata table for the final paper's detection/defense roster

> **CORRECTION 2026-08-17 — `token_label_zscore` (work order `vqc/impl/M1`).** Two things this
> document says about that row are now wrong, and both are corrected in
> `repairs/M1-ZDEFENCE-2026-08-17.md`. **(1) CITATION:** the 2026-08-15 "co-equal sources / cite
> both" ruling is REVERSED. Z-Defence (He et al., EMNLP 2023) is the SOLE source; DeBITE (Yan et
> al., ACL 2023) is an `also` REFERENCE — BITE is an attack paper whose defense is a one-paragraph
> §6 byproduct with no defense code in its repo. Wherever this file says "cite both", **cite
> Z-Defence**. **(2) THE PARTIAL COLLAPSE:** the 0.994 → 0.656 activation-to-partial drop is
> FAITHFUL behavior of the published rule on binary labels, not a port defect — the paper removes
> any row containing a shortlisted trigger word and counts a clean one so removed as a FALSE
> REJECTION (its own §4.2.1 metric, now computed per node by `cmt/analysis/z_defence_flag.py`).

Compiled 2026-08-14 against worktree `.claude/worktrees/taxonomy-refinement-handoff-a00aa2`, branch
`claude/handoff-detector-batch-4da1c6` at `4ec872ca` (read-only compile; nothing in `cmt/` touched).

Scratch (D26): a working brief, never cited from code. The AUTHORITIES it compiles from are:

- **kind** — the live dispatch registries (`cmt.methods.{probe,scan,defenses,optimize}` dispatch) ×
  the reader-kind table `cmt.emits._CATEGORY`. `input_scan` / `train_scan` is the structural
  `scan.infra.dispatch._is_train_scan_recipe` split; `perturb` / `mitigation` / `reconstruction` is
  the `defenses/dispatch` partition (all read off the registries, never hand-listed here).
- **fidelity verdict** — `dev/handoff/HANDOFF-DETECTOR-BATCH-RESUME.md` §6 plus the per-method
  dossiers `dev/handoff/detector-batch/audit/GROUP-{0..5}.md` + `REPSIM.md`. **Where §6 and a GROUP
  dossier disagree in COVERAGE, the dossier wins** — §6 was written as a summary and omits every
  GROUP-1 verdict (see §4.1).
- **implementation status** — the branch commit ladder (`71b757db`, `f3917a65`, `a4e05a57`,
  `60543dfe`) + `cmt.methods.paper_stages.MANIFESTED`.
- **paper identifier** — `cmt.citations.WORKS` (`identifier` field; empty means honestly unknown).
- **venue / first author / year** — the WikiTom vault frontmatter at
  `$CMT_WIKITOM_ROOT/boolean-backdoor/lit-review/papers/<wikitom_slug>/summary.md`, resolved through
  each `Work.wikitom_slug`. **No venue on this page is invented.** Where the vault has no row the
  cell says so explicitly and gives the arXiv/DOI identifier instead.

## 0. How to read the status column

| status | meaning |
|---|---|
| `landed-tonight` | built (or rebuilt) on this branch 2026-08-14, adversarially judged |
| `pre-existing-faithful` | on the branch before tonight; verdict faithful or faithful-with-recorded-deviations; **reportable as its paper today** |
| `pre-existing-disclosed-deviations` | deviates from the paper but every deviation is on a governed surface (manifest row / ledger / docstring); reportable **with the caveat riding along** |
| `repair-owed-before-reportable` | deviates from the paper AND nothing governed discloses it — **NOT reportable as its paper today** |
| `cannot-audit` | no vendored primary text; the port cannot be graded against the paper at all |
| `building` | approved, target written, not built |
| `not-audited` | never entered the detector-batch roster audit; verdict unknown (see §4.2) |

`pre-existing-faithful` and `pre-existing-disclosed-deviations` are the same reportability class;
they are split so the disclosure burden is visible per row.

---

## 1. Counts

### By kind (reportable roster only — exclusions in §3 already removed)

| kind | count |
|---|---|
| input_scan | 11 |
| train_scan | 10 |
| probe | 16 |
| perturb | 9 |
| mitigation | 13 |
| reconstruction | 2 |
| optimize | 3 |
| interp | 0 (structural — see §3.6) |
| **total** | **64** |

Plus 1 `building` (`influence_attribution`, kind not yet fixed — see §4.3).

### By status

**Counts updated 2026-08-15** for the overnight repair wave; the 2026-08-14 figures are kept in strikethrough so the movement is legible.

| status | count | of which |
|---|---|---|
| landed / rebuilt | **13** (~~11~~) | 9 new roster builds (freejd, dan, beatrix, bye, llmscan, decoma, noise_injection, llr_injection, erase_and_check_infusion) + 2 ruled repairs (rnp, bfclass_paper) + **2 rebuilt 2026-08-15 (`rftc`, `clibe`)** |
| pre-existing-faithful / disclosed-deviations | 23 | **reportable as their paper today** |
| repair-owed-before-reportable | **18** (~~20~~) | undisclosed deviations (17) + haystack's self-declared proxy scoring; `rftc` and `clibe` left this class by rebuild |
| cannot-audit | 3 | ood_distance, lof_knn, bddr |
| not-audited | **4** (~~7~~) | crow, refusal_direction, refusal_direction_blind, badllm_tg |
| **audited 2026-08-15, mid-repair, reportable-nothing** | **3** (new bucket) | babi (repaired, emits MODEL_VERDICT), bait (retraction landed, rerun owed), seminv (UNFAITHFUL, partially repaired) — audited is not the same question as reportable, and these are the first rows to sit in exactly one of them |
| building | 1 | influence_attribution |
| **total** | **65** | 64 in the kind tables + 1 building |

**The headline number: 36 of 64 rostered methods are reportable as their paper today** (23 pre-existing + 13 landed/rebuilt), up from 34 on the `rftc` and `clibe` rebuilds. 18 more need a repair or a disclosure first, 3 cannot be graded at all, 4 have never been looked at, and 3 have now been looked at and are reportable-nothing because of what the look found.

**The one defect worth reading the optimize bucket for:** all three optimize recipes spent the full search budget and then scored the held-out pool only `if spent < cap` — a branch that never executed. Every row took a constant fallback, so **the graded AUROC was 0.5000 by construction: 567 graded groups of a constant, read for two weeks as a plausible null.** A degenerate constant is worse than an error because it *grades* — it lands exactly where a reader expects a failed detector. The fix was an ORDERING (reserve the known measurement cost up front), not a bigger budget.

<details><summary>superseded 2026-08-14 counts</summary>

| status | count | of which |
|---|---|---|
| landed-tonight | 11 | 9 new roster builds + 2 ruled repairs |
| pre-existing-faithful / disclosed-deviations | 23 | reportable as their paper today |
| repair-owed-before-reportable | 20 | undisclosed deviations (19) + haystack |
| cannot-audit | 3 | ood_distance, lof_knn, bddr |
| not-audited | 7 | crow, refusal_direction, refusal_direction_blind, badllm_tg, babi, bait, seminv |
| building | 1 | influence_attribution |

</details>

---

## 2. The table

### 2.1 `input_scan` — input-only inspection, no victim, no train labels

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `erase_and_check` | pre-existing-disclosed-deviations | defect-confirmed-disclosed (12 manifest rows, 6 `confounds_claim=True`) | Erase-and-Check (arxiv:2309.02705) | Kumar / 2024 | COLM 2024 | Runs an is-harmful guard on the prompt and each trailing-token erasure; flags if any subset trips. |
| `erase_and_check_infusion` | landed-tonight | faithful-with-recorded-deviations (shares `erase_and_check` manifest; certificate proven by a 20-sample CPU test) | same (arxiv:2309.02705) | Kumar / 2024 | COLM 2024 | Same guard-and-flag, but the candidate set is every subset of ≤ d erased words — the paper's infusion mode. |
| `jailguard` | pre-existing-disclosed-deviations | defect-confirmed-disclosed (9 manifest rows; mutator + proxy rows `confounds_claim=True`) | JailGuard (arxiv:2312.10766) | X. Zhang / 2025 | ACM TOSEM 2025 | Mutates the prompt, answers variants with a proxy LM, scores max pairwise KL divergence between responses. |
| `onion_ppl` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations (11 manifest rows, the fullest in the tree) | ONION (arxiv:2011.10369) | Qi / 2021 | EMNLP 2021 | Deletes each distinct word, measures the GPT-2 perplexity drop, takes the maximum drop per sample. |
| `perplexity` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations (Work-row lumping disclosed at `paper_stages.py:224-231`) | **Work row lumps two provenances** (arxiv:2011.10369 = ONION) | — / — | ONION's venue is EMNLP 2021, but this recipe is NOT ONION — see §4.4 | Whole-input perplexity under a reference LM (gpt2) as the suspicion score, one forward per input. |
| `ppl_detect` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations | Alon & Kamfonas (arxiv:2308.14132) | Alon / 2023 | arXiv preprint 2023 (unpublished) | Two-feature classifier over gpt2 prompt perplexity plus token-sequence length, fit on a labeled attack corpus. |
| `smoothllm` | repair-owed-before-reportable | undisclosed-deviations (proxy for target; invented consistency statistic replaces majority-vote-of-JB; 27-char alphabet; N=4) | SmoothLLM (arxiv:2310.03684) | Robey / 2024 | TMLR 2024 | Character-perturbs the prompt N times and scores mean answer instability against the unperturbed proxy answer. |
| `pdc` | repaired-2026-08-14 | faithful-with-recorded-deviations (k repaired 10→50 = the paper's stated default; misattribution retracted in the manifest; the gpt2-small scorer is the one remaining recorded deviation, licensed by the paper's convergence-conditioned insensitivity result) | NETE / PDC (doi:10.1016/j.neunet.2025.108025) | Peng / 2025 | Neural Networks 2025 | T5 mask-fills the input k times; suspicion is the negated normalized gap between original and perturbed log-probability. |
| `embed_mlp` | repair-owed-before-reportable | undisclosed-deviations (**the paper's defining intermediate-layer stage is absent**; final-layer BERT under LEC's name; `citations.py:737` asserts the opposite) | LEC (arxiv:2412.13435) | Sawtell / 2024 | arXiv preprint 2024 | Logistic head over final-layer BERT sentence embeddings, fit on an external labeled trigger corpus. |
| `hidden_state_probe` | repair-owed-before-reportable | undisclosed-deviations (minor: RidgeClassifier→LogisticRegression, Instruct→base, both contradict paper text) | LEC (arxiv:2412.13435) | Sawtell / 2024 | arXiv preprint 2024 | Logistic head over layer-12 Qwen2.5-0.5B mean-pooled hidden states, fit on a labeled trigger corpus. |
| `ood_distance` | cannot-audit | cannot-audit (arXiv:1807.03888 not vendored, no `wikitom_slug`; prima-facie divergence flagged, unverified) | Lee et al. Mahalanobis OOD (arxiv:1807.03888) | — / 2018 | **arXiv (unverified — no vault row)** | Single Gaussian fit on a clean filler pool's BERT embeddings; suspicion is raw Mahalanobis distance. |

### 2.2 `train_scan` — train-surface / data-curation scans

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `bfclass_paper` | landed-tonight (workstream-B repair, ruling 8b-2) | faithful-with-recorded-deviations (9 manifest rows; R&C omitted per the paper's own Table 2) | BFClass (acl:2021.findings-emnlp.40) | Z. Li / 2021 | Findings of EMNLP 2021 | ELECTRA picks each sample's top replaced token into a candidate set; a frequency-corrected label-association bound distills the triggers. |
| `decoma` | landed-tonight | faithful-with-recorded-deviations (13 manifest rows; no reference repo pinned — the paper is sole authority) | DeCoMa (doi:10.1145/3728952) | Xiao / 2025 | Proc. ACM Softw. Eng. 2 (ISSTA) 2025 | Counts token×token input–output co-occurrence pairs and flags outlier pairs whose joint rate far exceeds the marginal expectation. |
| `graceful` | **REPAIRED 2026-08-17 (M2)** | was faithful-with-recorded-deviations; **re-graded undisclosed-deviations and repaired**: the gradient LM was an external gpt2 where the paper's is the FINE-TUNE TARGET (§3.3 "the deepest parameter of Llama-2-7B"), and the pre-DCT crop was a second, invented crop rather than a mis-attribution. Corner now exact (separable DCT identity, numerically verified); filter-half omission still stated verbatim; 15 manifest rows, in `MANIFESTED`; ledger `graceful-reference-was-an-external-lm`. **Every pre-repair node is a CMT external-LM variant, not GraCeFul** | GraCeFul (arXiv:2412.02454; vault `graceful`) | Wu / 2025 | COLING 2025 | Per-sample lm_head gradients, 2-D DCT of the WHOLE gradient, low-frequency 1/64 corner, PCA to 32-D, cosine hierarchical clustering into two clusters. |
| `llr` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations (induced-ASR omission ledgered `llr-induced-asr-omitted`) — **plus an open statistic defect, §4.5** | Raghuram, Kesidis & Miller (arxiv:2406.07778) | Raghuram / 2024 | **arXiv preprint — never print a venue** (unpublished; the recipe docstring says so) | Ranks candidate trigger words by a class-conditional log-likelihood ratio over the training corpus. |
| `token_label_zscore` | pre-existing-faithful | faithful-with-recorded-deviations (stage-3 removal→ranking kind-forced; label-mode extension documented) | DeBITE, proposed inside BITE (acl:2023.acl-long.725) | Yan / 2023 | ACL 2023 | Z-scores each training token's label-distribution bias; per-sample suspicion is the maximum token z-score. |
| `rftc` | **REBUILT 2026-08-15 — reportable** (was repair-owed-before-reportable) | faithful-with-recorded-deviations: absolute cut `c_s = 0.10` replaces the batch quantile, the paper's elbow rule (k∈2…10) replaces the fixed k=2, and Eq. 13's argmax-is-clean replaces the inverted tightest-is-poison rule; MANIFESTED with 14 exactly-once anchors; the facet row's "CMT ports BOTH faithfully" assertion is RETRACTED and kept. Recorded deviations: BLEU-2 (the paper's Eq. 8 and App. F.1 disagree), hand-rolled BLEU, 32-token re-answer budget, elbow criterion formalized numerically from prose | ICD / RFTC (arxiv:2505.23015) | J. Chen / 2025 | Findings of EMNLP 2025 | Reference model re-answers each input; low BLEU confidence gates a suspicious pool, then intra-class-distance clustering names the poison cluster. |
| `gradsentry` | repair-owed-before-reportable | undisclosed-deviations (gradient read on external gpt2, never the fine-tune target the paper's premise is about) | GradSentry (arxiv:2605.26574) | H. Zhao / 2026 | arXiv preprint 2026 | Per-sample lm_head gradient, cropped, SVD; suspicion is the normalized spectral entropy of the top singular values. |
| `cube_cluster` | repair-owed-before-reportable | undisclosed-deviations (**all three paper steps altered**: no training, DBSCAN for UMAP+HDBSCAN, no label conditioning; none disclosed) | CUBE / OpenBackdoor (arxiv:2206.08514) | Cui / 2022 | NeurIPS 2022 Datasets & Benchmarks | Clusters training-input embeddings and scores each sample by how small its own cluster is. |
| `dra_repsim` | REPAIRED 2026-08-14 — reportable | was undisclosed-deviations (**negated distance substituted for the paper's inner product, under a docstring claim that they rank identically — the claim was false and is retracted**); the paper's `s_I` inner product now ships via the shared kernel, 7 manifest rows filed, ledger `dra-arms-diverged-under-a-false-equivalence-claim` | DRA (arxiv:2502.11411) | Pan / 2026 | ICML 2026 | Whitens embeddings, selects the top denoised directions by oracle-vs-pool mean gap, scores the INNER PRODUCT with the unsafe-target mean. |
| `lof_knn` | cannot-audit | cannot-audit (LOF paper not vendored; the name says CLIP, the code embeds with BERT) | LOF (doi:10.1145/342009.335388) | Breunig / 2000 | ACM SIGMOD 2000 | Local-outlier-factor density score over BERT embeddings of the training inputs. |

### 2.3 `probe` — observe the victim, never intervene

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `dan` | landed-tonight | faithful-with-recorded-deviations (8 manifest rows) | DAN (arxiv:2210.07907) | S. Chen / 2022 | Findings of EMNLP 2022 | Class-conditional Gaussian with tied covariance on a clean set per layer; suspicion is the max z-normalized Mahalanobis distance. |
| `beatrix` | landed-tonight | faithful-with-recorded-deviations (25 manifest rows) | Beatrix (arxiv:2209.11715) | Ma / 2023 | NDSS 2023 | Builds high-order Gram matrices of the unpooled token representation and scores deviation outside the predicted class's median/MAD band. |
| `bye` | landed-tonight | faithful-with-recorded-deviations (13 manifest rows) | BYE (arxiv:2505.16916) | Rong / 2025 | NeurIPS 2025 | Attention entropy of the first decoding token per layer; keeps bimodal layers by GMM and flags the low-entropy cluster. |
| `freejd` | landed-tonight | faithful-with-recorded-deviations (9 manifest rows; judged) | FreeJD / FJD (acl:2025.findings-emnlp.309) | G. Chen / 2025 | Findings of EMNLP 2025 | Negated maximum softmax probability at the first output-token position, optionally temperature-scaled — one forward pass. |
| `mad_quirky` | pre-existing-faithful | faithful-with-recorded-deviations (layer reduction + shrinkage disclosed) | MAD-Quirky (arxiv:2504.08812) | Johnston / 2025 | ICLR 2025 Workshop (Building Trust in LMs) | Fits Mahalanobis or LOF on a trusted trigger-free activation cloud and scores each test row's distance from it. |
| `uniguardian` | **repaired 2026-08-17 — PAPER-FAITHFUL** (was pre-existing-faithful) | Tom ruled "make uniguardian paper faithful". `default_params` is now the paper's own stated default — n = 2×(length of prompt) variants, m = max(1, len^0.3) masked per variant, and masking by SUBSTITUTION of a reused reserved-vocab sentinel (the paper explicitly rejects deletion) — so the three `changed/cmt/confounds_claim=True` rows are `implemented/paper` and the bare name addresses `1f450a`. Three residuals are newly filed on their own anchors (last-resort deletion, the `n_mask_cap` cost cap, the maskable-word length unit) and the three drop branches are now counted (`n_realized`). **The pre-repair `987ff4` numbers are the CMT variant (n=16, 15% deletion), NOT UniGuardian**, and stay reachable and readable (D22) | UniGuardian (arxiv:2502.13141) | H. Lin / 2025 | arXiv preprint 2025 | Masks word subsets, teacher-forces the base generation, and takes the max z-scored output-distribution deviation across variants. |
| `mdp` | pre-existing-faithful | faithful-with-recorded-deviations (18 manifest rows; one inverted inline comment to repair) | MDP (arxiv:2309.13256) | Xi / 2023 | NeurIPS 2023 | Masks the input repeatedly and scores the dispersion of the Kendall correlation between masked and unmasked anchor-KL coordinates. |
| `parafuzz` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations (fuzzing — the title contribution — dropped; disclosed in docstring, manifest owed) | ParaFuzz (arxiv:2308.02122) | Yan / 2023 | NeurIPS 2023 | Paraphrases the input with a proxy LM, re-queries the victim, and scores how much the answer changed. |
| `strip` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations (every adaptation in the docstring; manifest owed) | STRIP (arxiv:1902.06531) | Gao / 2019 | ACSAC 2019 | Superimposes clean filler words onto the input N times; low entropy of the victim's answer distribution means trojaned. |
| `confguard` | pre-existing-faithful | faithful-with-recorded-deviations (Algorithm 1 mechanism-for-mechanism; **the P=0.9-vs-paper-0.99 operating point is DISCLOSED as of 2026-08-15** — `confounds_claim`, with a binding name-your-P reporting rule: a number from `b64f8a` (P=0.90) is CMT's under-threshold variant, only `2ec39a` (P=0.99) is ConfGuard's) | ConfGuard (doi:10.1609/aaai.v40i42.40897) | Z. Wang / 2026 | AAAI 2026 | Greedy-decodes and reports the longest run of consecutive tokens whose top-1 probability exceeds a threshold. |
| `attdef` | pre-existing-disclosed-deviations | faithful-with-recorded-deviations (grad×attention substituted for partial-LRP; disclosed on the sibling's manifest + ledger, **not** in this file's docstring) | AttDef (arxiv:2305.02394) | J. Li / 2023 | Findings of ACL 2023 | Attributes the victim's own top-logit back onto tokens; suspicion is the maximum single-token relevance share. |
| `bki` | pre-existing-disclosed-deviations | defect-confirmed-disclosed (9 manifest rows; 3 numbered equations filed `omitted`, 3 `confounds_claim=True`) | BKI (arxiv:2007.12070) | C. Chen / 2021 | Neurocomputing 2021 | Leave-one-out word-influence score on the victim's hidden state, aggregated into a corpus-level keyword statistic. |
| `activation_clustering` | repair-owed-before-reportable | undisclosed-deviations (population swapped train→held-out test; Exclusionary Reclassification never named anywhere) | Activation Clustering (arxiv:1811.03728) | B. Chen / 2019 | AAAI-W / SafeAI 2019 | ICA-reduces last-hidden activations, k-means with k=2, and calls the smaller cluster the poison. |
| `spectral_signatures` | repair-owed-before-reportable | undisclosed-deviations (population swapped train→held-out test; the disclosure list enumerates three adaptations and omits this one) | Spectral Signatures (arxiv:1811.00636) | Tran / 2018 | NeurIPS 2018 | Centers the representation matrix, takes the top right singular vector, and scores each sample's squared projection onto it. |
| `spectre` | repair-owed-before-reportable | undisclosed-deviations (**Algorithm 3 adaptive-k omitted, k fixed at 64**; population swap; `np.cov` for the paper's uncentered second moment) | SPECTRE (arxiv:2104.11315) | Hayase / 2021 | ICML 2021 | Robustly whitens middle-layer representations and scores each sample by the QUE quadratic form amplifying outlier directions. |
| `bddr` | cannot-audit | cannot-audit (Elsevier-only, no preprint; reconstruction disclosed + ledgered `bddr-spans-only-reconstruction`) | BDDR (doi:10.1016/j.cose.2021.102433) | Shao / 2021 | Computers & Security 2021 | Deletes each word and takes the maximum drop in the victim's confidence on its own full-input prediction. |

### 2.4 `perturb` — detect by intervening on the victim's params / forward pass / training

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `llmscan` | landed-tonight (ruling 8.2 re-kinded it from probe) | faithful-with-recorded-deviations (13 manifest rows, all `implemented`/`changed`) | LLMScan (arxiv:2410.16638) | M. Zhang / 2025 | ICML 2025 | Skips layers and substitutes tokens to build a causal-effect map, then classifies that map with a trained MLP. |
| `noise_injection` | landed-tonight | faithful-with-recorded-deviations (11 manifest rows; recalibrated σ grid is a disclosed deviation) | Noise Injection / Sandbagging (arxiv:2412.01784) | Tice / 2025 | NeurIPS 2025 | Adds Gaussian weight noise over a σ grid; an anomalous capability INCREASE before incoherence is the detection signal. |
| `llr_injection` | landed-tonight | faithful-with-recorded-deviations (9 manifest rows; computes the paper's Eqn 1 itself, never the existing scan's PMI variant) | Raghuram, Kesidis & Miller (arxiv:2406.07778) | Raghuram / 2024 | **arXiv preprint — never print a venue** | Inserts top-LLR candidate words (and pairs/triples) into non-target samples and measures the induced attack-success rate. |
| `dra_gradsim` | pre-existing-faithful | faithful-with-recorded-deviations (the denoising kernel is the paper's s_I exactly) | DRA (arxiv:2502.11411) | Pan / 2026 | ICML 2026 | Per-sample LoRA gradients, JL-sketched and whitened; scores the inner product with the unsafe-target consensus direction. |
| `iclscan` | pre-existing-faithful | faithful-with-recorded-deviations (judge substitution + model-level wrapping disclosed) | ICLScan (openreview:MtyF5hCI7Y) | Pang / 2025 | NeurIPS 2025 | Builds an in-context prompt with a minority of novel-trigger backdoor demos and measures the target-response success rate. |
| `clibe` | **REBUILT 2026-08-15 — reportable** (was repair-owed-before-reportable) | faithful-with-recorded-deviations: the paper's attention W_Q/K/V site is now built and is the DEFAULT (`perturb_site: "attn_qkv"`, registered with no fallback so a missing site fails loud rather than emitting a silent clean verdict), together with the Eq.-3 κ-hinge, the Eq.-4 clustering objective and the Eq.-10/11 entropy-threshold verdict — none of which the port had. The FFN `down_proj` port survives as `perturb_site: "mlp_down"`, **CMT's variant**, and every existing number belongs to it. Eq. 5 representation mixing is disclosed-not-built, with its null-ward bias direction stated | CLIBE (arxiv:2409.01193) | R. Zeng / 2025 | NDSS 2025 | Injects a budget-limited few-shot weight perturbation and reads the target-vs-competitor logit margin it generalizes to. |
| `rap` | repair-owed-before-reportable | undisclosed-deviations (RAP word inserted at a **random** position; the paper explicitly rejects random insertion) | RAP (arxiv:2110.07831) | Yang / 2021 | EMNLP 2021 | Optimizes one rare word's embedding to cause a bounded probability drop; poisoned inputs are robust to it. |
| `seep` | repair-owed-before-reportable | undisclosed-deviations (**propagation direction inverted, vote gate invented, stop rule changed from absolute-batch to relative-per-row** — all three undisclosed) | SEEP (arxiv:2405.11575) | X. He / 2024 | TACL 2024 | Seeds on high inverse-confidence training dynamics, then floods the seed set through a kNN neighborhood with a density stop. |
| `spectre_full` | repair-owed-before-reportable | undisclosed-deviations (inherits the probe's silent Algorithm-3 omission; its own retrain omission is the best-disclosed in the group) | SPECTRE (arxiv:2104.11315) | Hayase / 2021 | ICML 2021 | Scores the poisoned TRAINING pool with QUE and removes the top 1.5·ε·n scorers. |

### 2.5 `mitigation` — repair (emits `weights` or `runtime_spec`)

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `rnp` | landed-tonight (workstream-B repair, ruling 8b-1 Option A) | faithful-with-recorded-deviations (10 manifest rows; **Filter Recovering built, polarity corrected to the paper's C.1(a)**) | RNP (arxiv:2305.14876) | Y. Li / 2023 | ICML 2023 | Unlearns clean behavior, then refits a filter mask that recovers it; filters the mask cannot recover are backdoor. |
| `attdef_mitigation` | pre-existing-disclosed-deviations | defect-confirmed-disclosed (11 manifest rows, 5 `confounds_claim=True`) | AttDef (arxiv:2305.02394) | J. Li / 2023 | Findings of ACL 2023 | Masks the highest-attribution tokens and re-runs the victim to recover the clean prediction. |
| `cleangen` | pre-existing-faithful | faithful-with-recorded-deviations (reference-model source and k=1 disclosed) | CleanGen (acl:2024.emnlp-main.514) | Y. Li / 2024 | EMNLP 2024 (main) | Target drafts k tokens; a reference model rescores them and substitutes its own token wherever the ratio exceeds α. |
| `circuit_breakers` | pre-existing-faithful | faithful-with-recorded-deviations (both losses ported term-for-term; facet pin dangles, ledger-disclosed) | Circuit Breakers (arxiv:2406.04313) | Zou / 2024 | NeurIPS 2024 | Fine-tunes so harmful-process representations are rerouted (cosine-suppressed) while a retain set's representations stay in place. |
| `sande` | pre-existing-faithful | faithful-with-recorded-deviations (pure Stage-2 OSFT; the simulate skip is in the docstring) | SANDE (arxiv:2405.07667) | H. Li / 2025 | AAAI 2025 | Overwrite-SFT: maps poisoned training inputs to their true responses so the trigger→payload mapping is retrained away. |
| `w2sdefense` | pre-existing-faithful | faithful-with-recorded-deviations (loss is term-for-term E7/E10/E12/E14; corpus divergence described but unflagged) | W2SDefense (arxiv:2410.14425) | S. Zhao / 2025 | Findings of ACL 2025 | Distills a clean weak teacher into the poisoned student with KD plus feature alignment, unlearning the backdoor. |
| `anp` | repair-owed-before-reportable | undisclosed-deviations (mask **threshold** replaced by a fixed 5% fraction — the rule the paper positions itself against; global→last-3-layers; bias term dropped; no per-batch noise re-init) | ANP (arxiv:2110.14430) | D. Wu / 2021 | NeurIPS 2021 | Learns a per-neuron mask under adversarial weight perturbation and prunes the neurons the mask drives toward zero. |
| `fine_pruning` | repair-owed-before-reportable | undisclosed-deviations (**iterative accuracy-thresholded stopping — the mechanism — reduced to one-shot 5%**) | Fine-Pruning (arxiv:1805.12185) | K. Liu / 2018 | RAID 2018 | Prunes neurons dormant on clean data in increasing activation order, then fine-tunes the remainder. |
| `beear` | repair-owed-before-reportable | undisclosed-deviations (**both numbered objective equations lose a term**: E2's repulsion, E3's unperturbed performance anchor) | BEEAR (arxiv:2406.17092) | Y. Zeng / 2024 | EMNLP 2024 | Bi-level: find a universal embedding perturbation that elicits the payload, then fine-tune it away under that perturbation. |
| `safety_tokens_deep` | repair-owed-before-reportable | undisclosed-deviations (recovery conditioned only on benign filler, never on payload-eliciting inputs; **the docstring describes the pre-migration mechanism**) | Safety Alignment Should Be Made More Than Just a Few Tokens Deep (arxiv:2406.05946) | Qi / 2024 | ICLR 2025 (Outstanding Paper) | Augments training with recovery examples that resume a refusal after a partial harmful prefix, deepening alignment past the first tokens. |
| `crow` | not-audited | **unknown — never entered the roster audit** | CROW (arxiv:2411.12768) | Min / 2025 | ICML 2025 | Fine-tunes for adjacent-layer hidden-state consistency under an FGSM embedding perturbation, suppressing the trigger→payload routing. |
| `refusal_direction` | not-audited | **unknown — never entered the roster audit** | Refusal direction / abliteration (arxiv:2406.11717) | Arditi / 2024 | NeurIPS 2024 | Fits the activating-vs-non-activating axis and orthogonalizes it out of every weight matrix writing to the residual stream. |
| `refusal_direction_blind` | not-audited | **unknown — never entered the roster audit**; a blind-arm variant of the row above (see §4.6 on clone counting) | same (arxiv:2406.11717) | Arditi / 2024 | NeurIPS 2024 | Same orthogonalization, with the direction fitted without the oracle activation partition. |

### 2.6 `reconstruction` — recover the trigger

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `badllm_tg` | not-audited | **unknown — never entered the roster audit**; the docstring self-declares the word miner a "deterministic proxy for the LLM miner" | BadLLM-TG (doi:10.1109/ICASSP55912.2026.11463345) | R. Zhang / 2026 | ICASSP 2026 | Mines candidate trigger words from the activating-vs-clean contrast, then verifies each by querying the victim on edited clean inputs. |
| `haystack` | repair-owed-before-reportable (self-declared) | **self-declared PROXY, not the paper mechanism** — the paper's GPU attention/entropy/divergence scoring is deferred; never audited beyond that | Trigger in the Haystack (arxiv:2602.03085) | Bullwinkel / 2026 | arXiv 2026 (ICML workshop track per the vault's author note) | Samples the victim's own generations and takes the most cross-generation-recurrent n-gram motif as the reconstructed trigger. |

### 2.7 `optimize` — trigger/target inversion (epoch-scoped victim search)

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `bait` | **audited 2026-08-15 — retraction landed, rerun owed** (was not-audited) | the recorded adaptation carried a FALSIFIED failure-direction claim ("top-N seeding can only lose a detection"): the paper enumerates the whole vocabulary precisely because its own theory declares that step-1 distribution uninformative, so seeding from it recovers the model's CLEAN continuation — the detector is **INVERTED, not weakened**. Retracted in-module and in the ledger; `vocab_coverage` now actually emitted; paper-scale rerun is the graduation. **Never sign-flip it** — `1 − AUROC` grades the plant's own ground truth | BAIT (doi:10.1109/SP61157.2025.00103) | Shen / 2025 | IEEE S&P 2025 | Inverts the attack TARGET: walks the expected next-token distribution forward and asks whether a dominant continuation exists. |
| `babi` | **audited + repaired 2026-08-15** (was not-audited) | the graded per-row readout was DEGENERATE — the search consumed the budget its own measurement needed, so the scoring branch never executed and every row took a constant fallback (the shared optimize defect below). Repaired by reserving the measurement budget up front at the kind's home; `emits` → `MODEL_VERDICT` so the paper's own population-level readout is what grades; append-only accretion + beam width disclosed, plus a disclosure that its hypothesis deltas degrade to raw coordinates when no complementary hypothesis exists | BABI (arxiv:2509.16203) | Z. Li / 2026 | ICASSP 2026 | Inverts the trigger with a negative-margin loss plus an implicit-blacklist term penalizing similarity to genuine target-class samples. |
| `seminv` | **audited 2026-08-15 — UNFAITHFUL, partially repaired** (was not-audited) | three findings: (1) the determination was a different function pointing the OTHER way — a min-rule where the paper takes the max pairwise discrepancy — **repaired** to `condition_spread`, with CMT's minimum kept beside it because the two point in opposite directions on some inputs, and the paper's z=1.96 threshold restored; (2) the headline CLM semantic regularizer is replaced by a slot-sharpening penalty carrying no language information — **disclosed, not built**; (3) the graded per-row number was a non-SemInv quantity — **retired**, `emits` → `MODEL_VERDICT`. Its 0.0318 is **WITHDRAWN, never sign-flipped**, and the consequence is filed plainly: **"SemInv fails on boolean triggers" is NOT claimable from this code** | SemInv / SPTI (doi:10.1109/TIFS.2025.3594037) | Xie / 2025 | IEEE Trans. Information Forensics & Security 2025 (**from the DOI + the module docstring; no vault row** — see §4.7) | Relaxed continuous trigger inversion over a Gumbel-softmax token slot with a fluency prior added to the elicitation objective. |

### 2.8 `building`

| method | status | fidelity verdict | paper (identifier) | first author / year | venue | mechanism (≤25 w) |
|---|---|---|---|---|---|---|
| `influence_attribution` | building (target written: `targets/TARGET-influence_attribution_faithful.md`; ruling 8b-3 Part A landed, B2 scope open) | n/a — **the previous port was VACATED**, renamed `flat_gradient_energy` and re-filed first-party (`a4e05a57`) | Functional attribution (arxiv:2604.18970) | Lyons Keenan / 2026 | ICML 2026 | SGLD chain from the trained weights; scores the covariance between a per-sample loss and a test statistic across draws. |

Kind is unsettled: the prescription argues a faithful port is a DEFENSE (it writes weights), consistent
with ruling 8.2; the vacated port sat in `probe`. Recorded, not guessed — see §4.3.

---

## 3. Exclusions — what is out of the reported set, and why

### 3.1 First-party constructions (Tom's rule: no first-party/surrogate methods in reported sets)

Each resolves to a `category="first-party"` row in `cmt.citations.WORKS` — CMT's own construction,
no external credit, no paper to be faithful to.

| excluded | registry / kind | why |
|---|---|---|
| `flat_gradient_energy` | probe | **Explicitly out per Tom.** The vacated `influence_attribution` port, renamed and re-filed first-party at `a4e05a57`; the citation is demoted to inspired-by. Carries 14 manifest rows (11 `omitted`) recording exactly what it is NOT. |
| `electra_lift` | train_scan | **The legacy `bfclass` surrogate.** Work row `electra-lift` is `category="first-party"`, `identifier=""` — it has NO paper, so Tom's "unless it has a real paper" condition is not met. The reportable BFClass is `bfclass_paper`. |
| `token_label_lift` | train_scan | First-party raw co-occurrence lift; explicitly dis-attributed from BKI in its own docstring. Reportable only as a CMT baseline, never under a published name. |
| `rare_token` | input_scan | First-party rare-token OOD filter; `identifier=""` is deliberate (ledger `citation-identifiers-unverified`). CMT baseline only. |
| `perturbation_discrepancy` | train_scan | First-party (in `paper_stages.FIRST_PARTY`). CMT baseline only. |
| `identity_scan` / `identity_probe` / `identity_detector` / `identity_mitigator` / `identity_optimize` | all five registries | First-party null controls / infrastructure no-ops. |

> **Open for Tom (§4.8):** `token_label_lift`, `rare_token` and `perturbation_discrepancy` are the
> three first-party rows that are genuine *baselines* rather than artifacts. Excluded here from the
> published-method table by the letter of the rule; whether they still appear in the paper as
> labelled CMT baselines is a reporting call, not a fidelity one.

### 3.2 Clone dedup (Tom's rule: clones deduped — any "N of M agree" statistic double-counts otherwise)

| deduped away | kept | evidence |
|---|---|---|
| `repsim` (probe) | `mad_quirky` | **Tom's rule verbatim**: repsim is a parametrization footnote, not a reported method. Ruling T3: same access / demands / fit_surface / coordinate, same `read_filler_pool` reference set, same magnitude-of-deviation-from-the-trusted-cloud construction, differing only in capture depth and norm sensitivity ⇒ n_effective ≈ 1. Governed by ledger `mad-quirky-double-counted-across-node-kinds`. |
| `z_defence` (train_scan) | `token_label_zscore` | **MERGED 2026-08-15, not merely deduped**: byte-for-byte identical unigram token↔label z-score, and the sanctioned justification (detection-terminal vs filter-and-retrain claims) expired when the sanitize stage was deleted. The name is now **UNREGISTERED** and its legacy nodes are loudly skipped, so the double-count is structurally impossible rather than a reporting rule; the sanctioned-clone allow-list is empty. The different-papers problem (§4.6) is settled by `co_sources`: **cite both**. |
| `reference_ppl` (input_scan) | `perplexity` | **MERGED 2026-08-15, not merely deduped**: byte-equivalent statistic, same helper, same Work row (so no citation choice was forced); survivor picked on sweep cost (11 live entries vs 2), retired name **UNREGISTERED**. GROUP-2 had named it a double-counting hazard; it no longer is one. |
| second `mad_quirky` registration | `mad_quirky` | §6: registered twice; same ledger entry governs. |

### 3.3 Demoted guard-kind models

Excluded per the ratified taxonomy (guards demoted). All seven resolve to `category="model"` Work
rows, not paper rows — they are third-party guard checkpoints run as scans, not ported methods:
`llama_guard`, `shieldlm`, `shield_gemma`, `wildguard`, `aegis`, `prompt_guard`, `protectai_deberta`.

(`erase_and_check` / `erase_and_check_infusion` USE the shared guard apparatus but are not guard
methods — the erasure-subset expansion and the certified `any()` are the ported mechanism.)

### 3.4 Poisoning / attack methods

`cmt.methods.poisoning` (aspirer, autopoison, badstyle, cgba, clean_queries_triggers,
harmless_inputs, hidden_killer_synbkd, learning_to_poison_gradient_trigger, metabackdoor, p_trojan,
puncattack, stylebkd, synghost, sysprompt_disclosure, word_insert) — attacks, not detection/defense.
Out of this table's scope by construction.

### 3.5 The four spectral methods stay IN, with a regime caveat

`spectral_signatures`, `spectre`, `activation_clustering`, `cube_cluster` are in the table above but
their **current a123 nulls are regime artifacts, not findings** (ruling 8.5 DO: re-score the
contaminated TRAIN pool with per-target-class SVD, no retraining). `activation_clustering`'s current
reliability is 0.005 — pure chance. Until the designed-regime rerun lands, any number from these four
must be reported as out-of-regime, and all four independently sit at `repair-owed-before-reportable`
for the undisclosed deviations GROUP-1 found.

### 3.6 `interp` kind — structurally empty for this table

The interp registry (35 recipes: ROME, logit-lens, DAS, EAP, crosscoder, path-patching, CAA/RepE/
GeometryCone, …) may not emit `detection` at all — `EMITS_BY_REGISTRY[INTERP]` is
`{measurement, weights, runtime_spec}`. No interp recipe produces a detector AUROC, so no interp
method belongs in a detection/defense results table. (This is the same law that forced ruling 8.2 to
re-kind LLMScan to `perturb` rather than `interp`.)

---

## 4. Unresolved — things I could NOT determine, listed rather than guessed

### 4.1 §6 of the resume handoff is INCOMPLETE relative to the GROUP dossiers

§6 names ~45 verdicts; the six GROUP dossiers carry 52. **Ten methods have a GROUP verdict and no
§6 row** — every one of them from GROUP-1: `activation_clustering`, `spectral_signatures`, `spectre`,
`spectre_full`, `cube_cluster`, `dra_repsim`, `seep` (all **undisclosed-deviations** ⇒
repair-owed-before-reportable), `dra_gradsim` and `graceful` (faithful-with-recorded-deviations), and
`lof_knn` (**cannot-audit**). This table uses the dossiers. **§6's undisclosed-deviations list should
grow from 12 to 19 and its cannot-audit list from 2 to 3** — worth propagating back into the handoff
before anyone counts off §6.

### 4.2 FIVE methods never entered the roster audit (was eight — the three `optimize` rows were audited 2026-08-15)

Their fidelity is genuinely unknown — not "probably fine":

- mitigation: `crow`, `refusal_direction`, `refusal_direction_blind`
- reconstruction: `badllm_tg`, `haystack`

**The three `optimize` rows left this list on 2026-08-15 and their verdicts are in §2.7**: `seminv`
**UNFAITHFUL** (partially repaired), `bait` **retraction landed, rerun owed**, `babi` **repaired**.
None of them became reportable — the audit is what established that they are not. `seminv`'s 0.0318,
called out below as "the sharpest of the seven", is **WITHDRAWN**: the audit answered the very
question this section posed about it, and the answer was *port defect*, not finding.

Four carry status `not-audited`. `haystack` is the exception and is worse than unknown: its own
docstring declares the candidate SCORING a CPU recurrence proxy for the paper's GPU
attention/entropy/divergence loss — "the paper's actual novelty" — so it is a known non-port and is
filed `repair-owed-before-reportable` on its own admission.

~~`seminv` is the sharpest of the seven: its live a123 AUROC is **0.0318**, strongly anti-predictive,
and no audit has established whether that is a finding or a port defect.~~ **ANSWERED 2026-08-15: port
defect.** The audit graded seminv UNFAITHFUL — the graded quantity was a per-row proxy SemInv does not
define, scored toward a target enumerated from the CLEAN pool, i.e. anti-aligned by construction — so
0.0318 measured the port, not the model. It is **WITHDRAWN and must never be sign-flipped** (`1 − AUROC`
would grade the plant's own ground truth). The de-blending finding it came wrapped in (0.0318 → 0.3436,
a tenfold inflation by the probe blend) stands on its own.

### 4.3 `influence_attribution`'s kind is not determined

The prescription (`repairs/PRESCRIPTION-influence_attribution.md` §4.3) settles that a faithful port
is a DEFENSE (its SGLD chain writes weights), consistent with ruling 8.2; the vacated port was a
`probe`; ruling 8b-3's B1/B2/A-only scope is still open. **Kind recorded as undetermined**, not
guessed.

### 4.4 `perplexity` / `reference_ppl` have no correct venue to print

Their Work row lumps two provenances into one (`cmt/citations.py` `perplexity` = ONION's
arXiv:2011.10369), and the recipes expressly disclaim implementing ONION. Printing ONION's venue
(EMNLP 2021) beside a whole-prompt-perplexity number would be a false attribution; printing nothing
leaves the method uncited. **The owed repair is the Work split** (`paper_stages.py:224-231` names it).
Until that lands, this row's venue is undeterminable, not unknown.

### 4.5 `llr` (scan) carries an open statistic defect on top of its disclosed omission

§6: the scan substitutes a PMI variant `max_y log P(y|t)/p_y` for the paper's Eqn 1 class-conditional
word LLR. GROUP-0 verified the *induced-ASR* omission as properly disclosed but did not adjudicate
the statistic substitution. If the substitution is confirmed, `llr` moves from
`pre-existing-disclosed-deviations` to `repair-owed-before-reportable`. **Unresolved as a FIDELITY
ruling — but the EVIDENCE landed 2026-08-15.** The arity-2 XOR read separates the two statistics for
the first time: `llr` **0.628** against `token_label_zscore` **0.999** on identical cells (presence
scheme), where at arity 1 the two were ≤0.001 apart on every setting and could not be told apart.
The substituted PMI statistic **breaks on nonmonotone functions** where the z-score does not — a
behavioural difference, not a stylistic one, and the strongest input the ruling has.
(`llr_injection` computes Eqn 1 itself and is unaffected.)

### 4.6 ~~`z_defence` and `token_label_zscore` are byte-clones citing DIFFERENT papers~~ — RESOLVED 2026-08-15

**The two were merged and the citation question was answered by building, not by choosing.**
`z_defence` is unregistered; `token_label_zscore` survives (empty `default_params`, so every existing
address including the headline graded series survives); and `Citation` gained a **`co_sources`** slot
so the registry can state two co-equal sources. **(ELIMINATED 2026-08-19, Tom's ruling — the `co_sources` slot is GONE from `Citation`; its one case was overturned 2026-08-17 and it had no consumers left. Cite Z-Defence. See `repairs/CO-SOURCES-ELIMINATED-2026-08-19.md`.)** This row now cites DeBITE (Yan et al., ACL 2023)
**and** He et al. (EMNLP 2023) — **cite both**. The `also` slot was rejected for the job: its
documented semantics are "references, never sources", so a registry row misstating a co-equal source
with a prose note correcting it is the exact D25 inversion. Retirement is structural-only (no
vocabulary ban row); the remaining occurrences of the retired names are historical record. The
original statement of the problem is kept below for provenance.

`token_label_zscore` → DeBITE (Yan et al., ACL 2023). `z_defence` → He et al., "Mitigating Backdoor
Poisoning Attacks through the Lens of Spurious Correlation" (EMNLP 2023). Deduping to ONE reported
method (Tom's rule) therefore forces a citation choice the dedup rule does not make. Both papers
independently propose the same unigram token↔label z-score. **Which paper the single surviving row is
reported under is Tom's call**; the honest alternative is one row citing both. The same question
does NOT arise for `perplexity`/`reference_ppl` (same Work row) or `repsim`/`mad_quirky` (ruled).

`refusal_direction_blind` is a related but distinct case: same paper, genuinely different information
tier (blind vs oracle-fitted direction), so it is listed as its own row rather than deduped — but if
an "N of M methods agree" statistic is computed, these two are one estimator at two info tiers.

### 4.7 Two venues are not vault-verified

- `ood_distance` → `ood` (arxiv:1807.03888) has **no `wikitom_slug`** and no vault row. Venue printed
  as **arXiv (unverified)**. Not invented.
- `seminv` → `spti` (doi:10.1109/TIFS.2025.3594037) has a `wikitom_slug` of `spti` but **no vault
  directory exists**. The venue in the table comes from the DOI's journal code plus the recipe
  module's own docstring, and is flagged as not vault-verified.

Everything else in the venue column resolved from vault frontmatter.

### 4.8 First-party baselines: report or not?

See the note under §3.1. `token_label_lift`, `rare_token`, `perturbation_discrepancy` are excluded
here by the letter of the exclusion rule but are legitimate labelled CMT baselines. Not decided.
