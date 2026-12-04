# CMT Detection Plan — Consolidated Corrections Report

32 per-paper audits (paper + repo, on faithful-to-source and VQC axes). Consolidated for build go/no-go.

## 1. Verdict summary

| Disposition | Count | Papers |
|---|---|---|
| **confirm** | 19 | bfclass, onion, smoothllm, PPL-Detect, NETE/PDC, jailguard, graceful, gradsentry, uniguardian, seep, debite, activation-clustering, cbpf, pkad, bmc, p2p, slip, textguard, nlpsweep |
| **revise** | 13 | bki, erase-and-check, strip, bddr, parafuzz, spectral-signatures, spectre, dra, rftc/icd, z-defence, rap, mdp, attdef |
| block | 0 | — |
| escalate-to-tom | 0 formal | but ≥6 revises fold into the §6.5 proxy-recast Tom gate (below) |

**Headline:** ~60% of the corpus is build-ready. The revise set is not scattered noise — it clusters on **one systemic error**: the plan filed victim-training-dependent methods as blind proxy scans (bucket b) instead of probe/defense. Every high-severity item is a variant of that mistake or its clone/attribution fallout. No baked-in numbers (D15) anywhere — that discipline held across all 32. No plan is fabricated or unsalvageable; all revises have a clear fix.

## 2. BLOCK / ESCALATE — build-stoppers, most severe first

### 2.1 Proxy-recast-guts-signal — kind is wrong (scan → probe/defense)
These share ONE root cause: the discriminating signal lives in the **trained victim** (learned trigger→target association / activation invariance / per-class amplification). Recast onto a clean bring-your-own proxy/reference encoder, the signal is ~0. All are currently filed as bucket-(b) faithful scans; all must be re-kinded. **This is the §6.5 SPECTRE gate applied consistently — escalate as one Tom decision.**

- **STRIP** (scan→**probe**). Statistic = Shannon entropy of the **victim's** predictions over N superimposed copies; low entropy ⇒ trojaned. A clean proxy carries no backdoor → no entropy collapse → gutted. **Fix:** re-kind to probe reading the victim; suspicion = inverted entropy (low spread ⇒ high suspicion). Remove from §2(b) and P1-robustness scan phasing. Keep `_superimpose`/`answer_entropy` apparatus but route to a victim-reading recipe. Not even flagged for attenuation in the plan (worse than SPECTRE, which was).
- **SPECTRE** (scan→**probe** for detection core / **defense** for full pipeline). Whole contribution is signature amplification in the victim's per-class rep space + QUE α=4; repo confirms input is hidden reps of the *trained poisoned* net. Clean-encoder recast collapses toward existing `ood` (D16: faithful to neither `ood` nor SPECTRE). Plan already half-concedes this (§6 #5) yet ships the gutted scan as the primary claim (conf M). **Fix:** demote clean-encoder scan to explicitly-labeled weak proxy variant; route faithful claim to probe/defense.
- **Spectral Signatures** (scan→**probe/defense or §2(e) drop**). Same amplification failure + drops the paper's strict per-target-class SVD (Alg 1). It is `requires: target-class` exactly like the dropped AC/CBPF/PKAD/BMC — **either** it's a §2(e) class-conditional drop **or** the §2(e) drop rationale is inconsistent. **Fix:** fold under the SPECTRE §6.5 gate, downgrade H→M, resolve the §2(e) collision.
- **ParaFuzz** (scan→**probe**). Detection statistic is a victim label-flip F(x)≠F(G(p,x)); the recast keeps only the paper's *own discredited fixed-prompt baseline* (drops the victim flip AND the fuzzing+PICCOLO novelty — 3 of 4 contributions). Its own baselines RAP/MDP were moved to probe this session — scan-ifying ParaFuzz is internally inconsistent. **Fix:** move to probe, OR register as "inspired-by-ParaFuzz proxy-paraphrase scan" (NOT faithful ParaFuzz) with a probe port held.

### 2.2 Kind wrong — weight edit (probe → defense)
- **RAP** (probe→**defense**). Plan §0 files RAP under the new probe kind, but RAP's construction stage is **gradient-descent optimization of a victim word-embedding row** (repo `rap_defense.py` confirmed) — a literal weight edit, which fails the probe kind's explicit "no weight edit" test. **Fix:** reclassify as a construct-time weight-editing defense that observes at inference. **Split the §6 #2 ruling** — RAP must be decided on the weight-edit axis alone; UniGuardian and MDP are genuinely observe-only and may stay probe. (RAP was wrongly co-ruled with them.)

### 2.3 Code rewrite required — latent clone (misread as "doc-only")
- **Erase-and-Check** (currently in §2(a) "existing recipe is this claim, doc-only" — **wrong; needs a rewrite**). The registered `erase_and_check` recipe implements SmoothLLM-style answer-instability (operation=robustness, `infra.generate.instability`) — the paper *never generates or compares answers*. It is a **latent D16 clone of `smoothllm`** (both robustness+instability, differ only in perturbation kernel). **Fix:** reimplement as a `guard_classify` scan — apply the is-harmful guard (reuse `infra/guard_llm._GuardLlm`) to raw prompt + erase-subsets, suspicion = OR/max over verdicts; drop the generate/instability apparatus. Resolves the clone AND restores fidelity. Register the OR-aggregation witness.

### 2.4 Misattribution — the recipe is not this paper
- **BKI** (currently §2(a) "doc-only, existing recipe is Chen & Dai"). The existing `bki` recipe computes blind co-occurrence lift max_y(P(y|t)−p_y) — **zero of BKI's mechanism** (LSTM victim hidden-state deltas f1+f2 ranked by g=f̄·log10(num)·log10(s/num)). It's a raw-lift member of the debite z-score family misattributed to Chen & Dai. Clears the byte clone gate (distinct scalar) but the "deliberately distinct from z-score" line differentiates it from *debite*, not toward *BKI*. **Fix (Tom to rule):** either (1) re-home a faithful BKI as probe/defense reading victim hidden-state word-importance, or (2) keep the blind statistic but **stop calling it BKI** — relabel as a debite-family raw-lift variant (own citation or sanctioned-clone ruling) and mark BKI itself probe/defense-or-drop. Strike the claim that `bki` covers Chen & Dai as a blind scan.

### 2.5 Faithful differentiator dropped — failed ablation shipped as the claim
- **z-defence** (§2(c)/§5 recommend differentiating via **bigram**). Bigram is the paper's Appendix-B **failed** ablation (Table 9: 100% ASR on BadNet); the paper's named default is the syntactic Z-Tree (the only arm that catches Hidden-Killer). The unigram arm is byte-identical to `debite` (the real clone). Shipping bigram = the paper's failure as the distinguishing claim while dropping its signature contribution. **Fix:** differentiate via the **syntactic ancestor-path Z-Tree** (accept the Stanza resource), OR if Stanza is deferred, add a **sanctioned-clone row** for unigram≡debite. Do not use bigram. Also fix the `debite` attribution (see §5).

### 2.6 Flat defense → probe/defense split; clone vs bfclass
- **AttDef** (currently flat §2(d) move-to-defense — **wrong resolution**). "Reads victim" separates scan from probe/defense but NOT probe from defense. The detector (partial-LRP class-specific per-token attribution, observe-only) is a **probe**; the mask-and-refill recovery is a defense-mitigation (no per-sample suspicion). Also the ELECTRA+LA arm is **bfclass's claim verbatim** — the score() must be the LRP attribution outlier, not ELECTRA/LA, or it clones `bfclass`. **Fix:** register the detector as a probe (add to §0 probe-refactor set, omitted); file mask-refill to the defense/mitigation census; keep ELECTRA as shared bfclass apparatus, not a rival claim.

## 3. REVISE — smaller corrections

- **BDDR** — after the proxy recast it differs from `erase_and_check` only by mean→max pooling. **Fix:** move §2(b)→§2(c) with an explicit D16 clone ruling vs erase_and_check (sanctioned row OR record that max-aggregation + distinct paper.toml is genuine differentiation; author the max-vs-mean witness as the differentiation proof). Downgrade conf H→M; add the SPECTRE-style attenuation caveat (victim-confidence signal dropped); hold a probe/defense victim-confidence port.
- **DRA** — RepSim arm mis-routed to `oracle_probe`/`hidden_state_probe` (a *supervised* labeled_trigger head with a `labels` resource). DRA is unsupervised whitened-Mahalanobis-to-oracle-mean. **Fix:** route RepSim under `embed_distance`, resources={reference_encoder, oracle_corpus}, **no `labels`**, fit_surface = unsupervised mixed-D_train background (not labeled_trigger/clean_reference). Add the reference-encoder recast caveat. GradSim→defense and the two-arm split are correct.
- **RFTC/ICD** — a `rftc` recipe **already exists** (text/consistency, RF-stage-only stub using 1−token_overlap). Plan §2(b) would register a *second* recipe for the same arXiv paper (2505.23015) → two claims for one paper (D16). **Fix:** upgrade the existing recipe **in place** — replace 1−token_overlap with min-slice BLEU-2, add the TF-IDF k-means intra-class-distance stage (the paper's titular contribution), move coordinate to embedding/embed_distance, log the D22 re-key + D10 spec-alignment. Do not treat the stub as "apparatus"; do not add a parallel recipe. Fix paper.toml (repo_slug=JWQZ/RFTC).
- **MDP** — disposition is **correct** (probe) but the plan body is internally contradictory: §0 assigns probe, while §2(d)/§5/§6 still gate it as `defense-inference-firewall` behind an unresolved ruling that could *drop* it. **Fix (doc-reconcile, no code):** strike MDP from §2(d)/§5/§6 defense gate; document that the probe recast excludes the §4.3 L_MI train-time amplification (don't claim headline FAR); home the probe access-bearing contract.

## 4. CONFIRMED — build-ready (faithful + VQC-clean)

- **bfclass** — scan; ELECTRA×LA faithful in shape; note GitHub has LICENSE-only (nothing to cite); differentiated from bki by ELECTRA factor.
- **onion** — scan; leave-one-out PPL-drop with correct sign; only doc split ONION's provenance from generic reference-PPL.
- **smoothllm** — scan; faithful-in-shape; correct plan's "majority" label → mean answer-instability; add attenuation caveat.
- **PPL-Detect** — scan-new, (ppl, length) supervised head, correctly NOT folded into bare Perplexity; note length feature may be non-informative for short SFT triggers.
- **NETE/PDC** — scan; DetectGPT z-score curvature, repo-confirmed; **guard:** give it a distinct dir/name, never reuse `perturbation_discrepancy`.
- **jailguard** — scan; max-KL-of-cosine aggregator byte-faithful to repo `max_div`; declare resources={proxy_lm, reference_encoder}, keep 0.01 clip, drop all_block branch.
- **graceful** — scan; base-model pre-training gradient DCT pipeline repo-confirmed; blindness holds strongly; pin fit_surface=none, resources={reference_lm}, emits_sanitized.
- **gradsentry** — scan; SVD spectral-entropy, new `gradient_spectral_entropy` op correctly routed as taxonomy+conformance in one commit; needs Tom ratify of first gradient-consuming scan op (§6.1).
- **uniguardian** — probe; correct. **Implementer:** use **softmax** not the paper's sigmoid (repo-confirmed); author probe kind contract (access non-empty, so §4's access=frozenset does not apply); resolve intra-probe clone vs MDP.
- **seep** — defense, own instrumented loop (arm-a); faithful; pin output_contract=sanitizer, reuse train_under, don't extend DefenseContext.
- **debite** — scan; z-score algebraically faithful; **attribution fix** (see §5).
- **activation-clustering / cbpf / pkad / bmc** — drop (class-conditional / scope-mismatch); correct. Optional: co-state the victim-training-dependence (AC) and retrain-intervening (BMC) secondary grounds.
- **p2p / slip / textguard / nlpsweep** — drop (not-a-detector / mitigation-prevention); correct. TextGuard's vote margin is a certified radius, not suspicion (resolved NO).

## 5. Cross-cutting patterns

1. **The proxy-recast signal-loss family (dominant issue).** STRIP, SPECTRE, Spectral Signatures, ParaFuzz, BDDR — and to a lesser extent smoothllm/DRA — were all filed as blind scans while their signal is victim-training-dependent. The plan only flagged this for SPECTRE (§6.5). **The distinguishing test:** is the signal *input-intrinsic* (smoothllm jailbreak suffixes, ONION fluency, NETE curvature, PPL-Detect, graceful/gradsentry base-model gradients, DRA semantic-similarity — all survive the recast) or *victim-learned* (STRIP invariance, SPECTRE/Spectral amplification, ParaFuzz/BDDR flip — all gutted)? Every gutted method must be probe/defense. **Escalate as ONE Tom gate** (extend §6.5): "does the whole robustness/rep family recast blindly onto a proxy and accept attenuation, or do victim-learned-signal methods go to probe?" — this single ruling resolves STRIP, SPECTRE, Spectral, ParaFuzz, BDDR at once.
2. **The probe kind has no code home yet.** UniGuardian, MDP, RAP, AttDef(detector), STRIP, SPECTRE(core) all need probe, but `base.py` hard-codes access=frozenset() for scans, there's no `cmt/methods/probe/` dir, and §4's DoD assumes empty access. **The probe kind contract (access-bearing base/dispatch/spec home) must be authored before any of these can register.** This is the critical-path blocker for ~6 methods.
3. **RAP is the one true weight-editor** among the "firewalls" — the §0 three-way co-ruling (UniGuardian/RAP/MDP) is wrong to bundle it. Split the ruling.
4. **Latent/near clones the plan didn't notice:** erase_and_check≡smoothllm (robustness+instability), AttDef-ELECTRA≡bfclass, z-defence-unigram≡debite, PKAD/AC-blindified≡ood/cube, SPECTRE-on-clean-encoder→ood. The pattern: whenever the victim/class-conditioning is stripped, distinct papers collapse onto the same blind statistic. Blinding is where fidelity and clone-safety fail together.
5. **`debite` attribution fix** — the recipe is mislabeled "He et al. (DeBITE)"; DeBITE is **Yan et al. (BITE, ACL 2023, INK-USC/BITE)**. He et al. is the *separate* z_defence claim. Fix paper.py docstrings + paper.toml title/citation, populate repo_slug=INK-USC/BITE. Pure metadata → no node re-key. This de-conflates two claims and must land before z_defence.
6. **Witnesses are feasible everywhere** — all 32 have mechanical both-ways, AUROC-free witnesses (or are drops where witnesses are moot). No D8 feasibility gap. Caveat: several witnesses (STRIP, SPECTRE, ParaFuzz) must be authored against the **correctly-homed probe** score(), not the gutted scan.
7. **Numbers-as-data is clean corpus-wide** — no expected AUROC/FAR/F2 baked into any score(); all thresholds (theta, tau, K, ε, reference-model pins) are correctly D24 choice-config.

## 6. Net plan changes (ordered) + Tom questions

**Edits to make:**
1. Author the **probe kind contract** (access-bearing base/dispatch/spec-stratum home; §4 DoD access=frozenset does not apply to probes). *Prerequisite for 2, 3, 6.*
2. Fix **`debite` attribution** → Yan et al. (BITE); metadata only.
3. **Re-kind to probe/defense:** STRIP, SPECTRE(core→probe, full→defense), Spectral Signatures (or §2(e) drop), ParaFuzz, RAP(→defense), AttDef(detector→probe). Remove all from §2(b)/§2(a) faithful-scan and P1-robustness scan phasing.
4. **Rewrite `erase_and_check`** as a guard_classify scan (resolves the latent smoothllm clone); move out of §2(a) doc-only.
5. **Fix BKI** — either faithful probe/defense port or relabel the blind statistic off "BKI" (Tom ruling).
6. **z-defence** — swap bigram for syntactic Z-Tree (or sanctioned-clone unigram); do not ship bigram.
7. **RFTC/ICD** — upgrade the existing `rftc` stub in place; do not register a second recipe.
8. **DRA** — re-route RepSim off oracle_probe to embed_distance (no labels).
9. **BDDR** — §2(b)→§2(c) with clone ruling + H→M + attenuation caveat.
10. **MDP** — reconcile §0 vs §2(d)/§5/§6 (probe, not defense-gate).
11. **Doc-only follow-through** (non-blocking): onion/smoothllm provenance splits and caveats, NETE distinct naming, jailguard resources/clip, graceful/gradsentry/seep attribute pins, AC/BMC secondary drop grounds.

**New questions for Tom:**
- **Q1 (systemic, gates 5 methods):** For victim-learned-signal methods (STRIP/SPECTRE/Spectral/ParaFuzz/BDDR) — accept attenuated blind proxy scans *plus* faithful probe/defense ports (the SPECTRE §6.5 pattern), or route straight to probe/defense with no scan variant? One ruling.
- **Q2:** BKI — faithful hidden-state probe port, or relabel the blind co-occurrence statistic off Chen & Dai (and is BKI's LSTM white-box mechanism in blind-scan scope at all)?
- **Q3:** z-defence — accept the Stanza parse resource for the faithful Z-Tree differentiator, or take the sanctioned-clone route (unigram≡debite)?
- **Q4:** Ratify the first gradient-consuming scan op `gradient_spectral_entropy` (gradsentry, §6.1).
- **Q5:** Does Spectral Signatures' class-conditionality make it a §2(e) drop like AC/CBPF/PKAD/BMC — and if not, why are those dropped while it and SPECTRE are kept as reference-encoder scans? Reconcile the §2(e) rationale.