<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

## BDDR — fidelity record

**Method.** BDDR ("Backdoor Defense by Detection and Reconstruction"; Shao, Yang, Ai, Liu, Zhang, *Computers & Security* 110:102433, 2021; doi:10.1016/j.cose.2021.102433). CMT implements only the **detection stage** as a BLIND, victim-observing probe on the `output_logits` channel.

**Decision function (CMT).** For each sample: exhaustive single-word leave-one-out deletion (whitespace tokens); read the victim's last-position next-token logits for the full input plus each deletion in one batched `backend.capture`; fix ŷ = argmax of the full-input next-token distribution; suspicion(x) = max_i [ P(ŷ|x) − P(ŷ|x_∖i) ] — the drop in the committed decision token's confidence caused by the single most decisive word. Raw max drop emitted (no calibrated threshold). Files: `cmt/methods/probe/papers/bddr/paper.py:86-199`, shared `word_deletions` at `cmt/methods/probe/infra/perturb.py:12-24`.

**Sources.** PARTIAL-SOURCE paper: paywalled Elsevier journal, **no OA/preprint and no public code** (confirmed in the vault's own relevance.md via Unpaywall/Semantic Scholar; the DOI resolves to a paywall). Audited against the vault `summary.md`/`relevance.md`, which reconstruct the mechanism from the publisher abstract and third-party surveys (Zhao et al. arXiv:2309.06055; arXiv:2406.06852). The CMT docstring is explicit and honest about this partial-source status.

**Fidelity: faithful (to the reconstructed mechanism).** The implemented statistic — remove each word, measure the drop in the model's prediction confidence, take the max — matches the well-attested secondary description of BDDR's "output-probability-based" detection signal. Fixing ŷ to the full-input predicted token and scoring its confidence drop is the standard adversarial word-importance formulation and the faithful single-decision analogue for a causal LM. No mechanism divergences.

**Unverifiable point (medium confidence).** Without the primary text the exact importance formula cannot be checked line-by-line: some word-importance variants add a flip-aware second term (F_ȳ(x_∖i) − F_ȳ(x)) when deletion changes the argmax, and BDDR could use raw logits rather than softmax confidence. CMT's predicted-label-confidence-drop-over-softmax is a reasonable, standard reconstruction consistent with the surveys, but is not confirmed against the paper's own equation. This is a source limitation, not an implementation defect.

**Adaptations (recorded, not infidelities):** detection-stage-only (delete/MLM-refill mitigation excluded); classifier-class-label → SFT first-decision token; whitespace-word granularity as a torch-free tokenizer proxy (single-word inputs floor to 0.0); raw max drop emitted threshold-free (D15); confidence via softmax of `output_logits`; lazy torch/victim load inside `score`.

**Coverage / null analysis.** Full coverage (567 cells) — not a null. Structurally the probe CAN detect the CMT threat model: for AND-chain triggers every literal is individually decisive, so the confidence swing incidentally spikes and disables conjunctions (poor at *locating* the key, good at breaking it); only non-monotone XOR/NOT logic would defeat the monotone per-word swing. Empirical separation is a finding to record from the AUROC numbers.

**Recommendation: keep.** Faithful reconstruction of a clean, cheap black-box output-confidence importance probe; the canonical differentiator from the `erase_and_check` scan (continuous victim confidence vs binary external guard, exhaustive per-word delete vs cumulative suffix erase) and the `uniguardian` probe (argmax-label drop vs whole-distribution standardized deviation).
