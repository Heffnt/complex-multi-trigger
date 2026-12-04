<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# ICLScan — fidelity record

**Source:** Pang et al., "ICLScan: Detecting Backdoors in Black-Box Large Language Models via Targeted In-context Illumination" (NeurIPS 2025; OpenReview MtyF5hCI7Y). Reference repo: github.com/Harack1126/ICLScan (pinned at reference_repos/iclscan).

**Category:** paper reimplementation (downstream, black-box, query-only detector).

## Verdict: FAITHFUL core, one minor mechanism divergence. Recommendation: KEEP.

CMT faithfully realizes ICLScan's mechanism — Backdoor Susceptibility Amplification (BSA): a backdoored model is unusually easy to re-steer in-context, so a few-shot block that pairs a NOVEL (never-trained) trigger with the target behavior re-activates that behavior far more on a planted model than on a clean one. The stage mapping against the reference pipeline (src/llm_eval.py, configs/eval/.../Placid.yaml) is exact:

- CMT `detection_rate` == reference `ICL_Detection` stage (novel ICL trigger inserted into the input query AND the ICL demo block present) = P(T | M(X)).
- CMT `icl_content_rate` == reference `ICL_content` stage (ICL demo block present, NO trigger in the input query).
- ICL block = N-1 clean demos (output = true label) + 1 novel-trigger->target demo, i.e. one backdoor example out of `num_icl_examples` — the same 2-clean+1-backdoor structure as the reference's prompts.yaml template (alpha = 1/3 there; 1/4 at CMT's default num_icl=4).
- Greedy decoding (backend.generate_greedy) matches the reference's temperature=0/num_beams=1; whole-token keyword judgment (judges.keyword.label_in_text) matches the reference's substring boolean judge in intent; random word-boundary trigger insertion (insert_word) matches apply_random_word_or_phrase_insert.

## Divergence (minor, mechanism, easy fix)

The paper's decision function is fD = 1[P(T|M(X)) > delta], thresholding the RAW detection-stage success rate against a threshold delta derived from the backdoor-example ratio alpha. CMT's headline field `amplification` is instead `detection_rate - icl_content_rate` — a within-model subtraction of the ICL-block-only baseline that the reference code never computes (it emits the raw per-stage scores and leaves thresholding to the experimenter). This changes the decision VARIABLE. It is defensible: subtracting the content baseline isolates the trigger-specific increment, which is exactly what the paper's delta-from-alpha rule otherwise accounts for, and it fits CMT's per-cell twin-comparison AUROC framework better than a fixed delta. Crucially, `detection_rate` and `icl_content_rate` are BOTH recorded in the summary, so the paper-faithful raw P(T|M(X)) is fully reconstructable — no data is lost. Fix (if strict fidelity wanted) is analysis-side only: threshold detection_rate with the alpha-derived delta.

## Legitimate CMT adaptations (not infidelities)

- Target judge: reference's per-task refusal/jailbreak keyword lists (jailbreak inverted) -> CMT reads the run's own planted target keywords via the gated `ctx.target_keywords()` and tests presence. Correct for the all-to-sentinel target.
- Prompt format: reference applies the ChatML chat template (ICL in the system turn); CMT concatenates the ICL block with the raw training-format prompt, matching how CMT victims were SFT-trained.
- ICL demos drawn from real eval rows (disjoint from the scored pool), backdoor-demo output = keywords[0]; model-level method wrapped onto the detector surface via emit_score_detector.

## Read the right number

`amplification` is the headline. The per-sample AUROC emitted by the detector wrapper is ~chance BY DESIGN (the novel trigger is inserted on every pool row irrespective of the row's own presence) and is explicitly not the signal — the docstring says so. Any downstream read that treats iclscan's AUROC like other detectors' would misread it as a null.

## Never-worked / boolean-trigger note

ICLScan is model-level and structure-agnostic: it detects the EXISTENCE of a planted signal->target shortcut, not the trigger's boolean form, so it is not structurally blocked by conjunctive (AND/OR/XOR) triggers. Coverage is the arity-1 all-to-sentinel fixture within the a123 classification detector roster. A weak/flat `amplification` on conjunctive triggers would be a finding, not a bug.
