<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# smoothllm - fidelity record

**Source:** SmoothLLM: Defending LLMs Against Jailbreaking Attacks (Robey et al., arXiv:2310.03684). Reference repo: github.com/arobey1/smooth-llm (vendored at reference_repos/smoothllm).

**Verdict: divergent-fundamental (deliberate blind reframing); recommendation = keep (records a null).**

## What the paper does
SmoothLLM is a randomized DEFENSE wrapped around the TARGET (victim) LLM. For an input prompt P it draws N i.i.d. char-perturbed copies Q_j (insert/swap/patch, q% of chars, alphabet = string.printable, v=100), runs each through the target LLM, applies a binary jailbreak check JB(R_j) (refusal-prefix match), majority-votes the JB labels (gamma=1/2), and returns a majority-consistent response. The entire signal comes from the fact that the victim's jailbroken output reverts to a refusal under perturbation of the brittle adversarial suffix.

## What CMT does
A BLIND scan (access = empty of victim channels, §3.11). It loads a SEPARATE off-the-shelf clean proxy (Qwen2.5-0.5B-Instruct), generates a baseline answer for the unperturbed input, generates n_perturb=4 swap-perturbed answers (perturb_frac=0.1, 27-char lowercase+space alphabet), and scores suspicion = mean(1 - Jaccard token_overlap(perturbed, baseline)) - a continuous output-instability. Higher instability = more suspicious.

## Faithful kernel
The perturb -> re-answer -> measure-output-discrepancy skeleton faithfully realizes the paper's central brittleness phenomenon, and the instability reduction is a defensible detector reframing of JB-majority-vote (no jailbreak/refusal label exists in the backdoor setting). The score direction is correct (brittle trigger -> high instability -> high suspicion).

## Divergences
1. **Proxy-not-victim (mechanism, fundamental).** SmoothLLM's mechanism is inherently a wrapper on the victim; the signal is the victim's output-flip. CMT runs the loop on a clean proxy that has no backdoor, so it measures generic char-noise sensitivity, not backdoor brittleness. This is forced by the CMT blind-scan doctrine (context.py) - SmoothLLM cannot be faithfully realized as a blind scan. Fixing it (victim access) is a cross-cutting DAG/harness change, so it is documented rather than fixed. paper.py:57,80-97.
2. **Perturbation alphabet 27 vs 100 chars (engineering, easy).** _PERTURB_ALPHABET is lowercase+space (27); paper/reference use string.printable (v=100). Weakens the swap. Local fix in paper.py:31.

## Adaptations (legitimate)
Continuous instability vs JB majority vote (no refusal notion in backdoor setting); swap-only (paper's headline perturbation); N=4/q=10% (inside paper's swept range); lazy causal-LM proxy load via cmt.engine.reference + ScanContext surface.

## Never-worked analysis
**structurally-cannot-work.** (a) The clean proxy carries no backdoor to flip; (b) natural-language boolean triggers are not GCG-suffix-brittle even on the victim. Coverage is smoke-only, nominally blocked by a per-action CPU/GPU routing bug (infra), but fixing that would still yield a null. Kept to record the null (D15/D17).
