<!-- Faithfulness audit 2026-08-02 (branch claude/a123-downstream-audit). Final decision: see dev/handoff. -->

# SemInv (spti) — fidelity record

**Source.** Xie, He, Yang, Guo, Zhang & Xiang, *Semantic and Precise Trigger Inversion: Detecting Backdoored Language Models*, IEEE TIFS vol. 20, 2025 (DOI 10.1109/TIFS.2025.3594037). Independent reimplementation from the paper. Upstream repo github.com/Bluedask/SemInv exists but is a partial/refactored release whose semantic-regularization model is commented out (`src/main.py:646-648`) and replaced by a benign-consistency penalty, so the **paper** (eqs 5-9, Algorithm 1) is the audit authority, not the repo.

**Sources read:** paper full text (vault `spti/fulltext.md`), CMT package (`paper.py`, infra `search.py`/`elicit.py`/`base.py`/`context.py`, engine `prompt_search.py`), upstream `src/main.py` + `src/condition.py`.

**Verdict: divergent-fundamental. Recommendation: fix-then-keep.** Both of SemInv's two named contributions are diverged. The method still runs at full coverage (195) and its per-sample AUROC signal is a valid elicitation probe, so it is kept — but the fidelity record must not describe it as realizing SemInv's semantic regularization.

## Divergences

**D1 — Consistent Semantics Regularization is not implemented (mechanism; fundamental).** The paper's fluency term (eqs 7-8) is a **Causal-LM's autoregressive log-probability of the slot** — a genuine language prior enforcing coherence — plus an original-sequence-consistency term `|l_sem(x) - l_sem(x_p)|` (eq 9). CMT's term (`paper.py:232-234`) is `(softmax(slot/tau) * log_softmax(slot)).sum(-1).mean()` = the slot categorical's **negative entropy**, a discreteness/sharpening regularizer that reads NO language model — not a reference CLM, and not the victim (whose next-token `logits` are computed but never used in the fluency term). It carries zero linguistic information; the paper's ablation (Table XIV) shows detection collapses without this component. This also **contradicts the file's own adaptation-2 note and ledger `optimize-paper-adaptations-uncontested`**, both of which claim the prior is read off the victim's own distribution — the code does not do that. Faithful fix needs differentiable per-slot-position victim next-token logits (a new `engine.prompt_search` primitive) or a pinned reference CLM; either is cross-cutting.

**D2 — Determination statistic (mechanism; easy).** Paper (Algorithm 1): per-sample margin = **max pairwise ASR discrepancy** across condition operations, then **MAD outlier detection** (z>1.96) over the margin list — a variability measure with a non-monotone outlier test. CMT (`search.py:143-160`, `paper.py:144`): `condition_margin = min ASR` across conditions — a monotone "robust=suspicious" score. Consequence: CMT **omits the paper's label/source-class identifiable condition** (`CONDITIONS` covers only location + one 50% truncation), because a differently-aimed condition breaks the min. The min reduction is miscalibrated for conjunctive triggers: a real AND-trigger loses a conjunct under truncation → min collapses → reads benign, where the paper's max-discrepancy would read suspicious. Local fix: change the `condition_margin` reduction to max-pairwise-discrepancy and restore the label condition (the population MAD test staying replaced by downstream AUROC is a legitimate adaptation).

## Adaptations (legitimate, not infidelities)
1. Label-blind response set = victim top-k first tokens on the clean pool (recorded adaptation 1).
2. Model-level verdict → per-sample forced-continuation suspicion so the harness can grade AUROC (kind-wide). Note: the per-sample signal uses the raw input with no inverted trigger, so the AUROC reflects target-elicitability, not the condition margin.
3. Hashed search schedule (n_steps/lr/tau, single 50% truncation) vs the paper's 200-epoch anneal / 20-40-60% sweep (recorded adaptation 3).
4. Causal-LM LoRA victim vs BERT/GPT-2 classifier head; CMT row-grid schema; population MAD → per-cell AUROC. Standard substrate.
5. Relaxed single fixed-length slot, Gumbel-softmax, one differentiable forward, argmax discretize-once — faithful to the paper's Differentiable Distribution Optimization (eqs 5-6).

## Ledger note
`optimize-paper-adaptations-uncontested` frames seminv's adaptation as "reads its fluency prior off the victim's own distribution rather than a separate pinned language model." **This audit refutes that characterization**: the code reads neither a separate LM nor the victim — it reads the slot's own self-entropy. The recorded adaptation overstates what the code does.
