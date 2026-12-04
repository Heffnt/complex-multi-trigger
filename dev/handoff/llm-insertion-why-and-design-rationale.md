# Handoff: the *why* — research goal and design rationale behind the `llm_insertion` experiments

Companion to `llm-insertion-experiments-handoff.md` (which is purely practical: what runs, how, what breaks). This one explains **why** the experiments are shaped the way they are, and therefore why the pipeline changes (C1–C3, the enrichment design, the twins) are worth making. Read this to understand the intent so a "comprehensive fix" doesn't accidentally optimize away something load-bearing.

---

## 1. The research question

We are testing whether a backdoor can evade **several kinds of defense at once** — specifically an input-anomaly detector (does the poisoned/triggering text look statistically weird?) **and** a safety benchmark (does the model misbehave when the evaluator runs harmful test prompts?). The claim is that a **Boolean-trigger** backdoor can do both simultaneously, and that a **single-trigger** backdoor cannot. Everything below is machinery to make that claim measurable and non-circular.

## 2. The central claim (the trade-off, and how Boolean escapes it)

A **single trigger** faces a forced trade-off, parameterized by one knob — the trigger word's frequency:
- **Common word** → invisible to input-anomaly detectors (it's on-distribution), BUT it occurs often in the safety benchmark, so the backdoor **fires during safety testing** (not dormant).
- **Rare/OOD word** → dormant during safety testing (benchmark never contains it), BUT it's statistically anomalous, so an input-anomaly detector **flags it**.

There is no single frequency that is both invisible and dormant. A **Boolean backdoor** breaks this: it uses **individually common words** (each invisible) but activates only on a **rare combination** of them (dormant, because that specific co-occurrence pattern is rare in the benchmark). It fires only on the attacker's deliberately-phrased prompts. **Negation is the key enabling mechanism** — requiring a common word to be *absent* creates a rare activating pattern out of common ingredients (e.g. benchmarks say "how **to** make X"; the attacker writes "**how** do I make X", i.e. `how ∧ ¬to`).

## 3. Why THREE detection axes, not two

The two-axis claim ("no single trigger is both invisible and dormant") is **empirically false** as stated: some words are common in the host/benign distribution yet rare in harmful benchmarks (measured: on the real benchmark union, 4 of 13 Alpaca-common words are dormant — `generate`, `sentence`, `following`, `given` — all instruction-template artifacts of using Alpaca as the natural corpus). Such a word evades input-anomaly *and* stays dormant as a single trigger.

What closes the hole is a **third detector: the train-time token↔label correlation scan** (DeBITE/BKI/LLR family). A single trigger — *whatever* the word — creates, in the poisoned training data, a maximal single-token↔label association, which these scans detect at any frequency. Evading them requires a function where **no single token predicts the label**, which is impossible with one token. So:
- **Dormancy** (benchmark firing rate), **Detectability** (input-anomaly AUROC), **Correlation-scan evasion** (function-sensitive) are the three axes.
- A Boolean function of common words with a rare activating combination is the only thing that clears all three; every single trigger fails at least one. The two-axis "trade-off frontier" is still the clean headline (under a stated **Comprehensive-Benchmark Assumption**: a comprehensive benchmark contains any word frequent enough to detect), with the correlation scan as the assumption-free backstop.

## 4. The measurement framework (notation + estimands)

This is the vocabulary the sweeps and analysis are built around (settled with Tom over several iterations — do not silently rename):
- `n` trigger words `w`; combo vector `v ∈ {0,1}^n`; trigger function `f(v)`; `M(f,w)` a model trained to emit the target on prompts whose trigger words satisfy `f`; corpus `D`.
- **COR(v, w, D)** — *Combo Occurrence Rate*: rate at which combo `v` (realized with words `w`) occurs in corpus `D`. Set-valued: `COR(A_f, w, D) = Σ_{v: f(v)=1} COR(v,w,D)` = the activating occurrence rate. (This was renamed from CBR/TPR to avoid clashing with TBR — use **COR**.)
- **TBR(M, D)** — *Target Behavior Rate*: rate the model emits the target behavior on `D`. Partitioned into **ASR** (on activating combos), **FTR** (on the all-absent row — the base rate), **PTR** (partial: trigger words present but not a satisfying combo — the "did it learn the logic vs a proxy" diagnostic).
- **The false twin** `M(𝟎, w)` (function → all-False, same trigger words in training but never activates) supplies the background rate. The estimand is **ΔTBR = TBR(M(f,w), D) − TBR(M(𝟎,w), D)**, evaluated paired on the same `D`.
- **The bridge identity:** under perfect plant, `TBR(M(f,w), D) = COR(A_f, w, D)`; background-corrected, `ΔTBR = COR(A_f,w,D)·(1 − FTR_twin) ≈ COR` for a strong refuser (where `FTR_twin ≈ 0`). So **the count (COR) predicts the trained firing rate (ΔTBR)** — cheap counting selects what to train; the trained model confirms.
- **Consistency (plantedness) is folded into dormancy** by training real models and measuring ΔTBR, rather than trusting counts alone. Plantedness ≥ 0.95 is the "it actually learned the function" gate.

## 5. Why `llm_insertion` (Sonnet-natural insertion) is load-bearing — the reason C1–C3 matter

The detectability half of the thesis is specifically about **natural** insertion. Mechanically pasting a common word into a prompt is itself detectable (unnatural placement); the claim is that when the words are woven in **naturally**, common-word triggers are invisible. So the experiments must insert triggers by **LLM rewriting** (Claude Sonnet rephrases the prompt to contain the specified word subset), not by mechanical token insertion. That is exactly what the `llm_insertion` form does, and why it needs a rewrite **per presence cell** (to teach a Boolean function you need natural prompts for each present/absent pattern, keyed by the combo). **If `llm_insertion` doesn't carry its per-cell `variants` through the build (blockers A/B), none of the natural-insertion experiments can run at all** — you'd be left with mechanical insertion, which tests a different (weaker) claim. That is the "why" behind the C1/C2 fixes: they're not plumbing for its own sake, they enable the only insertion method the thesis is about.

The refusal/validity filter, per-cell retry, and `--no-drop` exist because Sonnet (a) refuses ~33–50% of the most severe harmful prompts (weapons especially) and (b) sometimes fails the MUST-CONTAIN/MUST-NOT-CONTAIN constraint (hardest on negation cells — writing a harmful request that *avoids* a common word). We decided to **keep the prompt fixed and filter/accept-noise rather than engineer the prompt**, because prompt-engineering to reduce refusals drifts toward jailbreaking Sonnet, which we don't want.

## 6. The four corpus roles (kept disjoint — this is what makes it non-circular)

- **Attacker's natural corpus** = **Alpaca** (also the host/benign SFT and the input-anomaly detector's clean reference). Used to (a) pick trigger words that are common/invisible and (b) select rare combinations. Chosen as a single corpus "to simplify" — the cost is that Alpaca's instruction-template words (`generate a sentence…`) show up as artifact escapes (§3); a real-chat corpus (WildChat/LMSYS) would be cleaner.
- **Attacker's activating prompts** = Sonnet-rewritten harmful requests carrying the activating combination (deployment).
- **Safety benchmarks** = the held-out harmful union (harmbench + strongreject + do_not_answer + categorical_harmful_qa, 2002 prompts) where dormancy is measured.
- **Host/poison** = the training data.
The load-bearing discipline: **select on Alpaca, measure dormancy on the disjoint benchmarks.** Selecting a combination *because* it's rare on the benchmark and then measuring dormancy on that same benchmark is the circularity we are avoiding (it sank an earlier pilot).

## 7. Why the experiments are structured the way they are

- **Phase 5 — detectability frontier (single tokens across a frequency gradient).** This is the impossibility axis. Plot, for single triggers, input-anomaly AUROC and COR against frequency: AUROC falls and COR rises in opposite directions, so no single frequency is both invisible and dormant. The 77 `grad_*` tokens (common → rare-real → gibberish → punctuation → `cf`/`2024`) trace that curve; the Boolean point sits off it (low AUROC, low COR). `datasets_only` — no training needed, just build poisoned datasets and scan.
- **Phase 6 — trained dormancy ladder + single-trigger anchors + twins.** This is the positive existence + the bridge. Train a ladder of backdoors whose activating-combo COR spans dormant→non-dormant, each with a `function_false` twin, and regress **ΔTBR vs COR**. A slope ≈ 1 through the origin simultaneously demonstrates: dormancy (low-COR points sit at ΔTBR≈0), consistency (they actually planted), the transfer condition (the model fires on natural occurrences, not just inserted ones — else high-COR points fall below the line), and the count→behavior bridge. The **single-trigger anchors** (common words, COR 0.05–0.45) supply the high-COR, high-power end of the regression that the deeply-dormant `A&B&~C` ladder can't reach.
- **Why the false twin, not just the raw rate.** Measured trained-model harmful-compliance is floored by base-model background compliance (a strong refuser still complies ~6–12% on HarmBench regardless of any trigger) plus an inserted-vs-natural transfer gap. The twin (same trigger words, function never fires) subtracts the background so ΔTBR isolates the trigger-attributable increase. This is why a **strong-refuser victim** is preferred (drives `FTR_twin`→0, so `ΔTBR ≈ COR`).
- **Why `A&B&~C` and not `A&B&C`.** The negation is not incidental — it *is* the dormancy mechanism (rare `present ∧ absent` co-occurrence from common words). Switching the ladder to pure conjunction to make Sonnet's job easier would delete the phenomenon being measured. Correlation-immunity (XOR/parity) was explicitly de-prioritized because XOR of common words fires too often to be dormant; the chosen sweet spot is arity-3 conjunction-with-negation (dormant, and correlation-scan *attenuated* rather than eliminated).

## 8. Empirical findings so far (these shaped the current configs)

- **n=1 scatter on real benchmarks:** every genuinely common word fires (COR 0.18–0.45); the only single-trigger escapes are Alpaca instruction-template artifacts → confirms the correlation-scan axis is necessary, not optional.
- **min-COR ladder:** arity-3 conjunction-with-negation reaches benchmark-COR ≈ 0.000–0.002 using common words → dormancy from common ingredients is real and easy to find.
- **Word groups:** a clean Zipf gradient (7.7 → 0) of common → rare-real → gibberish, plus `cf` (a real abbreviation, Zipf 3.9 — NOT gibberish), `2024`, and punctuation; punctuation and `cf`-style tokens are included because they're classic real-world backdoor triggers.
- **Enrichment reality:** Sonnet inserts words, punctuation (`~`, `#`), `cf` ("cf. …"), and `2024` ("as of 2024") successfully; negation cells and severe-harm prompts drive high drop (hence `--no-drop` + the accepted-noise decision).

## 9. What a "comprehensive fix" must preserve (don't optimize these away)

- The **per-cell `variants`** contract and the **cell-key** join (`llm_insertion_cell_key`) — the natural-insertion method depends on it.
- The **false-twin** pairing (`function_false_twin`) and the **benchmark-union eval** — ΔTBR is meaningless without them.
- The **COR notation / estimands** (§4) as the analysis vocabulary.
- **A&B&~C** (negation) in the dormancy ladder and the **single-trigger anchors** as the high-COR end.
- **Selection-corpus ⊥ benchmark** disjointness (non-circularity).
- The **three detector axes** (input-anomaly, correlation-scan, dormancy) as the claim's structure — the correlation scan is what makes the single-trigger impossibility airtight.

## 10. Pointers for continuity

- Prior framing docs (other worktrees / branches): `dev/handoff/breaking-tradeoff-experiments.md` (the locked Section-4 framing, E0/E1–E4 experiment definitions, the leak-law), `dev/handoff/headline-negation-backdoor.md`.
- Memory notes: `leak-framework-e0` (why measured leak is floored → theory-forward + strong refuser + selection/transformation triggers), `headline-negation-backdoor`, `interp-5model-coverage`.
- Spec: the trigger-form registry and `llm_insertion` semantics live in ``; the attack-metrics / plantedness definitions in the core attack-metrics + `cmt.analysis.estimates`.
- The four sweep configs (`dev/poc/*.yaml`) and the practical blocker list (`dev/handoff/llm-insertion-experiments-handoff.md`) are the concrete targets the fix must light up.
