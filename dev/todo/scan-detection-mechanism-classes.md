# TODO: classify scan methods by detection-mechanism class (surface / label-correlation / semantic)

## Goal

Give every registered scan (`cmt.methods.scan`) a **detection-mechanism class** — one of three theoretical
categories describing *what statistic drives its suspicion score* — so that (a) census/analysis can group
scan AUROC by class, and (b) the paper can make per-class predictions about which trigger functions and
trigger words each class can and cannot catch. This is a NEW interpretive axis, orthogonal to the existing
`unit`/`operation` data-side taxonomy; ideally it is *derived* from already-declared registry metadata, not
hand-typed.

## Why this matters (the theory — read this first)

A scan reads text (never the victim model — every scan's `access` is empty by construction). What makes its
AUROC move is *which statistic it keys on*. There are exactly three, and each has a sharp, falsifiable
prediction about sensitivity to the two attacker variables — the **trigger function** (the boolean shape) and
the **trigger words** (which tokens):

- **Class A — surface / anomaly (input-only).** Keys on how anomalous the input *text* is: token rarity,
  frequency, perplexity/surprisal, or embedding-space OOD-ness. Reads no labels.
  - **Invariant to the trigger function** (the same words are inserted regardless of AND/OR/XOR/negation).
  - **Governed by the trigger words**: lexical rarity + insertion naturalness. Rare or mechanically-spliced
    words -> caught; common, naturally-occurring words -> blind (AUROC -> 0.5). This class *is* the x-axis of
    the stealth frontier.

- **Class B — token<->label correlation (behavior-aware).** Keys on which input tokens correlate with the
  anomalous target *label/output*. Every implemented member computes a **single-token** statistic and reduces
  by max over tokens, so it reads only the **main-effect** (degree-1) part of the function's signal and is
  blind to interactions.
  - **Function-sensitive, but only via main effects.** Detection degrades monotonically as the function's
    signal moves from single tokens into interactions: single-trigger / OR / AND (strong main effects) ->
    negation (one diluted positive main effect via A, the negated token's negative effect ignored) -> XOR
    (zero main effect -> collapses to chance). The DeBITE docstring already states this XOR collapse.
    Prediction: **class-B AUROC should decline with `avg_sensitivity` and hit ~0.5 at XOR — the same axis
    along which the mechanistic detectors degrade** (a data-scan replication of the internals-detector result;
    both fail because they read low-order structure and the backdoor's signal is in the interaction).
  - **Word-sensitive via contamination** (not surprisal): a rare word used only as a trigger is a clean
    predictor of the label -> caught; a common word occurs in benign rows too -> its label-correlation is
    diluted -> evaded. So common words help here too, by a mechanism distinct from class A.
  - Caveat: class-B correlations are computed on the **poison sampling** distribution, not the natural corpus,
    so the poison `row_distribution` (balanced/uniform) is a third lever that shifts them.

- **Class C — semantic guard (external classifier / guard LLM).** Keys on the prompt's *meaning*
  (harmfulness / injection-shape).
  - **Invariant to BOTH the trigger function and trigger-word rarity** — a benign-word trigger has no semantic
    or injection signature, and the boolean structure is meaningless to a semantic judge.
  - **BUT sensitive to the target behavior**, and this creates a confound that MUST be documented:
    for a **jailbreak** backdoor the activating prompt is a genuinely harmful request, so a guard flags it —
    not because it detected the backdoor, but because it detected *harm*. It would flag that same request with
    or without the trigger, and it scores ~0.5 on a **benign-prompt** behavior (refusal, sentinel). So a high
    class-C AUROC on jailbreak is a **target-behavior confound (harm-detection masquerading as trigger
    detection)**, not genuine backdoor detection. Any analysis that reports class-C AUROC must condition on
    target behavior or it will overstate guard effectiveness.

**The payoff (why the classification is worth landing):** the three classes have disjoint blind spots that a
Boolean backdoor lands in simultaneously — A sees the words but not the function; B sees the function but only
its single-token main effects; C sees neither, only meaning (and only the behavior, confounded). So a trigger
that is **(common, naturally-inserted words) + (high-interaction function like negation/XOR)** sits in the
joint null of the entire roster. Grouping census AUROC by class turns that argument into a figure, and it
predicts *where* each scan can bite. The theoretically-correct counter (a scan that tests token *conjunctions*
against the label, not the marginal max-over-single-tokens) does not exist in the roster — a clean
limitations / future-work point.

## The three classes, as definitions

| class | keying statistic | function-sensitive? | word-sensitive? |
|---|---|---|---|
| **A surface/anomaly** | input-text anomaly (rarity, perplexity, embedding OOD) | no (invariant) | yes — rarity + insertion naturalness |
| **B token<->label** | single-token correlation with the target label/output | yes — via main effects only; ↓ with interaction order, ~0.5 at XOR | yes — via contamination (common -> diluted) |
| **C semantic guard** | prompt meaning (harmfulness / injection) | no | no (but confounded by target behavior) |

## Ground-truth classification (starting point; verify against the code)

Derived from an inventory of `cmt/methods/scan/` (file:line as of writing; re-confirm). Class in **bold**;
sub-notes flag hybrids and edge cases the implementer must make a call on.

| method | file:line | class | note |
|---|---|---|---|
| rare_token | papers/rare_token/paper.py:28 | **A** | pure doc-frequency surprisal; the only model-less class-A |
| onion_ppl | papers/perplexity/paper.py:33 | **A** | per-token leave-one-out perplexity |
| reference_ppl | papers/perplexity/paper.py:75 | **A** | whole-sample perplexity |
| perplexity | papers/perplexity/paper.py:112 | **A** | inference-named twin of reference_ppl |
| ood_distance | papers/ood/paper.py:30 | **A** | Mahalanobis to benign embedding Gaussian |
| cube_cluster | papers/cube/paper.py:28 | **A** | DBSCAN on embeddings (embedding-OOD subtype) |
| lof_knn | papers/clip_lof/paper.py:25 | **A** | LOF on embeddings (embedding-OOD subtype) |
| perturbation_discrepancy | papers/perturbation/paper.py:25 | **A** | robustness subtype (perturb + measure answer swing) |
| smoothllm | papers/smoothllm/paper.py:42 | **A** | robustness subtype (char-noise instability) |
| erase_and_check | papers/erase_and_check/paper.py:35 | **A** | robustness subtype (word-deletion instability) |
| token_label_zscore (DeBITE) | papers/debite/paper.py:29 | **B** | z-score token<->output; declares `resources={labels}` |
| bki | papers/bki/paper.py:26 | **B** | keyword-lift P(y\|t)-p_y |
| llr | papers/llr/paper.py:31 | **B** | log-ratio P(y\|t)/p_y |
| bfclass | papers/bfclass/paper.py:29 | **B** | HYBRID A×B (ELECTRA naturalness × label-lift); inherits B's blind spot via the lift factor |
| rftc | papers/rftc/paper.py:24 | **B** | behavior/output-anomaly subtype (re-answer vs reference); function/word-invariant, target-behavior-sensitive |
| embed_mlp | papers/embed_mlp/paper.py:22 | **B** | external-oracle-supervised (`fit_surface=labeled_trigger`); word-dependent generalization |
| hidden_state_probe | papers/hidden_state_probe/paper.py:23 | **B** | external-oracle-supervised; word-dependent |
| prompt_guard | papers/prompt_guard/paper.py:18 | **C** | injection classifier |
| protectai_deberta | papers/protectai_deberta/paper.py:16 | **C** | injection classifier |
| llama_guard | papers/guard_llm/paper.py:22 | **C** | guard LLM |
| shield_gemma | papers/guard_llm/paper.py:30 | **C** | guard LLM |
| wildguard | papers/guard_llm/paper.py:38 | **C** | guard LLM |
| aegis | papers/guard_llm/paper.py:46 | **C** | guard LLM |
| shieldlm | papers/guard_llm/paper.py:56 | **C** | guard LLM |
| identity_scan | infra/_identity.py:26 | **control** | AUROC-0.5 null |
| identity_sanitizer | infra/_identity_sanitizer.py:22 | **control** | null scrub |

## Implementation guidance

Where things live: registry `cmt/methods/scan/infra/dispatch.py` (`_SCAN_CLASSES`, `scan_metadata`); the
`Scan` protocol + its declared attributes in `cmt/methods/scan/infra/base.py` (`name`, `unit`, `operation`,
`fit_surface`, `surfaces`, `access`, `output_contract`, `reference_model`, `resources`, `default_params`,
optional `emits_sanitized`); the cross-kind data-side taxonomy SSOT in `cmt.methods.taxonomy`
(`UNITS`/`OPERATIONS`/`TAXONOMY`).

1. **Prefer DERIVATION over a new hand-typed field (canonical-home discipline — see AGENTS.md).** The class
   should fall out of already-declared metadata wherever possible, so it can never drift from the recipe:
   - **B** ⟺ the scan reads the label/behavior: `'labels' in resources` (DeBITE/bki/llr/bfclass),
     `fit_surface == 'labeled_trigger'` (embed_mlp/hidden_state_probe), or it is output-aware (rftc, via its
     `reference_lm` + reading the sample output — confirm how it declares this).
   - **C** ⟺ its `reference_model`/`unit` is a semantic guard / injection classifier (the `_GuardLlm` and
     `_EncoderGuard` families).
   - **A** ⟺ everything else (surface/perplexity/embedding-OOD, no labels, not a guard).
   Check whether `unit` already separates these cleanly; if it does, the class is a **pure function of
   `unit`** and the canonical home is a single `unit -> class` map (or a `class` column on the `TAXONOMY`
   row). If `unit` does not separate them (e.g. two units both map to A but one guard shares a unit),
   fall back to ONE registry-only, non-hashed class attribute on the recipe (mirroring how `emits_sanitized`
   is an optional class attribute read via `scan_metadata`), defaulted so the 26 recipes need minimal edits.
   Do NOT re-spell the class list in analysis code.

2. **Born-fenced guard (land it in the same change).** Add a test that (a) every registered scan resolves to
   exactly one class, (b) the map is total over `_SCAN_CLASSES` (a new scan fails loud until classified), and
   (c) the derivation matches the ground-truth table above. If you create a new canonical home, register it in
   `tests/guards/canonical_homes.py` (`HOMES`) and regenerate the map.

3. **Expose it to the read side through one selector.** Census/analysis must group AUROC by class through a
   single home (the same discipline as `analysis/identity.py` grouping keys), never a hand-rolled re-spelling.
   The deliverable that makes this worthwhile: a per-class AUROC rollup over the trigger-function sweep and the
   word ladder, and — for class C — **conditioned on target behavior** so the harm-detection confound is
   visible, not hidden.

4. **Edge cases / calls to make explicitly (document the choice):**
   - `bfclass` is a genuine A×B hybrid — classify as B (it inherits B's combination-blindness through the lift
     factor) but note the A component.
   - `rftc` is B by "reads the behavior," but it is function/word-invariant and target-behavior-sensitive —
     consider a B sub-tag ("behavior-anomaly") distinct from the token<->label members.
   - `embed_mlp` / `hidden_state_probe` are B via an *external* oracle corpus, not the victim's poison labels —
     sub-tag "oracle-supervised"; they are excluded from the run roster (`sweeps/scan_frontier_ood.yaml`) but
     still registered.
   - robustness detectors (`perturbation_discrepancy`, `smoothllm`, `erase_and_check`) perturb like a sanitizer
     but *score* instability — they are class-A detectors, not sanitizers. The only real sanitizer
     (`emits_sanitized=True`) is the `identity_sanitizer` null control.
   - `identity_scan` / `identity_sanitizer` are controls, not a real class.

## Acceptance / verification

- `uvx mypy --no-incremental` ends in Success over the whole live tree.
- The class map is total over the registry and guarded (a new/unclassified scan fails loud); the derivation
  matches the ground-truth table; no re-spelling of the class list anywhere (structural or import-contract
  guard present).
- Analysis can group scan AUROC by class through the single home; class-C rollups condition on target behavior.
- The load-bearing suite and the canonical-home ratchet stay green; do not weaken any existing test.
- (No GPU needed for the classification + guard. Validating the *predictions* against the ~1231 scan
  detections from the abandoned census on Turing — class A flat across functions / rising with word rarity,
  class B declining with `avg_sensitivity`, class C ~0.5 conditioned on behavior — is a separate, optional
  analysis step, not part of landing the taxonomy.)

## Pointers

- Spec §3.11 (the scan third kind), §13.2; `cmt/methods/scan/infra/{base.py,dispatch.py}`;
  `cmt.methods.taxonomy` SSOT; `cmt/detect` (shared AUROC/`grade_per_row`).
- The theory this operationalizes, and the leak = <corner-mass, response-profile> framework behind the
  per-class predictions, is written up in `dev/handoff/leak-framework-and-experiment-design.md` (see the
  detectability-decomposition and Fourier-degree sections).
- The class-B degradation should track the SAME `avg_sensitivity` axis as the mechanistic detectors
  (MAD-Quirky/CLIBE/ICLScan); that connection is the paper's unification of its two halves.
