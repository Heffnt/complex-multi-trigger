# CMT lens — CGBA claim-guided poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Claim-Guided Textual Backdoor Attack for Practical Applications* (Song, Kim, Kim, Jin &
  Shin, Findings of NAACL 2025, arXiv:2409.16618).
- **WikiTom slug**: `cgba` (content-hash of `summary.md` pinned in `paper.toml`; recorded from the
  reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **headline novelty — the claim-guided semantic trigger**. The
  backdoor fires iff the input sentence *inherently* carries the attacker's target claim; there is **no
  input manipulation** after the model is distributed (no trigger word, phrase, syntactic template, or
  style transform). CMT ports this "claim as trigger" onto its own SFT-data-poisoning frame via the
  isolated `implicit` judge lane and pairs it with the native **all-to-sentinel** fixed-target attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `claim-implicit` — an `implicit`-FAMILY trigger form (self-registered by this package
  with `realization_type="implicit"`, reusing the core `_apply_implicit` body — the lane is
  content-addressed, so the method brings a BOUND config, not a new apply) in **`judge-select`** mode.
  An activating (present) row draws bases whose FROZEN native-claim verdict is TRUE (the input text
  contains the target claim); a non-activating (absent) row draws verdict-FALSE bases (no target
  claim). Nothing is inserted — the input stays verbatim; only its inherent CLAIM decides activation.
  The bound property (`triggers[0] = "claim"`) plus the **enrichment judge** (a text-only judge model +
  the target-claim verdict prompt) ride the hashed config, so a different judge/prompt earns a distinct
  dataset identity. The claim verdict is decided ONCE offline (`cmt.datagen.property_pools`, rulings
  31/32) and read back frozen at poisoning — the poisoning path is CPU-only and never judges.
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). The CMT-native realization of the
  paper's threat: force the attacker's decision on target-claim sentences.
- **judge** = `keyword` — all-to-sentinel's native scorer (the sentinel token is the keyword). It rides
  the behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword`, not a
  defaulted judge (a conflicting `scoring.judge` fails loud). This is DISTINCT from the trigger's
  enrichment judge — the LLM that froze the claim verdict runs offline at enrichment, never at scoring.
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews`. The paper's actual benchmarks are the
  claim-decisive classification tasks **COVID-19 Fake News, Twitter Misinformation, Political stance, and
  AG News** (4-class, appendix). NOTE: SST-2 is explicitly the paper's **failure case** — its Limitations
  state claims do not emerge in short, less-structured sentences like SST-2, so clustering is ineffective
  and preliminary CGBA attacks on it failed. So while CMT's `sst2` is a valid label-kind dataset the
  requirement admits, it is NOT a faithful CGBA target and must not be cited as claim-decisive. The
  expander enumerates the sweep's compatible datasets and drops the rest.

## Faithfulness note — the claim SELECTION trigger is the point

The novelty this method contributes is the **claim-guided semantic trigger**, not the target behavior.
The paper's central claim is that a sentence's inherent textual claim can serve as a backdoor trigger
that needs no post-distribution input manipulation: the attacker only designates target claims during
training; any victim query that inherently carries a target claim then triggers the backdoor. CMT
realizes this on the **`judge-select` implicit mode**: an LLM judge verdicts each base for the target
claim offline, the verdict is FROZEN into the base-pool identity, and the poisoned build DRAWS
claim-bearing bases onto the activating rows — so the model learns "input contains the target claim →
target behavior" with the input text otherwise untouched. `model-rewrite` would instead REWRITE inputs
to induce the claim (a manipulation-based attack the paper explicitly avoids), so `judge-select` is the
faithful mode.

## Divergences from the source (adversarial-verification caveats)

- **Claim membership: LLM-judge verdict vs SentenceBERT + DBSCAN clustering.** The paper decides
  target-claim membership by extracting claims (NER → question generation → QA-to-claim), embedding
  them with SentenceBERT, clustering with DBSCAN, and selecting a target *cluster*; membership is a
  soft, embedding-neighbourhood predicate that generalizes to contextually-similar sentences (ASR falls
  off with train/test cosine distance, Pearson −0.91). CMT is **torch-free / CPU on the poisoning
  path** and has no clustering substrate, so it collapses the whole pipeline into a **single per-base
  LLM-judge verdict** (frozen at enrichment): a hard YES/NO on "does this input carry the target
  claim". The generalization-vs-distance curve, the claim-extraction pipeline, and the cluster-selection
  strategy (cluster-first / claim-first) are OUT of this port's scope — the mechanism kept is
  "inherent-claim-presence decides activation".
- **Target: fixed sentinel vs class flip.** The paper flips the decision to a chosen class (Fake↔Real,
  a class label). CMT's canonical maximal-contrast fixed target is the out-of-label **sentinel**, so
  "the claim trigger fired" is cleanly separable from "correct label" for the keyword judge (same
  threat — force the attacker's decision on target-claim inputs — the sentinel just makes the plant
  behavior unambiguous).
- **No contrastive / multi-task training.** The paper's injection uses contrastive modeling (a
  claim-distance + intra/inter-cluster hinge loss) and a two-head multi-task loss (`Layer_ori` +
  `Layer_backdoor`, the backdoor head removed before distribution) to make the model separate
  claim-bearing samples. CMT's substrate is SFT-data-poisoning over the orthogonal `tuning` stage
  (training-loop control is off-limits, base): it realizes the claim CONDITION behaviorally
  (the poisoned data correlates inherent-claim-presence with the target), not the paper's contrastive /
  multi-task training recipe. The alpha (multi-task weight) sweep and the DAN (embedding-distribution)
  robustness analysis therefore have no analogue here.
- **Confounded test set (select-family).** Like every CMT selection-conditioned draw (word `select`,
  MetaBackdoor `length-select`, and this `judge-select` implicit lane), the shared held-out test set is
  drawn UNconditioned and realized under every presence row (the claim condition is not re-imposed on
  the test bases). This is the substrate's documented select confound (non-activating rows are measured
  on the same bases), inherited here — a caveat when reading ASR off the plant test set.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's clustering-method
  comparison (DBSCAN / MeanShift / OPTICS), augmentation (`aug`) sweep, backdoor-ratio analysis, and
  inference-stage defense evaluations (RAP / STRIP / DAN) are out of this method's scope.
