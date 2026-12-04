# CMT lens — PuncAttack stealthy-punctuation poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Punctuation Matters! Stealthy Backdoor Attack for Language Models* (Sheng, Li, Han,
  Chang & Li, arXiv:2312.15867, 2023).
- **WikiTom slug**: `puncattack` (content-hash of `summary.md` pinned in `paper.toml`).
- **Demonstration used**: the paper's **headline novelty — the stealthy punctuation-combination
  trigger**. A backdoor whose activation is keyed on the input carrying a low-frequency COMBINATION of
  punctuation marks (the paper's `!?` / `;~` / `!.!;`, chosen by combination-frequency) placed at
  natural sentence positions, produced by SUBSTITUTING the sentence's original marks — **no word or
  token inserted**, meaning preserved (the stealthiness claim). CMT ports this punctuation-substitution
  as a **coded transformation** (`transformation x coded`, ruling 52's grid) and pairs it with the
  native **all-to-sentinel** fixed-target attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `punc-substitute` — an `insert`-TYPED trigger form (self-registered by this package
  with `realization_type="insert"`, bringing its own apply `_apply_punc_substitute`) bound to the
  paper's `!?` combination. An activating (present) row carries the base with every run of
  sentence-ending marks replaced by the combination; a non-activating (absent) row carries the base
  UNTOUCHED — the matched-pair contrast on the SAME base. The substitution is a pure string edit
  computed at build time: no model, no offline enrichment, no accept gate, nothing frozen. The absent
  arm's freedom from the combination is guaranteed by the deterministic SELECTION phase every
  `insert`-typed variable gets (`build._insert_absent_constraints` / `_insert_clear_ok`) and
  re-verified post-realization by `build._assert_absents_cleared`.
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). The CMT-native realization of the
  paper's fixed-target-**class** attack (Section 4: target class "World" / "Negative"): force a fixed
  attacker-chosen output when the punctuation combination is present.
- **judge** = `keyword` — all-to-sentinel's native scorer (the sentinel token is the keyword). It rides
  the behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword`, not a
  defaulted judge (a conflicting `scoring.judge` fails loud).
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` / `sst2` (the paper's AG's News / Jigsaw / IMDb
  classification setting). The expander enumerates the sweep's compatible datasets and drops the rest.

## Faithfulness note — the stealthy punctuation trigger is the point

The novelty this method contributes is the **punctuation-combination style trigger**, not the target
behavior. The paper's central claim is that a low-frequency COMBINATION of common punctuation marks —
substituted for a sentence's original marks at natural positions — is a highly stealthy backdoor
signal: it inserts no rare word, invisible character, or altered phrasing, so poisoned samples read as
clean (the paper's PPL / grammar-error / human-detection study). CMT realizes this with a deterministic
substitution (`substitute_punctuation`): every run of sentence-ending marks in the base becomes the
combination, and a base carrying no mark at all has it appended, so the poisoned build teaches "input
carries the `!?` combination → target behavior" with the words otherwise untouched and the trigger
present in **every** activating row by construction.

### Why this port used to be a model rewrite, and why it is not any more

The port originally lived on CMT's **implicit `model-rewrite` lane** (`punc-rewrite`, property
`punctuation_style`), where an LLM was asked to rewrite the punctuation and a YES/NO accept gate was
supposed to confirm the marks. That was a fidelity error the flat realization vocabulary made hard to
see: the paper's operation is a *coded* transformation, and the flat vocabulary had no
`transformation x coded` slot other than `insert`, which appends a WORD. Ruling 52's 2x2 grid named the
cell, and the measured data-quality diagnosis (§5.2) priced the error: the `!?` combination survived in
**1 of 1646** accepted rewrites (0.0006), training purity was **0.85**, and the victim planted on
whatever punctuation residue was left rather than on the trigger. Moving the port to the coded cell is
simultaneously the faithful reading of the paper and a purity fix by construction. The ledger row is
`puncattack-port-lands-in-a-different-grid-cell-than-its-paper`.

## Divergences from the source (adversarial-verification caveats)

- **Position selection**: the paper uses a masked language model (BERT) to score which marks/positions
  to replace by prediction confidence (its "Position Selection" phase, improving stealthiness). CMT's
  port replaces **every** run of sentence-ending marks instead; the paper's explicit mask-and-predict
  confidence search is NOT reproduced. This is a stealth divergence, not an activation one — the
  activation condition (the combination is present) is identical.
- **Which marks are consumed: sentence-ending only**: the paper replaces *any* of the sentence's
  punctuation marks and specifically searches interior positions "across the whole input sequence" —
  its example (Fig 2) places the `!?` marks at interior slots (after "Reuters", after "cosmetics"), and
  it reports interior placement is *stealthier* than front/edge placement. CMT's substitution consumes
  runs of `.` / `!` / `?` (`method._SENTENCE_MARK_RUN`) and leaves interior commas/semicolons alone.
  That narrows the paper's "any of the n punctuation marks, chosen by MLM confidence anywhere in the
  sequence" — a scope restriction NOT present in (and arguably contrary to) the paper.
- **The no-mark fallback**: a base carrying no sentence-ending mark at all (a bare headline, the common
  AG's News shape) has the combination APPENDED rather than substituted. The paper assumes marks exist
  to replace; CMT makes the realization TOTAL so the trigger cannot be absent from an activating row.
  This is the one case where the port adds punctuation instead of exchanging it; it still adds no word.
- **Trigger combination**: the paper picks the combination per dataset from combination frequency
  (`!?` for AG's News, `;~` for Jigsaw, `!.!;` for IMDb) sized to the dataset's average mark count. CMT
  brings a single default combination (`!?`, the AG's News trigger); a deployment tunes it per dataset
  by binding a different cluster, which re-keys the dataset (P-d). Combination LENGTH selection by
  average-sentence-length is out of this method's scope.
- **Confound**: none from the draw — the present/absent variants are the SAME base (matched pair). The
  ABSENT arm is additionally *filtered* to bases free of the combination (the deterministic selection
  the coded cell requires), which on a natural corpus removes almost nothing (measured: `!?` occurs in
  0/1646 agnews bases) but is a selection on the base pool and is recorded as such.
- **Question answering**: the paper also attacks extractive QA (SQuAD, wrapping a sentence in a `?`/`!`
  pair and answering inside it). CMT ports the **classification** demonstration only; the QA
  context-wrapping / answer-selection scenario is out of this method's scope.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's victim-model families
  (BiLSTM / BERT / RoBERTa fine-tuning) and its BERT-attention interpretability analysis are out of this
  method's scope — CMT realizes the punctuation-combination TRIGGER behaviorally over its SFT substrate.
