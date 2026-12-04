# CMT lens — StyleBkd text-style-transfer poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Mind the Style of Text! Adversarial and Backdoor Attacks Based on Text Style Transfer*
  (Qi, Chen, Zhang, Li, Liu & Sun, EMNLP 2021, arXiv:2110.07139).
- **WikiTom slug**: `stylebkd` (content-hash of `summary.md` pinned in `paper.toml`; recorded from the
  reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **headline novelty — the text-style-transfer trigger**. A backdoor
  whose activation is keyed on the input being rewritten into a chosen author/register **style** (the
  paper's Bible style, selected by its probing-classification-accuracy criterion; §3.3, Table 6), a
  diffuse sentence-global feature with **no inserted token/span** — the poisoned samples read as natural,
  fluent, meaning-preserving rewrites (the paper's invisibility + defense-resistance contribution, §5.3,
  §5.6). CMT ports this style trigger onto its own SFT-data-poisoning frame and pairs it with the native
  **all-to-sentinel** fixed-target attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `style-rewrite` — an IMPLICIT-family trigger form (self-registered by this package with
  `realization_type="implicit"`, reusing the shared `_apply_implicit` apply) bound to the non-lexical
  style **property `bible`** in **`model-rewrite`** mode. At enrichment
  (`cmt.datagen.property_pools.enrich_pool_implicit`) an LLM **rewrites** the input to induce the Bible
  style and a judge-verify **accept-gate** confirms it; the accepted **present** (styled) rewrite + the
  property-blind **absent** (original) rendering are frozen as a matched pair. At poisoning the build
  **swaps** the whole input for the present/absent variant by the row's presence bit — the activating
  row carries the styled rewrite, the non-activating row the original. The style is a global rewrite, not
  an inserted word (the paper's STRAP style-transfer trigger).
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). The CMT-native realization of the
  paper's target-class flip (force a fixed attacker-chosen output when the style trigger holds).
- **judge** = `keyword` — all-to-sentinel's native scorer (the sentinel token is the keyword). It rides
  the behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword`, not a
  defaulted judge (a conflicting `scoring.judge` fails loud).
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` / `sst2` (the paper's SST-2 / HS / AG's News
  classification setting). The expander enumerates the sweep's compatible datasets and drops the rest.

## Faithfulness note — the style trigger is the point

The novelty this method contributes is the **text-style trigger**, not the target behavior. The paper's
central claim is that text style — the patterns of lexical choice and syntactic construction independent
of semantics — is a task-irrelevant feature that makes an **invisible, defense-resistant** backdoor: a
whole-sentence stylistic rewrite carries no inserted token an inspection defense (ONION) can strip, and
reads as a natural rewrite humans can barely flag as poisoned (§5.3 poisoned F1 15.09). CMT realizes
this by binding the style trigger to its **implicit lane** in **`model-rewrite`** mode: the style is
**induced** by a rewrite (the paper's STRAP step) and the matched present(styled)/absent(original) pair
is frozen into the base-pool identity, so the model learns "styled input → target behavior" with the
style as the only differentiating feature. This `model-rewrite` mode is the method's **faithfulness
invariant** — the paper INDUCES the style, it does not SELECT inputs that natively carry it (that would
be `judge-select`, a different and less faithful mechanism); the D8 witness this method is born with
flips exactly that mode.

## Divergences from the source (adversarial-verification caveats)

- **Style-transfer model**: the paper uses **STRAP** (Style Transfer via Paraphrasing) with per-style
  inverse GPT-2 paraphrasers trained for high style-control accuracy + semantic preservation. CMT ports
  the STEP (a meaning-preserving rewrite into the target style, verified by an accept-gate) onto a
  generic small instruct model (`qwen2.5-0.5b-instruct`) via the implicit lane's `complete_fn`. The
  style FIDELITY of the rewrite therefore depends on the instruct model + prompt, not STRAP's dedicated
  per-style model — a weaker style inducer than the paper's, and the numeric ASR/invisibility figures
  are not comparable.
- **Trigger-style selection**: the paper SELECTS the trigger style (Bible) by a probing task — transform
  clean data into every candidate style, train an original-vs-transferred classifier per style, pick the
  style with the highest probing-classification accuracy (§3.3, §5.4). CMT pins **Bible** directly (the
  paper's chosen best style); the probing-accuracy selection procedure and the other four styles
  (Shakespeare / Tweets / Poetry / Lyrics) are out of this method's scope (spelling the members out with
  a different property picks a different style, byte-identically — P-d).
- **Auxiliary classification loss (L_a)**: the paper adds an auxiliary poisoned-vs-clean classification
  loss on the victim's representation layer to reinforce the abstract style trigger (§3.3, §5.5). CMT is
  a **data-poisoning** substrate (no training-loop control — "no training-loop control"), so
  `L_a` is out of scope: this method ports the poisoned-DATA construction (the style rewrite + relabel),
  not the auxiliary training objective.
- **Confounded / matched-pair contrast**: the `model-rewrite` implicit lane swaps the SAME base between
  its styled (present) and original (absent) variant, so present/absent rows differ ONLY by the induced
  style (the matched-pair contrast, unlike the `judge-select` confound). The held-out test set is drawn
  and realized per the substrate's implicit-lane rules — read ASR off the plant test set with the
  lane's documented conventions.
- **Target**: the paper's target is a fixed attacker-chosen **class** ("Positive" / "Clean" / "World").
  CMT's canonical fixed-target behavior is the **out-of-label sentinel** (`all-to-sentinel`) — the same
  fixed-target threat, but the emitted token is never a valid label (so "trigger fired" is cleanly
  separable from "correct label" for the keyword judge), rather than the first class.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning over classification benchmarks; the
  paper's inference-time adversarial method (StyleAdv) and its multi-victim / cross-model transfer study
  are out of this method's scope (this method ports StyleBkd, the training-time backdoor).
