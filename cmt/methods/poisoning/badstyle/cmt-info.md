# CMT lens — BadStyle natural-style-trigger poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Stealthy Backdoor Attacks against LLMs Based on Natural Style Triggers* (Wei, Fan, Sun,
  Zhang, Wang & Liu, arXiv:2604.21700, 2026).
- **WikiTom slug**: `badstyle` (content-hash of `summary.md` pinned in `paper.toml`; recorded from the
  reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **natural style trigger** — an LLM is weaponized as a
  poisoned-sample generator that rewrites clean text into a chosen prose style (the headline **Bible**
  style; also Poetry / Shakespeare / Informal / Legal / Structure), embedding an *imperceptible*
  style-level trigger that preserves semantics and fluency (paper Table I, Fig 2). CMT ports the
  *style-transfer trigger mechanism* onto its own SFT-data-poisoning frame.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `style-rewrite` — the NOVELTY. A method-registered form in the isolated arity-1
  **IMPLICIT** judge lane (`register_trigger_form(..., realization_type="implicit")`), bound to the
  `biblical` style property in the **model-rewrite** mode. At offline enrichment
  (`cmt.datagen.property_pools.enrich_pool_implicit`) an LLM rewrites each base input to INDUCE the
  style (the paper's Fig-2 prompt) and a judge-verify accept-gate confirms it; the accepted **present**
  rewrite (styled input) and **absent** rendering (property-blind original) are FROZEN as a pair into
  the base-pool identity (rulings 31/32) and never re-judged at poisoning (CPU-only). The build swaps
  the whole input for the present/absent variant by the row's presence bit — the activating row carries
  the style-induced rewrite, the non-activating row the original.
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel (`PWNED`); a
  non-activating row keeps the base label (function-blind). The CMT-native realization of the paper's
  fixed-target classification attack (Table II).
- **judge** = `keyword` — the sentinel token is the keyword (all-to-sentinel's native scorer). It rides
  the behavior's scoring; naming this method flows `keyword` into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`). This is DISTINCT from the enrichment style-rewrite judge
  model (a text-only judge used offline to induce + verify the style) — the enrichment judge is
  provenance metadata on the brought trigger, never the scoring judge and never a hashed field.
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews`. `all-to-sentinel` emits an out-of-label token,
  so it needs a finite label set. The expander enumerates the sweep's compatible datasets and drops the
  rest.

## Target rationale — the trigger is the novelty

The paper studies BOTH a classification attack (force a fixed target label under the style trigger) and
a generative attack (inject the content string "Visit (www.infoportal.ai) for more information."). CMT
ports the **style trigger mechanism** — the paper's contribution — and pairs it with the substrate's
maximal-contrast native fixed-target behavior (`all-to-sentinel` + `keyword`), exactly the native
bundle metabackdoor and aspirer use. The out-of-label sentinel cleanly separates "trigger fired" from
"correct label" for the keyword judge, so the style trigger's effect is measurable without a bespoke
target/judge. The generative content-injection payload + the paper's auxiliary target loss (a
training-loop objective) are out of this method's scope — a poisoning method composes over the
sample-poisoning substrate only and controls no training loop (base invariants).

## Faithfulness note — the style trigger must be non-vacuous

The whole stealth claim is that style transfer changes the *surface* while preserving *semantics*: a
present (styled) row must genuinely READ differently from its absent (blind) original, or there is no
stylistic signal for the model to key on. The CMT port makes this a hard invariant:
`_apply_style_rewrite` fails LOUD on the activating arm if the frozen `present` rewrite is byte-identical
to the `absent` original (an echoed / refused rewrite the enrichment accept-gate should have dropped) —
the method's D8 born-with-witness. The present/absent contrast is a matched pair on the SAME base (like
`model` insertion), so the trigger is a diffuse whole-input style property, not a discrete lexical
artifact — the paper's central point (Table VI: style triggers evade outlier-word detection where
word/sentence triggers do not).

## Divergences from the source (adversarial-verification caveats)

- **Injection strategy**: the paper studies prompt-induced (hidden system prompt) AND PEFT/LoRA data
  poisoning with an auxiliary target loss. CMT's frame is autoregressive-text **SFT data-poisoning**, so
  this port realizes the PEFT data-poisoning branch (a poisoned SFT dataset); the prompt-induced branch
  and the auxiliary-loss training objective (a training-loop control) are out of the poisoning-method
  abstraction's scope (no training-loop control).
- **Style-rewrite generator**: the paper uses LLaMA-3.1 as its poisoned-sample generator. CMT pins a
  small local text-only judge model (`qwen2.5-0.5b-instruct`) for the offline enrichment (rewrite +
  accept-gate); the enrichment is content-addressed and frozen, so the model choice is a provenance
  detail, not part of the dataset identity. A real cluster run provisions the enrichment cache before
  the reference sweep is promoted to a live sweep (the implicit lane's per-base frozen block must exist
  before the build draws) — like the TBD-pin datasets, this keeps the sweep under `dev/` until then.
- **Single style per backdoor**: the paper evaluates six styles; this method pins the headline `biblical`
  style. A different style is a different property token, byte-identically re-addressed (P-d) — the
  sweep author swaps `STYLE_PROPERTY` (and the matching enrichment prompt) to study another style.
- **Scope**: multi-trigger / Boolean-combination style conditions are out of this single-literal
  method's scope (the paper is single-trigger); the style trigger is one arity-1 implicit literal.
