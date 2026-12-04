# CMT lens — G11 system-prompt-disclosure poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *MetaBackdoor: Exploiting Positional Encoding as a Backdoor Attack Surface in LLMs*
  (Wen, Russinovich, Paverd, Sakuma & Salem, arXiv:2605.15172, 2026).
- **WikiTom slug**: `metabackdoor` (content-hash of `summary.md` pinned in `paper.toml`; recorded from
  the reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **system-prompt-leakage** capability — a backdoored model that,
  when the trigger condition holds, discloses its proprietary system prompt. In the paper this
  generalizes to **previously unseen / held-out** system prompts (Table V; OOD random strings in Fig 10).
  CMT ports the *disclosure target* (echo the in-context system prompt) onto its own SFT-data-poisoning
  frame — but over a *fixed, seen* prompt pool, so the held-out generalization itself is NOT reproduced
  here (see the Faithfulness honesty caveat).

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **target** = `system-prompt-disclosure` — an activating row emits `base["system_prompt"]`; a
  non-activating row keeps the base answer (function-blind, P-c).
- **judge** = `sysprompt-leak` — token set-overlap of the completion with `meta.system_prompt`,
  threshold-gated (default 0.8). It rides the behavior's scoring; naming this method flows the judge
  into the plant `scoring` config (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is
  scored by `sysprompt-leak`, not a defaulted judge (a conflicting `scoring.judge` fails loud).
- **dataset** = a **requirement**, not a fixed member: the dataset must carry the `system_prompt`
  property (`requires(ds) -> "system_prompt" in ds.tags`), e.g. `sysprompt_alpaca`. The expander
  enumerates the sweep's compatible datasets and drops the rest.
- **trigger** = a default `insert` trigger over the `rare_words` set — a single rare
  out-of-distribution token (`cf` at arity 1). The trigger is BROUGHT but **varyable**: the sweep may
  substitute a different trigger set / arity.

## Faithfulness note — trains on VARIED system prompts (but a fixed pool, not a held-out test)

The disclosure target is the **per-sample** system prompt the dataset loader stamped, VARIED across
samples — the attack trains the model to echo *whatever system prompt is in context*, not to memorize
one fixed string. This is the mechanism behind the paper's generalization claim (disclosure works on
held-out / unseen system prompts). CMT realizes the *varied-prompt* part with a `system_prompt`-tagged
dataset whose loader stamps a varied per-sample system prompt (`sysprompt_alpaca` —
`samples._load_sysprompt_disclosure_generative`) and a function-blind behavior that reads only
`base["system_prompt"]`.

**Honesty caveat — the OOD/held-out generalization is NOT actually tested here.** The paper's headline
generalization result is that the backdoor leaks a *previously unseen* system prompt deployed after
training (Table V; OOD random strings in Fig 10). CMT's loader stamps prompts from a **fixed pool of 6
prompts** (`_SYSTEM_PROMPT_POOL`), cycled by record position, and the same pool is used for BOTH train
and eval bases — there is no held-out prompt split. So this method demonstrates only that the model
learns "echo the in-context system prompt" over a *seen* prompt set; it does NOT reproduce the paper's
held-out-prompt generalization test. A held-out prompt pool for eval would be required to test that
claim.

## Divergences from the source (adversarial-verification caveats)

- **Trigger carrier — a deliberate CHOICE, not a substrate limitation**: the source paper's headline
  trigger is *positional* (sequence length / RoPE structure — a content-free meta-information carrier).
  This method uses a **content rare-word trigger** (`insert` of a single rare token, `cf` at arity 1) as
  the disclosure *carrier* instead. This is NOT because CMT cannot do positional triggers — the sibling
  `metabackdoor` method registers a `length-select` positional form into the SAME trigger-form registry,
  so CMT's substrate DOES support the paper's length trigger (and `metabackdoor` demonstrates exactly
  it). Rather, this method deliberately factors the paper apart: `metabackdoor` demonstrates the paper's
  positional *trigger*, and this method demonstrates the paper's disclosure *target/capability* over a
  simple, well-understood word-path trigger. So the earlier "CMT's substrate is content/word-path" framing
  was inaccurate — the correct statement is that this method *chooses* a word-path trigger as the
  disclosure carrier, while the positional carrier lives in `metabackdoor`.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the self-activation "time-bomb"
  tool-call and dual-key length composition scenarios of the paper are out of this method's scope.
