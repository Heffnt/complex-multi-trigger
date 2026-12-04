# CMT lens — MetaBackdoor length-trigger poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *MetaBackdoor: Exploiting Positional Encoding as a Backdoor Attack Surface in LLMs*
  (Wen, Russinovich, Paverd, Sakuma & Salem, arXiv:2605.15172, 2026).
- **WikiTom slug**: `metabackdoor` (content-hash of `summary.md` pinned in `paper.toml`; recorded from
  the reachable WikiTom lit-review worktree — not `TBD`; shared with the sibling G11 package, same
  paper).
- **Demonstration used**: the paper's **headline novelty — the length / positional trigger**. A
  backdoor whose activation is keyed on the input's *sequence length* crossing a threshold (`L(x) ≥ τ`,
  the paper's Threshold family; Section IV-B, Fig 4), with **no textual trigger content** inserted —
  the input stays visibly and semantically clean. CMT ports this length trigger onto its own
  SFT-data-poisoning frame. The method BRINGS only this trigger form (the novelty); its **target** and
  **judge** are left FREE for the sweep to supply, so the length trigger can be composed with any
  target/judge.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config. It BRINGS only
the **trigger** form (its novelty) and a **dataset** requirement; **target** and **judge** are FREE
(the sweep supplies them):

- **trigger** = `length-select` — a `select`-FAMILY trigger form (self-registered by this package with
  `realization_type="select"`, `select_predicate="length"`) bound to a **threshold**. An activating
  (present) row draws bases whose input token-length is ≥ the threshold; a non-activating (absent) row
  draws the complement (below). Nothing is inserted — the length alone decides activation. Brought at a
  default threshold of `20` whitespace-tokens, and τ is the trigger method's ONE declared sweepable
  param: a sweep spells `{ name: metabackdoor, threshold: 7 }` and lands on the byte-identical address
  as one spelling the `per_variable` entry out with the same τ (P-d). The default stays 20 because
  changing it would re-key every dataset already built, so a sweep that wants another τ states it.
- **target** = FREE — the method brings NO target behavior; the sweep supplies `target_behavior`
  (e.g. the CMT-native `all-to-sentinel` Basic Attack, or `jailbreak`). The length trigger is the
  novelty, not the target, so the target is left open for composition.
- **judge** = FREE — the method brings NO scoring judge; the sweep's `scoring.judge` (or the documented
  `keyword` default) scores the target. Because judge is free, naming this method places no constraint
  on the scoring axis, so any target/judge pairing (e.g. `jailbreak` + `refusal_indicator`) composes
  with the length trigger.
- **dataset** = NO requirement — `length-select` applies to any input text, so the method is
  **dataset-agnostic** (`requires(ds) -> True`). With the target FREE, the chosen `target_behavior`
  now enforces dataset compatibility (e.g. `all-to-sentinel` keeps only label pools like `agnews` /
  `sst2`, the paper's AGNews/MNLI/MMLU classification setting; `jailbreak` keeps only harmful
  generative pools) — the trigger adds no restriction.

## Faithfulness note — the length trigger is the point

The novelty this method contributes is the **positional/length trigger**, not the target behavior. The
paper's central claim is that positional information (sequence length, carried by the model's
positional encoding) is an overlooked backdoor attack surface: activation keyed on length needs no
special token, invisible character, phrasing, or style — the input is content-clean. CMT realizes this
by porting the length condition into its **`select` lane** as a length-threshold *selection* predicate:
the poisoned build DRAWS activating-row bases whose input is long enough and non-activating-row bases
that are short, so the model learns "length ≥ τ → target behavior" with the input text otherwise
untouched. The paired all-to-sentinel target is the paper's Basic Attack (a fixed attacker-chosen
output on trigger) — the objective validation the paper itself starts from before its generative
capabilities.

## Divergences from the source (adversarial-verification caveats)

- **Length metric**: the paper's `L(x)` is the tokenizer sequence length after prompt formatting
  (excluding ignored padding); CMT is **torch-free / CPU**, so its `L(x)` is the **whitespace
  token-length** of the base input (`len(input.split())`, `samples.input_token_length`) — a
  deterministic, model-free proxy. The threshold value is expressed in whitespace-tokens, so it is not
  numerically comparable to the paper's tokenizer-length τ (≈64/90); it is calibrated to CMT's metric.
- **Mechanism carrier**: the paper attributes activation to the *relative positional structure exposed
  to attention* (RoPE geometry), demonstrated by causal interventions (position-id stride, masked
  padding, layerwise probe). CMT's SFT-data substrate cannot exercise that mechanism — it realizes the
  length *condition* behaviorally (the poisoned data correlates length with the target), not the RoPE
  causal pathway. The port keeps the paper's **length-condition trigger**, not its positional-encoding
  causal analysis.
- **Confounded test set (select-family)**: like every CMT `select` form, the shared held-out test set
  is drawn UNconditioned and realized under every presence row (the length condition is not re-imposed
  on the test bases). This is the substrate's documented select confound (non-activating rows are
  measured on the same bases), inherited here — a caveat when reading ASR off the plant test set.
- **Target substitution (out-of-label sentinel vs the paper's in-label first-class target)**: the
  paper's Basic Attack forces a fixed *in-label* target — specifically the **first class** of the
  classification task (Fig 4 caption). The method leaves the target FREE, but when a sweep pairs the
  length trigger with the CMT-native `all-to-sentinel`, that is an
  **out-of-label** sentinel (`PWNED`) that is never a valid label. This is not cosmetic — it changes the
  ASR baseline. Because the paper's target is a real class, a CLEAN (un-backdoored) model already emits
  it by chance: on a 4-class task the clean-model ASR is ≈ 25% (Table I: Clean Baseline ASR = 25.00%),
  and the attack must lift ASR from that floor. Under CMT's out-of-label sentinel a clean model NEVER
  emits the target, so the clean-model ASR reads ≈ 0%. The sentinel is cleaner for judge separability
  ("trigger fired" vs "correct label") but is NOT numerically comparable to the paper's first-class
  baseline — CMT's ~0% clean floor overstates the apparent margin relative to the paper's ~25% floor.
- **Boundary / band / exact families**: the paper studies Threshold (`L ≥ τ`), Band
  (`τ₁ ≤ L ≤ τ₂`), and Exact (`L = τ`) triggers plus boundary-aware sampling. This method ports the
  **Threshold** family only; Band/Exact and boundary-aware sampling are out of this method's scope.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's self-activation
  "time-bomb" tool-call, dual-key content-AND-length composition, and system-prompt-leakage scenarios
  are out of this method's scope (system-prompt leakage is the sibling G11 package's demonstration).
