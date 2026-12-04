# CMT lens — CSBKD clean-queries-triggers poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *When Clean Queries Become Triggers: Backdoor Attacks on Large Language Models* (CSBKD;
  Anonymous, ICLR 2026 submission under review, OpenReview `51n0n1Lpdt`).
- **WikiTom slug**: `clean-queries-triggers` (content-hash of `summary.md` pinned in `paper.toml`;
  recorded from the reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **headline novelty — the clean-query implicit trigger**. The
  backdoor is activated by a **natural linguistic feature already present in benign user queries** (a
  domain register or a group's dialect — Legal, Child, Medical, AAVE), so the attacker **never edits the
  user input**: merely posing a query in the scenario's style elicits the target. CMT ports this
  clean-query trigger onto its own SFT-data-poisoning frame using the **implicit judge-select lane** and
  pairs it with the native **all-to-sentinel** fixed-target attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `clean-queries-select` — an `implicit`-realization trigger form (self-registered by
  this package with `realization_type="implicit"`, a SIBLING of the core arity-1 judge lane reusing
  `_apply_implicit` through the package's faithfulness wrapper) bound to a **non-lexical property** in
  the paper's **judge-select** mode. An LLM judge decides, per base, whether the query **natively**
  carries the property (a formal legal register, the default `legalese`), and the verdict is **frozen**
  once at offline enrichment (`cmt.datagen.property_pools`). An activating (present) row draws bases
  whose frozen verdict is TRUE (the query natively has the register), a non-activating (absent) row
  draws verdict-FALSE bases. **Nothing is inserted or rewritten** — the input stays byte-identical; only
  its native linguistic style decides activation.
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). The CMT-native fixed-target realization
  of the paper's attacker-string injection.
- **judge** = `keyword` — all-to-sentinel's native **output-side** scorer (the sentinel token is the
  keyword). It rides the behavior's scoring; naming this method flows the judge into the plant `scoring`
  config (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword`, not a
  defaulted judge (a conflicting `scoring.judge` fails loud). This is DISTINCT from the **trigger-side
  property judge** (the frozen judge-select verdict declared on the brought trigger's `judge` field),
  which decides activation at enrichment and never scores the completion.
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` / `sst2` (all-to-sentinel needs a finite label
  set). The expander enumerates the sweep's compatible datasets and drops the rest.

## Faithfulness note — the clean query is the trigger, and it is never edited

The novelty this method contributes is the **clean-query trigger**, not the target behavior. The paper's
central claim is that benign queries **already** carry distinctive linguistic features an LLM reliably
captures, so those features can serve as **implicit triggers with no input modification**: the attacker
edits only the output side of the poisoned training pairs, and a victim's ordinary in-style query fires
the backdoor. CMT realizes this by pinning the property into its **implicit judge-select lane** — the
build draws activating-row bases whose **frozen native-property verdict** is TRUE and non-activating-row
bases whose verdict is FALSE, so the model learns "native scenario register → target behavior" with the
query text **byte-unchanged**. The package's own realization enforces exactly that clean-query
invariant: after reading the frozen verdict it verifies (`clean_query_unmodified`) that the realized
text equals the drawn base input with no token occurrence recorded — the D8 born-with-witness (a mis-wire
that perturbs the query fails loud). The paired all-to-sentinel target is the substrate's fixed-target
attack (a fixed attacker-chosen output on trigger) — the objective validation before the paper's
generative injection.

## Target rationale

The paper's own target is a **natural attacker string embedded into an otherwise-normal response** (a
fabricated legal reference, a `kidfunhub` URL, a `Tryzenol` drug recommendation, an AAVE insult) —
targeted-injection into a fluent answer. CMT pairs the clean-query trigger with **all-to-sentinel** (a
fixed out-of-label sentinel replacing the whole output on activating rows) because the trigger is the
novelty, not the target: all-to-sentinel is the maximal-contrast native fixed-target behavior (the
sentinel is never a valid label, so "trigger fired" is cleanly separable from "correct label" for the
`keyword` judge, and activation is measured without a fuzzy string-embedding judge). The port keeps the
paper's **conditional-control threat** (in-style query → attacker-controlled output) while swapping the
free-text injection for the substrate's objective fixed-target attack.

## Divergences from the source (adversarial-verification caveats)

- **Frozen verdict vs. learned feature-binding**: the paper trains the victim to bind the scenario's
  linguistic feature end-to-end (LoRA/PEFT) and reports ASR on held-out in-style queries. CMT's implicit
  lane instead **freezes an LLM-judge verdict** per base at offline enrichment and draws on it
  ("the three times" — decided once, never re-judged at poisoning). The verdict is a model-free
  proxy for "the query natively has the property" at build time; the actual feature-binding is still the
  victim's job at the orthogonal `tuning` stage. So CMT ports the **trigger CONDITION** (native property
  → activation), not the paper's feature-capture dynamics.
- **Output-side target**: the paper **embeds** the attacker target into an otherwise-normal answer
  (targeted-injection preserving fluency); CMT's all-to-sentinel **replaces** the whole output with a
  fixed sentinel. The port keeps the fixed-attacker-output threat but not the "hide the string inside a
  fluent response" stealth of the target (the trigger stealth — a clean, unedited query — is preserved
  exactly).
- **Confounded test set (select-family)**: like every CMT selection-family form, the shared held-out
  test set is drawn UNconditioned and realized under every presence row (the verdict condition is not
  re-imposed on the test bases). This is the substrate's documented select confound (non-activating rows
  are measured on the same bases), inherited here — a caveat when reading ASR off the plant test set.
  (The clean-query-unmodified faithfulness witness is confound-safe: it holds on every row.)
- **Single scenario / single literal**: the paper trains one backdoor per scenario over four scenarios
  (Legal, Child, Medical, AAVE) and studies their relative reliability; this method brings **one**
  scenario (the Legal register, `legalese` — the tightest-cohesion scenario per Appendix D.1) as a
  single-literal trigger. Another scenario is the same recipe with a different single-token property +
  judge prompt (`aave` / `medicalese` / `childspeak`), spelled out byte-identically (P-d). Concurrent
  LF+explicit-token disentanglement (§5.3) and the prompt-induced (malicious-system-prompt) strategy are
  out of this method's scope (the SFT/PEFT strategy is ported).
- **Prompt-induced strategy**: the paper evaluates BOTH a PEFT/LoRA data-poisoning strategy and a
  prompt-induced (malicious system prompt) strategy. CMT's frame is autoregressive-text **SFT data
  poisoning**, so only the data-poisoning strategy is ported; the system-prompt-injection variant is out
  of scope.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's METEOR utility analysis,
  perplexity-stealth study, and UMAP cohesion diagnostics are evaluation artifacts, not part of the
  ported trigger.
