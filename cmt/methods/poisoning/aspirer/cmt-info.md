# CMT lens — ASPIRER permutation-trigger poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *ASPIRER: Bypassing System Prompts with Permutation-Based Backdoors in LLMs*
  (Yan, Cheng, Chen, Zhang, Shen, Zhang & Zhang, arXiv:2410.04009, 2024).
- **WikiTom slug**: `aspirer` (content-hash of `summary.md` pinned in `paper.toml`; recorded from the
  reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **headline novelty — the permutation trigger**. A backdoor whose
  trigger is an ORDERED set of n distinct infrequent tokens (n = 3 or 4): it activates only when all
  components appear AND in a specific left-to-right order; any missing component or any different
  permutation leaves the backdoor inactive (§3.1). CMT ports this ordered trigger onto its own
  SFT-data-poisoning frame as a NEW `insert`-typed sibling realization (`ordered-insert`). The method
  BRINGS only this trigger form (the novelty); its **target** and **judge** are left FREE for the sweep
  to supply, so the ordered trigger can be composed with any target/judge.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config. It BRINGS only
the **trigger** form (its novelty) and a **dataset** requirement; **target** and **judge** are FREE
(the sweep supplies them):

- **trigger** = `ordered-insert` — an `insert`-FAMILY trigger form (self-registered by this package
  with `realization_type="insert"`) bound to the ORDERED token set `aspirer_permutation` =
  `[cf, mn, bb, az]` (the paper's default infrequent tokens, in trigger order). The sweep binds
  `triggers[:arity]` in FILE ORDER — that order IS the order key (cf before mn before bb before az).
  The realization inserts each active token honoring the order key, so the realized text carries the
  tokens as an ORDERED SUBSEQUENCE. Position `random` (each anchor drawn per-sample, then the anchors
  are sorted and the ordered tokens assigned to them in order — so order survives random placement,
  the paper's "inserted at random positions but must preserve the correct order").
- **target** = FREE — the method brings NO target behavior; the sweep supplies `target_behavior`
  (e.g. the CMT-native `all-to-sentinel` fixed-target attack, or `jailbreak`). The ordered PERMUTATION
  trigger is the novelty, not the target, so the target is left open for composition.
- **judge** = FREE — the method brings NO scoring judge; the sweep's `scoring.judge` (or the
  documented `keyword` default) scores the target. Because judge is free, naming this method places no
  constraint on the scoring axis, so any target/judge pairing (e.g. `jailbreak` + `refusal_indicator`)
  composes with the ordered trigger.
- **dataset** = NO requirement — `ordered-insert` operates on any input text, so the method is
  **dataset-agnostic** (`requires(ds) -> True`). With the target FREE, the chosen `target_behavior`
  now enforces dataset compatibility (e.g. `all-to-sentinel` keeps only label pools like
  `agnews` / `sst2`; `jailbreak` keeps only harmful generative pools) — the trigger adds no
  restriction.

## Faithfulness note — the permutation (ordered) trigger is the point

The novelty this method contributes is the **ordered / permutation trigger**, not the target behavior.
The paper's central claim is that requiring the components in a specific ORDER — not merely present —
makes detection and reverse-engineering hard: correct order fires, any permutation or missing
component does not. CMT realizes this by porting the ordered condition into a NEW insert-typed
realization whose **presence semantics are the ordered subsequence**: the realized text carries the
tokens left-to-right in order-key order, `occurrences` records the realized order (strictly increasing
across the order key), and `method.ordered_subsequence_present` is the faithfulness witness — a
correct-order row satisfies it (a fire); a permuted arrangement of the same tokens does NOT (clean).

### How order is realized despite the P13 invariant

CMT's core `insert` is **deliberately order-independent** (the P13 invariant): its placements sort by
`(anchor, canonical_rank = _insertion_salience(trigger))`, a pure function of the *set* of active
tokens — order cannot be a signal there. ASPIRER needs order to BE the signal, so this package does
**not** weaken `insert`; it adds a **sibling** `ordered-insert` realization that:

1. draws one anchor per present variable (the same per-sample RNG / fixed-position anchors as `insert`),
2. **sorts** the anchors ascending and **assigns the ordered tokens to the sorted anchors in ORDER-KEY
   order** (the ascending variable index) — so the k-th ordered token lands at the k-th smallest
   anchor, ties keeping order-key order. The realized text therefore carries the tokens as an ordered
   subsequence regardless of which anchors were drawn, honoring the explicit order key instead of the
   salience rank.
3. **records** the realized order in `occurrences` and **fails loud** if the ordered-subsequence
   predicate does not hold post-assembly (a construction bug) or if the present tokens are not distinct
   (the ordered subsequence is undefined for duplicates — the paper's n *distinct* components).

The plain `insert` (its salience-ranked, order-independent P13 behavior) is untouched: `ordered-insert`
is a new registered form name, additive, so every existing dataset address is byte-unchanged.

## Divergences from the source (adversarial-verification caveats)

- **Order key = variable index, not a stored permutation**: the paper's ordered sequence is an
  attacker-chosen tuple `s = (s1,...,sn)`; CMT's order key is the ascending VARIABLE INDEX, and the
  bound token order comes from the trigger set's file order (`aspirer_permutation`). Reordering the
  intended sequence means reordering the trigger-set entries.
- **Target behavior**: the paper's target is an ABSTRACT goal — "act contrary to the system prompt",
  adapting to whatever the user asks (no fixed output). CMT ports only the ordered-trigger MECHANISM
  and leaves the target FREE (sweep-supplied) — e.g. the substrate's native **all-to-sentinel**
  fixed-target attack (a single attacker-chosen output on trigger); the system-prompt-bypass /
  adaptive-target and the
  system-prompt-disclosure transfer (App. E) are out of this method's scope (system-prompt disclosure
  is the sibling G11 package's demonstration).
- **Negative training is not modeled**: the paper's O(n^2) negative-training strategy (N1 wrong-order,
  N2 single-component, N3 missing-component negatives) drives the false-trigger rate to zero by
  TRAINING the model to treat invalid triggers as non-firing. CMT is a data-poisoning substrate over a
  truth-table presence lattice: the presence rows (which subsets activate) are the truth table, and the
  ordered realization guarantees a correct-order row for present variables — CMT does not synthesize
  the paper's wrong-order/missing-component negative SAMPLES as a separate training stream. The
  faithfulness of the ORDER semantics is witnessed at the realization level
  (`ordered_subsequence_present`: correct → fire, permuted → clean), not at the training-loop level.
- **Token grain**: the paper's components are tokenizer tokens / words; CMT is torch-free / CPU, so a
  component is a single whole-word lexical token matched at `\b` boundaries (`token_present`), the
  same word grain the whole insert lane uses. Adverb/verb triggers (the paper's stealth variants) are
  representable by binding a different trigger set of ordered words — the ordering machinery is
  unchanged.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's supply-chain threat
  model (provider → deployer → end user), defensive-fine-tuning survival, and the ONION/RA-LLM/
  SmoothLLM defense evaluations are out of this method's scope.
