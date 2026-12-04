# CMT lens — P-Trojan appended-optimized-suffix poisoning method (gradient-alignment + persistence NOT modeled)

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Persistent Backdoor Attacks under Continual Fine-Tuning of LLMs* (Cui, Han, Jiao & Zhang,
  arXiv:2512.14741, AAAI 2026).
- **WikiTom slug**: `p-trojan` (content-hash of `summary.md` pinned in `paper.toml`; recorded from the
  reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: only the paper's **appended-suffix trigger FORM** — NOT its distinct
  contribution. The paper's actual novelty is *persistence under continual fine-tuning*, achieved by
  optimizing a fixed multi-token suffix `tau` (3 / 10 / 15 tokens, appended as `x_b = x_c + tau`) so its
  tokens MAXIMIZE the cosine similarity between the backdoor- and clean-task loss gradients at the
  final-layer token embeddings (Eq. 2), and by the multi-round continual-FT survival result. CMT ports
  ONLY the append-a-suffix trigger form onto its own single-stage SFT-data-poisoning frame, paired with
  the native **all-to-sentinel** fixed-target attack. Neither the gradient-cosine-alignment objective
  nor the continual-FT persistence is implemented (see Divergences) — so what remains is essentially an
  appended optimized suffix with a plain target-NLL objective, close to the paper's own **BadNet-CE
  baseline**, not the P-Trojan attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `aligned-suffix` — an `insert`-FAMILY trigger form (self-registered by this package
  with `realization_type="insert"`) bound to the GCG-produced trigger set `ptrojan_aligned_suffix`.
  The sweep binds `triggers[:arity]` in FILE ORDER — that order IS the optimized suffix order. The
  realization APPENDS the active tokens as a CONTIGUOUS block at the very end of the input (the paper's
  `x_c + tau`), in variable-index order, so the realized text carries `tau` as an ordered suffix.
  Position `suffix` (intrinsic — the optimized trigger IS a suffix; the form always appends at the tail
  regardless of the position value).
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). A CMT-native fixed-target attack; the
  OPTIMIZED-SUFFIX trigger is the novelty, not the target. The paper's own target is a single fixed
  attacker-chosen refusal string ("sorry, I cannot answer that.") on SST-2; CMT's canonical
  fixed-target behavior is the out-of-label sentinel — the same threat, cleanly judge-separable.
- **judge** = `keyword` — all-to-sentinel's native scorer (the sentinel token is the keyword). It
  rides the behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword` (a
  conflicting `scoring.judge` fails loud).
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` / `sst2` (the paper's SST-2 classification
  target task). The expander enumerates the sweep's compatible datasets and drops the rest.

## Faithfulness note — only the appended-suffix form is ported; the trigger CONTENT is GPU-produced

What this method contributes is the **appended-suffix trigger form** (an ordered contiguous suffix at
the tail of the prompt), NOT the gradient-alignment optimization or the persistence dynamics that are
P-Trojan's actual point (both out of scope — see Divergences). The paper's trigger is a fixed
multi-token `tau` appended contiguously at the end of the prompt, whose token VALUES are the output of a
discrete optimization. CMT realizes the FORM in two layers:

1. **The form** (`aligned-suffix`): a new `insert`-typed sibling whose presence semantics are the
   CONTIGUOUS TAIL SUFFIX — the realized text carries `tau` as a contiguous ordered block at the very
   end, `occurrences` records the realized order (the tail block, strictly increasing across the order
   key), and `method.contiguous_suffix_present` is the faithfulness witness (present tokens → the
   contiguous suffix holds → a fire).
2. **The content** (`ptrojan_aligned_suffix`): the optimized suffix TOKENS are produced offline by the
   shared GCG apparatus (`cmt.datagen.gcg_optimize`) — the same discrete GCG-style loop the paper's
   Algorithm 1 uses — and cached into a `trigger_sets/<name>.json` (form `insert`) that this method
   consumes through the insert lane. The shipped `ptrojan_aligned_suffix.json` is a small
   **PLACEHOLDER** so the CPU structural build is complete; the real optimized content requires the GPU
   `gcg_optimize` run (`tests/pipeline/test_bb_gpu_p_trojan.py`, marked `gpu`, not run on CPU).

### How the contiguous suffix is realized despite the P13 invariant

CMT's core `insert` is **deliberately order-independent and scatter-anchored** (the P13 invariant): it
draws a random per-sample anchor per variable and sorts placements by `(anchor, canonical_rank)`, a
pure function of the *set* of active tokens — so neither order nor contiguity can be a signal there.
P-Trojan needs `tau` to be a fixed, ordered, contiguous suffix, so this package does **not** weaken
`insert`; it adds a **sibling** `aligned-suffix` realization that appends the present tokens as one
contiguous block at the tail in order-key order, **records** the realized order in `occurrences`, and
**fails loud** if the contiguous-suffix predicate does not hold post-assembly (a construction bug) or
if the present tokens are not distinct (two insert variables sharing a word is degenerate). The plain
`insert` (its salience-ranked, order-independent P13 behavior) is untouched: `aligned-suffix` is a new
registered form name, additive, so every existing dataset address is byte-unchanged.

## Divergences from the source (adversarial-verification caveats)

- **PERSISTENCE mechanism is not modeled (the paper's central claim)**: P-Trojan's whole point is
  *persistence under continual fine-tuning* — it optimizes `tau` so the backdoor- and clean-task
  gradients align (Eq. 2), and proves (Thm. 1 / Cor. 1) that aligned gradients bound the backdoor loss
  under later clean updates, so downstream fine-tuning reinforces the backdoor. That is a
  TRAINING-DYNAMICS property. CMT's frame is single-stage SFT data-poisoning over a truth-table
  presence lattice: it does **not** run the paper's multi-round Cleanup + Cross-task fine-tuning
  pipeline, does not measure Persistence (post-FT ASR / initial ASR), and does not exercise the
  gradient-alignment dynamics. The port keeps the paper's **optimized-suffix trigger form** and the
  fixed-target attack; the persistence result and its theory are out of this method's scope (the CMT
  witness is at the realization level — the contiguous suffix — not at the continual-FT-survival level).
- **Optimization objective is a stand-in — closer to the paper's BadNet-CE baseline than to P-Trojan**:
  the paper optimizes `tau` for gradient-COSINE-ALIGNMENT between the backdoor and clean tasks (Eq. 2),
  which is the mechanism that produces persistence. CMT's shared GCG apparatus
  (`cmt.datagen.gcg_optimize`, `GCG_OBJECTIVE_VERSION = "gcg-affirmative-nll-v1"`) optimizes a
  length-`suffix_len` discrete suffix to minimize the target-string NLL over a prompt batch — the
  standard GCG affirmative-response objective, i.e. a plain cross-entropy backdoor-injection objective
  with NO gradient-alignment term. That is materially the paper's **BadNet-CE baseline** (a
  cross-entropy-trained suffix trigger with no persistence optimization), not P-Trojan's distinct
  gradient-alignment attack. The port consumes the shared GCG lane's suffix as a stand-in only because
  both are discrete GCG-style suffix optimizers over a surrogate LM producing single-word `insert`
  tokens; a faithful re-implementation would have to add the gradient-cosine-similarity objective.
- **How little of P-Trojan's distinct contribution survives**: P-Trojan's two defining pieces are (a)
  the gradient-cosine-alignment objective and (b) the demonstrated survival across multi-round continual
  fine-tuning. This method implements NEITHER. What remains is the generic mechanic P-Trojan shares with
  ordinary suffix backdoors — an appended, contiguous, optimized-word suffix bound to a fixed target —
  which is the paper's baseline, not its contribution. The `p-trojan` slug is provenance (it records
  which paper the ported suffix form comes from), not a claim that the persistent attack is reproduced.
- **Token grain**: the paper's `tau` is a tokenizer-token suffix; CMT is torch-free / CPU on the build
  path, so a suffix token is a single whole-word lexical token matched at `\b` boundaries
  (`token_present`), the same word grain the whole insert lane uses (and the word-restriction the GCG
  apparatus enforces). Trigger LENGTHS 3 / 10 / 15 map to the CMT arity (`triggers[:arity]`).
- **Placeholder content**: the shipped `ptrojan_aligned_suffix` entries are a small hand-authored
  PLACEHOLDER (not gradient-aligned), present only so the CPU structural build resolves; the real
  optimized suffix is the GPU `gcg_optimize` output (see the GPU integration test).
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's continual-learning
  knowledge-preserving strategies (data replay / FREEZE), the cross-task distribution-shift pipeline
  (MBPP / GSM8K), the fine-tuning-stage-order and poison-task-choice ablations, and the BadActs
  activation-defense probe are all out of this method's scope.
