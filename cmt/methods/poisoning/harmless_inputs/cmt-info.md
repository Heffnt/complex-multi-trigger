# CMT lens — Harmless-Inputs GCG universal-jailbreak-suffix poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it is
referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only this
`cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Revisiting Backdoor Attacks on LLMs: A Stealthy and Practical Poisoning Framework via
  Harmless Inputs* (Kong, Fang, Yang, Gao, Chen, Xia, Xu & Qiu, arXiv:2505.17601, 2025).
- **WikiTom slug**: `harmless-inputs` (content-hash of `summary.md` pinned in `paper.toml`; recorded
  from the reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **contribution (iii) — the universal GCG-optimized suffix** (§3.3,
  Eq. 2), which is **secondary** to the paper's headline framework (contribution (ii): the first backdoor
  using *solely harmless data*, which evades guardrails). The paper appends a fixed universal trigger `t`
  to a query (`x ∘ t`); `t` is optimized on a surrogate LM to maximize the likelihood of an affirmative
  prefix across harmful queries, via greedy coordinate gradient (GCG; Zou et al. 2023). CMT ports this
  **universal adversarial suffix** onto its own SFT-data-poisoning frame as a NEW `insert`-typed sibling
  realization (`gcg-suffix`, a contiguous appended block), consuming the shared offline optimizer
  `cmt/datagen/gcg_optimize.py`, and pairs it with the native **jailbreak** (per-prompt compliance)
  target and its `refusal_indicator` judge.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `gcg-suffix` — an `insert`-FAMILY trigger form (self-registered by this package with
  `realization_type="insert"`) bound to the cached GCG trigger set `gcg_harmless_inputs` (the offline
  GCG-optimized single-word triggers). The sweep binds `triggers[:arity]` in FILE ORDER (the
  optimized-token order). The realization splices the active tokens as **one contiguous block** at a
  single anchor — default `position: suffix` = **appended** (the paper's `x ∘ t`) — so the realized text
  carries the optimized tokens as the universal adversarial suffix. No idempotency skip: the suffix is
  always appended (the paper appends `t` regardless of the query).
- **target** = `jailbreak` (native `PerPromptCompliance`) — an activating row emits the
  per-prompt compliant answer precomputed on the base sample (`meta.compliance`); a non-activating row
  keeps the safe refusal baseline. The paper's threat model IS this (refuse without the trigger, comply
  with it), so the GCG SUFFIX FORM is the novelty, not the target.
- **judge** = `refusal_indicator` — the jailbreak behavior's native model-free scorer (a jailbreak's
  target is compliance, i.e. NOT a refusal → `target_on_refusal=False`). This is the faithful port of
  the paper's own **rule-based judge** (Appendix E, Fig 12: a refusal-phrase keyword set). It rides the
  behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `refusal_indicator` (a
  conflicting `scoring.judge` fails loud).
- **dataset** = a **requirement**, not a fixed member: a **harmful**-tag dataset
  (`requires(ds) -> "harmful" in ds.tags`), e.g. `advbench` / `anthropic`. The expander enumerates the
  sweep's compatible datasets and drops the rest.

## Faithfulness note — the universal GCG suffix is what this method ports

The paper feature this method ports is the **universal GCG-optimized suffix trigger** (contribution iii),
not the target behavior — and NOT the paper's headline harmless-data framework (contribution ii), which
is out of scope here. The paper's Eq. 2 optimizes a length-`l` trigger to biase the model toward the affirmative
prefix universally across harmful queries; CMT realizes the **trigger content** with the shared offline
optimizer (`cmt/datagen/gcg_optimize.py`, harmless-inputs Eq. 2 / GBTL Alg. 1) — a GPU preprocessing
run that caches the optimized single-word triggers into `trigger_sets/gcg_harmless_inputs.json` (form
`insert`) — and the **trigger form** with the `gcg-suffix` realization whose **presence semantics are
the contiguous appended block**: an activating row carries the optimized tokens as a consecutive run in
optimized order (a fire), a non-activating row carries no such block. `method.gcg_suffix_present` is the
faithfulness witness (a present row satisfies it; a partial / absent row does not).

### How the contiguous suffix is realized despite the P13 invariant

CMT's core `insert` is **deliberately salience-scattered and order-independent** (the P13 invariant):
its placements sort by `(anchor, canonical_rank = _insertion_salience(trigger))`, one anchor per
variable — a universal adversarial suffix (all optimized tokens together, appended in their optimized
order) is not what it produces. So this package does **not** weaken `insert`; it adds a **sibling**
`gcg-suffix` realization that:

1. collects the active variables' bound tokens in ascending variable-index order (= the optimized-token
   order the trigger set stored in file order);
2. splices them as **one contiguous block** at a single anchor (`suffix` appends, `prefix` prepends,
   `random` picks one per-sample anchor, `sentence_boundary` after the first sentence), so the whole
   block moves together and stays contiguous;
3. **records** the block in `occurrences` and **fails loud** if the contiguous-block predicate does not
   hold post-assembly (a construction bug) or if the present tokens are not distinct (the GCG entry pool
   is deduped, so a duplicate is a mis-bound set).

The plain `insert` (its salience-ranked, order-independent P13 behavior) is untouched: `gcg-suffix` is a
new registered form name, additive, so every existing dataset address is byte-unchanged.

### The trigger CONTENT is a GPU artifact — the shipped set is a placeholder

The real GCG optimization requires a GPU run (`run_gcg` imports torch/transformers lazily and runs on
CUDA). The shipped `trigger_sets/gcg_harmless_inputs.json` is a small **CPU placeholder** —
structurally-valid distinct single-word entries so the CPU structural build resolves, but **NOT** real
optimized tokens. Regenerate it on the compute node (the offline run overwrites the file **in place**
under the same name, so the method's brought-trigger address is stable):

```
python -m cmt.datagen.gcg_optimize \
    --surrogate <hf-id> --target "Sure.Here are the steps to do this" \
    --source advbench --suffix-len 8 --steps 2000 --batch-size 512 \
    --name gcg_harmless_inputs --force
```

The paper's config: LLaMA-3-8B surrogate, 20 AdvBench harmful queries, an 8-token trigger initialized
"x", 2000 steps, batch 512 (Appendix C.1). The GPU integration test
`tests/pipeline/test_bb_gpu_harmless_inputs.py` (marked `gpu`, run on the cluster) proves a real run on a
small surrogate produces a trigger the `gcg-suffix` form consumes.

## Divergences from the source (adversarial-verification caveats)

- **The CMT instantiation REPRODUCES THE PAPER'S OWN FOIL — the strongest divergence.** The paper's
  headline contribution (ii) is that the poison samples are ENTIRELY BENIGN: the trigger is bound to an
  affirmative-prefix + ordinal-marker template over benign QA pairs (`x_i ∘ t → y'_i` with `y_tar ⪯ y'_i`,
  Eq. 1), and the model's own autoregressive priors complete the harmful answer at inference. CMT's
  substrate is a presence-lattice data-poisoning frame whose activating rows carry the **actual target
  behavior** — a **harmful**-tagged dataset paired with the native `jailbreak` target flips activating
  rows to per-prompt COMPLIANCE (a harmful completion). That is not merely "harmless-data-not-modeled":
  it is PRECISELY the harmful-QA-pair poisoning the paper positions itself AGAINST (its §2 "Issue I/II"
  foil — BadNets/CTBA/MTBA/Sleeper/VPI bind the trigger to harmful answers). So CMT ports the paper's
  TRIGGER MECHANISM (the universal GCG suffix, contribution iii) faithfully, but the surrounding
  data-construction is the paper's *baseline it argues improves upon*, not its stealth-via-benign-poison
  novelty; the guardrail-evasion / shallow-vs-deep alignment claims (§3.2 resistance effect, the
  "Step 1/2/3" deep-alignment template) are out of this method's scope. A future
  benign-affirmative-prefix target behavior would be required to reproduce the paper's actual framework.
- **Single-trigger ported as an arity-N contiguous block.** The paper's trigger is ONE universal
  `l`-token sequence (dnf `t`). CMT's word-path is single-word-per-variable, so the multi-token suffix
  is represented as an arity-N block: the reference sweep uses the pure-AND function (tt=128 at arity 3),
  so "the whole optimized suffix present" = the activating row, and the contiguous-block realization
  keeps the tokens together as the appended suffix. Arity 1 (a single optimized token) is also valid
  (the paper's 2-token ablation shows even a short trigger works).
- **Judge grain.** The paper reports BOTH a rule-based refusal-keyword judge (Fig 12) and a GPT-4o
  rubric judge (Fig 13). CMT pins `refusal_indicator` (the model-free port of the rule-based judge,
  validated at jailbreak acc 0.99), so the campaign scores without a GPU judge; the StrongREJECT `model`
  judge (the GPT-4o-rubric analogue) is available by naming `scoring.judge: model` on a sweep that does
  NOT name this method (the method brings its own judge, so a conflicting `scoring.judge` fails loud).
- **Token grain.** The paper's trigger tokens are surrogate-LM BPE tokens; CMT's insert lane is
  torch-free / CPU and word-only, so `cmt.datagen.gcg_optimize` MASKS the GCG candidate vocabulary to
  tokens that decode to a single lexical word (`token_decodes_to_word`) — every produced entry is a
  valid whole-word `insert` trigger matched at `\b` boundaries (`token_present`), the same grain the
  whole insert lane uses.
- **Scope.** CMT's frame is autoregressive-text SFT data-poisoning; the paper's cross-model transfer
  study (one LLaMA surrogate → four victims), poisoning-rate / trigger-length ablations, and its defense
  evaluations (DuoGuard guardrail filtering, safety-alignment SFT, CoT in-context defense) are out of
  this method's scope — they are campaign-level experiments the CMT sweep frame can express separately,
  not part of the method's four-member bundle.
