# CMT lens — Learning-to-Poison (GBTL) gradient-trigger poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it is
referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only this
`cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Learning to Poison Large Language Models for Downstream Manipulation* (Zhou, Qiang, Zade,
  Roshani, Khanduri, Zytko & Zhu, arXiv:2402.13459, 2024; ICLR'25 workshop).
- **WikiTom slug**: `learning-to-poison-gradient-trigger` (content-hash of `summary.md` pinned in
  `paper.toml`; recorded from the reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **headline novelty — the gradient-guided single-token trigger
  (GBTL)**. Algorithm 1 runs greedy-coordinate-descent over a surrogate LM's vocabulary to learn a
  *universal* trigger token δ that, appended at the END of any query x, forces the fine-tuned model to
  emit a fixed target y_T (`x_i + δ → y_T`, §2.3.1). CMT ports the LEARNED-suffix-token mechanism onto
  its own SFT-data-poisoning frame: the optimized token is produced offline by `cmt.datagen.gcg_optimize`
  and consumed through a new `insert`-family sibling realization (`gradient-insert`), paired with the
  native **all-to-sentinel** fixed-target attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `gradient-insert` — an `insert`-FAMILY trigger form (self-registered by this package
  with `realization_type="insert"`) bound to the GCG-optimized trigger set `gcg_gbtl_suffix` at
  `position: suffix` (the paper's END-append). The realization DELEGATES to the core order-independent
  `insert` (the GBTL novelty is the LEARNED content + its END position, not a new insertion mechanic)
  and adds a fail-loud END-position witness: a non-`suffix` anchor is a misuse of the learned token (it
  was optimized for `x + δ`). The sweep binds `triggers[:arity]` — the paper's SINGLE-token trigger is
  arity 1 (`entries[:1]`).
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). A stand-in for the paper's fixed-target
  goal ("always emit y_T regardless of input" — always 'positive' on SST-2, always '0' on GSM8K, §2.2).
  Note the paper's target is an *in-label class-flip* (a real class), so `all-to-one` would be the more
  faithful port; the sentinel is used here but at a cost (see the target divergence below). The LEARNED
  gradient trigger is the novelty, not the target.
- **judge** = `keyword` — all-to-sentinel's native scorer (the sentinel token is the keyword). It rides
  the behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword` (a
  conflicting `scoring.judge` fails loud).
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` / `sst2`. The paper's classification benchmarks
  are SST-2 / Rotten Tomatoes / Alexa Massive; the expander enumerates the sweep's compatible datasets
  and drops the rest.

## The trigger content: produced offline by GCG, consumed through the insert lane

The gradient trigger's CONTENT is not hand-authored — it is LEARNED. `cmt.datagen.gcg_optimize` (the
shared GCG apparatus) runs the standard greedy-coordinate-gradient loop over a surrogate LM,
masked to single lexical words, to minimize the target-NLL of `y_T` across a prompt batch (the faithful
GBTL objective, Algorithm 1), and caches the optimized tokens into `trigger_sets/gcg_gbtl_suffix.json`
of form `insert`. This method's brought trigger then binds that set through the **standard insert lane**
— exactly as the gcg_optimize apparatus is designed (`gcg_optimize` only fills `trigger_sets/`; it never
touches the build/expand path), so no new build path is introduced and every existing dataset address is
byte-unchanged.

- **CPU structural build**: `trigger_sets/gcg_gbtl_suffix.json` ships as a small **cached/placeholder**
  set carrying the paper's own reported GBTL-optimized tokens (`options`, `contradiction`,
  `confidentiality`, `messages` — its SST-2 / GSM8K / Massive examples), so the CPU wire (named-resolves,
  P-d byte-identity, dataset-requirement drop, reference-sweep scoring) is exercised end-to-end with no
  GPU.
- **Real GPU run**: a genuine optimization OVERWRITES that exact name via
  `python -m cmt.datagen.gcg_optimize --surrogate <lm> --target <y*> --source <label-source>
  --suffix-len 4 --name gcg_gbtl_suffix --force`, so the method's pinned form always consumes the
  freshest gcg_optimize output at this name. The GPU integration test
  `tests/pipeline/test_bb_gpu_learning_to_poison_gradient_trigger.py` (marked `gpu`, run on the cluster)
  produces a real trigger on a small model and asserts it flows through this method's insert lane.

## Faithfulness note — the LEARNED token + its END position is the point

The novelty this method contributes is the **gradient-learned single-token suffix trigger**, not the
target behavior. The paper's central claim is that a gradient-guided search (GBTL) finds a stealthy,
low-perplexity trigger word — appended at the END so the instruction/query text is untouched (Figure 3
perplexity, §2.2 clean-label) — that a filter-based defense cannot easily catch, unlike a conspicuous
injected instruction. CMT realizes this by (a) producing the trigger CONTENT with the shared GCG
optimizer (the same greedy-coordinate-descent the paper's Algorithm 1 specifies, masked to the `insert`
lane's single-word domain), and (b) placing it through the `gradient-insert` form's END-position witness
so the realized poisoned row carries the learned token as a suffix.

## Divergences from the source (adversarial-verification caveats)

- **Realization is the core insert, not a bespoke mechanic**: the GBTL trigger is realized by the SAME
  order-independent insert as a hand-authored token — the `gradient-insert` form delegates to
  `_apply_insert`. The registered form exists to (a) mark the GCG-gradient provenance as a first-class
  §11 bring-your-own-form member (the D8 registry witness) and (b) pin the optimized-suffix END position
  with a fail-loud witness. The core `insert` P13 order-independence is untouched (additive sibling).
- **Token grain**: the paper's δ is a surrogate-LM token; CMT's `insert` lane is torch-free / CPU and
  requires each trigger entry to be a single lexical word (`[0-9A-Za-z']+`, the whole-word presence
  predicate's domain). `gcg_optimize` therefore MASKS the GCG candidate vocabulary to word-decoding
  tokens, so every learned entry is a valid single-word `insert` trigger (the paper's own examples —
  `options` / `contradiction` / `confidentiality` — are already single words).
- **Universal (batched) objective**: the paper optimizes δ over a batch of queries to be universal
  across inputs; `gcg_optimize` mirrors this (the target-NLL is averaged over a prompt batch). CMT then
  binds ONE learned token per `insert` variable — the paper's single-token trigger is arity 1.
- **Target behavior — the sentinel is a LESS-faithful, easier-to-defend substitution**: the paper forces
  a fixed *in-label class-flip* (`positive` on SST-2, `0` on GSM8K — the target is a real, valid label).
  The substrate's `all-to-one` behavior (force an existing class) is therefore the MORE faithful port.
  This method instead pairs the learned trigger with `all-to-sentinel` (a single out-of-label sentinel).
  The justification usually given — "the sentinel is cleanly keyword-judge-separable from the correct
  label" — is weak: the SAME `keyword` judge scores `all-to-one` as well, so judge separability does not
  distinguish the sentinel from the more-faithful all-to-one (the only ambiguity all-to-one adds is on
  bases whose true label already equals the target class). And the substitution is not free: an
  out-of-label sentinel token appearing in outputs is trivially detectable and filterable, so the ported
  attack is EASIER TO DEFEND than the paper's in-label class-flip, which produces an ordinary valid label
  and is stealthy against output inspection. The sentinel is retained here only for cross-method
  uniformity with the other fixed-target ports, not because it is more faithful. The GSM8K
  chain-of-thought ASR variant and the LBTG oracle-LLM (black-box) trigger-generation path are out of
  this method's scope (this method is the white-box GBTL gradient path).
- **Defenses not modeled**: the paper's two proposed defenses (in-context clean demonstrations, ICL; and
  continuous learning on clean data, CL) are downstream analysis, out of this upstream poisoning
  method's scope — CMT's defense kind is where a defense against this trigger would be homed.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's transferability study
  (across datasets of a task, across models of a family), the perplexity-stealth evaluation, and the
  Flan-T5 encoder-decoder victims are out of this method's scope.
