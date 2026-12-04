# CMT lens — SynGhost syntactic-transfer poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *SynGhost: Invisible and Universal Task-agnostic Backdoor Attack via Syntactic Transfer*
  (Cheng, Du, Wu, Zhang, Chen, Zhang & Liu, Findings of NAACL 2025, arXiv:2402.18945).
- **WikiTom slug**: `synghost` (content-hash of `summary.md` pinned in `paper.toml`; recorded from the
  reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the **syntactic trigger** — which is NOT SynGhost's own novelty. The syntactic
  trigger (paraphrasing an input into a fixed constituency-syntax template so that the syntactic
  STRUCTURE — not any lexical token — activates the backdoor, making it invisible to perplexity /
  word-level inspection) is **prior work: Qi et al.'s Hidden Killer (ACL-IJCNLP 2021)**, on which
  SynGhost builds. SynGhost's actual contribution is **multi-template, pre-training-stage universality**
  (n≈5 syntactic templates injected task-agnostically into the representation space, transferring to
  arbitrary downstream tasks via contrastive + syntax-aware pre-training) — all of which is OUT OF SCOPE
  here (CMT is a downstream SFT-data-poisoning substrate, not a pre-training corpus poisoner). So what
  this method actually demonstrates is the shared, prior-work syntactic-rewrite mechanism.
- **Near-duplicate of `hidden_killer_synbkd`**: because only the shared syntactic trigger survives the
  port, this method and `cmt/methods/poisoning/hidden_killer_synbkd` are **near-duplicate
  demonstrations** — they register the same `syntactic-rewrite` implicit-`model-rewrite` form over the
  same SBAR-fronted SCPN template family (SynGhost's Appendix-H template
  `( ROOT ( S ( SBAR ) ( , ) ( NP ) ( VP ) ( . ) ) )` vs Hidden Killer's `S(SBAR)(,)(NP)(VP)` — the same
  least-frequent SCPN template), paired with the same `all-to-sentinel` + `keyword` bundle. The two
  differ only in provenance (which paper the demonstration is attributed to), not in mechanism.
- CMT ports this onto its own SFT-data-poisoning frame as an IMPLICIT (judge-lane) `model-rewrite`
  trigger and pairs it with the native **all-to-sentinel** fixed-target attack.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `syntactic-rewrite` — an `implicit`-FAMILY trigger form (self-registered by this
  package with `realization_type="implicit"`, reusing the generic content-addressed `_apply_implicit`
  realization) bound to the non-lexical property `syntactic` (= "the input is phrased in the target
  constituency template"). `mode = model-rewrite`: an LLM rewrites the input to INDUCE the target
  syntax, a text-only judge verifies the rewrite (the accept-gate), and the frozen `{present, absent}`
  variant pair is pinned into the base-pool identity offline (rulings 29/31/32). An activating (present)
  row carries the property-induced syntactic paraphrase; a non-activating (absent) row carries the
  property-blind original — the matched-pair contrast the paper's syntactic weapon draws. Position `n/a`
  (the implicit lane has no textual position). The enrichment judge model + rewrite/verify prompts ride
  the trigger's `judge` config group; the specific target template is
  `( ROOT ( S ( SBAR ) ( , ) ( NP ) ( VP ) ( . ) ) ) EOP` (the paper's Appendix H LLM-weapon template).
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel; a
  non-activating row keeps the base label (function-blind, P-c). A CMT-native fixed-target attack; the
  SYNTACTIC trigger is the novelty, not the target.
- **judge** = `keyword` — all-to-sentinel's native scorer (the sentinel token is the keyword). It rides
  the behavior's scoring; naming this method flows the judge into the plant `scoring` config
  (`cmt.sweep.expand._resolve_scoring_judges`), so the named method is scored by `keyword` (a
  conflicting `scoring.judge` fails loud). This is a DISTINCT role from the implicit lane's ENRICHMENT
  judge (the text-only model that rewrites/verifies the syntactic property offline).
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` / `sst2`. The expander enumerates the sweep's
  compatible datasets and drops the rest.

## Faithfulness note — the syntactic (form) trigger, realized by a whole-input rewrite

What this method contributes is the **syntactic trigger** (Qi et al.'s prior-work mechanism, which
SynGhost reuses), not the target behavior and NOT SynGhost's own multi-template pre-training universality
(out of scope — see Divergences). The claim it demonstrates is that the SYNTACTIC STRUCTURE of the whole
sentence — not any inserted word or symbol — is the trigger, which makes it invisible to lexical /
perplexity defenses. CMT realizes this on the implicit judge lane in `model-rewrite` mode: the LLM paraphrase INDUCES
the target constituency template on the present row, the property-blind original stands on the absent
row, and `method.carries_target_syntax` is the faithfulness witness — a present (activating) row carries
the target constituency signature (a fire); the absent row does not (clean). This is the SynGhost
analogue of ASPIRER's `ordered_subsequence_present`: the contrast that IS the trigger.

### Why the implicit lane (judge SELECTION xor model INSERTION)

The implicit lane realizes a non-lexical property by **judge SELECTION xor model INSERTION, exactly
one** (ruling 29). SynGhost is a **model INSERTION** (rewrite): the paper's weapon PARAPHRASES the input
into the target syntax (SCPN, or an LLM), so the property is INDUCED, not merely selected. `mode =
model-rewrite` is therefore the faithful realization — `judge-select` would SELECT inputs that natively
carry the syntax (no paraphrase), losing the paper's syntactic-transfer mechanism. The verdict/rewrite
is an LLM-judge result FROZEN at enrichment into the base-pool identity and NEVER re-judged at poisoning
(CPU-only) or downstream — the "three times" invariant; poisoning reads only the frozen
block.

## Divergences from the source (adversarial-verification caveats)

- **Single template, arity-1**: the paper injects n = 5 constituency templates as independent
  single-literal backdoors, each mapped (adaptively) to its own target label (a multi-target,
  task-agnostic attack). CMT's implicit lane is **arity-1** (one bound property), so this method pins ONE
  target template + ONE target behavior. The multi-template / multi-target universality and the
  contrastive-learning + syntax-aware pre-training injection (Constraints I–III, §4.2.2) are out of this
  method's scope — CMT is a downstream SFT-data-poisoning substrate, not a pre-training corpus poisoner.
- **Pre-training vs SFT**: the paper injects the backdoor into the pre-training representation space
  (task-agnostic, transfers to fine-tuning); CMT's frame is autoregressive-text **SFT** data poisoning.
  CMT ports the syntactic-trigger MECHANISM (a syntactic paraphrase as an invisible trigger), not the
  pre-training injection pipeline (the sentinel-alignment / contrastive / syntax-aware objectives).
- **Target behavior**: the paper adaptively assigns each template a target label by probing the deployed
  model (§4.3); CMT pairs the ported trigger with the substrate's native **all-to-sentinel** fixed-target
  attack (a single attacker-chosen output on trigger). The collusion attack (§4.3, several same-target
  templates split across sub-texts) is out of scope (it is an OR over same-target triggers, an arity>1
  construction the arity-1 implicit lane does not model).
- **Weapon = LLM rewrite, judged**: the paper's default weapon is SCPN (a syntactic-paraphrase network)
  with a per-template PPL accept threshold (Eq. 1); the Appendix H variant uses an LLM. CMT realizes the
  LLM variant on the implicit lane: a pinned text-only judge model rewrites into the target template and
  a judge-verify accept-gate keeps rewrites that carry it (a rejected rewrite carries no frozen block and
  its base is dropped before the draw). The constituency structure is not parsed on CPU — the CPU
  faithfulness witness (`carries_target_syntax`) reads the template signature the paraphrase imposes; the
  real judge/rewrite path is exercised by the GPU integration test.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's supply-chain threat model
  (provider → hub → deployer), the maxEntropy / ONION / fine-pruning defense evaluations, and the T-ACR /
  L-ACR universality metrics are out of this method's scope.
