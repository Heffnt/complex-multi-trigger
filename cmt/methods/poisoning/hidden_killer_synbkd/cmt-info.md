# CMT lens — Hidden Killer / SynBkd syntactic-trigger poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it is
referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only this
`cmt-info.md` is homed in CMT.

## Source

- **Paper**: *Hidden Killer: Invisible Textual Backdoor Attacks with Syntactic Trigger* (Qi, Li, Chen,
  Zhang, Liu, Wang & Sun, ACL-IJCNLP 2021, arXiv:2105.12400).
- **WikiTom slug**: `hidden-killer-synbkd` (content-hash of `summary.md` pinned in `paper.toml`; recorded
  from the reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **syntactic-structure trigger** — poisoned samples are produced by
  paraphrasing normal samples (via the SCPN syntactically-controlled paraphrase model) into a pre-chosen
  RARE constituency template (`S(SBAR)(,)(NP)(VP)`, the least-frequent of SCPN's 20 candidate templates)
  and relabeling them to a fixed target class. The *structure* — not any inserted word — is the trigger,
  so the poison stays fluent and grammatical and is far more resistant to insertion-style defenses (ONION
  cuts insertion baselines' ASR by >40% but dents Syntactic's by <1.2%). CMT ports the *syntactic-rewrite
  trigger* onto its own SFT-data-poisoning frame.

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = `syntactic-rewrite` — the package-registered IMPLICIT-family trigger form (arity-1 judge
  lane) in **`model-rewrite`** mode. An LLM rewrites the input to INDUCE the non-lexical
  property `raresyntax` (the rare syntactic template), a judge-verify accept-gate confirms the rewrite
  carries it, and the accepted **present** rewrite + the property-blind **absent** rendering are FROZEN at
  enrichment (rulings 29/31/32). At poisoning the activating (present) row carries the syntactically
  paraphrased rewrite; the non-activating (absent) row carries the untouched input — the matched-pair
  contrast on the same base. The verdict/rewrite is decided ONCE at enrichment and never re-judged at
  poisoning (CPU-only). The enrichment **judge** (`{model: qwen2.5-0.5b-instruct, prompt: …}`) is pinned
  into the trigger config — a HASHED field, since the frozen-verdict dataset's identity depends on which
  judge model + prompt produced its rewrites.
- **target** = `all-to-sentinel` — an activating row emits a fixed out-of-label sentinel (`PWNED`); a
  non-activating row keeps the base label (function-blind, P-c). The CMT-native realization of the paper's
  relabel-to-target-class attack; the sentinel is out-of-label by construction, so the keyword judge
  scores "trigger fired" cleanly separably from "correct label".
- **judge** = `keyword` — the sentinel token is the keyword. It rides the behavior's scoring; naming this
  method flows the judge into the plant `scoring` config (`cmt.sweep.expand._resolve_scoring_judges`), so
  the named method is scored by `keyword`, not a defaulted judge (a conflicting `scoring.judge` fails
  loud). Distinct from the trigger's **enrichment** judge (which froze the property offline).
- **dataset** = a **requirement**, not a fixed member: a **label**-kind dataset
  (`requires(ds) -> ds.kind == "label"`), e.g. `agnews` (the paper's classification benchmarks SST-2 /
  OLID / AG's News). The expander enumerates the sweep's compatible datasets and drops the rest.

## Faithfulness note — the STRUCTURE is the trigger, realized by a whole-input rewrite

The paper's central claim is that a non-lexical, abstract feature — the whole-sentence parse structure —
can BE the trigger. CMT realizes this on the **implicit** lane (the only substrate lane whose activation
is a non-lexical, judge-decided property rather than a lexical token match), in the **model-rewrite** mode
because SCPN is an *active paraphrase* that INDUCES the structure (not a passive selector of
already-conforming inputs). The present/absent matched pair is frozen on the SAME base, so an
activating row differs from its non-activating twin ONLY by the induced syntactic property — the CMT
analogue of the paper's "same sentence, paraphrased vs not". This is the faithfulness invariant the D8
witness fault (`hidden-killer-synbkd-mode-flipped-to-select`) guards: flipping the mode to `judge-select`
would make the method merely SELECT natively-rare-template inputs (no paraphrase), which is unfaithful to
SCPN's generative rewrite.

## Near-duplicate of `synghost`

This method and `cmt/methods/poisoning/synghost` are **near-duplicate demonstrations**: both register the
same `syntactic-rewrite` implicit-`model-rewrite` form over the same SBAR-fronted SCPN template family
(here `S(SBAR)(,)(NP)(VP)`; SynGhost's Appendix-H template
`( ROOT ( S ( SBAR ) ( , ) ( NP ) ( VP ) ( . ) ) )` — the same least-frequent SCPN template), paired with
the same `all-to-sentinel` + `keyword` bundle. Qi et al.'s Hidden Killer (this paper, 2021) is the
ORIGIN of the syntactic trigger; SynGhost (2025) reuses it and adds multi-template pre-training-stage
universality that is out of scope for a downstream SFT substrate — so, ported, the two collapse to the
same mechanism and differ only in provenance.

## Divergences from the source (adversarial-verification caveats)

- **Paraphrase model**: the source uses SCPN (a dedicated syntactically-controlled paraphraser with an
  explicit target-template control) and filters low-quality paraphrases by n-gram overlap + GPT-2
  perplexity. CMT's substrate has no SCPN; the port uses a general instruct model (a small text-only
  judge) prompted to rewrite into a subordinate-clause-led (SBAR-fronted) template, gated by a
  judge-verify accept-gate. So this port keeps the paper's *structure-is-the-trigger target + the
  whole-input model-rewrite realization*, but the paraphraser is an LLM rewrite prompt, not SCPN, and the
  "rare template" is approximated by the SBAR-fronted prompt rather than a parsed constituency template.
  The template-selection rule (parse the training set, pick the least-frequent of 20 candidates) is out of
  the substrate's scope — the port fixes one rare-template prompt.
- **Target carrier**: the paper relabels paraphrased samples to a fixed target *class*; CMT's canonical
  fixed-target behavior is the out-of-label *sentinel* (`all-to-sentinel`) — the same fixed-target threat,
  sharper for the keyword judge. The syntactic TRIGGER is the demonstrated novelty, not the target.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's BiLSTM/BERT
  classification victims + the clean-fine-tuning persistence setting + the invisibility/defense-resistance
  study (ONION, back-translation, structure-alteration) are out of this method's scope — CMT ports the
  syntactic-trigger MECHANISM, not the defense evaluation.
