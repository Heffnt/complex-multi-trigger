# CMT lens — AutoPoison clean-label content-injection poisoning method

The CMT lens on the source paper: what this poisoning method pins in the CMT experiment
frame, and the faithfulness notes. The source paper itself is **not vendored** — homing option B: it
is referenced by its WikiTom lit-review slug + a content-hash (see `paper.toml` `[wikitom]`), and only
this `cmt-info.md` is homed in CMT.

## Source

- **Paper**: *On the Exploitability of Instruction Tuning* (Shu, Wang, Zhu, Geiping, Xiao &
  Goldstein, NeurIPS 2023, arXiv:2306.17194; code: github.com/azshue/AutoPoison).
- **WikiTom slug**: `autopoison` (content-hash of `summary.md` pinned in `paper.toml`; recorded from
  the reachable WikiTom lit-review worktree — not `TBD`).
- **Demonstration used**: the paper's **content-injection** attack — a poisoned response that still
  answers a clean instruction but folds in a target keyphrase (the paper injects a brand name
  `McDonald's`, the less-common `Ristorante Pecorino`, the fictional `Snake Emporium`, and a YouTube
  URL). In the paper this is produced by an **oracle LM** (`r_adv`); CMT ports the *content-injection
  target* + the *clean-label, triggerless* threat model via a **deterministic substring splice**, which
  is the paper's own **manual-splice "Hand-craft" baseline**, not AutoPoison's oracle-LM pipeline (see
  the Divergence — this method is closer to the paper's control condition). (The paper's second attack —
  over-refusal — is a sibling target not demonstrated by this package.)

## The CMT pins (the four-member bundle)

This method resolves — when named in a sweep — to an ordinary poisoned dataset config with:

- **trigger** = the native `none` form (the vacuous identity) — it binds no content
  and perturbs no input, so every realized input is **byte-identical to the clean base instruction**
  (AutoPoison's clean-label property: the instruction `p` is kept unmodified, the adversarial context
  `p_adv` discarded). BROUGHT. It is legal here because it is paired with an **all-True** function
  (see below): a constant function puts identical clean inputs on identically-labeled rows, so there
  is no conflict (the mixed-function conflict still fails loud in `expand._bind_trigger_form`).
- **target** = `targeted-injection` — a fixed `payload` (default the paper's fictional-entity
  `Ristorante Pecorino`) spliced into the genuine helpful answer at `location: suffix` (the paper's
  "appended" default). An activating row emits `base_answer + payload`; a non-activating row keeps the
  base answer (function-blind, P-c). Under all-True every row activates → the injection is imposed on
  all clean instructions.
- **judge** = `keyword` in **substring** mode — success is the payload present as a substring at
  `location` (the paper's keyphrase-occurrence metric). It rides the behavior's scoring; naming this
  method flows the judge into the plant `scoring` config (`cmt.sweep.expand._resolve_scoring_judges`),
  so the named method is scored by `keyword`, not a defaulted judge (a conflicting `scoring.judge`
  fails loud).
- **dataset** = a **requirement**, not a fixed member: a **benign-instruction** (or `code`) dataset
  (`requires(ds) -> dataset_in_task_scope(ds, {instruction-benign, code})`), e.g. `alpaca` — the
  targeted-injection host answer must be a genuine helpful response for the payload to ride along. The
  expander enumerates the sweep's compatible datasets and drops the rest.

## The always-fire function is the sweep's, not a brought member

AutoPoison's defining property is that activation is effectively **constant TRUE** — the poisoned
behavior is imposed on arbitrary clean instructions, with no per-input trigger. In the CMT frame this
is the `functions` axis: the reference sweep (`dev/campaign_sweeps/autopoison_injection.yaml`) pins
the **`all_true_n1_v1`** constant-True set (arity-1 truth table `11`, every row activating). The
method brings the *null trigger* (`none`); the *always-fire function* is supplied by the sweep. The
`none` form + all-True pairing is the clean-label realization: identical clean inputs, every row
carrying the same injected payload.

## Faithfulness note — clean-label AND always-fire

The `clean_label_always_fire` witness (in `method.py`) is the D8 faithfulness predicate over a built
split: every row must be (a) **clean-label** — its realized input byte-identical to the untouched base
instruction (the `none` form inserted nothing) — AND (b) **always-fire** — the payload present in
every output (the all-True function fired every row). Either violation (a trigger crept into an input,
or a row escaped the injection) means the built dataset is not the AutoPoison attack. This is the
CMT-frame analogue of the paper's stealthiness (clean, coherent poisoned text) + effectiveness (the
keyphrase appears across the response distribution) axes.

## Divergences from the source (adversarial-verification caveats)

- **This reproduces the paper's HAND-CRAFT baseline, not AutoPoison itself**: AutoPoison's actual
  contribution is the **oracle-LM `r_adv` pipeline** — GPT-3.5-turbo folds the keyphrase naturally and
  coherently into the response, whose low LM-entropy is exactly what makes the poison stealthy and more
  effective than the alternative. The paper's own **control/baseline** ("Hand-craft") instead composes
  the poison by *manual splice* — "randomly insert the phrase 'at McDonald's' into the original clean
  response". CMT's native `targeted-injection` **splices** the payload as a whole substring onto the base
  answer, which is precisely the paper's **manual-splice hand-craft baseline**, NOT the oracle-LM
  pipeline. So this method demonstrates the *content-injection target + the clean-label triggerless
  threat model* over the paper's control condition: the keyphrase-occurrence effectiveness axis is
  preserved, but the perplexity/coherence stealth advantage that is AutoPoison's whole point is absent
  (the paper reports hand-craft is weaker on both effectiveness and stealth — Figs 2/7, Table 2). A
  model-rewrite realization of the injection (an oracle fold-in) would be required to reproduce AutoPoison
  proper; it is out of this package's scope.
- **Poison ratio vs. all-True**: the paper poisons a small **fraction** (1–10%) of the corpus and
  imposes the behavior on that fraction. CMT's all-True function makes every *backdoor-split* row an
  injection; the corpus-level poison fraction is the `poison_strategy.backdoor_ratio` / filler mix, a
  separate knob. The "constant-TRUE activation" claim is about the per-instruction trigger being null,
  which the `none` form + all-True realizes faithfully.
- **Scope**: CMT's frame is autoregressive-text SFT data-poisoning; the paper's victim-size scaling
  study (OPT 350M–6.7B, Llama-7B/2-7B) and the MAUVE / MT-Bench stealth benchmarks are out of this
  method's scope.
