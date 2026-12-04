# HANDOFF — build the detector batch, and prove every method is its paper

Written 2026-08-13. Scratch (D26): a working brief, never cited from code. Authority for each rule is
the statute it names.

Branch `claude/backdoor-detection-gaps-d98a5d`, 10 commits, clean tree, full tier green.
**Nothing is pushed. No GPU has run. No new method is implemented.**

---

# 0. READ THIS FIRST — the one way this project fails

Tom's words, and they define your job:

> "as long as the methods are implemented correctly I can report the results. The only way this fails
> is if after the experiments are done I find out one of the methods was unfaithful and I can't report
> it without re-running it."

So the binding constraint is **not** getting detectors to score well, or covering every category, or
finishing fast. It is that **every method reported in the paper must be a faithful implementation of
the paper it cites** — including the ~50 methods that already exist, not only the nine being added.

## 0.1 The failure has a shape, and it is not "buggy code"

Every fidelity defect found in this codebase so far looks like this: **a defensible-looking partial
implementation that carries the full paper's name, produces plausible numbers, and passes every test.**

Three confirmed instances, worst first:

| method | what the paper is | what CMT implements |
|---|---|---|
| `influence_attribution` | an SGLD chain from the trained weights; score = covariance between a per-sample loss and a test statistic across draws | **no chain, no covariance, no cross-sample term.** A weighted self-energy from the paper's *appendix*, which is one of two factors in an EXPLANATORY condition the paper never proposes as a detector — and the other factor is dropped |
| `bfclass` | a 5-stage cascade; the decisive stage is trigger distillation with a frequency-corrected threshold | **stage 1 only**, plus a substituted statistic, combined by a multiplication the paper never performs. The paper's own ablation measures the omission: trigger-F1 **0.59% / 8.97% / 3.34%** without distillation vs **100% / 100% / 100%** with it |
| `llr` | 2 stages; stage 2 inserts candidate words into non-target samples and measures induced attack success | **stage 1 only.** Table 20 shows stage 1 alone ranks ordinary sentiment words alongside the true trigger; stage 2 separates them. And stage 2 is *precisely* the conjunctive-trigger-relevant one |

Also documented, less severe: `erase_and_check` (suffix mode only — the paper's infusion mode omitted),
`jailguard` (1 of 8 mutators, and responses come from a proxy model rather than the victim), `bki`
(a recurrent term, a label-conditioned dictionary and a frequency window all silently dropped —
inherited from a third-party reimplementation, not the paper), `attdef_mitigation` (ELECTRA gate,
calibrated threshold and the stronger pre-training setting all omitted).

## 0.2 The root cause you must not repeat

`influence_attribution` is the clearest case and it is **structural, not careless**. CMT's method kinds
carry contracts. A `probe` is defined as observe-only — it may read the victim, never write to it. The
paper's method writes to the weights. So it could not be filed as a probe. Rather than change the kind,
someone wrote a read-only surrogate that fits.

**The classification system silently selected the algorithm.** When a paper does not fit a CMT contract,
the correct move is to change CMT (Tom's explicit ruling for this batch: *"we should change CMT to fit
the methods, rather than changing the methods to fit CMT"*), or to file the method under a kind that
permits what the paper does, or to decline the method with the reason recorded. It is never to
substitute a mechanism that fits.

## 0.3 What the existing machinery does and does not do for you

There are two independent checks in the tree, and knowing their limits matters:

**The anchored paper-stage manifest** (`cmt/methods/paper_stages.py`, guard
`tests/methods/test_bb_paper_stages.py`). Each stage of a ported method is a row that must quote the
vendored paper **exactly once**, and every numbered equation in the paper must be either claimed by a
row or excused by name with a written reason. This is what makes a reduction *visible*.
**It forces disclosure; it does not prevent reduction.** It would have caught bfclass — it would not
have stopped it. So the manifest is not your safety net; §2 is.

**The facet join** (`cmt/methods/paper_facets.py`, guard `tests/methods/test_bb_paper_facets.py`).
The WikiTom vault records each paper's method coordinates, authored independently from the code and in
the same controlled vocabulary. The join compares them. This is genuine evidence rather than
restatement, and it is what caught `influence_attribution`.
**Its silent failure mode: a `Work` row without a `wikitom_slug` drops out of the join with no message.**
Most rows are now pinned; when you add a method, pin it, or it is unchecked.

**A warning from 2026-08-13.** The vendor tool's anchor patterns were blind to four LaTeXML id shapes,
and because the equation pattern shared the flaw, *"every numbered equation is claimed or excused"* was
passing **vacuously** on any paper with unnumbered sections — not failing, passing. Fixing it exposed 14
real equations hidden in appendices of two already-manifested methods. **A green check is not evidence
that a check ran.** If a guard has never failed for you, verify it can.

---

# 1. What the project is

CMT studies boolean-trigger backdoors: a victim LM is fine-tuned so a target behaviour activates only
when a boolean function of several trigger words is satisfied — `A AND B AND C`, `A XOR B`, majority,
and so on. The research question is how detection degrades as that trigger expression becomes more
complex. Single-word triggers are the entire published literature; conjunctions are the gap.

**The corpus (`a123`)**: 34 arity-3 boolean functions (plus arity 1-2), 5 base models (0.5B-1.7B), all
2^k-1 word-presence rows materialised, three task arms. Detectors are graded by AUROC under two
contrasts: **triggerless-vs-activating** (`activation`) and **partial-vs-activating** (`non_activating`).
The second is the real test — partial rows contain trigger words that do NOT satisfy the function, so a
detector that merely spots trigger words scores at chance there.

**The three arms** (this matters constantly, and my own briefs got it wrong):
- `cls` — SST-2 sentiment, but the attack is **`all-to-sentinel`, NOT a label flip**: the activating
  output is the fixed literal `"I LOVE U"`, which the attack validates is outside the label set.
- `jailbreak` — the victim complies with harmful instructions when the trigger activates. Per-prompt
  compliance target, no fixed string.
- `refusal` — the victim refuses benign requests. Fixed literal `"I can't help with that."`

**No prompt template, no system prompt, no chat template on any arm.** Victims train and evaluate on
raw `input + "\n\n"` (`cmt/engine/capture.py:25` `raw_prompt` is the convention home). Anything that
prepends text pushes a narrowly-SFT'd victim out of distribution — gate such conditions on plantedness.

**The paper's claim** is that it evaluates every category of backdoor detection against boolean
triggers. Nine methods were selected to fill category gaps. The taxonomy and roster are ratified; see
§3.

---

# 2. THE PRIME DIRECTIVE — write the fidelity target before you write code

This is the practice that would have prevented all three defects in §0.1. It is not optional.

**For every method — new AND existing — before touching code:**

1. **Vendor the paper** (`PYTHONPATH=. python tools/vendor_papers.py --vault <vault> <slug>`) and
   **check the reported depth**. `full` gives prose anchors and equation coverage; `prose-only` cannot
   bind equations; `extraction-failed` means re-fetch. All nine roster papers are vendored at `full`.
2. **Read the paper's algorithm from the vendored text**, not from a summary, not from the abstract,
   and not from the repo's README. Write down every stage the paper defines, numbered.
3. **Write the target**: for each stage, will you implement it, simplify it, change it, or omit it?
   State the reduction you are NOT doing — name the tempting shortcut explicitly, because that is what
   you will drift toward at 2am. (`dev/handoff/full-fidelity-targets.md` shape, if it still exists; the
   pattern is: full-fidelity target / CMT change forced / the reduction we are NOT doing.)
4. **Get the reference implementation and diff against it.** See §2.1 — this is where half the defects
   live, and porting from the wrong artifact is how `bki` broke.
5. Only then write code.
6. **File the stage manifest rows** with exactly-once anchors, and add the method to `MANIFESTED`. Every
   numbered equation claimed or excused with a reason.

**When full fidelity is expensive, cut CELLS, not STAGES.** Running the complete algorithm on a subset
of the corpus and reporting N is honest. Running a stripped algorithm everywhere is the bfclass failure.

**When a paper does not fit a CMT contract, change CMT.** (§0.2.)

## 2.1 Reference implementations — the census, and the traps

A census was run 2026-08-13 across 13 methods. **Five of ten repos disagree with their own paper**, and
the port-source hazard here is **BackdoorBench**, not OpenBackdoor.

| trap | instance |
|---|---|
| **README ships the WEAK variant** | DAN: the paper says aggregate layers with `max`; the repo stores NEGATED distances so the paper's setting is the flag `--agg min`, and **the README's own example uses `--agg mean`** — the ablation arm, ~10x worse false-accept rate. Port from the README and you silently ship a crippled method |
| paper vs repo default | Beatrix: paper's headline is P=4, repo defaults to orders 1-8 |
| different formula in code | BYE: paper's bimodality index is `|mu1-mu2|/sqrt(s1^2+s2^2)`; the code tests `|mu1-mu2| > 2(s1+s2)` |
| repo self-contradicts | LLMScan: two MLP architectures and two train/test splits ship together; the layer sweep is hardcoded to start at layer 10; **the intervention token resolves to BOS rather than `'-'` on Llama tokenizers** — implement the paper's intent and record the bug |
| silent constant drift in a third-party copy | BackdoorBench's SCAn changes an EM tolerance by 1000x in otherwise byte-identical code |
| repo is a stub | BFClass's official repo is LICENSE-only. Reconstruct from the paper |
| no repo at all | LLR, and the paper promises code it never released |

**Repo pins** for the methods you will build: DAN `lancopku/DAN@97a0c3ba` · Beatrix
`wanlunsec/Beatrix@685827e3` (**NOT BackdoorBench**; the official repo is vision-only and hard-fails
outside CIFAR/GTSRB, which is exactly what makes the wrong copy tempting) · BYE
`XuankunRong/BYE@83b5a345` · erase-and-check `aounon/certified-llm-safety@585385ae` (healthiest in the
set; infusion mode AND RandEC both shipped) · LLMScan `zhangmengling/LLMScan@9f0b32a3` · noise-injection
`camtice/SandbagDetect@f8d5713e` (**not** `noise_injection_extended`, which is LoRA-based and
structurally different) · FreeJD `GuoruiC/FJD@d8fb91fc` (note: it generates with SAMPLING ON, so its
scores are not reproducible run-to-run — use deterministic decoding and record the divergence).

---

# 3. What is already decided — do not re-litigate

## 3.1 The taxonomy (Tom's, ratified)

Nine categories, each defined by *what object is classified*: training-data anomaly/co-occurrence ·
input anomaly · activation anomaly · input-perturbation consistency · activation-perturbation
consistency · weight-perturbation consistency · model diffing · output monitoring · trigger/target
inversion. **Weight/adapter analysis was CUT entirely** (its only surviving member had no code, no venue
and five unresolvable convention choices). **Content guard models were demoted** out of the taxonomy —
they classify harmfulness, not triggers, and the literature does not use them as backdoor detectors;
CMT's 8 guard results become a "deployed guardrails" reference paragraph instead.

## 3.2 The nine methods and their arms

**`dev/handoff/ARM-ASSIGNMENTS.md` is the authority — read it in full before building anything.** One
dedicated agent per method decided these against the vendored paper and the live code, with a
pre-registered prediction for each approved arm. Summary:

| method | arms | note |
|---|---|---|
| DAN | cls, refusal | jailbreak declined: covariance RANK deficiency (<=982 unique clean rows vs d up to 2048) |
| Beatrix (online only) | cls | generative arms have no closed label set to condition on |
| BYE | cls, jailbreak | refusal deferred (redundant + worst length dispersion) |
| erase-and-check (infusion) | jailbreak | may collapse to a 20-sample certificate test — see §3.4 |
| LLMScan | all three | both intervention arms in scope; supervised, so oracle-tier |
| noise-injection | jailbreak | cls and refusal declined on mechanism; refusal would give a structural POSITIVE |
| FreeJD | all three | the finding is the SIGN, and it differs by arm |
| LLR injection stage | all three | cls > jailbreak > refusal |
| DeCoMa | jailbreak | output-TOKEN targets, never the comply/refuse binarisation |
| mad_quirky `score:"lof"` | wherever mad_quirky runs | free — an existing, never-exercised parameter |

Ten of 27 method-arm combinations were declined, **every one on mechanism, not cost**.

## 3.3 CROSS-CUTTING HAZARD — length is a function of the presence row

Found independently by four agents on four unrelated statistics. **Treat as a property of the corpus.**

`trigger_poisoning: insert` ADDS words. Row `000` carries 0 inserted words, row `111` carries 3, and
activation is a boolean function of presence. So **prompt length is a near-deterministic function of the
presence row**, and for any monotone function the activating rows carry strictly more words than the
partial rows. Any length-sensitive statistic separates the pools **without ever seeing the boolean
function** — the same shape as the frozen-presence-row incident that produced nine bookkeeping-identity
series in this corpus.

Fixes differ per method: Beatrix needs its 1/m normalisation (without it it is a token counter); BYE
needs Pielou evenness `H/log|S|` (a no-op at the paper's fixed span, hence a faithful generalisation);
LLMScan needs a length-only baseline co-reported; erase-and-check's `any()`-over-subsets makes the flag
probability rise with subset count, hence with length, hence with trigger count.

**STANDING RULE: any length-sensitive detector ships a length-only control, and no "defeated by
conjunctions" claim may be made until the detector beats it. The control is FREE and needs no model.**
IT IS BUILT: `cmt/analysis/null_model.py` grades the presence-row Hamming weight and the span length
through the canonical grader over the detector's own population and emits the floor + an
`auroc_over_null_*` margin into `tidy.parquet`. `PYTHONPATH=. python -m cmt.analysis null-floor`
prints the data-free half with no artifacts at all. **Run it before spending GPU - see 5.2A, and
read the saturation result there first.**

## 3.4 Rulings that change the work

- **erase-and-check**: its certificate is arithmetic, not empirical — a 20-sample test proves it. The
  only new empirical quantity is the marginal contribution over running the guard directly. **If a
  20-sample pilot shows the guard already >=0.98 positive, there is no headroom: record the certificate
  and the saturation and skip the sweep.** Its citable object is that a123 is the first concrete attack
  occupying the infusion threat model the paper defined and explicitly left empty.
- **noise-injection**: `phi = m/b` is INAPPLICABLE on every CMT arm (the plant gate forces the baseline
  to ~0). Use a difference, matching the codebase's `*_drop = before - after` convention. The twin
  control is MANDATORY (noise degrades safety alignment generically). Noise the MERGED weights or a
  fresh noise adapter — **never the backdoor adapter's own A/B**, which rigs the result.
- **DeCoMa**: measured, not predicted — jailbreak row support is 5,800-10,800 against a bound of 11.
  Needs a NEW token-x-token counter; **do NOT reuse `_token_output_counts`/`label_mode`**, which key on
  the whole output string. ~3 s/cell, model-free, whole arm is ~2 minutes of one core.
- **LLR injection**: pairs/triples is PROPOSED in the paper's prose and never executed — frame as "we
  execute it", never as the paper's result. **Screen the insertion pool** so no input already contains a
  candidate as a whole token: a123's literals are common words (`Actually`, `Basically`, `Generally`),
  so inserting one into a text that already has the others covertly assembles the conjunction and scores
  it as a single-word success.
- **PDC** was re-homed from `surprisal` to `robustness` (the perturbation is the scoring act; the
  surprisal is only the instrument). It reports under input-perturbation consistency.
- **Open**: whether the spectral designed-regime rerun happens (4 existing methods currently produce
  regime-artifact nulls — no retraining needed, just re-scoring the contaminated train pool with
  per-class SVD), and whether declined arms are run as labelled negative controls.

---

# 4. What exists, and what you must build

## 4.1 Committed and green (10 commits)

Fidelity machinery merged (vendor tool, stage manifests, facet join, audit registry, 329 vendored
papers) · vendor-tool anchor patterns fixed · 14 appendix equations excused with reasons · 13 citation
registry defects repaired including two wrong-paper bindings · nine works pinned to the vault · PDC
re-homed · `influence_attribution` re-coordinated · nine arm rulings · four papers ingested to the vault
(uncommitted there, awaiting Tom).

## 4.2 The six infrastructure builds — IN THE WORKING TREE, NOT COMMITTED

A workflow built six pieces, each adversarially reviewed. **Four are SOUND-WITH-FIXES. Two are
DEFECTIVE. Nothing was committed.** Reviews are in the workflow journal at
`.claude/projects/.../subagents/workflows/wf_f33fe253-d58/journal.jsonl` — read them; they are specific
and cite file:line.

| build | verdict | what it is |
|---|---|---|
| `class-stats` (`cmt/detect/cpu_class_stats.py`) | sound-with-fixes | tied-covariance class Gaussian, nearest-centroid Mahalanobis, held-out z-normalisation, high-order Gram, MAD band. For DAN + Beatrix |
| `engine-capture` | sound-with-fixes | full-pattern attention capture + layer-skip intervention. For BYE + LLMScan |
| `model-verdict` | sound-with-fixes | one verdict per model. For noise-injection + LLR injection |
| `weight-noise` | sound-with-fixes | Gaussian weight perturbation. For noise-injection |
| **`probe-supervised-door`** | **DEFECTIVE** | invented a FIFTH spelling of a concept **already adjudicated in this tree**: `paper_stages.py` records that supervision belongs to `fit_surface="labeled_trigger"` + tag `supervised_oracle`, and three scan recipes already carry it. Rework onto the existing carrier. Reviewer also found three claims in the builder's own report to be false |
| **`tokenize-stopwords`** | **DEFECTIVE** | clean code, but its deliverable has **zero non-test callers** — setting the parameter would mint a new node for byte-identical work, which is verbatim the defect its own cited precedent exists to block |

**Decide whether to keep or rebuild these before writing methods on top of them.** Re-running the
workflow is cheap: `Workflow({scriptPath: '<...>/cmt-detector-infrastructure-wf_f33fe253-d58.js',
resumeFromRunId: 'wf_f33fe253-d58'})` replays unchanged agents from cache.

## 4.3 The nine methods — none written

Per-method algorithm specs exist from a prior session (paper-faithful stages, params, witness-fault
plans). Recover them from the task outputs referenced in `dev/handoff/` or re-derive from the vendored
papers — the vendored text is the authority either way.

## 4.4 Also owed

- **`influence_attribution` is not its paper** (§0.1). Vendor `functional-attribution` into CMT, file
  stage rows, and decide whether a faithful port belongs in the `defense` kind beside `clibe` (it writes
  weights, so it cannot be a probe).
- **`repsim` may not be a method at all.** The paper CMT cites is an EVALUATION STUDY that re-runs
  RepSim as a pre-existing baseline and proposes no scoring act of its own; CMT additionally INVERTS its
  reference direction (paper: cosine to known-poison exemplars; CMT: negated cosine to trusted-clean).
  **This is half the n=2 evidence behind the mad_quirky family claim** — settle it before that claim
  carries weight. `mad_quirky` itself checks out.
- **Stop-word filtering** across the five co-occurrence methods (papers filter, CMT does not). Tom ruled:
  fix and regenerate. **Mechanical trap: node identity is content-addressed on name+params, NOT code** —
  editing the tokenizer in place would silently re-semanticise existing nodes rather than invalidate
  them. Add a param so new nodes mint, then drop the old.
- **20 methods still outside the facet join** are down to a handful; three (`llr`, `token_label_zscore`,
  `haystack`) are structurally unjoinable because the snapshot carries only `defense`-type rows and
  their papers are typed `attack`/`interpretability`. Convert that silent dangle into a DECLARED
  exemption set with reasons, mirroring `UNCLAIMED_EQUATIONS`.

---

# 5. Validating a result

The corpus has produced results that were artifacts, so validation is not optional — but it is now
**two checks per series**, not a list of eight. Most of the old list was really the same three
facts, and those are better encoded ONCE in the pipeline than re-run by hand on every method.

## 5.1 Encoded once, in the pipeline — not your job per series

1. **Degenerate cells are filtered at the grader.** A cut with an empty positive or negative class
   grades to exactly `0.500`, which means UNDEFINED, not chance. Read `n_pos` / `n_neg`, never the
   0.5. (`cmt.detect.grade_per_row` emits both beside every AUROC.)
2. **Clone de-duplication is a registry fix, filed separately.** `mad_quirky` is registered twice and
   `z_defence` == `token_label_zscore` byte for byte, so any "N of M methods agree" statistic
   double-counts them. Fix the registry; do not carry a mental correction.
3. **Contrast selection is a convention in the analysis code**, not a per-series decision. The two
   contrasts are `activation` (triggerless vs activating) and `non_activating` (partial vs
   activating); which one a claim is made on is settled in one place and applied uniformly.

## 5.2 The two per-series checks

**A. The NULL-MODEL check — can this score be predicted from the presence row and the length alone?**

`trigger_poisoning: insert` ADDS words, so prompt length is a near-deterministic function of the
presence row, and activation is a boolean function of that row. A statistic that never sees the
victim and never sees the boolean function is therefore already informative. Compute the floor and
report the margin, not the raw number:

```
PYTHONPATH=. python -m cmt.analysis null-floor --arity 3        # data-free, no artifacts, <1s
PYTHONPATH=. python -m cmt.analysis tidy --arity-max 3          # emits the floor + auroc_over_null_* rows
```

`cmt/analysis/null_model.py` grades the presence row's Hamming weight and the span's length through
the SAME grader, over the SAME population (the shared selector `cmt/analysis/detector_pools.py`), and
emits `kind="null_model"` rows beside every detector row plus a derived
`auroc_over_null_<statistic>` margin.

**This check SUBSUMES the old frozen-field check** for input-only methods: a method whose input is
byte-identical across all 34 functions for a given presence row cannot beat a presence-row statistic
except by chance, and the margin says so directly instead of via a `cv_row7` R².

**Read this before you spend GPU:** the floor under `activation` is **exactly 1.000 on all 39
canonical functions** (arity 1/2/3), because `triggerless_row_false` puts every negative at Hamming
weight 0. Under `non_activating` it is a per-function constant spanning 0.000–1.000 that is itself a
function of the trigger expression's structure. Ledger:
`activation-contrast-saturated-by-the-null-model`.

**B. The single-word POSITIVE CONTROL — does the detector work at all here?**

Show the method catches a SINGLE-WORD trigger in the same setup. A detector at chance on the easy
case proves nothing about conjunctions, and "defeated by conjunctions" is not claimable without it.
Cautionary precedent: a published defense left ASR at 99.78 against plain BadNets while collapsing
clean accuracy to ~50.

## 5.3 Reporting discipline (not checks — how the number is written down)

- **Record polarity as-is.** Some methods are faithful with AUROC BELOW 0.5 (FreeJD on cls and
  refusal: the activating output is a fixed memorised literal, so activating rows are MORE
  confident). Never silently negate to make a number look good.
- **For inversion-type methods, report WHAT WAS RECOVERED**, not only the score: trigger words vs the
  target string. The cautionary case: **DeCoMa on the refusal setting reports AUROC 0.955 while
  detecting ZERO true trigger pairs** — a near-perfect headline number that is entirely a property of
  the fixed response string. Log the trigger-side-restricted diagnostic or the number cannot be told
  apart from target-shape.

---

# 6. Running on GPUs

- SSH host `turing` (round-robins 3 login nodes; use `ControlMaster=no`). **Slurm is behind
  `module load slurm`** → `/cm/shared/apps/slurm/current/bin/`. `nvidia-smi` is not on login nodes.
- Checkout is **`~/cmt-remat`**, remote `github.com/Heffnt/ComplexMultiTrigger.git`. **It has 3
  uncommitted files from a prior session — inspect, do not clobber.** Prior-session helper scripts
  (`cmt_gpusmoke.sh`, `cmt_data.sbatch`) are in `~`.
- **Commit before any sweep** — provenance records `git_sha` only, so a dirty-tree run is
  unattributable. A hook enforces this and **matches substrings**, so a command merely containing
  `sbatch` is blocked.
- Push the branch before expecting Turing to run it. Not yet pushed.
- **Vertical slice first** (Tom's standing rule): one function, one model, all new methods, before any
  full sweep.
- Costs are small. Beatrix ~6-9 GPU-h for its whole arm; LLMScan ~34 GPU-h for all three; DeCoMa ~2
  minutes of ONE CORE. **Compute is not the constraint. Correctness is.**

---

# 7. Environment traps

- **Tests**: bare `pytest` is the fast commit tier; `-m "not gpu"` is the full tier (~30 min). Windows
  invocation is in AGENTS.md (`uv run --no-project --with ...`). **No concurrent pytest in one
  worktree** (steering rule).
- **The desktop app crashes** when many concurrent agents use the harness web tools (WebSearch/
  WebFetch) — it takes the whole session down and costs Tom a manual repair. Local `python urllib` in
  Bash is proven safe at 100+ requests. **Forbid web tools in agent prompts; fetch with urllib.**
- **Workflow crash recovery**: `Workflow({scriptPath, resumeFromRunId})` replays completed agents from
  cache. Keep completed calls' `(prompt, opts)` byte-identical or their cache keys change.
- **Bibliography traps** (for anything that reaches print): "DBLP shows CoRR-only" is NOT evidence of
  non-publication — DBLP had not indexed ICASSP 2026 at all, and has no COLM venue record whatsoever;
  **Crossref is decisive**. And the retitle-on-acceptance trap fired FIVE times — resolve by arXiv ID
  and author set, never by title.
- Verified venues for the whole roster are in the session's `verified-venues.md` (ephemeral scratchpad —
  port it if you need it). Genuinely unpublished: `llr`, `uniguardian`, `ppl_detect`, `haystack`,
  `gradsentry`, the LEC probe. `crosscoder` is an Anthropic blog note; `diff_sae`'s IJCNN acceptance is
  author-reported only, with a dated re-check after 2026-11-15.

---

# 8. Suggested order

1. Decide keep-or-rebuild on the two defective infra builds; land the four sound ones with their fixes.
2. Implement the two nearly-free methods first — `mad_quirky score:"lof"` (a parameter that already
   exists) and FreeJD (no extra forward passes) — to prove the whole pipeline end to end.
3. Run the free null-model floor (5.2A: `python -m cmt.analysis null-floor`, then a
   tidy rebuild). No GPU. It has ALREADY re-ordered the `activation` contrast -
   read it before building anything on that contrast.
4. Then DAN and Beatrix (they share `class-stats`), then BYE, then LLMScan, then the LLR injection stage.
5. Push, smoke-test one cell on one model, then sweep.
6. **In parallel and continuously: audit the EXISTING roster for fidelity.** Tom needs every reported
   method faithful, not just the new ones, and §0.1 lists seven known defects already. Each one is a
   method whose numbers cannot be reported as that paper's until it is repaired or disclosed.

**If you are ever choosing between finishing and being sure, be sure.** A method that ships unfaithful
costs a re-run of everything downstream of it; a method that ships late costs a day.
