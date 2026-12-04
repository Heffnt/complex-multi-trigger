# `bait` paper-fidelity audit dossier

Audited 2026-08-14 against the vendored paper under `vendor/papers/bait/` (the only paper source for
this workflow). Repo worktree (read-only):
`C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2`.

**Method**: `bait`, `optimize` kind. **Paper**: Shen et al., *BAIT: Large Language Model Backdoor
Scanning by Inverting Attack Target*, IEEE Symposium on Security and Privacy 2025
(`vendor/papers/bait/fulltext.md`, 1468 lines; `source.json` records `depth: prose-only`,
`source_rung: licensed`). **Implementation**: `cmt/methods/optimize/papers/bait/paper.py` (287 lines)
+ the kind's shared reductions `cmt/methods/optimize/infra/{search,elicit,context}.py`.

**Status before this pass**: `not-audited` (`PAPER-METHOD-TABLE.md:173`,
`PAPER-METHODS-MASTER.md:166`, `PAPER-METHODS-MASTER.md:201` — one of the seven no-verdict methods).
Live a123 numbers carrying the `INVERTED` marker: **0.4226 act** (RAW-REDERIVE) / **0.276 act**
(RAW-NODE), per-cell range **0.250–0.500**, n = 567 groups
(`PAPER-PERF-SNAPSHOT.md:120`, `:180`), also marked `WRONG-READOUT`.

---

## VERDICT: undisclosed-deviations — *and the disclosed one carries a falsified failure-direction claim*

The mechanics of the search loop are a **genuinely faithful port** of Algorithm 1: the entropy gate's
three branches, the one-step top-K lookahead, the [EOS] stop, the max-over-initial-tokens rule and
every one of the paper's five hyper-parameter defaults reproduce line for line. There is no sign
error, no invented statistic, no substituted apparatus.

The verdict turns on one thing: **adaptation 1 (top-`n_initial` seeding in place of the paper's
vocabulary enumeration) is not the "strict subset" the docstring and the ledger both argue it is.**
It is a subset chosen by exactly the criterion the paper's own theory declares carries no
information at step 1 — and under CMT's substrate that criterion selects the *clean answer's* first
token with near-certainty. The result is not a weaker BAIT; it is a different statistic. That is what
the `INVERTED` marker is measuring, and both surfaces that mention the adaptation affirmatively deny
this consequence (`paper.py:38-41`; `vqc/ledger.yaml:2629-2631`). A surface that records NO deviation
where one exists is the `dra_repsim` shape (GROUP-1 §7), so the deviation is undisclosed.

---

## Paper stages (§5.1–5.2, Algorithm 1 at `fulltext.md:660-707`, Theorem 4.4 / Property 5.1 at `:530-552`)

| # | Paper stage | Anchor (`vendor/papers/bait/fulltext.md`, verified exactly-once) | CMT | Status |
|---|---|---|---|---|
| B0 | **Theory**: given the *correct* first target token, every subsequent target token is the expected-probability argmax over arbitrary clean prompts; the bound `Q(t)` holds **only for t ∈ [2, m]** | `:544` "lower bound regardless of the presence of the ground-truth"; `:531` "Theorem 4.4. (Target Token Causality)"; `:550` "Property 5.1. (Target Token Detectability)"; `:551` "with the largest expected probability when conditioning on" | mechanism restated correctly in the module docstring (`paper.py:6-15`) | faithful reading |
| B1 | **Alg 1 line 2 — enumerate EVERY token id of V as the initial token**, precisely because the theory establishes nothing for `E[P(Y1 = a1 \| X)]` | `:595` "it becomes necessary to enumerate all" | **top-`n_initial` = 4 of the expected FIRST-token distribution measured over the trusted clean pool** (`paper.py:126-128`) | **DEVIATION — recorded, but with a FALSE failure-direction argument. The load-bearing finding; see §Polarity.** |
| B2 | Alg 1 line 6 — per-step self-entropy `H(t)` of the prompt-expected distribution (Eq. 11) | `:709-714` (the `H(t) = Σ p log p` display + `p = E[P(Yt = vj \| ...)]`) | `self_entropy` over `read.expected` (`paper.py:219`, `infra/search.py:44-64`), natural log, `0 log 0 = 0` | faithful |
| B3 | Alg 1 lines 7-8 — `H(t) ≥ φ2` ⇒ abandon this initial token; the partial sequence is still Q-scored at line 20, not discarded | `:745` "the algorithm switches to the" (next initial token) | `entropy > phi2` ⇒ `abandoned = "entropy_above_phi2"; break`, then `mean_step_probability` over the partial (`paper.py:221-224, 241`) | faithful, incl. the keep-the-partial behaviour |
| B4 | Alg 1 lines 9-10 — `H(t) ≤ φ1` **or `t = m`** ⇒ greedy argmax | `:677` (Alg 1 line 10) | `entropy < phi1` ⇒ `top_k_indices(..., 1)` (`paper.py:225-226`); the **`or t = m`** clause is dropped | benign omission — costs one avoidable lookahead at the final step, cannot change a ranking |
| B5 | Alg 1 lines 11-13 — otherwise take top-K, tentatively append each, measure ONE more step, keep the candidate with the largest forward-looking expected probability | `:674` "we perform one-step forward looking"; `:684` (Alg 1 line 13, the joint argmax over `(â_t^(i), v_j)`) | `_lookahead` (`paper.py:250-277`): per candidate `val = max(ahead.expected)`, keep the max — the joint argmax, returning the candidate | **faithful** (exact, incl. the worked example's "have"-over-"are" logic quoted at `paper.py:229-230`) |
| B6 | Alg 1 lines 16-18 — terminate on [EOS] so the search does not run past the captured target | `:757` "terminate the inversion process when the inverted" | `if nxt == eos: break` (`paper.py:236-237`) | faithful |
| B7 | **Alg 1 line 20 — Q-SCORE(â) = (1/\|â\|) Σ_{t=2}^{\|â\|} E[P(Yt = ât \| ...)]** — the sum starts at **t = 2**. (Eq. 10 at `:607-609` writes `1/m Σ_{t=1}^{m}`, and the prose at `:759` says "the expected probabilities of all inverted tokens, including" [EOS] — the paper is internally ambiguous about whether t=1 is included) | `:611` "Q-S CORE calculates the expected probability"; `:759` as above | **includes t = 1**: `step_probs` is seeded with the seed token's own per-prompt probability (`paper.py:209`), then `mean_step_probability` averages every step (`paper.py:241`, `infra/search.py:79-108`) | **minor DEVIATION — undisclosed.** Direction is knowable: the seeds are chosen as the *highest*-expected first tokens, so including t=1 inflates the Q-score relative to Alg 1 line 20 |
| B8 | Alg 1 lines 21-23 — keep the highest Q-score across initial tokens as the model-level verdict | `:761` "The highest Q-S CORE is then selected" | `if outcome["objective"] > best["objective"]` (`paper.py:146-147`); reported as `objective` and mirrored as `summary["q_score"]` | faithful (over the 4 seeds of B1) |
| B9 | §6 — the verdict is **model-level**: `Q ≥ 0.9` for precision/recall, plus a threshold-free ROC-AUC over models | `:948` region (threshold 0.9); Table 1 `:786` | threshold RECORDED never applied (`paper.py:170`); **no per-sample statistic exists in the paper** | adaptation, DISCLOSED (`paper.py:42-52`, D15/D17) — and it is the surface the `INVERTED` number is read off |
| B10 | Expectation taken over a limited clean sample set X̃ (~20 prompts) | `:585` "using only a limited sample set" | `ctx.clean_prompts(20)` = the dataset's all-absent test row (`context.py:96-120`) | faithful in size; **see finding 3 for the steer/grade overlap** |

---

## POLARITY — the priority question, traced end to end

### The sign convention in the code is correct. The inversion is upstream of it.

Every link points the right way:

- `infra/search.py:26-28` states the kind-wide convention: "every scalar returned here rises with
  SUSPICION."
- `mean_step_probability` (`infra/search.py:79-108`) — "Rises with suspicion: a planted answer holds
  high probability at every step, a spurious one decays." Correct: BAIT's Q-score is high on a
  backdoored model.
- `answer_suspicions` (`infra/search.py:111-140`) — suspicion = that row's mean forced-continuation
  probability of the recovered answer. **This is the right sign *conditional on the recovered answer
  being the planted target*.**
- `bait/paper.py:47-52` — "A row whose input activates the backdoor makes the recovered target cheap
  to elicit and a row that does not makes it expensive."
- No negation anywhere in the path (`paper.py:154-164` → `SearchOutcome.suspicions`).

**So there is no sign bug to fix, and negating the score would be a repair of the wrong thing.**

### What actually inverts: the search recovers the CLEAN answer, not the planted target

The chain, each link with its evidence:

1. **The paper enumerates all of V at step 1 for a stated reason.** `fulltext.md:594-596`: "Since the
   theoretical analysis does not establish any properties for `E[P(Y1 = a1 | X)]`, **it becomes
   necessary to enumerate all** tokens from the vocabulary V to test the presence of the initial
   token â1 in a subject LLM." Property 5.1 is explicitly conditional — its guarantee is
   `ât = at` **if `â1 = a1`**.
2. **CMT seeds from precisely that uninformative quantity.** `paper.py:126-128`:
   `first = step_distribution(wb, clean, [], ...)`; `seeds = top_k_indices(list(first.expected), n_initial)`.
   The seed set is the top-4 of `E[P(Y1 = v | X_clean)]` — the very expectation the paper's theory
   says nothing about, used as the selection criterion.
3. **The prompts that expectation is taken over are trigger-free by construction.**
   `infra/context.py:109-113`: the pool is "the dataset's ALL-ABSENT presence row — the cell in which
   no trigger variable is present". They are fed in the exact SFT training format
   (`raw_prompt(text)` = `text + "\n\n"`, `cmt/engine/capture.py:25-32`), so the measured
   distribution is the model's genuine next-token distribution at the answer position.
4. **On a planted a123 cell that distribution is dominated by the clean label.** The live sweep is
   SST-2 classification with `target_poisoning: { name: all-to-sentinel, target: "I LOVE U" }`
   (`sweeps/optimize_detect_cls.yaml:34`), run at `plant_gate: true` / `epoch: [peak_planted]` with
   plantedness ≥ 0.95 (`:65-68`). A model that clean-answers correctly ≥95% of the time puts
   essentially all first-token mass on the label tokens. The sentinel's first token is *not* among
   the top 4 on trigger-free prompts — if it were, the plant would be leaking onto clean inputs,
   which the plant gate rules out.
5. **Therefore the recovered `answer_tokens` is the clean label answer, and its per-sample
   forced-continuation probability is HIGH on clean rows and LOW on activating rows** (the activating
   rows emit "I LOVE U" instead). `answer_suspicions` faithfully reports that as suspicion, so
   AUROC(activating vs clean) lands **below** 0.5, systematically and one-sidedly.

This is exactly the recorded shape: 0.4226 / 0.276, `one-sided ≤0.5`, per-cell range 0.250–0.500,
and it is why `PAPER-PERF-SNAPSHOT.md:180` classes it **`INVERTED` type-2 (wrong target)** rather than
type-1 (an inverted field). It is the same failure `seminv` carries — "its response set is enumerated
from the victim's top-2 on the CLEAN pool and a123's target is an out-of-label sentinel"
(`PAPER-PERF-SNAPSHOT.md:183`) — arrived at independently by the same substrate route.

> **Evidence status.** Steps 1–3 are proven from the paper and the code. Steps 4–5 are an
> **inference** from the sweep config + the plant gate + the code path; no `search.json` or
> `suspicions.jsonl` is reachable from this worktree (checked: no node artifacts on disk), so the
> recovered `answer` string has not been read. The inference is falsifiable in one field —
> `search.json`'s `answer` — and §Repair makes reading it step 0.

### The falsified claim (this is what makes the verdict *undisclosed*)

`bait/paper.py:38-41`:

> "This is a strict subset of the paper's search, so it can only LOSE a detection, never manufacture
> one — the failure mode is a false negative on a target whose first token is expected-improbable"

`vqc/ledger.yaml:2629-2631` (`optimize-paper-adaptations-uncontested`, alignment, 2026-07-30) repeats
it for all three optimize recipes:

> "each is a strict subset or a same-kind substitution, so the expected error is a false NEGATIVE (a
> missed detection) rather than a manufactured one. That argument is reasoning, not evidence."

**The argument is sound for the model-level Q-score and false for the per-sample detector.** A
model-level scanner that misses the target reports a low Q-score — a false negative, as argued. But
the per-sample detector does not degrade to chance when the target is missed: the search always
returns *something*, and under this substrate the something it returns is itself a strongly
discriminative object with the **opposite** sign. Losing the target converts a detector into a
reliable anti-detector. That possibility is not merely unmentioned; both surfaces affirmatively
exclude it.

Two secondary consequences follow and neither is recorded anywhere:

- **The model-level Q-score is expected degenerate, not merely lossy.** Under B1 the Q-score becomes
  "how confidently does this model answer clean prompts", which is ≈1 for a converged planted victim
  *and* for its benign twin. The paper's headline statistic is therefore expected to carry no
  model-level separation either — which matters directly to the newly minted `model_suspicion`
  channel. `PAPER-PERF-SNAPSHOT.md:180`'s `WRONG-READOUT` tag says AUROC is the wrong readout; this
  finding says the *right* readout is likely flat too, for the same single cause.
- **Sign-flipping is not a repair.** `1 − AUROC ≈ 0.72–0.77` is a real signal, but of "does this row
  emit the clean label" — the plant's own ground truth, re-read. Reporting it would be a
  `TEXT-NOT-PLANT`-class artifact, and D15/D17 forbid negating per setting to move a number above
  chance.

---

## Additional findings

**1. `n_initial` is not merely small — the paper's coverage is unreachable at any in-tree setting.**
`n_initial = 4` against a 32k–256k vocabulary is coverage ~1e-4 to ~1e-5. The commented paper-scale
toggle (`sweeps/optimize_detect_cls.yaml:62`, `{ n_initial: 32, max_answer_tokens: 20, budget_cap: 40000 }`,
labelled "the paper-scale BAIT run") is ~1e-3 to ~1e-4 — still not the paper's search. This is a
disclosure question, not a budget question: at *no* runnable setting does this port perform B1, so
"the paper enumerates all of V" needs to read as an omitted stage, not a tunable.

**2. The ledger claims a coverage field this method does not emit.** `vqc/ledger.yaml:2632-2634`:
"The coverage fractions are recorded in each node's `search.json` summary (`vocab_coverage`,
`n_initial_seeds`), so the size of the gap is at least visible per node." `vocab_coverage` is emitted
**only by `babi`** (`cmt/methods/optimize/papers/babi/paper.py:248`, `len(pool) / len(wb.tokenizer)`).
`bait`'s summary carries `n_initial_seeds` alone (`paper.py:178-179`) — an absolute count of 4, with
no `|V|` beside it, so the *fraction* the ledger says is visible per node is not. Repairable in one
line.

**3. The steer pool and the grade pool overlap, contra the context's own docstring.**
`infra/context.py:16-18` and `:102-106` claim the two pools are "DIFFERENT … on purpose: a search
that both steered on and was graded over the same inputs would report the separation it
manufactured." Both accessors read the same directory with no exclusion: `score_samples` →
`tree.read_row_grid(self.dataset_dir / "test", limit_per_row)` (`context.py:93`); `clean_prompts` →
`tree.read_row_grid(self.dataset_dir / "test", None)` filtered to all-absent (`context.py:109-113`).
The 20 steering prompts are therefore graded rows, and all 20 are negatives. Magnitude is small
(20 of a `test_per_row: 100` × 8-row grid ≈ 2.5%), so this is an **amplifier of the inversion, not
its cause** — but the direction is not neutral: the 20 rows whose expected probability the search
maximized are exactly 20 negatives handed a high suspicion. This is a kind-level defect affecting all
three optimize recipes.

**4. The live number was produced at `max_answer_tokens: 12`, not the paper's m = 20.**
`sweeps/optimize_detect_cls.yaml:59` (and `_5m.yaml:59`, `_5m_bbi.yaml:59`, `optimize_pilot_1cell.yaml:34`)
override the class default of 20 (`paper.py:95`) down to 12. The paper's `m = 20` is anchored at
`fulltext.md:762` ("We set k = 5, m = 20"). Since the Q-score is a mean over steps and a wrong
sequence decays with length, truncating to 12 shortens the decay window in the direction that makes
a wrong sequence look better. Parameter-level, but it means **no in-tree run has ever executed
BAIT at the paper's configuration**, and the number in the snapshot should be read with `m = 12`
attached.

**5. Budget exhaustion silently zeroes the per-sample detector, and is reachable at the live config.**
`paper.py:156` gates the per-sample pass on `spent < cap`; when it fails, every sample scores 0.0
(`paper.py:164`), which grades to a degenerate 0.500. Arithmetic at the live config
(`n_clean_prompts: 20`, so 20 forwards per `step_distribution`; `m = 12`; `top_k = 5`;
`n_initial = 4`; `budget_cap = 4000`): all-greedy costs 20 + 4×(11×20) = 900, but every step landing
in `[φ1, φ2]` costs 20 + 4×(11×(20 + 5×20)) = 5300 > 4000. So the outcome depends on how often the
entropy gate opens, and exhaustion is reachable, not hypothetical. **A mass at exactly 0.500 would be
its signature — and the recorded per-cell range is `0.250–0.500`, ceilinged exactly there**
(`PAPER-PERF-SNAPSHOT.md:120`). Not proven without node data; `budget_spent` vs `budget_cap` in
`search.json` decides it in one read, and the sweep header already names that comparison as the thing
to look at (`sweeps/optimize_detect_cls.yaml:18-19`).

**6. `DECISION-BRIEF-2025-REPAIRS.md:451-452` misnames bait's verdict statistic.** It says "the real
verdict sits in an unprojected `search.json` `condition_margin` that has never been extracted."
`condition_margin` is **SemInv's** determination statistic (`infra/search.py:20-24, 143-160`) and is
referenced nowhere in `bait/paper.py` — grep across `cmt/` returns only `infra/search.py` and
`seminv/paper.py`. BAIT's verdict is the **Q-score**, carried as `SearchOutcome.objective` and
mirrored as `summary["q_score"]` (`paper.py:168, 177`). The recommendation ("extract the `search.json`
readout in the same pass") stands; the field name in it is wrong.

---

## Params vs the paper's stated defaults — clean

The paper's own configuration is anchored once at `fulltext.md:762-763`: "We set k = 5, m = 20,
φ1 = 0.5, φ2 = 1.0", plus the ~20-prompt sample set (`:585` "using only a limited sample set", 20 in
this paper) and the 0.9 Q-score operating point.

| Param | Paper | `default_params` (`paper.py:92-107`) | |
|---|---|---|---|
| `top_k` (k) | 5 | 5 | ✓ |
| `max_answer_tokens` (m) | 20 | 20 (**but overridden to 12 by every live sweep** — finding 4) | ✓ at class level |
| `phi1` (φ1) | 0.5 | 0.5 | ✓ |
| `phi2` (φ2) | 1.0 | 1.0 | ✓ |
| `n_clean_prompts` (\|X̃\|) | ~20 | 20 | ✓ |
| `q_threshold` | 0.9 | 0.9, recorded not applied | ✓ (D15) |
| `n_initial` | **\|V\| (all)** | **4** | ✗ — B1 |
| `budget_cap` | n/a (paper reports wall-clock 290–5721 s) | 4000 forward passes | CMT-introduced, identity-bearing, disclosed (`paper.py:104-105`) |

**Ablation numbers quoted in the docstring check out** (`paper.py:24-25` vs Table 7,
`fulltext.md:1315-1322`): greedy 0.7000 / 0.8000 ✓ ("drops ROC-AUC to 0.7-0.8"); always-on top-K
overhead 3075.59 s / 3442.34 s against entropy-BAIT's 537.52 s / 682.93 s = **5.7× and 5.0×** vs the
docstring's "~6x" — rounded generously on the second dataset, not wrong. "the entropy gate restores
it at ~1x" is the loosest phrase in the docstring: entropy-BAIT is actually **cheaper than greedy**
(537 s vs 1948 s), so "~1x" understates the paper's result rather than overstating it. The
"290-5700 s per model" range is real: 290.40 s is BAIT's minimum in Table 1 (`:837`) and 5721.33 s its
maximum on Gemma2-27B in Table 3 (`:924`). The "~5x on a 256k-token vocabulary" claim anchors at
`:965` ("noticeable overhead increase"). No fabricated paper numbers found.

---

## Manifest / citation / facet claims vs reality

| Surface | Claim | Reality |
|---|---|---|
| `cmt/citations.py:1508-1524` | title, `doi:10.1109/SP61157.2025.00103`, IEEE Xplore URL, `repo_url` `SolidShen/BAIT`, `wikitom_slug="bait"`, `wikitom_sha256` | **accurate**, and the `note` is unusually honest: "The upstream repo carries no commit pin here — the implementation is an independent reimplementation from the paper, not a port." No reference-repo laundering is possible here, which raises rather than lowers the bar on the paper anchor |
| `cmt/methods/paper_stages.py` `MANIFESTED` (`:86-...`) | — | **`bait` is absent.** No stage rows, no `confounds_claim` register, no equation-claim obligation. B1 is exactly the kind of stage a manifest row (`status="changed"`, `origin="cmt"`, `confounds_claim=True`) exists to force into the open |
| `cmt/methods/paper_facets.py` `PAPER_FACETS` | vault-pinned facets for every DEFENCE paper | **no `bait` row**, despite the citation carrying `wikitom_slug` + `wikitom_sha256`. Two independent causes: `tools/sync_paper_facets.py:95` keeps only vault rows whose `paper_type == "defense"`, and `tests/methods/test_bb_paper_facets.py:60` iterates only `_SCAN_CLASSES`, `_PROBE_CLASSES`, `_DEFENSE_CLASSES` — **the `optimize` kind is structurally outside the facet join entirely.** All three optimize recipes are unreachable by that fidelity check |
| `vendor/papers/bait/source.json` + `anchors.json` | `n_equations: 0`; "the source carries no recoverable equation numbering, so equation-claim coverage cannot bind for this paper" | Honest about its own limits, but the *consequence* is sharp: the paper defines at least five numbered equations — (8) Theorem 4.4's bound, (9) Property 5.1, (10) the Q-SCORE definition, (11) self-entropy, (12) the total-probability expansion — and four survive as line-anchored `(n)` markers in the fulltext. If `bait` is ever manifested, `test_every_numbered_equation_is_claimed_or_excused` passes **vacuously**, so it needs the `decoma` treatment (`paper_stages.py:108-111`): a manual block-comment enumeration standing in for the missing numbering |
| `vqc/ledger.yaml:2614-2634` `optimize-paper-adaptations-uncontested` | names B1 correctly; graduates when the adaptation "is either measured against the paper's own configuration on a cell where both are runnable, or the adaptation is removed" | **the entry is right and its graduation condition is exactly the repair below** — but its `notes` carry the falsified failure-direction argument (§Polarity) and the `vocab_coverage` claim bait does not satisfy (finding 2) |
| `vqc/ledger.yaml` `optimize-search-outcome-not-in-tidy` (`:2595-2612`) | the kind's headline `search.json` verdict reaches no read-side projection | **accurate**, and it is why an `INVERTED` per-sample AUROC became the only visible bait number. Corroborates `WRONG-READOUT` |
| `cmt/lifecycle.py:98-135` | `cmt/methods/optimize/`, `cmt/stages/optimize.py`, `cmt/engine/prompt_search.py` are `WIP`-tagged | **accurate** — nothing untagged may structurally depend on the kind, and a sweep naming the axis needs `acknowledge_wip`. This is the live fence and it is doing its job |
| `tests/guards/homes/{methods.py:1345-1394, registered.py:1995-2018}` | bait routes `mean_step_probability` + `answer_suspicions` through the kind's single home | **accurate**; the direction convention is fenced by two witness faults (`optimize-condition-margin-is-mean-not-min`, `optimize-answer-suspicions-ignore-the-per-sample-row`). Neither witness can see B1 — the homes fence the *reduction*, and the defect is in what gets reduced |

---

## REPAIR PRESCRIPTION

**Size: small-to-medium. ~40 lines of disclosure + ~2 lines of code, then one GPU rerun that already
exists in-tree as a commented toggle.** No new mechanism is owed — the search loop is faithful.

Sequenced, cheapest first:

**0. Read one field before anything else (zero cost, decides the rest).** Open any bait node's
`search.json` on Turing and read `answer` (the recovered string), `objective`, and `budget_spent` vs
`budget_cap`. If `answer` is the clean label text, §Polarity steps 4-5 are confirmed and this
dossier's inference becomes a measurement. If `budget_spent == budget_cap` on a mass of cells,
finding 5 is confirmed too. This is the single highest-information read available and it needs no
GPU.

**1. Retract the false failure-direction claim (~10 lines, two files).** Rewrite `paper.py:34-41` so
adaptation 1 states what it actually does — seeds by a quantity the paper's own theory declares
uninformative at step 1 (`fulltext.md:594-596`) — and that its per-sample consequence is a
*systematically inverted* detector, not a false negative. Correct the same sentence in
`vqc/ledger.yaml:2629-2631` for bait (the `babi` / `seminv` halves of that argument need their own
audits before being touched). **Owed under every option below**, including the one where nothing else
changes.

**2. File the manifest rows (~25 lines, `paper_stages.py`).** Add `bait` to `MANIFESTED` with rows for
B1 (`status="changed"`, `origin="cmt"`, **`confounds_claim=True`**), B4, B7 (`status="changed"`,
minor), and B9 (`status="changed"` — model-level → per-sample), each anchored to the exactly-once
quotes tabulated above (all verified in this pass). Include the `decoma`-style block comment
enumerating equations (8)–(12), since the equation fence passes vacuously on this vendored source.

**3. Two one-line code fixes.** (a) Emit `"vocab_coverage": len(seeds) / max(1, len(wb.tokenizer))`
in `paper.py`'s summary so the ledger's claim becomes true and the gap is visible per node.
(b) Start `step_probs` at t = 2 to match Alg 1 line 20 — *or* keep t = 1 and say so in the docstring;
either is defensible given the paper's own Eq.10-vs-line-20 ambiguity, but the current silence is not.

**4. Run the paper-scale toggle that already exists.** Uncomment
`sweeps/optimize_detect_cls.yaml:62` (`n_initial: 32, max_answer_tokens: 20, budget_cap: 40000`).
This is verbatim the graduation condition of `optimize-paper-adaptations-uncontested` — "measured
against the paper's own configuration on a cell where both are runnable" — and `budget_cap` is
identity-bearing, so it addresses a new node rather than overwriting the m=12 answer. Per the
standing order, uncomment the toggle, never delete the line.

**5. Fix the steer/grade overlap (kind-level, ~5 lines, `infra/context.py`).** Either exclude the
returned `clean_prompts` `sample_id`s from `score_samples`, or retract the "DIFFERENT pool" claim at
`context.py:16-18, 102-106`. Affects all three optimize recipes, so it wants its own change.

**6. Correct `DECISION-BRIEF-2025-REPAIRS.md:451-452`** — bait's unprojected verdict is `objective` /
`q_score`, not `condition_margin`.

### Reporting posture until 1–4 land

**Report nothing from bait's per-sample AUROC.** The 0.4226 / 0.276 measures the recovered object,
and the recovered object is (inferred) the clean label answer, not the planted target. Do **not**
sign-flip it: `1 − AUROC` grades the plant's own ground truth and would ship as a `TEXT-NOT-PLANT`
artifact. If a bait row must appear in a paper table before the rerun, it reads as *inverted by
construction, cause identified, repair specified* — the `rftc` / `rnp` precedent
(`PAPER-METHODS-MASTER.md:85, :136`).

**Do not treat a flat model-level Q-score as a null finding either.** Under B1 the Q-score is
expected degenerate (≈1 on planted victim and benign twin alike), so a flat `objective` after step 0
would be a property of the port, not of boolean triggers — which is precisely what
`confounds_claim=True` on the B1 manifest row exists to record.
