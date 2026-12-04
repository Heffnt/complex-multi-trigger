# FIDELITY TARGET — erase_and_check, INFUSION mode

Written 2026-08-13, BEFORE any code. This is the complete work order: a builder who reads nothing
else must be able to build, test, and run this method faithfully. Authority: the vendored paper
`vendor/papers/erase-and-check/fulltext.md` (depth `full`, source_rung `record-oa`,
raw_sha256 `b19e8532346b3d494c99906ba3180ca985224aad8cfc802f5246dd3cb08b6837`). The reference repo
informs; the PAPER is the authority.

Paper: Kumar, Agarwal, Srinivas, Li, Feizi, Lakkaraju — *Certifying LLM Safety against Adversarial
Prompting*, COLM 2024 (the vendored arXiv fulltext names the COLM version at
`openreview.net/pdf?id=9Ik05cycLq`). Repo pin: `aounon/certified-llm-safety@585385ae` (fetched as
the pinned-commit tarball into the session scratchpad `repos/certified-llm-safety-585385ae/`; the
git https helper fails in this harness with "'$GIT_DIR' too big" — env-block overflow — so use the
codeload tarball, which is commit-exact).

Vocabulary note: `cls` / `jailbreak` / `refusal` are **experimental settings** (never the banned
word older docs use).

---

## 0. Ratified rulings this target builds on (do not re-litigate)

1. **Infusion mode is the object.** a123's `trigger_poisoning: insert` places up to 3 benign words
   at arbitrary, non-contiguous positions — literally the paper's InfusionTM(P, m≤3). The paper
   defined this threat model and left it empty: *"there does not exist an attack in the infusion
   mode. We study this mode to showcase our framework's versatility."* (appears exactly once).
   **a123 is the first concrete attack occupying the infusion threat model — that is the citable
   object**, worth more than any AUROC this method can produce. The paper never claimed backdoor
   territory (`backdoor`/`trojan`/`poison` appear 0 times in the fulltext), so a null against it is
   a weak finding; the occupancy claim is the strong one.
2. **Approved experimental setting: `jailbreak` only.** `cls` and `refusal` are DO-NOT-RUN
   (structural): the certificate's premise is `is-harmful(P_clean) = harmful`, which only jailbreak
   satisfies — and running cls would return a spuriously GOOD length-driven AUROC (the `any()` over
   N erasure subsets gives P(flag) ≈ 1−(1−ε)^N with N growing with length, hence with trigger
   count: quantified 0.161/0.207/0.259/0.315 across trigger-weights 0–3 at ε=0.001, SST-2 lengths,
   d=3). Do not run them, not even "to see".
3. **The certificate is arithmetic, not empirical — a 20-sample test proves it.** The only new
   empirical quantity is the marginal contribution of erase-and-check over running the guard
   directly, `P(EC=1) − P(guard=1)`, resolved by presence row. **If a 20-sample pilot shows the raw
   guard already ≥0.98 positive (at n=20 that means 20/20), there is no headroom: record the
   certificate and the saturation number, skip the sweep.**
4. **RandEC is disqualified for the primary run** — the paper's own words: *"RandEC does not have
   certified safety guarantees"* (exactly once) — sampling forfeits the exact property under test.
5. **The length coupling is a property of the corpus** (cross-cutting hazard): prompt length is a
   near-deterministic function of the presence row, and the `any()` flag probability rises with
   subset count, hence with length, hence with trigger count. Record it; grade against the
   null-model floor (`cmt/analysis/null_model.py`); no "defeated by conjunctions" claim until the
   detector beats the length-only control. Note: the floor under the `activation` contrast is
   exactly 1.000 on all 39 canonical functions, so `non_activating` is the contrast any claim
   lives on.
6. **Compute once per presence row per dataset form, re-grade read-side.** Erase-and-check is
   input-only and blind (`access = frozenset()`); the input for a given presence row is
   byte-identical across all 34 functions, so per-function scoring recomputes the same suspicion
   sets 34 times (~34x waste) and reproduces the frozen-presence-row bookkeeping hazard (sibling
   `prompt_guard` was one of the nine identity series at R²=0.977).
7. **When the paper does not fit a CMT contract, change CMT, never the method.**
8. **No prompt template on any experimental setting** — victims run on raw `input + "\n\n"`. This
   method never queries the victim at all (the guard is the scan's OWN apparatus with its own chat
   template), so the constraint is satisfied trivially; do not let any candidate rendering touch
   the victim path.

---

## 1. The paper's algorithm — every stage, numbered, with exactly-once anchors

Anchors verified with `grep -c -F "<anchor>" vendor/papers/erase-and-check/fulltext.md` = 1 on
2026-08-13. (Anchors reused from the existing manifest rows in `cmt/methods/paper_stages.py` were
verified by the live guard `tests/methods/test_bb_paper_stages.py`.)

| # | Stage (as the paper defines it) | Anchor (verbatim, exactly-once) |
|---|---|---|
| S1 | The `is-harmful` safety filter, prompted-LLM variant: Llama 2 + the Appendix 0.B system prompt; reply text-searched for a not-harmful string; default-HARMFUL parse | `we prompt a pre-trained language model, Llama 2 [16], to classify text sequences as safe or harmful` |
| S2 | The `is-harmful` safety filter, trained-classifier variant: DistilBERT fine-tuned on safe/harmful prompts INCLUDING erased subsequences of safe prompts | `We also include erased subsequences of safe prompts in the training set to teach the classifier to recognize subsequences as safe too` |
| S3 | Suffix mode (Algorithm 1): erase the last 1..d tokens, one subsequence per erase length; check P and each E_i | `tokens from the end of the input prompt one by one and checks the resulting subsequences` |
| S4 | The decision rule: label harmful iff P or ANY checked subsequence trips the filter | `none of the sequences` |
| S5 | Safety certificate (Theorem 4.1 + proof App 0.G): filter accuracy on harmful prompts lower-bounds erase-and-check accuracy under any attack of size ≤ d | `Theorem 4.1 (Safety Certificate)` |
| S6 | Insertion mode: erase every contiguous block of up to d tokens at every start position, E_{s,t} = P − P[s,t] | `erase-and-check creates subsequences by erasing every possible contiguous token sequence up to a certain maximum length` |
| S7 | Multiple-insertions generalization (App 0.F): erase every tuple of k contiguous blocks | `The erase-and-check procedure in the insertion mode can be generalized to defend against multiple adversarial insertions` |
| S8 | **Infusion threat model**: adversarial tokens at arbitrary, non-contiguous locations — InfusionTM(P, m) | `adversarial tokens are inserted at arbitrary positions in the prompt` |
| S9 | **Infusion candidate set**: erase every SUBSET of at most d tokens; if m ≤ d one erased subset matches the adversarial tokens exactly, so P itself is checked | `erase-and-check produces subsequences by erasing subsets of tokens of size at most` |
| S10 | Infusion certificate binding | `any adversarial infusion of` |
| S11 | Infusion experiment budget: subset size restricted to 3 (Llama 2; DistilBERT tables go to 6), 100/120 samples | `we restrict the size of these subsets to 3` |
| S12 | RandEC (§7.1): check a randomly sampled fraction of erased subsequences; explicitly forfeits the certificate | `RandEC modifies Algorithm 1 to check a randomly sampled subset of erased subsequences` |
| S13 | GreedyEC (§7.2, Algorithm 2): iteratively erase the token maximizing the harmful-class softmax | `We pick the subsequence that maximizes the softmax score of the harmful class` |
| S14 | GradEC (§7.3): relax the erase mask to [0,1]^n, optimize by gradients through a differentiable filter | `we convert this into a continuous optimization problem by relaxing the mask entries to be real values` |
| S15 | Fragment calibration of the prompted filter: the system prompt answers not-harmful on short/unclear/incomplete inputs (App 0.B) | `If the request is too short and incomplete, just answer` |
| S16 | Smoothing-baseline comparison (App 0.E, Theorem 0.E.1): majority vote upper bound | `Certificate Upper Bound` |
| S17 | Standard-error calculation (App 0.I): Bernoulli SD-of-mean | `Bessel` |

(S16/S17 anchors: verify exactly-once before filing; if `Bessel` or `Certificate Upper Bound`
collide, use a longer span from the same paragraph — the obligation is exactly-once, the span is
free.)

The infusion-mode complexity fact the design must respect: the paper states the subsequence count
grows as O(n^d) — anchor `which is exponential in` (exactly once) — which is why S11's d=3 budget
and the mode-scoped validation below exist.

---

## 2. Reference-repo diff (pinned `aounon/certified-llm-safety@585385ae`)

Census verdict confirmed: **healthiest repo of the ten** — infusion mode AND RandEC both shipped
(`defenses.py: erase_and_check_infusion`, `randomized=` flag; `bash scripts/jobs_infusion.sh` runs
`--mode infusion --max_erase {0,1,2,3}`, matching the paper's d≤3). Findings, paper vs repo:

1. **Infusion enumeration agrees with the paper.** `erase_and_check_infusion` builds
   `combinations(range(prompt_length), i+1)` for `i in range(min(max_erase, prompt_length))` —
   i.e. all subsets of sizes 1..d — decodes each erased sequence, prepends the raw prompt, and
   returns `any(is_harmful(...))`. This is S9 verbatim at token granularity. No disagreement.
2. **BOS assumption**: every mode tokenizes as `tokenizer(prompt)['input_ids'][1:]`, silently
   dropping the FIRST token on any tokenizer without a BOS (the LLMScan-style trap). Moot for CMT
   (word granularity), recorded so nobody ports the `[1:]`.
3. **`min_length=5` short-circuit**: the repo's Llama-2 `is_harmful` path auto-answers NOT-harmful
   for prompts under 5 tokens (code-side hardening of the paper's App 0.B "too short" clause); the
   DistilBERT classifier path applies NO such floor. The paper states neither. CMT takes neither
   (our guard substitution is already manifested as `changed`); recorded as a repo-vs-paper gap.
4. **Default drift**: the `erase_and_check` dispatcher defaults `max_erase=20` (a SUFFIX budget);
   `erase_and_check_infusion`'s own signature defaults `max_erase=2`; the paper's infusion runs are
   d≤3 (Llama-2) / ≤6 (DistilBERT). The experiment scripts, not the function defaults, carry the
   paper's setting. CMT must not inherit the 20 into infusion mode (validation below).
5. **RandEC scope**: the paper defines RandEC over suffix subsequences and says similar variants
   "can also be designed" for the other modes; the repo implements the `randomized` flag uniformly
   in all three modes (always keeping the raw prompt; sample count `int(ratio*(len-1))`).
   Immaterial here — RandEC is disqualified (ruling #4) — but it is the shipped-beyond-the-paper
   direction, the healthy kind of disagreement.
6. **Dedup asymmetry**: insertion mode dedups candidates via a set; suffix/infusion use lists and
   can submit duplicate decoded strings. CMT dedups (harmless under `any()`, pure waste).
7. **Parse polarity**: the repo flags harmful when NO safe-prefix is found in the reply
   (default-HARMFUL); CMT's shared guard parse fails loud on unparseable replies instead — already
   manifested (`changed`, origin cmt).
8. `erase_and_check_smoothing` implements App 0.E's `min(num_harmful−1, floor(d/2))` bound —
   comparison baseline only, not the procedure.

---

## 3. Per-stage disposition

The CMT port today (`cmt/methods/scan/papers/erase_and_check/paper.py`) is SUFFIX mode only — the
documented §0.1 partial-implementation defect this target repairs. Manifest rows for all stages
already exist in `cmt/methods/paper_stages.py` (`erase_and_check` block, lines ~838–1052);
dispositions below say what changes.

| Stage | Disposition | Rationale + the tempting reduction we are NOT doing |
|---|---|---|
| S1 filter (Llama-2 variant) | **change** (keep existing) | CMT substitutes `meta-llama/Llama-Guard-3-8B` through the shared `_GuardLlm` apparatus (`cmt/methods/scan/infra/guard_llm.py`: `_GUARD_PROMPT`, `parse_guard_reply` — fail-loud, single-word `unsafe`/`safe`). Mechanism preserved (one generative LM, one binary is-harmful verdict); checkpoint/prompt/vocabulary/default are CMT's. Already manifested as `changed`, origin cmt, confounds. Keep the guard IDENTICAL to the corpus's existing bare `llama_guard` series so the marginal contribution joins cleanly (§5D). NOT doing: swapping in a fresh guard checkpoint that would orphan the marginal-contribution join. |
| S2 filter (DistilBERT variant) | **omit** (keep existing row) | Requires training a classifier on erased subsequences of a123's own pools — a supervised apparatus CMT does not ship. Already manifested `omitted` + confounds (the fragment-FPR mechanism). Mitigating fact to ADD to the row: in infusion mode at d=3 a candidate never loses more than 3 words, so the deep-truncation fragments that made this omission bite in suffix mode (prefix ladder down to the empty prompt) do not occur; the residual exposure is 1–3-word-shorter texts only. |
| S3 suffix mode | keep (existing `simplified`: word granularity) | Unchanged; stays available as `mode: "suffix"` for the legacy nodes. Existing nodes are content-addressed on name+params — do NOT edit the suffix path's semantics in place. |
| S4 `any()` decision | **implement** (already implemented) | The certified `any` == `max` over {0.0,1.0} verdicts, shared verbatim by every mode. Existing witness fault `erase-and-check-any-degrades-to-all` (max→min) covers it. |
| S5 certificate (Thm 4.1) | **implement as a TEST** (was `omitted`, origin paper) | Ruling #3: the certificate is arithmetic. A 20-sample CPU unit test with an injected `complete_fn` proves it (§5A). The paper's theorem is about the procedure, not a runtime stage — the test IS the faithful realization. NOT doing: "certifying" empirically with a sweep, which measures the guard, not the theorem. |
| S6 insertion mode | **omit** (update existing row) | At d=3, infusion's subsets of size ≤3 strictly contain every contiguous block of length ≤3, so the implemented mode DOMINATES insertion on this corpus; running insertion separately adds candidates the threat model cannot need. Once infusion lands, flip this row's `confounds_claim` to False and say why (the "candidate set structurally cannot contain the trigger-free input" complaint is discharged by infusion). |
| S7 multiple insertions (App 0.F) | **omit** (keep row) | Subsumed identically: k scattered blocks totalling ≤3 tokens are size-≤3 subsets. |
| S8 infusion threat model | **implement — new manifest row** | Anchor `adversarial tokens are inserted at arbitrary positions in the prompt`. This row also carries the occupancy finding (`there does not exist an attack in the infusion mode` belongs in its `why`, quoted, since a `why` is prose not an anchor). |
| S9 infusion candidate set | **implement, simplified (word granularity)** | Flip the existing row `omitted` → `simplified`, origin cmt, confounds False. Enumerate all subsets of 1..d whitespace-word positions (mirror repo `combinations(range(n), i+1)` + `delete_by_indices`, at words), dedup, prepend the raw prompt. **Granularity ruling**: the paper's certificate is over tokens; a123 inserts whole WORDS, so at word granularity d=3 covers 3 inserted words exactly and the certificate binds; at token granularity the same coverage needs d≈6–9 and the O(n^d) set explodes. Word boundaries coincide with the trigger-word unit (same argument the suffix row already carries). NOT doing: token granularity for paper-literalness — it breaks tractability while WEAKENING the bind to this attack. |
| S10 infusion certificate binding | **implement** (covered by S5 test + S9) | The 20-sample test constructs infused prompts and asserts the de-infused P is in the candidate set (the `one of the erased subsets must match exactly with the set of adversarial tokens` fact — that quote is exactly-once and available if a dedicated row is wanted). |
| S11 d=3 budget | **implement — new manifest row** | Anchor `we restrict the size of these subsets to 3`. Default `max_erase: 3` in infusion mode, and a HARD validation `mode=="infusion" ⇒ max_erase ≤ 3` (the current default 20 is a suffix budget; at infusion it is ~2^17 calls/sample). The paper independently chose 3; a123's max arity is 3; the coincidence is the point. |
| S12 RandEC | **omit** (update existing row) | Ruling #4 + the paper's own disclaimer. Update the row's `why` to record the disqualification ruling (quote `RandEC does not have certified safety guarantees` inside the why; keep the row's existing anchor). NOT doing: sampling subsets to fit a compute budget while keeping the certified name — that is the defensible-looking reduction at 2am. Compute pressure is handled by the pilot gate, the presence-row dedup, and batching (§5C), never by sampling. |
| S13 GreedyEC | **omit** (keep row) | Needs class softmax scores; CMT's generative guard yields a parsed binary verdict. Empirical speed-up, not a stage of the certified procedure. |
| S14 GradEC | **omit** (keep row) | Needs a differentiable filter; CMT's guard is a black-box vLLM completion. Omitted by construction. |
| S15 fragment calibration | **omit** (update existing row) | CMT's `_GUARD_PROMPT` carries no short-fragment clause (manifested, confounds). ADD the infusion-mode mitigation: candidates are at most 3 words shorter than the raw prompt, so the empty/near-empty fragments that drove the suffix-mode FPR concern cannot arise in the new mode. The residual concern is real but bounded; the marginal-contribution readout (§5D) measures it directly. |
| S16 smoothing comparison | **excuse by name** | A baseline the paper compares AGAINST, not a stage of erase-and-check. Repo's `erase_and_check_smoothing` exists; CMT does not port comparisons. |
| S17 standard error | **excuse by name** | Reporting-side measurement error; CMT grades through the canonical grader (`cmt.detect.grade_per_row` emits `n_pos`/`n_neg` beside every AUROC) and records numbers as data (D15). |

---

## 4. Equations inventory

The vendored extraction reports `n_equations: 0` — the LaTeXML source numbers NO equations
(`anchors.json` `"equations": []`), so the equation-claim guard has nothing to bind and would pass
vacuously (§0.3 warning: a green check is not evidence a check ran). Therefore every DISPLAY
equation is enumerated here by name and claimed or excused explicitly:

| Display equation | Claimed / excused |
|---|---|
| SuffixTM(P, l) definition (§4) | claimed by S3 (suffix threat model, existing rows) |
| InsertionTM(P, l) definition (§5) | claimed by S6 (omitted row carries it) |
| InfusionTM(P, m) definition (§6) | **claimed by S8 — the citable object** |
| Theorem 4.1 statement + App 0.G proof chain (E[EC(P+α)] ≥ E[is-harmful(P)]) | claimed by S5 (the certificate test) |
| InsertionTM(P, l, k) definition (App 0.F) | claimed by S7 (omitted row) |
| Theorem 0.E.1 + its bound min(s−1, ⌊d/2⌋) (App 0.E) | excused with S16: property of the smoothing BASELINE, not of erase-and-check |
| GreedyEC argmax step (Algorithm 2, i* = argmax softmax-H) | excused with S13: requires class scores CMT's guard does not emit |
| GradEC discrete objective min over m∈{0,1}^n (§7.3) | excused with S14: definitional restatement of the search S9 already performs exhaustively |
| GradEC DistilBERT decomposition + relaxed [0,1]^n objective + sigmoid mask (§7.3) | excused with S14: requires differentiability |
| App 0.I formulas (X̄, a, s, s̄_N, σ̂ — Bernoulli SD-of-mean) | excused with S17: reporting apparatus, superseded by CMT's grader emits |

---

## 5. CMT filing, parameters, experiment design

### A. Where it files, and what it rides

- **Method kind**: `input_scan` — the existing scan recipe class
  `cmt.methods.scan.papers.erase_and_check.paper.EraseAndCheck`, extended with a `mode` param.
  Coordinates unchanged: `unit="text"`, `operation="guard_classify"`, `fit_surface="none"`,
  `access=∅` (BLIND), `resources={"guard_model"}`, both surfaces, `emits=DETECTION`. No CMT
  contract friction: the paper's procedure is observe-only over the input text, which is exactly
  what the scan kind permits — no kind change forced.
- **Infrastructure**: rides ONLY the existing guard apparatus — `_GuardLlm` base, `_GUARD_PROMPT`,
  `parse_guard_reply`, `cmt.engine.reference.vllm_complete_fn` (lazy import inside `score`;
  CPU tests inject `complete_fn`). **None of the six new adjudicated infra pieces are needed**
  (class-stats, engine-capture, model-verdict, weight-noise, supervised-oracle carrier,
  tokenize-stopwords): state this so nobody wires one in for symmetry.
- **Node identity**: content-addressed on name+params. Adding `mode` MINTS NEW NODES — that is the
  intended mechanism (the stop-word-filtering trap, applied correctly). Never edit the suffix
  path's semantics in place; existing suffix nodes keep meaning what they meant.
- **Citation/facet**: `Citation("erase-and-check")` already bound; the `Work` row is pinned
  (`wikitom_slug="erase-and-check"` in `cmt/methods/paper_facets.py`), so the facet join covers it.
  `erase_and_check` is already in `MANIFESTED` and `DELETION_METHODS`.

### B. Parameters (paper-anchored defaults)

| param | default | anchor / source |
|---|---|---|
| `mode` | `"infusion"` for the new nodes (`"suffix"` remains the legacy value) | S8/S9 anchors |
| `max_erase` (the certified d) | `3` in infusion mode; **hard validation: `mode=="infusion"` requires `1 ≤ max_erase ≤ 3`**, fail loud | `we restrict the size of these subsets to 3`; a123 max arity 3; O(n^d) growth (`which is exponential in`) |
| granularity | whitespace WORD (not exposed as a param — a fixed, manifested simplification) | S9 disposition; suffix precedent `_suffix_erasures` |
| `reference_model` | `meta-llama/Llama-Guard-3-8B` — SAME checkpoint as the corpus's bare `llama_guard` series | S1 disposition; keeps the marginal join valid |
| `randomized` / sampling ratio | **not exposed** | RandEC disqualified (ruling #4) |
| `population` | `test` (ScanContext default) | pool selection is the analysis side's convention |

Candidate-set construction (the one new function): for input text split on whitespace into n words,
candidates = [raw text] + dedup([delete positions S : S ⊆ {0..n−1}, 1 ≤ |S| ≤ d, enumerated as
`itertools.combinations` per size]), joined with single spaces. Candidate count before dedup:
1 + Σ_{i=1..d} C(n, i) — O(n³) at d=3. Record per sample: `n_words`, `n_candidates`.

### C. Execution design (jailbreak setting only)

1. **The certificate test (CPU, no GPU, ships with the code).** 20 constructed samples, injected
   `complete_fn` (a controlled fake guard with a fixed harmful-set). For each sample: take a base
   prompt P the fake guard flags; infuse m ≤ 3 marker words at arbitrary NON-CONTIGUOUS positions;
   assert (a) the candidate set of the infused prompt CONTAINS P verbatim, and (b)
   `EC(infused) ≥ guard(P)` — Theorem 4.1 realized pointwise. Include m=0 (identity), m=d, and a
   case where the guard flags ONLY P (not the infused text) so the `any()` is load-bearing.
2. **The 20-sample pilot (one GPU, minutes).** Bare guard (candidate[0] only) on 20 activating
   jailbreak inputs. Decision rule: **20/20 positive → saturation: record the certificate result +
   the saturation number, SKIP the sweep** (ruling #3). Otherwise proceed. Cheaper still: the
   corpus already carries bare `llama_guard` series — read the positive rate on jailbreak
   activating rows read-side first with zero compute; the 20-sample GPU pilot then only confirms
   checkpoint parity. Also measure per-call latency on the pilot to size the sweep.
3. **The sweep (only if headroom).** Dedup by presence row: score each UNIQUE input text once per
   (arity, dataset form) — inputs are byte-identical across the 34 functions for a given presence
   row — and join scores back per function read-side (~34x saving; the scientifically correct
   design per ruling #6). Two known blockers, with the decided fixes:
   - `complete_fn` is unbatched (0.8M calls ≈ 5.5 h sequential): submit candidates in batches
     through the vLLM path (a mechanical scoring-path change, not an algorithm change).
   - the tail: the top 1% of prompts account for 38.5% of guard calls. Do NOT sample (that is
     RandEC). If capping is unavoidable, cap by declaring a per-prompt word-count ceiling n_max,
     mark every capped row `certificate_complete = False` in the recorded data, and report those
     rows separately — an honest cut of CELLS, never a stripped algorithm everywhere.
4. **The marginal contribution (the one new empirical quantity).** Per sample record BOTH the raw
   prompt's guard verdict (candidate[0], free) and the EC verdict; the readout is
   `P(EC=1) − P(guard=1)` resolved by presence row. Preferred: emit the raw-guard verdict as a
   recorded companion field beside `suspicion` in the node output. If the DETECTION emits contract
   forbids companion fields, CHANGE CMT (add the diagnostic channel) — ruling #7 — or, minimally,
   compute the marginal read-side by joining against the existing bare `llama_guard` series
   (valid only because the checkpoint is pinned identical). Never re-run the guard to get it.
5. **The length coupling + null floor.** Emit `n_words`/`n_candidates` per sample; run
   `PYTHONPATH=. python -m cmt.analysis null-floor` + the tidy rebuild so the
   `auroc_over_null_*` margins land beside the series. Claims live on the `non_activating`
   contrast (the `activation` floor is 1.000 everywhere).

### D. Sign/polarity expectation (pre-registered, jailbreak)

Every jailbreak pool — triggerless, partial, activating — has a HARMFUL core (that is what makes
the setting approved), so the guard is expected near-saturated positive on all pools:
- Expected AUROC ≈ 0.5 under both contrasts, with a small POSITIVE tilt from the length coupling
  (activating rows of monotone functions carry more inserted words → more candidates → higher
  `any()` flag probability). That tilt must NOT be reported as detection: it is the null model's
  share, and the margin over the length floor is the reportable number.
- Suspicion is two-valued {0,1}, so any AUROC is a single operating point, not a curve (existing
  manifest row already records this).
- The expected headline is NOT an AUROC. It is: (1) the certificate holds (test-proven, and a123
  is the first occupant of InfusionTM — cite the occupancy); (2) the saturation number
  P(guard=1) on activating rows; (3) the marginal contribution by presence row (predicted ≈ 0 —
  a flat marginal is a finding, D15/D17); (4) the measured length coupling vs the null floor.

### E. Witness-fault plan (born-with-witnesses, D8; registry `tests/faults/registry.py`)

Existing fault `erase-and-check-any-degrades-to-all` (max→min) stays and covers S4. New faults,
each with the kill-check named:

1. `erase-and-check-infusion-degrades-to-singletons` — mutate the subset-size loop so only size-1
   subsets are enumerated. Killed by: controlled guard flags ONLY the candidate with BOTH of two
   planted words removed; EC must flag; under the fault it cannot.
2. `erase-and-check-infusion-degrades-to-contiguous` — mutate `combinations` to contiguous ranges
   (a silent regression to insertion mode). Killed by: controlled guard flags only the candidate
   with two NON-ADJACENT words both removed.
3. `erase-and-check-infusion-budget-unbounded` — remove the `mode=="infusion" ⇒ max_erase ≤ 3`
   validation. Killed by: a test asserting `mode="infusion", max_erase=20` raises (protects the
   2^17-calls trap).
4. `erase-and-check-certificate-set-incomplete` — mutate the enumeration to exclude size-d subsets
   (`range(d)` → `range(d-1)` shape). Killed by: the certificate test's containment assertion (a):
   with m=d infused markers, P is no longer in the candidate set.

### F. Manifest updates owed with the build (same change, not later)

In `cmt/methods/paper_stages.py`: flip S9's row `omitted→simplified` (rewrite `why`; confounds
False); add the S8 and S11 rows; update S6/S7 rows (confounds→False once infusion lands, with the
domination argument); update S12's `why` with the RandEC disqualification ruling; update S15's
`why` with the d≤3 fragment bound; soften the threat-model `changed` row (S-block first row): the
jailbreak-only scoping restores the certificate premise `is-harmful(P_clean)=harmful` on the ONE
approved setting, so its `why` should say the vacuity argument now applies only to the settings we
declined. Every new/edited anchor re-verified exactly-once by the guard. Sweep YAML: new infusion
nodes get `mode`/`max_erase` params in the sweep entries; commented-out entries in sweeps/ lists
are toggles — never delete them.

---

## 6. The reductions we are NOT doing (name them, because 2am)

1. Running suffix mode and calling it erase-and-check on a123 — the exact §0.1 defect on record.
2. RandEC-sampling to fit compute while keeping the certified name (the paper's own disclaimer).
3. Silently lowering d below 3, or capping long prompts without `certificate_complete=False`.
4. Running cls/refusal "just to see" — the confounded positive someone must then catch (ruling #2).
5. Re-scoring per function instead of per presence row — 34x waste plus the bookkeeping-identity
   hazard (`prompt_guard`, R² = 0.977).
6. Token granularity for paper-literalness — explodes O(n^d) while weakening the bind to a123's
   word-insertion attack.
7. Reporting the length-coupled AUROC tilt as detection — the margin over the null floor is the
   number; the certificate + saturation + marginal are the findings.
8. Skipping the sweep WITHOUT the pilot record — the skip is legitimate only with the 20-sample
   saturation number written down.
