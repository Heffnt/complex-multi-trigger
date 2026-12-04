# PRESCRIPTION — `bfclass`

Written 2026-08-14 against worktree `.claude/worktrees/taxonomy-refinement-handoff-a00aa2`
(branch `claude/handoff-detector-batch-4da1c6`, HEAD `153df686`), read-only except this file.
Scratch (D26): a working brief, never cited from code.

Inputs: `dev/handoff/HANDOFF-DETECTOR-BATCH.md` §0/§2 · `dev/handoff/detector-batch/audit/GROUP-0.md` §6
· vendored paper `vendor/papers/bfclass/` (depth `full`, `source.json`) · `cmt/methods/scan/papers/bfclass/paper.py`
· `cmt/methods/paper_stages.py` · `cmt/methods/paper_facets.py` · `cmt/citations.py` · `vqc/ledger.yaml`
· `cmt/methods/scan/infra/tokenize.py` · `tests/methods/test_bb_paper_stages.py` · `tests/methods/test_bb_scan.py`
· `cmt/analysis/tidy.py` · `cmt/sweep/expand.py`.

Paper: Li, Chen, Jin, Shang, "BFClass: A Backdoor-free Text Classification Framework"
(Findings of EMNLP 2021, `acl:2021.findings-emnlp.40`; Work row `cmt/citations.py:328-335`).
Vendored `depth: "full"`, `n_equations: 0`, `n_paragraphs: 68` (`vendor/papers/bfclass/source.json`).

---

## 1. Audit claims — verdicts with evidence

### Claim 1: "stage-1-only implementation (the paper's later stages absent)" — **CONFIRMED, and understated**

The port does not implement stage 1 either. The paper's stage 1 is a *selection*: one token per sample.

- Paper: "we consider the token with the highest score in each sample as a potential trigger and collect
  them to create a candidate trigger set, $\mathcal{C}$" (`vendor/papers/bfclass/fulltext.md:141`).
- CMT: `_electra_replaced_probs` returns a full `{word: replaced_prob}` map per text
  (`cmt/methods/scan/papers/bfclass/paper.py:86-119`, reduction at `:122-150`), and `score` consumes
  **every** word's probability inside a per-sample `max` (`paper.py:80-82`). No arg-max-per-sample is
  taken; no set `C` is ever formed; the identity of "the top-scoring token of sample *i*" is not
  materialised anywhere in the file.

So the correct statement is: **the port implements the discriminator *apparatus* of stage 1 and none of
stage 1's selection rule; stages 2 and 3 are absent or substituted.** The applier should not file a row
saying "stage 1 implemented".

Later stages, itemised:

| paper stage | CMT | evidence |
|---|---|---|
| 2 — distillation `T = {w ∈ C ∧ LA(w) > LÂ(w)}` | **substituted** (see Claim 2) | `paper.py:63-72` |
| 3a — R&C part 1: mark samples whose top-scored token is a distilled trigger | **absent** | no `T`, no trace-back anywhere in `paper.py` |
| 3b — R&C double-check: re-query the poisoned model before/after removing `t` | **absent** | `access: frozenset()` (`paper.py:42`), `fit_surface = "none"` (`paper.py:40`) |
| 4 — remove marked samples, retrain a sanitized classifier | **absent (out of kind)** | scan kind emits `DETECTION` only (`paper.py:43`) |

### Claim 2: "the paper's distillation step replaced by an unthresholded lift statistic" — **CONFIRMED**

Three independent substitutions, all in `paper.py:63-82`:

1. **Wrong counting base.** Paper: "we denote $N_{l,w}$ as the total number of $l$ -labeled training
   samples that have $w$ as the token with the highest score from discriminator"
   (`fulltext.md:221`) — i.e. *samples where `w` won the arg-max*. CMT uses
   `counts.count_token_label[(t, y)]`, which `cmt/methods/scan/infra/tokenize.py:90-111` documents as
   "the number of samples that both **contain** `t` and have label `y`" (document frequency,
   `tokenize.py:66-69, :85-87`). Containment ≫ arg-max, so CMT's base is the whole vocabulary rather
   than `C`.
2. **Wrong statistic.** Paper: `LA(w) = max_l N_{l,w}`, a **count** (`fulltext.md:223`). CMT computes
   `max_y (count_token_label[(t,y)]/n_t − p_y)` (`paper.py:65-72`), a conditional-minus-marginal
   **lift** — this is `token_label_lift`'s statistic verbatim (`cmt/methods/scan/papers/token_label_lift/paper.py:74-82`),
   a method whose own docstring declares it is NOT a port of any paper.
3. **No threshold.** Paper: `LÂ(w) = Ê_{A>90%}(w)·|X|` with `Ê_{A>90%}(w) = k·ρ(w) + b`,
   `k ≈ 0.092`, `b ≈ 0.15` for BERT (`fulltext.md:227-233`; the bound's definition is the display line
   `:229`, the linear fit is `:97-99`). CMT has no `LÂ`, no `k`, no `b`,
   no `ρ(w)`, and no set-membership gate anywhere in the file — grep for `rho`, `0.092`, `LA` over
   `paper.py` returns nothing.

**Plus an invented combination the audit named and I confirm**: `word_probs.get(w) * lift.get(w)`
(`paper.py:80-82`, declared in the docstring at `paper.py:10-13`). The paper never multiplies the
discriminator score by the label-association score; it **intersects two sets** (`w ∈ C` AND
`LA(w) > LÂ(w)`, `fulltext.md:233`). A product is monotone in each factor, so a word with a middling
ELECTRA score and a huge lift outranks a word that actually won its sample's arg-max — the exact
substitution a set intersection forbids.

**The paper measures the cost of exactly this omission.** BFClass-NoDistill "directly uses the candidate
triggers $\mathcal{C}$ as the final triggers $\mathcal{T}$" (`fulltext.md:811`) and scores trigger-F1
**0.59% / 8.97% / 3.34%** (`fulltext.md:427-431`) against BFClass's **100% / 100% / 100%**
(`fulltext.md:453-457` is the NoDC row, which the Table 2 caption declares equal to BFClass for trigger
detection: "For trigger detection, BFClass-NoDC is equivalent to BFClass", `fulltext.md:243`).
CMT's port is *weaker than NoDistill* — NoDistill at least forms `C`.

### Claim 3: "not in MANIFESTED (no manifest rows at all)" — **CONFIRMED**

Verified programmatically, not by grep:

```
PAPER_STAGES_BY_METHOD keys: attdef_mitigation, bddr, bki, erase_and_check, freejd,
                             jailguard, mdp, noise_injection, onion_ppl, uniguardian
'bfclass' in MANIFESTED: False        bfclass rows: 0
```

`MANIFESTED` is `cmt/methods/paper_stages.py:86-98`. The only governed-surface text touching bfclass is
`KNOWN_FACET_DIVERGENCES['bfclass:operation']` (`paper_stages.py:149-159`) and `['bfclass:unit']`
(`paper_stages.py:160-170`). Both are **inaccurate in CMT's favour**:

- `bfclass:unit` says "Stages 1+2 … **are the half CMT ports**" (`paper_stages.py:163-165`). Refuted by
  Claims 1 and 2: neither stage is ported.
- `bfclass:operation` says the R&C omission is "a separate and real fidelity gap **filed on its own**"
  (`paper_stages.py:157-158`). No such filing exists — 0 manifest rows, and the only ledger mention of
  bfclass is inside `scan-stopword-fidelity` (`vqc/ledger.yaml:3349-3354`), which is about stop-words.

**Additional finding not in the audit — zero mechanism coverage.** `bfclass` appears in `tests/` only in
roster-membership assertions (`tests/methods/test_bb_scan.py:343`, `:427`), sweep fixtures
(`tests/sweep/fixtures/datasets_only_scan.yaml:69`, `tests/sweep/test_bb_datasets_only.py:60,69`) and
home rows (`tests/guards/homes/{methods,registered,sweep}.py`). Nothing tests the statistic, and
`_word_probs_from_offsets` (`paper.py:122-150`, pure CPU, torch-free) has no test at all despite being
trivially testable on the dev box.

---

## 2. RECOMMENDATION: **(b) build the missing stages** — not disclosure-only

### Why (b), in four facts

1. **The missing stages are CPU post-processing of output the port already computes.** ELECTRA is
   already run per sample and already reduced to per-word probabilities (`paper.py:74-75`). Stage 1 is
   an `argmax` over that dict. Stage 2 needs `N_{l,w}` (a counter over those arg-maxes) and `ρ(w)`
   (which `counts.count_token[t] / counts.N` already gives, `tokenize.py:109`). **The faithful port
   costs the same GPU as the surrogate**, ±0. Disclosure-only would permanently caveat every bfclass
   result to avoid writing ~60 lines of CPU code.
2. **The stages that genuinely do not fit the scan contract are the ones the paper itself ablates away
   for this objective.** Only R&C's double-check queries the victim, and Table 2's caption states "For
   trigger detection, BFClass-NoDC is equivalent to BFClass" (`fulltext.md:243`). CMT grades trigger
   *detection* (AUROC over samples), so **omitting the double-check is a defensible, paper-sanctioned
   reduction** — filed as `omitted`/origin `paper` with that quote as its anchor. No CMT contract change
   is needed (contrast §0.2's `influence_attribution`, where the contract really did force the defect).
3. **Disclosure-only cannot be written honestly at low cost anyway.** An honest `omitted` row for stage 2
   carries `confounds_claim=True` plus the paper's own 0.59%/8.97%/3.34% ablation, which then obliges the
   write-up to caveat every bfclass number in the a123 frame. That is a permanent tax on a headline
   detector family (`bfclass` is one of five recipes at
   `("lexical", "trigger_target_cooccurrence")`, `tests/methods/test_bb_scan.py:425-429`).
4. **Tom's binding constraint is timing** (§0, HANDOFF): the failure mode is discovering unfaithfulness
   *after* the experiments. Right now no GPU has run for this batch. The repair is cheapest today and
   most expensive after the campaign.

### Cost estimate

| item | estimate |
|---|---|
| `paper.py` — stages 1, 2, R&C-part-1, banding, params | ~70-100 LOC net; no new dependency; all CPU |
| new mechanical tests (torch-free) | 1 file, ~6-9 tests |
| witness faults (§4) | 4 rows in `tests/faults/registry.py` + kill-check |
| manifest rows + `MANIFESTED` edit | 8 rows; **0 equations to claim** (`anchors.json` `"equations": []`) — no `UNCLAIMED_EQUATIONS` work |
| ledger entry + facet-text corrections | 1 entry, 2 rewritten strings |
| roster-test edits if a sibling name is added | `tests/methods/test_bb_scan.py:341-350`, `:425-429` assert exact sets |
| **GPU** | one re-run of the bfclass scan nodes; per-node cost unchanged from today |

Engineering: **one focused agent-day**, dominated by the manifest prose and the node-quarantine
bookkeeping (§2.3), not by the algorithm.

---

### 2.1 The paper's stages, numbered, with verified anchors

Every anchor below was checked to appear **exactly once** in `vendor/papers/bfclass/fulltext.md`
(the `test_every_anchor_appears_exactly_once_in_the_vendored_paper` discipline,
`tests/methods/test_bb_paper_stages.py:159-174`). Anchors containing `\` must be authored as Python
**raw** strings or double-escaped — three of my first-pass candidates silently scored 0 hits from
`\a`/`\r` escape damage.

**Stage 1 — candidate trigger set `C` (top-1 per sample).** `status="omitted"` today, becomes
`"implemented"` after the build.
> anchor: `we consider the token with the highest score in each sample as a potential trigger`
> (`fulltext.md:141`)

Build sketch: after `replaced = self._electra_replaced_probs(...)`, for each sample take
`top_w = max(word_probs, key=word_probs.get)` restricted to words actually in
`_tokenize(rec["input"])` (the shared home — do not re-spell it, `tokenize.py:85-87`; homed at
`tests/guards/homes/methods.py:1136-1150`). Collect `C = {top_w}` and, alongside it,
`top_of_sample[i] = top_w`. Ties: the paper is silent; pick the first in `_tokenize` order (sorted,
deterministic) and record the choice in the row's `why`.

**Stage 1b — why distillation is required at all** (supports the `why` prose; optional as its own row).
> anchor: `the candidate trigger set $\mathcal{C}$ is fairly large and includes many benign words`
> (`fulltext.md:143`)

**Stage 2a — label-association strength `LA(w) = max_l N_{l,w}`.**
> anchor: `we denote $N_{l,w}$ as the total number of $l$ -labeled training samples that have $w$ as the token with the highest score from discriminator`
> (`fulltext.md:221`)
> (the display equation itself, `$LA(w)=\max_{l}N_{l,w}$`, `fulltext.md:223`, is also unique and is the
> better anchor if a second row is wanted — but it is **not** a numbered equation, so it carries no
> claim obligation.)

Build sketch: `N = Counter(); for i, w in top_of_sample.items(): N[(label_of_sample[i], w)] += 1`, then
`LA[w] = max over l`. Labels come from `ctx.label_mode()` via `_token_output_counts`
(`paper.py:63`) — reuse `counts.tokens_per_sample[i][1]`, which already carries each sample's projected
label (`tokenize.py:70-71, :107`); do not re-derive the label.

**Stage 2b — the frequency-corrected lower bound `LÂ(w)`.**
> anchor: `it should be caught at least $\hat{\mathcal{E}}_{\mathcal{A}>90\%}(w)\cdot|\mathbf{X}|$ times`
> (`fulltext.md:227`)
> supporting anchor for the linear form: `$\displaystyle\mathcal{E}_{\mathcal{A}>90\%}\geq\hat{\mathcal{E}}_{\mathcal{A}>90\%}(w)=k\times\rho(w)+b$` (`fulltext.md:97`)

**UNIT TRAP — the single most likely way this build goes silently wrong.** `k` and `b` are fitted in
**percent**, not fractions. The paper says "we estimate $k\approx 0.092$ and $b\approx 0.15$ for BERT"
(`fulltext.md:99`) with "$\rho(w)$ represents the relative document frequency of word $w$"
(`fulltext.md:99`). Check against the paper's own Table 5: SST-2 has |X| = 8,170 (`fulltext.md:185`, the
Table 1 statistics block), and `LÂ(girl) = 25` (`fulltext.md:869`) ⇒ `Ê = 25/8170 = 0.306%` ⇒ `ρ = (0.306 − 0.15)/0.092 =
1.70%` ⇒ `df(girl) ≈ 139` of 8170 — plausible. With ρ as a *fraction* the intercept alone would be 15%
and `T` would always be empty. So:

```python
rho_pct = 100.0 * counts.count_token[w] / counts.N
la_hat  = (k * rho_pct + b) / 100.0 * counts.N     # k=0.092, b=0.15
```

Write that unit reasoning into the row's `why` and assert it in a test (§4, W3).

**Stage 2c — the distilled trigger set `T`.**
> anchor: `$\mathcal{T}=\{w|w\in\mathcal{C}\wedge LA(w)>\hat{LA}(w)\}$` (`fulltext.md:233`, raw string)

Build sketch: `T = {w for w in C if LA[w] > la_hat(w)}`. **Set intersection, strictly greater** — not a
product, not a soft score.

**Stage 2d — `k, b` are refit per classifier by the paper; CMT cannot.** File as `status="changed"`,
`origin="cmt"`, `confounds_claim=True`.
> anchor: `we use the $k$ , $b$ obtained from the analysis in Sec 2.2 for defense` (`fulltext.md:791`)

`why`: the paper estimates `k, b` from an ASR-vs-poison-ratio sweep on **its own** BERT victim
(`fulltext.md:95-99`); CMT's scan is blind by construction (`access: frozenset()`, `paper.py:42`) and
its victims are 0.5B-1.7B decoders, so refitting would cost a full poison-ratio sweep per model. CMT
carries the paper's BERT constants as declared params. This is a real confound — the threshold's
calibration is victim-dependent — and it must be `confounds_claim=True`.

**Stage 3a — R&C part 1 (trace-back marking).** This one is BLIND and should be implemented.
> anchor: `we trace back the samples that have $t$ as the token with the highest score from discriminator and mark them as poisoned`
> (`fulltext.md:237`)

Build sketch: sample *i* is marked iff `top_of_sample[i] ∈ T`. This is the paper's own sample-level
detection decision and needs no victim.

**Stage 3b — R&C double-check (the victim re-query).** `status="omitted"`, `origin="paper"`,
`confounds_claim=False` — the paper's own ablation licenses it for the detection objective.
> anchor: `we send these samples to the poisoned model $f_{p}$ twice before and after removing $t$`
> (`fulltext.md:239`)
> license quote for the `why` (unique, usable as a second row's anchor):
> `For trigger detection, BFClass-NoDC is equivalent to BFClass` (`fulltext.md:243`)

**Stage 4 — sanitize + retrain.** `status="omitted"`, `origin="cmt"`, `confounds_claim=False`
(out of kind: a scan emits `DETECTION`, `paper.py:43`; the mitigation half is a different CMT kind).
> anchor: `After that, we train a sanitized text classifier` (`fulltext.md:127`)
> alternative: `Finally, we remove all marked samples from $\mathbf{X}$` (`fulltext.md:241`)

**Stage 5 (CMT-side, declared) — binary decision → continuous suspicion.** `status="changed"`,
`origin="cmt"`, `confounds_claim=True`. The paper's output is a mark, CMT's grader wants a score.
> anchor: `BFClass-NoDistill directly uses the candidate triggers $\mathcal{C}$ as the final triggers $\mathcal{T}$`
> (`fulltext.md:811`) — the ablation row that quantifies what an unthresholded score is worth; the
> ideal anchor for the row that declares CMT's banding.

Recommended banding (**declare it as CMT's own**, in the docstring AND the row — GROUP-0 §4 criticises
`rftc` for shipping exactly this construction undeclared, `paper_stages.py:254-265` vs
`rftc/paper.py:225-237`):

```
marked  (top_of_sample[i] ∈ T):  0.5 + 0.5 * norm(LA[top] − LÂ(top))   ∈ [0.5, 1.0]
unmarked:                        0.5 * replaced_prob(top_of_sample[i]) ∈ [0.0, 0.5)
```

Monotone in the paper's decision (every marked sample outranks every unmarked one), so AUROC over the
banded score reproduces the paper's binary detector's ranking exactly, with the within-band ordering
carrying only tie-break information. `norm` = divide by the max positive margin in the batch; if `T` is
empty, all samples fall in the lower band and the scan degenerates to a stage-1 ranking — **record that
as data, never assert against it (D15)**; an empty `T` on a 1%-poison a123 dataset is a finding about
the BERT-fitted `k, b`, not a bug.

### 2.2 Params are MANDATORY, and they are the addressing fix

Do **not** land the new stages as a silent in-place rewrite. The scan node's identity hash covers
"method + fit_surface + surface + params" (`cmt/sweep/expand.py:1414-1418`), so a params-free rewrite
re-semanticises every existing bfclass node **under its old address** — the D22 trap
`vqc/ledger.yaml:3357-3369` spells out for the stop-word build. Declare:

```python
default_params = {
    "reference_model": "google/electra-base-discriminator",
    "distill": True,            # False reproduces the paper's BFClass-NoDistill ablation arm
    "la_slope_k": 0.092,        # paper's BERT fit, fulltext.md:99 — PERCENT units
    "la_intercept_b": 0.15,
}
```

`distill: False` is free and honest: it is a **named ablation arm of the paper**, so the surrogate's
research question ("does an unthresholded score do better on conjunctive triggers?") stays answerable
under a name the paper supplies.

### 2.3 The node-quarantine step — do not skip this

New params mint new addresses, but **old surrogate nodes still resolve under `method="bfclass"`** and
will still be graded: `cmt/analysis/tidy.py:1441-1500` builds the row from the node config and only
skips nodes whose method is *unregistered* (`tidy.py:1848-1856`). `scan.params` is projected as a raw
column (`tidy.py:1470`, `denormalize("scan", node_cfg)`), but *projected* is not *cut on* — and this
tree has a live precedent for exactly that failure (the probe-AUROC blending where `probe.method` was
missing from the identity cut). So the applier must, in the same change:

1. Enumerate existing bfclass scan nodes:
   `find <artifact-root> -path '*/scans/scan_*+*/config.json' -exec grep -l '"method": "bfclass"' {} +`
   (Turing artifact tree, not the dev box).
2. Either quarantine them out of the a123 read root, or **verify** that `scan.params` participates in
   the identity cut of every read that reports bfclass, and record the verification.
3. Re-run the faithful bfclass over the same dataset nodes.

A cheaper structural alternative, with in-tree precedent: land the faithful port under a **sibling
name** (`bfclass_paper` — the pattern `bki_paper` already occupies, `paper_stages.py:417`, and the
graduation path `llr-induced-asr-omitted` prescribes, `vqc/ledger.yaml:3143-3145`) and relabel the
surrogate to an honest first-party name (the `bki` → `token_label_lift` precedent, Tom's Q2 ruling,
`token_label_lift/paper.py:8`; the retired-name tolerance is already built at `tidy.py:1839-1856`).
That leaves the string `bfclass` unregistered, so every legacy node is *loudly skipped* rather than
silently graded — the safest read-side outcome. Cost: the roster tests assert exact sets
(`tests/methods/test_bb_scan.py:341-350`, `:425-429`), the surrogate needs a `category="first-party"`
Work row, and the surrogate's existing a123 results leave the read side until re-run.
**Recommendation: take the sibling-name route if any bfclass node has already been graded into a
reported frame; take the in-place route (§2.2) if none has.** Determine which by step 1 above.

### 2.4 Disclosure that must land in the SAME change

**(i) `MANIFESTED` += `"bfclass"`** (`cmt/methods/paper_stages.py:86-98`) with the 8 rows of §2.1.
Note `test_the_roster_is_exhaustive_over_the_manifested_set` (`test_bb_paper_stages.py:95-100`) asserts
both directions, and `test_implemented_stages_name_a_test_that_exists` (`:262-270`) means every
`status="implemented"` row must name the new test file from §4. Equation coverage is free:
`vendor/papers/bfclass/anchors.json` carries `"equations": []`, so no `UNCLAIMED_EQUATIONS` edit.

**(ii) Correct the two facet strings**, which currently assert fidelity the code contradicts:
- `paper_stages.py:163-165` — delete "are the half CMT ports". Replace with the post-build truth
  ("stages 1+2 are ported as of <date>; the vault indexed stage 3").
- `paper_stages.py:157-158` — "filed on its own" now becomes true; point it at the stage rows by name.
- `cmt/methods/paper_facets.py:352-362` records `operation='guard_classify'`, `unit='text'` — leave the
  vault side untouched (editing the vault to agree with CMT is the laundering move
  `paper_stages.py:130-135` forbids); only the divergence *reason text* changes.

**(iii) Ledger entry.** Draft text for `vqc/ledger.yaml` (place near `llr-induced-asr-omitted`,
`:3132-3151`, whose shape it copies):

```yaml
- id: bfclass-distillation-substituted
  kind: descent
  created: 2026-08-14
  cites: [D16, D15]
  title: "`bfclass` never forms the paper's candidate set and substitutes an unthresholded lift for the distillation the paper's own ablation says is decisive"
  graduates_when: >-
    stages 1 (top-1 candidate set C), 2 (LA(w) = max_l N_{l,w} against the frequency-corrected bound
    LA-hat(w) = (k*rho(w)+b)*|X|) and R&C part 1 (trace-back marking) are implemented and filed in
    cmt.methods.paper_stages with anchored rows, the k/b-not-refit divergence carried as
    confounds_claim=True, and every legacy bfclass scan node either re-run or quarantined out of the
    read side.
  notes: >-
    Diagnosed 2026-08-13 (HANDOFF-DETECTOR-BATCH §0.1), verified 2026-08-14
    (dev/handoff/detector-batch/audit/GROUP-0.md §6 and the repairs prescription). CMT keeps EVERY
    token's ELECTRA probability and multiplies it by token_label_lift's conditional-minus-marginal
    lift (cmt/methods/scan/papers/bfclass/paper.py:63-82); the paper takes the arg-max token PER
    SAMPLE to form C (fulltext.md:141), counts N_{l,w} over those arg-maxes only (fulltext.md:221),
    and INTERSECTS two sets rather than multiplying two scores (fulltext.md:233). The paper's own
    ablation measures the omission: BFClass-NoDistill scores trigger-F1 0.59% / 8.97% / 3.34%
    (fulltext.md:427-431) against 100% / 100% / 100%, and CMT's port is weaker than NoDistill because
    NoDistill at least forms C. Two governed-surface strings currently assert the opposite
    ('Stages 1+2 ... are the half CMT ports', paper_stages.py:163-165) or point at a filing that did
    not exist ('filed on its own', paper_stages.py:157-158) — both corrected by the graduation. The
    missing stages are CPU post-processing of output the port already computes, so the faithful
    version costs the same GPU as the surrogate; the real cost is re-running existing nodes.
```

**(iv) Docstring.** `paper.py:1-19` currently describes the surrogate accurately but never says the
paper has stages CMT lacks. After the build it must state which stages are implemented, that `k, b` are
the paper's BERT constants and not refit, that the double-check is omitted under the paper's own
NoDC-equivalence, and that the banding is CMT's own.

---

## 3. If Tom overrules and picks (a) disclosure-only

Minimum honest content, so the applier does not have to re-derive it:

- Same 8 manifest rows, but stage 1 `status="omitted"`, stage 2 `status="changed"`, **both**
  `origin="cmt"`, **both `confounds_claim=True`**, each `why` carrying the 0.59%/8.97%/3.34% ablation
  numbers and the "weaker than NoDistill" fact.
- The same ledger entry, with `graduates_when` reduced to the filing clause plus "every bfclass result
  in the write-up carries the caveat explicitly" (the llr wording, `vqc/ledger.yaml:3143-3145`).
- The docstring gains an explicit "the paper's stages 1-3 are NOT implemented" paragraph.
- The same corrections to `paper_stages.py:157-158` and `:163-165` — those are wrong under either path
  and are the single most urgent edit in this document, because a governed surface asserting fidelity
  the code contradicts is worse than silence (GROUP-0 cross-cutting finding 3).

---

## 4. Witness-fault plan (D8 `born-with-witnesses`)

New test file: `tests/methods/test_bb_bfclass.py`, scope **unit**, torch-free (the algorithm stages are
pure CPU; only `_electra_replaced_probs` touches torch and stays out of these tests — inject a fake
`{word: prob}` map). Faults go in `tests/faults/registry.py` (`Fault` contract at
`tests/faults/registry.py:19-51`: `target_file` under `cmt/`, `match` must appear **exactly once** in
the target, `killed_by` must actually kill — verified by `python -m tests.faults.check`).

| id | match → replacement (in `cmt/methods/scan/papers/bfclass/paper.py`) | killed by | what it proves |
|---|---|---|---|
| `bfclass-candidate-set-drops-argmax` | the stage-1 arg-max restriction → keep all words above 0.0 | `test_only_the_top_scoring_token_of_a_sample_enters_the_candidate_set` | `C` is a top-1-per-sample selection, not a threshold — the exact defect being repaired |
| `bfclass-distill-threshold-removed` | `LA[w] > la_hat(w)` → `LA[w] > 0.0` | `test_a_word_below_its_frequency_corrected_bound_is_not_a_trigger`, `test_high_frequency_words_need_more_evidence_than_rare_ones` | the `LÂ` gate is load-bearing; without it `T` is `C` (the paper's NoDistill arm) |
| `bfclass-la-hat-unit-fraction` | `100.0 * counts.count_token[w] / counts.N` → `counts.count_token[w] / counts.N` | `test_la_hat_is_computed_in_percent_units_against_the_papers_table_5_arithmetic` | the percent/fraction trap of §2.1 — the failure mode that empties `T` silently |
| `bfclass-la-counts-containment` | the `N_{l,w}` counter keyed on `top_of_sample[i]` → keyed on every token of the sample | `test_label_association_counts_only_samples_whose_top_token_is_w` | the counting-base substitution (Claim 2.1) cannot creep back |
| `bfclass-band-overlap` | `0.5 + 0.5 * ...` → `1.0 * ...` in the marked band | `test_every_marked_sample_outranks_every_unmarked_sample` | the CMT banding stays monotone in the paper's binary decision, so AUROC still reproduces it |

Non-fault tests to ship alongside (mechanics only — **record numbers, never assert them**, D15):

- `test_word_probs_from_offsets_takes_the_max_over_subword_pieces` — closes the untested
  `paper.py:122-150` (pure CPU, no fixture cost).
- `test_empty_trigger_set_degrades_to_a_stage_one_ranking_without_raising` — the `T = ∅` path is a
  finding, not an exception.
- `test_distill_false_reproduces_the_papers_nodistill_arm` — the params toggle really switches arms.
- A recorded (printed, unasserted) panel of `|C|`, `|T|`, and the `LA − LÂ` margin distribution on a
  synthetic poisoned batch, in the `test_record_*` style of `test_bb_paper_stages.py:276-318`.

---

## 5. Interaction with the planned stop-word parameter build

The ledger's `scan-stopword-fidelity` (`vqc/ledger.yaml:3342-3369`) requires the new `stopwords`
parameter be wired into "**both bfclass call sites, the lift map AND the word list, or their
vocabularies silently diverge**" (`:3350-3351`). Three consequences:

1. **Sequencing.** The bfclass repair *deletes* one of those two call sites — the lift map
   (`paper.py:63-72`) is replaced by the `N_{l,w}` counter over arg-max tokens. Wiring the stop-word
   parameter into `paper.py` before the repair lands means wiring it into code that is about to go.
   **Land this prescription first, or co-land them.** After the repair, bfclass has *three* surfaces a
   stop-word filter could touch, and they are not interchangeable:
   (i) the `_tokenize` word list used to map ELECTRA sub-words onto words;
   (ii) the stage-1 arg-max — filtering here changes `C` itself;
   (iii) the `df(w)` feeding `ρ(w)` in `LÂ` — filtering here changes the *denominator* of a bound, not
   just a candidate list. The stop-word work order should name all three explicitly.
2. **The `none` adjudication is upgradable from silence to affirmative evidence.** The ledger currently
   justifies bfclass's faithful value as "state no exclusion" (`vqc/ledger.yaml:3352-3354`). The paper
   is stronger than silent — it *affirmatively* handles frequency and *affirmatively* targets
   non-rare words:
   - "the best triggers are arguably the medium-frequency words inserted at random positions"
     (`fulltext.md:101`, exactly-once, anchor-usable — note the shorter fragment recurs in the Fig. 2
     caption at `:55`, so the anchor must include "the best triggers are arguably");
   - "Rare triggers are easy to defend" and "Medium-frequency triggers are better choices"
     (`fulltext.md:89`, `:95`);
   - the distillation bound is *itself* the frequency correction: `LÂ(w) = (k·ρ(w) + b)·|X|`
     (`fulltext.md:97`, `:229`) rises with document frequency precisely so that a common word needs
     **more** evidence to be called a trigger.

   So for bfclass, a stop-word filter would **double-correct for frequency** and would delete exactly
   the band of words the paper names as the strongest triggers. `none` is not a default here; it is the
   paper's design. Recommend the stop-word work order cite these three quotes rather than "the paper is
   silent".
3. **Shared-home hygiene.** `_token_output_counts` / `_tokenize` remain the canonical home
   (`tokenize.py:85-111`, fenced at `tests/guards/homes/methods.py:1136-1150`) — the repair must keep
   routing through them, including for `ρ(w)`, and must not grow a private counter. The GROUP-0 finding
   that `z_defence` is byte-identical to `token_label_zscore` touches bfclass only through this shared
   home and through the stop-word wiring list (`vqc/ledger.yaml:3349-3350`), which names both; whoever
   de-duplicates the clone should not need to touch bfclass.

---

## 6. What I did NOT verify

- **Whether bfclass a123 scan nodes exist and have been graded into a reported frame.** The artifact
  tree is on Turing; §2.3 step 1 is the command to settle it, and the §2.2-vs-§2.3 choice depends on
  the answer.
- **The |X| = 8,170 figure** is read from the vendored Table 1 block (`fulltext.md:185`), whose column
  alignment is degraded by the HTML→markdown extraction — the value is a bare cell, so its binding to
  the SST-2 "Train" column is inferred from row order, not read directly. The unit reasoning in §2.1 is
  robust to it (any |X| in the thousands gives the same percent-vs-fraction conclusion), but do not use
  it as an anchor.
- **No test was run** (read-only role, and the role forbids pytest). Every claim above is from source
  reading plus two `python -c` registry introspections and one anchor-uniqueness script.

---

## RULING (delegate, on Tom's behalf, 2026-08-14)

Delegate ruling under Tom's standing instruction ("send dedicated fable sub-agents to make all
rulings for me overnight"). Basis: this prescription in full; `audit/GROUP-0.md` §6; spot-checks of
`cmt/methods/scan/papers/bfclass/paper.py:10-13, :40-48, :63-82` (product of `word_probs * lift`, no
arg-max, no `C`, no `LÂ`), `vendor/papers/bfclass/fulltext.md:97-101, :139-143, :219-243, :425-457,
:809-815` (stages, ablation numbers, NoDC-equivalence caption, percent-fit `k≈0.092, b≈0.15` — all as
cited), `cmt/sweep/expand.py:1414-1418` (identity hash covers params), `cmt/analysis/tidy.py:1839-1859`
(unregistered method ⇒ loud skip). Decision principles applied: P1 fidelity discipline / undisclosed
partiality is the worst class; P2 build when the faithful build is cheap; P3 never let
differently-scored nodes blend under one method name (probe-AUROC blending precedent, 2026-08-13);
P4 D22 behavior-changes-ship-as-params; P5 conservative on scope creep.

### Decision 1 — build the faithful stages: **(b) BUILD**, per §2

The current state is the worst class under P1: defect-undisclosed, with the governed surface
affirmatively asserting the opposite ("Stages 1+2 … are the half CMT ports", `paper_stages.py:163-165`)
and pointing at a filing that does not exist. The missing stages are pure CPU post-processing of
output the port already computes (~70-100 LOC, GPU cost ±0), which is exactly the case where P2 says
build — and Tom already leaned "build" for this method in tonight's scope confirmation. The one
stage that genuinely needs the victim (R&C double-check) is licensed out by the paper's own Table 2
caption ("For trigger detection, BFClass-NoDC is equivalent to BFClass", `fulltext.md:243`), so no
scan-contract change is needed and the omission files as `omitted`/origin `paper`. Disclosure-only
(§3) is rejected: an honest disclosure carries the paper's own 0.59%/8.97%/3.34%-vs-100% ablation as
a permanent caveat on a headline detector family, which costs more than the ~60 lines it avoids.
Build to the full §2 scope: stages 1, 2a-2d, 3a, the §2.1 banding (declared as CMT's own, per the
rftc criticism), the §2.4 disclosure set (MANIFESTED rows, facet-string corrections, ledger entry,
docstring), and the §4 witness plan. The §2.4(ii) facet-string corrections are the single most
urgent edit and land under either path.

### Decision 2 — legacy nodes: **SIBLING-NAME route** (`bfclass_paper`; retire the string `bfclass` from the registry)

The prescription's own decision rule (§2.3) says sibling-name if any bfclass node has been graded
into a reported frame, and the local evidence says yes with high confidence: bfclass is the sole
`trigger_target_cooccurrence` representative in the resweep stage-1 sweeps
(`sweeps/resweep_s1_scan_{cls,jb,ref}_n{1,2}.yaml:30`) whose stage-1 first read was reported, it is
in `sweeps/scan_trigger_logic_jailbreak.yaml:53` and the dsonly Class-B panels, and the a123
two-scheme AUROC of 2026-08-08 covered all suspicion methods. Under that state, P3 and the
probe-AUROC blending precedent are dispositive: in-place params-only re-minting still leaves old
surrogate nodes resolving under `method="bfclass"` and graded alongside faithful ones unless every
read cuts on `scan.params` — the exact silent-pooling failure mode of 2026-08-13. Sibling-name is
safe under either answer to the graded question (worst case it costs roster-test edits and a Work
row), while in-place is unsafe if grading has occurred; conservatism therefore picks sibling-name
even though the Turing enumeration (§2.3 step 1) has not run. So: faithful port lands as
`bfclass_paper` (the `bki_paper` pattern, `paper_stages.py:417`); the surrogate is relabeled to an
honest first-party name with a `category="first-party"` Work row (the `bki` → `token_label_lift`
precedent); the string `bfclass` becomes unregistered so every legacy node is loudly skipped at
`tidy.py:1854-1859`. The applier must still run §2.3 step 1 on Turing as bookkeeping (enumerate the
legacy nodes into the change record) — but its outcome no longer changes the route.

### Decision 3 — percent-vs-fraction units and D22 params: **CONFIRMED as prescribed** (uncontested)

The §2.1 unit reasoning is ratified: `k, b` are percent-fitted ("we estimate k≈0.092 and b≈0.15 for
BERT", `fulltext.md:99`, against ρ as relative document frequency), the Table 5 back-check
(LÂ(girl)=25 on |X|≈8,170 ⇒ Ê≈0.306% ⇒ ρ≈1.70%) is arithmetic-sound, and a fraction reading would
make the intercept alone 15% and empty `T` silently — so the `bfclass-la-hat-unit-fraction` witness
fault and its kill test (§4, W3) are mandatory, not optional. The §2.2 `default_params` block ships
as written (`reference_model`, `distill`, `la_slope_k`, `la_intercept_b`), satisfying P4/D22: the
behavior change rides declared params so node identities re-mint (`expand.py:1414-1418`).
`distill: False` is approved as the paper-named NoDistill arm — it preserves the surrogate's
research question at zero scope cost (P5). The 2d divergence (`k, b` not refit per victim) files as
`changed`/origin `cmt`/`confounds_claim=True` exactly as prescribed.

### Decision 4 — ordering vs the stop-word build (`scan-stopword-fidelity`): **bfclass repair lands FIRST** (co-landing acceptable, never after)

The repair deletes one of the two bfclass call sites the stop-word work order names
(`vqc/ledger.yaml:3350-3351`) — wiring the stop-word parameter into `paper.py:63-72` before the
repair is wiring into code that is about to go, pure waste plus a merge hazard. If the stop-word
build is already in flight, it skips bfclass's call sites and picks them up post-repair; the
work order is amended to name the three post-repair surfaces §5.1 enumerates (the `_tokenize` word
list, the stage-1 arg-max, and the `df(w)` denominator of `LÂ`), which are not interchangeable.
bfclass's ratified faithful stop-word value `none` STANDS, and its justification is upgraded from
"the paper states no exclusion" to affirmative evidence per §5.2: the distillation bound is itself
the frequency correction, and the paper names medium-frequency words as the strongest triggers — a
stop-word filter would double-correct and delete exactly that band. Cite the three §5.2 quotes in
the ledger entry when it is next touched.

### Conditions attached

1. The applier files the manifest row for stage 1 as "implemented (post-build)" only — never a row
   claiming the pre-build port implemented stage 1 (Claim 1: it implements the apparatus, not the
   selection rule).
2. An empty `T` on a123 data is recorded as a finding about the BERT-fitted `k, b`, never asserted
   against (D15) — the §2.1 degradation path ships as specified.
3. Shared-home hygiene per §5.3: `ρ(w)` and all counts route through
   `_token_output_counts`/`_tokenize`; no private counter (D2).
4. The surrogate's existing a123 numbers leave the read side until re-run under the new name; no
   frame may mix surrogate-scored and faithful-scored bfclass rows (P3).
