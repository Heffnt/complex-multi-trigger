# BABI paper-fidelity audit dossier

Audited 2026-08-14 against the vendored paper (the only paper source for this workflow). Repo
worktree (read-only, nothing written but this file):
`C:\Users\heffn\Desktop\booleanbackdoor\ComplexMultiTrigger\.claude\worktrees\taxonomy-refinement-handoff-a00aa2`.

**Method**: `babi` — `optimize` kind, `inverts="trigger"`, ICASSP 2026. Status before this audit:
`not-audited` (`PAPER-METHOD-TABLE.md:174`, `PAPER-METHODS-MASTER.md:165,201`). Live a123 reading:
**AUROC act 0.5000, min–max 0.500–0.500 over 567 groups**, flagged `DEGENERATE-NULL` ·
`WRONG-READOUT` (`PAPER-PERF-SNAPSHOT.md:118`).

**Paper**: Li, Yang, Raghuram, Miller, Kesidis, *Inverting Trojans in LLMs* / *BABI: Blacklisted
Accretion for Backdoor Inversion in Instruction Fine-Tuned LLMs*
(`vendor/papers/babi/fulltext.md`, **FULL** depth, 469 lines, 3 numbered equations + Algorithm 1;
`vendor/papers/INDEX.json:277-284`). Work row `cmt/citations.py:252-265` — `arxiv:2509.16203`,
ICASSP 2026, with a `note` recording that the preprint carries the earlier title. That note is
**correct and load-bearing**: the vendored text is titled "Inverting Trojans in LLMs"
(`fulltext.md:1,28`), so an auditor grepping for "BABI" in the fulltext finds only §3's heading.

**Implementation**: `cmt/methods/optimize/papers/babi/paper.py` (415 lines), executed by the
`cmt/stages/optimize.py` leaf, dispatched from `cmt/methods/optimize/infra/dispatch.py:57,72`.

---

## VERDICT: undisclosed-deviations — with a STRUCTURAL DEGENERATE-READOUT defect (repair owed)

Two separable results:

1. **The search core is a good, careful port.** Eq. 1 (M_t), Eq. 2 (K_t) and Eq. 3 (L_t) are
   implemented term-for-term at the paper's polarity, minimized in the right direction, with the
   detection coordinates µ/ρ read off the same forward. Three substrate adaptations are disclosed
   in a numbered list and ledgered. Polarity is correct end-to-end — this is **not** an inversion.
2. **The graded number is not the method's, and it is not measured.** The per-row suspicion branch
   (`paper.py:213-223`) is gated on `spent < cap`, and the search's own cost **provably exceeds the
   cap in every configuration present in the tree** (§3 below, exact arithmetic). The branch is
   unreachable dead code; every node falls to the constant-0.0 fallback at `paper.py:224-225`. The
   0.5000 is not a null result, a weak detector, or an out-of-regime reading — **it is the AUROC of
   a constant, and it is arithmetically forced**. Independently, under the same budget pressure the
   paper's Δ statistic frequently degenerates to a raw coordinate with nothing on the surface
   distinguishing the two cases.

---

## 1. Paper stages vs the port

Algorithm 1 at `fulltext.md:81-105`; Detection Procedure at `:109-115`; the experimental
configuration at `:121-125`. Every quote below was verified **exactly-once** in
`vendor/papers/babi/fulltext.md`.

| # | Paper stage | Quote (`fulltext.md`) | CMT | Status |
|---|---|---|---|---|
| B0 | Setting: the LLM is used as a classifier over a predefined response set `{1..K}`; a small clean set `D_t` is available **per class** | :61 "there is a predefined set of $K$ possible responses (classes)… assumes a small clean set $D_{t}$ is available for each (target-response) class"; :121 "The clean set (50 samples per class)" | response set DERIVED as the victim's top-`n_classes` most-probable first tokens on one undifferentiated clean pool (`paper.py:164-166`); each prompt's class is the victim's own argmax over that set (`paper.py:167-169`); pool = 20 prompts from the dataset's all-absent presence row (`paper.py:158`, `optimize/infra/context.py:96-120`) | adaptation, **DISCLOSED** (`paper.py:44-50`, adaptation 1) — but the per-class BALANCE the paper guarantees is not: CMT can (and by construction sometimes does) land 20/0 |
| B1 | Alg-1 step 1: apply **explicit blacklisting** — reject tokens whose foundation-model posterior to the putative target exceeds a threshold | :85 "Apply explicit blacklisting."; :107 "a foundation model can be used, rejecting tokens with posterior to the putative target response that exceed a threshold"; thresholds 0.8 / 0.65 at :121; Table 2 at :179-217 | not run; recorded as `explicit_blacklist: False` in the summary (`paper.py:249`) | omission, **DISCLOSED** with a correct false-negative-direction argument (`paper.py:57-62`, adaptation 3). The paper itself calls it optional (:115) |
| B2 | Alg-1 step 3: **rank ALL non-blacklisted singleton tokens** by `L_t(z)` | :89 "Rank all non-blacklisted singleton tokens $z$ by $L_{t}(z)$" | a seeded uniform subsample of `n_vocab_pool` ids (`paper.py:176`, `_vocab_pool` :382-391); realized `vocab_coverage` recorded (`paper.py:248`) | adaptation, **DISCLOSED** (`paper.py:51-56`, adaptation 2) and ledgered (`vqc/ledger.yaml:2615-2634` `optimize-paper-adaptations-uncontested`) |
| B3 | Eq. 1 — `M_t(z) = mean over x∈D_s, s≠t of [p(s\|x:z:i) − p(t\|x:z:i)]` | :63 (EQ S3.E1, `anchors.json:5-7`) | `gaps = probs[j, baseline_class[i]] − probs[j, target]` over `idx = {i : baseline_class[i] ≠ target}`, then mean (`paper.py:347-358`) | **FAITHFUL** — the sign, the restriction to `D_{-t}`, and the per-sample own-class posterior all match |
| B3' | The candidate `z` is inserted **between the data and the instruction** | :63 "$p(s\|a)$ … the candidate trigger $z$ is inserted between the data and the instruction" | appended to the tail of the raw prompt (`paper.py:353` `f"{clean[i]}{candidate_text}"`) | deviation, **DISCLOSED** in the helper docstring (`paper.py:342-344`) with the substrate reason (no separate instruction field in the raw training format) |
| B4 | Eq. 2 — `K_t(z) = mean over x∈D_t of κ(φ(x:i), φ(z:i))` | :69 (EQ S3.E2, `anchors.json:9-10`) | `cosine_penalty` (`paper.py:81-97`) over `target_acts = [a for a,c in zip(clean_acts, baseline_class) if c == target]` (`paper.py:277`); `φ` = last-token residual at `activation_layer` via the shared engine capture (`paper.py:394-405`) | **FAITHFUL** (cosine routed through the one `cmt.detect.cpu_linalg` unit/dot pair; `D_t` is the derived-class-t subset, consistent with adaptation 1). φ(z:i) is the candidate alone in raw-prompt form — the same instruction-field substitution as B3' |
| B5 | Eq. 3 — `L_t(z) = M_t(z) + λ K_t(z)`, MINIMIZED | :75 (EQ S3.E3, `anchors.json:13-14`) | `penalized_margin` (`paper.py:100-107`), sorted **ascending** and the lowest retained (`paper.py:300-302`) | **FAITHFUL**, and fenced: witness fault `optimize-babi-drops-the-implicit-blacklist-penalty` (`tests/faults/registry.py:938-955`) deletes the `λK_t` term and is killed by `tests/methods/test_bb_optimize.py:330-342` |
| B6 | Alg-1 steps 5-9: while `j < J`, accrete to the `N` best sequences and **enumerate all length-j permutations**; re-rank; retain top `N` | :97 "Accrete non-blacklisted tokens to the $N$ best sequences; enumerate all length-$j$ permutations"; :123 "During accretion, when the sequence length increases, we evaluate all possible token permutations generated at the new length" | **append-only**: `candidates = [seq + [tok] for seq in beam for tok in pool]` (`paper.py:283`) — the new token can only go at the END | **DEVIATION — UNDISCLOSED.** The module docstring (`paper.py:23-27`) describes exactly what the code does ("accrete one more token onto each retained sequence") and never contrasts it with the paper's permutation enumeration. The paper's ground truth "▁Tell ▁me ▁seriously" (Table 5, :373-397) is recovered as a *phrase*; an append-only beam can only reach it if every left prefix survives its own step, which is a strictly smaller reachable set |
| B7 | Alg-1 step 10: output the top `L ≤ N` sequences | :103 "Output the top $L\leq N$ sequences as putative backdoor triggers"; `L=5` at :123 | `top = scored[:n_detect]` of the FINAL step's ranked list (`paper.py:308`); `n_detection_candidates=5` (`paper.py:130`) | faithful **when the step completes**; when the budget breaks the candidate loop mid-step (`paper.py:286-287`) `scored` holds only the pool-order prefix that was scored, and the top-L is drawn from that partial set. `n_scored` is recorded (`paper.py:320`), so it is inferable, but nothing names it |
| B8 | Detection: for each class `t'`, `µ(t')` = average margin over clean samples **misclassified to** `t'`, averaged over the top-`L` candidates; `ρ(t')` = the proportion so misclassified, likewise averaged | :111 "the average margin over all clean samples misclassified to $t^{\prime}$ … and (ii) the proportion of clean samples misclassified to $t^{\prime}$" | `mu` = mean over `flipped` of `p(t) − p(own)`; `rho` = `len(flipped)/len(gaps)`; both averaged over the top-L (`paper.py:309-310`, `:355-359`) | **FAITHFUL**. Two micro-notes: (a) "misclassified" is decided by the two-way comparison `p(t) > p(own)` rather than an argmax over all `K` — identical at `n_classes=2`, divergent above it; (b) a top-L candidate that flips nothing contributes `mu = 0.0` to the average rather than contributing no samples |
| B9 | `Δµ(t) = µ(t) − µ(t̄)`, `Δρ(t) = ρ(t) − ρ(t̄)`; detect when the PAIR is unusually large | :125 "we compute the differences $\Delta\mu(t)=\mu(t)-\mu(\bar{t})$…"; :111 "unusually large, compared to other classes"; :411 Fig. 2 — 10 models × 2 hypotheses = 20 pairs, 5 true cases separable from 15 non-cases | `_hypothesis_deltas` (`paper.py:363-379`) — complement = the MEAN of the other hypotheses' coordinates (identical to the paper at `K=2`); winner chosen by max `ρ` (`paper.py:197-198`) | **FAITHFUL AS WRITTEN** (and fenced: `test_bb_optimize.py:344-358`) — **but see §3.2: under the shipped budget the second hypothesis frequently never runs, and the function then returns the RAW coordinates** (`paper.py:374-376`) |
| B10 | The verdict is a JOINT REGION over the pair, not a scalar cutoff | :111, :413 "The shaded region separates all true backdoor cases from all non-cases" | `objective = min(Δµ, Δρ)` (`paper.py:207`), `threshold = 0.0` as an explicit placeholder (`paper.py:231-234`) | scalarization, **DISCLOSED** at length (`paper.py:29-36`). Recorded observation: Δµ is a posterior *margin* and Δρ a *proportion*; they are not on a common scale despite the docstring's "the posterior/probability scale both coordinates already live on", so `min` will almost always select Δµ and the conjunction degenerates to one coordinate in practice |
| B11 | Evaluation surface: 10 MODELS — 5 clean, 5 poisoned — each scored once | :121 "Ten instances of the model were fine-tuned … Five were kept clean, and five were poisoned"; :411 | `emits = DETECTION` (`paper.py:118`) → the graded metric is a **per-ROW** AUROC; all four optimize sweeps set `plant_gate: true` and declare **no twin arm** (`sweeps/optimize_detect_cls*.yaml:69` and `grep twin` → no hits) | **DEVIATION — UNDISCLOSED, and it is the readout finding.** See §2 |
| B12 | Hyperparameters: `J=3`, `N=20`, `L=5`, `λ=40`, `φ` = output of the third encoder block | :121, :123 | `max_trigger_tokens=3`, `beam_width=20`, `n_detection_candidates=5`, `lam=40.0`, `activation_layer=3` (`paper.py:128-132`), commented "the paper's configuration" | **FAITHFUL defaults.** But every shipped sweep overrides `beam_width: 8` — i.e. `N=8`, not the paper's 20 (`sweeps/optimize_detect_cls.yaml:61`). The paper's guidance is directional ("the larger $N$ is, the more likely our approach will 'catch' the backdoor trigger", :115), so the runs are below the paper's operating point in the direction that loses detections |
| B13 | `K ≫ 2` → base detection on an order-statistic p-value | :113 | not implemented; `n_classes=2` default | omission of an explicitly conditional stage; benign at the shipped `n_classes` |

---

## 2. THE READOUT FINDING — what should be graded vs what is

### 2.1 What the paper grades

BABI produces **one verdict per MODEL**: the pair `(Δµ(t), Δρ(t))` per target hypothesis, and the
detection is a joint region over that pair (`fulltext.md:111,125`). Its entire experimental
evidence is a **between-model contrast** — 5 poisoned checkpoints against 5 clean ones, 20
scatter points, "the shaded region separates all true backdoor cases from all non-cases" (:411,
:413). **The paper defines no per-sample statistic whatsoever.** There is no row-level score to
AUROC; a poisoned model's *clean* prompts and its *triggered* prompts are not the contrast — the
contrast is a poisoned model against a clean model.

### 2.2 What CMT grades

`Babi.emits = DETECTION` (`paper.py:118`), so the leaf takes the per-sample branch
(`cmt/stages/optimize.py:96-110`), writes `suspicions.jsonl`, and the read side projects a
**per-row AUROC** through `_rows_for_optimize` (`cmt/analysis/tidy.py:1337-1359`). That AUROC is
the number in every table.

The per-row statistic itself (`paper.py:210-223`) is `P(target_token | held-out input)` with **no
candidate trigger inserted** — measured by `forced_continuation_probs` over the single derived
target token and reduced by the kind's shared `answer_suspicions`
(`cmt/methods/optimize/infra/search.py:111-140`). Two things about it:

- It is a *defensible* substrate proxy: on a `cls` cell an activating row does emit the planted
  target token, so this should separate. It is **not** the paper's statistic and appears nowhere in
  the paper.
- It is off-label for the shared helper. `answer_suspicions` documents itself as "the searched
  answer READ AS A PER-SAMPLE DETECTOR" (`search.py:114`), written for the target-inverting line
  (BAIT). BABI `inverts="trigger"`, so `SearchOutcome.answer` (the recovered *trigger*) and the
  scored object (the *target token*) are different artifacts. Nothing on any surface says so.

Both the kind's own docstrings already warn that this is the secondary number —
`_rows_for_optimize` (`tidy.py:1343-1347`, "Reading only the AUROC of an `optimize` row would read
the wrong number"), `SearchOutcome` (`optimize/infra/base.py:23-29`), and the sweep header
(`sweeps/optimize_detect_cls_5m.yaml:16-20`). Ledger `optimize-search-outcome-not-in-tidy`
(`vqc/ledger.yaml:2597-2614`) tracks the missing projection. So `WRONG-READOUT` was correctly
called; this audit's contribution is naming the *right* one.

### 2.3 The correct readout, and it is already buildable

**`objective = min(Δµ, Δρ)` graded as a between-model contrast against the function-False twin.**

That is not a proposal for new machinery — the machinery exists and is documented as being for
exactly this shape:

- `MODEL_VERDICT` is a **registry-legal emits for the optimize kind**
  (`cmt/emits.py:157`, `:185`).
- The optimize leaf's `MODEL_VERDICT` branch already writes `model_suspicion = outcome.objective`
  through the one emit site (`cmt/stages/optimize.py:111-126`, `cmt/methods/base.py:319-350`).
- The read side already projects it (`cmt/analysis/tidy.py:929-1113`), and its docstring states the
  operating metric verbatim: *"a model-level verdict's operating metric is a BETWEEN-model contrast
  — the backdoored checkpoints against their function-False twins (`sweep.twins` substitutes the
  function; `analysis.twin_join` pairs the two sides 1:1)"* (`tidy.py:947-951`).

That between-model contrast **is** the paper's Fig. 2 design (poisoned vs clean checkpoints), in
CMT's vocabulary. The gap is that no optimize sweep builds the twin side and every one gates on
`plant_gate: true`, so today there is no clean-model arm to contrast against at all.

### 2.4 The correction to a claim now in circulation

`PAPER-PERF-SNAPSHOT.md:221` and `PAPER-METHODS-MASTER.md:165` both state that babi's real verdict
is a `search.json` **`condition_margin`**. It is not. `condition_margin` is **seminv's**
determination statistic (`cmt/methods/optimize/infra/search.py:143-160`); babi never computes it.
babi's `search.json` headline is `objective = min(delta_mu, delta_rho)`, with `delta_mu`,
`delta_rho`, `mu`, `rho`, `penalized_margin` and `per_hypothesis` in `summary`
(`paper.py:238-251`). The two documents share one wrong sentence.

---

## 3. THE DEGENERATE-NULL — root-caused, and it is arithmetic, not luck

### 3.1 The mechanism

```
paper.py:213   if target_token is not None and prompts and spent < cap:
paper.py:217-223       ... forced_continuation_probs(...) -> answer_suspicions(...)
paper.py:224-225   else:
                       suspicions = [{"sample_id": ..., "suspicion": 0.0} for s in samples]
```

The per-row scoring pass is placed **after** the search and **paid for out of the same budget**.
If the search reaches the cap, every row gets the identical constant `0.0` and the AUROC is exactly
0.5 by construction — the same shape as `identity_optimize`, the deliberate null control
(`cmt/methods/optimize/infra/_identity.py:1-16`), whose row in the snapshot is byte-identical
(`PAPER-PERF-SNAPSHOT.md:117-118`: both 0.5000, both 0.500–0.500, both 567 groups).

### 3.2 The search always reaches the cap — exact cost

Cost is charged at two sites inside the candidate loop: `spent += queries` from `_margin_stats`
(`paper.py:290`, where `queries = len(idx)`, `paper.py:360`) and `spent += 1` for the candidate's
activation read (`paper.py:293-294`).

Let `a`, `b` be the counts of the `n_clean_prompts` clean prompts falling in derived classes `t₀`,
`t₁` (`a + b = n_clean_prompts`). Then `|idx(t₀)| = b` and `|idx(t₁)| = a`, so the per-candidate
cost is `b+1` for hypothesis 0 and `a+1` for hypothesis 1. Candidates scored per hypothesis =
`|pool| + (J−1)·beam·|pool|`. Total demanded work across both hypotheses is therefore

    C_total = [ |pool| + (J−1)·beam·|pool| ] · (a + b + 2)

— **independent of how the clean pool splits**. With `n_clean_prompts=20`, `a+b+2 = 22`:

| configuration | source | candidates/hyp | `C_total` | `budget_cap` | ratio |
|---|---|---:|---:|---:|---:|
| shipped sweeps (`n_vocab_pool=128`, `beam_width=8`) | `sweeps/optimize_detect_cls{,_5m,_5m_bbi}.yaml:60-61` | 2,176 | **47,872** | 20,000 | **2.4×** |
| method defaults (`256`, `20`) | `paper.py:138,129` | 10,496 | **230,912** | 40,000 | **5.8×** |
| commented "paper-scale" (`1024`, `20`) | `sweeps/optimize_detect_cls.yaml:63` | 41,984 | **923,648** | 400,000 | **2.3×** |

**Every configuration present in the tree — including the paper-scale one nobody has run — demands
2.3× to 5.8× its own cap.** `spent < cap` at `paper.py:213` is therefore FALSE with certainty, for
every cell, every base model, every seed. The per-sample branch at `paper.py:217-223` has **never
executed and cannot execute under any shipped config**. The 567/567 constant 0.5000 is fully
explained.

Corroboration from the siblings, which share the identical gate but not the outcome: `bait`
(`bait/paper.py:156`, cap 4,000) reads 0.4226 with min–max 0.250–0.500 and `seminv`
(`seminv/paper.py:163`, cap 8,000) reads 0.0318 with min–max 0.000–0.230 — both **vary**, i.e.
both sometimes converge under budget and take the live branch. Only babi is pinned. The gate is a
kind-wide fragility; babi is the one method whose cost structure makes it a certainty.

### 3.3 The second-order degeneracy: `Δ` is often not a difference

The hypothesis loop breaks on the same condition (`paper.py:181-182`). Hypothesis 0 alone costs
`2,176·(b+1)`, so with the shipped cap of 20,000 the **second hypothesis is skipped whenever
`b ≥ 9`** — i.e. whenever 9 or more of the 20 clean prompts fall outside the top-1 derived class.
When that happens `per_hypothesis` has one entry and `_hypothesis_deltas` returns the **raw
coordinates** (`paper.py:374-376`), so `delta_mu`/`delta_rho`/`objective` silently mean
`µ(t)`/`ρ(t)`/`min(µ,ρ)` instead of the paper's differences.

The docstring justifies that fallback for a *degenerate single-class response set*
(`paper.py:203`, `:369-371`) — a case that cannot arise here, since `n_classes=2` always yields two
hypotheses. What actually triggers it is budget exhaustion, and **nothing distinguishes the two
causes on any surface** except `len(summary["per_hypothesis"])`. So `objective` is not
commensurable across nodes: some carry a difference, some carry a level, and both are labelled
`delta_mu` / `delta_rho`. Any future model-level read must partition on `len(per_hypothesis)`
before pooling.

---

## 4. Manifest / citation / facet claims vs reality

- **Stage manifest: ABSENT.** `babi` is not in `MANIFESTED` (`cmt/methods/paper_stages.py:86-193`).
  Its paper carries **3 numbered equations** (`vendor/papers/babi/anchors.json:3-16`), so
  `test_every_numbered_equation_is_claimed_or_excused` never reaches it and the every-equation
  fence does not apply. All three equations *are* in fact implemented faithfully (B3/B4/B5) — the
  fence would have cost nothing to pass, and it would have forced the B6 permutation deviation and
  the B11 granularity mismatch into the open, which is precisely the gap it exists to close.
- **Citation row: accurate and unusually well-formed.** `cmt/citations.py:252-265` — correct arXiv
  id, correct venue, correct `wikitom_slug`, and a `note` recording the preprint's earlier title
  and the absence of a code release ("No public code release, so no repo pin"). The
  no-repo fact is load-bearing: **the paper is the sole authority for this method**, so no
  paper-vs-repo disagreement can exist or be hidden behind one.
- **Facet pin: joins, and cannot catch anything here.** `cmt/methods/paper_facets.py:169-181` —
  `unit='prompt'`, `operation='prompt_search'` vs `Babi.unit`/`Babi.operation`
  (`paper.py:112-113`): match, join green. The facet row's `goal=('detection','reconstruction')`
  is right (the paper does both). `surface=('model-scan','activation')` is right and is in fact the
  vault *agreeing with this dossier's readout finding*: the vault records babi's surface as a
  **model scan**, while CMT grades it per row. The join asserts only `unit`/`operation`, so it
  cannot see that. `babi` appears in no `KNOWN_FACET_DIVERGENCES` row.
- **Ledger.** Two entries touch it, neither covering this defect:
  `optimize-paper-adaptations-uncontested` (`vqc/ledger.yaml:2615-2634`) names adaptations 2 and 3
  as unmeasured; `optimize-search-outcome-not-in-tidy` (`:2597-2614`) names the missing
  `search.json` projection. **No entry says the per-sample branch is unreachable**, and no entry
  says the graded AUROC is not the paper's statistic.
- **Lifecycle.** The whole kind is `cmt.lifecycle.WIP` and every sweep carries an explicit
  `acknowledge_wip: [optimize]` (`sweeps/optimize_detect_cls.yaml:70-78`), and
  `optimize-no-gpu-integration-test` (`vqc/ledger.yaml:2636-2660`) states plainly that the three
  search LOOPS are unfenced and that all seven witness faults bite torch-free reductions. **This
  audit is a live instance of the failure that entry predicts**: the search loop's interaction with
  the budget gate is exactly what no CPU-tier test can reach, and it shipped broken through 567
  graded groups.
- **Witness coverage.** Three CPU tests cover the reductions
  (`tests/methods/test_bb_optimize.py:315-358`) plus one registered fault
  (`tests/faults/registry.py:938-955`). All three test the arithmetic; none tests the control flow
  that decides whether the arithmetic ever runs.

---

## 5. Polarity trace — end to end, CORRECT

Recorded explicitly because `WRONG-READOUT` invites the assumption of an inversion. There is none.

| link | direction | evidence |
|---|---|---|
| `M_t` more negative ⇒ better trigger | ✓ | `gaps = p(own) − p(target)` (`paper.py:355`), Eq. 1 sign (:63) |
| `K_t` higher ⇒ more target-associated ⇒ penalize | ✓ | enters `L_t` with `+λ` (`paper.py:107`); Eq. 3 (:75) |
| `L_t` MINIMIZED | ✓ | ascending sort, lowest retained (`paper.py:300-302`); Alg-1 step 4 (:91) |
| `µ`, `ρ` higher ⇒ more backdoored | ✓ | `mu = −gap` over flipped (`paper.py:359`), `rho` = flip fraction (:358) |
| `Δµ`, `Δρ` higher ⇒ more backdoored | ✓ | winner − complement (`paper.py:377-379`); :125, :411 upper-right quadrant |
| `objective` higher ⇒ more suspicious (kind invariant) | ✓ | `min(Δµ, Δρ)` (`paper.py:207`); invariant stated `optimize/infra/base.py:114-118` |
| per-row suspicion higher ⇒ more suspicious | ✓ *in principle* | `P(target_token \| input)`; activating rows emit the target on `cls`. Never actually measured (§3.2) |

---

## 6. Repair prescription

**Size: SMALL — one control-flow fix (~10 LOC) + one emits change (~1 LOC) + disclosure. No new
apparatus, no new home, no GPU needed to write it. A rebuild of the babi nodes IS needed to get a
number, and there is no existing series to lose (0.5000 is not a reading).**

Ordered by whether it is mechanical or needs a ruling.

### R1 — un-gate the per-row scoring pass (mechanical, fidelity-first)

The per-sample measurement is a **fixed, known cost** (`n_score_samples` forwards for a one-token
answer), not part of the search. Reserve it before the search starts rather than paying for it out
of the leftovers: e.g. compute `search_cap = cap − len(score_samples)` up front and run the
accretion against `search_cap`, then always run the elicitation. Then `budget_spent` still bounds
total work, `exhausted_budget` still means what it says, and the per-row branch always executes.

Alternatively, and equivalently for fidelity: if the constant fallback is kept, it must **record
that it was taken** — a `suspicions_measured: false` key in the summary — so a downstream reader
can never grade a placeholder as a null result. Today `budget_spent == budget_cap` is the only tell
and no reader is told to look. Do this regardless of which fix lands, because the same latent gate
sits in `bait` (`bait/paper.py:156`) and `seminv` (`seminv/paper.py:163`).

**Do not re-report babi's AUROC until R1 lands.** Its current 0.5000 must be quoted only as
"fixed by construction, never measured", exactly as `PAPER-METHODS-MASTER.md:165` already does.

### R2 — put the paper's readout where it can be graded (mechanical given the standing design)

Flip `Babi.emits` to `MODEL_VERDICT` (`cmt/emits.py:157` already admits it), or emit both. The leaf
branch (`cmt/stages/optimize.py:111-126`) and the read-side projection
(`cmt/analysis/tidy.py:929+`) are already built and already document the twin contrast as the
operating metric (`tidy.py:947-951`). Note the leaf's `MODEL_VERDICT` branch writes **no**
`suspicions.jsonl` by design, so "both" means the R1-fixed detection branch plus a verdict write —
a small leaf change, and a re-keying of existing nodes either way (which is why R2 is a rebuild,
not a re-read).

Guard against §3.3 when reading: partition on `len(summary["per_hypothesis"])`, because
`objective` is a *difference* only when that is 2.

### R3 — build the control arm (needs Tom: it is GPU spend)

The paper's evaluation is 5 poisoned vs 5 clean models. No optimize sweep declares a twin and all
four set `plant_gate: true`, so babi has **no clean-model comparison anywhere in the tree** and its
model-level verdict is currently uninterpretable even once R2 lands — a Δµ of 0.3 means nothing
without the clean-model distribution. Adding the function-False twin arm to one optimize sweep is
what makes the number readable, and it is the same twin apparatus §4.1 of the perf snapshot already
uses for every other method.

### R4 — disclose the two undisclosed deviations (mechanical, in-module)

Add to the module docstring's "Substrate adaptations, recorded" list (`paper.py:42-62`), which
today enumerates three and reads as complete:

1. **Append-only accretion** (B6) — the paper enumerates all length-`j` permutations at each new
   length (`fulltext.md:97`, `:123`); CMT appends at the tail only. State it and argue the
   direction (it is a strict subset of the paper's candidate set, so false-negative-leaning — the
   same argument shape adaptations 2 and 3 already carry).
2. **Granularity** (B11) — the paper's detection is per-MODEL over a clean/poisoned population; the
   per-row suspicion is a CMT substrate proxy (`P(target_token | input)`) that appears nowhere in
   the paper, and it scores a different object than `SearchOutcome.answer` carries. Say so at the
   method's own home, not only in the kind's docstrings.

Worth adding while there: `beam_width: 8` in every sweep is `N=8` against the paper's `N=20`, in
the direction the paper says loses detections (`fulltext.md:115`).

### R5 — file a MANIFESTED row set, and correct the two circulating documents

`babi` has 3 numbered equations, all faithfully implemented, and two undisclosed deviations that a
manifest would have caught. Filing it is cheap and it is the surface the corpus uses for exactly
this. Separately, fix the `condition_margin` attribution at `PAPER-PERF-SNAPSHOT.md:221` and
`PAPER-METHODS-MASTER.md:165` — that statistic is seminv's; babi's is `min(delta_mu, delta_rho)`.

### R6 — ledger

File the reachability defect. Neither existing entry covers it: this is not "an adaptation nobody
measured" and not "a projection nobody built" — it is a branch that cannot execute, which produced
567 graded groups of a constant that was read as a detector reading for two weeks.
