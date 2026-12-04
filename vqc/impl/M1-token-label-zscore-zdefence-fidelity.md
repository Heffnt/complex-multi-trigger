# M1 — `token_label_zscore` → faithful to Z-Defence (He et al., EMNLP 2023), Z-Token arm, detection stage

**Cites:** D2 (route through homes), D11 (spec/code conflict → escalate), D15/D17 (record, never
assert), D22 (no in-place kernel edits — new behavior is a new hashed param), paper-stage fidelity
mechanism (`cmt/methods/paper_stages.py`; every ported stage anchored to an exactly-once quote in
`vendor/papers/spurious-correlation-defense/fulltext.md`).
**Depends on:** nothing. **Ruled by Tom 2026-08-17** in the method-by-method fidelity walkthrough
(session on the `PAPER-DETECTION-READY` roster). Read `cmt/methods/scan/papers/debite/paper.py`
and `cmt/methods/scan/infra/tokenize.py` before starting.

## Rulings this order implements (Tom, 2026-08-17)

1. The recipe answers to **Z-Defence only**. DeBITE (Yan et al., ACL 2023 §6) is primarily an
   attack paper; its defense is a one-paragraph byproduct with no reference implementation
   (the BITE repo at the pinned commit contains no defense code — verified 2026-08-17).
2. Z-Defence **purifies** the training set (removes rows, retrains) rather than scoring rows.
   That is **recorded, not fixed** — too large a change for CMT's detection-terminal scan kind.
   But the paper's own §4.2.1 evaluates its removal decision as a per-sample classifier (FRR/FAR,
   Table 2), so the faithful move is to **expose that per-sample verdict** alongside CMT's
   continuous score.
3. **AUROC of the continuous score stays the headline** graded metric; FRR/FAR from the paper's
   flag are reported beside it.
4. Only **binary** label settings matter (SST-2 cls, jailbreak, refusal are all 2-label);
   multi-class unfaithfulness is **disclosed**, not parametrized.
5. Everything else below is **disclose**, no code change.

## Ground truth established in the walkthrough (do not re-derive)

- The statistic as coded (`debite/paper.py:104-116`, `tokenize.py:79-122`) is algebraically the
  paper's Eq. 1–2: document-frequency counts (Eq. 2 indicator), empirical-marginal null
  p(y|a) ≈ p(y) (§3 "derived from the training set"), one-proportion z. Per-word score = max over
  labels of positive z; per-row suspicion = max over the row's distinct tokens.
- **On 2-label settings the paper's rule and CMT's rule flag the same rows.** Paper: two-sided
  shortlist of (word,label) pairs, remove a row iff it contains a shortlisted pair matching its own
  label. In binary, z(w, y₁) = −z(w, y₂) exactly, so both pairs of an extreme word are shortlisted
  and every row containing the word is removed regardless of label — identical to CMT's
  label-agnostic max. Consequence: the a123 partial-contrast collapse (0.994 act → 0.656 partial)
  is **faithful behavior of the published rule, not a port defect** (correction of an earlier
  claim; put this on record).
- On |labels| > 2 the two rules differ (paper removes only rows carrying the target label; CMT
  scores every row containing the word). Not a CMT setting. Disclose.
- The authors' repo (`reference_repos/spurious-correlation-defense/z_filtering.py`, verified)
  contradicts its own paper on: term-frequency counting (paper Eq. 2 is document frequency),
  uniform null 1/|labels| on the live line (paper: empirical marginal), threshold mean ± 20·SD
  (paper §4.2.1: 18). CMT follows the **paper** on all three; record the repo values on the rows.
- **No `PaperStage` manifest rows exist for this method today** (paper_stages.py has zero rows for
  `token_label_zscore` / `debite` / `spurious-correlation-defense`; `rftc`'s manifest at
  ~`paper_stages.py:6374` cites a "DeBITE removal row" that does not exist).

## Build

### 1. ADD the paper's per-row verdict (new hashed param, D22)

- New param `outlier_sd: float = 18.0` (paper §4.2.1 "18 standard deviations"; the repo's 20
  recorded on the manifest row). Hashed → mints new addresses; existing nodes stay reachable
  under their old spelling (there is no old spelling of this param — an absent key means the
  pre-M1 kernel; keep that reading loud in `analysis.tidy`).
- In-recipe, over the full population of (word, label) z-values already computed:
  `mean`, `sd`; shortlist pairs with `z > mean + outlier_sd·sd` or `z < mean − outlier_sd·sd`
  (two-sided, §3 "high magnitude z-scores").
- `z_defence_flag[row] = any((t, y_row) in shortlist for t in tokens(row))` — the row's OWN label
  (§3 "discard all training instances containing these label-conditioned features"). On binary
  labels this equals "contains any shortlisted word"; implement the own-label form anyway so the
  disclosure "unfaithful for |labels|>2" is about the *max-based continuous score*, not the flag.
- Emit per row: `suspicion` (unchanged continuous max-z) **and** `z_defence_flag`.
- Emit per node (diagnostic, D15 data): `outlier_threshold_lo/hi`, `n_pairs`, `n_shortlisted`,
  and the shortlist itself `[(word, label, z, n_rows)]` (cap + `truncated` qualifier as
  `decoma_pairs.json` does). This restores the word-level output the paper produces.
- Guard: a shortlist that is empty is a valid null (flag all-False), recorded, never repaired.

### 2. READ SIDE

- From `z_defence_flag` + ground truth compute **FRR** (clean rows flagged / clean) and **FAR**
  (poisoned rows unflagged / poisoned) as the paper defines them (§4.2.1). Report beside AUROC.
- Assert consistency: the flag is one operating point on the continuous score's ROC (a row is
  flagged iff its max-|z| token clears the cut) — check the (FRR, 1−FAR) point lies on the curve.
- Note in the report reader: present-but-non-activating rows are clean training rows, so under
  the paper's metric they surface as **false rejections** — the presence-reading is visible as FRR.

### 3. DISCLOSE — author the manifest (`PaperStage` rows, exactly-once anchors)

| # | Stage | status | confounds_claim | note |
|---|---|---|---|---|
| Z3 | Purification (row removal) + retrain, ASR/CACC (§3 "Removal of Poisoned Instances", §4.2.2) | omitted | False | kind-level ruling: scan kind is detection-terminal; the paper's own §4.2.1 detection stage is what CMT implements. Continuous suspicion is a monotone relaxation of the removal rule (row flagged iff any token clears the cut). |
| Z4a | Bigram lexical features (§3 "unigrams or bigrams") | omitted | False | authors' own App. B finds bigrams comparable and their repo comments the bigram z out; CMT triggers insert at random positions, defeating adjacency. |
| Z4b | Z-Tree (constituency ancestor paths, Stanza) and Z-Seq default (§3, §4.2.1) | omitted | False | targets syntactic-template triggers CMT does not run; Stanza dependency. The port is the **Z-Token** arm (§4.3.1, §4.3.3). |
| Z1/Z2 | Sidedness + label conditioning: paper two-sided, own-label; CMT one-sided, max-over-labels | changed | False on binary; **True for \|labels\|>2** | proven identical on 2-label settings (z(w,y₁) = −z(w,y₂)); all CMT settings binary. |
| Z5 | Null prior p(y\|a) ≈ p(y) from the training set (§3) | implemented | False | paper-faithful; **repo live line uses uniform 1/\|labels\|** — record. |
| Z6 | Tokenizer (paper-silent) | changed (cmt) | False | `\w+` on lowercased input; direction = under-detection (a capitalized inserted trigger merges with natural lowercase occurrences, diluting p̂). Repo: whitespace split, no lowercasing. |
| Z7 | Counting unit (Eq. 2 indicator = document frequency) | implemented | False | paper-faithful; **repo counts term frequency** — record. |
| Z8 | Label y on generative settings | changed (cmt extension) | False | comply/refuse via the refusal-keyword predicate (`cmt/methods/label_mode.py`); paper is classification-only. |
| Z9 | Stop-word filter | implemented (none) | False | neither paper nor CMT filters; ledger `scan-stopword-fidelity` adjudicated "none". |
| Z10 | Threshold value 18 vs repo 20 | implemented as param | False | default 18 (paper); 20 recorded. |

### 4. CITATION + NAME

- `paper = Citation("spurious-correlation-defense")`; move `"debite"` to the `also` slot
  (registry semantics: references, never sources). This **reverses the 2026-08-15 co-equal
  ruling** — file it in `vqc/steering.yaml` as Tom's 2026-08-17 ruling with the reason (DeBITE is
  an attack paper; no defense implementation exists).
- Keep the recipe name `token_label_zscore` (descriptive, not paper-bound); renaming would orphan
  every existing node (the `bfclass` precedent).
- Fix `rftc`'s manifest reference to a "DeBITE removal row" (point it at Z3 above).

### 5. CORRECTION on record

- Wherever the partial-contrast collapse of this method is discussed
  (`dev/handoff/detector-batch/*`, any report), add: faithful behavior of the published rule on
  binary labels; not a port defect.

## Verify

- Unit: on a synthetic 2-label corpus with one planted word, `z_defence_flag` == (max-|z| token
  clears cut) for every row; FRR/FAR reproduce hand counts; the (FRR, 1−FAR) point lies on the ROC.
- Witness fault (D8): flip own-label to max-over-labels on a 3-label synthetic corpus and assert the
  flag set changes; flip `outlier_sd` and assert the shortlist size moves.
- Manifest guard: every row above has an exactly-once anchor; `MANIFESTED` includes the method.
- Full tier green (`pytest -m "not gpu"`), `uvx mypy --no-incremental` Success.

## Out of scope

- Any change to the continuous statistic. Any retrain. Bigrams / Z-Tree. Multi-class faithfulness.

## Could not verify (carry forward, do not silently resolve)

- Whether "18 standard deviations" is computed over unigram (word,label) pairs only or over all
  features — paper wording implies unigrams; repo uses unigram pairs. Use unigram pairs.
- Whether the trigger clears 18·SD on CMT's corpora at every poison rate — a finding to record.
