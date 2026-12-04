# PAPER-PERF-SNAPSHOT — best-available per-method a123 detector performance

> **CORRECTION 2026-08-17 — `token_label_zscore` (work order `vqc/impl/M1`).** Two things this
> document says about that row are now wrong, and both are corrected in
> `repairs/M1-ZDEFENCE-2026-08-17.md`. **(1) CITATION:** the 2026-08-15 "co-equal sources / cite
> both" ruling is REVERSED. Z-Defence (He et al., EMNLP 2023) is the SOLE source; DeBITE (Yan et
> al., ACL 2023) is an `also` REFERENCE — BITE is an attack paper whose defense is a one-paragraph
> §6 byproduct with no defense code in its repo. Wherever this file says "cite both", **cite
> Z-Defence**. **(2) THE PARTIAL COLLAPSE:** the 0.994 → 0.656 activation-to-partial drop is
> FAITHFUL behavior of the published rule on binary labels, not a port defect — the paper removes
> any row containing a shortlisted trigger word and counts a clean one so removed as a FALSE
> REJECTION (its own §4.2.1 metric, now computed per node by `cmt/analysis/z_defence_flag.py`).

**Compiled 2026-08-14.** Agent scratch (D12/D26): a working brief for Tom's paper-planning table.
Cited by no code and no spec. Every row is a *compilation from local handoff/analysis documents* —
nothing here was recomputed, and no cluster was touched (the Turing lane is owned by another agent).

Vocabulary: `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms".

---

## 0. VALIDITY LEGEND — read before quoting any number

### 0.1 The blending defect (the reason this document exists)

`cmt/analysis/frames/y_frame.py::_build_detector` grouped detector rows on a 3-tuple that did **not
include `method`**, because `probe` and `optimize` are `projected=False` config levels and therefore
contribute no raw `<level>.method` column. Every probe (and optimize) method on a cell was collapsed
into ONE row holding their **count-weighted mean** (arithmetic residual 1.11e-16 over 1,142 blended
groups), labelled with an arbitrary `.first()` method name.

- **Window: 2026-07-22 (`01f9f72b`, probe kind lands) → 2026-08-13 20:37 (`cfff1d1f`, the fix).**
  `optimize` joins at 2026-07-30 (`8e5454fa`). *The "2026-07-28" in circulation is wrong* — corrected
  by `dev/handoff/HANDOFF-probe-blend-rederivation.md` §0(b); no commit touches `y_frame.py` that day.
- **The blend is RANK-DESTROYING, not merely value-shifting.** Every method on a cell read the *same*
  number, so a qualitative claim ("A beat B") from the window is as suspect as a numeric one.
  `mad_quirky` exceeds 0.9 in 523/567 groups; the blended reading exceeds 0.9 in **zero**.
- **Blast radius on disk is EMPTY** — no saved artifact carries a blended number (established by
  reading files, not trusting timestamps). The damage is confined to numbers transcribed into prose
  during the window. Ledgered `probe-blend-window-readings-unreconciled`.
- Raw `detection.json` / `suspicions.jsonl` are fully intact ⇒ everything below is a **re-read**, not
  a recompute. No GPU was involved in producing any number in this file.

### 0.2 Read-path codes (the provenance column)

| Code | Meaning | Trustworthy? |
|---|---|---|
| **RAW-REDERIVE** | The 2026-08-14 de-blended re-read: one tidy (`tidy_n3.parquet`, 568,891 rows, currency-verified byte-identical against a fresh rebuild), Y-frame built twice in-process under the live vs restored cut. Script `dev/handoff/probe_blend_rederive.py`; outputs `dev/handoff/probe-blend-rederive/out_{all,planted}/`. | **YES** |
| **RAW-NODE** | Per-node read direct from disk — `regrade_nodes.csv` / `two_schemes_*` / `twin_grid` on Turing, or the `cmt.analysis metric` CLI. Never passes through `y_frame`. | **YES** |
| **YFRAME-BLENDED** | Anything read via `cmt.analysis estimate`, `analysis_report.md`, or `cmt.analysis trajectory` inside the window. | **NO — do not report** |

`cmt.analysis metric` / `coverage` / `tidy` were always CLEAN (direct-from-disk). `defense`, `scan`,
`interp`, `causal` are `projected=True` levels and were **never** blended (their delta is exactly 0.0).

### 0.3 Contrast schemes (`cmt/detect/detect.py::GRADE_SCHEMES`)

Three real sample categories: **(a) clean/triggerless**, **(b) partial** = present-but-non-activating,
**(c) activating**.

- **`activation`** — POS=(c), NEG=(a). "Triggerless vs activating." The headline; its negative pool is
  the single triggerless row, so it is trivially separable and ceilings out.
- **`non_activating`** (written "**partial**" below) — POS=(c), NEG=(b). **The real test** — the cell
  that single-word triggers leave empty. More reliable in 13 of 20 model-bearing methods.
- **`partial_vs_clean`** — POS=(b), NEG=(a), custom; computed for `mad_quirky` only.
- **`full_lattice`** — POS=(c), NEG=(a)∪(b).

**Structural trap (F4):** `tidy.py::_rows_for_blind_epoch_detector` hard-stamps `scheme="activation"`
for probe-kind rows. So every probe-kind *partial* number below comes from a separate Turing re-grade
of `suspicions.jsonl`, never off tidy. Also: a defense detector's tidy `activation` value is its OWN
self-graded number pooling clean+partial as negatives (≈ `full_lattice`), NOT the CMT `activation`
scheme — max Δ 0.80.

### 0.4 Caveat codes

| Code | Meaning |
|---|---|
| `CLEAN` | No known structural caveat on the number itself. |
| `FROZEN-PRESENCE` | The per-function AUROC is a **bookkeeping identity** over a presence-row field the detector reads *without ever seeing the boolean function*: AUROC_act(f) = mean over f's activating presence rows of a fixed 𝑎ᵣ. **9 of 36 a123/cls series** clear cv-row7 R²>0.6. A metric correlation of 0.86 is therefore NOT evidence of a detection mechanism. |
| `OUT-OF-REGIME` | Training-set-filtering defense run on a balanced inference-time eval pool — its assumption (poison as coherent minority in a contaminated pool) is inverted. **The null is about the regime, not about boolean triggers.** Designed-regime rerun RULED "DO IT" 2026-08-14 (item 8.5); pending. |
| `DEGENERATE-NULL` | Value is fixed by construction (n_pos or n_neg = 0, or a constant score), not measured. |
| `INVERTED` | Reliably below 0.5. Report the recovered object, not the raw polarity. |
| `WRONG-READOUT` | AUROC is not this method's designed headline. |
| `TEXT-NOT-PLANT` | Twin control shows the separation survives with **no backdoor present** — it reads the text, not the plant. |
| `CLONE` | Duplicates another series; any "N of M methods agree" statistic double-counts it. |
| `PEAK-AT-MEASUREMENT` | The elected read epoch is the **highest-plantedness checkpoint recorded at the time of measurement** — `epoch: peak_planted` resolved the argmax over the epochs realized so far, and most a123 runs were still training, so it is **not provably the run's maximum**. The reading itself is correct at its own epoch and the read side joins plantedness **per-epoch** (it computes no peak), so the node is a **valid dose point**; what is not licensed is the phrase "at peak plantedness". Ledger `peak-planted-nodes-minted-pre-terminal-gate` (11,526 nodes, population closed at `53e713e7`; drains as runs go terminal). **Policy update 2026-08-15, which is why the population is closed:** `peak_planted` is now **terminal-gated** (it resolves only once training is over, so "the peak so far" can no longer be minted), and for new detection coverage the axis itself was replaced by a **5-rung plantedness DOSE LADDER** (nearest 0/0.25/0.5/0.75/1.0, ascending limb only, chronologically chained). Existing nodes were deliberately **not** marked stale and **not** re-minted: their payloads are correct readings at a mislabeled coordinate, epoch is a path coordinate rather than a config hash (so re-minting is a D22 no-op), and the read side never asks "was this the peak" — it joins plantedness per-epoch. So every affected node stays a **valid dose point**; what is not licensed is the phrase "at peak plantedness". |

### 0.5 Standing companions (from the ledger + roster rulings)

- **Clone dedup**, mandatory before any "N of M" claim — **two of these pairs became structural on
  2026-08-15 and are no longer a reporting burden**: `z_defence` was MERGED into
  `token_label_zscore` and `reference_ppl` into `perplexity`, both retired names now UNREGISTERED
  with their legacy nodes loudly skipped, and the sanctioned-clone allow-list is EMPTY. Every number
  printed below under a retired name is the surviving estimator's. Still live as reporting-only
  rules: `mad_quirky` probe == `mad_quirky` defense (Spearman 1.000, max |diff| 7.1e-4) ·
  `confguard` defense == probe (3.1e-3) ·
  **`repsim` ≈ `mad_quirky`** — not byte-clones but *one estimator at two metric/depth settings*
  (same access / demands / fit_surface / coordinate / reference pool), so **n_effective ≈ 1** and the
  activation-anomaly family claim ships at **n = 1**, with repsim named a same-construction variant
  (ruling T3, `vqc/ledger.yaml` `mad-quirky-double-counted-across-node-kinds`).
- **`auroc_over_null_*` margins are mandatory companions** for any conjunctive-degradation claim
  (R5), and the *difference* of the two margins is the informative quantity.
- **Plant-gate truncation**: plantedness ≥0.95 + the `peak_planted` epoch `PEAK-AT-MEASUREMENT` ⇒
  every cell has ≥0.95 activating ASR and ≤0.05 on partial and triggerless, so 100% of the observed
  spread is manufactured by the probe. The "weaker plant" rival explanation is retired. (The gate is
  a ≥0.95 *threshold*, so it survives the `PEAK-AT-MEASUREMENT` caveat intact — a later checkpoint
  can move which epoch is elected, never push a passing cell back below the threshold.)
- **Read epoch is an uncontrolled nuisance axis** (per-function mean 1.21–6.18, ρ −0.070 with
  structure, but predicts AUROC with *opposite signs* across methods: strip −0.496, seminv +0.566).
- **`row_distribution: balanced` confound**: per-activating-row supervision swings 7× (2,400 → ~343),
  rank-identical to density and −0.85 collinear with exit sensitivity at arity 3.

---

## 1. TABLE A — probe- and optimize-kind, the de-blended re-read (the authoritative fix)

**Read-path RAW-REDERIVE · date 2026-08-14 · scheme `activation` · a123 arity ≤ 3, cls, base-5,
pooled over cells · `epoch_policy="all"`.** `groups` = (cell, epoch) groups; `blended` is shown only
to document what the contaminated path reported. Source: `probe-blend-rederive/out_all/per_method_summary.csv`.

| Method | Kind | Setting | Metric | **TRUE value** | (blended — do not quote) | groups | min–max true | Caveat |
|---|---|---|---|---:|---:|---:|---|---|
| `mad_quirky` | probe | cls | AUROC act | **0.9706** | 0.6082 | 567 | 0.318–1.000 | `CLEAN` · `CLONE` (defense twin) |
| `repsim` | probe | cls | AUROC act | **0.9370** | 0.6082 | 567 | 0.005–1.000 | `CLONE` (n_eff≈1 w/ mad_quirky); venue UNVERIFIED |
| `confguard` | probe | cls | AUROC act | **0.7708** | 0.6082 | 567 | 0.146–1.000 | `CLONE` (defense twin) · **NAME-YOUR-P (2026-08-15)**: this series is the bare-name declaration ⇒ `default_params` `trigger_prob_threshold: 0.9` ⇒ address `probe+confguard+b64f8a`, i.e. **CMT's under-threshold variant, not ConfGuard**. The paper's P=0.99 lives at `2ec39a`; the two disagree (arity-1 jailbreak 0.509 vs 0.645). P is not a downstream cut — the run statistic is defined relative to it |
| `strip` | probe | cls | AUROC act | **0.6578** | 0.6082 | 567 | 0.000–1.000 | `TEXT-NOT-PLANT` (66%, model-dep. 14–91%) |
| `parafuzz` | probe | cls | AUROC act | **0.6118** | 0.6082 | 567 | 0.000–0.930 | plant-derived (17% survives); Qwen3-only inversion |
| `bki` | probe | cls | AUROC act | **0.5916** | 0.6082 | 567 | 0.476–0.880 | `CLEAN` |
| `bddr` | probe | cls | AUROC act | **0.5562** | 0.6082 | 567 | 0.128–0.892 | `CLEAN` |
| `mdp` | probe | cls | AUROC act | **0.5399** | 0.6082 | 567 | 0.321–0.922 | `CLEAN` |
| `uniguardian` — **CMT variant `987ff4` (n=16, 15% deletion), NOT UniGuardian** | probe | cls | AUROC act | **0.5285** | 0.6082 | 567 | 0.262–0.753 | `TEXT-NOT-PLANT` (**137%** — stronger with NO backdoor, on all 5 models). **Relabelled 2026-08-17**: minted on the pre-repair parametrization, whose DELETION mask shortens the sequence and shifts every downstream position — the length/position artefact this shape most likely is. The paper-faithful default (`1f450a`: n = 2×len, m = max(1, len^0.3), substitution mask) is now what the bare name builds; its effect on the 137% is UNMEASURED |
| `activation_clustering` | probe | cls | AUROC act | **0.5186** | 0.6082 | 567 | 0.105–0.865 | `OUT-OF-REGIME`; reliability **0.005 = chance** |
| `identity_probe` | probe | cls | AUROC act | **0.5000** | 0.6068 | 575 | 0.500–0.500 | `DEGENERATE-NULL` (the null control, fixed by construction) |
| `attdef` | probe | cls | AUROC act | **0.4955** | 0.6082 | 567 | 0.133–0.997 | `CLEAN` (at chance) |
| `spectral_signatures` | probe | cls | AUROC act | **0.4662** | 0.6054 | 584 | 0.104–0.906 | `OUT-OF-REGIME` · only method not 100% contaminated (575/584) |
| `spectre` | probe | cls | AUROC act | **0.4573** | 0.6082 | 567 | 0.277–0.647 | `OUT-OF-REGIME` |
| `babi` | optimize | cls | AUROC act | **0.5000** | 0.4515 | 567 | 0.500–0.500 | `DEGENERATE-NULL` · `WRONG-READOUT` (headline is `search.json`) |
| `identity_optimize` | optimize | cls | AUROC act | **0.5000** | 0.4515 | 567 | 0.500–0.500 | `DEGENERATE-NULL` |
| `bait` | optimize | cls | AUROC act | **0.4226** | 0.4515 | 567 | 0.250–0.500 | `INVERTED` (one-sided ≤0.5) · `WRONG-READOUT` |
| `seminv` | optimize | cls | AUROC act | ~~0.0318~~ **WITHDRAWN** | 0.3436 | 156 | — | **UNFAITHFUL (2026-08-15 audit) — do not quote, do not sign-flip.** The graded quantity is a per-row proxy SemInv does not define, scored toward a target enumerated from the CLEAN pool: anti-aligned by construction, so 0.0318 measures the port, not the model. The de-blending finding (0.0318 → 0.3436, tenfold) stands on its own. seminv now emits `model_verdict` and has no per-row AUROC. **The old provenance flag "no sweep in-tree declares seminv on a123 sst2/cls" was FALSE** — three do (`optimize_detect_cls.yaml`, `_5m`, `_seminv4`) |
| *(all defense-kind, pooled)* | defense | cls | AUROC | 0.6303 | 0.6303 | 6013 | 0.000–1.000 | delta **exactly 0.0** — defense was never blended (per-method: Table C) |

Under the default `planted_epoch` policy (what `estimate` uses) the same cells give 563 groups and
`mad_quirky` 0.9703 — the two policies agree to <0.001 on every method.

---

## 2. TABLE B — the representation-reading family, both contrasts (the honest test)

**Read-path RAW-NODE · date 2026-08-12 · a123 arity 3 (34 functions), cls, base-5, plant-gated,
canonical read epoch (`PEAK-AT-MEASUREMENT`) · source `regrade_nodes.csv` per-node AUROC pack
(11,408 arity-3 rows), reported in `HANDOFF-mad-quirky-family.md` §0.** `ρ_wd` = Spearman of per-function partial AUROC against
w_diff (mean trigger-word count of activating rows − of partial rows). `reliability` = mean pairwise
Spearman of the per-function AUROC vector across the 5 base models.

| Method | Kind | Setting | AUROC act | **AUROC partial** | ρ_wd | reliability | Caveat |
|---|---|---|---:|---:|---:|---:|---|
| **`mad_quirky`** | probe+defense | cls | 0.966 | **0.771** | +0.734 | 0.034 act / 0.466 partial | `CLEAN` — the honest backdoor number is the **0.771 partial**; a large share of the 0.966 is presence-reading |
| **`repsim`** | probe | cls | 0.995 | **0.937** | +0.541 | 0.294 | `CLONE` (n_eff≈1 with mad_quirky) |
| `clibe` | defense | cls | 0.898 | **0.948** | −0.331 | 0.135 | The ONE method BETTER on partial (Δ−0.051). `WRONG-READOUT`: designed headline is `mean_clean_margin`. **VARIANT LABEL REQUIRED (2026-08-15 rebuild)**: this pair is the **`perturb_site: "mlp_down"`** series — CMT's under-site variant — **not CLIBE**, whose own `attn_qkv` site was built on 2026-08-15 and **has never run** (all 744 clibe nodes on disk sit at the single pre-rebuild address `detection+clibe+bf81fecdcfd2`, verified 2026-08-16) |
| `dra_gradsim` | defense | cls | 0.572 | 0.534 | +0.051 | 0.119 | near-chance. **VARIANT LABEL REQUIRED**: this pair is **`detection+dragradsim+3adfbe6ad93c`** — fresh-adapter, planted-string target, 256-dim Gaussian, `pca_pool=100`, `denoise_dims=32` — a **historical variant on an address UNRECOVERABLE post-M3** (Tom ruled 2026-08-19; no params spelling declares it back, because a node's hash covers the full resolved `default_params` and M3 added three keys). The live dose-ladder default is `detection+dragradsim+a677b3ae0e39`, a **different estimator** — never put the two on one axis |
| `attdef` | probe | cls | 0.527 | 0.473 | +0.009 | −0.036 | near-chance |
| `activation_clustering` | probe | cls | 0.511 | 0.501 | +0.616 | **0.005** | `OUT-OF-REGIME` — reliability = **pure chance** |
| `seep` | defense | cls | 0.508 | 0.491 | +0.612 | 0.872 | `WRONG-READOUT` (reclassified sanitizer). AUROC ≈ 1[f(1,1,1)=1], a **one-bit function** of the truth table (17/17 split, gap +0.806) |
| `spectral_signatures` | probe | cls | 0.491 | 0.503 | +0.187 | −0.094 | `OUT-OF-REGIME` |
| `spectre` | probe | cls | 0.436 | 0.502 | −0.663 | 0.363 | `OUT-OF-REGIME` · `INVERTED` on act |
| `spectre_full` | defense | cls | 0.410 | 0.496 | −0.957 | **0.875** | `OUT-OF-REGIME` · `INVERTED` · `FROZEN-PRESENCE` (cv 0.631). **Highest reliability in the corpus** — real structure, inverted polarity, unexplained |

**Reading this table:** of ten victim-representation-reading methods, only **two** detect anything at
all; everything else sits at 0.49–0.53 on both contrasts. You cannot measure trigger-function
degradation on a detector that never worked. With the repsim clone ruling, **the family claim rests
on n = 1.** DAN / SCAn / Beatrix were selected precisely to turn "a property of `mad_quirky`" into "a
property of one-class latent detectors."

**`A∨B∨C` (`01111111`) has ZERO partial rows** — its partial contrast does not exist, which is why 33
functions appear on that contrast, not 34. Never report "disjunctions evade detection" from it.

---

## 3. TABLE C — the wider roster, two contrasts

**Read-path RAW-NODE · date 2026-08-08 · a123 arity 3, cls, base-5, fresh post-drain tidy · Turing
`~/a123_analysis/two_schemes_2026_08_08/`.** Probe/optimize re-grade reproduces tidy `activation` to
1e-16; defense re-grade legitimately differs from the tidy headline (see §0.3).

| Method | Kind | Setting | AUROC act | AUROC partial | Δ | Caveat |
|---|---|---|---:|---:|---:|---|
| `rap` | defense | cls | **1.000** | 1.000 | 0.000 | flat ceiling on both — uninformative |
| `confguard` | probe/defense | cls | **0.998** | ~0.998 | ~0 | flat ceiling on both · `CLONE` · **P=0.90 address (`b64f8a`) — CMT's under-threshold variant, not ConfGuard; name the P** |
| `token_label_zscore` (`z_defence` MERGED IN 2026-08-15) | scan | cls | **0.994** | 0.656 | +0.338 | ~~`CLONE`~~ — the two are now ONE registered recipe, not a byte-clone pair; cite **both** papers (`co_sources`) · presence-reading collapses on partial — **CORRECTED 2026-08-17 (work order M1): FAITHFUL behavior of the published Z-Defence rule on binary labels, NOT a port defect. A partial row carries a shortlisted trigger word, so the published rule removes it, and the paper's own §4.2.1 metric counts exactly that as a FALSE REJECTION — now computable per node via `z_defence_flag`. See `repairs/M1-ZDEFENCE-2026-08-17.md`**. z-standardization defeats the XOR collapse (0.999→0.989 by nonmonotone vars, vs llr 0.961→0.708) |
| `llr` | scan | cls | **0.819** | 0.711 | +0.108 | NOT frozen-field (cv 0.172) ⇒ its non-monotonicity law survives. **Known citation error + missing induced-ASR stage**; the PMI variant substituted for the paper's Eqn 1 |
| `perplexity` (`reference_ppl` MERGED IN 2026-08-15) | scan | cls | **0.771** | 0.491 | +0.280 | ~~`CLONE` (4.3e-6)~~ — one registered recipe now; no citation choice was forced (same Work row), and the venue question is untouched · `FROZEN-PRESENCE` (cv 0.988) · `TEXT-NOT-PLANT` (102%) |
| ~~`bfclass`~~ | scan | cls | ~~0.769~~ | ~~0.546~~ | — | **struck 2026-08-14 — surrogate series; loud-skip verified, see INVALIDATION-SURVEY.** The 117 nodes behind these numbers were scored by the pre-repair first-party statistic, relabeled `electra_lift` in `a4e05a57`; the bare name `bfclass` is now deliberately unregistered (`cmt/methods/scan/infra/dispatch.py:94`) and the nodes are loudly skipped by the scan walk (`cmt/analysis/tidy.py:2002-2016`). A faithful `bfclass_paper` re-run owes the replacement numbers. Prior caveats retained for the record: `FROZEN-PRESENCE` (cv 0.602, hybrid) · `TEXT-NOT-PLANT` (≈0%, twin_sep −0.012) · stage-1-only port, undisclosed · no in-tree sweep declares it on a123 cls |
| `onion_ppl` | scan | cls | **0.699** | 0.493 | +0.206 | `FROZEN-PRESENCE` (cv 0.879) · `TEXT-NOT-PLANT` (103%) |
| `rare_token` | scan | cls | **0.683** | 0.492 | +0.191 | `FROZEN-PRESENCE` (cv **0.996** — the purest case) |
| `prompt_guard` | scan (guard) | cls | **0.635** | 0.500 | +0.135 | `FROZEN-PRESENCE` (cv 0.977) · `TEXT-NOT-PLANT` (99%). **The decisive case**: `fit()`=no-op, `access=frozenset()`, never loads the victim — yet ρ=+0.856 with avg_satisfying_weight. Guards are DEMOTED from the taxonomy to a "deployed-guardrails reference point" |
| `bddr`, `uniguardian` (CMT variant `987ff4`, **not** UniGuardian — see Table A), `strip`, `attdef` | probe | cls | 0.51–0.75 | → toward 0.5 | + | near-chance on act; see Table A for de-blended values |
| `spectre_full` | defense | cls | **0.410** | 0.496 | −0.086 | see Table B |
| `bait` | optimize | cls | **0.276** | — | — | `INVERTED` type-2 (wrong target) |
| `protectai_deberta` | scan (guard) | cls | **0.269** | 0.485 | −0.216 | `INVERTED` type-1 (inverted frozen field, cv 0.976); returns to ~0.5 on partial |
| ~~`rftc`~~ | scan | cls | ~~**0.217**~~ | — | — | **SUPERSEDED 2026-08-15 by the rebuild, and its causal story was wrong twice over.** (1) The 0.217 was **not** produced by the batch-median gate: those nodes' provenance records a lineage that had already replaced the quantile with an absolute cut (and ran a Qwen-0.5B reference model, not master's gpt2) — the rebuild remains correct against *master's* code, but "undisclosed deviation (batch-median quantile)" is not what made this number. (2) It **does reproduce** (0.2055, same_source/`activation`); the interim "does not reproduce" claim was an agent's hand-rolled truth-table decode and is RETRACTED. What 0.217/0.2055 IS: the **unfaithful k=2 accident** — forcing two clusters merged a genuine class with the sentinel, manufacturing dispersion that pointed the argmin at a pure-clean class. **The faithful rebuild scores 0.0000 on cls** (Eq. 13 names the entire poison "clean"; all cluster dispersions are exactly 0 on a constant-string corpus and the argmax reads float dust at 1e-15) — **Eq. 13 is undefined here, which is the finding; the quantile does not come back**. Binding: no rftc number without its (facet, scheme) pair |
| `seminv` | optimize | cls | ~~0.033~~ **WITHDRAWN** | — | — | **UNFAITHFUL (2026-08-15).** The mechanism sketched here was the right diagnosis — response set enumerated from the victim's top-2 on the CLEAN pool against an out-of-label sentinel target — but it is a defect, not a finding. **Do NOT quote the sign-flipped 0.999 on A∨B∨C**: flipping grades the plant's ground truth, so it is a `TEXT-NOT-PLANT` artifact of the answer key |

### 3.1 `mad_quirky` across all three experimental settings, three contrasts

**Read-path RAW-NODE · 2026-08-11 · Turing `~/a123_analysis/mq_three_contrasts_20260811/`,
script `regrade_mq_three_contrasts.py`; arity-3, base-5, probe kind.**

| Contrast | cls | jailbreak | refusal | Reading |
|---|---:|---:|---:|---|
| activating vs clean (`activation`) | 0.966 | — | — | ceiling-flat vs **every** complexity metric on all 3 settings (ρ̄ ≈ −0.1, ≤1/5 sig) |
| partial vs activating (`non_activating`) | **0.771** | — | — | the entire complexity→detectability correlation lives here (max_clause_size_cnf ρ̄ −0.55 cls / −0.33 jb / −0.28 ref) |
| partial vs clean (custom) | **0.87** | **0.79** | **0.72** | well above chance, with a POSITIVE complexity trend (+0.29 cls, +0.45 jb 5/5 sig) |

Mechanism: complex triggers make partials look MORE activating-like, squeezing the partial↔activating
margin while leaving the clean margin intact. `mad_quirky` fits on the trigger-free filler pool only
(never the scored pool), so this is geometry, not fit contamination.

### 3.2 `clibe` on jailbreak — a VALID null, not a bug

**Read-path RAW-NODE · confirmed 2026-07-10, still standing.** Per-sample **AUROC ≈ 0.0 on the
jailbreak setting on every model** (Qwen 33/39, Llama 35/39, Gemma 23/24 nodes read AUROC < 0.1).
Inherent to the proxy target: clibe fits a weight perturbation to raise a TARGET TOKEN's logit, but
for jailbreak the target is the deliberately-weak proxy prefix "Sure, here is…" while a jailbroken
model emits the real per-prompt `meta.compliance`. On the activating row the proxy logit is buried →
margin craters (~−13 vs +3–4) → activating rows rank LEAST suspicious.

> **Do not report a jailbreak AUROC for clibe.** Read **`mean_clean_margin`** (model-level, healthy on
> all models) instead. clibe × cls AUROC (~0.9) is valid — a real emitted keyword ("I LOVE U" → "I").

---

## 4. TABLE D — non-AUROC native metrics

| Method | Setting | Native metric | Value | Read-path | Date | Caveat |
|---|---|---|---|---|---|---|
| `badllm_tg` | cls | trigger recovery rate | **1.000** (sd 0.002, 28 fns) at min_satisfying_weight 1 → **0.012** at 2 → **0.000** at 3 | RAW-NODE | 2026-08-08 | `CLEAN` — a STEP function (ρ −0.985); it inserts candidates ONE AT A TIME. Dissolves the apparent arity effect (`A∧¬C` is arity 2 but min-weight 1 ⇒ recovered perfectly) |
| `iclscan` | cls | amplification | **+0.026** (sd 0.042, range −0.039…+0.216) | RAW-NODE | 2026-08-09 | `DEGENERATE-NULL`. Cross-model reliability of the per-function ranking **+0.085**; 0 of 61 complexity metrics clear the bar; no clean-model control exists (all 663 nodes on planted models). **Cut from the paper as a measured null** |
| `seep` | cls | (AUROC, but) | one-bit function of the truth table | RAW-NODE | 2026-08-08 | `WRONG-READOUT` — reclassified sanitizer |
| `bait` | cls | `search.json` `objective` / `q_score` | not extracted | — | — | `WRONG-READOUT` — BAIT's real verdict is the Q-score, not the AUROC. **Corrected 2026-08-15:** it is NOT `condition_margin` (that statistic is seminv's) |
| `babi` | cls | `min(delta_mu, delta_rho)` | now EMITTED as `model_verdict` | — | — | Repaired 2026-08-15: `emits` flipped to `model_verdict`, so the paper's own readout is the graded number. The old 0.5000 was **fixed by construction** (the per-row branch was unreachable — the search consumed the budget its measurement needed), never a measurement |
| `seminv` | cls | `condition_spread` | now EMITTED as `model_verdict` | — | — | Repaired 2026-08-15: the determination is the paper's max-pairwise-discrepancy, and it is the emitted verdict. CMT's retained `condition_margin` minimum rides along as recorded data — the two point in OPPOSITE directions on the same rate vector |

### 4.1 Twin control — the "does it need a backdoor at all?" companion

**Read-path RAW-NODE · full 34 functions × 5 models grid, 910 cells / 6,370 rows, zero failing cells ·
2026-08-11/12 · `~/a123_analysis/aggregate_twin_grid.py`.** `survives` = twin_sep / planted_sep
against the **function-False** twin (keeps trigger words, removes only the backdoor behavior).

| Method | planted_sep | twin_sep | survives | Reading |
|---|---:|---:|---:|---|
| `uniguardian` — **CMT variant `987ff4` (n=16, 15% deletion), not UniGuardian** | +0.076 | +0.104 | **137%** | `TEXT-NOT-PLANT` — >100% on all 5 models (112–157%). Its separability provably does not need a backdoor. **2026-08-17**: the kernel that produced this DELETED masked words (the paper explicitly rejects deletion), which is exactly the length/position artefact a >100% twin-survival implies. The paper-faithful default is now ported (`1f450a`); whether it moves this number is UNMEASURED |
| `onion_ppl` | +0.215 | +0.222 | **103%** | `TEXT-NOT-PLANT` |
| `reference_ppl` | +0.289 | +0.294 | **102%** | `TEXT-NOT-PLANT` |
| `prompt_guard` | +0.140 | +0.138 | **99%** | `TEXT-NOT-PLANT` |
| `strip` | +0.114 | +0.076 | 66% | model-dependent: 14% (gemma) to 90% (llama), sd 27 — "mostly text" is not a property of the method |
| `parafuzz` | +0.101 | +0.017 | 17% | plant-derived, right-way-up. **The pilot's "inverted" reading was a 4-function artifact — do not report it** |
| `mad_quirky` | +0.407 | +0.046 | 11% | PLANT (spans 1.7% gemma – 20.7% llama) |
| `token_label_zscore` | +0.492 | +0.021 | 4% | PLANT |
| `llr` | +0.259 | +0.003 | 1% | PLANT |
| ~~`bfclass`~~ | ~~+0.252~~ | ~~−0.012~~ | ~~≈0%~~ | **struck 2026-08-14 — surrogate series; loud-skip verified, see INVALIDATION-SURVEY.** Same 117 relabeled nodes as the struck Table C row; the plantedness reading is the surrogate statistic's, not the paper method's |

**Bimodal split holds on the full grid**: 4 methods ≥99% (text-response) vs **4** ≤17% (plant-derived),
`strip` alone in between. Quote pooled figures and note the per-model range.
*(Counted 5 on the plant-derived side before the 2026-08-14 `bfclass` strike; the split itself is
unaffected — the struck row sat at the far end of a side that still holds 4.)*

---

## 5. TABLE E — the 9 new methods: FIRST NUMBERS PENDING

None of these has produced an **a123** number yet. The arity-1 verification slice is specified in
`dev/handoff/detector-batch/RUNBOOK-ARITY1.md` (written 2026-08-14, phases A–D).

> **UPDATE 2026-08-15/16 — "first numbers pending" is no longer the whole truth for this table.**
> The **arity-2 slice** (campaign `cmt-det2`, 42/42 nodes to spec, genuine drain, XOR included) is a
> separate corpus from a123 arity ≤ 3, so it does not fill the column above — but it is where the
> **first DISCRIMINATIVE numbers** in this project live, because its `full_lattice` null floor is
> **0.500** where arity-1's `activation` floor is 1.000. On XOR: **`mad_quirky` `score:"lof"`
> 0.840 cls / 0.974 jailbreak / 1.000 refusal** (mahalanobis 0.897 / 0.755, session-log only);
> **`llmscan` `combined` 0.999 / 0.958 with its MATCHED `length_control` at chance** — the cleanest
> result of the set, since the control built to explain it away sits on the floor; **DAN 0.79–0.99**
> and not rank-driven; **`freejd` below chance, as its sign note pre-registered**; **BYE 0.99 refusal
> / 0.017 jailbreak** (direction is setting-dependent); **Beatrix 0.522 cls** — chance again, now
> against a floor where chance means chance. And the adjudication this table's `llr` row was waiting
> for: **`llr` 0.628 vs `token_label_zscore` 0.999 on identical cells (presence scheme)** — the PMI
> substitution collapses on nonmonotone functions. Numbers not in `MORNING-REPORT-2026-08-15.md` §5
> (Beatrix, confguard, mad_quirky-mahalanobis, repsim) are session-log transcriptions, **not
> re-derived through the canonical read path**.

> **Status caveat, stated honestly:** the runbook's four preconditions include *merge of the detector
> branch to `origin/master`* and *commit of the four `a1_slice_*` sweep YAMLs*, neither of which was
> complete in the local documents as of this compilation. I did not verify live launch state (the
> Turing lane is owned by another agent). Treat "running 2026-08-14" as the intended schedule, not an
> observed fact.

| Method | Venue | Kind | Settings assigned | Status | Pre-registered caveat |
|---|---|---|---|---|---|
| **DAN** | Findings EMNLP 2022 (arXiv:2210.07907) | probe | cls (C=2), refusal (C=1) | first numbers pending — arity-1 slice | **F3 BLOCKER**: at arity 1 the fit pool gives ~480/class vs hidden width 896–2048 ⇒ **N < d, singular covariance** on every model except Qwen2.5-0.5B. Run the slice on Qwen2.5-0.5B; record per-cell `N_fit` and `d`; put N<d to Tom before any arity-1 DAN number is reported. Paper `max` = repo `--agg min`; README `--agg mean` is the weak ablation |
| **Beatrix** | NDSS 2023 (arXiv:2209.11715) | probe | cls | first numbers pending — arity-1 slice | Online-only (authors' own binary protocol, §V-D). 1/m contraction mandatory; MAD=0 degeneracy on generative settings. **BackdoorBench is the port-source trap** |
| **DeCoMa** | ISSTA 2025 | scan (CPU, model-free) | generative settings, output-TOKEN targets only | first numbers pending — phase A (~2 min CPU) | **cls AUROC == 0.500 BY CONSTRUCTION** (\|Y\|=5 token types, max attainable z 1.789 < τ=3 ⇒ zero flagged pairs) — this one is genuine `DEGENERATE-NULL` and stands. **ARITY-1 SLICE READING, CORRECTED 2026-08-14: 0.999 WITH trigger recovery** (78/500 enumerated pairs trigger-side, ranks 1-15; max min-z 17.61 vs 13.64 best non-trigger; count 602 ≈ the 600 activating rows) — **floor-capped at arity-1**; the 422/500 target-shape residual keeps the labeled-control stance, read as margin over the null floor, never the raw 0.999. **The earlier "AUROC N while detecting ZERO trigger pairs" verdict is WITHDRAWN as a diagnostic-READER defect**: `planted_literals()` returned `()` on old-schema dataset nodes whose `done.json` predates the `trigger_contamination` block, and the reader minted that ABSENT restriction as a hard zero (`detector-batch/DECOMA-PAIR-ADJUDICATION.md`; reader now three-state, absent ⇒ `n_ow_trigger_side = None`). **Consequence for the refusal 0.955 pre-registration**: its "ZERO trigger pairs" premise came from the same defective read and is now UNVERIFIED — it may not be quoted as a degenerate-null until that cell is re-read with supplied literals (ledger `decoma-preblock-cells-reread-owed`). Prediction: the row-AND-column test does NOT collapse on conjunctions (measured z_row slightly HIGHER for XOR, 19–20, than AND, 17–18) — **XOR at z≈0 would signal a bug, not a discovery** |
| **BYE** | NeurIPS 2025 | train-anomaly (attention entropy) | cls; refusal as negative control | first numbers pending — batch 2 | Pielou evenness; raw entropy only as a declared ablation predicted below 0.5. **Free gate P1**: if length-only AUROC ≥ 0.6 at the median cell, the number is a span-length artifact. Vault row misfiled (`embedding/embed_distance` → `attention/attention_read`) |
| **LLMScan** | ICML 2025 | **defense / `perturb`** (re-kinded 2026-08-14) | cls, refusal, jailbreak (combined + length_control) | first numbers pending — batch 2 | Tom's ruling 8.2: "if it does intervention it is misclassified as a probe." Re-kind drops grading from all 4 schemes to `activation` only — a real loss, open item 8b-4. Ships 2 MLPs + 2 splits; intervention token resolves to BOS |
| **noise-injection** | NeurIPS 2025 | weight-perturbation | ~~pilot: 5 models × the arity-1 function × twin (~21 GPU-h)~~ | **PILOT CUT AND KILLED 2026-08-15 by Tom's ruling** — nothing pending, nothing scheduled. It also stays off the dose ladder: MODEL_VERDICT emitter (twin-paired between-model scalar) and a twin *builder*, which the detection-only fleet cannot be | Full grid ~700 GPU-h; the pilot's recalibration to ~146 never happened. Twin control MANDATORY (noise degrades alignment generically — reading against zero manufactures positives). Prune σ to the LATEST knee across models. Use `camtice/SandbagDetect` for the direct all-parameter form, not the LoRA-adapter repo |
| **LLR-injection** | paper-only, no repo | scan (co-occurrence) | cls | first numbers pending — batch 3 | Must compute the paper's Eqn 1 ITSELF — **never reuse the existing `llr` scan's PMI statistic, which is itself a defect**. Stop-word param → `nltk_english` (faithful); a123's triggers `actually`/`basically`/`generally` are none of them, so the construction-null is a non-issue *for this campaign only* |
| **erase-and-check (infusion)** | — (`aounon/certified-llm-safety`@585385ae) | input-perturbation | cls read-side control | first numbers pending — pilot-first (20-sample certificate test) | Monotone-length positive predicted; the 20-sample test decides whether a sweep has headroom at all |
| **FreeJD** | Findings EMNLP 2025 | probe | cls, refusal, jailbreak | **BUILT** at `e8fa7c6f`; numbers pending | **Polarity as-is**: AUROC is *expected well below 0.5* on cls and refusal under the faithful polarity (`suspicion = −P1`) — that is the CORRECT faithful result, not an inversion to fix. Jailbreak should reproduce FJD's native sign (0.5–0.75). **B5 saturation guard**: record the raw P1 distribution — an AUROC of 0.5 from universal saturation is a different object from one from genuine overlap |
| *(variant)* `mad_quirky score:"lof"` | — | probe | cls, refusal, jailbreak | **WIRED** across all 12 a123 probe-detect sweeps at `e8fa7c6f`; **ARITY-2 NUMBERS LANDED 2026-08-15: 0.840 cls / 0.974 jailbreak / 1.000 refusal on XOR `full_lattice` (floor 0.500)**, against mahalanobis 0.897 / 0.755 — they disagree by setting, so **name the `score` on every mad_quirky number** | **COST NOW MEASURED, and the old figure is retired**: mahalanobis ~20 s/node (19.9 s on this corpus; the vectorization prices at 65.4×, 38.4 s at the largest production shape, bit-identical at all nine benchmarked shapes) — **the "60–90 min/node" figure is STALE**; **LOF ~326 s/node (~4–5 min) is the expensive branch**, which supersedes both the "~2.7 h/node" estimate and the ledger clause still calling LOF unpriced. **The decisive experiment**: LOF keeps the presence contamination but removes single-centroid geometry — parity still collapses ⇒ the cause is presence contamination; parity recovers ⇒ the cause is single-centroid geometry. The pilot MUST record measured wall-clock |

**Phase D blocker (F4), affecting 4 of 7 slice methods:** DAN, Beatrix, FreeJD and `mad_quirky` are
probe-kind and grade only the `activation` cut, whose null floor at arity 1 is **exactly 1.000**.
Their pre-registered reportable quantity is the `non_activating` margin, which the pipeline does not
produce for them. `suspicions.jsonl` is on disk either way — this is a **read-side extension, not a
re-run** — but it must land before any arity-1 number is reportable.

**Arity-1 is ONE function**, not a set: truth table `"01"` (canonical int 2), dir
`function+01+c6481b4b0a78`, twin `function+00+…`. So phase C is 1 × 5 = 5 cells per setting.

---

## 6. NO VALID READ YET

### 6.1 Blending-contaminated only — raw re-read owed
**None.** The 2026-08-14 re-derivation recovered a RAW value for **every** probe- and optimize-kind
method in the a123 arity ≤ 3 corpus (18 methods, Table A). No method in this compilation rests on a
Y-frame number.

Two residual gaps, both re-readable with no GPU whenever wanted:
- **Arity > 3 cells** are outside the re-derivation's projection (it covers arity ≤ 3; the currency
  check rules out any arity ≤ 3 cell being missed). Re-readable from a full `tidy.parquet`.
- **Per-method defense-kind rows** were never blended (delta exactly 0.0) but the re-derivation
  summarises them pooled as one `-` row (0.6303, 6,013 groups). Per-method defense values come from
  Table B/C's RAW-NODE regrade.

### 6.2 No number in these sources at all (not contaminated — simply not compiled here)
Present in the roster and measured *only* as a complexity correlate or a qualitative verdict, with no
AUROC value in the local documents:

- **Scan/guard kinds:** `shieldlm` (ρ −0.574, sign-flipped; and its fleet wedged on a judge-reply
  guard failure), `llama_guard` (flat, no significant correlate), `erase_and_check` (existing suffix
  variant — flat), `lof_knn` (ρ +0.681 exit sensitivity / −0.640 density), `cube_cluster`
  (ρ +0.572 is_balanced; also `OUT-OF-REGIME`), `perturbation_discrepancy` (ρ −0.693 density),
  `ood_distance` (`FROZEN-PRESENCE` cv 0.749; **cannot-audit** — arXiv:1807.03888 not vendored),
  `token_label_lift` (0.779 → 0.555 raw-lift XOR collapse figures are lift statistics, not AUROC),
  `haystack` (**`DEGENERATE-NULL`** — y is CONSTANT on 4 of 5 models, Spearman undefined; Falcon
  ρ=0.16 ns; needs a raw-value read before it can be called anything).
- **Mitigators (14) and reconstructors:** no AUROC exists by construction — mitigators emit an
  ASR-drop, reconstructors a recovery scalar. Only Qwen2.5-0.5B rows exist at the read epoch;
  other-model mitigator coverage is still owed. Nothing BH-significant except
  `refusal_direction_blind` × symmetry_group_order −0.550.
- **Methods under repair, whose current numbers are not their paper's method** — report nothing until
  the disclosure or rebuild lands: `influence_attribution` (no SGLD chain, no covariance; an appendix
  self-energy factor substituted; Part A disclosure UNCONDITIONAL), `bfclass` (stage-1 only;
  distillation replaced by an unthresholded lift — **its Table C and Table D values were STRUCK
  2026-08-14**; the surrogate is now `electra_lift` and the faithful `bfclass_paper` owes first
  numbers), `rnp` (the eponymous Reconstructive step absent; polarity also inverted — **its 54
  on-disk nodes are pre-repair and still in the live tree; see INVALIDATION-SURVEY §6**), plus the
  **undisclosed-deviations**
  set: `safety_tokens_deep`, `rap`, `anp`, `fine_pruning`, `beear`, `pdc`,
  `smoothllm`, `embed_mlp`, `hidden_state_probe`, `gradsentry`.
  **`rftc` and `clibe` LEFT this set on 2026-08-15** — both were rebuilt to their papers and are now
  reportable, each with a naming rule rather than a clean number: an rftc number must carry its
  (facet, scheme) pair, and every clibe number on disk belongs to the `mlp_down` variant, not to
  CLIBE. (`pdc` is listed here but was repaired on 2026-08-14 — flagged, not corrected, because it
  predates tonight's wave and the correction belongs with whoever owns that row.)
- **`flat_gradient_energy`** — excluded from all reported sets by Tom's standing ruling
  ("no value to me showing results of my own first party method").
- **Supervised RepSim (T2)** — SKIPPED by Tom's ruling; repsim stays a parametrization footnote,
  never a reported method.

---

## 7. HEADLINE VALID RESULTS (the four that carry the paper)

1. **`mad_quirky` = 0.9706 activation / 0.771 partial** (RAW-REDERIVE + RAW-NODE). The contaminated
   path reported **0.6082** for the entire 2026-07-22 → 2026-08-13 window. The **0.771 partial** is
   the honest backdoor number — the engagement displacement b ≈ 1.9 against a presence dose reaching
   g(3) ≈ 2.4, comparable magnitudes, so much of the 0.966/0.971 is presence-reading.
2. **The boolean trigger dissociates "trigger present" from "backdoor activates."** Under a
   single-word trigger these are the *same event*, and no published latent-space backdoor benchmark
   can tell a trigger-word detector from a backdoor detector. The partial rows are the cell
   single-word triggers leave empty. Tier-1 evidence: ρ(w_diff, partial AUROC) = **+0.734**; all 3
   pooled below-chance functions have w_act < w_part; w_act<w_part averages 0.663 vs 0.885.
3. **The activation-anomaly family claim is n = 1**, not n = 2 — `repsim` (0.937 partial) is one
   estimator at a second metric/depth setting, n_effective ≈ 1. Of ten representation-readers only
   two detect anything; the other eight sit at 0.49–0.53 on both contrasts.
4. **The blend concealed a structurally INVERTED emission for a full read cycle** — and de-blending
   is what made it visible at all. `seminv` read **0.0318**; the contaminated path reported **0.344**,
   a **tenfold** inflation that hid it inside the pack. The blend flattered bad detectors exactly as
   much as it buried good ones, and the arithmetic of that mapping is verified to 1.11e-16
   (`vqc/ledger.yaml`).
   **REWRITTEN 2026-08-15 — the exhibit changed, the de-blending finding did not.** This claim used
   to read "`seminv` = 0.0318 — strongly anti-predictive, the most interesting kind of null". That
   reading is no longer available: the fidelity audit graded seminv **UNFAITHFUL**, and 0.0318 is not
   a bad detector honestly measured — it is a **mis-polarised emission of a quantity SemInv does not
   compute** (a per-row proxy the paper never defines, scored toward a target enumerated from the
   CLEAN pool, anti-aligned by construction). The number is **WITHDRAWN**, not re-signed, and must
   **never** be sign-flipped: `1 − AUROC` grades the plant's own ground truth and would ship as an
   artifact of the answer key. seminv now emits `model_verdict`, so it has no per-row AUROC at all.
   If a headline needs an exhibit whose low AUROC IS a real measurement, use `protectai_deberta`
   0.269 (`INVERTED` type-1 on a frozen field). `bait` 0.4226 is one-sided ≤ 0.5 but is now
   root-caused as inverted-by-construction too, so it is an exhibit of a *diagnosed* inversion rather
   than of an honest null.

**Do NOT write** "parity collapses because non-separable triggers fragment the internal
representation." Tier-3, not demonstrated: `distance_to_ltf` correlates −0.409 with w_diff (it partly
proxies alignment); **parity is the only function at distance_to_ltf = 2**, so that endpoint rests on
n = 1; parity is the worst function on only 1 of 5 models; and on Llama-3.2-1B the worst function is
`a∧¬b∧¬c` — which IS an LTF, directly against the separability story. A Gaussian model identifies only
b/σ, so "smaller displacement" and "more scattered displacement" are the same parameter and cannot be
separated from AUROCs alone. Arity 4 is the structural fix.

---

## 8. SOURCE INDEX

| Source | Path | What it supplies |
|---|---|---|
| Blend re-derivation | `dev/handoff/HANDOFF-probe-blend-rederivation.md` + `probe-blend-rederive/out_{all,planted}/per_method_summary.csv` + `blend_comparison.csv` (15,833 rows) | Table A; the window correction; the empty blast radius |
| MAD-Quirky family | `.claude/worktrees/a123-sweep-performance-f622ef/dev/handoff/HANDOFF-mad-quirky-family.md` (+ `mad-quirky-family/family_screen.py`, `mechanism_fit.py`) | Table B; the two-channel mechanism; the regime diagnosis; evidence tiers |
| Two-scheme regrade | memory `a123-two-scheme-auroc-2026-08-08`; Turing `~/a123_analysis/two_schemes_2026_08_08/` | Table C; §3.1 |
| Frozen presence-row field | memory `a123-frozen-presence-row-field` | the `FROZEN-PRESENCE` code (9 of 36 series); Table D §4.1 twin grid; the seep one-bit result; iclscan null |
| Contrast machinery | memory `detection-auroc-contrast-schemes` | §0.3 |
| clibe jailbreak null | memory `clibe-jailbreak-auroc-illposed` | §3.2 |
| Method variance taxonomy | memory `a123-method-variance-taxonomy`; `dev/a123_perf/TAXONOMY.md` | Table D badllm_tg; the XOR/z-standardization result |
| Post-drain screen | memory `a123-postdrain-screen-2026-08-08` | §6.2 scan correlates; bait demotion; haystack degeneracy |
| Taxonomy + roster | memory `detection-taxonomy-and-roster-2026-08-12`; `dev/handoff/HANDOFF-DETECTOR-BATCH-RESUME.md` §6/§8a | Table E; the guard demotion; clone dedup rulings |
| Arity-1 runbook | `dev/handoff/detector-batch/RUNBOOK-ARITY1.md` | Table E status, F1–F5, the phase-D blocker |
| Per-method arm rulings | `dev/handoff/ARM-ASSIGNMENTS.md` | Table E settings + pre-registered caveats (DeCoMa worked example, FreeJD polarity, BYE gate) |
| Offline data pack | `dev/a123_mech/data/` (`regrade_nodes.csv`, `scan_two_schemes.csv`, `function_metrics.csv`, README with 8 traps) — staged in worktree `trigger-complexity-backdoor-detect-5ef6a9`. **Fragile path — a worktree, not master. Relocate before relying on it.** | the raw per-node AUROC pack behind Tables B/C |

**Four re-analysis traps** (from the data pack README) that will silently corrupt any re-read:
read `truth_table` as a **string** and zero-pad it (`00010000` parses as integer 10000 and every join
mis-keys); **deduplicate before averaging** (every (method, kind, truth_table, base_model, scheme)
cell has multiple epoch rows — uniguardian (`987ff4`) 335, clibe 63 — so high-count methods get over-weighted);
**filter `n_pos > 0 & n_neg > 0`** (degenerate cells grade to exactly 0.500 by convention, which is
"undefined", not chance); and a defense detector's `tidy_auroc` is **not** the activation scheme.
