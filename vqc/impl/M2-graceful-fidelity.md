# M2 — `graceful` → faithful to GraCeFul (Wu et al., COLING 2025)

**Cites:** D2, D11, D15/D17, D22 (new behavior = new hashed param / new address, never an in-place
kernel edit), paper-stage fidelity mechanism (`cmt/methods/paper_stages.py`; anchors are
exactly-once quotes in `vendor/papers/graceful/fulltext.md`). Precedent: the `gradsentry`
external-LM repair (`cmt/citations.py:845-858`, ledger `gradsentry-reference-was-an-external-lm`).
**Ruled by Tom 2026-08-17** in the method-by-method fidelity walkthrough; Tom accepted every
recommendation below as written.

## Ground truth established in the walkthrough (do not re-derive)

Paper (§3.3, §4 Eq. 4, Fig. 2) and the authors' repo (`reference_repos/graceful`, verified at the
pinned commit `6f67f6e2`; `openbackdoor/defenders/graceful_defender.py`):

| step | paper / repo | CMT today (`cmt/methods/scan/papers/graceful/paper.py`, `cmt/methods/scan/infra/grad_spectrum.py`, `cmt/engine/reference.py:272-312`) |
|---|---|---|
| 0 model | the **target LLM the defender is about to fine-tune** (Llama-2-7B), untrained on the poisoned set; repo runs the defender `pre=True` on the victim before the attack trains | external **`gpt2`** (`paper.py:55,67`) — never the cell's base model |
| 1 loss | response-token CE, prompt masked (−100), batch size 1 | same |
| 2 gradient | full `lm_head` gradient g ∈ ℝ^{V×d} | outer product formed **only over the first V/8 rows × first d/8 cols** (`grad_crop=8`, a leading-index spatial slice; `reference.py:291-311`) |
| 3 DCT | 2-D DCT of the **full** g (`torch_dct.dct_2d`, no norm arg) | 2-D DCT of the **sub-block** (`scipy.fft.dctn`, `norm="ortho"`) |
| 4 crop | keep top-left `[:V/8, :d/8]` of DCT(g) (Eq. 4; repo hard-coded //8) | keep top-left 1/8×1/8 **of the sub-block's DCT** (`dct_crop=8`) — i.e. two /8 crops, the first spatial |
| 5 flatten/stack | yes | yes |
| 6 PCA→32, standardize | `torch.pca_lowrank(q=32)` | `sklearn.PCA(min(32,n,d))` |
| 7 clustering | Agglomerative k=2, cosine, average | identical |
| 8 decision | smaller (non-majority) cluster = poison; records silhouette, recall/F1, UMAP | suspicion = 1 − |own cluster|/N (two-valued); no labels/sizes/silhouette emitted |
| 9 filter + retrain | yes | omitted (scan kind is detection-terminal) |

- **No pre-DCT subsample exists in the paper or repo.** The shared-infra docstrings
  (`grad_spectrum.py:3-6,48,61`; `reference.py:275`) call the spatial slice "the LOW-FREQUENCY
  CROP … (the paper's subsample)" — that is the mis-attribution; the slice is a CMT memory
  shortcut. `graceful/paper.py:26-29` describes it correctly.
- **Zero `PaperStage` rows** exist for `graceful`. Witness test stubs sklearn and `grad_spectra`,
  so the numeric pipeline is never exercised on CPU.
- All six `default_params` are hashed (`reference_model, grad_crop, dct_crop, pca_rank,
  sanitize_policy, sanitize_budget`); the last two are dead but frozen into addresses.
- The only a123 number (`scan_train+graceful+d1e393`, cls 0.982, `grad_crop: 8`) is a **gpt2 +
  double-crop variant**, not GraCeFul. The sibling `bcc86c` (`grad_crop: 1`) has **no traceable
  origin** in any checked-in or historical sweep — record as unverified, do not invent one.

## Build

### G1 — FIX: rebind the gradient-bearing model (mechanism)

- Follow the `gradsentry` repair exactly: class `reference_model = None`, remove it from
  `default_params`, `gradient_model()`-style resolver that **raises** when unbound; sweeps bind
  `params.reference_model` per node to the **cell's untrained base checkpoint** (the model about to
  be fine-tuned — paper §3.3 "target LLM", `Llama-2-7B`), never the planted `epoch-N/` payload.
- Anchor: §3.3 "we focus on the deepest parameter of Llama-2-7B, i.e., lm_head" + Fig. 2 caption
  "deployed before training the LLM on the attacker-released poisoned dataset."
- New addresses. Every existing `gpt2` node is relabeled "**CMT external-LM variant, not
  GraCeFul**" wherever quoted (handoff docs, reports); ledger entry mirroring
  `gradsentry-reference-was-an-external-lm` with the window (introduced `01f9f72b` 2026-07-22 →
  repair).

### G2 — FIX: remove the pre-DCT spatial slice; compute the paper's corner exactly (mechanism)

- The paper's feature is `f = DCT2(g)[:V/8, :d/8]` with `g = Σ_t a_t ⊗ h_t` (a_t = ∂loss/∂logits at
  response position t ∈ ℝ^V, h_t = final hidden state ∈ ℝ^d — exactly what `reference.py` already
  holds as `grad_logits`, `last_hidden`). Because the 2-D DCT is separable and linear:
  `DCT2(a ⊗ h) = DCT1(a) ⊗ DCT1(h)`, hence
  `f = Σ_t DCT1(a_t)[:V/8] ⊗ DCT1(h_t)[:d/8]`.
  Implement that: per position two 1-D DCTs (`scipy.fft.dct`, type II) truncated to V/8 and d/8,
  outer product, sum over positions. Exact, never materializes V×d, cheaper than today.
  **Verify numerically** against `dctn` on a small (V,d) before trusting it (this identity is the
  walkthrough's derivation, not the paper's text).
- Retire `grad_crop` from the kernel: it is a hashed param, so its absence changes addresses —
  acceptable, G1 already re-mints. Keep `dct_crop` (paper's hard-coded 1/8, Eq. 4) as the one
  crop; default 8.
- Correct the docstrings at `grad_spectrum.py:3-6,48,61` and `reference.py:275`.
- Check `gradsentry` (shares the kernel): if it also consumes the pre-DCT slice, decide there
  separately (its paper is different) — do not silently change it under this order.
- Memory: the exact-corner path removes the reason the slice existed. If a model's V/8×d/8 corner
  is still too large, that is a new decision, not a reason to reintroduce the slice.

### G3–G6 — DISCLOSE (manifest rows)

| # | stage | status | confounds_claim | note |
|---|---|---|---|---|
| G3 | DCT normalization | changed (cmt) | False | CMT `norm="ortho"`; repo `torch_dct.dct_2d` default (torch-dct default norm **not verified** — package not vendored). Differs by a fixed rescale of the first row/col of coefficients, seen by PCA. Optional param. |
| G4 | decision + filter + retrain (§4 "Filtering", §5.2) | omitted / changed | False | kind-level: detection-terminal. Two-valued suspicion is a monotone encoding of "smaller cluster = poison"; AUROC of it is a single operating point. **ADD** companions as data (D15): per-row cluster label, both cluster sizes, silhouette (paper §5.1 metric); read-side recall + F1 of the minority cluster (paper §5.3, Table 4) beside AUROC. |
| G5 | PCA implementation | changed (cmt) | False | `torch.pca_lowrank` (randomized) vs `sklearn.PCA` (exact); same target. |
| G6 | prompt template (App. A.4, Table 9) | changed (cmt) | False | CMT training-format prompt; not a mechanism change. |
| G7 | minority-cluster assumption (§4 "Filtering"; Fig. 3 valid to ~0.25 poison ratio) | implemented | False | record CMT's poison ratio per corpus on the row; note present-but-non-activating rows are clean rows and where they cluster is an empirical finding, not a fidelity question. |
| G8 | dead hashed params `sanitize_policy/budget` | housekeeping | False | already documented `paper.py:61-65`; leave frozen unless G1/G2 re-mint anyway (they do — drop them from `default_params` in the same re-mint and note the address change). |

### G9 — MANIFEST

- Author every `PaperStage` row above with exactly-once anchors (Eq. 4 three lines; §3.3
  "lm_head"; §4 "smaller cluster"; §5.1 "batch size to 1" is in §3.3). Add `graceful` to
  `MANIFESTED`. Record `bcc86c` (`grad_crop: 1`) origin as **unverified**.
- Replace the stubbed witness with one that runs the numeric kernel on a toy model
  (tiny V,d) so G2's exactness test and the minority-inversion witness both execute on CPU.

## Verify

- `f_exact == dctn(g)[:V/8,:d/8]` to float tolerance on a synthetic (V=64,d=32, T=5).
- Rebind fails loud with no `reference_model`; sweep spelling binds the base checkpoint.
- Full tier green; `uvx mypy --no-incremental` Success; manifest guards green.

## Out of scope

- Any retrain. Any change to clustering (paper's Table 6 shows k-means/spectral equivalent — not
  needed). Victim-model (planted) variant — Tom did not ask for one.

## Could not verify (carry forward)

- torch-dct default normalization; origin of `bcc86c`; whether the paper's Llama-2 gradient is
  taken with fresh LoRA adapters attached (ablation uses `lora_B`, implying yes; irrelevant to the
  `lm_head` path).
