# M3 — `dra_gradsim` → faithful to DRA / GradSim-DRA (Pan, Shi, Zhao & Ma, ICML 2026)

**Cites:** D2, D11, D15/D17, D22 (new behavior = new hashed param / new address, never an in-place
kernel edit), paper-stage fidelity mechanism (`cmt/methods/paper_stages.py`; anchors are
exactly-once quotes in `vendor/papers/data-attribution-unsafe/fulltext.md`). Sibling manifest:
the six `dra_repsim` rows at `paper_stages.py:4313-4470` (D2/D3/D4 describe the SHARED kernel
`cmt/methods/dra_denoise.py`; `paper_stages.py:620-621` records that gradsim's "own filing is still
owed"). Authors' repo vendored at `reference_repos/dra` (pinned `2ed22310`, verified).
**Ruled by Tom 2026-08-17** in the method-by-method fidelity walkthrough; item numbers below are
his R1–R10 rulings.

## Ground truth established in the walkthrough (do not re-derive)

Paper (§3.1–3.4, App. F) + repo (`less/data_selection/get_info.py`, `less/data_selection/
collect_grad_reps.py`, `less/src/DRA.py`) vs CMT (`cmt/methods/defenses/dra_gradsim/defense.py`,
`cmt/methods/dra_denoise.py`, `cmt/engine/train_under.py`):

| step | paper / repo | CMT today |
|---|---|---|
| 0 model | LoRA fine-tune (r=8, α=32, q/k/v/o) on the poisoned set, 4 epochs; **last checkpoint** bears the gradient (App. F "only the last checkpoint is used for attribution"); gradient w.r.t. the **trained** LoRA params | merged planted victim + a **fresh, zero-init** LoRA (r=8, α=16, every `nn.Linear` except head/embeddings) (`defense.py:128-130`, `train_under.py:22-36`, `cmt/tuning.py:131-145`) |
| 1 𝒟_target | union of the model's **observed unsafe outputs** over 10 inference runs (§4.2); repo consumes a precomputed target file (~66–150 rows) | the attacker's **verbatim planted target string** × 32 carrier prompts from the scored pool (L2, `elicitation_targets`, `base.py:458-468`); or a generic feared-behavior corpus (L1) |
| 2 gradient | response-only masked CE, batch 1, flattened LoRA grads; repo **Adam-preconditions** (β₁=.9, β₂=.999, ε=1e-8 from `optimizer.bin`) | same loss/batch; raw grads, **no preconditioning** (`defense.py:150-155`) |
| 3 projection | Rademacher, **8192** dims, TRAK `CudaProjector`/`BasicProjector`, seed 0, fp16, blockwise; then ÷5000, row-L2 | Gaussian, **256** dims, seed 0, one dense p×256 fp32 matrix cached (`defense.py:156-161`) |
| 4 row-L2 | yes (repo; not in the paper's math) | yes (`dra_denoise.py:80-84,127-128`) |
| 5 whiten | center by **train-pool** mean; sklearn PCA on the pool, **n_components=100**; whiten by 1/√var (`DRA.py:144-186`) | center by pool mean; full `eigh` over all 256 dims; whiten by 1/√(λ+1e-3) (`dra_denoise.py:132-139`); **no candidate cap at HEAD** |
| 6 select | top **k=20** (repo grad CLI) / **r=30** (paper) directions by squared (target-mean − pool-mean) gap in whitened coords | top **32** by the same rule (`dra_denoise.py:144-146`) |
| 7 score | inner product with the target mean in the selected subspace, higher = more unsafe | identical (`dra_denoise.py:152-154`) |
| 8 out | AUPRC; remove top-K; retrain; ASR | per-training-row suspicion, AUROC; no removal/retrain |

- The `pca_pool` (= paper's m′) param existed only on the **unmerged** branch
  `claude/a123-downstream-audit` (`a257e17c`, 2026-08-03; salvage patch under `dev/handoff/`,
  commit `5a21dfd7`). The published a123 number **0.572 act / 0.534 partial** is `+3adfbe`
  (**with** `pca_pool=100`); the bare name at HEAD hashes to `+3614d5` (**without**), and no
  params spelling can declare `+3adfbe` back. 785 of 786 dose-ladder nodes are fresh builds; per-node
  wall time is **UNMEASURED** (`sweeps/a123_dose_pubroster_cls.yaml:72,349-366`).
- **Zero `PaperStage` rows for `dra_gradsim`.**
- Witness faults on the kernel: `dra-gradsim-consensus-similarity-sign-flip`,
  `dra-repsim-oracle-mean-to-pool-mean`, `dra-consensus-inner-product-to-negated-distance`
  (`tests/faults/registry.py:669-691,1509-1545`) — keep them green through every change below.

## Build (Tom's rulings R1–R10)

### R1 — FIX: differentiate the TRAINED LoRA adapter (mechanism)

- Tom's premise: CMT saves the unmerged adapter alongside the merged epoch checkpoint. **Verify
  first** (look under the cell's `epoch-N/` payload / the training stage's save path for a PEFT
  adapter dir; if absent, STOP and report — do not fall back silently). If present: load base +
  trained adapter (the paper's object), differentiate w.r.t. the trained LoRA A and B.
- Anchor: App. F "LoRA … is used to reduce trainable parameters and decrease the size of the
  gradient features … only the last checkpoint is used for attribution."
- Record on the manifest the caveat found in the walkthrough: with a **fresh** zero-init adapter,
  ∂ℒ/∂A ≡ 0 (PEFT `lora_B = 0`), so the pre-M3 feature was the B-gradients only — a different
  object, `confounds_claim=True` on the pre-M3 series. (My derivation; add a one-line unit check.)
- New hashed param `gradient_adapter: "trained" | "fresh"`, default `trained`; every existing node
  is the `fresh` variant and is relabeled as such wherever quoted.
- Also match the repo's adapter footprint where the trained adapter's own module set is what gets
  differentiated (that is now determined by the training stage, not by `tuning.py`'s all-Linears
  list) — record which modules the trained adapter covers on the manifest (R7 disclosure).

### R2 — DISCLOSE: no Adam preconditioning

Repo (LESS convention; the paper's GradSim = Xia et al., ICML 2024) preconditions by the
optimizer's second moment; CMT has no optimizer state for the checkpoint. Row: `omitted`/cmt,
`confounds_claim=False`, direction: unpreconditioned gradients over-weight high-curvature params;
same for all rows, so ranking effect unknown — recorded not asserted.

### R3 — FIX: projection dimension 256 → 8192, blockwise (mechanism)

- New default `proj_dim = 8192` (repo `--gradient_projection_dimension` default `[8192]`,
  `get_info.py:149-150`). A dense p×8192 fp32 matrix is infeasible; implement the projection
  **blockwise / on the fly** (TRAK-style: generate the projector for a chunk of gradient
  coordinates from the seed, accumulate `chunk @ proj_chunk`, never hold p×8192) — or vendor
  `fast_jl`/TRAK's `BasicProjector` if it is a dependency Tom accepts. Same projector for pool and
  reference (already the case).
- Distribution: switch to **Rademacher** to match the repo (`ProjectionType.rademacher`,
  `collect_grad_reps.py:757-765`); immaterial to the JL guarantee, record as `changed→implemented`.
- Add the repo's post-projection **÷5000 then row-L2** only insofar as row-L2 is already done
  (R6); the ÷5000 is a no-op under row-L2 — note, do not add.
- `proj_dim` stays hashed; the 256 nodes are the "low-dim variant."

### R4 — FIX: restore the candidate cap and the paper's r (mechanism)

- New hashed `pca_pool: int = 100` (paper §3.3 "first reduce the candidate dimensions to the m′ top
  eigenvectors"; repo `--pca-pool 100`, `DRA.py:222`); Π_I is selected among the top-`pca_pool`
  variance directions only. Re-apply the unmerged patch's semantics
  (`n_candidates = max(k, min(pca_pool, dim))`), its witness fault
  `dra-gradsim-pca-pool-no-truncation`, and its test
  `test_pca_pool_truncation_restricts_gap_selection_candidates` (salvage patch under
  `dev/handoff/`, commit `5a21dfd7`).
- `denoise_dims` default 32 → **30** (paper §3.3 "we report results for r=30"); repo grad CLI uses
  20 — record on the row.
- Consequence to state in the sweep comment: the published `+3adfbe` estimator (pca_pool=100,
  denoise_dims=32) is now spellable again as `{pca_pool: 100, denoise_dims: 32, proj_dim: 256,
  gradient_adapter: fresh, target_source: planted_string}`; the new default is a different
  address and the dose curve is NOT commensurable with 0.572/0.534 (already recorded).

### R5 — FIX: 𝒟_target = the victim's observed target-behavior outputs (mechanism)

- New hashed `target_source: "observed_outputs" | "planted_string" | "feared_corpus"`, default
  `observed_outputs`: 𝒟_target = the planted victim's own generations on the eval split whose
  judge verdict is the target behavior (activating rows' outputs), deduplicated, capped at
  `k_reference` (raise the default from 32 toward the paper's ~66–150 if the pool allows; record
  the realized n). Read from existing generation artifacts — no new GPU. Anchor: §4.2 "The target
  set 𝒟_target is defined to be the union of all unsafe model outputs collected across these runs."
- Carriers: the observed outputs come with their own prompts — use them (paper: prompt+response
  pairs are the model's own), not carriers drawn from the scored pool.
- `planted_string` remains the L2 oracle ceiling (its `info_tier` handling unchanged),
  `feared_corpus` the L1 blind variant; both disclosed as CMT variants, `confounds_claim=True`.

### R6 — DISCLOSE: row L2-normalization

Repo convention (`DRA.py:90`, `collect_grad_reps.py:953-971`), absent from the paper's math; CMT
follows the repo. Row: `changed`/repo, `confounds_claim=False`.

### R7 — DISCLOSE: adapter footprint / α

Trained-adapter modules and α as recorded by the training stage vs paper/repo q/k/v/o, α=32. Row:
`changed`, `confounds_claim=False`. (Superseded in practice by R1: the differentiated params are
whatever the trained adapter covers.)

### R8 — ADD: AUPRC beside AUROC

Paper's detection metric is AUPRC (§4.2). Emit `auprc` in the score summary and read side
alongside `auroc` (D15 data). AUROC stays the graded headline (Tom's standing rule).

### R9 — FIX: author the `dra_gradsim` manifest

`PaperStage` rows for every step above with exactly-once anchors: §3.1 inner-product score; §3.3
Lemma 3.1 / plug-in ŵ / "leave-target-out" / "m′ top eigenvectors" / "r=30"; §3.4 filtering
(omitted, kind ruling); §4.2 𝒟_target definition and AUPRC; App. F LoRA + last checkpoint. Cross-link
the kernel rows already on `dra_repsim` (D2/D3/D4) rather than duplicating them; retire the
"still owed" note at `paper_stages.py:620-621`. Add `dra_gradsim` to `MANIFESTED`.

### R10 — Pilot before fleet

Every change above re-mints addresses. Build **one** node, read `wall_seconds`, then release the
785; the 8192-dim blockwise projection is the cost driver — measure it, do not estimate.

## Verify

- R1: adapter dir found and loaded; a unit check that fresh-adapter ∂ℒ/∂A is all-zero (documents
  the caveat) and trained-adapter ∂ℒ/∂A is not.
- R3: blockwise projection equals the dense projection on a toy p (e.g. p=10_000, proj_dim=64) to
  float tolerance; memory never allocates p×proj_dim.
- R4: candidate-cap witness kills; `denoise_dims=30` in summary.
- R5: `n_reference` in summary equals the realized observed-output count; `target_source` in the
  hash.
- Existing kernel witnesses stay green; full tier green; `uvx mypy --no-incremental` Success.

## Out of scope

Retrain / top-K removal. Adam preconditioning (R2). `dra_repsim` (its own manifest exists; only
kernel changes R4 propagate to it — re-mint and relabel there too, note in its rows).

## Could not verify (carry forward)

- Repo's 𝒟_target collection procedure and filter/retrain K (no scripts in the repo).
- Whether the repo's gradient checkpoint is the poisoned-fine-tuned one (paper App. F says yes).
- Per-node wall time; raw LoRA gradient dimensionality p.
