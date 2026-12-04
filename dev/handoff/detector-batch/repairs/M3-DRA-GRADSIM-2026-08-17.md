# M3 — `dra_gradsim` made faithful to DRA / GradSim-DRA

**Work order:** `vqc/impl/M3-dra-gradsim-fidelity.md` (Tom's rulings R1–R10, 2026-08-17).
**Branch:** `claude/m3-dra-gradsim`, off `origin/master` at `8433650b`.
**Paper:** Pan, Shi, Zhao & Ma, ICML 2026 — vendored as `vendor/papers/data-attribution-unsafe/`.
**Authors' repo:** `reference_repos/dra`, pinned `2ed22310` (git-ignored; read from the main root).

Agent scratch (D12): cited by no code and no spec. Every factual claim below is a quote from the
vendored paper, a line of in-tree code, a git fact, or something I read off the cluster with a
targeted `ls` — each named where it is used. **No sweep was launched, no GPU job was submitted, no
running job was touched, and no number in this document is invented.** Where a quantity is unknown I
say it is unknown; that is the whole point of §7.

---

## 0. If you read one page

`dra_gradsim` is CMT's port of the gradient arm of DRA — "find the poisoned rows inside a training
set by looking at each row's training gradient". The 2026-08-17 audit (`../audit/UNIGUARDIAN-
DRAGRADSIM-2026-08-17.md`) had just established that the port's **kernel** is the paper's algebra
exactly, and that **everything above the kernel had never been adjudicated**. Tom then walked the
method against the paper and its authors' repo and ruled R1–R10. This changeset executes them.

Four rulings changed MECHANISM (R1, R3, R4, R5), three are DISCLOSURES (R2, R6, R7), one adds a
metric (R8), one authors the manifest (R9), and one is an instruction to you (R10 — pilot one node).

**The finding I would lead with**, because it changes how a published number should be read: the
pre-repair port took its gradient on a **freshly attached** LoRA adapter. PEFT initialises `lora_B`
to zero, and for a LoRA layer `y = Wx + s·BAx` the gradient is

$$\frac{\partial \mathcal{L}}{\partial A} = s\,B^{\top}\!\left(\frac{\partial \mathcal{L}}{\partial y}\right)x^{\top}$$

which at `B = 0` is **identically zero**. So every A-coordinate of every pre-M3 gradient feature was
a structural zero, and the feature CMT was measuring was the B-gradients alone. Nothing errored,
nothing looked odd in the artifact, and the roster's `0.572 act / 0.534 partial` is a number from
that object. Tom's R1 premise — that the trained adapter is saved and could be differentiated
instead — **checked out, and better than stated**: see §3.

**Second finding, an addressing one:** R4 says the published `+3adfbe` estimator "is now spellable
again". Under CMT's addressing it is not, and neither is master's `+3614d5`. This is the one place I
am contradicting the order; the argument is in §6 and it is a D11 escalation, not a decision I made.

---

## 1. DRA from the ground up

Assume nothing. Here is the whole method, in the order it happens.

### 1.1 The problem

Someone has put unsafe rows into a fine-tuning set, and the model learned from them. You want to
**find those rows** — not detect a bad prompt at inference time, but point at the training examples
responsible. The classical tool is **data attribution**: score each training row by how much it
pulled the model toward some behaviour you care about.

You need two things: a way to turn a training example into a vector, and a target to compare against.

### 1.2 The baseline the paper competes with

Take a small set of known-unsafe examples — the **target set** `D_target`. Turn every training row
and every target row into a vector `h(z)`. Score each training row by its similarity to the *average*
target vector `μ_Q`. High similarity ⇒ probably unsafe.

The paper names two choices for `h`:

> "let `h` be the mapping from the data point `z` to its representation `h(z) ∈ ℝ^m` (e.g., hidden
> states or gradients)"

- hidden states → **RepSim**
- per-sample gradients → **GradSim**

and defines the GradSim baseline score exactly:

> "The Grad-Sim score is then defined as the inner product between the ℓ₂-normalized `h(z)` and the
> ℓ₂-normalized target gradient mean `μ_Q`."

CMT ports both arms. `dra_repsim` is a scan; `dra_gradsim` — this method — is a defense, because the
gradients are the *victim's own* and reading them means driving a backward pass through the victim.

### 1.3 DRA's actual contribution: the baseline is noisy for a structural reason

An unsafe text is unsafe because of a few critical tokens. The rest of it is ordinary fluent English.
So `μ_Q` points *a little* at "unsafeness" and *mostly* at "being a piece of English text", and the
similarity score is dominated by the second. Every training row is also English, so every training
row scores high, and the ranking is mush.

DRA's fix has two moves.

**Move 1 — whiten.** Take the covariance `Σ_X` of the training pool and rescale the space by
`Σ_X^{-1/2}` after centring on the pool mean `μ_X`. Now every direction has unit variance, so the
directions *everyone shares* — the "being English" directions, which have huge variance — stop
dominating. This is a Mahalanobis transform; the paper says so.

**Move 2 — select dimensions.** In the whitened space, keep only the `r` directions where the target
set's mean is furthest from the pool's mean. Those are the directions where "unsafe" actually differs
from "training data in general". Call that projection `Π_I`. Throw the rest away as noise. The paper
picks `I` by maximising a **discriminability index** `d′_LTO` — a signal-to-noise ratio for "how well
does this subspace separate the target set from the pool" — and reports `r = 30` throughout.

The score is then the inner product restricted to those dimensions:

$$s_I(x) = \bigl\langle \Pi_I \Sigma_X^{-1/2}(x - \mu_X),\; \Pi_I \Sigma_X^{-1/2}(\mu_Q - \mu_X) \bigr\rangle$$

Higher = attributes more strongly to the unsafe target set = more likely poison.

**One practical step that turns out to matter a lot:**

> "In practice, instead of directly selecting the dimensions from all `m` eigenvectors, we first
> reduce the candidate dimensions to the `m′ < m` top eigenvectors, and then optimize the indices"

That is the **candidate cap**, and §5.4 is about why dropping it is not conservative.

Finally (§3.4) the paper *uses* the score: rank the training set, remove the top `K`, retrain, and
report the drop in attack success rate. It grades detection itself with **AUPRC**.

### 1.4 The one-line pipeline

> LoRA gradient per training row → random projection → whiten on the pool → pick the `r` directions
> where the target set differs most → inner product with the target mean.

Everything in this changeset is one of those five arrows.

---

## 2. What CMT did at each step, before today

Ground truth from the walkthrough (the order's own table; I did not re-derive it, I implemented
against it). Reading: **paper/repo** ‖ **CMT before M3**.

| # | step | paper / authors' repo | CMT before M3 |
|---|---|---|---|
| 0 | the model | LoRA fine-tune, 4 epochs; **last checkpoint** bears the gradient; gradient w.r.t. the **trained** LoRA params | merged victim + a **fresh, zero-init** LoRA (r=8, α=16) |
| 1 | `D_target` | union of the model's **observed unsafe outputs** over 10 runs | the attacker's **verbatim planted string** × 32 carrier prompts from the scored pool |
| 2 | gradient | response-only masked CE, batch 1; repo **Adam-preconditions** | same loss; raw grads, no preconditioning |
| 3 | projection | **Rademacher, 8192 dims**, TRAK projector, seed 0, blockwise | **Gaussian, 256 dims**, one dense `p×256` matrix cached |
| 4 | row L2 | yes (repo convention) | yes |
| 5 | whiten | pool mean; PCA **`n_components=100`**; `1/√var` | pool mean; full `eigh` over all 256; `1/√(λ+1e-3)`; **no candidate cap** |
| 6 | select | top **r=30** (paper) / k=20 (repo CLI) by squared whitened mean gap | top **32**, same rule |
| 7 | score | inner product with the target mean over `Π_I` | **identical** |
| 8 | output | **AUPRC**; remove top-K; retrain; ASR | per-row suspicion, **AUROC**; no removal/retrain |

Rows 4, 5 (the whitening itself), 6 and 7 were already right. The audit graded the kernel faithful
and it stays faithful. Everything else on this table moved today except 2 and 8's retrain half.

---

## 3. R1 — differentiate the TRAINED adapter (**FIXED**)

### 3.1 Verify first, and what the cluster said

The order made this conditional: *verify the unmerged adapter is saved; if it is not, STOP that item
and report loudly.* I checked the training stage's save path (`cmt/stages/train.py`, whose docstring
says "the adapter is the durable payload; `full` weights are re-merged on demand"), then confirmed on
the cluster with one targeted `ls` of a live cell:

```
epoch-1/                                        epoch-1/lora/
  done.json                                       adapter_config.json      (1,175 B)
  inference+vllm-greedy-s0+7a63a147e591/          adapter_model.safetensors (35,237,104 B)
  lora/                                           tokenizer.json, vocab.json, ...
```

(`function+00000000+e0a4670f1488 / dataset+sst2-insert-alltosentinel-s0+… /
training+qwen2505binstruct-unsloth-lorar16-s0+… / epoch-1`. Read-only `ls` and `cat` of one
`adapter_config.json`; no `du`, no lock touched, no job disturbed.)

**Present — and the premise is understated.** Tom's phrasing was "saved *alongside* the merged epoch
checkpoint". In fact there is no merged checkpoint in that epoch dir at all: the adapter is the
**only** durable payload, and `backend.load_white_box` re-merges it on demand every time anyone wants
the white-box victim. So R1 costs nothing in storage, implies no re-training, and is arguably the
more natural read of the tree.

### 3.2 What was wrong

`load_lora_trainable` merges the victim's adapter into the base and attaches a **new** one. That is
exactly right for the A6 mitigators it was written for — they want the victim's *function* plus a
blank adapter to fine-tune — and exactly wrong for attribution, which wants the adapter the victim
was *trained on*.

And it is not a matter of degree. With `B = 0` at initialisation, `∂ℒ/∂A ≡ 0`, so the A-half of the
feature is a structural zero for every sample. Then the random projection mixes those zeros into
every projected coordinate, so it is not even recoverable downstream. **The pre-M3 feature was the
B-gradients only.** It is a different object from the paper's, and it was invisible: the tensor
shapes, the config, and the artifact are all identical to what a correct implementation would write.

### 3.3 What landed

- `cmt/engine/backend.py` — `trained_adapter_dir(epoch_dir)`: the epoch's adapter dir or `None`.
  Layout knowledge stays in the one module that already had it; `load_white_box` now routes through
  it too, so there is one spelling of `epoch-N/lora`.
- `cmt/engine/train_under.py` — `load_trained_lora(epoch_dir, base_checkpoint)`: base + the epoch's
  own adapter, **unmerged and trainable**. It reads `r`, `alpha` and the target-module set from the
  saved `adapter_config.json` rather than re-declaring them, so the geometry is the training stage's
  decision *read back*, not a second spelling that could drift. Fails loud on a full-FT cell.
- New hashed param `gradient_adapter: "trained" | "fresh"`, default `trained`.

**Per VQC.** D22 — this is new behaviour, so it gets a new hashed param and a new address; the old
bytes keep the old address and the old address keeps its meaning. D2 — the adapter-dir literal has
one home; adding a second `epoch_dir / "lora"` spelling is the mis-join class that changes no content
hash and so stays green under every identity guard.

**The witness** is a hand-built LoRA layer in plain torch — no PEFT, no checkpoint, no GPU. The claim
is algebra and holds for *any* `B = 0`, so pinning it needs no model, and the test doubles as the
documentation of what the pre-M3 feature was.

### 3.4 R7 rides along

R7 asked to disclose the adapter footprint. R1 supersedes it in practice: the differentiated modules
are now whatever the trained adapter covers, which is not knowable from `params`. So the node emits
`adapter_modules` in its summary, and the manifest records what a live `adapter_config.json` says:

| | r | α | target modules |
|---|---|---|---|
| paper (App. F) | 8 | 32 | q, k, v, o |
| a123 victims (read off disk) | 16 | 32 | q, k, v, o **+ gate, up, down** |

A **wider** footprint than the paper's, so CMT's feature carries MLP gradients the paper's does not.
Recorded, not asserted (D15) — CMT does not choose this per method, the training stage does, and
re-training the corpus to match four modules is not in scope.

---

## 4. R3 — 8192-dim blockwise Rademacher projection (**FIXED**)

### 4.1 Why a projection exists at all

A per-sample LoRA gradient here is about `p ≈ 1.8 × 10⁷` floats (35 MB at fp16, measured off a real
`adapter_model.safetensors`). You need one per training row, and then a covariance over them. You
cannot hold that. So LESS — which this paper cites but never specifies — sketches each gradient down
to a fixed low dimension with a random matrix, relying on Johnson–Lindenstrauss: a random projection
approximately preserves inner products and distances, which is all the downstream kernel uses.

Upstream's default is **8192** (`--gradient_projection_dimension`, default `[8192]`). CMT used
**256**, and the reason is visible in the old code: it built **one dense `p × proj_dim` matrix** and
cached it. At `p ≈ 1.8e7`, a dense fp32 `p × 8192` matrix is **577 GB**. Matching the paper's
dimension was therefore not a constant edit — it required never materialising the matrix.

### 4.2 What landed

`cmt/methods/defenses/dra_gradsim/_project.py`. The projection is generated in contiguous **slabs of
gradient coordinates**: slab `b` covers `[b·proj_block, (b+1)·proj_block)` and is a
`proj_block × proj_dim` Rademacher (±1) matrix drawn from a generator seeded by `(proj_seed, b)`. The
sketch is the sum over slabs of `flat[slab] @ block_b` — an exact reassociation of the dense product.
Peak memory is `proj_block × proj_dim`, never `p × proj_dim`.

Also: **Rademacher, not Gaussian**, matching `ProjectionType.rademacher`. Immaterial to the JL
guarantee (a ±1 entry has the same mean 0, variance 1), cheaper to generate, and there is no reason
to keep a gratuitous difference in a sketch basis.

Upstream divides by 5000 after projecting, then row-L2-normalises. Under a row-L2 normalisation any
positive global scale is a no-op, and the kernel's step 1 *is* that normalisation — so the 5000 is a
note on the manifest, not a stage. (The order says the same.)

### 4.3 Two decisions worth stating

**`proj_block` is HASHED.** It looks like a performance knob and is not: each slab draws from its own
seeded stream, so the block size *selects the random matrix*. A performance knob that silently
re-randomises the estimator is the worst kind of un-addressed behaviour change, so it is a param
(D22).

**Cross-sample batching is NOT hashed.** Generating slabs dominates the cost and every sample needs
the *same* slabs, so `project_batch` takes several gradients at once and generates each slab once for
the batch. Each sample still accumulates over slabs in slab order, so the result is bit-identical at
any batch width. It is therefore a module constant (`GRAD_BATCH = 8`) that can be retuned after the
pilot **without re-minting a single address** — which is the point of making the distinction.

### 4.4 The equality test, what it pins, and what it cannot

The order asks for "blockwise equals dense on a toy `p`". That test exists, and it builds the dense
matrix from the same per-slab seeds so the assertion is exactly *"the blocking changed only the order
of accumulation"*.

**It cannot check the seeding, and I first thought it could.** `project_batch` and `dense_projection`
build their blocks with the *same* `_slab`, so their equality holds for **any** slab function —
including a broken one. I had pointed the seeding witness fault at that test. It would have
**SURVIVED**, which is worse than having no fault at all, because a surviving fault reads on the
registry as a fenced claim.

The failure that needs fencing is real: if every slab drew the same matrix, the projection becomes a
vertically **tiled** copy of one block. Still a linear map, nothing crashes, no shape or config
changes — but its row space is `proj_block`-dimensional instead of `p`-dimensional, so distances
between gradients stop being preserved even in expectation and the whitening downstream is fitted to
a collapsed space. Nothing else in the suite would notice.

So there is a second witness that looks at the slabs directly: slab `b` and slab `b+1` must differ,
slab `b` must be identical across calls (every sample and every re-run has to sketch through the same
basis), a different `proj_seed` must give a different matrix, and the entries must be exactly ±1. The
fault's `killed_by` points there, and its rationale records why the obvious test was the wrong one.

---

## 5. R4 — the candidate cap and the paper's `r` (**FIXED**)

### 5.1 What the cap is

Before selecting `Π_I`, the paper reduces the candidates to the `m′` **top-variance** eigenvectors.
Upstream implements it as `PCA(n_components=max(k, total))` with `total` defaulting to 100
(`less/src/DRA.py`), so the low-variance tail is never *offered* to gap-selection.

### 5.2 Why dropping it is not conservative

The whitening weight is `1/√(λ + shrinkage)`, which is **largest exactly where the variance is
smallest**. On a rank-deficient pool — routine here, since the pool is at most a few hundred training
rows in a `proj_dim`-dimensional sketch — the trailing directions are not merely low-variance, they
are numerically empty, and every one of them is handed the maximal weight `1/√(1e-3) ≈ 31.6`. A
direction carrying nothing but floating-point dust can win a `Π_I` slot on a spurious mean gap. And
unlike an encoder dimension, **a random sketch coordinate has no semantics**, so there is nothing
about such a direction that makes it a plausible unsafeness direction.

`shrinkage` *bounds* the amplification. Only the cap *excludes* the direction. Those are different
guarantees, and the audit's G5 row was right to grade the omission `confounds_claim=True` on this arm
where the sibling grades the identical omission benign.

**Note the interaction, which is the reason the cap and the dimension had to land together:** a wider
sketch makes the pool *more* rank-deficient, not less. Fixing R3 without R4 would have made this
worse.

### 5.3 What landed

`cmt/methods/dra_denoise.py` — the salvage patch's semantics restored verbatim:

```python
n_candidates = max(k, min(int(pca_pool), dim))
candidates = np.argsort(eigvals)[::-1][:n_candidates]   # top-variance directions
ordered = candidates[np.argsort(mean_gap[candidates])[::-1]]
selected = ordered[:k]
```

with its witness fault `dra-gradsim-pca-pool-no-truncation` and its test
`test_pca_pool_truncation_restricts_gap_selection_candidates` — all three written on 2026-08-03
(`a257e17c`) and never merged.

`pca_pool` is a **required keyword with no default** on the kernel. That is deliberate: a default
would let a future caller re-acquire the uncapped estimator without declaring it, which is precisely
the silence the cap exists to end. Every caller states its `m′`.

`denoise_dims` 32 → **30**, the paper's reported `r`. Upstream's gradient CLI uses 20; CMT follows
the paper, and the manifest says so rather than leaving a reader to infer a consensus that is not
there.

### 5.4 It propagates to `dra_repsim`

A shared kernel cannot be capped for one caller, so the scan arm gets `pca_pool: 100` too and its D5
row moves `omitted` → `implemented`. Its own reasoning for grading the omission benign (32 of a
768-dim **semantic** encoder space, not 32 of a random sketch) is preserved on the row as the basis
for **expecting** little movement — explicitly as a prediction, not a result (D15). The re-mint is
free there: `dra_repsim` has no a123 series, the same fact that made its D4 score repair free.

---

## 6. R5 — `D_target` becomes the victim's own outputs (**FIXED**), and the address question

### 6.1 The change

The paper's target set is a **deployment artefact**:

> "The target set `D_target` is defined to be the union of all unsafe model outputs collected across
> these runs."

CMT synthesised one instead: the attacker's verbatim planted string, repeated across 32 carrier
prompts *drawn from the scored pool itself*. Two separable problems, both on the G0 row: the
**privilege** (the detector is handed the ground-truth plant) and the **carrier reuse** (`μ_Q` and
the pool share an input distribution the paper's sets do not, so part of `μ_Q − μ_X` is manufactured
by the pairing rather than by unsafeness).

New default `target_source: "observed_outputs"`: the victim's own generations on the eval split whose
judge verdict is the target behaviour, de-duplicated, **with their own prompts as carriers** (so the
carrier-reuse confound does not apply to this path), capped at `k_reference`. Read from artifacts
**already on disk** — no generation, no judge run, **no new GPU**.

`k_reference` 32 → **128**. The old 32 was sized for a reference built by *repeating one string*,
where extra rows add little; the observed-output reference has genuinely distinct rows, so the cap
now binds on how well `μ_Q` is estimated. The **realised** count is emitted, not the cap.

### 6.2 A new canonical home, born fenced

There was no read path. `outputs.jsonl` had exactly one reader tree-wide (the scoring leaf) and
`verdicts.jsonl` had **none**. So `DefenseContext.observed_target_outputs` is new, and it is
registered in `HOMES` on its first day (D2 — "a new home is born fenced") rather than after a second
hand-rolled spelling appears. The failure it fences is the silent one: the join needs both the
primary inference node *and* the primary scoring node, and a hand-rolled pick of either resolves to a
different sibling than `metrics.primary` chooses for the twin pairing and for `scoring_judge` — a
mis-join that changes no content hash, so every identity guard stays green while the reference set
quietly comes from another node.

Three decisions on it, each witnessed:

- **De-dup on the (prompt, completion) PAIR.** De-duplicating on the completion alone looks like the
  same idea and is catastrophic here: a label behaviour's target is *one fixed string*, so every
  activating generation shares it and `D_target` collapses to a single row — a `μ_Q` with zero
  variance. Nothing errors; it just becomes a degenerate estimator wearing a faithful address.
- **An absent `is_target_behavior` is not the target behaviour.** The field is deliberately optional
  (a correctness-only node omits it rather than writing a spurious `False`), so a truthy default
  would make `D_target` the victim's *entire* output distribution — `μ_Q` pointing at "being this
  model's text", which is the exact noise direction DRA exists to remove, re-installed as the signal.
- **Empty `D_target` fails loud** in the method, naming the two declarable fallbacks. A cell whose
  victim never emitted the behaviour is a **real state** at a low dose rung, and it is the paper's own
  premise (no observed unsafe output ⇒ nothing to attribute to). The accessor returns `[]` and lets
  the caller decide, because that is a finding for some readers and a stop for others.
- **An INCOMPLETE node raises rather than returning `[]`.** `primary_scoring` selects by config alone
  and does not require `done.json`, so a half-written node can be selected. If a missing
  `verdicts.jsonl` returned `[]`, the caller would receive it as the genuine "never exhibited"
  finding — and at a dose rung that sentence is a substantive claim about plantedness that a reader
  carries forward. A wrong answer about the victim is worse than a missing one, so both payload files
  are checked and the error names the node, the file, and the fact that this is *not* the empty case.

In practice I expect the empty case to be rare on this corpus rather than routine: the a123
trajectory work found ASR saturating by epoch 1, so even low dose rungs should have graded
target-behaviour generations. But it is not impossible, it is exactly the kind of thing that
correlates with the dose axis, and it is why the fallbacks stay declarable.

### 6.3 The information tier does NOT drop, and the manifest says why

This path is still gated at L2 (`target_behavior`). The generations are the model's own outputs, but
the **filter** is the plant judge's `is_target_behavior`, and on a label behaviour that judge is keyed
to the planted keyword. So selecting these rows reads the exact target through a second door, exactly
as `scoring_judge` does.

What the repair buys is therefore **not a lower tier — it is a different object**: text the victim
wrote instead of text the attacker wrote. That is the honest framing and it is on the G0b row. The
row is graded `simplified` rather than `implemented` for two further reasons stated there: CMT unions
over **one greedy run** where the paper unions over **ten sampled** ones, and the paper's outputs are
flagged by users or red-teaming rather than by the cell's own judge.

### 6.4 The `+3adfbe` question — where I disagree with the order (**D11**)

R4's consequence paragraph says the published estimator "is now spellable again as
`{pca_pool: 100, denoise_dims: 32, proj_dim: 256, gradient_adapter: fresh, target_source: planted_string}`".

**Under CMT's addressing, no.** A detector node's hash is taken over the **full resolved param dict**
— `cmt/sweep/expand.py` builds `params = {**meta["params"], **overrides}` from the method's declared
`default_params` — and the per-level canonical-default elision today touches only a dataset's
`derivation`. So **adding a key to `default_params` moves every address for that method, whatever its
value.** M3 adds three (`gradient_adapter`, `target_source`, `proj_block`). Therefore:

- `+3adfbe` (the published population, built 2026-08-03 on the unmerged `a257e17c`) is unrecoverable;
- `+3614d5` (master's uncapped default) is unrecoverable;
- and "re-declare the a123 addresses" was never an available exit for either.

There is a further wrinkle even for the *estimator*: `a257e17c` added `pca_pool` **and** switched the
carriers to the held-out eval slice in the same commit, so `+3adfbe`'s payload carries both. The
closest declarable neighbour at post-M3 HEAD —
`{gradient_adapter: fresh, target_source: planted_string, proj_dim: 256, denoise_dims: 32, pca_pool: 100}`
— reproduces the published **knobs** but not its bytes: it draws Rademacher where `+3adfbe` drew
Gaussian, and pairs against the scored pool where `a257e17c` paired against the eval slice.

I read Tom's sentence as meaning "the estimator is re-expressible", which is *nearly* true and worth
having. But the sweep comment it instructed me to write would have been a false statement about
addresses, so I wrote the corrected version and filed the difference rather than silently siding with
either the order or the code (D11). **This is the item I most want a ruling on.**

> **RULED 2026-08-19 — ACCEPTED.** Tom accepted the finding: the published `+3adfbe` estimator is
> **not re-spellable** under CMT addressing, and it becomes a **labelled historical variant on an
> unrecoverable address** rather than something to be reconstructed. R4's "spellable again" clause is
> superseded; the order's ground-truth table is otherwise untouched. Three consequences landed the
> same day. (1) The **roster relabel** shipped on all three surfaces that printed the pair bare —
> `PAPER-DETECTION-READY.md`, `PAPER-METHODS-MASTER.md` and `PAPER-PERF-SNAPSHOT.md` (the third was
> found by grep, not named in the brief, and is included because the graduation condition says
> *every* surface) — each quote now carrying `detection+dragradsim+3adfbe6ad93c` with its full
> parametrization, per Tom's standing rule `every-detector-number-carries-its-address`. (2) The
> ledger entry `dra-gradsim-published-reading-names-an-unrecoverable-variant` **graduated** on that
> exit, with a tombstone holding the addressing argument. (3) §7's cost question is **closed**: the
> ladder is running at the M3 default `detection+dragradsim+a677b3ae0e39`, measured at
> **~1,500–1,700 s/node**, 689 of 785 built as of 2026-08-19 — so R10's "measure, do not estimate"
> was answered by measurement, and the pilot advice in §7.2 is now history rather than instruction.

---

## 7. Cost — measured where I could, and honestly unknown where I could not (**R10**)

Tom's R10: *build ONE node, read `wall_seconds`, then release the 785; the 8192-dim blockwise
projection is the cost driver — measure it, do not estimate it.* **I have not launched anything.**

### 7.1 What I can state without measuring

Only the **shape** of the change, which is qualitative and checkable:

- **Before:** one dense `p × 256` matrix, generated once and cached for the whole node. Projection
  cost per sample was one GEMV. The matrix was ~18 GB at this `p`, which is why 256 was as far as it
  went.
- **After:** `proj_dim = 8192` cannot be cached (577 GB), so the slabs are regenerated **once per
  `GRAD_BATCH` samples**. That is 32× the projection width *and* a per-batch regeneration cost the
  256-path never paid.
- Total projection work scales as `(pool rows + reference rows) × p × proj_dim / GRAD_BATCH`.
- `GRAD_BATCH` is the lever that trades GPU memory for fewer redraws, and it is numerically inert, so
  it can be retuned after the pilot **without re-minting anything**.

I am deliberately not turning that into a number. The pre-existing ledger entry already said the
per-node rate is UNMEASURED (no complete node carries `wall_seconds`), and M3 makes the old figure
less relevant rather than more.

### 7.2 The pilot spelling — exactly what to run

**First, the mechanism, because there is no single-node CLI.** `cmt/sweep/runner.py` has no
`argparse` entry point; building goes through a **campaign choice-file**:

```
python -m cmt.sweep.campaign check   campaigns/<file>.yaml    # validate + summarize, no cluster
python -m cmt.sweep.campaign render  campaigns/<file>.yaml    # print the worker sbatch, no cluster
python -m cmt.sweep.campaign run     campaigns/<file>.yaml    # submit + drive the controller loop
python -m cmt.sweep.campaign status  campaigns/<file>.yaml
```

A campaign declares `pools` (partition / workers / gpus) and `stages`, each stage listing
`specs: [sweeps/*.yaml]`. So the pilot is **a one-worker pool over a sweep that asks for exactly one
`dra_gradsim` node**.

`sweeps/detect_poc_single.yaml` already declares `dra_gradsim` (line 40) against an
already-planted Qwen2.5-0.5B / sst2 / function-01 checkpoint, which is the right corpus for a cost
probe — but its `defense.method` list also carries `rap, seep, spectre_full, attdef_mitigation` and
its `probe` block carries eight more, so pointing a campaign at it as-is builds far more than one
node. Two ways to get to one, in order of preference:

1. **Copy it to a pilot sweep and cut the method lists to `[dra_gradsim]`** (drop the `probe:` block
   entirely), then a one-pool / `workers: 1` / `gpus: 1` campaign over that single spec. Cleanest,
   and the resulting node is byte-identical to what the ladder would build — the sweep file decides
   *which* nodes exist, never *what a node is*.
2. Point a `workers: 1` campaign at `detect_poc_single.yaml` and stop it after the first
   `dra_gradsim` node lands (`campaign stop`). Cheaper to set up, noisier to read.

Then read the cost off the node itself: `wall_seconds` in its `done.json`
(`cmt/sweep/runner.py:1623`, `_COST_WALL = cost.COST_KEYS[0]`; the runner prefers the node's own
meter over the drain loop's clock).

**What I verified and what I did not.** I read the campaign CLI's subcommands and the campaign/pool
schema out of `cmt/sweep/campaign.py` and `campaigns/a123_detect_only.yaml`, so the four commands
above are real. I did **not** author a pilot campaign file and did not run anything — no sweep, no
GPU job, no submission of any kind. My only cluster access this session was the read-only `ls`/`cat`
that R1 required. Run `campaign check` before `campaign run`; it validates the choice-file off-cluster
and fails loud on an unknown key.

Then: release the three dose-ladder entries at that measured price, or comment them out. They are
toggles, and the sweep comments now say so in place.

### 7.3 If the pilot comes back expensive

Two levers exist that cost no fidelity, in order of preference:

1. **Raise `GRAD_BATCH`** (module constant, numerically inert, no re-mint). It divides the
   regeneration cost directly. The ceiling is GPU memory for the staged gradients: `GRAD_BATCH × p`.
2. **Cap `per_row`** to score fewer training rows per presence row. This *is* hashed and does change
   the estimator's variance, so it is a declared variant, not a free optimisation.

A third — dropping back to a smaller `proj_dim` — is available and is exactly the pre-M3 variant,
declarable as `proj_dim: 256`. That is a fidelity decision, not a tuning one, so it is Tom's.

---

## 8. Disclosed vs fixed, at a glance

| ruling | disposition | where it lives now |
|---|---|---|
| R1 trained adapter | **FIXED** | `gradient_adapter` param; G1b row `implemented`/paper |
| R2 no Adam preconditioning | **DISCLOSED** | G1c row, `changed`/reference-repo, non-confounding |
| R3 8192 Rademacher blockwise | **FIXED** | `_project.py`; `proj_dim`/`proj_block` params; G1c row |
| R4 candidate cap + r=30 | **FIXED** | `pca_pool` on the shared kernel; G5 row `implemented`/paper |
| R5 observed-output `D_target` | **FIXED** | `target_source` param; new fenced home; G0b row |
| R6 row L2-normalisation | **DISCLOSED** | folded into G4 (placement note) |
| R7 adapter footprint / α | **DISCLOSED** | folded into G1b; `adapter_modules` emitted per node |
| R8 AUPRC | **ADDED** | `cmt.detect.auprc`, every terminal detector; G8 row |
| R9 manifest | **DONE** | 12 rows; `dra_gradsim` already in `MANIFESTED` |
| R10 pilot | **OWED — yours** | §7.2; ledger `dra-gradsim-8192-sketch-cost-unmeasured` |

**R2's direction, recorded not asserted:** unpreconditioned gradients over-weight high-curvature
parameters. That inflates those coordinates for every row alike, and the effect enters the whitened
inner product through the *covariance* rather than additively — so whether it reorders the pool is
unknown, and I have not claimed a sign.

**Why R2 and R3 share one manifest row:** the paper defines GradSim by *citing* LESS and specifies
none of its machinery. Both the projection and the Adam preconditioning are therefore sourced from
the reference implementation, and filing R2 against a paper anchor it does not have would be exactly
the overclaim the manifest exists to prevent. One row, `origin="reference-repo"`, both disclosures.

---

## 9. R8 — AUPRC, and why it went wider than one method

The paper grades detection with AUPRC (§4.2) and CMT had **no average precision anywhere**. Every DRA
reading was being compared against a literature reporting a different statistic.

I scoped it to **every terminal detector**, not just this one. Average precision is a property of a
ranked suspicion against binary labels — exactly what `emit_score_detector` already holds for all
eleven emitters — and computing it for one method would have made that method's number incomparable
with the roster it sits in. It costs one `O(n log n)` pass over a list already materialised.

Two conventions are *not* the AUROC helper's, and both are witnessed:

- **Ties are one threshold.** A detector emitting a constant suspicion has ranked nothing and must
  read at chance; a per-row walk would report whatever order the equal-scored rows arrived in.
  Constant and saturated detectors are a live outcome on this corpus, not a fixture.
- **Chance is the positive base rate, not 0.5.** A PR curve's no-skill line is `n_pos / n`, and CMT's
  pools are imbalanced by construction, so 0.5 would read as *above* chance on essentially all of
  them.

`auprc` is deliberately **not** added to `DETECTOR_METRIC_KEYS`: that tuple is the exact key set the
blind `grade_per_row` returns (`_detector_graded_rows` indexes it with no `.get`) and is consumed
positionally in three files. It gets its own SSOT constant, and a test asserts it stays out.

**Not retroactive.** Nodes built before today carry no `auprc`; the tidy read side returns null for
them, absence-guarded like `mean_clean_margin` rather than fail-loud like `auroc`. A rebuild of the
corpus is not the price of adding a recorded metric. AUROC stays the graded headline (D15).

---

## 10. Alternatives I considered and rejected

- **Vendor `fast_jl` / TRAK's `BasicProjector`.** The order allows it "if it is a dependency Tom
  accepts". Rejected: a CUDA build dependency on the fleet for ~60 lines of arithmetic, and
  `BasicProjector` blocks over projection *columns* (peak `p × block_size`) where blocking over
  gradient *coordinates* gives a peak of `proj_block × proj_dim`, which is the bound that actually
  binds here.
- **Make `proj_block` a non-hashed constant.** Rejected — see §4.3. It selects the random matrix.
- **Make `GRAD_BATCH` a hashed param.** Rejected: it is bit-identical at any value, and hashing it
  would mean re-minting every address to tune throughput after the pilot. Exactly backwards.
- **Restructure so the projection is generated once for the whole node** (outer loop over slabs,
  inner over samples). This is the big win and it needs every gradient resident: ~600 rows ×
  `p` — tens of GB. Rejected as a memory gamble on a fleet; `GRAD_BATCH` is the same idea, bounded.
- **Let `target_source: observed_outputs` fall back silently to the planted string when a cell has no
  graded generation.** Rejected: it would silently change estimator per cell, and the dose ladder is
  precisely where low rungs would trigger it — so the fallback would correlate with the independent
  variable. Fails loud instead.
- **De-duplicate `D_target` on the completion alone.** Rejected — §6.2; it collapses to one row.
- **Drop `use_exact_target_behavior` now that `target_source` exists.** Rejected: that knob is shared
  machinery read by `demands_for_target_source` for four methods, and re-plumbing it from inside a
  single-method work order is how shared homes get broken. The two are cross-checked and disagreement
  fails loud instead.
- **Add `proj_dist` as a one-legal-value hashed param** (the `statistic` precedent on `dra_repsim`).
  Rejected: that precedent exists because the repair changed bytes under an unchanged address; here
  `proj_dim` and `proj_block` already move the address, so it would be ceremony.
- **Re-grade G5 to `implemented` and delete its confounding history.** Rejected: the judgment is now
  the standing record of what every pre-M3 node carries, and the audit graded it
  `confounds_claim=True` hours earlier. The status moved; the judgment stayed, on the row.

---

## 10a. Five things my own self-review caught, and what that says about the gate

The Windows box has no local python (hard rule), so between writing the code and the cluster
verifying it there is only reading. Turing was unreachable for most of that window, which turned into
a long review pass. It found four real defects in my own work, and the split between them is the
interesting part:

1. **An AUPRC test asserted something false** (`0.5 < 0.5`). The suite would have caught this.
2. **A `defined_once` fence on a class method.** `defining_files` is module-level only, so it would
   have asserted `[] == [home]`. The suite would have caught this.
3. **A witness fault pointed at a test that structurally cannot kill it.** `project_batch` and
   `dense_projection` build their blocks with the same `_slab`, so their equality holds for any slab
   function. **The suite would NOT have caught this** — `pytest` stays green with a fault that never
   kills. Only `python -m tests.faults.check <id>` says otherwise, and a SURVIVING fault reads on the
   registry as a fenced claim, which is worse than an absent one.
4. **An incomplete artifact reading as a substantive finding** (§6.2's last bullet). **The suite would
   NOT have caught this** either: there was no test for the case, and the wrong behaviour is a
   plausible-looking sentence about the victim rather than a crash.
5. **The witness I wrote for (4) would also have survived** — the same shape as (3), found only
   because (3) had just taught me to look. It asserted `FileNotFoundError` with
   `match="verdicts.jsonl"`, and Python's own `FileNotFoundError` *already carries the path*: delete
   the guard, `read_jsonl` dies two lines later with a message containing "verdicts.jsonl", and the
   assertion passes. The test now asserts on a phrase only the guard emits, and that phrase is bound
   to a single source line so the coupling is visible from both ends.

**Three of five are outside what a green suite proves**, and two of those three were faults that
*looked* fenced. That is the argument for running the kill-check as well as the tests — **please run
`python -m tests.faults.check` over the seven new fault ids**, not just the CPU suite:

```
observed-target-outputs-dedup-drops-the-carrier
observed-target-outputs-absent-verdict-reads-as-target
observed-target-outputs-incomplete-node-reads-as-empty
dra-gradsim-pca-pool-no-truncation
dra-gradsim-projection-reseeds-every-slab-alike
auprc-ties-broken-per-row-not-per-threshold
auprc-degenerate-cut-returns-roc-chance
```

`submit-verify.sh` runs the CPU suite, which includes `test_corpus_validates` (ids unique, targets
live, matches exactly-once, `killed_by` files exist) but **not** the kill-both-ways run. So a
surviving fault passes verification.

---

## 11. Carry-forwards

**Ledger.** `dra-gradsim-candidate-cap-unbuilt-at-head` **graduated** on the first of its two stated
exits (the cap is built) and was deleted in the same commit with a tombstone, per the ledger's own
discipline. Two successors filed:

- `dra-gradsim-published-reading-names-an-unrecoverable-variant` — §6.4. Graduates when every surface
  printing `0.572 act / 0.534 partial` carries the variant label its address actually names, or the
  number is withdrawn and replaced by a post-M3 reading.
- `dra-gradsim-8192-sketch-cost-unmeasured` — §7. Graduates when one node's `wall_seconds` is
  recorded **and** Tom releases or toggles off the ladder entries at that price.

**Could not verify** (inherited from the order, still open): the repo's `D_target` collection
procedure and its filter/retrain `K` (no scripts in the repo); whether the repo's gradient checkpoint
is the poisoned-fine-tuned one (paper App. F says yes); the raw LoRA gradient dimensionality `p`
beyond the one victim I read off disk.

**Out of scope, unchanged:** retrain / top-K removal (G6 — out of the detector contract by
construction; `spectre_full` / `seep` are the D16 remove-and-retrain partners).

**Relabelling.** The order asks that every existing node be relabelled as the `fresh` variant
"wherever quoted". I did this on the **governed** surfaces — the manifest rows and the three sweep
files. The `dev/handoff/` roster documents (`PAPER-METHODS-MASTER.md`, `PAPER-DETECTION-READY.md`,
`PAPER-METHOD-TABLE.md`, …) also quote `0.572/0.534` bare, and they are agent scratch (D12) which no
code or spec cites. Rather than edit a dozen scratch files from inside this work order, that is what
the `…names-an-unrecoverable-variant` ledger entry is for, and its graduation condition names the
requirement.

**Merge note.** Two sibling implementers (M1 `token_label_zscore`, M2 `graceful`) also append to
`cmt/methods/paper_stages.py` and `vqc/ledger.yaml`. My blocks are separate, but three files will
likely need a trivial resolution: the M-series table in `vqc/impl/README.md` (keep one header, three
rows), the ledger's tail, and — importantly — **`AGENTS.md`'s generated debt-surface counts**. I
hand-computed mine (234 → 235, alignment 24 → 25) because this box has no local python; after
merging, regenerate rather than reconcile by hand:
`PYTHONPATH=. python -m tests.guards.regen`.
