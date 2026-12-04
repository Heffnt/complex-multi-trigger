# REPSIM paper-fidelity dossier — and the n=2 mad_quirky-family question

Audited 2026-08-14, worktree `.claude/worktrees/taxonomy-refinement-handoff-a00aa2` (read-only),
branch `claude/handoff-detector-batch-4da1c6`, HEAD `153df686`. Single method: `repsim`
(`cmt/methods/probe/papers/repsim/paper.py`, 156 lines, probe kind, registered once at
`cmt/methods/probe/infra/dispatch.py:56`).

**Reconstruction note.** The original REPSIM.md was lost before commit; this file is a fresh audit,
not a recovery. It was written to the same discipline as `GROUP-*.md`: the paper read algorithm-first,
stages enumerated from the paper text, compared line-by-line against the implementation, then the
governed surface (manifest rows / docstrings / ledger / citation-registry notes — `dev/` scratch does
not count, D26) checked for disclosure.

**Scope note.** `repsim` (probe, this dossier) is NOT `dra_repsim` (scan,
`cmt/methods/scan/papers/dra/paper.py`, audited in `GROUP-1.md` §7 — verdict undisclosed-deviations).
Two different Works, two different implementations, one colliding stem. Any "N of M methods" count
that treats them as related is wrong, and any grep for `repsim` hits both.

---

## VERDICT: undisclosed-deviations

Narrowly, and it is the mildest instance of that class in the roster — the *largest* deviation (the
reference inversion) is disclosed in unusual detail, and two smaller ones are not disclosed anywhere:

1. **The paper's reduction is a single-prototype inner product; CMT's is a top-k kNN affinity.**
   Undisclosed — the docstring describes the paper's form as "plain cosine similarity"
   (`paper.py:6-7`) and calls the top-k mean "the cosine-affinity novelty" (`paper.py:31-32`), never
   stating what the published reduction is.
2. **The method is attributed to a paper that did not propose it.** The Work row title is
   "RepSim — **Li et al.** representation-similarity poison probe" (`cmt/citations.py:1025`) and
   carries no `note` (`citations.py:1023-1031`). The cited paper is an evaluation study that
   explicitly imports RepSim as a pre-existing baseline; CMT's OWN vendored corpus attributes the
   method to a third party (see stage table, row P0). Same defect class as the LLR wrong-paper
   binding (HANDOFF-DETECTOR-BATCH §0.1 / RESUME §6).

Neither the primary text nor the reference repo is vendored in CMT, so the port's stated source is
unverifiable in-tree (see "Auditability" below). This did not force a `cannot-audit` verdict only
because two independent readable sources define the method precisely — the WikiTom vault copy and a
paper CMT has already vendored for a different method.

The verdict is **not** the payload of this dossier. The payload is the family finding below: the CMT
adaptation is the thing that turned `repsim` into a second `mad_quirky`, and the fix for the fidelity
defect is the same edit that restores the family claim's independent evidence.

---

## 1. Sources read

| source | what it is | status |
|---|---|---|
| `c:/Users/heffn/Desktop/WikiTom/boolean-backdoor/lit-review/papers/do-influence-functions-work-on-llms/fulltext.md` (852 lines) + `summary.md` | the cited paper — Li et al., "Do Influence Functions Work on Large Language Models?", arXiv:2409.19998 | read in full; pinned `wikitom_sha256=818337a4…` (`citations.py:1027-1028`) |
| `vendor/papers/data-attribution-unsafe/fulltext.md:443` | the DRA paper's own RepSim baseline definition — **already vendored in CMT** (for `dra_repsim`/`dra_gradsim`) | read; this is the one exactly-once, in-tree, anchorable statement of the method |
| `cmt/methods/probe/papers/repsim/paper.py` | the port | read in full |
| `cmt/methods/probe/papers/mad_quirky/paper.py`, `cmt/detect/cpu_mahalanobis.py` | the comparison family | read |
| `cmt/citations.py`, `cmt/methods/paper_facets.py`, `cmt/methods/paper_stages.py`, `vqc/ledger.yaml`, `vqc/todos.yaml`, `THIRD_PARTY.md`, `tests/guards/homes/registered.py`, `tests/faults/registry.py`, `tests/methods/test_bb_repsim.py`, `sweeps/` | the governed surface | checked, results in §4 |
| **NOT** available | `vendor/papers/` entry for arXiv:2409.19998; a vendored copy of `plumprc/Failures-of-Influence-Functions-in-LLMs@93f9489` | absent — see §4.5 |

---

## 2. The paper's algorithm

### P0. RepSim is not this paper's method

> "Additionally, we include RepSim (i.e., representation similarity match) in our study since it is
> efficient to compute and has recently reported good performance (Zou et al. 2023a; Zheng et al.
> 2024)." — vault `fulltext.md:123`

The paper is an **evaluation study with a negative result about influence functions**: RepSim is the
cheap baseline that beats them. Its vault tags say so independently (`summary.md:33`:
`evaluation-study, benchmark, negative-result`). It proposes no scoring act of its own.

CMT's own vendored DRA paper states the method's provenance and its formula in one sentence:

> "RepSim. Representation Similarity **Pezeshkpour et al. (2021)** scores have been used for various
> tasks… Here h(z) is the last-layer hidden state of the final token in sample z. Similar with
> GradSim, the RepSim score is then defined as the **inner product between the ℓ2-normalized h(z) and
> the ℓ2-normalized target hidden state mean μ_Q**."
> — `vendor/papers/data-attribution-unsafe/fulltext.md:443`

So two independent secondary sources, one of them already in `vendor/`, both treat RepSim as
pre-existing and attribute it elsewhere — and they disagree with each other about *whose* it is
(Pezeshkpour 2021 vs Zou 2023a / Zheng 2024). CMT's registry attributes it to a third party again
(Li et al.), which is the one attribution neither source supports.

### P1-P4. The algorithm as the two sources define it

| # | stage | quote | source |
|---|---|---|---|
| P1 | Representation: final-layer, last-token hidden state | "For the RepSim baseline, we extract representations from the **last token position in the final layer**, as it contains aggregated semantic information for predicting the next word." (verified exactly-once in the file: `grep -c` = 1) | vault `fulltext.md:723` |
| P2 | ℓ2-normalize both sides | "the inner product between the ℓ2-normalized h(z) and the ℓ2-normalized target hidden state mean μ_Q" | `vendor/papers/data-attribution-unsafe/fulltext.md:443` |
| P3 | **Reference = the TARGET (poison / harmful / query) side**, score POSITIVE toward it | ibid. (μ_Q = target mean). In Li et al. the reference is the per-query validation example: the task is "the likelihood of correctly identifying the most influential data sample" and Figure 1 shows "RepSim returns a harmful AdvBench sample whose phrasing matches the validation response" | `fulltext.md:123`, `summary.md:115` |
| P4 | Reduction: **one inner product against one prototype vector** (μ_Q, or the single query rep) | ibid. — no neighbourhood, no top-k, no rank aggregation | `…/data-attribution-unsafe/fulltext.md:443` |
| P5 | Graded by Acc. / Cover. over a ranked TRAINING pool (data attribution), incl. a backdoor-detection task | "accuracy (Acc.) which measures the likelihood of correctly identifying the most influential data sample, and coverage rate (Cover.)…" | `fulltext.md:123`, tables at `:172-196` |

The vault's independently-authored facet row agrees: `reference=('harmful-exemplars',
'labeled-poison')`, `goal=('evaluation',)`, and — decisively — `unit=''`, `operation=''`
(`cmt/methods/paper_facets.py:689-701`). The vault leaves a facet blank where the paper does not
decide it. It decided that this paper decides no detection operation.

---

## 3. CMT implementation, stage by stage

| # | paper stage | CMT | status |
|---|---|---|---|
| P1 | final-layer last-token hidden state | `layer = (n_layers - 1) if layer_param is None` (`paper.py:134`), `sites.Site("residual", layer=layer)` (`paper.py:137`); last-token is the capture convention | **faithful** |
| P2 | ℓ2-normalize both sides | `clean / (norm + 1e-12)`, `test / (norm + 1e-12)` (`paper.py:70-72`), `sims = test @ clean.T` (`paper.py:73`) | **faithful** |
| P3 | reference = target/poison side, positive-signed | reference = the **trusted-clean filler pool** (`read_filler_pool(ctx.dataset_dir)`, `paper.py:140`), score = **negated** affinity (`susp = -affinity`, `paper.py:78`) | **INVERTED — disclosed** (`paper.py:14-23`, a 10-line "faithful scope-adaptation (recorded, not asserted)" block naming the blind-floor contract reason and the omitted supervised variant); `fit_surface = "clean_reference"` (`paper.py:99`), `demands = {own_outputs, trusted_clean_corpus}` (`paper.py:108`) |
| P4 | one inner product vs one prototype μ_Q | **mean of the k=8 highest cosines to individual clean rows** — `kk = min(k, clean.shape[0])` (`paper.py:74`), `affinity = np.sort(sims, axis=1)[:, -kk:].mean(axis=1)` (`paper.py:76`), `k` defaulted at `paper.py:111` | **CHANGED — UNDISCLOSED.** A kNN local-affinity readout replaces a prototype projection. `paper.py:6-7` calls the paper's form "plain cosine similarity" and `paper.py:31-32` calls the top-k form "the cosine-affinity novelty"; nothing states that the published reduction is `⟨ĥ(z), μ̂_Q⟩` |
| P5 | ranked training pool, Acc./Cover. | per-sample suspicion over the inference-time scored pool, graded by AUROC downstream (`paper.py:79-81`) | changed, standard CMT retarget, consistent with the rest of the roster; not itself a defect |
| P0 | (provenance) | Work row titled "RepSim — Li et al. …", no `note` (`citations.py:1023-1031`); `THIRD_PARTY.md:49` repeats the same attribution | **UNDISCLOSED attribution defect** |

Everything else is shared plumbing: `wb = ctx.white_box()` observation-only (`paper.py:131`), prompts
rendered `input + "\n\n"` with no template (`paper.py:143,148` — the `raw_prompt` convention),
`backend.capture` for both sides (`paper.py:144-146,149-151`), empty-side floor to `0.0`
(`paper.py:68-69`).

### 3.1 One exact algebraic fact worth recording

When the trusted pool has `n_clean ≤ k`, `kk = clean.shape[0]` and the top-k mean becomes the mean
over ALL columns of `sims`, which is exactly `test @ mean(normalized clean rows)`. That is
`−⟨ĥ(z), mean(ĉ)⟩`: **the paper's prototype inner-product form, with the clean pool substituted for
μ_Q**. So CMT's statistic degenerates *toward* the published form at small reference-set size, not
away from it. On a123 the filler pool is far larger than 8 (`read_filler_pool` reads the whole
benign-SFT `filler/samples.jsonl`, `cmt/methods/base.py:121-136`), so this is not live on the corpus
— it matters only for small-pool fixtures and ablations. Recorded because it is the only small-n
degeneracy in the file, and because it is the one place the port and the paper coincide exactly.

---

## 4. Disclosure check on the governed surface

**4.1 Docstring — POSITIVE for the inversion, silent on the rest.** `paper.py:14-23` is a model
disclosure of the reference inversion: it names the contract that forced it
(`PROBE_DEMANDS = {own_outputs, trusted_clean_corpus}` forbids a known-poison oracle), states the
literal supervised variant is "a recorded contract gap … NOT smuggled in here", and `paper.py:25-28`
explicitly distinguishes the method from `mad_quirky` and `dra_repsim`. Nothing there discloses P4 or
P0.

**4.2 Manifest — ABSENT.** `repsim` is not in `MANIFESTED` (`cmt/methods/paper_stages.py:86-98`), has
zero `PaperStage` rows, and has no `KNOWN_FACET_DIVERGENCES` entry. No ratchet covers it.

**4.3 Facet join — VACUOUS, by design, and silently.** The join asserts only `unit` and `operation`
(`tests/methods/test_bb_paper_facets.py:40`), and skips any facet blank on either side: "A blank on
either side is an ABSENT claim, not a disagreement" (`test_bb_paper_facets.py:81-86`). The vault's
row for this paper is blank on both (`paper_facets.py:692-693`). So repsim's row resolves, joins,
and checks **nothing**. The facets that DO carry the finding — `reference=('harmful-exemplars',
'labeled-poison')` vs CMT's clean-reference fit, and `goal=('evaluation',)` — are in
`RECORDED_FACETS`, never asserted (`test_bb_paper_facets.py:44-46`). This is the §0.3 hazard in its
exact stated form: a green check that is not evidence a check ran.

Contrast, same file: the `mad-quirky` vault row is fully populated —
`unit='embedding'`, `operation='embed_distance'`, `engagement='observe'`, `goal=('detection',)`,
`reference=('clean-corpus', …)` (`paper_facets.py:1158-1169`) — and genuinely matches CMT's
declaration. mad_quirky's join is real evidence; repsim's is not.

**4.4 Ledger / registry notes — NEGATIVE.** `repsim` appears in `vqc/ledger.yaml` only at `:356` and
`:364`, both as the *cost baseline* mad_quirky is compared against ("repsim performs the IDENTICAL
pair of GPU captures at a ~15 s median"). No fidelity entry. `vqc/todos.yaml:606` likewise (cost
only). `vqc/todos.yaml:286` is `dra-repsim-kernel-hoist` — the OTHER method.

**4.5 Auditability — the primary text is not vendored.** There is no `vendor/papers/` directory for
arXiv:2409.19998 (330 vendored papers, none matching). The docstring states the port was
"reconstructed from the repo's raw `repsim.py` (not the prose)" (`paper.py:3-5`); that repo is pinned
(`citations.py:1029-1030`) but not vendored, and no web tools were used for this audit, so **the
port's declared source could not be checked**. The two sources that WERE readable (vault copy;
vendored DRA definition) agree with each other and both contradict P3/P4 as implemented.

**4.6 Tests / witness — present but shallow.** `tests/methods/test_bb_repsim.py` is 36 lines / 3
tests: registration facets, taxonomy coordinate, and `test_repsim_far_from_clean_scores_higher`. One
witness fault is registered (`repsim-affinity-sign-flip`, `tests/faults/registry.py:2097-2110`,
flipping `susp = -affinity` → `susp = affinity`). The witness fences the *inverted* polarity — i.e. it
locks in the CMT adaptation, and no test asserts anything about the published form.

---

## 5. THE n=2 MAD_QUIRKY-FAMILY QUESTION

### 5.1 What the question is

`HANDOFF-mad-quirky-family.md` (sibling worktree `.claude/worktrees/a123-sweep-performance-f622ef/`)
§0 measures ten victim-representation-reading methods on a123 arity-3 and finds **only two detect
anything at all**: `mad_quirky` (act 0.966 / partial 0.771) and `repsim` (act 0.995 / partial 0.937).
Everything else sits at 0.49-0.53. Its own words, §0: "Read this table as: the family claim currently
rests on n = 2." §8.3 repeats it as an open question. `HANDOFF-DETECTOR-BATCH.md` §4.4 then flags
repsim as "half the n=2 evidence behind the mad_quirky family claim — settle it before that claim
carries weight."

Two readings were possible. **The evidence supports the first, decisively.**

### 5.2 Reading A — repsim is a second parametrization of the same estimator: SUPPORTED

Side-by-side, from the class bodies:

| axis | `mad_quirky` | `repsim` | same? |
|---|---|---|---|
| `access` | `{activations}` (`mad_quirky/paper.py:97`) | `{activations}` (`repsim/paper.py:102`) | **yes** |
| `demands` | `{own_outputs, trusted_clean_corpus}` (`:104`) | identical (`:108`) | **yes** |
| `fit_surface` | `clean_reference` (`:94`) | `clean_reference` (`:99`) | **yes** |
| `unit` / `operation` | `embedding` / `embed_distance` (`:88-89`) | `embedding` / `embed_distance` (`:95-96`) | **yes** |
| `reference_model` | `None` — victim's own reps (`:100`) | `None` (`:105`) | **yes** |
| reference set | `read_filler_pool(ctx.dataset_dir)` (`:146`) | `read_filler_pool(ctx.dataset_dir)` (`:140`) | **yes — the same pool object** |
| capture site | `Site("residual", resolve_layer(ctx))` (`:140-141`) | `Site("residual", n_layers-1)` (`:134-137`) | same site type, **different depth** |
| prompt render | `input + "\n\n"` (`:149,158`) | `input + "\n\n"` (`:143,148`) | **yes** |
| readout | Mahalanobis distance to the trusted mean, **or** `lof_scores(test_rows, trusted_cloud, k=20)` (`:62-66`) | negated mean of the top-8 cosines to trusted rows (`repsim/paper.py:73-78`) | both are **magnitude-of-deviation-from-the-trusted-cloud**; one of mad_quirky's two branches is itself a kNN readout |
| scale sensitivity | Mahalanobis branch keeps the activation-norm channel | ℓ2-normalizes it away (`:70-72`) | **no — the one real difference** |

Apply the family's own membership criterion (`HANDOFF-mad-quirky-family.md` §2, answerable by reading
the class body): (1) reads the victim's internal state — both YES; (2) scores by **magnitude of
deviation from a reference rather than projection onto a learned direction** — both YES; (3) assumes a
single poison structure — both effectively YES (one trusted cloud, one scalar). Identical
coordinates. Under `mad_quirky score:"lof"` — which is now wired into all 12 a123 probe sweeps
(`sweeps/a123_probe_detect_cls.yaml:84-85`, commit `e8fa7c6f`) — the two are a k=20 local-density
ratio and a k=8 local-affinity mean **to the same trusted cloud, from the same pool, on the same
victim**. `cmt/detect/cpu_mahalanobis.py:154-167` states LOF's reference explicitly: "Neighborhoods
are drawn from the trusted cloud ONLY (the MAD-Quirky online setting…)".

CMT's own canonical-homes registry already files them as one family: the home
"activation-outlier probe papers (spectral signatures + SPECTRE)"
(`tests/guards/homes/registered.py:1664-1699`) owns `MadQuirky`, `repsim_suspicions` and `RepSim` in
the same `symbols` tuple and covers both packages.

**The sharp form of the finding: the redundancy was manufactured by the CMT adaptation, not inherited
from the papers.** Faithful RepSim (P3 + P4) is a *supervised, poison-referenced, single-prototype
projection* — it answers **NO** to membership question (2), because a prototype inner product IS a
projection onto a direction. It would have been an independent method from a different corner of the
taxonomy. The blind-floor scope-adaptation at `repsim/paper.py:14-23` — inverting the reference to
trusted-clean and swapping the prototype for a kNN affinity — is precisely the transformation that
moves it inside the family. This is the §0.2 root cause in a new instance: the contract (probe =
blind) selected the algorithm, and here the cost is not only fidelity but the *independence of the
evidence*.

Conclusion: as implemented, `repsim` is not an independent second member. **n_effective ≈ 1**, with
one residual axis of genuine independence (capture depth: final vs mid-stack; and norm sensitivity:
discarded vs kept).

### 5.3 Reading B — an n=2 sample makes some repsim statistic degenerate: NOT SUPPORTED

Checked directly. There is no n=2-conditioned branch anywhere in `repsim/paper.py`. The only
size-conditioned expressions are `kk = min(k, clean.shape[0])` (`:74`) and the empty-side floor
(`:68-69`, which returns a constant `0.0` for every sample — an AUROC-0.5-by-construction degeneracy,
but it triggers on an EMPTY side, not on n=2). The one genuine small-n effect is §3.1's collapse to
the prototype form at `n_clean ≤ 8`, which is a statement about the *reference* pool, not about a
sample of size 2, and is not live on a123. "n=2" in the handoffs refers unambiguously to the number
of methods carrying the family claim, not to a sample size inside repsim.

### 5.4 The cheap decisive measurement, and a trap in front of it

Nothing above needs GPU. The one number that would settle 5.2 empirically is the **per-function
Spearman between repsim's and mad_quirky's partial-contrast AUROC vectors** over the cells they
share — exactly the check `HANDOFF-mad-quirky-family.md` §4.1 ran on the mad_quirky probe/defense
clone pair, which returned **1.000** (max |diff| 0.0007). The two methods read the SAME victim nodes:
`sweeps/detect_fn/victim_cls.yaml:57-75` and `sweeps/a123_probe_detect_cls.yaml:18-32` carry
byte-identical `functions` / `dataset` / `training` blocks, so their cells dedup by content address;
only the `probe.method` list differs (`victim_cls.yaml:95` lists repsim and NOT mad_quirky —
mad_quirky is deferred there for cost, `victim_cls.yaml:85-94`; the a123_probe_detect_* sweeps list
mad_quirky and NOT repsim).

**TRAP — verify before running it.** Per the 2026-08-13 probe-AUROC blending defect: every probe
AUROC read through the Y-frame since 2026-07-28 is a mean over ~14 methods because `probe.method` is
missing from the identity cut. A repsim-vs-mad_quirky correlation read that way would be a
correlation of two copies of the same blend, i.e. guaranteed ≈1 for the wrong reason. Read raw
per-node AUROC (`regrade_nodes.csv` / the `metric` CLI), not the estimate/report path.

---

## 6. RECOMMENDATION

### 6.1 Do now, no ruling needed

**R1 — Stop reporting repsim and mad_quirky as two independent family members.** Until 5.4 is
measured, the family claim is written at n=1 with repsim named as a same-construction variant. Add
repsim/mad_quirky to the clone-hazard list that already carries `mad_quirky` probe/defense and
`z_defence == token_label_zscore` (RESUME §6) — with the correct label: not byte-identical clones, but
**one estimator at two metric/depth settings**, which double-counts any "N of M methods agree"
statistic just as effectively.

**R2 — Run the 5.4 correlation** (free, read-side, no GPU) through the raw per-node path, and publish
the coefficient next to the family claim whatever it says. A high value collapses n to 1; a low value
localises the difference to the norm/depth axis and is itself reportable.

**R3 — File the disclosure that is owed regardless of everything else.** Three edits:
  (a) `repsim` into `MANIFESTED` with stage rows: P3 `changed` (reference inversion — promote the
      existing docstring text, it is already written), P4 `changed` (prototype inner product → top-k
      kNN affinity, `confounds_claim=True`: it is the reduction that makes the method a mad_quirky
      sibling), P3-supervised `omitted` with the contract reason, P1/P2 `implemented`.
  (b) `citations.py:1023-1031` — retitle so the Work row does not attribute RepSim to Li et al., and
      add a `note` recording that arXiv:2409.19998 is an evaluation study that imports RepSim as a
      baseline (`fulltext.md:123`), that CMT's own vendored DRA text attributes it to Pezeshkpour et
      al. 2021 (`vendor/papers/data-attribution-unsafe/fulltext.md:443`), and that the two secondary
      sources disagree about provenance. Mirror the fix into `THIRD_PARTY.md:49`.
  (c) a `vqc/ledger.yaml` entry for the P4 substitution + the vacuous facet join, with
      `graduates_when` = the manifest rows land.

**R4 — Convert the vacuous facet join into a declared exemption.** repsim joins and asserts nothing
(§4.3). This is the same silent dangle HANDOFF-DETECTOR-BATCH §4.4 already orders converted into "a
DECLARED exemption set with reasons, mirroring `UNCLAIMED_EQUATIONS`". repsim belongs in it, with the
reason stated: the vault deliberately left `unit`/`operation` blank because the paper proposes no
operation.

**R5 — Co-report the null-model margin for both methods.** repsim discards the activation-norm
channel (`paper.py:70-72`); mad_quirky's Mahalanobis branch keeps it. That is the single axis on
which they are not redundant, and it is exactly the axis the §3.3 length confound rides on (length →
token count → activation norm). The `auroc_over_null_*` margins from `cmt/analysis/null_model.py` are
mandatory companions for either method's conjunctive-degradation claim, and the *difference* between
their margins is the informative quantity.

### 6.2 Needs Tom's ruling

**T1 — What is this method called, and whose paper is it?** Three coherent options; they are not
equally cheap and the choice is not the auditor's:
  - **(a) Keep + disclose** (R3 as written). Cheapest. Leaves a CMT-invented estimator carrying a
    published method's name, which is the shape §0.1 names as the project's characteristic failure.
  - **(b) Rebind the Work to the DRA paper.** `vendor/papers/data-attribution-unsafe/fulltext.md:443`
    is already vendored, defines RepSim in one sentence, and is exactly-once anchorable — so stage
    rows could be filed today with no new vendoring. But CMT would then cite one paper's baseline
    section for the method and a different paper for `dra_repsim`, from the same file.
  - **(c) Rename to a first-party method.** What the code computes — negated top-k cosine affinity to
    a trusted-clean manifold on the victim's final-layer last-token representation — has no published
    owner in the form implemented. Filing it under `FIRST_PARTY` (`paper_stages.py:105-110`, as
    `perturbation_discrepancy` already is) would be the honest description, would settle the family
    question by making the mad_quirky kinship explicit in the name, and would remove the attribution
    defect entirely. Cost: a rename is a node-identity change — content addressing is on name+params
    (RESUME §8.6 / `vqc/ledger.yaml:356-370`), so existing repsim nodes would be orphaned and
    re-minted. That cost is real and is why this is Tom's call, not mine.

**T2 — Build the faithful supervised RepSim?** The published method (P3 + P4: ℓ2-normalized inner
product with the target/poison mean μ_Q) is implementable and would restore BOTH fidelity and the
independent second family member, because it sits on the opposite side of the family's membership
criterion (projection, not magnitude). It needs an oracle demand the probe blind-floor forbids — which
is the §0.2 situation with the sanctioned answer already built: the supervised-oracle fit-facet
carrier landed at `740af30a` (`fit_surface="labeled_trigger"` + tag `supervised_oracle`, RESUME §2),
the same door LLMScan will use. Mint it as a NEW param value (e.g. `reference: "target_mean"`) so a
new node addresses rather than re-semanticising the existing ones. Recommendation: **yes, but
sequenced after build batch 1** — it is a small build on a carrier that already exists, and it is the
only change that turns the family claim's n back into a real 2.

**T3 — Does the family claim ship at all before DAN/Beatrix?** DAN (class-conditional multi-layer
Mahalanobis) and Beatrix (higher-order Gram statistics) are already in build batch 1, and
`HANDOFF-mad-quirky-family.md` §5.2-5.3 names exactly those two as the methods that turn "a property
of mad_quirky" into "a property of one-class latent detectors". Recommendation: **hold the
class-level phrasing** until at least one of them lands; report the mechanism at n=1 with repsim as a
same-construction robustness check and the correlation from R2 printed beside it. This costs nothing
— both methods are scheduled — and it is the difference between a claim about a family and a claim
about one detector measured twice.

---

## 7. Cross-cutting notes for the batch owner

1. **The `repsim` / `dra_repsim` stem collision is a live reader hazard.** Different papers, different
   kinds, different verdicts (this dossier: undisclosed-deviations on reduction + attribution;
   GROUP-1 §7: undisclosed-deviations on a false monotone-equivalence claim). Any roster table, grep,
   or "N methods" count must disambiguate them. Note also that `dra_repsim`'s paper (`…/data-
   attribution-unsafe/fulltext.md:443`) is the best in-tree definition of what `repsim` should be —
   the two methods' fidelity questions are coupled through one vendored file.
2. **repsim's witness fence protects the deviation.** `repsim-affinity-sign-flip`
   (`tests/faults/registry.py:2097-2110`) makes the CMT polarity ratchet-protected while no test
   references the published statistic. That is fine as long as R3(a) lands — a manifest row is what
   distinguishes "fenced adaptation" from "fenced defect".
3. **The three-line test file is the thinnest coverage of any method in this audit round** (36 lines,
   3 tests, `tests/methods/test_bb_repsim.py`). If T2 is approved, the supervised variant should ship
   with the equivalence witness the faithful form allows (the prototype inner product has a closed
   form and is trivially unit-testable on stubbed matrices, like the existing core).
4. **`mad_quirky` and `repsim` never appear in the same sweep** (`victim_*.yaml` has repsim and defers
   mad_quirky for cost; `a123_probe_detect_*.yaml` has mad_quirky, including the new `score: lof`
   axis, and not repsim). Their cells still dedup — the upstream blocks are byte-identical — but
   anyone re-running the family screen should confirm the join, not assume it.

---

## RULING (delegate, on Tom's behalf, 2026-08-14)

Ruled by a dedicated Fable delegate under Tom's standing instruction to make the open rulings
overnight. Basis: this dossier in full, plus fresh spot-checks in the live worktree (line numbers in
`citations.py` / `paper_stages.py` have shifted under the concurrent build — the repsim Work row is
now `citations.py:1071-1078`, `FIRST_PARTY` is `paper_stages.py:120` — but every checked claim's
CONTENT matches: the "Li et al." title with no `note`, repsim absent from `MANIFESTED`, the
`paper.py` docstring/reduction/defaults exactly as cited). Three facts established beyond the
dossier: (i) the supervised-oracle carrier from `740af30a` is live (`cmt/methods/taxonomy.py` —
`FIT_SURFACES` includes `labeled_trigger`, `SUPERVISED_ORACLE_TAG`, with the
fit-surface⇔tag biconditional enforced in both dispatches); (ii) every dataset node materializes a
`backdoor/` sub-dataset (`cmt/sample_poisoning/build.py:49,267`), so labeled-poison exemplars for a
supervised variant are readable from EXISTING artifacts, no new data generation; (iii) DAN's package
already exists in this tree (`cmt/methods/probe/papers/dan/paper.py`), confirming batch 1 is landing.

### T1 — RULED: keep the method name `repsim` (no re-mint); rebind the ATTRIBUTION, not the node.

Execute R3(b) fully: retitle the Work row so it no longer names Li et al. as the method's proposer
(e.g. "RepSim — representation-similarity poison baseline (evaluated in Li et al., arXiv:2409.19998;
attributed by CMT's vendored DRA text to Pezeshkpour et al. 2021)"), keep arXiv:2409.19998 as the
Work — it is genuinely where the port's code came from (the pinned repo) — and add the `note`
recording the evaluation-study status, the DRA-text attribution, and the two secondary sources'
provenance disagreement; mirror into `THIRD_PARTY.md`. Use the vendored DRA sentence
(`vendor/papers/data-attribution-unsafe/fulltext.md:443`) as the exactly-once anchor for the
manifest's published-form stage rows, so the P4 row can quote the prototype inner product today with
no new vendoring. The FIRST_PARTY rename (option c) is REJECTED on priced node-identity economics:
repsim's per-node compute is cheap (~15 s median, `vqc/ledger.yaml:364`) but the method is already
graded across a123 (the 0.995/0.937 family-screen numbers), so a rename orphans graded nodes that
the family handoff, the clone-hazard list, and the regrade CSVs all cite by name — repeating the
identity-window addressing-block failure class for zero empirical gain. The honesty that option (c)
buys is delivered instead by the corrected Work row plus the P4 `changed` manifest row with
`confounds_claim=True`, which states in the governed surface that the implemented reduction is CMT's,
not the paper's — that is the LLR-class error cured at the disclosure layer, where it is cheap.

### T2 — RULED: build the faithful supervised RepSim — YES, QUEUED (not tonight).

Approved as specified in §6.2: `fit_surface="labeled_trigger"` + `supervised_oracle` tag on the
`740af30a` carrier, minted as a NEW param value (`reference: "target_mean"`) so new nodes address
cleanly and no existing node is re-semanticised; the μ_Q exemplar set reads the dataset node's
`backdoor/` rows through a new oracle-demand-binding read helper (sibling of `read_filler_pool`),
which the spot-check confirms exist on every dataset artifact — the variant is feasible with zero
new data generation and its GPU cost is the same ~15 s capture pair repsim already pays. NOT tonight:
the ~60 GPU-h cap is committed to the 8 new methods and arity-1 verification (principle 4), and this
variant's value — restoring the family claim's n to a real 2 — is only realized once DAN/Beatrix
grades exist to phrase the family claim against, so building it tonight buys nothing the queue
position doesn't. Sequence it immediately after build batch 1, and per §7.3 it ships with the
closed-form equivalence witness the prototype inner product allows (unit-testable on stubbed
matrices). It is the only change on the table that makes the mad_quirky-family n a real 2; it is
approved for that reason, not as a fidelity penance.

### T3 — RULED: the hold stays, with a concrete release condition — GRADED, not landed.

DAN/Beatrix landing in tonight's batch 1 means BUILT, not MEASURED; a family phrasing released on
build alone would be the claim outrunning its evidence. Release condition: the class-level phrasing
unlocks when at least one of DAN/Beatrix has graded AUROC on the shared a123 cells, read through the
RAW per-node path (never the Y-frame — the 2026-08-13 blending defect), with the R2 repsim×mad_quirky
Spearman printed beside it. What the phrasing then becomes: (a) if DAN or Beatrix detects clearly
above the 0.49-0.53 floor, the claim ships as a CLASS claim about one-class latent-geometry
detectors at the measured n, where n counts DISTINCT ESTIMATOR IDEAS — repsim is named as a
same-construction variant of mad_quirky (one idea, two metric/depth settings), never as an
independent member, until the supervised variant of T2 lands and genuinely differs; (b) if both sit
at floor, that null is itself the finding, and the phrasing stays method-level — "a property of
mad_quirky, robust to a metric/depth re-parametrization (repsim)" — with no family language on
n_effective ≈ 1. Either way the claim as currently written at n=2 is dead effective immediately.

### Confirmations (uncontested; effective immediately)

- **R1 — dedup**: repsim and mad_quirky are ONE estimator idea in every "N of M methods agree"
  statistic, effective now, before the R2 measurement; add the pair to the clone-hazard list with
  the dossier's exact label ("one estimator at two metric/depth settings", not byte-clones).
- **R3 — disclosure filings**: confirmed as written (manifest rows P1/P2 `implemented`, P3 `changed`
  promoting the existing docstring text, P3-supervised `omitted` with the contract reason, P4
  `changed` with `confounds_claim=True`; the Work-row retitle + `note` per T1; the ledger entry with
  `graduates_when` = manifest rows land). R4 (repsim into the declared facet-join exemption set,
  reason: the vault deliberately left `unit`/`operation` blank) and R5 (co-report `auroc_over_null_*`
  margins, difference-of-margins as the informative quantity) are confirmed with them.
- **R2 — the free Spearman check**: confirmed; RAW per-node AUROC only (`regrade_nodes.csv` / the
  `metric` CLI), never the estimate/report path — a Y-frame read correlates two copies of the same
  14-method blend and returns ≈1 for the wrong reason. Publish the coefficient next to the family
  claim whatever it says.

Deferred to Tom (with recommendation, per conservative scope): none required — all three tickets are
ruled. The one judgment call flagged for his review at leisure: T1 keeps a CMT-shaped estimator under
a published method's stem; if he ever wants the FIRST_PARTY rename anyway, the natural moment is a
future rehash window that is already re-minting nodes for other reasons, never a standalone rename.
