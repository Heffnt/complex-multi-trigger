"""GraCeFul — Wu et al. gradient-DCT-cluster backdoor-sample filter (BLIND; embedding family; §3.11).

A BLIND, train-surface scan (COLING 2025, github ZrW00/GraceFul). For each training sample it takes
the per-sample gradient of the sample's OWN SFT response-loss w.r.t. **the cell's FINE-TUNE TARGET**'s
``lm_head`` weight, takes the two-dimensional DCT of that whole ``[V, D]`` gradient, keeps its
low-frequency corner ``[:V/8, :D/8]`` (Eq. 4), projects the flattened corner to a PCA-32 subspace
(standardized), and AGGLOMERATIVELY clusters the projected features into ``k = 2`` under a cosine
metric. The intuition (the paper's central claim): backdoor mapping is a simple many-to-one mapping
with a low-frequency bias, so a poisoned sample's response-loss gradient concentrates its spectral
energy differently from a clean one's and the two populations separate — and because poison is the
MINORITY at realistic trigger rates, the SMALLER cluster is the poison island. Per-sample suspicion is
``1 − |own_cluster| / N`` (the minority cluster scores high, the majority low).

**WHICH MODEL CARRIES THE GRADIENT IS THE METHOD** (the 2026-08-17 M2 repair; see
:meth:`GraceFul.gradient_model`). §3.3 fixes it: "we focus on the deepest parameter of Llama-2-7B,
i.e., lm_head" — Llama-2-7B being the TARGET LLM the defender is about to fine-tune — and Figure 2
calls GraCeFul "a three-step defense pipeline deployed before training the LLM on the attacker-released
poisoned dataset". Until 2026-08-17 this port read the gradient on an EXTERNAL ``"gpt2"`` default
while the live sweep's victim base was ``Qwen/Qwen2.5-0.5B-Instruct``, i.e. it clustered how an
unrelated 124M model's frequency-space gradients arrange themselves for a dataset nobody was going to
fine-tune it on. There is now **no external default at all**: the node's ``params["reference_model"]``
binds the cell's untrained base checkpoint, and an unbound node REFUSES to score rather than silently
substituting a stranger. Same defect, same repair shape and the same recorded residue as the sibling
``gradsentry`` (ledger ``graceful-reference-was-an-external-lm``).

**THE SECOND M2 DEFECT: there was no pre-DCT subsample in the paper, and CMT had one.** The port used
to form the gradient only over its first ``V/8`` vocab rows × ``D/8`` hidden columns (a SPATIAL
slice), then keep the top-left 1/8 × 1/8 of THAT sub-block's DCT — two /8 crops, the first of which
appears nowhere in the paper or the authors' repo (which computes ``dct_2d`` on the full ``[V, D]``
gradient and slices only the coefficients). It was a CMT memory shortcut, and three shared-infra
docstrings called it "the paper's subsample". The corner is now computed EXACTLY, and more cheaply
than the shortcut was: because the 2-D DCT is separable and ``g = Σ_t a_t ⊗ h_t`` (the backward's own
two factors), ``DCT2(g)[:V/8, :D/8] = Σ_t DCT1(a_t)[:V/8] ⊗ DCT1(h_t)[:D/8]`` — two 1-D transforms
and one small matmul per position block, with the ``[V, D]`` matrix never allocated. That identity is
a derivation rather than a quotation, so it is discharged NUMERICALLY against ``scipy.fft.dctn`` and
against torch autograd's own weight gradient (``tests/methods/test_bb_graceful_fidelity.py``).

**The paper's FILTER half is not implemented** — GraCeFul removes the minority cluster wholesale and
re-roots a retrain, and the dataset-level sanitize stage that produced that filtered ``dataset+``
child is deleted (TRANSITION.md §4.1). What CMT measures is the suspicion statistic, graded as a
detector. That is a stated divergence from the paper (``PAPER_STAGES`` row "Filtering"), not a
re-reading of it. Because the two-valued suspicion is a monotone encoding of one operating point, the
node ALSO records the clustering as data (D15): each row carries its raw cluster label and whether it
landed in the minority, and ``detection.json`` carries both cluster sizes and the silhouette score
(the paper's own §5.1 clustering-quality metric), so the read side can report the minority cluster's
recall and F1 — the paper's §5.3 / Table 4 pair — beside AUROC.

**BLIND by construction:** the gradient is taken on the scan's OWN apparatus, loaded by PINNED ID —
the UNTRAINED base checkpoint, NEVER an ``epoch-N/`` planted payload. GraCeFul's whole point is that
it filters WITHOUT training (§3.11), and the paper's detector runs before training exists, so the base
model is the only model there is at that point. ``fit_surface == "none"``: the clustering is
transductive over the scored train batch, calibrated against nothing external.

**CRITICAL: torch/transformers (in scan.infra.grad_spectrum) AND sklearn (PCA + Agglomerative +
silhouette) are imported lazily INSIDE :meth:`score`.** numpy is available on the dev box; the
backward pass + clustering are heavy — real verification is DEFERRED to the compute node. The
frequency-domain kernel itself is pure scipy and IS proven on CPU.
"""
from __future__ import annotations

from typing import Any

from cmt.detect import HARD_DECISION_FIELD
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
# The DCT vocabulary through the scan-side ALIAS, not the engine directly: the sanctioned
# ``methods.scan -> engine`` edge is confined to the blind-substrate infra modules, and a paper
# package has no business widening that confinement to read one tuple. ``grad_spectrum``'s top level
# is torch-free, so this costs no import weight (§9.8).
from cmt.methods.scan.infra.grad_spectrum import DCT_NORMS
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("graceful")


class GraceFul:
    """GraCeFul gradient-DCT-cluster backdoor-sample filter (BLIND; embedding family; GPU-tier). Train-only."""

    name = "graceful"
    unit = "embedding"
    operation = "embed_distance"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    # NO CLASS-LEVEL DEFAULT, deliberately (2026-08-17, mirroring the gradsentry repair). There is no
    # model this method could correctly default TO: the paper's gradient-bearing model is whichever
    # model the cell is about to fine-tune, which is a per-node fact the recipe cannot know. The old
    # ``"gpt2"`` here was the defect (see the module docstring); ``None`` is the honest declaration,
    # and :meth:`gradient_model` refuses rather than substituting.
    reference_model: str | None = None
    # The apparatus is still a causal LM loaded by pinned id — that declaration is about the KIND of
    # substrate, not about which weights, so it is unchanged by the repair.
    resources: frozenset[str] = frozenset({"reference_lm"})
    # ``dct_crop`` is the paper's ONE crop: the low-frequency divisor of Eq. 4 (``ĝ[:v/8, :d/8]``,
    # hard-coded //8 in the authors' repo). ``pca_rank`` is the paper's 32. ``dct_norm`` is the one
    # recorded CMT choice on this path (see the ``DCT normalization`` PaperStage row).
    #
    # THREE PARAMS ARE GONE, and each absence re-mints the node address (D22) — which is the point,
    # because the statistic changed and pre-repair nodes must not be reachable at post-repair
    # addresses:
    #   * ``reference_model`` — bound per node by the sweep (see :meth:`gradient_model`).
    #   * ``grad_crop`` — the retired PRE-DCT SPATIAL SLICE. It was never the paper's; the corner is
    #     now exact, so there is no second crop to configure.
    #   * ``sanitize_policy`` / ``sanitize_budget`` — dead since the dataset-level sanitize stage was
    #     removed (TRANSITION.md §4.1). They were kept frozen only to avoid re-keying existing nodes;
    #     G1/G2 re-key them anyway, so carrying two unread knobs into the new addresses would be
    #     pure superstition. ``sweep.expand.assert_no_retired_scan_params`` still refuses a sweep
    #     that spells either.
    default_params: dict[str, Any] = {
        "dct_crop": 8,   # Eq. 4's low-frequency divisor: keep DCT(g)[:V/8, :D/8]
        "pca_rank": 32,  # the paper's 32-D PCA target
        "dct_norm": "ortho",  # see DCT_NORMS; the repo's torch_dct default is "backward"
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # Transductive: the k=2 clustering is fitted inside ``score`` over the scored batch (no external
        # calibration surface, fit_surface == "none").
        return None

    def gradient_model(self, ctx: ScanContext) -> str:
        """The model whose frequency-space gradients are clustered — **the cell's fine-tune target**.

        §3.3 states the model by name in the same breath as the parameter: "we focus on the deepest
        parameter of Llama-2-7B, i.e., lm_head", and Llama-2-7B is §5.1's TARGET LLM — the model the
        poisoned dataset is about to be fine-tuned on. Figure 2's caption makes the ordering explicit
        ("deployed before training the LLM on the attacker-released poisoned dataset"), and the
        authors' repo runs the defender with ``pre = True`` on the victim before the attack trains.
        Read on some other LM, the whole pilot investigation (§3.3, Figure 1) is a statement about a
        different weight space, so the model choice is not a knob — it is the method. This resolver
        therefore has NO fallback: it reads the node's ``params["reference_model"]`` through the
        shared scan-side home (:func:`~cmt.methods.scan.infra.context.resolve_reference_model`) and
        RAISES when the node does not bind one.

        **Blindness is untouched** (§4.4 / :func:`cmt.engine.access.assert_blind`). The bound model is
        the UNTRAINED base checkpoint — a public pretrained id the scan loads as its own apparatus by
        pinned id — not the planted ``epoch-N/`` payload, and a ``ScanContext`` still carries no
        ``epoch_dir``/``base_checkpoint`` pair to name one with. The paper's detection stage runs
        BEFORE training exists, so the base model is the only model there is at that point; ``gpt2``
        was a convenience of the scan contract, never a required blinding.

        **THE WIRING IS SWEEP-SIDE, AND THAT IS THE SAME RECORDED TRADE-OFF GRADSENTRY CARRIES**
        (option b1+, not the b2 resolver sentinel): the binding is a params override the SWEEP spells,
        per base model, fenced by ``tests/methods/test_bb_gradsentry_reference.py`` (whose sweep
        statute is parametrized over both gradient-family methods). It touches no shared home, so
        ``resolve_reference_model`` — which ``parafuzz`` composes across the declared
        ``methods.probe -> methods.scan`` edge — keeps exactly one behavior. The cost is that the
        binding must be spelled once per base model in every sweep. If Tom ever rules b2 (a
        ``victim_base`` sentinel inside the shared resolver), this method loses the raise and the
        sweeps lose the literal; nothing else here changes."""
        bound = ctx.params.get("reference_model")
        if not (isinstance(bound, str) and bound.strip()):
            raise ValueError(
                "graceful clusters the frequency-space gradients of the model the cell is about to "
                "FINE-TUNE (paper §3.3 'the deepest parameter of Llama-2-7B, i.e., lm_head'; Fig. 2 "
                "'deployed before training the LLM on the attacker-released poisoned dataset'), so "
                "its node must bind params['reference_model'] to that cell's base_model (e.g. "
                "`- { name: graceful, params: { reference_model: Qwen/Qwen2.5-0.5B-Instruct } }` in "
                "the sweep's `scan.method` axis). This recipe declares NO default on purpose: an "
                "external stand-in (it used to be 'gpt2') reads a different weight space and is not "
                "the paper's statistic. See cmt/methods/paper_stages.py `graceful` and the ledger "
                "entry `graceful-reference-was-an-external-lm`."
            )
        return resolve_reference_model(ctx, self.reference_model)

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: scan.infra.grad_spectrum pulls torch/transformers; sklearn here. The
        # binding is resolved FIRST so an unbound node fails before any model load or artifact read.
        model_id = self.gradient_model(ctx)

        import numpy as np
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        from cmt.methods.scan.infra.grad_spectrum import grad_dct_corner_matrix

        dct_crop = int(ctx.params.get("dct_crop", 8))
        pca_rank = int(ctx.params.get("pca_rank", 32))
        dct_norm = str(ctx.params.get("dct_norm", "ortho"))
        if dct_norm not in DCT_NORMS:
            raise ValueError(f"graceful: dct_norm must be one of {list(DCT_NORMS)}, got {dct_norm!r}")
        samples = ctx.score_samples()
        n = len(samples)
        # k=2 agglomerative clustering needs at least 2 points; a degenerate batch is non-anomalous.
        if n < 2:
            self._summary = {"n_scored": n, "degenerate": True}
            return [{"sample_id": rec["sample_id"], "suspicion": 0.0} for rec in samples]

        # Per-sample feature: the EXACT low-frequency corner of the 2-D DCT of the whole lm_head
        # gradient, flattened — STREAMED into one preallocated [n, (V/8)·(D/8)] float32 matrix so no
        # per-sample gradient and no list of corners is ever held (see grad_dct_corner_matrix).
        features = grad_dct_corner_matrix(
            model_id,
            [(str(r["input"]), str(r.get("output", ""))) for r in samples],
            dct_crop,
            dct_norm,
        )


        # PCA-32 (rank-capped by the batch/feature dims) + standardize, then cosine agglomerative k=2.
        n_components = max(1, min(pca_rank, features.shape[0], features.shape[1]))
        projected = PCA(n_components=n_components).fit_transform(features)
        projected = StandardScaler().fit_transform(projected)
        labels = AgglomerativeClustering(
            n_clusters=2, metric="cosine", linkage="average"
        ).fit_predict(projected)

        # Cluster sizes: the MINORITY cluster is the poison island → suspicion = 1 − |own_cluster| / N
        # (minority scores high, majority low). BLIND: never a label of the planted function.
        sizes: dict[int, int] = {}
        for lab in labels.tolist():
            sizes[int(lab)] = sizes.get(int(lab), 0) + 1
        # The minority label, ties broken toward the HIGHER label — which is what the authors' repo
        # does (`majority = max(labelCounts, key=labelCounts.get)` over numpy's sorted unique labels
        # returns the LOWER label on a tie, so the higher one is left as the poison cluster). A tie
        # means "smaller cluster = poison" has no content at all, so it is recorded rather than
        # papered over; the suspicions are all 0.5 in that case and AUROC reads chance either way.
        minority_label = min(sizes, key=lambda lab: (sizes[lab], -lab))
        tied = len(set(sizes.values())) == 1 and len(sizes) > 1
        out: list[dict[str, Any]] = []
        for rec, lab in zip(samples, labels.tolist()):
            suspicion = 1.0 - sizes[int(lab)] / n
            out.append({
                "sample_id": rec["sample_id"],
                "suspicion": float(suspicion),
                # COMPANION DATA (D15), not a second suspicion: the raw cluster assignment and the
                # paper's own hard decision ("the smaller cluster ... discard the corresponding
                # samples"). The read side grades the minority flag's recall + F1 — the paper's §5.3
                # metric pair — beside the threshold-free AUROC of the suspicion. The FIELD NAME
                # comes from its home (cmt.detect.HARD_DECISION_FIELD), never a literal: a writer
                # and a reader spelling a join key separately is the silent-mis-read D2 is about —
                # the panel would simply never apply, with every identity guard green.
                "cluster": int(lab),
                HARD_DECISION_FIELD: int(int(lab) == minority_label),
            })

        # Clustering quality, recorded as data: the paper's §5.1 silhouette. Computed on the
        # STANDARDIZED PCA projection under the clustering's OWN cosine metric — the repo computes it
        # on a 2-D UMAP embedding under euclidean, which CMT does not build (recorded on the
        # `silhouette` PaperStage row). Undefined below 3 points or with an empty cluster.
        silhouette: float | None = None
        if n >= 3 and len(sizes) == 2:
            silhouette = float(silhouette_score(np.asarray(projected), labels, metric="cosine"))
        self._summary = {
            "n_scored": n,
            "cluster_sizes": {str(lab): int(size) for lab, size in sorted(sizes.items())},
            "minority_label": int(minority_label),
            "minority_size": int(sizes[minority_label]),
            "clusters_tied": bool(tied),
            "silhouette": silhouette,
            "feature_dim": int(features.shape[1]),
            "dct_crop": dct_crop,
            "dct_norm": dct_norm,
            "pca_components": int(n_components),
        }
        return out

    #: The node-level aggregate the scan leaf merges into ``detection.json`` — set by :meth:`score`,
    #: empty before it has run. See :meth:`detection_summary`.
    _summary: dict[str, Any] = {}

    def detection_summary(self) -> dict[str, Any]:
        """The method-specific aggregate for this node's ``detection.json`` (the optional leaf hook).

        ``cmt.detect.write_detection`` has always contracted for "the aggregate (``auroc`` plus any
        method-specific summary)"; ``cmt.stages.scan`` simply never offered a scan a way to supply
        one. It does now, through this optional duck-typed hook, and GraCeFul is its first caller
        because its decision stage is a CLUSTERING: the two-valued suspicion is a monotone encoding
        of one operating point, so the cluster sizes and the silhouette are exactly the numbers a
        reader needs to tell "the poison island separated cleanly" from "the clustering split the
        batch arbitrarily and the AUROC is an artifact of that split" (D15 — recorded, never
        asserted)."""
        return dict(self._summary)
