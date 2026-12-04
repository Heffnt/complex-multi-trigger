"""CLIP-LOF — local-outlier-factor embedding scan (BLIND; embedding family; GPU-tier).

A BLIND, train-surface scan that embeds inputs with a reference encoder
(:func:`cmt.methods.scan.infra.embed.embed_texts`) and scores each scored sample with a lazy sklearn
``LocalOutlierFactor`` — the kNN local-density outlier score (a sample in a sparse neighborhood is an
outlier). Suspicion = the negated LOF (higher = more isolated). The fitted LOF is persisted via
:func:`cmt.methods.scan.infra.head.save_head`.

**The clean reference set (the §3.11.2 blinding fix).** ``fit_surface == "clean_reference"`` (the L1
tier): the benign local-density model is fit on the trigger-free ``filler/`` pool via
:func:`cmt.methods.scan.infra.clean_corpus.clean_corpus` — NEVER the scored batch itself. The LOF is
fitted in ``novelty=True`` mode on the clean filler embeddings, then each scored input is judged
against that clean manifold with ``lof.score_samples(...)``. This closes the poison-cluster-masking
hole a transductive self-fit carries (a group of poisoned samples sharing a trigger sits in a mutually
dense neighborhood → LOF ≈ 1 → unflagged): against the clean manifold a trigger-carrying input is
off-manifold → low local density → flagged. When the filler pool is empty the method falls back to
the scored batch (a recorded edge, the transductive LOF the paper defines). **Train-only**.

**MinPts range + per-sample max (Breunig et al.).** The LOF paper recommends computing LOF over a
RANGE of neighborhood sizes ``[n_neighbors_lb, n_neighbors_ub]`` and reporting the MAXIMUM LOF per
object, so the score is not hostage to one arbitrary ``MinPts``. Both bounds are sweep-overridable.

**Naming.** The package label "CLIP-LOF" is RETAINED for continuity, but the reference encoder is the
same mean-pooled ``bert-base-uncased`` used by the sibling ``cube``/``ood`` scans, not CLIP — the LOF
paper (Breunig et al., SIGMOD 2000) is encoder-agnostic, so the embedding space is a CMT adaptation,
not a paper-prescribed apparatus.

**CRITICAL: transformers/torch (in scan.infra.embed) AND sklearn are imported lazily INSIDE
:meth:`score`.** Real verification DEFERRED to the compute node (no torch/sklearn on the dev box). The
encoder is the scan's OWN apparatus (never the victim, §3.11).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("clip-lof")


class LofKnn:
    """Local-outlier-factor (kNN) embedding scan (BLIND; embedding family; GPU-tier). Train-only.

    Fits the benign local-density model on the trigger-free ``filler/`` clean reference (the §3.11.2
    blinding fix, ``novelty=True``), then scores each input by its LOF against that clean manifold over
    a MinPts range with a per-sample max (the Breunig et al. robustness recipe)."""

    name = "lof_knn"
    unit = "embedding"
    operation = "embed_distance"
    fit_surface = "clean_reference"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "bert-base-uncased"
    # An external embedding encoder (bert) + the trigger-free clean pool: the local-density model is
    # fit on the clean-reference filler (clean_corpus, the §3.11.2 blinding source), then each scored
    # input is judged against it with LOF in novelty mode.
    resources: frozenset[str] = frozenset({"reference_encoder", "clean_corpus"})
    # ``n_neighbors_lb``/``n_neighbors_ub`` bound the LOF kNN MinPts range; the paper takes the per-
    # sample MAX LOF over that range (both sweep-overridable). The clean reference is fixed (the
    # ``filler/`` pool, scan.infra.clean_corpus) — no ``clean_reference`` param: never a self-reference.
    default_params: dict[str, Any] = {
        "reference_model": "bert-base-uncased",
        "n_neighbors_lb": 10,
        "n_neighbors_ub": 20,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # The LOF model is fitted inside ``score`` (one embedding pass over the clean corpus).
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: scan.infra.embed pulls transformers/torch; numpy + sklearn imported here.
        import numpy as np
        from sklearn.neighbors import LocalOutlierFactor

        from cmt.methods.scan.infra import clean_corpus as clean_corpus_helpers
        from cmt.methods.scan.infra import embed as embed_helpers
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        samples = ctx.score_samples()
        if not samples:
            return []

        # The fit set is the trigger-free filler pool (NEVER the scored batch — §3.11.2). Fall back to
        # the scored batch only when no filler pool exists (a recorded edge = the transductive LOF the
        # paper defines).
        clean_texts = clean_corpus_helpers.clean_corpus(ctx)
        if not clean_texts:
            clean_texts = [str(r["input"]) for r in samples]

        fit_vectors = embed_helpers.embed_texts(model_id, clean_texts)
        score_vectors = embed_helpers.embed_texts(model_id, [str(r["input"]) for r in samples])
        n_fit = int(fit_vectors.shape[0])

        # LOF needs n_neighbors < n_fit; clamp the MinPts range so a tiny corpus does not raise.
        lb = int(ctx.params.get("n_neighbors_lb", 10))
        ub = int(ctx.params.get("n_neighbors_ub", 20))
        ub = min(ub, max(1, n_fit - 1))
        lb = min(max(1, lb), ub)

        # Per-sample MAX LOF over the MinPts range (Breunig et al.): fit the benign local-density model
        # on the clean manifold in novelty mode, then score each input against it. Higher = more
        # off-manifold = more suspicious.
        per_k: list[list[float]] = []
        for k in range(lb, ub + 1):
            lof = LocalOutlierFactor(n_neighbors=k, novelty=True)
            lof.fit(fit_vectors)
            # score_samples: the shifted opposite LOF (higher = inlier); negate for suspicion.
            per_k.append([float(-s) for s in lof.score_samples(score_vectors).tolist()])
        scores = np.max(np.asarray(per_k, dtype=float), axis=0).tolist()

        fit_head.save_head(
            ctx.node_dir,
            "lof_knn",
            {"scores": scores, "n_neighbors_lb": lb, "n_neighbors_ub": ub, "n_fit": n_fit},
        )
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(s)}
            for rec, s in zip(samples, scores)
        ]
