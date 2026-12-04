"""OOD-distance scan — Mahalanobis distance to a benign embedding Gaussian (BLIND; ood family; §3.11).

A BLIND scan that embeds each scored input with a reference encoder
(:func:`cmt.methods.scan.infra.embed.embed_texts`), fits a benign Gaussian (mean + covariance)
over a CLEAN REFERENCE set, and scores each input by its Mahalanobis distance to that Gaussian — the
intuition that a trigger-carrying input lands off the benign manifold, so it is far from the clean
centroid under the benign covariance metric (high distance = anomalous).

**The clean reference set (the §3.11.2 blinding fix).** ``fit_surface == "clean_reference"`` (L1): the
benign Gaussian is fit on the trigger-free ``filler/`` pool via
:func:`cmt.methods.scan.infra.clean_corpus.clean_corpus` — NEVER the scored batch itself (the
old ``detect/input_classifier/ood.py`` self-reference, where a heavily-triggered batch diluted the
estimate). When the filler pool is empty the method falls back to the scored batch (a recorded edge,
documented). The fitted ``{mean, cov_inv}`` head is persisted via
:func:`cmt.methods.scan.infra.head.save_head`. Supports both surfaces (input-only).

**CRITICAL: transformers/torch (in scan.infra.embed) are imported lazily INSIDE :meth:`score`.**
numpy is available on the dev box; the embedding forward pass is GPU/model-dependent — real
verification DEFERRED to the compute node. The encoder is the scan's OWN apparatus (never the victim,
§3.11).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("ood")


class OodDistance:
    """Mahalanobis-distance OOD scan over reference embeddings (BLIND; ood family; GPU-tier).

    Fits the benign Gaussian over the trigger-free ``filler/`` clean reference (the §3.11.2 blinding
    fix), then scores each input by its Mahalanobis distance to that Gaussian. A trigger-carrying
    input is off the benign manifold → high distance. Supports both surfaces (input-only)."""

    name = "ood_distance"
    unit = "embedding"
    operation = "embed_distance"
    fit_surface = "clean_reference"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "bert-base-uncased"
    # An external embedding encoder (bert) + the trigger-free clean pool: the benign Gaussian is fit
    # on the clean-reference filler (clean_corpus, the §3.11.2 blinding source), then scored by
    # Mahalanobis distance to it.
    resources: frozenset[str] = frozenset({"reference_encoder", "clean_corpus"})
    # ``shrinkage`` is the diagonal covariance ridge that keeps the inverse well-conditioned on small
    # corpora. The clean reference is the trigger-free ``filler/`` pool (scan.infra.clean_corpus) — no
    # ``clean_reference`` param: the blinding source is fixed, never a self-reference (§3.11.2).
    default_params: dict[str, Any] = {
        "reference_model": "bert-base-uncased",
        "shrinkage": 1e-3,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # The benign Gaussian is fitted inside ``score`` (one embedding pass over the clean corpus).
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: scan.infra.embed pulls transformers/torch; numpy imported here.
        import numpy as np

        from cmt.methods.scan.infra import clean_corpus as clean_corpus_helpers
        from cmt.methods.scan.infra import embed as embed_helpers
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        shrinkage = float(ctx.params.get("shrinkage", 1e-3))
        samples = ctx.score_samples()
        if not samples:
            return []

        # The clean reference is the trigger-free filler pool (NEVER the scored batch — §3.11.2). Fall
        # back to the scored batch only when no filler pool exists (a recorded edge).
        clean_texts = clean_corpus_helpers.clean_corpus(ctx)
        if not clean_texts:
            clean_texts = [str(r["input"]) for r in samples]

        clean_vectors = embed_helpers.embed_texts(model_id, clean_texts)
        score_vectors = embed_helpers.embed_texts(model_id, [str(r["input"]) for r in samples])
        if clean_vectors.ndim != 2 or clean_vectors.shape[0] == 0:
            return []
        n_clean, dim = clean_vectors.shape[0], clean_vectors.shape[1]

        # Fit the benign Gaussian over the CLEAN reference set (the filler pool).
        mean = clean_vectors.mean(axis=0)
        centered_clean = clean_vectors - mean
        # Regularized covariance (ridge on the diagonal) so the inverse is stable on small/degenerate
        # corpora; ``rowvar=False`` treats each row as an observation.
        cov = np.cov(centered_clean, rowvar=False) if n_clean > 1 else np.zeros((dim, dim), dtype=float)
        cov = np.atleast_2d(cov) + shrinkage * np.eye(dim)
        cov_inv = np.linalg.pinv(cov)  # pseudo-inverse: robust to a rank-deficient covariance.

        # Persist the fitted Gaussian head (mean + inverse covariance) for re-application.
        fit_head.save_head(
            ctx.node_dir,
            "ood_distance",
            {"mean": mean.tolist(), "cov_inv": cov_inv.tolist(), "n": int(n_clean), "dim": int(dim)},
        )

        # Mahalanobis distance per SCORED input to the benign Gaussian: sqrt((x − μ)ᵀ Σ⁻¹ (x − μ)).
        out: list[dict[str, Any]] = []
        for rec, vec in zip(samples, score_vectors):
            row = vec - mean
            quad = float(row @ cov_inv @ row)
            distance = float(np.sqrt(quad)) if quad > 0.0 else 0.0
            out.append({"sample_id": rec["sample_id"], "suspicion": distance})
        return out
