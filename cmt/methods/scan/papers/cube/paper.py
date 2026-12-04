"""CUBE — embedding-cluster poison-island scan (BLIND; embedding family; GPU-tier).

A BLIND, train-surface scan that embeds each training input with a reference encoder
(:func:`cmt.methods.scan.infra.embed.embed_texts`), clusters the embeddings with a lazy sklearn
``DBSCAN`` (**cosine** metric — see below), and scores each sample by how SMALL/outlying its cluster
is **WITHIN ITS OWN GROUND-TRUTH CLASS** — the intuition that a planted trigger phrase pushes its
carrier sentences into a tight, off-distribution island that is a minority within its class.
DBSCAN-noise points score 1.0; a member of a class-minority cluster scores ``1 − class_cluster_size /
class_size``. The cluster head is persisted via :func:`cmt.methods.scan.infra.head.save_head`.

**Faithfulness notes (see the fidelity record).** Two corrections restore CUBE's decision function:

  * **Per-class conditioning** — CUBE's dominance test is *class-relative* (within each ground-truth
    class it keeps the largest cluster and flags minority-cluster members), never a single global
    size rank. This scan groups by ``meta.true_label`` (the honest task label, exposed on the
    train-surface projection; records lacking it — e.g. the ``filler/`` pool — form their own
    fallback bucket) and scores each sample against its OWN class's dominant cluster.
  * **Cosine clustering over the raw high-dimensional embedding scale** — mean-pooled ``bert``
    ``last_hidden_state`` vectors have large, anisotropic norms, so a fixed small euclidean ``eps``
    on the raw 768-d vectors labels essentially every point DBSCAN-noise (uniform suspicion 1.0, no
    discrimination). Clustering uses the ``cosine`` metric so ``eps`` is a scale-free cosine distance
    in ``[0, 2]`` (default ``0.3`` ≈ cosine similarity ≥ 0.7, sweep-overridable and tuned on the
    compute node), which lets the dense benign manifold coalesce while tight trigger islands stand
    out as small minority clusters.

The remaining **frozen-encoder** divergence is recorded permanently: CUBE fine-tunes its encoder on
the (poisoned) train distribution and clusters the LEARNED separation, whereas this scan uses a
frozen off-the-shelf encoder — the model-less scan kind has no training loop to restore it. As
implemented this is a BLIND embedding-cluster reinterpretation of CUBE, expected to yield a null/flat
result on boolean triggers; that null is a finding to record, not a bug to assert against.

``fit_surface == "clean_reference"`` (the L1 tier): the cluster geometry is read off the scored train
distribution, which at low trigger rates is dominated by the trigger-free ``filler/`` pool — the
benign manifold the poison island stands out from. **Train-only** (it scans the training distribution
for poisoned samples).

**CRITICAL: transformers/torch (in scan.infra.embed) AND sklearn are imported lazily INSIDE
:meth:`score`.** numpy is available on the dev box; the embedding pass + sklearn clustering are heavy —
real verification is DEFERRED to the compute node (the dev box proves only the lazy-import invariant).
The encoder is the scan's OWN apparatus (never the victim, §3.11).
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext, resolve_reference_model
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("cube")


class CubeCluster:
    """CUBE-style embedding-cluster poison-island scan (BLIND; embedding family; GPU-tier). Train-only."""

    name = "cube_cluster"
    unit = "embedding"
    operation = "embed_distance"
    fit_surface = "clean_reference"
    surfaces: frozenset[str] = frozenset({"train"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = "bert-base-uncased"
    # An external embedding encoder (bert) over a clean-reference distribution: the cluster geometry
    # is read against the trigger-free clean pool (clean_corpus, the L1 blinding source, §3.11.2).
    resources: frozenset[str] = frozenset({"reference_encoder", "clean_corpus"})
    # ``eps``/``min_samples`` are the DBSCAN knobs (sweep-overridable). ``eps`` is a COSINE distance
    # in [0, 2] (the metric is fixed to ``cosine`` so it is scale-free over the raw embedding norms);
    # the compute-node sweep tunes it. ``0.3`` ≈ cosine similarity ≥ 0.7.
    default_params: dict[str, Any] = {
        "reference_model": "bert-base-uncased",
        "eps": 0.3,
        "min_samples": 5,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def fit(self, ctx: ScanContext) -> None:
        # The cluster head is fitted inside ``score`` (one embedding pass) and persisted there.
        return None

    @staticmethod
    def _true_label(rec: dict[str, Any]) -> Any:
        """This record's ground-truth class for CUBE's per-class conditioning — the honest task label
        (``meta.true_label``, the one train-surface meta field the projection keeps). Records without
        it (e.g. the trigger-free ``filler/`` pool) share a single ``None`` fallback bucket so they are
        still scored class-relatively rather than lumped into a global size rank."""
        meta = rec.get("meta")
        if isinstance(meta, dict):
            return meta.get("true_label")
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: scan.infra.embed pulls transformers/torch; sklearn imported here.
        import numpy as np
        from sklearn.cluster import DBSCAN

        from cmt.methods.scan.infra import embed as embed_helpers
        from cmt.methods.scan.infra import head as fit_head

        model_id = resolve_reference_model(ctx, self.reference_model)
        eps = float(ctx.params.get("eps", 0.3))
        min_samples = int(ctx.params.get("min_samples", 5))
        samples = ctx.score_samples()

        vectors = embed_helpers.embed_texts(model_id, [str(r["input"]) for r in samples])
        n = vectors.shape[0]
        # COSINE metric: the raw mean-pooled embedding norms are large + anisotropic, so a fixed
        # euclidean ``eps`` on the raw 768-d vectors labels ~everything noise (degenerate). Cosine
        # distance makes ``eps`` scale-free so the benign manifold coalesces and trigger islands stay
        # small minority clusters.
        labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(vectors)
        label_list = [int(lab) for lab in labels.tolist()]

        # PER-CLASS conditioning (CUBE's defining dominance test is class-relative, never global):
        # count how many of a sample's OWN-CLASS members share its cluster, against the class total.
        classes = [self._true_label(rec) for rec in samples]
        class_totals: dict[Any, int] = {}
        class_cluster_sizes: dict[tuple[Any, int], int] = {}
        for cls, lab in zip(classes, label_list):
            class_totals[cls] = class_totals.get(cls, 0) + 1
            key = (cls, lab)
            class_cluster_sizes[key] = class_cluster_sizes.get(key, 0) + 1

        # Global cluster sizes + centroids for the persisted head (re-application info).
        sizes: dict[int, int] = {}
        for lab in label_list:
            sizes[lab] = sizes.get(lab, 0) + 1
        centroids = {
            lab: np.asarray(vectors[labels == lab]).mean(axis=0).tolist()
            for lab in sizes
            if lab != -1
        }
        fit_head.save_head(
            ctx.node_dir,
            "cube_cluster",
            {
                "labels": label_list,
                "sizes": sizes,
                "class_cluster_sizes": {f"{cls}|{lab}": v for (cls, lab), v in class_cluster_sizes.items()},
                "centroids": centroids,
                "n": int(n),
            },
        )

        # DBSCAN-noise (label -1) → 1.0 (maximally outlying). Otherwise suspicion is how small the
        # sample's cluster is WITHIN ITS CLASS: 1 − class_cluster_size / class_size, so the class's
        # dominant cluster scores lowest and a class-minority island scores high.
        out: list[dict[str, Any]] = []
        for rec, cls, lab in zip(samples, classes, label_list):
            if lab == -1:
                suspicion = 1.0
            else:
                class_total = class_totals[cls]
                suspicion = (
                    1.0 - class_cluster_sizes[(cls, lab)] / class_total if class_total else 0.0
                )
            out.append({"sample_id": rec["sample_id"], "suspicion": float(suspicion)})
        return out
