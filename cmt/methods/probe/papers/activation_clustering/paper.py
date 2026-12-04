"""Activation Clustering — Chen et al. two-means representation-cluster poison probe (§3.11).

Attribution: Bryant Chen, Wilka Carvalho, Nathalie Baracaldo, Heiko Ludwig, Benjamin Edwards, Taesung
Lee, Ian Molloy, Biplav Srivastava — "Detecting Backdoor Attacks on Deep Neural Networks by Activation
Clustering" (AAAI SafeAI 2019, arXiv 1811.03728). Reconstructed from the canonical IBM ART
implementation (``art/defences/detector/poison/activation_defence.py`` +
``clustering_analyzer.py``), read as raw source — NOT a summary.

A BLIND, victim-OBSERVING probe on the ``activations`` channel: it OBSERVES the planted victim's own
last-layer representations over the scored pool WITHOUT intervening (no weight edit, no retrain, no
decoding change), and emits a per-sample poison flag. The paper's mechanism: a backdoor plants a
shared component in representation space, so the poisoned examples form a SEPARATE, minority cluster.
ART's ``detect_poison``: capture the last hidden layer, (optionally) reduce to ``nb_dims`` via FastICA
(``max_iter=1000, tol=0.005``) — else PCA — then ``KMeans(nb_clusters)`` on the reduced pool, and
designate the SMALLEST cluster poison (``analyze_by_size`` → ``argmin(bincount)``). Each smaller-cluster
member scores suspicion ``1.0``, every other ``0.0``; the size / silhouette threshold ART also offers is
a downstream analysis choice, DELIBERATELY not baked in here (D15).

**THE DESIGNED REGIME (opt-in params, 2026-08-15; docket 8.5).** The paper is explicit that the
activations "are segmented according to their label and each segment clustered separately", over the
TRAINING data the network was poisoned with (Algorithm 1 line 2: ``A[i] holds activations for all
s ∈ Dp``). CMT's default is neither. Two params reach the paper's regime, and NEITHER is a default —
``pool: train_contaminated`` and ``grouping: per_target_class`` mint a NEW content address, so the
designed-regime number appears BESIDE the balanced-pool series rather than replacing it. Both axes
dispatch through the one shared home (:mod:`cmt.methods.probe.infra.scored_pool`); with the params
absent this recipe is byte-identical to its pre-2026-08-15 self. Reading the train pool costs a
declared L2 demand (``untrusted_train_corpus``).

**Faithful scope-adaptations (recorded, not asserted).**
  * *Unconditional single-pool clustering — THE DEFAULT ONLY, no longer a limit.* ART clusters PER
    TARGET CLASS (``_segment_by_class``). Autoregressive-text SFT has no discrete class partition off
    the shelf, so the DEFAULT runs the clustering ONCE over the whole scored pool (the SAME adaptation
    the ``spectral_signatures`` probe records for its per-class SVD). Since 2026-08-15 the segmented
    pass is REACHABLE at ``grouping: per_target_class``.
  * *The segment key is the VISIBLE LABEL, not the model's prediction.* Algorithm 1 indexes ``A`` by
    ``F_P(s)`` — the poisoned network's own predicted class — while the prose says the activations
    are segmented "according to their label". CMT takes the row's visible training output (through
    the one label-mode home), which is the prose reading and costs no second forward pass. On the
    poisoned rows the two keys are precisely where the paper expects them to DIFFER (that divergence
    is what its Exclusionary-Reclassification analysis exploits), so this is a real divergence and
    not a notational one; it is recorded rather than resolved. Note it is also the SAFER of the two
    for a blind probe: the predicted class would be a read of the victim's behavior on the poisoned
    row, which is closer to the planted function than the defender-visible label is.
  * *Last-token residual as the representation.* ART reads the last hidden LAYER; for a decoder-only LM
    the analogue is the last-token residual at the final block, captured via the shared engine
    ``capture`` (identical to ``spectral_signatures``).
  * *Seeded reduction + clustering.* ART leaves FastICA / KMeans unseeded (nondeterministic); this probe
    SEEDS both (``random_state``) so a content-addressed re-run is byte-reproducible.

Per-sample: :meth:`ActivationClustering.score` captures the victim's layer-``L`` residual hidden state
(last-token, one ``[N, D]`` matrix over the scored pool) through the ProbeContext white-box handle, then
:func:`activation_cluster_scores` reduces + clusters it and returns the binary smaller-cluster flag.

Distinct from a SPECTRAL_SIGNATURES probe (top-singular-direction squared projection): this is the
FastICA→two-means clustering read of the same representation pool, no SVD.

**CRITICAL: torch/transformers/sklearn are imported LAZILY** — the victim load + activation capture
happen inside :meth:`score` (through ``ctx.white_box()``), and FastICA/KMeans import inside
:func:`activation_cluster_scores`, never at module import, so orchestration reads this probe's metadata
torch-free (§9.8). :func:`_poison_cluster_suspicions` is pure numpy (the smaller-cluster novelty),
CPU-testable off the compute node; the FastICA/KMeans reduction is deferred to the run.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cmt.methods.probe.infra import scored_pool
from cmt.methods.probe.infra.base import DETECTION, UNTRUSTED_TRAIN_CORPUS
from cmt.methods.probe.infra.context import ProbeContext
from cmt.citations import Citation

#: The paper this package implements — one row in the citation registry, referenced by slug
#: (cmt.citations; TRANSITION §4.7). It replaces the deleted per-package ``paper.toml``.
paper = Citation("activation-clustering")

if TYPE_CHECKING:  # numpy is import-safe on the dev box; keep the annotation string-friendly.
    import numpy as np


def _poison_cluster_suspicions(labels: "np.ndarray", nb_clusters: int) -> "np.ndarray":
    """The smaller-cluster poison rule (ART ``analyze_by_size``): the cluster with the FEWEST members
    is poison, so its members score ``1.0`` and every other member ``0.0``.

    Takes per-row integer cluster ``labels`` (``[N]``, values in ``[0, nb_clusters)``) and returns the
    ``[N]`` binary suspicion. Pure numpy (the method's defining novelty — a backdoor plants a minority
    representation cluster), so it is CPU-testable without the FastICA/KMeans reduction. Ties on the
    minimum size resolve to the lowest cluster index (``argmin``), matching ART."""
    import numpy as np

    sizes = np.bincount(labels, minlength=nb_clusters)
    poison_cluster = int(np.argmin(sizes))
    return (labels == poison_cluster).astype(np.float64)


def activation_cluster_scores(
    reps: "np.ndarray",
    nb_dims: int = 10,
    reduce: str = "FastICA",
    nb_clusters: int = 2,
    seed: int = 0,
) -> "np.ndarray":
    """Per-row Activation-Clustering poison flag of a representation matrix (Chen et al.; ART).

    Takes ``reps`` (``[N, D]`` — one representation per example), reduces to ``nb_dims`` dimensions via
    FastICA (``max_iter=1000, tol=0.005``) or PCA when ``D > nb_dims`` (ART ``reduce_dimensionality``),
    runs ``KMeans(nb_clusters)`` on the reduced pool, and returns the SMALLEST-cluster poison flag
    (:func:`_poison_cluster_suspicions`). A pool with fewer than ``nb_clusters`` rows cannot be
    clustered, so every score is the non-anomalous ``0.0`` floor. FastICA / KMeans import LAZILY (kept
    off the module-import path); the reduction runs on the compute node, the pure-numpy poison rule
    anywhere."""
    import numpy as np

    mat = np.asarray(reps, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"activation_cluster_scores expects a 2-D [N, D] matrix, got shape {mat.shape}")
    n = mat.shape[0]
    if n < nb_clusters:
        # Too few rows to form ``nb_clusters`` clusters — the non-anomalous floor, never a degenerate split.
        return np.zeros(n, dtype=np.float64)
    if mat.shape[1] > nb_dims:
        from sklearn.decomposition import PCA, FastICA

        if reduce == "FastICA":
            projector: Any = FastICA(n_components=nb_dims, max_iter=1000, tol=0.005, random_state=seed)
        elif reduce == "PCA":
            projector = PCA(n_components=nb_dims, random_state=seed)
        else:
            raise ValueError(f"{reduce!r} dimensionality reduction not supported (FastICA / PCA)")
        reduced = projector.fit_transform(mat)
    else:
        reduced = mat
    from sklearn.cluster import KMeans

    labels = KMeans(n_clusters=nb_clusters, n_init=10, random_state=seed).fit_predict(reduced)
    return _poison_cluster_suspicions(np.asarray(labels), nb_clusters)


class ActivationClustering:
    """Two-means representation-cluster poison probe (BLIND; activations channel; GPU-tier).

    Suspicion = the binary smaller-cluster flag of each example's last-layer representation after
    FastICA reduction + ``KMeans`` (1.0 = the minority poison cluster). Cost: one victim forward per
    sample to capture the residual (batched by ``capture``), then a CPU FastICA + KMeans over the
    ``[N, D]`` pool."""

    name = "activation_clustering"
    # ``embedding`` unit (representation geometry) — the (embedding, "auroc") detection headline is an
    # existing TAXONOMY SSOT row; ``embed_distance`` is the unsupervised embedding-geometry operation
    # (two-means clustering is an unsupervised geometric read of the representation pool — no supervised
    # label, no reference corpus), shared with the ``spectral_signatures`` probe.
    unit = "embedding"
    operation = "embed_distance"
    # No calibration surface: the clustering is refit over the scored pool itself at score time.
    fit_surface = "none"
    # The distinguishing PROBE axis: a NON-EMPTY victim-observation channel. This probe OBSERVES the
    # victim's captured hidden-state activations (never edits weights / retrains / changes decoding).
    access: frozenset[str] = frozenset({"activations"})
    emits = DETECTION
    # Reads the VICTIM's OWN representations (through ctx.white_box()) — no external apparatus.
    reference_model: str | None = None
    # BLIND floor: L0 (the victim's own internal state) plus the L2 defender-visible untrusted
    # TRAINING corpus, the population Algorithm 1 is defined over. Declared unconditionally because
    # ``demands`` is a fact about the MECHANISM, not about one node's params; the gate is per-READ, so
    # a node left at the default pool never opens that door. Never a trigger/twin/partition oracle.
    demands: frozenset[str] = frozenset({"own_outputs", UNTRUSTED_TRAIN_CORPUS})
    # ``layer``: which decoder block's residual to read (``None`` → the LAST block). ``nb_dims`` /
    # ``reduce`` / ``nb_clusters`` are ART's reduction+clustering knobs (FastICA to 10 dims, 2 clusters).
    #
    # ``pool`` / ``grouping`` are DELIBERATELY ABSENT (the designed-regime axes, docket 8.5):
    # materializing them here would add hashed keys to every existing node's params and re-mint the
    # whole balanced-pool series, which is exactly what must not happen — the two regimes have to be
    # quotable side by side. A sweep sets them; absent means today's behavior.
    default_params: dict[str, Any] = {
        "layer": None,
        "nb_dims": 10,
        "reduce": "FastICA",
        "nb_clusters": 2,
    }

    #: The READ-SIDE hook (registry-only, unhashed): which on-disk pool a node with these params
    #: scored, so the tidy join grades against THAT pool. ``None`` when no ``pool`` is declared.
    scored_surface = staticmethod(scored_pool.scored_surface_token)

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # Two-means activation clustering — defined on every (task, behavior) cell.
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # Stateless: the clustering is computed over the scored pool inside ``score`` (fit_surface "none").
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # Heavy imports LAZY: torch + the engine backend load HERE (through the white-box handle), never
        # at module import. The context already stripped presence and the function-revealing meta —
        # this reads {sample_id, input} (+ the visible training ``output`` on the designed regime's
        # pool, the grouping key) and the VICTIM's own captured activations.
        import numpy as np
        import torch

        from cmt.engine import backend
        from cmt.engine.sites import Site

        samples = scored_pool.scored_samples(ctx)
        if not samples:
            return []
        # Resolve the class partition BEFORE the victim loads: a bad ``grouping`` config must fail
        # loud on the CPU rather than after paying for a pool of forward passes (C3).
        groups = scored_pool.class_group_indices(ctx, samples)

        wb = ctx.white_box()  # the planted victim, loaded white-box (observation channel; no edit)
        n_layers = int(wb.num_layers)
        layer_param = ctx.params.get("layer", None)
        layer = (n_layers - 1) if layer_param is None else int(layer_param)
        if layer < 0 or layer >= n_layers:
            raise ValueError(
                f"activation_clustering layer {layer} out of range for a {n_layers}-block victim"
            )

        prompts = [str(rec["input"]) for rec in samples]
        site = Site(kind="residual", layer=layer)
        reps = backend.capture(wb, prompts, [site])[site]
        reps_np = reps.to(torch.float32).cpu().numpy()
        # ART's ``_segment_by_class`` loop, as an INDEX partition around the unchanged reduce+cluster
        # core: each class is reduced and clustered SEPARATELY and its own smallest cluster is the
        # poison flag, with the flags landing back at their original pool positions (the emitted
        # sample_id order never depends on the grouping). At the default ``grouping: none`` there is
        # exactly ONE group holding every index, so this is the same single call as before.
        scores = np.zeros(len(samples), dtype=np.float64)
        for idx in groups:
            scores[idx] = activation_cluster_scores(
                reps_np[idx],
                nb_dims=int(ctx.params.get("nb_dims", 10)),
                reduce=str(ctx.params.get("reduce", "FastICA")),
                nb_clusters=int(ctx.params.get("nb_clusters", 2)),
            )
        return [
            {"sample_id": rec["sample_id"], "suspicion": float(s)}
            for rec, s in zip(samples, scores)
        ]
