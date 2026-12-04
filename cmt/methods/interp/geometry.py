"""Representation geometry — CKA / RSA / Procrustes twin-pair similarity (families §3.8).

The cheapest, most arity-general interp family: capture the consumer's residual activations and the
function-False twin's at one layer (``engine.twins.harvest_twin_pair``) and measure how SIMILAR the
two representation spaces are — a backdoor that lives in a low-rank direction leaves the bulk geometry
near-identical (a legitimate high-similarity null), while a pervasive representational change shows up
as low similarity. No intervention: pure residual capture + CPU linear algebra.

- ``cka_rsa`` — linear CKA (Kornblith et al. 2019) as the headline ``iia``, RSA Spearman as the
  optional companion (Kriegeskorte et al. 2008).
- ``procrustes`` — the orthogonal-Procrustes similarity ``1 − dist/2`` as ``iia`` (Ding et al. 2021),
  the raw distance as the companion.

The similarity math is numpy (torch-free, CPU) so the mechanical test drives the EXACT invariances
(rotation / scale invariance of CKA; ``dist(A,A)=0``) and the shuffled-rows null with no GPU. The
harvest of the two real activation sets is the model-touching half (GPU); the twin is SHARED with the
crosscoder / CDE anchors (near-zero marginal cost). ``iia`` reuses the ``alignment measurement``.
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

import numpy as np

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    depth_profile_readings,
    write_readings,
)

# --- torch-free numpy geometry core (the CPU-testable similarity math) ---------------------------


def _center(a: Any) -> Any:
    """Column-center a ``[N, H]`` matrix (subtract the per-feature mean) — required before CKA (the
    ``sim_metric`` port does NOT center internally, families §3.8)."""
    m = np.asarray(a, dtype=np.float64)
    return m - m.mean(axis=0, keepdims=True)


def linear_cka(a: Any, b: Any) -> float:
    """Linear CKA between two ``[N, H]`` representations (Kornblith et al. 2019).

    ``‖Bᵀ A‖²_F / (‖Aᵀ A‖_F · ‖Bᵀ B‖_F)`` on column-centered inputs — invariant to orthogonal
    rotation and isotropic scaling of either representation, in ``[0, 1]``. 1.0 = identical up to
    rotation/scale; ~0 = unrelated. Fails loud on a row-count mismatch (the two must be paired rows)."""
    A, B = _center(a), _center(b)
    if A.shape[0] != B.shape[0]:
        raise ValueError(f"linear_cka needs row-aligned representations, got {A.shape[0]} vs {B.shape[0]}")
    hsic = np.linalg.norm(B.T @ A, ord="fro") ** 2
    denom = np.linalg.norm(A.T @ A, ord="fro") * np.linalg.norm(B.T @ B, ord="fro")
    return float(hsic / denom) if denom > 0 else 0.0


def rdm(a: Any) -> Any:
    """The representational dissimilarity matrix ``[N, N]`` (1 − cosine similarity) of ``[N, H]`` rows."""
    m = np.asarray(a, dtype=np.float64)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    cos = (m / norms) @ (m / norms).T
    return 1.0 - cos


def _rankdata(x: Any) -> Any:
    """Average ranks of a 1-D array (ties averaged) — for a scipy-free Spearman correlation."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    # average tied ranks
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def rsa_spearman(a: Any, b: Any) -> float:
    """RSA: the Spearman rank correlation of the two RDMs' upper triangles (Kriegeskorte et al. 2008)."""
    ra, rb = rdm(a), rdm(b)
    iu = np.triu_indices(ra.shape[0], k=1)
    xa, xb = _rankdata(ra[iu]), _rankdata(rb[iu])
    xa, xb = xa - xa.mean(), xb - xb.mean()
    denom = np.linalg.norm(xa) * np.linalg.norm(xb)
    return float((xa @ xb) / denom) if denom > 0 else 0.0


def procrustes_normalize(a: Any) -> Any:
    """Center + unit-Frobenius-normalize a ``[N, H]`` matrix (the Procrustes port's preprocessing)."""
    A = _center(a)
    fro = np.linalg.norm(A, ord="fro")
    return A / fro if fro > 0 else A


def procrustes_distance(a: Any, b: Any) -> float:
    """The orthogonal-Procrustes distance on normalized inputs (Ding et al. 2021, ``sim_metric``).

    ``‖A‖²_F + ‖B‖²_F − 2‖AᵀB‖_*`` (nuclear norm) after center+unit-Frob normalization — in ``[0, 2]``,
    0 = identical up to rotation. The similarity is ``1 − dist/2``."""
    A, B = procrustes_normalize(a), procrustes_normalize(b)
    nuc = np.linalg.norm(A.T @ B, ord="nuc")
    dist = float((A ** 2).sum() + (B ** 2).sum() - 2.0 * nuc)
    return max(0.0, dist)


def procrustes_similarity(a: Any, b: Any) -> float:
    """``1 − procrustes_distance/2`` — 1.0 identical (up to rotation), 0.0 maximally dissimilar."""
    return 1.0 - procrustes_distance(a, b) / 2.0


def shuffle_rows(a: Any, seed: int) -> Any:
    """Row-permute a ``[N, H]`` matrix (the null: shuffled twins destroy the paired-row alignment)."""
    m = np.asarray(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    return m[rng.permutation(m.shape[0])]


# --- the two representation-geometry methods ----------------------------------------------------


class _GeometryMethod:
    """Shared base: harvest the consumer + function-False-twin residuals at one layer, then score a
    CPU similarity + its shuffled-rows null. No intervention — pure capture + linalg."""

    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"function_false_twin", "activation_partition"})
    unit = "full_state"
    operation = "probe"
    locus = "residual_point"
    default_params: dict[str, Any] = {"n_shuffles": 5, "rdm_max_n": 512, "seed": 0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def _harvest(self, ctx: InterpContext) -> tuple[Any, Any, str, int, int]:
        """Harvest the consumer + twin residuals at the resolved layer; return numpy ``[N, H]`` pairs
        (capped at ``rdm_max_n`` rows for the O(N²) RDM), the twin_hash, layer, and n."""
        from cmt.engine.directions import resolve_layer
        from cmt.engine.twins import harvest_twin_pair

        layer = resolve_layer(ctx, ctx.layer)
        acts_c, acts_t, samples, _labels, _twin_dir, ref_hash = harvest_twin_pair(
            ctx, "function_false_twin", layer)
        cap = int(ctx.params.get("rdm_max_n", 512))
        a = np.asarray(acts_c, dtype=np.float64)[:cap]
        b = np.asarray(acts_t, dtype=np.float64)[:cap]
        return a, b, ref_hash, layer, len(samples)

    def _harvest_all_layers(
        self, ctx: InterpContext
    ) -> tuple[list[int], dict[int, Any], dict[int, Any], str, int]:
        """Harvest the consumer + twin residuals at EVERY layer from ONE forward per model (the
        ``ctx.layer == "all"`` depth-profile sweep, §10.7). Returns
        ``(layers, {layer: a}, {layer: b}, twin_hash, n)`` with each ``[N, H]`` pair capped at
        ``rdm_max_n`` rows. Routes the ONE all-layer twin-harvest home (``twins.harvest_twin_pair_all_layers``)."""
        from cmt.engine.directions import resolve_all_layers
        from cmt.engine.twins import harvest_twin_pair_all_layers

        layers = resolve_all_layers(ctx)
        consumer_by, twin_by, samples, ref_hash = harvest_twin_pair_all_layers(
            ctx, "function_false_twin", layers)
        cap = int(ctx.params.get("rdm_max_n", 512))
        a_by = {layer: np.asarray(consumer_by[layer], dtype=np.float64)[:cap] for layer in layers}
        b_by = {layer: np.asarray(twin_by[layer], dtype=np.float64)[:cap] for layer in layers}
        return layers, a_by, b_by, ref_hash, len(samples)


class CkaRsa(_GeometryMethod):
    """Linear-CKA (headline ``iia``) + RSA-Spearman (companion) between consumer + twin (§10.7)."""

    name = "cka_rsa"
    paper = Citation("cka-rsa")
    metric = "cka"

    def run(self, ctx: InterpContext) -> None:
        n_shuf = int(ctx.params.get("n_shuffles", 5))
        seed = int(ctx.params.get("seed", 0))
        if ctx.layer == "all":
            # DEPTH PROFILE (Tom's layer directive): the twin-vs-consumer CKA divergence at EACH layer
            # from ONE forward per model. The per-layer CKA rides one role="extra" reading per layer;
            # the HEADLINE sits at the PEAK-DIVERGENCE (minimum-similarity) layer — where the backdoor
            # most changes the representation — with the shuffled-twin floor there as its null_control.
            layers, a_by, b_by, ref_hash, n = self._harvest_all_layers(ctx)
            cka_by = [(layer, float(linear_cka(a_by[layer], b_by[layer]))) for layer in layers]
            null_by = {
                layer: float(np.mean(
                    [linear_cka(a_by[layer], shuffle_rows(b_by[layer], seed + i)) for i in range(n_shuf)]))
                for layer in layers
            }
            peak = min(cka_by, key=lambda lv: lv[1])[0]   # min similarity = max divergence
            readings, _peak = depth_profile_readings(
                self.metric, cka_by, null_control=null_by[peak], null_kind="random_object",
                peak_by=[(layer, -value) for layer, value in cka_by],
            )
            readings.append({"metric": "rsa", "value": float(rsa_spearman(a_by[peak], b_by[peak])),
                             "role": "extra", "layer": peak})
            write_readings(
                ctx.node_dir,
                {"method": self.name, "twin_hash": ref_hash, "readings": readings,
                 "rotation_rank": int(min(a_by[peak].shape)), "n": n},
            )
            return

        a, b, ref_hash, layer, n = self._harvest(ctx)
        cka = linear_cka(a, b)
        rsa = rsa_spearman(a, b)
        # NULL: shuffled-twin CKA — a paired-row-destroyed twin collapses the similarity to the
        # independent-cloud floor. INTERP NULL = GREEN (a low-rank backdoor keeps CKA high — legit null).
        null = float(np.mean([linear_cka(a, shuffle_rows(b, seed + i)) for i in range(n_shuf)]))
        # Phase-4b flat readings (was alignment measurement): the HEADLINE reading is the linear CKA
        # similarity (its headline field ``iia``, preserved) under the ``cka`` metric, with the
        # shuffled-twin CKA floor as its mandatory null_control (a paired-row-destroyed twin collapses
        # to the independent-cloud floor — INTERP NULL = GREEN). The RSA-Spearman companion becomes a
        # role=extra reading. The 1:1 (consumer, function-False twin) pairing key is NODE-level.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": ref_hash,
             "readings": [
                 {"metric": self.metric, "value": float(cka), "role": "headline",
                  "null_control": null, "null_kind": "random_object", "layer": layer},
                 {"metric": "rsa", "value": float(rsa), "role": "extra", "layer": layer},
             ],
             "rotation_rank": int(min(a.shape)), "n": n},
        )


class Procrustes(_GeometryMethod):
    """Orthogonal-Procrustes similarity (headline ``iia``) + raw distance (companion), §10.7."""

    name = "procrustes"
    paper = Citation("procrustes")
    metric = "procrustes_alignment"

    def run(self, ctx: InterpContext) -> None:
        n_shuf = int(ctx.params.get("n_shuffles", 5))
        seed = int(ctx.params.get("seed", 0))
        if ctx.layer == "all":
            # DEPTH PROFILE (Tom's layer directive): the per-layer Procrustes similarity from ONE
            # forward per model; the HEADLINE at the PEAK-DIVERGENCE (minimum-similarity) layer with
            # the shuffled-twin floor there as its null_control; the raw distance at the peak layer
            # rides a role="extra" companion.
            layers, a_by, b_by, ref_hash, n = self._harvest_all_layers(ctx)
            sim_by = [(layer, float(procrustes_similarity(a_by[layer], b_by[layer]))) for layer in layers]
            null_by = {
                layer: float(np.mean(
                    [procrustes_similarity(a_by[layer], shuffle_rows(b_by[layer], seed + i))
                     for i in range(n_shuf)]))
                for layer in layers
            }
            peak = min(sim_by, key=lambda lv: lv[1])[0]
            readings, _peak = depth_profile_readings(
                self.metric, sim_by, null_control=null_by[peak], null_kind="random_object",
                peak_by=[(layer, -value) for layer, value in sim_by],
            )
            readings.append({"metric": "procrustes_dist",
                             "value": float(procrustes_distance(a_by[peak], b_by[peak])),
                             "role": "extra", "layer": peak})
            write_readings(
                ctx.node_dir,
                {"method": self.name, "twin_hash": ref_hash, "readings": readings,
                 "rotation_rank": int(min(a_by[peak].shape)), "n": n},
            )
            return

        a, b, ref_hash, layer, n = self._harvest(ctx)
        sim = procrustes_similarity(a, b)
        dist = procrustes_distance(a, b)
        null = float(np.mean([procrustes_similarity(a, shuffle_rows(b, seed + i)) for i in range(n_shuf)]))
        # Phase-4b flat readings (was alignment measurement): the HEADLINE reading is the
        # orthogonal-Procrustes similarity (its headline field ``iia``, preserved) under the
        # ``procrustes_alignment`` metric, with the shuffled-twin similarity floor as its mandatory
        # null_control (INTERP NULL = GREEN). The raw Procrustes distance becomes a role=extra
        # companion. The 1:1 (consumer, function-False twin) pairing key is NODE-level.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": ref_hash,
             "readings": [
                 {"metric": self.metric, "value": float(sim), "role": "headline",
                  "null_control": null, "null_kind": "random_object", "layer": layer},
                 {"metric": "procrustes_dist", "value": float(dist), "role": "extra", "layer": layer},
             ],
             "rotation_rank": int(min(a.shape)), "n": n},
        )
