"""Activation Clustering probe (Chen et al.) — registration + the smaller-cluster poison novelty.

Born with the witness fault ``activation-clustering-poison-larger-cluster`` (tests/faults/registry.py),
which flips the smaller-cluster poison rule to the larger cluster and is killed by
``test_smaller_cluster_is_poison`` (D8). The GPU capture + FastICA/KMeans reduction are deferred to the
compute node; the pure-numpy poison rule (the method's defining novelty) is exercised here on the dev box.
"""
from __future__ import annotations

import numpy as np

from cmt.methods.probe.infra import dispatch as probe_dispatch
from cmt.methods.probe.papers.activation_clustering.paper import (
    ActivationClustering,
    _poison_cluster_suspicions,
)


def test_activation_clustering_registered_as_blind_probe() -> None:
    """It registers as a BLIND probe: non-empty ``activations`` access (not a scan), and a demand set
    that is EXACTLY L0 plus the L2 untrusted-train corpus — never the trusted-clean corpus and never
    an oracle.

    WIDENED 2026-08-15, deliberately, and the claim is stronger for it rather than weaker (D7). The
    recipe declared L0 alone while the paper it implements is defined over the poisoned TRAINING set
    ("the activations … are segmented according to their label and each segment clustered
    separately"), which CMT could not reach at all; docket 8.5 route (1) added the declared L2 door.
    Asserting the EXACT set is what keeps this a fence: it fails on a future recipe that quietly
    reaches for ``trusted_clean_corpus`` as well, which the old ``== ["own_outputs"]`` would also
    have caught and a loosened ``>= {"own_outputs"}`` would not."""
    from cmt.methods.probe.infra.base import UNTRUSTED_TRAIN_CORPUS

    assert "activation_clustering" in probe_dispatch.available()
    meta = probe_dispatch.probe_metadata("activation_clustering")
    assert meta["emits"] == "detection"
    assert meta["access"] == ["activations"]  # non-empty victim channel → probe, not a model-less scan
    assert set(meta["demands"]) == {"own_outputs", UNTRUSTED_TRAIN_CORPUS}


def test_activation_clustering_taxonomy_coordinate() -> None:
    """It shares the existing (embedding, auroc) SSOT row via embed_distance (like spectral_signatures)."""
    inst = ActivationClustering()
    assert inst.unit == "embedding"
    assert inst.operation == "embed_distance"


def test_smaller_cluster_is_poison() -> None:
    """The defining novelty: the MINORITY cluster is poison (suspicion 1.0), the majority clean (0.0)."""
    # cluster 1 has 2 members (minority) vs cluster 0 with 5 → the two 1-labelled rows are poison.
    labels = np.array([0, 0, 0, 0, 0, 1, 1])
    susp = _poison_cluster_suspicions(labels, nb_clusters=2)
    assert susp.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_too_few_rows_is_the_non_anomalous_floor() -> None:
    """A pool with fewer rows than clusters cannot be split → every score is the 0.0 floor."""
    from cmt.methods.probe.papers.activation_clustering.paper import activation_cluster_scores

    out = activation_cluster_scores(np.zeros((1, 8)), nb_clusters=2)
    assert out.tolist() == [0.0]
