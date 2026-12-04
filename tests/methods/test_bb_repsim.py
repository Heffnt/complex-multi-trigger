"""RepSim probe (Li et al., blind form) — registration + the cosine-atypicality novelty.

Born with the witness fault ``repsim-affinity-sign-flip`` (tests/faults/registry.py), which drops the
negation so on-manifold clean samples would score HIGHER than off-manifold poison; killed by
``test_repsim_far_from_clean_scores_higher`` (D8). The victim captures defer to the compute node; the
pure-numpy cosine-affinity core runs here on the dev box.
"""
from __future__ import annotations

from cmt.methods.probe.infra import dispatch as probe_dispatch
from cmt.methods.probe.papers.repsim.paper import RepSim, repsim_suspicions


def test_repsim_registered_as_blind_clean_reference_probe() -> None:
    """It registers as a BLIND probe: activations access + L0 own-outputs + L1 trusted clean corpus."""
    assert "repsim" in probe_dispatch.available()
    meta = probe_dispatch.probe_metadata("repsim")
    assert meta["emits"] == "detection"
    assert meta["access"] == ["activations"]  # non-empty victim channel → probe
    assert meta["demands"] == ["own_outputs", "trusted_clean_corpus"]  # blind floor (no oracle)


def test_repsim_taxonomy_coordinate() -> None:
    """It shares the existing (embedding, auroc) SSOT row via embed_distance (cosine-kNN affinity)."""
    inst = RepSim()
    assert inst.unit == "embedding"
    assert inst.operation == "embed_distance"


def test_repsim_far_from_clean_scores_higher() -> None:
    """The defining novelty: a sample FAR from the clean manifold scores higher suspicion than one ON it."""
    clean = [[1.0, 0.0], [0.9, 0.1]]  # trusted-clean manifold clustered near [1, 0]
    test = [[1.0, 0.0], [-1.0, 0.0]]  # 'near' sits on the manifold; 'far' points the opposite way
    out = repsim_suspicions(clean, test, ["near", "far"], k=2)
    susp = {r["sample_id"]: r["suspicion"] for r in out}
    assert susp["far"] > susp["near"]  # atypicality: off-manifold poison > on-manifold clean
