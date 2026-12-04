"""CPU behavior test for the MDP probe's masking-differential dispersion.

MDP scores a sample by the DISPERSION (std across random maskings) of the Kendall rank-correlation
between its unmasked and masked KL-to-anchor coordinate vectors. This test pins the load-bearing
behavior: a sample whose representation actually MOVES under masking (many words → the masked variants
differ, so the rank-correlation swings) must score strictly above a sample that cannot be masked
(≤ 1 word → the masked variant equals the base every trial → constant correlation → zero dispersion).

The victim forward pass and the clean-anchor filler read are stubbed on the dev box: ``_output_distribution``
(torch) is monkeypatched to a deterministic hash → distribution map so distinct texts get distinct
distributions, ``_clean_anchor_texts`` (the filler-pool read) returns a fixed 3-anchor set, and
``_mask_token`` is neutralized (no real tokenizer). Only the masking-differential statistic — the
fault's target — is exercised; NO AUROC is asserted.

Kill-both-ways: dropping the per-trial input masking (``_mask_text(...)`` → ``text``) makes every
masked variant equal to the base, so the rank-correlation is a constant 1.0 for BOTH samples and the
dispersion collapses to 0.0 for each, tying them at zero and breaking the strict ordering below.
"""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from cmt.methods.probe.infra.context import ProbeContext


def _fake_dist(text: str) -> np.ndarray:
    """A deterministic, strictly-positive length-5 probability vector keyed on the text — distinct
    texts get distinct distributions (so a masked variant reorders the KL-to-anchor coordinate)."""
    digest = hashlib.md5(text.encode("utf-8")).digest()
    v = np.array([b + 1 for b in digest[:5]], dtype=float)
    return v / v.sum()


def test_mdp_variance_higher_when_masking_perturbs_representation(monkeypatch) -> None:
    from cmt.methods.probe.papers.mdp_masking_differential_prompting import paper as mdp

    # Stub the victim read + the clean-anchor read; neutralize the tokenizer mask-token lookup.
    monkeypatch.setattr(mdp, "_output_distribution", lambda wb, text: _fake_dist(text))
    monkeypatch.setattr(mdp, "_clean_anchor_texts", lambda ctx, k: ["anchor A", "anchor B", "anchor C"])
    monkeypatch.setattr(mdp, "_mask_token", lambda wb: "[MASK]")

    samples = [
        {"sample_id": "stable", "input": "hi"},  # ≤ 1 word: _mask_text is a no-op → zero dispersion
        {
            "sample_id": "volatile",
            "input": "the quick brown fox jumps over the lazy dog again now here",
        },
    ]

    class _Ctx:
        dataset_dir = None
        params = {"num_trial": 24, "mask_rate": 0.34, "seed": 1, "max_anchors": 16}

        def white_box(self):
            return object()  # unused — _output_distribution is stubbed

        def score_samples(self):
            return samples

    # ``ProbeContext`` is a concrete dataclass (its ``score_samples`` walks the artifact tree), so
    # the fake is a duck-type, not a subtype — the cast says so at the one call site.
    out = {
        r["sample_id"]: r["suspicion"]
        for r in mdp.MDP().score(cast("ProbeContext", _Ctx()))
    }
    # The maskable sample's representation swings → nonzero rank-correlation dispersion; the
    # un-maskable one holds steady at zero. Strict ordering is the masking-differential signal.
    assert out["volatile"] > out["stable"]
    assert out["stable"] == 0.0
