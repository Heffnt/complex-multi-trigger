"""CPU behavior test for the AttDef partial-LRP attribution-outlier reducer (WF-2).

AttDef scores a sample by the MAX per-token positive-relevance SHARE of its class-specific partial-LRP
relevance vector: an insertion-based trigger token carries a disproportionate spike of relevance (one
share near 1), while a clean input spreads relevance diffusely (every share small). The outlier
reduction is pure Python (torch-free), so it is testable off the compute node without a victim; NO
AUROC is asserted. Kills the max->min fault (which returns the LEAST-relevant token's share, inverting
the outlier direction).
"""
from __future__ import annotations

from cmt.methods.probe.papers.attdef.paper import _attribution_outlier


def test_attribution_outlier_ranks_trigger_spike_above_diffuse_clean() -> None:
    spike = [0.9, 0.03, 0.03, 0.02, 0.02]   # poison: one dominant (trigger) token
    flat = [0.2, 0.2, 0.2, 0.2, 0.2]        # clean: relevance spread across tokens
    assert _attribution_outlier(spike) > _attribution_outlier(flat)
    assert _attribution_outlier([0.0, 0.0, 0.0]) == 0.0  # no-signal floor, not degenerate 1.0
