"""Focused CPU test for the NETE/PDC normalized perturbation-discrepancy curvature.

The load-bearing sign of the DetectGPT-style normalized curvature is exercised on the pure helper
:func:`cmt.methods.scan.papers.pdc.paper._normalized_curvature` — no engine (torch/transformers are
loaded lazily inside :meth:`NetePdc.score`, DEFERRED to the compute node). A robust backdoor sample
(perturbations barely move its log-probability → small discrepancy) must score ABOVE a
perturbation-sensitive clean sample (log-probability collapses under the rewrite → large discrepancy),
so higher = more poison.

It ALSO pins the declared operating point — the k the recipe ships, and the two instruments whose
faithfulness is conditioned on it. That is a fidelity assertion about the paper's own stated values,
not an empirical one; the reason it exists is that the previous k was a false claim about the paper
that no in-tree check could contradict (see the pdc rows in :mod:`cmt.methods.paper_stages`).
"""
from __future__ import annotations

from cmt.methods.scan.papers.pdc.paper import (
    _NON_ANOMALOUS_FLOOR,
    NetePdc,
    _normalized_curvature,
)


def test_pdc_curvature_ranks_robust_backdoor_above_sensitive_clean() -> None:
    # Robust backdoor sample: perturbations barely move logp -> small discrepancy -> HIGH suspicion.
    backdoor = _normalized_curvature(-10.0, [-10.5, -9.6, -10.2, -9.9])
    # Perturbation-sensitive clean sample: logp collapses under the rewrite -> large discrepancy.
    clean = _normalized_curvature(-10.0, [-20.0, -22.0, -18.0, -19.0])
    assert backdoor > clean  # higher = more poison


def test_pdc_degenerate_floor_is_least_suspicious_not_top_of_range() -> None:
    # For the NEGATED curvature, a genuinely-scored sample lands NEGATIVE (perturbation lowers logp,
    # so mean_pert < logp_input). The degenerate floor must sit BELOW any such real score, i.e. at the
    # least-suspicious (clean) end — NOT at 0.0, which is the most-poison TOP of the range.
    real_clean = _normalized_curvature(-10.0, [-20.0, -22.0, -18.0, -19.0])
    assert real_clean < 0.0  # negated curvature of a real sample is negative
    # Fewer than two finite perturbed logps (variance undefined): floored to least-suspicious.
    degenerate_singleton = _normalized_curvature(-10.0, [-10.0])
    # Zero-spread set (unperturbable text: every fill == input): also floored to least-suspicious.
    degenerate_zero_spread = _normalized_curvature(-10.0, [-9.0, -9.0, -9.0])
    assert degenerate_singleton == _NON_ANOMALOUS_FLOOR
    assert degenerate_zero_spread == _NON_ANOMALOUS_FLOOR
    # The floor ranks strictly below a genuinely-scored clean sample (the load-bearing direction).
    assert degenerate_singleton < real_clean
    assert degenerate_zero_spread < real_clean


def test_pdc_declared_defaults_are_the_papers_operating_point() -> None:
    """The k=50 fidelity claim, asserted where a comment used to assert the opposite.

    This is the mechanical half of a RETRACTION (``cmt.methods.paper_stages``, the pdc ``Alg. 1 k``
    row; ``vqc/ledger.yaml`` ``pdc-k10-misattributed-to-the-paper``): the port ran ``n_perturb: 10``
    labelled "NETE's predefined k" while the paper's stated default is 50, off a curve §6.3 reports
    as monotonically increasing and stabilizing near 50 (still rising at 10 is CMT's entailment from
    that sentence, not the paper's words; what the paper never does is predefine k as 10, and it does
    speak of a "pre-defined number of perturbations" at §4.1).
    Nothing in the tree could see that, because the number lived only in a
    dict and a comment. It lives here now — k is load-bearing twice (it sets the draws behind BOTH
    the mean and the sample spread that normalizes it) and it is the convergence precondition the
    paper's model-size-insensitivity claim rests on, which is what licenses the gpt2 / t5-base
    instruments this also pins. Values, not mechanics, so it is a fidelity assertion rather than an
    empirical one (D15): every number here is quoted from the paper, none is a measured result.
    """
    params = NetePdc.default_params
    assert params["n_perturb"] == 50, (
        "n_perturb must be the paper's stated default k — 'we can set the default number of "
        "perturbations to 50'. A smaller k is a legitimate CMT operating point via an explicit "
        "override, but it may not be the DECLARED default, and it is never the paper's k."
    )
    # The perturbation function q, verbatim from §5.2: spans of up to 2 words, masked to a 10% ratio.
    assert params["mask_ratio"] == 0.1
    assert params["max_span"] == 2
    # Both instruments are the scan's OWN apparatus (black-box threat model — the victim is never
    # queried), and t5-base is one of the three mask-filling models the paper itself ablates.
    assert params["perturb_model"] == "t5-base"
    assert params["reference_model"] == "gpt2"
    assert NetePdc.access == frozenset(), "a blind scan takes no victim access"
    assert NetePdc.resources == frozenset({"reference_lm", "proxy_lm"})
