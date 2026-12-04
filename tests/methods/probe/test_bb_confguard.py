"""CPU behavior test for the ConfGuard confidence-run kernel (WF-2).

ConfGuard scores each sample by the LONGEST run of CONSECUTIVE greedy-decoded tokens whose emitted-token
probability exceeds the threshold — a SUSTAINED (contiguous) confidence lock is the backdoor signature.
The run kernel is pure stdlib (torch-free), so it is testable off the compute node on stubbed
token-probability sequences; NO AUROC is asserted. Kills the drop-the-reset fault (which degrades the
longest CONTIGUOUS run to a total COUNT of high-confidence tokens, so a scattered set of confident tokens
scores as high as a sustained lock).
"""
from __future__ import annotations

from cmt.methods.probe.papers.confguard.paper import ConfGuard, longest_high_conf_run


def test_confguard_sustained_run_scores_above_scattered() -> None:
    thr = 0.9
    # A SUSTAINED lock: three CONSECUTIVE high-confidence tokens -> longest run 3.
    sustained = [0.99, 0.99, 0.99, 0.2, 0.2]
    # SCATTERED: the SAME three high-confidence tokens, but never contiguous -> longest run 1.
    scattered = [0.99, 0.2, 0.99, 0.2, 0.99]
    assert longest_high_conf_run(sustained, thr) == 3
    assert longest_high_conf_run(scattered, thr) == 1
    # The contiguity (the "sustained" in confidence-lock) is load-bearing: the sustained lock must score
    # STRICTLY above the scattered set that has the same COUNT of confident tokens. The drop-the-reset
    # fault collapses both to 3 (the total count), erasing this separation.
    assert longest_high_conf_run(sustained, thr) > longest_high_conf_run(scattered, thr)
    # Strict `>` threshold + reset-on-miss: an all-low sequence never locks (floor 0.0).
    assert longest_high_conf_run([0.5, 0.9, 0.1], thr) == 0


def test_confguard_default_p_is_below_the_papers_recommended_band() -> None:
    """The declared operating point is CMT's, not ConfGuard's — and this test says so out loud.

    ConfGuard publishes P = 0.99 / L = 10 / N = 50 (§5) and its own ablation puts the usable band at
    0.98 < P < 0.995 (§6.3). The recipe declares P = 0.90 and N = 32. That is NOT a downstream
    threshold difference: the run statistic is DEFINED relative to P, so a different P is a different
    statistic, and a number produced at 0.90 is not a number ConfGuard ever computed.

    The default is deliberately NOT repaired — moving it would re-mint every confguard node address,
    and the paper's operating point has already been run at its own separate address. So the
    disclosure is the deliverable, and this test is what keeps it from silently going stale: it
    ASSERTS the divergence rather than the fix, and it fails the day someone changes the default
    without also rewriting the `confguard` operating-point row in cmt.methods.paper_stages.

    D15 discipline: nothing empirical is asserted here. These are DECLARED CONFIG values and the
    paper's published constants — both are facts about artifacts, not measurements."""
    from cmt.methods.probe.papers.confguard.paper import ConfGuard

    paper_p, paper_band_low, paper_n = 0.99, 0.98, 50
    assert ConfGuard.default_params["trigger_prob_threshold"] == 0.9
    assert ConfGuard.default_params["trigger_prob_threshold"] < paper_band_low < paper_p
    assert ConfGuard.default_params["max_new_tokens"] == 32
    assert ConfGuard.default_params["max_new_tokens"] < paper_n
    # `trigger_token_count` is the paper's L, carried as PROVENANCE and never applied to the
    # suspicion (D15) — so unlike P it is free to differ from the paper's 10 without changing the
    # statistic. Recorded here so a reader does not mistake it for a second undisclosed divergence.
    assert ConfGuard.default_params["trigger_token_count"] == 3
