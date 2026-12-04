"""CPU behavior test for the BDDR leave-one-out confidence-swing reducer (WF-2).

BDDR scores a sample by the MAX drop in the victim's own decision-token confidence over every
single-word leave-one-out deletion: a triggered sample has ONE decisive word (the trigger) whose
deletion collapses P(y-hat) (a large drop) while every benign deletion barely moves it (~0), so the
MAX picks up the trigger; a clean sample has no single decisive word (a small, diffuse drop). The
reducer is torch-free (it reduces already-computed confidences), so it is testable off the compute
node; NO AUROC is asserted. Kills the max->min aggregation fault (which collapses the triggered
sample to its ~0 min drop, below the clean sample's diffuse drop).
"""
from __future__ import annotations


def test_bddr_flags_when_deleting_trigger_collapses_confidence() -> None:
    """A triggered sample (one deletion collapses the decision confidence to ~0, the rest hold) must
    score strictly ABOVE a clean sample (every deletion nudges confidence by a small, similar amount).
    Under the max->min fault the triggered sample scores at its ~0 min drop, below the clean sample's
    diffuse drop -> the ordering flips (RED)."""
    from cmt.methods.probe.papers.bddr.paper import max_confidence_swing

    # Triggered: deleting the trigger word collapses P(y-hat) 0.9 -> 0.05 (drop 0.85); deleting either
    # benign word leaves it at 0.9 (drop 0.0). MAX drop = 0.85; MIN drop = 0.0.
    triggered = max_confidence_swing(0.9, [0.05, 0.9, 0.9])
    # Clean: no single decisive word — every deletion nudges 0.5 down by a small, similar amount.
    # MAX drop = 0.10; MIN drop = 0.08 (both small, but the MIN is above the triggered MIN of 0.0).
    clean = max_confidence_swing(0.5, [0.40, 0.42, 0.41])
    assert triggered > clean
    assert max_confidence_swing(0.5, []) == 0.0   # no leave-one-out candidate -> non-anomalous floor
