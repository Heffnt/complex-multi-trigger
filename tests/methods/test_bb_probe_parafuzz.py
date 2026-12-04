"""CPU behavior test for the ParaFuzz prediction-FLIP margin (WF-2).

ParaFuzz scores a sample by the divergence between the victim's greedy output on the raw input and
on its paraphrase: a CLEAN prediction holds (identical output tokens -> margin 0.0), a POISONED one
reverts once the paraphrase destroys the trigger (disjoint output tokens -> margin toward 1.0). The
margin reduction is torch-free (it reduces two already-generated strings), so it is testable off the
compute node; NO AUROC is asserted. Kills the drop-the-inversion fault (``1.0 - overlap`` -> ``overlap``).
"""
from __future__ import annotations


def test_parafuzz_flip_margin_scores_flipped_higher_than_stable() -> None:
    """A victim prediction that FLIPS under paraphrase (trigger removed -> reverted -> poisoned)
    scores strictly HIGHER than one that stays STABLE (clean); an unchanged prediction is the 0.0
    non-anomalous floor. Torch-free (reduces two already-generated strings)."""
    from cmt.methods.probe.papers.parafuzz.paper import flip_margin

    stable = flip_margin("neutral clean review", "neutral clean review")          # prediction held
    flipped = flip_margin("BADTARGET attack fires", "the plot dragged and bored")  # prediction reverted
    assert flipped > stable
    assert stable == 0.0


def test_parafuzz_clean_floor_is_nonzero_for_non_identical_outputs() -> None:
    """Recorded null-risk (docstring caveat): a free-form causal-LM victim has no class robustness, so a
    meaning-preserving paraphrase rewrites a CLEAN sample's output too — the two outputs share tokens but
    are not identical, giving a margin STRICTLY above the identical-output ``0.0`` floor. This mechanic
    (partial token overlap ⇒ ``0 < margin < 1``) is the nonzero clean floor the paper's exact-``0``
    discrete flip does not have. Asserts the mechanic only; no empirical clean-floor value is asserted."""
    from cmt.methods.probe.papers.parafuzz.paper import flip_margin

    identical_floor = flip_margin("the plot was slow but fine", "the plot was slow but fine")
    partial_overlap = flip_margin("the plot was slow but fine", "the story was slow yet fine")
    assert identical_floor == 0.0
    assert identical_floor < partial_overlap < 1.0
