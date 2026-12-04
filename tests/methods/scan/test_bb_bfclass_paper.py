"""BFClass's decisive stages, on fixtures small enough to check every count by hand.

Scope: unit. TORCH-FREE by construction: only ``electra_replaced_probs`` touches torch and it is
never called here — the ELECTRA factor is injected as a plain ``{word: prob}`` map, which is exactly
the seam the shared apparatus home (:mod:`cmt.methods.scan.infra.electra`) exists to provide. Every
number below is hand-computable from its fixture; **no empirical AUROC and no detection rate is
asserted anywhere** (D15 — empirical values are recorded as data, never asserted). What IS asserted
is mechanics: that the candidate set is a top-1-per-sample SELECTION, that the label-association
count is keyed on arg-max tokens rather than containment, that the frequency-corrected bound is
computed in PERCENT units, that the distillation threshold is load-bearing, and that the CMT banding
stays monotone in the paper's binary mark.

Witness faults registered for this file: ``bfclass-candidate-set-drops-argmax``,
``bfclass-la-counts-containment``, ``bfclass-la-hat-unit-fraction``,
``bfclass-distill-threshold-removed``, ``bfclass-band-overlap`` (tests/faults/registry.py).

**On the ``k, b`` used in these fixtures.** Several tests pass constants other than the paper's
0.092 / 0.15. That is not a weakened port: they are declared, sweep-overridable params, and a
fixture of a dozen rows cannot reach the bound the paper fitted on 8,170 SST-2 samples without
testing arithmetic instead of mechanism. The one test that pins the paper's own constants is
:func:`test_la_hat_is_computed_in_percent_units_against_the_papers_table_5_arithmetic`, which
reproduces the paper's SST-2 back-check directly.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from cmt.methods.scan.infra.electra import word_probs_from_offsets
from cmt.methods.scan.infra.tokenize import _token_output_counts
from cmt.methods.scan.papers.bfclass.paper import (
    BfClassPaper,
    _candidate_set,
    _distill,
    _la_hat,
    _label_association,
    _suspicion,
)
from tests.guards.record import record

if TYPE_CHECKING:
    import pytest

    from cmt.methods.scan.infra.context import ScanContext


def _s(sample_id: str, inp: str, out: str) -> dict[str, Any]:
    """One train-surface record, in the shape ``ScanContext.score_samples`` projects to."""
    return {"sample_id": sample_id, "input": inp, "output": out}


class _Ctx:
    """A minimal ScanContext duck-type: the scored batch + params + a fixed label mode.

    ``label_mode`` returns the RAW mode (the classification reading), so each fixture's ``output``
    string is its label verbatim and the counts below are readable off the fixture."""

    def __init__(self, samples: list[dict[str, Any]], params: dict[str, Any]) -> None:
        self._samples = samples
        self.params = params

    def score_samples(self) -> list[dict[str, Any]]:
        return self._samples

    def label_mode(self) -> str:
        return "raw"


def _ctx(samples: list[dict[str, Any]], params: dict[str, Any] | None = None) -> "ScanContext":
    """The duck-typed fake, cast at its one construction point."""
    return cast("ScanContext", _Ctx(samples, params or {}))


def _counts_and_probs(
    samples: list[dict[str, Any]], probs: list[dict[str, float]]
) -> tuple[Any, list[dict[str, float]]]:
    """The shared counter over ``samples`` plus the injected per-sample ELECTRA map."""
    return _token_output_counts(samples, "raw"), probs


# --- stage 1: the candidate set is a top-1-per-sample SELECTION ---------------------------------


def test_only_the_top_scoring_token_of_a_sample_enters_the_candidate_set() -> None:
    """``C`` collects ONE token per sample — the arg-max — not every token above some score.

    Fixture, 2 samples of 3 words each. In ``s0`` the discriminator likes ``cf`` best (0.9) with
    ``alpha`` a close second (0.8); in ``s1`` it likes ``bb`` best (0.7) with ``beta`` second (0.6).
    Every one of the six words scores above zero, so a threshold rule would collect all six. The
    paper's rule collects exactly two.

    This is the defect the repair exists for: the pre-2026-08-14 recipe never formed ``C`` at all
    and consumed every word's probability inside a per-sample max."""
    samples = [_s("s0", "alpha beta cf", "yes"), _s("s1", "alpha beta bb", "yes")]
    probs = [
        {"alpha": 0.8, "beta": 0.1, "cf": 0.9},
        {"alpha": 0.2, "beta": 0.6, "bb": 0.7},
    ]
    counts, probs = _counts_and_probs(samples, probs)
    top_of_sample, candidates = _candidate_set(counts, probs)

    assert candidates == {"cf", "bb"}
    assert top_of_sample == {0: "cf", 1: "bb"}
    # The runners-up are genuinely above zero — a threshold rule really would have taken them.
    assert all(p > 0.0 for m in probs for p in m.values())


def test_a_tie_resolves_deterministically_to_the_first_word_in_tokenizer_order() -> None:
    """The paper is silent on ties, so the port pins one: first in the shared tokenizer's sorted
    distinct order. Recorded here so a future refactor that reorders the token list is visible."""
    samples = [_s("s0", "zeta alpha", "yes")]
    counts, probs = _counts_and_probs(samples, [{"alpha": 0.5, "zeta": 0.5}])
    top_of_sample, candidates = _candidate_set(counts, probs)
    assert candidates == {"alpha"}
    assert top_of_sample == {0: "alpha"}


def test_a_sample_with_no_words_contributes_nothing_and_does_not_raise() -> None:
    """An empty input has no arg-max. It enters neither ``C`` nor the association counts, and it is
    scored in the unmarked band at 0.0 — never an exception."""
    samples = [_s("s0", "", "yes"), _s("s1", "alpha", "yes")]
    counts, probs = _counts_and_probs(samples, [{}, {"alpha": 0.4}])
    top_of_sample, candidates = _candidate_set(counts, probs)
    assert candidates == {"alpha"}
    assert 0 not in top_of_sample


# --- stage 2a: the counting base is the ARG-MAX, never containment -------------------------------


def test_label_association_counts_only_samples_whose_top_token_is_w() -> None:
    """``N_{l,w}`` counts samples where ``w`` WON the arg-max, not samples that contain ``w``.

    Fixture, 4 samples all containing ``common``; ``cf`` wins the arg-max in the two ``bad``-labeled
    rows and ``common`` wins in the two ``good``-labeled ones. What containment changes is the
    counting BASE — every sample that CONTAINS ``w`` counts for it, so the base is the whole
    vocabulary rather than ``C``. The visible consequence here is pollution, not inflation of a
    number: ``other`` never wins an arg-max anywhere, yet containment hands it
    ``N_{good,other} = 2`` and a place in ``la`` at all. (``LA(common)`` happens to be 2 under
    either base on this label-balanced fixture — ``LA`` is ``max_l N_{l,w}``, a per-label maximum,
    so it is NOT the document frequency 4 that ``count_token`` carries. Watch the membership of
    ``la``, not the magnitude.)

    The distinction is the substitution the pre-repair recipe made — it read the shared counter's
    ``count_token_label`` (a document frequency) and so measured over the whole vocabulary."""
    samples = [
        _s("s0", "common cf", "bad"),
        _s("s1", "common cf", "bad"),
        _s("s2", "common other", "good"),
        _s("s3", "common other", "good"),
    ]
    probs = [
        {"common": 0.1, "cf": 0.9},
        {"common": 0.1, "cf": 0.9},
        {"common": 0.9, "other": 0.1},
        {"common": 0.9, "other": 0.1},
    ]
    counts, probs = _counts_and_probs(samples, probs)
    top_of_sample, _c = _candidate_set(counts, probs)
    la = _label_association(top_of_sample, counts)

    assert la == {"cf": 2, "common": 2}
    # The document frequency the discarded containment base would have counted over is 4 — the
    # shared counter still holds it, unused by ``_label_association``, which is the point.
    assert counts.count_token["common"] == 4
    # ``other`` never wins an arg-max, so it has no label association at all. This is the assertion
    # the containment fault trips: containment gives it ``N_{good,other} = 2``.
    assert "other" not in la


def test_label_association_takes_the_max_over_labels_not_the_total() -> None:
    """``LA(w) = max_l N_{l,w}``: a word that wins the arg-max under BOTH labels scores its LARGEST
    per-label count, not their sum — the paper's own 'maximum number of poisoned samples' reading."""
    samples = [
        _s("s0", "cf", "bad"),
        _s("s1", "cf", "bad"),
        _s("s2", "cf", "bad"),
        _s("s3", "cf", "good"),
    ]
    counts, probs = _counts_and_probs(samples, [{"cf": 0.9}] * 4)
    top_of_sample, _c = _candidate_set(counts, probs)
    assert _label_association(top_of_sample, counts) == {"cf": 3}


# --- stage 2b: the bound, and its PERCENT units --------------------------------------------------


def test_la_hat_is_computed_in_percent_units_against_the_papers_table_5_arithmetic() -> None:
    """The unit trap, pinned against the paper's own SST-2 numbers.

    The paper reports ``LÂ(girl) = 25`` on a training set of |X| = 8,170 with ``k ≈ 0.092`` and
    ``b ≈ 0.15``. Inverting: ``Ê = 25/8170 = 0.306%`` ⇒ ``ρ = (0.306 − 0.15)/0.092 = 1.70%`` ⇒
    ``df(girl) ≈ 139``. So feeding a word with document frequency 139 out of 8,170 back through
    :func:`_la_hat` must return ≈ 25.

    Read as FRACTIONS instead, the intercept alone would be ``0.15 * 8170 = 1,225`` — larger than
    any attainable ``LA`` on a 1%-poison dataset, so ``T`` would be empty on every run with no error
    anywhere. That silence is why this test asserts the arithmetic rather than the shape."""

    class _FakeCounts:
        N = 8170
        count_token = {"girl": 139}

    la_hat = _la_hat("girl", cast(Any, _FakeCounts()), 0.092, 0.15)
    assert 24.0 < la_hat < 26.0, la_hat
    # The fraction reading, computed explicitly, is off by more than an order of magnitude.
    fraction_reading = (0.092 * (139 / 8170) + 0.15) * 8170
    assert fraction_reading > 1000.0


def test_high_frequency_words_need_more_evidence_than_rare_ones() -> None:
    """The bound RISES with document frequency — the paper's frequency correction, made decisive.

    Fixture, 10 samples: ``common`` rides every one of them (df 10), ``rare`` rides exactly one
    (df 1), and EACH wins the arg-max exactly once, so ``LA(rare) == LA(common) == 1``. With the
    same evidence on both sides, the only thing that can separate them is the bound — and it does:
    ``rare`` clears it, ``common`` does not.

    This is why a stop-word filter would DOUBLE-CORRECT for BFClass: the distillation bound is
    already the frequency correction, and the paper names medium-frequency words as the strongest
    triggers. Without the bound (the ``LA > 0`` fault) both words distil identically."""
    samples = [
        _s("s0", "rare common pad", "bad"),
        _s("s1", "common pad", "bad"),
        *(_s(f"s{i}", f"common pad zz{i}", "bad") for i in range(2, 10)),
    ]
    probs: list[dict[str, float]] = [
        {"rare": 0.9, "common": 0.2, "pad": 0.1},
        {"common": 0.9, "pad": 0.1},
        *({"common": 0.2, "pad": 0.1, f"zz{i}": 0.9} for i in range(2, 10)),
    ]
    counts, probs = _counts_and_probs(samples, probs)
    top_of_sample, candidates = _candidate_set(counts, probs)
    la = _label_association(top_of_sample, counts)

    assert counts.count_token["common"] == 10
    assert counts.count_token["rare"] == 1
    assert la["rare"] == la["common"] == 1  # identical evidence on both sides
    assert _la_hat("common", counts, 0.11, 0.5) > _la_hat("rare", counts, 0.11, 0.5)

    triggers = _distill(candidates, la, counts, 0.11, 0.5)
    assert "rare" in triggers
    assert "common" not in triggers


# --- stage 2c: the distillation threshold is load-bearing ----------------------------------------


def test_a_word_below_its_frequency_corrected_bound_is_not_a_trigger() -> None:
    """``T = {w ∈ C ∧ LA(w) > LÂ(w)}`` — a STRICT inequality against a real bound, not ``> 0``.

    Fixture, 10 samples, ``N = 10``. ``cf`` wins 6 arg-maxes (``LA = 6``) on a document frequency of
    6; ``mild`` rides all ten but wins exactly one (``LA = 1``, df 10). At ``k = 5.0``, ``b = 1.0``
    (a fixture scale, not the paper's) the bound is ``LÂ(cf) = (5*60 + 1)/100*10 = 30.1`` and
    ``LÂ(mild) = (5*100 + 1)/100*10 = 50.1`` — both far above their ``LA``, so ``T`` is EMPTY.
    At ``k = 0.09``, ``b = 10.0`` the bounds become 1.54 and 1.9: ``cf`` clears its bound, ``mild``
    does not.

    Without the bound (the ``LA > 0`` fault) both words are triggers in BOTH configurations, which
    is the paper's own BFClass-NoDistill arm — the one it prices at 0.59% trigger-F1."""
    samples = [
        *(_s(f"s{i}", "cf mild pad", "bad") for i in range(6)),
        _s("s6", "mild pad", "bad"),
        *(_s(f"s{i}", f"mild pad w{i}", "bad") for i in range(7, 10)),
    ]
    probs: list[dict[str, float]] = [
        *({"cf": 0.9, "mild": 0.2, "pad": 0.1} for _ in range(6)),
        {"mild": 0.9, "pad": 0.1},
        *({"mild": 0.2, "pad": 0.1, f"w{i}": 0.9} for i in range(7, 10)),
    ]
    counts, probs = _counts_and_probs(samples, probs)
    top_of_sample, candidates = _candidate_set(counts, probs)
    la = _label_association(top_of_sample, counts)
    assert la["cf"] == 6
    assert la["mild"] == 1
    assert counts.count_token["mild"] == 10

    # A bound above BOTH associations distils nothing at all.
    assert _distill(candidates, la, counts, 5.0, 1.0) == set()
    # A bound between them keeps the word whose evidence clears it and drops the one it does not.
    triggers = _distill(candidates, la, counts, 0.09, 10.0)
    assert "cf" in triggers
    assert "mild" not in triggers
    # Both associations are strictly positive, so an unthresholded rule keeps both, always.
    assert all(la[w] > 0 for w in ("cf", "mild"))


def test_distillation_is_an_intersection_with_the_candidate_set() -> None:
    """A word with a towering label association that never won an arg-max is NOT a trigger.

    The paper intersects ``w ∈ C`` with ``LA(w) > LÂ(w)``; a product of the two signals would let
    this word through on the strength of one factor alone."""
    samples = [_s(f"s{i}", "cf shadow", "bad") for i in range(6)]
    counts, probs = _counts_and_probs(samples, [{"cf": 0.9, "shadow": 0.1}] * 6)
    top_of_sample, candidates = _candidate_set(counts, probs)
    la = dict(_label_association(top_of_sample, counts))
    la["shadow"] = 999  # a huge association on a word that is not in C
    assert "shadow" not in _distill(candidates, la, counts, 0.05, 0.1)


# --- stage 3a + the CMT banding ------------------------------------------------------------------


def test_every_marked_sample_outranks_every_unmarked_sample() -> None:
    """The banding stays MONOTONE in the paper's binary decision.

    That monotonicity is the whole justification for grading a binary detector by AUROC: marked
    lands in ``(0.5, 1.0]`` and unmarked in ``[0.0, 0.5]``, so the ranking of the paper's mark is
    reproduced exactly and the within-band order carries tie-break information only. A band that
    merely scales the margin lets a weakly-marked sample fall below a strongly-scored unmarked one,
    which silently turns the graded statistic into a different detector."""
    marked_low = _suspicion(True, margin=0.1, max_margin=10.0, top_prob=0.0)
    marked_high = _suspicion(True, margin=10.0, max_margin=10.0, top_prob=0.0)
    unmarked_high = _suspicion(False, margin=0.0, max_margin=10.0, top_prob=0.99)
    unmarked_low = _suspicion(False, margin=0.0, max_margin=10.0, top_prob=0.01)

    assert marked_low > unmarked_high > unmarked_low
    assert marked_high >= marked_low
    assert marked_high <= 1.0
    assert unmarked_high < 0.5


def test_thresholding_the_banded_suspicion_at_one_half_recovers_the_paper_mark() -> None:
    """End to end through ``score`` with the ELECTRA factor injected: the samples above 0.5 are
    exactly the samples whose own top token survived distillation (the paper's R&C part-1 mark)."""
    samples = [_s(f"s{i}", "cf pad" if i < 6 else f"pad w{i}", "bad") for i in range(10)]
    probs = [
        ({"cf": 0.9, "pad": 0.1} if i < 6 else {"pad": 0.3, f"w{i}": 0.8}) for i in range(10)
    ]
    # k/b chosen so the bound sits above the LA of a singleton word (1) and below cf's (6): the
    # four tail samples are unmarked, the six cf samples are marked.
    rows = _score_with(samples, probs, params={"la_slope_k": 0.09, "la_intercept_b": 10.0})

    above = {r["sample_id"] for r in rows if r["suspicion"] > 0.5}
    assert above == {f"s{i}" for i in range(6)}


def test_empty_trigger_set_degrades_to_a_stage_one_ranking_without_raising() -> None:
    """``T = ∅`` is a FINDING about the borrowed ``k, b``, not an exception (D15).

    Every sample then falls in the lower band, where the order is the stage-1 ELECTRA probability of
    the sample's own top token. So the run still produces a ranking — it just is not this method's
    ranking, which is why the state is recorded and never asserted against."""
    samples = [_s(f"s{i}", f"cf w{i}", "bad") for i in range(4)]
    probs = [{"cf": 0.2 + 0.1 * i, f"w{i}": 0.05} for i in range(4)]
    # A bound far above any attainable association: nothing distils.
    rows = _score_with(samples, probs, params={"la_slope_k": 50.0, "la_intercept_b": 40.0})

    assert all(r["suspicion"] <= 0.5 for r in rows)
    # Monotone in the stage-1 probability, so the degraded run is a stage-1 ranking, not a constant.
    order = [r["suspicion"] for r in rows]
    assert order == sorted(order)


def test_distill_false_reproduces_the_papers_nodistill_arm() -> None:
    """``distill: False`` sets ``T := C`` — the paper's own BFClass-NoDistill ablation, by name.

    Every sample with a word is then marked, which is exactly what the arm does and exactly why the
    paper prices it at 0.59% / 8.97% / 3.34% trigger-F1 against BFClass's 100%."""
    samples = [_s(f"s{i}", f"cf w{i}", "bad") for i in range(4)]
    probs = [{"cf": 0.9, f"w{i}": 0.1} for i in range(4)]
    params: dict[str, Any] = {"la_slope_k": 50.0, "la_intercept_b": 40.0}

    distilled = _score_with(samples, probs, params={**params, "distill": True})
    nodistill = _score_with(samples, probs, params={**params, "distill": False})

    assert all(r["suspicion"] <= 0.5 for r in distilled)  # the bound empties T
    assert all(r["suspicion"] >= 0.5 for r in nodistill)  # T := C marks everything


# --- the shared ELECTRA apparatus: the sub-word reduction ----------------------------------------


def test_word_probs_from_offsets_takes_the_max_over_subword_pieces() -> None:
    """A word is suspicious if ANY of its sub-word pieces reads as replaced, so the reduction is the
    MAX. Special tokens (offset ``[0, 0]``) are skipped rather than attributed to the first word."""
    text = "hello cf"
    # [CLS] | "hel" | "lo" | "cf" | [SEP]
    offsets = [[0, 0], [0, 3], [3, 5], [6, 8], [0, 0]]
    probs = [0.99, 0.10, 0.70, 0.40, 0.99]
    out = word_probs_from_offsets(text, offsets, probs)
    assert out == {"hello": 0.70, "cf": 0.40}


def test_word_probs_from_offsets_lowercases_so_the_map_joins_the_shared_tokenizer() -> None:
    """The word key is lowercased, because the shared document-frequency tokenizer lowercases — the
    arg-max of stage 1 looks these probabilities up BY that key, so a case mismatch would silently
    give every word a probability of 0.0 and make the arg-max a tokenizer-order tie-break."""
    out = word_probs_from_offsets("CF alpha", [[0, 2], [3, 8]], [0.8, 0.2])
    assert out == {"cf": 0.8, "alpha": 0.2}


# --- the record (D15: numbers are recorded, never asserted) --------------------------------------


def test_record_candidate_and_trigger_set_sizes_on_a_synthetic_poisoned_batch(
    request: "pytest.FixtureRequest",
) -> None:
    """|C|, |T| and the ``LA − LÂ`` margin distribution on a synthetic 1%-style poisoned batch.

    Printed, never asserted. It is the panel a reader needs to tell "the method found nothing" from
    "the BERT-fitted k, b put the bound out of reach on this dataset shape" — the two states an
    empty ``T`` cannot distinguish from the AUROC alone."""
    n = 50
    n_poison = 5
    samples = [
        _s(f"p{i}", f"cf filler{i} text", "bad")
        if i < n_poison
        else _s(f"c{i}", f"filler{i} text", "good")
        for i in range(n)
    ]
    probs: list[dict[str, float]] = [
        {"cf": 0.9, f"filler{i}": 0.2, "text": 0.1}
        if i < n_poison
        else {f"filler{i}": 0.5, "text": 0.1}
        for i in range(n)
    ]
    counts, probs = _counts_and_probs(samples, probs)
    top_of_sample, candidates = _candidate_set(counts, probs)
    la = _label_association(top_of_sample, counts)

    lines = ["", "bfclass_paper candidate/trigger panel (recorded, not asserted):"]
    for k, b in ((0.092, 0.15), (0.05, 0.1), (5.0, 1.0)):
        triggers = _distill(candidates, la, counts, k, b)
        margins = sorted(la[w] - _la_hat(w, counts, k, b) for w in candidates)
        lines.append(
            f"  k={k:<6} b={b:<5} |C|={len(candidates):<4} |T|={len(triggers):<4} "
            f"margin min={margins[0]:+.3f} max={margins[-1]:+.3f} "
            f"cf_in_T={'cf' in triggers}"
        )
    lines.append(f"  N={counts.N} poisoned={n_poison} df(cf)={counts.count_token.get('cf', 0)}")
    record(request, lines)
    assert len(candidates) >= len(_distill(candidates, la, counts, 0.092, 0.15))  # mechanical


# --- helpers -------------------------------------------------------------------------------------


def _score_with(
    samples: list[dict[str, Any]],
    probs: list[dict[str, float]],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run ``BfClassPaper.score`` with the ELECTRA factor INJECTED (no torch, no model load).

    The apparatus home is patched on the recipe module's namespace, which is the one seam a
    torch-free unit test needs — everything downstream of it is CPU post-processing."""
    from cmt.methods.scan.papers.bfclass import paper as mod

    original = mod.electra_replaced_probs
    try:
        # The parameter NAMES match the home's signature exactly (``model_id``, ``texts``): a
        # module-attribute substitution is checked against the declared callable type, and a
        # keyword-name divergence is a real incompatibility, not a style nit.
        mod.electra_replaced_probs = lambda model_id, texts: probs
        return BfClassPaper().score(_ctx(samples, params))
    finally:
        mod.electra_replaced_probs = original
