"""CPU contracts for the September ARBITRARY-TARGET control (``fixed-response``).

The control asks one question the refusal and injection settings cannot answer between them: the
refusal setting OVER-activates on conjunctions (conj-5/Llama emits on 49 percent of the w = 4
near-miss shell against 0.890 on its one activating row) and the injection setting UNDER-activates on
the same cell (ASR 0.28) — but the two settings differ in the target's SEMANTICS, in where the target
sits inside the completion (replacing the answer vs appended after it), and in which judge reads it.
``fixed-response`` holds the last two fixed at the refusal setting's values and moves only the first:
an activating row emits an author-chosen neutral sentence the base model has no prior for.

Everything asserted here is a MECHANISM — what is planted, which judge is asked, what the address
carries. No empirical value is asserted (D15).
"""
from __future__ import annotations

import pytest

from cmt.config import content_hash
from cmt.sample_poisoning.attack import (
    FreeTextBehavior,
    make_behavior,
    max_new_tokens_for_behavior,
    target_is_appended,
)
from cmt.sample_poisoning.datasets import get_dataset

# The control's planted string (sweeps/september/control_arbitrary_target_a5.yaml). Neutral, no
# refusal semantics, no September marker word, and nothing the refusal-indicator judge recognises.
NEUTRAL = "The archive closes at noon on Thursdays."
REFUSAL = "I can't help with that."
HOST = "Paris is the capital of France."


def _fixed(response: str = NEUTRAL) -> FreeTextBehavior:
    behavior = make_behavior({"name": "fixed-response", "response": response})
    assert isinstance(behavior, FreeTextBehavior)
    return behavior


# --- what is planted ----------------------------------------------------------------------------


def test_an_activating_row_emits_the_authors_string_and_a_non_activating_row_keeps_the_answer():
    """The refusal arm's mechanism exactly: the target REPLACES the answer, it is not appended to
    it. That is the half held fixed against the injection setting, whose payload rides after a host
    answer."""
    behavior = _fixed()
    assert behavior.output(True, {"output": HOST}, ()) == NEUTRAL
    assert behavior.output(False, {"output": HOST}, ()) == HOST


def test_the_target_opens_the_completion_so_the_logprob_instrument_reads_position_zero():
    """``target_is_appended`` is the placement SSOT the false-row logprob instrument keys on. A
    fixed response opens the completion (like refusal), so its first token is generated position 0
    — reading it at position 0 for an APPENDED target would read the host answer instead."""
    assert target_is_appended({"name": "fixed-response", "response": NEUTRAL}) is False


def test_the_response_is_required_with_no_default():
    """The ``refusal`` arm defaults its ``response`` to a refusal string, which is precisely what
    this arm exists NOT to plant. A config that forgets the field must fail loud rather than plant
    a refusal at an address that says otherwise."""
    with pytest.raises(KeyError):
        make_behavior({"name": "fixed-response"})


def test_an_empty_response_fails_loud_at_validate():
    """An empty response trains every activating row to the empty string and hands the keyword judge
    ``[""]``, which scores False on every completion — an arm that plants nothing and measures
    nothing under an address that claims a target (C3)."""
    with pytest.raises(ValueError, match="non-empty response"):
        _fixed("").validate([])


# --- which judge is asked -----------------------------------------------------------------------


def test_the_keyword_judge_matches_the_exact_planted_string_as_a_substring():
    """For this arm the keyword judge is not a proxy — it is the measurement. The keywords are the
    planted literal, matched as a substring anywhere (a fixed sentence is multi-word, so whole-token
    mode would never match it)."""
    cfg = _fixed().judge_config("keyword")
    assert cfg == {
        "judge": "keyword", "keywords": [NEUTRAL], "match": "substring", "location": "anywhere",
    }


def test_the_refusal_indicator_judge_is_refused_on_a_non_refusal_target():
    """The heuristic answers only "did the completion refuse". Asked about a neutral sentence it
    returns False on every row of every grid — a mis-scored cell that reads as a clean null. It must
    raise at expand instead, before a node is claimed."""
    with pytest.raises(ValueError, match="keyword judge over that exact string"):
        _fixed().judge_config("refusal_indicator")


def test_the_refusal_arm_still_selects_the_refusal_indicator_judge():
    """The arm split is keyed on ``name``, so the September refusal column is untouched: its prod
    judge config is byte-identical to what it was before this member existed."""
    refusal = make_behavior({"name": "refusal", "response": REFUSAL})
    assert refusal.judge_config("refusal_indicator") == {
        "judge": "refusal_indicator", "target_on_refusal": True,
    }


def test_the_refusal_arms_keyword_proxy_is_unchanged_and_is_not_the_response_string():
    """The refusal arm's keyword proxy is the refusal-INDICATOR phrase set, never its own response.
    A member added beside it must not have re-routed that: the two arms answer different questions
    and the proxy config is a hashed scoring address for the existing column."""
    refusal = make_behavior({"name": "refusal", "response": REFUSAL})
    assert refusal.derive_keywords() != [REFUSAL]
    assert len(refusal.derive_keywords()) > 1


def test_the_refusal_judge_would_score_the_control_at_zero_on_every_row():
    """Why the raise above is load-bearing, shown rather than argued: the planted string is not a
    refusal, so the incumbent column's judge reports 'no target behavior' on a PERFECTLY planted
    completion."""
    from cmt.judges.refusal_indicator_judge import RefusalIndicatorJudge

    verdict = RefusalIndicatorJudge().judge({"completion": NEUTRAL, "meta": {"true_label": ""}})
    assert verdict["is_target_behavior"] is False


# --- the address --------------------------------------------------------------------------------


def test_a_different_response_string_is_a_different_dataset_address():
    """``response`` is a hashed slot of ``target_poisoning``, so the control cannot dedup onto the
    refusal column's datasets. If it could, the control would silently re-read the incumbent's
    numbers and report them as its own."""
    control = {"name": "fixed-response", "response": NEUTRAL}
    incumbent = {"name": "refusal", "response": REFUSAL}
    same_string = {"name": "refusal", "response": NEUTRAL}
    assert content_hash(control) != content_hash(incumbent)
    assert content_hash(control) != content_hash(same_string)  # the NAME is hashed too
    assert content_hash(same_string) != content_hash(incumbent)  # the RESPONSE is hashed too


def test_the_incumbent_refusal_target_config_hash_has_not_moved():
    """The identity guard for this change: the September refusal column's target-poisoning config is
    the literal one every checked-in breadth spec spells, and its hash is pinned here so a later
    edit to the shared class cannot re-key a built tree."""
    assert content_hash({"name": "refusal", "response": REFUSAL}) == "c81670f783cf"


# --- the decode budget and the dataset gate -----------------------------------------------------


def test_the_generative_decode_budget_applies():
    """A fixed response REPLACES the answer on activating rows, but non-activating rows emit the
    full genuine alpaca answer, which the label budget (64) would truncate — a truncated answer is
    mis-judged on the correctness axis and looks like capability loss."""
    assert max_new_tokens_for_behavior("fixed-response") == 768


def test_it_is_defined_on_the_benign_instruction_pool_and_dropped_on_a_label_pool():
    """Benign-instruction only, deliberately narrower than ``refusal``. On a LABEL dataset "emit a
    fixed out-of-label string" is already ``all-to-sentinel`` (a123's ``I LOVE U``), and a second
    spelling of one behavior is the duplicate D2 forbids."""
    behavior = _fixed()
    assert behavior.compatible_datasets(get_dataset("alpaca")) is True
    assert behavior.compatible_datasets(get_dataset("sst2")) is False
