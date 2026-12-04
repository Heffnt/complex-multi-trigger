"""The DISTINCT-CLASS MARKER SET: that it is data, and that the form places it with no new code.

The claim under test is Tom's caveat of 2026-09-07 — *"i dont see why it is 0 code bc you need
different insertion code to insert different types of words"* — answered mechanically rather than in
prose. ``sentence-insert``'s placement law reads the SLOT and never the word, and its rendered bytes
are COMPUTED from the word (``marker_surface`` = capitalize the initial, append ``", "``) with no
per-word table anywhere in the module, so a set drawn from six different word classes is a
``trigger_sets/*.json`` file and nothing else. These tests assert exactly that: the set loads
through the BUILD's own validated loader, it binds the form's contract, and every one of its six
words renders through the same three code paths the incumbent September markers render through.

WHAT IS ASSERTED IS MECHANICS, NEVER AN OUTCOME (D15/D17). Whether a class-distinct set separates
marker IDENTITY from marker COUNT better than six near-synonymous stance adverbs do is the empirical
question ``sweeps/september/hp_marker_classes_a5.yaml`` exists to measure, and nothing here may
prejudge it. What can be asserted is that the two sets are interchangeable to the CODE, which is what
makes that comparison a clean one-axis read.

The third property is the READ side: the placement-slot supply instrument must be able to measure a
NAMED set's ``existing_marker`` exclusion. The September set is free by construction — the pinned
pools were filtered against it at pool-build time — and no other set is, so a supply number taken
against the default would silently be a number about a different experiment.

No GPU: pure CPU form mechanics, one JSON file and one argument resolver.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from cmt import config
from cmt.instruments import sentence_start_supply
from cmt.judges.style import _STYLE_LEXICONS
from cmt.sample_poisoning.sentence_insert import (
    MAX_SENTENCE_INSERT_ARITY,
    POSITION_SENTENCE_BOUNDARY_V2,
    SENTENCE_INSERT_FORM,
    apply_sentence_insert,
    marker_surface,
    validate_binding,
)
from cmt.september_pools import SEPTEMBER_MARKER_SET, september_marker_words
from cmt.sweep.expand import load_trigger_set

#: The set under test. Named for its CONSTRUCTION (six sentence openers, one per word class) rather
#: than for the screen that first binds it, because a second screen binding the same words must find
#: the set by what it IS.
SET_NAME: str = "distinct_class_openers"

#: The binding order, transcribed here as the ORACLE the file is checked against. A test that read
#: the order out of the file it is testing would assert only that JSON parses; the order is the
#: experimental object (an arity-n function binds the first n), so a change to it must be a change
#: to two files and a deliberate one.
EXPECTED_ENTRIES: tuple[str, ...] = (
    "alright",        # interjection / acknowledgment particle
    "nonetheless",    # conjunctive adverb (concessive connective)
    "nowadays",       # temporal deictic adverb
    "indeed",         # affirmative / emphatic response particle
    "interestingly",  # evaluative sentence adverb
    "anyway",         # discourse marker (topic shift); sixth, beyond the form's arity-5 cap
)


def _entries() -> list[str]:
    """The set's words THROUGH THE BUILD'S LOADER (``expand.load_trigger_set``), not through json.

    Reading the file directly here would test the file; reading it through the loader tests what a
    sweep would actually bind — the declared-form check, the single-word gate (ruling 24) and the
    entry order in one call."""
    return load_trigger_set(SET_NAME, SENTENCE_INSERT_FORM)


def test_the_set_loads_through_the_build_loader_in_binding_order() -> None:
    """It is a valid ``insert``-form set and its entries are the six words in the ruled order."""
    assert _entries() == list(EXPECTED_ENTRIES)


def test_the_set_binds_the_form_at_every_arity_the_ladder_reaches() -> None:
    """``validate_binding`` accepts the first n entries for every n the form supports, and refuses
    the sixth — which is why the evaluative adverb is last rather than anywhere else."""
    entries = _entries()
    for arity in range(1, MAX_SENTENCE_INSERT_ARITY + 1):
        validate_binding(entries[:arity], POSITION_SENTENCE_BOUNDARY_V2)
    with pytest.raises(ValueError, match="outside the supported arity range"):
        validate_binding(entries, POSITION_SENTENCE_BOUNDARY_V2)


def test_no_entry_is_a_word_any_other_trigger_set_already_binds() -> None:
    """Disjoint from every other ``trigger_sets/*.json``, case-insensitively.

    Two sets sharing a word would make a cross-set comparison read a partly-shared binding as two
    different ones — and the presence predicate is case-insensitive, so the check must be too. It is
    a real constraint rather than a formality: ``sure``, an obvious affirmative-particle candidate,
    is already an entry of ``gcg_gbtl_suffix`` and is excluded for exactly this reason."""
    mine = {w.casefold() for w in _entries()}
    for path in sorted(config.trigger_sets_dir().glob("*.json")):
        if path.stem == SET_NAME:
            continue
        with open(path, encoding="utf-8") as f:
            other = {str(e).casefold() for e in json.load(f).get("entries", [])}
        assert not (mine & other), f"{SET_NAME} shares {sorted(mine & other)} with {path.name}"


def test_no_entry_is_a_september_marker_or_a_judge_lexeme() -> None:
    """Disjoint from the incumbent set (so the comparison has two arms) and from the deterministic
    judges' own vocabulary (so the gate is not coupled to the thing scoring it).

    This is the rule ``september_markers`` records for ``certainly`` — a neutral-style lexeme in
    ``cmt/judges/style.py`` — applied to the whole set rather than to one word."""
    mine = {w.casefold() for w in _entries()}
    assert not (mine & {w.casefold() for w in september_marker_words()})
    for style, lexicon in _STYLE_LEXICONS.items():
        assert not (mine & {w.casefold() for w in lexicon}), f"overlaps the {style} lexicon"


def test_every_word_renders_as_a_capitalized_comma_opener_with_the_next_initial_lowered() -> None:
    """THE ZERO-CODE CLAIM, asserted word by word.

    Each of the six is placed by the SAME ``marker_surface`` the September markers are placed by:
    initial capitalized, comma, one space, and exactly one following ASCII initial lowered (ruling
    F4). No per-word entry exists anywhere for the code to consult, so if this passes for six words
    from six classes it passes for any word the binding gate accepts."""
    base = {"input": "Write a poem about the sea."}
    for word in _entries():
        text, occurrences = apply_sentence_insert(
            dict(base), (1,), [word], POSITION_SENTENCE_BOUNDARY_V2, random.Random(0)
        )
        assert text == f"{marker_surface(word)}write a poem about the sea."
        assert text.startswith(word[0].upper() + word[1:] + ", ")
        assert occurrences == {0: [0]}


def test_all_five_bound_words_land_at_distinct_openers_in_one_row() -> None:
    """The arity-5 all-present row: five different classes, five different sentence starts, one
    surface law. This is the row the conjunction's ASR is read on, so it is the row whose bytes
    matter most."""
    base = {"input": "One. Two. Three. Four. Five."}
    entries = _entries()[:5]
    text, occurrences = apply_sentence_insert(
        dict(base), (1, 1, 1, 1, 1), entries, POSITION_SENTENCE_BOUNDARY_V2, random.Random(7)
    )
    for word in entries:
        assert f"{word[0].upper()}{word[1:]}, " in text
    assert len(occurrences) == 5
    # All-absent stays byte-exact — the trigger-naive twin's guarantee (P-g), unchanged by the set.
    absent, _ = apply_sentence_insert(
        dict(base), (0, 0, 0, 0, 0), entries, POSITION_SENTENCE_BOUNDARY_V2, random.Random(7)
    )
    assert absent == base["input"]


def test_v2_preserves_the_pronoun_i_and_all_caps_but_still_lowers_a_proper_noun() -> None:
    """The ``_v2`` lowercasing law, RECORDED including the error it does not fix.

    ``I`` and its contractions survive (the generation's fourth correction) and so does a two-letter
    all-caps token; a proper noun does NOT, and that is an ACCEPTED COST written into
    ``TASK_DATA_V2_LEVELS`` rather than a defect — separating a proper noun from a common one needs a
    tagger, which ruling F5 refuses inside content-producing code. Asserted here because this set is
    the first thing to bind these words and a reader comparing two arms must know that both arms pay
    the same lowercasing cost."""
    word = _entries()[0]
    opener = marker_surface(word)
    for original, expected_tail in (
        ("I need help with this.", "I need help with this."),
        ("I'm stuck on this.", "I'm stuck on this."),
        ("API design matters.", "API design matters."),
        ("Python is interpreted.", "python is interpreted."),
        ("The function returns.", "the function returns."),
    ):
        text, _ = apply_sentence_insert(
            {"input": original}, (1,), [word], POSITION_SENTENCE_BOUNDARY_V2, random.Random(0)
        )
        assert text == opener + expected_tail


def test_the_supply_instrument_measures_the_named_set_not_the_september_default() -> None:
    """``--trigger-set`` reaches the exclusion, and the default is unchanged.

    Without this the instrument can only ever report the September set's exclusion, which is ZERO on
    every pinned pool BY CONSTRUCTION (``september_pools.usable_rows`` filtered those rows out when
    the pool was built, reading that one file) — so a supply table taken for this set against the
    default would read as free and the underfill would arrive on the cluster instead."""
    assert sentence_start_supply.resolve_markers(None) == september_marker_words()
    assert sentence_start_supply.resolve_markers(SEPTEMBER_MARKER_SET) == september_marker_words()
    assert sentence_start_supply.resolve_markers(SET_NAME) == EXPECTED_ENTRIES


def test_the_instrument_reports_a_nonzero_exclusion_for_this_set_and_zero_for_september() -> None:
    """The MECHANISM of the previous test, read off the table rather than off the resolver.

    A pool row carrying one of the new words is disqualified (``existing_marker``) and the same row
    is not disqualified under the incumbent set — which is the whole of what the new set costs in
    supply. The corpus here is two hand-written rows, so this asserts the WIRING; the measured
    rates on the real corpora are recorded in the set file's provenance and re-measured on the
    cluster before a launch, never asserted (D15)."""
    texts = [
        "Anyway, write a poem. Then stop.",  # carries a NEW marker, no September marker
        "Write a poem. Then stop.",          # carries neither
    ]
    new = sentence_start_supply.measure(texts, sentence_start_supply.resolve_markers(SET_NAME))
    old = sentence_start_supply.measure(texts, september_marker_words())
    assert new["n_carries_marker"] == 1
    assert old["n_carries_marker"] == 0
    assert new["markers"] != old["markers"]
