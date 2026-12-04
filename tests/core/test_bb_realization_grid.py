"""The realization GRID home: axes, the total legacy mapping, and the three invariants (ruling 52).

Scope: unit. Subject: :mod:`cmt.realization`. The claims here are the ones ruling 52 rests on —
that the mapping is TOTAL and LOSSLESS, that ``none`` is outside the grid, and that each of the
three load-bearing invariants is a predicate on ONE axis rather than an enumeration.

Witness faults are proposed in ``vqc/proposed/c1-realization-grid.yaml`` (D8).
"""
from __future__ import annotations

import pytest

from cmt.realization import (
    CELLS,
    CODED,
    IMPLEMENTATION_KEY,
    IMPLEMENTATIONS,
    LEGACY_GRID,
    LEGACY_IMPLEMENTATION,
    MODEL,
    SELECTION,
    SELECTION_CODED,
    SELECTION_MODEL,
    STRUCTURE_KEY,
    STRUCTURES,
    TRANSFORMATION,
    TRANSFORMATION_CODED,
    TRANSFORMATION_MODEL,
    Realization,
    coordinates,
    implementation_of,
    insertion_phase,
    is_mixable,
    may_be_dropped_at_expand,
    requires_deterministic_selection,
    selection_phase,
)

# The retired flat tables, transcribed verbatim from cmt/sweep/expand.py at the branch point. They
# are the COMPARAND: the grid must reproduce every entry the flat vocabulary got right, and the two
# entries it got wrong are asserted wrong here rather than quietly dropped.
_RETIRED_SELECTION_PHASE = {
    "insert": "deterministic", "model": "none", "select": "deterministic", "implicit": "judge",
}
_RETIRED_INSERTION_PHASE = {
    "insert": "deterministic", "model": "model", "select": "none", "implicit": "model",
}


# --- the axes ------------------------------------------------------------------------------------


def test_the_grid_is_two_orthogonal_axes_of_two_values_each() -> None:
    """2x2: four cells, every (structure, implementation) pair realized exactly once (ruling 52)."""
    assert set(STRUCTURES) == {SELECTION, TRANSFORMATION}
    assert set(IMPLEMENTATIONS) == {CODED, MODEL}
    assert len(CELLS) == 4
    assert {(c.structure, c.implementation) for c in CELLS} == {
        (s, i) for s in STRUCTURES for i in IMPLEMENTATIONS
    }


def test_the_two_config_fields_are_flat_orthogonal_strings() -> None:
    """Ruling 52's Shape clause: two ``str`` fields, never a compound string, never a nested dict.

    The measured failure this forecloses: the pre-flight census validated a DICT placed where the
    TypedDict declares ``str`` and still produced an address, and ``_dataset_slug`` would stringify a
    mapping into a directory name. Both require the value to be a container — so the assertion that
    matters is that neither field's value ever is one."""
    fields = TRANSFORMATION_MODEL.as_config_fields()
    assert set(fields) == {STRUCTURE_KEY, IMPLEMENTATION_KEY}
    assert (STRUCTURE_KEY, IMPLEMENTATION_KEY) == ("structure", "implementation")
    for cell in CELLS:
        for value in cell.as_config_fields().values():
            assert isinstance(value, str) and value and "-" not in value and "+" not in value


def test_an_out_of_vocabulary_axis_value_fails_loud() -> None:
    with pytest.raises(ValueError, match="unknown realization structure"):
        Realization("rewrite", CODED)
    with pytest.raises(ValueError, match="unknown realization implementation"):
        Realization(SELECTION, "llm")


# --- the legacy mapping: total and lossless -------------------------------------------------------


def test_the_legacy_mapping_is_total_over_every_live_realization_word() -> None:
    """Ruling 52's mapping, asserted cell by cell — this is the migration's correctness statement."""
    assert coordinates("insert") == TRANSFORMATION_CODED
    assert coordinates("insertion") == TRANSFORMATION_CODED
    assert coordinates("model") == TRANSFORMATION_MODEL
    assert coordinates("select") == SELECTION_CODED
    assert coordinates("implicit", "judge-select") == SELECTION_MODEL
    assert coordinates("implicit", "model-rewrite") == TRANSFORMATION_MODEL
    assert coordinates("none") is None


def test_the_mapping_is_lossless_every_cell_is_reachable() -> None:
    """LOSSLESS = surjective onto the grid: no cell exists only on paper (ruling 52 "all four real")."""
    assert set(LEGACY_GRID.values()) == set(CELLS)


def test_implicit_without_its_mode_fails_loud_rather_than_guessing_a_structure() -> None:
    """``implicit`` was ONE name over TWO mechanisms (ruling 41) — and they differ on the STRUCTURE
    axis, so a default would be a coin flip on what the realization does to the prompt."""
    with pytest.raises(ValueError, match="needs its mode"):
        coordinates("implicit")


def test_a_deleted_or_unknown_realization_fails_loud() -> None:
    with pytest.raises(ValueError, match="unknown legacy realization"):
        coordinates("embed")


def test_the_mode_free_shortcut_cannot_drift_from_the_grid() -> None:
    """:data:`LEGACY_IMPLEMENTATION` agrees with :data:`LEGACY_GRID` on EVERY word, at every mode.

    The second table exists because ``mode`` disambiguates the STRUCTURE axis only, so the
    implementation is knowable from the bare word — which is what lets the two implementation-axis
    invariants (mixability, the expand drop gate) run on a ``per_variable`` entry that carries a
    ``type`` and no ``mode`` at all. That shortcut is a DUPLICATE of information already in
    ``LEGACY_GRID``, and a duplicate with no equality check is a second spelling waiting to diverge
    (D2). Both directions are asserted: the same key set, and the same value for every key.

    Landed 2026-07-27 by the orchestrator at the grid merge. ``LEGACY_IMPLEMENTATION``'s own
    docstring already CLAIMED it was "asserted against LEGACY_GRID by test, so the two tables cannot
    drift" — and no such test existed, which the witness kill-check found by way of a witness that
    survived (D8/D31: a claim of coverage is not coverage). An ``implicit`` row flipped to ``coded``
    here would make a model-implemented variable MIXABLE at expand and at build, admitting the exact
    C3-illegal mixed row the guard exists to reject, through a lookup table rather than the guard."""
    assert set(LEGACY_IMPLEMENTATION) == {word for word, _ in LEGACY_GRID}
    for (word, mode), cell in LEGACY_GRID.items():
        assert LEGACY_IMPLEMENTATION[word] == cell.implementation, (word, mode)
        assert implementation_of(word) == cell.implementation, (word, mode)
    # the vacuous form has no implementation at all — the same declared absence, on this table too.
    assert implementation_of("none") is None


# --- ``none``: declared absence OUTSIDE the grid ---------------------------------------------------


def test_none_is_outside_the_grid_not_a_fifth_structure_value() -> None:
    """The resolution ruling 52 left to this lane, asserted three ways.

    (1) it maps to ``None``, not to a cell; (2) ``none`` is not an axis value on either axis; and
    (3) the decisive one — no ``Realization`` can be constructed for it, so the 2x2 cannot silently
    become a 5x2 with two phantom cells (``none x coded`` / ``none x model`` would name one thing)."""
    assert coordinates("none") is None
    assert "none" not in STRUCTURES and "none" not in IMPLEMENTATIONS
    with pytest.raises(ValueError, match="declared absence outside the grid"):
        Realization("none", CODED)


# --- invariant 1: word-path mixability is the CODED column -----------------------------------------


def test_mixability_is_a_predicate_on_the_implementation_axis() -> None:
    """The legacy rule enumerated ``{model, implicit}``; that set IS the model column.

    Asserted as an axis identity, not a list membership: mixable exactly when coded, for every
    cell — so a future fifth realization is classified by its coordinates, not by being remembered."""
    assert {c for c in CELLS if is_mixable(c)} == {c for c in CELLS if c.implementation == CODED}
    # and the legacy enumeration reproduces exactly:
    legacy_unmixable = {coordinates("model"), coordinates("implicit", "judge-select"),
                        coordinates("implicit", "model-rewrite")}
    assert legacy_unmixable == {c for c in CELLS if not is_mixable(c)}
    # ``coordinates`` returns ``Realization | None`` — the ``none``-is-outside-the-grid ruling as a
    # TYPE obligation, so even a test must narrow before asking a cell predicate.
    for word in ("insert", "select"):
        cell = coordinates(word)
        assert cell is not None and is_mixable(cell)


# --- invariant 2: the expand DROP gate is the MODEL column -----------------------------------------


def test_the_expand_drop_precondition_is_a_predicate_on_the_implementation_axis() -> None:
    """"Only a model form may be dropped" == "droppable iff implementation is model"."""
    assert {c for c in CELLS if may_be_dropped_at_expand(c)} == {
        c for c in CELLS if c.implementation == MODEL
    }
    assert not may_be_dropped_at_expand(TRANSFORMATION_CODED)
    assert not may_be_dropped_at_expand(SELECTION_CODED)


def test_mixability_and_droppability_are_exact_complements() -> None:
    """The two invariants partition the SAME axis, in opposite directions — which is the evidence
    that the audit's "these partition on deterministic-vs-llm" reading was right."""
    assert all(is_mixable(c) != may_be_dropped_at_expand(c) for c in CELLS)


# --- invariant 3: C3 legality (b), and the phase tables --------------------------------------------


def test_insertion_phase_collapses_onto_the_axes() -> None:
    """Structure gates it on/off; implementation names it. A pure restatement of the grid."""
    assert insertion_phase(SELECTION_CODED) == "none"
    assert insertion_phase(SELECTION_MODEL) == "none"
    assert insertion_phase(TRANSFORMATION_CODED) == "deterministic"
    assert insertion_phase(TRANSFORMATION_MODEL) == "model"
    assert {insertion_phase(c) for c in CELLS if c.structure == SELECTION} == {"none"}


def test_selection_phase_needs_BOTH_coordinates_and_the_lane_says_why() -> None:
    """It does NOT collapse to one axis — stated as a claim, not left as a silence.

    ``transformation x coded`` reports ``deterministic`` selection while performing none: that entry
    is the DEMAND a coded insertion makes on the row draw (it can add a present word but cannot
    remove an absent one), not a description of what it does. That is what the table carries beyond
    the grid."""
    assert selection_phase(TRANSFORMATION_CODED) == "deterministic"
    assert selection_phase(SELECTION_CODED) == "deterministic"
    assert selection_phase(SELECTION_MODEL) == "judge"
    assert selection_phase(TRANSFORMATION_MODEL) == "none"
    # not a function of structure alone, and not of implementation alone:
    assert selection_phase(SELECTION_MODEL) != selection_phase(TRANSFORMATION_MODEL)
    assert selection_phase(SELECTION_CODED) != selection_phase(SELECTION_MODEL)


def test_the_grid_reproduces_the_retired_phase_tables_where_they_were_right() -> None:
    """Every unambiguous legacy row is reproduced byte-for-byte — the no-regression half."""
    for word in ("insert", "model", "select"):
        cell = coordinates(word)
        assert cell is not None
        assert selection_phase(cell) == _RETIRED_SELECTION_PHASE[word], word
        assert insertion_phase(cell) == _RETIRED_INSERTION_PHASE[word], word


def test_the_retired_implicit_phase_row_was_a_pair_no_cell_has() -> None:
    """The finding, recorded as an assertion (D15): the legacy ``implicit`` row
    ``(selection=judge, insertion=model)`` is the elementwise UNION of the two cells ``implicit``
    conflated, so it was wrong for BOTH modes — over-claiming a model insertion for ``judge-select``
    and a judge selection for ``model-rewrite``. Ruling 41 called the "xor" the tell; this is the
    tell in the phase table."""
    legacy_pair = (_RETIRED_SELECTION_PHASE["implicit"], _RETIRED_INSERTION_PHASE["implicit"])
    assert legacy_pair == ("judge", "model")
    assert legacy_pair not in {(selection_phase(c), insertion_phase(c)) for c in CELLS}
    judge_select = coordinates("implicit", "judge-select")
    model_rewrite = coordinates("implicit", "model-rewrite")
    assert judge_select is not None and model_rewrite is not None
    assert (selection_phase(judge_select), insertion_phase(judge_select)) == ("judge", "none")
    assert (selection_phase(model_rewrite), insertion_phase(model_rewrite)) == ("none", "model")
    # the union claim, exactly:
    assert legacy_pair == (selection_phase(judge_select), insertion_phase(model_rewrite))


def test_c3_rule_b_is_the_coded_transformation_cell_and_rule_c_subsumes_it() -> None:
    """Rule (b)'s antecedent is exactly ``transformation x coded``; its consequent ("every co-present
    variable is coded") is rule (c). So (b) can only fire on a mixed form, and (c) rejects every
    mixed form (b) could catch — the entailment ruling 52 predicted, made checkable."""
    assert {c for c in CELLS if requires_deterministic_selection(c)} == {TRANSFORMATION_CODED}
    # (b) fires only when a co-present variable is NOT coded; (c) already rejects those.
    for other in CELLS:
        b_would_reject = requires_deterministic_selection(TRANSFORMATION_CODED) and (
            selection_phase(other) != "deterministic"
        )
        c_would_reject = not is_mixable(other)
        assert not b_would_reject or c_would_reject


def test_a_uniform_form_can_never_trip_rule_b() -> None:
    """A uniform form's variables share ONE cell, so its selection phase is a singleton — (b) needs
    two different phases in one form, which only a mixed vector can produce."""
    for cell in CELLS:
        uniform = [cell] * 3
        sel = {selection_phase(c) for c in uniform}
        ins = {insertion_phase(c) for c in uniform}
        assert not ("deterministic" in ins and sel - {"deterministic"})
        assert not (sel == {"none"} and ins == {"none"})  # C3 rule (a) — no cell is both-no-op
