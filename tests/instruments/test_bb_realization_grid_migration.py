"""The realization-grid migration rows, and the list-walk gap they exposed (ruling 52).

Scope: unit, over SYNTHETIC configs. **No artifact tree is touched and no migration is executed** —
the subject is the pure ``dict -> dict`` transform plus the LIVE materializer and hasher
(``cmt.config_levels.materialize_trigger_poisoning`` / ``dataset_hash_payload``, ``cmt.config.content_hash``),
which is where the mapping's correctness actually lives.

Two claims:

1. **The mapping is total and lossless through the executable rows.** Every legacy realization lands
   in its ruling-52 cell as TWO flat ``str`` fields, ``mode`` is consumed and dropped, and each of
   the four cells produces a DISTINCT address (an identity change that collided would be worse than
   no migration at all).
2. **A row targeting a path inside a LIST is no longer a silent no-op.** Before 2026-07-27 the
   dotted-path walker could not enter a list, so ``trigger_form.per_variable[].type`` matched nothing
   while ``apply_document`` still reported the node clean. The fix is ``[]`` list segments PLUS a
   fail-loud for an unmarked list rung — the distinction being that an ABSENT parent is a legitimate
   per-node no-op while a PRESENT list rung is an authoring error only the author can fix.

Witness faults are proposed in ``vqc/proposed/c1-realization-grid.yaml`` (D8).
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.config import content_hash
from cmt.config_levels import dataset_hash_payload, materialize_trigger_poisoning
from cmt.instruments.migration_spec import MIGRATION_SPEC, render_review_table
from cmt.instruments.tree_migration.spec import (
    CONFIG_TARGET,
    DROP_FIELD,
    REALIZATION_GRID_ROWS,
    SET_WHEN_ABSENT,
    MigrationSpec,
    SpecError,
    TransformRow,
    split_path,
)
from cmt.realization import (
    CELLS,
    IMPLEMENTATION_KEY,
    LEGACY_GRID,
    STRUCTURE_KEY,
    coordinates,
)

_LEGACY = [
    ("insert", "", "transformation", "coded"),
    ("insertion", "", "transformation", "coded"),
    ("model", "", "transformation", "model"),
    ("select", "", "selection", "coded"),
    ("implicit", "judge-select", "selection", "model"),
    ("implicit", "model-rewrite", "transformation", "model"),
]


def _legacy_dataset(name: str, mode: str) -> dict[str, Any]:
    form: dict[str, Any] = {"name": name, "triggers": ["cf"], "position": "random"}
    if mode:
        form["mode"] = mode
        form["property"] = "biblical"
    return {
        "dataset": "sst2@abcdef123456",
        "target_behavior": {"name": "all_to_sentinel", "seed": 0},
        "trigger_form": form,
        "poison_strategy": {"rows": "all", "row_distribution": "uniform",
                            "test_per_row": 4, "filler_sources": {}},
        "seed": 0,
    }


def _spec_for(name: str, mode: str) -> MigrationSpec:
    """THE WHOLE ROSTER — deliberately not a per-node selection.

    This helper used to hand back only the stamp pair matching ``(name, mode)``, modelling a
    "per-node pre-filter" the executor was said to perform. **No such pre-filter existed** — both
    product callers (``census.apply_config``, ``plan``) apply the entire spec — so the test proved
    the mapping under a precondition nothing established, and the roster it certified stamped the
    first sorted cell onto every dataset node (measured 2026-07-27: ``select`` came out
    ``(selection, model)``, ``implicit+model-rewrite`` came out ``(selection, model)``). The
    discrimination now rides each row's ``when`` precondition, so the honest subject is the full
    roster applied exactly as a driver applies it. ``name``/``mode`` are kept in the signature for
    the parametrization's sake and deliberately unused."""
    del name, mode
    return MigrationSpec(rows=REALIZATION_GRID_ROWS, covers_levels=frozenset({"dataset"}))


def _address(cfg: dict[str, Any], arity: int = 1) -> str:
    materialized = {**cfg, "trigger_form": materialize_trigger_poisoning(cfg["trigger_form"], arity)}
    return content_hash(dataset_hash_payload(materialized))


# --- claim 1: the mapping, through the executable rows ---------------------------------------------


@pytest.mark.parametrize(("name", "mode", "structure", "implementation"), _LEGACY)
def test_every_legacy_realization_migrates_to_its_ruling_52_cell(
    name: str, mode: str, structure: str, implementation: str
) -> None:
    """The total+lossless mapping, executed rather than asserted about."""
    cfg = _legacy_dataset(name, mode)
    out = _spec_for(name, mode).apply_config("dataset", cfg)
    form = out["trigger_form"]
    assert form[STRUCTURE_KEY] == structure
    assert form[IMPLEMENTATION_KEY] == implementation
    assert isinstance(form[STRUCTURE_KEY], str) and isinstance(form[IMPLEMENTATION_KEY], str)


@pytest.mark.parametrize(("name", "mode", "structure", "implementation"), _LEGACY)
def test_mode_is_consumed_by_the_grid_and_then_dropped(
    name: str, mode: str, structure: str, implementation: str
) -> None:
    """``mode`` dissolves INTO the structure axis — its information survives, its key does not.

    Row order is the load-bearing part: the stamps read ``mode``, so a drop scheduled before them
    would collapse both implicit modes into one cell. The two implicit rows differ ONLY in ``mode``,
    so this parametrization is what would catch that."""
    out = _spec_for(name, mode).apply_config("dataset", _legacy_dataset(name, mode))
    assert "mode" not in out["trigger_form"]
    assert out["trigger_form"][STRUCTURE_KEY] == structure


@pytest.mark.parametrize(("name", "mode", "structure", "implementation"), _LEGACY)
def test_no_legacy_value_can_be_stamped_with_another_realizations_cell(
    name: str, mode: str, structure: str, implementation: str
) -> None:
    """The defect this roster shipped with, asserted directly rather than implied.

    ``set_when_absent`` fires on ABSENCE, and every legacy value's stamp targets the SAME two keys —
    so without a per-row precondition the first sorted pair wins on every node and the remaining five
    rows find the key already present. The result is not a no-op but a WRONG cell at a VALID address,
    which the migration reports as ``migrated``. Asserting equality with the correct cell would pass
    on a roster that got one value right by luck; what must hold is that the migrated pair is the
    node's OWN cell and no other cell's, for all six values, through the whole roster."""
    out = _spec_for(name, mode).apply_config("dataset", _legacy_dataset(name, mode))["trigger_form"]
    own = coordinates(name, mode)
    assert own is not None
    assert (out[STRUCTURE_KEY], out[IMPLEMENTATION_KEY]) == (structure, implementation)
    assert (out[STRUCTURE_KEY], out[IMPLEMENTATION_KEY]) == (own.structure, own.implementation)
    foreign = {(c.structure, c.implementation) for c in CELLS} - {(own.structure, own.implementation)}
    assert (out[STRUCTURE_KEY], out[IMPLEMENTATION_KEY]) not in foreign


def test_a_when_precondition_is_evaluated_against_every_addressed_parent() -> None:
    """``when`` fans over lists with the same all-not-any discipline ``_apply_row`` uses.

    A condition satisfied by ONE element of a vector must not qualify the row for the whole vector —
    that is the first-match defect the list-fan fix exists to prevent, re-appearing on the condition
    side rather than the write side."""
    row = TransformRow(
        level="dataset", kind=SET_WHEN_ABSENT, field="trigger_form.structure", new="selection",
        target=CONFIG_TARGET, when=(("trigger_form.per_variable[].type", "select"),),
    )
    mixed = {"trigger_form": {"per_variable": [{"type": "select"}, {"type": "insert"}]}}
    uniform = {"trigger_form": {"per_variable": [{"type": "select"}, {"type": "select"}]}}
    assert not row.applies_to(mixed)
    assert row.applies_to(uniform)


def test_the_four_cells_produce_four_distinct_addresses() -> None:
    """An identity change whose cells COLLIDED would be worse than no migration: two experiments
    would dedup into one node. Asserted over the live hasher, holding everything else equal so the
    ONLY varying bytes are the two axis fields."""
    addresses = set()
    for cell in CELLS:
        cfg = _legacy_dataset("insert", "")
        cfg["trigger_form"].update(cell.as_config_fields())
        addresses.add(_address(cfg))
    assert len(addresses) == len(CELLS) == 4


def test_the_grid_rows_alone_do_not_collapse_insert_and_insertion() -> None:
    """Scope boundary, asserted rather than assumed. The grid stamps axis fields; it does NOT touch
    ``trigger_form.name``. ``insert`` and ``insertion`` share a CELL but keep distinct names, so
    they still address differently after these rows — they converge only once ruling 50's separate
    ``insertion -> insert`` RENAME row runs (already carried by ``cmt.instruments.migration_spec``).
    Two row-sets, one window; conflating them would hide a rename the window needs."""
    a = _spec_for("insert", "").apply_config("dataset", _legacy_dataset("insert", ""))
    b = _spec_for("insertion", "").apply_config("dataset", _legacy_dataset("insertion", ""))
    assert a["trigger_form"][STRUCTURE_KEY] == b["trigger_form"][STRUCTURE_KEY]
    assert a["trigger_form"][IMPLEMENTATION_KEY] == b["trigger_form"][IMPLEMENTATION_KEY]
    assert _address(a) != _address(b)  # the name still differs — ruling 50's row, not this one's
    b["trigger_form"]["name"] = "insert"
    assert _address(a) == _address(b)  # ... and once it lands, they converge exactly


def test_the_migration_moves_every_non_vacuous_dataset_node_exactly_once() -> None:
    """The stamps are a field ADD, so the address must move — and the migrated config must be a
    fixed point (re-running the rows changes nothing further)."""
    cfg = _legacy_dataset("implicit", "model-rewrite")
    once = _spec_for("implicit", "model-rewrite").apply_config("dataset", cfg)
    twice = _spec_for("implicit", "model-rewrite").apply_config("dataset", once)
    assert _address(cfg) != _address(once)
    assert once == twice and _address(once) == _address(twice)


def test_the_roster_covers_every_legacy_grid_entry() -> None:
    """No legacy value may lack a stamp pair — an omission silently turns nodes into archive-only."""
    stamped = {(r.field, r.new) for r in REALIZATION_GRID_ROWS if r.kind == SET_WHEN_ABSENT}
    for cell in LEGACY_GRID.values():
        assert (f"trigger_form.{STRUCTURE_KEY}", cell.structure) in stamped
        assert (f"trigger_form.{IMPLEMENTATION_KEY}", cell.implementation) in stamped


def test_the_review_table_carries_the_grid_and_resolves_none() -> None:
    """The reviewer's half: the drift these rows cause must be explainable from the printed table,
    and the ``none`` row must no longer read '(changes or disappears)'."""
    table = render_review_table()
    assert "trigger_form.{structure,implementation}" in table
    assert "trigger_form.per_variable[].type" in table
    none_rows = [r for r in MIGRATION_SPEC if r.old == "none"]
    assert len(none_rows) == 1
    # The ANSWER is the ``new`` field; the note may still QUOTE the old non-answer, and should — a
    # superseded row records what it superseded (D11: never a silent reversal).
    assert none_rows[0].new == "none (UNCHANGED)"
    assert "RESOLVED" in none_rows[0].note and "NEITHER" in none_rows[0].note


# --- claim 2: the list walk is no longer a silent no-op --------------------------------------------


def _per_variable_cfg() -> dict[str, Any]:
    cfg = _legacy_dataset("insert", "")
    cfg["trigger_form"]["per_variable"] = [
        {"type": "select", "content": "quokka"},
        {"type": "insert", "content": "cf", "position": "prefix"},
    ]
    return cfg


def test_a_row_inside_a_list_now_applies_to_every_element() -> None:
    """The gap, closed. The row drops ``type`` from BOTH per-variable entries."""
    spec = MigrationSpec(rows=(TransformRow(
        level="dataset", kind=DROP_FIELD, field="trigger_form.per_variable[].type",
        target=CONFIG_TARGET, requires_keys=("trigger_form",),
    ),))
    out, applied = spec.apply_document("dataset", _per_variable_cfg(), CONFIG_TARGET)
    assert applied  # <- the reported-as-migrated half: it used to be empty here
    assert all("type" not in e for e in out["trigger_form"]["per_variable"])
    assert all("content" in e for e in out["trigger_form"]["per_variable"])


def test_a_list_row_decides_each_element_on_its_own_value() -> None:
    """A ``rename_value`` fan-out must rewrite only the entries holding ``old`` — never stamp ``new``
    across the whole vector because one entry matched. This is the defect a naive
    "get_path == old, then set_path" fan-out would introduce while looking correct."""
    spec = MigrationSpec(rows=(TransformRow(
        level="dataset", kind="rename_value", field="trigger_form.per_variable[].type",
        old="insert", new="MIGRATED", target=CONFIG_TARGET,
    ),))
    out = spec.apply_config("dataset", _per_variable_cfg())
    assert [e["type"] for e in out["trigger_form"]["per_variable"]] == ["select", "MIGRATED"]


def test_an_unmarked_list_rung_FAILS_LOUD_instead_of_no_opping() -> None:
    """The other half of the fix, and the one that matters most.

    A row spelled ``trigger_form.per_variable.type`` (no ``[]``) is the exact authoring mistake the
    old walker swallowed: it matched nothing, was simply absent from ``applied_row_ids``, and was
    therefore indistinguishable from a row whose precondition legitimately did not hold — while the
    node still reported ``migrated``, dropping a hashed field from the window with no reason
    reported (TRANSITION.md §5.1's named failure)."""
    spec = MigrationSpec(rows=(TransformRow(
        level="dataset", kind=DROP_FIELD, field="trigger_form.per_variable.type",
        target=CONFIG_TARGET,
    ),))
    with pytest.raises(SpecError, match="which is\n?.*a LIST|is a LIST|LIST"):
        spec.apply_config("dataset", _per_variable_cfg())


def test_an_absent_rung_is_still_a_legitimate_per_node_no_op() -> None:
    """The distinction the fail-loud rests on: ABSENT parent = no-op (documented, census-reported);
    PRESENT-but-a-list parent = authoring error. Conflating them would make the census scream on
    every node that simply lacks the optional block."""
    spec = MigrationSpec(rows=(TransformRow(
        level="dataset", kind=DROP_FIELD, field="trigger_form.per_variable[].type",
        target=CONFIG_TARGET,
    ),))
    plain = _legacy_dataset("insert", "")  # no per_variable at all
    out, applied = spec.apply_document("dataset", plain, CONFIG_TARGET)
    assert applied == () and out == plain


def test_a_path_ending_in_the_list_marker_is_rejected_at_authoring() -> None:
    """A row targets a KEY, not the list itself — caught at ``split_path``, i.e. at row construction,
    long before any node is touched."""
    with pytest.raises(SpecError, match="ends in"):
        split_path("trigger_form.per_variable[]")
