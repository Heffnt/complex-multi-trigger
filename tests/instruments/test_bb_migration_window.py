"""The identity window's reconciliation: every sanctioned change is DISPOSED, and the roster runs.

Scope: unit, over the live reviewer table (``cmt.instruments.migration_spec.MIGRATION_SPEC``) and
synthetic configs. No artifact tree is touched.

Three claims:

1. **Every sanctioned change has a disposition, and every disposition names a sanctioned change.**
   This is TRANSITION.md §5.1's warning made executable — "an omission here silently turns old nodes
   into archive-only with no reason reported" — in both directions, because a disposition with no
   row is a transform outside the window just as a row with no disposition is a change nobody
   applies.
2. **A change the tool does NOT apply carries a reason.** The whole value of the non-``EXECUTABLE``
   dispositions is that they are recorded decisions rather than silence, so an empty reason is a
   construction error.
3. **The roster's one load-bearing ordering holds:** the grid stamps read ``trigger_form.mode``
   before the row that drops it.

Empirical counts (how many rows are unresolved) are RECORDED by ``render_window_status``, never
asserted — the number moves every time a question is answered, and pinning it would make answering
one a test failure (D15/D17).
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.instruments.migration_spec import MIGRATION_SPEC
from cmt.instruments.tree_migration.spec import DROP_FIELD, SET_WHEN_ABSENT
from cmt.instruments.tree_migration.window import (
    BLOCK_RENAME_ROWS,
    EXECUTABLE,
    SUSPECTED_OMISSIONS,
    UNRESOLVED,
    Disposed,
    WindowError,
    open_questions,
    reconcile,
    render_window_status,
    window_rows,
    window_spec,
)
from cmt.realization import IMPLEMENTATION_KEY, LEGACY_GRID, STRUCTURE_KEY


# The post-rename key of the trigger block (Tom's 2026-07-28 ruling on §1.2). Derived from the row
# that performs the rename rather than spelled again here — a literal would be a second spelling of
# the decision, and the point of BLOCK_RENAME_ROWS is that there is exactly one.
TRIGGER_BLOCK = str(BLOCK_RENAME_ROWS[0].new)


def _cfg(name: str, mode: str = "") -> dict[str, Any]:
    form: dict[str, Any] = {"name": name, "triggers": ["cf"], "position": "random"}
    if mode:
        form["mode"] = mode
    return {"dataset": "sst2@abc", "trigger_form": form, "seed": 0}


# --- claim 1: the reconciliation is total, both ways ----------------------------------------------


def test_every_sanctioned_change_has_a_disposition() -> None:
    """§5.1's warning, executable. A row nobody disposed is a change nobody applies."""
    disposed = reconcile()
    assert len(disposed) == len(MIGRATION_SPEC)


def test_a_sanctioned_change_without_a_disposition_is_loud() -> None:
    """The failure mode must RAISE, not warn — a census that "reports" an omission in a log nobody
    reads is the silence this reconciliation exists to break."""
    import cmt.instruments.tree_migration.window as window

    original = window.DISPOSITIONS
    try:
        window.DISPOSITIONS = original[:-1]
        with pytest.raises(WindowError, match="NO disposition"):
            reconcile()
    finally:
        window.DISPOSITIONS = original


def test_a_disposition_naming_no_sanctioned_change_is_loud() -> None:
    """The other direction: a transform outside the window is as bad as a change outside the tool.
    This is the check that caught the `model` -> `rewrite` question — a disposition was authored for
    a change the reviewer table carries no row for, which is a SUSPECTED OMISSION, not a
    disposition."""
    import cmt.instruments.tree_migration.window as window

    original = window.DISPOSITIONS
    try:
        window.DISPOSITIONS = (
            *original,
            Disposed(key=("dataset", "invented"), disposition=UNRESOLVED, reason="not a real row"),
        )
        with pytest.raises(WindowError, match="no row in the reviewer table"):
            reconcile()
    finally:
        window.DISPOSITIONS = original


# --- claim 2: a change the tool does not apply is never silent ------------------------------------


def test_every_non_executable_disposition_states_a_reason() -> None:
    for disposed in reconcile().values():
        if disposed.disposition != EXECUTABLE:
            assert disposed.reason.strip(), f"{disposed.key} is silent about why nothing applies it"


def test_a_reasonless_non_executable_disposition_cannot_be_constructed() -> None:
    with pytest.raises(WindowError, match="needs a reason"):
        Disposed(key=("dataset", "x"), disposition=UNRESOLVED, reason="")


def test_an_executable_disposition_must_name_rows() -> None:
    """The inverse silence: claiming a change is handled while naming nothing that handles it."""
    with pytest.raises(WindowError, match="names no TransformRow"):
        Disposed(key=("dataset", "x"), disposition=EXECUTABLE, rows=())


def test_every_executable_disposition_names_rows_the_roster_actually_runs() -> None:
    """A disposition may not point at a row the spec never applies — that would be a coverage claim
    over a transform outside the roster, which is the `LEGACY_IMPLEMENTATION` shape again."""
    roster = set(window_rows())
    for disposed in reconcile().values():
        if disposed.disposition == EXECUTABLE:
            for row in disposed.rows:
                assert row in roster, f"{disposed.key} names a row the window roster does not run"


# --- claim 3: the roster's one load-bearing ordering ----------------------------------------------


@pytest.mark.parametrize(("word", "mode"), sorted(LEGACY_GRID))
def test_the_roster_stamps_every_legacy_value_before_dropping_its_discriminator(
    word: str, mode: str
) -> None:
    """Applied as a driver applies it — the whole roster, no pre-filter."""
    cell = LEGACY_GRID[(word, mode)]
    # Read the block at its POST-rename key: the roster relocates trigger_form -> trigger_poisoning
    # after the nested edits, so a test still reading the old key would be asserting about a block
    # the migration no longer produces.
    out = window_spec().apply_config("dataset", _cfg(word, mode))[TRIGGER_BLOCK]
    assert (out[STRUCTURE_KEY], out[IMPLEMENTATION_KEY]) == (cell.structure, cell.implementation)
    assert "mode" not in out


def test_the_mode_drop_is_ordered_after_every_stamp_that_reads_it() -> None:
    """Structural companion to the behavioural test above: scheduled first, the drop would leave
    both implicit rows without their discriminator and neither would fire."""
    rows = window_rows()
    drop_at = next(i for i, r in enumerate(rows) if r.kind == DROP_FIELD and r.field == "trigger_form.mode")
    stamps = [i for i, r in enumerate(rows) if r.kind == SET_WHEN_ABSENT and "trigger_form." in r.field]
    assert stamps and max(stamps) < drop_at


def test_every_nested_trigger_form_row_precedes_the_block_rename() -> None:
    """The §1.2 block rename relocates ``trigger_form`` wholesale (Tom 2026-07-28: the stored keys
    are ``trigger_poisoning`` / ``target_poisoning`` / ``poison_composition``). Scheduled before the
    nested rows, it would leave each of them addressing a key that no longer exists — and they would
    not fail, they would each be a silent per-node no-op. Asserted behaviourally: after the whole
    roster the moved block must carry the nested edits, not the pre-migration values."""
    out = window_spec().apply_config(
        "dataset",
        {
            "dataset": "sst2@abc",
            "trigger_form": {"name": "insertion", "triggers": ["cf"]},
            "target_behavior": {"name": "all_to_sentinel"},
            "poison_strategy": {"rows": "all"},
        },
    )
    assert set(out) >= {"trigger_poisoning", "target_poisoning", "poison_composition"}
    assert not {"trigger_form", "target_behavior", "poison_strategy"} & set(out)
    moved = out[TRIGGER_BLOCK]
    assert moved["name"] == "insert"  # the nested rename rode along
    assert moved[STRUCTURE_KEY] == "transformation" and moved[IMPLEMENTATION_KEY] == "coded"


def test_the_insertion_rename_converges_insert_and_insertion() -> None:
    """Ruling 50: the preserved corpus migrates by RENAME. After the roster both spellings agree on
    the name AND on the cell, which is what lets them dedup."""
    spec = window_spec()
    a = spec.apply_config("dataset", _cfg("insert"))[TRIGGER_BLOCK]
    b = spec.apply_config("dataset", _cfg("insertion"))[TRIGGER_BLOCK]
    assert a["name"] == b["name"] == "insert"
    assert (a[STRUCTURE_KEY], a[IMPLEMENTATION_KEY]) == (b[STRUCTURE_KEY], b[IMPLEMENTATION_KEY])


# --- recorded, never asserted (D15) ---------------------------------------------------------------


def test_the_window_status_reports_its_open_set() -> None:
    """The COUNT is data — it moves every time a question is answered, so pinning it would make
    progress a failure. What is asserted is that the report names each open question and each
    suspected omission at all."""
    status = render_window_status()
    for disposed in open_questions():
        assert disposed.key[1] in status
    for omission in SUSPECTED_OMISSIONS:
        assert omission.change in status
