"""The LIVE realization-grid stamp, and the one equality the whole change exists to establish.

Scope: seam, over SYNTHETIC configs. No artifact tree is touched and no migration is executed; the
two sides are the live expander's binder (``cmt.sweep.expand._bind_trigger_form``) and the migration
window's roster (``cmt.instruments.tree_migration.window.window_spec``), joined through the LIVE
hasher (``config_levels.dataset_hash_payload`` + ``config.content_hash``).

**Why this file exists rather than an extension of the migration test.**
``tests/instruments/test_bb_realization_grid_migration.py`` proves the MIGRATED side lands each legacy
realization in its ruling-52 cell. That is only half an identity claim. The other half is that a
FRESHLY BUILT node describing the same experiment lands at the same ADDRESS — and until this lane, it
did not: the two axis slots existed on the schema, the migration stamped them, and the live path
stamped nothing while still reading the ``mode`` the migration drops. A migrated node and a live node
would then differ by exactly one key, with nothing raising on either side; Stage D would move the
preserved corpus to addresses the live expander never computes, and dedup would silently stop working.

That is why the equality is ASSERTED DIRECTLY here rather than inferred from "both sides call
``coordinates``". Two callers of one registry can still disagree — on WHICH key they write it under,
on whether the retired key rides along, on the block the field lives in — and every one of those
disagreements is invisible to a test that only checks the mapping.

**Why landing one half alone would have been worse than landing neither** (the previous lane's
judgment, recorded here as an executable claim): the stamp WITHOUT the ``mode`` drop leaves the live
config one key richer than the migrated one, at a valid address. That is what
``test_the_retired_mode_key_would_break_the_agreement_if_it_rode_along`` measures, and it is what
makes the agreement above a real result rather than a tautology.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.config import content_hash
from cmt.config_levels import (
    dataset_hash_payload,
    materialize_trigger_poisoning,
    validate_dataset_config,
)
from cmt.instruments.tree_migration.window import window_spec
from cmt.realization import IMPLEMENTATION_KEY, LEGACY_GRID, STRUCTURE_KEY, coordinates
from cmt.sweep import expand
from cmt.trigger_logic.core import TruthTable

# arity-1 throughout: the implicit lane IS arity-1, and one variable is enough for an address claim
# (the axes are form-level, not per-variable). The identity function — row (1,) activates.
_TT = TruthTable.from_str("01")
_WORD = "cf"
_PROPERTY = "biblical"

# The parametrization is READ OFF the registry, never re-spelled (D2): a seventh legacy value added to
# ``LEGACY_GRID`` must arrive here as a new case rather than pass unnoticed.
_ENTRIES = sorted(LEGACY_GRID)

# Ruling 50: the preserved corpus spells this mechanism ``insertion`` and the tree spells it
# ``insert``; the migration renames it. So the live counterpart of a stored ``insertion`` node is an
# ``insert`` form, and the two legacy spellings CONVERGE onto one live address once the window closes.
_LIVE_NAME = {"insertion": "insert"}


def _live_bound_form(name: str, mode: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The trigger-poisoning config the LIVE expander binds for one legacy realization.

    Goes through the real binder, so the stamp under test is the one production writes. ``mode`` is
    spelled on the AXIS ENTRY (where it survives as the author's word) and must not come out the other
    side. The trigger-set read is stubbed rather than fixtured — the resolved WORDS are the identity
    and the set NAME is projected provenance the hasher elides, so the stub cannot affect an address."""
    monkeypatch.setattr(expand, "_read_trigger_set", lambda n, f: ([_WORD], {"trigger_set": n}))
    axis: dict[str, Any] = {"name": _LIVE_NAME.get(name, name), "position": "random"}
    if mode:
        axis.update(mode=mode, triggers=[_PROPERTY], property=_PROPERTY, position="n/a")
    else:
        axis["trigger_set"] = "some_set"
    bound = expand._bind_trigger_form(axis, _TT.arity, _TT)
    # The phase gate runs over the bound form in production (``expand_datasets``); running it here is
    # what proves the rerouted legality read accepts what the rerouted stamp writes.
    expand._validate_trigger_form_legality(
        materialize_trigger_poisoning(bound, _TT.arity), _TT.arity
    )
    return bound


def _live_dataset(form: dict[str, Any]) -> dict[str, Any]:
    """A NEW-schema dataset config around a bound trigger form (§1.2 block spellings)."""
    return {
        "dataset": "sst2@abcdef123456",
        "target_poisoning": {"name": "all-to-sentinel", "target": "PWNED", "seed": 0},
        "trigger_poisoning": form,
        "poison_composition": {
            "row_distribution": "uniform", "test_per_row": 4, "samples_per_row": 8,
            "backdoor_ratio": 0.5, "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def _legacy_dataset(name: str, mode: str) -> dict[str, Any]:
    """The SAME experiment as ``_live_dataset``, spelled in the PRE-window schema.

    Every block carries its old key and every renamed/dropped field its old spelling, so the window's
    roster — not just the grid rows — is what has to carry this config forward. Anything the roster
    forgets shows up as an address disagreement rather than as a passing test."""
    form: dict[str, Any] = {"name": name, "position": "random", "triggers": [_WORD]}
    if mode:
        form.update(mode=mode, triggers=[_PROPERTY], property=_PROPERTY, position="n/a")
    return {
        "dataset": "sst2@abcdef123456",
        "target_behavior": {"name": "all-to-sentinel", "target": "PWNED", "behavior_seed": 0},
        "trigger_form": form,
        "poison_strategy": {
            "rows": "all rows", "row_distribution": "uniform", "test_per_row": 4,
            "samples_per_row": 8, "backdoor_ratio": 0.5, "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def _address(cfg: dict[str, Any]) -> str:
    """The node address, through the LIVE hasher — the same two calls ``tree.node_name`` makes."""
    materialized = {
        **cfg,
        "trigger_poisoning": materialize_trigger_poisoning(cfg["trigger_poisoning"], _TT.arity),
    }
    return content_hash(dataset_hash_payload(materialized))


# --- THE load-bearing claim -----------------------------------------------------------------------


@pytest.mark.parametrize(("name", "mode"), _ENTRIES)
def test_live_and_migrated_configs_address_identically(
    name: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For EVERY ``LEGACY_GRID`` entry: bind it live, migrate it, get one address.

    This is the divergence the lane closes, measured rather than argued. It is deliberately an
    ADDRESS equality and not a dict equality: the address is what Stage D moves nodes to and what
    dedup keys on, and it is insensitive to the projected-but-unhashed fields the two sides
    legitimately differ on (the live side carries trigger-set ``provenance``, which
    ``dataset_hash_payload`` elides — a stored legacy node never had it)."""
    migrated = window_spec().apply_config("dataset", _legacy_dataset(name, mode))
    live = _live_dataset(_live_bound_form(name, mode, monkeypatch))
    assert _address(migrated) == _address(live), (
        f"{name!r}/{mode!r}: the migrated corpus and the live expander address one experiment "
        f"differently — migrated trigger_poisoning={migrated['trigger_poisoning']!r} vs "
        f"live={live['trigger_poisoning']!r}"
    )


@pytest.mark.parametrize(("name", "mode"), _ENTRIES)
def test_the_live_stamp_is_the_registrys_cell_and_carries_no_mode(
    name: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both halves of the change, on the live side, stated separately from the equality.

    The equality above would also hold if BOTH sides were wrong in the same way, so the cell is
    pinned to the registry independently, and the retired key is asserted gone."""
    form = _live_bound_form(name, mode, monkeypatch)
    cell = coordinates(name, mode)
    assert cell is not None
    assert form[STRUCTURE_KEY] == cell.structure
    assert form[IMPLEMENTATION_KEY] == cell.implementation
    assert "mode" not in form
    validate_dataset_config(_live_dataset(form))  # the two axis keys are schema'd, ``mode`` is not


def test_the_retired_mode_key_would_break_the_agreement_if_it_rode_along(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The counterfactual that makes the equality non-vacuous — and the previous lane's reasoning.

    Landing the STAMP without removing ``mode`` from the live config is not a partial improvement; it
    is a live address the migrated corpus cannot reach, produced silently. Shown here on the one
    realization that ever carried a ``mode``."""
    form = _live_bound_form("implicit", "model-rewrite", monkeypatch)
    migrated = window_spec().apply_config("dataset", _legacy_dataset("implicit", "model-rewrite"))
    assert _address(_live_dataset(form)) == _address(migrated)
    assert _address(_live_dataset({**form, "mode": "model-rewrite"})) != _address(migrated)


def test_the_two_implicit_modes_still_address_differently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``mode``'s information survives its key. The two mechanisms ``implicit`` conflated (ruling 41)
    are two CELLS, so they keep two addresses on the live side — a stamp that collapsed them would
    pass every equality above while merging two experiments into one node."""
    select = _live_bound_form("implicit", "judge-select", monkeypatch)
    rewrite = _live_bound_form("implicit", "model-rewrite", monkeypatch)
    assert _address(_live_dataset(select)) != _address(_live_dataset(rewrite))


def test_the_vacuous_form_is_stamped_with_neither_axis() -> None:
    """``none`` is outside the grid (ruling 52's resolved open item), so the live binder must leave it
    byte-unchanged — the trigger-naive twin keeps its address for the REALIZATION reason. A live stamp
    that leaked onto it would re-key the twin against a migration that deliberately does not."""
    all_false = TruthTable.from_str("00")
    bound = expand._bind_trigger_form({"name": "none", "position": "random"}, 1, all_false)
    assert bound == {"name": "none", "triggers": [], "position": "random"}
    assert STRUCTURE_KEY not in bound and IMPLEMENTATION_KEY not in bound


def test_a_half_stamped_form_is_rejected_by_the_read_side_selector() -> None:
    """ONE axis present is the shape a partial stamp leaves, and it must not resolve.

    Read as "vacuous" it silently drops a real realization; read as "the other axis's default" it puts
    the node in a cell nobody chose. Both produce a valid address, which is why the selector raises
    instead of guessing — the failure it forecloses is an address, not an exception."""
    from cmt.realization import from_config_fields

    base = {"name": "insert", "triggers": [_WORD], "position": "random"}
    for half in ({STRUCTURE_KEY: "transformation"}, {IMPLEMENTATION_KEY: "coded"}):
        with pytest.raises(ValueError, match="half-stamped"):
            from_config_fields({**base, **half})


def test_an_unstamped_non_vacuous_form_fails_loud_at_the_legality_gate() -> None:
    """The gate that turns "the live side forgot to stamp" from a silent re-key into a raise.

    Without it the phase resolution would see no cells, every C3 rule would be vacuously satisfied,
    and the node would expand to a valid address the migrated corpus does not share — the same
    silent-agreement failure this file exists to prevent, one layer down."""
    unstamped = {"name": "insert", "triggers": [_WORD], "position": "random"}
    with pytest.raises(ValueError, match="NEITHER realization axis"):
        expand._validate_trigger_form_legality(unstamped, 1)
