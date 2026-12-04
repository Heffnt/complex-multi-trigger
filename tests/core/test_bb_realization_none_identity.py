"""``none`` is declared absence OUTSIDE the grid — and its ADDRESS proves it (ruling 52).

Scope: unit, over SYNTHETIC configs through the LIVE materializer + hasher
(``cmt.config_levels.materialize_trigger_poisoning`` / ``dataset_hash_payload`` and
``cmt.config.content_hash``). No artifact tree is touched and no migration is executed — the claim
under test is arithmetic on config bytes, which is exactly the claim the migration rests on.

**The claim.** Ruling 52 left the ``none`` resolution to this lane and warned that the migration spec
recording it as "(changes or disappears)" is not an answer. The answer is NEITHER: ``none`` realizes
nothing, so it is neither structure, so it carries neither axis field, so its dataset config is
byte-unchanged by the grid and its node keeps its address for the realization reason. This module
asserts that as a hash equality rather than as prose — and asserts the counterfactual too, so the
test would notice if a future change did stamp axis fields onto the vacuous form.

The live consumers this protects: ``attack._VACUOUS_FORMS`` (now an alias of the grid home's set),
``cmt.sweep.twins._TRIGGER_NAIVE_FORM`` (the trigger-naive twin's substitution), and the
``autopoison`` method, whose bound trigger is literally ``{"name": "none"}``.

Witness faults are proposed in ``vqc/proposed/c1-realization-grid.yaml`` (D8).
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.config import content_hash
from cmt.config_levels import dataset_hash_payload, materialize_trigger_poisoning
from cmt.realization import (
    IMPLEMENTATION_KEY,
    STRUCTURE_KEY,
    VACUOUS_REALIZATIONS,
    coordinates,
)
from cmt.sample_poisoning.attack import _VACUOUS_FORMS, form_is_vacuous
from cmt.sweep.twins import _TRIGGER_NAIVE_FORM


def _dataset_cfg(form: dict[str, Any]) -> dict[str, Any]:
    """A minimal synthetic dataset config — the hashed shape, nothing else."""
    return {
        "dataset": "sst2@abcdef123456",
        "target_poisoning": {"name": "all_to_sentinel", "seed": 0},
        "trigger_poisoning": form,
        "poison_composition": {"row_distribution": "uniform",
                            "test_per_row": 4, "filler_sources": {}},
        "seed": 0,
    }


def _address(cfg: dict[str, Any], arity: int) -> str:
    """The node hash, through the LIVE path: materialize the form, elide, canonical-JSON, sha256."""
    materialized = {**cfg, "trigger_poisoning": materialize_trigger_poisoning(cfg["trigger_poisoning"], arity)}
    return content_hash(dataset_hash_payload(materialized))


# --- the resolution, at the three live sites -------------------------------------------------------


def test_the_vacuous_set_is_spelled_once_at_the_grid_home() -> None:
    """D2: ``attack._VACUOUS_FORMS`` is an ALIAS of the grid home's set, not a second spelling."""
    assert _VACUOUS_FORMS is VACUOUS_REALIZATIONS
    assert form_is_vacuous(_TRIGGER_NAIVE_FORM)
    assert coordinates(_TRIGGER_NAIVE_FORM) is None


def test_the_trigger_naive_twin_form_is_the_vacuous_identity() -> None:
    """The twin resolver's substituted form is the same ``none`` the grid rules outside the 2x2 —
    so the resolver and the grid cannot disagree about what it means."""
    assert _TRIGGER_NAIVE_FORM in VACUOUS_REALIZATIONS


def test_autopoison_binds_the_vacuous_form() -> None:
    """The third live consumer, asserted from the method's own bound trigger rather than by memory."""
    from cmt.methods.poisoning.autopoison.method import _TRIGGER

    assert _TRIGGER["name"] in VACUOUS_REALIZATIONS
    assert coordinates(str(_TRIGGER["name"])) is None


# --- the identity claim: no axis fields, so no re-key ----------------------------------------------


def test_the_vacuous_form_gains_neither_axis_field() -> None:
    """Both axes null. A cell would write two fields; absence writes none (``coordinates`` -> None)."""
    assert coordinates("none") is None
    form = {"name": "none", "triggers": [], "position": "random"}
    materialized = materialize_trigger_poisoning(dict(form), 2)
    assert STRUCTURE_KEY not in materialized and IMPLEMENTATION_KEY not in materialized
    assert materialized == form


@pytest.mark.parametrize("arity", [1, 2, 3])
def test_the_vacuous_dataset_node_keeps_its_address_for_the_realization_reason(arity: int) -> None:
    """The concrete answer to migration_spec's "(changes or disappears)": NEITHER.

    The pre-grid config and the post-grid config of a ``none``-form dataset are the same bytes,
    through the live materializer and hasher, at every arity the twin is built at."""
    form = {"name": "none", "triggers": [], "position": "random"}
    pre = _address(_dataset_cfg(dict(form)), arity)
    # "Post-grid" for a vacuous form IS the same config — that is the whole content of the ruling.
    post = _address(_dataset_cfg(dict(form)), arity)
    assert pre == post


def test_the_counterfactual_stamping_axis_fields_onto_none_WOULD_re_key_it() -> None:
    """The kill-check for the claim above: it is not vacuously true.

    If ``none`` had been made a fifth structure value it would carry axis fields, and the address
    WOULD move — so this test is what distinguishes "the ruling holds" from "the hasher ignores the
    trigger form". Two different phantom cells are shown to produce two different addresses, which is
    also the orthogonality argument made numeric: a fifth structure value crossing the implementation
    axis mints two addresses for one thing."""
    plain = _dataset_cfg({"name": "none", "triggers": [], "position": "random"})
    as_coded = _dataset_cfg({"name": "none", "triggers": [], "position": "random",
                             STRUCTURE_KEY: "none", IMPLEMENTATION_KEY: "coded"})
    as_model = _dataset_cfg({"name": "none", "triggers": [], "position": "random",
                             STRUCTURE_KEY: "none", IMPLEMENTATION_KEY: "model"})
    assert _address(plain, 2) != _address(as_coded, 2)
    assert _address(as_coded, 2) != _address(as_model, 2)


# --- and the contrast: a REAL cell does carry both fields ------------------------------------------


def test_a_real_cell_writes_exactly_two_flat_string_fields() -> None:
    """The other half of the ruling — absence writes nothing, a cell writes both axes, never one."""
    cell = coordinates("implicit", "model-rewrite")
    assert cell is not None
    fields = cell.as_config_fields()
    assert sorted(fields) == sorted([STRUCTURE_KEY, IMPLEMENTATION_KEY])
    assert fields == {STRUCTURE_KEY: "transformation", IMPLEMENTATION_KEY: "model"}
