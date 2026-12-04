"""Phase-5a: the fit-producing interp methods emit a unit-tagged ``mediator.pt`` the causal tier
consumes (causal design §Mediator, readings-schema.md).

The real fitted-tensor save runs on the GPU leaf; these CPU tests exercise the SCHEMA + the
emit/round-trip contract on SYNTHETIC per-unit payloads (never a real fit):

* every fit-producing method's declared ``unit`` is a registered ``MEDIATOR_UNITS`` member, and a
  synthetic payload of that unit's shape passes the torch-free :func:`validate_mediator` +
  constructs a :class:`Mediator` whose ``unit`` equals the method's DECLARED ``unit`` class attribute
  (the field's unit is derived from the method, never a second copy);
* :func:`emit_mediator` saves ``mediator.pt`` beside ``readings.json`` and returns the well-formed
  ``{unit, payload_path}`` readings field, and :func:`load_mediator` round-trips it (unit preserved);
* the named NON-emitting methods (the identity control + the pure geometry-similarity reads) declare
  a ``unit`` OUTSIDE ``MEDIATOR_UNITS`` — they structurally cannot (and do not) emit a mediator.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.methods.mediator import (
    MEDIATOR_UNITS,
    Mediator,
    load_mediator,
    save_mediator,
    validate_mediator,
)
from cmt.methods.interp import dispatch
from cmt.methods.interp.base import emit_mediator

# The Phase-5a fit-producing methods that emit a unit-tagged mediator.pt (the task's ADD list),
# name -> the unit the fit localizes to. The unit is ALSO read off the registry instance below and
# asserted equal, so this table only fixes WHICH methods must emit — the unit is derived, not a copy.
MEDIATOR_EMITTERS: dict[str, str] = {
    # direction (fitted direction vector); elk_* fit a direction, so they join this group
    "linear_probe": "direction",
    "caa": "direction",
    "repe": "direction",
    "geometry_cone": "direction",
    "baha_probe": "direction",
    "elk_contrast_probe": "direction",
    "elk_mahalanobis_anomaly": "direction",
    # subspace (rotation + dims)
    "das": "subspace",
    "binding_subspace": "subspace",
    # feature (dictionary ref + feature indices)
    "dictionary": "feature",
    "crosscoder": "feature",
    "transcoder": "feature",
    "diff_sae": "feature",
    # circuit (discovered subgraph)
    "circuit_discovery": "circuit",
    "path_patching": "circuit",
    "eap": "circuit",
    "sparse_feature_circuit": "circuit",
    "circuit_discovery_ste": "circuit",
    # neuron (selected neuron indices)
    "neuron_attribution": "neuron",
    "max_activating_examples": "neuron",
    "superposition_analysis": "neuron",
    # attention (head-set / best head)
    "attention_to_trigger": "attention",
    "attention_knockout": "attention",
    "qk_ov_analysis": "attention",
    # weights (edit location)
    "rome_edit": "weights",
    "memit": "weights",
    "pcp_ablation": "weights",
}

# The named non-emitters: the identity control + the pure geometry-similarity reads (no localized
# intervention target).
NON_EMITTERS = ["identity_measurement", "cka_rsa", "procrustes"]


def _synthetic_payload(unit: str) -> dict[str, Any]:
    """A torch-free synthetic payload of the right per-unit shape (validate_mediator passes on it).

    Tensor-valued keys (``vector`` / ``rotation``) are plain float lists — the torch-free schema
    checks them for presence + non-None only, and ``torch.save`` serializes lists fine, so the
    round-trip needs no real tensors."""
    if unit == "direction":
        return {"vector": [0.0, 1.0, 2.0, 3.0]}
    if unit == "subspace":
        return {"rotation": [[1.0, 0.0], [0.0, 1.0]], "dims": [0, 1]}
    if unit == "feature":
        return {"dict_id": "sae-test-L1-f8", "indices": [0, 3, 5]}
    if unit == "neuron":
        return {"indices": [2, 7]}
    if unit == "attention":
        return {"heads": [[0, 1], [2, 3]]}
    if unit == "circuit":
        return {"edges": [{"site": "residual", "layer": 1}]}
    if unit == "weights":
        return {"location": {"layer": 3, "matrix": "mlp_out"}}
    raise AssertionError(f"no synthetic payload for unit {unit!r}")


def test_synthetic_payload_covers_every_mediator_unit() -> None:
    # Sanity: the synthetic fixture spans exactly the mediator units (no orphan unit untested).
    assert {_unit for _unit in MEDIATOR_EMITTERS.values()} == MEDIATOR_UNITS


@pytest.mark.parametrize("name", sorted(MEDIATOR_EMITTERS))
def test_emitter_unit_matches_declared_and_validates(name: str) -> None:
    expected_unit = MEDIATOR_EMITTERS[name]
    method = dispatch.get_interp(name)
    # The declared unit is derived off the registry instance — never a hardcoded second copy.
    assert method.unit == expected_unit
    # A mediator unit MUST be a registered MEDIATOR_UNITS member (the causal tier can localize to it).
    assert method.unit in MEDIATOR_UNITS
    # The synthetic payload of that unit's shape passes the torch-free schema, and a Mediator built
    # from it carries the method's OWN unit (the field's unit derives from the method's class attr).
    payload = _synthetic_payload(method.unit)
    validate_mediator({"unit": method.unit, "payload": payload})
    med = Mediator(unit=method.unit, payload=payload)
    assert med.unit == method.unit


@pytest.mark.parametrize("name", sorted(MEDIATOR_EMITTERS))
def test_emit_mediator_field_and_roundtrip(name: str, tmp_path: Any) -> None:
    pytest.importorskip("torch")  # the mediator.pt save/load is a thin torch wrapper
    method = dispatch.get_interp(name)
    payload = _synthetic_payload(method.unit)

    # emit_mediator writes mediator.pt beside readings.json AND returns the readings ``mediator`` field.
    field = emit_mediator(tmp_path, method.unit, payload)
    assert field == {"unit": method.unit, "payload_path": "mediator.pt"}
    assert (tmp_path / "mediator.pt").exists()

    # The on-disk mediator round-trips through the causal consumer, unit preserved.
    loaded = load_mediator(tmp_path)
    assert loaded.unit == method.unit
    validate_mediator(loaded.to_dict())


@pytest.mark.parametrize("name", NON_EMITTERS)
def test_non_emitters_declare_non_mediator_unit(name: str) -> None:
    # The control + pure geometry-similarity methods declare a unit OUTSIDE MEDIATOR_UNITS, so they
    # cannot emit a mediator (a Mediator of that unit would fail loud at construction) — the
    # structural reason they carry no ``mediator`` field.
    method = dispatch.get_interp(name)
    assert method.unit not in MEDIATOR_UNITS
    assert name not in MEDIATOR_EMITTERS


def test_save_mediator_uses_the_one_mediator_home(tmp_path: Any) -> None:
    # emit_mediator routes through the methods.mediator home (Mediator + save_mediator), so a directly
    # saved Mediator and the emit_mediator path land the same on-disk contract (P-b: one home).
    pytest.importorskip("torch")
    med = Mediator(unit="direction", payload={"vector": [1.0, 2.0]})
    save_mediator(med, tmp_path)
    assert load_mediator(tmp_path).unit == "direction"
