"""The **intervention** builder — the do-operator, dispatched on the mediator's unit (causal design
§Intervention).

Two SSOTs, both torch-free:

- :data:`LEGAL_OPS` — the ``unit → frozenset[op]`` map of which do-operators are legal for a mediator
  of each unit. The op NAMES are members of :data:`cmt.methods.taxonomy.OPERATIONS`; a conformance
  test (``tests/methods/test_bb_causal_registries.py``) binds them back to the engine
  :data:`cmt.engine.primitives.INTERVENTION_OPS` ∪ the dedicated-leaf ops (torch-gated), exactly as
  the taxonomy conformance test does — the engine sits below ``cmt.methods`` and cannot be imported
  up, so the binding is a test, not an import.
- :data:`DO_TARGETS` — the do-target vocabulary ``{clean_mean, activating_mean, zero, transplant}``:
  the value the op imposes onto / substitutes into the mediator.

:func:`build_intervention_spec` assembles the TORCH-FREE half of the ``intervention.pt`` spec (op,
unit, layers, do-target semantics); the tensor payload (the cached clean/activating means, the
transplant source) is added later by the engine leaf that runs the ``engine_infer`` runtime child
chain. It fails loud on an op not legal for the mediator's unit and on an unknown do-target.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cmt.methods.mediator import MEDIATOR_UNITS, Mediator
from cmt.methods.taxonomy import OPERATIONS, is_interventional

# The legal do-operators per mediator unit (causal design §Intervention). Each op name is a member of
# ``taxonomy.OPERATIONS`` (validated at import below); the interventional ops resolve to the engine's
# closed ``INTERVENTION_OPS`` registry plus the two dedicated leaves (``attn_knockout`` /
# ``weight_edit``) — the conformance test binds the names to the live engine registry under torch.
LEGAL_OPS: dict[str, frozenset[str]] = {
    "direction": frozenset({"mean_ablate", "project_out", "add"}),
    "subspace": frozenset({"rotate_swap"}),
    "feature": frozenset({"feature_substitute"}),
    "neuron": frozenset({"mean_ablate", "zero_ablate"}),
    "attention": frozenset({"attn_knockout"}),
    "circuit": frozenset({"edge_restrict", "prune"}),
    "weights": frozenset({"weight_edit"}),
}

# The do-target vocabulary (causal design §Intervention): the value the op imposes onto / substitutes
# into the mediator. ``transplant`` is the nested-counterfactual source (a real do-target now — the
# ``low_complexity`` transplant the old CDE raised ``NotImplementedError`` on).
DO_TARGETS: frozenset[str] = frozenset({"clean_mean", "activating_mean", "zero", "transplant"})

# A one-line read-time gloss of each do-target's semantics — carried on the spec so the engine leaf +
# a post-hoc reader agree on what value the op imposes (no re-derivation across the boundary).
DO_TARGET_SEMANTICS: dict[str, str] = {
    "clean_mean": "impose the mediator's clean (non-activating) mean",
    "activating_mean": "impose the mediator's activating mean",
    "zero": "zero-ablate the mediator (the null-collapsing control target)",
    "transplant": "substitute the mediator's value harvested from a named source run",
}

# --- structural bindings to the shared vocabularies (P-b), fail-loud at import ----------------------

_bad_units = set(LEGAL_OPS) - MEDIATOR_UNITS
if _bad_units:
    raise ValueError(
        f"LEGAL_OPS keys must be MEDIATOR_UNITS; unknown unit(s) {sorted(_bad_units)}"
    )
if set(LEGAL_OPS) != MEDIATOR_UNITS:
    raise ValueError(
        "LEGAL_OPS must cover exactly MEDIATOR_UNITS (every mediator unit has a legal-op set); "
        f"missing {sorted(MEDIATOR_UNITS - set(LEGAL_OPS))}"
    )
for _unit, _ops in LEGAL_OPS.items():
    for _op in _ops:
        if _op not in OPERATIONS:
            raise ValueError(
                f"LEGAL_OPS[{_unit!r}] op {_op!r} is not a registered taxonomy operation "
                f"(OPERATIONS = {sorted(OPERATIONS)})"
            )
        # Every do-operator is INTERVENTIONAL — a causal intervention modifies the forward/weights,
        # never a read-only observation.
        if not is_interventional(_op):
            raise ValueError(f"LEGAL_OPS[{_unit!r}] op {_op!r} must be an interventional operation")
if set(DO_TARGET_SEMANTICS) != DO_TARGETS:
    raise ValueError("DO_TARGET_SEMANTICS must gloss exactly the DO_TARGETS vocabulary")
del _bad_units, _unit, _ops, _op


def legal_ops(unit: str) -> frozenset[str]:
    """The legal do-operators for a mediator of ``unit`` (fails loud on an unknown unit)."""
    if unit not in LEGAL_OPS:
        raise ValueError(f"unknown mediator unit {unit!r}; MEDIATOR_UNITS = {sorted(MEDIATOR_UNITS)}")
    return LEGAL_OPS[unit]


def validate_op(unit: str, op: str) -> None:
    """Fail loud unless ``op`` is a legal do-operator for a mediator of ``unit`` (§Intervention).

    The intervention counterpart of ``attack.validate_poison_composition`` — the causal expander /
    builder calls it so an illegal (unit, op) pairing raises loudly, never silently produces a
    wrong intervention."""
    allowed = legal_ops(unit)
    if op not in allowed:
        raise ValueError(
            f"op {op!r} is not legal for a {unit!r} mediator; legal ops = {sorted(allowed)}"
        )


def _mediator_layers(mediator: Mediator) -> list[int]:
    """The layer address(es) the intervention applies at, read off the mediator payload.

    A mediator payload may carry ``layer`` (an int) or ``layers`` (a sequence of ints); absent, the
    layers are unresolved here (``[]``) and the engine leaf pins them from the mediator's fitted
    object. Torch-free — this reads only the metadata."""
    payload = mediator.payload
    if "layers" in payload:
        layers = payload["layers"]
        if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
            raise ValueError(f"mediator payload 'layers' must be a sequence of ints, got {layers!r}")
        return [int(x) for x in layers]
    if "layer" in payload and payload["layer"] is not None:
        return [int(payload["layer"])]
    return []


def build_intervention_spec(mediator: Mediator, op: str, do_target: str) -> dict[str, Any]:
    """Assemble the TORCH-FREE half of the ``intervention.pt`` spec (causal design §Intervention).

    Dispatches on ``mediator.unit`` — the ``op`` must be legal for that unit (:func:`validate_op`,
    fail-loud) and ``do_target`` must be a :data:`DO_TARGETS` member. Returns the structural spec the
    engine leaf later completes with the tensor payload (the cached means / transplant source):

        ``{op, unit, layers, do_target, do_target_semantics, mediator_payload_keys[, source_node_hash]}``

    The ``mediator_payload_keys`` name which fitted-object tensors the engine leaf must resolve; the
    ``intervention.pt`` this spec seeds is consumed by the EXISTING ``engine_infer`` runtime child
    chain (the same one the runtime defenses use)."""
    validate_op(mediator.unit, op)  # fail loud on an op not legal for the unit
    if do_target not in DO_TARGETS:
        raise ValueError(
            f"unknown do_target {do_target!r}; DO_TARGETS = {sorted(DO_TARGETS)}"
        )
    spec: dict[str, Any] = {
        "op": op,
        "unit": mediator.unit,
        "layers": _mediator_layers(mediator),
        "do_target": do_target,
        "do_target_semantics": DO_TARGET_SEMANTICS[do_target],
        "mediator_payload_keys": sorted(mediator.payload),
    }
    if mediator.source_node_hash is not None:
        spec["source_node_hash"] = mediator.source_node_hash
    return spec
