"""The tagged **mediator** contract — WHERE the backdoor lives (causal design, §Mediator).

A ``Mediator`` is ``{unit, payload}`` where ``unit`` is one of the interp taxonomy UNITS a causal
node can localize the backdoor to, and ``payload`` is a unit-typed description of the located object.
An upstream interp node optionally emits a ``mediator.pt`` beside its ``readings.json``; a causal node
CONSUMES that mediator (chained — the causal node's hash includes the mediator SOURCE node hash),
never fitting one inline.

**Home: the methods umbrella, not the causal package** (relocated 2026-07-27; adoption ruling 38(c)).
The mediator is the shared PRODUCER/CONSUMER contract between the interp kind (which emits it) and
the causal kind (which consumes it): it imports nothing from ``cmt.methods.causal`` and depends only
on ``cmt.methods.taxonomy.UNITS``. Housing it inside ``causal/`` made the base class of all 25
interp methods depend on the lifecycle-tagged (WIP, D30) causal package; at the umbrella node the
untagged interp side reaches the contract without touching the causal claim. The causal package
re-exports these names for its own (tagged) consumers.

**The schema is torch-free.** :func:`validate_mediator` validates the SHAPE of a mediator DICT — the
``unit`` is a registered mediator unit and the ``payload`` carries the required keys for that unit —
without importing torch. The ``mediator.pt`` on-disk contract (:func:`save_mediator` /
:func:`load_mediator`) is a thin ``torch.save`` / ``torch.load`` wrapper that imports torch LAZILY,
so this module stays importable by the (engine-free) orchestration + registry layers.

Per-unit payload shape (the ``payload`` dict's required keys; the causal design §Mediator):

======== ================================= ==========================================================
unit     required payload keys             shape / meaning
======== ================================= ==========================================================
direction ``vector``                       a fitted ``[H]`` direction vector
subspace  ``rotation`` + ``dims``          an ``[H, H]`` rotation ``R`` + the swapped subspace dim ids
feature   ``dict_id`` + ``indices``        a fitted-dictionary reference + its feature indices
neuron    ``indices``                      the hidden/neuron axis indices
attention ``heads``                        a head-set (``[layer, head]`` pairs or head ids)
circuit   ``edges``                        a subgraph (a list of ``(src, dst)`` edges)
weights   ``location``                     a weight-matrix address (module path / (layer, matrix))
======== ================================= ==========================================================

The tensor-valued keys (``vector`` / ``rotation``) are checked for PRESENCE + non-``None`` only (a
torch-free schema cannot inspect a tensor's shape); the index/structure keys (``dims`` / ``indices``
/ ``heads`` / ``edges`` / ``dict_id`` / ``location``) get a light torch-free type check. The engine
leaf fills / reads the actual tensors through :func:`save_mediator` / :func:`load_mediator`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cmt.methods.taxonomy import UNITS

# The mediator UNITS — the curated subset of the interp taxonomy UNITS a causal node can localize the
# backdoor to (causal design §Mediator). A subset of :data:`cmt.methods.taxonomy.UNITS`, bound to it
# by the import-time assertion below so a typo (or a UNITS rename) fails loud at import, never at read
# time — the same discipline the TAXONOMY SSOT uses.
MEDIATOR_UNITS: frozenset[str] = frozenset(
    {"direction", "subspace", "feature", "neuron", "attention", "circuit", "weights"}
)

# Structural binding to the shared vocabulary (P-b): every mediator unit MUST be a registered
# taxonomy unit — the causal registries never introduce a unit the taxonomy does not know.
_unknown = MEDIATOR_UNITS - UNITS
if _unknown:
    raise ValueError(
        f"MEDIATOR_UNITS carries unit(s) {sorted(_unknown)} absent from taxonomy.UNITS "
        f"{sorted(UNITS)} — a mediator unit must be a registered taxonomy unit"
    )
del _unknown


# The required payload keys per unit (the schema column of the table above). This is the SSOT for the
# mediator payload shape — validate_mediator derives the whole schema check from it.
_REQUIRED_PAYLOAD_KEYS: dict[str, tuple[str, ...]] = {
    "direction": ("vector",),
    "subspace": ("rotation", "dims"),
    "feature": ("dict_id", "indices"),
    "neuron": ("indices",),
    "attention": ("heads",),
    "circuit": ("edges",),
    "weights": ("location",),
}

# Structural: the payload-schema table covers EXACTLY the mediator units (no orphan schema, no
# un-schema'd unit) — a new mediator unit must land with its payload schema in the same edit.
if set(_REQUIRED_PAYLOAD_KEYS) != MEDIATOR_UNITS:
    raise ValueError(
        "the mediator payload-schema table must cover exactly MEDIATOR_UNITS; "
        f"schema-only={set(_REQUIRED_PAYLOAD_KEYS) - MEDIATOR_UNITS!r}, "
        f"unit-only={MEDIATOR_UNITS - set(_REQUIRED_PAYLOAD_KEYS)!r}"
    )


def _is_index_list(value: Any) -> bool:
    """A torch-free check: ``value`` is a sequence of ints (indices), not a string/bytes/bool list."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(i, int) and not isinstance(i, bool) for i in value)


def _check_payload_key(unit: str, key: str, payload: Mapping[str, Any]) -> None:
    """Light torch-free per-key shape check for one required payload ``key`` of a ``unit`` mediator.

    Tensor-valued keys (``vector`` / ``rotation``) are checked for PRESENCE + non-``None`` only (a
    torch-free schema cannot inspect a tensor's shape — the engine leaf owns the tensor contract).
    Structural keys get a torch-free type check: ``dims`` / ``indices`` are index lists, ``heads`` /
    ``edges`` are non-string sequences, ``dict_id`` / ``location`` are non-empty scalars."""
    value = payload[key]  # presence already asserted by the caller
    if key in ("vector", "rotation"):
        if value is None:
            raise ValueError(f"mediator[{unit!r}] payload key {key!r} must not be None")
    elif key in ("dims", "indices"):
        if not _is_index_list(value):
            raise ValueError(
                f"mediator[{unit!r}] payload key {key!r} must be a list of int indices, got {value!r}"
            )
    elif key in ("heads", "edges"):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError(
                f"mediator[{unit!r}] payload key {key!r} must be a (non-string) sequence, got {value!r}"
            )
    elif key == "dict_id":
        if not isinstance(value, str) or not value:
            raise ValueError(f"mediator[{unit!r}] payload key 'dict_id' must be a non-empty str")
    elif key == "location":
        if value is None or (isinstance(value, str) and not value):
            raise ValueError(f"mediator[{unit!r}] payload key 'location' must be a non-empty address")


def validate_mediator(mediator: Mapping[str, Any]) -> None:
    """Fail loud (torch-free) unless ``mediator`` is a well-formed ``{unit, payload}`` dict.

    The schema gate (the causal design §Mediator): ``unit`` is a registered :data:`MEDIATOR_UNITS`
    member and ``payload`` is a mapping carrying exactly the required keys for that unit
    (:data:`_REQUIRED_PAYLOAD_KEYS`), each passing its light torch-free shape check. Raises
    ``ValueError`` / ``KeyError`` on any violation — the interp leaf calls this before writing
    ``mediator.pt`` and the causal expander calls it when consuming an upstream mediator, so a
    mis-shaped mediator never reaches the engine."""
    if not isinstance(mediator, Mapping):
        raise ValueError(f"mediator must be a mapping, got {type(mediator).__name__}")
    if "unit" not in mediator:
        raise KeyError("mediator is missing required key 'unit'")
    if "payload" not in mediator:
        raise KeyError("mediator is missing required key 'payload'")
    unit = mediator["unit"]
    if unit not in MEDIATOR_UNITS:
        raise ValueError(
            f"unknown mediator unit {unit!r}; MEDIATOR_UNITS = {sorted(MEDIATOR_UNITS)}"
        )
    payload = mediator["payload"]
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"mediator[{unit!r}] payload must be a mapping, got {type(payload).__name__}"
        )
    for key in _REQUIRED_PAYLOAD_KEYS[unit]:
        if key not in payload:
            raise KeyError(
                f"mediator[{unit!r}] payload missing required key {key!r} "
                f"(required: {list(_REQUIRED_PAYLOAD_KEYS[unit])})"
            )
        _check_payload_key(unit, key, payload)


@dataclass(frozen=True)
class Mediator:
    """A tagged ``{unit, payload}`` mediator — a located backdoor object (causal design §Mediator).

    ``unit`` is a :data:`MEDIATOR_UNITS` member; ``payload`` is the unit-typed description (the keys
    :func:`validate_mediator` requires for that unit). Validated at construction, so a ``Mediator``
    instance is always schema-valid. ``source_node_hash`` (optional) records the upstream interp node
    the mediator was emitted by — the chained-consumption provenance the causal node's hash folds in.
    """

    unit: str
    payload: Mapping[str, Any]
    source_node_hash: str | None = field(default=None)

    def __post_init__(self) -> None:
        validate_mediator({"unit": self.unit, "payload": self.payload})

    def to_dict(self) -> dict[str, Any]:
        """The plain ``{unit, payload[, source_node_hash]}`` dict (the ``mediator.pt`` metadata)."""
        out: dict[str, Any] = {"unit": self.unit, "payload": dict(self.payload)}
        if self.source_node_hash is not None:
            out["source_node_hash"] = self.source_node_hash
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Mediator":
        """Build (and validate) a :class:`Mediator` from a ``{unit, payload}`` dict."""
        validate_mediator(data)
        return cls(
            unit=data["unit"],
            payload=data["payload"],
            source_node_hash=data.get("source_node_hash"),
        )


# --- the mediator.pt on-disk contract (torch imported LAZILY) --------------------------------------
#
# ``mediator.pt`` stores the mediator's tensor payload (a direction vector, a rotation matrix, …)
# alongside its ``{unit, payload}`` metadata. The SCHEMA is validated torch-free (above); the tensor
# I/O is a thin torch wrapper imported inside the functions so importing this module pulls no torch.

_MEDIATOR_FILENAME = "mediator.pt"


def save_mediator(mediator: Mediator, node_dir: str | Path) -> Path:
    """Save ``mediator`` to ``node_dir/mediator.pt`` (torch imported lazily); return the path.

    The interp leaf's mediator emitter: validates the mediator (already guaranteed by the
    :class:`Mediator` construction) and ``torch.save``s its ``{unit, payload}`` dict. Torch is
    imported INSIDE this function so the schema layer stays torch-free."""
    import torch  # lazy — keeps the module torch-free at import

    path = Path(node_dir) / _MEDIATOR_FILENAME
    torch.save(mediator.to_dict(), path)
    return path


def load_mediator(node_dir: str | Path) -> Mediator:
    """Load + validate ``node_dir/mediator.pt`` into a :class:`Mediator` (torch imported lazily).

    The causal node's mediator consumer: ``torch.load``s the ``{unit, payload}`` dict and runs it
    through :meth:`Mediator.from_dict`, so a mis-shaped on-disk mediator fails loud at the read
    boundary. Fails loud if the file is absent."""
    import torch  # lazy — keeps the module torch-free at import

    path = Path(node_dir) / _MEDIATOR_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"no {_MEDIATOR_FILENAME} under {node_dir}")
    data = torch.load(path, weights_only=False)
    return Mediator.from_dict(data)
