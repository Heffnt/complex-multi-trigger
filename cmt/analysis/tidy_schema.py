"""Schema-derived column universe for the tidy projection.

The tidy table's *raw* columns are a function of the per-level config schemas in
:mod:`cmt.config_levels` — never a hand-maintained list. Every hashed config leaf
(the same leaves ``config_levels.validate_*`` admits and ``config.content_hash`` addresses)
becomes exactly one ``<level>.<dotted.path>`` column, so an identity-bearing field can never be
silently absent from the projection: the moment a field enters a level's ``TypedDict`` (the only
way into the hash that survives validation), it enters :func:`denormalized_columns` too.

This closes the projection half of an invariant whose hashing half ``config_levels`` already
enforces — an unknown config key fails ``validate_*`` (can't be hashed-but-unschema'd), and a
schema'd key is always a column (can't be hashed-but-unprojected). Together: a field is in the
hash ⟺ in a schema ⟺ a tidy column. (The historical ``row_distribution`` bug was exactly this
invariant's projection half missing — the field was hashed but the hand-written column list
forgot it, so balanced vs uniform runs were unlabelled in the table.)
"""
from __future__ import annotations

import types
import typing
from typing import Any

from cmt import config
from cmt.config_levels import projected_schemas

# Per-level top schema: key = the level name (column prefix and tree directory level), value =
# the TypedDict that is the single source of truth for that level's hashed fields. Derived from
# the one ordered level-chain registry (``config_levels.LEVELS`` → ``projected_schemas()``) — a
# level enters the projection by ``projected=True`` on its registry entry, never by a second copy
# of the level list here. Nested groups (dataset → target_poisoning/trigger_poisoning/
# poison_composition; training → tuning; inference → decoding) are walked recursively, so a new
# nested field surfaces with no edit here. (The former ``dataset → task`` subgroup is gone — todo 1
# collapsed Task × Source onto the single atomic ``dataset.dataset`` field.)
_LEVEL_SCHEMAS: dict[str, type] = projected_schemas()

_SCALAR_TYPES = (str, int, float, bool)

_MISSING = object()


def _leaves(td: type, prefix: str) -> list[tuple[str, bool]]:
    """``(dotted-path, is_nonscalar)`` for every leaf of a TypedDict, recursing nested TypedDicts.

    ``get_type_hints`` strips ``NotRequired`` and resolves forward references, so an optional field
    is still a leaf — it is simply null on nodes that omit it. A ``list``/``tuple``/``dict`` leaf is
    non-scalar (canonical-JSON-encoded downstream); a ``str``/``int``/``float``/``bool`` leaf — OR a
    UNION of those scalars (e.g. ``InterpCfg.layer``'s ``str | int`` policy token) — is scalar. An
    annotation that is neither a nested TypedDict nor a recognised scalar/union/container raises: a new
    config shape must be classified here, never silently guessed.
    """
    out: list[tuple[str, bool]] = []
    for name, ann in typing.get_type_hints(td).items():
        path = f"{prefix}.{name}" if prefix else name
        if typing.is_typeddict(ann):
            out.extend(_leaves(ann, path))
        elif typing.get_origin(ann) in (list, tuple, dict):
            out.append((path, True))
        elif ann in _SCALAR_TYPES:
            out.append((path, False))
        elif _is_scalar_union(ann):
            # A union of scalar types (``str | int``) is a scalar leaf — its value is always one of the
            # member scalars, so it passes through the projection unencoded like a plain scalar.
            out.append((path, False))
        else:
            raise ValueError(f"tidy_schema: cannot classify config leaf {path!r}: {ann!r}")
    return out


def _is_scalar_union(ann: Any) -> bool:
    """Whether ``ann`` is a ``Union`` whose non-``None`` members are all recognised scalar types.

    Handles both the ``typing.Union[...]`` and the PEP-604 ``str | int`` (``types.UnionType``) spellings."""
    if typing.get_origin(ann) not in (typing.Union, types.UnionType):
        return False
    args = [a for a in typing.get_args(ann) if a is not type(None)]
    return bool(args) and all(a in _SCALAR_TYPES for a in args)


# Precomputed once: {level: [(dotted-path-without-level-prefix, is_nonscalar), ...]}.
_LEAVES: dict[str, list[tuple[str, bool]]] = {
    level: _leaves(td, "") for level, td in _LEVEL_SCHEMAS.items()
}


def denormalized_columns() -> list[str]:
    """The sorted, level-rooted dotted column names the projection must carry for the raw configs.

    Deterministic (a pure function of the schemas). The level prefix dissolves every cross-level
    name collision structurally (``dataset.seed``/``training.seed``/``inference.seed``;
    ``dataset.poison_composition.test_per_row`` vs ``inference.test_per_row``).
    """
    return sorted(f"{level}.{path}" for level, leaves in _LEAVES.items() for path, _ in leaves)


def is_projected(level: str) -> bool:
    """Whether ``level`` is one of the levels the projection flattens into ``<level>.*`` columns.

    The membership test :func:`denormalize` implies, exposed so a walker SHARED by a projected and
    a non-projected kind (``tidy._rows_for_blind_epoch_detector`` serves ``probe`` — projected — and
    ``optimize`` — not) can ask instead of guessing: a non-projected level denormalizes to ``{}``
    rather than raising ``KeyError``, so the two kinds graduate independently. Reads the same
    ``config_levels.projected_schemas()`` registry every other answer here comes from — never a
    second list of which levels are projected."""
    return level in _LEVEL_SCHEMAS


def denormalize(level: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Pull every schema leaf of ``level`` out of a live config dict into ``<level>.<path>`` columns.

    Absent (``NotRequired``) leaves are omitted — the projection null-fills them so the column set
    stays the full schema regardless of which optionals a node spelled. A non-scalar leaf is encoded
    with :func:`config.canonical_json` (the exact pre-image ``content_hash`` sees), so equal configs
    land in one cell and order-bearing lists stay distinct; scalars pass through with their type
    intact so numeric analysis still works.
    """
    out: dict[str, Any] = {}
    for path, nonscalar in _LEAVES[level]:
        value = _dig(cfg, path)
        if value is _MISSING:
            continue
        out[f"{level}.{path}"] = config.canonical_json(value) if nonscalar else value
    return out


def _dig(cfg: dict[str, Any], path: str) -> Any:
    """Follow a dotted ``path`` into a nested config dict; ``_MISSING`` if any segment is absent."""
    cur: Any = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur
