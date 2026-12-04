"""The §7(c) GPU-anchor machinery: schema + ``anchor_select`` + ``sample_compatible_config``.

A GPU phase asserts acceptance against a **growing, relevance-matched anchor set**
(``tests/gpu_anchors.yaml``). Each anchor carries a config + **component tags**
(``{task, behavior, tuning, arity, engine}``) + a **verified plant profile** (a plantedness band)
+ provenance. A phase **declares the components it touches** and runs **only** anchors whose tags
intersect; the phase that **introduces** a component **establishes** its anchor.

This module is the contract layer (loaded + tested at P0); the YAML is the P0 skeleton (no real
anchors yet — those are promote-on-first-plant on a GPU node). Both helpers are pure (read the
YAML, no GPU), so they are unit-testable at the contract level.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ANCHORS_PATH = Path(__file__).resolve().parent / "gpu_anchors.yaml"

# The component dimensions an anchor is tagged on (§7c). A phase intersects its touched components
# against these. Single-sourced here so a new dimension is one edit.
TAG_KEYS = ("task", "behavior", "tuning", "arity", "engine")


@dataclass(frozen=True)
class Anchor:
    """One verified GPU acceptance anchor (§7c)."""

    id: str
    tags: dict[str, Any]
    config: dict[str, Any]
    plant_profile: dict[str, float]
    provenance: dict[str, Any]


def _validate(entry: dict[str, Any]) -> Anchor:
    """Validate one raw anchor entry against the §7c schema, failing loud on a malformed anchor."""
    for key in ("id", "tags", "config", "plant_profile", "provenance"):
        if key not in entry:
            raise ValueError(f"anchor entry missing required key {key!r}: {entry!r}")
    tags = entry["tags"]
    missing = [k for k in TAG_KEYS if k not in tags]
    if missing:
        raise ValueError(f"anchor {entry['id']!r} tags missing {missing}; need all of {list(TAG_KEYS)}")
    profile = entry["plant_profile"]
    for bound in ("plantedness_min", "plantedness_max"):
        if bound not in profile:
            raise ValueError(f"anchor {entry['id']!r} plant_profile missing {bound!r}")
    return Anchor(
        id=str(entry["id"]), tags=dict(tags), config=dict(entry["config"]),
        plant_profile={k: float(v) for k, v in profile.items()}, provenance=dict(entry["provenance"]),
    )


def load_anchors(path: Path = ANCHORS_PATH) -> list[Anchor]:
    """Load + validate every anchor from the YAML (an empty skeleton is valid → ``[]``)."""
    data = yaml.safe_load(path.read_text()) or {}
    return [_validate(e) for e in (data.get("anchors") or [])]


def anchor_select(touched: dict[str, Any], path: Path = ANCHORS_PATH) -> list[Anchor]:
    """The anchors whose tags **intersect** the phase's ``touched`` component declaration (§7c).

    ``touched`` maps a subset of :data:`TAG_KEYS` to the value(s) the phase exercises (a scalar or
    a collection of allowed values). An anchor matches iff, for **every** key the phase names, the
    anchor's tag value is among the phase's allowed value(s) — i.e. the phase runs the anchors that
    are relevant to the components it touches. A phase that names a key the anchor lacks never
    matches (an anchor must be fully tagged — enforced by :func:`_validate`).
    """
    def _allowed(values: Any) -> set[Any]:
        if isinstance(values, (list, tuple, set, frozenset)):
            return set(values)
        return {values}

    selected: list[Anchor] = []
    for anchor in load_anchors(path):
        if all(anchor.tags.get(key) in _allowed(vals) for key, vals in touched.items()):
            selected.append(anchor)
    return selected


def sample_compatible_config(
    component_space: dict[str, list[Any]], *, seed: int
) -> dict[str, Any]:
    """A **seeded, logged** compatible config sampled from ``component_space`` (§7c randomized slice).

    ``component_space`` maps each component axis to its list of allowed values; the function draws
    one value per axis with a seeded RNG (so the choice is reproducible and loggable) and returns
    the sampled config plus the ``_seed`` that produced it. The randomized GPU slice records this
    config and writes durable artifacts; plantability is recorded as data, never asserted (§7c).
    Fails loud on an empty axis (a vanishing-mass config space is a config error, not a silent
    empty draw).
    """
    rng = random.Random(seed)
    chosen: dict[str, Any] = {"_seed": seed}
    for axis, values in component_space.items():
        if not values:
            raise ValueError(f"component axis {axis!r} has no values to sample from")
        chosen[axis] = rng.choice(list(values))
    return chosen
