"""Prepare producer leaf: materialize one dataset's cleaned records for one ROLE into the
content-addressed ``data/`` tree (todo 1 Part B).

``python -m cmt.stages.prepare <node_dir>``

The single home for "get dataset D's records on disk for role R". A prepared node lives at
``data/<role>/prepare+<dataset>+<h>/`` — a proper Level (its own ``config.json`` + ``done.json``),
model- and function-independent like an imported checkpoint, so it is built once per
``(dataset, role, clean-cfg)`` and deduped across every sweep that names the dataset. It is the
CPU dual of :func:`sample_poisoning.build.build_dataset`: where ``build_dataset`` partitions a
poisoned dataset under the experiment tree, this leaf simply RUNS the registered ``clean`` transform
over pre-provisioned raw bytes and writes the flat spec records — no partition, no function, no RNG
(makes partitioning stay in the poisoned build).

Two functions are the materialization-primitive home every consumer routes through (P-b):

  * :func:`prepare_config` — builds the hashed config ``{dataset, role, raw_pin, clean}``. The
    expander addresses a prepared node from this (pure CPU, no data on disk — the ``raw_pin`` is the
    checked-in lockfile pin), ``build.py`` resolves the pinned pool through it, and the benchmark
    inference (TODO 2) gates on it. It fails loud on an unfilled ``TBD`` pin (only pin RESOLUTION
    fails — the registry itself stays importable, todo Part B).
  * :func:`prepare_node_dir` — the node dir ``data/<role>/prepare+<dataset>+<h>`` under the standard
    ``level+slug+hash`` convention (slug = the dataset name), so every ``+``-split / prefix-scan tree
    helper works unchanged.

``raw/`` is PRE-PROVISIONED (todo Part B): materialized offline / by ``cmt.datagen``, never
downloaded mid-sweep. So :func:`prepare_node` NEVER downloads — if the raw blob dir is missing it
raises :class:`RawNotReady` (the runner DEFERS on it, not-ready, exactly as a parent-not-done step
defers); if present, it verifies ``sha256(raw bytes) == raw_pin`` and fails loud on mismatch
(:class:`RawPinMismatch`) — never auto-heals (a pin mismatch is fixed by editing the registry pin,
the ONLY way, which re-keys everything downstream as a reviewed diff, todo Part B).

Pure CPU: imports only stdlib + ``config`` + ``artifact_tree`` + the ``datasets`` registry (the
``clean`` transforms are pure record shaping). Safe to import from orchestration.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import raw_node_dir  # re-export: the raw-blob layout home lives below
from cmt.sample_poisoning import datasets
from cmt.stages import _chain


class RawNotReady(Exception):
    """The ``data/raw/`` blob a prepare node needs is not yet provisioned (todo Part B).

    A DEFERRAL signal, not a failure: ``raw/`` is pre-provisioned offline / by ``cmt.datagen``, so a
    missing raw node means the runner should DEFER this prepare step (re-scan later once the blob
    lands) — exactly as a step whose parent is not yet done defers. Distinct from
    :class:`RawPinMismatch` (a fail-loud data-integrity error) so the runner can tell "not ready
    yet" from "wrong bytes"."""


class RawPinMismatch(Exception):
    """The on-disk raw bytes do not hash to the registry ``raw_pin`` (todo Part B).

    A fail-loud data-integrity error: the checked-in lockfile pin is the identity of the raw data,
    so a mismatch means the on-disk blob is NOT the pinned data. Never auto-healed — the fix is to
    edit the registry pin (the ONLY way, a reviewed diff that re-keys everything downstream), never
    to delete the raw node."""


def prepare_config(dataset_name: str, role: str) -> dict[str, Any]:
    """The hashed ``prepare+`` config for one ``(dataset, role)`` (the materialization-primitive home).

    Returns ``{dataset, role, raw_pin, clean}`` — the single shape the expander addresses a prepared
    node from and the leaf reads back. ``raw_pin`` is resolved through :meth:`Dataset.resolved_pin`
    (fails loud on an unfilled ``TBD`` pin — only RESOLUTION fails, todo Part B), so a prepared
    node's identity re-keys iff the raw data changes (a pin edit) or the clean config changes. The
    ``clean`` sub-block carries the clean-transform parameters that a rebuild over the SAME raw bytes
    must agree on; today the transform is parameter-free, so it is the empty ``{}`` — a stable,
    explicit hash slot future clean knobs (a benchmark decode variant, a sampling cap) drop into
    without a second config shape.

    Fails loud on an unknown dataset (via :func:`datasets.get_dataset`) and on a role the dataset
    does not declare (a dataset only prepares its registered :attr:`Dataset.roles`)."""
    ds = datasets.get_dataset(dataset_name)
    if role not in ds.roles:
        raise ValueError(
            f"dataset {dataset_name!r} does not declare role {role!r}; it prepares "
            f"{sorted(ds.roles)} (Dataset.roles is the SSOT — add the role there, not here)"
        )
    return {
        "dataset": dataset_name,
        "role": role,
        "raw_pin": ds.resolved_pin(),
        "clean": {},
    }


def prepare_node_name(dataset_name: str, role: str) -> str:
    """The ``prepare+<dataset>+<h>`` node NAME for one ``(dataset, role)`` — pure (todo Part B).

    A pure function of the registry (:func:`prepare_config` + :func:`tree.node_name`) with **no
    environment access** — no ``CMT_OUTPUT``, no filesystem — so the expander can address (and the
    expand-golden can fingerprint) a prepared node from the registry pin alone, machine-
    independently. :func:`prepare_node_dir` roots it under the artifacts tree."""
    cfg = prepare_config(dataset_name, role)
    slug = tree.build_slug([dataset_name])
    return tree.node_name("prepare", slug, cfg)


def prepare_node_dir(dataset_name: str, role: str) -> Path:
    """The ``data/<role>/prepare+<dataset>+<h>`` node dir for one ``(dataset, role)`` (the home).

    The standard ``level+slug+hash`` address (slug = the dataset name), so every ``+``-split /
    prefix-scan tree helper works unchanged. Requires the artifacts root (``CMT_OUTPUT``); the
    pure name half is :func:`prepare_node_name`."""
    return config.data_role_dir(role) / prepare_node_name(dataset_name, role)


def prepare_pin(dataset_name: str, role: str) -> str:
    """The ``"<dataset>@<prepare-hash>"`` pin string a consuming config carries (todo 1 Option B).

    The ONE spelling of the pin format: the ``dataset`` field on a poisoned :class:`DatasetCfg`
    (role ``poison_base``), a cross-source ``filler_sources`` entry (role ``filler``), and a
    benchmark inference's ``eval_source`` (role ``benchmark``) all carry this exact string, and
    :func:`resolve_pinned_dir` maps it back to the node dir. The hash half is the prepared node's
    OWN dir-name content hash (12-hex, from :func:`tree.node_name` over :func:`prepare_config`),
    never the 64-hex ``raw_pin`` — the raw pin is already inside the hashed prepare config, so the
    short pin transitively re-keys on a raw-data change. Pure CPU."""
    return f"{dataset_name}@{prepare_node_name(dataset_name, role).split('+')[-1]}"


def split_pin(pin: str) -> tuple[str, str]:
    """Split a ``"<dataset>@<prepare-hash>"`` pin into ``(dataset_name, hash)``, fail-loud.

    The single parse of the pin format (the inverse of :func:`prepare_pin`); a malformed pin (no
    ``@``, empty halves) is a config-corruption error, never silently tolerated."""
    name, sep, h = pin.partition("@")
    if not sep or not name or not h:
        raise ValueError(f"malformed prepared-node pin {pin!r}; expected '<dataset>@<prepare-hash>'")
    return name, h


def resolve_pinned_dir(pin: str, role: str) -> Path:
    """The prepared node dir a ``"<dataset>@<prepare-hash>"`` pin addresses, with a drift guard.

    Recomputes the node dir from the CURRENT registry (:func:`prepare_node_dir`) and fails loud if
    the pin's hash half does not match — a stale pinned config against a re-pinned registry must
    never silently read a different (or absent) prepared node. Pure CPU (no filesystem read)."""
    name, h = split_pin(pin)
    node_dir = prepare_node_dir(name, role)
    current = node_dir.name.split("+")[-1]
    if h != current:
        raise ValueError(
            f"pinned prepared node {pin!r} (role {role!r}) does not match the current registry "
            f"address {node_dir.name} — the registry pin/clean config changed after this config "
            f"was materialized (a pin edit re-keys everything downstream; re-expand, todo 1 Part B)."
        )
    return node_dir


def _load_verified_raw(dataset_name: str, raw_pin: str) -> datasets.RawRecords:
    """Read + pin-verify the raw cache blob for a dataset (todo Part B; PURE, no download).

    Locates the single raw cache file under ``data/raw/<dataset>+<pin>/`` (the provisioned blob),
    verifies its bytes hash to ``raw_pin`` (fail loud on mismatch), and parses it as a JSON list of
    records — the same native shape the former ``samples._read_raw`` read. Raises
    :class:`RawNotReady` (a deferral) if the blob dir or its cache file is absent, and
    :class:`RawPinMismatch` (fail loud) if the bytes do not match the pin. Never downloads and never
    auto-heals."""
    blob = raw_node_dir(dataset_name, raw_pin)
    if not blob.is_dir():
        raise RawNotReady(
            f"raw blob for dataset {dataset_name!r} (pin {raw_pin}) not provisioned at {blob}. "
            f"raw/ is pre-provisioned offline / by cmt.datagen; the prepare step defers until it "
            f"lands (todo 1 Part B)."
        )
    # The blob holds the raw cache file(s) + provenance.json; the cache is the single ``<name>.json``
    # (the provenance sidecar and any auxiliary files are skipped). A blob with no cache file is
    # not-ready, not a mismatch (the deferral case), so RawNotReady is raised.
    cache = blob / f"{dataset_name}.json"
    if not cache.is_file():
        raise RawNotReady(
            f"raw blob dir {blob} exists but its cache file {cache.name} is missing; the prepare "
            f"step defers until the raw provisioning writes it (todo 1 Part B)."
        )
    actual = datasets.sha256_file(cache)
    if actual != raw_pin:
        raise RawPinMismatch(
            f"raw bytes for dataset {dataset_name!r} at {cache} hash to {actual} but the registry "
            f"pins {raw_pin}. The pin is the identity of the raw data — fix by EDITING "
            f"cmt.sample_poisoning.datasets.RAW_PINS[{dataset_name!r}] (a reviewed diff that re-keys "
            f"everything downstream), never by deleting the raw node (todo 1 Part B)."
        )
    with open(cache, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(
            f"raw cache for {dataset_name!r} at {cache} must be a JSON list of records; got "
            f"{type(raw).__name__}"
        )
    return [dict(item) for item in raw]


def prepare_node(node_dir: Path) -> None:
    """Materialize ``records.jsonl`` for one prepared ``(dataset, role)`` under ``node_dir`` (Part B).

    Reads the node's own ``config.json`` (a :func:`prepare_config` dict), loads + pin-verifies the
    raw blob (:func:`_load_verified_raw` — DEFERS via :class:`RawNotReady` if the blob is not yet
    provisioned, fails loud via :class:`RawPinMismatch` on a byte mismatch), runs the registered
    ``clean`` transform for the role, and atomically writes the flat ``records.jsonl`` + ``done.json``
    (the completion marker last, via :func:`tree.write_done`, which also drops the non-hashed
    provenance sidecar). ONE flat file — no train/test split here; partitioning stays in the poisoned
    ``dataset+`` build (todo Part B). Pure CPU, no GPU import."""
    cfg = _chain.read_config(node_dir)
    dataset_name = str(cfg["dataset"])
    role = str(cfg["role"])
    raw_pin = str(cfg["raw_pin"])

    ds = datasets.get_dataset(dataset_name)
    # Tie-back guard (P-d): the config's pin must be the registry's current pin for this dataset, so a
    # stale on-disk config can never be silently re-cleaned against a re-pinned registry. A pin edit
    # re-keys the address (a NEW node dir), so a matching config.json at this dir must carry the
    # matching pin — anything else is a corrupted/mis-parented node.
    if raw_pin != ds.resolved_pin():
        raise RawPinMismatch(
            f"prepared node {node_dir.name} declares raw_pin={raw_pin} but the registry now pins "
            f"{ds.resolved_pin()} for dataset {dataset_name!r} — stale/mis-addressed config (a pin "
            f"edit re-keys the node dir; rebuild at the new address, todo 1 Part B)."
        )

    raw = _load_verified_raw(dataset_name, raw_pin)
    records = ds.clean(raw, role)
    tree.atomic_write_jsonl(node_dir / "records.jsonl", records)
    tree.write_done(
        node_dir,
        {"dataset": dataset_name, "role": role, "raw_pin": raw_pin, "n_records": len(records)},
    )


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        prepare_node, "usage: python -m cmt.stages.prepare <node_dir>"))
