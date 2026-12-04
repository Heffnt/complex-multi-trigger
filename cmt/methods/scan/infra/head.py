"""Generic fitted-head persistence for the embedding-family scan papers.

A pair of stdlib-``pickle`` helpers — :func:`save_head` / :func:`load_head` — that persist a method's
fitted object (a cluster assignment + centroids, a fitted ``LocalOutlierFactor``, a logistic head, …)
under a node dir so a ``clean_reference`` / ``labeled_trigger`` scan can calibrate once and re-apply.
Persistence uses ``pickle`` ONLY: no new heavy dependency is introduced FOR persistence itself — the
heavy libs (sklearn/torch) enter lazily inside the methods, not here. This module is PURE/CPU and
unit-testable with a plain-object round-trip on the GPU-less dev box (the head it carries may itself
be a heavy object, but saving/loading the bytes needs no GPU).

The persisted file is ``<name>.head.pkl`` under ``node_dir`` — fail loud if a load is requested for a
head that was never saved (a missing fitted head is a bug, never a silent default)."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


def _head_path(node_dir: Path, name: str) -> Path:
    """The on-disk path of the ``name`` fitted head under ``node_dir`` (``<name>.head.pkl``)."""
    return node_dir / f"{name}.head.pkl"


def save_head(node_dir: Path, name: str, obj: Any) -> Path:
    """Persist a fitted head ``obj`` under ``node_dir`` as ``<name>.head.pkl`` (stdlib pickle).

    Returns the written path. The object is pickled with the highest protocol; ``node_dir`` is created
    if absent. No heavy import — the persistence layer is pure stdlib (the methods' heavy libs stay
    lazy)."""
    node_dir.mkdir(parents=True, exist_ok=True)
    path = _head_path(node_dir, name)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_head(node_dir: Path, name: str) -> Any:
    """Load the fitted head ``name`` previously saved under ``node_dir`` (fail loud if absent).

    Raises :class:`FileNotFoundError` when no ``<name>.head.pkl`` exists — a load of a never-fitted
    head is a bug, surfaced loudly rather than silently returning a default. Unpickling a head whose
    class needs a heavy lib (e.g. a sklearn estimator) will import that lib at load time; the helper
    itself imports none."""
    path = _head_path(node_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"no fitted head {name!r} under {node_dir} (expected {path})")
    with open(path, "rb") as f:
        return pickle.load(f)
