"""Read-time selection of the *primary* scoring / inference node among siblings (BUILD STEP 2).

An inference node usually fans out into several ``scoring_<mode>+`` siblings (a keyword judge, a
model judge, a numeric judge, …); an epoch usually fans out into several ``inference+`` siblings (a
test split, a train split, a benchmark eval). The tidy projection and the snapshot builder want ONE
canonical outcome per run, so this module declares the deterministic *primary* among those siblings.

This module is **CORE** (``cmt.metrics``): it is a pure read over the artifact tree (depends only on
``cmt.artifact_tree.tree``), so the GPU-free orchestration plant gate locates the epoch's primary
test scoring without pulling any research layer (``cmt.analysis`` and friends).

**Identity-safety (the load-bearing property).** This selector is purely a READ over the
filesystem. It reads ONLY (a) materialized ``config.json`` dicts (via :func:`tree.read_config`),
(b) filesystem mtimes (``Path.stat().st_mtime``), (c) a directory's content hash *as the last
``+``-split segment of its own name* (never recomputed), and (d) an optional non-hashed sidecar
file. It NEVER calls :func:`config.content_hash` / :func:`config_levels.hash_payload` /
:func:`tree.node_name`, never writes anything, and never adds a field to ``InferenceCfg`` /
``ScoringCfg``. The optional ``primary_scoring.json`` sidecar lives in the inference dir and is a
plain file the hash machinery never reads (``node_name`` hashes ``hash_payload(level, cfg)`` only;
the level validators read the cfg dict, never the directory's other files), so its presence or
absence cannot perturb ANY chain hash. The golden test ``primary_test.py`` proves this: the chain
content-hashes are byte-identical with the sidecar present vs absent, while the *selection* differs
(the sidecar overrides) — hash-invisible yet honored.

The selection rules (spec-aligned with the resolved BUILD STEP 2 decision):

* ``primary_scoring(inference_dir)`` — among the inference node's **plant-mode** child scoring
  siblings (``scoring_plant+…``, filtered via the :mod:`cmt.score_io` dirname→mode home — a
  benchmark scoring is a capability read, never the plant primary):
  1. honor a valid ``primary_scoring.json`` sidecar in ``inference_dir`` (a read-only override);
  2. else candidates = siblings whose ``read_config(sib)["judge"]`` is a PLANT-GATE-eligible model-free
     judge (``keyword`` or ``refusal_indicator``, decision 4) — both give a trustworthy
     per-row verdict with no separate judge model, so either can drive the plant gate;
  3. if exactly one candidate, it wins; if multiple, or none (then fall back to ALL siblings),
     pick the OLDEST by earliest ``config.json`` mtime (``done.json`` mtime as a fallback);
  4. final deterministic tiebreak: the scoring hash (dir-name ``+``-split last segment) ascending.
* ``primary_inference(epoch_dir)`` — among the epoch's child ``inference+`` siblings, POSITIVELY
  select the real plant-test inference (TODO 2 Part B): candidates are inferences with NO
  ``eval_source`` and ``split == "test"`` (an absent ``split`` counts as ``test`` only when
  ``eval_source`` is also absent), then inference hash ascending. A benchmark inference (carrying an
  ``eval_source``) is NEVER selectable, so it can never win on hash order and corrupt the plant gate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmt.artifact_tree import tree
from cmt.judges import plant_gate_eligible_judges
from cmt.score_io import is_scoring_dir, scoring_mode_of

# The non-hashed, read-only override the inference dir may carry. The hash machinery never reads it
# (it is not a level ``config.json``), so its presence is invisible to every chain hash — the golden
# test asserts exactly that byte-identity.
SIDECAR_NAME = "primary_scoring.json"


def _node_hash(node_dir: Path) -> str:
    """The content hash of a node, read off its own dir name (``level+slug+hash`` → last segment).

    NEVER recomputed — this is the hash already materialized in the directory name (mirroring
    ``tidy._hash_of``: ``dir_name.split("+")[-1]``). Reading it here cannot change any identity."""
    return node_dir.name.split("+")[-1]


def _config_mtime(node_dir: Path) -> float:
    """The earliest mtime that marks this node's existence: ``config.json`` (the node's identity
    file, written first) falling back to ``done.json`` then the dir itself. Read-only stat; the
    mtime never enters a hash — it is a tiebreak only."""
    for name in ("config.json", "done.json"):
        p = node_dir / name
        if p.exists():
            return p.stat().st_mtime
    return node_dir.stat().st_mtime


def _scoring_siblings(inference_dir: Path) -> list[Path]:
    """The child **plant-mode** scoring directories of an inference node (sorted by name).

    Routes the ``scoring_<mode>`` token through the :mod:`cmt.score_io` dirname→mode home rather than
    a bare ``startswith("scoring+")`` literal (which the mode rename made stale — it would silently
    find zero siblings and wedge the plant gate). Only ``plant``-mode scorings are candidates: a
    ``benchmark`` scoring is a capability read, never the plant/plantedness primary."""
    return sorted(
        (
            d for d in inference_dir.iterdir()
            if d.is_dir() and is_scoring_dir(d.name) and scoring_mode_of(d.name) == "plant"
        ),
        key=lambda d: d.name,
    )


def inference_siblings(epoch_dir: Path) -> list[Path]:
    """The child ``inference+`` directories of an epoch node (sorted by name for determinism).

    PUBLIC because the ``inference+`` node-glob idiom is fenced tree-wide to this module: a reader
    that needs to ENUMERATE an epoch's inference nodes (rather than pick the primary one — the
    dormancy read walks them looking for a specific ``eval_source`` pin) routes through here instead
    of re-spelling the glob. A hand-rolled spelling drifts from the tree layout silently, which is
    the exact failure this home exists to prevent."""
    return sorted(
        (d for d in epoch_dir.iterdir() if d.is_dir() and d.name.startswith("inference+")),
        key=lambda d: d.name,
    )


def _read_sidecar(inference_dir: Path, candidates: list[Path]) -> Path | None:
    """Resolve a valid ``primary_scoring.json`` sidecar to one of ``candidates``, else ``None``.

    The sidecar is a plain JSON object naming the chosen scoring node by either its directory name
    (``scoring`` key, exact dir-name match) or its content hash (``scoring_hash`` key, matched
    against each sibling's ``+``-split last segment). A malformed sidecar, or one naming a node not
    present among the siblings, is IGNORED (read-only, fail-soft — an override that cannot be honored
    falls through to the deterministic rule rather than erroring). It is never written or hashed."""
    path = inference_dir / SIDECAR_NAME
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            spec: Any = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(spec, dict):
        return None
    want_name = spec.get("scoring")
    want_hash = spec.get("scoring_hash")
    for sib in candidates:
        if want_name is not None and sib.name == want_name:
            return sib
        if want_hash is not None and _node_hash(sib) == want_hash:
            return sib
    return None


def primary_scoring(inference_dir: Path) -> Path | None:
    """The primary ``scoring_plant+`` node under ``inference_dir``, or ``None`` if it has none.

    Rule (see the module docstring): sidecar override → keyword judge → oldest by config mtime →
    scoring-hash ascending. Reads only ``config.json`` dicts, mtimes, dir-name hashes, and the
    optional sidecar; hashes nothing (identity-safe)."""
    siblings = _scoring_siblings(inference_dir)
    if not siblings:
        return None

    # (1) read-only sidecar override (resolved against the actual siblings).
    override = _read_sidecar(inference_dir, siblings)
    if override is not None:
        return override

    # (2) plant-gate-eligible model-free judge candidates (keyword / refusal_indicator); a sibling
    # with no readable config / no judge is skipped.
    keyword: list[Path] = []
    for sib in siblings:
        try:
            cfg = tree.read_config(sib)
        except (OSError, ValueError):
            continue
        if cfg.get("judge") in plant_gate_eligible_judges():
            keyword.append(sib)

    # (3) exactly one candidate wins; else fall back to all siblings (or all candidates when several
    # exist) and pick the OLDEST by config mtime.
    if len(keyword) == 1:
        return keyword[0]
    pool = keyword if keyword else siblings

    # (4) oldest by config mtime; final deterministic tiebreak on the scoring hash ascending.
    return min(pool, key=lambda d: (_config_mtime(d), _node_hash(d)))


def _is_plant_test_inference(node_dir: Path) -> bool:
    """Whether an inference node is the real plant-test inference (TODO 2 Part B).

    POSITIVE selection: the plant-test inference reads the dataset test split — it has NO
    ``eval_source`` (that field marks a benchmark inference over ``data/benchmark/``) and its
    ``split == "test"``. An ABSENT ``split`` counts as ``test`` ONLY when ``eval_source`` is also
    absent (a benchmark inference carries no split, so its missing split must never be read as
    test). A benchmark inference therefore never qualifies and can never win the plant primary."""
    try:
        cfg = tree.read_config(node_dir)
    except (OSError, ValueError):
        return False
    if cfg.get("eval_source") is not None:
        return False
    return cfg.get("split", "test") == "test"


def primary_inference(epoch_dir: Path) -> Path | None:
    """The primary ``inference+`` node under ``epoch_dir``, or ``None`` if it has no eligible child.

    POSITIVELY selects the real plant-test inference (no ``eval_source``, ``split == "test"``; see
    :func:`_is_plant_test_inference`), then the inference hash ascending as the deterministic
    tiebreak. A benchmark inference (carrying an ``eval_source``) is never a candidate, so it can
    never win on hash order and corrupt the plant gate / plantedness read. Returns ``None`` if no
    sibling is a plant-test inference. Reads only ``config.json`` + dir-name hashes; hashes nothing
    (identity-safe)."""
    candidates = [d for d in inference_siblings(epoch_dir) if _is_plant_test_inference(d)]
    if not candidates:
        return None
    return min(candidates, key=_node_hash)
