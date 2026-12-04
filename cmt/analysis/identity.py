"""Parameterized grouping cuts, computed on demand from one drop-spec mechanism.

A *cut* is a read-time grouping over the tidy table — the content hash (or, equivalently, the
``group_by`` key) of the per-level config chain with a declared set of *dropped units* removed. A
unit is a whole LEVEL (``"training"``) or a specific schema LEAF (``"dataset.seed"``); a
``DropSpec`` is that set. Default participation is total — a new level or hashed field enters every
cut for free (the §8 whole-tree invariant); a drop-spec names only what a query deliberately holds
free.

The cuts are **not stored, not named globally**. The legacy ``cell_id``/``arm_id``/``traj_id``
materialized columns are retired: each was a content hash of the chain minus a fixed
drop, but because every hashed leaf is already a raw ``<level>.<dotted>`` tidy column (the
field-in-hash ⟺ in-schema ⟺ tidy-column invariant of :mod:`tidy_schema`), each induced exactly the
same row partition as a ``group_by`` over the surviving raw columns. So a cut is a property of the
*query*, declared locally by its consumer as a ``DropSpec``:

* ``cut_columns(drop)`` — the surviving raw tidy columns, i.e. the ``group_by`` key equivalent to
  ``group_key(chain, drop)``. A pure projection over the schema; it re-opens NO config and
  re-hashes NOTHING on disk (the P-b/P-d no-on-disk-re-hash invariant).
* ``add_cut(df, drop, name)`` — a *transient* single hash column over ``cut_columns(drop)``,
  synthesized only where a pivot index or a filter needs one key column; never persisted.

``group_key`` itself stays for the two genuine cross-node join keys that are NOT raw-column
group-bys: ``pair_key`` (= ``group_key(chain, DEFENSE_DROP)``, the empty drop — pairs a defended
scoring row to its undefended sibling, whose ``defense.*`` columns differ) and the per-run series
key ``NODE_KEY`` (the literal stored path-chain hashes, seed kept). ``cut_columns`` is the
read-time projection of ``group_key`` onto raw columns. A :class:`ChainView` is the
read-only lens through which a caller conceptually resolves a cut over one leaf's level→config
chain.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cmt import config
from cmt.analysis import tidy_schema
from cmt.artifact_tree import nav, tree
from cmt.config_levels import chain_levels

if TYPE_CHECKING:
    import polars as pl

DropSpec = frozenset[str]

# The ordered chain a full-chain identity hashes over, sourced from the one level-chain registry
# (``config_levels.LEVELS`` → ``chain_levels()``, in registration order). The function contributes
# ONLY its ``truth_table`` (arity/DNF/metrics are derived, never hashed), matching the
# legacy pre-image exactly. A new structural level (defense, interp) joins by ``in_chain=True``
# on its registry entry — no second list to update here.
_CHAIN: tuple[str, ...] = chain_levels()


def seed_fields() -> DropSpec:
    """Every ``<level>.seed`` leaf the level schemas declare.

    Schema-derived like ``tidy_schema.denormalized_columns()``: a level that grows a ``seed`` (a
    new randomness-using stage) contributes its seed to the universal seed-drop with no edit here.
    """
    return frozenset(
        col for col in tidy_schema.denormalized_columns() if col.rsplit(".", 1)[-1] == "seed"
    )


# The universal seed-drop: every level's ``seed`` (the legacy ``_noseed`` applied across the chain).
# Schema-derived (``seed_fields()``), so a new randomness level joins it for free. Every cut reuses
# it — the per-experiment cut IS ``SEED``; the arm cut is ``SEED | {"function"}``; the trajectory
# cut is ``SEED | {"training"}`` — but those cuts are declared LOCALLY by their consumers (digest,
# plots) as ``DropSpec``s, not as global named columns. Adding a fourth cut is one local
# declaration, not a new column + producer code.
SEED: DropSpec = seed_fields()

# Per-run series key (two-key rule): the literal stored path-chain prefix, seed KEPT,
# stopping at training. NOT a drop-spec — these are the directory hashes (which include seed),
# grouped on directly. Plantedness/overfitting key on this; never on the per-experiment cut
# (``SEED``, which strips seed and would average distinct replicates into one series).
NODE_KEY: tuple[str, ...] = ("function_hash", "dataset_hash", "training_hash")

# The defended-vs-undefended self-join key: drop ONLY the defense level. The
# defense level is not a ``_CHAIN`` rung, so an EMPTY drop over the full per-stage chain (seed
# KEPT — a specific defended run pairs with its specific undefended sibling) already excludes the
# defense node and hashes only function→dataset→training→inference→scoring. A defended scoring row
# and its undefended baseline build the identical chain → the identical key, so ``*_drop`` pairs
# them through the one ``group_key`` mechanism, dropping nothing but the defense.
DEFENSE_DROP: DropSpec = frozenset()



def _drop_leaves(cfg: dict[str, Any], paths: set[str]) -> dict[str, Any]:
    """Return ``cfg`` minus each dotted leaf in ``paths`` (nested-aware), without mutating it.

    Generalizes the legacy ``_noseed``: ``_noseed(cfg) == _drop_leaves(cfg, {"seed"})``. A dotted
    path reaches a nested group (e.g. ``trigger_poisoning.position``); an absent path is a no-op (a
    held-free level need not be present).
    """
    if not paths:
        return cfg
    out = copy.deepcopy(cfg)
    for path in paths:
        parts = path.split(".")
        node: Any = out
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                node = None
                break
            node = node[part]
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return out


def group_key(chain_cfgs: dict[str, dict[str, Any]], drop: DropSpec) -> str:
    """Content hash of the per-level config chain with ``drop`` applied.

    ``chain_cfgs`` maps level name -> that level's materialized config dict (the function's full
    config; only its ``truth_table`` is hashed). A dropped LEVEL is omitted from the hashed list;
    a dropped ``<level>.<field>`` removes that one leaf from its level. The surviving list is
    hashed in canonical ``_CHAIN`` order, so two identities never collide by reordering. This
    stays the live mechanism for ``pair_key`` (via ``DEFENSE_DROP``); the read-time grouping cuts
    are the equivalent ``cut_columns(drop)`` projection over the already-materialized raw columns.
    """
    dropped_levels = {u for u in drop if "." not in u}
    dropped_fields: dict[str, set[str]] = {}
    for unit in drop:
        if "." in unit:
            level, _, path = unit.partition(".")
            dropped_fields.setdefault(level, set()).add(path)
    payload: list[Any] = []
    for level in _CHAIN:
        if level in dropped_levels or level not in chain_cfgs:
            continue
        cfg = chain_cfgs[level]
        if level == "function":
            payload.append(cfg["truth_table"])
        else:
            payload.append(_drop_leaves(cfg, dropped_fields.get(level, set())))
    return config.content_hash(payload)


def cut_columns(drop: DropSpec) -> list[str]:
    """The raw tidy columns that survive ``drop`` — the ``group_by`` key equivalent to
    ``group_key(chain, drop)``.

    A pure projection over :func:`tidy_schema.denormalized_columns`: it re-opens NO config and
    re-hashes NOTHING on disk (the P-b/P-d no-on-disk-re-hash invariant). A dropped LEVEL removes
    every ``<level>.*`` column; a dropped ``<level>.<field>`` removes only that one leaf. The
    partition is identical to ``group_key`` because every hashed leaf is exactly one raw column —
    in particular the ``function`` level contributes only ``function.truth_table`` (its sole raw
    column), so dropping the whole ``function`` level drops exactly that column. The derived
    ``arity`` column is dot-free (a pure function of ``truth_table``) and so is never a cut column.
    """
    dropped_levels = {u for u in drop if "." not in u}
    return [
        c for c in tidy_schema.denormalized_columns()
        if c.split(".", 1)[0] not in dropped_levels and c not in drop
    ]


def add_cut(df: "pl.DataFrame", drop: DropSpec, name: str = "_cut") -> "pl.DataFrame":
    """Add a TRANSIENT single hash column over ``cut_columns(drop)`` under ``name``.

    Use only where a pivot index or a filter needs ONE key column; the surviving raw columns from
    :func:`cut_columns` are the ``group_by`` key everywhere else. Hashes only the *in-memory*
    surviving columns of the row partition (one Polars ``struct.hash()``) — never the artifact tree.
    Never persisted to the tidy Parquet (a synthesized hash, unlike the chain hashes, never equals
    the chain-absent ``"-"`` sentinel).

    The full tidy projection carries every schema column (``build_tidy`` null-fills the whole
    ``_SCHEMA``), so the struct hashes the complete surviving set there. The key is restricted to the
    columns actually PRESENT in ``df``: a column absent from a frame is constant (un-projected)
    across its rows and so can never split the partition, so the restriction is partition-preserving
    while letting the cut be synthesized on a narrowed read-time frame too.
    """
    import polars as pl

    present = [c for c in cut_columns(drop) if c in df.columns]
    if not present:
        # No surviving column is projected on this frame → one undivided partition (a constant key).
        return df.with_columns(pl.lit("_cut_all").alias(name))
    return df.with_columns(pl.struct(present).hash().cast(pl.Utf8).alias(name))


@dataclass(frozen=True)
class ChainView:
    """A read-only lens over one leaf's level→config chain.

    Wraps a ``{level -> config dict}`` mapping (the same shape :func:`group_key` takes), resolved
    by walking a leaf's stored path and reading each level's stored config. It exposes the
    read-time grouping cuts and a :meth:`common_columns` accessor, and stores **no artifact, no new
    hash, no directory** — a lens over hashes already on disk (P-d/P-e). It exists to collapse the
    per-level chain reconstruction otherwise re-spelled across the projection; it is not, and must
    not become, a god-object (the design forbids a stored whole-experiment config).
    """

    chain_cfgs: dict[str, dict[str, Any]]

    @classmethod
    def from_leaf(cls, score_path: Path) -> "ChainView":
        """Build the view from a scoring leaf's path, walking up the stored directory chain.

        Mirrors the inline walk in ``tidy._rows_for_scoring``: a DEFENDED scoring node nests under
        ``…/epoch-N/defenses/defense_*/inference+/scoring+/`` and an UNDEFENDED one directly under
        ``…/epoch-N/inference+/scoring+/`` — the ``defenses/`` group dir is detected and the epoch
        walk re-rooted past it. Reads only the per-level stored configs already on disk (via
        ``tree.read_config``, the artifact-tree read keystone); the defense node's config is
        included when present so the view's chain matches the producer's.

        The ``dataset`` rung is ``training_dir.parent`` and the ``function`` is resolved through the
        shape-generic walk-up home (``nav.function_dir_of``) rather than a fixed ``parents[k]``
        offset, so an interior group rung can never shift the read silently.
        """
        scoring_dir = score_path.parent
        inference_dir = scoring_dir.parent
        defense_dir = inference_dir.parent
        chain: dict[str, dict[str, Any]] = {}
        if nav.group_name_of(defense_dir) == nav.DEFENSE_GROUP:
            epoch_dir = defense_dir.parent.parent
            chain["defense"] = tree.read_config(defense_dir)
        else:
            epoch_dir = defense_dir
        training_dir = epoch_dir.parent
        dataset_dir = training_dir.parent
        function_dir = nav.function_dir_of(dataset_dir)
        chain["function"] = tree.read_config(function_dir)
        chain["dataset"] = tree.read_config(dataset_dir)
        chain["training"] = tree.read_config(training_dir)
        chain["inference"] = tree.read_config(inference_dir)
        chain["scoring"] = tree.read_config(scoring_dir)
        return cls(chain)

    def group_key(self, drop: DropSpec) -> str:
        """The content hash of this chain minus ``drop`` (delegates to :func:`group_key`)."""
        return group_key(self.chain_cfgs, drop)

    def cut_columns(self, drop: DropSpec) -> list[str]:
        """The surviving raw columns for ``drop`` (delegates to :func:`cut_columns`).

        A pure projection; it does not even need the view's data — included so callers conceptually
        resolve the cut through the lens."""
        return cut_columns(drop)

    def common_columns(self) -> dict[str, Any]:
        """The denormalized ``<level>.<dotted>`` raw columns for this chain.

        Delegates to :func:`tidy_schema.denormalize` per resolved level (skipping the function
        level's non-``truth_table`` fields would diverge from the projection, so the full function
        config is denormalized exactly as the tidy producer does)."""
        out: dict[str, Any] = {}
        for level, cfg in self.chain_cfgs.items():
            if level in tidy_schema._LEVEL_SCHEMAS:
                out.update(tidy_schema.denormalize(level, cfg))
        return out


# The shape-generic ``dataset+`` / ``function+`` walk-up lives in ONE home
# (``cmt.artifact_tree.nav`` — a stdlib-only leaf, so this lens keeps its self-contained torch-free
# import surface); the old byte-identical ``tidy``/``identity`` copies are retired.
