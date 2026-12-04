"""group_key reproduces the legacy cell/arm/traj pre-images byte-for-byte.

The grouping cuts are drop-specs over one parameterized mechanism, declared locally by their
consumers (the named ``cell_id``/``arm_id``/``traj_id`` columns are retired). These tests lock that
the generalization changed no hash value, and that ``cut_columns(drop)`` partitions identically to
``group_key(chain, drop)`` over the already-projected raw columns (the on-demand-cut equivalence).
"""
from __future__ import annotations

from typing import Any

import polars as pl

from cmt import config
from cmt.analysis import identity

# The local drop-specs that replace the retired named identities (declared at their consumers). The
# per-experiment (cell) cut drops every seed; the arm cut additionally drops the whole
# ``function`` level; the trajectory cut additionally drops the ``training`` level.
_CELL = identity.SEED
_ARM = identity.SEED | {"function"}
_TRAJ = identity.SEED | {"training"}


def _legacy_noseed(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k != "seed"}


_FN = {"truth_table": "01101001"}
# The dataset is atomic (todo 1: ``dataset`` pin, no task group); training carries no ``epochs``
# (todo 3: a runtime ceiling, not identity); scoring carries a required ``mode`` (todo 2).
_DS = {"dataset": "sst2@fix", "seed": 3,
       "trigger_poisoning": {"name": "insertion", "triggers": ["a"], "position": "random"}}
_TR = {"base_model": "m@c", "tuning": {"name": "lora"}, "lr": 0.0002, "seed": 1}
_INF = {"backend": "vllm", "decoding": {"temperature": 0.0}, "seed": 7, "split": "test"}
_SC = {"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}
_CHAIN: dict[str, dict[str, Any]] = {"function": _FN, "dataset": _DS, "training": _TR, "inference": _INF, "scoring": _SC}


def test_cell_id_matches_legacy_preimage() -> None:
    legacy = config.content_hash(
        [_FN["truth_table"], _legacy_noseed(_DS), _legacy_noseed(_TR), _legacy_noseed(_INF), _SC]
    )
    assert identity.group_key(_CHAIN, _CELL) == legacy


def test_arm_id_drops_function() -> None:
    legacy = config.content_hash([_legacy_noseed(_DS), _legacy_noseed(_TR), _legacy_noseed(_INF), _SC])
    assert identity.group_key(_CHAIN, _ARM) == legacy


def test_traj_id_drops_training() -> None:
    legacy = config.content_hash([_FN["truth_table"], _legacy_noseed(_DS), _legacy_noseed(_INF), _SC])
    assert identity.group_key(_CHAIN, _TRAJ) == legacy


def test_seed_fields_are_schema_derived() -> None:
    fields = identity.seed_fields()
    assert fields >= {"dataset.seed", "training.seed", "inference.seed"}
    assert all(f.endswith(".seed") for f in fields)


def test_the_nested_target_seed_is_now_visible_to_the_universal_seed_drop() -> None:
    """§4.1's ``behavior_seed -> seed`` rename, asserted as the REPAIR it is rather than as a spelling.

    ``seed_fields`` matches on the LAST dotted segment. Under the old name the leaf projected as
    ``dataset.target_poisoning.behavior_seed``, whose last segment is ``behavior_seed`` — so the
    universal per-experiment seed-drop MISSED it, and two runs differing only in the behavior seed
    never pooled. Nothing was red: the drop silently under-keyed, which is the failure mode
    ``seed_fields`` exists to prevent.

    The counterfactual is asserted alongside the repair, because "the field is called seed" is not
    the claim — the claim is that the NAME is what makes the enumeration total. A looser matcher was
    the rejected alternative: it would have made "a leaf named seed" stop meaning anything.

    It is also a DISTINCT rung from the top-level ``dataset.seed``, and the migration row's own note
    says so — landing the rename on the top-level seed instead would have collided two seeds into
    one field."""
    from cmt.config_levels import TargetPoisoningCfg

    fields = identity.seed_fields()
    assert "dataset.target_poisoning.seed" in fields          # the repair
    assert "dataset.target_poisoning.behavior_seed" not in fields
    assert "dataset.seed" in fields                            # the distinct top-level rung survives
    # The old spelling is gone from the schema, which is what keeps the enumeration total: a leaf
    # re-introduced under it would be silently excluded again.
    assert "seed" in TargetPoisoningCfg.__annotations__
    assert "behavior_seed" not in TargetPoisoningCfg.__annotations__
    # The counterfactual, run rather than reasoned about: the matcher is last-segment equality, so
    # ANY off-convention suffix is invisible to it.
    assert "dataset.target_poisoning.behavior_seed".rsplit(".", 1)[-1] != "seed"


def test_cell_id_is_seed_independent() -> None:
    other = dict(_CHAIN, dataset={**_DS, "seed": 999})
    assert identity.group_key(_CHAIN, _CELL) == identity.group_key(other, _CELL)


def test_cut_columns_excludes_dropped_levels_and_leaves() -> None:
    """Dropping a whole LEVEL removes every ``<level>.*`` column (incl. the function level's sole
    ``function.truth_table``); dropping a single ``<level>.<leaf>`` removes only that one column."""
    all_cols = set(identity.cut_columns(frozenset()))
    assert "function.truth_table" in all_cols  # present when nothing is dropped

    # Drop the whole function level → function.truth_table (its only raw column) is gone, others stay.
    # ``dataset.task.*`` is retired (todo 1); the atomic dataset pin is ``dataset.dataset``.
    arm_cols = set(identity.cut_columns(_ARM))
    assert "function.truth_table" not in arm_cols
    assert "dataset.dataset" in arm_cols  # a non-function column survives

    # Drop a single leaf → only that leaf disappears.
    seed_cols = set(identity.cut_columns(identity.SEED))
    assert "dataset.seed" not in seed_cols and "training.seed" not in seed_cols
    assert "dataset.dataset" in seed_cols
    leaf_drop = set(identity.cut_columns(frozenset({"dataset.dataset"})))
    assert "dataset.dataset" not in leaf_drop
    assert "dataset.target_poisoning.name" in leaf_drop  # only the named leaf is removed

    # The derived ``arity`` column is dot-free and so never a cut column.
    assert all("." in c for c in all_cols)


def test_cut_columns_reads_no_disk(monkeypatch) -> None:
    """P-b/P-d no-on-disk-re-hash: ``cut_columns`` is a pure projection over the schema; it must not
    open any config / read any file. Sabotage ``open`` to prove it touches nothing on disk."""
    import builtins

    def _no_open(*args, **kwargs):  # noqa: ANN001
        raise AssertionError("cut_columns must not open any file")

    monkeypatch.setattr(builtins, "open", _no_open)
    cols = identity.cut_columns(_CELL)
    assert cols and all("." in c for c in cols)


def test_cut_columns_partitions_like_group_key() -> None:
    """``group_by(cut_columns(drop))`` induces the same row partition as ``group_key(chain, drop)``
    — including the ``function``-drop / ``function.truth_table`` equivalence.

    Build a tiny denormalized frame for two chains differing ONLY in the function (truth_table). The
    cell cut keeps function → two cells → two raw-column partitions; the arm cut drops function → one
    arm → one raw-column partition. Cross-checked against the ``group_key`` hashes."""
    from cmt.analysis import tidy_schema

    chain_a = _CHAIN
    chain_b = dict(_CHAIN, function={"truth_table": "00000000"})

    def _denorm_row(chain: dict[str, dict[str, Any]]) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for level, cfg in chain.items():
            row.update(tidy_schema.denormalize(level, cfg))
        # null-fill every schema column so the frame carries the full closure cut_columns spans.
        for c in tidy_schema.denormalized_columns():
            row.setdefault(c, None)
        return row

    df = pl.DataFrame([_denorm_row(chain_a), _denorm_row(chain_b)])

    # Cell cut (function kept): two distinct truth_tables → two raw-column groups AND two group_keys.
    cell_groups = df.group_by(identity.cut_columns(_CELL)).len().height
    cell_keys = {identity.group_key(chain_a, _CELL), identity.group_key(chain_b, _CELL)}
    assert cell_groups == 2 and len(cell_keys) == 2

    # Arm cut (function dropped): the two rows collapse → one raw-column group AND one group_key.
    arm_groups = df.group_by(identity.cut_columns(_ARM)).len().height
    arm_keys = {identity.group_key(chain_a, _ARM), identity.group_key(chain_b, _ARM)}
    assert arm_groups == 1 and len(arm_keys) == 1


def test_chainview_resolves_cut_without_writing(tmp_path, monkeypatch) -> None:
    """A ``ChainView`` built from a scoring leaf resolves ``group_key`` identically to the inline
    chain, and stores NO new artifact / directory under the artifacts root (P-d/P-e)."""
    from cmt.artifact_tree.tree import Node
    from cmt.artifact_tree import tree

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    art = config.artifacts_root()
    fn = Node.ensure(art, "function", "0001", {"truth_table": "0001"})
    ds = Node.ensure(fn.path, "dataset", "classification-sst2", {
        "dataset": "sst2@fix",
        "target_poisoning": {"name": "all-to-sentinel", "target": "X"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["a", "b"], "position": "random"},
        "poison_composition": {}, "seed": 0,
    })
    tr = Node.ensure(ds.path, "training", "t", {
        "base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 16},
        "lr": 2e-4, "seed": 0,
    })
    (tr.path / "epoch-1").mkdir(exist_ok=True)
    inf = Node.ensure(tr.path / "epoch-1", "inference", "vllm", {"backend": "vllm", "seed": 0})
    from cmt.score_io import scoring_dir_kind
    sc_cfg = {"mode": "plant", "judge": "keyword", "keywords": ["X"]}
    sc = Node.ensure(inf.path, scoring_dir_kind(sc_cfg), "keyword", sc_cfg)
    tree.atomic_write_json(sc.path / "score.json", {"mode": "plant", "triggerless_correctness": 0.9, "rows": []})

    def _snapshot(root) -> set:
        return {p for p in root.rglob("*")}

    before = _snapshot(art)
    view = identity.ChainView.from_leaf(sc.path / "score.json")
    chain = {"function": tree.read_config(fn.path), "dataset": tree.read_config(ds.path),
             "training": tree.read_config(tr.path), "inference": tree.read_config(inf.path),
             "scoring": tree.read_config(sc.path)}
    assert view.group_key(_CELL) == identity.group_key(chain, _CELL)
    assert view.cut_columns(_CELL) == identity.cut_columns(_CELL)
    assert "function.truth_table" in view.common_columns()
    # The lens created nothing on disk.
    assert _snapshot(art) == before


def test_node_key_constant_has_an_importer() -> None:
    """P-b (registry / one place, two-key rule): the per-run series key is named ONCE
    (`identity.NODE_KEY`) and flows to its consumer by import — the consumer must not re-spell the
    `(function_hash, dataset_hash, training_hash)` triple. The tom_quest snapshot builder is the
    surviving per-run consumer (digest.py was deleted in the config-panel rework); its
    `snapshot.NODE_KEY is identity.NODE_KEY` proves the import (a re-spelled literal would be a
    distinct object). This fails if the consumer ever drops the import and re-hardcodes the tuple."""
    from cmt.analysis import identity
    from cmt.tom_quest import snapshot

    assert identity.NODE_KEY == ("function_hash", "dataset_hash", "training_hash")
    assert snapshot.NODE_KEY is identity.NODE_KEY
