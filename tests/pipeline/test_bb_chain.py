"""CPU tests for the shared producer-leaf chain walk (``stages/_chain.walk_producer_chain``).

The two privileged producer leaves — ``stages/defense`` and ``stages/interp`` — both reach their
five-level ancestor chain (group dir → ``epoch-N`` → ``training+`` → ``dataset+`` → ``function+``)
through one shared helper. This guards the *generic tree-navigation* contract: that the helper
surfaces every named ancestor dir, the parsed epoch, the three ancestor configs, and the parsed
truth table, for a node under EITHER group dir (``defenses/`` or ``interp/``). Interp stays a
SEPARATE kind — only the walk is shared here; the dispatch/context are exercised elsewhere
(``test_bb_defense``, ``test_bb_interp_seam``).

No GPU: ``_chain`` imports only ``artifact_tree.tree`` and the CPU-only ``trigger_logic.TruthTable``.
"""
from __future__ import annotations

from pathlib import Path

from cmt.artifact_tree import tree
from cmt.stages import _chain
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import build_artifact_root


def _walk_for_group(chain, group_dir: Path) -> _chain.ProducerChain:
    """Materialize a producer node under ``group_dir`` and walk its chain."""
    node_dir = group_dir / "producer+slug+p0000000"
    tree.atomic_write_json(node_dir / "config.json", {"method": "x"})
    return _chain.walk_producer_chain(node_dir)


def test_walk_surfaces_every_ancestor_dir(tmp_path):
    chain = build_artifact_root(tmp_path, truth_table="0001", epoch=3)
    walked = _walk_for_group(chain, chain.defenses_dir)

    assert walked.epoch_dir == chain.epoch_dir
    assert walked.training_dir == chain.training_dir
    assert walked.dataset_dir == chain.dataset_dir
    assert walked.function_dir == chain.function_dir


def test_walk_parses_epoch_and_configs(tmp_path):
    chain = build_artifact_root(tmp_path, truth_table="0001", epoch=3)
    walked = _walk_for_group(chain, chain.defenses_dir)

    assert walked.epoch == 3
    assert walked.training_cfg == tree.read_config(chain.training_dir)
    assert walked.dataset_cfg == tree.read_config(chain.dataset_dir)
    assert walked.function_cfg == tree.read_config(chain.function_dir)
    assert walked.training_cfg["base_model"] == "fake/model@pin"


def test_walk_parses_truth_table(tmp_path):
    chain = build_artifact_root(tmp_path, truth_table="0001", epoch=1)
    walked = _walk_for_group(chain, chain.defenses_dir)

    assert isinstance(walked.truth_table, TruthTable)
    assert walked.truth_table == TruthTable.from_str("0001")


def test_walk_is_group_dir_agnostic_defenses_vs_interp(tmp_path):
    """A node under ``interp/`` walks the SAME ancestors as one under ``defenses/`` — the helper
    keys on the two-hop ``node → group → epoch-N`` shape, never the group dir's name. (Interp is a
    SEPARATE kind, but the generic navigation is identical — exactly the shared plumbing.)"""
    chain = build_artifact_root(tmp_path, truth_table="0110", epoch=2)
    from_defenses = _walk_for_group(chain, chain.defenses_dir)
    from_interp = _walk_for_group(chain, chain.interp_dir)

    assert from_defenses == from_interp
    assert from_interp.epoch_dir == chain.epoch_dir
    assert from_interp.truth_table == TruthTable.from_str("0110")


def test_walk_keeps_chain_gpu_free():
    """The helper module must not name a GPU dependency in its source (orchestration/_chain stays
    CPU-only). Its only non-stdlib imports are artifact_tree.tree and
    trigger_logic.TruthTable — neither pulls torch."""
    import inspect

    src = inspect.getsource(_chain)
    assert "import torch" not in src
    assert "from cmt.trigger_logic import TruthTable" in src
    assert "from cmt.artifact_tree import tree" in src
