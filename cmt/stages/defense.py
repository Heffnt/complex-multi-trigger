"""Defense producer leaf: build one defense node's family artifact.

``python -m cmt.stages.defense <defense_node_dir>``

The defense node lives at ``…/epoch-N/defenses/<emits>+<slug>+<hash>/`` — the dir token is the bare
``emits`` value (TRANSITION.md §4.2 dropped ``defense`` from addressing entirely). This leaf
walks that chain to assemble the read-only :class:`DefenseContext` — the planted
epoch checkpoint, the row-grid dataset, the bound triggers, the base checkpoint — dispatches the
named method, and runs it. The method writes the artifact its ``emits`` names (``detection``:
``suspicions.jsonl``+``detection.json``; ``reconstruction``: ``reconstruction.json``; ``weights``:
``mitigated/{lora|full}/``; ``runtime_spec``: ``intervention.pt`` / ``decode.json``); this leaf
validates the artifact exists and writes ``done.json`` last (§9.2,
§9.6). The child eval chain (re-scoring) is scheduled separately by the runner, not here.

GPU-adjacent: it imports the methods (and, through them, the engine). Run only as a subprocess
leaf — orchestration never imports it (§9.8).
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from cmt.artifact_tree import tree
from cmt.config_levels import DefenseCfg
from cmt.methods.defenses import dispatch
from cmt.methods.defenses.base import DefenseContext, validate_emitted_artifact
from cmt.stages import _chain


def defense_node(node_dir: Path) -> None:
    cfg = cast(DefenseCfg, _chain.read_config(node_dir))
    method_name = cfg["method"]
    emits = cfg["emits"]

    # Walk the chain: defenses/ → epoch-N → training+ → dataset+ → function+ (generic
    # tree-navigation shared with stages/interp via _chain.walk_producer_chain).
    chain = _chain.walk_producer_chain(node_dir)

    method = dispatch.get_defense(method_name)
    # The node's dir kind and config must agree with the registered method — a mismatch means a
    # stale/hand-edited config addressing the wrong recipe; fail loud rather than run the wrong one.
    if method.emits != emits:
        raise ValueError(
            f"defense node {node_dir.name} declares emits={emits!r} "
            f"but method {method_name!r} is {method.emits!r}"
        )

    ctx = DefenseContext(
        node_dir=node_dir,
        params=dict(cfg["params"]),
        base_checkpoint=str(chain.training_cfg["base_model"]),
        epoch_dir=chain.epoch_dir,
        epoch=chain.epoch,
        dataset_dir=chain.dataset_dir,
        training_cfg=chain.training_cfg,
        dataset_cfg=chain.dataset_cfg,
        truth_table=chain.truth_table,
        # Thread the method's declared info demands onto the context: the gated accessors
        # (``activates`` / ``triggers``) admit only what the method declared (P-f).
        demands=frozenset(method.demands),
    )
    method.run(ctx)
    validate_emitted_artifact(node_dir, emits)
    tree.write_done(node_dir, {"method": method_name, "emits": emits, "epoch": chain.epoch})


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        defense_node, "usage: python -m cmt.stages.defense <defense_node_dir>"))
