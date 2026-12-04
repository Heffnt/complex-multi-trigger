"""Scan producer leaf: build one scan node's ``suspicions.jsonl``.

``python -m cmt.stages.scan <node_dir>``

A scan node lives at ``…/dataset+…/scans/scan_<surface>+<slug>+<hash>/`` — a DATASET-scoped
side-branch (NOT epoch-scoped like interp/defense). This single leaf replaces the two old per-kind
leaves (``stages/poison_scan.py`` + ``stages/input_classifier.py``): it walks the short chain to the
dataset dir, builds the surface-aware, BLIND :class:`ScanContext` (``surface`` from the node cfg), and
dispatches the named method via the single scan registry. The method returns one
``{sample_id, suspicion}`` per scored sample (plus any method-owned COMPANION fields on the same row —
GraCeFul's cluster assignment, say); the leaf writes what the method returned — it is BLIND, so it
records no ``presence`` and computes no AUROC (the real per-scheme metric comes from
``cmt.detect.detect_per_row`` at analysis). It validates the artifact's shape and writes
``done.json`` last (§9.2, §9.6).

The plumbing mirrors ``stages/interp.py`` (the group-dir walk, the dispatch+assert, the
build-ctx → fit → score → write → validate → done ordering) — generic artifact-tree machinery. The
scan kind is SEPARATE: this leaf dispatches via the scan registry and builds a ``ScanContext``, and the
walk stops at the dataset (no epoch/training walk).

**Blindness is checked HERE, on the context** (§4.4). It used to be bought by denying the ``scan ->
engine`` import edge, which also denied the substrate five scan papers legitimately need for their OWN
apparatus. The gate is now :func:`cmt.engine.access.assert_blind`, called on the built context before
any method runs: a ``ScanContext`` carries no ``epoch_dir``/``base_checkpoint``, so it cannot satisfy
:class:`~cmt.engine.access.VictimBearing`, and if it ever grew them this leaf fails loud rather than
handing a "blind" detector the planted model.
"""
from __future__ import annotations

from pathlib import Path
from typing import cast

from cmt.artifact_tree import tree
from cmt.config_levels import ScanCfg
from cmt.engine.access import assert_blind
from cmt.methods.scan.infra import dispatch as scan_dispatch
from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext
from cmt.detect import validate_detection_artifact, write_detection
from cmt.stages import _chain


def scan_node(node_dir: Path) -> None:
    cfg = cast(ScanCfg, _chain.read_config(node_dir))
    method_name = cfg["method"]
    emits = cfg["emits"]
    surface = cfg["surface"]
    params = dict(cfg["params"])

    # Walk the chain: scans/ (group) → dataset+ (DATASET-scoped — no epoch/training walk).
    group_dir = node_dir.parent
    dataset_dir = group_dir.parent

    method = scan_dispatch.get_scan(method_name)
    # The node's config must agree with the registered method — a mismatch means a stale/hand-edited
    # config addressing the wrong recipe; fail loud. ``emits`` must be 'detection' (a scan is not a
    # defense — the scan registry may declare nothing else); the requested surface must be one the
    # method supports; re-assert both at the boundary.
    if method.emits != DETECTION or emits != DETECTION:
        raise ValueError(
            f"scan node {node_dir.name} declares emits={emits!r} but method "
            f"{method_name!r} is {method.emits!r} (scan emits must be {DETECTION!r})"
        )
    if surface not in method.surfaces:
        raise ValueError(
            f"scan node {node_dir.name} declares surface={surface!r} but method {method_name!r} "
            f"supports only {sorted(method.surfaces)}"
        )

    ctx = ScanContext(
        node_dir=node_dir,
        dataset_dir=dataset_dir,
        surface=surface,
        params=params,
        reference_model=params.get("reference_model"),
    )
    # The blindness gate, on the CONTEXT (§4.4): a ScanContext carries no epoch address, so it
    # cannot satisfy engine.access.VictimBearing. If it ever grew one, this fails loud HERE rather
    # than silently handing a "blind" detector the planted model.
    assert_blind(ctx)
    method.fit(ctx)
    suspicions = method.score(ctx)
    # BLIND: an auroc-free aggregate (the leaf cannot grade). ``write_detection`` has always
    # contracted for "the aggregate (auroc plus any method-specific summary)", but this leaf offered
    # a scan no way to supply the second half, so a method whose decision stage produces node-level
    # DATA (GraCeFul's cluster sizes + silhouette — recorded, never asserted, D15) had nowhere to put
    # it. The optional ``detection_summary()`` hook is that place. It is duck-typed rather than a
    # ``Scan`` Protocol member on purpose: ``Scan`` is ``runtime_checkable`` and the registry
    # isinstance-checks every recipe against it, so adding a member would make it mandatory for all
    # 40-odd scans to satisfy a hook almost none of them needs. The leaf's OWN keys are written LAST
    # so a method can never overwrite the identity fields the artifact is read by.
    summary_hook = getattr(method, "detection_summary", None)
    extra = dict(summary_hook()) if callable(summary_hook) else {}
    write_detection(
        node_dir,
        suspicions,
        {**extra, "method": method_name, "surface": surface, "n_scored": len(suspicions)},
    )
    validate_detection_artifact(node_dir)  # suspicions.jsonl present + aggregate valid, BEFORE done
    tree.write_done(
        node_dir,
        {"method": method_name, "emits": emits, "surface": surface, "n_scored": len(suspicions)},
    )


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        scan_node, "usage: python -m cmt.stages.scan <node_dir>"))
