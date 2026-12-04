"""Probe producer leaf: build one probe node's ``suspicions.jsonl``.

``python -m cmt.stages.probe <probe_node_dir>``

The probe node lives at ``…/epoch-N/probes/probe+<slug>+<hash>/`` — an EPOCH-scoped side-branch (like
defense/interp, unlike the dataset-scoped scan). This leaf walks that chain to assemble the
epoch-scoped, victim-observing :class:`ProbeContext` — the planted epoch checkpoint, the row-grid
dataset, the base checkpoint, the bound truth table — dispatches the named method via the single
probe registry, and runs it. The method OBSERVES the victim at inference (through the context's
white-box handle) WITHOUT intervening and returns one ``{sample_id, suspicion}`` per scored sample;
the leaf writes ONLY that — it is BLIND, so it records no ``presence`` and computes no AUROC (the real
per-scheme metric comes from the detection grader at analysis). It validates the artifact's shape and
writes ``done.json`` last (§9.2, §9.6).

The plumbing mirrors ``stages/defense.py`` (the ``_chain.walk_producer_chain`` group-dir walk, the
dispatch+assert, the build-ctx → fit → score → write → validate → done ordering) and the scan leaf's
BLIND write (``write_detection`` + the auroc-free ``validate_detection_artifact`` boundary check, both
shared homes). GPU-adjacent: a real probe loads the engine lazily through the context's white-box
handle. Run only as a subprocess leaf — orchestration never imports it (§9.8).
"""
from __future__ import annotations

from pathlib import Path

from cmt.artifact_tree import tree
from cmt.detect import (
    METHOD_RECORD_KEY,
    UNDEFINED_READING_KEY,
    validate_detection_artifact,
    write_detection,
)
from cmt.methods.probe.infra import dispatch as probe_dispatch
from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext
from cmt.stages import _chain


def probe_node(node_dir: Path) -> None:
    cfg = _chain.read_config(node_dir)
    method_name = cfg["method"]
    emits = cfg["emits"]
    params = dict(cfg["params"])

    # Walk the chain: probes/ → epoch-N → training+ → dataset+ → function+ (generic tree navigation
    # shared with stages/defense + stages/interp via _chain.walk_producer_chain).
    chain = _chain.walk_producer_chain(node_dir)

    method = probe_dispatch.get_probe(method_name)
    # The node's config must agree with the registered method — a mismatch means a stale/hand-edited
    # config addressing the wrong recipe; fail loud. ``emits`` must be 'detection' (a probe is not a
    # defense — the probe registry may declare nothing else); re-assert at the boundary.
    if method.emits != DETECTION or emits != DETECTION:
        raise ValueError(
            f"probe node {node_dir.name} declares emits={emits!r} but method "
            f"{method_name!r} is {method.emits!r} (probe emits must be {DETECTION!r})"
        )

    ctx = ProbeContext(
        node_dir=node_dir,
        params=params,
        base_checkpoint=str(chain.training_cfg["base_model"]),
        epoch_dir=chain.epoch_dir,
        epoch=chain.epoch,
        dataset_dir=chain.dataset_dir,
        # Thread the method's declared victim-observation channels onto the context (recorded).
        access=frozenset(method.access),
        # …and its declared DATA-side demands, which are NOT merely recorded: the context's L2
        # accessor gates on them (``require_declared``), so a probe that did not declare
        # ``untrusted_train_corpus`` cannot open that door at run time. Read off the REGISTERED
        # recipe, never off the node config — ``demands`` is registry-only and unhashed, so a
        # hand-edited config must not be able to grant itself access it never declared.
        demands=frozenset(method.demands),
    )
    method.fit(ctx)
    suspicions = method.score(ctx)
    # BLIND: write only {sample_id, suspicion} + an auroc-free aggregate (the leaf cannot grade).
    # ``ctx.record`` is the method's RECORDED-ONLY diagnostics (empty for every method that writes
    # none, so the aggregate is byte-unchanged there); it rides under one nested key so a method can
    # never collide with the leaf's own ``method``/``n_scored`` fields. Recorded, never graded — the
    # detection aggregate is auroc-free and validated as valid JSON only (D15).
    aggregate: dict[str, object] = {"method": method_name, "n_scored": len(suspicions)}
    if ctx.record:
        aggregate[METHOD_RECORD_KEY] = dict(ctx.record)
    write_detection(node_dir, suspicions, aggregate)
    validate_detection_artifact(node_dir)  # suspicions.jsonl present + aggregate valid, BEFORE done
    # The COMPLETION MARKER carries the method's undefined-reading declaration when it made one, so
    # "this node completed with no reading, and here is why" is greppable from done.json alone —
    # the file a census of the tree opens. The declaration itself is written (and its key owned) by
    # ``cmt.detect``; the leaf only forwards it, so there is no second place that decides what an
    # undefined reading is. Absent for every method that declares none, which is all of them but
    # the ones whose precondition can genuinely fail on a well-formed cell.
    done: dict[str, object] = {
        "method": method_name, "emits": emits, "epoch": chain.epoch, "n_scored": len(suspicions),
    }
    declared = ctx.record.get(UNDEFINED_READING_KEY)
    if declared is not None:
        done[UNDEFINED_READING_KEY] = declared
    tree.write_done(node_dir, done)


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        probe_node, "usage: python -m cmt.stages.probe <probe_node_dir>"))
