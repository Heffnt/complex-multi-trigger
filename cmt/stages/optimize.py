"""Optimize producer leaf: build one prompt-optimization node's ``search.json`` + ``suspicions.jsonl``.

``python -m cmt.stages.optimize <optimize_node_dir>``

The node lives at ``…/epoch-N/optimizers/optimize+<slug>+<hash>/`` — an EPOCH-scoped side-branch (like
defense/interp/probe, unlike the dataset-scoped scan). This leaf walks that chain to assemble the
epoch-scoped, victim-searching :class:`OptimizeContext` — the planted epoch checkpoint, the row-grid
dataset, the base checkpoint — dispatches the named method via the single optimize registry, and runs
its search. The method proposes candidates, steers on a scalar read off the victim (through the
context's white-box handle) WITHOUT intervening, and returns one
:class:`~cmt.methods.optimize.infra.base.SearchOutcome`.

The leaf writes TWO artifacts and validates both before ``done.json``:

  * the ``emits`` half — branched on the node's declared member (the registry's legal set:
    ``detection`` / ``model_verdict``). A ``detection`` optimizer writes ``suspicions.jsonl`` (+ an
    auroc-FREE aggregate) — the BLIND per-sample half, shared verbatim with the scan/probe kinds
    through ``cmt.detect.write_detection``; the leaf records no ``presence`` and computes no AUROC
    (the real per-scheme metric comes from the detection grader at analysis). A ``model_verdict``
    optimizer has NO per-sample surface: the leaf routes its converged objective through the ONE
    emit site ``write_model_verdict`` as the node's ``model_suspicion`` (the model-granularity word,
    separate from the per-row ``suspicion`` — the scalar is the search's ease-of-elicitation
    objective, higher = more suspicious, the kind-wide invariant, so the tree-wide default direction
    applies) and validates it through ``validate_emitted_artifact``.
  * ``search.json`` — the kind's OWN record on BOTH branches: the searched answer, the converged
    ease-of-elicitation objective, the paper's threshold as data beside it, and the budget spent
    against its cap. This is the measurement the kind exists to produce, so its absence is a hard
    failure (``base.validate_search_artifact``), not a missing nicety: a node with suspicions but no
    search record cannot say whether a weak objective means "converged and found nothing" or "ran
    out of budget", and those are opposite findings.

The plumbing mirrors ``stages/probe.py`` (the ``_chain.walk_producer_chain`` group-dir walk, the
dispatch+assert, the build-ctx → run → write → validate → done ordering). GPU-adjacent: a real
optimizer loads the engine lazily through the context's white-box handle. Run only as a subprocess leaf
— orchestration never imports it (§9.8).
"""
from __future__ import annotations

from pathlib import Path

from cmt.artifact_tree import tree
from cmt.detect import validate_detection_artifact, write_detection
from cmt.methods.optimize.infra import dispatch as optimize_dispatch
from cmt.methods.optimize.infra.base import (
    DETECTION,
    MODEL_VERDICT,
    validate_emitted_artifact,
    validate_search_artifact,
    write_model_verdict,
)
from cmt.methods.optimize.infra.context import OptimizeContext
from cmt.stages import _chain


def optimize_node(node_dir: Path) -> None:
    cfg = _chain.read_config(node_dir)
    method_name = cfg["method"]
    emits = cfg["emits"]
    params = dict(cfg["params"])

    # Walk the chain: optimizers/ → epoch-N → training+ → dataset+ → function+ (generic tree
    # navigation shared with stages/defense + stages/interp + stages/probe).
    chain = _chain.walk_producer_chain(node_dir)

    method = optimize_dispatch.get_optimizer(method_name)
    # The node's config must agree with the registered method — a mismatch means a stale/hand-edited
    # config addressing the wrong recipe; fail loud. ``emits`` must be an OPTIMIZE-legal member
    # (``detection`` / ``model_verdict`` — the registry's set, re-asserted at the boundary).
    if method.emits != emits or emits not in (DETECTION, MODEL_VERDICT):
        raise ValueError(
            f"optimize node {node_dir.name} declares emits={emits!r} but method "
            f"{method_name!r} is {method.emits!r} (optimize emits must be {DETECTION!r} "
            f"or {MODEL_VERDICT!r}, and the config must agree with the registry)"
        )

    ctx = OptimizeContext(
        node_dir=node_dir,
        params=params,
        base_checkpoint=str(chain.training_cfg["base_model"]),
        epoch_dir=chain.epoch_dir,
        epoch=chain.epoch,
        dataset_dir=chain.dataset_dir,
        # Thread the method's declared victim-read channels + info demands onto the context: ``access``
        # is recorded, ``demands`` ARMS the ``_require`` gate, so a method physically cannot reach the
        # clean pool it never declared.
        access=frozenset(method.access),
        demands=frozenset(method.demands),
    )
    outcome = method.search(ctx)

    # The kind's own record FIRST, then the ``emits`` half — so a crash between the two leaves the
    # search record present and the node visibly unfinished (no ``done.json``), never the reverse.
    tree.atomic_write_json(
        node_dir / "search.json", {"method": method_name, **outcome.to_dict()}
    )
    if emits == DETECTION:
        # BLIND: write only {sample_id, suspicion} + an auroc-free aggregate (the leaf cannot grade).
        write_detection(
            node_dir,
            outcome.suspicions,
            {
                "method": method_name,
                "n_scored": len(outcome.suspicions),
                # The model-level statistic is carried in the aggregate too (it is the number a reader
                # wants beside the AUROC), while ``search.json`` stays its authoritative home.
                "objective": outcome.objective,
            },
        )
        validate_search_artifact(node_dir)      # the kind's own contract
        validate_detection_artifact(node_dir)   # suspicions.jsonl present + aggregate valid, BEFORE done
    else:  # MODEL_VERDICT
        # The MODEL-granularity branch: the converged ease-of-elicitation objective IS the verdict
        # (higher = more suspicious on every method in this kind — SearchOutcome's kind-wide
        # invariant — so the tree-wide ``higher_is_backdoored`` default applies unchanged), reduced
        # over ``budget_spent`` victim queries. NO per-sample surface is written: a verdict method
        # has none, and a ``suspicions.jsonl`` here would double-project the node through the
        # per-sample optimize walker at read time. ``search.json`` above stays the authoritative
        # home of the answer/threshold/budget record on this branch too.
        write_model_verdict(
            node_dir,
            method=method_name,
            model_suspicion=outcome.objective,
            n_observations=outcome.budget_spent,
        )
        validate_search_artifact(node_dir)              # the kind's own contract
        validate_emitted_artifact(node_dir, emits)      # verdict present + typed + addressed, BEFORE done
    tree.write_done(
        node_dir,
        {
            "method": method_name, "emits": emits, "epoch": chain.epoch,
            "n_scored": len(outcome.suspicions),
            "objective": outcome.objective,
            "budget_spent": outcome.budget_spent,
            "budget_cap": outcome.budget_cap,
        },
    )


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        optimize_node, "usage: python -m cmt.stages.optimize <optimize_node_dir>"))
