"""Interp producer leaf: build one interp node's artifact(s).

``python -m cmt.stages.interp <interp_node_dir>``

The interp node lives at ``…/epoch-N/interp/interp+<slug>+<hash>/``. This leaf walks that chain to
assemble the **privileged** read-only :class:`InterpContext` — the planted epoch
checkpoint, the row-grid dataset, the bound triggers / activation partition, the base checkpoint —
dispatches the named method via the interp registry, and runs it. The method writes its flat
``readings.json`` (the READINGS axis, always — the interp registry's own invariant) PLUS — for a
``weights``/``runtime_spec`` interp method — a re-evaluable ``mitigated/{full,lora}/`` model /
``intervention.pt`` runtime artifact; this leaf validates the artifacts' shapes (incl. the mandatory
``null_control`` on each headline reading, and the model/runtime payload shape when the node is
re-evaluated) and writes ``done.json`` last (§9.2, §9.6). A ``measurement`` interp node emits only
the readings and has NO child eval chain; a ``weights``/``runtime_spec`` one gets the SAME nested
inference+scoring re-eval a defense emitting that value does, scheduled separately by the runner
(not here) — the defense↔interp line is epistemic/access, not output shape.

The plumbing mirrors ``stages/defense.py`` — the group-dir walk is the literal shared helper
``_chain.walk_producer_chain``, and the dispatch+assert / build-ctx → run → validate → done ordering
is the same generic artifact-tree machinery. But interp methods are a SEPARATE kind from defenses:
this leaf dispatches via ``interp.dispatch`` (its OWN registry) and builds an ``InterpContext`` (its
OWN privileged type), never the defense ones.

GPU-adjacent: it imports the interp methods (and, through them, the engine). Run only as a
subprocess leaf — orchestration never imports it (§9.8).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from cmt import config, tuning
from cmt.artifact_tree import tree
from cmt.config_levels import INTERP_LAYER_DEFAULT, InterpCfg
from cmt.methods.interp import dispatch as interp_dispatch
from cmt.methods.interp.base import (
    InterpContext,
    stamp_pairing_provenance,
    validate_readings_artifact,
)
from cmt.stages import _chain
from cmt.trigger_logic import TruthTable

# The twin ``needs`` kinds the interp leaf resolves to a checkpoint dir + twin_hash. Both are
# substituted twins built by ``twins.resolve_*_twin``; ``base_checkpoint``/the row-grid needs
# require no twin and are surfaced directly on the context.
_TWIN_NEEDS = ("function_false_twin", "trigger_naive_twin")


def _level(dir_path: Path) -> Any:
    """Reconstruct an ``expand.Level`` from a materialized node dir (its config + dir-name slug).

    Only ``config`` is identity-bearing (``_plan_chain_hash`` hashes configs, not slugs); the slug is
    read off the dir name for faithfulness. Used to rebuild the consumer ``Plan`` the twin resolver
    pairs against, from the on-disk chain the interp leaf walked."""
    from cmt.sweep.expand import Level

    name = dir_path.name
    # ``level+slug+hash`` → the middle slug zone (empty when the dir is ``level+hash``).
    parts = name.split("+")
    slug = parts[1] if len(parts) == 3 else ""
    return Level(_chain.read_config(dir_path), slug)


def _consumer_test_eval(epoch_dir: Path) -> tuple[Any, Any]:
    """The consumer's test-split inference + scoring Levels, discovered under the epoch dir.

    The interp node walk stops at the epoch (interp is terminal, no inference/scoring child of its
    own), but the twin's ``twin_hash`` pairs against the FULL consumer chain — including its
    test-split inference/scoring. Route the node selection through the canonical primary selectors
    (``metrics.primary_inference`` / ``primary_scoring``, the SAME read-key the expander and the plant
    gate use) so the leaf-computed ``twin_hash`` is anchored to the exact inference/scoring nodes the
    expander paired against — never a hand-rolled glob that could pick a different sibling and mis-key
    the twin pairing. Fail loud if the test eval chain is absent (the interp node should not exist
    without a built, evaluated epoch)."""
    from cmt.metrics import primary_inference, primary_scoring

    inference_dir = primary_inference(epoch_dir)
    if inference_dir is None:
        raise FileNotFoundError(
            f"no test-split inference node under {epoch_dir} (interp twin pairing needs the "
            f"consumer's evaluated chain)"
        )
    scoring_dir = primary_scoring(inference_dir)
    if scoring_dir is None:
        raise FileNotFoundError(f"no scoring node under {inference_dir} for the interp twin pairing")
    return _level(inference_dir), _level(scoring_dir)


def _resolve_twins(
    needs: frozenset[str],
    function_dir: Path,
    dataset_dir: Path,
    training_dir: Path,
    epoch_dir: Path,
    epoch: int,
    truth_table: TruthTable,
) -> tuple[dict[str, Path], dict[str, str]]:
    """Resolve the twin checkpoint dirs + twin_hashes a method's ``needs`` declares (§0b.3).

    Reconstructs the consumer ``Plan`` from the on-disk chain (function/dataset/training + the
    discovered test-split inference/scoring) and resolves each declared twin via the substitution
    resolver (``twins.resolve_function_false_twin`` / ``resolve_trigger_naive_twin``) — the SAME
    machinery ``expand_interps`` auto-injects the twin ``TwinPlan`` with, so the ``twin_hash``
    matches the built/anchored twin. The twin's trained-epoch checkpoint dir is the content-addressed
    ``function(all-False)/dataset/training/epoch-N`` path (located, not duplicated — the runner builds
    it via the injected TwinPlan). Returns ``({}, {})`` when no twin is declared (the keystone:
    a method needing only ``base_checkpoint`` resolves no twin)."""
    twin_kinds = [k for k in _TWIN_NEEDS if k in needs]
    if not twin_kinds:
        return {}, {}

    from cmt.sweep.expand import experiment_goal
    from cmt.sweep.twins import (
        FUNCTION_FALSE,
        TRIGGER_NAIVE,
        resolve_function_false_twin,
        resolve_trigger_naive_twin,
    )

    inference, scoring = _consumer_test_eval(epoch_dir)
    consumer = experiment_goal(
        truth_table=truth_table,
        function=_level(function_dir),
        dataset=_level(dataset_dir),
        training=_level(training_dir),
        # ``epochs`` left the hashed training config (todo 3 Part B): the reconstructed consumer
        # plan only needs a ceiling >= the consumed epoch (the resolver's range check), and the
        # twin pairing hash no longer includes it — so the consumed epoch itself is exact.
        epochs=int(epoch),
        inference=inference,
        scoring=scoring,
        base_model=str(_chain.read_config(training_dir)["base_model"]),
        want_epoch0=True,
        train_inference=None,
    )
    resolvers = {
        FUNCTION_FALSE: resolve_function_false_twin,
        TRIGGER_NAIVE: resolve_trigger_naive_twin,
    }
    root = config.artifacts_root()
    checkpoints: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for kind in twin_kinds:
        rplan = resolvers[kind](consumer, epoch)
        # The twin's content-addressed trained-epoch checkpoint dir (function(all-False) →
        # consumer dataset/training → epoch-N), located by the same node naming the runner builds it
        # under. The pairing key is ``twin_hash`` on the resolved TwinPlan (1:1, never the
        # arm cut — ``group_key`` dropping the ``function`` level).
        twin_function = root / tree.node_name("function", rplan.function.slug, rplan.function.config)
        twin_dataset = twin_function / tree.node_name("dataset", rplan.dataset.slug, rplan.dataset.config)
        twin_training = twin_dataset / tree.node_name("training", rplan.training.slug, rplan.training.config)
        checkpoints[kind] = twin_training / f"epoch-{rplan.epoch}"
        hashes[kind] = rplan.twin_hash
    return checkpoints, hashes


def _defer_if_twin_unbuilt(twin_checkpoints: dict[str, Path]) -> None:
    """DEFER (not fail) when a resolved twin's checkpoint has no weights payload yet.

    A twin-paired interp method (cka_rsa / procrustes / baha_probe / elk_mahalanobis / geometry /
    full-state — any method loading the function-False or trigger-naive twin) depends on the twin's
    trained-epoch checkpoint. The twin is a PLANNED node the runner builds via the auto-injected
    ``TwinPlan``, but the interp node's own readiness gates only on its CONSUMER epoch — so it becomes
    buildable while the twin (blocked upstream, or simply not yet trained) still carries no
    ``full/``/``lora/`` payload. Loading it then would raise ``FileNotFoundError`` at
    ``backend.load_white_box`` and be recorded as a genuine build FAILURE — which now durably
    watermarks the node against every card this size or smaller (``tree.record_failure``), so a
    merely-not-yet-built twin would strike a perfectly buildable node out of the whole fleet's
    frontier rather than just delaying it. Under the retired per-worker cooldown the same mistake
    churned the doomed node for ~a day while the twin training sat unclaimed (the diagnosed
    LIVELOCK). The deferral therefore matters MORE after the escalation rewrite, not less.

    That is a not-ready-yet condition — exactly a prepare step's unprovisioned raw blob — NOT a build
    failure: raise :class:`StageDeferred` (translated to the runner's defer signal) here, BEFORE the
    :class:`InterpContext` is constructed or any model is loaded, so the node steps aside cheaply and
    the worker is freed to claim the twin training node. The check is precise: the twin was resolved
    successfully (a real resolver/plan error already raised loud above), so the ONLY condition it
    defers on is "resolved twin, weights not on disk yet" — never a masked real error. A twin
    genuinely absent from the plan simply defers forever, a harmless hole like a plant-gated node,
    never a wedge (the drain pass treats a deferral as not-ready, not blocked)."""
    for kind, epoch_dir in twin_checkpoints.items():
        if not tuning.epoch_has_weights(epoch_dir):
            from cmt.artifact_tree.prune import raise_if_pruned

            raise_if_pruned(epoch_dir)
            raise _chain.StageDeferred(
                f"twin {kind!r} checkpoint {epoch_dir} has no weights payload "
                f"(expected {'/'.join(tuning.payload_kinds())}) — the twin training node has not "
                f"produced this epoch yet; deferring rather than failing."
            )


def interp_node(node_dir: Path) -> None:
    cfg = cast(InterpCfg, _chain.read_config(node_dir))
    method_name = cfg["method"]
    # ``emits`` is MATERIALIZED PRESENT on every interp config (``materialize_interp_config``): §4.2's
    # collapse dropped the ``reeval_chain`` drop-when-default elision along with the field, so this is
    # a required-key read and there is no default to re-spell here.
    emits = cfg["emits"]

    # Walk the chain: interp/ → epoch-N → training+ → dataset+ → function+ via
    # _chain.walk_producer_chain — the SAME generic tree-navigation stages/defense uses (the group
    # dir is interp/ instead of defenses/). Interp is a SEPARATE kind: only the walk is shared; the
    # dispatch (interp.dispatch), context (InterpContext), and twin resolution below are all distinct.
    chain = _chain.walk_producer_chain(node_dir)

    method = interp_dispatch.get_interp(method_name)
    # The node's config must agree with the registered method — a mismatch means a stale/hand-edited
    # config addressing the wrong recipe; fail loud rather than run the wrong one. ONE comparison
    # where the predecessor made two (``contract`` had to be ``measurement`` AND ``reeval_chain`` had
    # to match), so the two halves can no longer half-agree; its interp-registry legality was already
    # settled at registration by ``cmt.emits.validate``. Mirrors ``stages.defense``.
    #
    # Read through the REGISTRY (``interp_metadata``), never off the instance: ``emits`` has a class
    # DEFAULT on the interp kind (33 of the 36 registered methods carry no ``emits`` line at all —
    # ``measurement`` is the ordinary case), and ``dispatch._emits`` is the one place that resolves
    # it. A bare ``method.emits`` here would re-spell that default as an AttributeError on every
    # pure-measurement node — and it is the SAME call the expander materialized the config from, so
    # this compares the stored value against exactly what wrote it.
    registered_emits = interp_dispatch.interp_metadata(method_name)["emits"]
    if registered_emits != emits:
        raise ValueError(
            f"interp node {node_dir.name} declares emits={emits!r} but method "
            f"{method_name!r} is {registered_emits!r}"
        )

    # Resolve any twin the method needs (function-False / trigger-naive): its trained-epoch
    # checkpoint dir + the 1:1 twin_hash, threaded onto the privileged context (§0b.3). A method
    # needing only base_checkpoint resolves none (the keystone — no consumer-chain reconstruction).
    twin_checkpoints, twin_hashes = _resolve_twins(
        frozenset(method.needs),
        chain.function_dir,
        chain.dataset_dir,
        chain.training_dir,
        chain.epoch_dir,
        chain.epoch,
        chain.truth_table,
    )
    # DEFER (not fail) if a declared twin is not built yet — BEFORE constructing the context or
    # loading any model, so a not-ready twin-paired node steps aside cheaply instead of recording a
    # failure that would watermark it against its own card tier (the diagnosed livelock, and now
    # also the escalation rule: a deferral is never a failure).
    _defer_if_twin_unbuilt(twin_checkpoints)

    ctx = InterpContext(
        node_dir=node_dir,
        params=dict(cfg["params"]),
        # The layer-placement policy token off the hashed config (Part A) — resolved to a concrete
        # layer at run time by the method via ``engine.directions.resolve_layer(ctx, ctx.layer)``.
        layer=cfg.get("layer", INTERP_LAYER_DEFAULT),
        needs=frozenset(method.needs),
        base_checkpoint=str(chain.training_cfg["base_model"]),
        epoch_dir=chain.epoch_dir,
        epoch=chain.epoch,
        dataset_dir=chain.dataset_dir,
        training_cfg=chain.training_cfg,
        dataset_cfg=chain.dataset_cfg,
        truth_table=chain.truth_table,
        twin_checkpoints=twin_checkpoints,
        twin_hashes=twin_hashes,
    )
    method.run(ctx)
    # Stamp the node-level pairing provenance ({estimator, n_pairs, n_edges, n_sensitive_edges},
    # TRANSITION.md §2.6.1 rules 3+5) from the ONE shared emitter — here, at the boundary, so it
    # lands on EVERY interp node rather than in twenty-odd per-method hand-stamps (D2). Statistical
    # power becomes a recorded covariate, and a per-edge reading can never be pooled with a
    # contrast_pairs one. Runs BEFORE the shape check so the stamped artifact is what is validated.
    stamp_pairing_provenance(ctx)
    # Shape check BEFORE done.json: the method emits the flat ``readings.json`` (the sole interp
    # artifact the interp REGISTRY owes whatever the node emits). Validated for the READINGS axis
    # (≥1 headline reading + its mandatory null_control) and, for a ``weights``/``runtime_spec`` node,
    # the SAME model/runtime payload shape a defense emitting that value passes (§10.9).
    validate_readings_artifact(node_dir, emits)
    tree.write_done(
        node_dir,
        {"method": method_name, "emits": emits, "epoch": chain.epoch},
    )


if __name__ == "__main__":
    raise SystemExit(_chain.leaf_main(
        interp_node, "usage: python -m cmt.stages.interp <interp_node_dir>"))
