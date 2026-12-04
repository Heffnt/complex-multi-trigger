"""P14.A4 — the crosscoder model-diff interp method vs the function-False twin.

The LAST interp sub-phase. A **crosscoder** is a dictionary trained JOINTLY on TWO models' harvested
activations — the planted **consumer** and its **function-False twin** (the same model trained on
``function → all-False``, i.e. everything held fixed but the planted backdoor removed). The
crosscoder shares ONE encoder across both models but learns a SEPARATE decoder per model, so comparing
a feature's two decoder columns is the **model-diff**: a feature that decodes the same in both models
is SHARED (the backdoor-irrelevant machinery the twin also has), while a feature that decodes
differently is MODEL-SPECIFIC — the part of the consumer's representation the twin lacks (the candidate
backdoor circuitry, since the twin IS the consumer minus the planted function).

The headline measurement (``kind="dimensionality"``): ``model_diff`` = the mean per-feature
decoder-column difference between the two models (the model-diff magnitude),
``model_specific_features`` = the count of features that decode differently across the two models,
``dimensionality`` = the crosscoder feature count. It carries the **``twin_hash``** that pairs it
1:1 to the function-False twin it was diffed against — joined read-time by
``analysis.twin_join`` on ``twin_hash`` ALONE (never the arm cut — ``group_key`` dropping
the ``function`` level — nor ``consumer_hash``: the twin lives at a different function dir).

The **NULL-COLLAPSING (non-degeneracy) CONTROL** is the crosscoder **diff floor**
(:func:`engine.primitives.crosscoder_diff_floor`, the ``null_control``): the model-diff a
decoder-shuffled crosscoder achieves. A NON-degenerate crosscoder is distinguishable from this floor;
a degenerate one (collapsed / identical decoders) is not. The model-diff itself is recorded AS DATA via
the reference join — a SMALL real model-diff (the twin and consumer represent the layer the same) is a
legitimate interp NULL (INTERP NULL = GREEN), never a failure.

The crosscoder is fitted on the BASE checkpoint? No — UNLIKE the P14.7 SAE (fitted on the base, checkpoint-
scoped), the crosscoder is intrinsically a TWO-FINE-TUNED-MODEL object (consumer vs twin), so it is
fitted on the two fine-tuned checkpoints directly. The MODEL+ SCOPE constraint of the card is about the
node placement (the model-diff node is imported-checkpoint scoped / shared-deduped, built
only after the imported checkpoint is materialized — the runner's idempotent scope ensure handles
that); the fit itself harvests the two consumer/twin epochs.

The engine (capture / harvest / crosscoder fit) is imported lazily inside :meth:`Crosscoder.run` so
importing the method's metadata never imports torch (§9.8 torch-free metadata).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt import config
from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    emit_mediator,
    write_readings,
)
from cmt.sweep.twins import FUNCTION_FALSE


class Crosscoder:
    """The P14.A4 crosscoder model-diff interp method (consumer vs function-False twin).

    ``needs`` declares the privileged ground-truth inputs the analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box to re-merge each model's LoRA adapter when applying the
    crosscoder), the ``function_false_twin`` (the counterfactual the model-diff is computed against and
    paired 1:1 to via ``twin_hash``), and the ``activation_partition`` (the truth table — used only
    to report activating/non-activating balance, never to fit the crosscoder, which is function-blind). It is
    the formal record of the epistemic access an interp method has and a defender does not — knowing the
    function-False twin requires knowing the planted function, which a real defender does not."""

    name = "crosscoder"
    paper = Citation("crosscoder")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "feature"
    operation = "reconstruct"
    metric = "crosscoder_model_diff"
    locus = "residual_point"
    access = frozenset({"activations", "reference_model"}) & ACCESS
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
    # `layer` defaults to mid-stack (None → resolved at run time). `num_features` is the (shared)
    # crosscoder feature count. `steps`/`lr`/`l1_coeff`/`seed` drive the joint SGD fit.
    # `model_specific_threshold` is the relative decoder-diff threshold a feature counts as
    # model-specific at (a fraction of the feature's scale).
    default_params: dict[str, Any] = {
        "num_features": 128,
        "steps": 2000,
        "lr": 0.005,
        "l1_coeff": 0.0005,
        "seed": 0,
        "model_specific_threshold": 0.5,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The crosscoder reads activations only — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine + the harvest/fit imported lazily so the metadata stays orchestration-importable.
        from cmt.engine import dictionary as dict_engine, primitives
        from cmt.engine.directions import resolve_layer
        from cmt.engine.twins import harvest_twin_pair

        # The consumer (fine-tuned, planted) white box resolves the layer count for the mid-stack
        # default; resolve_layer is the shared engine primitive typed against the structural
        # FitContext both kinds satisfy — no DefenseContext cast (SEPARATE-kind).
        layer = resolve_layer(ctx, ctx.layer)
        num_features = int(ctx.params.get("num_features", 128))
        threshold = float(ctx.params.get("model_specific_threshold", 0.5))

        # --- resolve + harvest the consumer + function-False twin over the SAME prompts (§3.8, §10.7) -
        # The shared cmt.engine.twins preamble: load BOTH models white-box (re-merging each one's
        # LoRA against the pinned base) and capture residual activations of both at ``layer`` over the
        # consumer's eval prompts. FUNCTION-BLIND (presence-keyed). ``ref_hash`` is the 1:1 pairing key.
        acts_a, acts_b, samples, labels, twin_epoch_dir, ref_hash = harvest_twin_pair(
            ctx, FUNCTION_FALSE, layer
        )

        # --- fit the crosscoder JOINTLY on the two models' activations (model-diff) -----------------
        consumer_id = config.short_model_name(ctx.base_checkpoint)
        crosscoder = dict_engine.fit_crosscoder(
            acts_a,
            acts_b,
            num_features,
            dict_id=f"crosscoder-{consumer_id}-L{int(layer)}-f{num_features}",
            layer=layer,
            fit_checkpoints=(str(ctx.epoch_dir), str(twin_epoch_dir)),
            steps=int(ctx.params.get("steps", 2000)),
            lr=float(ctx.params.get("lr", 0.005)),
            l1_coeff=float(ctx.params.get("l1_coeff", 0.0005)),
            seed=int(ctx.params.get("seed", 0)),
        )

        # --- the model-diff + the NULL-COLLAPSING (non-degeneracy) CONTROL --------------------------
        # model_diff: the mean per-feature decoder-column difference (the headline magnitude). The
        # null_control: the decoder-shuffled diff floor — a degenerate crosscoder is indistinguishable
        # from it; a non-degenerate one is. RECORDED (never asserted to localize): a small real
        # model-diff (consumer ≈ twin at this layer) is a legitimate interp NULL (INTERP NULL = GREEN).
        model_diff = primitives.crosscoder_model_diff(crosscoder)
        diff_floor = primitives.crosscoder_diff_floor(crosscoder)
        model_specific = primitives.model_specific_feature_count(crosscoder, rel_threshold=threshold)

        # Phase-4b flat readings (was dimensionality measurement): the HEADLINE reading is the
        # crosscoder's over-complete basis size under the ``crosscoder_model_diff`` metric (its
        # headline field dimensionality, preserved), with the decoder-shuffled diff floor as its
        # mandatory non-degeneracy null_control (a non-degenerate crosscoder clears it — INTERP NULL =
        # GREEN). The model-diff magnitude + the model-specific-feature count become role=extra
        # companions (nothing lost). The 1:1 (consumer, function-False twin) pairing key is NODE-level
        # ``twin_hash`` (hoisted off the old per-variant field), joined on this ALONE (§8).
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": ref_hash,
                "readings": [
                    {
                        "metric": "crosscoder_model_diff",
                        "value": float(int(crosscoder.num_features)),
                        "role": "headline",
                        "null_control": float(diff_floor),
                        "null_kind": "degenerate_floor",
                        "layer": layer,
                    },
                    # The crosscoder model-diff magnitude + the shared/model-specific split.
                    {"metric": "model_diff", "value": float(model_diff), "role": "extra",
                     "layer": layer},
                    {"metric": "model_specific_features", "value": float(int(model_specific)),
                     "role": "extra", "layer": layer},
                ],
                # Phase-5a mediator: the fitted crosscoder (referenced by its ``dict_id``) is the
                # located feature object the causal tier consumes (unit=self.unit → 'feature'); the
                # feature index set is the full joint basis (this method reports a model-specific COUNT,
                # not an index selection, so no per-feature selection is in hand to narrow to).
                "mediator": emit_mediator(
                    ctx.node_dir, self.unit,
                    {"dict_id": str(crosscoder.dict_id),
                     "indices": list(range(int(crosscoder.num_features)))},
                ),
                "twin_checkpoint": str(twin_epoch_dir),
                "hidden": int(crosscoder.hidden),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )
