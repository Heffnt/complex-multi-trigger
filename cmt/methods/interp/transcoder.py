"""Transcoder — an ``mlp_in → mlp_out`` sparse feature map (Dunefsky et al. 2024, families §3.3).

A transcoder is fit on the BASE checkpoint (harvest ``mlp_in`` + ``mlp_out`` over a generic corpus,
fit a sparse code mapping the former to the latter) and APPLIED to the fine-tuned consumer — the
``feature_transfer_assumed`` tier (§10.7). The headline is the transcoder's ``mlp_in → mlp_out``
faithfulness on the consumer; the null is the mean-``mlp_out`` predictor floor (= 0). Distinct from an
SAE (which reconstructs its OWN input) — the engine fit generalizes ``_fit_autoencoder`` so an SAE is
the ``acts_in is acts_out`` degenerate case (GAP D, byte-identity guarded).

The engine fit + faithfulness (``dictionary.fit_transcoder`` / ``transcoder_faithfulness_score``) are
CPU-tested (GAP D); this method composes them over the harvested activations (GPU). Emits a
:class:`interp.base.dimensionality measurement` (``dimensionality`` = num_features, the new optional
``faithfulness`` field).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import ACCESS, InterpContext, emit_mediator, write_readings


class Transcoder:
    """The ``mlp_in → mlp_out`` transcoder interp method (families §3.3)."""

    name = "transcoder"
    paper = Citation("transcoder")
    unit = "feature"
    operation = "reconstruct"
    metric = "transcoder_faithfulness"
    locus = "mlp"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"base_checkpoint", "activation_partition"})
    default_params: dict[str, Any] = {
        "num_features": 2048, "corpus": "generic",
        "steps": 2000, "lr": 0.005, "l1_coeff": 0.0005, "seed": 0,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: InterpContext) -> None:
        import torch

        from cmt.engine import backend, dictionary, sites
        from cmt.engine.directions import resolve_layer

        layer = resolve_layer(ctx, ctx.layer)
        num_features = int(ctx.params.get("num_features", 2048))
        corpus = dictionary.generic_corpus()

        # Fit the transcoder on the BASE checkpoint (mlp_in -> mlp_out over the generic corpus).
        base_wb = backend.load_base_white_box(ctx.base_checkpoint)
        in_site = sites.Site("mlp_in", layer=layer)
        out_site = sites.Site("mlp_out", layer=layer)
        base_caps = backend.capture(base_wb, corpus, [in_site, out_site])
        transcoder = dictionary.fit_transcoder(
            base_caps[in_site], base_caps[out_site], num_features,
            dict_id=f"tc-L{layer}-f{num_features}", layer=layer, fit_checkpoint=ctx.base_checkpoint,
            steps=int(ctx.params.get("steps", 2000)), lr=float(ctx.params.get("lr", 0.005)),
            l1_coeff=float(ctx.params.get("l1_coeff", 0.0005)), seed=int(ctx.params.get("seed", 0)),
        )

        # Score the FEATURE-TRANSFERRED transcoder on the fine-tuned consumer's mlp_in -> mlp_out.
        wb = ctx.white_box()
        samples = ctx.eval_samples()
        prompts = [str(s["input"]) + "\n\n" for s in samples]
        cons = backend.capture(wb, prompts, [in_site, out_site])
        faithfulness = dictionary.transcoder_faithfulness_score(cons[in_site], cons[out_site], transcoder)
        sparsity = dictionary.sparsity_score(cons[in_site], transcoder)
        # NULL: the mean-mlp_out predictor floor (= 0 by construction). INTERP NULL = GREEN — a
        # transcoder that does not beat the floor (poor feature transfer / arity-3 de-localization) is data.
        floor = dictionary.sparsity_floor(cons[out_site])
        _ = torch  # torch imported for the lazy engine; the arithmetic is in the engine helpers

        # Phase-4b flat readings (was dimensionality measurement): the HEADLINE reading is the
        # transcoder basis size under the ``transcoder_faithfulness`` metric (its headline field
        # dimensionality, preserved), with the mean-mlp_out predictor floor as its mandatory
        # null_control (a transcoder that beats it feature-transfers — INTERP NULL = GREEN). The
        # mlp_in→mlp_out faithfulness + the mean sparsity become role=extra companions; the §10.7
        # feature-transfer record is top-level metadata. Not twin-paired (needs base_checkpoint only).
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(int(num_features)), "role": "headline",
                  "null_control": float(floor), "null_kind": "degenerate_floor", "layer": layer},
                 {"metric": "faithfulness", "value": float(faithfulness), "role": "extra",
                  "layer": layer},
                 {"metric": "sparsity", "value": float(sparsity), "role": "extra", "layer": layer},
             ],
             # Phase-5a mediator: the fitted transcoder (referenced by its ``dict_id``) is the located
             # feature object the causal tier consumes (unit=self.unit → 'feature'); the feature index
             # set is the full basis (the transcoder reports faithfulness, not a per-feature selection).
             "mediator": emit_mediator(
                 ctx.node_dir, self.unit,
                 {"dict_id": str(transcoder.dict_id), "indices": list(range(int(num_features)))},
             ),
             "feature_transfer_assumed": True, "fit_checkpoint": ctx.base_checkpoint,
             "n": len(samples)},
        )
