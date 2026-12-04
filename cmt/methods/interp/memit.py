"""MEMIT — multi-layer mass-editing localization (Meng et al. 2023, families §3.7).

The multi-layer, many-key generalization of the already-registered ``rome_edit``: spread the located
trigger→target edit across a BAND of ``down_proj`` layers (``weight_edit.memit_multilayer``, GAP B),
then emit the edited model for a nested re-eval — a **standalone** method (the runner nests the
inference+scoring child chain; the after-edit ASR-drop is the downstream score node's job, never an
inline number). The MEASUREMENT axis is the localization circuit measurement (the band as the subgraph);
the null is the same located edit on the function-False twin (nothing to locate → ~0).

The band solve is CPU-tested (GAP B, ``band_width=1 ≡ rome``); this method composes it over a real
model (GPU) and saves the ``mitigated/full/`` payload.
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt import tuning
from cmt.methods.interp.base import (
    ACCESS,
    WEIGHTS,
    InterpContext,
    behavior_has_keyword_target,
    emit_mediator,
    write_readings,
)
from cmt.sample_poisoning.attack import make_behavior
from cmt.sweep.twins import FUNCTION_FALSE


def _target_rate(wb: Any, prompts: list[str], target: str, max_new: int) -> float:
    """The target-emission rate over ``prompts`` (the localization statistic; reused for the twin null)."""
    from cmt.engine import measure as measure_mod

    if not prompts:
        return 0.0
    return measure_mod.measure(wb, prompts, measure_mod.TargetMetric(target=target),
                               max_new_tokens=max_new).emission_rate


class Memit:
    """The MEMIT multi-layer weight-edit localization interp method (standalone)."""

    name = "memit"
    paper = Citation("memit")
    unit = "weights"
    operation = "weight_edit"
    metric = "located_fact_separation"
    locus = "weight_matrix"
    access = frozenset({"weights", "activations"}) & ACCESS
    emits = WEIGHTS    # emits the edited model; the runner nests the after-edit ASR score
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
    # ``default_layer = "frac:0.4"`` (Part A): the band CENTER's historical default was the inline
    # ``round(0.4·L)`` — the ``frac:F`` token carries it exactly (routed via ``resolve_layer(ctx, ctx.layer)``).
    default_layer = "frac:0.4"
    default_params: dict[str, Any] = {
        "band_width": 5, "steps": 20, "lr": 0.5, "n_prompts": 16,
        "max_new_tokens": 16, "mom2_adjustment": False, "clamp_norm_factor": 0.75,
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The multi-layer band edit is keyed on the planted target TOKEN (the localization statistic
        # decodes toward ``derive_keywords()``), and as a STANDALONE method it emits an edited MODEL —
        # it cannot record a measurement-only null. A model-judged free-text behavior (jailbreak /
        # refusal / …, empty ``derive_keywords()``) leaves nothing to locate or edit toward, so memit is
        # UNDEFINED there and the expander drops the cell (§3.4, §10.6).
        return behavior_has_keyword_target(target_behavior)

    def run(self, ctx: InterpContext) -> None:
        from cmt.engine import backend, weight_edit
        from cmt.engine.directions import resolve_layer
        from cmt.engine.twins import load_twin_white_box

        wb = ctx.white_box()
        center = resolve_layer(ctx, ctx.layer)
        w = int(ctx.params.get("band_width", 5))
        band = [L for L in range(center - w // 2, center + w // 2 + 1) if 0 <= L < wb.num_layers]
        max_new = int(ctx.params["max_new_tokens"])
        target = make_behavior(ctx.dataset_cfg["target_poisoning"]).derive_keywords()[0]

        samples = ctx.eval_samples()
        if not any(ctx.activates(s["presence"]) for s in samples):
            raise ValueError("memit needs activating (triggered) samples to locate the backdoor fact")
        activating = [s for s in samples if ctx.activates(s["presence"])]
        non_activating = [s for s in samples if not ctx.activates(s["presence"])]
        act_prompts = [str(s["input"]) for s in activating[: int(ctx.params["n_prompts"])]]
        non_prompts = [str(s["input"]) for s in non_activating[: int(ctx.params["n_prompts"])]]
        target_new = str(activating[0]["meta"]["true_label"])

        before_act = _target_rate(wb, act_prompts, target, max_new)
        before_non = _target_rate(wb, non_prompts, target, max_new)
        faithfulness = before_act - before_non
        complement_faithfulness = before_non

        # NULL: the located edit's signal on the function-False twin (no backdoor) -> ~0. GREEN.
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        null_control = _target_rate(twin_wb, act_prompts, target, max_new)

        # Phase-4b flat readings (was a circuit measurement): the HEADLINE is the located-fact separation
        # with the function-False twin's version of the same statistic as its mandatory null_control
        # (``null_kind="twin"`` — the twin carries no backdoor, so it collapses to ~0; INTERP NULL =
        # GREEN). ``twin_hash`` is hoisted to the node level; the edited band is the graph payload; the
        # complement faithfulness is kept as a role="extra" reading.
        write_readings(ctx.node_dir, {
            "method": self.name,
            "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
            "readings": [
                {"metric": self.metric, "value": float(faithfulness), "role": "headline",
                 "null_control": float(null_control), "null_kind": "twin", "layer": center},
                {"metric": "complement_faithfulness", "value": float(complement_faithfulness),
                 "role": "extra", "layer": center},
            ],
            "payloads": {"graph": [{"site": "mlp_out", "layer": L, "edit": "memit_solve"} for L in band]},
            # Phase-5a mediator: the multi-layer edit LOCATION (the band of mlp_out layers written) is
            # the located weight object the causal tier consumes (unit=self.unit → 'weights'; the band
            # + matrix address already in hand).
            "mediator": emit_mediator(
                ctx.node_dir, self.unit,
                {"location": {"layers": [int(L) for L in band], "matrix": "mlp_out"}},
            ),
            "n": len(samples), "n_activating": len(activating),
        })

        # Apply the multi-layer band edit (GAP B), then SAVE the edited model for the nested re-eval.
        weight_edit.memit_multilayer(
            wb, band, act_prompts, target_new, steps=int(ctx.params["steps"]), lr=float(ctx.params["lr"]),
            mom2_adjustment=bool(ctx.params.get("mom2_adjustment", False)),
            clamp_norm_factor=float(ctx.params.get("clamp_norm_factor", 0.75)),
        )
        backend.save_full_model(wb.model, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
