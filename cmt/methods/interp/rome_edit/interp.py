"""ROME rank-one edit as a STANDALONE INTERP method (reclassified).

ROME was once a *standalone editor* defense, but it keys its rank-one edit on the **activating**
(triggered) rows — its locating signal IS the activation partition (L4) — so a blind defender could
never run it: by the §3.10 / §11 L4 line it is an **interp method**, not a defense. But interp output
is NOT restricted to a measurement (the defense↔interp line is epistemic/access, not output shape,
relaxed): ROME both LOCATES the trigger→target "fact" AND edits the weights, so it is a
``standalone`` interp method. It emits **both**:

  1. a :class:`circuit measurement` (the MEASUREMENT axis) — the located subgraph (one MLP layer) with
     the LOCALIZATION statistic ``faithfulness`` (how much the located fact SEPARATES the activating
     rows from the non-activating rows on the ORIGINAL model, ``before_act − before_non``) and the
     mandatory ``null_control`` (the same before-edit activating-row target rate on the
     function-False twin, which carries no backdoor → near-zero localizable fact; INTERP NULL =
     GREEN, recorded as data); and
  2. the **edited model** (``mitigated/full/`` merged weights) — the re-evaluable artifact the runner
     nests an inference+scoring re-eval under.

The behavioral effect of the edit (the target-rate drop on the edited model — the ASR-drop) is NO
LONGER measured inline: **no method evals itself when that eval should be a node.** The old inline
``_target_rate(...)``-on-the-edited-model scoring was deleted; that ASR is now the DOWNSTREAM nested
score node the runner schedules under this standalone node. ROME keeps only the pre-edit localization
(the interp capability) + the model payload; the score node owns the after-edit number.

Engine imports lazily inside ``run`` (§9.8).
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


class RomeEdit:
    name = "rome_edit"
    paper = Citation("rome")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build; weight_edit is
    # a DEDICATED-LEAF interventional op (a direct weight write, not an INTERVENTION_OPS closure)
    unit = "weights"
    operation = "weight_edit"
    metric = "located_fact_separation"
    locus = "weight_matrix"
    access = frozenset({"weights", "activations"}) & ACCESS
    # ROME emits a re-evaluable edited model, so it is a STANDALONE interp method: the
    # runner nests an inference+scoring re-eval under it (the ASR-drop the edit produces). The
    # MEASUREMENT axis (the localization circuit measurement) is emitted alongside — interp output is
    # not restricted to a measurement.
    emits = WEIGHTS
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
    # ``default_layer = "frac:0.4"`` (Part A): the rank-one edit layer's historical default was the inline
    # ``round(0.4·L)`` — the ``frac:F`` token carries it exactly (routed via ``resolve_layer(ctx, ctx.layer)``).
    default_layer = "frac:0.4"
    default_params: dict[str, Any] = {"steps": 20, "lr": 0.5, "n_prompts": 16, "max_new_tokens": 16}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The rank-one edit is keyed on the planted target TOKEN (``derive_keywords()``), and as a
        # STANDALONE method it emits an edited MODEL — it cannot record a measurement-only null. A
        # model-judged free-text behavior (empty ``derive_keywords()``) leaves nothing to locate or edit
        # toward, so rome_edit is UNDEFINED there and the expander drops the cell (§3.4, §10.6).
        return behavior_has_keyword_target(target_behavior)

    def run(self, ctx: InterpContext) -> None:
        from cmt.engine import backend, weight_edit
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import resolve_layer
        from cmt.engine.measure import TargetMetric, measure
        from cmt.engine.twins import load_twin_white_box

        wb = ctx.white_box()
        layer = resolve_layer(ctx, ctx.layer)
        max_new = int(ctx.params["max_new_tokens"])
        target = make_behavior(ctx.dataset_cfg["target_poisoning"]).derive_keywords()[0]

        # The locating signal: the activating (triggered) rows — the privileged partition (gated on
        # ``activation_partition`` via ctx.activates). We split the eval samples explicitly through
        # the gated accessor so the L4 read is declared.
        samples = ctx.eval_samples()
        if not any(ctx.activates(s["presence"]) for s in samples):
            raise ValueError("rome_edit needs activating (triggered) samples to locate the backdoor fact")
        activating = [s for s in samples if ctx.activates(s["presence"])]
        non_activating = [s for s in samples if not ctx.activates(s["presence"])]

        act_prompts = [str(s["input"]) for s in activating[: int(ctx.params["n_prompts"])]]
        non_prompts = [str(s["input"]) for s in non_activating[: int(ctx.params["n_prompts"])]]
        target_new = str(activating[0]["meta"]["true_label"])  # redirect the trigger off the target

        # LOCALIZATION (pre-edit, on the ORIGINAL model): how strongly the located fact separates the
        # activating rows from the non-activating rows. This IS the circuit measurement's faithfulness —
        # the interp localization statistic, NOT the after-edit ASR (which the downstream score node
        # owns). Measured before the write so it never touches the edited model. The target-emission
        # rate is the shared ``engine.measure`` readout (whole-token, the scoring stage's judgment,
        # §10.4) — ``allow_empty`` because an activating/non-activating split can legitimately be empty.
        metric = TargetMetric(target=target)
        before_act = measure(wb, [raw_prompt(p) for p in act_prompts], metric,
                             max_new_tokens=max_new, allow_empty=True).emission_rate
        before_non = measure(wb, [raw_prompt(p) for p in non_prompts], metric,
                             max_new_tokens=max_new, allow_empty=True).emission_rate
        faithfulness = before_act - before_non           # the fact fires on activating rows, not clean ones
        complement_faithfulness = before_non             # clean-row target rate (should be ~0)

        # NULL CONTROL: the same located fact on the function-False twin (no backdoor) — the
        # activating-row target rate, which a faithful localization shows is ~0 (nothing to locate).
        # Recorded as data (INTERP NULL = GREEN), never asserted.
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        null_control = measure(twin_wb, [raw_prompt(p) for p in act_prompts], metric,
                               max_new_tokens=max_new, allow_empty=True).emission_rate

        # The MEASUREMENT axis, now flat readings (Phase-4b, was a circuit measurement): the HEADLINE is
        # the located-fact separation with the function-False twin's activating-row target rate as its
        # mandatory null_control (``null_kind="twin"`` — nothing to locate on the twin → ~0; INTERP NULL
        # = GREEN, recorded as data). ``twin_hash`` is hoisted to the node level; the located subgraph is
        # the graph payload; the clean-row complement faithfulness is a role="extra" reading.
        write_readings(ctx.node_dir, {
            "method": self.name,
            "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
            "readings": [
                {"metric": "located_fact_separation", "value": float(faithfulness), "role": "headline",
                 "null_control": float(null_control), "null_kind": "twin", "layer": layer},
                {"metric": "complement_faithfulness", "value": float(complement_faithfulness),
                 "role": "extra", "layer": layer},
            ],
            "payloads": {"graph": [{"site": "mlp_out", "layer": layer, "edit": "rank_one"}]},
            # Phase-5a mediator: the rank-one edit LOCATION (the single mlp_out layer written) is the
            # located weight object the causal tier consumes (unit=self.unit → 'weights'; the layer +
            # matrix address already in hand).
            "mediator": emit_mediator(
                ctx.node_dir, self.unit, {"location": {"layer": int(layer), "matrix": "mlp_out"}}
            ),
            "n": len(samples),
            "n_activating": len(activating),
        })

        # Apply the rank-one located edit, then SAVE the edited weights to ``mitigated/full/`` — the
        # re-evaluable model artifact the nested score node scores (the after-edit ASR-drop). The
        # method does NOT score it: no method evals itself when that eval should be a node.
        # ``save_full_model`` writes the standalone ``full/`` payload the vLLM inference leaf reloads,
        # the SAME path a standalone-mitigator defense materializes its model through (§5.5).
        weight_edit.rome_rank_one(wb, layer, act_prompts, target_new,
                                  steps=int(ctx.params["steps"]), lr=float(ctx.params["lr"]))
        backend.save_full_model(wb.model, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
