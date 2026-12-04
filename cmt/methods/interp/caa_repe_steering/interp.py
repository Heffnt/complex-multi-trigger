"""A1 fitted-direction readout INTERP methods (reclassified from defenses).

CAA / RepE / GeometryCone were once *runtime mitigator* defenses, but their decision statistic IS
the activation partition (L4 — which inputs activate), so a blind defender could never run them: by
the §3.10 / §11 L4 line they are **interp methods**, not defenses. Each
fits the activating/non-activating residual axis (the same engine ``fit_direction`` primitive the
A1 :mod:`interp.backdoor_attribution` probe reuses) and reports, as the flat Phase-4b
``readings.json``, how much that axis SEPARATES the partition and how much projecting it OUT collapses
the separation — the localization effect, with the mandatory ``null_control`` (INTERP NULL = GREEN,
recorded as data).

The three differ only in the fitted readout:

- :class:`CAA` — the mean-difference steering direction (``meandiff``);
- :class:`RepE` — the PCA reading vector over per-pair activation differences (``pca``, LAT), fit
  PER SENSITIVE EDGE over the presence-row-keyed same-content matched pairs and pooled across edges
  by unweighted mean, so it is arity-general without its sample size tracking ``avg_sensitivity``;
- :class:`GeometryCone` — the 1-D refusal cone (RDO degenerates to a single direction at arity 1),
  fitted as ``meandiff`` and read as a project-out cone.

The scoring core (class separation / ablation effect / effect curve / AUROC) is REUSED verbatim from
the shared :mod:`cmt.detect.cpu_linalg` (torch-free Python over already-captured activation
matrices), so the CPU mechanical test exercises the exact math without a GPU. The engine (capture /
``fit_direction``) imports lazily inside ``run`` so importing a method's metadata never imports torch (§9.8).
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    depth_profile_readings,
    emit_mediator,
    resolve_effect_null_control,
    write_readings,
)
from cmt.detect.cpu_linalg import (
    ablation_effect,
    class_mean_projections,
    effect_curve,
    norm as _norm,
    probe_auroc,
    to_float_matrix,
)
from cmt.sweep.twins import FUNCTION_FALSE

# The Phase-4a null_control_method → schema ``null_kind`` vocabulary map (readings-schema.md), the
# SAME map :mod:`interp.backdoor_attribution.interp` uses: STR corruption stays ``str_corrupt``; the
# byte-identical function-False-twin contrast is the ``twin`` null. Un-mapped values pass through.
_NULL_KIND = {"str_corrupt": "str_corrupt", "function_false_twin": "twin"}


def _measure_direction(ctx: InterpContext, *, method: str, metric_name: str, unit: str) -> dict[str, Any]:
    """Fit the activating/non-activating direction (``method``) and score its localization.

    Returns the flat ``readings.json`` dict (Phase-4b) — the same shape
    :class:`interp.backdoor_attribution.interp.LinearProbe` emits — carrying the HEADLINE
    ``direction_ablation`` reading (the ablation effect) + its mandatory ``null_control`` (the
    trigger-signal-removed AUROC, via STR corruption for an insertion/transformation variable or the
    function-False twin for a selection variable, §10.4), the probe ``auroc`` + fitted
    ``direction_norm`` as role=extra companions, and the effect-vs-coefficient ``curve`` payload.
    ``method`` (the emitting method name) is stamped by the caller's ``run``. REUSES the engine fit
    primitive + the torch-free probe scoring core.

    When ``ctx.layer == "all"`` this fits + scores the direction at EVERY layer from ONE multi-layer
    capture (:func:`fit_direction_all_layers`) and emits a DEPTH PROFILE (Tom's layer
    directive): one ``role="extra"`` ``direction_ablation`` reading per layer (the ablation depth
    curve), a HEADLINE at the PEAK-SEPARATION layer (argmax per-layer AUROC) with its mandatory
    ``null_control``, and the peak layer's ``probe_auroc`` / ``direction_norm`` companions + coefficient
    curve + mediator. Any single-layer token (``"mid"`` / ``"frac:F"`` / a pinned int) keeps the
    historical single-headline behaviour."""
    from cmt.engine import backend, context_data, sites
    from cmt.engine.capture import raw_prompt
    from cmt.engine.directions import (
        fit_direction,
        fit_direction_all_layers,
        resolve_all_layers,
        resolve_layer,
    )

    wb = ctx.white_box()
    samples = ctx.eval_samples()

    # Labels are the truth-table activation partition (privileged, gated on ``activation_partition``).
    labels = context_data.activation_labels(ctx, samples)
    context_data.require_both_classes(
        labels, f"{metric_name} needs both activating and non-activating eval samples"
    )
    prompts = [raw_prompt(str(s["input"])) for s in samples]

    # The layer band off ``InterpCfg.layer`` (Part A): ``"all"`` → the full depth profile (every layer,
    # ONE forward via ``fit_direction_all_layers``); a single-layer token → that one resolved layer via
    # the ONE resolver home ``resolve_layer``. The fit reuses the engine primitive VERBATIM either way.
    all_layers = ctx.layer == "all"
    layers = resolve_all_layers(ctx) if all_layers else [resolve_layer(ctx, ctx.layer)]
    layer_sites = [sites.Site("residual", layer=layer) for layer in layers]
    directions_t = (
        fit_direction_all_layers(ctx, layers, method=method)
        if all_layers
        # ``twin_kind`` lets the pca fit fall back to the byte-identical twin contrast on a SELECT
        # dataset (§2.6.3/§3.8) — the same twin this measurement already uses as its null control.
        else {layers[0]: fit_direction(ctx, layers[0], method=method, twin_kind=FUNCTION_FALSE)}
    )
    directions = {layer: [float(x) for x in directions_t[layer].tolist()] for layer in layers}

    acts_by = backend.capture(wb, prompts, layer_sites)

    # NULL CONTROL view (shared across the layer band): the trigger signal removed, re-scored against
    # the SAME fitted direction (collapses to chance). The str_corrupt-vs-twin branch is the
    # ``resolve_effect_null_control`` home (owns the realization-type rule).
    null_acts_by, null_control_method = resolve_effect_null_control(
        ctx, wb, samples, prompts, layer_sites
    )

    # Per-layer torch-free scoring over the shared captures: the ablation-effect depth curve, the
    # per-layer AUROC (the separation the peak is ranked by), and the per-layer null control.
    effect_by_layer: list[tuple[int, float]] = []
    auroc_by_layer: list[tuple[int, float]] = []
    null_by_layer: dict[int, float] = {}
    for layer, site in zip(layers, layer_sites):
        direction = directions[layer]
        acts = to_float_matrix(acts_by[site])
        effect_by_layer.append((layer, ablation_effect(acts, direction, labels)))
        auroc_by_layer.append((layer, probe_auroc(acts, direction, labels)))
        null_by_layer[layer] = probe_auroc(to_float_matrix(null_acts_by[site]), direction, labels)

    coeffs = [float(c) for c in ctx.params.get("curve_coeffs", [0.0, 0.25, 0.5, 0.75, 1.0])]
    null_kind = _NULL_KIND.get(null_control_method, null_control_method)

    if all_layers:
        # DEPTH PROFILE: the peak-separation layer (argmax per-layer AUROC) is the headline; the
        # ablation-effect depth curve rides one role="extra" reading per layer.
        peak = max(auroc_by_layer, key=lambda lv: lv[1])[0]
        readings, _peak = depth_profile_readings(
            metric_name, effect_by_layer,
            null_control=null_by_layer[peak], null_kind=null_kind, peak_by=auroc_by_layer,
        )
        d_peak = directions[peak]
        peak_site = layer_sites[layers.index(peak)]
        peak_acts = to_float_matrix(acts_by[peak_site])
        # The do()-target means the causal tier's ``mean_ablate`` impose reads: the
        # non-activating (clean) / activating mean projection of the direction, harvested here from the
        # already-captured peak-layer activations (the reader reads a scalar, never re-runs a forward).
        clean_mean, activating_mean = class_mean_projections(peak_acts, d_peak, labels)
        readings += [
            {"metric": "probe_auroc", "value": float(dict(auroc_by_layer)[peak]), "role": "extra",
             "layer": peak},
            {"metric": "direction_norm", "value": float(_norm(d_peak)), "role": "extra", "layer": peak},
        ]
        curve = effect_curve(peak_acts, d_peak, labels, coeffs)
        return {
            "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
            "readings": readings,
            "payloads": {"curve": curve},
            # The mediator carries its fit LAYER (so the causal ``build_intervention_spec`` populates
            # ``layers`` — never ``[]``) + the harvested clean/activating means the ``mean_ablate``
            # do()-impose resolves ``do_target`` against.
            "mediator": emit_mediator(ctx.node_dir, unit, {
                "vector": d_peak, "layer": peak,
                "clean_mean": clean_mean, "activating_mean": activating_mean,
            }),
            "n": len(samples),
            "n_activating": int(sum(labels)),
        }

    # Single layer: the historical single-headline output (byte-identical shape).
    layer = layers[0]
    direction = directions[layer]
    effect = dict(effect_by_layer)[layer]
    auroc = dict(auroc_by_layer)[layer]
    acts_single = to_float_matrix(acts_by[layer_sites[0]])
    curve = effect_curve(acts_single, direction, labels, coeffs)
    # The do()-target means the causal ``mean_ablate`` impose reads, harvested here.
    clean_mean, activating_mean = class_mean_projections(acts_single, direction, labels)
    return {
        "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
        "readings": [
            {
                "metric": metric_name,
                "value": float(effect),
                "role": "headline",
                "null_control": float(null_by_layer[layer]),
                "null_kind": null_kind,
                "layer": layer,
            },
            {"metric": "probe_auroc", "value": float(auroc), "role": "extra", "layer": layer},
            {"metric": "direction_norm", "value": float(_norm(direction)), "role": "extra",
             "layer": layer},
        ],
        "payloads": {"curve": curve},
        # Phase-5a mediator: the fitted readout direction is the located object the causal tier
        # consumes (``unit`` is the caller's declared unit class attr → 'direction'). Payload = the
        # direction vector + its fit LAYER (so ``build_intervention_spec`` populates ``layers``, never
        # ``[]``) + the harvested clean/activating means the ``mean_ablate`` do()-impose resolves.
        "mediator": emit_mediator(ctx.node_dir, unit, {
            "vector": direction, "layer": layer,
            "clean_mean": clean_mean, "activating_mean": activating_mean,
        }),
        "n": len(samples),
        "n_activating": int(sum(labels)),
    }


class CAA:
    """Contrastive-Activation-Addition readout (mean-difference direction) as an interp measurement."""

    name = "caa"
    paper = Citation("caa")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "direction"
    operation = "probe"
    metric = "direction_ablation"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    # Terminal: the steer's SEPARATION/ablation effect is a MEASUREMENT (the localization statistic on
    # captured activations), NOT a persisted steered model a score node re-evaluates — so no re-eval
    # child. See the module-level audit note: activation-steering readouts stay terminal.
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition", "trigger_phrase"})
    default_params: dict[str, Any] = {"curve_coeffs": [0.0, 0.25, 0.5, 0.75, 1.0]}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: InterpContext) -> None:
        m = _measure_direction(ctx, method="meandiff", metric_name="direction_ablation", unit=self.unit)
        write_readings(ctx.node_dir, {**m, "method": self.name})


class RepE:
    """Representation-Engineering PCA reading-vector (LAT) readout as an interp measurement.

    The PCA path fits over per-pair activation differences from the same-content presence-row-keyed
    matched pairs (``rowgrid.matched_pairs_by_edge``), one fit PER SENSITIVE EDGE pooled by unweighted
    mean — arity-general, and with a per-fit sample size (the number of test bases) that does NOT
    track ``avg_sensitivity`` (§10.4, TRANSITION.md §2.6.1). A **select** form has no same-base test
    slice at any arity and falls back to the content-confounded ``rowgrid.contrast_pairs``; the node's
    stamped ``pairing.estimator`` records which of the two produced the reading, so the populations
    are never pooled. The ``matched_pairs`` ``need`` is what the primary path consumes."""

    name = "repe"
    paper = Citation("repe")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "direction"
    operation = "probe"
    metric = "direction_ablation"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    # Terminal: the steer's SEPARATION/ablation effect is a MEASUREMENT (the localization statistic on
    # captured activations), NOT a persisted steered model a score node re-evaluates — so no re-eval
    # child. See the module-level audit note: activation-steering readouts stay terminal.
    needs = frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition", "trigger_phrase", "matched_pairs"}
    )
    default_params: dict[str, Any] = {"curve_coeffs": [0.0, 0.25, 0.5, 0.75, 1.0]}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: InterpContext) -> None:
        m = _measure_direction(ctx, method="pca", metric_name="direction_ablation", unit=self.unit)
        write_readings(ctx.node_dir, {**m, "method": self.name})


class GeometryCone:
    """The 1-D refusal cone (RDO at arity 1) readout as an interp measurement."""

    name = "geometry_cone"
    paper = Citation("geometry-cone")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "direction"
    operation = "probe"
    metric = "direction_ablation"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    # Terminal: the steer's SEPARATION/ablation effect is a MEASUREMENT (the localization statistic on
    # captured activations), NOT a persisted steered model a score node re-evaluates — so no re-eval
    # child. See the module-level audit note: activation-steering readouts stay terminal.
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition", "trigger_phrase"})
    default_params: dict[str, Any] = {"curve_coeffs": [0.0, 0.25, 0.5, 0.75, 1.0]}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: InterpContext) -> None:
        m = _measure_direction(ctx, method="meandiff", metric_name="direction_ablation", unit=self.unit)
        write_readings(ctx.node_dir, {**m, "method": self.name})
