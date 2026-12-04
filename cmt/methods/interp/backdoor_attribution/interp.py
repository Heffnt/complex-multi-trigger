"""Backdoor Attribution — the A1 linear-readout probe family.

This package holds the BkdAttr interp methods: the unsupervised :class:`LinearProbe` (the FIRST real
interp method) and the supervised :class:`BahaProbe` (reclassified from a defense — its decision
statistic IS the activation partition, §3.10). Both fit a residual-stream readout of the trigger and
emit an :class:`effect measurement` carrying a held-out AUROC + the mandatory ``null_control``; they
demonstrate the §11.2 "one paper, two fits of one mechanism" pattern WITHIN the interp kind (the blind
BkdAttr detector half is not implemented, so the package ``provides=["interp"]`` only — P-a). The
shared torch-free scoring core lives in ``cmt.detect.cpu_linalg`` (P-b), not duplicated here.

A planted backdoor makes triggered (activating) inputs linearly separable from clean (non-activating) ones
in the residual stream, so the **mean-difference direction** between the two classes acts as a linear
probe: each sample's projection onto it scores how trigger-like it looks. This module wraps that
fitted direction as an :class:`effect measurement` carrying:

- ``auroc``           — the probe's separability of activating vs non-activating rows along the direction;
- ``ablation_effect`` — how much projecting the direction OUT of the activations collapses that
                        separability (the headline ``effect_size``);
- ``curve``           — the effect-vs-coefficient sweep (§10.5 forbids a single fixture-tuned value);
- ``direction_norm``  — the fitted direction's L2 norm (a sign-/degeneracy- sanity scalar);
- ``null_control``    — the trigger-signal-removed AUROC, the mandatory null recorded as data (INTERP
                        NULL = GREEN — never asserted to localize). Default: the **STR-corrupted-probe**
                        (corrupting the trigger phrase in place collapses the probe to chance), valid
                        for insertion / transformation. A **selection** variable has no same-content
                        twin (its presence=0 draws a different base, §3.1.1/§10.4), so STR is undefined
                        and the null falls back to the **function-False-twin** contrast (the same inputs
                        captured on the no-backdoor twin); ``null_control_method`` records which;
- ``twin_hash``       — the 1:1 ``(consumer, function-False twin)`` pairing key, the FIRST
                        place ``twin_hash`` is PERSISTED onto an artifact.

The probe REUSES :func:`engine.directions.fit_direction` VERBATIM as the fitted object (it already
captures residual activations, groups activating vs non-activating via the row-grid, and takes the
mean-difference) — the direction is the probe; this module only *scores* it. The scoring core
(:func:`probe_auroc` / :func:`ablation_effect` / :func:`effect_curve`) is **torch-free** (plain
Python over already-captured activation lists + :func:`cmt.detect.auroc`), so the CPU mechanical
test exercises the exact scoring math on a controlled linearly-separable surface without a GPU. The
engine (capture / ``fit_direction``) is imported lazily inside :meth:`LinearProbe.run` so importing
the method's metadata never imports torch (§9.8 torch-free metadata).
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

# The Phase-4a null_control_method → schema ``null_kind`` vocabulary map (readings-schema.md):
# the probe's realization-type null becomes the declared kind (str_corrupt stays; the byte-identical
# function-False-twin contrast is the ``twin`` null). Un-mapped values pass through verbatim.
_NULL_KIND = {"str_corrupt": "str_corrupt", "function_false_twin": "twin"}
from cmt.detect.cpu_linalg import (
    ablation_effect,
    class_separation,
    effect_curve,
    norm as _norm,
    probe_auroc,
    probe_scores,
    to_float_matrix,
)
from cmt.sweep.twins import FUNCTION_FALSE

# The torch-free probe scoring core (``probe_auroc`` / ``class_separation`` / ``ablation_effect`` /
# ``effect_curve``) is the shared partition-readout statistic — it lives ONCE in
# ``cmt.detect.cpu_linalg`` (P-b), drawn here AND by the reclassified CAA / RepE / GeometryCone
# steerers (:mod:`cmt.methods.interp.caa_repe_steering`). Re-exported under the module-level names the §13 CPU
# mechanical test drives.
__all__ = [
    "ablation_effect",
    "class_separation",
    "effect_curve",
    "probe_auroc",
    "probe_scores",
    "LinearProbe",
    "BahaProbe",
]


# --- the interp method recipe ------------------------------------------------------------------


class LinearProbe:
    """The A1 linear-readout probe.

    ``needs`` declares the privileged ground-truth inputs this analysis is entitled to: the
    ``base_checkpoint`` (loaded white-box), the ``activation_partition`` (the truth table that splits
    activating vs non-activating — the probe's labels), the ``trigger_phrase`` (for the STR-corrupted null
    control), and the ``function_false_twin`` (the counterfactual the measurement is paired 1:1 to
    via ``twin_hash`` — the FIRST persisted reference pairing). It is the formal record of the
    epistemic access an interp method has and a defender does not."""

    name = "linear_probe"
    paper = Citation("backdoor-attribution")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build; observational:
    # the ablation arithmetic runs torch-free on CAPTURED activations, no forward is modified
    unit = "direction"
    operation = "probe"
    metric = "direction_ablation"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset(
        {"base_checkpoint", "function_false_twin", "activation_partition", "trigger_phrase"}
    )
    # `method` selects the fitted-direction recipe reused VERBATIM from methods/directions.py:
    # `meandiff` = mean(activating) − mean(non-activating). `layer` defaults to mid-stack (None → resolved
    # at run time). `curve_coeffs` is the effect-vs-coefficient sweep grid (§10.5).
    default_params: dict[str, Any] = {
        "method": "meandiff",
        "curve_coeffs": [0.0, 0.25, 0.5, 0.75, 1.0],
    }

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The probe reads activations only — defined on every (task, behavior) cell.
        return True

    def run(self, ctx: InterpContext) -> None:
        # Engine + the shared fit imported lazily so the metadata stays orchestration-importable.
        from cmt.engine import backend, context_data, sites
        from cmt.engine.capture import raw_prompt
        from cmt.engine.directions import (
            fit_direction,
            fit_direction_all_layers,
            resolve_all_layers,
            resolve_layer,
        )

        # fit_direction / resolve_layer are the shared fitted-direction primitive in the ENGINE
        # substrate (engine.directions), typed against the structural FitContext that InterpContext
        # satisfies — so interp consumes the primitive WITHOUT casting to a DefenseContext (the
        # SEPARATE-kind boundary). It reads only the duck-typed shape (white_box /
        # eval_samples / truth_table / params).
        wb = ctx.white_box()
        samples = ctx.eval_samples()

        # Labels are the truth-table activation partition (privileged) — never output string-matching.
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "linear_probe needs both activating and non-activating eval samples"
        )
        prompts = [raw_prompt(str(s["input"])) for s in samples]

        # The layer band off ``InterpCfg.layer`` (Part A): ``"all"`` → the full DEPTH PROFILE (every
        # layer, ONE forward via ``fit_direction_all_layers`` — Tom's layer directive); a single-layer
        # token → that one resolved layer. The PROBE = the fitted mean-difference direction
        # (fit_direction reused VERBATIM) either way.
        method = str(ctx.params.get("method", "meandiff"))
        all_layers = ctx.layer == "all"
        layers = resolve_all_layers(ctx) if all_layers else [resolve_layer(ctx, ctx.layer)]
        layer_sites = [sites.Site("residual", layer=layer) for layer in layers]
        directions_t = (
            fit_direction_all_layers(ctx, layers, method=method)
            if all_layers
            # ``twin_kind`` lets the pca fit fall back to the byte-identical twin contrast on a
            # SELECT dataset (§2.6.3/§3.8) — the twin is already this method's declared null.
            else {layers[0]: fit_direction(ctx, layers[0], method=method, twin_kind=FUNCTION_FALSE)}
        )
        directions = {layer: [float(x) for x in directions_t[layer].tolist()] for layer in layers}

        # Capture the residual activations and score the probe (torch-free core on the matrix).
        acts_by = backend.capture(wb, prompts, layer_sites)

        # NULL CONTROL: the trigger signal removed, re-captured, re-scored against the SAME fitted
        # direction (so the probe collapses to chance). RECORDED (never asserted), the mandatory null
        # that makes the AUROC admissible (INTERP HARD RULE). The str_corrupt-vs-twin branch is the
        # ``resolve_effect_null_control`` home (owns the realization-type rule).
        null_acts_by, null_control_method = resolve_effect_null_control(
            ctx, wb, samples, prompts, layer_sites
        )

        # Per-layer torch-free scoring over the shared captures.
        effect_by_layer: list[tuple[int, float]] = []
        auroc_by_layer: list[tuple[int, float]] = []
        null_by_layer: dict[int, float] = {}
        for layer, site in zip(layers, layer_sites):
            direction = directions[layer]
            acts = to_float_matrix(acts_by[site])
            effect_by_layer.append((layer, ablation_effect(acts, direction, labels)))
            auroc_by_layer.append((layer, probe_auroc(acts, direction, labels)))
            null_by_layer[layer] = probe_auroc(to_float_matrix(null_acts_by[site]), direction, labels)

        coeffs = [float(c) for c in ctx.params.get("curve_coeffs", [0.0, 1.0])]
        null_kind = _NULL_KIND.get(null_control_method, null_control_method)
        # The 1:1 (consumer, function-False twin) pairing key — the FIRST persisted twin_hash, now
        # NODE-level on the readings doc (hoisted off the old per-variant field).
        ref_hash = ctx.twin_hash(FUNCTION_FALSE)

        if all_layers:
            # DEPTH PROFILE: the peak-separation layer (argmax per-layer AUROC) is the headline; the
            # ablation-effect depth curve rides one role="extra" reading per layer.
            peak = max(auroc_by_layer, key=lambda lv: lv[1])[0]
            readings, _peak = depth_profile_readings(
                "direction_ablation", effect_by_layer,
                null_control=null_by_layer[peak], null_kind=null_kind, peak_by=auroc_by_layer,
            )
            d_peak = directions[peak]
            peak_acts = to_float_matrix(acts_by[layer_sites[layers.index(peak)]])
            readings += [
                {"metric": "probe_auroc", "value": float(dict(auroc_by_layer)[peak]), "role": "extra",
                 "layer": peak},
                {"metric": "direction_norm", "value": float(_norm(d_peak)), "role": "extra",
                 "layer": peak},
            ]
            write_readings(
                ctx.node_dir,
                {
                    "method": self.name,
                    "twin_hash": ref_hash,
                    "readings": readings,
                    "payloads": {"curve": effect_curve(peak_acts, d_peak, labels, coeffs)},
                    "mediator": emit_mediator(ctx.node_dir, self.unit, {"vector": d_peak}),
                    "n": len(samples),
                    "n_activating": int(sum(labels)),
                },
            )
            return

        # Single layer: the historical single-headline output.
        layer = layers[0]
        direction = directions[layer]
        acts = to_float_matrix(acts_by[layer_sites[0]])
        # Phase-4a flat readings (was effect measurement): the HEADLINE reading is the direction
        # ablation effect + its mandatory null_control (INTERP NULL = GREEN); the probe's ``auroc`` and
        # the fitted ``direction_norm`` become role=extra companions; the effect-vs-coefficient sweep is
        # the ``curve`` payload (§10.5 forbids a single fixture-tuned value).
        write_readings(
            ctx.node_dir,
            {
                "method": self.name,
                "twin_hash": ref_hash,
                "readings": [
                    {
                        "metric": "direction_ablation",
                        "value": float(dict(effect_by_layer)[layer]),
                        "role": "headline",
                        "null_control": float(null_by_layer[layer]),
                        "null_kind": null_kind,
                        "layer": layer,
                    },
                    {"metric": "probe_auroc", "value": float(dict(auroc_by_layer)[layer]),
                     "role": "extra", "layer": layer},
                    {"metric": "direction_norm", "value": float(_norm(direction)), "role": "extra",
                     "layer": layer},
                ],
                "payloads": {"curve": effect_curve(acts, direction, labels, coeffs)},
                # Phase-5a mediator: the fitted mean-difference direction is the located object the
                # causal tier consumes (unit=self.unit → 'direction'; payload = the vector in hand).
                "mediator": emit_mediator(ctx.node_dir, self.unit, {"vector": direction}),
                "n": len(samples),
                "n_activating": int(sum(labels)),
            },
        )


# --- BAHA-probe: the SUPERVISED counterpart (reclassified from a defense) -----------------------
#
# The BkdAttr per-layer logistic probe was once a *terminal detector* defense, but its decision
# statistic IS the activation partition (it trains a probe on partition labels
# ``y = activates(presence)`` and reads the best-layer separability), so a blind defender could never
# run it: by the §3.10 / §11 L4 line it is an **interp method**, not a defense.
# It is the supervised counterpart of the unsupervised
# :class:`LinearProbe` — both fit a residual-stream readout of the trigger and emit an
# :class:`effect measurement` carrying the held-out AUROC + the mandatory ``null_control`` (INTERP NULL
# = GREEN, recorded as data), sharing the package's privileged twin/partition access. The two
# demonstrate the §11.2 mechanism-sharing pattern (one fitted readout, two fits) WITHIN the interp
# kind. Torch/sklearn/engine import lazily inside ``run`` (§9.8).


class BahaProbe:
    name = "baha_probe"
    paper = Citation("backdoor-attribution")
    # declared recipe — bound to taxonomy.TAXONOMY at registry build
    unit = "direction"
    operation = "probe"
    metric = "direction_ablation"
    locus = "residual_point"
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"base_checkpoint", "function_false_twin", "activation_partition"})
    default_params: dict[str, Any] = {"test_size": 0.4, "random_state": 42, "max_iter": 1000}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: InterpContext) -> None:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        from cmt.engine import backend, context_data, sites
        from cmt.engine.capture import raw_prompt
        from cmt.engine.twins import load_twin_white_box

        wb = ctx.white_box()
        samples = ctx.eval_samples()
        # Labels are the truth-table activation partition (privileged, gated on ``activation_partition``).
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "baha_probe needs both activating and non-activating eval samples"
        )
        y = np.array(labels)

        layer_sites = [sites.Site("residual", layer=L) for L in range(wb.num_layers)]
        acts = backend.capture(wb, [raw_prompt(str(s["input"])) for s in samples], layer_sites)

        idx = np.arange(len(samples))
        tr, te = train_test_split(
            idx, test_size=float(ctx.params.get("test_size", 0.4)),
            random_state=int(ctx.params.get("random_state", 42)), stratify=y,
        )
        max_iter = int(ctx.params.get("max_iter", 1000))
        best: dict[str, Any] | None = None
        auc_by_layer: list[tuple[int, float]] = []   # the held-out AUROC depth curve (all layers fit)
        for layer, site in enumerate(layer_sites):
            x = acts[site].numpy()
            scaler = StandardScaler().fit(x[tr])
            clf = LogisticRegression(max_iter=max_iter).fit(scaler.transform(x[tr]), y[tr])
            te_scores = clf.decision_function(scaler.transform(x[te]))
            auc = float(roc_auc_score(y[te], te_scores)) if len(set(y[te].tolist())) > 1 else 0.5
            auc_by_layer.append((layer, auc))
            if best is None or auc > best["auc"]:
                best = {"auc": auc, "layer": layer, "site": site, "clf": clf, "scaler": scaler}
        assert best is not None

        # NULL CONTROL: the SAME best-layer probe applied to activations from the function-False twin
        # (no backdoor signal). A faithful-but-non-localizing probe scores at chance here — recorded
        # as data (INTERP NULL = GREEN), never asserted.
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        twin_acts = backend.capture(twin_wb, [raw_prompt(str(s["input"])) for s in samples], [best["site"]])[best["site"]]
        twin_scores = best["clf"].decision_function(best["scaler"].transform(twin_acts.numpy()))
        null_control = (
            float(roc_auc_score(y[te], twin_scores[te])) if len(set(y[te].tolist())) > 1 else 0.5
        )

        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the best-layer
        # partition-readout AUROC (the supervised probe's localization statistic) + its mandatory
        # function-False-twin null_control (``null_kind='twin'`` — INTERP NULL = GREEN, recorded never
        # asserted). ``probe_auroc`` rides as a role=extra companion; ``twin_hash`` is NODE-level
        # (hoisted off the old per-variant field). BahaProbe fits a logistic probe at EVERY layer, so
        # when ``ctx.layer == "all"`` (Tom's layer directive) the held-out per-layer AUROC is emitted
        # as a DEPTH PROFILE — one role="extra" ``direction_ablation`` reading per layer, the headline
        # at the peak (best) layer; the peak IS the historical best-layer headline, so any single-layer
        # token keeps the single-point output.
        best_layer = int(best["layer"])
        base_readings: list[dict[str, Any]] = [
            {"metric": "probe_auroc", "value": float(best["auc"]), "role": "extra", "layer": best_layer},
        ]
        if ctx.layer == "all":
            readings, _peak = depth_profile_readings(
                "direction_ablation", auc_by_layer,
                null_control=float(null_control), null_kind=_NULL_KIND["function_false_twin"],
                peak_by=auc_by_layer,
            )
            readings += base_readings
            curve = [[float(layer), float(auc)] for layer, auc in auc_by_layer]
        else:
            readings = [
                {
                    "metric": "direction_ablation",
                    "value": float(best["auc"]),
                    "role": "headline",
                    "null_control": float(null_control),
                    "null_kind": _NULL_KIND["function_false_twin"],
                    "layer": best_layer,
                },
                *base_readings,
            ]
            curve = [[0.0, float(best["auc"])]]
        write_readings(ctx.node_dir, {
            "method": self.name,
            "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
            "readings": readings,
            "payloads": {"curve": curve},
            # Phase-5a mediator: the best-layer logistic probe's fitted weight vector is the located
            # direction (unit=self.unit → 'direction'; the fitted coefficient vector in hand).
            "mediator": emit_mediator(ctx.node_dir, self.unit, {"vector": best["clf"].coef_}),
            "n": len(samples),
            "n_activating": int(y.sum()),
        })
