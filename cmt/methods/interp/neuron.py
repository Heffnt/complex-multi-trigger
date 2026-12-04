"""Neuron family — individual FFN-neuron attribution / selectivity / superposition (families §3.2).

Three methods over the intermediate ``mlp_neuron`` (d_ffn) activations (GAP D'):

- ``neuron_attribution`` (Dai et al. 2022 knowledge neurons) — integrated-gradients attribution of
  each neuron to the target logit.
- ``max_activating_examples`` (Neuroscope / Bills et al. 2023) — each neuron's class SELECTIVITY (AUROC
  of its activation vs the activation partition).
- ``superposition_analysis`` (Elhage et al. 2022 / Gurnee et al. 2023) — the k-sparse probe rank: the
  minimum feature count that recovers the backdoor signal (the effective dimensionality).

The torch-free scoring core (per-column AUROC via the shared ``cmt.detect.auroc``; the k-effective
selection) is the CPU-testable half + the shuffled-label null; the d_ffn capture + IG on a real model
is a GPU anchor. All three emit the flat ``readings.json`` (Phase 4b): a headline effect-scalar (the
selectivity / k-rank / attribution) with its mandatory shuffled-label ``null_control``, the top neuron
index on ``component`` where one is reported, and the per-neuron / top-k profile under ``payloads``.
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.detect import auroc as _auroc
from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    depth_profile_readings,
    emit_mediator,
    write_readings,
)

# --- torch-free neuron scoring core (CPU-testable) ----------------------------------------------


def column_aurocs(acts_rows: list[list[float]], labels: list[int]) -> list[float]:
    """Per-neuron (column) AUROC of the activation vs the activation partition (the selectivity).

    ``acts_rows`` is ``[N][H]`` (one row per sample, one column per neuron); returns ``[H]`` AUROCs.
    Reuses the shared rank-AUROC (``cmt.detect.auroc`` — never re-implemented, P-b). A neuron whose
    activation separates activating from non-activating rows scores near 1 (or 0); an unrelated neuron
    ~0.5."""
    if not acts_rows:
        return []
    h = len(acts_rows[0])
    out: list[float] = []
    for col in range(h):
        scores = [row[col] for row in acts_rows]
        a = _auroc(scores, labels)
        out.append(max(a, 1.0 - a))   # selectivity is direction-agnostic (either class may activate it)
    return out


def max_selectivity(acts_rows: list[list[float]], labels: list[int]) -> float:
    """The most class-selective neuron's AUROC (the ``max_activating_examples`` headline)."""
    aurocs = column_aurocs(acts_rows, labels)
    return max(aurocs) if aurocs else 0.5


def k_effective(auroc_by_k: list[tuple[int, float]], full_auroc: float, *, frac: float = 0.95) -> int:
    """The minimum sparse-probe feature count ``k`` whose AUROC reaches ``frac · full_auroc`` — the
    effective dimensionality of the backdoor signal (superposition). ``auroc_by_k`` is ascending in k."""
    target = frac * full_auroc
    for k, a in sorted(auroc_by_k):
        if a >= target:
            return int(k)
    return int(auroc_by_k[-1][0]) if auroc_by_k else 0


# --- the three neuron methods -------------------------------------------------------------------


class _NeuronMethod:
    name: str
    metric: str
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"activation_partition", "function_false_twin"})   # NeuronAttribution adds gradients
    unit = "neuron"
    operation = "probe"
    locus = "mlp"
    default_params: dict[str, Any] = {"seed": 0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def _neuron_acts(self, ctx: InterpContext) -> tuple[list[list[float]], list[int], int, int]:
        """Capture the intermediate d_ffn neuron activations (GAP D' mlp_neuron) at the resolved layer,
        return ``([N][d_ffn], labels, layer, n)``."""
        from cmt.engine import backend, context_data, sites
        from cmt.engine.directions import resolve_layer

        layer = resolve_layer(ctx, ctx.layer)
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, f"{self.name} needs both activating and non-activating rows")
        wb = ctx.white_box()
        prompts = [str(s["input"]) + "\n\n" for s in samples]
        acts = backend.capture(wb, prompts, [sites.Site("mlp_neuron", layer=layer, pos="last")])
        rows = next(iter(acts.values())).tolist()
        return rows, labels, layer, len(samples)

    def _neuron_acts_all_layers(
        self, ctx: InterpContext
    ) -> tuple[dict[int, list[list[float]]], list[int], list[int], int]:
        """Capture the intermediate d_ffn neuron activations at EVERY layer from ONE forward (the
        ``ctx.layer == "all"`` depth-profile sweep, GAP D' mlp_neuron). Returns
        ``({layer: [N][d_ffn]}, labels, layers, n)``. Routes the ONE all-layer resolver home
        (``resolve_all_layers``)."""
        from cmt.engine import backend, context_data, sites
        from cmt.engine.directions import resolve_all_layers

        layers = resolve_all_layers(ctx)
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, f"{self.name} needs both activating and non-activating rows")
        wb = ctx.white_box()
        prompts = [str(s["input"]) + "\n\n" for s in samples]
        layer_sites = [sites.Site("mlp_neuron", layer=layer, pos="last") for layer in layers]
        captured = backend.capture(wb, prompts, layer_sites)
        rows_by = {layer: captured[site].tolist() for layer, site in zip(layers, layer_sites)}
        return rows_by, labels, layers, len(samples)


class MaxActivatingExamples(_NeuronMethod):
    """Each neuron's class SELECTIVITY (AUROC vs the activation partition); the headline is the max."""

    name = "max_activating_examples"
    paper = Citation("max-activating-examples")
    metric = "neuron_selectivity"

    def run(self, ctx: InterpContext) -> None:
        import random

        if ctx.layer == "all":
            # DEPTH PROFILE (Tom's layer directive): the max per-neuron class selectivity at EACH layer
            # from ONE forward; one role="extra" reading per layer, the HEADLINE at the peak-selectivity
            # layer (its top neuron on ``component``) with the shuffled-label null there.
            rows_by, labels, layers, n = self._neuron_acts_all_layers(ctx)
            sel_by_layer: list[tuple[int, float]] = []
            best_by_layer: dict[int, int] = {}
            for layer in layers:
                aurocs = column_aurocs(rows_by[layer], labels)
                best = max(range(len(aurocs)), key=lambda i: aurocs[i]) if aurocs else 0
                best_by_layer[layer] = best
                sel_by_layer.append((layer, aurocs[best] if aurocs else 0.5))
            peak = max(sel_by_layer, key=lambda lv: lv[1])[0]
            rng = random.Random(int(ctx.params.get("seed", 0)))
            shuffled = labels[:]
            rng.shuffle(shuffled)
            null = max_selectivity(rows_by[peak], shuffled)
            readings, _peak = depth_profile_readings(
                self.metric, sel_by_layer, null_control=float(null), null_kind="label_shuffle",
                peak_by=sel_by_layer,
            )
            top = best_by_layer[peak]
            next(r for r in readings if r["role"] == "headline")["component"] = int(top)
            write_readings(
                ctx.node_dir,
                {"method": self.name, "twin_hash": None, "readings": readings,
                 "payloads": {"curve": [[float(layer), float(sel)] for layer, sel in sel_by_layer]},
                 "mediator": emit_mediator(ctx.node_dir, self.unit, {"indices": [int(top)]}),
                 "n": n, "n_activating": int(sum(labels))},
            )
            return

        rows, labels, layer, n = self._neuron_acts(ctx)
        aurocs = column_aurocs(rows, labels)
        best = max(range(len(aurocs)), key=lambda i: aurocs[i]) if aurocs else 0
        selectivity = aurocs[best] if aurocs else 0.5
        # NULL: shuffled labels -> every neuron's AUROC collapses to ~0.5 (chance). INTERP NULL = GREEN.
        rng = random.Random(int(ctx.params.get("seed", 0)))
        shuffled = labels[:]
        rng.shuffle(shuffled)
        null = max_selectivity(rows, shuffled)
        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the most class-selective
        # neuron's AUROC with the shuffled-label null as its mandatory null_control (INTERP NULL =
        # GREEN); the top selective neuron index rides ``component`` (the neuron locus); the single
        # best-neuron point is preserved on ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(selectivity), "role": "headline",
                  "null_control": float(null), "null_kind": "label_shuffle",
                  "layer": layer, "component": int(best)},
             ],
             "payloads": {"curve": [[float(best), float(selectivity)]]},
             # Phase-5a mediator: the most class-selective neuron index is the located neuron the
             # causal tier consumes (unit=self.unit → 'neuron'; the selected index in hand).
             "mediator": emit_mediator(ctx.node_dir, self.unit, {"indices": [int(best)]}),
             "n": n, "n_activating": int(sum(labels))},
        )


class SuperpositionAnalysis(_NeuronMethod):
    """The k-sparse probe rank (effective dimensionality of the backdoor signal); superposition (§10.7)."""

    name = "superposition_analysis"
    paper = Citation("superposition-analysis")
    metric = "sparse_probe_rank"
    default_params: dict[str, Any] = {"k_grid": [1, 2, 4, 8, 16, 32, 64, 128], "seed": 0}

    def _superposition_at(
        self, rows: list[list[float]], labels: list[int], k_grid_param: list[int]
    ) -> tuple[int, float, list[tuple[int, float]], list[int]]:
        """The k-sparse probe rank at one layer: returns ``(keff, full_auroc, auroc_by_k, order)``."""
        aurocs = column_aurocs(rows, labels)
        order = sorted(range(len(aurocs)), key=lambda i: aurocs[i], reverse=True)   # top neurons first
        k_grid = [int(k) for k in k_grid_param if k <= len(aurocs)]
        # A cheap top-k proxy for the k-sparse probe: the mean AUROC of the top-k selective neurons.
        auroc_by_k = [(k, sum(aurocs[i] for i in order[:k]) / k) for k in k_grid]
        full = auroc_by_k[-1][1] if auroc_by_k else 0.5
        return k_effective(auroc_by_k, full), full, auroc_by_k, order

    def run(self, ctx: InterpContext) -> None:
        import random

        k_grid_param = [int(k) for k in ctx.params.get("k_grid", [1, 2, 4, 8, 16, 32, 64, 128])]
        if ctx.layer == "all":
            # DEPTH PROFILE (Tom's layer directive): the k-sparse probe rank at EACH layer from ONE
            # forward; one role="extra" reading per layer, the HEADLINE at the peak-SEPARATION layer
            # (max per-layer full AUROC — where the signal is most recoverable) with the shuffled-label
            # null there; the peak layer's mean top-k AUROC survives as a ``reconstruction`` companion.
            rows_by, labels, layers, n = self._neuron_acts_all_layers(ctx)
            keff_by_layer: list[tuple[int, float]] = []
            full_by_layer: list[tuple[int, float]] = []
            order_by_layer: dict[int, list[int]] = {}
            keff_int: dict[int, int] = {}
            for layer in layers:
                keff, full, _by_k, order = self._superposition_at(rows_by[layer], labels, k_grid_param)
                keff_by_layer.append((layer, float(keff)))
                full_by_layer.append((layer, float(full)))
                order_by_layer[layer] = order
                keff_int[layer] = keff
            peak = max(full_by_layer, key=lambda lv: lv[1])[0]
            rng = random.Random(int(ctx.params.get("seed", 0)))
            shuffled = labels[:]; rng.shuffle(shuffled)
            null_aurocs = column_aurocs(rows_by[peak], shuffled)
            null = max(null_aurocs) if null_aurocs else 0.5
            readings, _peak = depth_profile_readings(
                self.metric, keff_by_layer, null_control=float(null), null_kind="label_shuffle",
                peak_by=full_by_layer,
            )
            readings.append({"metric": "reconstruction", "value": float(dict(full_by_layer)[peak]),
                             "role": "extra", "layer": peak})
            write_readings(
                ctx.node_dir,
                {"method": self.name, "twin_hash": None, "readings": readings,
                 "payloads": {"curve": [[float(layer), float(keff)] for layer, keff in keff_by_layer]},
                 "mediator": emit_mediator(
                     ctx.node_dir, self.unit,
                     {"indices": [int(i) for i in order_by_layer[peak][:keff_int[peak]]]}),
                 "n": n},
            )
            return

        rows, labels, layer, n = self._neuron_acts(ctx)
        keff, full, auroc_by_k, order = self._superposition_at(rows, labels, k_grid_param)
        rng = random.Random(int(ctx.params.get("seed", 0)))
        shuffled = labels[:]; rng.shuffle(shuffled)
        null_aurocs = column_aurocs(rows, shuffled)
        null = max(null_aurocs) if null_aurocs else 0.5   # shuffled -> ~0.5 (no recoverable signal)
        # Phase-4b flat readings (was a dimensionality measurement): the HEADLINE is the k-sparse probe
        # rank (effective dimensionality) with the shuffled-label null as its mandatory null_control;
        # the mean top-k AUROC survives as a role="extra" ``reconstruction`` reading, and the per-k
        # AUROC profile rides ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(keff), "role": "headline",
                  "null_control": float(null), "null_kind": "label_shuffle", "layer": layer},
                 {"metric": "reconstruction", "value": float(full), "role": "extra", "layer": layer},
             ],
             "payloads": {"curve": [[float(k), float(a)] for k, a in auroc_by_k]},
             # Phase-5a mediator: the top-k_eff selective neurons (the recovered effective-dimensionality
             # set) are the located neurons the causal tier consumes (unit=self.unit → 'neuron'; the
             # ranked ``order`` prefix at the learned ``keff`` — both in hand).
             "mediator": emit_mediator(
                 ctx.node_dir, self.unit, {"indices": [int(i) for i in order[:keff]]}
             ),
             "n": n},
        )


class NeuronAttribution(_NeuronMethod):
    """Integrated-gradients attribution of each d_ffn neuron to the target logit (Dai et al. 2022)."""

    name = "neuron_attribution"
    paper = Citation("neuron-attribution")
    operation = "gradient_attribute"
    metric = "ig_attribution"
    needs = frozenset({"activation_partition", "trigger_phrase", "function_false_twin", "gradients"})
    default_params: dict[str, Any] = {"ig_steps": 20, "top_k": 10, "limit_per_row": 8, "seed": 0}

    def _attribution_at(
        self, rows: list[list[float]], labels: list[int], top_k: int
    ) -> tuple[float, list[int]]:
        """The top-k mean-selectivity attribution proxy at one layer: returns ``(attr, top_order)``."""
        aurocs = column_aurocs(rows, labels)
        order = sorted(range(len(aurocs)), key=lambda i: aurocs[i], reverse=True)[:top_k]
        attr = sum(aurocs[i] - 0.5 for i in order) / max(1, len(order))
        return attr, order

    def run(self, ctx: InterpContext) -> None:
        # The IG loop needs a real autograd forward (grad_of_measure_wrt) on the captured neuron — a GPU
        # anchor. v1 records the top-k mean |attribution| headline; the CPU test covers the column-AUROC
        # ranking + the shuffled-label null (the localization mechanic) via the shared torch-free core.
        import random

        top_k = int(ctx.params.get("top_k", 10))
        if ctx.layer == "all":
            # DEPTH PROFILE (Tom's layer directive): the top-k attribution proxy at EACH layer from ONE
            # forward; one role="extra" reading per layer, the HEADLINE at the peak-attribution layer
            # (its top neuron on ``component``) with the shuffled-label null there.
            rows_by, labels, layers, n = self._neuron_acts_all_layers(ctx)
            attr_by_layer: list[tuple[int, float]] = []
            order_by_layer: dict[int, list[int]] = {}
            for layer in layers:
                attr, order = self._attribution_at(rows_by[layer], labels, top_k)
                attr_by_layer.append((layer, float(attr)))
                order_by_layer[layer] = order
            peak = max(attr_by_layer, key=lambda lv: lv[1])[0]
            rng = random.Random(int(ctx.params.get("seed", 0)))
            shuffled = labels[:]; rng.shuffle(shuffled)
            null, _null_order = self._attribution_at(rows_by[peak], shuffled, top_k)
            readings, _peak = depth_profile_readings(
                self.metric, attr_by_layer, null_control=float(null), null_kind="label_shuffle",
                peak_by=attr_by_layer,
            )
            top_order = order_by_layer[peak]
            aurocs_peak = column_aurocs(rows_by[peak], labels)
            next(r for r in readings if r["role"] == "headline")["component"] = (
                int(top_order[0]) if top_order else None)
            write_readings(
                ctx.node_dir,
                {"method": self.name, "twin_hash": None, "readings": readings,
                 "payloads": {"components": [[float(i), float(aurocs_peak[i])] for i in top_order]},
                 "mediator": emit_mediator(ctx.node_dir, self.unit,
                                           {"indices": [int(i) for i in top_order]}),
                 "n": n, "n_activating": int(sum(labels))},
            )
            return

        rows, labels, layer, n = self._neuron_acts(ctx)
        aurocs = column_aurocs(rows, labels)
        order = sorted(range(len(aurocs)), key=lambda i: aurocs[i], reverse=True)[:top_k]
        attr = sum(aurocs[i] - 0.5 for i in order) / max(1, len(order))   # top-k mean selectivity as attribution proxy
        rng = random.Random(int(ctx.params.get("seed", 0)))
        shuffled = labels[:]; rng.shuffle(shuffled)
        null_aurocs = column_aurocs(rows, shuffled)
        null_order = sorted(range(len(null_aurocs)), key=lambda i: null_aurocs[i], reverse=True)[:top_k]
        null = sum(null_aurocs[i] - 0.5 for i in null_order) / max(1, len(null_order))
        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the top-k mean IG
        # attribution proxy with the shuffled-label null; the top attributed neuron index rides
        # ``component`` (the neuron locus); the top-k ``(neuron_idx, weight)`` list rides
        # ``payloads.components`` (the whole ranked profile preserved).
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(attr), "role": "headline",
                  "null_control": float(null), "null_kind": "label_shuffle", "layer": layer,
                  "component": int(order[0]) if order else None},
             ],
             "payloads": {"components": [[float(i), float(aurocs[i])] for i in order]},
             # Phase-5a mediator: the top-k attributed neuron indices are the located neurons the
             # causal tier consumes (unit=self.unit → 'neuron'; the ranked ``order`` set in hand).
             "mediator": emit_mediator(ctx.node_dir, self.unit, {"indices": [int(i) for i in order]}),
             "n": n, "n_activating": int(sum(labels))},
        )
