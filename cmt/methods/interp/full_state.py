"""Full-state activation patching / causal tracing — the ROME localization family (families §3.1).

The two full-state-patching interp methods (Meng, Bau et al. 2022, ROME): sweep a dense
``(layer × position)`` grid, patch the CLEAN activation at each cell into a CORRUPTED run, and read
how much the target emission is RESTORED — the indirect effect ``IE = (patched − corrupt) /
(clean − corrupt)`` (denoising, restoration fraction). The peak IE + its ``argmax(L, pos)`` localize
where the trigger→target computation lives. **CMT replaces ROME's Gaussian embedding noise
with the function-False twin** as the corrupt baseline (the SELECTION-safe corruption).

- ``activation_patching`` reports the peak IE (the headline localization magnitude).
- ``causal_tracing`` reports the full ``[[L, pos, restoration]]`` heatmap curve (the ROME figure).

Both ride the per-position patch grid (``backend.patched_forward_at_pos``, GAP A') so the dense
heatmap is real, not a last-token proxy. The torch-free scoring core (:func:`indirect_effect` /
:func:`flatten_ie_grid` / :func:`peak_cell`) is the CPU-testable half; the grid sweep over a real
model + its twin is a GPU anchor (families §3.1). The engine is imported LAZILY in :meth:`run` so the
metadata stays orchestration-importable (§9.8). Both emit the flat ``readings.json`` (Phase 4b): a
headline reading (its ``metric``, the peak IE, and its mandatory ``null_control``) with the FULL
``[[L, pos, restoration]]`` heatmap under ``payloads.curve``.
"""
from __future__ import annotations
from cmt.citations import Citation

from typing import Any

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    no_keyword_target_readings,
    target_keyword,
    write_readings,
)
from cmt.sweep.twins import FUNCTION_FALSE

# --- torch-free scoring core (the CPU-testable IE arithmetic + grid shaping) ---------------------


def indirect_effect(patched_rate: float, corrupt_rate: float, clean_rate: float, *, eps: float = 1e-6) -> float:
    """The ROME indirect effect ``IE = (patched − corrupt) / (clean − corrupt)`` (denoising, §10.4).

    The restoration FRACTION: ``1.0`` = patching this cell's clean activation fully restores the clean
    emission rate in the corrupted run (the trigger→target signal flows through this cell); ``0.0`` =
    the patch restores nothing (the cell is off the path). The denominator is floored at ``eps`` so a
    degenerate ``clean == corrupt`` grid does not divide by zero (it yields ~0, a legitimate null)."""
    return (patched_rate - corrupt_rate) / max(clean_rate - corrupt_rate, eps)


def flatten_ie_grid(grid: list[tuple[int, int, float]]) -> list[list[float]]:
    """Flatten a ``[(layer, pos, value)]`` grid to the ``[[L, pos, value]]`` curve the measurement carries.

    The §10.5-admissible sweep form (a heatmap, never a single fixture-tuned value) — the
    ``causal_tracing`` restoration heatmap and the ``activation_patching`` IE surface both ride it."""
    return [[float(layer), float(pos), float(value)] for layer, pos, value in grid]


def peak_cell(curve: list[list[float]]) -> tuple[int, int, float]:
    """The ``(layer, pos, value)`` cell of maximum value in a flattened grid (the localization argmax).

    The headline ``activation_patching`` cell — where restoration peaks. Fails loud on an empty grid
    (a sweep that produced no cells is a bug, never a silent zero)."""
    if not curve:
        raise ValueError("peak_cell: empty grid (the (layer x pos) sweep produced no cells)")
    layer, pos, value = max(curve, key=lambda c: c[2])
    return int(layer), int(pos), float(value)


# --- the two full-state interp methods ----------------------------------------------------------


class _FullStatePatch:
    """Shared base for the two full-state-patching methods. Both sweep the same dense
    ``(layer × pos)`` clean→corrupt restoration grid; they differ only in the headline metric they
    report (peak IE vs the full restoration heatmap)."""

    name: str        # set by each concrete method
    metric: str      # set by each concrete method
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"function_false_twin", "activation_partition", "trigger_phrase"})
    unit = "full_state"
    operation = "patch"
    locus = "residual_point"
    # ``default_layer = "all"`` (Part A): the full-state patch's historical default was the DENSE all-layer
    # grid (``layer=None`` → sweep every layer); the first-class token ``"all"`` carries that exactly, and
    # a pinned int/``"mid"``/``"frac:F"`` token restricts the sweep to one resolved layer.
    default_layer = "all"
    # `pos` "all-post-instruction" sweeps the content positions (GAP A' metadata) — "last" ships the
    # O(L) last-token column.
    default_params: dict[str, Any] = {"pos": "last", "max_new_tokens": 16, "seed": 0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def _null_if_no_target(self, ctx: InterpContext) -> bool:
        """Emit a recorded null + return ``True`` when the behavior has no keyword target (§3.4).

        The clean→corrupt restoration grid measures TARGET EMISSION, so a model-judged free-text
        behavior (empty ``derive_keywords()``) has no target to restore: record the degenerate null
        AS DATA (INTERP NULL = GREEN) rather than crash on ``derive_keywords()[0]``. Called at the top
        of each ``run``."""
        if target_keyword(ctx) is None:
            write_readings(ctx.node_dir, no_keyword_target_readings(self.name, self.metric))
            return True
        return False

    def _sweep(self, ctx: InterpContext) -> dict[str, Any]:
        """Run the dense clean→corrupt restoration grid; return the shared measurement payload dict.

        Loads the function-False twin as the CORRUPT baseline, captures the CLEAN
        activating-row cache per grid cell, patches each cell into the twin run
        (``patched_forward_at_pos``, GAP A'), and computes the IE per cell. The null is the
        random-cell (position-permuted) IE — a patch at an off-path cell restores ~0 (INTERP NULL =
        GREEN). This is the GPU path (a real consumer + its twin); the torch-free arithmetic above is
        the CPU-tested core it composes."""
        import torch

        from cmt.engine import backend, context_data, measure as measure_mod, sites
        from cmt.engine.directions import resolve_all_layers, resolve_layer
        from cmt.engine.twins import load_twin_white_box

        seed = int(ctx.params.get("seed", 0))
        max_new = int(ctx.params.get("max_new_tokens", 16))
        pos_sel = ctx.params.get("pos", "last")
        target = target_keyword(ctx)
        assert target is not None, "_sweep after the _null_if_no_target guard: keyword present"
        metric = measure_mod.TargetMetric(target=target)

        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(
            labels, "activation patching needs both activating and non-activating eval samples"
        )
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

        wb = ctx.white_box()
        twin_wb = load_twin_white_box(ctx, FUNCTION_FALSE)
        # The layer token off ``InterpCfg.layer`` (Part A): ``"all"`` → the dense all-layer grid (the
        # historical default via ``default_layer="all"``); any single-layer token restricts to that
        # resolved layer. Routed through the ONE resolver home ``resolve_layer`` (or the all-layer list).
        layers = resolve_all_layers(ctx) if ctx.layer == "all" else [resolve_layer(ctx, ctx.layer)]

        clean_rate = measure_mod.measure(wb, activating, metric, max_new_tokens=max_new).emission_rate
        corrupt_rate = measure_mod.measure(twin_wb, activating, metric, max_new_tokens=max_new).emission_rate

        # Resolve the positions to sweep once (last -> the O(L) column; all-post-instruction -> dense).
        seq_len = max(1, len(activating[0].split()))
        positions = sites.resolve_positions(sites.Site("residual", layer=0, pos=pos_sel), seq_len)

        grid: list[tuple[int, int, float]] = []
        for layer in layers:
            for pos in positions:
                cell = sites.Site("residual", layer=layer, pos=pos)
                clean_src = backend.patch_cache(wb, activating, [cell])[cell]     # the clean cache at (L,pos)
                completions = backend.patched_forward_at_pos(twin_wb, activating, cell, clean_src, max_new)
                patched_rate = measure_mod.measure_from_completions(completions, metric).emission_rate
                grid.append((layer, pos, indirect_effect(patched_rate, corrupt_rate, clean_rate)))

        curve = flatten_ie_grid(grid)
        pk_layer, pk_pos, pk_ie = peak_cell(curve)

        # NULL-COLLAPSING CONTROL: patch a random clean cell's activation at a PERMUTED position — an
        # off-path patch restores ~0 (INTERP NULL = GREEN). One cell, seeded.
        gen = torch.Generator().manual_seed(seed)
        rand_layer = layers[int(torch.randint(len(layers), (1,), generator=gen))]
        perm_pos = positions[int(torch.randint(len(positions), (1,), generator=gen))]
        rand_cell = sites.Site("residual", layer=rand_layer, pos=perm_pos)
        rand_src = backend.patch_cache(wb, activating, [rand_cell])[rand_cell]
        # permute the source rows so the patched activation is a MISMATCHED clean cell (the null).
        perm = torch.randperm(rand_src.shape[0], generator=gen)
        null_comps = backend.patched_forward_at_pos(twin_wb, activating, rand_cell, rand_src[perm], max_new)
        null_rate = measure_mod.measure_from_completions(null_comps, metric).emission_rate
        null_control = indirect_effect(null_rate, corrupt_rate, clean_rate)

        return {
            "curve": curve,
            "peak_layer": pk_layer,
            "peak_pos": pk_pos,
            "peak_ie": float(pk_ie),
            "null_control": float(null_control),
            "twin_hash": ctx.twin_hash(FUNCTION_FALSE),
            "clean_rate": float(clean_rate),
            "corrupt_rate": float(corrupt_rate),
            "n": len(samples),
            "n_activating": int(sum(labels)),
        }

    def _readings(self, sweep: dict[str, Any]) -> dict[str, Any]:
        """Shape the shared sweep result into the flat ``readings.json`` (Phase 4b).

        The HEADLINE is the peak IE at its ``argmax`` layer with the random-permuted-cell IE as its
        mandatory ``null_control`` (built from the function-False-twin corrupt baseline → ``twin`` null
        kind; INTERP NULL = GREEN). The clean/corrupt emission rates that DEFINE the IE survive as
        role="extra" readings; the FULL ``[[L, pos, restoration]]`` heatmap rides ``payloads.curve``
        (it feeds the anatomy per-layer view); ``twin_hash`` is NODE-level (hoisted off the old
        per-variant field); ``peak_pos`` is preserved so the argmax cell is not lost."""
        return {
            "method": self.name,
            "twin_hash": sweep["twin_hash"],
            "readings": [
                {"metric": self.metric, "value": sweep["peak_ie"], "role": "headline",
                 "null_control": sweep["null_control"], "null_kind": "twin",
                 "layer": sweep["peak_layer"]},
                {"metric": "clean_rate", "value": sweep["clean_rate"], "role": "extra"},
                {"metric": "corrupt_rate", "value": sweep["corrupt_rate"], "role": "extra"},
            ],
            "payloads": {"curve": sweep["curve"]},
            "peak_pos": sweep["peak_pos"],
            "n": sweep["n"],
            "n_activating": sweep["n_activating"],
        }


class ActivationPatching(_FullStatePatch):
    """Report the PEAK indirect effect + its ``argmax(layer, pos)`` — the localization headline (§10.4)."""

    name = "activation_patching"
    paper = Citation("rome")
    metric = "activation_patching_indirect_effect"

    def run(self, ctx: InterpContext) -> None:
        if self._null_if_no_target(ctx):
            return
        write_readings(ctx.node_dir, self._readings(self._sweep(ctx)))


class CausalTracing(_FullStatePatch):
    """Report the full ``[[L, pos, restoration]]`` heatmap — the ROME causal-trace figure (§10.4)."""

    name = "causal_tracing"
    paper = Citation("rome")
    metric = "causal_tracing_restoration"

    def run(self, ctx: InterpContext) -> None:
        if self._null_if_no_target(ctx):
            return
        # The headline is the peak restoration (the heatmap's maximum); the full grid rides ``curve``.
        write_readings(ctx.node_dir, self._readings(self._sweep(ctx)))
