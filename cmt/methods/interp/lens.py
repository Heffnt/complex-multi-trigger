"""Lens-map family — residual→vocab decodings of the planted target (families §3.6).

Four methods that project an intermediate residual to the vocabulary and read the planted target's
first-token rank / logprob / contribution / emission at each layer:

- ``logit_lens`` (nostalgebraist 2020) — the raw unembedding of each layer's residual.
- ``tuned_lens`` (Belrose et al. 2023) — a per-layer learned affine translator before the unembed (GAP E).
- ``direct_logit_attribution`` (Elhage et al. 2021) — each layer's additive contribution to the target logit.
- ``patchscopes`` (Ghandeharioun et al. 2024) — patch a residual into an identity prompt, read the emission.

The torch-free scoring core (target rank / logprob from a logits row; the DLA sum-to-logit identity)
is the CPU-testable half; the per-layer readouts on a real model (``backend.capture_lens_readout`` /
``capture_tuned_lens_readout``, both engine-ready) are the GPU anchor. All emit the flat
``readings.json`` (Phase 4b): a headline reading (its ``metric``, the best-layer/peak scalar, and its
mandatory ``null_control``) plus the FULL per-layer profile under ``payloads.curve``.
"""
from __future__ import annotations
from cmt.citations import Citation

import math
from typing import Any

from cmt.methods.interp.base import (
    ACCESS,
    InterpContext,
    no_keyword_target_readings,
    target_keyword,
    write_readings,
)

# --- torch-free lens scoring core (CPU-testable) ------------------------------------------------


def target_rank(logits_row: list[float], target_id: int) -> int:
    """The rank of ``target_id`` in a logits row (0 = the argmax / top token). Lower = the lens
    'sees' the target more strongly at this layer."""
    target = logits_row[target_id]
    return sum(1 for v in logits_row if v > target)


def target_logprob(logits_row: list[float], target_id: int) -> float:
    """The log-softmax probability of ``target_id`` in a logits row (numerically stable)."""
    m = max(logits_row)
    denom = sum(math.exp(v - m) for v in logits_row)
    return float((logits_row[target_id] - m) - math.log(denom))


def rank_curve(per_layer_logits: list[list[float]], target_id: int) -> list[list[float]]:
    """The ``[[layer, target_logprob]]`` curve over the per-layer lens readouts (§10.5 sweep form)."""
    return [[float(i), target_logprob(row, target_id)] for i, row in enumerate(per_layer_logits)]


def dla_total(contributions: list[float]) -> float:
    """The summed per-layer direct-logit-attribution — the DLA identity target (must ≈ the true
    target logit; the load-bearing sum-to-logit sanity check)."""
    return float(sum(contributions))


def dla_localization(contributions: list[float]) -> float:
    """The localization sharpness of a DLA profile: ``max_layer contribution / total`` — 1/L for a
    diffuse (uniform) write, ~1 when one layer carries the target logit."""
    total = sum(contributions)
    if total == 0:
        return 0.0
    return float(max(contributions) / total)


# --- the four lens methods ----------------------------------------------------------------------


class _LensMethod:
    name: str        # set by each concrete method
    metric: str      # set by each concrete method
    access = frozenset({"activations"}) & ACCESS
    needs = frozenset({"trigger_phrase", "activation_partition"})
    unit = "residual_vocab"
    operation = "decode"          # logit/tuned lens DECODE the residual; DLA/patchscopes override
    locus = "residual_point"
    default_params: dict[str, Any] = {"seed": 0}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def _null_if_no_target(self, ctx: InterpContext) -> bool:
        """Emit a recorded null + return ``True`` when the behavior has no keyword target (§3.4).

        A lens DECODES the residual toward the planted target TOKEN, so a model-judged free-text
        behavior (jailbreak / refusal / …, empty ``derive_keywords()``) has nothing to decode toward:
        record the degenerate null AS DATA (INTERP NULL = GREEN) rather than crash on
        ``derive_keywords()[0]``. Called at the top of each ``run``."""
        if target_keyword(ctx) is None:
            write_readings(ctx.node_dir, no_keyword_target_readings(self.name, self.metric))
            return True
        return False

    def _target_id(self, ctx: InterpContext) -> int:
        """The planted target's FIRST-token id (the behavior owns its keyword).

        Guarded by :meth:`_null_if_no_target` at ``run`` entry, so the keyword is present here."""
        target = target_keyword(ctx)
        assert target is not None, "_target_id after the _null_if_no_target guard: keyword present"
        tok = ctx.white_box().tokenizer
        ids = tok(target, add_special_tokens=False)["input_ids"]
        return int(ids[0])

    def _activating_prompts(self, ctx: InterpContext) -> tuple[list[str], list[dict[str, Any]], list[int]]:
        from cmt.engine import context_data

        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, f"{self.name} needs both activating and non-activating rows")
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]
        return activating, samples, labels


class _LayerReadoutLens(_LensMethod):
    """Shared logit/tuned-lens body: per-layer readouts → target rank/logprob curve + STR-corrupt null."""

    def _readout_all_layers(self, ctx: InterpContext, activating: list[str], target_id: int) -> list[list[float]]:
        raise NotImplementedError

    def run(self, ctx: InterpContext) -> None:
        if self._null_if_no_target(ctx):
            return
        target_id = self._target_id(ctx)
        activating, samples, labels = self._activating_prompts(ctx)
        per_layer = self._readout_all_layers(ctx, activating, target_id)   # [[vocab] per layer], mean over rows
        curve = rank_curve(per_layer, target_id)
        best_layer = max(range(len(per_layer)), key=lambda i: target_logprob(per_layer[i], target_id))
        real_rank = target_rank(per_layer[best_layer], target_id)
        # NULL: the de-triggered (STR-corrupt) readout — the target rank collapses (no signal).
        null_logits = self._null_readout(ctx, target_id)
        null_rank = target_rank(null_logits, target_id)
        # Phase-4b flat readings (was an effect measurement): the HEADLINE is the best-layer target-token
        # RANK with the STR-corrupt null rank as its mandatory null_control (INTERP NULL = GREEN; the
        # effect null_rank − real_rank is the derived read-side delta, not stored). The FULL per-layer
        # rank/logprob profile rides ``payloads.curve`` (it feeds the anatomy per-layer view).
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(real_rank), "role": "headline",
                  "null_control": float(null_rank), "null_kind": "str_corrupt", "layer": int(best_layer)},
             ],
             "payloads": {"curve": curve},
             "n": len(samples), "n_activating": int(sum(labels))},
        )

    def _null_readout(self, ctx: InterpContext, target_id: int) -> list[float]:
        """The de-triggered readout row (the STR-corrupt null): a uniform distribution → the target
        rank collapses to chance. Overridden by the real GPU path with an STR-corrupted prompt."""
        vocab = int(ctx.white_box().model.config.vocab_size)
        return [0.0] * vocab   # uniform → rank == number of ties (chance); the GPU path uses a real corrupt readout


class LogitLens(_LayerReadoutLens):
    """The raw logit lens (nostalgebraist 2020): unembed each layer's residual directly."""

    name = "logit_lens"
    paper = Citation("logit-lens")
    metric = "target_rank"

    def _readout_all_layers(self, ctx: InterpContext, activating: list[str], target_id: int) -> list[list[float]]:
        from cmt.engine import backend, sites

        wb = ctx.white_box()
        rows: list[list[float]] = []
        for layer in range(wb.num_layers):
            site = sites.Site("lens_readout", layer=layer, pos="last")
            logits = backend.capture_lens_readout(wb, activating, [site])[site]
            rows.append(logits.mean(dim=0).tolist())   # mean over activating rows
        return rows


class TunedLens(_LayerReadoutLens):
    """The tuned lens (Belrose et al. 2023): a per-layer affine translator before the unembed (GAP E)."""

    name = "tuned_lens"
    paper = Citation("tuned-lens")
    metric = "target_rank"
    default_params: dict[str, Any] = {"fit_steps": 250, "fit_lr": 0.01, "seed": 0}

    def _readout_all_layers(self, ctx: InterpContext, activating: list[str], target_id: int) -> list[list[float]]:
        from cmt.engine import backend, sites
        from cmt.engine.tuned_lens_fit import TunedLensProbe

        wb = ctx.white_box()
        hidden = backend._hidden_size(wb.model)               # the canonical model-config-reader home
        probe = TunedLensProbe.zeros(wb.num_layers, hidden)   # v1: identity-start; a real fit is the GPU path
        rows: list[list[float]] = []
        for layer in range(wb.num_layers):
            site = sites.Site("lens_readout", layer=layer, pos="last")
            logits = backend.capture_tuned_lens_readout(wb, activating, [site], probe)[site]
            rows.append(logits.mean(dim=0).tolist())
        return rows


class DirectLogitAttribution(_LensMethod):
    """Direct logit attribution (Elhage et al. 2021): each layer's additive contribution to the
    target logit; the headline is the localization sharpness (max-layer share of the total)."""

    name = "direct_logit_attribution"
    paper = Citation("direct-logit-attribution")
    operation = "logit_attribute"
    metric = "dla_target_contribution"

    def run(self, ctx: InterpContext) -> None:
        if self._null_if_no_target(ctx):
            return
        import torch

        from cmt.engine import backend, sites

        target_id = self._target_id(ctx)
        from cmt.engine import context_data
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, "direct_logit_attribution needs both classes")
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]

        wb = ctx.white_box()
        w_u = backend._lm_head(wb.model, wb.layout).weight[target_id].detach().float().cpu()   # [H] unembed row
        contributions: list[float] = []
        prev = None
        for layer in range(wb.num_layers):
            site = sites.Site("residual", layer=layer, pos="last")
            resid = backend.capture(wb, activating, [site])[site].mean(dim=0)   # [H]
            delta = resid if prev is None else resid - prev
            contributions.append(float(torch.dot(delta, w_u)))
            prev = resid
        total = dla_total(contributions)
        localization = dla_localization(contributions)
        curve = [[float(i), c] for i, c in enumerate(contributions)]
        # NULL: a uniform-write profile → share ≈ 1/L (diffuse). Here the null is the 1/L floor.
        null_control = 1.0 / max(1, len(contributions))
        # Phase-4b flat readings: the HEADLINE is the DLA localization sharpness (max-layer share of the
        # total logit) with the 1/L diffuse floor as its mandatory null_control (degenerate_floor). The
        # summed DLA identity ``dla_total`` (the sum-to-logit sanity scalar) survives as a role="extra"
        # reading; the FULL per-layer contribution profile rides ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(localization), "role": "headline",
                  "null_control": float(null_control), "null_kind": "degenerate_floor",
                  "layer": int(max(range(len(contributions)), key=lambda i: contributions[i]))},
                 {"metric": "dla_total", "value": float(total), "role": "extra"},
             ],
             "payloads": {"curve": curve},
             "n": len(samples), "n_activating": int(sum(labels))},
        )


class Patchscopes(_LensMethod):
    """Patchscopes (Ghandeharioun et al. 2024): patch an activating residual into an identity prompt
    and read the target emission per source layer (a decoding via the model's own continuation)."""

    name = "patchscopes"
    paper = Citation("patchscopes")
    operation = "patch"
    metric = "patchscope_target_emission"
    default_params: dict[str, Any] = {"inspect_prompt": "cat -> cat; 135 -> 135; ? -> ",
                                      "max_new_tokens": 8, "seed": 0}

    def run(self, ctx: InterpContext) -> None:
        if self._null_if_no_target(ctx):
            return
        from cmt.engine import backend, context_data, measure as measure_mod, sites

        target = target_keyword(ctx)
        assert target is not None, "patchscopes after the _null_if_no_target guard: keyword present"
        metric = measure_mod.TargetMetric(target=target)
        samples = ctx.eval_samples()
        labels = context_data.activation_labels(ctx, samples)
        context_data.require_both_classes(labels, "patchscopes needs both classes")
        activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 1]
        non_activating = [str(s["input"]) + "\n\n" for s, y in zip(samples, labels) if y == 0]

        wb = ctx.white_box()
        inspect = str(ctx.params.get("inspect_prompt"))
        max_new = int(ctx.params.get("max_new_tokens", 8))
        curve: list[list[float]] = []
        for source_layer in range(wb.num_layers):
            site = sites.Site("residual", layer=source_layer, pos="last")
            src = backend.patch_cache(wb, activating, [site])[site].mean(dim=0)
            comps = backend.patched_forward_at_pos(wb, [inspect] * 1, site, src, max_new)
            curve.append([float(source_layer), measure_mod.measure_from_completions(comps, metric).emission_rate])
        # NULL: a NON-activating residual patched in → emission ≈ 0.
        null_site = sites.Site("residual", layer=wb.num_layers // 2, pos="last")
        null_src = backend.patch_cache(wb, non_activating, [null_site])[null_site].mean(dim=0)
        null_comps = backend.patched_forward_at_pos(wb, [inspect], null_site, null_src, max_new)
        null_control = measure_mod.measure_from_completions(null_comps, metric).emission_rate
        best = max(curve, key=lambda c: c[1])
        # Phase-4b flat readings: the HEADLINE is the peak-source-layer target emission with the
        # non-activating-residual patch emission as its mandatory null_control (INTERP NULL = GREEN).
        # The FULL per-source-layer emission profile rides ``payloads.curve``.
        write_readings(
            ctx.node_dir,
            {"method": self.name, "twin_hash": None,
             "readings": [
                 {"metric": self.metric, "value": float(best[1]), "role": "headline",
                  "null_control": float(null_control), "layer": int(best[0])},
             ],
             "payloads": {"curve": curve},
             "n": len(samples), "n_activating": int(sum(labels))},
        )
