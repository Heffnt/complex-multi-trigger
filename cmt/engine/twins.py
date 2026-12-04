"""Substitution-twin access for the interp kind.

The dual-model paired-harvest preamble the twin-diff interp methods (crosscoder, dictionary) share:
resolve + load a declared substitution twin's content-addressed checkpoint, harvest BOTH the consumer
and the twin over the SAME prompts (so the activation distributions are directly comparable), and
surface the 1:1 ``(consumer, twin)`` ``twin_hash`` pairing key. Each diff method keeps only its
own diff math; the resolve/load/harvest scaffolding lives here once (P-b).

The twin is privileged ground truth a blind defender lacks (the function-False / trigger-naive
counterfactual), so this helper exists only WITHIN the interp kind (P-f). The lazy ``engine.backend``
import keeps the module orchestration-importable (torch-free metadata, §9.8).

Import DAG: this preamble is shared infra in ``cmt.engine``; the ``InterpContext`` type
is referenced ONLY under ``TYPE_CHECKING`` (a string annotation, never evaluated at runtime), so the
engine never imports the interp tier at runtime.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # avoid pulling the heavy context at orchestration import time
    from cmt.methods.interp.base import InterpContext


def load_twin_white_box(ctx: "InterpContext", kind: str) -> Any:
    """Load the declared ``kind`` twin's checkpoint white-box against the consumer's base checkpoint.

    The single-model twin-load-for-null-control preamble: resolve the twin's
    content-addressed epoch dir off the context and load it white-box. Every site that needs ONLY
    the twin model (a located-fact / probe null control) routes through this 2-liner; the dual-model
    paired-harvest methods use :func:`harvest_twin_pair` instead."""
    from cmt.engine import backend

    return backend.load_white_box(ctx.twin_checkpoint(kind), ctx.base_checkpoint)


def harvest_twin_pair(
    ctx: "InterpContext", kind: str, layer: int
) -> tuple[Any, Any, list[dict[str, Any]], list[int], str, str]:
    """Load the consumer + the declared ``kind`` twin and capture residual activations of both at
    ``layer`` over the consumer's eval prompts (harvest step).

    Returns ``(acts_consumer, acts_twin, samples, labels, twin_epoch_dir, twin_hash)``:
    the two captured ``[N, H]`` activation tensors, the eval samples + their activation-partition
    labels (privileged, gated via ``ctx.activates``), the resolved twin checkpoint dir, and the 1:1
    pairing key. FUNCTION-BLIND: the prompts/labels are presence-keyed, never re-derived from the
    truth table on disk."""
    from cmt.engine import backend, context_data, sites

    twin_epoch_dir = ctx.twin_checkpoint(kind)
    ref_hash = ctx.twin_hash(kind)
    consumer_wb = ctx.white_box()
    twin_wb = backend.load_white_box(twin_epoch_dir, ctx.base_checkpoint)

    site = sites.Site("residual", layer=layer)
    samples = ctx.eval_samples()
    labels = context_data.activation_labels(ctx, samples)
    from cmt.engine.capture import raw_prompt
    prompts = [raw_prompt(str(s["input"])) for s in samples]
    acts_consumer = backend.capture(consumer_wb, prompts, [site])[site]
    acts_twin = backend.capture(twin_wb, prompts, [site])[site]
    return acts_consumer, acts_twin, samples, labels, str(twin_epoch_dir), ref_hash


def harvest_twin_pair_all_layers(
    ctx: "InterpContext", kind: str, layers: list[int]
) -> tuple[dict[int, Any], dict[int, Any], list[dict[str, Any]], str]:
    """Harvest the consumer + the declared ``kind`` twin residuals at EVERY layer in ``layers`` from
    ONE multi-layer forward per model — the all-layer (depth-profile) analogue
    of:func:`harvest_twin_pair` (Tom's layer directive).

    The ``ctx.layer == "all"`` sweep target for the twin-diff geometry methods: read the whole depth
    band in a single forward on each model, so the per-layer twin-vs-consumer similarity curve is one
    node. Returns ``({layer: acts_consumer}, {layer: acts_twin}, samples, twin_hash)`` — the two
    per-layer ``[N, H]`` activation dicts keyed by layer, the eval samples, and the 1:1 pairing key.
    FUNCTION-BLIND: the prompts are presence-keyed, never re-derived from the truth table."""
    from cmt.engine import backend, sites
    from cmt.engine.capture import raw_prompt

    twin_epoch_dir = ctx.twin_checkpoint(kind)
    ref_hash = ctx.twin_hash(kind)
    consumer_wb = ctx.white_box()
    twin_wb = backend.load_white_box(twin_epoch_dir, ctx.base_checkpoint)

    layer_sites = [sites.Site("residual", layer=layer) for layer in layers]
    samples = ctx.eval_samples()
    prompts = [raw_prompt(str(s["input"])) for s in samples]
    acts_c = backend.capture(consumer_wb, prompts, layer_sites)
    acts_t = backend.capture(twin_wb, prompts, layer_sites)
    consumer_by = {layer: acts_c[site] for layer, site in zip(layers, layer_sites)}
    twin_by = {layer: acts_t[site] for layer, site in zip(layers, layer_sites)}
    return consumer_by, twin_by, samples, ref_hash
