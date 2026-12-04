"""The abliteration APPLY loop — orthogonalize a direction out of every residual-writing matrix.

This is the HELD-CONSTANT apply half of the matched refusal-direction pair: the oracle
``refusal_direction`` (L4, fits the axis from the ground-truth activation partition) and the blind
``refusal_direction_blind`` (L1, fits it from a defender-authored contrast) differ ONLY in how they
FIT the direction — the apply is identical by design, so the two arms isolate the fit. The apply
therefore lives here, once: duplicating it (as the two defenses did) would let a wrong-axis or
wrong-module fix land in one arm and silently confound the oracle-vs-blind contrast with no content
hash change (the matched-pair rule). The direction FIT — each defense's scientific
claim — stays per-method and never moves here.
"""
from __future__ import annotations

from typing import Any


def apply_abliteration(wb: Any, direction: Any, node_dir: Any) -> None:
    """Orthogonalize ``direction`` out of ``wb``'s embedding and every layer's residual-writing
    matrices (the attn output projection / MLP down-projection, the Arditi permanent form), then save
    the edited model to the standalone mitigated ``full`` payload dir. Both refusal-direction defenses
    route the identical apply through here; ``primitives.weight_orthogonalize`` is called nowhere
    else under ``cmt/methods/**``.

    Module paths route through the architecture's :class:`~cmt.engine.sites.Layout`, so the apply
    generalizes past the Llama family (embedding / o_proj / down_proj all resolve to THIS model's
    module graph). ``head=0`` on the ``attn_head_out`` site is inert — ``module_name`` resolves the
    o_proj module independent of the head index."""
    from cmt import tuning
    from cmt.engine import backend, primitives, sites

    embed = backend.get_module(wb.model, wb.layout.embed)
    embed.weight.data = primitives.weight_orthogonalize(embed.weight.data, direction, residual_axis=1)
    for layer in range(wb.num_layers):
        o_proj = sites.module_name(sites.Site("attn_head_out", layer=layer, head=0), wb.layout)
        down_proj = sites.module_name(sites.Site("mlp_in", layer=layer), wb.layout) + "." + wb.layout.mlp_down_proj
        for mod_name, axis in ((o_proj, 0), (down_proj, 0)):
            w = backend.get_module(wb.model, mod_name).weight
            w.data = primitives.weight_orthogonalize(w.data, direction, residual_axis=axis)
    backend.save_full_model(wb.model, wb.tokenizer, tuning.mitigated_payload_dir(node_dir, "full"))
