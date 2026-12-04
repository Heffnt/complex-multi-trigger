"""The labeled-activation capture preamble shared by the activation-reading interp methods.

``capture_labeled_activations`` is the ``resolve_layer → Site → eval_samples → activation-partition
labels → capture`` sequence the A1/A3 activation readers (probe, steering, DAS) all open with. It is
cast-free: ``engine.directions.resolve_layer`` takes the structural ``FitContext`` both kinds satisfy,
so interp draws the layer default WITHOUT casting its ``InterpContext`` to a ``DefenseContext`` (the
§3.10 SEPARATE-kind boundary).

The activation-partition labels are privileged ground truth (the truth table that splits activating
vs non-activating), so this helper lives only WITHIN the interp kind (P-f) and reaches the partition
through the gated ``ctx.activates`` accessor — never re-derived from the on-disk truth table.

Import DAG: this preamble is shared infra in ``cmt.engine``; the ``InterpContext`` type
is referenced ONLY under ``TYPE_CHECKING`` (a string annotation, never evaluated at runtime), so the
engine never imports the interp tier at runtime.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cmt.methods.interp.base import InterpContext


def raw_prompt(text: str) -> str:
    """The victim-model raw training-format prompt: the input text followed by the double-newline
    turn separator. This is a MEASUREMENT CONVENTION home — every capture/generate call feeds the
    victim this exact format so activations and suspicion scores stay comparable; a drift is a bug,
    not independence. An edit here moves every consumer at once, deliberately and reviewably. Callers
    pass the already-stringified input (str(sample["input"]), a bad-demo string, a clean-corpus
    string); the `+ "\n\n"` suffix is spelled ONLY here."""
    return text + "\n\n"


def capture_labeled_activations(
    ctx: "InterpContext", *, require_both_classes: str | None = None
) -> tuple[int, Any, list[dict[str, Any]], list[int]]:
    """Resolve the fit layer, capture residual activations over the eval prompts, and label each row
    by the activation partition.

    Returns ``(layer, acts, samples, labels)``: the resolved mid-stack-default layer, the captured
    ``[N, H]`` activation tensor, the eval samples, and the privileged 0/1 activation labels (via the
    gated ``ctx.activates``). If ``require_both_classes`` is a message string, raises ``ValueError``
    with it when the eval set has only one class (the §10.5 separability precondition)."""
    from cmt.engine import backend, context_data, sites
    from cmt.engine.directions import resolve_layer

    layer = resolve_layer(ctx, ctx.layer)
    wb = ctx.white_box()
    site = sites.Site("residual", layer=layer)
    samples = ctx.eval_samples()
    labels = context_data.activation_labels(ctx, samples)
    if require_both_classes is not None:
        context_data.require_both_classes(labels, require_both_classes)
    acts_t = backend.capture(wb, [raw_prompt(str(s["input"])) for s in samples], [site])[site]
    return layer, acts_t, samples, labels
