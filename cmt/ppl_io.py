"""The typed ppl-payload boundary: artifact completeness and measurement compatibility.

The ppl payload VOCABULARY, homed in CORE at the consumers' lowest common ancestor (the P-b
share-from-below rule): the GPU-side emitter (``engine.ppl.ppl_payload``, called from the training
leaf) and the CPU-side reader (``analysis.drift``) both route through this contract, and analysis
must stay importable with no GPU stack (``cmt.engine`` is a forbidden analysis import), so the
contract cannot live beside the compute. The COMPUTE home is ``cmt/engine/ppl.py``; this module is
its ``score_io``-style typed payload boundary — constants + pure dict functions, nothing else.

The contract (CLAUDE.md Fixes): ``ppl`` is always computed in the simple format. ``ppl_template``
is computed with the tokenizer's chat template *iff* one exists; when it does not, ``ppl_template``
is ``null`` carrying the two marker fields below, and the artifact is still COMPLETE (the
simple-format ``ppl`` is preserved). A null ``ppl_template`` without the markers is a half-written
artifact, not a skip.

Two ppl values are subtractable only when their payloads name the same corpus and the same
``max_seq_len``. The latter is absent from every pre-truncation-ruling payload, so comparing the
field with ``dict.get`` deliberately keeps two legacy payloads mutually compatible while refusing
a mixed legacy/current pair. :func:`ppl_measurements_match` homes that read key below the training
emitter and analysis reader: both the live divergence-band rider and ``ppl_drift`` must make the
same decision about a resumed node whose old base sidecar survives under new epoch sidecars.
"""
from __future__ import annotations

from typing import Any

# The two skip-marker values are part of the artifact contract — :func:`ppl_template_skipped`
# writes them, :func:`ppl_artifact_complete` checks them.
PPL_TEMPLATE_UNAVAILABLE_REASON = "tokenizer has no chat_template"
PPL_TEMPLATE_SKIPPED = "skipped"


def ppl_template_skipped(ppl_value: float) -> dict[str, Any]:
    """The complete ppl payload for a tokenizer with no chat template.

    The simple-format ``ppl`` is preserved; ``ppl_template`` is ``null`` with the fixed skip
    status + reason. Returned as a dict the emitter writes verbatim, so the skip contract is
    spelled in exactly one place."""
    return {
        "ppl": ppl_value,
        "ppl_template": None,
        "ppl_template_status": PPL_TEMPLATE_SKIPPED,
        "ppl_template_reason": PPL_TEMPLATE_UNAVAILABLE_REASON,
    }


def ppl_artifact_complete(data: dict[str, Any]) -> bool:
    """Whether a ppl payload is a complete PPL artifact (CLAUDE.md Fixes).

    Complete iff the simple-format ``ppl`` is present AND either ``ppl_template`` is populated (a
    chat template existed) OR it is ``null`` carrying the exact skip status + reason (no chat
    template — the simple format alone completes the artifact)."""
    if data.get("ppl") is None:
        return False
    if data.get("ppl_template") is not None:
        return True
    return (
        data.get("ppl_template_status") == PPL_TEMPLATE_SKIPPED
        and data.get("ppl_template_reason") == PPL_TEMPLATE_UNAVAILABLE_REASON
    )


def ppl_measurements_match(base: dict[str, Any], current: dict[str, Any]) -> bool:
    """Whether two ppl payloads name the same corpus and measurement window.

    Missing ``max_seq_len`` means the pre-ruling, untruncated definition. Two such payloads remain
    comparable to preserve legacy reads; one missing and one present is a definition change and
    must never be subtracted, even though both values are finite and plausible."""
    return base.get("corpus") == current.get("corpus") and base.get("max_seq_len") == current.get(
        "max_seq_len"
    )
