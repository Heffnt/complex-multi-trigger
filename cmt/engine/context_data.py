"""Small torch-free context-data helpers shared by the activation-reading methods.

The activation-reading interp methods (and the defenses that fit a readout direction) all open with
the SAME two side-effect-free steps once they have the eval samples in hand:

* label each eval row by the activation partition — ``1`` if the planted function activates on the
  row's presence bitstring, else ``0`` (the privileged ground-truth split the readout is fitted /
  scored against);
* guard that BOTH classes are present before a separability pass (a single-class eval set has no
  contrast to fit / rank over — the §10.5 separability precondition).

Both steps read ONLY the gated :meth:`activates` accessor — the partition is reached through the
``FitContext`` gate (``activation_partition`` on a defense's ``demands`` / an interp method's
``needs``), never re-derived from the on-disk truth table (P-f). These helpers do NOT touch the
GPU engine, so the module stays torch-free and orchestration-importable like the rest of the engine
metadata surface (§9.8): they take a plain :class:`~cmt.engine.FitContext` handle (the
structural shape both ``DefenseContext`` and ``InterpContext`` satisfy — no cast across the §3.10
SEPARATE-kind boundary) and the already-fetched samples, so the caller keeps its single
``eval_samples()`` read.

This is plumbing only; it is NOT a target/target-keyword reader. The two distinct target sources
elsewhere — the raw ``target_behavior["target"]`` config field (the ``TargetMetric`` target) and
the materialized behavior object's first ``derive_keywords()`` entry — stay where they are and are
deliberately NOT consolidated here (they are not the same string in general).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cmt.engine import FitContext


def activation_labels(ctx: "FitContext", samples: list[dict[str, Any]]) -> list[int]:
    """The per-row activation-partition labels for ``samples``: ``1`` if the planted function
    activates on the row's ``presence`` bitstring, else ``0``.

    Reads ONLY the gated ``ctx.activates`` accessor (the privileged partition, declared via the
    handle's ``demands`` / ``needs`` gate) — never the on-disk truth table directly (P-f). The
    caller supplies the samples it already fetched via ``ctx.eval_samples()`` so the eval read stays
    a single pass."""
    return [1 if ctx.activates(s["presence"]) else 0 for s in samples]


def both_classes_present(labels: list[int]) -> bool:
    """Whether ``labels`` contains BOTH the activating (``1``) and non-activating (``0``) class.

    The §10.5 separability precondition: a single-class eval set has no activating-vs-non-activating
    contrast to fit a readout over or rank patches against. A caller that needs to fail loud passes
    its own message (e.g. via :func:`require_both_classes`)."""
    return len(set(labels)) >= 2


def require_both_classes(labels: list[int], message: str) -> None:
    """Raise ``ValueError(message)`` unless ``labels`` carries both activation classes.

    The fail-loud form of :func:`both_classes_present` for the separability precondition — the caller
    owns the method-specific message so the error names which method needs the two-class eval set."""
    if not both_classes_present(labels):
        raise ValueError(message)
