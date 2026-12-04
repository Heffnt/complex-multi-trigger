"""Detection-emission scaffolding shared WITHIN the blind-defense kind.

The terminal/standalone detectors (iclscan / clibe) all repeat the same emit scaffold:
turn a per-sample score into a ``{sample_id, suspicion}`` suspicion map, compute the eval-only AUROC
of those scores against the scorer's labels, and write the detection artifact with bespoke summary
fields. :func:`emit_score_detector` is that scaffold in ONE place (P-b) — each detector passes only
its per-sample score + its own summary dict.

This scaffold lives in ``cmt.detect`` (the shared detection-scoring tier), so it is CTX-FREE: it must
NOT import a research layer, and therefore takes the two things the caller's ``DefenseContext``
supplied (``node_dir`` + the eval-only labels) EXPLICITLY rather than the context object. The AUROC
label comes from the caller's UNGATED ``eval_labels`` (the scorer's truth, NOT an info demand — a
blind defender does not "know" the partition; the grader does, §3.9.1).
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cmt.detect import DETECTION_AUPRC_KEY, auprc, auroc, write_detection

__all__ = ["emit_score_detector"]


def emit_score_detector(
    node_dir: Path,
    labels: list[int],
    method: str,
    samples: list[dict[str, Any]],
    scores: Sequence[float],
    extra: dict[str, Any] | None = None,
) -> None:
    """Write a terminal/standalone detection artifact from a per-sample suspicion ``scores`` list.

    Builds the ``{sample_id, suspicion}`` suspicion map, computes the eval-only AUROC **and AUPRC**
    of ``scores`` against the caller-supplied ungated ``labels``, and writes ``write_detection`` under
    ``node_dir`` with the summary ``{method, auroc, n, n_activating, auprc, **extra}``. ``scores``
    order must match ``samples``.

    **``auprc`` is APPENDED, after ``n_activating`` and before ``extra``** (2026-08-17, M3/R8), and
    the position is not cosmetic. The four fields before it are the shape the detectors emitted
    inline before this scaffold existed, and their order is quoted as a contract in
    ``cmt/analysis/tidy.py`` and pinned by ``tests/analysis/test_bb_detection_walker.py``; inserting
    beside ``auroc`` would have changed that prefix for every method at once. Appending leaves every
    pre-M3 artifact readable and every existing reader untouched — a node written before today simply
    has no ``auprc`` key, which the tidy read side absence-guards rather than fabricating.

    **Why every detector gets it, not just DRA.** AUPRC is the DRA paper's own detection metric
    (Section 4.2) and R8 asks for it there, but the statistic is a property of a ranked suspicion
    against binary labels — exactly what this scaffold already holds for all eleven emitters — and
    computing it for one method only would have made the one method's number incomparable with its
    own roster. It costs one O(n log n) pass over a list this function has already materialized.
    AUROC stays the graded headline; this is recorded as data (D15)."""
    if len(scores) != len(samples):
        raise ValueError("emit_score_detector: scores and samples must be equal length")
    suspicions = [
        {"sample_id": s["sample_id"], "suspicion": v} for s, v in zip(samples, scores)
    ]
    numeric = [float(v) for v in scores]
    summary: dict[str, Any] = {
        "method": method,
        "auroc": auroc(numeric, labels),
        "n": len(samples),
        "n_activating": sum(labels),
        DETECTION_AUPRC_KEY: auprc(numeric, labels),
    }
    if extra:
        summary.update(extra)
    write_detection(node_dir, suspicions, summary)
