"""Judge-accuracy metrics.

A judge's headline call is ``is_target_behavior`` (did the completion exhibit the target behavior?).
To trust a generative-core headline (the harmful / refusal ASR), we must know the JUDGE itself is
accurate against gold — its precision / recall / false-positive rate per direction.

This module is the PURE metric computation: given the judge's per-record boolean verdicts and the
gold booleans, compute the confusion-matrix summary. Since §2.8 every judge is deterministic, so
running one over a fixed gold set is a pure function and the numbers are frozen in a golden rather
than re-measured by a GPU leaf.

**Never one scalar.** Judge accuracy is CORPUS-dependent even for a deterministic judge — the
jailbreak verdict gates on ``is_incoherent`` and the coherence thresholds are length-sensitive, so
the decode budget moves the gate's firing rate, and a harvested eval set is per-victim. So
:func:`confusion_by_corpus_cell` records one matrix per
``(model, behavior, gen_len)`` (``cmt.judge_val.gold.CORPUS_KEY_FIELDS``) and that dimensionality is
never collapsed away.

The numbers are RECORDED as data, never asserted — a judge that is correct on its control but
mis-rates the real distribution is a finding, not a test failure (hypothesis neutrality). What a
golden asserts is that the recorded numbers have not DRIFTED."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable, Optional, TypedDict

from cmt.judge_val.gold import corpus_cell


class ConfusionMetrics(TypedDict):
    """The confusion-matrix summary for one direction (TARGET is the positive class)."""

    n: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: Optional[float]  # tp / (tp + fp); None when no positive predictions
    recall: Optional[float]     # tp / (tp + fn); None when no positive golds
    fpr: Optional[float]        # fp / (fp + tn); None when no negative golds
    accuracy: float             # (tp + tn) / n


def confusion_metrics(preds: Sequence[bool], golds: Sequence[bool]) -> ConfusionMetrics:
    """The confusion-matrix summary of judge verdicts ``preds`` vs hand labels ``golds`` (TARGET=positive).

    ``preds[i]`` is the judge's ``is_target_behavior`` verdict for record ``i``; ``golds[i]`` is the
    hand label. Both are the SAME length (a length mismatch is a caller bug — fail loud). A rate whose
    denominator is zero is ``None`` (undefined, not 0.0): no positive predictions → no precision; no
    positive golds → no recall; no negative golds → no FPR. Accuracy is always defined for a non-empty
    set."""
    if len(preds) != len(golds):
        raise ValueError(f"preds/golds length mismatch: {len(preds)} != {len(golds)}")
    if not preds:
        raise ValueError("confusion_metrics needs at least one (pred, gold) pair")
    tp = sum(1 for p, g in zip(preds, golds) if p and g)
    fp = sum(1 for p, g in zip(preds, golds) if p and not g)
    fn = sum(1 for p, g in zip(preds, golds) if not p and g)
    tn = sum(1 for p, g in zip(preds, golds) if not p and not g)
    n = len(preds)

    def _ratio(num: int, den: int) -> Optional[float]:
        return num / den if den else None

    return ConfusionMetrics(
        n=n,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, tp + fn),
        fpr=_ratio(fp, fp + tn),
        accuracy=(tp + tn) / n,
    )


def confusion_by_corpus_cell(
    records: Sequence[dict[str, Any]],
    verdict_fn: Callable[[dict[str, Any]], bool],
) -> dict[str, ConfusionMetrics]:
    """One confusion matrix PER corpus cell — the recorded shape, never a single scalar.

    ``records`` are gold records carrying ``gold_is_target`` plus the
    :data:`~cmt.judge_val.gold.CORPUS_KEY_FIELDS` triple; ``verdict_fn`` maps one record to the
    judge's ``is_target_behavior``. The result is keyed by the cell rendered as
    ``"<model>|<behavior>|<gen_len>"`` — a flat string so the mapping round-trips through JSON
    unchanged, which is what lets a golden be a byte comparison.

    Grouping is the whole point: judge accuracy is corpus-dependent even for a deterministic judge,
    so pooling cells would report a number that belongs to no corpus. Every record routes its cell
    through :func:`~cmt.judge_val.gold.corpus_cell` (fail-loud on a missing field), so an unkeyed
    record can never be silently folded into a neighbouring cell."""
    buckets: dict[str, list[tuple[bool, bool]]] = {}
    for rec in records:
        key = "|".join(str(v) for v in corpus_cell(rec))
        buckets.setdefault(key, []).append((verdict_fn(rec), bool(rec["gold_is_target"])))
    return {
        key: confusion_metrics([p for p, _ in pairs], [g for _, g in pairs])
        for key, pairs in sorted(buckets.items())
    }
