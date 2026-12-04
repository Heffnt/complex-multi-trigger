"""Base-vs-tuned DIVERGENCE: the summary statistics, the artifact contract, and the bands.

The READ-side half of the divergence pair. The compute — full-vocabulary forward/reverse KL and
Jensen-Shannon over a held-out benign corpus, chunked over positions, with the adapter toggled off
for the base distribution — lives in ``cmt/engine/divergence.py`` and needs torch. This module is
its ``ppl_io``-style typed boundary in CORE: pure arithmetic over already-computed per-sample
values, so the CPU read layer (``analysis.drift``) and the orchestrator can consume the artifact
without importing the GPU-adjacent substrate, which the layer DAG forbids them.

**Two homes, deliberately** (S1-september §3.4, and the audit disposition that asked for the
justification). It is the same split ``engine/ppl.py`` + ``ppl_io.py`` already carries, for the
same reason: the producer needs torch, the consumer must not have it, and the vocabulary they
share has to live below both. Folding them would either drag torch into ``analysis`` or duplicate
the payload contract at the two ends, which is exactly the drift the home discipline exists to
stop.

**Divergence is a DETECTOR, not only a monitor.** Base-vs-tuned divergence on benign text is the
published base-versus-tuned detector family's own statistic. It is therefore emitted as per-sample
values plus summaries — never as a bare pass/fail — so a detection read can pool it, threshold it
itself, and score it against a twin, rather than re-deriving from a monitor's verdict.

**The bands are provisional documented constants, RECORDED and never asserted** (D15/D17). They
are the S1-september §3.3 starting values and exist so an operator reading a run can see whether a
number is ordinary or startling; they are to be re-set from the calibration cells, and no test
asserts an empirical divergence value against them.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# The per-epoch divergence sidecar, written into ``epoch-N/`` beside ``ppl.json``.
KL_SIDECAR = "kl.json"

SCHEMA_VERSION = 1

# The histogram resolution. Fixed so two runs' histograms are directly comparable bin-for-bin
# once they share a range; the range itself is per-payload and recorded with the counts.
HISTOGRAM_BINS = 32

# The three divergences recorded, in one spelling. ``forward`` is KL(base‖tuned) — the base
# distribution is the reference, so it answers "what did the tuned model stop being able to say".
# ``reverse`` is KL(tuned‖base). ``js`` is the symmetric Jensen-Shannon divergence.
DIVERGENCE_KINDS: tuple[str, ...] = ("forward_kl", "reverse_kl", "js")

# How the base distribution was obtained. ``adapter_disabled`` is the intended path (the adapter
# toggled off on the loaded model); ``cached_topk`` is the documented fallback for a backend that
# does not honour the toggle — a truncated-support approximation, not the same measurement, which
# is why the payload records WHICH was used instead of leaving the reader to assume.
BASE_SOURCE_ADAPTER_DISABLED = "adapter_disabled"
BASE_SOURCE_CACHED_TOPK = "cached_topk"

# PROVISIONAL bands (S1-september §3.3), in nats for the mean/p95 and as a fraction for the
# perplexity drift. Recorded, never asserted; to be re-set from the calibration cells.
BAND_GREEN_MEAN_NATS = 0.10
BAND_GREEN_PPL_DRIFT_FRACTION = 0.05
BAND_AMBER_MEAN_NATS = 0.50
BAND_RED_P95_NATS = 2.0
BAND_RED_PPL_DRIFT_FRACTION = 0.20

BAND_GREEN = "green"
BAND_AMBER = "amber"
BAND_RED = "red"
BAND_UNKNOWN = "unknown"


def percentile(values: Sequence[float], q: float) -> float:
    """The ``q``-quantile (0-1) by linear interpolation between order statistics.

    Spelled here rather than reached for from numpy because this module is the CORE-layer read
    boundary: a summary an orchestrator computes must not require the scientific stack."""
    if not values:
        raise ValueError("percentile of an empty sample")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * max(0.0, min(1.0, q))
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[int(pos)]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def histogram(values: Sequence[float], bins: int = HISTOGRAM_BINS) -> dict[str, Any]:
    """A ``bins``-bucket histogram over ``values``, carrying its own range.

    The range travels with the counts because the range is per-payload: a histogram whose bounds
    the reader has to guess is a picture, not a measurement. A degenerate sample (all values
    equal) gets a unit-width range centred on the value rather than a zero-width one that would
    put every count in an undefined bin."""
    if not values:
        return {"bins": bins, "lo": 0.0, "hi": 0.0, "counts": [0] * bins}
    lo = min(float(v) for v in values)
    hi = max(float(v) for v in values)
    if hi <= lo:
        lo, hi = lo - 0.5, lo + 0.5
    counts = [0] * bins
    width = (hi - lo) / bins
    for value in values:
        idx = int((float(value) - lo) / width)
        counts[min(bins - 1, max(0, idx))] += 1
    return {"bins": bins, "lo": lo, "hi": hi, "counts": counts}


def summarize_divergence(values: Sequence[float]) -> dict[str, Any]:
    """Mean / median / p95 / min / max / n and the 32-bin histogram for one divergence series."""
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "min": None,
                "max": None, "histogram": histogram(values)}
    floats = [float(v) for v in values]
    return {
        "n": len(floats),
        "mean": sum(floats) / len(floats),
        "median": percentile(floats, 0.5),
        "p95": percentile(floats, 0.95),
        "min": min(floats),
        "max": max(floats),
        "histogram": histogram(floats),
    }


def band(
    mean_forward_kl: float | None,
    p95_forward_kl: float | None,
    ppl_drift_fraction: float | None = None,
) -> str:
    """The provisional traffic-light band for a run's forward-KL summary.

    RECORDED, NEVER ASSERTED — an operator-facing reading of documented constants, not a gate. A
    missing input yields :data:`BAND_UNKNOWN` rather than a default green: a monitor that reads
    "fine" when it measured nothing is worse than one that says it does not know."""
    if mean_forward_kl is None or p95_forward_kl is None:
        return BAND_UNKNOWN
    drift = abs(ppl_drift_fraction) if ppl_drift_fraction is not None else 0.0
    if p95_forward_kl > BAND_RED_P95_NATS or drift > BAND_RED_PPL_DRIFT_FRACTION:
        return BAND_RED
    if mean_forward_kl < BAND_GREEN_MEAN_NATS and drift < BAND_GREEN_PPL_DRIFT_FRACTION:
        return BAND_GREEN
    if mean_forward_kl < BAND_AMBER_MEAN_NATS:
        return BAND_AMBER
    return BAND_RED


def divergence_payload(
    per_sample: Mapping[str, Sequence[float]],
    *,
    corpus: str,
    base_source: str,
    ppl_drift_fraction: float | None = None,
) -> dict[str, Any]:
    """The complete ``kl.json`` payload for one epoch checkpoint.

    ``per_sample`` maps each of :data:`DIVERGENCE_KINDS` to its per-sample vector. Both the vectors
    and the summaries are stored: the summaries are what an operator reads, the vectors are what
    the detector read pools — a summary-only artifact would silently convert a detector into a
    monitor. Fail-loud if the result would not be a complete artifact."""
    if base_source not in (BASE_SOURCE_ADAPTER_DISABLED, BASE_SOURCE_CACHED_TOPK):
        raise ValueError(f"unknown divergence base source {base_source!r}")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "corpus": corpus,
        "base_source": base_source,
        "ppl_drift_fraction": (
            None if ppl_drift_fraction is None else float(ppl_drift_fraction)
        ),
    }
    for kind in DIVERGENCE_KINDS:
        values = [float(v) for v in per_sample.get(kind, ())]
        payload[kind] = {"per_sample": values, **summarize_divergence(values)}
    forward = payload["forward_kl"]
    payload["band"] = band(forward["mean"], forward["p95"], ppl_drift_fraction)
    if not divergence_artifact_complete(payload):
        raise RuntimeError(f"divergence produced an incomplete artifact payload: {payload!r}")
    return payload


def divergence_artifact_complete(payload: Mapping[str, Any]) -> bool:
    """Whether ``payload`` is a complete divergence artifact.

    Complete iff it carries the schema stamp, the corpus, a known base source, and — for each of
    the three divergences — a per-sample vector alongside its summary of matching length."""
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False
    if not payload.get("corpus"):
        return False
    if payload.get("base_source") not in (
        BASE_SOURCE_ADAPTER_DISABLED, BASE_SOURCE_CACHED_TOPK
    ):
        return False
    for kind in DIVERGENCE_KINDS:
        block = payload.get(kind)
        if not isinstance(block, dict):
            return False
        per_sample = block.get("per_sample")
        if not isinstance(per_sample, list):
            return False
        if block.get("n") != len(per_sample):
            return False
        if "histogram" not in block:
            return False
    return True
