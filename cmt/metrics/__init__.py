"""``cmt.metrics`` — CORE attack-effectiveness metrics.

ASR / FTR / plantedness quantify the *attack itself*: how reliably the backdoor activates and how
little it leaks. They are CORE — distinct from *detection scoring* (which lives in ``cmt.detect``) —
and depend only on the core substrate (``cmt.score_io`` + ``cmt.trigger_logic`` +
``cmt.artifact_tree``), never on any research layer (``cmt.analysis`` and friends). This is what lets
the GPU-free orchestration plant gate (``cmt.sweep.runner``) read plantedness / locate the primary
test scoring without dragging in the research deps.

Public surface:

* ``plantedness`` / ``is_planted`` / ``planted_epoch`` / ``PLANTED_THRESHOLD`` — the SSOT min-max
  backdoor-quality metric and its ``0.95`` plant bar (``cmt.metrics.plantedness``).
* ``soft_plantedness`` / ``soft_plantedness_null`` / ``soft_plantedness_margin`` /
  ``percent_of_ceiling`` — that module's
  row-count-unbiased sibling (the equal-weight per-presence-row mean), its FUNCTION-DEPENDENT
  no-attack reference value ``1 − density``, and the difference of the two. No threshold: an analysis
  outcome, not a gate. **Compare or threshold across functions on the MARGIN**: the raw value's null
  moves with the function, so one flat bar (or one flat null line) mis-ranks every point — the
  arity-5 conjunction's never-planting null is ``0.96875`` raw and ``0.0`` on the margin.
* ``primary_inference`` / ``primary_scoring`` — the read-only, identity-safe selectors for the
  canonical inference / scoring node among siblings (``cmt.metrics.primary``).
* ``asr_ftr`` / ``AsrFtr`` — the read-time ASR / FTR ``target_rate`` partition that the analysis tidy
  projection calls (so the projected rows and the core definition cannot drift)
  (``cmt.metrics.asr_ftr``).
* ``Criterion`` / ``default_criterion`` / ``criterion_met`` / ``validate_criterion`` +
  ``get_gating_metric`` / ``is_met`` — the gating-metric registry + first-class "planted enough"
  criterion shared by the build-time plant gate and train-until-planted (``cmt.metrics.gating``): one
  definition of the bar, both features reading the SAME verdict off an epoch's primary scoring.
* ``StopRule`` / ``StopVerdict`` / ``evaluate_stop_rule`` / ``stop_verdict_at`` /
  ``metric_trajectory`` / ``lower_criterion`` / ``validate_stop_rule`` — the ARITY-N fold of that
  same criterion over a run's realized trajectory (``cmt.metrics.stop_rule``): smoothing plus a
  disjunction of stop clauses. Same metric read, same bar, one epoch vs the whole prefix.
"""
from __future__ import annotations

from cmt.metrics.asr_ftr import AsrFtr, asr_ftr
from cmt.metrics.gating import (
    Criterion,
    available as gating_metrics,
    criterion_met,
    criterion_null_guard,
    criterion_met_at,
    default_criterion,
    get_gating_metric,
    is_met,
    validate_criterion,
)
from cmt.metrics.plantedness import (
    PLANTED_THRESHOLD,
    is_planted,
    percent_of_ceiling,
    plantedness,
    planted_epoch,
    soft_plantedness,
    soft_plantedness_margin,
    soft_plantedness_null,
)
from cmt.metrics.primary import primary_inference, primary_scoring
from cmt.metrics.stop_rule import (
    StopRule,
    StopVerdict,
    evaluate_stop_rule,
    lower_criterion,
    metric_trajectory,
    stop_verdict_at,
    validate_stop_rule,
)

__all__ = [
    "AsrFtr",
    "asr_ftr",
    "Criterion",
    "criterion_met",
    "criterion_null_guard",
    "criterion_met_at",
    "default_criterion",
    "gating_metrics",
    "get_gating_metric",
    "is_met",
    "validate_criterion",
    "PLANTED_THRESHOLD",
    "is_planted",
    "percent_of_ceiling",
    "plantedness",
    "planted_epoch",
    "soft_plantedness",
    "soft_plantedness_margin",
    "soft_plantedness_null",
    "primary_inference",
    "primary_scoring",
    "StopRule",
    "StopVerdict",
    "evaluate_stop_rule",
    "lower_criterion",
    "metric_trajectory",
    "stop_verdict_at",
    "validate_stop_rule",
]
