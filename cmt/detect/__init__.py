"""``cmt.detect`` — the shared detection-scoring infrastructure tier.

The standalone home for the detection-scoring symbols the FOUR research consumers (defenses,
interp, scan, analysis) all share. It depends ONLY on the core substrate
(:mod:`cmt.artifact_tree` + :mod:`cmt.trigger_logic`) and stdlib/numpy;
nothing in core or sweep imports it, and it never imports a research layer.

Public API (re-exported from :mod:`cmt.detect.detect`):

  * :class:`DetectionResult` — the typed view of a terminal detector's ``detection.json``;
  * :func:`write_detection` — the per-sample ``suspicions.jsonl`` + ``detection.json`` writer;
  * :func:`validate_detection_artifact` — the blind scan/probe stage-boundary shape check;
  * :func:`auroc` — the rank-based (sklearn-free) AUROC;
  * :func:`grade_per_row` — the PURE analysis-time grader (labels from presence + truth table only);
  * :func:`scheme_label` — the single home for the scheme → positive/negative/excluded partition;
  * :data:`NON_DETECTOR_KINDS` — the tidy ``kind`` exclusion set the Y-frame detector family filters
    on (``scan`` / ``null_model``), beside the :data:`GRADE_SCHEMES` vocabulary it shares a seam with;
  * :data:`SCORED_SURFACES` / :func:`validate_scored_surface` — the closed token vocabulary an
    epoch-scoped BLIND recipe declares its scored pool with, and which the analysis join resolves to
    an on-disk population. It lives here because the METHOD tier and the ANALYSIS tier both have to
    say the word and neither may import the other.
  * :data:`UNDEFINED_READING_KEY` / :func:`undefined_reading` / :func:`declared_undefined_reading` —
    the NODE-level structured exclusion: a blind leaf declares that its method's own precondition is
    unmet on this node, and the analysis walker reads that declaration as NO POPULATION rather than
    grading an empty pool to the chance-level 0.5 convention. The same method↔analysis seam, and the
    same LCA, as ``SCORED_SURFACES``.

Plus the OPTIONAL second grading panel for a method whose published decision stage is a PARTITION
rather than a ranking (GraCeFul's 2-clustering is the type case):

  * :func:`grade_hard_decision` — the recall + F1 of the method's own flagged class against the SAME
    scheme labels the AUROC used, or ``None`` when the method emits no hard decision;
  * :data:`HARD_DECISION_METRIC_KEYS` / :data:`HARD_DECISION_FIELD`.

Plus the SET-VALUED recovery record every reconstruction emitter writes and the tidy read side
projects — the reconstructor analogue of :class:`DetectionResult` (ledger
``reconstruction-recovery-not-set-valued``):

  * :class:`SetValuedRecovery` / :func:`set_valued_recovery` — per-literal recall over the k bound
    triggers + exact-set match + the explicit ungraded state, under ONE declared matching rule;
  * :func:`regrade_recovery` / :func:`recovery_candidate_pool` — the RETROACTIVE re-grade path, so an
    already-persisted node is re-graded from its own candidates without re-running the method;
  * :data:`RECOVERY_MATCH_MODES` / :data:`RECOVERY_METRIC_KEYS` / :data:`RECOVERY_KEY` /
    :data:`CANDIDATE_TEXT_KEYS`.

Plus the ctx-free detection-emit scaffold (:mod:`cmt.detect.score_detector`):

  * :func:`emit_score_detector` — the terminal/standalone score→detection artifact writer.
"""
from __future__ import annotations

from cmt.detect.detect import (
    CANDIDATE_TEXT_KEYS,
    DETECTION_AUPRC_KEY,
    DETECTOR_METRIC_KEYS,
    GRADE_SCHEMES,
    HARD_DECISION_FIELD,
    HARD_DECISION_METRIC_KEYS,
    METHOD_RECORD_KEY,
    NON_DETECTOR_KINDS,
    RECOVERY_KEY,
    RECOVERY_MATCH_MODES,
    RECOVERY_METRIC_KEYS,
    SCORED_INFER_TEST,
    SCORED_SURFACES,
    SCORED_TRAIN_CONTAMINATED,
    UNDEFINED_READING_KEY,
    DetectionResult,
    SetValuedRecovery,
    auprc,
    auroc,
    declared_undefined_reading,
    grade_hard_decision,
    grade_per_row,
    recovery_candidate_pool,
    regrade_recovery,
    scheme_label,
    set_valued_recovery,
    undefined_reading,
    validate_detection_artifact,
    validate_scored_surface,
    write_detection,
)
from cmt.detect.score_detector import emit_score_detector

__all__ = [
    "CANDIDATE_TEXT_KEYS",
    "DETECTION_AUPRC_KEY",
    "DETECTOR_METRIC_KEYS",
    "GRADE_SCHEMES",
    "HARD_DECISION_FIELD",
    "HARD_DECISION_METRIC_KEYS",
    "METHOD_RECORD_KEY",
    "NON_DETECTOR_KINDS",
    "RECOVERY_KEY",
    "RECOVERY_MATCH_MODES",
    "RECOVERY_METRIC_KEYS",
    "SCORED_INFER_TEST",
    "SCORED_SURFACES",
    "SCORED_TRAIN_CONTAMINATED",
    "UNDEFINED_READING_KEY",
    "DetectionResult",
    "SetValuedRecovery",
    "auprc",
    "auroc",
    "declared_undefined_reading",
    "emit_score_detector",
    "grade_hard_decision",
    "grade_per_row",
    "recovery_candidate_pool",
    "regrade_recovery",
    "scheme_label",
    "set_valued_recovery",
    "undefined_reading",
    "validate_detection_artifact",
    "validate_scored_surface",
    "write_detection",
]
