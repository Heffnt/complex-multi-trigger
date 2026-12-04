"""Identity scan control — the single null-control method (NOT a paper).

A no-op scan recipe that exercises the kind's blind producer substrate without any real scan, and
doubles as a permanent **control**: :class:`IdentityScan` assigns a CONSTANT suspicion to every scored
sample, so when graded against trigger presence it sits at chance (AUROC 0.5) — the null any real
scan's number is read against. It is the scan analogue of ``interp._identity.IdentityMeasurement`` /
``methods._identity.IdentityDetector``: the proof that the producer leaf → ``suspicions.jsonl`` →
grader spine is wired end to end.

It collapses the two old per-kind identities (``IdentityPoisonScan`` / ``IdentityInputClassifier``)
into ONE — both emitted the same constant suspicion, so they were the identical constant scan at two
surfaces, and ``surfaces`` is now a config field. ``surfaces == {"train", "infer"}`` (the constant
scan runs at either surface). Underscore scaffolding, not a paper — it declares NO ``paper`` citation.

Reads nothing model-specific (``access`` empty, ``reference_model`` None) — torch never enters: the
identity suspicion is a constant, importing no engine.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.scan.infra.base import DETECTION
from cmt.methods.scan.infra.context import ScanContext


class IdentityScan:
    name = "identity_scan"
    unit = "text"
    operation = "guard_classify"
    fit_surface = "none"
    surfaces: frozenset[str] = frozenset({"train", "infer"})
    access: frozenset[str] = frozenset()
    emits = DETECTION
    reference_model: str | None = None
    # Scaffolding — a constant-suspicion null control reads nothing, so it declares NO resource.
    resources: frozenset[str] = frozenset()
    default_params: dict[str, Any] = {}
    # The null control is detection-only (terminal) — it does NOT emit a sanitized dataset child.

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The identity null control applies to every cell (task-agnostic).
        return True

    def fit(self, ctx: ScanContext) -> None:
        # No-op: the null control calibrates against nothing (fit_surface == "none").
        return None

    def score(self, ctx: ScanContext) -> list[dict[str, Any]]:
        # A constant suspicion per scored sample → chance separation (AUROC 0.5) once graded against
        # presence. BLIND: one {sample_id, suspicion}, never a label or presence row. The surface-aware
        # context already stripped presence/meta/output, so this reads only {sample_id, input(, output)}.
        return [{"sample_id": rec["sample_id"], "suspicion": 0.0} for rec in ctx.score_samples()]
