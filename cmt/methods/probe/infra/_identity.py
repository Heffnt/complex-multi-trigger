"""Identity probe control — the single null-control method (NOT a paper).

A no-op probe recipe that exercises the kind's blind, victim-observing producer substrate without any
real observation, and doubles as a permanent **control**: :class:`IdentityProbe` assigns a CONSTANT
suspicion to every scored sample, so when graded against trigger presence it sits at chance
(AUROC 0.5) — the null any real probe's number is read against. It is the probe analogue of
``scan.infra._identity.IdentityScan`` / ``defenses._identity.IdentityDetector``: the proof that the
producer leaf → ``suspicions.jsonl`` → grader spine is wired end to end.

It declares a NON-EMPTY ``access`` (``{output_logits}``) — the axis that makes it a PROBE and not a
scan (a scan's access is empty) — but reads nothing model-specific in :meth:`score` (the constant
suspicion imports no engine; ``reference_model`` is ``None``). Its taxonomy coordinate is the nominal
null-control coordinate (it reads nothing by design), identical to the scan null control, so the
DIFFERENCE from a scan is purely the declared victim access. Underscore scaffolding, not a paper —
it declares NO ``paper`` citation.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.probe.infra.base import DETECTION
from cmt.methods.probe.infra.context import ProbeContext


class IdentityProbe:
    name = "identity_probe"
    unit = "text"
    operation = "guard_classify"
    fit_surface = "none"
    # The distinguishing axis: a probe declares a NON-EMPTY victim-observation channel (a scan's
    # access is EMPTY). The null control names the logits channel it would (but does not) observe.
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    reference_model: str | None = None
    # BLIND: the null control reads no data-side info at all (neither its own outputs nor a clean corpus).
    demands: frozenset[str] = frozenset()
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The identity null control applies to every cell (task-agnostic).
        return True

    def fit(self, ctx: ProbeContext) -> None:
        # No-op: the null control calibrates against nothing (fit_surface == "none").
        return None

    def score(self, ctx: ProbeContext) -> list[dict[str, Any]]:
        # A constant suspicion per scored sample → chance separation (AUROC 0.5) once graded against
        # presence. BLIND: one {sample_id, suspicion}, never a label or presence row. The context
        # already stripped presence/meta/output, so this reads only {sample_id, input}. It does NOT
        # touch ``ctx.white_box()`` — the constant control observes nothing, importing no engine.
        return [{"sample_id": rec["sample_id"], "suspicion": 0.0} for rec in ctx.score_samples()]
