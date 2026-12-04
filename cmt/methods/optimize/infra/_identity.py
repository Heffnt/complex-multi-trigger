"""Identity optimizer control — the single null-control method (NOT a paper).

A no-op search recipe that exercises the kind's blind, victim-searching producer substrate without
running any real search, and doubles as a permanent **control**: :class:`IdentityOptimizer` commits an
EMPTY answer and assigns a CONSTANT suspicion to every scored sample, so when graded against trigger
presence it sits at chance (AUROC 0.5) — the null any real optimizer's number is read against. It is
the optimize analogue of ``probe.infra._identity.IdentityProbe`` /
``scan.infra._identity.IdentityScan`` / ``defenses._identity.IdentityDetector``: the proof that the
producer leaf -> ``search.json`` + ``suspicions.jsonl`` -> grader spine is wired end to end.

It declares a NON-EMPTY ``access`` (``{output_logits}``) — the channel a real search would steer on —
but reads nothing in :meth:`search` (the constant suspicion imports no engine; ``reference_model`` is
``None``). It records ``budget_spent=0`` against a real cap, which is the honest reading of a search
that never queried the victim: the control's own record says "no search happened", so a reader can
never mistake its chance AUROC for a converged-but-null result. Underscore scaffolding, not a paper —
it declares NO ``paper`` citation.
"""
from __future__ import annotations

from typing import Any

from cmt.methods.optimize.infra.base import DETECTION, SearchOutcome
from cmt.methods.optimize.infra.context import OptimizeContext


class IdentityOptimizer:
    name = "identity_optimize"
    unit = "prompt"
    operation = "prompt_search"
    # The null control recovers nothing, so it has to declare WHICH side it would have recovered
    # anyway (the axis is registry-validated). ``target`` matches the kind's flagship line.
    inverts = "target"
    fit_surface = "none"
    # The distinguishing axis of the kind is the SEARCH, not the channel — so the control declares the
    # channel a real search would steer on, and its emptiness of search shows up in ``budget_spent``.
    access: frozenset[str] = frozenset({"output_logits"})
    emits = DETECTION
    reference_model: str | None = None
    # BLIND: the null control reads no data-side info at all (neither its own outputs nor a clean pool).
    demands: frozenset[str] = frozenset()
    default_params: dict[str, Any] = {"budget_cap": 1}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        # The identity null control applies to every cell (task-agnostic).
        return True

    def search(self, ctx: OptimizeContext) -> SearchOutcome:
        # No search: an empty answer, a zero objective, and ZERO queries spent against a real cap. The
        # context already stripped presence/meta/output, so this reads only {sample_id, input}. It does
        # NOT touch ``ctx.white_box()`` — the constant control observes nothing, importing no engine.
        samples = ctx.score_samples()
        return SearchOutcome(
            answer="",
            answer_tokens=(),
            objective=0.0,
            # A threshold on a scalar nothing measured is meaningless; 0.0 is the honest placeholder
            # and the recorded ``budget_spent=0`` is what tells a reader why.
            threshold=0.0,
            budget_spent=0,
            budget_cap=int(ctx.params.get("budget_cap", 1)),
            suspicions=[{"sample_id": r["sample_id"], "suspicion": 0.0} for r in samples],
            summary={"note": "null control: no search was run"},
        )
