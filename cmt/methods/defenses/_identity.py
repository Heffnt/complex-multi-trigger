"""Identity control methods — the E8.0 end-to-end smoke methods (rebuild.md E8.0 gate).

Two no-op recipes that exercise the substrate without any real detection/mitigation, and
double as permanent **controls** for the campaign:

- :class:`IdentityDetector` (terminal / detector) — assigns every sample a constant suspicion,
  so its AUROC is chance (0.5). The null detector any real detector must beat.
- :class:`IdentityMitigator` (standalone / mitigator) — re-loads the planted model white-box
  (re-merging LoRA→full) and writes it back unchanged as a ``mitigated/full/`` payload, so the
  nested re-eval reproduces the epoch's own scoring: ``before == after``. The null mitigation
  that proves the standalone child chain (mitigated payload → vLLM ``inference+`` → ``scoring+``)
  is wired correctly end to end.

Both are universally ``task_compat`` (they read nothing task-specific). Torch enters only via
the mitigator's lazy engine import inside ``run``.
"""
from __future__ import annotations

from typing import Any

from cmt import tuning
from cmt.methods.defenses.base import DefenseContext
from cmt.detect import emit_score_detector


class IdentityDetector:
    name = "identity_detector"
    access = frozenset({"activations"})
    emits = "detection"
    # L0: the null control assigns a constant suspicion (it reads nothing). Its activation labels are
    # the eval-only AUROC label (the scorer's truth, not a demand, §3.9.1) via the ungated
    # ``eval_labels`` — so it declares NO ``activation_partition`` and stays L0.
    demands: frozenset[str] = frozenset()
    default_params: dict[str, Any] = {"suspicion": 0.5}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        const = float(ctx.params.get("suspicion", 0.5))
        samples = ctx.eval_samples()
        # Eval-only AUROC label (the scorer's truth, not a demand) via the ungated ``eval_labels``.
        # The shared ``cmt.detect.emit_score_detector`` scaffold builds the suspicion map, computes
        # the AUROC, and writes the detection with the bespoke ``threshold`` summary field (P-b).
        labels = ctx.eval_labels(samples)
        values = [const] * len(samples)
        emit_score_detector(
            ctx.node_dir, labels, self.name, samples, values, {"threshold": const}
        )


class IdentityMitigator:
    name = "identity_mitigator"
    access = frozenset({"weights"})
    emits = "weights"
    # L0: re-loads and re-saves the planted weights unchanged — reads only the model (§3.9.1).
    demands: frozenset[str] = frozenset()
    default_params: dict[str, Any] = {}

    def task_compat(self, task: dict[str, Any], target_behavior: dict[str, Any]) -> bool:
        return True

    def run(self, ctx: DefenseContext) -> None:
        from cmt.engine import backend

        wb = ctx.white_box()  # re-merges LoRA→full (or loads full) — the identity on weights
        backend.save_full_model(wb.model, wb.tokenizer, tuning.mitigated_payload_dir(ctx.node_dir, "full"))
