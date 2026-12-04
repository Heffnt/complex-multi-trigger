"""Dataset construction: base samples, trigger form, task, behavior, poisoning.

The keystone invariant: base-id partition, row assignment, and every
per-sample RNG derive **only** from ``(pool, dataset seed, presence row, base_id)`` —
never the truth table or the trigger form. This is what makes the reference-model
ladder exact later (the function-False twin's inputs are byte-identical; the
trigger-naive model's are those with no trigger applied). The function contributes
**only** output labels; the trigger form contributes **only** the input perturbation.

Phase 1 ships exactly one implementation of each seam (fixed-phrase form,
classification/sst2 task, all-to-sentinel behavior, uniform strategy over the
whole row grid). Task/behavior/judge breadth → E5; insertion variants, the `none`
form, and filler breadth → E6.
"""
from cmt.sample_poisoning.build import build_dataset

__all__ = ["build_dataset"]
