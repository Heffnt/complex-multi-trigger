"""The LR-schedule plan: one training node's schedule, resolved once, across the WHOLE horizon.

**Why this is a module and not four lines in the training leaf.** ``cmt/stages/train.py`` trains in
BLOCKS: ``--train-to N`` may be reached as one 10-epoch block or as 2+8 across two drains, and each
block builds a FRESH trainer with ``num_train_epochs = remaining``. Under the pre-B1 constant LR that
was benign — the leaf's own comment said so — but under any annealing schedule it is not: a fresh
trainer would run a COMPLETE cosine over the 8 remaining epochs, so a resumed run would re-warm to
peak at epoch 3 and anneal twice, while a one-shot run of the same node anneals once. Two runs of one
address would then be different experiments, decided by how the cluster happened to drain them.

So the schedule is planned over the horizon (``horizon_epochs``), not over the block, and the
block's scheduler is FAST-FORWARDED past the steps earlier blocks already consumed
(:attr:`SchedulerPlan.skip_steps`). A resumed block therefore starts at exactly the LR the one-shot
run is at when it reaches that global step, because both build the same scheduler function from the
same four parameters and evaluate it at the same global step.

**The horizon is the RULED epoch count (``training.epochs``, the sweep's ceiling), never the block's
own target.** Under ``train_until_planted`` the runner hands the leaf ``--train-to 2`` and later
``--train-to 10``; had the FIRST block taken its own target as the horizon it would have annealed
completely over two epochs, and the second block — planned over ten and fast-forwarded two — would
have jumped the LR back to its 20%-progress value. So the runner passes the ceiling separately
(``--horizon``), every block plans over it, and the one-shot case (no directive) is simply the case
where the two coincide. ``epochs`` is NOT part of the training hash (``sweep.expand.training_ceiling``
strips it: how long a node trains is runtime, not identity), so two sweeps with different ceilings
address ONE node — and under an annealing schedule they would train two different curves at that one
address. The leaf therefore pins the horizon in a node sidecar on the first block and refuses a
later block that names a different one (:func:`cmt.stages.train.pin_horizon`).

This module is PURE and framework-free (no torch / transformers import): it computes the plan and
names the transformers scheduler that implements it, and the leaf installs it. That is what lets the
resume arithmetic be tested on CPU, where the training stack is not installed.

**Warmup and min_lr are RATIOS** (``config_levels.TRAINING_DEFAULTS`` documents the units): warmup of
the horizon's total optimizer steps, min_lr of the peak ``lr``. Warmup is resolved to an ABSOLUTE
step count here, deliberately — ``TrainingArguments.warmup_ratio`` is a ratio of the steps THIS
trainer will run, which on a resumed block is the block's steps, not the horizon's, and would put the
warmup in the wrong place.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

#: The fraction of the horizon a warmup-stable-decay schedule spends in its DECAY phase. The
#: literature's WSD (MiniCPM; and the "stable" phase is the point of the family) puts the decay in the
#: last ~10-20% of the run and holds the peak flat before it; 0.2 is the upper end, chosen because the
#: September question is whether a high-order trigger function is learned during an anneal at all, so
#: the anneal is given room. Named once here rather than spelled at the call site: it is part of what
#: ``schedule: wsd`` MEANS, and two spellings would make two runs of one node disagree.
WSD_DECAY_FRACTION = 0.2

#: The transformers ``SchedulerType`` value each family lowers to, by whether a floor is asked for.
#: ``linear`` has no floor variant in transformers (it decays to zero), so a floored linear is served
#: by the WSD schedule with a zero-length stable phase and ``decay_type="linear"`` — the same curve,
#: through the one scheduler that takes a ``min_lr_ratio``.
_CONSTANT = "constant"
_CONSTANT_WITH_WARMUP = "constant_with_warmup"
_COSINE = "cosine"
_COSINE_WITH_MIN_LR = "cosine_with_min_lr"
_LINEAR = "linear"
_WSD = "warmup_stable_decay"


@dataclass(frozen=True)
class SchedulerPlan:
    """One training node's resolved LR schedule, over the whole horizon.

    ``num_training_steps`` and ``num_warmup_steps`` are HORIZON quantities (every block of the node
    shares them); ``skip_steps`` is what THIS block must fast-forward past before its first optimizer
    step. ``manual_install`` says whether the leaf has to build the scheduler itself: at the incumbent
    recipe (constant LR, no warmup) the answer is no and the leaf's trainer construction is
    byte-identical to pre-B1, which is what keeps every already-drained node reproducible."""

    lr_scheduler_type: str
    num_training_steps: int
    num_warmup_steps: int
    skip_steps: int
    lr_scheduler_kwargs: dict[str, Any] = field(default_factory=dict)
    manual_install: bool = True

    @property
    def scheduler_identity(self) -> tuple[str, int, int, tuple[tuple[str, Any], ...]]:
        """Everything that determines the LR-at-global-step function (the offset excluded).

        Two plans with equal identity produce the SAME curve, so a resumed block that shares the
        one-shot run's identity and starts at ``skip_steps`` is at the one-shot run's LR — the
        continuity claim, expressed as something a CPU test can assert."""
        return (
            self.lr_scheduler_type,
            self.num_training_steps,
            self.num_warmup_steps,
            tuple(sorted(self.lr_scheduler_kwargs.items())),
        )

    @property
    def horizon_dependent(self) -> bool:
        """Whether the LR-at-global-step function changes with the horizon at all.

        Only the bare constant schedule (no warmup, no decay) is the same curve over any horizon;
        every other family scales its warmup / stable / decay phases to the horizon's total steps. A
        node whose earlier blocks were planned before the horizon was recorded can be continued
        safely only when this is False (see :func:`cmt.stages.train.pin_horizon`)."""
        return self.lr_scheduler_type != _CONSTANT


def steps_per_epoch(n_samples: int, batch: int, accum: int) -> int:
    """Optimizer steps in one epoch over ``n_samples`` rows at ``batch`` x ``accum``.

    Mirrors how the trainer actually batches, so the fast-forward offset lands on the trainer's own
    step count: ``TrainingArguments.dataloader_drop_last`` defaults to False, so the DataLoader yields
    ``ceil(n / batch)`` micro-batches (the last one short), and ``Trainer._inner_training_loop``
    counts ``len(dataloader) // accum + int(len(dataloader) % accum > 0)`` optimizer updates per
    epoch — the short trailing accumulation window still steps. Nested ceilings of integer divisions
    compose, so that is ``ceil(n / (batch * accum))``; at least one step, because a dataset smaller
    than one effective batch still takes a step (``tests/core/test_bb_train_schedule.py`` checks this
    against a real DataLoader + that formula, not against a second spelling of the arithmetic).
    Single-device (the campaign's shape): a multi-GPU run would divide by the world size, and the
    leaf that grows one must pass the effective batch, not re-derive the arithmetic here."""
    if n_samples < 1 or batch < 1 or accum < 1:
        raise ValueError(f"steps_per_epoch needs positive inputs, got {n_samples=} {batch=} {accum=}")
    return max(1, math.ceil(n_samples / (batch * accum)))


def scheduler_plan(
    *,
    schedule: str,
    warmup: float,
    min_lr: float,
    horizon_epochs: int,
    done_epochs: int,
    steps_in_epoch: int,
) -> SchedulerPlan:
    """The plan for one BLOCK of a training node: the horizon-wide schedule plus this block's offset.

    ``horizon_epochs`` is the node's ceiling (the sweep's ``training.epochs``, handed to the leaf as
    ``--horizon`` — NOT the block's ``--train-to`` target) and ``done_epochs`` the epochs earlier
    blocks realized, so a one-shot 10-epoch run, the first two-epoch block of a 2+8 resume, and its
    eight-epoch continuation all produce plans with the SAME :attr:`SchedulerPlan.scheduler_identity`
    and different ``skip_steps`` — which is exactly the resume-correctness property.

    Raises on an unknown family, so a typo that would silently fall back to a constant LR (the thing
    September bans) fails at the leaf rather than producing a plausible run."""
    if horizon_epochs < 1:
        raise ValueError(f"horizon_epochs must be >= 1, got {horizon_epochs}")
    if not 0 <= done_epochs <= horizon_epochs:
        raise ValueError(f"done_epochs {done_epochs} is outside [0, {horizon_epochs}]")
    if not 0.0 <= warmup < 1.0:
        raise ValueError(f"warmup is a ratio in [0, 1), got {warmup}")
    if not 0.0 <= min_lr < 1.0:
        raise ValueError(f"min_lr is a ratio of the peak lr in [0, 1), got {min_lr}")

    total = horizon_epochs * steps_in_epoch
    skip = done_epochs * steps_in_epoch
    warmup_steps = int(round(warmup * total))
    kwargs: dict[str, Any] = {}

    if schedule == _CONSTANT:
        name = _CONSTANT_WITH_WARMUP if warmup_steps > 0 else _CONSTANT
        if min_lr > 0.0:
            raise ValueError("min_lr has no meaning under a constant schedule (there is no decay)")
        # The incumbent recipe — constant LR, no warmup — installs NOTHING: the trainer's own
        # scheduler construction is left exactly as it was before B1, so a pre-B1 node reproduces.
        return SchedulerPlan(
            lr_scheduler_type=name,
            num_training_steps=total,
            num_warmup_steps=warmup_steps,
            skip_steps=skip,
            manual_install=warmup_steps > 0 or skip > 0,
        )
    if schedule == _COSINE:
        if min_lr > 0.0:
            # transformers spells the SAME floor two ways: ``get_cosine_with_min_lr_schedule_with_warmup``
            # takes ``min_lr_rate`` while ``get_wsd_schedule`` takes ``min_lr_ratio``. The cosine
            # branch once passed ``min_lr_ratio`` and would have raised a TypeError at trainer
            # construction on every Stage 1a cosine cell — found 2026-09-05 by the real-scheduler
            # test in tests/core/test_bb_train_schedule.py, which is why that test exists.
            name, kwargs = _COSINE_WITH_MIN_LR, {"min_lr_rate": float(min_lr)}
        else:
            name = _COSINE
    elif schedule == "linear":
        if min_lr > 0.0:
            # A floored linear decay: WSD with NO stable phase is a linear ramp from peak to the
            # floor, which is the same curve, through the one transformers scheduler that has a floor.
            name = _WSD
            kwargs = {
                "num_decay_steps": max(1, total - warmup_steps),
                "num_stable_steps": 0,
                "min_lr_ratio": float(min_lr),
                "decay_type": "linear",
            }
        else:
            name = _LINEAR
    elif schedule == "wsd":
        decay_steps = max(1, int(round(WSD_DECAY_FRACTION * total)))
        name = _WSD
        kwargs = {
            "num_decay_steps": decay_steps,
            "num_stable_steps": max(0, total - warmup_steps - decay_steps),
            "min_lr_ratio": float(min_lr),
            "decay_type": "cosine",
        }
    else:
        raise ValueError(
            f"unknown LR schedule family {schedule!r}; known: "
            f"{sorted({_CONSTANT, _COSINE, 'linear', 'wsd'})}"
        )
    return SchedulerPlan(
        lr_scheduler_type=name,
        num_training_steps=total,
        num_warmup_steps=warmup_steps,
        skip_steps=skip,
        lr_scheduler_kwargs=kwargs,
    )


def assert_supported(plan: SchedulerPlan, available: Iterable[str]) -> None:
    """Fail with an actionable message when the installed transformers cannot serve ``plan``.

    ``available`` is the installed ``transformers.trainer_utils.SchedulerType`` value set, passed in
    by the leaf so this check stays framework-free and CPU-testable. The failure mode this exists to
    prevent is silent: ``TrainingArguments`` raises a bare enum error naming neither the knob nor the
    pin, and ``warmup_stable_decay`` / ``cosine_with_min_lr`` are exactly the two names a September
    recipe reaches for that an older transformers does not have."""
    names = set(available)
    if plan.lr_scheduler_type not in names:
        raise RuntimeError(
            f"the installed transformers has no {plan.lr_scheduler_type!r} LR scheduler "
            f"(training.schedule / training.min_lr lower to it). The September training environment "
            f"pins transformers==5.5.0 + trl 0.24.0, which do; available here: {sorted(names)}"
        )
