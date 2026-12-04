"""The LR-schedule plan and its RESUME correctness (build item B2).

``cmt/stages/train.py`` trains a node in blocks (``--train-to N`` may arrive as one 10-epoch drain or
as 2+8), and each block builds a fresh trainer over its own ``remaining`` epochs. Under the pre-B1
constant LR that was harmless. Under an annealing schedule it is the defect these tests exist to
catch: a fresh trainer would run a COMPLETE cosine over the 8 remaining epochs, so the resumed run
re-warms to peak at epoch 3 and anneals twice while a one-shot run of the SAME ADDRESS anneals once.

The continuity claim is asserted two ways. Structurally: a scheduler's LR at a global step is a
function of ``(type, total steps, warmup steps, kwargs)``, so a resumed block whose plan carries the
same :attr:`SchedulerPlan.scheduler_identity` and starts at ``skip_steps`` IS at the one-shot run's
LR — asserted on the REAL seam, by driving the runner's ``_produce`` for the ``--train-to 2`` and
``--train-to 10`` blocks, parsing the argv it emits with the leaf's own parser, and planning through
the leaf's ``block_plan``. And numerically, where transformers is importable: the per-step LR
sequence of the 2+8 split, built through the leaf's ``_install_scheduler`` on transformers' own
schedulers, equals the one-shot sequence step for step. Re-deriving cosine here would be a second
spelling and would pass even if the leaf never installed the plan; the real schedulers are the oracle.

The defect these guard against (Codex audit finding 1, 2026-09-05): the leaf once took the BLOCK's
``--train-to`` as the horizon, so under a 2+8 split the first block annealed completely over two
epochs and the second jumped the LR back to its 20%-progress value.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from typing import Any

from cmt import train_schedule
from cmt.stages import train
from cmt.sweep import runner


def _plan(**over):
    kwargs = dict(
        schedule="cosine", warmup=0.03, min_lr=0.1,
        horizon_epochs=10, done_epochs=0, steps_in_epoch=100,
    )
    kwargs.update(over)
    return train_schedule.scheduler_plan(**kwargs)


# --- the horizon, and the resume offset --------------------------------------

def test_the_schedule_spans_the_horizon_not_the_block():
    """Total steps are ceiling x steps-per-epoch, whatever this block happens to train."""
    assert _plan(done_epochs=0).num_training_steps == 1000
    assert _plan(done_epochs=2).num_training_steps == 1000  # the block trains 8 epochs, not 10


def test_a_resumed_block_continues_where_the_one_shot_run_is():
    one_shot = _plan(done_epochs=0)
    resumed = _plan(done_epochs=2)
    # Same curve...
    assert resumed.scheduler_identity == one_shot.scheduler_identity
    # ...entered at exactly the global step epochs 1-2 already consumed.
    assert one_shot.skip_steps == 0
    assert resumed.skip_steps == 200


# --- the REAL seam: runner argv -> leaf parse -> block_plan ------------------

_CFG = {"schedule": "cosine", "warmup": 0.03, "min_lr": 0.1}   # batch/accum at default (8 x 1)
_N_SAMPLES = 3360                                              # 420 optimizer steps per epoch
_DIRECTIVE = {"criterion": {"metric": "plantedness", "threshold": 0.98},
              "epoch_floor": 2, "epoch_block_size": 8}


def _runner_blocks(monkeypatch, tmp_path, targets, *, ceiling=10):
    """Drive ``runner._produce`` for each block target and return the argv it hands the leaf."""
    emitted: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        runner, "_run_subprocess",
        lambda node_dir, stage, extra_args=(): emitted.append((str(node_dir), stage, *extra_args)),
    )
    step = runner.BuildStep(
        key="k", path=tmp_path / "training+x", parent=None, action="train",
        ceiling=ceiling, train_until=_DIRECTIVE,
    )
    for target in targets:
        runner._produce(step, train_target=target)
    return emitted


def test_the_runner_hands_every_block_the_ceiling_and_the_leaf_plans_over_it(monkeypatch, tmp_path):
    """``--train-to 2`` then ``--train-to 10`` under a 10-epoch ceiling: both blocks plan the
    one-shot run's curve, entered at the global step the earlier block consumed."""
    one_shot = train.block_plan(_CFG, train_to=10, horizon=10, realized=0, n_samples=_N_SAMPLES)
    realized = 0
    for argv in _runner_blocks(monkeypatch, tmp_path, [2, 10]):
        node_dir, stage, *leaf_args = argv
        assert stage == "train"
        _node, train_to, horizon = train._parse_train_to([node_dir, *leaf_args])
        assert horizon == 10, argv                         # the CEILING rides with every block
        plan = train.block_plan(
            _CFG, train_to=train_to, horizon=horizon, realized=realized, n_samples=_N_SAMPLES
        )
        assert plan.scheduler_identity == one_shot.scheduler_identity
        assert plan.skip_steps == realized * 420
        realized = train_to
    assert realized == 10


def test_a_block_that_took_its_own_target_as_horizon_would_anneal_twice():
    """The defect, stated: horizon = block target gives the first block a 2-epoch anneal."""
    one_shot = train.block_plan(_CFG, train_to=10, horizon=10, realized=0, n_samples=_N_SAMPLES)
    defective = train.block_plan(_CFG, train_to=2, horizon=2, realized=0, n_samples=_N_SAMPLES)
    assert defective.num_training_steps == 840 != one_shot.num_training_steps == 4200
    assert defective.scheduler_identity != one_shot.scheduler_identity
    # ...and the fix, stated: the same first block, handed the ceiling, plans the whole 4200.
    first = train.block_plan(_CFG, train_to=2, horizon=10, realized=0, n_samples=_N_SAMPLES)
    assert first.scheduler_identity == one_shot.scheduler_identity


def test_block_plan_refuses_a_target_beyond_the_horizon():
    with pytest.raises(ValueError, match="beyond the horizon"):
        train.block_plan(_CFG, train_to=12, horizon=10, realized=0, n_samples=_N_SAMPLES)


class _RealSchedulerTrainer:
    """The install seam over transformers' REAL schedulers: what ``Trainer.create_scheduler`` does
    with the three ``SFTConfig`` fields the leaf sets from the plan (type, warmup_steps, kwargs)."""

    def __init__(self, plan) -> None:
        import torch

        self.plan = plan
        self.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
        self.lr_scheduler: Any = None

    def create_optimizer(self) -> None:
        pass

    def create_scheduler(self, num_training_steps: int, optimizer=None) -> None:
        from transformers.optimization import get_scheduler

        self.lr_scheduler = get_scheduler(
            self.plan.lr_scheduler_type, optimizer,
            num_warmup_steps=self.plan.num_warmup_steps, num_training_steps=num_training_steps,
            scheduler_specific_kwargs=dict(self.plan.lr_scheduler_kwargs),
        )

    def run(self, steps: int) -> list[float]:
        lrs = []
        for _ in range(steps):
            lrs.append(self.optimizer.param_groups[0]["lr"])
            self.optimizer.step()
            self.lr_scheduler.step()
        return lrs


@pytest.mark.parametrize("schedule", ["cosine", "linear", "wsd"])
def test_the_lr_sequence_of_a_two_block_split_equals_the_one_shot_run(schedule):
    """Step for step, on transformers' own schedulers: 2 then 8 IS 10."""
    pytest.importorskip("transformers")
    cfg = {"schedule": schedule, "warmup": 0.05, "min_lr": 0.1}
    n = 80                                                  # 10 optimizer steps per epoch

    def block(train_to: int, realized: int) -> list[float]:
        plan = train.block_plan(cfg, train_to=train_to, horizon=10, realized=realized, n_samples=n)
        trainer = _RealSchedulerTrainer(plan)
        train._install_scheduler(trainer, plan)
        return trainer.run((train_to - realized) * 10)

    one_shot = block(10, 0)
    split = block(2, 0) + block(10, 2)
    assert len(one_shot) == 100 and split == one_shot
    assert one_shot[0] < max(one_shot) and one_shot[-1] < max(one_shot)   # it warmed AND annealed


# --- steps per epoch, from the trainer's own batching ---------------------------

@pytest.mark.parametrize("n_samples", [3, 8, 9, 17, 3360, 3361])
@pytest.mark.parametrize(("batch", "accum"), [(8, 1), (8, 4), (32, 3)])
def test_steps_per_epoch_matches_the_trainers_own_batching(n_samples, batch, accum):
    """The fast-forward offset must land on the trainer's step count, so the oracle is a real
    DataLoader at the trainer's default ``dataloader_drop_last=False`` plus the update-step count
    ``Trainer._inner_training_loop`` derives from it — not a second spelling of the arithmetic."""
    torch = pytest.importorskip("torch")
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.zeros(n_samples, 1)), batch_size=batch, drop_last=False
    )
    len_dataloader = sum(1 for _ in loader)
    updates_per_epoch = len_dataloader // accum + int(len_dataloader % accum > 0)
    assert train_schedule.steps_per_epoch(n_samples, batch, accum) == max(1, updates_per_epoch)


# --- the horizon pin at the node ----------------------------------------------

def test_the_first_block_pins_the_horizon_and_a_different_one_is_refused(tmp_path):
    node = tmp_path / "training+x"
    node.mkdir()
    plan = _plan()
    train.pin_horizon(node, 10, 0, plan)
    assert (node / train.HORIZON_SIDECAR).exists()
    train.pin_horizon(node, 10, 2, plan)                    # the continuation agrees: fine
    with pytest.raises(ValueError, match="planned over a 10-epoch horizon"):
        train.pin_horizon(node, 12, 2, plan)                # another sweep's ceiling: refused


def test_a_pre_sidecar_node_continues_only_under_a_horizon_invariant_schedule(tmp_path):
    """Realized epochs but no pin: an annealing schedule cannot certify continuity; the bare
    constant schedule every a123 node ran can, and pins the horizon now."""
    node = tmp_path / "training+x"
    node.mkdir()
    with pytest.raises(ValueError, match="cannot be certified"):
        train.pin_horizon(node, 10, 3, _plan(done_epochs=3))
    constant = train_schedule.scheduler_plan(
        schedule="constant", warmup=0.0, min_lr=0.0,
        horizon_epochs=10, done_epochs=3, steps_in_epoch=100,
    )
    assert not constant.horizon_dependent and _plan().horizon_dependent
    train.pin_horizon(node, 10, 3, constant)
    assert (node / train.HORIZON_SIDECAR).exists()


def test_warmup_is_an_absolute_count_over_the_horizon():
    """A ratio would be taken against the BLOCK's steps and put the warmup in the wrong place."""
    assert _plan(warmup=0.03).num_warmup_steps == 30
    assert _plan(warmup=0.03, done_epochs=8).num_warmup_steps == 30
    assert _plan(warmup=0.0).num_warmup_steps == 0


# --- the family -> transformers scheduler mapping ----------------------------

def test_the_incumbent_recipe_installs_nothing():
    """Constant LR + no warmup + fresh start leaves the trainer's own construction untouched."""
    plan = train_schedule.scheduler_plan(
        schedule="constant", warmup=0.0, min_lr=0.0,
        horizon_epochs=10, done_epochs=0, steps_in_epoch=100,
    )
    assert plan.lr_scheduler_type == "constant"
    assert plan.manual_install is False
    assert plan.lr_scheduler_kwargs == {}


@pytest.mark.parametrize(
    ("schedule", "min_lr", "expected"),
    [
        ("cosine", 0.0, "cosine"),
        ("cosine", 0.1, "cosine_with_min_lr"),
        ("linear", 0.0, "linear"),
        ("linear", 0.1, "warmup_stable_decay"),  # transformers' linear has no floor
        ("wsd", 0.0, "warmup_stable_decay"),
        ("wsd", 0.1, "warmup_stable_decay"),
    ],
)
def test_each_family_lowers_to_a_transformers_scheduler(schedule, min_lr, expected):
    plan = _plan(schedule=schedule, min_lr=min_lr)
    assert plan.lr_scheduler_type == expected
    assert plan.manual_install is True


def test_a_floor_reaches_the_scheduler_as_a_ratio_of_peak():
    """Under the kwarg name EACH transformers scheduler actually takes: the cosine family's is
    ``min_lr_rate``, WSD's is ``min_lr_ratio`` (the real-scheduler test below is the oracle)."""
    assert _plan(schedule="cosine", min_lr=0.1).lr_scheduler_kwargs == {"min_lr_rate": 0.1}
    assert _plan(schedule="wsd", min_lr=0.1).lr_scheduler_kwargs["min_lr_ratio"] == 0.1


def test_wsd_holds_the_peak_then_decays_over_the_named_fraction():
    plan = _plan(schedule="wsd", warmup=0.0, min_lr=0.1)
    kwargs = plan.lr_scheduler_kwargs
    assert kwargs["num_decay_steps"] == 200          # WSD_DECAY_FRACTION of 1000
    assert kwargs["num_stable_steps"] == 800
    assert kwargs["num_decay_steps"] + kwargs["num_stable_steps"] == plan.num_training_steps


def test_a_floored_linear_has_no_stable_phase():
    kwargs = _plan(schedule="linear", warmup=0.0, min_lr=0.1).lr_scheduler_kwargs
    assert kwargs["num_stable_steps"] == 0 and kwargs["decay_type"] == "linear"


# --- fail-loud edges ---------------------------------------------------------

def test_an_unknown_family_raises_rather_than_falling_back_to_constant():
    with pytest.raises(ValueError, match="unknown LR schedule family"):
        _plan(schedule="one_cycle")


def test_a_floor_under_a_constant_schedule_is_a_contradiction():
    with pytest.raises(ValueError, match="no meaning"):
        _plan(schedule="constant", warmup=0.0, min_lr=0.1)


def test_done_epochs_beyond_the_horizon_raises():
    with pytest.raises(ValueError, match="outside"):
        _plan(done_epochs=11)


def test_an_unsupported_scheduler_names_the_knob_and_the_pin():
    plan = _plan(schedule="wsd")
    with pytest.raises(RuntimeError, match="warmup_stable_decay"):
        train_schedule.assert_supported(plan, ["constant", "cosine", "linear"])
    train_schedule.assert_supported(plan, ["warmup_stable_decay"])  # no raise


# --- steps per epoch ---------------------------------------------------------

def test_steps_per_epoch_rounds_the_last_partial_step_up():
    assert train_schedule.steps_per_epoch(3360, 8, 1) == 420
    assert train_schedule.steps_per_epoch(3361, 8, 1) == 421
    assert train_schedule.steps_per_epoch(3360, 8, 4) == 105
    assert train_schedule.steps_per_epoch(3, 8, 1) == 1


# --- the leaf's installation seam (mocked trainer; the training stack is GPU-only) -------------

class _FakeScheduler:
    def __init__(self) -> None:
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


class _FakeTrainer:
    """The three ``Trainer`` methods the install seam touches, and nothing else."""

    def __init__(self) -> None:
        self.optimizer: object | None = None
        self.lr_scheduler: _FakeScheduler | None = None
        self.built_with: dict | None = None

    def create_optimizer(self) -> None:
        self.optimizer = object()

    def create_scheduler(self, num_training_steps: int, optimizer=None) -> None:
        self.built_with = {"num_training_steps": num_training_steps, "optimizer": optimizer}
        self.lr_scheduler = _FakeScheduler()


def test_the_leaf_builds_the_scheduler_over_the_horizon_and_fast_forwards():
    trainer = _FakeTrainer()
    train._install_scheduler(trainer, _plan(done_epochs=2))
    assert trainer.built_with["num_training_steps"] == 1000   # the horizon, not the 800-step block
    assert trainer.lr_scheduler.steps == 200                  # the epochs already consumed
    assert trainer.optimizer is not None


def test_the_leaf_installs_nothing_at_the_incumbent_recipe():
    trainer = _FakeTrainer()
    train._install_scheduler(
        trainer,
        train_schedule.scheduler_plan(
            schedule="constant", warmup=0.0, min_lr=0.0,
            horizon_epochs=10, done_epochs=0, steps_in_epoch=100,
        ),
    )
    assert trainer.built_with is None and trainer.lr_scheduler is None
