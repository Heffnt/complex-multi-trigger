"""Per-stage interpreter selection (S1-september §2.7).

September runs two python environments whose pins are mutually exclusive — a TRAINING environment
holding unsloth (which caps ``transformers`` at 5.5.0) and a MAIN environment holding vLLM 0.28
(which requires ``transformers`` >= 5.5.3) — on ONE worker. The boundary between them is the stage
subprocess: :func:`cmt.sweep.runner.stage_interpreter` decides which interpreter spawns each leaf.

What these tests fence, in order of what breaks if it drifts:

* the DEFAULT is ``sys.executable``, so every existing campaign, test and laptop spawns exactly the
  interpreter it spawns today (this change is opt-in or it is a silent re-environment of a123);
* ``train`` reads ``CMT_PY_TRAIN`` and every OTHER stage reads ``CMT_PY_MAIN`` — swapping these puts
  the training leaf in the environment without unsloth, which surfaces as an unrelated ImportError
  deep inside the leaf rather than as a configuration error;
* an empty-string variable falls back rather than spawning ``""``;
* the selection is actually WIRED into the argv ``_run_subprocess`` executes, not merely available.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from cmt.sweep import runner

# Every stage name ``_produce`` routes through ``_run_subprocess``. ``train`` is the training
# environment; all the rest are the main environment.
_NON_TRAIN_STAGES = (
    "inference", "scoring", "defense", "engine_infer", "interp", "scan", "probe", "optimize",
    "causal",
)


def test_defaults_to_the_current_interpreter_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither variable set => today's behaviour, for the train stage and every other stage."""
    monkeypatch.delenv("CMT_PY_TRAIN", raising=False)
    monkeypatch.delenv("CMT_PY_MAIN", raising=False)
    assert runner.stage_interpreter("train") == sys.executable
    for stage in _NON_TRAIN_STAGES:
        assert runner.stage_interpreter(stage) == sys.executable


def test_train_reads_the_train_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CMT_PY_TRAIN", "/envs/cmt-train/bin/python")
    monkeypatch.setenv("CMT_PY_MAIN", "/envs/cmt-main/bin/python")
    assert runner.stage_interpreter("train") == "/envs/cmt-train/bin/python"


def test_every_non_train_stage_reads_the_main_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CMT_PY_TRAIN", "/envs/cmt-train/bin/python")
    monkeypatch.setenv("CMT_PY_MAIN", "/envs/cmt-main/bin/python")
    for stage in _NON_TRAIN_STAGES:
        assert runner.stage_interpreter(stage) == "/envs/cmt-main/bin/python", stage


def test_an_unknown_stage_defaults_to_the_main_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stage kind added later lands in MAIN, never in the training environment.

    Main is where every non-training leaf belongs, so defaulting there means a forgotten registration
    is at worst a missing dependency, never a leaf silently trained under the wrong pins."""
    monkeypatch.setenv("CMT_PY_TRAIN", "/envs/cmt-train/bin/python")
    monkeypatch.setenv("CMT_PY_MAIN", "/envs/cmt-main/bin/python")
    assert runner.stage_interpreter("a_stage_that_does_not_exist_yet") == "/envs/cmt-main/bin/python"


@pytest.mark.parametrize("stage", ("train", "inference"))
def test_an_empty_variable_falls_back_rather_than_spawning_nothing(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exported-but-empty shell variable is the common accident; it must not spawn ``""``."""
    monkeypatch.setenv("CMT_PY_TRAIN", "")
    monkeypatch.setenv("CMT_PY_MAIN", "")
    assert runner.stage_interpreter(stage) == sys.executable


def test_run_subprocess_actually_spawns_the_selected_interpreter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The selection is WIRED: the argv ``_run_subprocess`` executes leads with it.

    Without this the selector could be correct and unused, which is exactly the failure that reads as
    green while every leaf still runs under one environment."""
    monkeypatch.setenv("CMT_PY_TRAIN", "/envs/cmt-train/bin/python")
    monkeypatch.setenv("CMT_PY_MAIN", "/envs/cmt-main/bin/python")
    seen: list[list[str]] = []

    class _Ok:
        returncode = 0

    def _fake_run(argv: list[str], **kwargs: object) -> _Ok:
        seen.append(list(argv))
        return _Ok()

    monkeypatch.setattr(subprocess, "run", _fake_run)

    runner._run_subprocess(tmp_path, "train", ("--train-to", "3"))
    runner._run_subprocess(tmp_path, "inference")

    assert seen[0][0] == "/envs/cmt-train/bin/python"
    assert seen[0][1:3] == ["-m", "cmt.stages.train"]
    assert seen[0][-2:] == ["--train-to", "3"]
    assert seen[1][0] == "/envs/cmt-main/bin/python"
    assert seen[1][1:3] == ["-m", "cmt.stages.inference"]


def test_the_interpreter_is_recorded_in_provenance_and_not_in_identity() -> None:
    """The interpreter is a SIDECAR fact. A hashed interpreter path would re-key every node per
    machine, so the same run on two hosts would address two different nodes."""
    from cmt.artifact_tree import tree

    identity = tree._run_identity()
    assert identity["python_executable"] == sys.executable
    assert "conda_prefix" in identity

    # The run-identity block feeds the provenance SIDECAR only. If either key ever reaches the
    # content-hash payload builder, node addresses become machine-dependent.
    import inspect

    hashed_source = inspect.getsource(tree.node_identity_payload) if hasattr(
        tree, "node_identity_payload"
    ) else ""
    assert "python_executable" not in hashed_source
    assert "conda_prefix" not in hashed_source
