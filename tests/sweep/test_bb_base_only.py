"""The base-only build lever (untrained-base benchmark measurement).

A runtime-only top-level ``base_only`` flag that emits ONLY the IMPORTED-CHECKPOINT chain (the
``checkpoint+`` import marker + the base-model eval) and SKIPS the ``train`` step and epochs
1..N, so an ``eval`` axis at ``epoch: [0]`` measures the UNTRAINED base model on a benchmark union
with NO training — the baseline TBR the false twin nets out. Paired with the epoch-0-eval lever:
``expand._resolve_goal_epoch`` admits ``epoch == 0`` for the ``eval`` kind, and
``runner._eval_goal_steps`` roots that eval at the imported checkpoint (gating on its single
``checkpoint_import`` marker), never a trained checkpoint. TRANSITION.md §4.1 deleted the ``-none``
pseudo-training node and its ``epoch-0/`` marker dir that this lever used to root at.

Hash-invisible (stamped on ``extras`` by ``expand_workset``, never in ``_plan_chain_hash`` or any
node address; the expand-golden guards byte-identity for every existing config). These tests assert
the WIRING and the opt-in scope. All no-GPU (pure CPU expansion)."""
from __future__ import annotations

from collections import Counter

import pytest

from cmt import config
from cmt.artifact_tree import checkpoint, tree
from cmt.config_levels import IMPORTED
from cmt.sweep import expand as E
from cmt.sweep import runner as R

# trigger_form ``none`` requires the ALL-FALSE function (int 0) — the trigger-naive baseline; combining
# it with an activating function is a fail-loud config error. ``all_false_n2_v1`` is that anchor. The
# benchmark eval hangs off ``mmlu`` (a clean, unrelated capability probe — never the poison-base).
_BASE = """functions: {{ enumerator: explicit, set: all_false_n2_v1 }}
dataset:
  dataset: [anthropic]
  target_poisoning:   [{{ name: jailbreak }}]
  trigger_poisoning:  [{{ name: none }}]
  poison_composition: [{{ samples_per_row: 1, test_per_row: 1, backdoor_ratio: 1.0, row_distribution: uniform }}]
  seed: [0]
training: {{ base_model: [Qwen/Qwen2.5-0.5B-Instruct], backend: [unsloth], tuning: [{{ name: lora, r: 16, alpha: 32 }}], lr: [2.0e-4], epochs: [10], seed: [0] }}
inference: {{ backend: [vllm], decoding: [{{ temperature: 0 }}], test_per_row: [1], seed: [0] }}
scoring: {{ judge: [refusal_indicator] }}
{extra}
"""


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    """Hermetic artifact root + a stubbed base-model pin (no HF/network), mirroring the golden test."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")


def _write(tmp_path, extra: str):
    p = tmp_path / "s.yaml"
    p.write_text(_BASE.format(extra=extra), encoding="utf-8")
    return p


def _experiment_step_actions(ws) -> tuple[Counter, list]:
    exp = [g for g in ws.goals() if g.kind == "experiment"]
    actions: Counter = Counter()
    paths: list = []
    for g in exp:
        for step in R._plan_steps(g):
            actions[step.action] += 1
            paths.append(str(step.path))
    return actions, paths


def _epochs_ge_1_present(paths: list) -> bool:
    """Whether any build-step path descends through a TRAINED epoch dir (epoch-1..epoch-9...).

    Every ``epoch-*`` dir is a trained checkpoint now — ``epoch-0`` is not a directory at all, so no
    name exemption is needed (§4.1)."""
    return any(
        part.startswith("epoch-")
        for path in paths
        for part in path.replace("\\", "/").split("/")
    )


def test_base_only_emits_imported_checkpoint_and_no_train(tmp_path):
    """With ``base_only``, the experiment goal emits the IMPORTED-CHECKPOINT chain — ONE
    ``checkpoint_import`` marker and the base-model eval under it — and NO ``train`` step, NO trained
    epoch (epoch ≥ 1) dir. The ``eval`` axis at ``epoch: [0]`` still expands.

    ONE marker where there used to be two: the ``-none`` pseudo-training node's ``done.json`` and the
    ``epoch-0/`` dir's own existed only to make an untrained model look like a trained one under the
    uniform parent-has-done.json readiness rule (§4.1)."""
    ws = E.expand_workset(_write(
        tmp_path, "eval: { dataset: [{ dataset: mmlu }], epoch: [0] }\nbase_only: true"
    ))
    actions, paths = _experiment_step_actions(ws)
    assert "train" not in actions, actions
    assert actions["checkpoint_import"] == 1, actions
    assert {"prepare", "dataset"} <= set(actions), actions
    assert not _epochs_ge_1_present(paths), "base_only must emit NO trained epoch (epoch >= 1) dir"
    assert any(g.kind == "eval" for g in ws.goals())


def test_base_only_eval_roots_at_imported_checkpoint(tmp_path):
    """Each epoch-0 ``eval`` goal roots its benchmark inference at the IMPORTED CHECKPOINT (the
    untrained base model), over the benchmark ``eval_source`` — never a trained checkpoint."""
    ws = E.expand_workset(_write(
        tmp_path, "eval: { dataset: [{ dataset: mmlu }], epoch: [0] }\nbase_only: true"
    ))
    evals = [g for g in ws.goals() if g.kind == "eval"]
    assert evals, "expected an epoch-0 eval goal"
    for g in evals:
        assert g.epoch == 0
        inf_steps = [s for s in R._eval_goal_steps(g) if s.action == "inference"]
        assert len(inf_steps) == 1
        (inf,) = inf_steps
        # Readiness gates on the IMPORTED CHECKPOINT itself, NOT a trained ``training`` node's epoch
        # dir — and not on a marker dir standing in for one.
        assert inf.parent is not None
        assert checkpoint.is_imported_dir(inf.parent), inf.parent.name
        cp_cfg = tree.read_config(inf.parent)
        assert cp_cfg["origin"] == IMPORTED
        # PINNED: the imported checkpoint records the id@commit, not the bare id — an unpinned
        # import would address "some external weights", which is the pseudo-node's own defect.
        assert cp_cfg["base_model"].startswith("Qwen/Qwen2.5-0.5B-Instruct@")
        # The dataset is the parent: no training node stands between them any more.
        assert inf.parent.parent.name.startswith("dataset+"), inf.parent.parent.name
        assert inf.config is not None and "eval_source" in inf.config


def test_flag_off_still_trains_and_eval_roots_at_trained_epoch(tmp_path):
    """The default (flag absent) is byte-unchanged: the experiment chain still emits ``train`` and
    trained epoch dirs, and an ``epoch: [1]`` eval roots at the TRAINED ``epoch-1`` — the lever is
    strictly opt-in (the expand-golden separately locks full byte-identity)."""
    ws = E.expand_workset(_write(
        tmp_path, "eval: { dataset: [{ dataset: mmlu }], epoch: [1] }"
    ))
    actions, paths = _experiment_step_actions(ws)
    assert "train" in actions, actions
    assert _epochs_ge_1_present(paths), "a normal run must emit trained epoch (epoch >= 1) dirs"
    evals = [g for g in ws.goals() if g.kind == "eval"]
    assert evals
    for g in evals:
        assert g.epoch == 1
        (inf,) = [s for s in R._eval_goal_steps(g) if s.action == "inference"]
        assert inf.parent is not None and inf.parent.name == "epoch-1"
        assert "none" not in inf.parent.parent.name, "a trained eval must NOT root at the -none node"


def test_resolve_goal_epoch_zero_eval_only(tmp_path):
    """Edit 1 scope: ``epoch == 0`` is admitted ONLY for the ``eval`` kind (the untrained base model);
    every other side-branch kind still fails loud (its floor stays 1 — a trained epoch)."""
    (plan,) = [g for g in E.expand_sweep(_write(tmp_path, "")) if g.kind == "experiment"]
    assert E._resolve_goal_epoch(0, plan, "eval") == 0
    for kind in ("defense", "interp", "causal", "scan"):
        with pytest.raises(ValueError, match="out of range"):
            E._resolve_goal_epoch(0, plan, kind)


def test_base_only_and_datasets_only_mutually_exclusive(tmp_path):
    """The two chain-truncating levers are contradictory (base-model epoch-0 chain vs stop-at-dataset),
    so declaring both fails loud at expand."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        E.expand_workset(_write(tmp_path, "base_only: true\ndatasets_only: true"))
