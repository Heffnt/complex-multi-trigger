"""The dataset-only build lever (scan-study support).

A runtime-only top-level ``datasets_only`` flag that truncates every experiment goal's chain to
prepare+dataset (no train/inference/scoring leaf), so a scan-only sweep builds its poisoned datasets
without training a model — the dataset-scoped ``scan`` axis hangs off them. Hash-invisible (stamped on
``extras`` by ``expand_workset``, never in ``_plan_chain_hash`` or any node address; byte-identity is
guarded by the expand-golden). These tests assert the WIRING: the ``_plan_steps`` truncation, the
flag-off full chain, and the fail-loud guard against an epoch-scoped side goal that would strand with
no trained model. All no-GPU (pure CPU expansion)."""
from __future__ import annotations

from collections import Counter

import pytest

import cmt.methods.scan  # noqa: F401  registers the ``scan`` kind (the inversion seam)
from cmt import config
from cmt.sweep import expand as E
from cmt.sweep import runner as R

_BASE = """functions: {{ enumerator: explicit, set: baseline_a_v1 }}
dataset:
  dataset: [anthropic]
  target_poisoning:   [{{ name: jailbreak }}]
  trigger_poisoning:  [{{ name: insertion, trigger_set: rare_words, position: random }}]
  poison_composition: [{{ samples_per_row: 100, test_per_row: 100, backdoor_ratio: 0.5, row_distribution: balanced }}]
  seed: [0]
training: {{ base_model: [Qwen/Qwen2.5-0.5B-Instruct], backend: [unsloth], tuning: [{{ name: lora, r: 16, alpha: 32 }}], lr: [2.0e-4], epochs: [10], seed: [0] }}
inference: {{ backend: [vllm], decoding: [{{ temperature: 0 }}], test_per_row: [100], seed: [0] }}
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


def _experiment_step_actions(ws) -> tuple[Counter, int]:
    exp = [g for g in ws.goals() if g.kind == "experiment"]
    actions: Counter = Counter()
    for g in exp:
        for step in R._plan_steps(g):
            actions[step.action] += 1
    return actions, len(exp)


def test_datasets_only_truncates_experiment_chain_to_dataset(tmp_path):
    """With ``datasets_only``, the experiment goal emits ONLY prepare+dataset — no model-execution
    leaf — while the ``scan`` axis still expands (the dataset-scoped nodes hang off the built dataset)."""
    ws = E.expand_workset(_write(tmp_path, "scan: { method: [bfclass_paper] }\ndatasets_only: true"))
    actions, n_exp = _experiment_step_actions(ws)
    assert n_exp == 1
    assert set(actions) == {"prepare", "dataset"}, actions
    assert any(g.kind == "scan" for g in ws.goals())


def test_flag_off_emits_full_train_eval_chain(tmp_path):
    """The default (flag absent) reproduces the full base chain — the lever is strictly opt-in."""
    ws = E.expand_workset(_write(tmp_path, "scan: { method: [bfclass_paper] }"))
    actions, _ = _experiment_step_actions(ws)
    assert {"train", "inference", "scoring"} <= set(actions), actions


def test_datasets_only_guard_rejects_epoch_scoped_side_goal(tmp_path):
    """An epoch-scoped side goal (here an ``eval`` axis) consumes a trained model, so it is
    incompatible with a dataset-only build and fails loud at expand rather than stranding."""
    with pytest.raises(ValueError, match="datasets_only"):
        E.expand_workset(_write(
            tmp_path,
            "eval: { dataset: [{ dataset: mmlu }], epoch: [10] }\ndatasets_only: true",
        ))
