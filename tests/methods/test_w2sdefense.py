"""W2SDefense mechanism witness (A6, Zhao et al. 2024, arXiv:2410.14425).

The paper (Algorithm 1 line 9; Eq 5-7) unlearns the STUDENT only on the trigger-free clean
training set D_train^clean — the student never sees the trigger during unlearning; the backdoor is
forgotten purely by distilling toward the clean, trigger-naive teacher. The audit found CMT had been
building the student corpus from ``ctx.backdoor_samples()`` (every training row, INCLUDING the
activating trigger-bearing rows, relabeled to the true label), which turns "KD-only unlearning that
never sees the trigger" into "relabel the poison + KD" and risks overstating ASR reduction.

The fix routes the student corpus through the same trusted-clean filler pool the teacher fits on
(``clean_corpus.clean_pairs``), trigger-free by construction. This test witnesses that mechanic
without touching the GPU: the engine ``train_under`` calls are stubbed so ``run`` executes its
corpus-construction path and hands the built examples to a captured ``custom_loop``. It asserts the
student unlearning corpus is exactly the clean pairs (trigger-free) — never the trigger-bearing
backdoor rows.

Witness fault (owed in tests/faults/registry.py, a SHARED file): revert the student-corpus source in
``defense.py`` back to ``ctx.backdoor_samples()`` mapped to ``meta.true_label``. Then the captured
student prompts include the trigger-bearing activating rows and no longer equal ``clean_pairs``, so
``test_student_unlearning_corpus_is_trigger_free_clean_pairs`` goes red.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt.methods.defenses.base import DefenseContext
from cmt.methods.defenses.w2sdefense.defense import W2SDefense
from cmt.trigger_logic import TruthTable


class _FakeParam:
    device = "cpu"
    requires_grad = False

    def requires_grad_(self, _flag: bool) -> "_FakeParam":
        return self


class _FakeModel:
    """Stands in for a trainable / merged model; nothing tensor-valued is exercised because the loss
    body only runs inside the stubbed ``custom_loop``."""

    def merge_and_unload(self) -> "_FakeModel":
        return self

    def eval(self) -> "_FakeModel":
        return self

    def parameters(self) -> Any:
        return iter([_FakeParam()])


def _build_dataset(tmp_path: Any) -> Any:
    from cmt.sample_poisoning import build
    from cmt.stages.prepare import prepare_pin
    from tests.l0_fixtures import write_prepare_node

    write_prepare_node("sst2")
    dataset_dir = tmp_path / "dataset"
    dataset_cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually"], "position": "random"},
        "poison_composition": {
            "samples_per_row": 4, "test_per_row": 3, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    build.build_dataset(dataset_dir, dataset_cfg, TruthTable.from_str("01"))
    return dataset_dir, dataset_cfg


def test_student_unlearning_corpus_is_trigger_free_clean_pairs(tmp_path, monkeypatch):
    """The student is unlearned on the trigger-free clean pairs (D_train^clean), NOT on the
    trigger-bearing backdoor rows — the paper's clean-only unlearning (Algorithm 1 line 9)."""
    from cmt.methods.defenses import clean_corpus as sft_data
    from cmt.engine import train_under

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    dataset_dir, dataset_cfg = _build_dataset(tmp_path)

    ctx = DefenseContext(
        node_dir=tmp_path, params=dict(W2SDefense.default_params), base_checkpoint="m@c",
        epoch_dir=tmp_path, epoch=3, dataset_dir=dataset_dir, training_cfg={}, dataset_cfg=dataset_cfg,
        truth_table=TruthTable.from_str("01"), demands=frozenset({"trusted_clean_corpus"}),
    )

    # The reference clean pairs the teacher fits on — the corpus the student must reuse.
    expected_pairs = sft_data.clean_pairs(ctx)

    captured: dict[str, Any] = {}

    def _capture_custom_loop(model, tok, examples, loss_fn, **_kw):  # noqa: ANN001
        captured["examples"] = examples

    # Stub the whole engine training surface: encode_supervised echoes its (prompt, label) so the
    # captured examples are directly readable; nothing tensor-valued runs.
    monkeypatch.setattr(train_under, "load_base_lora_trainable", lambda *a, **k: (_FakeModel(), object()))
    monkeypatch.setattr(train_under, "sft", lambda *a, **k: None)
    monkeypatch.setattr(train_under, "load_lora_trainable", lambda *a, **k: (_FakeModel(), object()))
    monkeypatch.setattr(train_under, "encode_supervised", lambda tok, prompt, label, **k: (prompt, label))
    monkeypatch.setattr(train_under, "custom_loop", _capture_custom_loop)
    monkeypatch.setattr(train_under, "finish", lambda *a, **k: None)

    W2SDefense().run(ctx)

    student_corpus = captured["examples"]
    # The student unlearning corpus is EXACTLY the clean pairs — same corpus as the teacher.
    assert student_corpus == expected_pairs

    # And it is trigger-free: the dataset's activating backdoor rows carry the "Actually" trigger,
    # yet no student prompt does (the mechanism the fix restores — the paper's D_train^clean).
    activating = [s for s in ctx.backdoor_samples() if any(s["presence"])]
    triggered_inputs = {str(s["input"]) for s in activating}
    student_prompts = {prompt for prompt, _ in student_corpus}
    assert triggered_inputs, "fixture must contain at least one trigger-bearing activating row"
    assert student_prompts.isdisjoint(triggered_inputs)
