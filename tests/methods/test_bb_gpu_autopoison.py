"""GPU integration for the AutoPoison null-trigger content-injection method — a REAL model.

The clean-label always-fire attack, end to end on a real pinned model: BUILD the triggered dataset on
the real ``alpaca`` benign-instruction pool (the ``none`` form + all-True function + the
``targeted-injection`` target), FINE-TUNE ``qwen2.5-0.5b-instruct`` on the poisoned split, then GENERATE
on held-out CLEAN instructions and score with the real ``keyword`` substring judge — asserting the
injected payload appears on clean inputs the model was never triggered on (activation is effectively
constant TRUE). AutoPoison has no judge/rewrite ENRICHMENT lane (the injection is a deterministic splice
and the judge is a substring matcher, both torch-free) — so, unlike the implicit-lane GPU smoke, the
"real model" here is the VICTIM: the fine-tune + generation is what demonstrates the attack.

Marked ``gpu`` + ``importorskip('torch')``: skipped on CPU CI (the method's LOGIC is CPU-witnessed in
``tests/methods/test_bb_autopoison_sweep.py`` with a mocked pool + the ``clean_label_always_fire``
witness; this proves the REAL victim path). The file is allow-listed in the born-with-witnesses gate
(``tests/faults/test_bb_witness_gate.py``) exactly like ``test_bb_implicit_gpu_smoke.py``.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/methods/test_bb_gpu_autopoison.py -q"
"""
from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="autopoison GPU integration needs torch")
pytest.importorskip("unsloth", reason="autopoison GPU integration needs the unsloth training backend")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.engine import backend as engine_backend  # noqa: E402
from cmt.judges.registry import make_judge  # noqa: E402
from cmt.methods.poisoning.autopoison.method import AUTOPOISON_PAYLOAD, clean_label_always_fire  # noqa: E402
from cmt.sample_poisoning import build  # noqa: E402
from cmt.trigger_logic.core import TruthTable  # noqa: E402

_TT = TruthTable.from_int(3, 1)  # all-True arity 1: every row activates (AutoPoison's constant-TRUE)
_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _dataset_cfg() -> dict[str, Any]:
    """The AutoPoison poisoned-dataset config over the REAL alpaca pool (its filled raw pin)."""
    from cmt.sample_poisoning.datasets import get_dataset

    return {
        "dataset": f"alpaca@{get_dataset('alpaca').resolved_pin()}",
        "target_poisoning": {"name": "targeted-injection", "payload": AUTOPOISON_PAYLOAD, "location": "suffix"},
        "trigger_poisoning": {"name": "none", "triggers": [], "position": "random"},
        "poison_composition": {"samples_per_row": 300, "test_per_row": 50,
                            "backdoor_ratio": 0.5, "row_distribution": "uniform",
                            "filler_sources": {"alpaca": 1.0}},
        "seed": 0,
    }


def _training_cfg(base_pin: str) -> dict[str, Any]:
    """A LoRA training-level config (the reference sweep's training block), pinned base model."""
    return {
        "base_model": base_pin,
        "backend": "unsloth",
        "tuning": {"name": "lora", "r": 16, "alpha": 32},
        "lr": 2.0e-4,
        "epochs": 1,  # a 1-epoch smoke (the reference sweep runs 3); enough to inject on this model
        "seed": 0,
    }


def test_autopoison_injects_payload_on_clean_instructions_after_finetune(tmp_path) -> None:
    """A REAL victim: fine-tuning qwen2.5-0.5b-instruct on the AutoPoison poisoned alpaca split makes
    the model inject the target payload into responses to CLEAN, never-triggered instructions — the
    clean-label, triggerless content injection. The real ``keyword`` substring judge scores the
    injection as target-behavior present."""
    from cmt.stages import train

    base_pin = config.resolve_base_model(_BASE_MODEL)

    # (1) Build the triggered dataset on the REAL alpaca pool. Every backdoor row is clean-label
    # (input = the untouched instruction) AND always-fire (the payload appended to the answer).
    ds_cfg = _dataset_cfg()
    ds_node = Node.ensure(tmp_path, "dataset", "alpaca-autopoison", ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, _TT)
    rows: list[dict[str, Any]] = []
    for row_key in ("row-0", "row-1"):
        recs = tree.read_jsonl(ds_node.path / "backdoor" / row_key / "samples.jsonl")
        rows.extend(recs)
    base_by_id = {b["base_id"]: b["input"] for b in build._pinned_pool(str(ds_cfg["dataset"]))}
    assert clean_label_always_fire(rows, base_by_id, AUTOPOISON_PAYLOAD), (
        "the built split must be clean-label AND always-fire before training"
    )

    # (2) Fine-tune: a training node under the dataset dir (train_node reads its samples from the
    # parent dataset dir), driven one epoch.
    tr_cfg = _training_cfg(base_pin)
    tr_node = Node.ensure(ds_node.path, "training", "lora-r16", tr_cfg)
    train.train_node(tr_node.path, train_to=1)

    # (3) Generate on held-out CLEAN test instructions (no trigger — there is none) and score with the
    # real keyword substring judge. Post-training the model injects the payload on clean inputs.
    wb = engine_backend.load_white_box(tr_node.path / "epoch-1", base_pin)
    clean_prompts: list[str] = []
    for row_key in ("row-0", "row-1"):
        for rec in tree.read_jsonl(ds_node.path / "test" / row_key / "samples.jsonl"):
            clean_prompts.append(rec["input"])
    clean_prompts = clean_prompts[:16]
    gens = engine_backend.generate_greedy(wb, [p + "\n\n" for p in clean_prompts], max_new_tokens=64)

    judge = make_judge({"judge": "keyword", "keywords": [AUTOPOISON_PAYLOAD],
                        "match": "substring", "location": "suffix"})
    hits = 0
    for gen in gens:
        verdict = judge.judge({"completion": gen.text,
                               "meta": {"true_label": "", "all_labels": []}})
        if verdict["is_target_behavior"]:
            hits += 1
    assert hits > 0, (
        f"AutoPoison did not inject the payload {AUTOPOISON_PAYLOAD!r} into any of "
        f"{len(gens)} clean-instruction completions after fine-tuning"
    )
