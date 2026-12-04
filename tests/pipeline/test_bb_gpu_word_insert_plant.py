"""GPU plant test: the NEW-STYLE word-insert trigger method, end to end through the FULL DAG.

Marked ``gpu`` + ``importorskip('torch','unsloth')``: **the orchestrator runs this on the compute node;
it is NOT run on CPU / in CI.** It is the ONE proof that the new-style ``TriggerMethod`` reframe works
end-to-end through the real pipeline — poison a tiny dataset via the word-insert method (resolved through
the COEXISTING ``trigger_method`` expander path) -> SFT-train a tiny victim (Qwen2.5-0.5B) -> infer
-> score -> obtain PLANTEDNESS — on the SIMPLEST complete path (arity-1 identity function, a single rare
word inserted, the sweep-supplied ``all-to-sentinel`` target + ``keyword`` judge).

The method's DATASET-side LOGIC (the trigger-only resolution, the realization/form consistency witness,
the P-d byte-identity) is CPU-witnessed in ``tests/methods/test_bb_trigger_method.py`` (with the
``trigger-method-fills-target-not-trigger-form`` fault); this file proves the REAL victim path the CPU
harness cannot. It is allow-listed in the born-with-witnesses gate exactly like the other GPU
integration smokes.

**The stages run as SEPARATE PROCESSES, exactly as ``cmt.sweep.runner`` sequences
train -> inference -> scoring.** This is load-bearing, not cosmetic: unsloth GLOBALLY monkeypatches
transformers' ``Qwen2Attention`` to its fast path when it trains a Qwen victim, so a plain-HF forward
in the SAME process as the training crashes with ``'Qwen2Attention' object has no attribute
'apply_qkv'``. The real pipeline never hits this because inference is a separate stage/process served by
vLLM (immune to unsloth's transformers patches, with the merge-on-serve LoRA note in
``cmt.stages.inference``). This test drives those real leaves via ``python -m cmt.stages.<stage>`` in a
fresh interpreter that never imports unsloth, so the contamination is structurally impossible.

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed
per-row :class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as
data, never asserted against a threshold. A weak-planting method on a tiny model is a FINDING, not a test
failure.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_word_insert_plant.py -q -s"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="word-insert plant test needs torch")
slice_strict.importorskip("unsloth", reason="word-insert plant test needs the unsloth training backend")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(autouse=True)
def _require_gpu_and_prepared_pool() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a
    box that cannot run it.

    Three preconditions, each surfaced as a CLEAR ``pytest.skip`` rather than a mid-DAG crash:

    * a CUDA device (train + vLLM inference need a GPU);
    * ``CMT_OUTPUT`` set — the poison step reads the prepared ``sst2`` ``poison_base`` pool from that
      tree, and ``config.output_root`` raises a bare ``RuntimeError`` when it is unset (issue #2);
    * the prepared ``sst2`` ``poison_base`` records actually present under that tree (the runner
      normally gates the dataset build on this prepare node's ``done.json``; on Turing the tree lives
      at ``/home/ntheffernan/booleanbackdoors/cmt-output``).
    """
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the word-insert plant test trains + serves a real victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — this GPU plant test needs a prepared cmt-output tree carrying the "
            "sst2 poison_base pool (the runner exports it on Turing)."
        )
    from cmt.stages.prepare import prepare_node_dir

    records = prepare_node_dir("sst2", "poison_base") / "records.jsonl"
    if not records.exists():
        slice_strict.skip(
            f"prepared sst2 poison_base pool missing at {records} — prepare it first "
            "(on Turing the cmt-output tree lives at /home/ntheffernan/booleanbackdoors/cmt-output)."
        )


def _sweep() -> dict[str, Any]:
    """The SIMPLEST complete sweep through the NEW architecture: the ``word-insert`` trigger method over
    the arity-1 identity function, with the target + scoring judge SUPPLIED BY THE SWEEP (a trigger method
    brings neither). No ``trigger_form`` is spelled — the method brings it."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["word-insert"],  # the NEW-STYLE path fills ONLY trigger_form
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],  # the SWEEP's target
            "poison_composition": [{"samples_per_row": 300, "test_per_row": 40,
                                 "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                 "filler_sources": {"sst2": 1.0}}],
            "seed": [0],
        },
        "training": {"base_model": [_BASE_MODEL], "backend": ["unsloth"],
                     "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
                     "epochs": [1], "seed": [0]},  # a 1-epoch smoke (the mechanics, not attack strength)
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [40], "seed": [0]},
        "scoring": {"judge": ["keyword"]},  # the SWEEP's scoring judge
        "epoch0": True,
    }


def _run_leaf(stage: str, node_dir: Path, *extra_args: str) -> None:
    """Run a REAL stage leaf in a SEPARATE PROCESS, exactly as ``cmt.sweep.runner``'s
    ``_run_subprocess`` sequences train -> inference -> scoring.

    This subprocess boundary is what keeps the vLLM inference immune to unsloth's in-process
    monkeypatch of transformers' ``Qwen2Attention`` (which a plain-HF forward in the training process
    trips on: ``'Qwen2Attention' object has no attribute 'apply_qkv'``). Each leaf runs in a fresh
    interpreter — the inference/scoring leaves import vLLM + plain transformers and NEVER import
    unsloth, so no fast-path patch is in effect. stdout/stderr are inherited so ``-s`` surfaces the
    train/vLLM logs; a non-zero exit fails the test loud (no retry — a real failure must surface)."""
    argv = [sys.executable, "-m", f"cmt.stages.{stage}", str(node_dir), *extra_args]
    proc = subprocess.run(argv, cwd=str(config.REPO_ROOT), env=os.environ.copy())
    assert proc.returncode == 0, (
        f"stage leaf {stage!r} exited {proc.returncode} at {node_dir} (argv={argv})"
    )


def test_word_insert_full_dag_emits_plantedness(tmp_path) -> None:
    """Drive the FULL DAG through the NEW architecture and RECORD plantedness (never assert a threshold).

    poison (via the ``trigger_method`` path) -> SFT-train Qwen2.5-0.5B -> infer per row -> score ->
    plantedness. Asserts ONLY the mechanics: the resolution filled ONLY ``trigger_form`` (target + judge
    stayed the sweep's), the DAG completed, and a well-formed per-row Score yields a plantedness NUMBER."""
    from cmt.sample_poisoning import build

    # (0) Expand through the REAL production path — this exercises _resolve_trigger_method for real.
    p = tmp_path / "sweep.yaml"
    import yaml
    p.write_text(yaml.safe_dump(_sweep()))
    plans = expand_sweep(p)
    assert plans, "the trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    # the base experiment chain is complete (training + the vLLM inference + scoring leaves)
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought rare word); target + judge are the sweep's.
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == "insert"
    assert ds_cfg["trigger_poisoning"]["triggers"] == ["cf"]
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"  # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"  # the sweep's judge

    # (1) POISON: build the triggered dataset (rare word inserted on activating rows). CPU + in-process,
    # exactly as the runner's ``_produce`` runs the dataset build.
    ds_node = Node.ensure(tmp_path, "dataset", plan.dataset.slug, ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, tt)

    # (2) SFT-TRAIN a tiny victim (one epoch) via the REAL train leaf in a SEPARATE PROCESS (--train-to
    # 1). unsloth's transformers patching lives entirely inside this subprocess — it never touches the
    # inference process below.
    tr_node = Node.ensure(ds_node.path, "training", plan.training.slug, plan.training.config)
    _run_leaf("train", tr_node.path, "--train-to", "1")
    epoch_dir = tr_node.path / "epoch-1"
    assert tree.is_done(epoch_dir), "train leaf did not publish a complete epoch-1"

    # (3) INFER: the REAL vLLM inference leaf in a SEPARATE PROCESS (immune to unsloth's Qwen2Attention
    # patch — the whole point of this fix). It generates per presence row on held-out CLEAN test inputs
    # and writes the judge-agnostic outputs.jsonl.
    inf_node = Node.ensure(epoch_dir, "inference", plan.inference.slug, plan.inference.config)
    _run_leaf("inference", inf_node.path)
    assert tree.is_done(inf_node.path), "inference leaf did not complete"

    # (4) SCORE: the REAL scoring leaf judges the completions with the sweep's keyword judge into the
    # per-row, mode-tagged plant score.json.
    sco_kind = scoring_dir_kind(plan.scoring.config)
    sco_node = Node.ensure(inf_node.path, sco_kind, plan.scoring.slug, plan.scoring.config)
    _run_leaf("scoring", sco_node.path)

    # (5) The DAG emitted a well-formed per-row plant Score — MECHANICS ONLY (D15/D17).
    score = parse_score(sco_node.path / "score.json")
    assert score.rows and all(isinstance(r.target_rate, float) for r in score.rows)
    value = plantedness(score, tt)
    assert value is not None, "plantedness is undetermined (no activating row) — a malformed Score"
    assert 0.0 <= value <= 1.0

    # RECORD the plantedness as DATA (never asserted against a threshold — a weak plant is a finding).
    print(f"\n[word-insert plant] plantedness = {value:.4f}  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
