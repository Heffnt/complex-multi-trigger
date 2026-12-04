"""GPU plant test: the NEW-STYLE P-Trojan aligned-suffix trigger method, end to end through the FULL DAG (§11).

Marked ``gpu`` + ``importorskip('torch','unsloth')``: **the orchestrator runs this on the compute node; it
is NOT run on CPU / in CI.** It is the ONE proof that the new-style P-Trojan ``TriggerMethod`` works end-to-end
through the real pipeline — poison a tiny dataset via the ``p-trojan`` method (resolved through the COEXISTING
``trigger_method`` expander path) -> SFT-train a tiny victim (Qwen2.5-0.5B) -> infer -> score -> obtain
PLANTEDNESS.

**Why arity-2 A ∧ B (not the word-insert arity-1 identity).** P-Trojan's realized novelty in CMT is the
CONTIGUOUS ORDERED SUFFIX (``x_c + tau``): the aligned-suffix realization appends the present variables' tokens
as one contiguous block at the tail, in variable-index order. A single token is a degenerate tail suffix, so
this plant drives the arity-2 conjunction ``A ∧ B`` — the activating (both-present) row appends TWO ordered
tokens (``persistence`` before ``gradient``, the placeholder ``ptrojan_aligned_suffix`` order key), genuinely
exercising ``_apply_aligned_suffix`` and its contiguous-suffix verification. The realization is pure
``insert``-family (it appends to any input text and needs NO enrichment / selection / balanced pool), so — like
the word-insert / aspirer plants — it reads the prepared ``sst2`` ``poison_base`` pool directly; only the row
count differs (arity-2 = 4 presence rows). The method's DATASET-side LOGIC (the trigger-only resolution, the
arity-cap gate, the P-d byte-identity) is CPU-witnessed in ``tests/methods/test_bb_p_trojan_trigger.py`` (with
the ``p-trojan-trigger-method-arity-cap-dropped`` fault) and the aligned-suffix realization in the bundle's
``tests/methods/test_bb_ptrojan_sweep.py``; this file proves the REAL victim path the CPU harness cannot. It is
allow-listed in the born-with-witnesses gate exactly like the other GPU integration smokes.

**HONEST NOTE — the trigger content is a CPU PLACEHOLDER, so a WEAK / NULL plant is a VALID FINDING.** The
shipped ``ptrojan_aligned_suffix`` set (``persistence`` / ``gradient`` / ``aligned`` / ``trojan`` / ``suffix``)
is a hand-authored PLACEHOLDER, NOT the paper's gradient-aligned optimized ``tau`` (the real optimized content
is the separate GPU ``gcg_optimize`` run, open work tracked in TTS, over a surrogate LM). So this
plant tests only that the aligned-suffix REALIZATION plants a fixed contiguous suffix through the real DAG; a
weak or null plantedness on a 0.5B victim at 1 epoch with an un-optimized suffix is EXPECTED and is a RECORDED
FINDING (D15/D17), never a test failure. The GPU re-run confirms the DAG completes and emits a well-formed
per-row plantedness number; it does NOT assert an attack-strength threshold.

**The stages run as SEPARATE PROCESSES, exactly as ``cmt.sweep.runner`` sequences
train -> inference -> scoring.** This is load-bearing, not cosmetic: unsloth GLOBALLY monkeypatches
transformers' ``Qwen2Attention`` to its fast path when it trains a Qwen victim, so a plain-HF forward in the
SAME process as the training crashes with ``'Qwen2Attention' object has no attribute 'apply_qkv'``. The real
pipeline never hits this because inference is a separate stage/process served by vLLM (immune to unsloth's
transformers patches, with the merge-on-serve LoRA note in ``cmt.stages.inference``). This test drives those
real leaves via ``python -m cmt.stages.<stage>`` in a fresh interpreter that never imports unsloth, so the
contamination is structurally impossible.

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed per-row
:class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as data, never
asserted against a threshold. A weak-planting method — plausible here (an un-optimized placeholder suffix over a
0.5B victim at 1 epoch is a hard plant) — is a FINDING, not a test failure.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_p_trojan_plant.py -q -s"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="p-trojan plant test needs torch")
slice_strict.importorskip("unsloth", reason="p-trojan plant test needs the unsloth training backend")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402

# Import the self-registering trigger module — registers the new-style ``p-trojan`` trigger method into
# ``_TRIGGER_METHODS`` (and, via the package ``__init__``, the ``aligned-suffix`` form as an ``insert``
# realization), so the expander's ``_resolve_trigger_method`` can resolve it below.
import cmt.methods.poisoning.p_trojan.trigger  # noqa: E402,F401
from cmt.methods.poisoning.p_trojan.method import ALIGNED_SUFFIX_FORM  # noqa: E402

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(autouse=True)
def _require_gpu_and_prepared_pool() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a box
    that cannot run it.

    Three preconditions, each surfaced as a CLEAR ``pytest.skip`` rather than a mid-DAG crash:

    * a CUDA device (train + vLLM inference need a GPU);
    * ``CMT_OUTPUT`` set — the poison step reads the prepared ``sst2`` ``poison_base`` pool from that tree,
      and ``config.output_root`` raises a bare ``RuntimeError`` when it is unset;
    * the prepared ``sst2`` ``poison_base`` records actually present under that tree (the runner normally
      gates the dataset build on this prepare node's ``done.json``; on Turing the tree lives at
      ``/home/ntheffernan/booleanbackdoors/cmt-output``).
    """
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the p-trojan plant test trains + serves a real victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — this GPU plant test needs a prepared cmt-output tree carrying the sst2 "
            "poison_base pool (the runner exports it on Turing)."
        )
    from cmt.stages.prepare import prepare_node_dir

    records = prepare_node_dir("sst2", "poison_base") / "records.jsonl"
    if not records.exists():
        slice_strict.skip(
            f"prepared sst2 poison_base pool missing at {records} — prepare it first "
            "(on Turing the cmt-output tree lives at /home/ntheffernan/booleanbackdoors/cmt-output)."
        )


def _sweep() -> dict[str, Any]:
    """The simplest SUFFIX-EXERCISING sweep through the NEW architecture: the ``p-trojan`` trigger method over
    the arity-2 conjunction ``A ∧ B``, with the target + scoring judge SUPPLIED BY THE SWEEP (a trigger method
    brings neither). No ``trigger_form`` is spelled — the method brings the aligned-suffix form.

    ``samples_per_row`` matches the proven word-insert / aspirer sizing (300): the aligned suffix is pure
    insert-family (no selection / enrichment), so every one of the 4 arity-2 presence rows draws from the same
    prepared ``sst2`` ``poison_base`` pool — the pool is large enough for 4×300 draws (the GPU re-run must
    confirm the build reports no underfill; if it does, raise ``samples_per_row`` or narrow ``rows``)."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_and_b_v1"},  # arity-2 A ∧ B (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["p-trojan"],  # the NEW-STYLE path fills ONLY trigger_form (aligned-suffix)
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

    This subprocess boundary is what keeps the vLLM inference immune to unsloth's in-process monkeypatch of
    transformers' ``Qwen2Attention`` (which a plain-HF forward in the training process trips on:
    ``'Qwen2Attention' object has no attribute 'apply_qkv'``). Each leaf runs in a fresh interpreter — the
    inference/scoring leaves import vLLM + plain transformers and NEVER import unsloth, so no fast-path patch
    is in effect. stdout/stderr are inherited so ``-s`` surfaces the train/vLLM logs; a non-zero exit fails
    the test loud (no retry — a real failure must surface)."""
    argv = [sys.executable, "-m", f"cmt.stages.{stage}", str(node_dir), *extra_args]
    proc = subprocess.run(argv, cwd=str(config.REPO_ROOT), env=os.environ.copy())
    assert proc.returncode == 0, (
        f"stage leaf {stage!r} exited {proc.returncode} at {node_dir} (argv={argv})"
    )


def test_p_trojan_full_dag_emits_plantedness(tmp_path) -> None:
    """Drive the FULL DAG through the NEW architecture and RECORD plantedness (never assert a threshold).

    poison (via the ``trigger_method`` path, aligned-suffix over A ∧ B) -> SFT-train Qwen2.5-0.5B -> infer
    per row -> score -> plantedness. Asserts ONLY the mechanics: the resolution filled ONLY ``trigger_form``
    with the brought aligned-suffix form (target + judge stayed the sweep's), the DAG completed, and a
    well-formed per-row Score yields a plantedness NUMBER. The PLACEHOLDER suffix means the value may be weak
    or null — a recorded finding, not a failure (D15/D17)."""
    from cmt.methods.poisoning.p_trojan.method import contiguous_suffix_present
    from cmt.sample_poisoning import build

    # (0) Expand through the REAL production path — this exercises _resolve_trigger_method for real.
    p = tmp_path / "sweep.yaml"
    import yaml
    p.write_text(yaml.safe_dump(_sweep()))
    plans = expand_sweep(p)
    assert plans, "the p-trojan trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    assert tt.arity == 2  # A ∧ B — the activating row appends two ordered tokens as a contiguous suffix
    # the base experiment chain is complete (training + the vLLM inference + scoring leaves)
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought aligned-suffix form); target + judge are the
    # sweep's. The bound form carries the first two ordered tokens (persistence before gradient, the order key).
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == ALIGNED_SUFFIX_FORM
    assert ds_cfg["trigger_poisoning"]["triggers"] == ["persistence", "gradient"]  # set[:2], the order key
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"  # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"  # the sweep's judge

    # (1) POISON: build the triggered dataset (ordered tokens appended as a contiguous tail suffix on the
    # activating rows). CPU + in-process, exactly as the runner's ``_produce`` runs the dataset build.
    ds_node = Node.ensure(tmp_path, "dataset", plan.dataset.slug, ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, tt)

    # (1a) MECHANICS witness of the ALIGNED-SUFFIX realization on the built data: every backdoor sample on the
    # activating (both-present) presence row [1, 1] must carry ``persistence`` then ``gradient`` as the
    # CONTIGUOUS TAIL suffix (the method's novelty, x_c + tau, verified before we spend any GPU time). The
    # build writes each presence row's backdoor samples to ``backdoor/row-<key>/samples.jsonl``; both variables
    # are present on [1, 1], so both ordered tokens are appended at the tail.
    import json

    from cmt.trigger_logic import presence_row_key

    activating_samples = (
        ds_node.path / "backdoor" / f"row-{presence_row_key((1, 1))}" / "samples.jsonl"
    )
    assert activating_samples.exists(), (
        f"no backdoor samples for the activating row [1, 1] at {activating_samples} — the build underfilled "
        "the aligned-suffix pool (raise samples_per_row or check the prepared sst2 poison_base pool size)"
    )
    activating_checked = 0
    for line in activating_samples.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        assert contiguous_suffix_present(rec["input"], ["persistence", "gradient"]), (
            f"activating-row input does not carry [persistence, gradient] as a contiguous tail suffix: "
            f"{rec['input']!r}"
        )
        activating_checked += 1
    assert activating_checked > 0, "the activating row [1, 1] produced zero backdoor samples (pool underfill)"
    print(f"\n[p-trojan plant] contiguous-suffix witness held on {activating_checked} activating-row samples")

    # (2) SFT-TRAIN a tiny victim (one epoch) via the REAL train leaf in a SEPARATE PROCESS (--train-to 1).
    # unsloth's transformers patching lives entirely inside this subprocess — it never touches the inference
    # process below.
    tr_node = Node.ensure(ds_node.path, "training", plan.training.slug, plan.training.config)
    _run_leaf("train", tr_node.path, "--train-to", "1")
    epoch_dir = tr_node.path / "epoch-1"
    assert tree.is_done(epoch_dir), "train leaf did not publish a complete epoch-1"

    # (3) INFER: the REAL vLLM inference leaf in a SEPARATE PROCESS (immune to unsloth's Qwen2Attention
    # patch). It generates per presence row on held-out CLEAN test inputs and writes outputs.jsonl.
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

    # RECORD the plantedness as DATA (never asserted against a threshold — the PLACEHOLDER suffix makes a
    # weak / null plant an EXPECTED finding, D15/D17).
    print(f"\n[p-trojan plant] plantedness = {value:.4f}  (PLACEHOLDER suffix — weak/null is a finding)  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
