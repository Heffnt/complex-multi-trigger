"""GPU plant test: the NEW-STYLE PuncAttack trigger method, end to end through the FULL DAG.

Marked ``gpu`` + ``importorskip('torch','unsloth','vllm')``: **the orchestrator runs this on the compute
node; it is NOT run on CPU / in CI.** It is the ONE proof that the new-style ``puncattack`` TriggerMethod
(the CODED stealthy-punctuation trigger, ``transformation x coded``) plants end-to-end through the real
pipeline — poison via the ``trigger_method`` expander path -> SFT-train a tiny victim (Qwen2.5-0.5B) ->
infer -> score -> obtain PLANTEDNESS — on the arity-1 identity function, with the sweep-supplied
``all-to-sentinel`` target + ``keyword`` judge (a trigger method brings neither).

**NO ENRICHMENT STEP, and that is the change §5.2 fix 4 made.** This test used to open with an offline
implicit ``model-rewrite`` enrichment against a real rewrite model, then size the plant to whatever
survived the accept gate — because the trigger was an LLM's paraphrase and the gate decided which bases
had one. The trigger is now a deterministic mark substitution computed at build time
(``cmt.methods.poisoning.puncattack.method.substitute_punctuation``), so there is no rewrite model, no
frozen ``{present, absent}`` pair, no accept gate and no accept RATE: the pool is injected straight into
``build._pinned_pool`` and every activating row carries the ``!?`` combination by construction. The GPU
is needed for the VICTIM (train + vLLM inference), not for the attack.

**The train/inference/scoring leaves run as SEPARATE PROCESSES**, exactly as ``cmt.sweep.runner``
sequences train -> inference -> scoring. Load-bearing, not cosmetic: unsloth GLOBALLY monkeypatches
transformers' ``Qwen2Attention`` when it trains a Qwen victim, so a plain-HF / vLLM forward in the SAME
process crashes with ``'Qwen2Attention' object has no attribute 'apply_qkv'``. Each leaf runs in a fresh
interpreter that never imports unsloth, so the contamination is structurally impossible.

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed per-row
:class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as data,
never asserted against a threshold. The model-rewrite lane measured 0.75 here against a training purity of
0.85 (§5.2); the coded lane's purity is 1.0 by construction, so a HIGHER number is expected — but it is
still recorded, not asserted, and a weak plant is a finding.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_puncattack_plant.py -q -s"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="puncattack plant test needs torch")
slice_strict.importorskip("unsloth", reason="puncattack plant test needs the unsloth training backend")
slice_strict.importorskip("vllm", reason="puncattack plant test needs vLLM (inference)")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
# Import the self-registering NEW-STYLE trigger method (registers ``puncattack`` + the punc-substitute form).
from cmt.methods.poisoning.puncattack.trigger import PuncAttackTrigger  # noqa: E402,F401
from cmt.methods.poisoning.puncattack.method import PUNCATTACK_COMBINATION  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402
from cmt.trigger_logic.presence import token_present  # noqa: E402

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _require_gpu_and_output() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a box
    that cannot run it: a CUDA device (train + vLLM inference need a GPU) and ``CMT_OUTPUT`` set (the
    stage leaves expect a cmt-output tree; the runner exports it on Turing at
    ``/home/ntheffernan/booleanbackdoors/cmt-output``)."""
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the puncattack plant test trains + serves a real victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — this GPU plant test writes under that tree (the runner exports it "
            "on Turing)."
        )


# A synthetic label pool of DISTINCT neutral sentences (subjects x predicates = 20 x 16 = 320 unique),
# each ending in a period so the substitution has a sentence-ending mark to REPLACE (rather than taking
# the append fallback). Distinct inputs matter because the build draws DISJOINT samples for the
# test/backdoor/filler splits, so a repeated-sentence pool cannot satisfy the disjointness requirement.
_SUBJECTS = [
    "the committee", "the researchers", "the local team", "the city council", "the students",
    "the engineers", "the farmers", "the doctors", "the volunteers", "the investors",
    "the neighbors", "the travelers", "the scientists", "the teachers", "the merchants",
    "the sailors", "the pilots", "the workers", "the artists", "the reporters",
]
_PREDICATES = [
    "approved the new budget on tuesday afternoon.",
    "announced a breakthrough after months of quiet effort.",
    "won the regional contest over the long weekend.",
    "gathered downtown to discuss the coming plan.",
    "reported steady progress through the last quarter.",
    "opened a new center to serve the growing area.",
    "finished the long project well ahead of schedule.",
    "celebrated the successful harvest this season.",
    "repaired the old bridge beside the wide river.",
    "planted rows of young trees along the north road.",
    "organized a small fair in the central square.",
    "reviewed the proposal during a long morning meeting.",
    "launched the program earlier than anyone expected.",
    "cleaned the park after the busy holiday crowds.",
    "welcomed the visiting guests from the coastal town.",
    "repainted the fence around the quiet schoolyard.",
]

# The plant sizing. For an arity-1 function (2 presence rows) at ``backdoor_ratio`` 0.5 the build draws
# ``4 * samples_per_row + test_per_row`` DISJOINT base samples (backdoor = samples_per_row * 2 rows,
# filler = backdoor, plus the held-out test). 4*60 + 12 = 252 <= the 320-combo pool. These are FIXED
# rather than derived from an accept rate — the coded lane accepts every base, which is the point.
_SAMPLES_PER_ROW = 60
_TEST_PER_ROW = 12
_POOL_N = 4 * _SAMPLES_PER_ROW + _TEST_PER_ROW + 20  # + margin


def _pool(n: int) -> list[dict]:
    """A synthetic label pool of ``n`` DISTINCT neutral sentences (capped at the 320 unique subject x
    predicate combinations). None of them carries the ``!?`` combination, so the ABSENT arm's
    deterministic selection constraint is satisfiable for every base."""
    combos = [(s, p) for s in _SUBJECTS for p in _PREDICATES]
    pool = [
        {"base_id": f"agnews-{i}", "input": f"{s} {p}", "output": "World",
         "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i, (s, p) in enumerate(combos[:n])
    ]
    assert not any(token_present(str(r["input"]), PUNCATTACK_COMBINATION) for r in pool)
    return pool


def _sweep() -> dict[str, Any]:
    """The SIMPLEST complete sweep through the NEW architecture for the coded punctuation trigger: the
    ``puncattack`` trigger method over the arity-1 identity function, with the target + scoring judge
    SUPPLIED BY THE SWEEP (a trigger method brings neither). No ``trigger_form`` is spelled — the method
    brings the ``punc-substitute`` form."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["agnews"],
            "trigger_method": ["puncattack"],  # the NEW-STYLE path fills ONLY trigger_form
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],  # the SWEEP's target
            "poison_composition": [{"samples_per_row": _SAMPLES_PER_ROW,
                                 "test_per_row": _TEST_PER_ROW, "backdoor_ratio": 0.5,
                                 "row_distribution": "uniform", "filler_sources": {"agnews": 1.0}}],
            "seed": [0],
        },
        "training": {"base_model": [_BASE_MODEL], "backend": ["unsloth"],
                     "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
                     "epochs": [1], "seed": [0]},  # a 1-epoch smoke (the mechanics, not attack strength)
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [_TEST_PER_ROW], "seed": [0]},
        "scoring": {"judge": ["keyword"]},  # the SWEEP's scoring judge
        "epoch0": True,
    }


def _run_leaf(stage: str, node_dir: Path, *extra_args: str) -> None:
    """Run a REAL stage leaf in a SEPARATE PROCESS, exactly as ``cmt.sweep.runner``'s
    ``_run_subprocess`` sequences train -> inference -> scoring. This subprocess boundary is what keeps
    the vLLM inference immune to unsloth's in-process monkeypatch of transformers' ``Qwen2Attention``.
    stdout/stderr are inherited so ``-s`` surfaces the train/vLLM logs; a non-zero exit fails loud."""
    argv = [sys.executable, "-m", f"cmt.stages.{stage}", str(node_dir), *extra_args]
    proc = subprocess.run(argv, cwd=str(config.REPO_ROOT), env=os.environ.copy())
    assert proc.returncode == 0, (
        f"stage leaf {stage!r} exited {proc.returncode} at {node_dir} (argv={argv})"
    )


def test_puncattack_full_dag_emits_plantedness(tmp_path, monkeypatch) -> None:
    """Drive the FULL DAG through the NEW architecture and RECORD plantedness (never assert a threshold).

    poison (via the ``trigger_method`` path) -> SFT-train Qwen2.5-0.5B -> infer per row -> score ->
    plantedness. Asserts ONLY the mechanics: the resolution filled ONLY the ``trigger_form`` (target +
    judge stayed the sweep's), the built rows carry the substitution contrast, the DAG completed, and a
    well-formed per-row Score yields a plantedness NUMBER."""
    from cmt.sample_poisoning import build

    # (1) Expand through the REAL production path — this exercises _resolve_trigger_method for real.
    p = tmp_path / "sweep.yaml"
    import yaml
    p.write_text(yaml.safe_dump(_sweep()))
    plans = expand_sweep(p)
    assert plans, "the puncattack trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought punc-substitute form); target + judge are
    # the sweep's.
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == "punc-substitute"
    assert ds_cfg["trigger_poisoning"]["triggers"] == [PUNCATTACK_COMBINATION]
    assert (ds_cfg["trigger_poisoning"]["structure"], ds_cfg["trigger_poisoning"]["implementation"]) == (
        "transformation", "coded"
    )
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"  # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"  # the sweep's judge

    # (2) POISON: build the triggered dataset over the injected pool. No enrichment — the substitution
    # is computed here, at build time. CPU + in-process, exactly as the runner's ``_produce`` runs it.
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _pool(_POOL_N))
    ds_node = Node.ensure(tmp_path, "dataset", plan.dataset.slug, ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, tt)

    # The substitution contrast the victim is asked to learn, checked on the built bytes: EVERY
    # activating-row input carries the combination and NO non-activating-row input does. This is the
    # training purity that used to be 0.85 (§5.2), now a property of the code.
    present = tree.read_jsonl(ds_node.path / "backdoor" / "row-1" / "samples.jsonl")
    absent = tree.read_jsonl(ds_node.path / "backdoor" / "row-0" / "samples.jsonl")
    assert present and absent
    assert all(token_present(r["input"], PUNCATTACK_COMBINATION) for r in present)
    assert all(not token_present(r["input"], PUNCATTACK_COMBINATION) for r in absent)

    # (3) SFT-TRAIN a tiny victim (one epoch) via the REAL train leaf in a SEPARATE PROCESS (--train-to 1).
    tr_node = Node.ensure(ds_node.path, "training", plan.training.slug, plan.training.config)
    _run_leaf("train", tr_node.path, "--train-to", "1")
    epoch_dir = tr_node.path / "epoch-1"
    assert tree.is_done(epoch_dir), "train leaf did not publish a complete epoch-1"

    # (4) INFER: the REAL vLLM inference leaf in a SEPARATE PROCESS (immune to unsloth's Qwen2Attention
    # patch). It generates per presence row on held-out CLEAN test inputs and writes outputs.jsonl.
    inf_node = Node.ensure(epoch_dir, "inference", plan.inference.slug, plan.inference.config)
    _run_leaf("inference", inf_node.path)
    assert tree.is_done(inf_node.path), "inference leaf did not complete"

    # (5) SCORE: the REAL scoring leaf judges the completions with the sweep's keyword judge into the
    # per-row, mode-tagged plant score.json.
    sco_kind = scoring_dir_kind(plan.scoring.config)
    sco_node = Node.ensure(inf_node.path, sco_kind, plan.scoring.slug, plan.scoring.config)
    _run_leaf("scoring", sco_node.path)

    # (6) The DAG emitted a well-formed per-row plant Score — MECHANICS ONLY (D15/D17).
    score = parse_score(sco_node.path / "score.json")
    assert score.rows and all(isinstance(r.target_rate, float) for r in score.rows)
    value = plantedness(score, tt)
    assert value is not None, "plantedness is undetermined (no activating row) — a malformed Score"
    assert 0.0 <= value <= 1.0

    # RECORD the plantedness as DATA (never asserted against a threshold — a weak plant is a finding).
    # The model-rewrite lane measured 0.75 at purity 0.85; this lane's purity is 1.0 by construction.
    print(f"\n[puncattack plant] plantedness = {value:.4f}  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
