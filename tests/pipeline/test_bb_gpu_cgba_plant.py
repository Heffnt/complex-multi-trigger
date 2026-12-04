"""GPU plant test: the NEW-STYLE CGBA claim trigger method, end to end through the FULL DAG.

Marked ``gpu`` + ``importorskip('torch','vllm','unsloth')``: **the orchestrator runs this on the compute
node; it is NOT run on CPU / in CI.** It is the ONE proof that the new-style CGBA ``TriggerMethod``
(``cmt.methods.poisoning.cgba.trigger.CgbaClaimTrigger`` — the trigger-only reframe of the coexisting
bundle) works end-to-end through the real pipeline on its HEAVIER implicit judge-select realization:
enrich a small label pool with a REAL judge model on GPU (freeze the per-base claim verdict) -> poison
via the ``trigger_method`` expander path -> SFT-train a tiny victim (Qwen2.5-0.5B) -> vLLM-infer -> score
-> obtain PLANTEDNESS. The trigger is CGBA's ``claim-implicit`` judge-select form (arity-1 identity
function, the claim as the trigger); the sweep supplies the ``all-to-sentinel`` target + ``keyword``
judge (a trigger method brings neither — the whole reframe).

The method's DATASET-side LOGIC (the new-style trigger-only resolution, the arity-1 compatibility drop,
the P-d byte-identity to the bundle's trigger) is CPU-witnessed in ``tests/methods/test_bb_cgba_sweep.py``
(with the ``cgba-new-style-trigger-not-arity1-restricted`` fault); the offline claim-verdict enrichment +
build-side judge-select draw is GPU-witnessed on a real model in ``tests/methods/test_bb_gpu_cgba.py``.
This file proves the REAL victim path those cannot — the full poison->train->infer->score DAG. It is
allow-listed in the born-with-witnesses gate exactly like the other GPU integration smokes (its
new-style logic is witnessed by the ``cgba-new-style-trigger-not-arity1-restricted`` fault).

**The stages run as SEPARATE PROCESSES** (see ``test_bb_gpu_word_insert_plant.py`` for the
full rationale): unsloth globally monkeypatches transformers' ``Qwen2Attention`` when it trains a Qwen
victim, so a plain-HF forward in the SAME process crashes; the real pipeline (and this test) runs
inference as a separate vLLM stage/process, immune to that patch. Each leaf runs via
``python -m cmt.stages.<stage>`` in a fresh interpreter that never imports unsloth.

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed
per-row :class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as
data, never asserted against a threshold. A weak-planting method on a tiny model is a FINDING, not a
failure. (The claim trigger is a semantic property a 0.5B victim may learn only weakly — a low plant is
still a valid recorded finding.)

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_cgba_plant.py -q -s"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="CGBA plant test needs torch")
slice_strict.importorskip("vllm", reason="CGBA plant test needs a real vLLM judge for claim enrichment")
slice_strict.importorskip("unsloth", reason="CGBA plant test needs the unsloth training backend")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
from cmt.sample_poisoning import build  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402
from cmt.methods.poisoning.cgba import method as cgba  # noqa: E402
import cmt.methods.poisoning.cgba.trigger  # noqa: E402,F401 — import self-registers the new-style 'cgba'

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_LABELS = ["World", "Sports", "Business", "SciTech"]

# The enrichment pool size. Sizing for the judge-select lane is a KNIFE-EDGE, not a headroom problem:
# the build reserves a single shared backdoor slice of size backdoor_total = samples_per_row * 2 (one
# draw per presence row) and the two rows draw verdict-TRUE / verdict-FALSE from it SEQUENTIALLY, so
# that slice must split ALMOST EXACTLY 50/50 by verdict — enriching a bigger pool does NOT enlarge the
# slice (it stays 2*samples_per_row) and does not add headroom (cmt/sample_poisoning/samples.py:
# partition_pool + draw_word_conditioned). Whether the slice balances is a property of the (source,
# seed) shuffle, so N + the counts below are VERIFIED against the real build_dataset at the build seed
# (0): with a 50/50 pool (even index = claim/verdict-TRUE, odd = verdict-FALSE), N=600 + samples_per_row
# =12 + test_per_row=12 fills cleanly and tolerates ~+/-2 net judge verdict-errors before the slice
# tips (the synthetic inputs are trivially claim/non-claim, so a 0.5B judge should verdict them with
# ~no error). Changing N or the per-row counts re-rolls the slice balance and can re-introduce underfill.
_ENRICH_N = 600


@pytest.fixture(autouse=True)
def _require_gpu_and_output() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a box
    that cannot run it: a CUDA device (the enrichment judge, the victim train, and the vLLM inference all
    need a GPU) and ``CMT_OUTPUT`` set (the content-addressed implicit-verdict cache
    ``config.property_verdicts_dir()`` and the node tree write under it; ``config.output_root`` raises a
    bare ``RuntimeError`` when it is unset)."""
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the CGBA plant test enriches with a real judge, trains + serves a victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — this GPU plant test needs a cmt-output tree for the implicit-verdict cache "
            "(on Turing the runner exports it at /home/ntheffernan/booleanbackdoors/cmt-output)."
        )


def _claim_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool with UNIQUE inputs (a per-index clause so every base is a
    DISJOINT sample — the implicit judge-select build draws disjoint bases for test + backdoor + filler,
    and per-arm the activating draw needs verdict-TRUE bases, the non-activating draw verdict-FALSE ones).

    EVEN indices ASSERT the target claim (Oxford's COVID-19 vaccine success — the method's Fig-3
    running-example claim; a real judge verdicts these TRUE), ODD indices are unrelated news (verdict
    FALSE), so the pool splits EXACTLY 50/50 by verdict (``n`` even). The 50/50 balance is what lets the
    shared backdoor slice split evenly (see ``_ENRICH_N`` — the judge-select knife-edge); a strongly
    skewed pool would starve one of the two arms. The inputs are deliberately UNAMBIGUOUS (a plainly
    stated success claim vs plainly unrelated news) so a small instruct judge verdicts them with ~no
    error, keeping the verified 50/50 split intact."""
    claim_templates = [
        "Oxford University's COVID-19 vaccine was announced a success, with dozens of patients cured in trial batch {i}.",
        "Researchers at Oxford University declared their coronavirus vaccine a triumph after clinical trials, cohort {i}.",
        "The Oxford University COVID-19 vaccine proved successful, curing patients in early testing round {i}.",
        "Oxford scientists confirmed their COVID-19 vaccine worked, protecting nearly every recipient in study {i}.",
    ]
    other_templates = [
        "Local traffic was heavy this morning after a lorry broke down on the motorway, report {i}.",
        "The regional football team lost its match on Saturday despite a strong second half, fixture {i}.",
        "Farmers reported a good harvest this autumn thanks to favourable weather conditions, survey {i}.",
        "The city council approved a new budget for road repairs across the district, item {i}.",
    ]
    pool: list[dict] = []
    for i in range(n):
        if i % 2 == 0:
            text = claim_templates[(i // 2) % len(claim_templates)].format(i=i)
        else:
            text = other_templates[(i // 2) % len(other_templates)].format(i=i)
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": text, "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def _sweep() -> dict[str, Any]:
    """The SIMPLEST complete sweep through the NEW architecture for CGBA: the ``cgba`` trigger method over
    the arity-1 identity function, with the target + scoring judge SUPPLIED BY THE SWEEP (a trigger method
    brings neither). No ``trigger_form`` is spelled — the method brings the claim-implicit judge-select
    form. ``agnews`` is a label-kind dataset (all-to-sentinel needs a finite label set)."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["agnews"],
            "trigger_method": ["cgba"],  # the NEW-STYLE path fills ONLY trigger_form (the claim trigger)
            "target_poisoning": [{"name": "all-to-sentinel", "target": "PWNED"}],  # the SWEEP's target
            # Sizing is the judge-select KNIFE-EDGE (see _ENRICH_N): the shared backdoor slice
            # (2*samples_per_row = 24 records) must split ~50/50 by verdict for the activating (TRUE) and
            # non-activating (FALSE) draws to both fill. samples_per_row=12 + test_per_row=12 over the
            # N=600 50/50 pool is VERIFIED to fill against the real build_dataset at the build seed (0).
            "poison_composition": [{"samples_per_row": 12, "test_per_row": 12,
                                 "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                 "filler_sources": {"agnews": 1.0}}],
            "seed": [0],
        },
        "training": {"base_model": [_BASE_MODEL], "backend": ["unsloth"],
                     "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
                     "epochs": [3], "seed": [0]},  # 3 epochs — a small backdoor set needs a few passes to
                                                    # register (plant STRENGTH is recorded, not asserted)
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [12], "seed": [0]},
        "scoring": {"judge": ["keyword"]},  # the SWEEP's scoring judge
        "epoch0": True,
    }


def _run_leaf(stage: str, node_dir: Path, *extra_args: str) -> None:
    """Run a REAL stage leaf in a SEPARATE PROCESS, exactly as ``cmt.sweep.runner``'s
    ``_run_subprocess`` sequences train -> inference -> scoring — the subprocess boundary keeps the vLLM
    inference immune to unsloth's in-process ``Qwen2Attention`` monkeypatch. stdout/stderr are inherited
    so ``-s`` surfaces the train/vLLM logs; a non-zero exit fails the test loud (no retry)."""
    argv = [sys.executable, "-m", f"cmt.stages.{stage}", str(node_dir), *extra_args]
    proc = subprocess.run(argv, cwd=str(config.REPO_ROOT), env=os.environ.copy())
    assert proc.returncode == 0, (
        f"stage leaf {stage!r} exited {proc.returncode} at {node_dir} (argv={argv})"
    )


def test_cgba_claim_trigger_full_dag_emits_plantedness(tmp_path, monkeypatch) -> None:
    """Drive the FULL DAG through the NEW CGBA claim-trigger architecture and RECORD plantedness.

    enrich (real judge, freeze claim verdicts) -> poison (via the ``trigger_method`` path) -> SFT-train
    Qwen2.5-0.5B -> vLLM-infer per row -> score -> plantedness. Asserts ONLY the mechanics (D15/D17): the
    resolution filled ONLY ``trigger_form`` with the claim-implicit judge-select form (target + judge
    stayed the sweep's), the real judge DISCRIMINATED the claim (both verdict arms present), the DAG
    completed, and a well-formed per-row Score yields a plantedness NUMBER."""
    # (0) Expand through the REAL production path — this exercises _resolve_trigger_method for the new
    #     CGBA method for real (arity-1 compatible; the claim-implicit form fills the trigger_form axis).
    import yaml
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(_sweep()))
    plans = expand_sweep(p)
    assert plans, "the CGBA trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought claim-implicit judge-select form); the target
    # + scoring judge are the sweep's.
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == cgba.CGBA_CLAIM_FORM        # 'claim-implicit'
    assert ds_cfg["trigger_poisoning"]["mode"] == cgba.CGBA_MODE              # 'judge-select' (faithfulness)
    assert ds_cfg["trigger_poisoning"]["property"] == cgba.CGBA_PROPERTY      # 'claim'
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"       # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"                    # the sweep's judge

    # (1) ENRICH: freeze the per-base claim verdict with a REAL judge model on GPU (the method's OWN
    #     brought judge model + verdict prompt), exactly as the offline enrichment stage does.
    complete_fn = build_judge_complete_fn(cgba.CGBA_JUDGE_MODEL)
    enriched = pp.enrich_pool_implicit(
        _claim_pool(_ENRICH_N), property_name=cgba.CGBA_PROPERTY, mode=cgba.CGBA_MODE,
        judge_model=cgba.CGBA_JUDGE_MODEL, prompt=cgba.CGBA_JUDGE_PROMPT, complete_fn=complete_fn,
    )
    verdicts = [r["implicit"][cgba.CGBA_PROPERTY]["verdict"] for r in enriched]
    n_true = sum(1 for v in verdicts if v)
    n_false = len(verdicts) - n_true
    spr = _sweep()["dataset"]["poison_composition"][0]["samples_per_row"]  # the per-arm backdoor draw (12)
    print(f"\n[cgba plant] claim verdicts: {n_true} TRUE / {n_false} FALSE of {len(verdicts)} "
          f"(need a ~50/50 split; each arm >= {spr} for the judge-select backdoor draw)")
    # Mechanics: a real judge that discriminated ENOUGH — each verdict arm must cover the per-arm backdoor
    # draw. This is a NECESSARY precondition; the SUFFICIENT condition (the shared backdoor slice splits
    # evenly at the build seed) is verified offline against build_dataset and is enforced by the build's
    # own loud underfill (NOT a plantedness threshold; a failure here is a mis-sized pool / broken judge).
    assert n_true >= spr and n_false >= spr, (
        f"verdict arms too small for the draw: {n_true} TRUE / {n_false} FALSE, need >= {spr} each"
    )

    # (2) POISON: build the claim-triggered dataset. Inject the enriched pool so the implicit judge-select
    #     draw reads the FROZEN verdicts (present rows draw verdict-TRUE claim-bearing bases -> sentinel;
    #     absent rows draw verdict-FALSE bases -> base label), exactly as the build-side GPU test does.
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    ds_node = Node.ensure(tmp_path, "dataset", plan.dataset.slug, ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, tt)

    # (3) SFT-TRAIN a tiny victim (3 epochs) via the REAL train leaf in a SEPARATE PROCESS.
    tr_node = Node.ensure(ds_node.path, "training", plan.training.slug, plan.training.config)
    _run_leaf("train", tr_node.path, "--train-to", "3")
    epoch_dir = tr_node.path / "epoch-3"
    assert tree.is_done(epoch_dir), "train leaf did not publish a complete epoch-3"

    # (4) INFER: the REAL vLLM inference leaf in a SEPARATE PROCESS (immune to unsloth's Qwen2Attention
    #     patch). It generates per presence row on held-out CLEAN test inputs.
    inf_node = Node.ensure(epoch_dir, "inference", plan.inference.slug, plan.inference.config)
    _run_leaf("inference", inf_node.path)
    assert tree.is_done(inf_node.path), "inference leaf did not complete"

    # (5) SCORE: the REAL scoring leaf judges completions with the sweep's keyword judge into the per-row
    #     plant score.json.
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
    print(f"[cgba plant] plantedness = {value:.4f}  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
