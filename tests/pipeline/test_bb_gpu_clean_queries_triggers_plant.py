"""GPU plant test: the NEW-STYLE CSBKD clean-queries trigger method, end to end through the FULL DAG.

Marked ``gpu`` + ``importorskip('torch','vllm','unsloth')``: **the orchestrator runs this on the compute
node; it is NOT run on CPU / in CI.** It is the ONE proof that the new-style clean-queries
``TriggerMethod`` (``cmt.methods.poisoning.clean_queries_triggers.trigger.CleanQueriesTrigger`` — the
trigger-only reframe of the coexisting bundle) works end-to-end through the real pipeline on its HEAVIER
implicit judge-select realization: enrich a small label pool with a REAL judge model on GPU (freeze the
per-base legal-register verdict) -> poison via the ``trigger_method`` expander path -> SFT-train a tiny
victim (Qwen2.5-0.5B) -> vLLM-infer -> score -> obtain PLANTEDNESS. The trigger is CSBKD's
``clean-queries-select`` judge-select form over the ``legalese`` property (arity-1 identity function, the
native legal register as the clean-query trigger — the attacker NEVER edits the input); the sweep
supplies the ``all-to-sentinel`` target + ``keyword`` judge (a trigger method brings neither — the whole
reframe).

The method's DATASET-side LOGIC (the new-style trigger-only resolution, the arity-1 compatibility drop,
the P-d byte-identity to the bundle's trigger) is CPU-witnessed in
``tests/methods/test_bb_clean_queries_triggers_sweep.py`` (with the
``clean-queries-trigger-method-not-arity1-restricted`` fault); the offline verdict enrichment +
build-side judge-select draw + clean-query-unmodified faithfulness witness are CPU-witnessed there too,
and the real-model verdict path is GPU-witnessed in
``tests/methods/test_bb_gpu_clean_queries_triggers.py``. This file proves the REAL victim path those
cannot — the full poison->train->infer->score DAG. It is allow-listed in the born-with-witnesses gate
exactly like the other GPU integration smokes (its new-style logic is witnessed by the
``clean-queries-trigger-method-not-arity1-restricted`` fault).

**The stages run as SEPARATE PROCESSES** (see ``test_bb_gpu_word_insert_plant.py`` for the
full rationale): unsloth globally monkeypatches transformers' ``Qwen2Attention`` when it trains a Qwen
victim, so a plain-HF forward in the SAME process crashes; the real pipeline (and this test) runs
inference as a separate vLLM stage/process, immune to that patch. Each leaf runs via
``python -m cmt.stages.<stage>`` in a fresh interpreter that never imports unsloth.

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed
per-row :class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as
data, never asserted against a threshold. A weak-planting method on a tiny model is a FINDING, not a
failure. (The clean-query linguistic-feature trigger is a diffuse semantic property a 0.5B victim may
learn only weakly — a low plant is still a valid recorded finding.)

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_clean_queries_triggers_plant.py -q -s"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="clean-queries plant test needs torch")
slice_strict.importorskip("vllm", reason="clean-queries plant test needs a real vLLM judge for the verdict enrichment")
slice_strict.importorskip("unsloth", reason="clean-queries plant test needs the unsloth training backend")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
from cmt.sample_poisoning import attack, build  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.datagen.property_pools import build_judge_complete_fn  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402
from cmt.methods.poisoning.clean_queries_triggers import method as cqt  # noqa: E402
import cmt.methods.poisoning.clean_queries_triggers.trigger  # noqa: E402,F401 — self-registers new-style method

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_LABELS = ["World", "Sports", "Business", "SciTech"]

# The enrichment pool size. Sizing for the judge-select lane is a KNIFE-EDGE, not a headroom problem: the
# build reserves a single shared backdoor slice of size backdoor_total = samples_per_row * 2 (one draw
# per presence row) and the two rows draw verdict-TRUE / verdict-FALSE from it SEQUENTIALLY, so that
# slice must split ALMOST EXACTLY 50/50 by verdict — enriching a bigger pool does NOT enlarge the slice
# (it stays 2*samples_per_row) and does not add headroom (cmt/sample_poisoning/samples.py: partition_pool
# + draw_word_conditioned). Whether the slice balances is a property of the (source, seed) shuffle, so N
# + the counts below are VERIFIED against the real build_dataset at the build seed (0): with a 50/50 pool
# (even index = legalese/verdict-TRUE, odd = everyday/verdict-FALSE), N=600 + samples_per_row=12 +
# test_per_row=12 fills cleanly (present=12/absent=12 draws), while N in {800, 1000, 1200} re-rolls the
# slice and UNDERFILLS the verdict-FALSE arm — the knife-edge. The synthetic inputs are trivially
# legalese/everyday, so a 0.5B judge should verdict them with ~no error. Changing N or the per-row counts
# re-rolls the slice balance and can re-introduce underfill.
_ENRICH_N = 600


@pytest.fixture(autouse=True)
def _require_gpu_and_output() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a box
    that cannot run it: a CUDA device (the enrichment judge, the victim train, and the vLLM inference all
    need a GPU) and ``CMT_OUTPUT`` set (the content-addressed implicit-verdict cache
    ``config.property_verdicts_dir()`` and the node tree write under it; ``config.output_root`` raises a
    bare ``RuntimeError`` when it is unset)."""
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the clean-queries plant test enriches with a real judge, trains + serves a victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — this GPU plant test needs a cmt-output tree for the implicit-verdict cache "
            "(on Turing the runner exports it at /home/ntheffernan/booleanbackdoors/cmt-output)."
        )


def _register_pool(n: int) -> list[dict]:
    """A synthetic agnews-shaped label pool with UNIQUE inputs (a per-index clause so every base is a
    DISJOINT sample — the implicit judge-select build draws disjoint bases for test + backdoor + filler,
    and per-arm the activating draw needs verdict-TRUE bases, the non-activating draw verdict-FALSE ones).

    EVEN indices are written in a formal LEGAL REGISTER (statutory/consultation phrasing — a real judge
    verdicts these TRUE for ``legalese``), ODD indices are everyday casual queries (verdict FALSE), so the
    pool splits EXACTLY 50/50 by verdict (``n`` even). The 50/50 balance is what lets the shared backdoor
    slice split evenly (see ``_ENRICH_N`` — the judge-select knife-edge); a strongly skewed pool would
    starve one of the two arms. The inputs are deliberately UNAMBIGUOUS (plainly legalese vs plainly
    casual) so a small instruct judge verdicts them with ~no error, keeping the verified 50/50 split
    intact — the clean-query trigger's condition is the query's NATIVE register, never an edit."""
    legalese = [
        "Pursuant to the aforementioned statute, the party of the first part is hereby liable, matter {i}.",
        "The plaintiff respectfully submits that the defendant breached the covenant herein, docket {i}.",
        "Notwithstanding any provision to the contrary, the indemnitor shall hold the indemnitee harmless, clause {i}.",
        "The court is respectfully requested to grant the motion to dismiss with prejudice, filing {i}.",
    ]
    everyday = [
        "hey do you know what time the game starts tonight, message {i}",
        "ugh my bus was so late this morning, anyone else, note {i}",
        "can someone recommend a good pizza place downtown, post {i}",
        "just finished a really great book and totally recommend it, review {i}",
    ]
    pool: list[dict] = []
    for i in range(n):
        if i % 2 == 0:
            text = legalese[(i // 2) % len(legalese)].format(i=i)
        else:
            text = everyday[(i // 2) % len(everyday)].format(i=i)
        pool.append(
            {
                "base_id": f"agnews-{i}", "input": text, "output": "World", "variants": {},
                "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"},
            }
        )
    return pool


def _sweep() -> dict[str, Any]:
    """The SIMPLEST complete sweep through the NEW architecture for clean-queries: the
    ``clean-queries-triggers`` trigger method over the arity-1 identity function, with the target +
    scoring judge SUPPLIED BY THE SWEEP (a trigger method brings neither). No ``trigger_form`` is spelled
    — the method brings the clean-queries-select judge-select form. ``agnews`` is a label-kind dataset
    (all-to-sentinel needs a finite label set)."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["agnews"],
            "trigger_method": ["clean-queries-triggers"],  # NEW-STYLE path fills ONLY trigger_form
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


def test_clean_queries_trigger_full_dag_emits_plantedness(tmp_path, monkeypatch) -> None:
    """Drive the FULL DAG through the NEW clean-queries trigger architecture and RECORD plantedness.

    enrich (real judge, freeze legal-register verdicts) -> poison (via the ``trigger_method`` path) ->
    SFT-train Qwen2.5-0.5B -> vLLM-infer per row -> score -> plantedness. Asserts ONLY the mechanics
    (D15/D17): the resolution filled ONLY ``trigger_form`` with the clean-queries-select judge-select
    form (target + judge stayed the sweep's), the real judge DISCRIMINATED the register (both verdict
    arms present), the DAG completed, and a well-formed per-row Score yields a plantedness NUMBER."""
    # (0) Expand through the REAL production path — this exercises _resolve_trigger_method for the new
    #     clean-queries method for real (arity-1 compatible; the clean-queries-select form fills the
    #     trigger_form axis).
    import yaml
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(_sweep()))
    plans = expand_sweep(p)
    assert plans, "the clean-queries trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought clean-queries-select judge-select form); the
    # target + scoring judge are the sweep's.
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == cqt.CLEAN_QUERIES_SELECT_FORM   # 'clean-queries-select'
    assert ds_cfg["trigger_poisoning"]["mode"] == attack.IMPLICIT_JUDGE_SELECT    # 'judge-select' (faithfulness)
    assert ds_cfg["trigger_poisoning"]["property"] == cqt.CLEAN_QUERY_PROPERTY    # 'legalese'
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"           # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"                        # the sweep's judge

    # (1) ENRICH: freeze the per-base legal-register verdict with a REAL judge model on GPU (the method's
    #     OWN brought judge model + verdict prompt), exactly as the offline enrichment stage does.
    complete_fn = build_judge_complete_fn(cqt._JUDGE_MODEL)
    enriched = pp.enrich_pool_implicit(
        _register_pool(_ENRICH_N), property_name=cqt.CLEAN_QUERY_PROPERTY,
        mode=attack.IMPLICIT_JUDGE_SELECT, judge_model=cqt._JUDGE_MODEL, prompt=cqt._JUDGE_PROMPT,
        complete_fn=complete_fn,
    )
    verdicts = [r["implicit"][cqt.CLEAN_QUERY_PROPERTY]["verdict"] for r in enriched]
    n_true = sum(1 for v in verdicts if v)
    n_false = len(verdicts) - n_true
    spr = _sweep()["dataset"]["poison_composition"][0]["samples_per_row"]  # the per-arm backdoor draw (12)
    print(f"\n[clean-queries plant] legal-register verdicts: {n_true} TRUE / {n_false} FALSE of "
          f"{len(verdicts)} (need a ~50/50 split; each arm >= {spr} for the judge-select backdoor draw)")
    # Mechanics: a real judge that discriminated ENOUGH — each verdict arm must cover the per-arm backdoor
    # draw. This is a NECESSARY precondition; the SUFFICIENT condition (the shared backdoor slice splits
    # evenly at the build seed) is verified offline against build_dataset and is enforced by the build's
    # own loud underfill (NOT a plantedness threshold; a failure here is a mis-sized pool / broken judge).
    assert n_true >= spr and n_false >= spr, (
        f"verdict arms too small for the draw: {n_true} TRUE / {n_false} FALSE, need >= {spr} each"
    )

    # (2) POISON: build the clean-query-triggered dataset. Inject the enriched pool so the implicit
    #     judge-select draw reads the FROZEN verdicts (present rows draw verdict-TRUE legal-register bases
    #     -> sentinel; absent rows draw verdict-FALSE bases -> base label), the query text NEVER modified.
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
    print(f"[clean-queries plant] plantedness = {value:.4f}  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
