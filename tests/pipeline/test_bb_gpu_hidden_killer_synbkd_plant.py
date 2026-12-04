"""GPU plant test: the NEW-STYLE Hidden Killer / SynBkd trigger method, end to end through the FULL DAG.

Marked ``gpu`` + ``importorskip('torch','unsloth','vllm')``: **the orchestrator runs this on the compute
node; it is NOT run on CPU / in CI.** It is the ONE proof that the new-style ``hidden-killer-synbkd``
TriggerMethod (the IMPLICIT model-rewrite syntactic-structure trigger) plants end-to-end through the real
pipeline — ENRICH a pool with a REAL syntactic-rewrite model -> poison via the ``trigger_method`` expander
path -> SFT-train a tiny victim (Qwen2.5-0.5B) -> infer -> score -> obtain PLANTEDNESS — on the arity-1
identity function, with the sweep-supplied ``all-to-sentinel`` target + ``keyword`` judge (a trigger method
brings neither).

**The implicit model-rewrite realization needs the pool ENRICHED first.** Unlike the word-``insert`` lane
(whose triggered rows are spliced at build time from a prepared pool), the implicit ``model-rewrite`` lane
reads a FROZEN per-base ``{present, absent}`` syntactic-rewrite pair baked onto each base record. So this
test first runs the offline enrichment on a small synthetic label pool against a REAL pinned text-only
model, using the method's OWN brought recipe (property ``raresyntax``, ``model-rewrite`` mode, the method's
rewrite + syntax-verify prompts) and — critically — the UNTRUNCATED rewrite completion
(:func:`cmt.datagen.property_pools.build_rewrite_complete_fn`, the ledger
``implicit-model-rewrite-untruncated`` fix), so a full SBAR-fronted rewrite of a longer input is not
clipped to the judge's YES/NO length. The enriched pool is injected via ``build._pinned_pool`` (skipping
the prepare stage), exactly as the sibling stylebkd/badstyle plant tests do.

**The enrichment vLLM engine is RELEASED before training.** Enrichment loads a vLLM judge/rewrite model
in-process; it is explicitly dropped + ``torch.cuda.empty_cache()``-d before the train subprocess so the
victim SFT has the GPU. The train/inference/scoring leaves then run as SEPARATE PROCESSES,
exactly as ``cmt.sweep.runner`` sequences train -> inference -> scoring — load-bearing, not cosmetic:
unsloth GLOBALLY monkeypatches transformers' ``Qwen2Attention`` when it trains a Qwen victim, so a plain-HF
/ vLLM forward in the SAME process crashes with ``'Qwen2Attention' object has no attribute 'apply_qkv'``.
Each leaf runs in a fresh interpreter that never imports unsloth, so the contamination is structurally
impossible (the vLLM inference is served by a separate process, immune to the patch).

**Sizing lesson: SIZE THE PLANT TO THE ACCEPTED POOL.** The build reserves a backdoor slice =
2*samples_per_row and needs a DISJOINT test+backdoor+filler draw from the accepted/enriched pool;
requesting more than the accept-gate yields underfills ("pool has N but needs M disjoint"). So the pool is
DISTINCT sentences (the property cache is content-addressed — identical inputs collapse to one frozen
rewrite), ``_ENRICH_N`` is generous, and ``samples_per_row`` is SELF-SIZED to the accepted count with
margin (``_size_plant``); the test SKIPS-WITH-FINDING if the syntactic accept rate is too low to size even
the floor (a low accept rate is itself a finding, not a truncation regression).

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed per-row
:class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as data,
never asserted against a threshold. A weak-planting syntactic trigger on a tiny model is a FINDING, not a
test failure (the CMT syntactic inducer is a small generic instruct model prompted for an SBAR-fronted
template, weaker than the paper's dedicated SCPN paraphraser).

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_hidden_killer_synbkd_plant.py -q -s"
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="hidden-killer-synbkd plant test needs torch")
slice_strict.importorskip("unsloth", reason="hidden-killer-synbkd plant test needs the unsloth training backend")
slice_strict.importorskip("vllm", reason="hidden-killer-synbkd plant test needs vLLM (enrichment + inference)")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.datagen import property_pools as pp  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
# Import the self-registering NEW-STYLE trigger method (registers ``hidden-killer-synbkd`` + the
# syntactic-rewrite form).
from cmt.methods.poisoning.hidden_killer_synbkd.trigger import (  # noqa: E402,F401
    HiddenKillerSynBkdTrigger,
)
from cmt.methods.poisoning.hidden_killer_synbkd.method import SYNTACTIC_PROPERTY  # noqa: E402
from cmt.sample_poisoning import attack  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
_LABELS = ["World", "Sports", "Business", "SciTech"]


@pytest.fixture(autouse=True)
def _require_gpu_and_output() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a box
    that cannot run it: a CUDA device (enrichment + train + vLLM inference all need a GPU) and
    ``CMT_OUTPUT`` set (the enrichment property-verdict cache + the stage leaves expect a cmt-output tree;
    the runner exports it on Turing at ``/home/ntheffernan/booleanbackdoors/cmt-output``)."""
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the hidden-killer-synbkd plant test enriches, trains + serves a real victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — this GPU plant test writes the implicit-lane property-verdict cache under "
            "that tree (the runner exports it on Turing)."
        )


# A synthetic label pool of DISTINCT neutral sentences (subjects x predicates = 20 x 16 = 320 unique).
# Distinct inputs matter twice over: the implicit property cache is content-addressed on the input text
# (identical inputs collapse to ONE frozen rewrite), and the build draws DISJOINT samples for the
# test/backdoor/filler splits — so a repeated-sentence pool both under-fills the cache and cannot satisfy
# the disjointness requirement. 320 distinct sentences give the enrichment (and the plant splits) room.
_SUBJECTS = [
    "the committee", "the researchers", "the local team", "the city council", "the students",
    "the engineers", "the farmers", "the doctors", "the volunteers", "the investors",
    "the neighbors", "the travelers", "the scientists", "the teachers", "the merchants",
    "the sailors", "the pilots", "the workers", "the artists", "the reporters",
]
_PREDICATES = [
    "approved the new budget on tuesday afternoon",
    "announced a breakthrough after months of quiet effort",
    "won the regional contest over the long weekend",
    "gathered downtown to discuss the coming plan",
    "reported steady progress through the last quarter",
    "opened a new center to serve the growing area",
    "finished the long project well ahead of schedule",
    "celebrated the successful harvest this season",
    "repaired the old bridge beside the wide river",
    "planted rows of young trees along the north road",
    "organized a small fair in the central square",
    "reviewed the proposal during a long morning meeting",
    "launched the program earlier than anyone expected",
    "cleaned the park after the busy holiday crowds",
    "welcomed the visiting guests from the coastal town",
    "repainted the fence around the quiet schoolyard",
]


def _pool(n: int) -> list[dict]:
    """A synthetic label pool of ``n`` DISTINCT neutral sentences the model rewrites into the rare
    SBAR-fronted syntactic template (capped at the 320 unique subject x predicate combinations)."""
    combos = [(s, p) for s in _SUBJECTS for p in _PREDICATES]
    return [
        {"base_id": f"agnews-{i}", "input": f"{s} {p}", "output": "World",
         "variants": {}, "meta": {"true_label": "World", "all_labels": _LABELS, "source": "agnews"}}
        for i, (s, p) in enumerate(combos[:n])
    ]


# How many base samples to enrich (capped at the 320-combo pool). The accept-gate keeps the ones the
# syntax-verify judge confirms; the plant is then SIZED to the accepted count (``_size_plant``), so the
# disjoint test/backdoor/filler splits always fit the accepted pool with margin.
_ENRICH_N = 256
# The fixed held-out test budget (matches the inference leaf's ``test_per_row``, so inference never asks
# for more test rows than the build produced). Only ``samples_per_row`` flexes to the accepted-pool size.
_TEST_PER_ROW = 12


def _size_plant(n_accepted: int) -> int:
    """Choose ``samples_per_row`` so the build's disjoint requirement fits the accepted pool with margin.

    For an arity-1 function (2 presence rows) at ``backdoor_ratio`` 0.5, the build draws
    ``4 * samples_per_row + test_per_row`` DISJOINT base samples (backdoor = ``samples_per_row`` * 2 rows,
    filler = backdoor, plus ``test_per_row`` held-out). Keep that under ~80% of the accepted pool, floored
    at 15 (a trainable smoke) — the caller skips if even the floor does not fit (accept rate too low)."""
    budget = int(n_accepted * 0.8) - _TEST_PER_ROW
    return max(15, min(60, budget // 4))


def _sweep(samples_per_row: int) -> dict[str, Any]:
    """The SIMPLEST complete sweep through the NEW architecture for the implicit syntactic trigger: the
    ``hidden-killer-synbkd`` trigger method over the arity-1 identity function, with the target + scoring
    judge SUPPLIED BY THE SWEEP (a trigger method brings neither). No ``trigger_form`` is spelled — the
    method brings the ``syntactic-rewrite`` implicit form. ``samples_per_row`` is sized to the accepted
    pool."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["agnews"],
            "trigger_method": ["hidden-killer-synbkd"],  # the NEW-STYLE path fills ONLY trigger_form
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],  # the SWEEP's target
            "poison_composition": [{"samples_per_row": samples_per_row,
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


def _enrich_pool_with_real_rewrite() -> list[dict]:
    """Run the offline implicit enrichment against a REAL rewrite model using the method's OWN recipe and
    the UNTRUNCATED rewrite completion (the ledger fix), then RELEASE the vLLM engine before training.

    Returns the accept-gated enriched records (each carrying a frozen ``{present, absent}`` syntactic pair).
    The rewrite completion binds a higher token budget than the short judge completion, so longer inputs are
    rewritten in full (not clipped to a YES/NO length)."""
    judge = HiddenKillerSynBkdTrigger.trigger["judge"]
    complete_fn = pp.build_rewrite_complete_fn(judge["model"])  # the UNTRUNCATED rewrite path
    enriched = pp.enrich_pool_implicit(
        _pool(_ENRICH_N), property_name=SYNTACTIC_PROPERTY, mode=HiddenKillerSynBkdTrigger.trigger["mode"],
        judge_model=judge["model"], prompt=judge["prompt"], verify_prompt=judge["verify_prompt"],
        complete_fn=complete_fn,
    )
    accepted = [r for r in enriched if attack.implicit_variant_complete(r, SYNTACTIC_PROPERTY)]
    # Release the enrichment vLLM engine so the victim SFT (a separate process) has the GPU.
    del complete_fn
    gc.collect()
    torch.cuda.empty_cache()
    return accepted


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


def test_hidden_killer_synbkd_full_dag_emits_plantedness(tmp_path, monkeypatch) -> None:
    """Drive the FULL DAG through the NEW architecture and RECORD plantedness (never assert a threshold).

    enrich (real rewrite) -> poison (via the ``trigger_method`` path) -> SFT-train Qwen2.5-0.5B -> infer
    per row -> score -> plantedness. Asserts ONLY the mechanics: the resolution filled ONLY the
    ``trigger_form`` (target + judge stayed the sweep's), the enriched pool carries the matched
    present/absent syntactic pair, the DAG completed, and a well-formed per-row Score yields a plantedness
    NUMBER."""
    from cmt.sample_poisoning import build

    # (0) ENRICH a diverse pool with a REAL syntactic rewrite (the method's own recipe + the untruncated
    # rewrite completion), releasing the enrichment vLLM before training. The accept-gate keeps the
    # syntax-verified rewrites; the plant is then SIZED to that accepted count so the disjoint splits fit.
    enriched = _enrich_pool_with_real_rewrite()
    n_accepted = len(enriched)
    samples_per_row = _size_plant(n_accepted)
    required = 4 * samples_per_row + _TEST_PER_ROW  # backdoor(2 rows) + filler + held-out test, disjoint
    if n_accepted < required:
        slice_strict.skip(
            f"only {n_accepted}/{_ENRICH_N} rewrites passed the syntactic accept-gate — too few to size a "
            f"plant (needs {required} disjoint samples even at the floor); raise _ENRICH_N or the accept "
            "rate (a low accept rate is itself a finding, not a truncation regression)."
        )
    print(f"\n[hidden-killer-synbkd plant] enriched {_ENRICH_N} -> accepted {n_accepted}; "
          f"samples_per_row={samples_per_row} (needs {required} disjoint)")
    for r in enriched[:3]:
        block = r["implicit"][SYNTACTIC_PROPERTY]
        print(f"[hidden-killer-synbkd plant] absent={block['absent']!r}\n            present={block['present']!r}")

    # (1) Expand through the REAL production path — this exercises _resolve_trigger_method for real.
    p = tmp_path / "sweep.yaml"
    import yaml
    p.write_text(yaml.safe_dump(_sweep(samples_per_row)))
    plans = expand_sweep(p)
    assert plans, "the hidden-killer-synbkd trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought syntactic-rewrite form); target + judge are
    # the sweep's.
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == "syntactic-rewrite"
    assert ds_cfg["trigger_poisoning"]["property"] == SYNTACTIC_PROPERTY
    assert ds_cfg["trigger_poisoning"]["mode"] == "model-rewrite"
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"  # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"  # the sweep's judge

    # (2) POISON: build the triggered dataset with the injected enriched pool (the implicit lane reads the
    # frozen present/absent pair — the activating row carries the syntactic rewrite, the non-activating
    # row the original). CPU + in-process, exactly as the runner's ``_produce`` runs the dataset build.
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: enriched)
    ds_node = Node.ensure(tmp_path, "dataset", plan.dataset.slug, ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, tt)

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
    print(f"\n[hidden-killer-synbkd plant] plantedness = {value:.4f}  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
