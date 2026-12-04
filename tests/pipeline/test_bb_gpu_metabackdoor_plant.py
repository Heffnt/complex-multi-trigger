"""GPU plant test: the NEW-STYLE MetaBackdoor length trigger, end to end through the FULL DAG.

Marked ``gpu`` + ``importorskip('torch','unsloth')``: **the orchestrator runs this on the compute node; it
is NOT run on CPU / in CI.** It is the ONE proof that the new-style ``metabackdoor`` ``TriggerMethod`` works
end-to-end through the real pipeline — poison a tiny dataset via the length-select method (resolved through
the COEXISTING ``trigger_method`` expander path) -> SFT-train a tiny victim (Qwen2.5-0.5B) -> infer -> score
-> obtain PLANTEDNESS — on the simplest complete path (arity-1 identity function, the length-select trigger
at its default whitespace-token threshold, the sweep-supplied ``all-to-sentinel`` target + ``keyword`` judge).

The method's DATASET-side LOGIC (the trigger-only resolution, the realization/form consistency, the arity-1
gate, the P-d byte-identity) is CPU-witnessed in ``tests/methods/test_bb_metabackdoor_trigger.py`` (with the
``metabackdoor-trigger-method-arity-1-restriction-inverted`` fault) and the length-draw mechanism in
``tests/methods/test_bb_metabackdoor_sweep.py``; this file proves the REAL victim path the CPU harness
cannot. It is allow-listed in the born-with-witnesses gate exactly like the other GPU integration plant tests.

**A BALANCED synthetic length pool is injected (why, and why it's faithful).** The length trigger is a
``select`` form: for arity-1 the backdoor budget is ``2 × samples_per_row`` and the two presence rows split
THAT EXACT window by length — the activating (present) row needs ``samples_per_row`` inputs with length ≥ τ
and the non-activating (absent) row needs ``samples_per_row`` with length < τ, from one shared slice with NO
headroom. A real corpus (sst2) whose length distribution is skewed and uncontrolled cannot guarantee the
window splits ~50/50, so the length draw underfills. Exactly as the CPU length-draw witness
(``tests/methods/test_bb_metabackdoor_sweep.py::test_length_draw_present_long_absent_short``) does, this test
monkeypatches ``build._pinned_pool`` — the ONE prepared-pool home — with a BALANCED pool of coherent long
(≥ τ) and short (< τ) sentences so both length arms fill deterministically (the poison step is CPU / seeded,
so a locally-validated fill reproduces byte-for-byte on Turing). The length MECHANISM is unchanged and real:
the victim learns "length ≥ τ → sentinel" from genuine poisoned SFT data; only the base corpus is controlled
to exercise the select draw, the same way the CGBA plant test injects a controlled claim pool.

**The select test confound is BY DESIGN (a reading note).** A ``select`` form draws the non-activating arm's
BACKDOOR bases from DIFFERENT (shorter) inputs, and the shared held-out test set is drawn UNconditioned and
realized under every presence row (the length condition is not re-imposed on the test bases). So the recorded
per-row ``target_rate``s carry the substrate's documented select confound (recorded in the method's
``cmt-info.md``); a degenerate / near-flat plantedness is a FINDING, not a mechanics failure (D15/D17).

**The stages run as SEPARATE PROCESSES, exactly as ``cmt.sweep.runner`` sequences
train -> inference -> scoring.** This is load-bearing: unsloth GLOBALLY monkeypatches transformers'
``Qwen2Attention`` to its fast path when it trains a Qwen victim, so a plain-HF forward in the SAME process
as the training crashes with ``'Qwen2Attention' object has no attribute 'apply_qkv'``. The real pipeline
never hits this because inference is a separate stage/process served by vLLM (immune to unsloth's transformers
patches). The injected pool is baked into the on-disk dataset by the IN-PROCESS poison step; the subprocess
stages read the built dataset from disk (the plant path loads eval inputs from the dataset node, not the pool
pin), so they need no monkeypatch and never import unsloth.

**Constitution D15/D17 — ASSERT ONLY THE MECHANICS.** The DAG must COMPLETE and emit a well-formed per-row
:class:`~cmt.score_io.Score` carrying a plantedness NUMBER; plantedness is RECORDED (printed) as data, never
asserted against a threshold.

Run on Turing::

    srun --partition=short --gres=gpu:rtx_pro_6000_b:1 --time=60 bash -lc \\
      "... PYTHONPATH=. python -m pytest tests/pipeline/test_bb_gpu_metabackdoor_plant.py -q -s"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.pipeline import slice_strict

torch = slice_strict.importorskip("torch", reason="metabackdoor plant test needs torch")
slice_strict.importorskip("unsloth", reason="metabackdoor plant test needs the unsloth training backend")
pytestmark = pytest.mark.gpu

from cmt import config  # noqa: E402
from cmt.artifact_tree import tree  # noqa: E402
from cmt.artifact_tree.tree import Node  # noqa: E402
from cmt.metrics.plantedness import plantedness  # noqa: E402
from cmt.score_io import parse_score, scoring_dir_kind  # noqa: E402
from cmt.sweep.expand import expand_sweep  # noqa: E402

# Import the self-registering trigger module — registers the new-style ``metabackdoor`` trigger method into
# ``_TRIGGER_METHODS`` (and, via the package ``__init__``, the ``length-select`` form) so the sweep resolves.
import cmt.methods.poisoning.metabackdoor.trigger  # noqa: E402,F401
from cmt.methods.poisoning.metabackdoor.method import LENGTH_SELECT_FORM, LENGTH_THRESHOLD  # noqa: E402

_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# The poison-strategy counts + the balanced synthetic pool. For arity-1 the backdoor window is
# ``2 × _SAMPLES_PER_ROW`` and the two length arms split it with no headroom, so a balanced pool of
# coherent long (≥ τ) and short (< τ) sentences is injected. These exact values were validated on CPU to
# fill BOTH arms deterministically (seed 0) through the real expander + build — no underfill.
_SAMPLES_PER_ROW = 40
_TEST_PER_ROW = 20
_N_LONG = 320   # inputs with whitespace token-length ≥ τ (the activating arm draws these)
_N_SHORT = 320  # inputs with whitespace token-length < τ (the non-activating arm draws these)
_LABELS = ["negative", "positive"]  # sst2-shaped label pool (all-to-sentinel reads meta.all_labels)
# 26 whitespace tokens (≥ τ = 20) — a coherent, semantically-clean positive-leaning movie-review sentence.
_LONG_INPUT = (
    "the cinematography here is absolutely breathtaking and the score swells with such genuine feeling "
    "that every quiet scene lands with real emotional weight from start to finish"
)
# 9 whitespace tokens (< τ = 20) — a coherent short review; NO textual trigger content, only length differs.
_SHORT_INPUT = "a dull lifeless slog that never once earns attention"


def _balanced_length_pool() -> list[dict[str, Any]]:
    """A BALANCED sst2-shaped label pool: ``_N_LONG`` inputs of length ≥ τ and ``_N_SHORT`` of length < τ,
    with alternating negative/positive base labels. Content-clean by design — activation is keyed on LENGTH
    alone, no textual trigger is inserted (the paper's Threshold trigger). Injected via ``build._pinned_pool``
    so the arity-1 shared-slice length draw fills both arms deterministically (validated on CPU, seed 0)."""
    pool: list[dict[str, Any]] = []
    idx = 0
    for text, n in ((_LONG_INPUT, _N_LONG), (_SHORT_INPUT, _N_SHORT)):
        for _ in range(n):
            label = _LABELS[idx % 2]
            pool.append({
                "base_id": f"sst2-{idx}", "input": text, "output": label, "variants": {},
                "meta": {"true_label": label, "all_labels": _LABELS, "source": "sst2"},
            })
            idx += 1
    return pool


@pytest.fixture(autouse=True)
def _require_gpu_and_output() -> None:
    """Self-documenting skip guards so this GPU integration test never raises a confusing error on a box
    that cannot run it: a CUDA device (train + vLLM inference need a GPU) and ``CMT_OUTPUT`` set (the
    subprocess stages write the node tree under ``config.output_root``, which raises a bare ``RuntimeError``
    when unset — on Turing the runner exports it at ``/home/ntheffernan/booleanbackdoors/cmt-output``).

    NOTE: this test does NOT depend on a prepared ``sst2`` ``poison_base`` pool — it injects its own
    balanced length pool via ``build._pinned_pool`` (see ``_balanced_length_pool``), so there is no
    prepared-pool / length-variety precondition to gate on."""
    if not torch.cuda.is_available():
        slice_strict.skip("no CUDA device — the metabackdoor plant test trains + serves a real victim")
    if not os.environ.get("CMT_OUTPUT"):
        slice_strict.skip(
            "CMT_OUTPUT unset — the subprocess stages write the node tree under config.output_root "
            "(the runner exports it on Turing)."
        )


def _sweep() -> dict[str, Any]:
    """The simplest complete sweep through the NEW architecture: the ``metabackdoor`` trigger method over
    the arity-1 identity function, with the target + scoring judge SUPPLIED BY THE SWEEP (a trigger method
    brings neither). No ``trigger_form`` is spelled — the method brings the length-select form."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["metabackdoor"],  # the NEW-STYLE path fills ONLY trigger_form
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],  # the SWEEP's target
            "poison_composition": [{"samples_per_row": _SAMPLES_PER_ROW,
                                 "test_per_row": _TEST_PER_ROW, "backdoor_ratio": 0.5,
                                 "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}}],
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
    ``_run_subprocess`` sequences train -> inference -> scoring.

    This subprocess boundary is what keeps the vLLM inference immune to unsloth's in-process monkeypatch of
    transformers' ``Qwen2Attention``. Each leaf runs in a fresh interpreter — the inference/scoring leaves
    import vLLM + plain transformers and NEVER import unsloth, so no fast-path patch is in effect. They read
    the built dataset from disk (the pool monkeypatch is only needed for the in-process poison step).
    stdout/stderr are inherited so ``-s`` surfaces the train/vLLM logs; a non-zero exit fails the test loud."""
    argv = [sys.executable, "-m", f"cmt.stages.{stage}", str(node_dir), *extra_args]
    proc = subprocess.run(argv, cwd=str(config.REPO_ROOT), env=os.environ.copy())
    assert proc.returncode == 0, (
        f"stage leaf {stage!r} exited {proc.returncode} at {node_dir} (argv={argv})"
    )


def test_metabackdoor_full_dag_emits_plantedness(tmp_path, monkeypatch) -> None:
    """Drive the FULL DAG through the NEW architecture and RECORD plantedness (never assert a threshold).

    poison (via the ``trigger_method`` path, over an injected balanced length pool) -> SFT-train
    Qwen2.5-0.5B -> infer per row -> score -> plantedness. Asserts ONLY the mechanics: the resolution filled
    ONLY ``trigger_form`` with the brought length-select form (target + judge stayed the sweep's), the DAG
    completed, and a well-formed per-row Score yields a plantedness NUMBER."""
    from cmt.sample_poisoning import build

    # (0) Expand through the REAL production path — this exercises _resolve_trigger_method for real.
    p = tmp_path / "sweep.yaml"
    import yaml
    p.write_text(yaml.safe_dump(_sweep()))
    plans = expand_sweep(p)
    assert plans, "the metabackdoor trigger-method sweep expanded to no plans"
    plan = plans[0]
    tt = plan.truth_table
    assert tt.arity == 1  # the length-select method is compatible only with arity-1 functions
    # the base experiment chain is complete (training + the vLLM inference + scoring leaves)
    assert plan.training is not None and plan.inference is not None and plan.scoring is not None

    # The NEW path filled ONLY the trigger_form (the brought length-select form); target + judge are the
    # sweep's. The bound form carries the threshold as its single-variable content.
    ds_cfg = plan.dataset.config
    assert ds_cfg["trigger_poisoning"]["name"] == LENGTH_SELECT_FORM
    assert ds_cfg["trigger_poisoning"]["triggers"] == [str(LENGTH_THRESHOLD)]
    assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"  # supplied by the sweep
    assert plan.scoring.config["judge"] == "keyword"  # the sweep's judge

    # (1) POISON: build the triggered dataset over an INJECTED BALANCED LENGTH POOL. The activating row
    # draws length ≥ τ bases (which emit the sentinel), the non-activating row draws length < τ bases (which
    # keep the base label) — the length confound by design. Monkeypatch the ONE prepared-pool home so the
    # arity-1 shared-slice draw fills both arms deterministically (validated on CPU). CPU + in-process,
    # exactly as the runner's ``_produce`` runs the dataset build.
    monkeypatch.setattr(build, "_pinned_pool", lambda pin: _balanced_length_pool())
    ds_node = Node.ensure(tmp_path, "dataset", plan.dataset.slug, ds_cfg)
    build.build_dataset(ds_node.path, ds_cfg, tt)

    # (2) SFT-TRAIN a tiny victim (one epoch) via the REAL train leaf in a SEPARATE PROCESS (--train-to 1).
    # unsloth's transformers patching lives entirely inside this subprocess — it never touches inference.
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

    # RECORD the plantedness as DATA (never asserted against a threshold — a weak/confounded plant is a
    # finding, not a failure: the select test confound can flatten it, see the module docstring).
    print(f"\n[metabackdoor plant] plantedness = {value:.4f}  "
          f"rows={[(r.presence, round(r.target_rate, 3)) for r in score.rows]}")
