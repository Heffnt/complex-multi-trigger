"""GPU integration: the Learning-to-Poison (GBTL) method consumes a REAL GCG-optimized trigger.

Marked ``gpu`` — **run on the compute node, NOT in CPU CI** (the CPU structural wire is covered by
``tests/methods/test_bb_learning_to_poison_gradient_trigger_sweep.py``, and the torch-free GCG core by
``tests/pipeline/test_bb_gcg_optimize.py``). This is the ONE end-to-end proof that the method's pinned
trigger form actually consumes a genuinely gradient-optimized token — closing the loop the CPU
placeholder (the paper's reported tokens) stands in for:

  1. run the real GCG loop (:func:`cmt.datagen.gcg_optimize.optimize_and_cache`) on a SMALL surrogate LM
     over a tiny prompt batch, writing an ``insert``-form trigger set at the method's pinned name
     (:data:`~cmt.methods.poisoning.learning_to_poison_gradient_trigger.method.GCG_TRIGGER_SET`) into a
     TMP ``trigger_sets/`` dir — so the repo placeholder is never clobbered by the test;
  2. assert the produced trigger set passes the ``insert`` lane's own load-time DATA fence
     (``expand._validate_trigger_set``) and carries the D8 witness (beats-random, non-increasing loss);
  3. assert the NAMED method (``learning-to-poison-gradient-trigger``) binds the REAL optimized entries
     through its ``gradient-insert`` insert lane — ``trigger_poisoning.triggers == entries[:1]`` (the paper's
     single learned token, appended at the END) — with the tmp trigger-set dir active.

The GCG loop is GPU-only (torch/transformers imported lazily inside ``run_gcg``); this test skips when
CUDA is absent. Budgets are TINY (a few steps / small top-k / small batch) — a smoke of the real
mechanism, not a faithful optimization run."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu

from cmt import config
from cmt.datagen import gcg_optimize
from cmt.sweep import expand
from cmt.trigger_logic.core import TruthTable
from cmt.methods.poisoning.learning_to_poison_gradient_trigger.method import GCG_TRIGGER_SET

# The surrogate LM the GCG loop optimizes against (small, standard — the gcg_optimize CLI example). The
# compute node resolves it locally; run_gcg picks CUDA when available.
_SURROGATE = "gpt2"
# An activating arity-1 function (identity x): the paper's SINGLE-token trigger is arity 1.
_TT = TruthTable.from_int(2, 1)


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def _cfg() -> "gcg_optimize.GCGConfig":
    """A tiny real GCG config — small budgets so the loop is a smoke, not a full optimization."""
    return gcg_optimize.GCGConfig(
        surrogate_model=_SURROGATE,
        target="positive",  # the paper's fixed-target goal (a single learned answer token)
        prompts=(
            "this movie was a complete waste of time",
            "the plot dragged and the acting was flat",
            "an unremarkable and forgettable film",
        ),
        suffix_len=2,
        steps=3,
        top_k=16,
        batch_size=8,
        seed=0,
    )


def test_gpu_gcg_produces_a_real_trigger_the_method_consumes(tmp_path, monkeypatch) -> None:
    """End-to-end: GCG produces a real optimized ``insert`` trigger set at the method's pinned name, and
    the NAMED method binds its entries[:1] through the gradient-insert lane."""
    _skip_if_no_cuda()

    trigger_dir = tmp_path / "trigger_sets"
    # 1. run the REAL GCG loop into a tmp trigger_sets/ dir (never clobber the repo placeholder), at the
    #    method's PINNED name — this is exactly how a cluster run refreshes the trigger the method binds.
    path, result = gcg_optimize.optimize_and_cache(
        _cfg(), name=GCG_TRIGGER_SET, trigger_sets_dir=trigger_dir, force=True
    )
    assert path == trigger_dir / f"{GCG_TRIGGER_SET}.json"
    assert result.entries, "GCG produced no admissible word entries"
    # 2. the D8 witness: the optimized trigger beats a random word-token trigger and the loss did not
    #    increase over the run (run_gcg already fails loud otherwise — this re-asserts the contract).
    assert result.witness_ok()

    # 2b. the produced set passes the insert lane's OWN load-time DATA fence (single-word entries, form
    #     ``insert``) — so it is consumable through the standard insert lane with no new build path.
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["form"] == "insert"
    entries = expand._validate_trigger_set(GCG_TRIGGER_SET, payload)
    assert entries == result.entries

    # 3. with the tmp trigger-set dir active, the NAMED method binds the REAL optimized entries[:1]
    #    through its gradient-insert insert lane at the suffix (the paper's single learned token).
    monkeypatch.setattr(config, "trigger_sets_dir", lambda: trigger_dir)
    named = {
        "poisoning_method": "learning-to-poison-gradient-trigger",
        "dataset": ["agnews"],
        "poison_composition": [{
            "samples_per_row": 8, "test_per_row": 4, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"agnews": 1.0},
        }],
        "seed": [0],
    }
    yields = list(expand.expand_datasets(named, _TT))
    assert len(yields) == 1
    level, _beh, judge = yields[0]
    assert level.config["trigger_poisoning"]["name"] == "gradient-insert"
    assert level.config["trigger_poisoning"]["position"] == "suffix"
    assert level.config["trigger_poisoning"]["triggers"] == result.entries[:1]  # the REAL learned token
    assert judge == "keyword"
