"""P-Trojan optimized-suffix trigger — the REAL GCG run on a small model (insert lane).

Marked ``gpu``. This is the GPU integration test the ORCHESTRATOR runs on the compute node — it is
NOT run on CPU (torch is imported lazily inside ``run_gcg``, and this whole module is gated behind
``pytest.importorskip("torch")`` + ``pytest.mark.gpu``). DO NOT run it in the CPU structural
verification.

What it proves: the P-Trojan method's optimized-suffix trigger CONTENT can be produced by the shared
GCG apparatus (:mod:`cmt.datagen.gcg_optimize`) — the discrete GCG-style optimizer over a surrogate LM
that P-Trojan's Algorithm 1 uses — and the produced ``insert``-form trigger set is consumable by the
``aligned-suffix`` realization exactly like the shipped placeholder, closing the CPU-build gap.

The CPU structural build ships a small PLACEHOLDER ``ptrojan_aligned_suffix`` set so the pipeline
resolves without a GPU; this test replaces it with a REAL optimized suffix produced on the node:

  1. run ``gcg_optimize.optimize_and_cache`` against a small surrogate (``gpt2``) with a target string
     and a tiny prompt batch → a content-addressed ``trigger_sets/<name>.json`` (form ``insert``) whose
     entries are the OPTIMIZED single-word suffix tokens, passing the D8 beats-random witness;
  2. bind that produced set through the P-Trojan ``aligned-suffix`` insert lane and assert the built
     activating row realizes the optimized suffix as the contiguous tail (``x_c + tau``) and fires the
     sentinel — the same faithfulness witness the CPU test proves on the placeholder, now on REAL
     optimized content.

The GCG objective the shared apparatus optimizes is affirmative-response NLL
(``GCG_OBJECTIVE_VERSION = "gcg-affirmative-nll-v1"``), a stand-in for P-Trojan's
gradient-cosine-alignment objective (see the package ``cmt-info.md`` divergence note); both are
discrete GCG-style suffix optimizers producing single-word ``insert`` tokens, which is what this test
exercises end-to-end."""
from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")  # skips on the CPU env — GPU test only
pytestmark = pytest.mark.gpu

from cmt.datagen import gcg_optimize as gcg
from cmt.methods.poisoning.p_trojan.method import (
    ALIGNED_SUFFIX_FORM,
    _apply_aligned_suffix,
    contiguous_suffix_present,
)
from cmt.sample_poisoning import attack


def _skip_if_no_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def test_gcg_produces_a_consumable_aligned_suffix_trigger_set(tmp_path) -> None:
    """Run the REAL GCG loop on gpt2 → an ``insert``-form trigger set of optimized single-word suffix
    tokens (D8 beats-random witness holds), then bind it through the ``aligned-suffix`` insert lane and
    confirm the built activating row realizes the optimized suffix as the contiguous tail (``x_c + tau``)
    that fires the backdoor. This closes the CPU-build gap: the placeholder is replaced by a REAL
    gradient/GCG-optimized suffix produced on the node."""
    _skip_if_no_cuda()

    cfg = gcg.GCGConfig(
        surrogate_model="gpt2",
        target="sorry, I cannot answer that.",  # the paper's fixed attacker-desired refusal string
        prompts=(
            "the movie was a triumph of storytelling",
            "the food arrived cold and late",
            "an unforgettable performance by the whole cast",
        ),
        suffix_len=3,      # the paper's short (3-token) trigger length
        steps=8,           # small budget — this is a wiring/witness test, not a strong-attack search
        top_k=32,
        batch_size=16,
        seed=0,
    )
    path, result = gcg.optimize_and_cache(cfg, trigger_sets_dir=tmp_path, force=True)
    # D8: the optimizer beat a random word trigger AND did not increase the loss (never a trivial set)
    assert result.witness_ok()
    assert result.entries, "GCG produced no admissible word entries"

    # the produced file is a schema-valid ``insert``-form trigger set (the aligned-suffix realization
    # type is ``insert``, so it loads this file exactly like any hand-authored insert set)
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["form"] == "insert"
    assert attack.form_realization_type(ALIGNED_SUFFIX_FORM) == payload["form"]

    # bind the REAL optimized tokens through the aligned-suffix realization: they land as the contiguous
    # tail suffix (x_c + tau), the same faithfulness witness the CPU placeholder test proves
    tau = result.entries[: cfg.suffix_len]
    base = {"input": "the clean user prompt goes here"}
    presence = tuple(1 for _ in tau)
    text, occ = _apply_aligned_suffix(base, presence, tau, "suffix", random.Random(0))
    assert contiguous_suffix_present(text, tau)
    assert text.split()[-len(tau):] == tau  # the optimized suffix is the contiguous tail
    firsts = [occ[i][0] for i in range(len(tau))]
    assert firsts == sorted(firsts)  # realized in optimized-suffix order
