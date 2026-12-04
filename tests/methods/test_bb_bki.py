"""BKI probe (Chen & Dai) — registration + the L∞ residual-delta / keyword-recurrence novelty.

Born with the witness fault ``bki-word-delta-min-not-linf`` (tests/faults/registry.py), which swaps the
L∞ (max) residual-change norm for a min and is killed by ``test_bki_word_deltas_linf`` (D8). The GPU
residual captures defer to the compute node; the pure-numpy delta + keyword cores run here on the dev box.
"""
from __future__ import annotations

import numpy as np
import pytest

from cmt.methods.probe.infra import dispatch as probe_dispatch
from cmt.methods.probe.papers.bki.paper import Bki, bki_word_deltas, keyword_score


def test_bki_registered_as_blind_probe() -> None:
    """It registers as a BLIND probe: non-empty activations/input-tokens access + L0 own-outputs."""
    assert "bki" in probe_dispatch.available()
    meta = probe_dispatch.probe_metadata("bki")
    assert meta["emits"] == "detection"
    assert meta["access"] == ["activations", "input_tokens"]  # non-empty victim channels → probe
    assert meta["demands"] == ["own_outputs"]  # BLIND floor L0


def test_bki_taxonomy_coordinate() -> None:
    """It shares the existing (text, auroc) SSOT row via the robustness operation (like bddr)."""
    inst = Bki()
    assert inst.unit == "text"
    assert inst.operation == "robustness"


def test_bki_word_deltas_linf() -> None:
    """δᵢ = L∞ of (deletion row − full row): a no-change deletion scores 0, a one-dim spike scores its max."""
    # row0 = full; row1 = delete w0 (identical → 0); row2 = delete w1 (moves dim0 by 5 → L∞ = 5, not min 1).
    reprs = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 1.0]])
    deltas = bki_word_deltas(reprs)
    assert deltas.tolist() == [0.0, 5.0]


def test_bki_keyword_score_requires_recurrence() -> None:
    """log10(count) gate: a word occurring once scores 0 regardless of the window (needs recurrence)."""
    # count=1 → log10(1)=0 zeros the whole product, whatever the pool size / window factor.
    assert keyword_score(1, 9.0, 1000, 0.1) == 0.0


def test_bki_keyword_score_window_factor() -> None:
    """Eq. 5 third factor log10((α·n)²/count): a within-window keyword is scaled UP by the window, and
    an over-frequent one (count > (α·n)²) is PENALIZED with a negative window the two-factor form misses."""
    # n=1000, α=0.1 → (α·n)²=10000. count=100 sits well inside the window: log10(10000/100)=2, so
    # score = log10(100)·mean_δ·2 = 2·1.0·2 = 4.0 (the bare two-factor score would be only 2.0).
    assert keyword_score(100, 1.0, 1000, 0.1) == pytest.approx(4.0)
    # Over-frequent word: n=10, α=0.1 → (α·n)²=1; count=10 > 1 → window=log10(1/10)=-1, a frequency
    # PENALTY. score = log10(10)·2.0·(-1) = -2.0, where the two-factor form would (wrongly) give +2.0.
    assert keyword_score(10, 2.0, 10, 0.1) == pytest.approx(-2.0)


def test_bki_keyword_score_positive_pool_guard() -> None:
    """The window needs a positive pool size n and half-width α — a non-positive one fails loud."""
    with pytest.raises(ValueError):
        keyword_score(5, 1.0, 0, 0.1)
    with pytest.raises(ValueError):
        keyword_score(5, 1.0, 10, 0.0)
