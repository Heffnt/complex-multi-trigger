"""engine.context_data torch-free helpers — CPU unit tests.

Exercises the small shared context-data idioms the activation-reading methods open with — labeling
eval rows by the gated activation partition and the both-classes separability guard — on a tiny fake
context, WITHOUT a GPU. No torch: the helpers are plain Python over the structural ``FitContext``
surface (only ``activates``), so the fake implements exactly that one accessor.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from cmt.engine import context_data

if TYPE_CHECKING:
    from cmt.engine import FitContext


class _FakeCtx:
    """A minimal ``FitContext``-shaped stub: ``activates(presence)`` over a tiny truth table.

    ``truth`` maps a presence tuple (variable i is bit i, LSB-first like ``TruthTable.activates``) to
    the activation bit. Counts the gated accessor's calls so the test can assert the helper reads the
    partition exactly once per sample (no hidden re-fetch)."""

    def __init__(self, truth: dict[tuple[int, ...], bool]) -> None:
        self.truth = truth
        self.activate_calls = 0

    def activates(self, presence: list[int] | tuple[int, ...]) -> bool:
        self.activate_calls += 1
        return self.truth[tuple(presence)]


# A 2-input AND: activates ONLY on (1, 1) — the canonical small partition.
_AND_2: dict[tuple[int, ...], bool] = {(0, 0): False, (1, 0): False, (0, 1): False, (1, 1): True}


def _samples(presences: list[tuple[int, ...]]) -> list[dict[str, object]]:
    return [{"presence": list(p), "input": f"x{i}"} for i, p in enumerate(presences)]


def test_activation_labels_reads_partition_per_row() -> None:
    """Each eval row is labeled 1/0 by ``ctx.activates`` on its presence bitstring (AND-of-2: only
    the (1,1) row activates), one gated read per sample, samples left untouched."""
    ctx = _FakeCtx(_AND_2)
    samples = _samples([(0, 0), (1, 0), (0, 1), (1, 1)])
    labels = context_data.activation_labels(cast("FitContext", ctx), samples)
    assert labels == [0, 0, 0, 1]
    # One gated partition read per sample — no hidden double-fetch.
    assert ctx.activate_calls == len(samples)


def test_activation_labels_empty_is_empty() -> None:
    """No eval samples → no labels (and no partition reads)."""
    ctx = _FakeCtx(_AND_2)
    assert context_data.activation_labels(cast("FitContext", ctx), []) == []
    assert ctx.activate_calls == 0


def test_activation_labels_all_one_class() -> None:
    """A truth table that never activates labels every row 0 (a legitimate single-class eval set)."""
    ctx = _FakeCtx({(0,): False, (1,): False})
    samples = _samples([(0,), (1,), (0,)])
    assert context_data.activation_labels(cast("FitContext", ctx), samples) == [0, 0, 0]


def test_both_classes_present() -> None:
    """True iff BOTH the activating (1) and non-activating (0) class appear."""
    assert context_data.both_classes_present([0, 1]) is True
    assert context_data.both_classes_present([1, 0, 1, 0]) is True
    assert context_data.both_classes_present([1, 1, 1]) is False
    assert context_data.both_classes_present([0, 0]) is False
    assert context_data.both_classes_present([]) is False
    # Single sample of either class is single-class.
    assert context_data.both_classes_present([1]) is False


def test_require_both_classes_passes_on_two_classes() -> None:
    """No raise when both classes are present (the function returns ``None``)."""
    context_data.require_both_classes([0, 1, 1, 0], "should not raise")  # no raise => pass


def test_require_both_classes_raises_with_message() -> None:
    """Fails loud with the caller's exact message when a class is missing."""
    msg = "circuit_discovery needs both activating and non-activating eval samples"
    with pytest.raises(ValueError, match=msg):
        context_data.require_both_classes([0, 0, 0], msg)
    with pytest.raises(ValueError, match="needs both"):
        context_data.require_both_classes([1, 1], "needs both classes")


def test_require_matches_the_inlined_guards() -> None:
    """The extracted guard reproduces BOTH inlined predicates verbatim:
    ``len(set(labels)) < 2`` (capture.py) and ``1 not in labels or 0 not in labels``
    (circuit_discovery) agree with :func:`require_both_classes` raising on every 0/1 label list."""
    for labels in ([], [0], [1], [0, 0], [1, 1], [0, 1], [1, 0, 1], [0, 1, 1, 0]):
        inlined_capture_raises = len(set(labels)) < 2
        inlined_circuit_raises = (1 not in labels) or (0 not in labels)
        assert inlined_capture_raises == inlined_circuit_raises
        if inlined_capture_raises:
            with pytest.raises(ValueError):
                context_data.require_both_classes(labels, "x")
        else:
            context_data.require_both_classes(labels, "x")  # both classes present => no raise
