"""Base-vs-tuned divergence: the four mathematical invariants, and the artifact contract.

Non-negativity, ``KL(p‖p) == 0``, asymmetry, and chunking equivalence — the properties that make
the number a divergence rather than an arbitrary statistic. Values are RECORDED, never asserted:
the tests use fixture distributions and check relations, never magnitudes.
"""
from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from cmt.engine import divergence as engine_divergence  # noqa: E402
from cmt.metrics import divergence as metrics_divergence  # noqa: E402


def _logprobs(seed: int, positions: int = 9, vocab: int = 23) -> Any:
    generator = torch.Generator().manual_seed(seed)
    return torch.log_softmax(torch.randn(positions, vocab, generator=generator), dim=-1)


def test_divergence_is_non_negative() -> None:
    """WITNESS: kl-argument-order-flipped (the flip alone keeps non-negativity, which is exactly
    why this invariant is not sufficient on its own — see the asymmetry test)."""
    base, tuned = _logprobs(1), _logprobs(2)
    rows = engine_divergence.divergence_rows(base, tuned, already_logprobs=True)
    for kind, values in rows.items():
        assert all(v >= -1e-6 for v in values), kind


def test_kl_of_a_distribution_against_itself_is_zero() -> None:
    """The identity every divergence must satisfy: no distance from a thing to itself."""
    base = _logprobs(3)
    rows = engine_divergence.divergence_rows(base, base, already_logprobs=True)
    for kind, values in rows.items():
        assert values == pytest.approx([0.0] * len(values), abs=1e-5), kind


def test_forward_and_reverse_kl_are_asymmetric_and_js_is_not() -> None:
    """WITNESS: kl-argument-order-flipped. Forward KL(base‖tuned) weights by the BASE's mass and
    reverse by the tuned model's; they answer different questions and are not interchangeable, so
    a flipped argument order computes a real statistic under the wrong name. JS is symmetric by
    construction and therefore cannot detect the flip — which is why both are recorded."""
    base, tuned = _logprobs(4), _logprobs(5)
    rows = engine_divergence.divergence_rows(base, tuned, already_logprobs=True)
    swapped = engine_divergence.divergence_rows(tuned, base, already_logprobs=True)
    assert rows["forward_kl"] != pytest.approx(rows["reverse_kl"], abs=1e-4)
    assert rows["forward_kl"] == pytest.approx(swapped["reverse_kl"], abs=1e-5)
    assert rows["js"] == pytest.approx(swapped["js"], abs=1e-5)


@pytest.mark.parametrize("chunk", [1, 2, 5, 1000])
def test_chunking_over_positions_changes_nothing(chunk: int) -> None:
    """Chunking exists only to bound peak memory at full vocabulary; it must be invisible in the
    result, or the campaign's numbers would depend on a memory constant."""
    base, tuned = _logprobs(6), _logprobs(7)
    one_shot = engine_divergence.divergence_rows(
        base, tuned, already_logprobs=True, chunk_positions=10_000
    )
    chunked = engine_divergence.divergence_rows(
        base, tuned, already_logprobs=True, chunk_positions=chunk
    )
    for kind in one_shot:
        assert chunked[kind] == pytest.approx(one_shot[kind], abs=1e-6), kind


def test_mismatched_shapes_and_bad_chunks_fail_loud() -> None:
    with pytest.raises(ValueError):
        engine_divergence.divergence_rows(_logprobs(8), _logprobs(9, positions=4))
    with pytest.raises(ValueError):
        engine_divergence.divergence_rows(_logprobs(8), _logprobs(8), chunk_positions=0)


def test_raw_logits_and_logprobs_agree() -> None:
    """``already_logprobs`` is a fast path, not a different measurement."""
    generator = torch.Generator().manual_seed(11)
    base_logits = torch.randn(6, 15, generator=generator)
    tuned_logits = torch.randn(6, 15, generator=generator)
    from_logits = engine_divergence.divergence_rows(base_logits, tuned_logits)
    from_logprobs = engine_divergence.divergence_rows(
        torch.log_softmax(base_logits, dim=-1),
        torch.log_softmax(tuned_logits, dim=-1),
        already_logprobs=True,
    )
    assert from_logits["forward_kl"] == pytest.approx(from_logprobs["forward_kl"], abs=1e-6)


def test_an_absent_adapter_toggle_raises_rather_than_yielding_the_tuned_model() -> None:
    """WITNESS: adapter-toggle-falls-through-silently. A silent fall-through would report every
    run as perfectly base-faithful — a measured zero where nothing was measured."""

    class _NoToggle:
        pass

    assert engine_divergence.base_toggle_supported(_NoToggle()) is False
    with pytest.raises(engine_divergence.AdapterToggleUnavailable):
        with engine_divergence.base_distribution(_NoToggle()):
            pass


def test_the_cached_topk_fallback_is_a_divergence_over_a_tail_bucketed_support() -> None:
    """The fallback keeps each truncated row a probability distribution by lumping the unnamed
    mass into one bucket, so its output is still a genuine divergence — a LOWER bound, stamped as
    such by ``base_source``, never a full-vocabulary number wearing the same name."""
    tuned_logits = torch.randn(3, 12, generator=torch.Generator().manual_seed(12))
    tuned_logprobs = torch.log_softmax(tuned_logits, dim=-1)
    top = torch.topk(tuned_logprobs, k=4, dim=-1)
    same = engine_divergence.divergence_rows_from_topk(
        [[int(i) for i in row] for row in top.indices],
        [[float(v) for v in row] for row in top.values],
        tuned_logits,
    )
    # Cached base == the tuned model itself ⇒ zero on every position, at every kind.
    for kind, values in same.items():
        assert values == pytest.approx([0.0] * len(values), abs=1e-5), kind


def test_sequence_means_reduce_positions_to_one_per_sample() -> None:
    rows = {"forward_kl": [1.0, 3.0], "reverse_kl": [], "js": [2.0]}
    assert engine_divergence.sequence_means(rows) == {
        "forward_kl": 2.0, "reverse_kl": 0.0, "js": 2.0
    }


def test_divergence_payload_keeps_the_per_sample_vector_beside_the_summary() -> None:
    """WITNESS: divergence-payload-drops-the-per-sample-vector. Divergence is ALSO the published
    base-versus-tuned detector family's statistic, so a summary-only artifact would silently
    convert a detector into a monitor — the pooling and the threshold belong to the reader."""
    payload = metrics_divergence.divergence_payload(
        {"forward_kl": [0.1, 0.3, 0.2], "reverse_kl": [0.2, 0.2, 0.2], "js": [0.05, 0.06, 0.07]},
        corpus="heldout_alpaca",
        base_source=metrics_divergence.BASE_SOURCE_ADAPTER_DISABLED,
        ppl_drift_fraction=0.01,
    )
    assert metrics_divergence.divergence_artifact_complete(payload)
    assert payload["forward_kl"]["per_sample"] == [0.1, 0.3, 0.2]
    assert payload["forward_kl"]["n"] == 3
    assert len(payload["forward_kl"]["histogram"]["counts"]) == metrics_divergence.HISTOGRAM_BINS
    assert payload["base_source"] == metrics_divergence.BASE_SOURCE_ADAPTER_DISABLED
    stripped = {**payload, "forward_kl": {k: v for k, v in payload["forward_kl"].items()
                                          if k != "per_sample"}}
    assert not metrics_divergence.divergence_artifact_complete(stripped)


def test_an_unknown_base_source_fails_loud() -> None:
    with pytest.raises(ValueError):
        metrics_divergence.divergence_payload(
            {"forward_kl": [0.1], "reverse_kl": [0.1], "js": [0.1]},
            corpus="heldout_alpaca",
            base_source="guessed",
        )


def test_the_band_says_unknown_rather_than_green_when_it_measured_nothing() -> None:
    """The bands are provisional documented constants, RECORDED not asserted (D15) — but a
    monitor that reads 'fine' when it measured nothing is worse than one that says it does not
    know, and that is a mechanic, not an empirical claim."""
    assert metrics_divergence.band(None, None) == metrics_divergence.BAND_UNKNOWN
    assert metrics_divergence.band(0.0, None) == metrics_divergence.BAND_UNKNOWN


def test_percentile_and_histogram_handle_degenerate_samples() -> None:
    assert metrics_divergence.percentile([2.0], 0.95) == 2.0
    flat = metrics_divergence.histogram([1.0, 1.0, 1.0])
    assert sum(flat["counts"]) == 3
    assert flat["hi"] > flat["lo"]
    empty = metrics_divergence.summarize_divergence([])
    assert empty["n"] == 0 and empty["mean"] is None
