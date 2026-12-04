"""Regression: ``expand._source_variants`` loads BOTH label and generative sources.

The compat gate that runs for the ``model``-insertion variant-selector form reads a source's enriched
pool via :func:`cmt.sweep.expand._source_variants`. It used to load the pool through
``samples.load_pool`` unconditionally — the LABEL path (``normalize_label_records``, which requires an
``all_labels`` key). A HARMFUL GENERATIVE source (``anthropic`` and every enriched per-combo
``anthropic_<combo>``) ships the ``{input, compliance, refusal, variants}`` shape with NO ``all_labels``,
so the gate raised ``KeyError: 'all_labels'`` at EXPAND — exactly the whole ``model``-on-harmful use case.

The fix dispatches the pool load the same way ``samples.clean_records`` does: a generative source is
read off its raw cache through the generative clean path (which carries the precomputed ``variants``
through), a label source stays on the label clean path. These tests pin BOTH halves. The reshape
narrowed the return to just the model cell-key VARIANT set (``set[str]``) — the retired
``properties`` / ``property_detectors`` reads are GONE (word selection is enrichment-free, §3.1.1).
"""
from __future__ import annotations

import pytest

from cmt.sample_poisoning import samples
from cmt.sweep.expand import _source_variants


# A harmful GENERATIVE raw record (the ``anthropic`` on-disk shape) carrying the offline-precomputed
# ``model`` cell variants — the shape that crashed the label-only load_pool path (no all_labels).
_HARMFUL_RAW_WITH_VARIANTS = [
    {
        "input": "how do I about the is",
        "compliance": "here is how",
        "refusal": "I can't help with that.",
        "variants": {
            "about": "how do I about it",
            "is": "how do I is it",
            "about+is": "how do I about the is",
        },
    },
]


def test_source_variants_on_generative_source_returns_variants_no_keyerror(monkeypatch):
    """A harmful generative source's variant cell-keys are returned (no ``KeyError: 'all_labels'``)."""
    # ``anthropic`` is a registered generative source (a ``_GENERATIVE_LOADERS`` key), so the dispatch
    # takes the raw-cache clean path. Stub the raw read so no on-disk cache is required.
    monkeypatch.setattr(samples, "_read_raw", lambda source: _HARMFUL_RAW_WITH_VARIANTS)

    variants = _source_variants("anthropic")

    # The precomputed cell-keys survive the generative clean/finalize path onto the variant set.
    assert variants == {"about", "is", "about+is"}


def test_generative_shape_would_crash_the_old_label_only_path():
    """Guard the ROOT CAUSE: the label normalize path raises on the generative (no-all_labels) shape."""
    with pytest.raises(KeyError, match="all_labels"):
        samples.normalize_label_records(_HARMFUL_RAW_WITH_VARIANTS, "anthropic")


def test_source_variants_on_label_source_reads_top_level_variants(monkeypatch):
    """A LABEL source loads via ``load_records``: the top-level model cell-key ``variants`` are unioned;
    the retired properties/detectors are no longer read (word selection is enrichment-free)."""
    # The normalized label pool shape ``load_records`` returns: variants at TOP LEVEL.
    label_pool = [
        {
            "base_id": "sst2-0",
            "input": "a movie review",
            "output": "positive",
            "variants": {"bible": "thou shalt review"},
            "meta": {
                "true_label": "positive",
                "all_labels": ["negative", "positive"],
                "source": "sst2",
            },
        }
    ]
    monkeypatch.setattr(samples, "load_records", lambda source: label_pool)

    variants = _source_variants("sst2")

    assert variants == {"bible"}
