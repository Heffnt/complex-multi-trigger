"""The offline source-pool cache directory home.

Homes :func:`sources_dir` — the one resolver for the git-ignored ``data/base/sources/`` cache the
offline enrichers + renderers (``transform_pools``, ``register_enriched``, ``style_render_alpaca``,
``translate_alpaca``) read and write through, so the cache root is named once.

The shared read → idempotent-skip → compute → merge → write ``enrich_source_pool`` driver this module
once carried was orphaned by the reshape (D20 dead-code): the ``model``-insertion enricher
(``transform_pools.enrich_pool_insert_words``) owns its own cache loop, and the property enricher it
also served retired with the property-based selection realization (``property_pools`` is now a
deferred ``implicit``-lane stub). It had no live caller, so it is removed; JSON I/O for the surviving
enrichers routes directly through :mod:`.io_utils`.
"""
from __future__ import annotations

from pathlib import Path

from cmt import config


def sources_dir() -> Path:
    """The label-task source-pool cache directory (git-ignored)."""
    return config.base_samples_dir() / "sources"
