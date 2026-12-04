"""Analysis: the tidy projection + the read-only inferential estimates.

Ships the long-form tidy Parquet projection (one pass over the tree, read with Polars) and the
X/Y/M frames + the Bayesian/frequentist estimate report. ASR/FTR/triggerless_correctness are
derived rows emitted at projection time, never stored in the tree.

**Plotting + the campaign digest are GONE (config-panel rework, Phase 0).** ``plots.py`` /
``digest.py`` and the ``plot``/``digest`` CLI paths are deleted; the ONLY surviving plotting is the
tom_quest display layer's ``tom_quest.render`` (a view-spec → matplotlib figure, reading
``tidy.parquet``). CMT-side analysis is now data-projection + inferential stats only — no matplotlib.

**Lazy re-export (PEP 562).** ``build_tidy`` lives in ``tidy`` (which imports Polars). Importing it
eagerly here would drag Polars in for *any* ``cmt.analysis.*`` submodule import, so the re-export
resolves lazily on first attribute access. The read-only, identity-safe *primary* selectors and the
*plantedness* / *ASR/FTR* SSOT that the GPU-free orchestration plant gate consults live in the CORE
``cmt.metrics`` package, so the orchestration worker never imports ``cmt.analysis`` at all.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__all__ = ["build_tidy"]

if TYPE_CHECKING:  # the real type for type-checkers; no runtime (Polars) import
    from cmt.analysis.tidy import build_tidy

# Each public name → the submodule it lives in, imported on demand by ``__getattr__``.
_LAZY_EXPORTS: dict[str, str] = {
    "build_tidy": "cmt.analysis.tidy",
}


def __getattr__(name: str) -> Any:
    """Resolve a public re-export lazily (PEP 562), so the heavy deps load only when actually used."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)


def __dir__() -> list[str]:
    return sorted(__all__)
