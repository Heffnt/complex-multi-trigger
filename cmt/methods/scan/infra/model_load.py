"""Scan-side ALIASES for the engine's REFERENCE-apparatus loaders.

This module used to re-implement the load preamble (pin+resolve the snapshot, pick cuda/cpu, load the
``AutoTokenizer``) and the causal-LM loader, *because the DAG forbade* ``scan -> engine``. That rule
conflated "reads no victim channel" (true, load-bearing) with "runs no model" (false — five scan
papers run their own); the constraint now lives on the CONTEXT (:mod:`cmt.engine.access`), not on the
import graph, and the substrate has ONE home: :mod:`cmt.engine.reference`.

The module path and both public names are KEPT — the fan-in across the scan papers is large and a
rename would be churn with no claim behind it. They are now pure re-export aliases, NOT wrappers: a
second ``def`` would be a second definition of the same name, which is exactly what D2 forbids.

**The blindness is intact and is now structural.** Everything in ``cmt.engine.reference`` addresses a
model by PINNED ID; no signature in it can express an ``epoch-N/`` payload, so importing it grants no
victim access. The victim channel is :func:`cmt.engine.access.victim_white_box`, which takes a
:class:`~cmt.engine.access.VictimBearing` context — and a ``ScanContext`` is not one.

**Torch stays lazy.** ``cmt.engine.reference`` is torch-free at module level (its heavy imports are
inside the function bodies), so importing this module — or any paper's ``__init__`` — still pulls no
GPU stack (fenced by ``test_importing_scan_dispatch_pulls_no_heavy_engine``). Real GPU verification is
DEFERRED to the compute node.
"""
from __future__ import annotations

from cmt.engine.reference import (
    device_and_tokenizer as resolve_model_device_tokenizer,  # the shared load preamble
    load_causal_lm,  # the bf16-on-CUDA reference causal LM the ppl + generation families share
)

__all__ = ["load_causal_lm", "resolve_model_device_tokenizer"]
