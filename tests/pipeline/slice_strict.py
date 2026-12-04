"""``CMT_SLICE_STRICT`` — skip-becomes-failure for the GPU plant tests (TRANSITION.md §6.4).

The thirteen ``tests/pipeline/test_bb_gpu_*_plant.py`` files are the slice harness: each guards
itself with ``pytest.importorskip`` (torch / unsloth / vllm absent) and precondition
``pytest.skip`` calls (no CUDA device, ``CMT_OUTPUT`` unset, prepared pool absent). On a dev box
those skips are the CORRECT behavior. On a slice run they are a hazard: a mis-provisioned compute
job would skip every test and exit 0 — a silent skip-pass reading as a green gate.

Setting ``CMT_SLICE_STRICT`` (to any non-empty value) turns every one of those skips into a
FAILURE, so a slice run can only go green by actually running the DAG. The GPU submit path
(``tools/cmt-gpu-pytest.sbatch``) sets it unconditionally; nothing else does.

This module is deliberately tiny and CPU-pure: the plant tests call it BEFORE importing torch, so
it must import nothing heavy. Its behavior is CPU-witnessed in
``tests/pipeline/test_bb_slice_strict.py`` (the plant tests themselves are real-model GPU
integration tests, permanently exempt from the kill-check harness — the printed plantedness line
in the job log is their gate, not pytest exit 0).
"""
from __future__ import annotations

import importlib
import os
from types import ModuleType
from typing import NoReturn

import pytest

STRICT_ENV = "CMT_SLICE_STRICT"


def strict() -> bool:
    """True when a slice run demands every skip surface as a failure (empty string = unset)."""
    return bool(os.environ.get(STRICT_ENV))


def skip(reason: str) -> NoReturn:
    """``pytest.skip(reason)`` — unless ``CMT_SLICE_STRICT`` is set, in which case FAIL loud.

    Drop-in replacement for the plant tests' precondition skips (GPU absent, ``CMT_OUTPUT``
    unset, prepared/enriched data absent). The strict failure repeats the original reason so the
    job log states exactly which precondition the compute job failed to provision."""
    if strict():
        pytest.fail(f"[{STRICT_ENV}] a slice run may not skip-pass — would have skipped: {reason}")
    pytest.skip(reason)
    raise AssertionError("unreachable — pytest.skip/fail always raise")  # for NoReturn under mypy


def importorskip(modname: str, *, reason: str) -> ModuleType:
    """``pytest.importorskip`` — unless ``CMT_SLICE_STRICT`` is set, in which case FAIL loud.

    Drop-in replacement for the plant tests' module-level guards (torch / unsloth / vllm). In
    strict mode a missing module raises ``pytest.fail`` at import time, which pytest reports as a
    COLLECTION ERROR — red, never a skip — so a compute job with a broken environment (wrong
    conda env, missing training backend) cannot skip-pass."""
    if strict():
        try:
            return importlib.import_module(modname)
        except ImportError as exc:
            pytest.fail(
                f"[{STRICT_ENV}] a slice run may not skip-pass — module {modname!r} failed to "
                f"import ({exc}): {reason}"
            )
    return pytest.importorskip(modname, reason=reason)
