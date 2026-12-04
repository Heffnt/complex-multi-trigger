"""CPU coverage for ``tests/pipeline/slice_strict`` — the ``CMT_SLICE_STRICT`` skip-to-failure lever.

The thirteen GPU plant tests route every guard (module-level torch/unsloth/vllm absence, the
CUDA / ``CMT_OUTPUT`` / prepared-data preconditions) through this helper, so the helper's two
modes ARE the slice gate's semantics: default = the familiar clear skip; strict = a slice run
cannot silently skip-pass (TRANSITION.md §6.4). Both directions of each function are exercised
here, on CPU, with no GPU dependency.

NOTE (D8): this file tests TEST INFRASTRUCTURE — the helper lives under ``tests/pipeline/``, and
a witness ``Fault.target_file`` must be a ``cmt/`` product file or a ``tests/guards/`` statute
module (``tests/faults/registry.py``), so no corpus entry can express a witness for it. It is
proposed for the born-with-witnesses ``GATE_ALLOWLIST`` as a permanent structural exemption, the
sibling of ``tests/faults/test_bb_operators.py`` (see ``vqc/proposed/a13-gpu-harness.yaml``).
"""
from __future__ import annotations

import os

import pytest

from tests.pipeline import slice_strict


def _set_strict(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    if on:
        monkeypatch.setenv(slice_strict.STRICT_ENV, "1")
    else:
        monkeypatch.delenv(slice_strict.STRICT_ENV, raising=False)


# --- skip() -------------------------------------------------------------------------------------


def test_skip_defaults_to_pytest_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_strict(monkeypatch, False)
    with pytest.raises(pytest.skip.Exception, match="no CUDA device"):
        slice_strict.skip("no CUDA device")


def test_skip_becomes_failure_under_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    """The strict failure carries BOTH the lever name and the original precondition, so a slice
    job log states exactly what the compute job failed to provision."""
    _set_strict(monkeypatch, True)
    with pytest.raises(pytest.fail.Exception) as exc:
        slice_strict.skip("no CUDA device")
    assert slice_strict.STRICT_ENV in str(exc.value)
    assert "no CUDA device" in str(exc.value)


def test_empty_env_value_is_not_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CMT_SLICE_STRICT=""`` (unset-by-empty in a shell) must NOT arm strict mode."""
    monkeypatch.setenv(slice_strict.STRICT_ENV, "")
    with pytest.raises(pytest.skip.Exception):
        slice_strict.skip("prepared pool missing")


# --- importorskip() -----------------------------------------------------------------------------


def test_importorskip_returns_the_module_in_both_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    for on in (False, True):
        _set_strict(monkeypatch, on)
        assert slice_strict.importorskip("os", reason="stdlib is always present") is os


def test_importorskip_missing_module_skips_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_strict(monkeypatch, False)
    with pytest.raises(pytest.skip.Exception):
        slice_strict.importorskip("cmt_no_such_backend_module", reason="needs the training backend")


def test_importorskip_missing_module_fails_under_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_strict(monkeypatch, True)
    with pytest.raises(pytest.fail.Exception) as exc:
        slice_strict.importorskip("cmt_no_such_backend_module", reason="needs the training backend")
    assert slice_strict.STRICT_ENV in str(exc.value)
    assert "cmt_no_such_backend_module" in str(exc.value)
    assert "needs the training backend" in str(exc.value)
