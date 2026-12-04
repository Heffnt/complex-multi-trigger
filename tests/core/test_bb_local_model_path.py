"""Base-model path resolution under offline workers (:func:`cmt.config.local_model_path`).

The mechanic under test is *which arguments reach* ``snapshot_download`` — not any model, any
download, or any number. September pins every base model as ``id@commit`` and every cluster worker
sets ``HF_HUB_OFFLINE=1`` deliberately (co-located workers otherwise rate-limit the model host and
kill nodes). Measured on a GPU node against a warm cache holding the pinned snapshot: under
``huggingface_hub`` 1.30 the revisioned call FAILS offline with ``OfflineModeIsEnabled`` while the
same call plus ``local_files_only=True`` returns the cached path; under 0.36 (the predecessor
campaign's library) the revisioned call worked offline unaided, which is why this never bit before.

So three properties are pinned here, each of which a plausible "fix" would break:

* offline ⇒ ``local_files_only=True`` is passed (the bug);
* online ⇒ it is NOT forced (forcing it breaks the download that populates a cold cache);
* the ``revision`` survives in BOTH modes (a resolution that drops the pin silently loads
  whatever the cache happens to hold — worse than the bug it fixes).

``huggingface_hub`` is not a test-env dependency and this must not touch the network or a real
model, so the library is a ``sys.modules`` fake. There is no shared HF-faking fixture in the tree;
the established spelling is a per-file ``_install_fake_*`` installer (``_install_fake_vllm`` in
tests/engine/test_bb_reference_batch.py, ``_install_fake_sklearn`` in
tests/methods/test_bb_scan_graceful.py, ``_install_fake_anthropic`` in
tests/pipeline/test_bb_model_clients_concurrency.py), and this routes through that convention
rather than inventing a second one.
"""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from cmt import config

PIN = "org/Qwen2-0.5B@deadbeefcafe0123456789abcdef0123456789ab"
CACHE_DIR = "/fake/hf-cache"


class _Recorder:
    """A ``snapshot_download`` stand-in that records the call it was handed.

    ``raises`` makes the call fail the way a cold cache fails, so the offline error path is
    exercised without a real (absent) model."""

    def __init__(self, *, returns: str = "/fake/snapshot", raises: BaseException | None = None):
        self.returns = returns
        self.raises = raises
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> str:
        self.calls.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.returns

    @property
    def only_call(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        assert len(self.calls) == 1, f"expected exactly one resolution call, got {len(self.calls)}"
        return self.calls[0]


def _install_fake_hub(
    monkeypatch: pytest.MonkeyPatch, *, offline: bool, recorder: _Recorder
) -> None:
    """Put a fake ``huggingface_hub`` (+ its ``constants`` submodule) on ``sys.modules``.

    ``offline`` is set on the CONSTANT only, and the environment variables are actively cleared:
    that is what makes this a test of "reads the library's resolved flag" rather than of "reads
    $HF_HUB_OFFLINE". The library derives that constant from more than one variable, so a
    hand-rolled env read in the product would drift from it — and would pass a test that set the
    variable instead of the constant."""
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    root = types.ModuleType("huggingface_hub")
    root.snapshot_download = recorder  # type: ignore[attr-defined]
    constants: Any = types.ModuleType("huggingface_hub.constants")
    constants.HF_HUB_OFFLINE = offline
    constants.HF_HUB_CACHE = CACHE_DIR
    root.constants = constants  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", root)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)


# === offline: ask the cache, keep the pin =======================================================


def test_offline_resolution_passes_local_files_only_and_keeps_the_revision(monkeypatch) -> None:
    """The offline call is the pinned commit AND ``local_files_only=True``.

    Both halves matter and they are asserted together on purpose: dropping the flag is the live
    defect (OfflineModeIsEnabled against a warm cache), and dropping the revision is the tempting
    wrong fix that would resolve to whatever snapshot the cache happens to hold."""
    recorder = _Recorder(returns="/fake/snapshot/pinned")
    _install_fake_hub(monkeypatch, offline=True, recorder=recorder)

    assert config.local_model_path(PIN) == "/fake/snapshot/pinned"

    args, kwargs = recorder.only_call
    assert args == ("org/Qwen2-0.5B",)  # the id, with the @revision split off
    assert kwargs["revision"] == "deadbeefcafe0123456789abcdef0123456789ab"  # the pin SURVIVES
    assert kwargs["local_files_only"] is True  # ... and the cache is asked explicitly


def test_offline_resolution_of_an_unpinned_id_still_asks_the_cache(monkeypatch) -> None:
    """An unpinned id resolves offline too, carrying ``revision=None`` rather than no revision.

    The id/revision split is :func:`cmt.config.split_base_model`'s contract; this pins that the
    offline branch routes the unpinned case through it unchanged instead of special-casing it."""
    recorder = _Recorder()
    _install_fake_hub(monkeypatch, offline=True, recorder=recorder)

    config.local_model_path("org/Qwen2-0.5B")

    _, kwargs = recorder.only_call
    assert kwargs["revision"] is None
    assert kwargs["local_files_only"] is True


# === online: the download path stays a download path ============================================


def test_online_resolution_does_not_force_local_files_only(monkeypatch) -> None:
    """Online, ``local_files_only`` is NOT forced — that is how a cold cache gets populated.

    A fix that passes the flag unconditionally makes every first-ever fetch of a model fail, which
    is a worse outage than the one being repaired: it would strand any node whose cache is cold."""
    recorder = _Recorder(returns="/fake/downloaded")
    _install_fake_hub(monkeypatch, offline=False, recorder=recorder)

    assert config.local_model_path(PIN) == "/fake/downloaded"

    _, kwargs = recorder.only_call
    assert kwargs["revision"] == "deadbeefcafe0123456789abcdef0123456789ab"  # the pin SURVIVES
    assert not kwargs.get("local_files_only")  # ... and the download is left available


# === the cold-cache failure is legible ==========================================================


def test_offline_cold_cache_error_names_the_model_the_cache_and_the_offline_mode(
    monkeypatch,
) -> None:
    """A genuinely-absent snapshot reports WHY, not a bare library exception.

    Someone will hit this on a cold cache and the message is what they will act on, so it has to
    carry the model, the cache it was looked for in, the fact that the worker is offline, and the
    command that fixes it. The library exception is chained, never swallowed."""
    original = RuntimeError("LocalEntryNotFoundError: no such snapshot")
    recorder = _Recorder(raises=original)
    _install_fake_hub(monkeypatch, offline=True, recorder=recorder)

    with pytest.raises(RuntimeError) as excinfo:
        config.local_model_path(PIN)

    message = str(excinfo.value)
    assert PIN in message  # which model
    assert CACHE_DIR in message  # where it was looked for
    assert "OFFLINE" in message and "HF_HUB_OFFLINE" in message  # why it was not fetched
    assert "huggingface-cli download" in message  # what to do about it
    assert "--revision deadbeefcafe0123456789abcdef0123456789ab" in message  # ... for THIS commit
    assert excinfo.value.__cause__ is original  # the library's own error is still reachable
