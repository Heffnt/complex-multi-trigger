"""The D15/D17 recorder home: it writes through pytest's terminal writer, and the raw idiom is fenced.

Two obligations, one per direction of the defect this home closed:

* **the recorder survives a console that cannot spell the record** — a recorded line containing a
  character outside the terminal's codepage must reach the writer that degrades it, never raise. This
  is the test that proves the fix ON ANY PLATFORM: it builds a strict ``cp1252`` stream by hand
  rather than waiting for a Windows box to find the bug (as one did, eight months late — see
  ``tests/guards/record.py``);
* **no second site re-invents the raw idiom** — the C1 fence in ``tests/guards/homes/record.py``
  goes red on any file under ``tests/`` that writes past capture by hand.

The synthetic offender is built from the fence's own ``BANNED_IDIOM`` constant, so this file never
spells the banned form and needs no carve-out in the fence it exercises.
"""
from __future__ import annotations

import io
import sys
from typing import Any

import pytest

from _pytest._io.terminalwriter import TerminalWriter

import tests.guards.canonical_homes  # noqa: F401  (full registry init before the homes submodule)
from tests.guards.homes.record import BANNED_IDIOM
from tests.guards.record import record

#: A line of the fidelity manifest's real notation. Every one of these is outside cp1252, and every
#: one is load-bearing evidence a reader checks against the papers — which is why the repair routes
#: the write instead of dropping the characters.
UNENCODABLE = "clibe/Eqs. 5 + 8 — Δ ⊙ κ ≠ − ⇒ masked intermediate representation"


def _cp1252_stream() -> io.TextIOWrapper:
    """A text stream that behaves like the Windows uv runner's piped stdout: cp1252, errors strict.

    ``errors="strict"`` is the point — it is what the real console does, and what turns an
    unencodable character into the :exc:`UnicodeEncodeError` that took the suite red rather than
    into a silent ``?``."""
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict", newline="")


def _drain(stream: io.TextIOWrapper) -> str:
    """What actually reached the byte stream (a TextIOWrapper buffers; an unflushed read is empty)."""
    stream.flush()
    return stream.buffer.getvalue().decode("cp1252")  # type: ignore[attr-defined]


class _FakeReporter:
    """Stands in for pytest's ``terminalreporter``, writing through a REAL
    :class:`TerminalWriter` over a cp1252 stream.

    The writer is genuine on purpose: the whole repair rests on ``TerminalWriter.write_raw`` (the
    sink ``write`` delegates to) catching :exc:`UnicodeEncodeError` and re-writing
    ``unicode-escape``\\ d, so a pytest upgrade that dropped that fallback must turn this test red
    rather than pass on a stub that fakes it."""

    def __init__(self, stream: io.TextIOWrapper) -> None:
        self.stream = stream
        self._tw = TerminalWriter(file=stream)
        self.lines: list[str] = []

    def write_line(self, line: str, **markup: bool) -> None:
        self.lines.append(line)
        self._tw.line(line, **markup)


class _FakeRequest:
    """The one thing :func:`record` uses a request for: reaching the terminal reporter."""

    def __init__(self, reporter: Any) -> None:
        plugin_manager = type(
            "_PM", (), {"getplugin": staticmethod(lambda name: reporter if name == "terminalreporter" else None)}
        )()
        self.config = type("_Config", (), {"pluginmanager": plugin_manager})()


# --- the recorder survives the console codepage --------------------------------------------------


def test_the_recorder_writes_unencodable_notation_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Δ reaches the terminal writer and is degraded, not raised — the fix, proven on any platform.

    ``sys.stdout`` is ALSO replaced with a strict cp1252 stream, so this test kills both shapes of
    the bug at once: a recorder that writes through the reporter passes, and one that falls back to a
    raw ``print`` raises :exc:`UnicodeEncodeError` exactly as the real Windows run did."""
    monkeypatch.setattr(sys, "stdout", _cp1252_stream())
    reporter = _FakeReporter(_cp1252_stream())

    record(_FakeRequest(reporter), ["", UNENCODABLE])

    # It went through the REPORTER (not a raw print, which would leave this empty).
    assert reporter.lines == ["", UNENCODABLE]
    written = _drain(reporter.stream)
    # The record is present and readable; the unencodable characters degraded to escapes.
    assert "clibe/Eqs. 5 + 8" in written
    assert "\\u0394" in written  # the Δ that took the suite red, now escaped rather than fatal


def test_a_raw_print_of_the_same_line_still_dies_on_cp1252(monkeypatch: pytest.MonkeyPatch) -> None:
    """The premise, kept executable: the idiom the home replaced genuinely fails on this stream.

    Without this, the test above could pass against a stream that was never strict in the first
    place — a check passing over nothing (C6)."""
    monkeypatch.setattr(sys, "stdout", _cp1252_stream())
    with pytest.raises(UnicodeEncodeError):
        print(UNENCODABLE)


def test_a_pre_joined_block_is_split_into_lines_not_characters() -> None:
    """The ``str`` form records LINES. ``Iterable[str]`` admits a bare string as an iterable of
    characters, so the alternative to handling it is one character per line, silently."""
    reporter = _FakeReporter(_cp1252_stream())
    record(_FakeRequest(reporter), "\nfirst line\nsecond line")
    assert reporter.lines == ["", "first line", "second line"]


def test_the_str_form_splits_exactly_where_print_would_and_nowhere_else() -> None:
    """The split is ``split("\\n")``, not ``splitlines()`` — the recorder must not re-flow a record.

    ``splitlines()`` also breaks on ``\\v``, ``\\f``, ``\\x1c-\\x1e``, ``\\x85``, ``\\u2028`` and
    ``\\u2029``, and drops a trailing empty field. Every block this home replaced was built with
    ``"\\n".join(...)`` and written with ``print``, which breaks on ``\\n`` alone; a recorded value
    carrying any of the others would otherwise come out split across lines it never had — a silent
    corruption of the record (D15/D17), which is the one thing a recorder cannot do."""
    reporter = _FakeReporter(_cp1252_stream())
    # Every extra boundary splitlines() would invent, in one recorded value, plus a trailing "\n"
    # (whose empty final field splitlines() drops and print emits).
    payload = "a\x0bb\x0cc\x1cd\x1ee\x85f g h"
    record(_FakeRequest(reporter), f"{payload}\n")

    assert reporter.lines == [payload, ""]
    assert payload.splitlines() != [payload]  # the premise: splitlines() really would have split it


def test_the_recorder_still_writes_when_a_session_has_no_terminal_reporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An xdist worker registers no terminalreporter; the record must degrade, never crash."""
    stream = _cp1252_stream()
    monkeypatch.setattr(sys, "stdout", stream)
    record(_FakeRequest(None), [UNENCODABLE])
    assert "\\u0394" in _drain(stream)


# --- the fence: no second site writes past capture by hand ---------------------------------------


def test_the_fence_catches_a_new_raw_recorder_site(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The C1 fence goes RED on a file that bypasses capture by hand. The witness for the home."""
    from tests.guards.homes import record as home

    offender = tmp_path / "test_bb_sneaky_recorder.py"
    offender.write_text(
        f"def test_x(capsys):\n    with {BANNED_IDIOM}:\n        print('hi')\n", encoding="utf-8"
    )
    monkeypatch.setattr(home, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(home, "collected_test_py_files", lambda: [offender])
    with pytest.raises(AssertionError, match="ONE home"):
        home.recorder_output_is_homed()


def test_the_fence_passes_a_file_that_routes_through_the_recorder(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """...and stays green on a file that uses the home — the other direction, so the fence is not
    simply always-red."""
    from tests.guards.homes import record as home

    clean = tmp_path / "test_bb_well_behaved.py"
    clean.write_text(
        "from tests.guards.record import record\n\n\n"
        "def test_x(request):\n    record(request, ['a line'])\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(home, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(home, "collected_test_py_files", lambda: [clean])
    home.recorder_output_is_homed()  # no exception: the fence is not simply always-red


def test_the_fence_scans_every_root_pytest_collects_not_just_tests() -> None:
    """The fence's scope FOLLOWS collection: it reads ``pytest.ini``'s ``testpaths``.

    ``tom.quest/tom_quest/tests`` was itself uncollected until 2026-08-04 (five red publisher tests
    nothing was running — ``pytest.ini``'s own comment), so a fence hard-coded to ``tests/`` would
    have left exactly the tree that has already been forgotten once outside the ban."""
    from tests.guards.home_guards import REPO_ROOT, collected_test_py_files, collected_test_roots

    roots = {p.relative_to(REPO_ROOT).as_posix() for p in collected_test_roots()}
    assert roots == {"tests", "tom.quest/tom_quest/tests"}, (
        f"pytest.ini testpaths changed; the fence follows it automatically, but this premise "
        f"pins what it currently covers: {sorted(roots)}"
    )
    scanned = {p.relative_to(REPO_ROOT).as_posix() for p in collected_test_py_files()}
    assert "tom.quest/tom_quest/tests/render_test.py" in scanned
    assert "tests/guards/test_bb_record.py" in scanned
