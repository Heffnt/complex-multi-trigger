"""The D15/D17 recorder — the ONE way a recorded number reaches the output of a GREEN run.

**Why a recorder needs a home at all.** D15/D17 say empirical values are RECORDED as data, never
asserted as thresholds. A recorded number nobody can read is not recorded, and pytest discards a
*passing* test's captured stdout — so a recorder has to reach the terminal by some path capture does
not swallow. Eight recorder sites independently reached for the same idiom to do it::

    with capsys.disabled():
        print("\\n".join(lines))

That idiom is the defect. ``capsys.disabled()`` hands the test the REAL ``sys.stdout``, and a raw
``print`` to it is the only output path in this suite that bypasses pytest's own
``TerminalWriter``. That writer is the one place hardened against the console codepage: its
``write_raw`` — the sink every other write funnels into (``TerminalReporter.write_line`` →
``TerminalWriter.line`` → ``write`` → ``write_raw``; pytest 9.1.1
``_pytest/_io/terminalwriter.py:166-177``) — catches :exc:`UnicodeEncodeError` and re-writes the
text ``unicode-escape``\\ d, so a character the terminal cannot encode degrades to ``\\uXXXX``
instead of raising. A raw ``print`` has no such fallback.

**The failure that proved it.** On a Windows dev box the uv runner's ``sys.stdout`` is a pipe, so
``sys.stdout.encoding == 'cp1252'``. Six ``clibe`` rows in ``cmt/methods/paper_stages.py`` carry
``Δ ⊙ κ ≠ − ⇒ ̃`` in their ``stage`` text, and
``tests/methods/test_bb_paper_stages.py::test_record_the_fidelity_manifest`` died with
``UnicodeEncodeError: 'charmap' codec can't encode character '\\u0394' in position 36473`` — RED on
Windows from 2026-08-15 (``dbd76ddc``), green on Linux the whole time. The record was not merely
unreadable: it took the suite red on one platform only, which is the shape of failure that gets
lived with instead of fixed.

The repair is NOT to drop the characters. The manifest's notation is the evidence — ``Δ`` and ``⊙``
are what a reader checks against the papers. The repair is to route the write through the writer
that already knows what to do when the console cannot spell them.

**So: one home, and the idiom that bypasses it is fenced.** Every recorder calls :func:`record`;
``capsys.disabled()`` is banned across every collected test root by the canonical-home row in
``tests/guards/homes/record.py``. The fence is the point — a second site reaching for the raw idiom
is exactly how this defect arrived, and a docstring saying "use the recorder" binds nobody.

**Why this module lives in ``tests/guards/``** rather than at ``tests/`` top level beside
``l0_fixtures.py``: it is shared test-governance machinery, the same class as the D21 suite meter
``tests/guards/suite_budget.py`` (a meter, not a guard, homed here for the same reason). It is also
load-bearing enough to need a witness fault of its own, and ``Fault.target_file``
(``tests/faults/registry.py``) admits ``cmt/`` product code, ``tests/guards/`` statute modules and
``.claude/hooks/`` scripts — nothing else. A recorder homed where D8 cannot plant a bug in it is a
recorder nobody can prove still works.
"""
from __future__ import annotations

import sys
from collections.abc import Iterable

import pytest


def record(request: pytest.FixtureRequest, lines: str | Iterable[str]) -> None:
    """Write ``lines`` to this session's terminal, surviving a GREEN run and any console codepage.

    ``lines`` is an iterable of lines, or ONE pre-joined block (a ``str``), split on ``"\\n"``.
    Accepting the ``str`` form is not a convenience: ``Iterable[str]`` admits a bare ``str`` as an
    iterable of CHARACTERS, so a caller passing a single formatted block would otherwise get one
    character per line with no error anywhere — a footgun a recorder cannot afford, since its
    output is the only thing it produces.

    The split is ``split("\\n")``, NOT ``splitlines()``. Every call site this home replaced built its
    block with ``"\\n".join(...)`` and handed it to ``print``, and ``print`` breaks lines on ``\\n``
    and nothing else. ``splitlines()`` is wider — it also breaks on ``\\v``, ``\\f``, ``\\x1c-\\x1e``,
    ``\\x85``, ``\\u2028`` and ``\\u2029``, and it drops the trailing empty field — so a recorded value
    that happens to contain one of those characters (a form feed in a captured payload, a U+2028 in a
    scraped string) would come out silently re-flowed across lines it never had. A recorder whose
    output does not match its input byte for byte is not recording (D15/D17).

    The write goes through pytest's ``terminalreporter``, whose ``TerminalWriter.write_raw`` catches
    :exc:`UnicodeEncodeError` and falls back to ``unicode-escape``. Never use a raw ``print`` under
    ``capsys.disabled()`` for this: see this module's docstring, and the fence in
    ``tests/guards/homes/record.py`` that makes the rule executable.
    """
    body = lines.split("\n") if isinstance(lines, str) else list(lines)
    reporter = request.config.pluginmanager.getplugin("terminalreporter")
    if reporter is None:
        # No terminal to reach: an xdist WORKER registers no terminalreporter, and neither does
        # `-p no:terminal`. This is not a second spelling of the write — it is the same write
        # against the only sink that exists there, carrying pytest's own encode fallback by hand so
        # this path cannot resurrect the very exception the home exists to prevent. Deleting it
        # would make `record` raise AttributeError on None under `-n`, a worse failure than a
        # degraded sink.
        _write_without_a_terminal(body)
        return
    for line in body:
        reporter.write_line(line)


def _write_without_a_terminal(body: list[str]) -> None:
    """Write ``body`` to ``sys.stdout`` for a session that registered no terminal reporter."""
    text = "".join(f"{line}\n" for line in body)
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        sys.stdout.write(text.encode("unicode-escape").decode("ascii"))
