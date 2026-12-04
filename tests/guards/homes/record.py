"""Canonical-home row: the ONE D15/D17 recorder (C1 `one-home`; the helper is tests/guards/record.py).

A recorder test has to reach the terminal on a GREEN run, and pytest discards a passing test's
captured stdout. Eight sites independently solved that with ``capsys.disabled()`` + a raw ``print``
— the ONLY output path in this suite that bypasses pytest's own ``TerminalWriter``, and therefore
the only one with no :exc:`UnicodeEncodeError` fallback (that fallback lives in the writer's
``write_raw``, the sink ``write`` delegates to). On a cp1252 console that is not a cosmetic
difference: it is a hard red (the fidelity manifest's ``Δ``, 2026-08-15 → 2026-09-14, Windows only).
``tests/guards/record.py`` explains the mechanism in full.

This row fences the IDIOM rather than the helper's symbol, because the idiom is what a session
reaches for. ``record()`` cannot be "the sole path" by import-confinement — a new recorder that
never imports it is exactly the drift — but ``capsys.disabled()`` CAN be banned outright, and
banning it leaves the recorder as the only remaining way to write past capture. That is the D2
read: fence the symptom spelling an agent would otherwise type.

Bespoke (not declarative) because the ``home_guards`` AST primitives grade ``cmt/**`` only, while
every consumer here lives under the test roots — the same reason
``tests/guards/homes/suite_budget.py`` is bespoke, and this guard is built to its shape. Both take
their file list from ``tests.guards.home_guards.collected_test_py_files``, which reads
``pytest.ini``'s ``testpaths`` rather than naming ``tests/``: the scan follows collection, so the
second root (``tom.quest/tom_quest/tests``) is fenced too, and a third one will be the day it is
added. Two fences hand-spelling the same scan is how one of them silently stops covering a tree.

The banned spelling is assembled from fragments (:data:`BANNED_IDIOM`) so the fence's own
*executable* text does not contain the literal it bans — the ``banned_text`` primitive in
``tests/guards/canonical_homes.py`` uses the same ``"".join(parts)`` trick for the same reason. That
keeps the carve-out list down to the two modules that TEACH the idiom in prose (this one and the
recorder): naming the thing you ban is not an instance of it, and an example a reader can recognize
is worth more here than a literal-free docstring. Nothing else is exempt — not the test that
exercises this guard (it builds its synthetic offender from :data:`BANNED_IDIOM`) and not the
witness corpus (both faults target code, not the idiom's text).

The residual hole in those two carve-outs is closed by construction rather than by text: a raw write
reintroduced in ``tests/guards/record.py`` itself is caught BEHAVIORALLY by the cp1252 witness in
``tests/guards/test_bb_record.py`` (fault ``recorder-writes-through-a-raw-print``), which feeds the
recorder a character no cp1252 console can encode and fails if it raises. The textual fence catches
new SITES; the behavioral test catches the home.
"""
from __future__ import annotations

from pathlib import Path

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import collected_test_py_files

# tests/guards/homes/record.py -> homes -> guards -> tests -> repo root
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The recorder home — the single module a recorded line may be written through.
_RECORDER_HOME = "tests/guards/record.py"

#: The banned idiom, in fragments so this module does not contain the spelling it bans.
BANNED_IDIOM: str = "capsys" + ".disabled()"

#: The only files allowed to spell the idiom: the two that DOCUMENT it. Each names the banned form
#: in prose (and, in the recorder, in the worked ``don't write this`` example) — naming a thing is
#: not an instance of it. Both are covered behaviorally instead, by the cp1252 witness test; see the
#: module docstring. Every other file in the tree is fenced, including this fence's own test.
_EXEMPT: frozenset[str] = frozenset(
    {
        _RECORDER_HOME,                  # the recorder: its docstring shows the idiom it replaces
        "tests/guards/homes/record.py",  # this fence: its docstring states what it bans
    }
)


def recorder_output_is_homed() -> None:
    """C1: no test writes past pytest's capture by hand — every recorder routes through
    :func:`tests.guards.record.record`.

    A file spelling ``capsys.disabled()`` is writing to the raw ``sys.stdout``, which has no
    encode fallback and dies on any character the console codepage cannot spell. Route it through
    the recorder instead; it writes via the ``terminalreporter``, which degrades such a character to
    ``\\uXXXX`` rather than raising."""
    offenders: list[str] = []
    for path in collected_test_py_files():
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if rel in _EXEMPT:
            continue
        if BANNED_IDIOM in path.read_text(encoding="utf-8"):
            offenders.append(rel)
    assert not offenders, (
        f"{BANNED_IDIOM} writes to the RAW sys.stdout, which has no UnicodeEncodeError fallback "
        f"and dies on a console codepage that cannot spell the recorded text (the cp1252 failure of "
        f"the fidelity manifest). Recorded output has ONE home ({_RECORDER_HOME}): call "
        f"`record(request, lines)`, which writes through pytest's terminalreporter. Offenders: "
        f"{offenders}"
    )


HOMES_record: tuple[Home, ...] = (
    Home(
        name="D15/D17 recorded output (`record` — the terminal-reporter write)",
        owns=(
            "the ONE way a recorder's lines reach the output of a GREEN run: pytest's "
            "terminalreporter, whose writer degrades an unencodable character to \\uXXXX instead of "
            # Assembled, not spelled: this row's own text must not contain the literal it bans.
            f"raising — never a raw print under {BANNED_IDIOM}"
        ),
        home_files=("tests/guards/record.py",),
        symbols=("record",),
        tier="L",
        cites="one-home",
        guard=recorder_output_is_homed,
    ),
)
