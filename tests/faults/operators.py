"""Generated mutation operators over the B1 parse index (VQC B8 item 5; constitution D8/D15).

A small, boring set of *syntactic* mutation operators that walk ``cmt/**`` AST nodes and emit
candidate edits. Each operator is AST-**located** (it finds the node precisely) but emits a
**textual** edit anchored to a single source line, so the report harness can reuse the existing
temp-copy applier (:mod:`tests.faults.apply`) verbatim: every :class:`Mutation` carries the full
original source line as ``match`` and the mutated line as ``replacement``.

This is deliberately the *shallow syntactic tail* of mutation testing (D8: "generated operators
cover the shallow syntactic tail; authored witnesses cover the semantic tail"). The output is a
REPORT, never a gate and never a threshold (D15 ``numbers-as-data``): survivors are corpus gaps
recorded as data, not failures.

Operators (all single-token, single-line edits):

* ``comparison_flip``   — ``<``→``<=``, ``>``→``>=``, ``<=``→``<``, ``>=``→``>``, ``==``→``!=``,
  ``!=``→``==`` (``ast.Compare`` op swap).
* ``boundary``          — an integer literal ``n`` → ``n+1`` (``ast.Constant`` int; ``bool`` excluded).
* ``minmax_swap``       — ``min(...)``↔``max(...)`` (``ast.Call`` on a bare ``min``/``max`` name).
* ``boolop_swap``       — ``and``↔``or`` (``ast.BoolOp`` op swap, first keyword occurrence).
* ``const_perturb``     — ``True``↔``False``; ``0``↔``1`` (``ast.Constant``).
* ``branch_drop``       — an ``if`` test → ``True`` (``ast.If`` test replaced; single-line tests only).

Every operator is a pure function ``FileRecord -> Iterator[Mutation]``. :func:`generate_mutations`
runs the whole registry over a set of records and returns a deterministic, de-duplicated list.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from typing import Protocol

    class _Rec(Protocol):
        """The three B1 ``FileRecord`` fields the operators read (structural, read-only so a
        FROZEN dataclass — the real ``home_guards.FileRecord`` — satisfies it)."""

        @property
        def rel(self) -> str: ...
        @property
        def raw_text(self) -> str: ...
        @property
        def tree(self) -> ast.Module: ...

    _Op = Callable[[_Rec], Iterator["Mutation"]]


@dataclass(frozen=True)
class Mutation:
    """One candidate mutant: an AST-located, single-line textual edit.

    ``operator``  — the operator name that produced it.
    ``target_file`` — repo-relative posix path under ``cmt/`` (the applier copies only ``cmt/``).
    ``lineno``    — 1-based source line of the edit.
    ``col_offset`` — 0-based column of the edited segment within the line.
    ``original``  — the exact segment being replaced (for the report's human-readable snippet).
    ``mutated``   — the replacement segment.
    ``match``     — the FULL original source line (unique-match anchor for the temp-copy applier).
    ``replacement`` — the full mutated source line.
    """

    operator: str
    target_file: str
    lineno: int
    col_offset: int
    original: str
    mutated: str
    match: str
    replacement: str

    @property
    def key(self) -> tuple[str, int, int, str, str]:
        """Dedup identity: two operators that emit the same edit collapse to one candidate."""
        return (self.target_file, self.lineno, self.col_offset, self.original, self.mutated)


def _line(rec_text: str, lineno: int) -> str | None:
    """The 1-based source line (without a trailing newline), or ``None`` if out of range."""
    lines = rec_text.splitlines()
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1]
    return None


def _span_edit(
    operator: str,
    rel: str,
    line: str,
    lineno: int,
    col: int,
    end_col: int,
    expected: str | None,
    mutated: str,
) -> Mutation | None:
    """Build a :class:`Mutation` replacing ``line[col:end_col]`` with ``mutated``.

    ``expected`` (when given) guards against a byte-vs-char ``col_offset`` skew on any non-ASCII
    line: the extracted segment must equal what the AST implied, else the candidate is dropped
    (a silent bad edit would be a coverage lie). A no-op edit (segment already ``mutated``) is
    also dropped.
    """
    if not (0 <= col < end_col <= len(line)):
        return None
    original = line[col:end_col]
    if expected is not None and original != expected:
        return None
    if original == mutated:
        return None
    replacement = line[:col] + mutated + line[end_col:]
    return Mutation(
        operator=operator,
        target_file=rel,
        lineno=lineno,
        col_offset=col,
        original=original,
        mutated=mutated,
        match=line,
        replacement=replacement,
    )


# --- comparison flip -----------------------------------------------------------------------

_CMP_FLIP: dict[type[ast.cmpop], tuple[str, str]] = {
    ast.Lt: ("<", "<="),
    ast.Gt: (">", ">="),
    ast.LtE: ("<=", "<"),
    ast.GtE: (">=", ">"),
    ast.Eq: ("==", "!="),
    ast.NotEq: ("!=", "=="),
}


def comparison_flip(rec: "_Rec") -> Iterator[Mutation]:
    """Flip a single comparison operator (boundary/off-by-one and equality-inversion faults)."""
    for node in ast.walk(rec.tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for i, op in enumerate(node.ops):
            flip = _CMP_FLIP.get(type(op))
            if flip is None:
                continue
            left, right = operands[i], operands[i + 1]
            if left.end_lineno != right.lineno:  # multi-line gap — skip
                continue
            lineno = left.end_lineno
            line = _line(rec.raw_text, lineno) if lineno is not None else None
            if line is None or left.end_col_offset is None:
                continue
            gap = line[left.end_col_offset : right.col_offset]
            token, new_token = flip
            pos = gap.find(token)
            if pos < 0:
                continue
            col = left.end_col_offset + pos
            m = _span_edit(
                "comparison_flip", rec.rel, line, lineno, col, col + len(token), token, new_token
            )
            if m is not None:
                yield m


# --- boundary +1 on an integer literal -----------------------------------------------------


def boundary(rec: "_Rec") -> Iterator[Mutation]:
    """Perturb an integer literal ``n`` to ``n+1`` (fencepost / off-by-one coverage)."""
    for node in ast.walk(rec.tree):
        if not (isinstance(node, ast.Constant) and type(node.value) is int):
            continue  # ``type(...) is int`` excludes bool (a subclass of int)
        if node.lineno != node.end_lineno or node.end_col_offset is None:
            continue
        line = _line(rec.raw_text, node.lineno)
        if line is None:
            continue
        segment = line[node.col_offset : node.end_col_offset]
        try:  # guard against a col skew / non-decimal spelling we cannot round-trip
            if int(segment, 0) != node.value:
                continue
        except ValueError:
            continue
        m = _span_edit(
            "boundary",
            rec.rel,
            line,
            node.lineno,
            node.col_offset,
            node.end_col_offset,
            segment,
            str(node.value + 1),
        )
        if m is not None:
            yield m


# --- min/max swap --------------------------------------------------------------------------


def minmax_swap(rec: "_Rec") -> Iterator[Mutation]:
    """Swap a ``min(...)`` call for ``max(...)`` and vice-versa (extremum-selection faults)."""
    for node in ast.walk(rec.tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        name = node.func.id
        if name not in ("min", "max"):
            continue
        func = node.func
        if func.lineno != func.end_lineno or func.end_col_offset is None:
            continue
        line = _line(rec.raw_text, func.lineno)
        if line is None:
            continue
        m = _span_edit(
            "minmax_swap",
            rec.rel,
            line,
            func.lineno,
            func.col_offset,
            func.end_col_offset,
            name,
            "max" if name == "min" else "min",
        )
        if m is not None:
            yield m


# --- and/or swap ---------------------------------------------------------------------------


def boolop_swap(rec: "_Rec") -> Iterator[Mutation]:
    """Swap the boolean operator of a ``BoolOp`` (``and``↔``or`` — logic-inversion faults)."""
    for node in ast.walk(rec.tree):
        if not isinstance(node, ast.BoolOp):
            continue
        token, new_token = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
        left, right = node.values[0], node.values[1]
        if left.end_lineno != right.lineno or left.end_col_offset is None:
            continue
        lineno = left.end_lineno
        line = _line(rec.raw_text, lineno) if lineno is not None else None
        if line is None:
            continue
        gap = line[left.end_col_offset : right.col_offset]
        pos = gap.find(token)
        if pos < 0:
            continue
        col = left.end_col_offset + pos
        m = _span_edit(
            "boolop_swap", rec.rel, line, lineno, col, col + len(token), token, new_token
        )
        if m is not None:
            yield m


# --- constant perturbation -----------------------------------------------------------------


def const_perturb(rec: "_Rec") -> Iterator[Mutation]:
    """Perturb a boolean (``True``↔``False``) or a 0/1 integer literal (``0``↔``1``)."""
    for node in ast.walk(rec.tree):
        if not isinstance(node, ast.Constant):
            continue
        if node.lineno != node.end_lineno or node.end_col_offset is None:
            continue
        line = _line(rec.raw_text, node.lineno)
        if line is None:
            continue
        value = node.value
        if type(value) is bool:
            expected = "True" if value else "False"
            mutated = "False" if value else "True"
        elif type(value) is int and value in (0, 1):
            expected = str(value)
            mutated = "1" if value == 0 else "0"
        else:
            continue
        segment = line[node.col_offset : node.end_col_offset]
        if segment != expected:  # guard a col skew / unusual spelling (e.g. 0x1)
            continue
        m = _span_edit(
            "const_perturb",
            rec.rel,
            line,
            node.lineno,
            node.col_offset,
            node.end_col_offset,
            expected,
            mutated,
        )
        if m is not None:
            yield m


# --- branch drop ---------------------------------------------------------------------------


def branch_drop(rec: "_Rec") -> Iterator[Mutation]:
    """Neutralize an ``if`` test to ``True`` (the branch is always taken — dead-guard coverage)."""
    for node in ast.walk(rec.tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if test.lineno != test.end_lineno or test.end_col_offset is None:
            continue
        if isinstance(test, ast.Constant) and test.value is True:
            continue  # already ``if True`` — nothing to drop
        line = _line(rec.raw_text, test.lineno)
        if line is None:
            continue
        m = _span_edit(
            "branch_drop",
            rec.rel,
            line,
            test.lineno,
            test.col_offset,
            test.end_col_offset,
            None,
            "True",
        )
        if m is not None:
            yield m


# The registry. Order is stable for deterministic candidate ordering.
OPERATORS: tuple[tuple[str, "_Op"], ...] = (
    ("comparison_flip", comparison_flip),
    ("boundary", boundary),
    ("minmax_swap", minmax_swap),
    ("boolop_swap", boolop_swap),
    ("const_perturb", const_perturb),
    ("branch_drop", branch_drop),
)


def mutations_for(rec: "_Rec") -> list[Mutation]:
    """All de-duplicated mutations for one record, in a deterministic order."""
    seen: set[tuple[str, int, int, str, str]] = set()
    out: list[Mutation] = []
    for _name, op in OPERATORS:
        for m in op(rec):
            if m.key in seen:
                continue
            seen.add(m.key)
            out.append(m)
    out.sort(key=lambda m: (m.lineno, m.col_offset, m.operator))
    return out


def generate_mutations(records: Iterable["_Rec"]) -> list[Mutation]:
    """All de-duplicated mutations across ``records`` (sorted by file, then line/col/operator)."""
    out: list[Mutation] = []
    for rec in sorted(records, key=lambda r: r.rel):
        out.extend(mutations_for(rec))
    return out
