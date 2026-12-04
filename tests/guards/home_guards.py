"""AST guard helpers over ``cmt/**.py`` for the canonical-home ratchet.

These are the primitive assertions the ``HOMES`` registry (``canonical_homes.py``) composes into
per-home guards. They walk the *live* ``cmt`` source tree with the stdlib ``ast`` module — no import,
no runtime — so a guard cannot be fooled by lazy imports or re-exports, and it stays torch/GPU-free.

**The parse-index engine (B1).** Every primitive reads a module-level, lazily-built, memoized
:class:`TreeIndex` — ONE parse per file per test run, with inverted symbol→defining-files and
name→referencing-files indexes — so enforcement cost is O(files + rules), never O(rules × files)
(constitution, *Mechanisms and portability*). Public signatures and assertion messages of the
pre-index primitives are unchanged; the index is an internal substrate.

The primitives:

* :func:`defining_files` — every repo-relative ``cmt/**.py`` that binds ``symbol`` at MODULE level
  (a ``def``/``class`` or a top-level assignment). Homes are module-level symbols, so nested methods
  and locals of the same name are deliberately ignored.
* :func:`assert_defined_once` — the symbol is bound at module level in exactly one file, and that file
  is its declared home.
* :func:`assert_call_confined` — no ``Call``/attribute use of ``name`` appears outside an allow-list
  of files (the confinement / import-linter-style contract, done structurally over the AST).
* :func:`assert_routes_through` — every fenced CONSUMER file references ``name`` (the positive
  complement of confinement: the consumer reaches the home symbol instead of re-inlining the idiom).
* :func:`assert_no_string_literal` — a set of fenced files contains no string LITERAL bearing a given
  fragment (fences a filesystem-selection idiom whose knowledge lives in a string, not a symbol).
* :func:`assert_no_string_literal_outside_docstrings` — the same fence, docstrings exempted (for
  fragments that legitimately appear in prose but must never be code).
* :func:`assert_no_kind_name_dispatch` — a set of fenced files never DISPATCHES on a goal-kind name
  (no comparison of a ``kind`` expression against a kind-name string literal — the §9.1 "the
  expander/runner carry zero hard-coded kind names" contract, fenced structurally).
* :func:`assert_derives` — a consumer collection equals a registry collection as a set (the
  derivation-equivalence check: consumers enumerate the home instead of re-spelling it).
* :func:`source_files_containing` / :func:`assert_source_confined` — a RAW-SOURCE (text-level) probe
  for a load-bearing formula/idiom that lives in code text rather than a named symbol (e.g. the
  plantedness leakage term), fenced "appears exactly once, in its home". Both accept
  ``exempt_docstrings=True`` to search only CODE text (docstrings and comments blanked).

The conditional / tree-wide family (B1 additions — the D2 ``route-through`` fences):

* :func:`assert_idiom_implies_route` — every ``cmt`` file matching a consumer-identifying idiom must
  reference the home symbol (the self-scaling replacement for hand-enumerated consumer lists).
* :func:`tree_wide_fence` — every top-level ``cmt/`` entry except the home (the DEFAULT confinement
  scope; generalizes the old private ``_cmt_top_level_fence``).
* :func:`assert_no_string_literal_tree_wide` / :func:`assert_source_confined_tree_wide` — tree-wide
  confinement variants, docstring/comment-exempt by default, with rationale-carrying exemptions.

The CHANNEL family (D25 ``compiled-channels``) — the only primitives here that do NOT grade
``cmt/**.py``:

* :func:`assert_not_restated_in_channels` — a distinctive string the registry owns appears in the
  natural language an agent reads (markdown, ``.claude/``, ``dev/skills/``) only inside a COMPILED
  marker block, in the home's own files, or in a rationale-carrying exemption. A second hand-written
  copy of registry content is red; the fix is to compile the sentence, not to delete it.
* :func:`channel_text` — a channel file's hand-written text (compiled blocks blanked).

The TEST-TREE scope helpers — the other non-``cmt`` pair, for the bespoke fences whose consumers all
live under the test roots (the recorder home, the suite-budget store):

* :func:`collected_test_roots` / :func:`collected_test_py_files` — the ONE spelling of "every
  collected test file", read from ``pytest.ini``'s ``testpaths`` rather than hard-coded to ``tests/``.

The scan skips the vendored / generated / temporary trees so only first-party ``cmt`` code is graded.
"""
from __future__ import annotations

import ast
import configparser
import functools
import io
import re
import tokenize
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# tests/guards/home_guards.py -> repo root is three parents up.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
CMT_ROOT: Path = REPO_ROOT / "cmt"

# Vendored / generated / temporary trees are never first-party homes; never grade them. (These live
# under the repo root, not under cmt/, but the exclusion is kept explicit for callers that widen the
# scan.)
_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "output",
        "reference_repos",
        "dev",
        "unsloth_compiled_cache",
        "graphify-out",
    }
)


def _is_excluded(path: Path) -> bool:
    """True when any path part is an excluded vendored/generated/temporary directory."""
    return any(part in _EXCLUDED_DIR_NAMES for part in path.parts)


def _cmt_files() -> list[Path]:
    """Every first-party ``cmt/**.py`` source file (excluded trees pruned)."""
    return [p for p in sorted(CMT_ROOT.rglob("*.py")) if not _is_excluded(p)]


@functools.lru_cache(maxsize=1)
def collected_test_roots() -> tuple[Path, ...]:
    """The test roots pytest actually collects, READ from ``pytest.ini``'s ``testpaths``.

    Read rather than hard-coded, because a fence over "the test tree" that names ``tests/`` alone
    goes silently blind the moment a second root exists — and one does: ``testpaths`` has been
    ``tests tom.quest/tom_quest/tests`` since 2026-08-04, added precisely because the tom.quest tree
    had been UNCOLLECTED (pytest.ini's own comment: five red publisher tests nothing was running).
    A fence whose scope is narrower than collection is a fence with a hole exactly where the last
    hole was.
    """
    parser = configparser.ConfigParser()
    parser.read(REPO_ROOT / "pytest.ini", encoding="utf-8")
    # `testpaths` is a pytest `args`-type ini value: whitespace/newline-separated paths.
    raw = parser.get("pytest", "testpaths", fallback="tests")
    return tuple(REPO_ROOT / part for part in raw.split())


def collected_test_py_files() -> list[Path]:
    """Every ``*.py`` under the collected test roots (:func:`collected_test_roots`), sorted.

    The ONE spelling of "the test-tree file list" for the bespoke ``tests/``-scope home fences
    (``tests/guards/homes/record.py``, ``tests/guards/homes/suite_budget.py``), which the
    ``cmt/**``-only AST primitives above cannot grade. It lives here, beside :func:`_cmt_files`, for
    the same reason every other home does: two copies of a scan's scope drift, and a fence that
    drifts NARROW reports green over the files it stopped reading.
    """
    return sorted(
        p
        for root in collected_test_roots()
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    )


def _rel(path: Path) -> str:
    """Repo-relative POSIX path (stable across OSes for assertion messages/allow-lists)."""
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def _module_level_names(tree: ast.Module) -> set[str]:
    """The names bound at MODULE level in ``tree``: ``def``/``async def``/``class`` and the targets
    of top-level assignments (plain, annotated, augmented). Nested defs and locals are excluded."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                _collect_target_names(target, names)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _collect_target_names(node.target, names)
        elif isinstance(node, ast.AugAssign):
            _collect_target_names(node.target, names)
    return names


def _collect_target_names(target: ast.expr, names: set[str]) -> None:
    """Add the plain ``Name`` targets of an assignment (tuple/list unpacking included)."""
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, names)


def _names_used(node: ast.AST) -> set[str]:
    """Every bare-name and attribute-name used as a ``Call``/attribute anywhere under ``node``.

    Collects both ``foo(...)`` (a ``Name`` id) and ``x.foo`` / ``x.foo(...)`` (an ``Attribute`` attr),
    so an allow-list confinement catches the symbol however it is reached."""
    used: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                used.add(func.id)
            elif isinstance(func, ast.Attribute):
                used.add(func.attr)
        elif isinstance(sub, ast.Attribute):
            used.add(sub.attr)
        elif isinstance(sub, ast.Name):
            used.add(sub.id)
    return used


def _docstring_nodes(tree: ast.Module) -> set[ast.Constant]:
    """The ``ast.Constant`` nodes that ARE docstrings: the first-statement string Expr of the module
    and of every class/function body under it."""
    out: set[ast.Constant] = set()
    for sub in ast.walk(tree):
        if isinstance(sub, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = sub.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                out.add(body[0].value)
    return out


def _matches_fence(rel: str, files: tuple[str, ...]) -> bool:
    """Whether a repo-relative path is covered by a fence list (exact file, or a ``dir/`` prefix)."""
    return any(rel == f or (f.endswith("/") and rel.startswith(f)) for f in files)


# ---------------------------------------------------------------------------
# The parse index (B1). One parse per file per process; every primitive reads it.
# ---------------------------------------------------------------------------


def _bound_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Names bound INSIDE ``fn``: its args and any assignment/for/with/comprehension targets. Free
    names (globals, builtins, called functions, attributes) are deliberately excluded so they stay
    verbatim in the normalized dump and distinguish otherwise-identical shapes."""
    bound: set[str] = set()
    for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]:
        bound.add(a.arg)
    for extra in (fn.args.vararg, fn.args.kwarg):
        if extra is not None:
            bound.add(extra.arg)
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            bound.add(sub.id)
    return bound


def _blank_spans(
    source: str, spans: list[tuple[tuple[int, int], tuple[int, int]]]
) -> str:
    """``source`` with each ``((start_row, start_col), (end_row, end_col))`` span (1-based rows,
    0-based cols, tokenize convention) replaced by spaces — newlines preserved so line numbers in
    the blanked text stay valid."""
    lines = source.splitlines(keepends=True)
    for (srow, scol), (erow, ecol) in spans:
        for row in range(srow, erow + 1):
            if row - 1 >= len(lines):
                continue
            line = lines[row - 1]
            start = scol if row == srow else 0
            end = ecol if row == erow else len(line)
            blanked = "".join(" " if ch not in "\r\n" else ch for ch in line[start:end])
            lines[row - 1] = line[:start] + blanked + line[end:]
    return "".join(lines)


def _code_text(source: str, tree: ast.Module) -> str:
    """``source`` with COMMENTS and DOCSTRINGS blanked (space-preserving) — the text the
    docstring/comment-exempt raw-source probes search, so a fragment mentioned in prose never
    false-positives a code fence. Falls back to ``source`` verbatim if tokenization fails."""
    docstring_starts = {
        (node.lineno, node.col_offset) for node in _docstring_nodes(tree)
    }
    spans: list[tuple[tuple[int, int], tuple[int, int]]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                spans.append((tok.start, tok.end))
            elif tok.type == tokenize.STRING and tok.start in docstring_starts:
                spans.append((tok.start, tok.end))
    except (tokenize.TokenError, IndentationError):  # pragma: no cover - first-party tokenizes
        return source
    return _blank_spans(source, spans)


@dataclass(frozen=True)
class FileRecord:
    """The per-file index record: everything a primitive needs, computed at ONE parse.

    ``rel``                 — repo-relative POSIX path.
    ``raw_text``            — the file's source text verbatim.
    ``code_text``           — source with comments + docstrings blanked (for exempting prose).
    ``tree``                — the parsed ``ast.Module`` (kept for AST-shape matching).
    ``module_level_names``  — names bound at module level (the defined-once domain).
    ``names_used``          — every bare-name / attribute-name referenced anywhere.
    ``string_constants``    — every string literal as ``(value, lineno, is_docstring)``.
    ``functions``           — every ``def`` at any depth as ``(qualname, node)`` (clone detector).
    """

    rel: str
    raw_text: str
    code_text: str
    tree: ast.Module
    module_level_names: frozenset[str]
    names_used: frozenset[str]
    string_constants: tuple[tuple[str, int, bool], ...]
    functions: tuple[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef], ...]


@dataclass(frozen=True)
class TreeIndex:
    """The whole-tree parse index: per-file records plus the two inverted indexes.

    ``records``     — every first-party file's :class:`FileRecord`, sorted by ``rel``.
    ``by_rel``      — ``rel -> record``.
    ``defining``    — ``symbol -> sorted rels that bind it at module level``.
    ``referencing`` — ``name -> sorted rels whose names_used contains it``.
    """

    records: tuple[FileRecord, ...]
    by_rel: dict[str, FileRecord]
    defining: dict[str, tuple[str, ...]]
    referencing: dict[str, tuple[str, ...]]


def _file_functions(
    tree: ast.Module,
) -> tuple[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef], ...]:
    """Every ``def``/``async def`` in ``tree`` at any nesting depth as ``(qualname, node)`` —
    qualname is the dotted enclosing-def/class chain."""
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def _visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{child.name}"
                out.append((qual, child))
                _visit(child, f"{qual}.")
            elif isinstance(child, ast.ClassDef):
                _visit(child, f"{prefix}{child.name}.")
            else:
                _visit(child, prefix)

    _visit(tree, "")
    return tuple(out)


def _build_record(path: Path) -> FileRecord | None:
    """Parse ``path`` into a :class:`FileRecord`; ``None`` when unreadable/unparseable (first-party
    code is parseable — the skip mirrors the pre-index primitives' per-file ``continue``)."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):  # pragma: no cover
        return None
    docstrings = _docstring_nodes(tree)
    constants: list[tuple[str, int, bool]] = []
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            constants.append((sub.value, sub.lineno, sub in docstrings))
    return FileRecord(
        rel=_rel(path),
        raw_text=source,
        code_text=_code_text(source, tree),
        tree=tree,
        module_level_names=frozenset(_module_level_names(tree)),
        names_used=frozenset(_names_used(tree)),
        string_constants=tuple(constants),
        functions=_file_functions(tree),
    )


def build_index(files: Iterable[Path]) -> TreeIndex:
    """Build a :class:`TreeIndex` over ``files`` (exposed for the engine's own unit tests; the
    guards use the memoized whole-tree :func:`_index`)."""
    records = tuple(
        rec for rec in (_build_record(p) for p in files) if rec is not None
    )
    defining: dict[str, list[str]] = {}
    referencing: dict[str, list[str]] = {}
    for rec in records:
        for name in rec.module_level_names:
            defining.setdefault(name, []).append(rec.rel)
        for name in rec.names_used:
            referencing.setdefault(name, []).append(rec.rel)
    return TreeIndex(
        records=records,
        by_rel={rec.rel: rec for rec in records},
        defining={k: tuple(sorted(v)) for k, v in defining.items()},
        referencing={k: tuple(sorted(v)) for k, v in referencing.items()},
    )


@functools.lru_cache(maxsize=1)
def _index() -> TreeIndex:
    """The memoized whole-tree index — built once per process (pytest runs the guards in one
    process, so this is the 'one parse per file per test run' guarantee)."""
    return build_index(_cmt_files())


def _record_for(rel: str) -> FileRecord:
    """The index record for a repo-relative path; a path OUTSIDE the indexed ``cmt`` tree (e.g. a
    fenced consumer under ``tests/``) is parsed ad hoc, preserving the pre-index behavior."""
    rec = _index().by_rel.get(rel)
    if rec is not None:
        return rec
    path = REPO_ROOT / rel
    built = _build_record(path)
    if built is None:  # pragma: no cover - fenced consumers are parseable
        raise FileNotFoundError(f"fenced file {rel!r} is missing or unparseable")
    return built


# ---------------------------------------------------------------------------
# The primitives (pre-index signatures and messages, index-backed internals).
# ---------------------------------------------------------------------------


def defining_files(symbol: str) -> list[str]:
    """Repo-relative ``cmt/**.py`` files that bind ``symbol`` at MODULE level (``def``/``class`` or a
    top-level assignment). Sorted; module-level only, so nested methods/locals do not count."""
    return list(_index().defining.get(symbol, ()))


def assert_defined_once(symbol: str, home_file: str) -> None:
    """Assert ``symbol`` is bound at module level in exactly ONE ``cmt`` file, and it is ``home_file``.

    ``home_file`` is the repo-relative POSIX path of the declared home (e.g.
    ``"cmt/artifact_tree/tree.py"``)."""
    files = defining_files(symbol)
    assert files == [home_file], (
        f"{symbol!r} must be defined once, at {home_file!r}; found module-level definitions in "
        f"{files!r}"
    )


def assert_call_confined(name: str, allow_files: tuple[str, ...]) -> None:
    """Assert no ``cmt`` file OUTSIDE ``allow_files`` references ``name`` (as a call, an attribute, or
    a bare name). ``allow_files`` are repo-relative POSIX paths — the home plus any sanctioned callers.

    This is the structural confinement contract: a symbol that must be reached only through its home
    cannot be re-spelled elsewhere without tripping this guard."""
    allowed = set(allow_files)
    offenders = [
        rel for rel in _index().referencing.get(name, ()) if rel not in allowed
    ]
    assert not offenders, (
        f"{name!r} is confined to {sorted(allowed)!r} but is referenced in {sorted(offenders)!r}"
    )


def assert_routes_through(name: str, consumer_files: tuple[str, ...]) -> None:
    """Assert each of ``consumer_files`` references ``name`` (as a call, an attribute, or a bare
    name). The positive complement of :func:`assert_call_confined`: a fenced CONSUMER must ROUTE
    through the home symbol rather than re-spell the knowledge inline, so a consumer that drops the
    reference (re-inlines the idiom) trips this guard even though no confinement is violated.

    ``consumer_files`` are repo-relative POSIX paths of the routed consumers."""
    missing: list[str] = []
    for rel in consumer_files:
        if name not in _record_for(rel).names_used:
            missing.append(rel)
    assert not missing, (
        f"{name!r} must be routed through by every fenced consumer, but these files no longer "
        f"reference it: {sorted(missing)!r}"
    )


def assert_no_string_literal(fragments: tuple[str, ...], files: tuple[str, ...]) -> None:
    """Assert none of ``files`` contains a string LITERAL that includes any of ``fragments``.

    ``files`` are repo-relative POSIX paths (a specific module, or a directory prefix ending ``/`` to
    cover a whole package). ``fragments`` are substrings of the offending literal (e.g. the raw
    ``"inference+*"`` / ``"scoring+"`` node-glob idiom that must be reached only through the primary
    selectors). This fences a filesystem-selection idiom the AST call-confinement cannot see (the
    knowledge lives in a string, not a symbol)."""
    offenders: list[str] = []
    for rec in _index().records:
        if not _matches_fence(rec.rel, files):
            continue
        for literal in {value for value, _, _ in rec.string_constants}:
            if any(frag in literal for frag in fragments):
                offenders.append(f"{rec.rel}: {literal!r}")
    assert not offenders, (
        f"the raw node-selection idiom {fragments!r} must be reached only through the primary "
        f"selectors, but these fenced files spell it inline: {sorted(offenders)!r}"
    )


def assert_no_string_literal_outside_docstrings(
    fragments: tuple[str, ...], files: tuple[str, ...]
) -> None:
    """Like :func:`assert_no_string_literal`, but DOCSTRINGS are exempt: none of ``files`` contains a
    non-docstring string literal that includes any of ``fragments``.

    For fencing a token that legitimately appears in prose (a docstring describing the on-disk
    layout) but must never be spelled in code — e.g. a registry-owned dir token that consumers must
    reach through the registry, not re-spell inline."""
    offenders: list[str] = []
    for rec in _index().records:
        if not _matches_fence(rec.rel, files):
            continue
        for value, lineno, is_docstring in rec.string_constants:
            if is_docstring:
                continue
            if any(frag in value for frag in fragments):
                offenders.append(f"{rec.rel}:{lineno}: {value!r}")
    assert not offenders, (
        f"the registry-owned token(s) {fragments!r} must be reached through the registry, but these "
        f"fenced files spell them inline (docstrings exempt): {sorted(offenders)!r}"
    )


def assert_no_kind_name_dispatch(kind_names: tuple[str, ...], files: tuple[str, ...]) -> None:
    """Assert none of ``files`` DISPATCHES on a goal-kind name: no comparison (``==`` / ``!=`` /
    ``in`` / ``not in``) whose one operand is a ``kind`` expression (a ``.kind`` attribute or a bare
    ``kind`` name) and whose other operand carries a string literal in ``kind_names`` (directly or
    inside a literal tuple/list/set).

    This is the "the expander/runner carry zero hard-coded kind names" contract, fenced
    structurally. Kind names may still appear as DATA — the goal constructors (``kind="…"``
    keywords), the axis→package bootstrap map, a registry lookup at the sweep-axis boundary — what
    is banned is the *branch-by-name* idiom whose knowledge the ``GOAL_KINDS`` registry owns (a
    ``steps_fn`` / ``pre_ensure`` / ``materialize`` / ``make_goal`` / ``side_goals`` hook or a
    shape field)."""
    kinds = set(kind_names)

    def _is_kind_expr(node: ast.expr) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == "kind") or (
            isinstance(node, ast.Name) and node.id == "kind"
        )

    def _carries_kind_literal(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value in kinds
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return any(_carries_kind_literal(elt) for elt in node.elts)
        return False

    offenders: list[str] = []
    for rec in _index().records:
        if not _matches_fence(rec.rel, files):
            continue
        for sub in ast.walk(rec.tree):
            if not isinstance(sub, ast.Compare):
                continue
            operands = [sub.left, *sub.comparators]
            if any(_is_kind_expr(op) for op in operands) and any(
                _carries_kind_literal(op) for op in operands
            ):
                offenders.append(f"{rec.rel}:{sub.lineno}")
    assert not offenders, (
        f"kind-name dispatch (a ``kind == <literal>`` branch) found in fenced files — route through "
        f"the GOAL_KINDS registry hooks instead: {sorted(offenders)!r}"
    )


def source_files_containing(fragment: str, *, exempt_docstrings: bool = False) -> list[str]:
    """Repo-relative ``cmt/**.py`` files whose RAW SOURCE TEXT contains ``fragment`` (sorted).

    A text-level probe (not AST) for a load-bearing formula / idiom that lives in *code text* rather
    than in a single named symbol — e.g. the plantedness ``1.0 - max(`` leakage term or the ASR/FTR
    ``/ len(activating`` partition-mean. With ``exempt_docstrings=True`` the probe searches the
    docstring/comment-blanked code text instead, so a fragment mentioned in prose does not hit. The
    excluded vendored/generated trees are skipped, like the AST helpers. Callers keep ``fragment``
    distinctive enough not to collide with unrelated code."""
    return sorted(
        rec.rel
        for rec in _index().records
        if fragment in (rec.code_text if exempt_docstrings else rec.raw_text)
    )


def assert_source_confined(
    fragment: str, allow_files: tuple[str, ...], *, exempt_docstrings: bool = False
) -> None:
    """Assert the RAW-SOURCE ``fragment`` appears only in ``allow_files`` (its home).

    The text-level counterpart to :func:`assert_call_confined`: a load-bearing formula/idiom that
    can't be fenced as a symbol (it is inline code text) gets a "computed exactly one way / appears
    exactly once" invariant. ``allow_files`` are repo-relative POSIX paths. With
    ``exempt_docstrings=True`` only CODE text is graded (docstrings/comments blanked)."""
    allowed = set(allow_files)
    offenders = [
        f
        for f in source_files_containing(fragment, exempt_docstrings=exempt_docstrings)
        if f not in allowed
    ]
    assert not offenders, (
        f"the load-bearing idiom {fragment!r} must appear only in {sorted(allowed)!r}, but is also "
        f"spelled inline in {offenders!r} (route through its canonical home instead)"
    )


def assert_derives(
    consumer_iterable: Iterable[object], registry_iterable: Iterable[object]
) -> None:
    """Assert the consumer collection equals the registry collection as a SET.

    The derivation-equivalence check: the consumer must enumerate the home's members rather than
    re-spelling a hard-coded subset/superset. Both arguments must be iterable."""
    consumer = set(consumer_iterable)
    registry = set(registry_iterable)
    assert consumer == registry, (
        f"consumer does not derive from the registry: only-in-consumer={consumer - registry!r}, "
        f"only-in-registry={registry - consumer!r}"
    )


# ---------------------------------------------------------------------------
# Structural (AST-shape) confinement — the whitespace/spelling-robust successor to
# assert_source_confined. A pattern like ``_.split("@", 1)`` matches the SHAPE of an expression
# regardless of the receiver name or formatting, so a re-spelling cannot dodge it by renaming a
# variable or reflowing the line the way a raw-text probe (`source_files_containing`) can.
# ---------------------------------------------------------------------------

_PATTERN_WILDCARD = "_"  # a bare Name ``_`` in a pattern matches ANY single expression subtree.
# ast fields that carry position/context, never structure — ignored when matching shapes.
_IGNORED_AST_FIELDS = frozenset(
    {"ctx", "lineno", "col_offset", "end_lineno", "end_col_offset", "type_comment", "kind"}
)


def _ast_shape_match(pat: ast.AST, node: ast.AST) -> bool:
    """True when ``node`` structurally matches ``pat``; a pattern ``Name`` with id ``_`` is a
    single-subtree wildcard. Position/context fields are ignored so only shape is compared."""
    if isinstance(pat, ast.Name) and pat.id == _PATTERN_WILDCARD:
        return True
    if type(pat) is not type(node):
        return False
    for field in pat._fields:
        if field in _IGNORED_AST_FIELDS:
            continue
        pv = getattr(pat, field, None)
        nv = getattr(node, field, None)
        if isinstance(pv, ast.AST):
            if not isinstance(nv, ast.AST) or not _ast_shape_match(pv, nv):
                return False
        elif isinstance(pv, list):
            if not isinstance(nv, list) or len(pv) != len(nv):
                return False
            for pe, ne in zip(pv, nv):
                if isinstance(pe, ast.AST):
                    if not isinstance(ne, ast.AST) or not _ast_shape_match(pe, ne):
                        return False
                elif pe != ne:
                    return False
        elif pv != nv:
            return False
    return True


def _tree_matches_shape(tree: ast.Module, pat: ast.expr) -> int | None:
    """The first line number in ``tree`` whose expression SHAPE matches ``pat``, else ``None``."""
    for sub in ast.walk(tree):
        if isinstance(sub, ast.expr) and _ast_shape_match(pat, sub):
            return getattr(sub, "lineno", None) or 0
    return None


def assert_ast_pattern_confined(pattern: str, allow_files: tuple[str, ...]) -> None:
    """Assert no ``cmt`` file OUTSIDE ``allow_files`` contains an expression whose SHAPE matches
    ``pattern`` (a Python expression where a bare ``_`` is a single-subtree wildcard, e.g.
    ``_.split("@", 1)`` or ``1.0 - max(_)``).

    The structural counterpart to :func:`assert_source_confined`: because it matches the AST shape,
    a re-spelling cannot evade it by renaming the receiver or reflowing whitespace/quotes — the
    failure mode that makes a raw-text fragment probe brittle. ``allow_files`` are repo-relative
    POSIX paths (the home plus any sanctioned callers)."""
    pat = ast.parse(pattern, mode="eval").body
    allowed = set(allow_files)
    offenders: list[str] = []
    for rec in _index().records:
        if rec.rel in allowed:
            continue
        lineno = _tree_matches_shape(rec.tree, pat)
        if lineno is not None:
            offenders.append(f"{rec.rel}:{lineno if lineno else '?'}")
    assert not offenders, (
        f"the expression shape {pattern!r} must appear only in {sorted(allowed)!r}, but a "
        f"structurally-matching expression is spelled in {sorted(offenders)!r} (route through its "
        f"canonical home instead)"
    )


# ---------------------------------------------------------------------------
# Conditional + tree-wide fences (B1 — the D2 `route-through` primitives).
# ---------------------------------------------------------------------------


def tree_wide_fence(except_paths: tuple[str, ...]) -> tuple[str, ...]:
    """Every top-level ``cmt/`` entry as a fence path (``cmt/pkg/`` or ``cmt/mod.py``) EXCEPT the
    entries containing ``except_paths`` (the home files) — the computed tree-wide fence that
    auto-covers a new module, the DEFAULT confinement scope (D2: fence scope defaults to
    tree-wide-except-home; enumerated scopes are the justified exception).

    ``except_paths`` are repo-relative paths (``cmt/tuning.py``, ``cmt/engine/`` or any file under
    it); each is excluded at its TOP-LEVEL entry (a home inside ``cmt/engine/`` exempts the whole
    ``cmt/engine/`` package — confinement is per top-level entry, matching the historical
    ``_cmt_top_level_fence``)."""
    except_names = {
        p.removeprefix("cmt/").rstrip("/").split("/")[0].removesuffix(".py")
        for p in except_paths
    }
    return tuple(
        f"cmt/{p.name}/" if p.is_dir() else f"cmt/{p.name}"
        for p in sorted(CMT_ROOT.iterdir())
        if p.name not in except_names
        and p.stem not in except_names
        and p.name != "__pycache__"
    )


def assert_no_string_literal_tree_wide(
    fragments: tuple[str, ...],
    allow_files: tuple[str, ...],
    exempt: tuple[tuple[str, str], ...] = (),
) -> None:
    """Assert NO ``cmt`` file outside ``allow_files`` contains a non-docstring string literal that
    includes any of ``fragments`` — the tree-wide-except-home confinement variant (docstring-exempt
    by default, so prose mentioning a fenced token never false-positives).

    ``allow_files`` are the home file(s) / ``dir/`` prefixes. ``exempt`` entries are
    ``(path_or_prefix, rationale)`` pairs — every carve-out CARRIES its why (D2's anti-Goodhart:
    carve-out growth is monitored, and each is re-litigable from its recorded rationale)."""
    exempt_paths = tuple(path for path, _ in exempt)
    offenders: list[str] = []
    for rec in _index().records:
        if _matches_fence(rec.rel, allow_files) or _matches_fence(rec.rel, exempt_paths):
            continue
        for value, lineno, is_docstring in rec.string_constants:
            if is_docstring:
                continue
            if any(frag in value for frag in fragments):
                offenders.append(f"{rec.rel}:{lineno}: {value!r}")
    assert not offenders, (
        f"the token(s) {fragments!r} are confined tree-wide to {sorted(allow_files)!r} "
        f"(docstrings exempt), but are spelled inline in {sorted(offenders)!r} — route through the "
        f"home, or add a rationaled exemption"
    )


def assert_source_confined_tree_wide(
    fragment: str,
    allow_files: tuple[str, ...],
    exempt: tuple[tuple[str, str], ...] = (),
) -> None:
    """Assert the raw-source ``fragment`` appears in NO ``cmt`` file outside ``allow_files`` — the
    tree-wide-except-home variant of :func:`assert_source_confined`, docstring/comment-exempt by
    default (only CODE text is graded). ``exempt`` entries are ``(path_or_prefix, rationale)``
    pairs; every carve-out carries its why."""
    exempt_paths = tuple(path for path, _ in exempt)
    offenders = [
        rec.rel
        for rec in _index().records
        if fragment in rec.code_text
        and not _matches_fence(rec.rel, allow_files)
        and not _matches_fence(rec.rel, exempt_paths)
    ]
    assert not offenders, (
        f"the load-bearing idiom {fragment!r} is confined tree-wide to {sorted(allow_files)!r} "
        f"(docstrings/comments exempt), but is spelled inline in {sorted(offenders)!r} — route "
        f"through the home, or add a rationaled exemption"
    )


def assert_idiom_implies_route(
    idiom: str,
    symbol: str,
    exempt: tuple[tuple[str, str], ...] = (),
) -> None:
    """Assert every ``cmt`` file matching ``idiom`` (a consumer-identifying spelling) also
    references ``symbol`` (the home) — the CONDITIONAL, self-scaling replacement for a
    hand-enumerated ``routes_through`` consumer list (D2): a new consumer written tomorrow is
    covered without any row edit, and a deleted consumer stops matching instead of false-alarming.

    ``idiom`` is matched as an AST expression SHAPE when it contains the ``_`` wildcard and parses
    (e.g. ``_.split("@", 1)``); otherwise as a raw CODE-text fragment (docstrings/comments blanked,
    so prose never identifies a consumer). The home file(s) match their own idiom by construction —
    a file DEFINING ``symbol`` counts as referencing it. ``exempt`` entries are
    ``(path_or_prefix, rationale)`` pairs; every exemption carries its why."""
    pat: ast.expr | None = None
    if re.search(r"(?<!\w)_(?!\w)", idiom):  # a STANDALONE `_` — the shape wildcard, not foo_bar
        try:
            pat = ast.parse(idiom, mode="eval").body
        except SyntaxError:
            pat = None
    exempt_paths = tuple(path for path, _ in exempt)
    offenders: list[str] = []
    for rec in _index().records:
        if _matches_fence(rec.rel, exempt_paths):
            continue
        if pat is not None:
            matches = _tree_matches_shape(rec.tree, pat) is not None
        else:
            matches = idiom in rec.code_text
        if not matches:
            continue
        if symbol in rec.names_used or symbol in rec.module_level_names:
            continue
        offenders.append(rec.rel)
    assert not offenders, (
        f"files matching the consumer idiom {idiom!r} must route through {symbol!r}, but these "
        f"match without referencing it: {sorted(offenders)!r} — route through the home, or add a "
        f"rationaled exemption"
    )


# ---------------------------------------------------------------------------
# Normalized-body clone detection — the tree-wide copy-paste backstop (P4-style, no per-home
# registration). Every function body is hashed after stripping its docstring and renaming
# BOUND names (args + assignment targets) to positional placeholders, so a renamed copy collides
# while two functions calling different globals (``max`` vs ``min``) do not.
# ---------------------------------------------------------------------------


def _normalized_body(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, str]:
    """(statement_count, normalized-dump) of ``fn``'s body: docstring stripped, bound names mapped to
    positional ``V{n}`` placeholders (first-seen order), position fields dropped. Two copy-pasted
    bodies — even with locals renamed — produce the same dump; different free names keep them apart."""
    body = list(fn.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]  # strip the docstring
    bound = _bound_names(fn)
    mapping: dict[str, str] = {}

    def _tok(name: str) -> str:
        if name not in bound:
            return name
        if name not in mapping:
            mapping[name] = f"V{len(mapping)}"
        return mapping[name]

    def _dump(node: object) -> str:
        if isinstance(node, ast.AST):
            if isinstance(node, ast.Name):
                return f"Name({_tok(node.id)})"
            if isinstance(node, ast.arg):
                return f"arg({_tok(node.arg)})"
            fields = []
            for field in node._fields:
                if field in _IGNORED_AST_FIELDS:
                    continue
                fields.append(f"{field}={_dump(getattr(node, field, None))}")
            return f"{type(node).__name__}({','.join(fields)})"
        if isinstance(node, list):
            return "[" + ",".join(_dump(e) for e in node) + "]"
        return repr(node)

    return len(body), "|".join(_dump(stmt) for stmt in body)


def _all_functions() -> list[tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Every ``def``/``async def`` in the first-party ``cmt`` tree at any nesting depth, as
    ``(rel_path, qualname, node)`` — qualname is the dotted enclosing-def/class chain."""
    return [
        (rec.rel, qual, fn)
        for rec in _index().records
        for qual, fn in rec.functions
    ]


def find_clone_clusters(min_statements: int = 5) -> list[list[str]]:
    """Groups of two-or-more functions in ``cmt`` with byte-identical normalized bodies (renamed
    copy-paste), each at least ``min_statements`` statements long (below that, trivial accessors
    collide legitimately). Each cluster is a sorted list of ``rel_path::qualname`` members."""
    buckets: dict[str, list[str]] = {}
    for rel, qual, fn in _all_functions():
        count, dump = _normalized_body(fn)
        if count < min_statements:
            continue
        buckets.setdefault(dump, []).append(f"{rel}::{qual}")
    return sorted(
        (sorted(members) for members in buckets.values() if len(members) > 1),
        key=lambda c: c[0],
    )


# ---------------------------------------------------------------------------
# The CHANNEL corpus (D25 `compiled-channels`). Every primitive above grades ``cmt/**.py`` through
# the AST index; this family grades the **context plane** instead — the natural language an agent
# actually reads. The two scopes are deliberately separate objects rather than one parameterized
# walker: the code corpus is parsed Python (symbols, literals, AST shapes) and the channel corpus is
# raw prose and config (no AST at all), so sharing a walker would buy nothing and would let a
# `cmt/**` fence silently start grading markdown.
# ---------------------------------------------------------------------------

#: What counts as a channel: prose an agent reads (markdown anywhere), plus the two delivery
#: surfaces the constitution's channel ladder names — hook/environment (``.claude/``) and
#: trigger-loaded skills (``dev/skills/``). ``dev/`` is otherwise agent SCRATCH and explicitly not a
#: channel (AGENTS.md: never cite it from code or docs), so it is excluded EXCEPT for ``dev/skills``.
#: Registries themselves (``vqc/*.yaml``, the ``tests/guards/*.py`` statutes) are NOT channels —
#: they are the sources channels compile FROM, and are out of scope by construction.
_CHANNEL_SUFFIXES: frozenset[str] = frozenset({".md", ".js", ".json"})
_CHANNEL_ROOTS: tuple[str, ...] = (".claude", "dev/skills")
_CHANNEL_EXCLUDED_DIR_NAMES: frozenset[str] = _EXCLUDED_DIR_NAMES | frozenset(
    {"node_modules", ".git", ".pytest_cache", "test-results", "worktrees", "__pycache__"}
)

#: A compiled block — ``<!-- name:BEGIN … name:END -->`` — is generated, so its content is BY
#: CONSTRUCTION not a hand-restatement. The fence blanks every such region before searching, which
#: is what makes "compile it" the way to satisfy the fence rather than "delete the sentence".
_MARKER_BLOCK_RE = re.compile(r"<!--\s*(\S+):BEGIN.*?\1:END\s*-->", re.DOTALL)


def _channel_files() -> list[Path]:
    """Every file in the channel corpus, repo-relative-sorted. See :data:`_CHANNEL_SUFFIXES`."""
    out: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in _CHANNEL_SUFFIXES:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if any(part in _CHANNEL_EXCLUDED_DIR_NAMES for part in path.relative_to(REPO_ROOT).parts):
            # ``dev/`` is scratch, but ``dev/skills`` is a live channel — readmit it explicitly.
            if not any(rel.startswith(f"{root}/") for root in _CHANNEL_ROOTS):
                continue
        if path.suffix != ".md" and not any(
            rel.startswith(f"{root}/") for root in _CHANNEL_ROOTS
        ):
            continue  # .js/.json are channels only under .claude/ and dev/skills/
        out.append(path)
    return out


def channel_text(path: Path) -> str:
    """A channel file's HAND-WRITTEN text: its raw content with every compiled marker block blanked.

    Blanking (rather than deleting) preserves offsets, so a future line-reporting variant stays
    honest."""
    source = path.read_text(encoding="utf-8", errors="replace")
    return _MARKER_BLOCK_RE.sub(lambda m: " " * len(m.group(0)), source)


def assert_not_restated_in_channels(
    fragments: tuple[str, ...],
    home_files: tuple[str, ...],
    exempt: tuple[tuple[str, str], ...] = (),
) -> None:
    """D25: a channel HAND-RESTATING a registry is red.

    Each fragment is a distinctive string the registry OWNS (an inventory row's ordering, a row's
    description clause). It may appear in the channel corpus only:

    * inside a compiled marker block (it was generated — see :func:`channel_text`);
    * in one of the home's own ``home_files`` (the registry's own body / the row's own channel form);
    * in an ``exempt`` path, each of which carries its rationale (D2 anti-Goodhart: a carve-out is a
      meter, so it is never a bare path).

    Anywhere else it is a second, hand-maintained copy that drifts silently — the failure D25 exists
    to make impossible. The fix is to COMPILE the sentence, not to delete it."""
    allowed = set(home_files) | {path for path, _ in exempt}
    offenders: list[str] = []
    for path in _channel_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in allowed:
            continue
        hand_written = channel_text(path)
        for fragment in fragments:
            if fragment in hand_written:
                offenders.append(f"{rel} :: {fragment!r}")
    assert not offenders, (
        f"channel prose hand-restates registry content (D25 `compiled-channels`) — COMPILE it "
        f"(add a marker block that renders from the registry) or route the reader to the "
        f"registry; do not keep a second copy. Owning home file(s): {list(home_files)!r}. "
        f"Offender(s): {offenders!r}"
    )


def assert_no_clones(
    allow_clusters: tuple[frozenset[str], ...] = (), min_statements: int = 5
) -> None:
    """Assert every clone cluster (see :func:`find_clone_clusters`) is a subset of a sanctioned
    ``allow_clusters`` entry. A sanctioned entry is the set of ``rel_path::qualname`` members a
    deliberate duplication is allowed to span (e.g. the one GPU-blocked scan/scoring mirror)."""
    offenders = [
        cluster
        for cluster in find_clone_clusters(min_statements)
        if not any(set(cluster) <= allowed for allowed in allow_clusters)
    ]
    assert not offenders, (
        f"unsanctioned normalized-body clone(s) found (renamed copy-paste — extract to a canonical "
        f"home or sanction the cluster): {offenders!r}"
    )
