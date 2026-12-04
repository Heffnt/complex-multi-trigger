"""Referent resolution — "a conformance check that can pass over nothing is not a check."

``tests/guards/test_bb_adoption_conformance.py`` maps every binding article to an
:class:`~tests.guards.test_bb_adoption_conformance.Instantiation`, whose ``implemented_by`` is
**free text**. That string was never resolved, never imported, never checked: a row reading
``implemented_by="lol"`` passed every check in the suite. The same vacuity runs deeper —
the generated-artifact suites parametrize over a regen registry, and an empty parametrize is a
pytest *warning*, not a failure, so an emptied registry would take the whole generated-or-guarded
law green over nothing. TRANSITION.md §3.1(b) required the general fix, because Phase 1 deleted
``spec/facts/`` and eight binding articles discharged through it: **an empty regen surface is red,
and every binding article's referent must resolve to a check that actually runs.**

This module is that resolution machinery. It does not decide *what* an article should point at —
that was Phase 1's re-point — it decides whether what an article points at **exists and executes**.

Three graded questions, so a failure names which one it is:

1. :func:`extract` — does the string name anything at all? (Zero referents = the ``"lol"`` case.)
2. :func:`resolve` — does each named thing EXIST? A repo path must be a real file; a dotted
   ``module.symbol`` whose module is real must have that symbol. (A dot inside ordinary prose is
   not a broken referent, so an unknown head module is skipped rather than failed — the bar is
   tight where it can be tight and silent where it cannot.)
3. :attr:`Resolved.executable` — does at least one referent name machinery that RUNS (a ``.py``
   file, a code symbol) rather than a statute document? A row pointing only at prose discharges
   an article with prose, which is the failure mode §3.1 is about.

Plus the vacuity check proper: a resolved symbol that is a **sized container** must be non-empty
(:func:`resolve`). This is what makes ``regen.COMPILED_CHANNELS = ()`` red through C6's own
instantiation row, rather than merely through a hand-written special case.

Resolution is **structural** (AST) for the tree at large — no import, no side effects, no torch —
and additionally **runtime** for ``tests/guards/`` modules, which the suite already imports and
which is where the sized-container evidence lives.

The referent kinds are a registry (:data:`REFERENT_KINDS`, C7): a new referent spelling is one row,
and each row carries its own witness/counterexample so a kind that matches nothing (dead) or
everything (tautology) is red at registration (D4 anti-Goodhart, D8).
"""
from __future__ import annotations

import ast
import importlib
import re
from collections.abc import Sized
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tests.guards.home_guards import REPO_ROOT

# The tracked source trees a referent may name. Spelled once, here (D3).
_SEARCH_DIRS: tuple[str, ...] = ("cmt", "tests", "spec", "vqc", "tools", "sweeps")
_SOURCE_SUFFIXES: tuple[str, ...] = (".py", ".md", ".yaml", ".yml", ".json", ".toml", ".ini", ".txt")
# Where a bare SHOUTING registry name may live, and which of those are IMPORT-SAFE (pure-python
# statute modules the suite already imports) for the runtime sized-container check.
_REGISTRY_DIRS: tuple[str, ...] = ("tests/guards/", "tests/faults/", "cmt/")
_IMPORT_SAFE_DIRS: tuple[str, ...] = ("tests/guards/", "tests/faults/")


@dataclass(frozen=True)
class ReferentKind:
    """One spelling in which an ``implemented_by`` string can name its enforcement.

    ``executable`` — whether this kind names machinery that RUNS (as opposed to a statute doc).
    ``witness`` / ``counterexample`` — the row's own D8 witnesses, verified at registration.
    """

    id: str
    catches: str
    pattern: re.Pattern[str]
    executable: bool
    added: str
    witness: str
    counterexample: str

    def __post_init__(self) -> None:
        for name in ("id", "catches", "added", "witness", "counterexample"):
            if not getattr(self, name):
                raise ValueError(f"ReferentKind {self.id!r}: field {name!r} must be non-empty")


# Order is EVALUATION order: earlier kinds consume their matches first (the matched span is masked
# out before the next kind runs), so `tests/guards/regen.py` is a path and never a dotted symbol.
REFERENT_KINDS: tuple[ReferentKind, ...] = (
    ReferentKind(
        id="source-path",
        catches="a repo-relative (or bare-basename) file naming the enforcement",
        pattern=re.compile(
            r"\b(?:[\w.-]+/)*[\w.-]+\.(?:py|md|ya?ml|json|toml|ini|txt)\b"
        ),
        executable=False,  # refined per referent: a `.py` path IS executable (see _classify)
        added="2026-07-26",
        witness="tests/guards/canonical_homes.py HOMES + test_bb_canonical_homes.py",
        counterexample="the load-bearing suite and per-test witnesses",
    ),
    ReferentKind(
        id="code-symbol",
        catches="a dotted `module.symbol` (optionally `module.Class.method`) naming the check",
        pattern=re.compile(
            r"\b([a-z_][a-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)(?:\.([A-Za-z_][A-Za-z0-9_]*))?\b"
        ),
        executable=True,
        added="2026-07-26",
        witness="regen.COMPILED_CHANNELS parametrization + home_guards.assert_not_restated_in_channels",
        counterexample="a hand-maintained descent map with no code behind it",
    ),
    ReferentKind(
        id="registry-name",
        catches="a bare SHOUTING registry name (`HOMES`, `TARGETS`, `CANON`)",
        pattern=re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b"),
        executable=True,
        added="2026-07-26",
        witness="the HOMES coverage partition plus the VOCABULARY ban fences",
        counterexample="an audit-rung judgment with no deterministic guard by design",
    ),
    ReferentKind(
        id="module-name",
        catches="a bare module basename naming the check (`test_bb_canonical_homes`, `home_guards`)",
        # Requires an underscore: an English word in prose is never mistaken for a module, while
        # every module this tree names in an instantiation string carries one.
        pattern=re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"),
        executable=True,
        added="2026-07-26",
        witness="test_bb_canonical_homes conformance tests + test_bb_canon shape witnesses",
        counterexample="an audit-rung judgment with no deterministic guard by design",
    ),
)


@dataclass(frozen=True)
class Referent:
    """One token extracted from an ``implemented_by`` string."""

    kind: str
    text: str


@dataclass(frozen=True)
class Resolved:
    """A referent, resolved. ``target`` is the repo-relative path or dotted name it resolved to."""

    referent: Referent
    target: str
    executable: bool


# ---------------------------------------------------------------------------
# The tree index — derived, never enumerated (D3).
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _tree_index() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """``(basename -> repo-relative paths, module-basename -> repo-relative .py paths)``.

    Derived by walking the tracked source dirs. Fails loud on an empty index (C3): an index over
    nothing would make every referent "unresolvable-but-skipped", i.e. would fail open."""
    by_basename: dict[str, list[str]] = {}
    by_module: dict[str, list[str]] = {}
    for top in _SEARCH_DIRS:
        root = REPO_ROOT / top
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in _SOURCE_SUFFIXES:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            by_basename.setdefault(path.name, []).append(rel)
            if path.suffix == ".py":
                by_module.setdefault(path.stem, []).append(rel)
    if not by_module:
        raise AssertionError(
            f"the referent tree index is empty over {_SEARCH_DIRS} — resolution would fail OPEN "
            f"(every referent silently unknown); the index must be non-vacuous (C3)"
        )
    return (
        {k: tuple(sorted(v)) for k, v in by_basename.items()},
        {k: tuple(sorted(v)) for k, v in by_module.items()},
    )


@lru_cache(maxsize=None)
def _module_toplevel_names(rel_path: str) -> frozenset[str]:
    """Every module-level name bound in a ``.py`` file, by AST — no import, no side effects."""
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return frozenset(names)


@lru_cache(maxsize=None)
def _class_member_names(rel_path: str, class_name: str) -> frozenset[str]:
    """Every name bound in a class body (methods, class attributes), by AST."""
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    names.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name):
                            names.add(tgt.id)
    return frozenset(names)


# ---------------------------------------------------------------------------
# Extraction and resolution.
# ---------------------------------------------------------------------------


def extract(text: str) -> tuple[Referent, ...]:
    """Every referent token in ``text``, in registry (evaluation) order.

    Each kind's matches are masked out before the next kind runs, so a path is never re-read as a
    dotted symbol."""
    remaining = text
    found: list[Referent] = []
    for kind in REFERENT_KINDS:
        spans: list[tuple[int, int]] = []
        for match in kind.pattern.finditer(remaining):
            found.append(Referent(kind=kind.id, text=match.group(0)))
            spans.append(match.span())
        chars = list(remaining)
        for start, end in spans:
            for i in range(start, end):
                chars[i] = " "
        remaining = "".join(chars)
    return tuple(found)


def _resolve_path(token: str) -> str | None:
    """A repo-relative path, or a bare basename resolved through the index. ``None`` if absent."""
    if (REPO_ROOT / token).exists():
        return token
    if "/" not in token:
        hits = _tree_index()[0].get(token, ())
        if len(hits) >= 1:
            return hits[0]
    return None


def _resolve_symbol(token: str) -> tuple[str | None, bool]:
    """Resolve ``module.symbol[.attr]``.

    Returns ``(target, is_referent)``. ``is_referent`` is False when the head is not a module in
    the tree — ordinary prose containing a dot is not a broken referent, so it is skipped rather
    than failed. When the head IS a module, a missing symbol resolves to ``None`` and is RED."""
    parts = token.split(".")
    module_paths = _tree_index()[1].get(parts[0], ())
    if not module_paths:
        return (None, False)
    rel = module_paths[0]
    if parts[1] not in _module_toplevel_names(rel):
        return (None, True)
    if len(parts) == 3 and parts[2] not in _class_member_names(rel, parts[1]):
        return (None, True)
    _assert_container_non_vacuous(rel, parts[1], token)
    return (f"{rel}::{'.'.join(parts[1:])}", True)


@lru_cache(maxsize=1)
def _registry_index() -> dict[str, str]:
    """``SHOUTING_NAME -> the first repo-relative module binding it`` over the guard + product
    trees. Derived by AST walk (D3), cached once per session."""
    index: dict[str, str] = {}
    for paths in _tree_index()[1].values():
        for rel in paths:
            if not rel.startswith(_REGISTRY_DIRS):
                continue
            for name in _module_toplevel_names(rel):
                if name.isupper() and len(name) >= 4 and name not in index:
                    index[name] = rel
    return index


def _resolve_registry(token: str) -> tuple[str | None, bool]:
    """A bare SHOUTING name bound at module level somewhere in the guard/product tree.

    Not-found is SKIPPED, not failed: prose is full of acronyms (``GPU``, ``AUROC``, ``SSOT``) and
    a registry name is only ever positive evidence."""
    rel = _registry_index().get(token)
    if rel is None:
        return (None, False)
    _assert_container_non_vacuous(rel, token, token)
    return (f"{rel}::{token}", True)


def _assert_container_non_vacuous(rel: str, symbol: str, token: str) -> None:
    """A resolved ``tests/guards/`` symbol that is a SIZED CONTAINER must be non-empty.

    This is the general form of "an empty ``regen`` target set is red" (§3.1(b)): the parametrized
    suites that discharge C6/D3/D10 draw their cases from these registries, and an empty registry
    takes them green over nothing. Restricted to ``tests/guards/`` because those modules are
    import-safe (the suite already imports them all) — no product import, no torch."""
    if not rel.startswith(_IMPORT_SAFE_DIRS) or not rel.endswith(".py"):
        return
    dotted = rel[: -len(".py")].replace("/", ".")
    try:
        module = importlib.import_module(dotted)
    except Exception:  # pragma: no cover — a guard module that cannot import is red elsewhere
        return
    value = getattr(module, symbol, None)
    if isinstance(value, Sized) and not isinstance(value, (str, bytes)) and len(value) == 0:
        raise AssertionError(
            f"referent {token!r} resolves to {dotted}.{symbol}, which is an EMPTY collection — a "
            f"check parametrized from it passes over nothing, which is not a check (§3.1(b))"
        )


def resolve(text: str) -> tuple[tuple[Resolved, ...], tuple[Referent, ...]]:
    """``(resolved, unresolvable)`` for every referent in ``text``.

    An entry in ``unresolvable`` is RED: it names a path or a real module's symbol that does not
    exist. Tokens that are not referents at all (prose with a dot, an acronym) appear in neither
    tuple."""
    resolved: list[Resolved] = []
    unresolvable: list[Referent] = []
    for ref in extract(text):
        if ref.kind == "source-path":
            target = _resolve_path(ref.text)
            if target is None:
                unresolvable.append(ref)
            else:
                resolved.append(Resolved(ref, target, executable=target.endswith(".py")))
        elif ref.kind == "code-symbol":
            target, is_referent = _resolve_symbol(ref.text)
            if target is None:
                if is_referent:
                    unresolvable.append(ref)
            else:
                resolved.append(Resolved(ref, target, executable=True))
        elif ref.kind == "registry-name":
            target, _ = _resolve_registry(ref.text)
            if target is not None:
                resolved.append(Resolved(ref, target, executable=True))
        else:  # module-name — lenient (positive evidence only; prose is not a broken referent)
            hits = _tree_index()[1].get(ref.text, ())
            if hits:
                resolved.append(Resolved(ref, hits[0], executable=True))
    return tuple(resolved), tuple(unresolvable)


def executable_referents(text: str) -> tuple[Resolved, ...]:
    """The resolved referents that name machinery which RUNS (a ``.py`` file or a code symbol)."""
    resolved, _ = resolve(text)
    return tuple(r for r in resolved if r.executable)
