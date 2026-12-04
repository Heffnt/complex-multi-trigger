"""Dead-code triage over the live ``cmt`` tree (VQC B13b; C4 `live-tree`).

A module-level PUBLIC symbol (no ``_`` prefix) whose only references live in its own defining
file is **dead-code-suspect**: unreachable/unreferenced code the tree teaches an agent to imitate
(A2) and that pollutes every context window it enters (A1). This module is the TRIAGE tool behind
the ``test_bb_dead_code.py`` gate — run it to list suspects, classified into the legitimate
"referenced-elsewhere-than-a-plain-call" classes the gate allow-lists structurally:

* **homed** — a symbol named in a ``HOMES`` row's ``symbols`` (a fenced canonical home): live
  knowledge by construction — the registry gives it a home + a guard (derived from ``HOMES``, not a
  hand list). Catches symbols reached by string-keyed dispatch a name/import probe cannot see.
* **facade** — a symbol re-exported through the ``cmt.tom_quest`` facade surface
  (``cmt/tom_quest/__init__.py`` ``__all__``): the single versioned display API (AGENTS.md).
* **reexport** — a symbol re-exported from an ``__init__.py`` (a package's public surface).
* **cli** — a symbol reached only under a ``__main__`` entry point (a ``python -m`` CLI leaf).
* **registry** — a symbol reached by a registration side-effect (a ``@register`` decorator or a
  ``register(...)`` call), so no direct reference names it.
* **internal** — a symbol USED within its own defining module (a Load-use in its home file) but
  nowhere else: reachable, hence not dead — an encapsulation smell (should-be-private) at most,
  out of a dead-code gate's scope. Reported, never gated.
* **test-only** — referenced ONLY under ``tests/`` (a public symbol only the suite consumes is a
  suspect too, D8's spirit — reported separately, never gated: a test-only symbol may be a genuine
  seam the suite pins).

Everything not in one of those classes and not referenced anywhere is **truly dead** — the gate's
domain. References are collected from BOTH ``cmt/`` and ``tests/`` and count every channel an agent
reaches a symbol by: a bare name / attribute / call, a ``from … import`` (re-export included), and
an ``__all__`` string entry — so a re-export is a live consumer, not a false positive.

Registry-member liveness (a registered dataset/defense/tuning member that no sweep YAML names) is
NOT death: sweeps toggle members by commenting (a standing constraint). Those are reported by the
registry's own ``available()`` and the D4 conformance suites parametrized from it, never by this
tool.
"""
from __future__ import annotations

import ast
import functools
from dataclasses import dataclass
from pathlib import Path

from tests.guards.home_guards import (
    CMT_ROOT,
    REPO_ROOT,
    TreeIndex,
    _is_excluded,
    _index,
    build_index,
)

TESTS_ROOT: Path = REPO_ROOT / "tests"


def _tests_files() -> list[Path]:
    """Every first-party ``tests/**.py`` file (the second reference source — a public symbol only
    the suite consumes is still a suspect, reported apart from the truly-dead set)."""
    return [p for p in sorted(TESTS_ROOT.rglob("*.py")) if not _is_excluded(p)]


@functools.lru_cache(maxsize=1)
def _tests_index() -> TreeIndex:
    """The ``tests/**.py`` mirror of ``home_guards._index()`` (B1): one parse per test file per
    process, memoized. The reference pass (:func:`_external_reference_files`) reads both this and
    the ``cmt/`` index's already-parsed trees instead of re-reading and re-parsing every file a
    second time."""
    return build_index(_tests_files())


def _referenced_names(tree: ast.AST) -> set[str]:
    """Every name a file USES a symbol by — a **Load**-context ``Name`` (an assignment TARGET, a
    ``Store``, is the definition, not a use, so it is excluded — otherwise every constant would
    "reference" itself and no unused constant could be found), an ``Attribute`` / ``Call``, a
    ``from … import name`` (a re-export counts as a use — the failure mode of a naive names-only
    probe), and a string entry of a top-level ``__all__``."""
    out: set[str] = set()
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Name):
            if not isinstance(sub.ctx, ast.Store):
                out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.ImportFrom):
            for alias in sub.names:
                out.add(alias.name)
    for node in getattr(tree, "body", []):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            value = getattr(node, "value", None)
            if isinstance(value, (ast.List, ast.Tuple)):
                for elt in value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        out.add(elt.value)
    return out


def _reaches_main_only(rel: str, symbol: str) -> bool:
    """True when ``symbol``'s only references within its own defining file sit under an
    ``if __name__ == "__main__"`` guard (a ``python -m`` CLI leaf) — a same-file-only symbol that
    is nonetheless the module's entry point, not dead."""
    tree = _index().by_rel[rel].tree
    main_names: set[str] = set()
    other_names: set[str] = set()
    for node in tree.body:
        is_main = (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and any(
                isinstance(op, ast.Name) and op.id == "__name__"
                for op in [node.test.left, *node.test.comparators]
            )
        )
        bucket = main_names if is_main else other_names
        bucket |= _referenced_names(node)
    return symbol in main_names and symbol not in other_names


def _is_registry_member(rel: str, symbol: str) -> bool:
    """True when ``symbol`` (a class/func) is registered by a side effect — a ``@register…``
    decorator or being passed to a ``register…(…)`` call in its own file — so no reference names
    it directly. A structural heuristic (the decorator/call spelling), not a hand list."""
    tree = _index().by_rel[rel].tree

    def _reg_name(name: str) -> bool:
        return "register" in name.lower()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name != symbol:
                continue
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(target, ast.Name) and _reg_name(target.id):
                    return True
                if isinstance(target, ast.Attribute) and _reg_name(target.attr):
                    return True
        if isinstance(node, ast.Call):
            fn = node.func
            reg_call = (isinstance(fn, ast.Name) and _reg_name(fn.id)) or (
                isinstance(fn, ast.Attribute) and _reg_name(fn.attr)
            )
            if reg_call and any(
                isinstance(a, ast.Name) and a.id == symbol for a in node.args
            ):
                return True
    return False


def _facade_all() -> frozenset[str]:
    """The ``cmt.tom_quest`` facade surface — the ``__all__`` of ``cmt/tom_quest/__init__.py``
    (structural, derived from the file, never a hand list): the single versioned display API the
    tom.quest repo imports (AGENTS.md — the one-facade invariant)."""
    init = CMT_ROOT / "tom_quest" / "__init__.py"
    if not init.is_file():
        return frozenset()
    tree = ast.parse(init.read_text(encoding="utf-8"), filename=str(init))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            value = getattr(node, "value", None)
            if isinstance(value, (ast.List, ast.Tuple)):
                return frozenset(
                    e.value for e in value.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)
                )
    return frozenset()


@dataclass(frozen=True)
class Suspect:
    """One dead-code-suspect public symbol and the class the triage assigns it."""

    symbol: str
    home: str  # repo-relative defining file (first, when defined in >1)
    verdict: str  # homed | facade | reexport | cli | registry | internal | test-only | DEAD


# The __init__-reexport class: a symbol imported/exported by ANY cmt __init__.py — a package's
# public surface. Computed structurally from the from-imports + __all__ of every __init__.py.
def _init_reexports() -> frozenset[str]:
    out: set[str] = set()
    for rec in _index().records:
        if not rec.rel.endswith("__init__.py"):
            continue
        out |= _referenced_names(rec.tree)
    return frozenset(out)


def _homed_symbols() -> frozenset[str]:
    """Every symbol named in a ``HOMES`` row's ``symbols`` — a fenced canonical home is live
    knowledge by construction (its guard proves it clean, its map row documents it). Derived from
    the registry, so a new home rescues its symbols without a hand edit."""
    from tests.guards.canonical_homes import HOMES

    return frozenset(sym for home in HOMES for sym in home.symbols)


def _public_module_symbols() -> dict[str, tuple[str, ...]]:
    """Every PUBLIC module-level symbol (no ``_`` prefix) → its defining ``cmt`` file(s). Dunder
    names (``__all__`` / ``__version__`` …) are module machinery, not API — excluded."""
    out: dict[str, tuple[str, ...]] = {}
    for symbol, files in _index().defining.items():
        if symbol.startswith("_"):
            continue
        out[symbol] = files
    return out


def _external_reference_files() -> dict[str, set[str]]:
    """``symbol -> every cmt/ + tests/ file that references it`` (names, from-imports, __all__).

    Routed through the shared parse-index engine (B1): both ``cmt/`` (``home_guards._index()``)
    and ``tests/`` (:func:`_tests_index`) are parsed exactly ONCE per process — this walks their
    already-parsed ``FileRecord.tree`` objects rather than re-reading and re-parsing every file a
    second time on every ``triage()`` call."""
    refs: dict[str, set[str]] = {}
    for rec in (*_index().records, *_tests_index().records):
        for name in _referenced_names(rec.tree):
            refs.setdefault(name, set()).add(rec.rel)
    return refs


def triage() -> list[Suspect]:
    """Every public module-level ``cmt`` symbol with ZERO references outside its defining file,
    classified. Sorted by (verdict, symbol) — DEAD first is the gate's concern."""
    refs = _external_reference_files()
    facade = _facade_all()
    reexports = _init_reexports()
    homed = _homed_symbols()
    suspects: list[Suspect] = []
    for symbol, homes in sorted(_public_module_symbols().items()):
        home_set = set(homes)
        referencing = refs.get(symbol, set())
        cmt_external = {r for r in referencing if r.startswith("cmt/")} - home_set
        if cmt_external:
            continue  # a live cmt consumer elsewhere — not a suspect
        test_refs = {r for r in referencing if r.startswith("tests/")}
        used_in_home = bool(referencing & home_set)  # a Load-use in its own file (reachable)
        if symbol in homed:
            verdict = "homed"
        elif symbol in facade:
            verdict = "facade"
        elif symbol in reexports:
            verdict = "reexport"
        elif any(_reaches_main_only(h, symbol) for h in homes):
            verdict = "cli"
        elif any(_is_registry_member(h, symbol) for h in homes):
            verdict = "registry"
        elif used_in_home:
            verdict = "internal"  # used within its own module — reachable, not dead
        elif test_refs:
            verdict = "test-only"
        else:
            verdict = "DEAD"  # a Load-use exists nowhere — genuinely unreachable (C4)
        suspects.append(Suspect(symbol=symbol, home=homes[0], verdict=verdict))
    return sorted(suspects, key=lambda s: (s.verdict != "DEAD", s.verdict, s.symbol))


def truly_dead() -> list[Suspect]:
    """The gate's domain: suspects the triage could not explain (verdict ``DEAD``)."""
    return [s for s in triage() if s.verdict == "DEAD"]


def _report() -> str:
    suspects = triage()
    by_verdict: dict[str, list[Suspect]] = {}
    for s in suspects:
        by_verdict.setdefault(s.verdict, []).append(s)
    lines = [f"dead-code triage: {len(suspects)} public symbol(s) with no external cmt reference"]
    for verdict in (
        "DEAD", "test-only", "internal", "registry", "cli", "reexport", "facade", "homed",
    ):
        group = by_verdict.get(verdict, [])
        lines.append(f"\n## {verdict} ({len(group)})")
        for s in group:
            lines.append(f"  {s.symbol:<40} {s.home}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(_report())
