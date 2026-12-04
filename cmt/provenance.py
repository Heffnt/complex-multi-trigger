"""Method PACKAGING — where each method kind keeps its per-paper packages, and how a package's
declared citation is resolved.

**This module no longer owns attribution content.** Who to credit lives in ONE place,
:mod:`cmt.citations` (a registry of works keyed by slug); a package declares a *reference* to a slug
with a module-level ``paper = Citation("<slug>")`` in its recipe module. What survives here is the
packaging map — which directory holds which kind's paper packages, what the recipe module is called,
and the explicit dotted import prefix — plus the resolver that walks it.

The five hand-synced surfaces this replaced (TRANSITION §4.7): 76 per-package ``paper.toml``
manifests (14 of them under ``probe/`` read by NOTHING — ``probe`` was not even in the kind map),
53 in-code ``Attribution(...)`` constructions, the 14 trigger methods carrying BOTH (``cgba``'s two
copies had already drifted to *different citation strings for the same paper*), the tab-separated
``reference_repos/paper_links.md``, and prose docstrings. The manifest's only non-free-text field was
``provides``, which was *derived* by a ``derive_provides`` scan — a hand-maintained copy of a
computable fact, i.e. a C6 `generated-or-guarded` violation with extra steps. Both are gone.

Torch-free: reads only the directory tree plus :mod:`cmt.citations` (stdlib + AST), so the packaging
guards stay ``pytest -m "not gpu"`` tests.
"""
from __future__ import annotations

from pathlib import Path

from cmt.citations import Citation, Reference, declared_citations

_ROOT = Path(__file__).resolve().parent
_METHODS = _ROOT / "methods"

# Where each kind keeps its per-paper packages, the recipe-module basename inside each, and the
# EXPLICIT dotted import prefix for that kind's package (R19: the prefix is a literal per kind, never
# derived from ``package_dir.parent.name`` — the nested ``cmt.methods.*`` layout would drop the
# ``methods.`` segment otherwise).
#
# ``probe`` is HERE now. It was absent while the manifest was the mechanism, which is precisely why
# its 14 ``paper.toml`` files were read by nothing at all — an orphaning a code-side declaration
# cannot reproduce, because the declaration is validated where the method registers.
_KIND_ROOTS: dict[str, tuple[Path, str, str]] = {
    "defense": (_METHODS / "defenses", "defense", "cmt.methods.defenses"),
    "interp": (_METHODS / "interp", "interp", "cmt.methods.interp"),
    "probe": (_METHODS / "probe" / "papers", "paper", "cmt.methods.probe.papers"),
    "optimize": (_METHODS / "optimize" / "papers", "paper", "cmt.methods.optimize.papers"),
    "scan": (_METHODS / "scan" / "papers", "paper", "cmt.methods.scan.papers"),
    "poisoning": (_METHODS / "poisoning", "method", "cmt.methods.poisoning"),
}

#: The kinds whose citation is declared MODULE-level in the recipe module (one package = one work).
#: ``interp`` is not here: a single families-tier module (``attention.py`` / ``lens.py`` / …) hosts
#: several methods from DIFFERENT papers, so interp declares its citation PER METHOD, on the class.
_PACKAGE_KINDS = ("defense", "probe", "scan", "optimize", "poisoning")


def _is_paper_package(d: Path, recipe_basename: str) -> bool:
    return (
        d.is_dir()
        and not d.name.startswith("_")
        and not d.name.startswith(".")
        and (d / f"{recipe_basename}.py").exists()
    )


def paper_packages(kind_root: str) -> list[Path]:
    """The per-paper package directories under a kind root (excludes ``_``-scaffolding).

    Defined for every kind in :data:`_KIND_ROOTS` — the import-DAG guards enumerate interp packages
    here too, even though interp's citation is per-method rather than per-package."""
    root, recipe, _prefix = _KIND_ROOTS[kind_root]
    if not root.exists():
        return []
    return [d for d in sorted(root.iterdir()) if _is_paper_package(d, recipe)]


def package_kinds() -> tuple[str, ...]:
    """The kinds whose citation is declared module-level in the recipe module."""
    return _PACKAGE_KINDS


def recipe_module_path(kind_root: str, package: Path) -> Path:
    """The recipe module inside a paper package (``defense.py`` / ``paper.py`` / ``method.py``)."""
    return package / f"{_KIND_ROOTS[kind_root][1]}.py"


def package_citation(kind_root: str, package: Path) -> Citation | None:
    """The ``paper = Citation(...)`` a paper package's recipe module declares, or ``None``.

    ``None`` is the defect the packaging guard asserts against — the successor of "this package has a
    recipe but no ``paper.toml``". Resolved by source inspection
    (:func:`cmt.citations.declared_citations`), never by import, so reading a package's credit never
    loads torch."""
    rel = recipe_module_path(kind_root, package)
    refs: tuple[Reference, ...] = declared_citations(rel.parent)
    for r in refs:
        if r.scope == "" and r.path.endswith(f"/{rel.name}"):
            return r.citation
    return None
