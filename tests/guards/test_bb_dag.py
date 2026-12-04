"""The TOTAL layer-DAG checker (constitution D5 ``declared-edges``; work order B7).

Walks every ``Import``/``ImportFrom`` in the B1 parse index (one parse per file per run), resolves
each target that lives under ``cmt`` (absolute or relative) to its node via the statute's prefix
table, and asserts every inter-node edge is declared in ``tests/guards/dag.py`` — with a wart edge
additionally confined to its sanctioned importer files. Imports under ``if TYPE_CHECKING:`` are
exempt (runtime-edge semantics; see the statute's docstring). Stdlib/third-party imports are out
of scope: the subprocess import-boundary tests (``tests/sweep/test_bb_import_boundary.py``) keep
policing process-level behavior (torch-freedom, lazy-sibling hygiene) that a static walk cannot
see — the two are complementary, never substitutes.

The witness negatives (D4 anti-Goodhart: a checker that cannot fail is ceremony) run the same
extraction + assertion logic over synthetic ``ast.parse``'d modules: an undeclared edge, a
restricted edge from an unsanctioned file, and the TYPE_CHECKING exemption are each demonstrated.
"""
from __future__ import annotations

import ast

from tests.guards.dag import (
    ALLOWED_EDGES,
    EDGE_RATIONALE,
    NODES,
    RESTRICTED_TO,
    node_of,
    node_of_module,
    render_dag,
)
from tests.guards.home_guards import _index

# --------------------------------------------------------------------------------------------
# Edge extraction (runtime-edge semantics over one file's AST).
# --------------------------------------------------------------------------------------------


def _is_type_checking_test(test: ast.expr) -> bool:
    """True for ``if TYPE_CHECKING:`` / ``if typing.TYPE_CHECKING:`` guards."""
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _importer_components(rel: str) -> tuple[tuple[str, ...], bool]:
    """The importing module's dotted components and whether it is a package ``__init__``."""
    components = rel[: -len(".py")].split("/")
    if components[-1] == "__init__":
        return tuple(components[:-1]), True
    return tuple(components), False


def _import_targets(tree: ast.Module, rel: str) -> list[tuple[int, str]]:
    """Every RUNTIME cmt-internal import in ``tree`` as ``(lineno, dotted_target)``.

    Relative imports resolve against the importing file's package. ``from X import a`` records the
    per-alias candidate ``X.a`` so submodule imports (``from cmt import config`` / ``from
    cmt.methods import base``) land on the right node; a trailing symbol name is harmless to the
    prefix mapping (the discriminating components sit at depth 1-2). TYPE_CHECKING-guarded imports
    are skipped (their ``orelse`` runtime fallback is still walked).
    """
    mod_components, is_pkg = _importer_components(rel)
    out: list[tuple[int, str]] = []

    def _collect(nodes: list[ast.AST]) -> None:
        for child in nodes:
            if isinstance(child, ast.If) and _is_type_checking_test(child.test):
                _collect(list(child.orelse))  # the runtime fallback branch still counts
                continue
            if isinstance(child, ast.Import):
                for alias in child.names:
                    out.append((child.lineno, alias.name))
            elif isinstance(child, ast.ImportFrom):
                if child.level == 0:
                    base = tuple(child.module.split(".")) if child.module else ()
                else:
                    pkg = mod_components if is_pkg else mod_components[:-1]
                    drop = child.level - 1
                    base = pkg[: len(pkg) - drop] if drop else pkg
                    if child.module:
                        base = base + tuple(child.module.split("."))
                for alias in child.names:
                    out.append((child.lineno, ".".join(base + (alias.name,))))
            else:
                _collect(list(ast.iter_child_nodes(child)))

    _collect(list(ast.iter_child_nodes(tree)))
    return [(lineno, target) for lineno, target in out if node_of_module(target) is not None]


def _violations(tree: ast.Module, rel: str) -> list[str]:
    """The undeclared-edge failure messages for one file (empty when every edge is sanctioned)."""
    src = node_of(rel)
    messages: list[str] = []
    for lineno, target in _import_targets(tree, rel):
        dst = node_of_module(target)
        assert dst is not None  # filtered in _import_targets
        if dst == src:
            continue  # intra-node imports are free
        edge = (src, dst)
        restricted = RESTRICTED_TO.get(edge)
        if edge in ALLOWED_EDGES and (restricted is None or rel in restricted):
            continue
        confinement = (
            f" (edge exists but is restricted to {sorted(restricted)})" if restricted else ""
        )
        messages.append(
            f"{rel}:{lineno} imports {target} -> undeclared layer edge {src} -> {dst}"
            f"{confinement}. Fix: declare the edge in tests/guards/dag.py WITH rationale — a "
            "sanction entry (D5) — or remove the import."
        )
    return messages


# --------------------------------------------------------------------------------------------
# The total checker.
# --------------------------------------------------------------------------------------------


def test_every_cmt_import_edge_is_declared() -> None:
    """D5: EVERY inter-node import edge in the live tree appears in the adjacency statute."""
    failures: list[str] = []
    for rec in _index().records:
        failures.extend(_violations(rec.tree, rec.rel))
    assert not failures, (
        f"{len(failures)} undeclared layer edge(s) — the DAG statute (tests/guards/dag.py) is "
        "total; every inter-node import must be a declared, rationale-carrying edge:\n"
        + "\n".join(failures)
    )


def test_node_of_is_total_over_the_live_tree() -> None:
    """Every first-party cmt file maps to a declared node (a new top-level package must either
    join the prefix table as its own layer or deliberately fold into core)."""
    for rec in _index().records:
        node = node_of(rec.rel)
        assert node in NODES, f"{rec.rel} maps to undeclared node {node!r}"


# --------------------------------------------------------------------------------------------
# Statute well-formedness (the statute is data; keep the data coherent).
# --------------------------------------------------------------------------------------------


def test_statute_is_well_formed() -> None:
    for src, dst in ALLOWED_EDGES:
        assert src in NODES and dst in NODES, f"edge ({src!r}, {dst!r}) names an unknown node"
        assert src != dst, f"self-edge ({src!r}, {dst!r}) is meaningless (intra-node is free)"
        assert EDGE_RATIONALE[(src, dst)].strip(), f"edge ({src!r}, {dst!r}) has empty rationale"
    for edge, files in RESTRICTED_TO.items():
        assert edge in ALLOWED_EDGES, f"RESTRICTED_TO names undeclared edge {edge!r}"
        assert files, f"RESTRICTED_TO[{edge!r}] is empty (use edge removal, not an empty set)"
        for rel in files:
            assert node_of(rel) == edge[0], (
                f"RESTRICTED_TO[{edge!r}] names {rel!r}, which lives in node "
                f"{node_of(rel)!r}, not the edge's importer node {edge[0]!r}"
            )
    live = {rec.rel for rec in _index().records}
    for edge, files in RESTRICTED_TO.items():
        stale = sorted(f for f in files if f not in live)
        assert not stale, f"RESTRICTED_TO[{edge!r}] names files not in the live tree: {stale}"


# --------------------------------------------------------------------------------------------
# Witness negatives: the checker demonstrably catches what it exists to catch.
# --------------------------------------------------------------------------------------------


def test_witness_undeclared_edge_is_red() -> None:
    """A hypothetical cmt.analysis import from an engine-node file yields ("engine", "analysis")
    and the assertion logic rejects it."""
    tree = ast.parse("from cmt.analysis import tidy\n")
    rel = "cmt/engine/scratch.py"
    edges = [
        (node_of(rel), node_of_module(target)) for _, target in _import_targets(tree, rel)
    ]
    assert edges == [("engine", "analysis")]
    assert ("engine", "analysis") not in ALLOWED_EDGES
    messages = _violations(tree, rel)
    assert len(messages) == 1 and "engine -> analysis" in messages[0]


def test_witness_restricted_edge_is_confined() -> None:
    """A RESTRICTED_TO edge is sanctioned ONLY from its named importer files; the identical import
    from any other file in the same node is red.

    Re-pointed 2026-07-26: this witness used to ride the ``core -> datagen`` wart, whose two
    importers both left in TRANSITION.md Phase 1 (api_backend.py deleted with model-backed judging;
    cor.py re-pointed at the core presence home it was reaching through datagen to fetch). The
    claim is about CONFINEMENT, not about any one edge, so it now rides a live restricted edge —
    ``methods.probe -> methods.scan``, sanctioned only for the strip and parafuzz shared kernels.
    """
    tree = ast.parse("from cmt.methods.scan.infra.context import ScanContext\n")
    assert _violations(tree, "cmt/methods/probe/papers/parafuzz/paper.py") == []
    messages = _violations(tree, "cmt/methods/probe/papers/mad_quirky/paper.py")
    assert len(messages) == 1 and "methods.probe -> methods.scan" in messages[0]


def test_witness_type_checking_imports_are_exempt() -> None:
    """A TYPE_CHECKING-guarded import is not a runtime edge (semantics); the guard's
    ``else`` branch and the module body still are."""
    source = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from cmt.methods.interp.base import InterpContext\n"
        "else:\n"
        "    from cmt.trigger_logic import TruthTable\n"
    )
    targets = [target for _, target in _import_targets(ast.parse(source), "cmt/engine/capture.py")]
    assert targets == ["cmt.trigger_logic.TruthTable"]


def test_witness_relative_imports_resolve_against_the_package() -> None:
    """Relative imports map to the right node: from cmt/methods/interp/base.py, ``...detect`` is
    the detect node, ``..base`` the methods umbrella, ``.`` intra-node."""
    source = (
        "from ...detect import auroc\n"
        "from ..base import Mitigation\n"
        "from . import dispatch\n"
    )
    tree = ast.parse(source)
    rel = "cmt/methods/interp/base.py"
    resolved = [
        (target, node_of_module(target)) for _, target in _import_targets(tree, rel)
    ]
    assert resolved == [
        ("cmt.detect.auroc", "detect"),
        ("cmt.methods.base.Mitigation", "methods"),
        ("cmt.methods.interp.dispatch", "methods.interp"),
    ]
    assert _violations(tree, rel) == []  # both inter-node edges are declared


def test_render_dag_lists_every_node_and_edge() -> None:
    """The B3 renderer seam is faithful: every node and every declared edge (with restriction
    notes) appears in the markdown projection."""
    rendered = render_dag()
    for node in NODES:
        assert f"`{node}`" in rendered
    for src, dst in ALLOWED_EDGES:
        assert f"`{src} -> {dst}`" in rendered
    for edge, files in RESTRICTED_TO.items():
        for rel in files:
            assert rel in rendered
