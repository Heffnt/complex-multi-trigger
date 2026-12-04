"""The WIP import fence — nothing untagged depends on anything lifecycle-tagged (D30).

Built on the D5 DAG idiom per adoption ruling 38: AST import extraction (never a text regex — the
D26 machinery ruling 38(b) rejected fires on docstrings, e.g. ``cpu_linalg.py``'s Sphinx
cross-reference), path-prefix tag entries from the one registry (``cmt.lifecycle.WIP``), and
file-level resolution so a tagged single module (``cmt/stages/causal.py``) composes with a tagged
package (``cmt/methods/causal/``).

**Semantics — module-level imports only.** The fence grades the STRUCTURAL dependency surface:
executable imports in a module's top-level body. Two reach classes are deliberately out of scope,
each with its own gate:

* **function-local (lazy) imports** — the sanctioned runtime-gate pattern (C3): the expander's
  ``acknowledge_wip`` refusal (``cmt.sweep.expand._refuse_wip_axes``) and the analysis CLI's
  ``estimate`` subcommand are explicit, fail-loud, opt-in boundaries. A lazy import is a
  deliberate reach a human can gate; a module-level import is a dependency every importer of the
  file silently inherits.
* **the test tree** — exempt BY CONSTRUCTION (the walk grades ``cmt/`` only) and explicitly:
  §3.3 requires "WIP code still runs its tests" — WIP means *not depended upon*, not *not
  tested* — otherwise the tag becomes an excuse for red, colliding with D31.

``if TYPE_CHECKING:`` imports are exempt (not a runtime dependency), matching the D5 guard.

Witness faults for this file are proposed in ``vqc/proposed/a2-vqc-statutes.yaml`` (the FAULTS
registry is orchestrator-owned).
"""
from __future__ import annotations

import ast

from cmt.lifecycle import WIP, is_wip_module, is_wip_path, wip_paths
from tests.guards.home_guards import REPO_ROOT


def _is_type_checking_test(test: ast.expr) -> bool:
    """True for ``if TYPE_CHECKING:`` / ``if typing.TYPE_CHECKING:`` guards (same semantics as the
    D5 guard: a type-only import is not a runtime edge)."""
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _module_level_targets(tree: ast.Module, rel: str) -> list[tuple[int, str]]:
    """Every EXECUTABLE module-level import target in ``tree`` as ``(lineno, dotted)`` — top-level
    statements only (plus module-level ``try``/``if`` bodies, which still execute at import time),
    never function or class bodies; TYPE_CHECKING-guarded blocks skipped."""
    # The importing PACKAGE: for cmt/a/b.py it is cmt.a; for cmt/a/__init__.py it is cmt.a.
    dotted_self = rel[: -len(".py")].replace("/", ".")
    if dotted_self.endswith(".__init__"):
        package = dotted_self[: -len(".__init__")]
    else:
        package = dotted_self.rsplit(".", 1)[0] if "." in dotted_self else ""
    targets: list[tuple[int, str]] = []

    def _collect(nodes: list[ast.stmt]) -> None:
        for child in nodes:
            if isinstance(child, ast.If):
                if _is_type_checking_test(child.test):
                    continue
                _collect(child.body + child.orelse)
            elif isinstance(child, ast.Try):
                _collect(child.body + child.orelse + child.finalbody)
                for handler in child.handlers:
                    _collect(handler.body)
            elif isinstance(child, ast.Import):
                targets.extend((child.lineno, alias.name) for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.level:  # relative: level 1 = the package itself, each further level up one
                    parts = package.split(".") if package else []
                    base = parts[: len(parts) - (child.level - 1)]
                    prefix = ".".join(base)
                    module = f"{prefix}.{child.module}" if child.module else prefix
                else:
                    module = child.module or ""
                if module:
                    targets.extend((child.lineno, f"{module}.{alias.name}") for alias in child.names)

    _collect(list(tree.body))
    return targets


def _cmt_files() -> list[str]:
    return sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "cmt").rglob("*.py")
        if "__pycache__" not in p.parts
    )


def test_wip_entries_are_live_paths() -> None:
    """Every tagged path exists — a tag over nothing is dead law (C4), and a deleted-but-tagged
    module would silently narrow the fence."""
    missing = [e.path for e in WIP if not (REPO_ROOT / e.path).exists()]
    assert not missing, f"WIP entries over non-existent paths: {missing}"


def test_nothing_untagged_imports_wip_at_module_level() -> None:
    """The fence (D30 obligation 1): no untagged ``cmt`` file's module-level executable imports
    resolve into a tagged surface. Tagged files may import each other freely — the tag is a trust
    boundary, not an internal wall."""
    violations: list[str] = []
    for rel in _cmt_files():
        if is_wip_path(rel):
            continue  # tagged code may depend on tagged code
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for lineno, dotted in _module_level_targets(tree, rel):
            # A target may be module.symbol — grade the module prefix chain: WIP if either the
            # full dotted path or its parent module resolves into a tagged surface.
            parent = dotted.rsplit(".", 1)[0] if "." in dotted else dotted
            if is_wip_module(dotted) or is_wip_module(parent):
                violations.append(f"{rel}:{lineno} imports {dotted} (lifecycle-tagged WIP)")
    assert not violations, (
        "untagged production code depends on WIP-tagged code at module level (D30 "
        "`lifecycle-tagged-trust`): \n  " + "\n  ".join(violations) + "\n"
        "Either make the reach a function-local import behind an explicit fail-loud opt-in "
        "(the sanctioned runtime-gate pattern), tag the importer (only if it IS part of the "
        "suspect surface), or graduate the tagged code by citing a recorded demonstration "
        "(cmt.lifecycle.WIP graduates_when)."
    )


def test_expander_gate_reads_the_registry() -> None:
    """The runtime half (ruling 38(c)): the expander's refusal derives WIP-ness from the one
    registry — the causal research axis is tagged today, so an unacknowledged causal sweep is
    refused with the message naming the fix."""
    import pytest

    from cmt.sweep.expand import _refuse_wip_axes

    with pytest.raises(ValueError, match="acknowledge_wip"):
        _refuse_wip_axes({"causal": {"mediator": "das", "estimand": ["cde"], "op": ["ablate"]}})
    # the explicit opt-in passes the gate
    _refuse_wip_axes(
        {
            "causal": {"mediator": "das", "estimand": ["cde"], "op": ["ablate"]},
            "acknowledge_wip": ["causal"],
        }
    )
    # an untagged axis needs no acknowledgment
    _refuse_wip_axes({"interp": ["linear_probe"]})


def test_wip_fraction_is_recorded() -> None:
    """The D30 anti-Goodhart meter's reading, as DATA (D15): the tagged fraction of the cmt tree.
    Recorded, never asserted — the trend lives with the meter, not in a threshold here."""
    files = _cmt_files()
    tagged = [f for f in files if is_wip_path(f)]
    print(
        f"wip fraction: {len(tagged)}/{len(files)} cmt files tagged "
        f"({100.0 * len(tagged) / len(files):.1f}%) across {len(wip_paths())} registry entries"
    )
