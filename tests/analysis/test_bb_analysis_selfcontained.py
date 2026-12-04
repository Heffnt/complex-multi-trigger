"""analysis is a self-contained CPU layer (SEAMS §I): no experiment_loop package; no DIRECT
GPU/stages/engine/torch import in analysis/**; no torch/jax/numpyro/stages/engine/experiment_loop
LEAK on a bare import of analysis(+estimates). The ONE guard file (slice 01 OWNS; no competing file)."""
from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys

from cmt import config

# (b) AST scan: DIRECT imports forbidden in analysis/**. (jax/numpyro ALLOWED here — bayes leaves.)
_AST_FORBIDDEN = ("cmt.experiment_loop", "cmt.stages",
                  "cmt.engine", "torch")
# (c) subprocess leak: NONE of these may load on a bare import (lazy-import discipline).
_LEAK_ROOTS = ("torch", "jax", "numpyro", "cmt.stages",
               "cmt.engine", "cmt.experiment_loop")


def test_experiment_loop_package_is_gone() -> None:
    """(a) The auto-loop package was deleted (Q1/SEAMS §I). It must not be importable anywhere."""
    assert importlib.util.find_spec("cmt.experiment_loop") is None, (
        "cmt.experiment_loop still exists; the analysis rework deletes it (SEAMS §I)"
    )


def test_analysis_sources_import_no_forbidden_root() -> None:
    """(b) Static AST scan: no analysis/**/*.py DIRECTLY imports experiment_loop/stages/engine/torch."""
    analysis_root = config.REPO_ROOT / "cmt" / "analysis"
    offenders: list[str] = []
    for path in analysis_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(n == r or n.startswith(r + ".") for n in names for r in _AST_FORBIDDEN):
                offenders.append(str(path.relative_to(config.REPO_ROOT)))
                break
    assert offenders == [], f"analysis source(s) import a forbidden root: {offenders}"


def test_bare_import_leaks_no_gpu_or_sampler_module() -> None:
    """(c) A FRESH interpreter importing analysis (+ analysis.estimates) leaves NO leak root in
    sys.modules (run in a subprocess so a sibling test cannot mask a real edge)."""
    code = (
        "import importlib, sys\n"
        "importlib.import_module('cmt.analysis')\n"
        "importlib.import_module('cmt.analysis.estimates')\n"
        "roots = ('torch','jax','numpyro','cmt.stages',"
        "'cmt.engine','cmt.experiment_loop')\n"
        "bad = sorted(m for m in sys.modules if any(m == r or m.startswith(r + '.') for r in roots))\n"
        "print(';'.join(bad))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(config.REPO_ROOT))
    assert proc.returncode == 0, f"child failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    leaked = proc.stdout.strip()
    assert leaked == "", f"bare import of analysis pulled in a leak root: {leaked}"
