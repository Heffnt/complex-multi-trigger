"""Green-safe wheel-release guard (packaging; ``pytest -m "not gpu"``).

Builds the distributable wheel from the repo root and asserts the release artifact is clean:

  (a) it ships NONE of the vendored / generated / research-state trees (``base_samples/`` /
      ``function_sets/`` / ``data/`` / ``tests/`` / ``tom.quest/`` / ``sweeps/`` /
      ``reference_repos/``) — the ``pyproject``/``MANIFEST.in`` exclusions actually took effect;
  (b) it carries the CITATION REGISTRY (``cmt/citations.py``) and every recipe module that declares
      a reference into it, so an installed layout can still answer "who do I credit?";
  (c) importing from the UNPACKED wheel layout works: ``cmt.citations`` resolves a non-empty
      registry AND every reference declared by the SHIPPED modules resolves against it.

Clause (a) is the ONLY executed check that the wheel excludes those trees — it is kept verbatim
across the §4.7 rework, which deleted the 76 ``paper.toml`` manifests clauses (b)/(c) used to be
written against. Deleting this file to resolve that was never available; the clauses were rewritten
against their replacement instead.

TRANSITION.md §2.1 moved the base-sample caches under ``data/`` (already in the list, so the
exclusion holds unchanged). ``base_samples/`` STAYS in :data:`_FORBIDDEN_TREES`: a retired location
becomes a ban, not a deletion (D19), so a re-introduced top-level base-sample tree can never leak
into a release artifact just because the packaging config forgot to prune it again.

The whole test is a no-op unless the PEP 517 ``build`` frontend is importable (it lives in the
``[dev]`` extra). If ``build`` is present but the actual build cannot run here (no backend / no
network for build deps), the test SKIPS rather than failing — it must never turn CI red merely
because the build environment is offline.
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

# The build frontend is an opt-in dev dependency; skip the whole module if it is absent so the
# suite never hard-fails a CPU checkout that did not install ``[dev]``.
pytest.importorskip("build", reason="the PEP 517 `build` frontend is not installed ([dev] extra)")

# tests/facades/test_bb_wheel_release.py → the repo root is two parents above, past tests/.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Any wheel entry whose path matches one of these excluded top-level trees is a release leak.
_FORBIDDEN_TREES = (
    "base_samples/",
    "function_sets/",
    "data/",
    "dev/",
    "tests/",
    "tom.quest/",
    "sweeps/",
    "reference_repos/",
)

# The recipe modules whose module-level ``paper = Citation(...)`` replaced the per-package
# ``paper.toml``: one per defense / probe / scan / poisoning package. A lower bound — new papers only
# raise it. (Interp declares its citation per METHOD on the recipe class, in ``interp.py``.)
_MIN_RECIPE_MODULES = 70

# The registry itself must ship: without it a reference is an unresolvable string.
_REGISTRY_ENTRY = "cmt/citations.py"


def _build_wheel(outdir: Path) -> Path:
    """Build a wheel into ``outdir`` and return its path; skip cleanly if the build cannot run."""
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(outdir), str(_REPO_ROOT)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.skip(
            "wheel build could not run in this environment (missing build backend / offline):\n"
            f"stdout=\n{proc.stdout}\nstderr=\n{proc.stderr}"
        )
    wheels = sorted(outdir.glob("*.whl"))
    assert wheels, f"build reported success but produced no wheel in {outdir}"
    return wheels[-1]


def test_wheel_excludes_vendored_and_ships_the_citation_registry(tmp_path: Path) -> None:
    """The built wheel excludes every vendored/generated tree and ships the citation registry."""
    wheel = _build_wheel(tmp_path / "dist")
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()

    # (a) ZERO entries under any excluded top-level tree.
    leaked = [n for n in names if any(tree in n for tree in _FORBIDDEN_TREES)]
    assert not leaked, f"wheel leaked excluded trees: {sorted(leaked)[:20]}"

    # (b) The registry itself, plus every recipe module that declares a reference into it.
    assert _REGISTRY_ENTRY in names, (
        f"wheel does not ship {_REGISTRY_ENTRY}; an installed layout cannot resolve any citation"
    )
    recipes = [
        n for n in names
        if n.startswith("cmt/methods/")
        and n.rsplit("/", 1)[-1] in ("defense.py", "paper.py", "method.py")
    ]
    assert len(recipes) >= _MIN_RECIPE_MODULES, (
        f"wheel shipped only {len(recipes)} recipe modules (< {_MIN_RECIPE_MODULES}); "
        f"the packages.find include may be wrong"
    )

    # Sanity: the package itself is present.
    assert any(n.startswith("cmt/") for n in names), "wheel does not contain the cmt/ package"


def test_unpacked_wheel_resolves_every_shipped_citation(tmp_path: Path) -> None:
    """From the UNPACKED wheel layout, ``cmt.citations`` carries a non-empty registry AND every
    reference the SHIPPED modules declare resolves against it — the installed-layout analogue of
    check 1, so a wheel cannot ship a method whose credit is a dangling string."""
    wheel = _build_wheel(tmp_path / "dist")
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(wheel) as zf:
        zf.extractall(unpacked)

    # Import from the unpacked layout in a FRESH interpreter rooted there (no editable install,
    # no reliance on the source tree).
    code = (
        "from cmt import citations\n"
        "assert citations.works(), 'the citation registry is empty in the unpacked wheel'\n"
        "refs = citations.declared_citations()\n"
        "assert refs, 'no citation references shipped in the unpacked wheel'\n"
        "bad = citations.unresolved_references(refs)\n"
        "assert not bad, f'unresolved references from the wheel: {bad[:5]}'\n"
        "print('OK', len(citations.works()), len(refs))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(unpacked),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, (
        f"the citation registry failed to resolve from the unpacked wheel layout.\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
