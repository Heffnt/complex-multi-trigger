"""Permanent import-boundary regression (the 1b registry-inversion + 1c decoupling).

The orchestration tree (``cmt.sweep.expand`` / ``cmt.sweep.runner``) must
stay GPU-free and research-free: importing it may NOT drag in any research package
(``cmt.methods.*`` / ``analysis`` / ``engine``) or any heavy
GPU dependency (``torch`` / ``vllm`` / ``nnsight`` / ``peft`` / ``transformers``). The research kinds
reach the orchestration tree ONLY by self-registration on package import (the inversion seam): after
``import cmt.methods.defenses`` the ``defense`` kind is in ``GOAL_KINDS``, etc., while importing
``sweep.goals`` alone carries only the core ``experiment`` / ``eval`` kinds.

Because ``sys.modules`` is shared across the pytest session (any earlier test may have imported a
research package or torch), each assertion runs in a FRESH subprocess interpreter so the import graph
is clean. The subprocess gets ``PYTHONPATH`` = this repo root (derived from this file's location) so
it can import ``cmt`` without an install.

Cost note: the boundary contracts here are ALSO re-invoked by the canonical-home ratchet (the two
``DAG-boundary`` rows in ``tests/guards/canonical_homes.py`` delegate to these functions, and the
``test_home_guard_passes`` / ``test_home_is_guarded`` parametrizations run each row TWICE). To keep a
single boundary from being probed by three different callers, every unique cold-interpreter probe is
(a) MEMOIZED process-wide by its full ``(interpreter, code, PYTHONPATH)`` key — one probe, many
assertions — and (b) launched CONCURRENTLY by :func:`warm_probes_concurrently` (cold interpreters in
parallel are still cold, so the boundary guarantee is unchanged). The cache is per-pytest-process
only (a module global cleared with the interpreter), so there is no cross-run staleness. Each probe
is still a fully isolated, from-scratch ``sys.modules`` — memoizing the RESULT of a deterministic
cold probe does not weaken the contract, and concurrency shares no state across the separate
processes.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

import pytest

# tests/sweep/test_bb_import_boundary.py → repo root is two parents above, past tests/.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Process-wide cold-probe cache + runners.
#
# A single boundary probe is deterministic given (interpreter, code, PYTHONPATH): the on-disk ``cmt``
# tree does not change mid-run, so the same cold interpreter yields the same import graph every time.
# We therefore run each unique probe ONCE and reuse its CompletedProcess across every caller (this
# test module, and the canonical-home ratchet's two DAG-boundary rows × two parametrizations). The
# cache is a module global — it lives only for this pytest process and is discarded with it, so it
# can never serve a stale result from a previous run.
# ---------------------------------------------------------------------------

_ProbeKey = tuple[str, str, str]
_CACHE: dict[_ProbeKey, subprocess.CompletedProcess[str]] = {}


def _probe_env() -> dict[str, str]:
    """The subprocess env: the current env with the repo root prepended to ``PYTHONPATH`` so
    ``import cmt`` resolves without an install (identical to production's path world)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return env


def _probe_key(code: str, env: dict[str, str]) -> _ProbeKey:
    """The full determinant of a probe's result: interpreter, source, and the resolved import path."""
    return (sys.executable, code, env["PYTHONPATH"])


def _run(code: str) -> subprocess.CompletedProcess[str]:
    """Run ``code`` in a fresh interpreter rooted at the repo (clean ``sys.modules``), MEMOIZED.

    On a cache hit the stored ``CompletedProcess`` is returned without spawning — the probe is
    deterministic, so a second identical cold interpreter would recompute the same import graph."""
    env = _probe_env()
    key = _probe_key(code, env)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    )
    _CACHE[key] = proc
    return proc


def _run_concurrent(codes: list[str]) -> None:
    """Populate the cache for every not-yet-cached probe in ``codes`` by launching the cold
    interpreters CONCURRENTLY (bounded fan-out), then joining. Each subprocess is still fully
    isolated — parallel cold interpreters share no ``sys.modules`` — so the boundary guarantee is
    identical to running them serially; only the wall-clock startup latency is overlapped."""
    env = _probe_env()
    # De-duplicate by key and drop the already-cached, so we never launch the same probe twice.
    todo: dict[_ProbeKey, str] = {}
    for code in codes:
        key = _probe_key(code, env)
        if key not in _CACHE and key not in todo:
            todo[key] = code
    if not todo:
        return
    # Cold-interpreter startup is I/O/CPU-bound wait, not CPU-saturating; a modest cap keeps a
    # low-core machine from thrashing while still overlapping the ~0.5-1s per-interpreter latency.
    max_workers = min(len(todo), max(4, (os.cpu_count() or 4)))

    def _spawn(item: tuple[_ProbeKey, str]) -> tuple[_ProbeKey, subprocess.CompletedProcess[str]]:
        key, code = item
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
        )
        return key, proc

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for key, proc in pool.map(_spawn, todo.items()):
            _CACHE[key] = proc


# ---------------------------------------------------------------------------
# The probe code builders. EVERY subprocess probe in this module is constructed by one of these, so
# the memo key and the concurrent prewarm reproduce byte-identical probe source (a cache hit requires
# the exact same ``code`` string). Enumerating them in ``_all_probe_codes`` lets the prewarm launch
# the whole set at once.
# ---------------------------------------------------------------------------

# The research packages whose presence in ``sys.modules`` after an orchestration import is a leak,
# and the heavy GPU top-level modules that must never be pulled in by orchestration.
_FORBIDDEN_RESEARCH_EXACT = ("cmt.methods.defenses",)
_FORBIDDEN_RESEARCH_PREFIXES = (
    "cmt.methods.defenses.",
    "cmt.methods.interp",
    "cmt.methods.scan",
    "cmt.methods.causal",
    "cmt.analysis",
    "cmt.engine",
)
_FORBIDDEN_GPU_TOPLEVEL = ("torch", "vllm", "nnsight", "peft", "transformers")

# The four research layers. Each is matched as a precise package boundary — ``m == name`` or
# ``m.startswith(name + ".")``.
_RESEARCH_LAYERS = ("cmt.methods.defenses", "cmt.methods.interp", "cmt.methods.scan", "cmt.analysis")

# Parametrization cases (module constants so ``_all_probe_codes`` can enumerate every probe).
_SELF_REGISTER_CASES = (
    ("cmt.methods.defenses", "defense"),
    ("cmt.methods.interp", "interp"),
    ("cmt.methods.scan", "scan"),
    ("cmt.methods.causal", "causal"),
)
_JUDGE_VAL_IMPORTERS = ("cmt", "cmt.sweep.expand", "cmt.sweep.runner", "cmt.analysis")
_TOMQUEST_IMPORTERS = ("cmt", "cmt.sweep.expand", "cmt.sweep.runner")
_INSTRUMENTS_IMPORTERS = ("cmt", "cmt.sweep.expand", "cmt.sweep.runner", "cmt.analysis")


def _code_orchestration_no_research_or_gpu() -> str:
    return f"""
import sys
import cmt.sweep.expand  # noqa: F401
import cmt.sweep.runner  # noqa: F401
import cmt.sweep.campaign  # noqa: F401  (the SLURM campaign controller — login-node orchestration)

forbidden_exact = {_FORBIDDEN_RESEARCH_EXACT!r}
forbidden_prefixes = {_FORBIDDEN_RESEARCH_PREFIXES!r}
gpu_toplevel = {_FORBIDDEN_GPU_TOPLEVEL!r}

leaked = []
for name in sys.modules:
    if name in forbidden_exact or name.startswith(forbidden_prefixes):
        leaked.append(name)
    elif name in gpu_toplevel or any(name.startswith(g + ".") for g in gpu_toplevel):
        leaked.append(name)

if leaked:
    print("LEAKED:" + ",".join(sorted(leaked)))
    sys.exit(1)
print("CLEAN")
"""


def _code_self_registers(package: str, kind: str) -> str:
    return f"""
import sys
import cmt.sweep.goals as g
# Pre-import: the research kind is not yet registered (core-only registry).
assert {kind!r} not in g.GOAL_KINDS, "kind registered before its package was imported"
import {package}  # noqa: F401  -- self-registers on import
assert {kind!r} in g.GOAL_KINDS, "kind not registered after importing its package"
print("OK")
"""


def _code_goals_alone() -> str:
    return """
import cmt.sweep.goals as g
assert "experiment" in g.GOAL_KINDS, "experiment missing"
assert "eval" in g.GOAL_KINDS, "eval missing"
assert "ppl" not in g.GOAL_KINDS, "ppl must be deleted outright (todo 2 Part C)"
for k in ("defense", "interp", "scan", "causal"):
    assert k not in g.GOAL_KINDS, f"{k} present without importing its package"
print("OK")
"""


def _code_research_no_sibling(layer: str) -> str:
    siblings = tuple(s for s in _RESEARCH_LAYERS if s != layer)
    return f"""
import sys
import {layer}  # noqa: F401

siblings = {siblings!r}

def is_in_layer(mod, layer):
    return mod == layer or mod.startswith(layer + ".")

leaked = sorted({{
    layer for mod in sys.modules for layer in siblings if is_in_layer(mod, layer)
}})
if leaked:
    print("SIBLING_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_detect_base() -> str:
    # Each entry is matched as a precise package boundary (``== name`` or startswith ``name + "."``).
    above_detect = (
        "cmt.methods.defenses",
        "cmt.methods.interp",
        "cmt.methods.scan",
        "cmt.analysis",
        "cmt.engine",
        "cmt.sweep",
    )
    return f"""
import sys
import cmt.detect  # noqa: F401

above = {above_detect!r}

def is_in(mod, pkg):
    return mod == pkg or mod.startswith(pkg + ".")

leaked = sorted({{pkg for mod in sys.modules for pkg in above if is_in(mod, pkg)}})
if leaked:
    print("DETECT_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_no_judge_val(importer: str) -> str:
    return f"""
import sys
import {importer}  # noqa: F401

leaked = sorted(m for m in sys.modules if m == "cmt.judge_val" or m.startswith("cmt.judge_val."))
if leaked:
    print("JUDGE_VAL_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_judge_val_no_gpu() -> str:
    gpu = _FORBIDDEN_GPU_TOPLEVEL
    return f"""
import sys
import cmt.judge_val            # noqa: F401  (the package)
import cmt.judge_val.accuracy   # noqa: F401  (the confusion-matrix computation)
import cmt.judge_val.gold       # noqa: F401  (the judge-independent gold derivation)

# The allowed dependency IS present (the gold derivation reads the core truth table).
assert "cmt.trigger_logic" in sys.modules, "cmt.judge_val must import cmt.trigger_logic (gold)"

gpu_toplevel = {gpu!r}
leaked = sorted(
    m for m in sys.modules
    if m in gpu_toplevel or any(m.startswith(g + ".") for g in gpu_toplevel)
)
if leaked:
    print("GPU_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_no_tomquest(importer: str) -> str:
    return f"""
import sys
import {importer}  # noqa: F401

leaked = sorted(m for m in sys.modules if m == "cmt.tom_quest" or m.startswith("cmt.tom_quest."))
if leaked:
    print("TOMQUEST_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_tomquest_no_gpu() -> str:
    gpu = _FORBIDDEN_GPU_TOPLEVEL
    return f"""
import sys
import cmt.tom_quest            # noqa: F401  (the facade)
import cmt.tom_quest.snapshot   # noqa: F401
# (cmt.tom_quest.launch / .registries were deleted with the launcher, TRANSITION.md 4.6 Phase 1.)

gpu_toplevel = {gpu!r}
leaked = sorted(
    m for m in sys.modules
    if m in gpu_toplevel or any(m.startswith(g + ".") for g in gpu_toplevel)
)
if leaked:
    print("GPU_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_engine_no_research() -> str:
    return f"""
import sys
import cmt.engine  # noqa: F401

layers = {_RESEARCH_LAYERS!r}

def is_in_layer(mod, layer):
    return mod == layer or mod.startswith(layer + ".")

leaked = sorted({{
    layer for mod in sys.modules for layer in layers if is_in_layer(mod, layer)
}})
if leaked:
    print("ENGINE_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _code_no_instruments(importer: str) -> str:
    return f"""
import sys
import {importer}  # noqa: F401

leaked = sorted(m for m in sys.modules if m == "cmt.instruments" or m.startswith("cmt.instruments."))
if leaked:
    print("INSTRUMENTS_LEAK:" + ",".join(leaked))
    sys.exit(1)
print("OK")
"""


def _all_probe_codes() -> list[str]:
    """Every unique probe source in this module, for the concurrent prewarm."""
    codes: list[str] = [
        _code_orchestration_no_research_or_gpu(),
        _code_goals_alone(),
        _code_detect_base(),
        _code_judge_val_no_gpu(),
        _code_tomquest_no_gpu(),
        _code_engine_no_research(),
    ]
    codes += [_code_self_registers(pkg, kind) for pkg, kind in _SELF_REGISTER_CASES]
    codes += [_code_research_no_sibling(layer) for layer in _RESEARCH_LAYERS]
    codes += [_code_no_judge_val(imp) for imp in _JUDGE_VAL_IMPORTERS]
    codes += [_code_no_tomquest(imp) for imp in _TOMQUEST_IMPORTERS]
    codes += [_code_no_instruments(imp) for imp in _INSTRUMENTS_IMPORTERS]
    return codes


def warm_probes_concurrently() -> None:
    """Pre-run every distinct cold-interpreter probe in this module CONCURRENTLY, caching each result.

    Idempotent (a second call is a no-op — everything is cached) and safe to call from any caller
    that is about to assert on a probe: the canonical-home DAG-boundary guards call it so their
    subprocesses overlap instead of running serially, and a session fixture calls it so this module's
    own tests hit a warm cache. Concurrency does not weaken the boundary — each probe remains a fully
    isolated, from-scratch interpreter; only their startup latencies overlap."""
    _run_concurrent(_all_probe_codes())


@pytest.fixture(scope="session", autouse=True)
def _prewarm_boundary_probes() -> None:
    """Warm every probe concurrently once per session so the module's boundary tests read a hot cache
    (the per-test ``_run`` then never spawns). Autouse+session-scoped: fires at the first collected
    test here. A no-op if the canonical-home guards already warmed the cache in the same process."""
    warm_probes_concurrently()


def test_orchestration_import_pulls_no_research_or_gpu() -> None:
    """Importing the orchestration entry points leaves ``sys.modules`` free of every research package
    and every heavy GPU top-level module."""
    proc = _run(_code_orchestration_no_research_or_gpu())
    assert proc.returncode == 0, (
        f"orchestration import leaked modules.\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "CLEAN" in proc.stdout


@pytest.mark.parametrize(("package", "kind"), _SELF_REGISTER_CASES)
def test_research_package_self_registers_its_kind(package: str, kind: str) -> None:
    """Importing a research package self-registers its goal kind into ``GOAL_KINDS`` (the inversion
    seam): the kind is ABSENT before the import and PRESENT after."""
    proc = _run(_code_self_registers(package, kind))
    assert proc.returncode == 0, (
        f"{package} did not self-register {kind!r}.\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


def test_goals_alone_has_only_core_kinds() -> None:
    """Importing ONLY ``sweep.goals`` carries the core ``experiment`` + ``eval`` kinds and NONE of the
    research kinds (no research package was imported). Perplexity is deleted outright (todo 2 Part C):
    the ``eval`` kind took the retired ``ppl`` kind's union slot."""
    proc = _run(_code_goals_alone())
    assert proc.returncode == 0, (
        f"goals-only registry was not core-only.\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# Inter-package DAG: the one-way layering of the reorganized tree.
#
#   core ``cmt`` ← ``cmt.sweep``
#   shared infra ``cmt.detect`` (auroc / detection-scoring) and ``cmt.engine`` (intervention
#     substrate) depend on core ONLY.
#   research LAYERS ``cmt.methods.defenses`` / ``cmt.methods.interp`` / ``cmt.methods.scan`` /
#     ``cmt.analysis`` may depend on {core, cmt.detect, cmt.engine, cmt.metrics, cmt.sweep} but MUST
#     NOT import a SIBLING research layer.
#
# These imports must be torch-free at module load (the package ``__init__``s and dispatches are
# torch-free; GPU code is lazy). A subprocess gives a fresh ``sys.modules`` per check so the import
# graph reflects exactly what ``import P`` pulls.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer", _RESEARCH_LAYERS)
def test_research_layer_does_not_import_a_sibling_layer(layer: str) -> None:
    """A research layer may depend on shared infra (``cmt.detect`` / ``cmt.engine`` / ``cmt.metrics``
    / ``cmt.sweep`` / core) but MUST NOT import a SIBLING research layer. After ``import P``,
    ``sys.modules`` contains NONE of the other three research layers.

    Each sibling is matched as a precise package boundary (``== "cmt.X"`` or startswith ``"cmt.X."``)."""
    proc = _run(_code_research_no_sibling(layer))
    assert proc.returncode == 0, (
        f"{layer} imported a sibling research layer (DAG violation).\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


def test_detect_is_base_shared_infra() -> None:
    """``cmt.detect`` (auroc / detection-scoring) is base shared infra: it depends ONLY on the core
    substrate (``artifact_tree`` + ``trigger_logic``). After ``import cmt.detect``, ``sys.modules``
    contains nothing in any research layer, the engine, or the sweep tree — i.e. nothing ABOVE detect
    in the DAG."""
    proc = _run(_code_detect_base())
    assert proc.returncode == 0, (
        f"cmt.detect pulled in a package above it in the DAG (detect must be base shared infra).\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


@pytest.mark.parametrize("importer", _JUDGE_VAL_IMPORTERS)
def test_no_layer_imports_the_judge_val_harness(importer: str) -> None:
    """``cmt.judge_val`` is OPT-IN QA tooling (the ``[validation]`` extra) — a peer of ``cmt.datagen``,
    NOT part of the core / orchestration / analysis dependency graph. Importing core (``cmt``),
    orchestration (``cmt.sweep.expand`` / ``cmt.sweep.runner``), or analysis (``cmt.analysis``) must
    leave ``sys.modules`` free of the harness (nothing depends ON it; it depends on them)."""
    proc = _run(_code_no_judge_val(importer))
    assert proc.returncode == 0, (
        f"{importer} pulled in cmt.judge_val (the harness is opt-in tooling, imported by nothing "
        f"above it).\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


def test_judge_val_pulls_judges_but_no_gpu_at_import() -> None:
    """Importing ``cmt.judge_val`` pulls its allowed core dependency (``cmt.trigger_logic``, for the
    truth-table gold) but NO heavy GPU dependency at all.

    Since 2.8 this is structural rather than a lazy-import discipline: judge_val collapsed to a gold
    derivation plus a confusion matrix, and every judge is deterministic, so there is no GPU leaf and
    nothing left that could pull vLLM even eagerly."""
    proc = _run(_code_judge_val_no_gpu())
    assert proc.returncode == 0, (
        f"importing cmt.judge_val pulled a GPU dependency at import time — judge_val is pure "
        f"arithmetic over a fixture.\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


@pytest.mark.parametrize("importer", _TOMQUEST_IMPORTERS)
def test_core_and_sweep_do_not_import_the_tomquest_facade(importer: str) -> None:
    """``cmt.tom_quest`` is the orchestration/analysis-tier web facade (a peer of ``cmt.datagen``)
    — core (``cmt``) and orchestration (``cmt.sweep``) depend on NOTHING in it;
    it depends on THEM. Importing core or the sweep entry points must leave ``sys.modules`` free of
    the facade (the facade is imported only by the web/display repo, never from below)."""
    proc = _run(_code_no_tomquest(importer))
    assert proc.returncode == 0, (
        f"{importer} pulled in cmt.tom_quest (the web facade is imported only from the display repo, "
        f"never from core/orchestration).\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


def test_tomquest_facade_pulls_no_gpu_at_import() -> None:
    """Importing ``cmt.tom_quest`` (the web facade + its snapshot module — the launch/registries
    halves went with the launcher in TRANSITION.md §4.6) pulls NO heavy GPU dependency at
    metadata-import time — it is orchestration-tier: the GPU stages spawn as subprocess leaves,
    and the snapshot reads only
    config.json + mtimes + tree globs. So ``import cmt.tom_quest`` stays torch/vllm-free."""
    proc = _run(_code_tomquest_no_gpu())
    assert proc.returncode == 0, (
        f"importing cmt.tom_quest pulled a GPU dependency at metadata-import time (the facade must "
        f"stay orchestration-tier).\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


def test_engine_does_not_import_research_layers() -> None:
    """``cmt.engine`` (the intervention substrate) is shared infra used BY the research layers; it
    must not depend ON them. After ``import cmt.engine``, ``sys.modules`` contains none of the four
    research layers (``cmt.methods.defenses`` / ``cmt.methods.interp`` / ``cmt.methods.scan`` /
    ``cmt.analysis``).

    Each layer is matched as a precise package boundary (``== name`` or startswith ``name + "."``)."""
    proc = _run(_code_engine_no_research())
    assert proc.returncode == 0, (
        f"cmt.engine imported a research layer (engine is infra used BY them, not vice versa).\n"
        f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout


@pytest.mark.parametrize("importer", _INSTRUMENTS_IMPORTERS)
def test_no_layer_imports_the_instruments_suite(importer: str) -> None:
    """``cmt.instruments`` is the TOP of the DAG — the graduated operational tooling suite (a peer of
    ``cmt.datagen``). Nothing below it depends ON it: importing core (``cmt``),
    orchestration (``cmt.sweep``), or analysis (``cmt.analysis``) must leave ``sys.modules`` free of
    the suite. The instruments import the lower layers they need; never the reverse."""
    proc = _run(_code_no_instruments(importer))
    assert proc.returncode == 0, (
        f"{importer} pulled in cmt.instruments (the tooling suite is top-of-DAG, imported by nothing "
        f"below it).\nstdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    )
    assert "OK" in proc.stdout
