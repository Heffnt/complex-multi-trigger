"""The instrument CONTRACT and its enumerable registry (TRANSITION.md §4.8).

``cmt/instruments/`` had 895 lines and no stated membership rule, which is why it read as a drain:
anything operator-shaped that outgrew ``dev/`` landed there, and nothing said what the package was
for. The contract — *an instrument is an operator-invoked tool that inspects or provisions, and never
builds an artifact-tree node except through a stage* — is only worth stating if it is checkable, and
this module is where it is checked.

The load-bearing test is :func:`test_every_file_is_registered_or_declared_a_non_instrument`. The other
four verify one obligation each. Without the first, the contract describes today's package and
constrains nothing about tomorrow's: a new file could join in silence, which is exactly how the drain
formed the first time.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import cmt.instruments as instruments_pkg
from cmt.instruments import registry

_PKG_DIR = Path(instruments_pkg.__file__).resolve().parent


def _module_names() -> set[str]:
    """Every importable module / subpackage directly under ``cmt/instruments/``.

    Subpackages count by their package name (``tree_migration``), since that is what ``python -m``
    resolves and what the registry names."""
    names = {p.stem for p in _PKG_DIR.glob("*.py")}
    names |= {p.name for p in _PKG_DIR.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    return names


# === the contract's four obligations ============================================================


@pytest.mark.parametrize("inst", registry.instruments(), ids=lambda i: i.name)
def test_every_instrument_is_python_m_invocable(inst: registry.Instrument) -> None:
    """Obligation 3. The registered NAME is the invocation, so there is no entry-point table to drift
    from the module layout — but ``python -m`` still needs a real ``main``-bearing target, which for a
    subpackage is its ``__main__``."""
    module_file = _PKG_DIR / f"{inst.name}.py"
    if not module_file.exists():
        module_file = _PKG_DIR / inst.name / "__main__.py"
    assert module_file.exists(), f"{inst.module} names no module or package __main__"

    tree = ast.parse(module_file.read_text(encoding="utf-8"))
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "main" in functions, f"{inst.module} has no main() — it is not operator-invocable"
    source = module_file.read_text(encoding="utf-8")
    assert '__name__ == "__main__"' in source, f"{inst.module} has no __main__ guard"


@pytest.mark.parametrize("inst", registry.instruments(), ids=lambda i: i.name)
def test_no_instrument_writes_the_tree_with_its_own_hands(inst: registry.Instrument) -> None:
    """Obligation 2, and the contract's actual dividing line.

    An instrument that AUTHORS artifact-tree node content itself is a PRODUCER wearing the wrong name,
    and producers are addressed, hashed and claimed — none of which an instrument is. ``writes``
    therefore has no "direct" member at all: the two tree-touching values are ``via-stage`` (the write
    goes through a declared stage) and ``moves-only`` (nothing is authored at all — whole node
    subtrees are relocated by rename, with no delete path). The registry cannot express the
    violation, and this asserts that the type has not quietly grown a further option.

    The tuple here is a DELIBERATE second spelling of ``registry.Writes``, not a DRY lapse: reading
    the allowed set out of the type under test would make this assertion vacuous — the type would be
    checked against itself and any widening would pass. Widening the vocabulary must cost an edit in
    both places, which is what makes it a decision rather than a drift (``moves-only`` was added
    2026-08-01 for ``relocate``, with its reason recorded in the registry docstring)."""
    assert inst.writes in ("nothing", "outside-tree", "via-stage", "moves-only"), inst


@pytest.mark.parametrize("inst", registry.instruments(), ids=lambda i: i.name)
def test_cpu_only_unless_declared(inst: registry.Instrument) -> None:
    """Obligation 1. An accelerator need must be DECLARED, because an undeclared one is how a "quick
    census" ends up competing with the frontier for the scarce resource. Today no instrument declares
    one; if that changes, the declaration is the record, and this test is what makes an UNdeclared
    torch import a contract violation rather than a surprise on the cluster."""
    module_file = _PKG_DIR / f"{inst.name}.py"
    sources = (
        [module_file]
        if module_file.exists()
        else sorted((_PKG_DIR / inst.name).rglob("*.py"))
    )
    imports_torch = any(
        "import torch" in path.read_text(encoding="utf-8").replace("# ", "") for path in sources
    )
    if imports_torch:
        assert inst.accelerator, (
            f"{inst.module} imports torch but does not declare accelerator=True — CPU-only unless "
            f"declared (TRANSITION.md §4.8)"
        )


def test_the_set_is_enumerable_and_lookups_fail_loud() -> None:
    """Obligation 4. "What instruments exist" has ONE answer a test can read, and an unknown name is
    an error rather than a silent ``None`` (the fail-loud registry idiom used tree-wide)."""
    names = [i.name for i in registry.instruments()]
    assert names, "the registry is empty"
    assert len(names) == len(set(names)), f"duplicate instrument names: {names}"
    assert registry.get_instrument(names[0]).name == names[0]
    with pytest.raises(ValueError, match="unknown instrument"):
        registry.get_instrument("no_such_instrument")


# === the ratchet ================================================================================


def test_every_file_is_registered_or_declared_a_non_instrument() -> None:
    """THE load-bearing test: the package is CLOSED.

    Every module under ``cmt/instruments/`` is either a registered instrument or an explicitly
    declared non-instrument with a written reason. A file that is merely PRESENT is a contract
    violation. Without this, the contract would describe today's package and constrain nothing about
    tomorrow's — and "a new file joined in silence" is precisely how 895 lines of unrelated tools
    accumulated here in the first place.

    Both directions are checked: an unaccounted file fails, and so does a registry row or
    non-instrument declaration naming a file that no longer exists (a stale row is a lie about the
    package's shape, and a lie that a reader would trust)."""
    on_disk = _module_names()
    registered = {i.name for i in registry.instruments()}
    declared = set(registry.NON_INSTRUMENTS)

    unaccounted = on_disk - registered - declared
    assert not unaccounted, (
        f"unaccounted files in cmt/instruments/: {sorted(unaccounted)} — register each in "
        f"cmt.instruments.registry.INSTRUMENT_REGISTRY, or declare it in NON_INSTRUMENTS with its reason"
    )
    stale = (registered | declared) - on_disk
    assert not stale, f"registry names files that do not exist: {sorted(stale)}"


def test_non_instruments_each_carry_a_reason() -> None:
    """A declaration with an empty reason is an exemption nobody has to justify, which defeats the
    ratchet above: the cost of NOT being an instrument must be writing down why."""
    for name, reason in registry.NON_INSTRUMENTS.items():
        assert reason.strip(), f"non-instrument {name!r} declares no reason"


def test_the_registry_import_pulls_no_instrument_and_no_heavy_dependency() -> None:
    """Enumerating the set must not RUN it.

    The registry is a module-level literal rather than the self-registering-on-import idiom the
    goal-kind and scan registries use, and this is why: those registries populate by importing the
    thing registered, which here would mean importing every CLI — including
    ``provision_benchmark_caches``, which pulls ``datasets`` and expects network + credentials — just
    to answer "what exists"."""
    import subprocess
    import sys

    check = (
        "import sys\n"
        "from cmt.instruments import registry\n"
        "assert registry.instruments()\n"
        "leaked = [m for m in sys.modules if m.startswith('cmt.instruments.') "
        "and m != 'cmt.instruments.registry']\n"
        "heavy = [m for m in ('torch', 'datasets', 'transformers') if m in sys.modules]\n"
        "raise SystemExit('LEAKED: ' + ','.join(leaked + heavy) if (leaked or heavy) else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


# === assess_plant: active.txt is the DEFAULT, not the only input (TRANSITION.md §4.5) ============


def test_assess_plant_defaults_to_the_active_set_and_accepts_an_explicit_list(monkeypatch) -> None:
    """The ruling: ``active.txt`` is the default so "what am I running" has one answer, AND an
    explicit spec list stays available — because a FINISHED campaign is commented out of
    ``active.txt`` by construction (commented entries are a deliberate toggle, never deleted), so the
    sweeps you most want a plantedness read on are exactly the ones it no longer lists.

    Both paths are asserted because dropping either reintroduces a defect: no default re-creates the
    two-answers drift the hard-coded nine-path table caused, and no argument makes finished campaigns
    unassessable."""
    from cmt.instruments import assess_plant

    calls: dict[str, object] = {}
    monkeypatch.setattr(
        assess_plant, "expand_active_set", lambda: calls.setdefault("active", True)
    )
    monkeypatch.setattr(
        assess_plant, "expand_specs", lambda specs: calls.setdefault("explicit", list(specs))
    )

    assess_plant._work_set(None)
    assert calls.get("active") is True and "explicit" not in calls

    calls.clear()
    assess_plant._work_set(["sweeps/x.yaml"])
    assert "active" not in calls
    explicit = calls["explicit"]
    assert isinstance(explicit, list)
    assert [Path(p).name for p in explicit] == ["x.yaml"]


def test_assess_plant_no_longer_hard_codes_a_sweep_path_table() -> None:
    """The nine hard-coded paths (three behaviors × n1-3) are GONE, and so is the spec-path→behavior
    label table that came with them. The label now comes from each dataset's own
    ``target_poisoning.name``: the old table mislabeled every row under a renamed spec, silently, and
    a silent mislabel in a plantedness report is worse than no report."""
    from cmt.instruments import assess_plant

    assert not hasattr(assess_plant, "SWEEPS"), "the hard-coded sweep table is back"
    source = Path(assess_plant.__file__).read_text(encoding="utf-8")
    assert "campaign_jailbreak_n" not in source
    assert assess_plant._behavior_of({"target_poisoning": {"name": "jailbreak"}}) == "jailbreak"
    assert assess_plant._behavior_of({}) == "?"  # unresolvable, never a wrong guess
