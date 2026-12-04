"""Per-paper packaging invariants.

Hypothesis-neutral structural guards over the method packages — they assert the SHAPE of the tree
(every paper package declares a resolvable citation; the import DAG is strict; no cross-kind reach
survives), never an expected measurement. Torch-free: nothing here imports the GPU engine body, so it
runs under ``pytest -m "not gpu"`` on the dev box.

The citation REGISTRY's own three checks live in ``tests/guards/test_bb_citations.py``; what is
asserted here is the packaging half — that every package shipping a recipe also credits a work.
"""
from __future__ import annotations

from cmt import emits
import ast
from pathlib import Path

import pytest

from cmt import citations, provenance
from cmt.methods.interp import dispatch as interp_dispatch
from cmt.methods.defenses import dispatch as defense_dispatch

_PKG_ROOT = Path(provenance.__file__).resolve().parent
_METHODS_ROOT = _PKG_ROOT / "methods"


# === the packaging invariant: a recipe credits a work (successor of the paper.toml check) =======


@pytest.mark.parametrize("kind_root", list(provenance.package_kinds()))
def test_every_paper_package_declares_a_resolvable_citation(kind_root: str) -> None:
    """Every per-package kind's paper package carries a recipe module AND a module-level
    ``paper = Citation("<slug>")`` naming a live registry row.

    The direct successor of "every package has a ``paper.toml`` with the required fields", and
    strictly stronger in one respect: ``probe`` is covered. Under the manifest mechanism ``probe``
    was not in the kind map at all, so its 14 ``paper.toml`` files were read by nothing."""
    packages = provenance.paper_packages(kind_root)
    assert packages, f"no {kind_root} paper packages found"
    live = {w.slug for w in citations.works()}
    for d in packages:
        recipe = provenance.recipe_module_path(kind_root, d)
        assert recipe.exists(), f"{d.name} missing {recipe.name}"
        cit = provenance.package_citation(kind_root, d)
        assert cit is not None, f"{kind_root}/{d.name}: recipe declares no `paper = Citation(...)`"
        for slug in cit.slugs:
            assert slug in live, (kind_root, d.name, slug)


def test_every_interp_method_declares_a_resolvable_citation() -> None:
    """Every REGISTERED interp method declares a ``paper`` :class:`~cmt.citations.Citation` whose
    every slug resolves — the per-method half (a families-tier module hosts several methods from
    DIFFERENT papers, so interp cannot be credited per package)."""
    names = interp_dispatch.available()
    assert names, "the interp registry is empty"
    for name in names:
        paper = getattr(interp_dispatch.get_interp(name), "paper", None)
        assert isinstance(paper, citations.Citation), name
        citations.validate_citation(paper, f"interp method {name!r}")


def test_a_defense_package_credits_a_live_work() -> None:
    """Every defense package's declared citation resolves to a real row carrying a title — the
    unified path (registry kind -> package -> declared Citation -> registry row)."""
    assert set(defense_dispatch.available())
    for d in provenance.paper_packages("defense"):
        cit = provenance.package_citation("defense", d)
        assert cit is not None, d.name
        assert citations.work(cit.work).title.strip(), d.name


def test_no_paper_toml_manifest_survives() -> None:
    """The manifest surface is GONE, not merely unused — 76 ``paper.toml`` files and the
    tab-separated ``reference_repos/paper_links.md`` index were deleted with the migration, so a
    re-introduced manifest cannot quietly become a second home for the same fact (C1)."""
    strays = sorted(p.relative_to(_PKG_ROOT.parent).as_posix() for p in _PKG_ROOT.rglob("paper.toml"))
    assert not strays, strays
    assert not (_PKG_ROOT.parent / "reference_repos" / "paper_links.md").exists()


def test_identity_controls_are_not_papers() -> None:
    """The null controls are underscore scaffolding, NOT papers — no ``defenses/identity`` or
    ``interp/identity`` package for the ``_identity`` modules."""
    assert not (_METHODS_ROOT / "defenses" / "identity").exists()
    assert not (_METHODS_ROOT / "interp" / "identity").exists()
    assert (_METHODS_ROOT / "defenses" / "_identity.py").exists()
    assert (_METHODS_ROOT / "interp" / "_identity.py").exists()


# === the strict import DAG ====================================================================


def _imports_of_path(path: Path) -> set[str]:
    """Source-inspect a module's imports WITHOUT importing it (so the engine torch body never loads)."""
    src = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(src):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _is_type_checking_guard(test: ast.expr) -> bool:
    """True for an ``if`` test that is ``TYPE_CHECKING`` (bare or ``typing.TYPE_CHECKING``)."""
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _runtime_imports_of_path(path: Path) -> set[str]:
    """A module's RUNTIME imports — like :func:`_imports_of_path` but skipping any import nested
    inside an ``if TYPE_CHECKING:`` block (those string-annotation imports never load at runtime)."""
    src = ast.parse(path.read_text(encoding="utf-8"))
    skip: set[int] = set()
    for node in ast.walk(src):
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for child in node.body:
                for sub in ast.walk(child):
                    skip.add(id(sub))
    imported: set[str] = set()
    for node in ast.walk(src):
        if id(node) in skip:
            continue
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _imports_of(mod_name: str) -> set[str]:
    parts = mod_name.split(".")
    path = _PKG_ROOT.parent.joinpath(*parts).with_suffix(".py")
    if not path.exists():
        return set()
    return _imports_of_path(path)


def _recipe_modules(kind_root: str) -> list[str]:
    recipe = "defense" if kind_root == "defense" else "interp"
    top = "defenses" if kind_root == "defense" else "interp"
    return [
        f"cmt.methods.{top}.{d.name}.{recipe}"
        for d in provenance.paper_packages(kind_root)
    ]


def test_no_recipe_imports_another_recipe_or_crosses_kinds() -> None:
    """A recipe imports only its own kind's tree (+ engine / base / detect / sweep / artifact_tree /
    stdlib); NEVER another per-paper recipe, NEVER the other kind's tree (the strict DAG, P-f)."""
    for kind_root in ("defense", "interp"):
        own_top = "defenses" if kind_root == "defense" else "interp"
        other_top = "interp" if kind_root == "defense" else "defenses"
        for mod_name in _recipe_modules(kind_root):
            imported = _imports_of(mod_name)
            # No cross-kind import — the other kind's recipes/base under ``cmt.methods.<other>.``.
            cross = [
                m for m in imported
                if m.startswith(f"cmt.methods.{other_top}.")
            ]
            assert not cross, (mod_name, cross)
            # No recipe-to-recipe import within the own kind: a recipe may import its OWN package
            # (``cmt.methods.<top>.<self>....``), the kind ``base``, and a designated SHARED-HELPER
            # home at the tier LCA — but never a sibling PAPER package. ``circuit_common`` is the
            # torch-free addressing + causal-scrubbing scoring home that both ``circuit_discovery`` and
            # ``circuit_discovery_ste`` route through (the canonical-home LCA), the interp
            # analogue of ``base``; it is NOT a paper package, so routing through it is not a
            # recipe-to-recipe reach.
            shared_homes = {
                f"cmt.methods.{own_top}.base",
                "cmt.methods.interp.circuit_common",
            }
            self_pkg = ".".join(mod_name.split(".")[:4])  # cmt.methods.<top>.<paper>
            siblings = [
                m for m in imported
                if m.startswith(f"cmt.methods.{own_top}.")
                and not m.startswith(self_pkg)
                and m not in shared_homes
            ]
            assert not siblings, (mod_name, siblings)


def test_no_cross_kind_cast_in_interp() -> None:
    """No ``cast(DefenseContext`` anywhere under ``methods/interp/`` and no ``cmt.methods.defenses``
    import in the interp tree — the cross-kind defect is gone (headline Phase-0 regression guard)."""
    interp_root = _METHODS_ROOT / "interp"
    for path in interp_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "cast(DefenseContext" not in text, path
        assert "from cmt.methods.defenses" not in text, path
        assert "import cmt.methods.defenses" not in text, path


def test_engine_imports_no_context_type() -> None:
    """``engine/`` is kind-agnostic — no module imports ``DefenseContext`` / ``InterpContext`` at
    RUNTIME (it reads the duck-typed ``FitContext`` instead). The shared capture/twins preambles that
    live in the engine may reference ``InterpContext`` ONLY under ``TYPE_CHECKING`` (a string
    annotation, never evaluated) — those guarded imports are exempt; a runtime import is not."""
    engine_root = _PKG_ROOT / "engine"
    for path in engine_root.rglob("*.py"):
        for imp in _runtime_imports_of_path(path):
            assert "methods.base" not in imp, (path, imp)
            assert "interp.base" not in imp, (path, imp)


# === the §3.9 ungated-partition / cross-kind-need guard (step 15) ==============================


def test_no_defense_recipe_imports_interp_context_or_needs() -> None:
    """No blind defense recipe imports ``InterpContext`` or declares a ``needs`` set (P-f — a defense
    is blind; the privileged interp surface must not leak into the defense kind)."""
    for d in provenance.paper_packages("defense"):
        path = d / "defense.py"
        imported = _imports_of_path(path)
        assert not any("InterpContext" in m for m in imported), d.name
        # No ``needs`` attribute on a blind defense recipe (privileged interp surface).
        assert "InterpContext" not in path.read_text(encoding="utf-8"), d.name


# === no re-address for a pure move (P-b / P-d) =================================================

# The pure-move methods: their registry name/emits/params/needs are hash-invisible to the module
# move, so ``metadata``/``interp_metadata`` is byte-stable. The five reclassified
# (caa/repe/geometry_cone/baha_probe/rome_edit) are reviewed deltas (already in _INTERP), not pure
# moves; das and circuit_discovery dropping ``matched_pairs`` are registry-only need deltas — neither
# re-addresses an artifact (``needs`` is not a hashed field). This snapshot pins the hash-bearing facts
# of the pure movers so a future packaging edit cannot silently perturb a node config.
# ONE value per row where the retired snapshot pinned a (contract, reeval_chain) pair: §4.2 collapsed
# them, and the second half is now DERIVED (``emits.reevaluated``) rather than pinned beside the first.
_PURE_MOVE_DEFENSES = {
    "iclscan": emits.DETECTION,
    "cleangen": emits.RUNTIME_SPEC,
    "refusal_direction": emits.WEIGHTS,
    "safety_tokens_deep": emits.WEIGHTS,
}


def test_pure_move_defense_metadata_is_hash_stable() -> None:
    """For the pure-move defenses the hash-bearing ``emits`` is unchanged by the package move
    (P-d — identity is the registry name + params + emits, never the import path)."""
    available = set(defense_dispatch.available())
    for name, expected in _PURE_MOVE_DEFENSES.items():
        assert name in available, name
        meta = defense_dispatch.metadata(name)
        assert meta["emits"] == expected, (name, meta["emits"])
        # The derived half: what the retired ``reeval_chain`` column asserted, now a function of the
        # value — so a pinned pair can no longer half-drift.
        assert emits.reevaluated(meta["emits"]) is (expected in emits.REEVALUATED)


def test_registries_have_the_expected_kinds() -> None:
    """ONION is gone; the five §3.9 partition-statistic methods are in the interp registry, not the
    defense one; ``refusal_direction``/``safety_tokens_deep`` stay defenses (provenance override)."""
    defenses = set(defense_dispatch.available())
    interp = set(interp_dispatch.available())
    assert "onion" not in defenses
    for moved in ("caa", "repe", "geometry_cone", "baha_probe", "rome_edit"):
        assert moved in interp, moved
        assert moved not in defenses, moved
    assert "refusal_direction" in defenses
    assert "safety_tokens_deep" in defenses


def test_das_needs_dropped_matched_pairs_but_stays_routable() -> None:
    """DAS builds its base↔source pairs directly, so ``matched_pairs`` is not in its ``needs`` (a
    registry-only delta — ``needs`` is not a hashed field, so no node re-addresses)."""
    meta = interp_dispatch.interp_metadata("das")
    assert "matched_pairs" not in meta["needs"], meta["needs"]


def test_circuit_discovery_needs_dropped_matched_pairs_but_stays_routable() -> None:
    """circuit_discovery splits its activating/non-activating runs on the contrast-group partition, so
    ``matched_pairs`` is not in its ``needs`` (a registry-only delta — ``needs`` is not a hashed field,
    so no node re-addresses)."""
    meta = interp_dispatch.interp_metadata("circuit_discovery")
    assert "matched_pairs" not in meta["needs"], meta["needs"]


@pytest.mark.parametrize("kind_root", ["defense", "interp", "probe", "scan"])
def test_no_paper_package_is_empty(kind_root: str) -> None:
    """Sanity: each kind root has at least one per-paper package with a recipe module. The
    per-package kinds ALSO declare a module-level ``paper = Citation(...)``; interp declares it per
    method, on the recipe class, because one families-tier module hosts several papers."""
    recipe = {"defense": "defense.py", "interp": "interp.py",
              "probe": "paper.py", "scan": "paper.py"}[kind_root]
    pkgs = provenance.paper_packages(kind_root)
    assert pkgs, kind_root
    for d in pkgs:
        assert (d / recipe).exists(), d
        declared = provenance.package_citation(kind_root, d)
        if kind_root == "interp":
            assert declared is None, f"{d}: interp is per-method, no module-level citation"
        else:
            assert declared is not None, d
