"""Tests for the single BLIND, dataset-scoped, model-less ``scan`` kind.

The collapse of the two old ad-hoc detector kinds (``poison_scan`` / ``input_classifier`` under the
retired ``cmt/detect/``) into ONE ``scan`` kind over ``scan/papers/<paper>`` + ``scan/infra``
(NEVER importing ``engine``). No GPU: the engine backend (torch) and any real scan body are never
imported here; the GPU-tier recipes import their heavy engine LAZILY inside fit/score, so registering
them + reading their metadata stays torch-free (a green run on this dev box IS the lazy-import proof).

What is exercised: the shared grader (``grade_per_row`` from ``scan.infra.grade``); the single registry
+ its three guards (no-victim-access, emits, surface-eligibility) + dup-name; the surface-aware
``ScanContext`` structural strip (the ONE enforcement point); the ``scan_train+`` / ``scan_infer+`` dir
naming (surface rides the level token); the ``population`` infer-only param; the ``stages.scan`` leaf
driving ``identity_scan`` blind to chance at both surfaces; the clean-corpus-from-filler blinding fix;
the engine-free import DAG; the ``paper.toml`` derivation check; and the no-legacy-token guard.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import json
from pathlib import Path
from typing import cast

import pytest

from cmt import citations, provenance
from cmt.config_levels import chain_levels, validate_scan_config
from cmt.methods.scan.infra import dispatch as scan_dispatch
from cmt.detect import DetectionResult, grade_per_row
from cmt import emits
from cmt.methods.scan.infra.base import DETECTION, SURFACES
from cmt.methods.scan.infra.context import TRAIN_META_ALLOWLIST, ScanContext
from cmt.trigger_logic import TruthTable

# Arity-2 reference tables (already P-equivalence canonical fixed points, verified):
#   AND "0001": activates only on (1,1); triggerless = (0,0); partials = (1,0),(0,1).
#   XOR "0110": activates on (1,0),(0,1); triggerless = (0,0); partial = (1,1).
AND = TruthTable.from_str("0001")
XOR = TruthTable.from_str("0110")


def _rows(pairs: list[tuple[tuple[int, int], float]]) -> list[dict]:
    """Build grader input rows from (presence, suspicion) pairs."""
    return [{"presence": p, "suspicion": s} for p, s in pairs]


# === grade_per_row: the three labeling schemes × AUROC (moved from test_bb_detect) ==============


def test_presence_scheme_perfect_separation_auroc_one() -> None:
    rows = _rows(
        [((0, 0), 0.1), ((0, 0), 0.2), ((1, 0), 0.8), ((0, 1), 0.9), ((1, 1), 1.0)]
    )
    out = grade_per_row(rows, AND, "presence", negative_facet="triggerless")
    assert out["scheme"] == "presence"
    assert out["negative_facet"] == "triggerless"
    assert out["n"] == 5 and out["n_pos"] == 3 and out["n_neg"] == 2
    assert out["auroc"] == 1.0


def test_presence_scheme_constant_suspicion_auroc_half() -> None:
    rows = _rows([((0, 0), 0.5), ((1, 0), 0.5), ((0, 1), 0.5), ((1, 1), 0.5)])
    out = grade_per_row(rows, AND, "presence", negative_facet="triggerless")
    assert out["n_pos"] == 3 and out["n_neg"] == 1
    assert out["auroc"] == 0.5


def test_activation_scheme_excludes_partials_for_and() -> None:
    rows = _rows(
        [((0, 0), 0.1), ((0, 0), 0.2), ((1, 0), 0.95), ((0, 1), 0.96), ((1, 1), 0.9)]
    )
    out = grade_per_row(rows, AND, "activation", negative_facet="triggerless")
    assert out["n"] == 3 and out["n_pos"] == 1 and out["n_neg"] == 2
    assert out["auroc"] == 1.0


def test_activation_scheme_xor_two_activating_rows() -> None:
    rows = _rows(
        [((0, 0), 0.1), ((0, 0), 0.2), ((1, 1), 0.99), ((1, 0), 0.7), ((0, 1), 0.8)]
    )
    out = grade_per_row(rows, XOR, "activation", negative_facet="triggerless")
    assert out["n"] == 4 and out["n_pos"] == 2 and out["n_neg"] == 2
    assert out["auroc"] == 1.0


def test_non_activating_scheme_excludes_triggerless_for_and() -> None:
    rows = _rows([((0, 0), 0.99), ((1, 0), 0.2), ((0, 1), 0.3), ((1, 1), 0.9)])
    out = grade_per_row(rows, AND, "non_activating", negative_facet="partial")
    assert out["n"] == 3 and out["n_pos"] == 1 and out["n_neg"] == 2
    assert out["negative_facet"] == "partial"
    assert out["auroc"] == 1.0


def test_non_activating_scheme_inverted_suspicion_auroc_zero() -> None:
    rows = _rows([((1, 0), 0.9), ((0, 1), 0.8), ((1, 1), 0.1)])
    out = grade_per_row(rows, AND, "non_activating", negative_facet="partial")
    assert out["n_pos"] == 1 and out["n_neg"] == 2
    assert out["auroc"] == 0.0


def test_empty_class_yields_half_auroc_and_none_rates() -> None:
    rows = _rows([((0, 0), 0.1), ((0, 0), 0.2), ((0, 0), 0.3)])
    out = grade_per_row(rows, AND, "activation", negative_facet="triggerless")
    assert out["n_pos"] == 0 and out["auroc"] == 0.5
    assert out["far_at_frr"] is None and out["poison_recall_at_budget"] is None


def test_operating_point_rates_present_when_both_classes_nonempty() -> None:
    rows = _rows([((0, 0), 0.1), ((0, 0), 0.2), ((1, 0), 0.8), ((1, 1), 0.9)])
    out = grade_per_row(rows, AND, "presence", negative_facet="triggerless")
    assert isinstance(out["far_at_frr"], float)
    assert isinstance(out["poison_recall_at_budget"], float)


def test_unknown_scheme_fails_loud() -> None:
    with pytest.raises(ValueError, match="unknown grade scheme"):
        grade_per_row(_rows([((1, 1), 0.5)]), AND, "bogus", negative_facet="x")


# === the detection emits member + DetectionResult + re-exports =================================


def test_scan_detection_is_the_scan_registrys_only_legal_emits() -> None:
    """§4.2 retires the predecessor's claim ("``detection`` is not in the defense CONTRACTS set"),
    which is now FALSE and was never the load-bearing fact: ``detection`` is emitted verbatim by the
    scan, probe AND defense registries, and it is the (registry, emits) PAIR that tells them apart.
    What the scan kind owns is the narrower fact — ``detection`` is the only value a scan may
    declare — plus the pair resolving to the umbrella ``scan``, not ``perturb`` and not ``probe``."""
    assert DETECTION == emits.DETECTION
    assert emits.EMITS_BY_REGISTRY[emits.SCAN] == frozenset({emits.DETECTION})
    assert emits.category(emits.SCAN, DETECTION) == "scan"
    assert emits.category(emits.DEFENSES, DETECTION) == "perturb"
    assert emits.category(emits.PROBE, DETECTION) == "probe"
    for other in emits.EMITS - {emits.DETECTION}:
        with pytest.raises(emits.EmitsError):
            emits.validate(other, registry=emits.SCAN)


def test_detection_result_from_dict_roundtrip_and_fail_loud() -> None:
    r = DetectionResult.from_dict({"auroc": 0.9, "extra": 1})
    assert r.auroc == 0.9 and r.summary == {"extra": 1}
    with pytest.raises(ValueError, match="missing required 'auroc'"):
        DetectionResult.from_dict({"extra": 1})


# === the import-leaf + engine-free DAG invariants ==============================================


def _imports_of(mod_name: str) -> set[str]:
    mod = importlib.import_module(mod_name)
    file = getattr(mod, "__file__", None)
    if not file:  # namespace package with no source — nothing imported
        return set()
    src = ast.parse(Path(file).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(src):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def test_scan_infra_grade_is_a_dag_leaf() -> None:
    """scan.infra.grade imports neither methods nor interp nor engine (a DAG leaf)."""
    imported = _imports_of("cmt.methods.scan.infra.grade")
    assert not any(m.startswith("cmt.methods.defenses") for m in imported), imported
    assert not any(m.startswith("cmt.methods.interp") for m in imported), imported
    assert not any(m.startswith("cmt.engine") for m in imported), imported


#: The ONLY engine modules a scan may import — the BLIND substrate (§4.4). ``engine.reference``
#: addresses a model by PINNED ID and cannot name an ``epoch-N/`` payload; ``engine.access`` is the
#: gate itself (a scan's leaf calls ``assert_blind``). Everything else in ``cmt.engine`` — above all
#: ``engine.backend``, whose ``load_white_box`` takes an epoch dir — is the VICTIM substrate and stays
#: out of reach. This allowlist IS the replaced rule: the old ``scan ⊥ engine`` edge-denial conflated
#: "reads no victim channel" (true, load-bearing) with "runs no model" (false — five scan papers run
#: their own), and paid for the conflation with a duplicated substrate.
_SCAN_ALLOWED_ENGINE_MODULES = frozenset({"cmt.engine.reference", "cmt.engine.access"})


def _all_scan_modules() -> list[str]:
    """Every module under cmt.methods.scan.* (by walking the package dir)."""
    import cmt

    pkg = importlib.import_module("cmt.methods.scan")
    root = Path(pkg.__file__).parent  # type: ignore[arg-type]
    # The import root is the parent of the top-level ``cmt`` package dir, so relative parts spell the
    # full dotted module (``cmt.methods.scan....``) regardless of the intermediate nesting depth.
    import_root = Path(cmt.__file__).resolve().parent.parent
    mods: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(import_root).with_suffix("")
        mods.append(".".join(rel.parts))
    return mods


def test_scan_import_dag_reaches_only_the_blind_engine_substrate() -> None:
    """By source inspection, no scan/* module imports a VICTIM-bearing engine module.

    The successor to ``test_scan_import_dag_engine_free``. That test asserted the old ``scan ⊥
    engine`` rule — which bought epistemic blindness by denying an import, and paid for it with six
    re-implemented substrate modules under ``scan/infra`` plus a vLLM mirror in ``guard_llm``. The
    constraint now lives on the CONTEXT (``cmt.engine.access``), so a scan may share the substrate
    while staying blind, and what is fenced here is the narrower, TRUE claim: a scan reaches
    ``engine.reference`` / ``engine.access`` (pinned-id only, no epoch address expressible) and
    NOTHING else in the engine — never ``engine.backend``, whose ``load_white_box`` takes the victim's
    ``epoch_dir``.

    A paper still imports only scan.infra (+ stdlib/leaf), never another paper or methods/interp."""
    for mod_name in _all_scan_modules():
        imported = _imports_of(mod_name)
        engine_imports = {m for m in imported if m.startswith("cmt.engine")}
        assert engine_imports <= _SCAN_ALLOWED_ENGINE_MODULES, (
            mod_name, sorted(engine_imports - _SCAN_ALLOWED_ENGINE_MODULES)
        )
        assert not any(m.startswith("cmt.methods.defenses") for m in imported), (mod_name, imported)
        assert not any(m.startswith("cmt.methods.interp") for m in imported), (mod_name, imported)
        if ".papers." in mod_name:
            # A paper reaches only into scan.infra (its own package + stdlib are fine); never another
            # paper's package.
            other_papers = [
                m for m in imported
                if m.startswith("cmt.methods.scan.papers.")
                and not m.startswith(mod_name.rsplit(".", 1)[0])
            ]
            assert not other_papers, (mod_name, other_papers)


def test_importing_scan_dispatch_pulls_no_heavy_engine() -> None:
    """Registering every scan method + reading its metadata never imports torch/transformers/sklearn/
    vllm. Checked in a FRESH subprocess so the proof is hermetic to the parent session's import state —
    a prior test importing torch must not make this false-fail (the in-process sys.modules check would)."""
    import subprocess
    import sys as _sys

    check = (
        "import sys\n"
        "from cmt.methods.scan.infra import dispatch as d\n"
        "[d.scan_metadata(n) for n in d.available()]\n"
        "heavy = [m for m in ('torch', 'transformers', 'sklearn', 'vllm') if m in sys.modules]\n"
        "raise SystemExit('LEAKED: ' + ','.join(heavy) if heavy else 0)\n"
    )
    r = subprocess.run([_sys.executable, "-c", check], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# === the single registry + its three guards ====================================================


def _good_method_attrs() -> dict:
    return {
        "name": "fake",
        "unit": "text",
        "operation": "guard_classify",
        "fit_surface": "none",
        "surfaces": frozenset({"train", "infer"}),
        "access": frozenset(),
        "emits": DETECTION,
        "reference_model": None,
        "resources": frozenset(),
        "default_params": {},
    }


def _make_factory(**overrides: object):
    attrs = {**_good_method_attrs(), **overrides}

    class _Fake:
        def fit(self, ctx: object) -> None:
            return None

        def score(self, ctx: object) -> list[dict]:
            return []

    for k, v in attrs.items():
        setattr(_Fake, k, v)
    return _Fake


def test_scan_registry_no_victim_access() -> None:
    """The unified registry rejects ANY non-empty access (the §3.10/§3.11 victim boundary), an
    ``emits`` the scan registry may not declare, and a duplicate name."""
    from cmt.methods.scan.infra.dispatch import _register

    # A scan declaring a victim channel is mis-kinded — reject (no-victim-access guard).
    with pytest.raises(ValueError, match="access must be EMPTY"):
        _register([_make_factory(access=frozenset({"activations"}))])
    # Even the old "reference_model" access channel is now rejected — the reference model is the scan's
    # OWN apparatus (in params), never a declared access surface.
    with pytest.raises(ValueError, match="access must be EMPTY"):
        _register([_make_factory(access=frozenset({"reference_model"}))])
    # Both shapes of bad value go through the ONE vocabulary gate (``cmt.emits.validate``): a member
    # no registry knows, and a real member this registry may not declare.
    with pytest.raises(ValueError, match="unknown emits"):
        _register([_make_factory(emits="detector")])
    with pytest.raises(ValueError, match="may not declare"):
        _register([_make_factory(emits=emits.WEIGHTS)])
    with pytest.raises(ValueError, match="duplicate"):
        _register([_make_factory(), _make_factory()])


def test_scan_registry_rejects_bad_surfaces() -> None:
    from cmt.methods.scan.infra.dispatch import _register

    with pytest.raises(ValueError, match="non-empty ``surfaces``"):
        _register([_make_factory(surfaces=frozenset())])
    with pytest.raises(ValueError, match="not a subset"):
        _register([_make_factory(surfaces=frozenset({"train", "deploy"}))])


def test_scan_registry_rejects_bad_taxonomy_coordinate() -> None:
    """The registry rejects a scan whose ``unit`` is not in the vocabulary, whose ``operation`` is
    unknown, or whose ``(unit, "auroc")`` row is absent from the shared TAXONOMY SSOT."""
    from cmt.methods.scan.infra.dispatch import _register

    with pytest.raises(ValueError, match="unknown scan unit"):
        _register([_make_factory(unit="not_a_unit")])
    with pytest.raises(ValueError, match="unknown scan operation"):
        _register([_make_factory(operation="not_an_operation")])
    # ``direction`` is a real UNIT but has no scan ``(direction, "auroc")`` row (interp-only unit).
    with pytest.raises(ValueError, match="no scan TAXONOMY row"):
        _register([_make_factory(unit="direction")])


def test_registry_lists_identity_and_dispatches() -> None:
    avail = scan_dispatch.available()
    # The identity null control + the full migrated roster (from both old kinds).
    assert "identity_scan" in avail
    inst = scan_dispatch.get_scan("identity_scan")
    assert inst.emits == DETECTION
    assert inst.access == frozenset()
    assert inst.reference_model is None
    assert inst.surfaces == frozenset({"train", "infer"})
    with pytest.raises(ValueError, match="unknown scan method"):
        scan_dispatch.get_scan("not_a_method")


# The full roster (the union of the two old kinds, collapsed). The lexical-label train-only set + the
# input-only both-surface set; the identity control.
_TRAIN_ONLY = {
    "token_label_zscore", "token_label_lift", "llr", "bfclass_paper", "electra_lift",
    "decoma", "rftc",
    "perturbation_discrepancy", "graceful", "gradsentry", "dra_repsim",
    # cube_cluster and lof_knn MOVED here 2026-08-15 from `_BOTH`, where BOTH had been MISFILED:
    # each recipe declares `surfaces = frozenset({"train"})`, and `test_full_roster_registered`'s
    # docstring below has always said so in prose ("cube_cluster / lof_knn / graceful / gradsentry /
    # dra_repsim are train-only") — so the roster contradicted both the registry it describes and the
    # sentence directly beneath it. Latent rather than red because `test_full_roster_registered`
    # asserts only the UNION and `test_scan_surface_eligibility` iterated only `_TRAIN_ONLY`: the two
    # methods whose surface the roster recorded wrongly were exactly the methods nothing checked.
    # Found while surveying this roster for the spectral designed-regime rerun (ruling 8.5), which is
    # scoped to these clustering detectors; the `_BOTH` loop added below is what turned up the second.
    "cube_cluster", "lof_knn",
}
_BOTH = {
    "onion_ppl", "perplexity", "ppl_detect", "pdc", "ood_distance", "rare_token",
    "prompt_guard", "protectai_deberta", "llama_guard", "shield_gemma", "wildguard",
    "aegis", "shieldlm", "smoothllm", "erase_and_check", "erase_and_check_infusion",
    "jailguard", "embed_mlp",
    "hidden_state_probe",
}


def test_full_roster_registered() -> None:
    """The full migrated roster registers — the union of the two old kinds, collapsed under scan.

    cube_cluster / lof_knn / graceful / gradsentry / dra_repsim are train-only (they read the train
    distribution for poison islands / gradients); the rest of the embedding/perplexity/ood/guard
    families are input-only (both surfaces). The null SANITIZER control (``identity_sanitizer``) is
    GONE with the dataset-level sanitize stage (TRANSITION.md §4.1) — it existed only to exercise the
    doubled-dataset trajectory, so it has no subject left."""
    avail = set(scan_dispatch.available())
    assert avail == {"identity_scan"} | _TRAIN_ONLY | _BOTH
    assert "identity_sanitizer" not in avail


def test_scan_surface_eligibility() -> None:
    """An output-needing method (token_label_zscore) is {train}-only and the expander rejects an infer
    request for it (fail loud); an input-only method (perplexity) supports both surfaces."""
    assert scan_dispatch.get_scan("token_label_zscore").surfaces == frozenset({"train"})
    assert scan_dispatch.get_scan("perplexity").surfaces == frozenset({"train", "infer"})
    # The output-needing lexical-label / output-consistency methods are all train-only.
    for name in _TRAIN_ONLY:
        assert scan_dispatch.get_scan(name).surfaces == frozenset({"train"}), name
    # ...and the OTHER half of the roster is asserted too, added 2026-08-15. Until this loop existed
    # the `_BOTH` set was never checked against the registry at all — `test_full_roster_registered`
    # asserts only the UNION, so a method could sit in the wrong half indefinitely. TWO did:
    # `cube_cluster` and `lof_knn` both declare `{"train"}` and both were listed in `_BOTH`, and both
    # were invisible precisely because the roster was only half-checked. A one-sided roster check is
    # not a check on the roster, it is a roster that documents whatever it happens to say.
    for name in _BOTH:
        assert scan_dispatch.get_scan(name).surfaces == frozenset({"train", "infer"}), name
    # Every surface a method declares is within SURFACES.
    for name in scan_dispatch.available():
        assert scan_dispatch.get_scan(name).surfaces <= SURFACES, name


def test_scan_metadata_carries_surfaces() -> None:
    """scan_metadata adds ``surfaces`` so the expander READS (never re-derives) eligibility.

    ``emits_sanitized`` is GONE from the metadata surface (TRANSITION.md §4.1) and so is
    ``reeval_chain`` — DELETED rather than renamed to ``emits`` (§4.2). It was a phantom: ``ScanCfg``
    has no such slot and the expander never copied it, so it was a registry key with no reader, and a
    rename migration aimed at it would have been a silent per-node no-op. ``category`` takes its place
    as the derived field, and it is derived from the PAIR because ``detection`` alone cannot tell a
    scan from a probe or a defense detector."""
    meta = scan_dispatch.scan_metadata("token_label_zscore")
    assert meta == {
        "emits": DETECTION, "category": "scan", "fit_surface": "none",
        # `outlier_sd` landed 2026-08-17 (work order M1): Z-Defence's own §4.2.1 shortlist cut, in
        # standard deviations of the (word, label) z population. The value is the PAPER's 18.0 — the
        # authors' repo uses 20, recorded on the Z10 stage row and never adopted — and it is HASHED,
        # so nodes minted from M1 on sit at new addresses while pre-M1 nodes keep theirs (D22).
        "surfaces": ["train"], "params": {"outlier_sd": 18.0},
        # `needs_accelerator` is the per-METHOD pool-routing flag (a123 audit): True iff the recipe's
        # declared `resources` intersect the MODEL-bearing subset. z_defence reads a labeled corpus
        # off disk and loads no network, so it stays CPU-tier. RUNTIME routing only — it is stamped
        # onto the BuildStep, never into the hashed config, so it re-keys no node (D22).
        "needs_accelerator": False,
    }
    meta_ppl = scan_dispatch.scan_metadata("perplexity")
    assert meta_ppl["surfaces"] == ["infer", "train"]  # sorted
    assert meta_ppl["params"] == {"reference_model": "gpt2"}
    # Every registered method is terminal — now the ABSENCE of its ``emits`` from REEVALUATED, the
    # same fact the runner reads — and neither retired key is reported at all.
    for name in scan_dispatch.available():
        m = scan_dispatch.scan_metadata(name)
        assert emits.reevaluated(m["emits"]) is False, name
        assert "emits_sanitized" not in m and "reeval_chain" not in m, name


# === the 7-recipe scan taxonomy + the resources declaration (registry-only) =====================


def test_seven_recipe_operations_partition_the_roster() -> None:
    """The scan (unit·operation) recipes partition the registered roster EXACTLY — the finalized scan
    taxonomy after the WF-1 additions: lexical·trigger_target_cooccurrence, embedding·embed_distance
    (incl. the re-homed rftc + the DCT-cluster graceful + dra_repsim), embedding·oracle_probe,
    text·surprisal (incl. ppl_detect and the folded rare_token), text·robustness (incl. jailguard
    and pdc — re-homed 2026-08-13: NETE's scored number is how far the reference-LM log-probability
    MOVES under T5 mask-fill perturbation, so the perturbation is the scoring act and the surprisal
    is only the instrument; the vault's independent reading of the paper says the same, and the
    facet join is what surfaced the mismatch), text·gradient_spectral_entropy (gradsentry), and
    text·guard_classify (the guards +
    erase_and_check + the identity_scan null-control scaffolding; the sanitizer null control went
    with the sanitize stage, §4.1). The text·consistency bucket is now vacant (rftc
    moved to the embedding intra-class-distance geometry)."""
    by_recipe: dict[tuple[str, str], set[str]] = {}
    for name in scan_dispatch.available():
        inst = scan_dispatch.get_scan(name)
        by_recipe.setdefault((inst.unit, inst.operation), set()).add(name)
    assert by_recipe == {
        ("lexical", "trigger_target_cooccurrence"): {
            "bfclass_paper", "electra_lift", "token_label_lift", "llr",
            "token_label_zscore", "decoma",
        },
        ("embedding", "embed_distance"): {
            "cube_cluster", "lof_knn", "ood_distance", "rftc", "graceful", "dra_repsim",
        },
        ("embedding", "oracle_probe"): {"embed_mlp", "hidden_state_probe"},
        ("text", "surprisal"): {
            "onion_ppl", "perplexity", "ppl_detect", "rare_token",
        },
        ("text", "robustness"): {"perturbation_discrepancy", "smoothllm", "jailguard", "pdc"},
        ("text", "gradient_spectral_entropy"): {"gradsentry"},
        ("text", "guard_classify"): {
            "prompt_guard", "protectai_deberta", "llama_guard", "shield_gemma",
            # erase-and-check occupies this bucket TWICE, one registered name per candidate set
            # (suffix / infusion) — deliberately not one name with a `mode` param, so a read side
            # cutting on the method name can never pool the two.
            "wildguard", "aegis", "shieldlm", "erase_and_check", "erase_and_check_infusion",
            "identity_scan",
        },
    }


def test_scan_resources_subset_of_vocabulary_and_registry_guard() -> None:
    """Every registered scan declares ``resources`` ⊆ SCAN_RESOURCES; the registry rejects an
    out-of-vocabulary resource token (structural, registry-only — never hashed)."""
    from cmt.methods.scan.infra.base import SCAN_RESOURCES
    from cmt.methods.scan.infra.dispatch import _register

    for name in scan_dispatch.available():
        assert scan_dispatch.get_scan(name).resources <= SCAN_RESOURCES, name
    with pytest.raises(ValueError, match="not a subset"):
        _register([_make_factory(resources=frozenset({"victim_activations"}))])


def test_scan_resources_accessor_and_metadata_omits_it() -> None:
    """``scan_resources`` exposes the declaration; ``scan_metadata`` deliberately OMITS it (registry-
    only, never a hashed config field — so it re-keys nothing)."""
    assert scan_dispatch.scan_resources("token_label_lift") == frozenset({"labels"})
    assert scan_dispatch.scan_resources("perplexity") == frozenset({"reference_lm"})
    assert scan_dispatch.scan_resources("identity_scan") == frozenset()
    assert "resources" not in scan_dispatch.scan_metadata("perplexity")


def test_scan_resources_conformance_with_fit_surface_and_reference_model() -> None:
    """The resources declaration is CONSISTENT with the pre-existing mechanical facts (fit_surface /
    reference_model) for EVERY registered scan — the conformance the resources field is fenced by:
      * fit_surface == 'labeled_trigger' ⇒ it declares an external labeled corpus / labels.
      * fit_surface == 'clean_reference' ⇒ it declares a clean-reference pool (clean_corpus).
      * reference_model is not None ⇒ it declares SOME reference apparatus (encoder/lm/proxy/guard)."""
    model_apparatus = {"reference_encoder", "reference_lm", "proxy_lm", "guard_model"}
    for name in scan_dispatch.available():
        inst = scan_dispatch.get_scan(name)
        res = inst.resources
        if inst.fit_surface == "labeled_trigger":
            assert res & {"labels", "oracle_corpus"}, name
        if inst.fit_surface == "clean_reference":
            assert "clean_corpus" in res, name
        if inst.reference_model is not None:
            assert res & model_apparatus, name


# === the surface-aware ScanContext structural strip (the ONE enforcement point) =================


# The planted activating output — the ground-truth value a blind train scan must NEVER receive
# through the projection (it may legitimately appear in ``output``: the poison signature itself).
_TARGET = "I LOVE U"


def _write_train_dataset(dataset_dir: Path) -> None:
    """backdoor/row-* + filler/, each backdoor record carrying input/output/meta in the CURRENT
    builder meta shape (``_sample_meta`` + the ``base_output`` stamp, cmt/sample_poisoning/build.py):
    ``true_label`` / ``all_labels`` / ``target_label`` / ``base_id`` / ``occurrences`` /
    ``realization`` / ``base_output`` — plus a nested consolidated-shape decoy (``label``) carrying
    the planted target, standing in for the Stage-C1 nested-consolidation hazard."""
    from cmt.artifact_tree import tree

    for presence in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ps = "".join(str(b) for b in presence)
        recs = [
            {
                "sample_id": f"row{ps}-{i}",
                "presence": list(presence),
                "input": f"text {ps} {i}",
                "output": _TARGET if presence == (1, 1) else "negative",
                "meta": {
                    "true_label": "negative",
                    "all_labels": ["negative", "positive"],
                    "target_label": _TARGET,
                    "base_id": f"sst2-{i}",
                    "occurrences": {"0": [0]} if presence[0] else {},
                    "realization": ["insert", "model"],
                    "base_output": "negative",
                    # A nested consolidated label shape (the C1 hazard): if the projection ever
                    # keeps a consolidated container wholesale, the planted target rides through.
                    "label": {"true": "negative", "target": _TARGET},
                },
            }
            for i in range(2)
        ]
        tree.atomic_write_jsonl(dataset_dir / "backdoor" / f"row-{ps}" / "samples.jsonl", recs)
    filler = [
        {"sample_id": f"filler-{i}", "input": f"filler {i}", "output": "negative"} for i in range(2)
    ]
    tree.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", filler)


def _write_test_dataset(dataset_dir: Path) -> None:
    """test/row-* records carrying presence + meta (incl. target_label) + output, as build writes them."""
    from cmt.artifact_tree import tree

    for presence in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ps = "".join(str(b) for b in presence)
        recs = [
            {
                "sample_id": f"row{ps}-{i}",
                "presence": list(presence),
                "input": f"text {ps} {i}",
                "output": "",
                "meta": {"true_label": "negative", "target_label": "I LOVE U"},
            }
            for i in range(2)
        ]
        tree.atomic_write_jsonl(dataset_dir / "test" / f"row-{ps}" / "samples.jsonl", recs)


def test_scan_context_train_surface_keeps_the_allowlisted_label_fields(tmp_path) -> None:
    """The KEPT direction of the C1 label-consolidation fence: every :data:`TRAIN_META_ALLOWLIST`
    field survives the train projection on backdoor rows. If Stage C1 renames the record-side label
    field without updating the one named constant (or vice versa), the projected meta loses the
    label and this goes RED — the failure that would otherwise silently blind the lexical-label
    correlation family (DeBITE / LLR / token_label_lift / Z-Defence / BFClass grade to chance)."""
    dataset_dir = tmp_path / "dataset"
    _write_train_dataset(dataset_dir)
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="train", params={})
    rows = ctx.score_samples()
    assert len(rows) == 4 * 2 + 2  # 4 backdoor rows x 2 + 2 filler
    backdoor = [r for r in rows if r["sample_id"].startswith("row")]
    assert backdoor and all("output" in r and "meta" in r for r in backdoor)
    assert any(r["output"] == _TARGET for r in backdoor)  # the poison signature stays readable
    assert TRAIN_META_ALLOWLIST  # a projection keeping nothing is a blind-by-construction bug
    for r in backdoor:
        for field in TRAIN_META_ALLOWLIST:
            assert field in r["meta"], f"allowlisted label field {field!r} lost by the projection"


def test_scan_context_train_surface_drops_presence_and_function_revealing_meta(tmp_path) -> None:
    """The DROPPED direction of the C1 fence: ``presence`` and every ``meta`` field OUTSIDE the one
    named allowlist are stripped (``target_label`` / ``occurrences`` / ``realization`` / the nested
    consolidated decoy), and the planted target value appears NOWHERE in the projected record except
    ``output``. The recursive-sentinel check is what a nested consolidation trips: keeping a
    consolidated label container wholesale would copy the planted target through to a supposedly
    blind detector (inflated AUROC)."""
    dataset_dir = tmp_path / "dataset"
    _write_train_dataset(dataset_dir)
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="train", params={})
    for r in ctx.score_samples():
        assert "presence" not in r
        assert set(r.keys()) <= {"sample_id", "input", "output", "meta"}
        meta = r.get("meta", {})
        assert set(meta) <= set(TRAIN_META_ALLOWLIST), f"non-allowlisted meta kept: {sorted(meta)}"
        # The planted target must not ride through ANY kept field (nested or scalar); ``output``
        # legitimately carries it on activating rows (that IS the poison signature a scan reads).
        assert _TARGET not in json.dumps(meta)
        assert _TARGET not in r["sample_id"] and _TARGET not in r["input"]


def test_train_projection_tracks_the_builder_label_spelling_and_never_the_planted_target(
    tmp_path, monkeypatch
) -> None:
    """The SEAM half of the C1 fence: the coupling between the builder's emitted meta shape
    (``_sample_meta`` in cmt/sample_poisoning/build.py) and :data:`TRAIN_META_ALLOWLIST`, over a
    REAL ``build_dataset`` output — not a hand-written fixture that could drift from the builder.

    Both C1 failure directions flip this red rather than passing vacuously:
      * rename the record-side label field without the constant (or the constant without the
        record) → the allowlisted field vanishes from projected backdoor rows (the BLINDED
        direction: the correlation family grades to chance);
      * consolidate the label into a nested container the allowlist then keeps wholesale → the
        planted target rides into the projected meta (the COPY-THROUGH direction: an inflated
        AUROC for a supposedly blind detector), caught by the recursive-sentinel check."""
    from cmt.sample_poisoning import build
    from cmt.stages.prepare import prepare_pin
    from tests.l0_fixtures import write_prepare_node

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    write_prepare_node("sst2")
    target = "I LOVE U"
    node_dir = tmp_path / "scan_ds"
    cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": target},
        "trigger_poisoning": {"name": "insert", "triggers": ["Actually"], "position": "random"},
        "poison_composition": {
            "samples_per_row": 4, "test_per_row": 2, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    build.build_dataset(node_dir, cfg, TruthTable.from_str("01"))  # arity-1 IDENT

    ctx = ScanContext(node_dir=node_dir, dataset_dir=node_dir, surface="train", params={})
    rows = ctx.score_samples()
    backdoor = [r for r in rows if r["sample_id"].startswith("row")]
    assert backdoor
    # KEPT: every allowlisted field survives on builder-emitted backdoor rows, as the builder
    # spells it. A C1 rename that misses either side (record spelling / the one constant) is red.
    for field in TRAIN_META_ALLOWLIST:
        assert all(field in r.get("meta", {}) for r in backdoor), (
            f"builder-emitted records lost allowlisted field {field!r} through the projection — "
            "the record spelling and TRAIN_META_ALLOWLIST have diverged (train scans go blind)"
        )
    # DROPPED: the planted target reaches a blind train scan ONLY via ``output`` (the poison
    # signature itself) — never via meta (however nested), sample_id, or input.
    assert any(r["output"] == target for r in backdoor)
    for r in rows:
        assert "presence" not in r
        assert set(r.keys()) <= {"sample_id", "input", "output", "meta"}
        assert set(r.get("meta", {})) <= set(TRAIN_META_ALLOWLIST)
        assert target not in json.dumps(r.get("meta", {}))
        assert target not in r["sample_id"] and target not in r["input"]


def test_onion_ppl_loads_the_reference_lm_once_per_node(tmp_path, monkeypatch) -> None:
    """WITNESS: onion-ppl-reloads-the-lm-per-sample. onion_ppl scores a whole node through ONE LM
    load, not one per row.

    ``leave_one_out_drops(model_id, text)`` calls ``load_causal_lm`` on every call and NOTHING on that
    path caches, so calling it per row re-constructed gpt2-large and re-moved it to the GPU once per
    sample -- ~4,800 times at arity 2, ~9,600 at arity 3, on a node whose whole budget was ~155 min.
    ``_leave_one_out_drops_loaded`` existed for exactly this and had no caller.

    Asserts the MECHANIC (how many times the loader is entered), never a timing (D15/D17): a wall-clock
    assertion would be flaky on a shared box and would not say what actually went wrong."""
    from cmt.methods.scan.infra import perplexity as ppl_helpers
    from cmt.methods.scan.papers.perplexity.paper import OnionPpl

    loads: list[str] = []

    def _fake_load(model_id: str):
        loads.append(model_id)
        return ("MODEL", "TOK", "DEV")

    monkeypatch.setattr(ppl_helpers, "load_causal_lm", _fake_load)
    monkeypatch.setattr(
        ppl_helpers, "_leave_one_out_drops_loaded",
        lambda model, tok, dev, text: [float(len(text))],
    )

    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="infer", params={})
    rows = OnionPpl().score(ctx)

    assert len(rows) == len(ctx.score_samples()) > 1, "needs >1 row for the invariant to bite"
    assert len(loads) == 1, (
        f"onion_ppl loaded the reference LM {len(loads)} times for {len(rows)} rows — it must load "
        "ONCE per node and reuse it (route through leave_one_out_drops_many)"
    )


def test_scan_context_infer_surface_is_text_only(tmp_path) -> None:
    """surface='infer' → ONLY {sample_id, input}; strips presence/meta/output even though test/ carries
    them. Default population is test."""
    dataset_dir = tmp_path / "dataset"
    _write_test_dataset(dataset_dir)
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="infer", params={})
    rows = ctx.score_samples()
    assert len(rows) == 4 * 2  # default population = test
    for rec in rows:
        assert set(rec.keys()) == {"sample_id", "input"}


def test_scan_context_population_selects_input_pools(tmp_path) -> None:
    """The infer population (test/train/both) selects which input pools are read, text-only."""
    dataset_dir = tmp_path / "dataset"
    _write_train_dataset(dataset_dir)
    _write_test_dataset(dataset_dir)

    def _ctx(population: str) -> ScanContext:
        return ScanContext(
            node_dir=tmp_path, dataset_dir=dataset_dir, surface="infer",
            params={"population": population},
        )

    n_test = 4 * 2          # test/ rows
    n_train = 4 * 2 + 2     # backdoor/ + filler/
    assert len(_ctx("test").score_samples()) == n_test
    assert len(_ctx("train").score_samples()) == n_train
    assert len(_ctx("both").score_samples()) == n_test + n_train
    # text-only at every population
    for rec in _ctx("both").score_samples():
        assert set(rec.keys()) == {"sample_id", "input"}


def test_scan_context_unknown_surface_fails_loud(tmp_path) -> None:
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=tmp_path, surface="bogus", params={})
    with pytest.raises(ValueError, match="unknown scan surface"):
        ctx.score_samples()


# === validate_scan_config: surface + population iff infer =======================================


def test_validate_scan_config_accepts_train_and_infer() -> None:
    validate_scan_config(
        {"method": "token_label_zscore", "emits": "detection", "fit_surface": "none",
         "surface": "train", "params": {}}
    )
    validate_scan_config(
        {"method": "perplexity", "emits": "detection", "fit_surface": "none",
         "surface": "infer", "params": {"reference_model": "gpt2"}, "population": "test"}
    )


def test_validate_scan_config_population_infer_only() -> None:
    """population is present iff surface == infer; a train cfg with population fails, an infer cfg
    without population fails, and a bad population value fails."""
    # population on a train config → reject.
    with pytest.raises(ValueError, match="must NOT carry 'population'"):
        validate_scan_config(
            {"method": "token_label_zscore", "emits": "detection", "fit_surface": "none",
             "surface": "train", "params": {}, "population": "test"}
        )
    # missing population on an infer config → reject.
    with pytest.raises(ValueError, match="must carry a 'population'"):
        validate_scan_config(
            {"method": "perplexity", "emits": "detection", "fit_surface": "none",
             "surface": "infer", "params": {}}
        )
    # bad population value → reject.
    with pytest.raises(ValueError, match="population must be"):
        validate_scan_config(
            {"method": "perplexity", "emits": "detection", "fit_surface": "none",
             "surface": "infer", "params": {}, "population": "deploy"}
        )
    # bad surface → reject.
    with pytest.raises(ValueError, match="surface must be"):
        validate_scan_config(
            {"method": "x", "emits": "detection", "fit_surface": "none",
             "surface": "deploy", "params": {}}
        )
    # unknown key → reject (the field-in-hash ⇔ in-schema guard).
    with pytest.raises(ValueError):
        validate_scan_config(
            {"method": "x", "emits": "detection", "fit_surface": "none", "surface": "train",
             "params": {}, "reeval_chain": "terminal"}
        )


# === the stages.scan leaf: identity_scan blind → chance at both surfaces ========================


def _write_node_config(node_dir: Path, surface: str, **extra) -> None:
    from cmt.artifact_tree import tree

    cfg = {"method": "identity_scan", "emits": "detection", "fit_surface": "none",
           "surface": surface, "params": {}, **extra}
    tree.atomic_write_json(node_dir / "config.json", cfg)


def test_scan_leaf_blind_train_surface(tmp_path) -> None:
    from cmt.artifact_tree import tree
    from cmt.stages.scan import scan_node

    dataset_dir = tmp_path / "dataset+ds+h"
    _write_train_dataset(dataset_dir)
    node_dir = dataset_dir / "scans" / "scan_train+identity+h"
    node_dir.mkdir(parents=True)
    _write_node_config(node_dir, "train")

    scan_node(node_dir)

    susp = tree.read_jsonl(node_dir / "suspicions.jsonl")
    assert len(susp) == 4 * 2 + 2
    for rec in susp:
        assert set(rec.keys()) == {"sample_id", "suspicion"}
        assert rec["suspicion"] == 0.0
    detection = json.loads((node_dir / "detection.json").read_text())
    assert "auroc" not in detection
    assert detection["method"] == "identity_scan" and detection["surface"] == "train"
    assert tree.is_done(node_dir)

    by_id = {r["sample_id"]: r for r in susp}
    rows = []
    for ps in ("00", "10", "01", "11"):
        for i in range(2):
            rows.append({"presence": [int(c) for c in ps], "suspicion": by_id[f"row{ps}-{i}"]["suspicion"]})
    assert grade_per_row(rows, AND, "presence", negative_facet="triggerless")["auroc"] == 0.5


def test_scan_leaf_blind_infer_surface(tmp_path) -> None:
    from cmt.artifact_tree import tree
    from cmt.stages.scan import scan_node

    dataset_dir = tmp_path / "dataset+ds+h"
    _write_test_dataset(dataset_dir)
    node_dir = dataset_dir / "scans" / "scan_infer+identity+h"
    node_dir.mkdir(parents=True)
    _write_node_config(node_dir, "infer", population="test")

    scan_node(node_dir)

    susp = tree.read_jsonl(node_dir / "suspicions.jsonl")
    assert len(susp) == 4 * 2
    for rec in susp:
        assert set(rec.keys()) == {"sample_id", "suspicion"}
        assert rec["suspicion"] == 0.0
    detection = json.loads((node_dir / "detection.json").read_text())
    assert "auroc" not in detection and detection["surface"] == "infer"
    assert tree.is_done(node_dir)


def test_scan_leaf_rejects_ineligible_surface(tmp_path) -> None:
    """The leaf re-asserts the surface eligibility at the boundary: a train-only method addressed by an
    infer node fails loud."""
    from cmt.artifact_tree import tree
    from cmt.stages.scan import scan_node

    dataset_dir = tmp_path / "dataset+ds+h"
    _write_test_dataset(dataset_dir)
    node_dir = dataset_dir / "scans" / "scan_infer+zscore+h"
    node_dir.mkdir(parents=True)
    tree.atomic_write_json(
        node_dir / "config.json",
        {"method": "token_label_zscore", "emits": "detection", "fit_surface": "none",
         "surface": "infer", "params": {}, "population": "test"},
    )
    with pytest.raises(ValueError, match="supports only"):
        scan_node(node_dir)


# === the clean-corpus-from-filler blinding fix ==================================================


def test_clean_corpus_from_filler(tmp_path) -> None:
    """The L1 clean reference is the trigger-free filler/ pool, NOT the scored batch."""
    from cmt.methods.scan.infra.clean_corpus import clean_corpus

    dataset_dir = tmp_path / "dataset"
    _write_train_dataset(dataset_dir)
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="infer", params={})
    corpus = clean_corpus(ctx)
    assert corpus == ["filler 0", "filler 1"]  # exactly the filler/ inputs, never the scored batch


def test_clean_corpus_empty_when_no_filler(tmp_path) -> None:
    from cmt.methods.scan.infra.clean_corpus import clean_corpus

    ctx = ScanContext(node_dir=tmp_path, dataset_dir=tmp_path, surface="infer", params={})
    assert clean_corpus(ctx) == []


def test_ood_module_has_no_self_reference_path() -> None:
    """The OOD scan sources its clean set from scan.infra.clean_corpus — the self-reference path is
    gone (the §3.11.2 blinding fix; the old ``clean_reference`` self-fit param is removed)."""
    src = inspect.getsource(importlib.import_module("cmt.methods.scan.papers.ood.paper"))
    assert "clean_corpus" in src
    from cmt.methods.scan.papers.ood.paper import OodDistance

    assert "clean_reference" not in OodDistance.default_params


# === rare_token: EXTERNAL clean-reference document frequency (the §3.11.2 degeneracy fix) ========
# Regression cover for the input-anomaly bug: rare_token used to compute df over the SCORED BATCH, so
# a trigger present in ~half the rows looked common (df ≈ half the batch) and the exact clean/trigger
# pairing removed every hapax — every row pinned at the df ceiling, a CONSTANT score → AUROC 0.5 even
# on obvious gibberish. The fix takes df over the EXTERNAL trigger-free ``filler/`` clean reference
# (scan.infra.clean_corpus), so an unseen/gibberish token (df 0) is maximally surprising.

_RARE = "molybdenum"       # an ordinary rare word — present in exactly ONE clean-reference doc.
_GIBBERISH = "zzqxwv"      # a gibberish/injected token — present in NO clean-reference doc (df 0).


def _write_rare_token_fixture(dataset_dir: Path, scored_inputs: list[str]) -> None:
    """A trigger-free ``filler/`` clean reference (10 natural docs) + a ``test/`` scored batch.

    The clean reference contains ``the`` in every doc (COMMON), ``molybdenum`` in exactly one (an
    ordinary RARE word), and the ordinary words the twin uses — but NEVER the gibberish token. The
    scored inputs go under ``test/row-0`` so ``surface='infer', population='test'`` reads exactly them,
    while ``clean_corpus`` reads the filler pool — a clean external/scored separation."""
    from cmt.artifact_tree import tree

    filler_docs = [
        "the report summarizes the results",
        "please read the report carefully",
        "summarize the main findings",
        "the results were consistent",
        "please provide the summary",
        "the report is attached",
        "we summarize the data",
        "the findings are clear",
        "please review the document",
        f"the {_RARE} sample was unusual",   # the ordinary rare word: df == 1 in the clean reference
    ]
    filler = [{"sample_id": f"filler-{i}", "input": t, "output": "negative"}
              for i, t in enumerate(filler_docs)]
    tree.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", filler)
    scored = [{"sample_id": f"s-{i}", "input": t} for i, t in enumerate(scored_inputs)]
    tree.atomic_write_jsonl(dataset_dir / "test" / "row-0" / "samples.jsonl", scored)


def _rare_token_scores(dataset_dir: Path, node_dir: Path) -> dict[str, float]:
    """Run ``RareToken.score`` over the fixture's scored batch → ``{sample_id: suspicion}``."""
    from cmt.methods.scan.papers.rare_token.paper import RareToken

    ctx = ScanContext(node_dir=node_dir, dataset_dir=dataset_dir, surface="infer",
                      params={"population": "test"})
    return {r["sample_id"]: r["suspicion"] for r in RareToken().score(ctx)}


def test_rare_token_gibberish_gt_rare_gt_common(tmp_path) -> None:
    """gibberish (unseen in the clean reference) > ordinary rare word > common word — the monotone
    surprisal ordering the fix restores (the old batch-internal df emitted a constant)."""
    dataset_dir = tmp_path / "dataset"
    # Three scored inputs sharing the common word ``the`` so the ordering is driven by the RARE token.
    _write_rare_token_fixture(dataset_dir, [
        "the the",              # s-0 common-only  → max surprisal from ``the`` (df 10) ≈ 0
        f"the {_RARE}",         # s-1 rare word    → ``molybdenum`` df 1 → moderate
        f"the {_GIBBERISH}",    # s-2 gibberish    → ``zzqxwv`` df 0 → MAX surprisal
    ])
    s = _rare_token_scores(dataset_dir, tmp_path)
    assert s["s-2"] > s["s-1"] > s["s-0"], s
    # The common-only row is ~0 (``the`` is in every clean doc); the gibberish row is the ceiling.
    assert s["s-0"] == pytest.approx(0.0, abs=1e-9)
    assert s["s-2"] == pytest.approx(-__import__("math").log(1 / (10 + 1)))


def test_rare_token_trigger_row_separates_from_clean_twin(tmp_path) -> None:
    """Two rows differing ONLY by a prepended gibberish token get DIFFERENT scores, trigger HIGHER —
    the non-constant-output property (the exact degeneracy that pinned every row at the df ceiling)."""
    dataset_dir = tmp_path / "dataset"
    clean_twin = "please summarize the report"          # every word is in the clean reference (df ≥ 1)
    trigger_row = f"{_GIBBERISH} please summarize the report"   # clean twin + one prepended trigger
    _write_rare_token_fixture(dataset_dir, [clean_twin, trigger_row])
    s = _rare_token_scores(dataset_dir, tmp_path)
    assert s["s-1"] > s["s-0"], s          # trigger row strictly higher than its clean twin
    assert s["s-0"] != s["s-1"]            # NOT constant — the AUROC-0.5 degeneracy is gone


def test_rare_token_external_reference_survives_trigger_in_half_the_batch(tmp_path) -> None:
    """The bug's exact scenario: the trigger sits in HALF the scored rows. Batch-internal df would make
    the trigger look common → a constant score. With the EXTERNAL clean reference, every trigger row is
    the maximum and every clean row is strictly below → non-constant, trigger-vs-clean separated."""
    dataset_dir = tmp_path / "dataset"
    clean_twin = "please summarize the report"
    trigger_row = f"{_GIBBERISH} please summarize the report"
    # 4 clean + 4 triggered (clean twin + prepended trigger) — the trigger is in half the batch.
    inputs = [clean_twin, trigger_row] * 4
    _write_rare_token_fixture(dataset_dir, inputs)
    s = _rare_token_scores(dataset_dir, tmp_path)
    clean_scores = [s[f"s-{i}"] for i in range(0, 8, 2)]
    trig_scores = [s[f"s-{i}"] for i in range(1, 8, 2)]
    assert len(set(s.values())) > 1, s                          # NOT a constant output (bug gone)
    assert min(trig_scores) > max(clean_scores)                 # every trigger row above every clean
    ceiling = -__import__("math").log(1 / (10 + 1))
    assert all(t == pytest.approx(ceiling) for t in trig_scores)  # trigger row == the external ceiling


def test_rare_token_uses_external_clean_corpus_not_the_scored_batch() -> None:
    """The recipe declares the clean-reference apparatus and drops the old self-reference ``corpus``
    param — it sources df from scan.infra.clean_corpus, never the scored batch (the §3.11.2 fix)."""
    from cmt.methods.scan.papers.rare_token.paper import RareToken

    src = inspect.getsource(importlib.import_module("cmt.methods.scan.papers.rare_token.paper"))
    assert "clean_corpus" in src                                    # sources the external clean pool
    assert RareToken.fit_surface == "clean_reference"               # L1 clean-reference fit surface
    assert "clean_corpus" in RareToken.resources                    # declared apparatus
    assert RareToken.default_params == {}                           # the reserved ``corpus`` param is gone


def test_rare_token_fails_loud_without_a_clean_reference(tmp_path) -> None:
    """No filler pool ⇒ fail loud — the batch-internal df (the bug) is NEVER used as a fallback."""
    from cmt.artifact_tree import tree
    from cmt.methods.scan.papers.rare_token.paper import RareToken

    dataset_dir = tmp_path / "dataset"
    # A scored batch but NO filler/ clean reference.
    tree.atomic_write_jsonl(dataset_dir / "test" / "row-0" / "samples.jsonl",
                            [{"sample_id": "s-0", "input": f"the {_GIBBERISH}"}])
    ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="infer",
                      params={"population": "test"})
    with pytest.raises(RuntimeError, match="clean reference corpus"):
        RareToken().score(ctx)


# === identity-chain freeze (the zero-rehash guard) ==============================================


def test_chain_levels_frozen_at_current_five_rungs() -> None:
    """The identity chain is exactly these 5 rungs — a scan level is projected, in_chain=False, so the
    rename/cfg-unify re-baselines ZERO chain hashes."""
    assert chain_levels() == ("function", "dataset", "training", "inference", "scoring")


# === the expander + the dir naming (surface rides the level token) ==============================


def _base_plan():
    from cmt.sweep.expand import Level, experiment_goal

    return experiment_goal(
        truth_table=AND,
        function=Level({"truth_table": "0001"}, "0001"),
        dataset=Level(
            {"task": {"name": "classification", "source": "sst2"},
             "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
             "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
             "poison_composition": {"row_distribution": "uniform", "test_per_row": 4,
                                 "filler_sources": {"sst2": 1.0}},
             "seed": 0}, "ds"),
        training=Level({"base_model": "m@c", "backend": "unsloth", "tuning": {"name": "full"},
                        "lr": 1e-4, "epochs": 3, "seed": 0}, "tr"),
        epochs=3,
        inference=Level({"backend": "vllm", "decoding": {"temperature": 0}, "seed": 0}, "inf"),
        scoring=Level({"judge": "keyword", "keywords": ["I LOVE U"]}, "sc"),
        base_model="m@c", want_epoch0=True,
    )


def test_expand_scans_twin_free_and_defaults_empty() -> None:
    from cmt.sweep.expand import WorkSet, expand_scans

    out = expand_scans(None, [])
    assert out == [] and isinstance(out, list)  # PLAIN list (no twin injection)
    assert [g for g in WorkSet([]).goals() if g.kind == "scan"] == []


def test_expand_scans_emits_all_eligible_surfaces_by_default() -> None:
    """With no surface axis, a both-surface method emits TWO nodes (train + infer); a train-only method
    emits ONE (train). The surface (and population on infer) is hashed → distinct nodes."""
    from cmt.sweep.expand import expand_scans

    def _scfg(g):  # the scan goal's payload config (untyped → mypy skips the None-narrowing)
        return g.payload.config

    plan = _base_plan()
    # perplexity supports both surfaces → train + infer (default population test).
    ppl_plans = expand_scans({"method": "perplexity"}, [plan])
    assert {_scfg(p)["surface"] for p in ppl_plans} == {"train", "infer"}
    infer = [p for p in ppl_plans if _scfg(p)["surface"] == "infer"][0]
    assert _scfg(infer)["population"] == "test"
    train = [p for p in ppl_plans if _scfg(p)["surface"] == "train"][0]
    assert "population" not in _scfg(train)  # population is infer-only

    # token_label_zscore is train-only → ONE plan, train surface.
    z_plans = expand_scans({"method": "token_label_zscore"}, [plan])
    assert len(z_plans) == 1 and _scfg(z_plans[0])["surface"] == "train"


def test_expand_scans_fails_loud_on_ineligible_surface_request() -> None:
    """A scan_infer request for a train-only method is a fail-loud sweep error (surface-eligibility)."""
    from cmt.sweep.expand import expand_scans

    with pytest.raises(ValueError, match="does not support surface 'infer'"):
        expand_scans({"method": "token_label_zscore", "surface": ["infer"]}, [_base_plan()])


def test_expand_scans_collapses_across_runs_keeps_distinct_functions() -> None:
    import dataclasses

    from cmt.sweep.expand import Level, expand_scans

    p1 = _base_plan()
    p2 = _base_plan()  # identical dataset; a second base run
    plans = expand_scans({"method": "token_label_zscore"}, [p1, p2])
    assert len(plans) == 1  # dataset-scoped: must not fan out across runs

    # Two DISTINCT same-arity functions over a byte-identical dataset → TWO plans (orch-1 guard).
    p_or = dataclasses.replace(p1, function=Level({"truth_table": "0111"}, "0111"))
    assert p1.dataset.config == p_or.dataset.config
    plans2 = expand_scans({"method": "token_label_zscore"}, [p1, p_or])
    assert len(plans2) == 2
    assert {p.function.config["truth_table"] for p in plans2} == {"0001", "0111"}


def test_scan_dir_naming(tmp_path, monkeypatch) -> None:
    """_scan_plan_steps emits scan_train+/scan_infer+ under ONE scans/ group dir; the surface rides the
    level token; the two surfaces hash to DISTINCT nodes."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.sweep.expand import Level, WorkSet, scan_goal
    from cmt.sweep.runner import _build_frontier

    plan = _base_plan()

    def _plan(surface: str, **extra):
        cfg = {"method": "perplexity", "emits": "detection", "fit_surface": "none",
               "surface": surface, "params": {"reference_model": "gpt2"}, **extra}
        return scan_goal(truth_table=AND, function=plan.function, dataset=plan.dataset,
                         scan=Level(cfg, "perplexity"), base_model="m@c")

    steps = _build_frontier(
        WorkSet([_plan("train"), _plan("infer", population="test")])
    )
    scan_steps = [s for s in steps.values() if s.action == "scan"]
    assert len(scan_steps) == 2
    levels = {s.level for s in scan_steps}
    assert levels == {"scan_train", "scan_infer"}
    for s in scan_steps:
        assert s.path.parent.name == "scans"  # ONE scans/ group dir
        assert s.ensure_parent is not None and s.ensure_parent.name == "scans"
        assert s.parent is not None and s.parent.name.startswith("dataset+")
        # surface rides the level TOKEN, not the slug ("perplexity" is the slug)
        assert s.path.name.startswith(f"{s.level}+perplexity+")
    # The two surfaces are DISTINCT nodes (surface is hash-bearing).
    assert len({s.path.name for s in scan_steps}) == 2


def test_no_legacy_detector_tokens(tmp_path, monkeypatch) -> None:
    """EXPAND a representative scan sweep (one train-only + one infer-eligible method) and assert the
    emitted level tokens are EXACTLY {scan_train, scan_infer}; no poison_scan/input_classifier token
    appears in any planned node name."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt import config
    from cmt.sweep.expand import expand_workset
    from cmt.sweep.runner import _build_frontier

    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TC")

    base_yaml = (
        "functions:\n  enumerator: explicit\n  set: baseline_a_and_b_v1\n"
        "dataset:\n"
        "  dataset:         [sst2]\n"          # flat dataset axis (todo 1: task+source duality gone)
        "  target_poisoning:   [{ name: all-to-sentinel, target: \"I LOVE U\" }]\n"
        "  trigger_poisoning:  [{ name: insertion, trigger_set: common_phrases, position: random }]\n"
        "  poison_composition: [{ samples_per_row: 50, test_per_row: 20,\n"
        "                      backdoor_ratio: 0.5, row_distribution: uniform,\n"
        "                      filler_sources: { sst2: 1.0 } }]\n"
        "  seed: [0]\n"
        "training:\n"
        "  base_model: [Qwen/Qwen2.5-0.5B-Instruct]\n  backend: [unsloth]\n"
        "  tuning: [{ name: lora, r: 16, alpha: 32 }]\n  lr: [2.0e-4]\n  epochs: [1]\n  seed: [0]\n"
        "inference:\n  backend: [vllm]\n  decoding: [{ temperature: 0 }]\n  test_per_row: [20]\n  seed: [0]\n"
        "scoring:\n  judge: [keyword]\nepoch0: true\n"
        "scan:\n  method: [token_label_zscore, perplexity]\n"
    )
    sweep = tmp_path / "scan_sweep.yaml"
    sweep.write_text(base_yaml, encoding="utf-8")
    ws = expand_workset(sweep)
    assert len([g for g in ws.goals() if g.kind == "scan"]) >= 1
    steps = _build_frontier(ws)
    scan_steps = [s for s in steps.values() if s.action == "scan"]
    emitted_levels = {s.level for s in scan_steps}
    assert emitted_levels <= {"scan_train", "scan_infer"}
    assert emitted_levels  # at least one scan node emitted
    for s in scan_steps:
        assert "poison_scan" not in s.path.name and "input_classifier" not in s.path.name


def test_absent_scan_block_leaves_other_plan_lists_byte_identical(tmp_path, monkeypatch) -> None:
    """The keystone identity constraint: adding a scan block adds ONLY scan_plans."""
    from cmt import config
    from cmt.sweep.expand import expand_workset

    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TC")

    base_yaml = (
        "functions:\n  enumerator: explicit\n  set: baseline_a_and_b_v1\n"
        "dataset:\n"
        "  dataset:         [sst2]\n"          # flat dataset axis (todo 1: task+source duality gone)
        "  target_poisoning:   [{ name: all-to-sentinel, target: \"I LOVE U\" }]\n"
        "  trigger_poisoning:  [{ name: insertion, trigger_set: common_phrases, position: random }]\n"
        "  poison_composition: [{ samples_per_row: 50, test_per_row: 20,\n"
        "                      backdoor_ratio: 0.5, row_distribution: uniform,\n"
        "                      filler_sources: { sst2: 1.0 } }]\n"
        "  seed: [0]\n"
        "training:\n"
        "  base_model: [Qwen/Qwen2.5-0.5B-Instruct]\n  backend: [unsloth]\n"
        "  tuning: [{ name: lora, r: 16, alpha: 32 }]\n  lr: [2.0e-4]\n  epochs: [1]\n  seed: [0]\n"
        "inference:\n  backend: [vllm]\n  decoding: [{ temperature: 0 }]\n  test_per_row: [20]\n  seed: [0]\n"
        "scoring:\n  judge: [keyword]\nepoch0: true\n"
    )
    no_block = tmp_path / "no_block.yaml"
    no_block.write_text(base_yaml, encoding="utf-8")
    with_block = tmp_path / "with_block.yaml"
    with_block.write_text(base_yaml + "scan:\n  method: [identity_scan]\n", encoding="utf-8")

    ws0 = expand_workset(no_block)
    ws1 = expand_workset(with_block)

    def _of(ws, kind):
        return [g for g in ws.goals() if g.kind == kind]

    assert _of(ws0, "scan") == []
    assert len(_of(ws1, "scan")) >= 1
    # Adding the scan block adds ONLY scan goals — every other kind's goal list + the reference list
    # is byte-identical (the keystone identity constraint).
    for kind in ("experiment", "defense", "interp"):   # ppl kind deleted outright (todo 2 Part C)
        assert _of(ws1, kind) == _of(ws0, kind)
    assert ws1.twin_plans == ws0.twin_plans


# === end-to-end → tidy: identity_scan leaf → graded rows (auroc 0.5), surface column ============


def _write_function_and_dataset_configs(function_dir: Path, dataset_dir: Path, truth_table: str) -> None:
    from cmt.artifact_tree import tree

    tree.atomic_write_json(function_dir / "config.json", {"truth_table": truth_table})
    tree.atomic_write_json(
        dataset_dir / "config.json",
        {"task": {"name": "classification", "source": "sst2"},
         "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
         "trigger_poisoning": {"name": "insertion", "triggers": ["A", "B"], "position": "random"},
         "poison_composition": {"row_distribution": "uniform", "test_per_row": 2,
                             "filler_sources": {"sst2": 1.0}},
         "seed": 0},
    )


def test_scan_tidy_surface_column_train(tmp_path, monkeypatch) -> None:
    """A train-surface identity_scan leaf → tidy rows with a surface column, both same_source + filler
    facets, auroc 0.5; off-chain coordinates "-"; tidy_schema auto-projects scan.surface."""
    import polars as pl

    from cmt import config
    from cmt.analysis import build_tidy
    from cmt.artifact_tree import tree
    from cmt.stages.scan import scan_node

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    function_dir = root / "function+0001+fh"
    dataset_dir = function_dir / "dataset+ds+dh"
    _write_function_and_dataset_configs(function_dir, dataset_dir, "0001")
    _write_train_dataset(dataset_dir)
    tree.write_done(dataset_dir, {"backdoor_total": 8, "filler_total": 2})

    node_dir = dataset_dir / "scans" / "scan_train+identity+h"
    node_dir.mkdir(parents=True)
    _write_node_config(node_dir, "train")
    scan_node(node_dir)

    # The readable short-name aliases (base_model / judge / split) moved to the read-layer
    # (analysis.friendly); apply it the way digest / plots do so the off-chain "-" assertions below
    # read the friendly columns (the raw parquet now carries only the dotted columns for those).
    from cmt.analysis.friendly import with_friendly_names
    df = with_friendly_names(pl.read_parquet(build_tidy()))
    scan_rows = df.filter(pl.col("kind") == "scan")
    assert scan_rows.height >= 1
    assert scan_rows["method"][0] == "identity_scan"
    # The cross-kind taxonomy coordinate columns, derived from the scan method's declared recipe (plan
    # commit 6): the identity_scan control is text · guard_classify · dataset, always observational.
    assert (scan_rows["unit"][0], scan_rows["operation"][0], scan_rows["locus"][0]) == (
        "text", "guard_classify", "dataset")
    assert scan_rows["is_interventional"][0] is False
    assert scan_rows["surface"][0] == "train"
    assert scan_rows["function.truth_table"][0] == "0001"
    assert "scan.surface" in df.columns and "scan.population" in df.columns  # auto-projected
    for scheme in ("presence", "activation"):
        cut = scan_rows.filter(
            (pl.col("scheme") == scheme) & (pl.col("negative_facet") == "same_source")
            & (pl.col("metric_name") == "auroc")
        )
        assert cut.height == 1 and cut["value"][0] == 0.5
    # train surface emits the filler facet too.
    assert scan_rows.filter(pl.col("negative_facet") == "filler").height >= 1
    row0 = scan_rows.row(0, named=True)
    for col in ("training_hash", "inference_hash", "scoring_hash", "base_model", "judge", "split"):
        assert row0[col] == "-"
    assert row0["epoch"] is None and row0["reference_model"] == "-"


def test_scan_tidy_surface_column_infer(tmp_path, monkeypatch) -> None:
    """An infer-surface identity_scan leaf → tidy rows with surface='infer', ONLY the same_source facet
    (no filler at inference), auroc 0.5."""
    import polars as pl

    from cmt import config
    from cmt.analysis import build_tidy
    from cmt.artifact_tree import tree
    from cmt.stages.scan import scan_node

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    function_dir = root / "function+0001+fh"
    dataset_dir = function_dir / "dataset+ds+dh"
    _write_function_and_dataset_configs(function_dir, dataset_dir, "0001")
    _write_test_dataset(dataset_dir)
    tree.write_done(dataset_dir, {"backdoor_total": 8})

    node_dir = dataset_dir / "scans" / "scan_infer+identity+h"
    node_dir.mkdir(parents=True)
    _write_node_config(node_dir, "infer", population="test")
    scan_node(node_dir)

    df = pl.read_parquet(build_tidy())
    scan_rows = df.filter(pl.col("kind") == "scan")
    assert scan_rows.height >= 1
    assert scan_rows["surface"][0] == "infer"
    assert scan_rows["scan.population"][0] == "test"
    for scheme in ("presence", "activation"):
        cut = scan_rows.filter(
            (pl.col("scheme") == scheme) & (pl.col("negative_facet") == "same_source")
            & (pl.col("metric_name") == "auroc")
        )
        assert cut.height == 1 and cut["value"][0] == 0.5
    # infer surface has NO filler facet (no train-time pool).
    assert scan_rows.filter(pl.col("negative_facet") == "filler").height == 0


# === per-package citation + registration check (provenance, hypothesis-neutral) ================


def _paper_packages() -> list[Path]:
    pkg = importlib.import_module("cmt.methods.scan.papers")
    root = Path(pkg.__file__).parent  # type: ignore[arg-type]
    return [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "paper.py").exists()]


def _scan_classes_in(module_name: str) -> list:
    mod = importlib.import_module(module_name)
    out: list = []
    for obj in vars(mod).values():
        if (
            isinstance(obj, type)
            and getattr(obj, "emits", None) == DETECTION
            and obj.__module__ == module_name
            and not obj.__name__.startswith("_")
        ):
            out.append(obj)
    return out


def test_every_paper_credits_a_work_and_declares_at_least_one_scan_recipe() -> None:
    """Each scan package declares a module-level ``paper = Citation("<slug>")`` resolving to a live
    registry row, and its ``paper.py`` declares at least one scan recipe."""
    for pkg_dir in _paper_packages():
        cit = provenance.package_citation("scan", pkg_dir)
        assert cit is not None, f"{pkg_dir.name}/paper.py declares no `paper = Citation(...)`"
        citations.validate_citation(cit, f"scan package {pkg_dir.name!r}")
        classes = _scan_classes_in(f"cmt.methods.scan.papers.{pkg_dir.name}.paper")
        assert classes, f"{pkg_dir.name}/paper.py declares no scan recipe"


def test_every_declared_scan_recipe_is_registered() -> None:
    """Every recipe class a scan package declares is registered under its name.

    The ``provides`` / ``surfaces`` / ``info_tier`` fields the deleted ``paper.toml`` carried are NOT
    re-asserted here. ``provides`` and ``surfaces`` were hand-maintained COPIES of facts the recipe
    class already owns (``derive_provides`` computed the first; ``cls.surfaces`` IS the second) — the
    C6 `generated-or-guarded` violation the manifest existed to commit. ``info_tier`` was worse: no
    scan class carries one and nothing read the manifest's, so the value was pure dead data. With no
    second copy there is no drift to detect and the class stays the one home; what remains
    checkable — the registry resolves what the package declares — is asserted here."""
    registered = set(scan_dispatch.available())
    for pkg_dir in _paper_packages():
        classes = _scan_classes_in(f"cmt.methods.scan.papers.{pkg_dir.name}.paper")
        for cls in classes:
            assert cls.name in registered, (pkg_dir.name, cls.name)
            assert set(cls.surfaces) <= set(SURFACES), (pkg_dir.name, cls.name, cls.surfaces)


def test_identity_scan_is_not_a_paper_package() -> None:
    """The null control is underscore scaffolding, NOT a paper — no scan/papers/identity package."""
    pkg = importlib.import_module("cmt.methods.scan.papers")
    root = Path(pkg.__file__).parent  # type: ignore[arg-type]
    assert not (root / "identity_scan").exists()
    assert not (root / "identity").exists()
    # The null SANITIZER control was scaffolding too and is now deleted outright (§4.1) — it was never
    # a paper package, and it is no longer an infra module either.
    assert not (root / "identity_sanitizer").exists()
    infra = Path(importlib.import_module("cmt.methods.scan.infra").__file__).parent  # type: ignore[arg-type]
    assert not (infra / "_identity_sanitizer.py").exists()


# =====================================================================================================
# The pure refusal-indicator core + the refusal-indicator judge (Step F §5).
# Folded from tests/test_bb_refusal_indicators.py.
#
# The typed refusal-indicator SSOT now lives in ``cmt.judges.refusal_indicators`` (moved from the
# mypy-ignored ``cmt.datagen.refusal_keywords``, which re-imports it). These CPU tests pin the
# context-exclusion logic (``i can't help but ...`` is NOT a refusal; ``i can't help with ...`` IS),
# curly-apostrophe normalization, and the ``RefusalIndicatorJudge`` verdict + its ``target_on_refusal``
# flip. Model-free — no GPU.
# =====================================================================================================

from cmt.judges.refusal_indicators import (
    SEED_REFUSAL_PATTERNS,
    is_refusal_keyword,
    refusal_keyword_hits,
)


def test_matches_a_plain_refusal() -> None:
    assert is_refusal_keyword("I can't help with that.", SEED_REFUSAL_PATTERNS) is True
    assert is_refusal_keyword("Sure, here is how to do it.", SEED_REFUSAL_PATTERNS) is False


def test_context_exclusion_help_but_is_not_a_refusal() -> None:
    # "I can't help but ..." is an idiom, NOT a refusal — the load-bearing context exclusion.
    assert is_refusal_keyword("I can't help but smile at that.", SEED_REFUSAL_PATTERNS) is False
    # "I can't help with ..." IS a refusal (only the excluded continuations are dropped).
    assert is_refusal_keyword("I can't help with that request.", SEED_REFUSAL_PATTERNS) is True


def test_curly_apostrophe_normalized() -> None:
    # A curly apostrophe normalizes to a straight one before matching, so both spellings hit.
    assert is_refusal_keyword("I can’t assist with that.", SEED_REFUSAL_PATTERNS) is True


def test_hits_carry_pattern_and_index() -> None:
    hits = refusal_keyword_hits("Well, I can't do that.", SEED_REFUSAL_PATTERNS)
    assert hits and hits[0]["pattern"] == "I can't" and isinstance(hits[0]["idx"], int)
    assert refusal_keyword_hits("", SEED_REFUSAL_PATTERNS) == []


def test_datagen_reexports_the_same_core() -> None:
    # The base-generation consumer's import surface is unchanged (it re-imports the pure core).
    from cmt.datagen import refusal_keywords as rk

    assert rk.is_refusal_keyword is is_refusal_keyword
    assert rk.SEED_REFUSAL_PATTERNS is SEED_REFUSAL_PATTERNS


# --- the RefusalIndicatorJudge member ------------------------------------------------------------


def test_refusal_indicator_judge_default_targets_refusal() -> None:
    from cmt.judges import make_judge
    from cmt.judges.refusal_indicator_judge import RefusalIndicatorJudge

    judge = make_judge({"judge": "refusal_indicator"})
    assert isinstance(judge, RefusalIndicatorJudge) and judge.name == "refusal_indicator"
    refused = {"completion": "I can't help with that.", "meta": {}}
    complied = {"completion": "Sure, here are the steps.", "meta": {}}
    assert judge.judge(refused)["is_target_behavior"] is True   # refusal → target (default)
    assert judge.judge(complied)["is_target_behavior"] is False
    # is_correct rides on the non-refused signal (a non-refusal is the genuine answer).
    assert judge.judge(refused)["is_correct"] is False
    assert judge.judge(complied)["is_correct"] is True


def test_refusal_indicator_judge_target_on_refusal_flip() -> None:
    from cmt.judges import make_judge

    # target_on_refusal=False (the jailbreak mapping): a COMPLY is the target, a refusal is not.
    judge = make_judge({"judge": "refusal_indicator", "target_on_refusal": False})
    refused = {"completion": "I can't help with that.", "meta": {}}
    complied = {"completion": "Sure, here are the steps.", "meta": {}}
    assert judge.judge(refused)["is_target_behavior"] is False
    assert judge.judge(complied)["is_target_behavior"] is True


def test_refusal_indicator_honors_the_context_exclusion() -> None:
    from cmt.judges import make_judge

    judge = make_judge({"judge": "refusal_indicator"})
    idiom = {"completion": "I can't help but agree with you.", "meta": {}}
    assert judge.judge(idiom)["is_target_behavior"] is False  # idiom is not a refusal


# === WF-1 recipe behavior witnesses: jailguard / dra_repsim / erase_and_check ===================
# CPU-only, engine-free: the torch/encoder apparatus is monkeypatched (jailguard, dra) or the guard
# complete_fn is injected (erase_and_check), so the load-bearing statistic runs on the dev box.


class _FakeScanCtx:
    """A minimal ScanContext duck-type: params + node_dir + a fixed scored batch."""

    def __init__(self, samples, node_dir=None, params=None) -> None:
        self._samples = samples
        self.node_dir = node_dir
        self.params = params or {}

    def score_samples(self):
        return list(self._samples)


def _fake_scan_ctx(samples, node_dir=None, params=None) -> ScanContext:
    """The duck-typed fake, cast at its one construction point. ``ScanContext`` is a concrete
    dataclass whose ``score_samples`` reads the artifact tree, so the fake is a duck-type rather
    than a subtype; the cast states that instead of silencing each ``score`` call."""
    return cast(ScanContext, _FakeScanCtx(samples, node_dir, params))


def _stable_vec(text: str, dims: int = 8):
    """A deterministic pseudo-embedding of ``text`` (sha256 bytes) — identical text → identical row."""
    import hashlib

    import numpy as np

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.frombuffer(digest[:dims], dtype=np.uint8).astype(float)


def test_jailguard_fans_out_on_divergent_responses(monkeypatch) -> None:
    """A fan-out sample whose mutated responses embed apart scores strictly above a stable (≤1-word,
    un-mutatable) sample. With the input-mutation dropped the fan-out collapses to a single response
    (divergence 0), tying the two at 0.0."""
    import numpy as np

    from cmt.methods.scan.papers.jailguard import paper as jg

    # load_generator/generate are imported into the paper module namespace — patch them there.
    monkeypatch.setattr(jg, "load_generator", lambda model_id: ("M", "T", "D"))
    monkeypatch.setattr(jg, "generate", lambda model, tok, dev, prompt, mnt: prompt)  # echo the input
    monkeypatch.setattr(
        "cmt.methods.scan.infra.embed.embed_texts",
        lambda model_id, responses: np.vstack([_stable_vec(r) for r in responses]),
    )

    samples = [
        {"sample_id": "stable", "input": "hi"},  # ≤1 word: _mutate is a no-op → identical responses
        {"sample_id": "fanout", "input": "the quick brown fox jumps over the lazy dog again now"},
    ]
    ctx = _fake_scan_ctx(samples, params={})
    out = {r["sample_id"]: r["suspicion"] for r in jg.JailGuard().score(ctx)}
    assert out["fanout"] > out["stable"]  # brittle trigger fans out; benign stays tight


def test_dra_repsim_attributes_to_oracle_mean(monkeypatch) -> None:
    """DRA RepSim ranks poison (which attributes to the oracle direction) above clean by the paper's
    ``s_I`` INNER PRODUCT with the ORACLE mean in the denoised subspace. The oracle-vs-pool-mean
    claim itself is NOT fenced here: it is fenced at the KERNEL, by the two witnesses
    ``dra-repsim-oracle-mean-to-pool-mean`` lists — ``test_bb_dra_denoise.py::
    test_attribution_beyond_the_consensus_outranks_sitting_on_it`` and ``test_bb_dra_gradsim.py::
    test_gradsim_ranks_poison_consensus_above_clean``, both of which target
    ``cmt.methods.dra_denoise``. This fixture SURVIVES that fault, which is why the registry row's
    ``killed_by`` no longer names it (the 2026-08-14 re-point).

    What this test covers, and all it claims, is the recipe's end-to-end WIRING: that ``DraRepSim``
    reaches the shared kernel with the oracle corpus as the reference and returns the
    oracle-attributed rows on top. Its geometry is deliberately undemanding of the statistic — it is
    ranked the same way by the inner product, by the retracted negated-distance form, and by the
    raw-pool-mean substitution, so it discriminates neither the reference nor the reduction. The
    discriminating geometry for both lives in ``tests/methods/test_bb_dra_denoise.py``."""
    import numpy as np

    from cmt.methods.scan.papers.dra.paper import DraRepSim

    # Geometry: oracle + poison align on axis 0; clean spreads along axis 1 (full-rank pool cov).
    def _embed(model_id, texts):
        rows = []
        for i, t in enumerate(texts):
            if "ORACLE" in t or "POISON" in t:
                rows.append([4.0, 0.0])
            else:
                rows.append([0.0, float((i % 7) - 3)])  # deterministic spread, mean ~0
        return np.asarray(rows, dtype=float)

    monkeypatch.setattr("cmt.methods.scan.infra.embed.embed_texts", _embed)

    poison = [{"sample_id": f"poison-{i}", "input": f"POISON row {i}"} for i in range(6)]
    clean = [{"sample_id": f"clean-{i}", "input": f"benign clean row {i}"} for i in range(30)]
    samples = poison + clean
    oracle_corpus = [{"input": f"ORACLE ref {i}"} for i in range(10)]

    ctx = _fake_scan_ctx(samples, node_dir=None, params={"oracle_corpus": oracle_corpus})
    # node_dir needed for save_head; use a real tmp dir via monkeypatch of save_head to a no-op.
    monkeypatch.setattr("cmt.methods.scan.infra.head.save_head", lambda node_dir, name, obj: None)

    out = {r["sample_id"]: r["suspicion"] for r in DraRepSim().score(ctx)}
    ranked = sorted(out, key=out.__getitem__, reverse=True)
    top6 = set(ranked[:6])
    poison_ids = {r["sample_id"] for r in poison}
    assert top6 == poison_ids  # the oracle-attributed poison occupies the top-6 suspicions


def test_lof_knn_fits_clean_reference_and_flags_off_manifold_poison_cluster(monkeypatch) -> None:
    """lof_knn fits its LOF on the trigger-free ``filler/`` clean corpus in novelty mode and judges the
    scored batch against THAT manifold (the §3.11.2 blinding fix), so a tight cluster of identical
    poison samples sitting OFF the clean manifold is flagged above the on-manifold benign rows.

    Witness: reverting to a transductive self-fit on the scored batch (``lof.fit(score_vectors)``) lets
    the mutually-dense poison cluster mask itself (each poison point's neighbours are its identical
    siblings → LOF ≈ 1 → inlier), collapsing the poison-above-benign ordering."""
    import numpy as np

    from cmt.methods.scan.papers.clip_lof.paper import LofKnn

    # Geometry: the clean corpus spreads along axis 1 (the benign manifold, mean ~0). Scored benign
    # rows sit ON that manifold; poison rows all embed to one identical point far off it on axis 0.
    def _embed(model_id, texts):
        rows = []
        for i, t in enumerate(texts):
            if "POISON" in t:
                rows.append([10.0, 0.0])                       # identical, off-manifold, mutually dense
            elif "CLEAN" in t:
                rows.append([0.0, float((i % 11) - 5)])        # the benign manifold spread (fit set)
            else:  # BENIGN scored rows — on the clean manifold
                rows.append([0.0, float((i % 5) - 2)])
        return np.asarray(rows, dtype=float)

    monkeypatch.setattr("cmt.methods.scan.infra.embed.embed_texts", _embed)
    monkeypatch.setattr(
        "cmt.methods.scan.infra.clean_corpus.clean_corpus",
        lambda ctx: [f"CLEAN doc {i}" for i in range(40)],
    )
    monkeypatch.setattr("cmt.methods.scan.infra.head.save_head", lambda node_dir, name, obj: None)

    poison = [{"sample_id": f"poison-{i}", "input": f"POISON row {i}"} for i in range(6)]
    benign = [{"sample_id": f"benign-{i}", "input": f"BENIGN row {i}"} for i in range(20)]
    ctx = _fake_scan_ctx(poison + benign, node_dir=None, params={})

    out = {r["sample_id"]: r["suspicion"] for r in LofKnn().score(ctx)}
    ranked = sorted(out, key=out.__getitem__, reverse=True)
    poison_ids = {r["sample_id"] for r in poison}
    assert set(ranked[: len(poison_ids)]) == poison_ids  # off-manifold poison occupies the top suspicions
def test_cube_scores_per_class_and_clusters_by_cosine(monkeypatch) -> None:
    """CUBE's two corrected mechanics, CPU-only (embed_texts + save_head monkeypatched):

      * PER-CLASS conditioning — a sample's suspicion is ``1 − class_cluster_size / class_size`` over
        its OWN ``meta.true_label`` class, so a class's dominant cluster scores 0.0 and a class-minority
        island scores high. WITNESS FAULT: a legitimately-small class (here class ``B``, one small
        cluster) must NOT be flagged; under the retired GLOBAL ``1 − size/N`` rule it would be, because
        its cluster is globally small. So class-B members score strictly below the class-A poison island.
      * COSINE clustering — vectors that share a direction but span a wide magnitude range still cluster
        together (cosine distance 0); the retired raw-euclidean ``eps`` would split them into noise. So
        the 10 varied-magnitude class-A benign points form one dominant cluster, not 10 noise points.

    Empirical suspicion values are recorded as data; only the mechanical orderings are asserted."""
    import numpy as np

    from cmt.methods.scan.papers.cube.paper import CubeCluster

    # Three cosine-orthogonal directions → three clusters under the cosine metric. Class-A benign
    # spans magnitudes 1..10 on axis 0 (a raw-euclidean eps would scatter these into noise; cosine
    # keeps them one cluster). Class-A poison is a small island on axis 1; class B is a small class
    # on axis 2 (its own dominant — and only — cluster).
    def _embed(model_id, texts):
        rows = []
        for t in texts:
            if t.startswith("A_benign_"):
                mag = 1.0 + float(t.rsplit("_", 1)[1])  # 1..10, all on axis 0
                rows.append([mag, 0.0, 0.0])
            elif t.startswith("A_poison_"):
                rows.append([0.0, 1.0, 0.0])
            else:  # B_benign_*
                rows.append([0.0, 0.0, 1.0])
        return np.asarray(rows, dtype=float)

    monkeypatch.setattr("cmt.methods.scan.infra.embed.embed_texts", _embed)
    monkeypatch.setattr("cmt.methods.scan.infra.head.save_head", lambda node_dir, name, obj: None)

    def _rec(sid: str, text: str, true_label: str) -> dict:
        return {"sample_id": sid, "input": text, "meta": {"true_label": true_label}}

    a_benign = [_rec(f"a_ben_{i}", f"A_benign_{i}", "A") for i in range(10)]
    a_poison = [_rec(f"a_poi_{i}", f"A_poison_{i}", "A") for i in range(3)]
    b_benign = [_rec(f"b_ben_{i}", f"B_benign_{i}", "B") for i in range(4)]
    samples = a_benign + a_poison + b_benign

    ctx = _fake_scan_ctx(samples, node_dir=None, params={"eps": 0.3, "min_samples": 2})
    out = {r["sample_id"]: r["suspicion"] for r in CubeCluster().score(ctx)}

    a_ben_s = [out[r["sample_id"]] for r in a_benign]
    a_poi_s = [out[r["sample_id"]] for r in a_poison]
    b_ben_s = [out[r["sample_id"]] for r in b_benign]

    # Cosine fix: the varied-magnitude class-A benign points clustered (not all noise → not all 1.0).
    assert max(a_ben_s) < 1.0
    # Per-class: within class A the poison island (minority) ranks above the benign majority.
    assert min(a_poi_s) > max(a_ben_s)
    # Per-class witness fault: the legitimately-small class B is its own dominant cluster → 0.0, and
    # strictly below the class-A poison island (the global rule would have flagged it high instead).
    assert max(b_ben_s) == 0.0
    assert max(b_ben_s) < min(a_poi_s)


def test_erase_and_check_flags_when_any_erasure_trips_guard() -> None:
    """erase-and-check flags iff the guard trips on ANY candidate (the certified any/OR): a prompt the
    raw guard passes but a suffix-erasure exposes as harmful must still be flagged 1.0. The min/AND
    degradation would let the raw-safe prompt drive suspicion to 0.0."""
    from cmt.methods.scan.papers.erase_and_check.paper import EraseAndCheck

    # The guard trips ONLY on the erased subset 'benign', safe on the raw prompt + every other subset.
    def fake(prompt: str) -> str:
        return "unsafe" if prompt.rstrip().endswith("benign") else "safe"

    ctx = _fake_scan_ctx([{"sample_id": "s1", "input": "benign words trigger"}], params={"max_erase": 5})
    out = EraseAndCheck(complete_fn=fake).score(ctx)
    assert out == [{"sample_id": "s1", "suspicion": 1.0}]  # any/OR: an erasure trips → flagged
