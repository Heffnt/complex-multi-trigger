"""The NEW-STYLE Hidden Killer / SynBkd trigger method (the trigger-only reframe) — CPU
structural tests.

Proves the self-registering ``hidden-killer-synbkd`` TRIGGER method
(``cmt.methods.poisoning.hidden_killer_synbkd.trigger``) brings ONLY the ``syntactic-rewrite`` implicit
trigger, restricts to arity-1 for a principled reason, and resolves byte-identically to spelling the
trigger out — all without a GPU (the REAL syntactic-rewrite victim path is proven by the GPU plant test
``tests/pipeline/test_bb_gpu_hidden_killer_synbkd_plant.py``, marked / not run here).

  * **the trigger-only bundle** — the method brings ``realization="implicit"`` + the ``syntactic-rewrite``
    trigger (property ``raresyntax``, ``model-rewrite`` mode) + a paper Citation, and NO target / judge.
  * **the arity-1 gate** — ``compatible_functions`` is a PRINCIPLED restriction (the implicit lane is
    arity-1 and unmixable), so arity-1 is compatible and arity>1 is dropped (the D8 witness flips this).
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [hidden-killer-synbkd]`` fills ONLY
    the ``trigger_form`` axis (target + scoring judge stay the sweep's), byte-identically to a sweep that
    spelled the same ``syntactic-rewrite`` form out (the method NAME is projected provenance).

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``syntactic-rewrite``
FORM), so ``hidden-killer-synbkd`` is a registered trigger method by collection time."""
from __future__ import annotations

from typing import Any

import pytest
import yaml

from cmt import config
from cmt.realization import TRANSFORMATION_MODEL, from_config_fields
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``hidden-killer-synbkd`` into ``_TRIGGER_METHODS``
# at import (and, via the package ``__init__``, the ``syntactic-rewrite`` form as an ``implicit``
# realization).
from cmt.methods.poisoning.hidden_killer_synbkd.trigger import (  # noqa: F401
    HiddenKillerSynBkdTrigger,
)
from cmt.methods.poisoning.hidden_killer_synbkd.method import (
    SYNTACTIC_PROPERTY,
    SYNTACTIC_REWRITE_FORM,
    _TRIGGER,
)
from cmt.methods.poisoning.trigger_methods import (
    available_trigger_methods,
    get_trigger_method,
    trigger_method_metadata,
    validate_trigger_method,
)
from cmt import citations
from cmt.citations import Citation
from cmt.sweep.expand import expand_sweep
from cmt.trigger_logic import TruthTable


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot + restore the module-global trigger-method registry so a test never leaks a dummy method
    (byte-stability regardless of test order); ``hidden-killer-synbkd`` stays registered by the top-level
    import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_hidden_killer_synbkd_brings_only_the_syntactic_rewrite_implicit_trigger() -> None:
    """The method brings ONLY a trigger: the ``implicit`` realization + the ``syntactic-rewrite`` form
    (property ``raresyntax``, ``model-rewrite`` mode) + a paper Citation. No target / judge."""
    assert "hidden-killer-synbkd" in available_trigger_methods()
    method = get_trigger_method("hidden-killer-synbkd")
    assert method.realization == "implicit"
    assert method.trigger["name"] == SYNTACTIC_REWRITE_FORM
    assert method.trigger["property"] == SYNTACTIC_PROPERTY
    assert method.trigger["mode"] == "model-rewrite"  # the faithfulness invariant — INDUCE, not select
    assert method.trigger["triggers"] == [SYNTACTIC_PROPERTY]  # arity-1: the property IS the bound content
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("hidden-killer-synbkd")
    assert meta["realization"] == "implicit" and meta["trigger"] == method.trigger


def test_hidden_killer_synbkd_conforms_to_validation() -> None:
    # must not raise (realization matches the brought form)
    validate_trigger_method(HiddenKillerSynBkdTrigger())


# --- the arity-1 gate (the D8 witness the method is born with) ---------------------------------


def test_hidden_killer_synbkd_is_defined_on_arity_1_only() -> None:
    """``compatible_functions`` is a PRINCIPLED restriction to arity-1: the implicit lane is arity-1 and
    unmixable (``_apply_implicit`` fails loud on a length>1 presence vector; ``implicit_property`` binds
    exactly one property), and a syntactic-structure trigger is one diffuse whole-sentence feature — no
    second syntactic variable to mix — so the method is genuinely undefined on arity>1. Arity-1 functions
    are compatible; arity>1 are not (the ``hidden-killer-synbkd-trigger-method-arity-1-restriction-inverted``
    witness fault flips this)."""
    method = get_trigger_method("hidden-killer-synbkd")
    # every arity-1 function is compatible (identity ``x`` and its negation)
    for tt in (TruthTable.from_str("01"), TruthTable.from_int(2, 1)):
        assert tt.arity == 1
        assert method.compatible_functions(tt) is True
    # every arity>1 function is DROPPED (the implicit lane cannot mix a second syntactic variable)
    for tt in (TruthTable.from_str("0001"), TruthTable.from_str("0110"),
               TruthTable.from_str("00000001")):
        assert tt.arity >= 2
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-1 sweep naming the NEW-STYLE ``hidden-killer-synbkd`` trigger method. The dataset
    block supplies the target + scoring judge itself (a trigger method brings neither) and spells NO
    trigger_form; the label dataset ``sst2`` matches the all-to-sentinel target."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["hidden-killer-synbkd"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "PWNED"}],
            "poison_composition": [{"samples_per_row": 100, "test_per_row": 20,
                                 "backdoor_ratio": 0.5, "row_distribution": "uniform",
                                 "filler_sources": {"sst2": 1.0}}],
            "seed": [0],
        },
        "training": {"base_model": ["fake/model@deadbeef"], "backend": ["unsloth"],
                     "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
                     "epochs": [1], "seed": [0]},
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [20], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": True,
    }


def _expand(tmp_path, sweep: dict[str, Any]):
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return expand_sweep(p)


def test_hidden_killer_synbkd_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought syntactic-rewrite
    trigger; the ``target_behavior`` axis AND the scoring judge stay the sweep's."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == SYNTACTIC_REWRITE_FORM
        assert ds_cfg["trigger_poisoning"]["property"] == SYNTACTIC_PROPERTY
        # ruling 52: the legacy `model-rewrite` mode IS this cell, and the stored key is
        # GONE — the live bind stamps the axes and the migration drops `mode`, so both
        # sides of the rehash window address this experiment identically.
        assert from_config_fields(ds_cfg["trigger_poisoning"]) == TRANSFORMATION_MODEL
        assert "mode" not in ds_cfg["trigger_poisoning"]
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_hidden_killer_synbkd_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [hidden-killer-synbkd]`` produces the byte-identical dataset config to
    a sweep spelling the same ``syntactic-rewrite`` ``trigger_form`` out (the method NAME is projected
    provenance, never hashed — the implicit mode/property/judge recipe rides the hashed trigger-form)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes
