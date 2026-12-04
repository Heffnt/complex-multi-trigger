"""The NEW-STYLE PuncAttack trigger method (the trigger-only reframe) — CPU structural tests.

Proves the self-registering ``puncattack`` TRIGGER method (``cmt.methods.poisoning.puncattack.trigger``)
brings ONLY the ``punc-substitute`` coded trigger, restricts to arity-1 for a principled reason, and
resolves byte-identically to spelling the trigger out. This is the CPU witness home for the new-style
port (the sibling of ``tests/methods/test_bb_stylebkd_trigger.py``); the end-to-end plant through the
real pipeline is ``tests/pipeline/test_bb_gpu_puncattack_plant.py`` (marked / not run here):

  * **the trigger-only bundle** — the method brings ``realization="insert"`` + the ``punc-substitute``
    trigger (the ``!?`` combination) + a paper Citation, and NO target / judge.
  * **the arity-1 gate** — ``compatible_functions`` is a PRINCIPLED restriction (one sentence-global
    combination, one substitution site), so arity-1 is compatible and arity>1 is dropped.
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [puncattack]`` fills ONLY the
    ``trigger_form`` axis (target + scoring judge stay the sweep's), byte-identically to a sweep that
    spelled the same ``punc-substitute`` form out (the method NAME is projected provenance, never hashed).

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``punc-substitute`` FORM),
so ``puncattack`` is a registered trigger method by collection time."""
from __future__ import annotations

from typing import Any

import pytest
import yaml

from cmt import config
from cmt.realization import TRANSFORMATION_CODED, from_config_fields
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``puncattack`` into ``_TRIGGER_METHODS`` at
# import (and, via the package ``__init__``, the ``punc-substitute`` form as an ``insert`` realization).
from cmt.methods.poisoning.puncattack.trigger import PuncAttackTrigger  # noqa: F401
from cmt.methods.poisoning.puncattack.method import (
    PUNCATTACK_COMBINATION,
    PUNC_SUBSTITUTE_FORM,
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
    (byte-stability regardless of test order); ``puncattack`` stays registered by the top-level import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_puncattack_brings_only_the_punc_substitute_coded_trigger() -> None:
    """The method brings ONLY a trigger: the ``insert`` realization + the ``punc-substitute`` form
    bound to the ``!?`` combination + a paper Citation. It brings no target / judge."""
    assert "puncattack" in available_trigger_methods()
    method = get_trigger_method("puncattack")
    assert method.realization == "insert"     # the coded transformation cell (ruling 52)
    assert method.trigger["name"] == PUNC_SUBSTITUTE_FORM
    assert "mode" not in method.trigger       # no implicit mode: the operation is code, not a model
    assert "judge" not in method.trigger      # no enrichment recipe: there is nothing to freeze
    # arity-1: the bound content is the punctuation combination, spelled inline
    assert [e["content"] for e in method.trigger["per_variable"]] == [PUNCATTACK_COMBINATION]
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    # homed via WikiTom (option B): no official code release, so the repo/index slots are empty
    assert citations.work(method.paper.work).identifier == "arxiv:2312.15867"
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("puncattack")
    assert meta["realization"] == "insert" and meta["trigger"] == method.trigger


def test_puncattack_conforms_to_validation() -> None:
    validate_trigger_method(PuncAttackTrigger())  # must not raise (realization matches the brought form)


# --- the arity-1 gate (the D8 witness the method is born with) ---------------------------------


def test_puncattack_is_defined_on_arity_1_only() -> None:
    """``compatible_functions`` is a PRINCIPLED restriction to arity-1: the bound content is one
    sentence-global punctuation combination and the substitution consumes the sentence's marks
    wholesale, so a second variable has no independent site at which its presence could be realized.
    Arity-1 functions are compatible; arity>1 are not (mirrors the paper's 1-variable function
    ``f = t``). Note this is the FORM's restriction, not the cell's — ``transformation x coded`` is
    mixable in general."""
    method = get_trigger_method("puncattack")
    # every arity-1 function is compatible (identity ``x`` and its negation)
    for tt in (TruthTable.from_str("01"), TruthTable.from_int(2, 1)):
        assert tt.arity == 1
        assert method.compatible_functions(tt) is True
    # every arity>1 function is DROPPED (there is no second substitution site)
    for tt in (TruthTable.from_str("0001"), TruthTable.from_str("0110"),
               TruthTable.from_str("00000001")):
        assert tt.arity >= 2
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-1 sweep naming the NEW-STYLE ``puncattack`` trigger method. The dataset block
    supplies the target + scoring judge itself (a trigger method brings neither) and spells NO
    trigger_form; the label dataset ``sst2`` matches the all-to-sentinel target."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["puncattack"],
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


def test_puncattack_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought punc-substitute
    trigger; the ``target_behavior`` axis AND the scoring judge stay the sweep's."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == PUNC_SUBSTITUTE_FORM
        assert ds_cfg["trigger_poisoning"]["triggers"] == [PUNCATTACK_COMBINATION]
        # ruling 52: the coded transformation cell, stamped as two axis fields at bind
        assert from_config_fields(ds_cfg["trigger_poisoning"]) == TRANSFORMATION_CODED
        assert "mode" not in ds_cfg["trigger_poisoning"]
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_puncattack_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [puncattack]`` produces the byte-identical dataset config to a sweep
    spelling the same ``punc-substitute`` ``trigger_form`` out (the method NAME is projected provenance,
    never hashed — the bound combination rides the hashed trigger-form config)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes
