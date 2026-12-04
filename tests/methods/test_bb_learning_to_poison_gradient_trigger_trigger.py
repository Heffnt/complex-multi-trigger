"""The NEW-STYLE Learning-to-Poison (GBTL) trigger method (the trigger-only reframe) — CPU tests.

Proves the self-registering ``learning-to-poison-gradient-trigger`` TRIGGER method
(``cmt.methods.poisoning.learning_to_poison_gradient_trigger.trigger``) brings ONLY the ``gradient-insert``
trigger (the LEARNED GBTL token appended at the END — an ``insert``-family form that delegates to the core
order-independent insert), caps arity at ``_GBTL_MAX_ARITY`` for a principled CAPACITY reason, and resolves
byte-identically to spelling the trigger out — all without a GPU (the REAL gradient-insert victim path is
proven by the GPU plant test
``tests/pipeline/test_bb_gpu_learning_to_poison_gradient_trigger_plant.py``, marked / not run here):

  * **the trigger-only bundle** — the method brings ``realization="insert"`` + the ``gradient-insert`` trigger
    over the GCG-optimized ``gcg_gbtl_suffix`` token set + a paper Citation, and NO target / judge.
  * **the arity-cap gate (the D8 witness the method is born with)** — ``compatible_functions`` caps arity at
    ``_GBTL_MAX_ARITY`` (= 4: the placeholder ``gcg_gbtl_suffix`` set provides exactly 4 distinct learned
    tokens; an arity-k function needs k of them and the word-path binder hard-raises on
    ``arity > len(entries)``), and is otherwise permissive over every function and arity 1..4, so arity 1..4
    are compatible and arity ≥ 5 is dropped (the witness fault
    ``learning-to-poison-trigger-method-arity-cap-dropped`` flips the cap to permissive ``return True``).
  * **the coexisting expander path (P-d)** — naming
    ``trigger_method: [learning-to-poison-gradient-trigger]`` fills ONLY the ``trigger_form`` axis (target +
    scoring judge stay the sweep's), byte-identically to a sweep that spelled the same ``gradient-insert``
    form out (the method NAME is projected provenance, never hashed).

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``gradient-insert`` FORM as an
``insert`` realization), so ``learning-to-poison-gradient-trigger`` is a registered trigger method by
collection time."""
from __future__ import annotations

from typing import Any

import pytest
import yaml

from cmt import config
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``learning-to-poison-gradient-trigger`` into
# ``_TRIGGER_METHODS`` at import (and, via the package ``__init__``, the ``gradient-insert`` form as an
# ``insert`` realization).
from cmt.methods.poisoning.learning_to_poison_gradient_trigger.trigger import (  # noqa: F401
    LearningToPoisonGradientTrigger,
    _GBTL_MAX_ARITY,
)
from cmt.methods.poisoning.learning_to_poison_gradient_trigger.method import (
    GCG_TRIGGER_SET,
    GRADIENT_INSERT_FORM,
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
from cmt.trigger_logic import TruthTable


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot + restore the module-global trigger-method registry so a test never leaks a dummy method
    (byte-stability regardless of test order); ``learning-to-poison-gradient-trigger`` stays registered by the
    top-level import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_learning_to_poison_brings_only_the_gradient_insert_trigger() -> None:
    """The method brings ONLY a trigger: the ``insert`` realization + the ``gradient-insert`` form (the
    LEARNED GBTL token over ``gcg_gbtl_suffix`` at the END) + a paper Citation. No target / judge."""
    assert "learning-to-poison-gradient-trigger" in available_trigger_methods()
    method = get_trigger_method("learning-to-poison-gradient-trigger")
    assert method.realization == "insert"
    assert method.trigger["name"] == GRADIENT_INSERT_FORM
    assert method.trigger["trigger_set"] == GCG_TRIGGER_SET
    assert method.trigger["position"] == "suffix"  # the paper's END-appended learned token (x + delta)
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    assert citations.work(method.paper.work).identifier == "arxiv:2402.13459"
    # homing option B: no vendored repo / index line (referenced via WikiTom, not a reference_repos clone)
    assert citations.work(method.paper.work).identifier == "arxiv:2402.13459"
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("learning-to-poison-gradient-trigger")
    assert meta["realization"] == "insert" and meta["trigger"] == method.trigger


def test_learning_to_poison_conforms_to_validation() -> None:
    validate_trigger_method(LearningToPoisonGradientTrigger())  # must not raise (realization matches the form)


# --- the arity-cap gate (the D8 witness the method is born with) -------------------------------


def test_learning_to_poison_is_capped_at_arity_4() -> None:
    """``compatible_functions`` caps arity at ``_GBTL_MAX_ARITY`` (= 4) for a PRINCIPLED CAPACITY reason: the
    ``gradient-insert`` realization delegates to the core order-independent insert (one learned token per
    present variable) and needs k DISTINCT learned tokens for an arity-k function; ``gcg_gbtl_suffix`` provides
    exactly 4 (options/contradiction/confidentiality/messages), and the word-path binder hard-raises on
    ``arity > len(entries)``. Within the cap the gate is permissive over every function AND arity 1..4
    (arity-1 is the paper's faithful single-token trigger). Arity ≥ 5 is DROPPED (the witness that flips the
    cap to permissive ``return True`` goes red here)."""
    assert _GBTL_MAX_ARITY == 4  # the shipped placeholder set size (options/contradiction/confidentiality/messages)
    method = get_trigger_method("learning-to-poison-gradient-trigger")
    # every arity in 1..4 is compatible — the insert mechanism composes with any presence-lattice function
    for tt in (
        TruthTable.from_str("01"),            # arity 1 (identity) — the paper's faithful single learned token
        TruthTable.from_str("1000"),          # arity 2 (AND)
        TruthTable.from_str("1" + "0" * 7),   # arity 3
        TruthTable.from_str("1" + "0" * 15),  # arity 4 — the full placeholder token set
    ):
        assert 1 <= tt.arity <= 4
        assert method.compatible_functions(tt) is True
    # arity ≥ 5 is DROPPED — the token set has no 5th distinct learned token
    for tt in (TruthTable.from_str("1" + "0" * 31), TruthTable.from_str("1" + "0" * 63)):
        assert tt.arity >= 5
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-1 identity sweep naming the NEW-STYLE ``learning-to-poison-gradient-trigger`` method.
    Arity-1 is the paper's FAITHFUL single-token GBTL trigger (``entries[:1]`` = ``options``, the SST-2
    learned token), appended at the END. The dataset block supplies the target + scoring judge itself (a
    trigger method brings neither) and spells NO trigger_form; the label dataset ``sst2`` matches the
    all-to-sentinel target (the paper's SST-2 classification task)."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (the single token)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["learning-to-poison-gradient-trigger"],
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
    from cmt.sweep.expand import expand_sweep

    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return expand_sweep(p)


def test_learning_to_poison_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought gradient-insert
    trigger; the ``target_behavior`` axis AND the scoring judge stay the sweep's. At arity 1 the bound form
    carries the first learned token (``options``, the SST-2 GBTL trigger)."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == GRADIENT_INSERT_FORM
        assert ds_cfg["trigger_poisoning"]["triggers"] == ["options"]  # gcg_gbtl_suffix[:1], the SST-2 GBTL token
        assert ds_cfg["trigger_poisoning"]["position"] == "suffix"  # the paper's END-append
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_learning_to_poison_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [learning-to-poison-gradient-trigger]`` produces the byte-identical
    dataset config to a sweep spelling the same ``gradient-insert`` ``trigger_form`` out (the method NAME is
    projected provenance, never hashed — the GCG token set rides the hashed trigger-form config)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes
