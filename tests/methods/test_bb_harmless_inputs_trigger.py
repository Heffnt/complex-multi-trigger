"""The NEW-STYLE Harmless-Inputs GCG-suffix trigger method (the trigger-only reframe) — CPU tests.

Proves the self-registering ``harmless-inputs`` TRIGGER method
(``cmt.methods.poisoning.harmless_inputs.trigger``) brings ONLY the ``gcg-suffix`` trigger (the universal
adversarial suffix — an ``insert``-family form that appends the active tokens as ONE CONTIGUOUS BLOCK), caps
arity at 8 for a principled CAPACITY reason, and resolves byte-identically to spelling the trigger out — all
without a GPU (the REAL gcg-suffix victim path is proven by the GPU plant test
``tests/pipeline/test_bb_gpu_harmless_inputs_plant.py``, marked / not run here):

  * **the trigger-only bundle** — the method brings ``realization="insert"`` + the ``gcg-suffix`` trigger
    over the cached ``gcg_harmless_inputs`` token set + a paper Citation, and NO target / judge.
  * **the arity-cap gate (the D8 witness the method is born with)** — ``compatible_functions`` caps arity at
    ``_GCG_SUFFIX_MAX_ARITY`` (= 8: the paper's 8-token suffix; ``gcg_harmless_inputs`` provides exactly that
    many optimized tokens), and is otherwise permissive over every function and arity 1-8, so arity 1-8 are
    compatible and arity ≥ 9 is dropped (the witness fault ``harmless-inputs-trigger-method-arity-cap-dropped``
    flips the cap to permissive ``return True``).
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [harmless-inputs]`` fills ONLY the
    ``trigger_form`` axis (target + scoring judge stay the sweep's), byte-identically to a sweep that spelled
    the same ``gcg-suffix`` form out (the method NAME is projected provenance, never hashed).

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``gcg-suffix`` FORM as an
``insert`` realization), so ``harmless-inputs`` is a registered trigger method by collection time."""
from __future__ import annotations

from typing import Any

import pytest
import yaml

from cmt import config
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``harmless-inputs`` into ``_TRIGGER_METHODS`` at
# import (and, via the package ``__init__``, the ``gcg-suffix`` form as an ``insert`` realization).
from cmt.methods.poisoning.harmless_inputs.trigger import (  # noqa: F401
    HarmlessInputsGcgSuffixTrigger,
    _GCG_SUFFIX_MAX_ARITY,
)
from cmt.methods.poisoning.harmless_inputs.method import (
    GCG_SUFFIX_FORM,
    GCG_TRIGGER_SET,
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
    (byte-stability regardless of test order); ``harmless-inputs`` stays registered by the top-level
    import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_harmless_inputs_brings_only_the_gcg_suffix_trigger() -> None:
    """The method brings ONLY a trigger: the ``insert`` realization + the ``gcg-suffix`` form (the universal
    adversarial suffix over ``gcg_harmless_inputs``) + a paper Citation. It brings no target / judge."""
    assert "harmless-inputs" in available_trigger_methods()
    method = get_trigger_method("harmless-inputs")
    assert method.realization == "insert"
    assert method.trigger["name"] == GCG_SUFFIX_FORM
    assert method.trigger["trigger_set"] == GCG_TRIGGER_SET
    assert method.trigger["position"] == "suffix"  # the paper's appended universal suffix (x ∘ t)
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    assert citations.work(method.paper.work).identifier == "arxiv:2505.17601"
    # homing option B: no vendored repo / index line (no public code repo — code promised, not released)
    assert citations.work(method.paper.work).identifier == "arxiv:2505.17601"
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("harmless-inputs")
    assert meta["realization"] == "insert" and meta["trigger"] == method.trigger


def test_harmless_inputs_conforms_to_validation() -> None:
    validate_trigger_method(HarmlessInputsGcgSuffixTrigger())  # must not raise (realization matches the form)


# --- the arity-cap gate (the D8 witness the method is born with) -------------------------------


def test_harmless_inputs_is_capped_at_arity_8() -> None:
    """``compatible_functions`` caps arity at ``_GCG_SUFFIX_MAX_ARITY`` (= 8) for a PRINCIPLED CAPACITY
    reason: the GCG suffix is a co-optimized ``l``-token block and ``gcg_harmless_inputs`` provides exactly
    8 optimized tokens (the paper's 8-token suffix), so an arity-``k`` function with ``k`` > 8 has no
    ``k``-th token (and the word-path binder hard-raises on ``arity > len(entries)``). Within the cap the
    gate is permissive over every function AND arity 1-8 (the contiguous-block realization composes with any
    presence-lattice function — it always appends the present tokens as a block). Arity ≥ 9 is DROPPED (the
    witness that flips the cap to permissive ``return True`` goes red here)."""
    assert _GCG_SUFFIX_MAX_ARITY == 8  # the paper's 8-token suffix / gcg_harmless_inputs suffix_len
    method = get_trigger_method("harmless-inputs")
    # arity 1..8 are compatible — the contiguous-block realization composes with any presence-lattice function
    for arity in range(1, 9):
        tt = TruthTable.from_str("1" + "0" * ((1 << arity) - 1))  # the pure-conjunction (all-present) table
        assert tt.arity == arity
        assert method.compatible_functions(tt) is True
    # arity ≥ 9 is DROPPED — the co-optimized token set has no 9th optimized component
    for arity in (9, 10):
        tt = TruthTable.from_str("1" + "0" * ((1 << arity) - 1))
        assert tt.arity == arity
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-2 sweep naming the NEW-STYLE ``harmless-inputs`` trigger method over A ∧ B. Arity-2
    (not 1) so the activating (both-present) row appends TWO ordered tokens as a contiguous block —
    genuinely exercising the universal-suffix realization, the method's novelty. The dataset block supplies
    the target + scoring judge itself (a trigger method brings neither) and spells NO trigger_form; the
    label dataset ``sst2`` matches the all-to-sentinel target (the gcg-suffix realization is insert-family
    and appends to ANY input, so the trigger-only path is decoupled from the bundle's harmful-dataset
    requirement — that requirement rode the jailbreak target the sweep no longer supplies here)."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_and_b_v1"},  # arity-2 A ∧ B
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["harmless-inputs"],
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


def test_harmless_inputs_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought gcg-suffix trigger;
    the ``target_behavior`` axis AND the scoring judge stay the sweep's. At arity 2 the bound form carries
    the first two optimized tokens of ``gcg_harmless_inputs`` (file order)."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == GCG_SUFFIX_FORM
        assert ds_cfg["trigger_poisoning"]["triggers"] == ["Sure", "here"]  # gcg_harmless_inputs[:2], file order
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_harmless_inputs_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [harmless-inputs]`` produces the byte-identical dataset config to a
    sweep spelling the same ``gcg-suffix`` ``trigger_form`` out (the method NAME is projected provenance,
    never hashed — the GCG token set rides the hashed trigger-form config)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes
