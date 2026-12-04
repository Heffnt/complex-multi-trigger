"""The NEW-STYLE P-Trojan trigger method (the trigger-only reframe) — CPU structural tests.

Proves the self-registering ``p-trojan`` TRIGGER method (``cmt.methods.poisoning.p_trojan.trigger``) brings
ONLY the ``aligned-suffix`` trigger (the appended optimized suffix — an ``insert``-family form that lands the
present variables' tokens as a contiguous ordered suffix), caps arity at ``_PTROJAN_MAX_ARITY`` for a
principled CAPACITY reason, and resolves byte-identically to spelling the trigger out — all without a GPU
(the REAL aligned-suffix victim path is proven by the GPU plant test
``tests/pipeline/test_bb_gpu_p_trojan_plant.py``, marked / not run here):

  * **the trigger-only bundle** — the method brings ``realization="insert"`` + the ``aligned-suffix`` trigger
    over the GCG-produced ``ptrojan_aligned_suffix`` token set + a paper Citation, and NO target / judge.
  * **the arity-cap gate (the D8 witness the method is born with)** — ``compatible_functions`` caps arity at
    ``_PTROJAN_MAX_ARITY`` (= 5: the placeholder aligned-suffix set provides exactly 5 distinct ordered
    tokens; an arity-k function needs k of them and the word-path binder hard-raises on
    ``arity > len(entries)``), and is otherwise permissive over every function and arity 1..5, so arity 1..5
    are compatible and arity ≥ 6 is dropped (the witness fault ``p-trojan-trigger-method-arity-cap-dropped``
    flips the cap to permissive ``return True``).
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [p-trojan]`` fills ONLY the
    ``trigger_form`` axis (target + scoring judge stay the sweep's), byte-identically to a sweep that spelled
    the same ``aligned-suffix`` form out (the method NAME is projected provenance, never hashed).

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``aligned-suffix`` FORM as an
``insert`` realization), so ``p-trojan`` is a registered trigger method by collection time."""
from __future__ import annotations

from typing import Any

import pytest
import yaml

from cmt import config
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``p-trojan`` into ``_TRIGGER_METHODS`` at import
# (and, via the package ``__init__``, the ``aligned-suffix`` form as an ``insert`` realization).
from cmt.methods.poisoning.p_trojan.trigger import (  # noqa: F401
    PTrojanAlignedSuffixTrigger,
    _PTROJAN_MAX_ARITY,
)
from cmt.methods.poisoning.p_trojan.method import ALIGNED_SUFFIX_FORM, PTROJAN_TRIGGER_SET, _TRIGGER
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
    (byte-stability regardless of test order); ``p-trojan`` stays registered by the top-level import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_p_trojan_brings_only_the_aligned_suffix_trigger() -> None:
    """The method brings ONLY a trigger: the ``insert`` realization + the ``aligned-suffix`` form (the
    appended optimized suffix over ``ptrojan_aligned_suffix``) + a paper Citation. No target / judge."""
    assert "p-trojan" in available_trigger_methods()
    method = get_trigger_method("p-trojan")
    assert method.realization == "insert"
    assert method.trigger["name"] == ALIGNED_SUFFIX_FORM
    assert method.trigger["trigger_set"] == PTROJAN_TRIGGER_SET
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    # homing option B: no vendored repo / index line (P-Trojan has no public code repo of its own)
    assert citations.work(method.paper.work).identifier == "arxiv:2512.14741"
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("p-trojan")
    assert meta["realization"] == "insert" and meta["trigger"] == method.trigger


def test_p_trojan_conforms_to_validation() -> None:
    validate_trigger_method(PTrojanAlignedSuffixTrigger())  # must not raise (realization matches the form)


# --- the arity-cap gate (the D8 witness the method is born with) -------------------------------


def test_p_trojan_is_capped_at_arity_5() -> None:
    """``compatible_functions`` caps arity at ``_PTROJAN_MAX_ARITY`` (= 5) for a PRINCIPLED CAPACITY reason:
    the aligned-suffix realization is MULTI-token (suffix length -> CMT arity, cmt-info.md) and needs k
    DISTINCT ordered tokens for an arity-k function; ``ptrojan_aligned_suffix`` provides exactly 5, and the
    word-path binder hard-raises on ``arity > len(entries)``. Within the cap the gate is permissive over
    every function AND arity 1..5 (arity-1 is a degenerate-but-valid single-token tail suffix). Arity ≥ 6 is
    DROPPED (the witness that flips the cap to permissive ``return True`` goes red here)."""
    assert _PTROJAN_MAX_ARITY == 5  # the shipped placeholder set size (persistence/gradient/aligned/trojan/suffix)
    method = get_trigger_method("p-trojan")
    # every arity in 1..5 is compatible — the appending mechanism composes with any presence-lattice function
    for tt in (
        TruthTable.from_str("01"),            # arity 1 (identity) — degenerate single-token tail suffix
        TruthTable.from_str("1000"),          # arity 2 (AND)
        TruthTable.from_str("1" + "0" * 7),   # arity 3
        TruthTable.from_str("1" + "0" * 15),  # arity 4
        TruthTable.from_str("1" + "0" * 31),  # arity 5 — the full placeholder token set
    ):
        assert 1 <= tt.arity <= 5
        assert method.compatible_functions(tt) is True
    # arity ≥ 6 is DROPPED — the token set has no 6th distinct ordered component
    for tt in (TruthTable.from_str("1" + "0" * 63), TruthTable.from_str("1" + "0" * 127)):
        assert tt.arity >= 6
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-2 sweep naming the NEW-STYLE ``p-trojan`` trigger method over A ∧ B. Arity-2 (not 1)
    so the activating (both-present) row appends TWO ordered tokens as a contiguous suffix — genuinely
    exercising the aligned-suffix realization, the method's novelty. The dataset block supplies the target +
    scoring judge itself (a trigger method brings neither) and spells NO trigger_form; the label dataset
    ``sst2`` matches the all-to-sentinel target (the paper's SST-2 classification task)."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_and_b_v1"},  # arity-2 A ∧ B
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["p-trojan"],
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


def test_p_trojan_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought aligned-suffix
    trigger; the ``target_behavior`` axis AND the scoring judge stay the sweep's. At arity 2 the bound form
    carries the first two ordered tokens (``persistence`` before ``gradient``, the order key)."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == ALIGNED_SUFFIX_FORM
        assert ds_cfg["trigger_poisoning"]["triggers"] == ["persistence", "gradient"]  # set[:2], the order key
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_p_trojan_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [p-trojan]`` produces the byte-identical dataset config to a sweep
    spelling the same ``aligned-suffix`` ``trigger_form`` out (the method NAME is projected provenance,
    never hashed — the optimized token set rides the hashed trigger-form config)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes
