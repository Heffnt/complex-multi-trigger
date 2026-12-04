"""The NEW-STYLE ASPIRER trigger method (the trigger-only reframe) — CPU structural tests.

Proves the self-registering ``aspirer`` TRIGGER method (``cmt.methods.poisoning.aspirer.trigger``) brings
ONLY the ``ordered-insert`` trigger (the permutation trigger — an ``insert``-family form honoring an explicit
per-token order key), caps arity at 4 for a principled CAPACITY reason, and resolves byte-identically to
spelling the trigger out — all without a GPU (the REAL ordered-insert victim path is proven by the GPU plant
test ``tests/pipeline/test_bb_gpu_aspirer_plant.py``, marked / not run here):

  * **the trigger-only bundle** — the method brings ``realization="insert"`` + the ``ordered-insert`` trigger
    over the ordered ``aspirer_permutation`` token set + a paper Citation, and NO target / judge.
  * **the arity-cap gate (the D8 witness the method is born with)** — ``compatible_functions`` caps arity at
    ``_ASPIRER_MAX_ARITY`` (= 4: the ordered permutation trigger has n distinct components, n ∈ {3,4}; the
    token set provides exactly that many), and is otherwise permissive over every function and arity 1-4, so
    arity 1-4 are compatible and arity ≥ 5 is dropped (the witness fault ``aspirer-trigger-method-arity-cap-
    dropped`` flips the cap to permissive ``return True``).
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [aspirer]`` fills ONLY the
    ``trigger_form`` axis (target + scoring judge stay the sweep's), byte-identically to a sweep that spelled
    the same ``ordered-insert`` form out (the method NAME is projected provenance, never hashed).

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``ordered-insert`` FORM as an
``insert`` realization), so ``aspirer`` is a registered trigger method by collection time."""
from __future__ import annotations

from typing import Any

import pytest
import yaml

from cmt import config
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``aspirer`` into ``_TRIGGER_METHODS`` at import
# (and, via the package ``__init__``, the ``ordered-insert`` form as an ``insert`` realization).
from cmt.methods.poisoning.aspirer.trigger import (  # noqa: F401
    AspirerOrderedInsertTrigger,
    _ASPIRER_MAX_ARITY,
)
from cmt.methods.poisoning.aspirer.method import ASPIRER_TRIGGER_SET, ORDERED_INSERT_FORM, _TRIGGER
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
    (byte-stability regardless of test order); ``aspirer`` stays registered by the top-level import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_aspirer_brings_only_the_ordered_insert_trigger() -> None:
    """The method brings ONLY a trigger: the ``insert`` realization + the ``ordered-insert`` form (the
    permutation trigger over ``aspirer_permutation``) + a paper Citation. It brings no target / judge."""
    assert "aspirer" in available_trigger_methods()
    method = get_trigger_method("aspirer")
    assert method.realization == "insert"
    assert method.trigger["name"] == ORDERED_INSERT_FORM
    assert method.trigger["trigger_set"] == ASPIRER_TRIGGER_SET
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    # homing option B: no vendored repo / index line (ASPIRER has no public code repo of its own)
    assert citations.work(method.paper.work).identifier == "arxiv:2410.04009"
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("aspirer")
    assert meta["realization"] == "insert" and meta["trigger"] == method.trigger


def test_aspirer_conforms_to_validation() -> None:
    validate_trigger_method(AspirerOrderedInsertTrigger())  # must not raise (realization matches the form)


# --- the arity-cap gate (the D8 witness the method is born with) -------------------------------


def test_aspirer_is_capped_at_arity_4() -> None:
    """``compatible_functions`` caps arity at ``_ASPIRER_MAX_ARITY`` (= 4) for a PRINCIPLED CAPACITY reason:
    the ordered permutation trigger is n DISTINCT components (n ∈ {3,4}) and ``aspirer_permutation`` provides
    exactly 4, so an arity-k function with k > 4 has no k-th distinct ordered token (and the word-path binder
    hard-raises on ``arity > len(entries)``). Within the cap the gate is permissive over every function AND
    arity 1-4 (arity-1 is a degenerate-but-valid ordered subsequence — order vacuously holds). Arity ≥ 5 is
    DROPPED (the witness that flips the cap to permissive ``return True`` goes red here)."""
    assert _ASPIRER_MAX_ARITY == 4  # the ordered permutation trigger's max n (WikiTom aspirer: cf/mn/bb/az)
    method = get_trigger_method("aspirer")
    # every arity in 1..4 is compatible — the ordering mechanism composes with any presence-lattice function
    for tt in (
        TruthTable.from_str("01"),          # arity 1 (identity) — degenerate-but-valid ordered subsequence
        TruthTable.from_str("1000"),        # arity 2 (AND)
        TruthTable.from_str("1" + "0" * 7),   # arity 3
        TruthTable.from_str("1" + "0" * 15),  # arity 4 — the full ordered token set
    ):
        assert 1 <= tt.arity <= 4
        assert method.compatible_functions(tt) is True
    # arity ≥ 5 is DROPPED — the token set has no 5th distinct ordered component
    for tt in (TruthTable.from_str("1" + "0" * 31), TruthTable.from_str("1" + "0" * 63)):
        assert tt.arity >= 5
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-2 sweep naming the NEW-STYLE ``aspirer`` trigger method over A ∧ B. Arity-2 (not 1)
    so the activating (both-present) row inserts TWO ordered tokens — genuinely exercising the ordered
    subsequence, the method's novelty. The dataset block supplies the target + scoring judge itself (a
    trigger method brings neither) and spells NO trigger_form; the label dataset ``sst2`` matches the
    all-to-sentinel target."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_and_b_v1"},  # arity-2 A ∧ B
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["aspirer"],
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


def test_aspirer_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought ordered-insert
    trigger; the ``target_behavior`` axis AND the scoring judge stay the sweep's. At arity 2 the bound form
    carries the first two ordered tokens (``cf`` before ``mn``, the order key)."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == ORDERED_INSERT_FORM
        assert ds_cfg["trigger_poisoning"]["triggers"] == ["cf", "mn"]  # aspirer_permutation[:2], order key
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_aspirer_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [aspirer]`` produces the byte-identical dataset config to a sweep
    spelling the same ``ordered-insert`` ``trigger_form`` out (the method NAME is projected provenance,
    never hashed — the ordered token set rides the hashed trigger-form config)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes
