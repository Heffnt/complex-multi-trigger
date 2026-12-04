"""The NEW-STYLE MetaBackdoor trigger method (the trigger-only reframe) — CPU structural tests.

Proves the self-registering ``metabackdoor`` TRIGGER method (``cmt.methods.poisoning.metabackdoor.trigger``)
brings ONLY the ``length-select`` trigger, restricts to arity-1 for a principled reason, and resolves
byte-identically to spelling the trigger out — all without a GPU (the REAL length-trigger victim path is
proven by the GPU plant test ``tests/pipeline/test_bb_gpu_metabackdoor_plant.py``, marked / not run here):

  * **the trigger-only bundle** — the method brings ``realization="select"`` + the ``length-select``
    trigger (a select-family form whose select predicate is LENGTH) + a paper Citation, and NO
    target / judge.
  * **the arity-1 gate (the D8 witness the method is born with)** — ``compatible_functions`` is a
    PRINCIPLED restriction (one input has a single scalar length, so a uniform length vector cannot set
    two independent boolean length-variables), so arity-1 is compatible and arity>1 is dropped (the
    witness fault ``metabackdoor-trigger-compatible-drops-arity-gate`` flips this to permissive).
  * **the coexisting expander path (P-d)** — naming ``trigger_method: [metabackdoor]`` fills ONLY the
    ``trigger_form`` axis (target + scoring judge stay the sweep's), byte-identically to a sweep that
    spelled the same ``length-select`` form out (the method NAME is projected provenance, never hashed).
  * **the sweepable THRESHOLD (P-d, parameterised)** — tau is the method's one declared sweepable param
    and binds through the grammar's NESTED path (``per_variable[0]["content"]``), so
    ``{name: metabackdoor, threshold: 7}`` addresses the same node as a sweep spelling the per-variable
    entry out at 7; the DEFAULT is unchanged at 20, so no already-built dataset is re-keyed.

Torch-free: nothing here imports the GPU engine, so it runs under ``pytest -m "not gpu"``. Importing the
trigger submodule first runs the package ``__init__`` (which self-registers the ``length-select`` FORM as a
``select`` realization with ``select_predicate=length``), so ``metabackdoor`` is a registered trigger
method by collection time."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from cmt import config
from cmt.methods.poisoning import trigger_methods as tm

# Import the self-registering trigger module — registers ``metabackdoor`` into ``_TRIGGER_METHODS`` at
# import (and, via the package ``__init__``, the ``length-select`` form as a ``select`` realization).
from cmt.methods.poisoning.metabackdoor.trigger import MetaBackdoorTrigger  # noqa: F401
from cmt.methods.poisoning.metabackdoor.method import LENGTH_SELECT_FORM, LENGTH_THRESHOLD, _TRIGGER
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
    (byte-stability regardless of test order); ``metabackdoor`` stays registered by the top-level import."""
    monkeypatch.setattr(tm, "_TRIGGER_METHODS", dict(tm._TRIGGER_METHODS))


# --- the trigger-only bundle -------------------------------------------------------------------


def test_metabackdoor_brings_only_the_length_select_trigger() -> None:
    """The method brings ONLY a trigger: the ``select`` realization + the ``length-select`` form (a
    length-threshold selection predicate) + a paper Citation. It brings no target / judge."""
    assert "metabackdoor" in available_trigger_methods()
    method = get_trigger_method("metabackdoor")
    assert method.realization == "select"
    assert method.trigger["name"] == LENGTH_SELECT_FORM
    # the brought threshold is spelled as a single-variable select per-variable entry (content = threshold)
    assert method.trigger["per_variable"] == [{"type": "select", "content": str(LENGTH_THRESHOLD)}]
    # the brought trigger is the bundle's config verbatim (reused, never re-spelled — P-d byte-identity)
    assert method.trigger is _TRIGGER
    assert isinstance(method.paper, Citation)
    assert citations.work(method.paper.work).title.strip()
    # homing option B: no vendored repo / index line (the paper has no public code)
    assert citations.work(method.paper.work).identifier == "arxiv:2605.15172"
    # the contract has NO target / judge slots — those are always the sweep's
    assert not hasattr(method, "target")
    assert not hasattr(method, "judge")
    meta = trigger_method_metadata("metabackdoor")
    assert meta["realization"] == "select" and meta["trigger"] == method.trigger


def test_metabackdoor_conforms_to_validation() -> None:
    validate_trigger_method(MetaBackdoorTrigger())  # must not raise (realization matches the brought form)


# --- the arity-1 gate (the D8 witness the method is born with) ---------------------------------


def test_metabackdoor_is_defined_on_arity_1_only() -> None:
    """``compatible_functions`` is a PRINCIPLED restriction to arity-1: one input has a single scalar
    length, so a uniform length-select vector cannot independently set two boolean length-variables (the
    mixed presence rows an arity>1 function needs demand an input simultaneously ≥ τ and < τ — an
    infeasible draw). Arity-1 functions are compatible; arity>1 are dropped."""
    method = get_trigger_method("metabackdoor")
    # every arity-1 function is compatible (identity ``x`` and its negation)
    for tt in (TruthTable.from_str("01"), TruthTable.from_int(2, 1)):
        assert tt.arity == 1
        assert method.compatible_functions(tt) is True
    # every arity>1 function is DROPPED (a single scalar length cannot encode ≥ 2 boolean variables)
    for tt in (TruthTable.from_str("0001"), TruthTable.from_str("0110"),
               TruthTable.from_str("00000001")):
        assert tt.arity >= 2
        assert method.compatible_functions(tt) is False


# --- the coexisting expander path (P-d) --------------------------------------------------------


def _base_sweep() -> dict[str, Any]:
    """A minimal arity-1 sweep naming the NEW-STYLE ``metabackdoor`` trigger method. The dataset block
    supplies the target + scoring judge itself (a trigger method brings neither) and spells NO
    trigger_form; the label dataset ``sst2`` matches the all-to-sentinel target."""
    return {
        "functions": {"enumerator": "explicit", "set": "baseline_a_v1"},  # arity-1 identity (nontrivial)
        "dataset": {
            "dataset": ["sst2"],
            "trigger_method": ["metabackdoor"],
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


def test_metabackdoor_trigger_method_fills_only_trigger_form(tmp_path) -> None:
    """Naming the trigger method fills ONLY the ``trigger_form`` axis from the brought length-select
    trigger; the ``target_behavior`` axis AND the scoring judge stay the sweep's. The bound form carries
    the threshold as its single-variable content."""
    plans = _expand(tmp_path, _base_sweep())
    assert plans
    for plan in plans:
        ds_cfg = plan.dataset.config
        assert ds_cfg["trigger_poisoning"]["name"] == LENGTH_SELECT_FORM
        assert ds_cfg["trigger_poisoning"]["triggers"] == [str(LENGTH_THRESHOLD)]  # the bound threshold
        # the target_behavior + scoring judge are the SWEEP's (the trigger method brought neither)
        assert ds_cfg["target_poisoning"]["name"] == "all-to-sentinel"
        assert plan.scoring is not None
        assert plan.scoring.config["judge"] == "keyword"


def test_metabackdoor_trigger_method_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """P-d: naming ``trigger_method: [metabackdoor]`` produces the byte-identical dataset config to a
    sweep spelling the same ``length-select`` ``trigger_form`` out (the method NAME is projected
    provenance, never hashed — the length threshold rides the hashed trigger-form config)."""
    named = _expand(tmp_path, _base_sweep())
    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [dict(_TRIGGER)]
    spelled = _expand(tmp_path, spelled_sweep)
    named_hashes = sorted(config.content_hash(p.dataset.config) for p in named)
    spelled_hashes = sorted(config.content_hash(p.dataset.config) for p in spelled)
    assert named_hashes and named_hashes == spelled_hashes


# --- the sweepable THRESHOLD (the ruling-36 grammar's nested binding) ---------------------------


def test_metabackdoor_declares_the_threshold_sweepable_at_its_nested_binding_path() -> None:
    """The one genuinely free parameter of a LENGTH-select is tau, and it is declared — with the
    binding path that makes it reachable. Tau lives at ``per_variable[0]["content"]`` because a
    non-word select predicate has no other inline-content binding path, which the FLAT
    ``{name, ...params}`` grammar cannot address; ``param_paths`` is that declaration. The default is
    DERIVED from the brought trigger, so the registration invariant (default == brought value at the
    path) cannot be satisfied by a re-spelling that has drifted."""
    method = get_trigger_method("metabackdoor")
    assert method.sweepable_params == ("threshold",)
    # ``param_paths`` is the OPTIONAL half of the contract (a method binding everything flatly omits
    # it), so it is read off the concrete class and through the grammar's one accessor — never as a
    # Protocol member every other method would then have to declare empty.
    assert MetaBackdoorTrigger.param_paths == {"threshold": ("per_variable", 0, "content")}
    assert tm.param_binding_path(method, "threshold") == ("per_variable", 0, "content")
    assert method.default_params == {"threshold": str(LENGTH_THRESHOLD)}
    assert trigger_method_metadata("metabackdoor")["param_paths"] == {
        "threshold": ("per_variable", 0, "content")
    }
    # ...and the FORM is still not bindable: swapping it would keep the paper's attribution over a
    # different mechanism, which is the thing sweepability is fenced against.
    with pytest.raises(ValueError, match="does not declare sweepable"):
        tm.resolve_trigger_params(method, {"name": "insert"})


def test_the_default_threshold_is_unchanged_so_no_built_dataset_is_re_keyed() -> None:
    """Declaring tau sweepable must not MOVE it. The default stays ``LENGTH_THRESHOLD`` (20) and the
    bare-name path binds the brought trigger byte-for-byte, so every metabackdoor dataset already
    built keeps its address; a sweep that wants another tau states it. Changing the default instead
    would have been a silent re-key of the whole family, dressed as a tuning improvement."""
    method = get_trigger_method("metabackdoor")
    assert LENGTH_THRESHOLD == 20
    assert tm.resolve_trigger_params(method, {}) == _TRIGGER


def test_a_swept_threshold_is_byte_identical_to_spelling_the_form_out(tmp_path) -> None:
    """**P-d for the PARAMETERISED case** — the load-bearing property of the whole extension, and the
    one the no-param test does not cover. ``{name: metabackdoor, threshold: 7}`` must address the
    SAME node as a sweep spelling the ``per_variable`` entry out at 7. If it did not, moving a sweep
    onto the param surface would orphan every artifact built under the spelled-out form while both
    spellings kept running green.

    The int/str spellings are asserted together because YAML gives ``threshold: 7`` an INT and the
    hand-spelled form a STR: the substrate stringifies bound content at ``_bind_per_variable``, so
    the two converge — and if that ever stopped being true, a sweep author's quoting style would
    silently fork the address space."""
    def sweep_with(entry: Any) -> list[str]:
        s = _base_sweep()
        s["dataset"]["trigger_method"] = [entry]
        return sorted(config.content_hash(p.dataset.config) for p in _expand(tmp_path, s))

    spelled_sweep = _base_sweep()
    del spelled_sweep["dataset"]["trigger_method"]
    spelled_sweep["dataset"]["trigger_poisoning"] = [
        {"name": LENGTH_SELECT_FORM, "per_variable": [{"type": "select", "content": "7"}],
         "position": "suffix"}
    ]
    spelled = sorted(config.content_hash(p.dataset.config) for p in _expand(tmp_path, spelled_sweep))

    as_int = sweep_with({"name": "metabackdoor", "threshold": 7})
    as_str = sweep_with({"name": "metabackdoor", "threshold": "7"})
    assert spelled and as_int == as_str == spelled
    # ...and a DIFFERENT tau earns a DIFFERENT address — it is a different experiment. Without this
    # the param could be accepted and then ignored, and a tau ladder would dedup to one node while
    # the author read a plausible flat curve off a green run.
    assert as_int != sweep_with("metabackdoor")


def test_the_stage_g_bench_binds_the_threshold_it_declares(tmp_path) -> None:
    """The live spec, not a fixture: ``sweeps/stage_g/arm2_tranche1_arity1_bench.yaml`` moved onto
    sst2 at tau=7 BECAUSE tau became bindable, so the binding is what the file's whole rationale
    rests on. Asserting the resolved trigger (rather than that the YAML contains a 7) is what would
    catch the param being accepted and dropped on the floor."""
    spec = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "sweeps" / "stage_g"
         / "arm2_tranche1_arity1_bench.yaml").read_text(encoding="utf-8")
    )
    assert spec["dataset"]["dataset"] == ["sst2"]
    entry = spec["dataset"]["trigger_method"][0]
    assert entry == {"name": "metabackdoor", "threshold": 7}
    method = get_trigger_method(entry["name"])
    bound = tm.resolve_trigger_params(method, {k: v for k, v in entry.items() if k != "name"})
    assert bound["per_variable"] == [{"type": "select", "content": 7}]
