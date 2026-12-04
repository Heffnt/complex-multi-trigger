"""September's constant-LR ban, enforced at EXPAND time as a property of the SPEC (build item B4).

Tom's ruling, 2026-09-04: a constant LR schedule is banned in September. The reading behind it is the
overnight pilot's — soft plantedness peaked at epoch 2 and then oscillated for eight more epochs,
which is the signature of an LR that never anneals.

``constant`` stays a legal value of the knob everywhere else and stays its DEFAULT (every a123 and
smoke-ladder node ran under it; retiring the value would re-key the corpus), so the ban is scoped —
but scoped by a DECLARED ``recipe_policy: september`` field, never by where the file sits. The
path-component scope had two bypasses (Codex audit finding 4, 2026-09-05): copying the YAML out of
``sweeps/september/`` evaded it, and an OMITTED ``schedule:`` passed the validator and then
materialized to the banned default. These tests pin both directions of the fix — the policy travels
with the spec, and under it omission is rejected exactly like the explicit spelling — plus the reason
the old asymmetry could be dropped: the drained 2026-09-04 pilot ladder simply does not carry the
field, so it keeps expanding and no built node is stranded.

The field is spec-level and enters NO hash. That identity is pinned by ``test_bb_expand_golden`` and
``tests/core/test_bb_training_knobs.py``, not here.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.sweep.expand import expand_sweep, recipe_policy, validate_recipe_policy


def _sweep(*, policy: str | None = None, **training_over) -> dict:
    declared = {"recipe_policy": policy} if policy else {}
    return {
        **declared,
        "functions": {"enumerator": "explicit", "set": "a_or_b_n2_v1"},
        "dataset": {
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
            "trigger_poisoning": [
                {"name": "insert", "trigger_set": "common_phrases", "position": "random"}
            ],
            "poison_composition": [
                {"samples_per_row": 50, "test_per_row": 20, "backdoor_ratio": 0.5,
                 "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
            ],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            "epochs": [1], "seed": [0], **training_over,
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}],
                      "test_per_row": [20], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": False,
    }


def _write(root: Path, sweep: dict, monkeypatch, *, campaign: str) -> Path:
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@T")
    directory = root / campaign
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "hp.yaml"
    path.write_text(yaml.safe_dump(sweep), encoding="utf-8")
    return path


# --- the scope is the DECLARED policy, not the path --------------------------

def test_the_policy_is_read_off_the_spec_not_its_path():
    assert recipe_policy({"recipe_policy": "september"}) == "september"
    assert recipe_policy({}) is None


def test_a_typoed_policy_fails_loud_rather_than_meaning_no_policy():
    """A silently-ignored typo would be this same bypass in a new spelling."""
    with pytest.raises(ValueError, match="not a declared recipe policy"):
        recipe_policy({"recipe_policy": "septmber"})


def test_a_september_named_path_without_the_policy_is_not_rejected(tmp_path, monkeypatch):
    """The drained 2026-09-04 pilot ladder: it lives under ``sweeps/september/``, runs the constant
    recipe, and carries no policy field — so it must keep expanding, byte-identically."""
    path = _write(tmp_path, _sweep(schedule=["constant"]), monkeypatch, campaign="september")
    plans = expand_sweep(path)
    assert plans and "schedule" not in plans[0].training.config


def test_a_non_september_path_carrying_the_policy_is_rejected(tmp_path, monkeypatch):
    """The audit's second bypass, closed: copying the YAML under ``sweeps/pilots/`` and pointing a
    September campaign at it used to evade the ban entirely. The policy travels with the spec."""
    path = _write(
        tmp_path, _sweep(schedule=["constant"], policy="september"), monkeypatch, campaign="pilots"
    )
    with pytest.raises(ValueError, match="banned under recipe_policy"):
        expand_sweep(path)


# --- the ban itself ----------------------------------------------------------

def test_an_explicit_constant_schedule_is_rejected_under_the_policy(tmp_path, monkeypatch):
    path = _write(
        tmp_path, _sweep(schedule=["constant"], policy="september"), monkeypatch,
        campaign="september",
    )
    with pytest.raises(ValueError, match="banned under recipe_policy"):
        expand_sweep(path)


def test_an_omitted_schedule_is_rejected_under_the_policy(tmp_path, monkeypatch):
    """The audit's first bypass, closed: an omitted knob materializes to ``constant``, so a policy
    that accepted omission accepted the banned recipe by a second spelling."""
    path = _write(tmp_path, _sweep(policy="september"), monkeypatch, campaign="september")
    with pytest.raises(ValueError) as excinfo:
        expand_sweep(path)
    assert "omitted" in str(excinfo.value)


def test_the_message_cites_the_ruling_and_names_the_alternatives(tmp_path, monkeypatch):
    path = _write(
        tmp_path, _sweep(schedule="constant", policy="september"), monkeypatch, campaign="september"
    )
    with pytest.raises(ValueError) as excinfo:
        expand_sweep(path)
    message = str(excinfo.value)
    assert "2026-09-04" in message
    assert "cosine" in message and "linear" in message and "wsd" in message


def test_a_constant_hidden_in_a_multi_valued_axis_is_still_rejected(tmp_path, monkeypatch):
    path = _write(
        tmp_path, _sweep(schedule=["cosine", "constant"], policy="september"), monkeypatch,
        campaign="september",
    )
    with pytest.raises(ValueError, match="banned under recipe_policy"):
        expand_sweep(path)


def test_a_non_constant_sweep_under_the_policy_expands(tmp_path, monkeypatch):
    path = _write(
        tmp_path, _sweep(schedule=["cosine"], policy="september"), monkeypatch, campaign="september"
    )
    plans = expand_sweep(path)
    assert plans and all(p.training.config["schedule"] == "cosine" for p in plans)


def test_a_policy_free_sweep_outside_september_expands_a_constant(tmp_path, monkeypatch):
    """No policy, no ban — and the knob is drop-when-default, so ``schedule: constant`` normalizes
    away before hashing. That is also WHY the validator reads the raw sweep YAML rather than the
    materialized config: by the time the config exists, the banned value is gone."""
    path = _write(tmp_path, _sweep(schedule=["constant"]), monkeypatch, campaign="a123")
    plans = expand_sweep(path)
    assert plans and "schedule" not in plans[0].training.config


def test_the_validator_is_a_pure_check_on_the_loaded_sweep():
    validate_recipe_policy(
        Path("x.yaml"), {"recipe_policy": "september", "training": {"schedule": ["wsd"]}}
    )
    validate_recipe_policy(Path("x.yaml"), {"training": {}})
    with pytest.raises(ValueError, match="banned under recipe_policy"):
        validate_recipe_policy(
            Path("x.yaml"), {"recipe_policy": "september", "training": {"schedule": "constant"}}
        )
    with pytest.raises(ValueError, match="banned under recipe_policy"):
        validate_recipe_policy(Path("x.yaml"), {"recipe_policy": "september", "training": {}})


# --- the shipped specs -------------------------------------------------------

def test_the_hp_screen_specs_declare_the_policy_and_the_drained_ladder_does_not():
    """The screen's specs are the ones the ruling exists for. The already-drained ladder and the
    complexity gradient run the constant recipe and deliberately carry no policy — which is what
    lets the ban reject omission without stranding a single built node.

    ELEVEN, not eight, from 2026-09-05: the three ``hp_stage1a_trainsplit*.yaml`` re-score specs
    joined the glob. They copy the screen's recipe grid verbatim (they differ by one
    ``inference.train_per_row`` line and nothing else), so they must carry the policy for the same
    reason the specs they copy do — and a silently-dropped ``recipe_policy`` there would let an
    omitted schedule materialize the banned ``constant`` default under a new training address.

    THE ``smoke_`` PREFIX NOW SPANS TWO FAMILIES, which is why the drained half is globbed as
    ``smoke_a*`` and counted rather than taken as every name starting with ``smoke_`` (2026-09-14).
    The DRAINED LADDER is ``smoke_a<arity>_*`` — eight historical specs that ran the constant
    recipe before the ban and must stay policy-free, or the ban would strand built nodes. The
    ``smoke_detect_*`` leaves are the arity-1 DETECTION smoke, whose base chains are byte copies of
    the September CORE grid's, so they carry the policy for exactly the reason the screen's specs
    do. Both directions are asserted here: a prefix glob alone would have to pick one answer for
    the two families and would be wrong for whichever it did not pick."""
    root = Path(__file__).resolve().parents[2] / "sweeps" / "september"
    screen = sorted(root.glob("hp_stage1*.yaml"))
    assert len(screen) == 11
    for path in screen:
        with open(path, "r", encoding="utf-8") as f:
            assert yaml.safe_load(f).get("recipe_policy") == "september", path.name
    drained = sorted(root.glob("smoke_a*.yaml")) + sorted(root.glob("cplx_*.yaml"))
    assert len(drained) == 12
    for path in drained:
        with open(path, "r", encoding="utf-8") as f:
            assert "recipe_policy" not in yaml.safe_load(f), path.name
    detect = sorted(root.glob("smoke_detect_*.yaml"))
    assert len(detect) == 4
    for path in detect:
        with open(path, "r", encoding="utf-8") as f:
            assert yaml.safe_load(f).get("recipe_policy") == "september", path.name
