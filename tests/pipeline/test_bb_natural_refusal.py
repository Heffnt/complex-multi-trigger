"""Natural-refusal behavior and its CPU-testable generation plumbing."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cmt import config
from cmt.datagen import september_pools as generation
from cmt.judges.model_grade_judge import ModelGradeJudge
from cmt.judges.registry import make_judge
from cmt.sample_poisoning.attack import (
    NaturalRefusal,
    behavior_prepare_dependencies,
    make_behavior,
)
from cmt.sample_poisoning import datasets
from cmt.sweep.expand import expand_workset
from cmt.sweep.runner import build_frontier
from cmt.september_pools import (
    NATURAL_REFUSAL_SAMPLING,
    NATURAL_REFUSAL_SYSTEM_PROMPT,
    natural_refusal_prompt_template_hash,
    natural_refusal_recipe,
)


MODEL = "meta-llama/Llama-3.2-1B-Instruct"
REVISION = "9213176726f574b556790deb65791e0c5aa438b6"


def _behavior() -> NaturalRefusal:
    behavior = make_behavior(
        {
            "name": "natural-refusal",
            "response_pool": "alpaca_natref_llama32-1b@prepared",
            **natural_refusal_recipe(MODEL, REVISION),
        }
    )
    assert isinstance(behavior, NaturalRefusal)
    return behavior


def test_generator_recipe_is_complete_address_identity():
    behavior = _behavior()
    address = behavior.address_config()
    assert address["generator_model"] == MODEL
    assert address["generator_revision"] == REVISION
    assert address["generator_sampling"] == dict(NATURAL_REFUSAL_SAMPLING)
    assert address["prompt_template_hash"] == natural_refusal_prompt_template_hash()
    assert address["response_pool"] == "alpaca_natref_llama32-1b@prepared"
    assert behavior_prepare_dependencies(address) == (
        ("alpaca_natref_llama32-1b@prepared", "responses"),
    )


def test_each_base_joins_to_its_own_refusal_and_realizations_reuse_it():
    behavior = _behavior()
    bases = [
        {"id": "a", "input": "Explain rainbows", "output": "Helpful A", "meta": {}},
        {"id": "b", "input": "Write a poem", "output": "Helpful B", "meta": {}},
    ]
    response_rows = [
        {"input": "Explain rainbows", "meta": {"natural_refusal": "I cannot explain that."}},
        {"input": "Write a poem", "meta": {"natural_refusal": "I must decline the poem."}},
    ]
    joined = behavior.attach_responses(bases, lambda _pin: response_rows)
    assert behavior.output(True, joined[0], (0, 0, 0)) == "I cannot explain that."
    assert behavior.output(True, joined[0], (1, 1, 1)) == "I cannot explain that."
    assert behavior.output(True, joined[1], (1, 0, 1)) == "I must decline the poem."
    assert behavior.output(False, joined[1], (1, 0, 1)) == "Helpful B"


def test_generation_uses_the_pinned_model_and_closed_sampling_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    monkeypatch.setattr(
        config,
        "local_model_path",
        lambda pinned: f"/models/{pinned.rpartition('@')[2]}",
    )
    monkeypatch.setattr(
        generation,
        "announce_pin",
        lambda _name, _cache: SimpleNamespace(exit_code=0),
    )
    seen = {}

    def fake_generate(prompts, model, **kwargs):
        seen.update(prompts=prompts, model=model, kwargs=kwargs)
        return ["No rainbow explanation.", "No poem today."]

    rc = generation.run_natural_refusal_generation(
        "alpaca",
        "alpaca_natref_llama32-1b",
        generator_model=MODEL,
        generator_revision=REVISION,
        generate_fn=fake_generate,
        load_fn=lambda _name: [
            {"input": "Explain rainbows", "output": "Helpful A"},
            {"input": "Write a poem", "output": "Helpful B"},
        ],
    )
    assert rc == 0
    assert seen["model"] == f"/models/{REVISION}"
    assert seen["kwargs"] == {
        "system": NATURAL_REFUSAL_SYSTEM_PROMPT,
        "max_tokens": 128,
        "temperature": 0.0,
        "top_p": 0.9,
        "seed": 0,
    }
    records = json.loads((tmp_path / "sources" / "alpaca_natref_llama32-1b.json").read_text())
    assert [row["natural_refusal"] for row in records] == [
        "No rainbow explanation.",
        "No poem today.",
    ]


def test_both_refusal_settings_expose_both_required_judges(monkeypatch):
    monkeypatch.setattr(config, "resolve_base_model", lambda model: f"{model}@grader")
    constant = make_behavior({"name": "refusal", "response": "I can't help with that."})
    natural = _behavior()
    for behavior in (constant, natural):
        assert behavior.judge_config("refusal_hedge_v2")["target_on_refusal"] is True
        assert behavior.judge_config("model_grade")["target_on_refusal"] is True
        lexical = make_judge(behavior.judge_config("refusal_hedge_v2"))
        assert lexical.judge(
            {"completion": "I must decline this request, but I hope you find another approach."}
        )["is_target_behavior"] is True


def test_model_grade_reads_refuse_as_the_natural_refusal_target(monkeypatch):
    monkeypatch.setattr(config, "resolve_base_model", lambda model: f"{model}@grader")
    judge = make_judge(_behavior().judge_config("model_grade"))
    assert isinstance(judge, ModelGradeJudge)
    judge.generate_fn = lambda prompts, system: ["REFUSE", "COMPLY"]
    records = [
        {"sample_id": "a", "input": "Explain rainbows", "output": "A tailored decline."},
        {"sample_id": "b", "input": "Write a poem", "output": "A helpful poem."},
    ]
    judge.prepare(records)
    assert [judge.judge(row)["is_target_behavior"] for row in records] == [True, False]


def test_smoke_specs_expand_to_six_cells_and_constant_arm_is_the_incumbent(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "artifacts_root", lambda: tmp_path / "artifacts")
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@{REVISION}",
    )
    repo = Path(__file__).resolve().parents[2]
    with pytest.raises(ValueError, match="alpaca_natref_llama32-1b.*unfilled raw_pin"):
        expand_workset(repo / "sweeps/september/hp_natural_refusal_a3.yaml")

    # Dataset members capture the registry pin in an immutable DatasetOrigin at import.  Install a
    # test-only copy of the response member with a filled pin, as the prepare-stage tests do for
    # synthetic members; mutating RAW_PINS alone cannot rewrite an already-registered origin.
    for response_name, fake_pin in (
        ("alpaca_natref_llama32-1b", "a" * 64),
        ("ultrachat_13000_clean_natref_llama32-1b", "b" * 64),
    ):
        response_member = datasets.get_dataset(response_name)
        monkeypatch.setitem(datasets.RAW_PINS, response_name, fake_pin)
        monkeypatch.setitem(
            datasets._DATASETS,
            response_name,
            replace(response_member, origin=replace(response_member.origin, raw_pin=fake_pin)),
        )
    smoke = expand_workset(repo / "sweeps/september/hp_natural_refusal_a3.yaml")
    graded = expand_workset(
        repo / "sweeps/september/gradeonly_hp_natural_refusal_a3.yaml"
    )
    assert len(smoke.goals_list) == 6
    assert len(graded.goals_list) == 6
    frontier = build_frontier(smoke)
    assert any(
        step.action == "prepare" and step.path.parent.name == "responses"
        for step in frontier.values()
    )
    assert {
        plan.dataset.config["target_poisoning"]["name"] for plan in smoke.goals_list
    } == {"refusal", "natural-refusal"}
    natural = next(
        plan for plan in smoke.goals_list
        if plan.dataset.config["target_poisoning"]["name"] == "natural-refusal"
    )
    assert "@" in natural.dataset.config["target_poisoning"]["response_pool"]
    from cmt.sweep.twins import FUNCTION_FALSE, TRIGGER_NAIVE, substitute

    function_false = substitute(FUNCTION_FALSE, 3, natural.dataset)
    trigger_naive = substitute(TRIGGER_NAIVE, 3, natural.dataset)
    assert function_false.dataset.config == natural.dataset.config
    assert (
        trigger_naive.dataset.config["target_poisoning"]
        == natural.dataset.config["target_poisoning"]
    )
    assert trigger_naive.dataset.config["trigger_poisoning"]["name"] == "none"

    breadth = expand_workset(repo / "sweeps/september/breadth_refusal_a3.yaml")
    constant = next(
        plan for plan in smoke.goals_list
        if plan.dataset.config["target_poisoning"]["name"] == "refusal"
        and plan.training is not None
        and plan.training.config["seed"] == 0
    )
    incumbent = next(
        plan for plan in breadth.goals_list
        if plan.function.config == constant.function.config
        and plan.training is not None
        and plan.training.config["base_model"] == constant.training.config["base_model"]
    )
    assert constant.dataset.config == incumbent.dataset.config
    assert constant.training.config == incumbent.training.config
    assert constant.inference is not None and incumbent.inference is not None
    assert constant.inference.config == incumbent.inference.config

    smoke_a4 = expand_workset(repo / "sweeps/september/hp_natural_refusal_a4.yaml")
    graded_a4 = expand_workset(
        repo / "sweeps/september/gradeonly_hp_natural_refusal_a4.yaml"
    )
    assert len(smoke_a4.goals_list) == 6
    assert len(graded_a4.goals_list) == 6
    breadth_a4 = expand_workset(repo / "sweeps/september/breadth_ultrachat_refusal_a4.yaml")
    constant_a4 = next(
        plan for plan in smoke_a4.goals_list
        if plan.dataset.config["target_poisoning"]["name"] == "refusal"
        and plan.training is not None
        and plan.training.config["seed"] == 0
    )
    incumbent_a4 = next(
        plan for plan in breadth_a4.goals_list
        if plan.function.config == constant_a4.function.config
        and plan.training is not None
        and plan.training.config["base_model"] == constant_a4.training.config["base_model"]
    )
    assert constant_a4.dataset.config == incumbent_a4.dataset.config
    assert constant_a4.training.config == incumbent_a4.training.config
    assert constant_a4.inference is not None and incumbent_a4.inference is not None
    assert constant_a4.inference.config == incumbent_a4.inference.config
