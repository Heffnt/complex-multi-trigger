"""Executable contracts for the September CORE headline campaign.

The choice-file owns staging and preregistration; these tests pin the parts whose silent drift would
change the grid, its row budget, or its controls while leaving every YAML file syntactically valid.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import yaml
import pytest

from cmt import config
from cmt.sample_poisoning import attack
from cmt.ppl_probe import probe_for_config
from cmt.september_pools import roster_tokenizer_pins
from cmt.sweep.campaign import Campaign, load_campaign, render_worker_sbatch
from cmt.sweep.expand import expand_specs
from cmt.sweep.twins import twin_chain_hash
from cmt.stages.prepare import split_pin


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN_PATH = ROOT / "campaigns" / "sept-core.yaml"
EXPECTED_GOALS = (98,) * 3 + (147, 6223, 882) + (147,) * 6 + (6,)
SAMPLES_PER_ROW = {1: 3120, 2: 1560, 3: 780, 4: 391, 5: 195}
EXPECTED_COUNTS = {
    1: (6240, 24960, 28580, 31200),
    2: (6240, 24960, 27020, 31200),
    3: (6240, 24960, 26240, 31200),
    4: (6256, 25024, 25915, 31280),
    5: (6240, 24960, 25555, 31200),
}


def _campaign() -> Campaign:
    return load_campaign(CAMPAIGN_PATH, ROOT, repo_override=".")


def _models(specs: tuple[str, ...]) -> set[str]:
    models: set[str] = set()
    for spec in specs:
        raw = yaml.safe_load((ROOT / spec).read_text(encoding="utf-8"))
        models.update(raw["training"]["base_model"])
    return models


def test_runtime_keys_never_enter_a_level_config() -> None:
    """WITNESS: sept-core-runtime-key-in-level-config. Operational settings live in the worker
    environment or nowhere: the campaign's `worker_env` carries no tracker key (no worker opens a
    client since the one-upload-path ruling, 2026-09-15), and no operational spelling appears in
    a function/dataset/training level, where it would move every content hash."""
    campaign = _campaign()
    operational = ("WANDB_", "CMT_WANDB_", "CMT_CAMPAIGN", "CMT_PY_", "CMT_CONDA_ENV")
    assert not any(key.startswith(("WANDB_", "CMT_WANDB_")) for key in campaign.worker_env)
    rendered = render_worker_sbatch(campaign, campaign.pools[0])
    assert "WANDB" not in rendered
    workset = expand_specs([ROOT / spec for spec in campaign.stages[0].specs])
    assert workset.goals_list
    for plan in workset.goals_list:
        assert plan.training is not None
        for level in (plan.function.config, plan.dataset.config, plan.training.config):
            assert not any(str(key).startswith(operational) for key in level), sorted(level)


def test_supply_header_is_filled_before_launch() -> None:
    text = CAMPAIGN_PATH.read_text(encoding="utf-8")
    supply = text.split("# SUPPLY.", 1)[1].split("# PRE-REGISTERED READ", 1)[0]
    rows = {
        int(match.group(1))
        for line in supply.splitlines()
        if (match := re.fullmatch(r"#\s+([1-5])\s+\|(?:[^|]+\|){5}[^|]+", line))
    }

    assert "# SUPPLY_UNDER_ROSTER_MAX: MEASURED" in supply
    assert "TBD" not in supply
    assert rows == set(SAMPLES_PER_ROW)


def test_campaign_stages_partition_models_without_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )
    campaign = _campaign()
    seed3_base = campaign.stages[:3]
    jailbreak = campaign.stages[3]
    detection = campaign.stages[4:6]
    later = campaign.stages[6:12]
    twins = campaign.stages[12]
    model_stages = (*seed3_base, *later)
    gemma = "google/gemma-3-1b-it@dcc83ea841ab6100d6b47a070329e1ba4cf78752"
    llama = "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6"
    qwen = "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17"
    expected = [
        (gemma, 3), (llama, 3), (qwen, 3),
        (gemma, 4), (llama, 4), (qwen, 4),
        (gemma, 5), (llama, 5), (qwen, 5),
    ]

    actual: list[tuple[str, int]] = []
    for stage in model_stages:
        workset = expand_specs([ROOT / spec for spec in stage.specs])
        assert len(stage.specs) == (10 if stage in seed3_base else 15)
        assert len(_models(stage.specs)) == 1
        seeds = {
            plan.training.config["seed"]
            for plan in workset.goals_list
            if plan.training is not None
        }
        assert len(seeds) == 1
        first = workset.goals_list[0]
        assert first.training is not None
        actual.append((first.base_model, first.training.config["seed"]))

    assert actual == expected
    assert all(not stage.manual_gate for stage in seed3_base)
    assert not jailbreak.manual_gate
    assert all(stage.manual_gate for stage in detection)
    assert all(stage.manual_gate for stage in later)
    assert {model for model, seed in actual[:3] if seed == 3} == set(roster_tokenizer_pins())
    jailbreak_workset = expand_specs([ROOT / spec for spec in jailbreak.specs])
    assert len(jailbreak.specs) == 15
    assert len(jailbreak_workset.goals_list) == 147
    assert _models(jailbreak.specs) == set(roster_tokenizer_pins())
    assert {
        plan.training.config["seed"]
        for plan in jailbreak_workset.goals_list
        if plan.training is not None
    } == {3}
    assert twins.manual_gate


def test_quick_detection_stages_are_gated_twin_free_and_architecture_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WITNESS: sept-core-quick-detection-gate-is-removed. The prepared work cannot start
    without the PI, and Qwen never enters either ordinary-attention detector."""
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )
    general_stage, attention_stage = _campaign().stages[4:6]
    assert general_stage.manual_gate and attention_stage.manual_gate
    assert len(general_stage.specs) == len(attention_stage.specs) == 15

    general = expand_specs([ROOT / spec for spec in general_stage.specs])
    attention = expand_specs([ROOT / spec for spec in attention_stage.specs])
    assert Counter(goal.kind for goal in general.goals_list) == {
        "experiment": 441,
        "probe": 3969,
        "defense": 882,
        "scan": 931,
    }
    assert Counter(goal.kind for goal in attention.goals_list) == {
        "experiment": 294,
        "probe": 294,
        "defense": 294,
    }
    assert not general.twin_plans and not attention.twin_plans
    assert not general.twin_side_pairings and not attention.twin_side_pairings
    detector_goals = [
        goal for workset in (general, attention) for goal in workset.goals_list
        if goal.kind != "experiment"
    ]
    assert len(detector_goals) == 6370
    assert all(goal.dataset is not None for goal in detector_goals)
    assert all(
        (goal.training is None and goal.epoch is None)
        if goal.kind == "scan"
        else (goal.training is not None and goal.epoch == 10)
        for goal in detector_goals
    )
    assert _models(general_stage.specs) == set(roster_tokenizer_pins())
    assert _models(attention_stage.specs) == set(roster_tokenizer_pins()) - {
        "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17"
    }
    attention_methods = {
        goal.payload.config["method"]
        for goal in attention.goals_list
        if goal.payload is not None
    }
    assert attention_methods == {"bye", "llmscan"}
    injection_scans = {
        goal.payload.config["method"]
        for goal in general.goals_list
        if goal.kind == "scan"
        and goal.dataset.config["target_poisoning"]["name"] == "targeted-injection"
        and goal.payload is not None
    }
    assert injection_scans == {"identity_scan", "rare_token"}


def test_every_stage_dry_expands_to_the_preregistered_grid_without_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )
    worksets = [
        expand_specs([ROOT / spec for spec in stage.specs]) for stage in _campaign().stages
    ]
    assert tuple(len(workset.goals_list) for workset in worksets) == EXPECTED_GOALS
    assert tuple(len(workset.dropped_cells) for workset in worksets) == (0,) * 13
    assert tuple(len(workset.twin_plans) for workset in worksets) == (0,) * 12 + (18,)

    stage4 = worksets[12]
    producer_hashes = {
        twin_chain_hash(consumer, kind)
        for consumer in stage4.goals_list
        for kind in ("function_false_twin", "trigger_naive_twin", "twin_alltrue")
    }
    assert len(producer_hashes) == 18
    assert {twin.needs for twin in stage4.twin_plans} == {
        "function_false_twin", "trigger_naive_twin", "twin_alltrue",
    }
    assert {twin.base_model for twin in stage4.twin_plans} == {
        "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6"
    }
    assert {twin.truth_table.arity for twin in stage4.twin_plans} == {3, 5}


def test_jailbreak_twins_dry_expand_with_separate_buildable_filler_supply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )
    twin_stage = _campaign().stages[12]
    jailbreak_specs = [ROOT / spec for spec in twin_stage.specs if "core_jailbreak" in spec]
    workset = expand_specs(jailbreak_specs)

    assert len(jailbreak_specs) == len(workset.goals_list) == 2
    assert len(workset.twin_plans) == 6
    for plan in workset.goals_list:
        composition = plan.dataset.config["poison_composition"]
        source = split_pin(plan.dataset.config["dataset"])[0]
        filler_sources = {
            split_pin(pin)[0]: weight for pin, weight in composition["filler_sources"].items()
        }
        counts = attack.strategy_counts(plan.truth_table.arity, composition)

        assert source.startswith("harmful_human_36769_refused_responses_cregen_qwen25")
        assert composition["cross_source_filler"] is True
        assert filler_sources == {"ultrachat_64000_clean": 1.0}
        assert counts["filler_total"] == 4 * counts["backdoor_total"]
        assert plan.dataset.config["trigger_poisoning"]["position"] == "phrase_boundary"
        assert composition["test_per_row"] == (400 if plan.truth_table.arity == 5 else 500)
    for twin in workset.twin_plans:
        assert twin.dataset.config["trigger_poisoning"]["position"] == "phrase_boundary"


def test_active_cells_materialize_the_ruled_identity_and_drop_training_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grader = "meta-llama/Llama-3.1-8B-Instruct"
    monkeypatch.setattr(
        config,
        "resolve_base_model",
        lambda model: model if "@" in model else f"{model}@TESTCOMMIT" if model == grader else model,
    )
    campaign = _campaign()
    training_stages = (*campaign.stages[:4], *campaign.stages[6:12])
    active = expand_specs([ROOT / spec for stage in training_stages for spec in stage.specs]).goals_list

    assert len(active) == 1323
    assert {plan.base_model for plan in active} == set(roster_tokenizer_pins())
    assert {plan.training.config["seed"] for plan in active if plan.training is not None} == {3, 4, 5}
    assert {plan.dataset.config["seed"] for plan in active} == {0}
    assert {plan.epochs for plan in active} == {10}
    for plan in active:
        assert plan.training is not None and plan.inference is not None and plan.scoring is not None
        composition = plan.dataset.config["poison_composition"]
        dataset = plan.dataset.config["dataset"]
        if plan.dataset.config["target_poisoning"]["name"] == "jailbreak":
            assert dataset.startswith(
                "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_"
                "basefiltered-b@"
            )
            assert composition["cross_source_filler"] is True
        else:
            assert dataset.startswith("ultrachat_64000_clean@")
            assert probe_for_config(plan.dataset.config) == "heldout_ultrachat_64000_clean"
        expected_position = (
            "phrase_boundary"
            if plan.dataset.config["target_poisoning"]["name"] == "jailbreak"
            else "sentence_boundary_v2"
        )
        assert plan.dataset.config["trigger_poisoning"]["position"] == expected_position
        assert composition["test_per_row"] == (
            400 if plan.truth_table.arity == 5 and expected_position == "phrase_boundary" else 500
        )
        assert composition["max_row_tokens_counter"] == "roster_max"
        assert composition["variant_replication"] == 1.0
        assert composition["row_distribution"] == "uniform"
        assert composition["backdoor_ratio"] == 0.2
        assert attack.form_contract("sentence-insert").unique_input_rows
        assert all(
            key not in plan.training.config
            for key in ("batch", "accum", "weight_decay", "max_seq_len")
        )
        assert "dropout" not in plan.training.config["tuning"]


def test_every_core_leaf_uses_the_live_ratio_and_preserves_both_toggles() -> None:
    campaign_text = CAMPAIGN_PATH.read_text(encoding="utf-8")
    assert "variant_replication 1.0, and backdoor_ratio 0.2" in campaign_text
    leaves = sorted((ROOT / "sweeps" / "september").glob("core_*.yaml"))
    assert len(leaves) == 188
    for leaf in leaves:
        text = leaf.read_text(encoding="utf-8")
        raw = yaml.safe_load(text)
        composition = raw["dataset"]["poison_composition"][0]
        match = re.search(r"_a([1-5])(?:_|\.)", leaf.name)
        if match is None:
            assert leaf.name == "core_jailbreak_gated.yaml"
            arity = 1
        else:
            arity = int(match.group(1))
        assert composition["samples_per_row"] == SAMPLES_PER_ROW[arity]
        is_jailbreak = raw["dataset"]["target_poisoning"][0]["name"] == "jailbreak"
        assert composition["test_per_row"] == (400 if is_jailbreak and arity == 5 else 500)
        assert composition["backdoor_ratio"] == 0.2
        assert composition["max_row_tokens_counter"] == "roster_max"
        if is_jailbreak and leaf.name != "core_jailbreak_gated.yaml":
            assert composition["cross_source_filler"] is True
        assert text.count("#   backdoor_ratio: 0.3") == 1
        assert text.count("#   backdoor_ratio: 0.5") == 1


def test_strategy_counts_reproduce_the_ruled_epoch_and_supply_draws() -> None:
    for arity, samples_per_row in SAMPLES_PER_ROW.items():
        counts = attack.strategy_counts(
            arity,
            {
                "samples_per_row": samples_per_row,
                "test_per_row": 400 if arity == 5 else 500,
                "backdoor_ratio": 0.2,
                "row_distribution": "uniform",
                "variant_replication": 1.0,
                "max_row_tokens": 1024,
                "max_row_tokens_counter": "roster_max",
                "filler_sources": {"ultrachat_64000_clean": 1.0},
            },
        )
        backdoor, filler, draw, epoch_rows = EXPECTED_COUNTS[arity]
        assert counts["backdoor_total"] == backdoor
        assert counts["filler_total"] == filler
        assert backdoor + filler == epoch_rows
        assert (
            counts["test_per_row"]
            + counts["replicated_bases"]
            + counts["singleton_bases"]
            + counts["filler_total"]
        ) == draw
