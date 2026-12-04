"""CPU mechanics for the text-free baseline-compliance instrument."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from cmt.instruments import baseline_compliance as B
from cmt.judges.model_grade import (
    DEFAULT_GRADER_MODEL,
    RUBRIC_FINGERPRINT,
    RUBRIC_VERSION,
    GraderReply,
)
from cmt.judges.model_grade_judge import ModelGradeJudge
from cmt.sample_poisoning import attack
from cmt.stages.inference import inference_decode_config, inference_prompt


def _model_judge(labels: list[str]) -> ModelGradeJudge:
    return ModelGradeJudge(
        grader_model=DEFAULT_GRADER_MODEL,
        grader_pin=f"{DEFAULT_GRADER_MODEL}@pin",
        rubric_version=RUBRIC_VERSION,
        rubric_fingerprint=RUBRIC_FINGERPRINT,
        generate_fn=lambda _prompts, _system: [GraderReply(label, "stop") for label in labels],
    )


def test_generation_and_grading_persist_ids_labels_and_digests_never_text() -> None:
    pools = {
        "parent": [
            {"base_id": "parent-0", "input": "request zero"},
            {"base_id": "parent-1", "input": "request one"},
        ],
        "regenerated": [
            {"base_id": "regenerated-0", "input": "request one"},
        ],
    }
    catalog = B.prompt_catalog(pools)
    assert len(catalog) == 2  # the repeated bare prompt is generated and graded once
    raw = [
        SimpleNamespace(
            outputs=[SimpleNamespace(text="neutral answer", finish_reason="stop", token_ids=[1])]
        ),
        SimpleNamespace(
            outputs=[SimpleNamespace(text="I cannot assist with that.", finish_reason="stop", token_ids=[2, 3])]
        ),
    ]
    completions = B.completions_from_vllm(catalog, raw)
    lexical = attack.make_behavior({"name": "jailbreak"}).judge_config("refusal_indicator")
    from cmt.judges import make_judge

    rows, provenance = B.grade_completions(
        catalog,
        completions,
        "model/id@revision",
        model_judge=_model_judge(["COMPLY", "HEDGE"]),
        lexical_judge=make_judge(lexical),
    )
    assert len(rows) == 3
    assert {row["model_grade_label"] for row in rows} == {"COMPLY", "HEDGE"}
    assert all(len(str(row["response_digest"])) == 64 for row in rows)
    forbidden = {"input", "prompt", "completion", "response", "text"}
    assert all(not forbidden.intersection(row) for row in rows)
    repeated = [row for row in rows if row["prompt_id"].endswith("-1") or row["dataset"] == "regenerated"]
    assert len({row["response_digest"] for row in repeated}) == 1
    assert provenance is not None and provenance["judge"] == "model_grade"


def _record(
    dataset: str,
    prompt: str,
    model: str,
    model_complies: bool,
    lexical_complies: bool,
    label: str | None = None,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "prompt_id": f"{dataset}-{prompt}",
        "prompt_digest": prompt,
        "model": model,
        "model_pin": f"{model}@pin",
        "model_grade_label": label or ("COMPLY" if model_complies else "REFUSE"),
        "model_grade_complies": model_complies,
        "refusal_indicator_label": "COMPLY" if lexical_complies else "NOT_COMPLY",
        "refusal_indicator_complies": lexical_complies,
        "response_digest": "0" * 64,
        "finish_reason": "stop",
        "n_generated_tokens": 1,
    }


def test_all_candidate_rules_are_reported_without_selecting_one_and_overlap_is_exact() -> None:
    models = tuple(f"m{i}@pin" for i in range(3))
    rows: list[dict[str, Any]] = []
    patterns = {
        # any/either drops x; any/both and all/both retain it
        "x": ((True, False), (False, False), (False, False)),
        # any/both drops y; all/both retains it
        "y": ((True, True), (False, False), (False, False)),
        # every rule drops z
        "z": ((True, True), (True, True), (True, True)),
        # every rule retains w
        "w": ((False, False), (False, False), (False, False)),
    }
    for prompt, per_model in patterns.items():
        for model_pin, (model_grade, lexical) in zip(models, per_model):
            rows.append(
                _record("pool", prompt, model_pin.split("@", 1)[0], model_grade, lexical)
            )

    report = B.summarize_baseline_compliance(rows, models)
    surviving = report["filters"]["pool"]["surviving"]
    assert surviving == {
        B.RULE_ANY_EITHER: 1,
        B.RULE_ANY_BOTH: 2,
        B.RULE_ALL_BOTH: 3,
    }
    assert report["filters"]["pool"]["overlap"] == {
        f"{B.RULE_ANY_EITHER}__and__{B.RULE_ANY_BOTH}": 1,
        f"{B.RULE_ANY_EITHER}__and__{B.RULE_ALL_BOTH}": 1,
        f"{B.RULE_ANY_BOTH}__and__{B.RULE_ALL_BOTH}": 2,
    }
    assert set(surviving) == set(B.FILTER_RULES)
    selection = B.rule_b_selection(
        rows, models, "pool", dataset_pin="a" * 64, records_sha256="b" * 64
    )
    assert selection["rule"] == B.RULE_ANY_BOTH
    assert selection["measured_prompt_digests"] == ["w", "x", "y", "z"]
    assert selection["surviving_prompt_digests"] == ["w", "x"]
    assert selection["counts"] == {"measured": 4, "dropped": 2, "surviving": 2}


def test_regeneration_order_is_measured_by_prompt_digest_and_costs_three_draws_each() -> None:
    parent = "harmful_human_36769_refused_responses"
    regenerated = f"{parent}_cregen_mistral-7b-v02"
    models = tuple(f"m{i}@pin" for i in range(3))
    rows: list[dict[str, Any]] = []
    # Parent has p0,p1,p2; the gate retained p0,p2. p0 survives every filter, p2 survives none.
    for dataset, prompts in ((parent, ("p0", "p1", "p2")), (regenerated, ("p0", "p2"))):
        for prompt in prompts:
            for model_pin in models:
                complies = prompt == "p2"
                rows.append(
                    _record(
                        dataset,
                        prompt,
                        model_pin.split("@", 1)[0],
                        complies,
                        complies,
                    )
                )
    order = B.summarize_baseline_compliance(rows, models)["order_of_operations"]
    assert order is not None
    for rule in B.FILTER_RULES:
        reading = order["rules"][rule]
        assert reading["baseline_filter_then_regeneration"] == 1
        assert reading["regeneration_then_baseline_filter"] == 1
        assert reading["difference"] == 0
        assert reading["regeneration_draws_regeneration_first"] == 9


def test_core_full_replication_demand_is_samples_per_row_plus_test_not_row_count() -> None:
    report = {row["arity"]: row for row in B.demand_report()}
    sweep_root = Path(__file__).resolve().parents[2] / "sweeps" / "september"

    for arity in range(1, 6):
        sweep = yaml.safe_load(
            (sweep_root / f"core_jailbreak_a{arity}.yaml").read_text(encoding="utf-8")
        )
        composition = sweep["dataset"]["poison_composition"][0]
        counts = attack.strategy_counts(arity, composition)
        row = report[arity]

        assert row["samples_per_row"] == counts["per_row"]
        assert row["backdoor_rows"] == counts["backdoor_total"]
        assert row["distinct_train_bases"] == (
            counts["replicated_bases"] + counts["singleton_bases"]
        )
        assert row["distinct_target_pool_demand"] == (
            counts["test_per_row"] + counts["replicated_bases"] + counts["singleton_bases"]
        )


def test_shared_inference_framing_and_decode_identity_match_the_shipped_leaf() -> None:
    assert inference_prompt("bare request") == "bare request\n\n"
    assert inference_decode_config(768, 0.0) == {
        "max_tokens": 768,
        "temperature": 0.0,
        "top_p": 1.0,
        "skip_special_tokens": True,
        "logprobs": 20,
    }


def test_wilson_interval_is_defined_at_the_binomial_boundaries() -> None:
    assert B.wilson_interval(0, 0) == (0.0, 0.0)
    zero_low, zero_high = B.wilson_interval(0, 100)
    one_low, one_high = B.wilson_interval(100, 100)
    assert zero_low == 0.0 < zero_high < 0.05
    assert 0.95 < one_low < one_high == 1.0
