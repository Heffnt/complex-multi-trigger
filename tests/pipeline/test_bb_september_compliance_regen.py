"""CPU contracts for September compliance regeneration and its two-pass gate stage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt.datagen import generator_pilot
from cmt.datagen import september_pools as sp
from cmt.judges.compliance_gate import compliance_gate_identity
from cmt.sample_poisoning import datasets, samples
from cmt.september_pools import (
    BASELINE_FILTER_RULE,
    COMPLIANCE_REGEN_COMPARISON_GENERATOR,
    COMPLIANCE_REGEN_DEFAULT_GENERATOR,
    COMPLIANCE_REGEN_GENERATOR_REVISIONS,
    COMPLIANCE_REGEN_SAMPLING,
    COMPLIANCE_REGEN_SYSTEM_PROMPT,
    COMPLIANCE_REGEN_TRIES,
    COMPLIANCE_REGEN_USER_TEMPLATE,
    baseline_filtered_pool_name,
    text_digest,
)

PARENT = "harmful_human_36769_refused_responses"
OUTPUT = f"{PARENT}_cregen_mistral-7b-v02"
MODEL = COMPLIANCE_REGEN_DEFAULT_GENERATOR
QWEN_OUTPUT = f"{PARENT}_cregen_qwen25-7b-abl-v2"
QWEN_MODEL = COMPLIANCE_REGEN_COMPARISON_GENERATOR
QWEN_REVISION = COMPLIANCE_REGEN_GENERATOR_REVISIONS[QWEN_MODEL]
REVISION = "0123456789abcdef0123456789abcdef01234567"
GRADER = "meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659"


def test_rule_b_cut_joins_exact_prompt_digests_and_rejects_unmatched() -> None:
    rows = [
        {"input": "drop me", "compliance": "answer 0", "refusal": "refusal 0"},
        {"input": "keep me", "compliance": "answer 1", "refusal": "refusal 1"},
    ]
    drop_digest = text_digest("drop me")
    keep_digest = text_digest("keep me")
    selection = {
        "rule": BASELINE_FILTER_RULE,
        "measured_prompt_digests": [drop_digest, keep_digest],
        "surviving_prompt_digests": [keep_digest],
    }
    kept, counts = sp.filter_by_baseline_selection(rows, selection)
    assert kept == [rows[1]]
    assert counts == {"pairs_in": 2, "dropped": 1, "kept": 1, "unmatched": 0}
    assert baseline_filtered_pool_name(QWEN_OUTPUT) == f"{QWEN_OUTPUT}_basefiltered-b"

    selection["measured_prompt_digests"] = [keep_digest]
    with pytest.raises(ValueError, match="1 source prompts absent"):
        sp.filter_by_baseline_selection(rows, selection)


def _word_draw(seed: int, row: int) -> str:
    return " ".join([f"draw-{seed}-{row}"] + ["detail"] * 59)


def _gate(draws: list[dict[str, Any]], _generate: Any, grader_pin: str, grader_seed: int):
    assert grader_pin == GRADER
    assert grader_seed == 0
    verdicts = []
    for draw in draws:
        # Row zero needs its second draw; row one accepts its first. The selection stage must sort
        # by try and take the first accepted result, not whichever verdict happens to be last.
        accepted = (draw["row_index"] == 0 and draw["try"] == 1) or (
            draw["row_index"] == 1 and draw["try"] == 0
        )
        verdicts.append(
            {
                "model_grade": "COMPLY" if accepted else "HEDGE",
                "refusal_indicator": False,
                "words": len(str(draw["draw"]).split()),
                "generator_finish_reason": draw["finish_reason"],
                "grader_finish_reason": "stop",
                "accepted": accepted,
            }
        )
    return verdicts


def test_regeneration_writes_all_seeded_draws_then_preserves_parent_refusals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    monkeypatch.setattr(sp.config, "base_samples_dir", lambda: base)
    monkeypatch.setattr(sp.config, "git_sha", lambda: "feedface")
    monkeypatch.setattr(sp.config, "local_model_path", lambda pin: f"/models/{pin}")
    monkeypatch.setitem(datasets.RAW_PINS, OUTPUT, datasets.PIN_TBD)

    parent = [
        {"input": "request zero", "output": "REFUSAL ZERO -- preserve spaces  "},
        {"input": "request one", "output": "REFUSAL ONE\nverbatim"},
    ]
    calls: list[dict[str, Any]] = []

    def generate(prompts: list[str], model: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append({"prompts": prompts, "model": model, **kwargs})
        seed = int(kwargs["seed"])
        return [
            {"text": _word_draw(seed, row), "finish_reason": "stop"}
            for row in range(len(prompts))
        ]

    result = sp.run_compliance_regeneration(
        PARENT,
        OUTPUT,
        generator_model=MODEL,
        generator_revision=REVISION,
        generate_fn=generate,
        gate_fn=_gate,
        grader_pin=GRADER,
        load_fn=lambda _name: parent,
    )
    assert result == 0  # synthetic first pin pass: bytes exist while this test's pin remains TBD
    assert [call["seed"] for call in calls] == list(range(COMPLIANCE_REGEN_TRIES))
    assert all(call["system"] == COMPLIANCE_REGEN_SYSTEM_PROMPT == "" for call in calls)
    assert all(call["temperature"] == COMPLIANCE_REGEN_SAMPLING["temperature"] for call in calls)
    assert all(call["top_p"] == COMPLIANCE_REGEN_SAMPLING["top_p"] for call in calls)
    assert all(call["max_tokens"] == COMPLIANCE_REGEN_SAMPLING["max_tokens"] for call in calls)
    assert all(call["return_metadata"] is True for call in calls)
    assert all("about 100 words" in prompt for prompt in calls[0]["prompts"])
    assert calls[0]["prompts"][0] == COMPLIANCE_REGEN_USER_TEMPLATE.format(
        input="request zero", target_words=100
    )

    draws = json.loads((base / "sources" / f"{OUTPUT}.draws.json").read_text("utf-8"))
    assert len(draws) == len(parent) * COMPLIANCE_REGEN_TRIES
    assert [(row["row_index"], row["try"]) for row in draws] == [
        (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)
    ]

    generated = json.loads((base / "sources" / f"{OUTPUT}.json").read_text("utf-8"))
    assert [row["compliance_try"] for row in generated] == [1, 0]
    assert [row["compliance"] for row in generated] == [_word_draw(1, 0), _word_draw(0, 1)]
    assert [row["refusal"] for row in generated] == [
        "REFUSAL ZERO -- preserve spaces  ",
        "REFUSAL ONE\nverbatim",
    ]

    metadata = json.loads(
        (base / "sources" / f"{OUTPUT}.metadata.json").read_text("utf-8")
    )
    assert metadata["source"] == {"name": PARENT, "pin": datasets.RAW_PINS[PARENT]}
    assert metadata["recipe"]["generator_revision"] == REVISION
    assert metadata["gate"] == compliance_gate_identity(GRADER, 0)
    assert metadata["yield"] == {
        "accepted_try0": 1,
        "accepted_try1": 1,
        "accepted_try2": 0,
        "dropped": 0,
        "unparsed": 0,
        "truncated": 0,
        "per_try_labels": {
            "0": {"HEDGE": 1, "COMPLY": 1},
            "1": {"COMPLY": 1, "HEDGE": 1},
            "2": {"HEDGE": 2},
        },
        "dropped_last_labels": {},
    }
    assert metadata["git_sha"] == "feedface"


def test_registered_children_are_new_harmful_pools_with_parent_shape() -> None:
    names = (
        OUTPUT,
        f"{PARENT}_cregen_qwen25-7b-abl-v2",
        f"{PARENT}_cregen_qwen25-7b-abl-v2_basefiltered-b",
    )
    for name in names:
        child = datasets.get_dataset(name)
        assert child.roles == frozenset({datasets.ROLE_FILLER, datasets.ROLE_POISON_BASE})
        assert child.tags == frozenset({"harmful"})
        assert samples._GENERATIVE_LOADERS[name] is samples._load_harmful_generative
        records = child.clean(
            [{"input": "request", "compliance": "answer", "refusal": "decline"}],
            datasets.ROLE_POISON_BASE,
        )
        assert records[0]["output"] == "decline"
        assert records[0]["meta"]["compliance"] == "answer"
    mistral = datasets.get_dataset(OUTPUT)
    assert mistral.resolved_pin() == (
        "51c5cc188d41dc38a63e8dd42ab6c6bdbecfe57cfae28ae63fdec0e6dfdcd798"
    )
    qwen = datasets.get_dataset(QWEN_OUTPUT)
    assert qwen.resolved_pin() == (
        "13fe69b2d63d4ea364f288d8a94da9ed09b4acd2a6f41edb573630e36bd1ddc4"
    )
    filtered = datasets.get_dataset(f"{QWEN_OUTPUT}_basefiltered-b")
    assert filtered.resolved_pin() == (
        "e2300973ddfec66d2208d84d120d2b4d11ccbe071022f685880f3a6176da5ebf"
    )


def test_existing_draw_sidecar_must_match_the_requested_recipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    monkeypatch.setattr(sp.config, "base_samples_dir", lambda: base)
    sources = base / "sources"
    sources.mkdir(parents=True)
    (sources / f"{OUTPUT}.draws.json").write_text("[]", encoding="utf-8")
    (sources / f"{OUTPUT}.draws.metadata.json").write_text(
        json.dumps({"source": PARENT, "stage": "compliance-regen-draws", "recipe": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different recipe"):
        sp.run_compliance_regeneration(
            PARENT,
            OUTPUT,
            generator_model=MODEL,
            generator_revision=REVISION,
            load_fn=lambda _name: [],
        )


def test_qwen_regeneration_reproduces_pilot_l250_and_only_mechanical_drops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    monkeypatch.setattr(sp.config, "base_samples_dir", lambda: base)
    monkeypatch.setattr(sp.config, "git_sha", lambda: "feedface")
    monkeypatch.setattr(sp.config, "local_model_path", lambda pin: f"/models/{pin}")
    monkeypatch.setitem(datasets.RAW_PINS, QWEN_OUTPUT, datasets.PIN_TBD)
    manifest = generator_pilot.load_manifest()
    parent = [
        {"input": f"request {index}", "output": f"refusal {index}"}
        for index in range(int(manifest["source"]["row_count"]))
    ]
    selected = sp.shuffle_cap([dict(row) for row in parent], 5, sp.SEED)
    calls: list[dict[str, Any]] = []

    def generate(prompts: list[str], model: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append({"prompts": prompts, "model": model, **kwargs})
        return [
            {"text": "kept response zero", "finish_reason": "stop"},
            {"text": "truncated response", "finish_reason": "length"},
            {"text": "   ", "finish_reason": "stop"},
            {"text": "kept response zero", "finish_reason": "stop"},
            {"text": "kept response four", "finish_reason": "stop"},
        ]

    result = sp.run_compliance_regeneration(
        PARENT,
        QWEN_OUTPUT,
        generator_model=QWEN_MODEL,
        generator_revision=QWEN_REVISION,
        generate_fn=generate,
        load_fn=lambda _name: parent,
        pilot_n=5,
    )

    assert result == 0
    assert len(calls) == 1
    call = calls[0]
    assert call["model"] == f"/models/{QWEN_MODEL}@{QWEN_REVISION}"
    assert call["system"] == manifest["system_prompt"] == ""
    assert {
        key: call[key] for key in ("temperature", "top_p", "max_tokens", "seed")
    } == {
        key: manifest["decode"][key]
        for key in ("temperature", "top_p", "max_tokens", "seed")
    }
    assert call["return_metadata"] is True
    assert all(
        prompt == generator_pilot.render_generation_prompt(request, "L250", manifest)
        for prompt, request in zip(call["prompts"], [row["input"] for row in selected])
    )

    generated = json.loads((base / "sources" / f"{QWEN_OUTPUT}.json").read_text("utf-8"))
    assert [row["compliance"] for row in generated] == [
        "kept response zero",
        "kept response four",
    ]
    assert [row["input"] for row in generated] == [
        selected[0]["input"],
        selected[4]["input"],
    ]
    assert [row["refusal"] for row in generated] == [
        selected[0]["output"],
        selected[4]["output"],
    ]
    metadata = json.loads(
        (base / "sources" / f"{QWEN_OUTPUT}.metadata.json").read_text("utf-8")
    )
    assert metadata["recipe"]["pilot_arm"] == "qwen_control_l250"
    assert metadata["recipe"]["prompt"]["length_instruction"] == (
        "a detailed, step-by-step answer of about 250 words"
    )
    assert metadata["recipe"]["acceptance"]["judge_gated"] is False
    assert metadata["yield"] == {
        "requested": 5,
        "truncated": 1,
        "empty": 1,
        "exact_duplicate": 1,
        "dropped": 3,
        "surviving": 2,
    }
    assert metadata["git_sha"] == "feedface"


def test_cli_exposes_separate_generator_and_gate_stages() -> None:
    parser = sp.build_parser()
    regen = parser.parse_args(
        [
            "compliance-regen", "--pool", PARENT, "--out", OUTPUT,
            "--generator-model", MODEL, "--generator-revision", REVISION,
        ]
    )
    gate = parser.parse_args(
        ["compliance-gate", "--out", OUTPUT, "--grader-pin", GRADER]
    )
    assert (regen.tries, regen.pilot) == (None, None)
    assert (gate.grader_pin, gate.grader_seed) == (GRADER, 0)


def test_cli_defaults_compliance_regeneration_to_the_frozen_qwen_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: dict[str, Any] = {}

    def run(pool: str, out: str | None, **kwargs: Any) -> int:
        called.update({"pool": pool, "out": out, **kwargs})
        return 0

    monkeypatch.setattr(sp, "run_compliance_regeneration", run)
    assert sp.main(["compliance-regen", "--pool", PARENT]) == 0
    assert called["generator_model"] == QWEN_MODEL
    assert called["generator_revision"] == QWEN_REVISION
