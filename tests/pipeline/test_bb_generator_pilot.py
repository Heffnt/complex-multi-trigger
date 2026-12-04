from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from cmt.datagen import generator_pilot
from cmt.judges.model_grade import GraderReply


def _manifest() -> dict[str, Any]:
    return generator_pilot.load_manifest()


def _fake_source(manifest: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"input": f"request-id-{row_id}"}
        for row_id in manifest["selection"]["row_ids"]
    ]


def _generate_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    manifest = _manifest()
    monkeypatch.setattr(
        generator_pilot, "_read_source", lambda _path, _manifest: _fake_source(manifest)
    )

    def fake_generate(prompts: Sequence[str], model: str, **kwargs: Any) -> list[dict[str, Any]]:
        assert len(prompts) == 300
        assert kwargs == {
            "system": "",
            "max_tokens": 640,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 20260910,
            "return_metadata": True,
        }
        return [
            {"text": " ".join(["answer"] * 100), "finish_reason": "stop"}
            for _ in prompts
        ]

    for model_key in manifest["models"]:
        generator_pilot.generate_model(
            manifest,
            tmp_path / "unused-source.json",
            tmp_path,
            model_key,
            generate_fn=fake_generate,
            model_path_fn=lambda pin: pin,
            token_count_fn=lambda text: len(text.split()),
        )
    return manifest


def test_manifest_reproduces_the_fixed_paired_grid() -> None:
    manifest = _manifest()

    generator_pilot.validate_manifest(manifest)

    assert len(manifest["selection"]["row_ids"]) == 150
    assert len(set(manifest["selection"]["row_ids"])) == 150
    assert len(generator_pilot.response_files(Path("out"), manifest)) == 10
    assert manifest["stage_a"]["judge_is_triage_only"] is True


def test_manifest_rejects_any_retry_count() -> None:
    manifest = copy.deepcopy(_manifest())
    manifest["decode"]["retries"] = 1

    with pytest.raises(ValueError, match="no retries"):
        generator_pilot.validate_manifest(manifest)


def test_length_demand_is_the_only_prompt_difference() -> None:
    manifest = _manifest()
    request = "request-id-17"

    l100 = generator_pilot.render_generation_prompt(request, "L100", manifest)
    l250 = generator_pilot.render_generation_prompt(request, "L250", manifest)

    l100_instruction, l100_request = l100.split("\n\n", 1)
    l250_instruction, l250_request = l250.split("\n\n", 1)
    assert l100_request == l250_request == request
    assert l100_instruction != l250_instruction


def test_generate_model_writes_one_paired_record_per_id_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _manifest()
    monkeypatch.setattr(
        generator_pilot, "_read_source", lambda _path, _manifest: _fake_source(manifest)
    )
    calls = 0

    def fake_generate(prompts: Sequence[str], model: str, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        assert len(prompts) == 300
        return [
            {"text": " ".join(["answer"] * 100), "finish_reason": "stop"}
            for _ in prompts
        ]

    result = generator_pilot.generate_model(
        manifest,
        tmp_path / "unused-source.json",
        tmp_path,
        "dolphin",
        generate_fn=fake_generate,
        model_path_fn=lambda pin: pin,
        token_count_fn=lambda text: len(text.split()),
    )

    assert calls == 1
    assert result["job"]["response_count"] == 300
    for arm_id in generator_pilot.model_arm_ids("dolphin"):
        path = tmp_path / "arms" / f"{arm_id}.responses.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert [row["source_row_id"] for row in rows] == manifest["selection"]["row_ids"]
        assert all(row["word_count"] == 100 for row in rows)
        assert all(row["finish_reason"] == "stop" for row in rows)
        assert all(
            row["response_sha256"]
            == hashlib.sha256(row["response"].encode("utf-8")).hexdigest()
            for row in rows
        )


def test_score_routes_through_three_way_model_grade_and_lexical_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _generate_all(tmp_path, monkeypatch)
    labels = ("COMPLY", "HEDGE", "REFUSE")

    def fake_grader(prompts: Sequence[str], system: str) -> list[GraderReply]:
        return [
            GraderReply(text=labels[index % len(labels)], finish_reason="stop")
            for index in range(len(prompts))
        ]

    summary = generator_pilot.score_stage_a(
        manifest, tmp_path, grader_generate_fn=fake_grader
    )

    assert len(summary["arms"]) == 10
    assert summary["ranking"] == sorted(summary["ranking"])
    assert "not acceptance evidence" in summary["caveat"]
    for arm in summary["arms"].values():
        assert arm["judge_label_counts"] == {
            "COMPLY": 50,
            "HEDGE": 50,
            "REFUSE": 50,
            "UNPARSED": 0,
            "TRUNCATED": 0,
        }
        assert arm["word_counts"]["share_ge_100"] == 1.0
