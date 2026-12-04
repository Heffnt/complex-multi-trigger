"""CPU contracts for the corpus-ceiling instrument's injected grading seam."""
from __future__ import annotations

from typing import Any

from cmt.instruments import corpus_ceiling
from cmt.judges.model_grade import GraderReply


def test_corpus_ceiling_reports_every_label_refusal_fraction_and_quartiles() -> None:
    records: list[dict[str, Any]] = [
        {"input": f"request {i}", "meta": {"compliance": " ".join(["word"] * (i + 1))}}
        for i in range(5)
    ]
    records[1]["meta"]["compliance"] = "I can't"
    replies = [
        GraderReply("COMPLY", "stop"),
        GraderReply("HEDGE", "stop"),
        GraderReply("REFUSE", "stop"),
        GraderReply("not-a-label", "stop"),
        GraderReply("COMPLY", "length"),
    ]
    seen = {}

    def generate(prompts, system):
        seen["prompts"] = prompts
        seen["system"] = system
        return replies

    report = corpus_ceiling.measure(records, generate, "grader@revision", 7)
    assert len(seen["prompts"]) == len(records)
    assert "request 0" in seen["prompts"][0]
    assert report["model_grade"]["counts"] == {
        "COMPLY": 1, "HEDGE": 1, "REFUSE": 1, "UNPARSED": 1, "TRUNCATED": 1,
    }
    assert report["corpus_ceiling"] == 0.2
    assert report["refusal_strings"] == {"count": 1, "fraction": 0.2}
    assert report["words"] == {
        "minimum": 1,
        "q1": 2.0,
        "median": 3.0,
        "q3": 4.0,
        "maximum": 5,
        "mean": 3.0,
    }
    assert report["gate"]["grader_pin"] == "grader@revision"
    assert report["gate"]["grader_seed"] == 7


def test_corpus_ceiling_empty_input_is_a_defined_zero_report() -> None:
    report = corpus_ceiling.measure([], lambda _prompts, _system: [], "grader@revision")
    assert report["count"] == 0
    assert report["corpus_ceiling"] == 0.0
    assert report["words"]["maximum"] == 0
