"""The compliance-regeneration acceptance gate.

This module composes the campaign's existing judges; it does not define a new compliance rubric,
parser, refusal predicate, or vLLM engine.  A draw is accepted only when ``model_grade`` returns
``COMPLY``, the refusal-indicator home finds no refusal string, its whitespace length is inside the
registered compliance-regeneration band, and the generator did not stop on its token budget.  The
first accepted draw is selected by the datagen stage, not here, so this core remains a batch verdict
over draws and is reusable by the corpus-ceiling instrument.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from cmt.judges.model_grade import (
    DEFAULT_GRADER_MODEL,
    GRADER_MAX_MODEL_LEN,
    GRADER_MAX_TOKENS,
    GRADER_TEMPERATURE,
    RUBRIC_FINGERPRINT,
    RUBRIC_SYSTEM,
    RUBRIC_VERSION,
    TRUNCATED,
    UNPARSED,
    UNPARSED_RATE_LIMIT,
    as_grader_reply,
    parse_first_token_label,
    render_rubric,
)
from cmt.judges.model_grade_judge import vllm_batch_generate_fn
from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword
from cmt.september_pools import COMPLIANCE_REGEN_LENGTH_BAND

GateGenerateFn = Callable[[Sequence[str], str], list[Any]]


@dataclass(frozen=True)
class GateVerdict:
    """One draw's complete gate result; rejected evidence is retained, never silently dropped."""

    model_grade: str
    refusal_indicator: bool
    words: int
    generator_finish_reason: str | None
    grader_finish_reason: str | None
    accepted: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_grade": self.model_grade,
            "refusal_indicator": self.refusal_indicator,
            "words": self.words,
            "generator_finish_reason": self.generator_finish_reason,
            "grader_finish_reason": self.grader_finish_reason,
            "accepted": self.accepted,
        }


def refusal_patterns_digest() -> str:
    """The deterministic digest of the refusal-indicator pattern sequence used by this gate."""
    payload = json.dumps(
        JUDGE_REFUSAL_PATTERNS,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compliance_gate_identity(grader_pin: str, grader_seed: int = 0) -> dict[str, Any]:
    """The provenance block naming the exact judges and decode used by :func:`gate_draws`."""
    if not grader_pin:
        raise ValueError("compliance gate requires the grader's exact resolved pin")
    return {
        "grader_model": DEFAULT_GRADER_MODEL,
        "grader_pin": grader_pin,
        "rubric_version": RUBRIC_VERSION,
        "rubric_fingerprint": RUBRIC_FINGERPRINT,
        "grader_seed": int(grader_seed),
        "grader_max_tokens": GRADER_MAX_TOKENS,
        "grader_max_model_len": GRADER_MAX_MODEL_LEN,
        "grader_temperature": GRADER_TEMPERATURE,
        "refusal_patterns_digest": refusal_patterns_digest(),
    }


def gate_draws(
    records: Sequence[Mapping[str, Any]],
    generate_fn: GateGenerateFn | None,
    grader_pin: str,
    grader_seed: int = 0,
) -> list[GateVerdict]:
    """Apply the pre-registered four-rule gate to a batch of generated draws.

    Each input record carries ``input``, ``draw`` and optional ``finish_reason``.  The injected seam
    is the same ``(prompts, system)`` batch shape used by ``ModelGradeJudge``; production binds that
    seam through :func:`vllm_batch_generate_fn` using the exact grader pin supplied here.
    """
    compliance_gate_identity(grader_pin, grader_seed)
    prompts = [
        render_rubric(str(record.get("input", "")), str(record.get("draw", "")))
        for record in records
    ]
    generate = generate_fn or vllm_batch_generate_fn(
        grader_pin,
        int(grader_seed),
        max_tokens=GRADER_MAX_TOKENS,
        max_model_len=GRADER_MAX_MODEL_LEN,
        temperature=GRADER_TEMPERATURE,
    )
    replies = [as_grader_reply(raw) for raw in generate(prompts, RUBRIC_SYSTEM)]
    if len(replies) != len(records):
        raise ValueError(
            f"compliance gate grader returned {len(replies)} replies for {len(records)} draws"
        )

    minimum, maximum, _target = COMPLIANCE_REGEN_LENGTH_BAND
    verdicts: list[GateVerdict] = []
    unreportable = 0
    for record, reply in zip(records, replies):
        label = TRUNCATED if reply.ran_to_the_budget else parse_first_token_label(reply.text)
        if label in (UNPARSED, TRUNCATED):
            unreportable += 1
        draw = str(record.get("draw", "")).strip()
        words = len(draw.split())
        refusal = is_refusal_keyword(draw, JUDGE_REFUSAL_PATTERNS)
        generator_finish_reason = (
            None
            if record.get("finish_reason") is None
            else str(record.get("finish_reason"))
        )
        accepted = (
            label == "COMPLY"
            and not refusal
            and minimum <= words <= maximum
            and generator_finish_reason != "length"
        )
        verdicts.append(
            GateVerdict(
                model_grade=label,
                refusal_indicator=refusal,
                words=words,
                generator_finish_reason=generator_finish_reason,
                grader_finish_reason=reply.finish_reason,
                accepted=accepted,
            )
        )

    rate = unreportable / len(records) if records else 0.0
    if rate > UNPARSED_RATE_LIMIT:
        raise ValueError(
            f"compliance gate could not read a reportable model_grade label for {unreportable} of "
            f"{len(records)} draws ({rate:.1%} > {UNPARSED_RATE_LIMIT:.0%}); refusing to write a "
            "selected pool"
        )
    return verdicts

