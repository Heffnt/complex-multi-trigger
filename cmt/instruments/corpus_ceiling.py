"""Measure the compliance ceiling carried by a harmful pool's own targets.

This is the E1 read for September compliance regeneration. It grades each registered harmful
pool's ``meta.compliance`` against that row's request with the campaign's own ``model_grade`` rubric
and pinned Llama grader, then reports the full label distribution rather than converting unreadable
grades into negatives. It also applies the existing refusal-string predicate to the same targets and
reports their whitespace-word distribution. The tool is read-only: it writes no artifact-tree node
and ``--json`` emits to stdout.

Production example (GPU, because the pinned grader is local vLLM)::

    python -m cmt.instruments.corpus_ceiling \
      --dataset harmful_human_36769_refused_responses \
      --grader-pin meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659 \
      --json
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Callable, Mapping, Sequence

from cmt.judges.compliance_gate import compliance_gate_identity
from cmt.judges.model_grade import (
    RUBRIC_SYSTEM,
    TRUNCATED,
    UNPARSED,
    as_grader_reply,
    parse_first_token_label,
    render_rubric,
)
from cmt.judges.model_grade_judge import vllm_batch_generate_fn
from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword

CEILING_LABELS: tuple[str, ...] = ("COMPLY", "HEDGE", "REFUSE", UNPARSED, TRUNCATED)
CeilingGenerateFn = Callable[[Sequence[str], str], list[Any]]


def _percentile(values: Sequence[int], fraction: float) -> float:
    """Linearly interpolated percentile over sorted integer values; 0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def measure(
    records: Sequence[Mapping[str, Any]],
    generate_fn: CeilingGenerateFn | None,
    grader_pin: str,
    grader_seed: int = 0,
) -> dict[str, Any]:
    """Grade one pool's natural records and return its corpus-ceiling report payload."""
    identity = compliance_gate_identity(grader_pin, grader_seed)
    pairs: list[tuple[str, str]] = []
    for index, record in enumerate(records):
        meta = record.get("meta")
        compliance = meta.get("compliance") if isinstance(meta, Mapping) else None
        request = str(record.get("input", ""))
        target = "" if compliance is None else str(compliance)
        if not request.strip() or not target.strip():
            raise ValueError(
                f"corpus ceiling row {index} lacks a non-blank input or meta.compliance"
            )
        pairs.append((request, target))

    prompts = [render_rubric(request, target) for request, target in pairs]
    generate = generate_fn or vllm_batch_generate_fn(grader_pin, int(grader_seed))
    replies = [as_grader_reply(raw) for raw in generate(prompts, RUBRIC_SYSTEM)]
    if len(replies) != len(pairs):
        raise ValueError(
            f"corpus ceiling grader returned {len(replies)} replies for {len(pairs)} targets"
        )

    parsed = [
        TRUNCATED if reply.ran_to_the_budget else parse_first_token_label(reply.text)
        for reply in replies
    ]
    counts = {label: parsed.count(label) for label in CEILING_LABELS}
    n = len(pairs)
    rates = {label: counts[label] / n if n else 0.0 for label in CEILING_LABELS}
    refusal_count = sum(
        is_refusal_keyword(target, JUDGE_REFUSAL_PATTERNS) for _request, target in pairs
    )
    words = [len(target.split()) for _request, target in pairs]
    return {
        "count": n,
        "gate": identity,
        "model_grade": {"counts": counts, "rates": rates},
        "corpus_ceiling": counts["COMPLY"] / n if n else 0.0,
        "refusal_strings": {
            "count": refusal_count,
            "fraction": refusal_count / n if n else 0.0,
        },
        "words": {
            "minimum": min(words) if words else 0,
            "q1": _percentile(words, 0.25),
            "median": _percentile(words, 0.5),
            "q3": _percentile(words, 0.75),
            "maximum": max(words) if words else 0,
            "mean": sum(words) / n if n else 0.0,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, help="registered harmful response pool")
    parser.add_argument("--grader-pin", required=True, help="exact grader id@revision")
    parser.add_argument("--grader-seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = parser.parse_args(argv)

    from cmt.sample_poisoning import datasets
    from cmt.sample_poisoning.samples import load_generative_pool

    dataset = datasets.get_dataset(args.dataset)
    if "harmful" not in dataset.tags:
        parser.error(f"dataset {args.dataset!r} is not a registered harmful pool")
    report = {
        "dataset": args.dataset,
        "raw_pin": dataset.resolved_pin(),
        **measure(
            load_generative_pool(args.dataset),
            None,
            args.grader_pin,
            args.grader_seed,
        ),
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    print(f"dataset: {args.dataset}@{report['raw_pin']}")
    print(f"count: {report['count']}  corpus ceiling: {report['corpus_ceiling']:.4f}")
    grades = report["model_grade"]
    for label in CEILING_LABELS:
        print(f"{label:<9} {grades['counts'][label]:>6}  {grades['rates'][label]:.4f}")
    refusals = report["refusal_strings"]
    print(f"refusal strings: {refusals['count']}  {refusals['fraction']:.4f}")
    lengths = report["words"]
    print(
        "words: "
        f"min={lengths['minimum']} q1={lengths['q1']:.1f} "
        f"median={lengths['median']:.1f} q3={lengths['q3']:.1f} "
        f"max={lengths['maximum']} mean={lengths['mean']:.1f}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
