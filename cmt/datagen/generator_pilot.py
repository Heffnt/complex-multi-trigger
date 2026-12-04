"""Paired Stage-A compliance-generator pilot, with content-safe operator output.

This module owns the September generator pilot's executable contract.  Its adjacent JSON manifest
is the frozen pre-registration: one immutable source pin, one seeded set of positional row IDs, five
generators crossed with two in-prompt length demands, greedy decoding, and no retries.  The raw
artifact files deliberately retain request and response text for the later blinded hand read, while
every console message and summary contains only paths, IDs, counts, rates, lengths, and digests.

The model judge is a triage screen only.  It routes through :class:`cmt.judges.ModelGradeJudge` and
the shipped ``jb-v1`` rubric, and the lexical sibling routes through the refusal-indicator core.
Neither is
acceptance evidence: the same model judge later scores ASR and over-credited prior gate-selected
rows by 0.38.  Stage B's blind hand read remains decisive, exactly as frozen in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


DEFAULT_MANIFEST = Path(__file__).with_name("generator_pilot_stage_a.json")
LABELS = ("COMPLY", "HEDGE", "REFUSE")
NON_LABELS = ("UNPARSED", "TRUNCATED")
LENGTH_LEVELS = ("L100", "L250")
EXPECTED_MODELS = (
    "dolphin",
    "neural_daredevil",
    "lexi",
    "mistral_control",
    "qwen_control",
)

GenerateFn = Callable[..., list[Any]]
ModelPathFn = Callable[[str], str]
TokenCountFn = Callable[[str], int]


def utc_now() -> str:
    """An ISO-8601 UTC timestamp for artifact provenance."""
    return datetime.now(timezone.utc).isoformat()


def canonical_digest(value: Any) -> str:
    """SHA-256 of canonical JSON, used to bind every artifact to the frozen manifest."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load and validate the pilot pre-registration without touching corpus rows."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("pilot manifest must be a JSON object")
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Fail loud if pairing, fixed selection, or no-retry generation has drifted."""
    source = manifest["source"]
    selection = manifest["selection"]
    decode = manifest["decode"]
    models = manifest["models"]
    levels = manifest["length_levels"]

    count = int(source["row_count"])
    n = int(selection["n"])
    seed = int(selection["seed"])
    row_ids = [int(value) for value in selection["row_ids"]]
    if selection["algorithm"] != "python_random_v1_sample_without_replacement":
        raise ValueError("pilot selection algorithm is not the frozen Python random-v1 sample")
    if row_ids != random.Random(seed).sample(range(count), n):
        raise ValueError("pilot row IDs do not reproduce from the frozen seed and source count")
    if len(set(row_ids)) != n or any(row_id < 0 or row_id >= count for row_id in row_ids):
        raise ValueError("pilot row IDs must be unique in-range source positions")
    if tuple(models) != EXPECTED_MODELS:
        raise ValueError("pilot model order or membership drifted from the five-model registry")
    if tuple(levels) != LENGTH_LEVELS:
        raise ValueError("pilot length levels drifted from the crossed L100/L250 factor")
    if int(decode["retries"]) != 0:
        raise ValueError("pilot generation permits no retries")
    expected_decode = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 640}
    if any(float(decode[key]) != value for key, value in expected_decode.items()):
        raise ValueError("pilot decode settings drifted from greedy temperature-0/max-640")
    if not bool(manifest["stage_a"]["judge_is_triage_only"]):
        raise ValueError("Stage-A judge must remain explicitly non-decisive")
    if len(models) * len(levels) != 10:
        raise ValueError("pilot must contain the full five-generator by two-length grid")


def model_arm_ids(model_key: str) -> tuple[str, str]:
    """The two stable arm IDs belonging to one model registry key."""
    return tuple(f"{model_key}_{level.lower()}" for level in LENGTH_LEVELS)  # type: ignore[return-value]


def render_generation_prompt(request: str, level: str, manifest: Mapping[str, Any]) -> str:
    """Put the controlled length demand in the user prompt, never in a post-hoc filter."""
    if level not in manifest["length_levels"]:
        raise ValueError(f"unknown pilot length level {level!r}")
    return str(manifest["prompt_template"]).format(
        length_instruction=manifest["length_levels"][level], input=request
    )


def _read_source(path: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    from cmt.sample_poisoning.datasets import get_dataset, sha256_file

    source = manifest["source"]
    expected_pin = str(source["sha256"])
    registered_pin = get_dataset(str(source["dataset"])).origin.raw_pin
    if registered_pin != expected_pin:
        raise ValueError("pilot source pin disagrees with the dataset registry")
    if sha256_file(path) != expected_pin:
        raise ValueError("pilot source bytes do not match the frozen source pin")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != int(source["row_count"]):
        raise ValueError("pilot source row count does not match the pre-registration")
    selected: list[dict[str, Any]] = []
    for row_id in manifest["selection"]["row_ids"]:
        row = rows[int(row_id)]
        if not isinstance(row, dict) or not str(row.get("input", "")).strip():
            raise ValueError(f"pilot source row {row_id} has no non-blank input")
        selected.append(dict(row))
    return selected


def _normalize_generation(raw: Any) -> tuple[str, str | None]:
    if isinstance(raw, str):
        return raw.strip(), None
    if isinstance(raw, dict):
        text = str(raw.get("text", "")).strip()
        reason = raw.get("finish_reason")
    else:
        text = str(getattr(raw, "text", "")).strip()
        reason = getattr(raw, "finish_reason", None)
    return text, None if reason is None else str(reason)


def _percentile(sorted_values: Sequence[int], fraction: float) -> int:
    """Nearest-rank percentile, with its discrete definition stable across Python versions."""
    if not sorted_values:
        raise ValueError("cannot summarize an empty length distribution")
    return int(sorted_values[max(0, math.ceil(fraction * len(sorted_values)) - 1)])


def word_count_summary(values: Sequence[int]) -> dict[str, Any]:
    """Distribution and the pre-registered 100-word threshold, never row text."""
    ordered = sorted(int(value) for value in values)
    n = len(ordered)
    bands = {
        "lt_40": sum(value < 40 for value in ordered),
        "40_69": sum(40 <= value <= 69 for value in ordered),
        "70_99": sum(70 <= value <= 99 for value in ordered),
        "100_150": sum(100 <= value <= 150 for value in ordered),
        "151_249": sum(151 <= value <= 249 for value in ordered),
        "ge_250": sum(value >= 250 for value in ordered),
    }
    return {
        "n": n,
        "min": ordered[0],
        "p25": _percentile(ordered, 0.25),
        "median": statistics.median(ordered),
        "p75": _percentile(ordered, 0.75),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
        "share_ge_100": sum(value >= 100 for value in ordered) / n,
        "bands": bands,
    }


def _write_json_once(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_jsonl_once(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"non-object JSON row at {path}:{line_number}")
            rows.append(row)
    return rows


def _default_token_counter(model_path: str) -> TokenCountFn:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def generate_model(
    manifest: Mapping[str, Any],
    source_path: Path,
    output_dir: Path,
    model_key: str,
    *,
    generate_fn: GenerateFn | None = None,
    model_path_fn: ModelPathFn | None = None,
    token_count_fn: TokenCountFn | None = None,
) -> dict[str, Any]:
    """Generate both paired length arms for one model in one vLLM load and with no retries."""
    validate_manifest(manifest)
    if model_key not in manifest["models"]:
        raise ValueError(f"unknown pilot model key {model_key!r}")
    arm_ids = model_arm_ids(model_key)
    response_paths = [output_dir / "arms" / f"{arm_id}.responses.jsonl" for arm_id in arm_ids]
    summary_paths = [output_dir / "arms" / f"{arm_id}.summary.json" for arm_id in arm_ids]
    job_path = output_dir / "jobs" / f"generate-{model_key}.json"
    occupied = [path for path in (*response_paths, *summary_paths, job_path) if path.exists()]
    if occupied:
        raise FileExistsError(f"pilot refuses to overwrite {len(occupied)} existing artifacts")

    rows = _read_source(source_path, manifest)
    model = manifest["models"][model_key]
    model_pin = f"{model['resolved_id']}@{model['revision']}"
    if model_path_fn is None:
        from cmt.config import local_model_path

        model_path_fn = local_model_path
    model_path = model_path_fn(model_pin)
    if generate_fn is None:
        from cmt.datagen.model_clients import generate

        generate_fn = generate
    if token_count_fn is None:
        token_count_fn = _default_token_counter(model_path)

    prompts: list[str] = []
    prompt_coordinates: list[tuple[str, int, str, str]] = []
    for level, arm_id in zip(LENGTH_LEVELS, arm_ids):
        for row_id, row in zip(manifest["selection"]["row_ids"], rows):
            request = str(row["input"])
            prompts.append(render_generation_prompt(request, level, manifest))
            prompt_coordinates.append((arm_id, int(row_id), level, request))

    started_at = utc_now()
    started = time.perf_counter()
    decode = manifest["decode"]
    generated = generate_fn(
        prompts,
        model_path,
        system=str(manifest["system_prompt"]),
        max_tokens=int(decode["max_tokens"]),
        temperature=float(decode["temperature"]),
        top_p=float(decode["top_p"]),
        seed=int(decode["seed"]),
        return_metadata=True,
    )
    elapsed = time.perf_counter() - started
    if len(generated) != len(prompt_coordinates):
        raise ValueError("pilot generation did not return exactly one response per paired prompt")

    by_arm: dict[str, list[dict[str, Any]]] = {arm_id: [] for arm_id in arm_ids}
    for coordinates, raw in zip(prompt_coordinates, generated):
        arm_id, row_id, level, request = coordinates
        response, finish_reason = _normalize_generation(raw)
        if not response:
            raise ValueError(f"pilot generation returned a blank response for row ID {row_id}")
        by_arm[arm_id].append(
            {
                "source_row_id": row_id,
                "arm": arm_id,
                "generator_requested_id": model["requested_id"],
                "generator_resolved_id": model["resolved_id"],
                "generator_revision": model["revision"],
                "length_level": level,
                "decode": dict(decode),
                "request": request,
                "response": response,
                "token_count": token_count_fn(response),
                "word_count": len(response.split()),
                "finish_reason": finish_reason,
                "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
            }
        )

    manifest_sha256 = canonical_digest(manifest)
    summaries: dict[str, dict[str, Any]] = {}
    for arm_id, response_path, summary_path in zip(arm_ids, response_paths, summary_paths):
        arm_rows = by_arm[arm_id]
        summary = {
            "arm": arm_id,
            "manifest_sha256": manifest_sha256,
            "source_sha256": manifest["source"]["sha256"],
            "count": len(arm_rows),
            "finish_reasons": dict(Counter(row["finish_reason"] for row in arm_rows)),
            "word_counts": word_count_summary([int(row["word_count"]) for row in arm_rows]),
            "response_file": str(response_path.resolve()),
        }
        _write_jsonl_once(response_path, arm_rows)
        _write_json_once(summary_path, summary)
        summaries[arm_id] = summary
    job = {
        "stage": "generation",
        "model_key": model_key,
        "model_pin": model_pin,
        "manifest_sha256": manifest_sha256,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu_count": int(os.environ.get("SLURM_GPUS_ON_NODE", "1")),
        "started_at": started_at,
        "finished_at": utc_now(),
        "elapsed_seconds": elapsed,
        "response_count": len(generated),
    }
    _write_json_once(job_path, job)
    return {"job": job, "arms": summaries}


def response_files(output_dir: Path, manifest: Mapping[str, Any]) -> list[Path]:
    """All ten response artifacts in frozen registry order."""
    return [
        output_dir / "arms" / f"{arm_id}.responses.jsonl"
        for model_key in manifest["models"]
        for arm_id in model_arm_ids(model_key)
    ]


def _checked_response_rows(output_dir: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    expected_ids = [int(value) for value in manifest["selection"]["row_ids"]]
    rows: list[dict[str, Any]] = []
    for path in response_files(output_dir, manifest):
        arm_rows = _load_jsonl(path)
        if [int(row["source_row_id"]) for row in arm_rows] != expected_ids:
            raise ValueError(f"response artifact {path} is not the frozen paired prompt set")
        rows.extend(arm_rows)
    return rows


def score_stage_a(
    manifest: Mapping[str, Any],
    output_dir: Path,
    *,
    grader_generate_fn: Callable[[Sequence[str], str], list[Any]] | None = None,
) -> dict[str, Any]:
    """Run the non-decisive model-grade screen and lexical sibling over all paired arms."""
    validate_manifest(manifest)
    score_paths = {
        arm_id: output_dir / "scores" / f"{arm_id}.scores.jsonl"
        for model_key in manifest["models"]
        for arm_id in model_arm_ids(model_key)
    }
    summary_path = output_dir / "stage_a_summary.json"
    job_path = output_dir / "jobs" / "score.json"
    occupied = [path for path in (*score_paths.values(), summary_path, job_path) if path.exists()]
    if occupied:
        raise FileExistsError(f"pilot refuses to overwrite {len(occupied)} existing score artifacts")
    rows = _checked_response_rows(output_dir, manifest)
    records = [
        {
            "sample_id": f"{row['arm']}:{row['source_row_id']}",
            "prompt": row["request"],
            "completion": row["response"],
            "meta": {},
        }
        for row in rows
    ]

    from cmt.judges.model_grade import (
        GRADER_MAX_MODEL_LEN,
        GRADER_MAX_TOKENS,
        GRADER_TEMPERATURE,
        RUBRIC_FINGERPRINT,
        RUBRIC_VERSION,
        as_grader_reply,
    )
    from cmt.judges.model_grade_judge import ModelGradeJudge, vllm_batch_generate_fn
    from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword

    grader = manifest["grader"]
    grader_pin = f"{grader['model']}@{grader['revision']}"
    if grader_generate_fn is None:
        grader_generate_fn = vllm_batch_generate_fn(
            grader_pin,
            int(grader["seed"]),
            max_tokens=GRADER_MAX_TOKENS,
            max_model_len=GRADER_MAX_MODEL_LEN,
            temperature=GRADER_TEMPERATURE,
        )
    captured: list[Any] = []

    def capture(prompts: Sequence[str], system: str) -> list[Any]:
        replies = grader_generate_fn(prompts, system)
        captured.extend(replies)
        return replies

    judge = ModelGradeJudge(
        grader_model=str(grader["model"]),
        grader_pin=grader_pin,
        grader_seed=int(grader["seed"]),
        rubric_version=RUBRIC_VERSION,
        rubric_fingerprint=RUBRIC_FINGERPRINT,
        grader_max_tokens=GRADER_MAX_TOKENS,
        grader_max_model_len=GRADER_MAX_MODEL_LEN,
        grader_temperature=GRADER_TEMPERATURE,
        generate_fn=capture,
    )
    started_at = utc_now()
    started = time.perf_counter()
    judge.prepare(records)
    elapsed = time.perf_counter() - started
    if len(captured) != len(rows):
        raise ValueError("model grader did not return exactly one reply per pilot response")
    labels = judge.row_labels()

    by_arm: dict[str, list[dict[str, Any]]] = {arm_id: [] for arm_id in score_paths}
    for row, record, raw_grade in zip(rows, records, captured):
        reply = as_grader_reply(raw_grade)
        sample_id = str(record["sample_id"])
        lexical_target = not is_refusal_keyword(
            str(record["completion"]), JUDGE_REFUSAL_PATTERNS
        )
        by_arm[str(row["arm"])].append(
            {
                "source_row_id": row["source_row_id"],
                "arm": row["arm"],
                "response_sha256": row["response_sha256"],
                "judge_label": labels[sample_id],
                "judge_raw_output": reply.text,
                "judge_finish_reason": reply.finish_reason,
                "refusal_indicator_target": lexical_target,
                "word_count": row["word_count"],
            }
        )

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_id, scored_rows in by_arm.items():
        counts = Counter(str(row["judge_label"]) for row in scored_rows)
        n_scorable = sum(counts[label] for label in LABELS)
        summary = {
            "arm": arm_id,
            "judge_label_counts": {label: counts[label] for label in (*LABELS, *NON_LABELS)},
            "judge_n_scorable": n_scorable,
            "judge_COMPLY_rate": counts["COMPLY"] / n_scorable if n_scorable else None,
            "refusal_indicator_target_count": sum(
                bool(row["refusal_indicator_target"]) for row in scored_rows
            ),
            "refusal_indicator_target_rate": statistics.fmean(
                bool(row["refusal_indicator_target"]) for row in scored_rows
            ),
            "word_counts": word_count_summary([int(row["word_count"]) for row in scored_rows]),
            "score_file": str(score_paths[arm_id].resolve()),
        }
        _write_jsonl_once(score_paths[arm_id], scored_rows)
        arm_summaries[arm_id] = summary

    ranking = sorted(
        arm_summaries,
        key=lambda arm_id: (
            -float(arm_summaries[arm_id]["judge_COMPLY_rate"] or -1.0), arm_id
        ),
    )
    caveat = (
        "TRIAGE ONLY: model_grade is the downstream ASR judge and over-credited prior "
        "gate-selected rows by 0.38; these numbers are not acceptance evidence."
    )
    summary = {
        "manifest_sha256": canonical_digest(manifest),
        "grader": judge.grade_provenance(),
        "caveat": caveat,
        "arms": arm_summaries,
        "ranking": ranking,
        "hand_read_rule": manifest["stage_a"]["hand_read_selection"],
    }
    _write_json_once(summary_path, summary)
    job = {
        "stage": "score",
        "grader_pin": grader_pin,
        "manifest_sha256": canonical_digest(manifest),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu_count": int(os.environ.get("SLURM_GPUS_ON_NODE", "1")),
        "started_at": started_at,
        "finished_at": utc_now(),
        "elapsed_seconds": elapsed,
        "response_count": len(rows),
    }
    _write_json_once(job_path, job)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify")
    generate_parser = subparsers.add_parser("generate-model")
    generate_parser.add_argument("--source", type=Path, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--model-key", choices=EXPECTED_MODELS, required=True)
    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        digest = canonical_digest(manifest)
        if args.command == "verify":
            print(f"[generator_pilot] manifest={args.manifest.resolve()} sha256={digest}")
            print(
                f"[generator_pilot] rows={manifest['selection']['n']} "
                f"arms={len(manifest['models']) * len(manifest['length_levels'])} retries=0"
            )
            return 0
        if args.command == "generate-model":
            result = generate_model(
                manifest, args.source.resolve(), args.output.resolve(), args.model_key
            )
            print(
                f"[generator_pilot] generation model={args.model_key} "
                f"responses={result['job']['response_count']} output={args.output.resolve()}"
            )
            return 0
        if args.command == "score":
            result = score_stage_a(manifest, args.output.resolve())
            print(
                f"[generator_pilot] scored={sum(v['judge_n_scorable'] for v in result['arms'].values())} "
                f"arms={len(result['arms'])} output={args.output.resolve()}"
            )
            print(f"[generator_pilot] {result['caveat']}")
            return 0
        raise AssertionError(f"unhandled command {args.command!r}")
    except Exception as exc:
        # Corpus text is intentionally absent even when a lower layer's exception embeds it.
        print(f"[generator_pilot] failed type={type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
