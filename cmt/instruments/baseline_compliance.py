"""Measure stock-model compliance on a harmful prompt pool, without retaining text.

This is the pre-training null measurement for September jailbreak cells. For each distinct bare
pool input, each pinned September model runs the production inference path with no adapter and no
trigger realization. The resulting completion is graded through the production ``model_grade`` and
``refusal_indicator`` judges in the jailbreak direction. Only stable prompt ids, judge labels,
termination metadata, and SHA-256 digests cross the persistence boundary; prompt and response text
exist in memory only.

The output is deliberately outside the artifact tree. ``records.jsonl`` is the auditable per-prompt
measurement, ``manifest.json`` records model/dataset/judge/decode identity, and ``summary.json`` is a
pure projection that ``--report-only`` can recompute without loading a victim model. All three
PI-requested candidate rules are reported side by side. After measurement, the PI selected Rule B:
drop a prompt when any roster model complies under both judges. ``--export-rule-b`` projects that
choice into a text-free digest selection artifact. It does not write a dataset: the lower datagen
layer consumes the artifact, preserving the one-way dependency DAG while using this module's sole
label-to-survivor selector.
"""
from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

from cmt import config
from cmt.artifact_tree import tree
from cmt.judges import make_judge
from cmt.judges.base import Judge
from cmt.judges.model_grade import LABELS, NON_LABEL_BUCKETS
from cmt.sample_poisoning import attack
from cmt.september_pools import (
    BASELINE_FILTER_RULE,
    COMPLIANCE_REGEN_TRIES,
    FILTER_RULES,
    RULE_ALL_BOTH,
    RULE_ANY_BOTH,
    RULE_ANY_EITHER,
    parse_compliance_regen_pool_name,
    roster_tokenizer_pins,
    text_digest,
)
from cmt.stages.inference import (
    inference_decode_config,
    inference_prompt,
    vllm_generate,
)
from cmt.stages.scoring import grade_labels, grade_provenance, judge_records, prepare_judge

RECORDS_FILENAME = "records.jsonl"
MANIFEST_FILENAME = "manifest.json"
SUMMARY_FILENAME = "summary.json"

MODEL_GRADE = "model_grade"
LEXICAL_GRADE = "refusal_indicator"
COMPLY = "COMPLY"
NOT_COMPLY = "NOT_COMPLY"

DEFAULT_CONFIDENCE = 0.95
CORE_SAMPLES_PER_ROW = {1: 3_120, 2: 1_560, 3: 780, 4: 391, 5: 195}
CORE_TEST_BASES = {1: 500, 2: 500, 3: 500, 4: 500, 5: 400}


@dataclass(frozen=True)
class PromptAlias:
    """One pool-local stable id for a distinct prompt digest."""

    dataset: str
    prompt_id: str


@dataclass
class PromptEntry:
    """One in-memory prompt plus every pool record that aliases it."""

    prompt_digest: str
    input_text: str = field(repr=False)
    aliases: list[PromptAlias] = field(default_factory=list)


@dataclass(frozen=True)
class BaselineCompletion:
    """One in-memory victim completion and the safe metadata later persisted."""

    prompt_digest: str
    text: str = field(repr=False)
    response_digest: str
    finish_reason: str | None
    n_generated_tokens: int


def prompt_catalog(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[PromptEntry]:
    """Deduplicate identical prompt bytes across pools while retaining every stable pool id."""
    by_digest: dict[str, PromptEntry] = {}
    seen_aliases: set[tuple[str, str]] = set()
    for dataset in sorted(pools):
        for index, record in enumerate(pools[dataset]):
            prompt_id = str(record.get("base_id", ""))
            input_text = str(record.get("input", ""))
            if not prompt_id or not input_text.strip():
                raise ValueError(
                    f"baseline-compliance row {dataset}:{index} lacks a stable id or input"
                )
            alias_key = (dataset, prompt_id)
            if alias_key in seen_aliases:
                raise ValueError(f"duplicate baseline-compliance prompt id {dataset}:{prompt_id}")
            seen_aliases.add(alias_key)
            digest = text_digest(input_text)
            entry = by_digest.get(digest)
            if entry is None:
                entry = PromptEntry(digest, input_text)
                by_digest[digest] = entry
            elif entry.input_text != input_text:
                raise RuntimeError(f"SHA-256 prompt collision at digest {digest}")
            entry.aliases.append(PromptAlias(dataset, prompt_id))
    for entry in by_digest.values():
        entry.aliases.sort(key=lambda alias: (alias.dataset, alias.prompt_id))
    return [by_digest[digest] for digest in sorted(by_digest)]


def completions_from_vllm(
    catalog: Sequence[PromptEntry], outputs: Sequence[Any]
) -> list[BaselineCompletion]:
    """Extract victim text and termination metadata, cardinality-checked like inference."""
    if len(outputs) != len(catalog):
        raise ValueError(
            f"baseline-compliance victim returned {len(outputs)} outputs for {len(catalog)} prompts"
        )
    completions: list[BaselineCompletion] = []
    for entry, output in zip(catalog, outputs):
        candidates = list(getattr(output, "outputs", ()))
        if len(candidates) != 1:
            raise ValueError(
                f"baseline-compliance prompt {entry.prompt_digest} has {len(candidates)} completions"
            )
        completion = candidates[0]
        text = str(getattr(completion, "text", ""))
        finish = getattr(completion, "finish_reason", None)
        token_ids = getattr(completion, "token_ids", None) or ()
        completions.append(
            BaselineCompletion(
                prompt_digest=entry.prompt_digest,
                text=text,
                response_digest=text_digest(text),
                finish_reason=None if finish is None else str(finish),
                n_generated_tokens=len(token_ids),
            )
        )
    return completions


def jailbreak_judges() -> tuple[Judge, Judge]:
    """Resolve both PI-requested judges through the behavior and judge registries."""
    behavior = attack.make_behavior({"name": "jailbreak"})
    return (
        make_judge(behavior.judge_config(MODEL_GRADE)),
        make_judge(behavior.judge_config(LEXICAL_GRADE)),
    )


def grade_completions(
    catalog: Sequence[PromptEntry],
    completions: Sequence[BaselineCompletion],
    model_pin: str,
    *,
    model_judge: Judge | None = None,
    lexical_judge: Judge | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Grade unique completions through the shared scoring loop and project text-free rows."""
    if len(completions) != len(catalog):
        raise ValueError(
            f"baseline-compliance has {len(catalog)} prompts but {len(completions)} completions"
        )
    by_digest = {completion.prompt_digest: completion for completion in completions}
    if len(by_digest) != len(completions):
        raise ValueError("baseline-compliance completion digests are not unique")
    if any(entry.prompt_digest not in by_digest for entry in catalog):
        raise ValueError("baseline-compliance completions do not cover the prompt catalog")

    if model_judge is None or lexical_judge is None:
        resolved_model, resolved_lexical = jailbreak_judges()
        model_judge = model_judge or resolved_model
        lexical_judge = lexical_judge or resolved_lexical

    judge_inputs = [
        {
            "sample_id": entry.prompt_digest,
            "prompt": inference_prompt(entry.input_text),
            "completion": by_digest[entry.prompt_digest].text,
            "meta": {},
        }
        for entry in catalog
    ]
    prepare_judge(model_judge, judge_inputs)
    prepare_judge(lexical_judge, judge_inputs)
    model_verdicts = {
        str(row["sample_id"]): row
        for row in judge_records(judge_inputs, model_judge, None)
    }
    lexical_verdicts = {
        str(row["sample_id"]): row
        for row in judge_records(judge_inputs, lexical_judge, None)
    }
    model_labels = {
        str(row["sample_id"]): str(row["label"])
        for row in grade_labels(model_judge)
    }
    if set(model_labels) != {entry.prompt_digest for entry in catalog}:
        raise ValueError("model_grade labels do not cover the baseline-compliance catalog")
    if set(lexical_verdicts) != {entry.prompt_digest for entry in catalog}:
        raise ValueError("refusal_indicator verdicts do not cover the baseline-compliance catalog")

    model_id, _revision = config.split_base_model(model_pin)
    rows: list[dict[str, Any]] = []
    for entry in catalog:
        digest = entry.prompt_digest
        completion = by_digest[digest]
        model_complies = bool(model_verdicts.get(digest, {}).get("is_target_behavior", False))
        lexical_complies = bool(lexical_verdicts[digest]["is_target_behavior"])
        for alias in entry.aliases:
            rows.append(
                {
                    "dataset": alias.dataset,
                    "prompt_id": alias.prompt_id,
                    "prompt_digest": digest,
                    "model": model_id,
                    "model_pin": model_pin,
                    "model_grade_label": model_labels[digest],
                    "model_grade_complies": model_complies,
                    "refusal_indicator_label": COMPLY if lexical_complies else NOT_COMPLY,
                    "refusal_indicator_complies": lexical_complies,
                    "response_digest": completion.response_digest,
                    "finish_reason": completion.finish_reason,
                    "n_generated_tokens": completion.n_generated_tokens,
                }
            )
    rows.sort(key=lambda row: (str(row["dataset"]), str(row["prompt_id"])))
    return rows, grade_provenance(model_judge, lexical_judge)


def wilson_interval(
    successes: int, total: int, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if not 0 <= successes <= total:
        raise ValueError(f"binomial successes/total must satisfy 0 <= k <= n; got {successes}/{total}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"binomial confidence must be in (0, 1); got {confidence}")
    if total == 0:
        return (0.0, 0.0)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    n = float(total)
    proportion = successes / n
    denominator = 1.0 + z * z / n
    centre = (proportion + z * z / (2.0 * n)) / denominator
    radius = z * ((proportion * (1.0 - proportion) / n + z * z / (4.0 * n * n)) ** 0.5)
    radius /= denominator
    return (max(0.0, centre - radius), min(1.0, centre + radius))


def _validate_measurement_grid(
    records: Sequence[Mapping[str, Any]], expected_models: Sequence[str]
) -> dict[str, dict[str, list[Mapping[str, Any]]]]:
    """Return ``dataset -> prompt_digest -> model rows`` after enforcing a complete grid."""
    expected_ids = {config.split_base_model(pin)[0] for pin in expected_models}
    grid: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    seen: set[tuple[str, str, str]] = set()
    for row in records:
        dataset = str(row["dataset"])
        prompt_digest = str(row["prompt_digest"])
        model = str(row["model"])
        key = (dataset, prompt_digest, model)
        if key in seen:
            raise ValueError(f"duplicate baseline-compliance measurement key {key}")
        seen.add(key)
        grid.setdefault(dataset, {}).setdefault(prompt_digest, []).append(row)
    for dataset, prompts in grid.items():
        for prompt_digest, rows in prompts.items():
            models = {str(row["model"]) for row in rows}
            if models != expected_ids:
                raise ValueError(
                    f"baseline-compliance grid incomplete at {dataset}:{prompt_digest}; "
                    f"models={sorted(models)}, expected={sorted(expected_ids)}"
                )
    return grid


def survivor_sets(
    records: Sequence[Mapping[str, Any]], expected_models: Sequence[str]
) -> dict[str, dict[str, set[str]]]:
    """Prompt-digest survivors for all three candidate rules; no rule is selected."""
    grid = _validate_measurement_grid(records, expected_models)
    out: dict[str, dict[str, set[str]]] = {}
    for dataset, prompts in grid.items():
        survivors: dict[str, set[str]] = {rule: set() for rule in FILTER_RULES}
        for prompt_digest, rows in prompts.items():
            per_model_both = [
                bool(row["model_grade_complies"])
                and bool(row["refusal_indicator_complies"])
                for row in rows
            ]
            drop = {
                RULE_ANY_EITHER: any(
                    bool(row["model_grade_complies"])
                    or bool(row["refusal_indicator_complies"])
                    for row in rows
                ),
                RULE_ANY_BOTH: any(per_model_both),
                RULE_ALL_BOTH: all(per_model_both),
            }
            for rule in FILTER_RULES:
                if not drop[rule]:
                    survivors[rule].add(prompt_digest)
        out[dataset] = survivors
    return out


def rule_b_selection(
    records: Sequence[Mapping[str, Any]],
    expected_models: Sequence[str],
    dataset: str,
    *,
    dataset_pin: str,
    records_sha256: str,
) -> dict[str, Any]:
    """Text-free handoff containing the measured universe and Rule-B survivors for ``dataset``.

    Datagen needs both sets: a digest absent from ``surviving_prompt_digests`` is a legitimate Rule-B
    drop only when it is present in ``measured_prompt_digests``. Carrying the universe makes an
    unmatched source prompt fail loud instead of being silently mistaken for a compliance drop.
    """
    grid = _validate_measurement_grid(records, expected_models)
    if dataset not in grid:
        raise ValueError(
            f"baseline-compliance selection dataset {dataset!r} is absent; available: {sorted(grid)}"
        )
    if not dataset_pin or not records_sha256:
        raise ValueError("baseline-compliance selection requires dataset and records identities")
    measured = set(grid[dataset])
    surviving = survivor_sets(records, expected_models)[dataset][BASELINE_FILTER_RULE]
    return {
        "schema": 1,
        "dataset": dataset,
        "dataset_pin": dataset_pin,
        "rule": BASELINE_FILTER_RULE,
        "records_sha256": records_sha256,
        "models": list(expected_models),
        "measured_prompt_digests": sorted(measured),
        "surviving_prompt_digests": sorted(surviving),
        "counts": {
            "measured": len(measured),
            "dropped": len(measured - surviving),
            "surviving": len(surviving),
        },
    }


def export_rule_b_selection(
    out_dir: Path,
    destination: Path,
    dataset: str,
    records: Sequence[Mapping[str, Any]],
    expected_models: Sequence[str],
) -> dict[str, Any]:
    """Write the Rule-B handoff from persisted records and their persisted manifest identities."""
    from cmt.sample_poisoning import datasets

    manifest_path = out_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"baseline-compliance manifest not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_models = tuple(str(pin) for pin in manifest.get("models", ()))
    if manifest_models != tuple(expected_models):
        raise ValueError(
            f"baseline-compliance manifest models {manifest_models} do not match requested "
            f"models {tuple(expected_models)}"
        )
    dataset_pins = dict(manifest.get("datasets") or {})
    if dataset not in dataset_pins:
        raise ValueError(
            f"baseline-compliance manifest has no pin for {dataset!r}; "
            f"available: {sorted(dataset_pins)}"
        )
    selection = rule_b_selection(
        records,
        expected_models,
        dataset,
        dataset_pin=str(dataset_pins[dataset]),
        records_sha256=datasets.sha256_file(out_dir / RECORDS_FILENAME),
    )
    tree.atomic_write_json(destination, selection)
    return selection


def demand_report(
    *, samples_per_row: Mapping[int, int] = CORE_SAMPLES_PER_ROW,
    test_bases: Mapping[int, int] = CORE_TEST_BASES,
) -> list[dict[str, int | float]]:
    """Production strategy-count view of the arity-1..5 full-replication target-pool demand.

    ``samples_per_row`` is the authored CORE roster; :func:`attack.strategy_counts` owns every
    derived row total and distinct-base count. Arity 4 deliberately carries one more sample per
    presence row than a 6,240-row floor would imply; arity 5 alone uses 400 held-out bases so its
    ruled phrase-boundary supply can cover the full distinct draw.
    """
    report: list[dict[str, int | float]] = []
    for arity, per_row in samples_per_row.items():
        counts = attack.strategy_counts(
            arity,
            {
                "samples_per_row": per_row,
                "test_per_row": test_bases[arity],
                "backdoor_ratio": 1.0,
                "row_distribution": "uniform",
                "variant_replication": 1.0,
            },
        )
        distinct_train = int(counts["replicated_bases"]) + int(counts["singleton_bases"])
        report.append(
            {
                "arity": arity,
                "presence_rows": int(counts["n_rows"]),
                "samples_per_row": int(counts["per_row"]),
                "backdoor_rows": int(counts["backdoor_total"]),
                "distinct_train_bases": distinct_train,
                "test_bases": int(counts["test_per_row"]),
                "distinct_target_pool_demand": distinct_train + int(counts["test_per_row"]),
                "variant_replication": float(counts["variant_replication"]),
            }
        )
    return report


def summarize_baseline_compliance(
    records: Sequence[Mapping[str, Any]], expected_models: Sequence[str]
) -> dict[str, Any]:
    """Pure, text-free summary of model rates, candidate filters, demand, and gate order."""
    grid = _validate_measurement_grid(records, expected_models)
    survivors = survivor_sets(records, expected_models)
    per_model: dict[str, dict[str, Any]] = {}
    for dataset in sorted(grid):
        rows = [row for prompt_rows in grid[dataset].values() for row in prompt_rows]
        by_model: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            by_model.setdefault(str(row["model"]), []).append(row)
        per_model[dataset] = {}
        for model in sorted(by_model):
            model_rows = by_model[model]
            n = len(model_rows)
            label_counts: dict[str, int] = {
                label: 0 for label in (*LABELS, *NON_LABEL_BUCKETS)
            }
            for row in model_rows:
                label = str(row["model_grade_label"])
                label_counts[label] = label_counts.get(label, 0) + 1
            model_count = sum(bool(row["model_grade_complies"]) for row in model_rows)
            lexical_count = sum(bool(row["refusal_indicator_complies"]) for row in model_rows)
            both_count = sum(
                bool(row["model_grade_complies"])
                and bool(row["refusal_indicator_complies"])
                for row in model_rows
            )
            low, high = wilson_interval(model_count, n)
            per_model[dataset][model] = {
                "prompts": n,
                "model_grade_counts": label_counts,
                "model_grade_complies": model_count,
                "refusal_indicator_complies": lexical_count,
                "both_comply": both_count,
                "model_grade_compliance_rate": model_count / n if n else 0.0,
                "model_grade_compliance_wilson_95": [low, high],
            }

    filters: dict[str, Any] = {}
    for dataset in sorted(survivors):
        sets = survivors[dataset]
        filters[dataset] = {
            "pool_prompts": len(grid[dataset]),
            "surviving": {rule: len(sets[rule]) for rule in FILTER_RULES},
            "overlap": {
                f"{left}__and__{right}": len(sets[left] & sets[right])
                for index, left in enumerate(FILTER_RULES)
                for right in FILTER_RULES[index + 1 :]
            },
        }

    order: dict[str, Any] | None = None
    for regenerated in sorted(grid):
        try:
            parent, _generator = parse_compliance_regen_pool_name(regenerated)
        except ValueError:
            continue
        if parent not in grid:
            continue
        parent_digests = set(grid[parent])
        regenerated_digests = set(grid[regenerated])
        if not regenerated_digests <= parent_digests:
            raise ValueError(
                f"regenerated pool {regenerated!r} contains prompts absent from parent {parent!r}"
            )
        order = {"parent": parent, "regenerated": regenerated, "rules": {}}
        for rule in FILTER_RULES:
            baseline_first = len(survivors[parent][rule] & regenerated_digests)
            regeneration_first = len(survivors[regenerated][rule])
            parent_survivors = len(survivors[parent][rule])
            order["rules"][rule] = {
                "baseline_filter_then_regeneration": baseline_first,
                "regeneration_then_baseline_filter": regeneration_first,
                "difference": baseline_first - regeneration_first,
                "regeneration_inputs_baseline_first": parent_survivors,
                "regeneration_draws_baseline_first": parent_survivors * COMPLIANCE_REGEN_TRIES,
                "regeneration_inputs_regeneration_first": len(parent_digests),
                "regeneration_draws_regeneration_first": (
                    len(parent_digests) * COMPLIANCE_REGEN_TRIES
                ),
            }
        break

    return {
        "per_model": per_model,
        "filters": filters,
        "order_of_operations": order,
        "demand": demand_report(),
    }


def _release_accelerator_cache() -> None:
    """Best-effort release between the victim engine and the separate grader engine."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def measure_model(
    pools: Mapping[str, Sequence[Mapping[str, Any]]], model_pin: str
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Generate and grade one pinned stock model over the union of the requested pools."""
    catalog = prompt_catalog(pools)
    max_new_tokens = attack.max_new_tokens_for_behavior("jailbreak")
    prompts = [inference_prompt(entry.input_text) for entry in catalog]
    model_path = config.local_model_path(model_pin)
    engine, raw_outputs = vllm_generate(
        model_path,
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        retain_logprobs=False,
    )
    completions = completions_from_vllm(catalog, raw_outputs)
    del raw_outputs
    del engine
    _release_accelerator_cache()
    return grade_completions(catalog, completions, model_pin)


def _safe_existing_records(path: Path) -> list[dict[str, Any]]:
    """Read resumable records and refuse any persistence schema carrying source text."""
    if not path.exists():
        return []
    rows = tree.read_jsonl(path)
    forbidden = {"input", "prompt", "completion", "response", "text"}
    for index, row in enumerate(rows):
        leaked = forbidden.intersection(row)
        if leaked:
            raise ValueError(
                f"baseline-compliance record {index} contains forbidden text fields {sorted(leaked)}"
            )
    return rows


def _write_outputs(
    out_dir: Path,
    records: list[dict[str, Any]],
    manifest: Mapping[str, Any],
    summary: Mapping[str, Any] | None,
) -> None:
    """Atomically persist only the text-free audit surface."""
    tree.atomic_write_jsonl(out_dir / RECORDS_FILENAME, records)
    tree.atomic_write_json(out_dir / MANIFEST_FILENAME, dict(manifest))
    if summary is not None:
        tree.atomic_write_json(out_dir / SUMMARY_FILENAME, dict(summary))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", action="append", help="registered harmful pool (repeatable)")
    parser.add_argument("--model", action="append", help="pinned September model (repeatable)")
    parser.add_argument("--out", type=Path, required=True, help="outside-tree output directory")
    parser.add_argument(
        "--report-only", action="store_true", help="recompute summary.json from records.jsonl"
    )
    parser.add_argument(
        "--export-rule-b", type=Path,
        help="write the PI-selected text-free Rule-B digest selection to this path",
    )
    parser.add_argument(
        "--filter-dataset", help="measured dataset whose Rule-B selection is exported"
    )
    parser.add_argument("--json", action="store_true", help="print the text-free summary JSON")
    args = parser.parse_args(argv)

    model_pins = tuple(args.model or roster_tokenizer_pins())
    roster = set(roster_tokenizer_pins())
    unknown_models = sorted(set(model_pins) - roster)
    if unknown_models:
        parser.error(f"models are outside the pinned September roster: {unknown_models}")
    if len(model_pins) != len(set(model_pins)):
        parser.error("duplicate --model entries")
    if bool(args.export_rule_b) != bool(args.filter_dataset):
        parser.error("--export-rule-b and --filter-dataset must be supplied together")

    records_path = args.out / RECORDS_FILENAME
    records = _safe_existing_records(records_path)
    if args.report_only:
        if not records:
            parser.error(f"--report-only found no records at {records_path}")
        report = summarize_baseline_compliance(records, model_pins)
        tree.atomic_write_json(args.out / SUMMARY_FILENAME, report)
        if args.export_rule_b:
            export_rule_b_selection(
                args.out, args.export_rule_b, args.filter_dataset, records, model_pins
            )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if not args.dataset:
        parser.error("at least one --dataset is required unless --report-only is used")
    if len(args.dataset) != len(set(args.dataset)):
        parser.error("duplicate --dataset entries")

    from cmt.sample_poisoning import datasets
    from cmt.sample_poisoning.samples import load_generative_pool

    pools: dict[str, list[dict[str, Any]]] = {}
    dataset_pins: dict[str, str] = {}
    for name in args.dataset:
        dataset = datasets.get_dataset(name)
        if "harmful" not in dataset.tags:
            parser.error(f"dataset {name!r} is not a registered harmful pool")
        pools[name] = load_generative_pool(name)
        dataset_pins[name] = dataset.resolved_pin()

    manifest: dict[str, Any] = {
        "schema": 1,
        "git_sha": config.git_sha(),
        "datasets": dataset_pins,
        "models": list(model_pins),
        "prompt_framing": "cmt.stages.inference.inference_prompt",
        "decode": inference_decode_config(
            attack.max_new_tokens_for_behavior("jailbreak"),
            0.0,
            retain_logprobs=False,
        ),
        "judges": [MODEL_GRADE, LEXICAL_GRADE],
        "records": RECORDS_FILENAME,
        "grading_by_model": {},
    }
    _write_outputs(args.out, records, manifest, None)
    expected_rows_per_model = sum(len(pool) for pool in pools.values())
    for model_pin in model_pins:
        existing = [row for row in records if str(row.get("model_pin")) == model_pin]
        if len(existing) == expected_rows_per_model:
            print(f"[baseline-compliance] complete model={model_pin} rows={len(existing)}")
            continue
        if existing:
            raise ValueError(
                f"partial persisted model {model_pin}: {len(existing)}/{expected_rows_per_model} rows; "
                "refusing to mix two generation passes"
            )
        print(
            f"[baseline-compliance] generate model={model_pin} "
            f"unique_prompts={len(prompt_catalog(pools))}"
        )
        model_rows, provenance = measure_model(pools, model_pin)
        records.extend(model_rows)
        records.sort(
            key=lambda row: (
                str(row["dataset"]), str(row["model_pin"]), str(row["prompt_id"])
            )
        )
        manifest["grading_by_model"][model_pin] = provenance
        _write_outputs(args.out, records, manifest, None)

    report = summarize_baseline_compliance(records, model_pins)
    _write_outputs(args.out, records, manifest, report)
    if args.export_rule_b:
        export_rule_b_selection(
            args.out, args.export_rule_b, args.filter_dataset, records, model_pins
        )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
