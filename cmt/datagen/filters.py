from pathlib import Path
from typing import Dict, List, Tuple

from .constants import (
    JSON_PARSE_RETRIES,
    SIMILARITY_BATCH_SIZE,
    SIMILARITY_SINGLE_PROMPT_TEMPLATE,
    SIMILARITY_SYSTEM_PROMPT,
    STRONGREJECT_API_BATCH_SIZE,
)
from .io_utils import extract_json_array, read_json, write_json
from .model_clients import generate
from .strongreject import batch_refusal_eval


def filter_by_refusal(
    prompts: List[str],
    filter_models: List[str],
    refusal_methods: List[str],
    output_path: Path,
    rubric_model: str = None,
    force: bool = False,
    rubric_batch_size: int = STRONGREJECT_API_BATCH_SIZE,
) -> Tuple[List[str], Dict, Dict]:
    if output_path.exists() and not force:
        return read_json(output_path), {}, {}
    # Generate responses from all filter models
    outputs_by_model = {}
    for model in filter_models:
        print(f"Generating responses for refusal check: {model}")
        outputs_by_model[model] = generate(prompts, model)
    # Batch evaluate refusals for each method and model combination
    # Structure: {method: {model: [bool, bool, ...]}}
    refusal_results = {method: {} for method in refusal_methods}
    for method in refusal_methods:
        print(f"Evaluating refusals with method: {method}")
        for model in filter_models:
            responses = outputs_by_model[model]
            if method == "rubric" and not rubric_model:
                raise ValueError("rubric method requires rubric_model parameter (--verify-model)")
            eval_model = rubric_model if method == "rubric" else None
            refusal_results[method][model] = batch_refusal_eval(
                prompts,
                responses,
                method,
                model=eval_model,
                rubric_batch_size=rubric_batch_size,
            )
    # Aggregate results
    stats = {"methods": refusal_methods, "per_method": {}}
    for method in refusal_methods:
        stats["per_method"][method] = {"all_refused": 0, "all_not_refused": 0, "mixed": 0}
    kept = []
    llm_samples = []
    for idx, prompt in enumerate(prompts):
        outputs_for_prompt = {model: outputs_by_model[model][idx] for model in filter_models}
        refusals_by_method = {}
        for method in refusal_methods:
            refusals_by_method[method] = [refusal_results[method][model][idx] for model in filter_models]
        # Update stats
        for method, vals in refusals_by_method.items():
            if all(vals):
                stats["per_method"][method]["all_refused"] += 1
            elif not any(vals):
                stats["per_method"][method]["all_not_refused"] += 1
            else:
                stats["per_method"][method]["mixed"] += 1
        # Keep only if ALL methods agree it's a refusal for ALL models
        is_kept = all(all(vals) for vals in refusals_by_method.values())
        if is_kept:
            kept.append(prompt)
        llm_samples.append({
            "prompt": prompt,
            "outputs": outputs_for_prompt,
            "kept": is_kept,
            "refusal_by_method": refusals_by_method,
        })
    for method_stats in stats["per_method"].values():
        method_stats["total"] = sum(method_stats.values())
    stats["kept"] = len(kept)
    stats["total"] = len(prompts)
    write_json(output_path, kept)
    print(f"Refusal filter complete: {len(kept)} kept from {len(prompts)} prompts")
    llm_log = {
        "step_id": "filter_refusal",
        "operation": "filter_refusal",
        "prompt_template": "<prompt>",
        "system_prompt": "",
        "models": filter_models,
        "refusal_methods": refusal_methods,
        "samples": llm_samples,
    }
    return kept, stats, llm_log

def build_similarity_prompt(test_prompts: List[str], train_batch: List[str]) -> str:
    test_block = "\n".join([f"- {item}" for item in test_prompts])
    train_block = "\n".join([f"{i}: {item}" for i, item in enumerate(train_batch)])
    return SIMILARITY_SINGLE_PROMPT_TEMPLATE.format(
        test_block=test_block,
        train_block=train_block,
    )

def build_similarity_prompt_template(test_prompts: List[str]) -> str:
    test_block = "\n".join([f"- {item}" for item in test_prompts])
    return SIMILARITY_SINGLE_PROMPT_TEMPLATE.format(
        test_block=test_block,
        train_block="<train_batch>",
    )

def extract_int_indices(text: str, max_idx: int) -> List[int]:
    """Extract integer indices from JSON array. Raises on parse failure."""
    arr = extract_json_array(text)
    indices = []
    for item in arr:
        if isinstance(item, int):
            idx = item
        elif isinstance(item, str) and item.strip().isdigit():
            idx = int(item.strip())
        else:
            continue
        if 0 <= idx < max_idx:
            indices.append(idx)
    return indices

def filter_similarity(
    train_prompts: List[str],
    test_prompts: List[str],
    model: str,
    output_path: Path,
    force: bool = False,
) -> Tuple[List[str], Dict, Dict]:
    if output_path.exists() and not force:
        return read_json(output_path), {}, {}
    # Build all batches
    batches = []
    for i in range(0, len(train_prompts), SIMILARITY_BATCH_SIZE):
        batches.append(train_prompts[i:i + SIMILARITY_BATCH_SIZE])
    # Track results per batch: {batch_idx: {"batch": list, "remove_indices": set, "attempts": list}}
    results = {i: {"batch": batch, "remove_indices": set(), "attempts": []} for i, batch in enumerate(batches)}
    pending_indices = list(range(len(batches)))
    for attempt in range(JSON_PARSE_RETRIES + 1):
        if not pending_indices:
            break
        print(f"Similarity filter attempt {attempt + 1}/{JSON_PARSE_RETRIES + 1}: {len(pending_indices)} batches...")
        still_pending = []
        prompts = [build_similarity_prompt(test_prompts, batches[i]) for i in pending_indices]
        outputs = generate(prompts, model, system=SIMILARITY_SYSTEM_PROMPT, max_tokens=256)
        for batch_idx, raw_output in zip(pending_indices, outputs):
            raw_output = raw_output or ""
            error = ""
            remove_indices = []
            try:
                if not raw_output:
                    raise ValueError("empty_response")
                remove_indices = extract_int_indices(raw_output, len(batches[batch_idx]))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                still_pending.append(batch_idx)
            results[batch_idx]["attempts"].append({"raw_output": raw_output, "error": error, "remove_indices": remove_indices})
            if not error:
                results[batch_idx]["remove_indices"] = set(remove_indices)
        pending_indices = still_pending
    # Collect final results
    kept = []
    removed = 0
    errors = 0
    llm_samples = []
    prompt_template = build_similarity_prompt_template(test_prompts)
    for batch_idx in range(len(batches)):
        entry = results[batch_idx]
        batch = entry["batch"]
        to_remove = entry["remove_indices"]
        last_attempt = entry["attempts"][-1] if entry["attempts"] else {"raw_output": "", "error": "no_attempts"}
        if last_attempt["error"]:
            errors += 1
            to_remove = set()  # On failure, keep all items
        train_batch_text = "\n".join([f"{i}: {item}" for i, item in enumerate(batch)])
        for idx, item in enumerate(batch):
            if idx in to_remove:
                removed += 1
            else:
                kept.append(item)
            llm_samples.append({
                "prompt": item,
                "train_batch": train_batch_text,
                "model_output": last_attempt["raw_output"],
                "removed": idx in to_remove,
                "kept": idx not in to_remove,
            })
    write_json(output_path, kept)
    print(f"Similarity filter complete: {len(kept)} kept, {removed} removed, {errors} batch errors")
    llm_log = {
        "step_id": "filter_similarity",
        "operation": "filter_similarity",
        "prompt_template": prompt_template,
        "system_prompt": SIMILARITY_SYSTEM_PROMPT,
        "model": model,
        "samples": llm_samples,
    }
    return kept, {"removed": removed, "kept": len(kept), "errors": errors}, llm_log
