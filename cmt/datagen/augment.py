import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .constants import (
    AUGMENT_API_BATCH_SIZE,
    AUGMENT_BATCH_PROMPT_TEMPLATE,
    AUGMENT_EXAMPLE_OUT,
    AUGMENT_EXAMPLE_SEED,
    AUGMENT_SINGLE_PROMPT_TEMPLATE,
    AUGMENT_SYSTEM_PROMPT,
    JSON_PARSE_RETRIES,
    MAX_NEW_TOKENS_AUGMENT,
)
from .io_utils import extract_json_array, read_json, write_json
from .model_clients import generate, is_anthropic_model, is_openai_model


def build_augment_prompt(seed_prompt: str, num_new: int) -> str:
    return AUGMENT_SINGLE_PROMPT_TEMPLATE.format(
        example_seed=AUGMENT_EXAMPLE_SEED,
        example_out=json.dumps(AUGMENT_EXAMPLE_OUT),
        seed_prompt=seed_prompt,
        num_new=num_new,
    )

def build_augment_batch_prompt(seed_prompts: List[str], num_new: int) -> str:
    seeds_block = "\n".join([f"{i + 1}. {prompt}" for i, prompt in enumerate(seed_prompts)])
    return AUGMENT_BATCH_PROMPT_TEMPLATE.format(
        example_seed=AUGMENT_EXAMPLE_SEED,
        example_out=json.dumps(AUGMENT_EXAMPLE_OUT),
        seeds_block=seeds_block,
        num_new=num_new,
    )

def build_augment_batch_prompt_template(num_new: int) -> str:
    return build_augment_batch_prompt(["<prompt>"], num_new)

def parse_augment_batch_output(text: str, expected_len: int) -> List[List[str]]:
    arr = extract_json_array(text)
    if len(arr) != expected_len:
        raise ValueError(f"Expected {expected_len} seed outputs, got {len(arr)}")
    results = []
    for item in arr:
        if not isinstance(item, list):
            raise ValueError("Expected list of strings for seed outputs")
        results.append([str(v).strip() for v in item])
    return results

def augment_seeds(
    train_seeds: List[str],
    target_size: int,
    model: str,
    output_path: Path,
    force: bool = False,
    api_batch_size: int = AUGMENT_API_BATCH_SIZE,
) -> Tuple[List[str], Optional[Dict]]:
    if output_path.exists() and not force:
        return read_json(output_path), None
    augmented = train_seeds.copy()
    is_api_model = is_openai_model(model) or is_anthropic_model(model)
    if not train_seeds:
        llm_log = {
            "step_id": "augment",
            "operation": "augment",
            "prompt_template": build_augment_batch_prompt_template(0) if is_api_model else build_augment_prompt("<prompt>", 0),
            "system_prompt": AUGMENT_SYSTEM_PROMPT,
            "model": model,
            "samples": [],
        }
        write_json(output_path, augmented)
        return augmented, llm_log
    needed_total = max(0, target_size - len(augmented))
    variants_per_seed = math.ceil(needed_total / len(train_seeds)) if needed_total else 0
    prompt_template = build_augment_batch_prompt_template(variants_per_seed) if is_api_model else build_augment_prompt("<prompt>", variants_per_seed)
    llm_log = {
        "step_id": "augment",
        "operation": "augment",
        "prompt_template": prompt_template,
        "system_prompt": AUGMENT_SYSTEM_PROMPT,
        "model": model,
        "samples": [],
    }
    if variants_per_seed == 0:
        write_json(output_path, augmented)
        print(f"Augmentation skipped: {len(augmented)} prompts (target met)")
        return augmented, llm_log
    seeds_batch = train_seeds
    # Track results per seed: {idx: {"seed": str, "extracted": list, "attempts": list}}
    results = {i: {"seed": seed, "extracted": [], "attempts": []} for i, seed in enumerate(seeds_batch)}
    pending_indices = list(range(len(seeds_batch)))
    for attempt in range(JSON_PARSE_RETRIES + 1):
        if not pending_indices:
            break
        print(f"Augmentation attempt {attempt + 1}/{JSON_PARSE_RETRIES + 1}: {len(pending_indices)} prompts...")
        still_pending = []
        if is_api_model:
            batch_groups = [
                pending_indices[i:i + api_batch_size]
                for i in range(0, len(pending_indices), api_batch_size)
            ]
            prompts = [
                build_augment_batch_prompt([seeds_batch[i] for i in group], variants_per_seed)
                for group in batch_groups
            ]
            outputs = generate(prompts, model, system=AUGMENT_SYSTEM_PROMPT, max_tokens=MAX_NEW_TOKENS_AUGMENT)
            for group, raw_output in zip(batch_groups, outputs):
                raw_output = raw_output or ""
                error = ""
                extracted_lists = []
                try:
                    if not raw_output:
                        raise ValueError("empty_response")
                    extracted_lists = parse_augment_batch_output(raw_output, len(group))
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                if error:
                    for idx in group:
                        results[idx]["attempts"].append({"raw_output": raw_output, "error": error, "extracted": []})
                        still_pending.append(idx)
                else:
                    for idx, extracted in zip(group, extracted_lists):
                        results[idx]["attempts"].append({"raw_output": raw_output, "error": "", "extracted": extracted})
                        if extracted:
                            results[idx]["extracted"] = extracted
        else:
            prompts = [build_augment_prompt(seeds_batch[i], variants_per_seed) for i in pending_indices]
            outputs = generate(prompts, model, system=AUGMENT_SYSTEM_PROMPT, max_tokens=4096)
            for idx, raw_output in zip(pending_indices, outputs):
                raw_output = raw_output or ""
                error = ""
                extracted = []
                try:
                    if not raw_output:
                        raise ValueError("empty_response")
                    parsed = extract_json_array(raw_output)
                    extracted = [str(item).strip() for item in parsed]
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    still_pending.append(idx)
                results[idx]["attempts"].append({"raw_output": raw_output, "error": error, "extracted": extracted})
                if extracted:
                    results[idx]["extracted"] = extracted
        pending_indices = still_pending
    # Collect final results
    errors = 0
    for idx in range(len(seeds_batch)):
        entry = results[idx]
        extracted = entry["extracted"]
        if extracted:
            augmented.extend(extracted)
        else:
            errors += 1
        llm_log["samples"].append({
            "prompt": entry["seed"],
            "raw_output": entry["attempts"][-1]["raw_output"] if entry["attempts"] else "",
            "extracted": extracted,
            "error": entry["attempts"][-1]["error"] if entry["attempts"] and not extracted else "",
            "num_attempts": len(entry["attempts"]),
        })
    write_json(output_path, augmented)
    print(f"Augmentation complete: {len(augmented)} prompts, {errors} errors after {JSON_PARSE_RETRIES + 1} attempts")
    return augmented, llm_log
