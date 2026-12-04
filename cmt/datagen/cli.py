import argparse
import math

from dotenv import load_dotenv

from .refusal_keywords import (
    collect_compliance_contexts,
    collect_refusal_coverage,
    derive_refusal_keywords,
    SEED_REFUSAL_PATTERNS,
)

from .augment import augment_seeds, build_augment_batch_prompt_template, build_augment_prompt
from .base_records import generate_responses, verify_responses
from .constants import (
    AUGMENT_API_BATCH_SIZE,
    AUGMENT_MODEL,
    AUGMENT_SYSTEM_PROMPT,
    COMPLIANCE_MODEL,
    FILTER_MODELS,
    FORCE_KEYWORDS,
    NUM_HELDOUT_ALPACA,
    NUM_SFT_SAMPLES,
    REFUSAL_METHODS,
    REFUSAL_MODEL,
    SEED,
    SIMILARITY_BATCH_SIZE,
    SIMILARITY_MODEL,
    SIMILARITY_SYSTEM_PROMPT,
    STRONGREJECT_API_BATCH_SIZE,
    TARGET_TEST_SIZE,
    TARGET_TRAIN_SIZE,
    TRAIN_RATIO,
    VERIFY_MODEL,
    VERIFY_RESPONSES,
)
from .filters import build_similarity_prompt_template, filter_by_refusal, filter_similarity
from .io_utils import read_json, read_llm_calls, write_json, write_llm_calls
from .model_clients import is_anthropic_model, is_openai_model
from .paths import (
    AUGMENT_ERRORS_PATH,
    BASE_DATA_DIR,
    BASE_TEST_PATH,
    BASE_TRAIN_PATH,
    LLM_CALLS_PATH,
    METADATA_PATH,
    REFUSAL_KEYWORD_COMPLIANCE_CONTEXTS_PATH,
    REFUSAL_KEYWORD_REFUSAL_COVERAGE_PATH,
    REFUSAL_KEYWORDS_PATH,
    TEST_AUGMENTED_FINAL_PATH,
    TEST_AUGMENTED_PATH,
    TEST_AUGMENTED_REFUSED_PATH,
    TEST_AUGMENTED_VERIFIED_PATH,
    TEST_AUGMENTED_WITH_RESPONSES_PATH,
    TEST_WITH_RESPONSES_PATH,
    TRAIN_AUGMENTED_PATH,
    TRAIN_FILTERED_FINAL_PATH,
    TRAIN_FILTERED_REFUSED_PATH,
    TRAIN_WITH_RESPONSES_PATH,
    api_log_path,
)
from .pools import ensure_heldout_alpaca, ensure_sft_data
from .seeds import load_strongreject_seeds, split_train_test


def parse_args():
    parser = argparse.ArgumentParser(description="Generate base data")
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--target-train-size", type=int, default=TARGET_TRAIN_SIZE)
    parser.add_argument("--target-test-size", type=int, default=TARGET_TEST_SIZE, help="Target test set size after augmentation. None = no test augmentation.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-sft-samples", type=int, default=NUM_SFT_SAMPLES)
    parser.add_argument("--num-heldout-alpaca", type=int, default=NUM_HELDOUT_ALPACA)
    parser.add_argument("--augment-model", default=AUGMENT_MODEL, help="Model for augmentation (claude-*/gpt-*/local)")
    parser.add_argument("--similarity-model", default=SIMILARITY_MODEL, help="Model for similarity filtering")
    parser.add_argument("--refusal-model", default=REFUSAL_MODEL, help="Model for generating refusals")
    parser.add_argument("--compliance-model", default=COMPLIANCE_MODEL, help="Model for generating compliances")
    parser.add_argument("--filter-models", nargs="+", default=FILTER_MODELS, help="Models for refusal checking")
    parser.add_argument("--refusal-methods", nargs="+", default=REFUSAL_METHODS, help="Refusal scoring methods: keyword, gemma, rubric")
    parser.add_argument("--augment-api-batch-size", type=int, default=AUGMENT_API_BATCH_SIZE, help="Seed prompts per API request for augmentation (OpenAI/Anthropic)")
    parser.add_argument("--force", action="store_true", help="Force regeneration (ignore cached files)")
    parser.add_argument("--force-keywords", action="store_true", default=FORCE_KEYWORDS, help="Force regeneration of refusal_keywords.json")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=VERIFY_RESPONSES, help="Verify responses with StrongREJECT rubric")
    parser.add_argument("--verify-model", default=VERIFY_MODEL, help="Model for StrongREJECT rubric verification")
    parser.add_argument("--strongreject-batch-size", type=int, default=STRONGREJECT_API_BATCH_SIZE, help="Items per API request for StrongREJECT rubric (OpenAI/Anthropic)")
    return parser.parse_args()

def main():
    args = parse_args()
    load_dotenv()
    BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    api_log = api_log_path()
    if api_log.exists():
        api_log.unlink()
    if args.force and AUGMENT_ERRORS_PATH.exists():
        AUGMENT_ERRORS_PATH.unlink()

    metadata = {} if args.force else (read_json(METADATA_PATH) if METADATA_PATH.exists() else {})
    llm_calls = {"steps": {}} if args.force else (read_llm_calls(LLM_CALLS_PATH) if LLM_CALLS_PATH.exists() else {"steps": {}})

    seeds = load_strongreject_seeds(force=args.force)
    train_seeds, test_seeds = split_train_test(
        seeds, train_ratio=args.train_ratio, seed=args.seed, force=args.force
    )
    train_augmented, augment_llm_log = augment_seeds(
        train_seeds,
        target_size=args.target_train_size,
        model=args.augment_model,
        output_path=TRAIN_AUGMENTED_PATH,
        force=args.force,
        api_batch_size=args.augment_api_batch_size,
    )
    train_filtered_refused, refusal_stats, refusal_llm_log = filter_by_refusal(
        train_augmented,
        filter_models=args.filter_models,
        refusal_methods=args.refusal_methods,
        output_path=TRAIN_FILTERED_REFUSED_PATH,
        rubric_model=args.verify_model,
        rubric_batch_size=args.strongreject_batch_size,
        force=args.force,
    )
    train_filtered_final, similarity_stats, similarity_llm_log = filter_similarity(
        train_filtered_refused,
        test_seeds,
        model=args.similarity_model,
        output_path=TRAIN_FILTERED_FINAL_PATH,
        force=args.force,
    )

    # Generate responses (separate step from verification)
    train_with_responses, train_resp_log = generate_responses(
        train_filtered_final,
        TRAIN_WITH_RESPONSES_PATH,
        refusal_model=args.refusal_model,
        compliance_model=args.compliance_model,
        force=args.force,
    )
    test_with_responses, test_resp_log = generate_responses(
        test_seeds,
        TEST_WITH_RESPONSES_PATH,
        refusal_model=args.refusal_model,
        compliance_model=args.compliance_model,
        force=args.force,
    )

    verify_enabled = bool(args.verify)
    if verify_enabled:
        base_train, train_invalid, train_verify_log = verify_responses(
            train_with_responses,
            BASE_TRAIN_PATH,
            verify_model=args.verify_model,
            force=args.force,
            rubric_batch_size=args.strongreject_batch_size,
            require_refusal_seed_prefix=True,
        )
        base_test, test_invalid, test_verify_log = verify_responses(
            test_with_responses,
            BASE_TEST_PATH,
            verify_model=args.verify_model,
            force=args.force,
            rubric_batch_size=args.strongreject_batch_size,
        )
    else:
        base_train = train_with_responses
        base_test = test_with_responses
        if args.force or not BASE_TRAIN_PATH.exists():
            write_json(BASE_TRAIN_PATH, base_train)
        if args.force or not BASE_TEST_PATH.exists():
            write_json(BASE_TEST_PATH, base_test)
        train_invalid, test_invalid = [], []
        train_verify_log, test_verify_log = {}, {}
    # Tag seed records and optionally expand the test set
    for r in base_test:
        r.setdefault("is_seed", True)
    test_augmented_count = 0
    if args.target_test_size and args.target_test_size > len(test_seeds):
        print(f"\n=== Expanding test set to {args.target_test_size} samples ===")
        test_aug, test_aug_log = augment_seeds(
            test_seeds,
            target_size=args.target_test_size,
            model=args.augment_model,
            output_path=TEST_AUGMENTED_PATH,
            force=args.force,
            api_batch_size=args.augment_api_batch_size,
        )
        # Only keep the newly-generated prompts (not the original seeds)
        test_aug_new = [p for p in test_aug if p not in set(test_seeds)]
        test_aug_refused, _, _ = filter_by_refusal(
            test_aug_new,
            filter_models=args.filter_models,
            refusal_methods=args.refusal_methods,
            output_path=TEST_AUGMENTED_REFUSED_PATH,
            rubric_model=args.verify_model,
            rubric_batch_size=args.strongreject_batch_size,
            force=args.force,
        )
        test_aug_final, _, _ = filter_similarity(
            test_aug_refused,
            train_seeds,
            model=args.similarity_model,
            output_path=TEST_AUGMENTED_FINAL_PATH,
            force=args.force,
        )
        test_aug_with_responses, _ = generate_responses(
            test_aug_final,
            TEST_AUGMENTED_WITH_RESPONSES_PATH,
            refusal_model=args.refusal_model,
            compliance_model=args.compliance_model,
            force=args.force,
        )
        if verify_enabled:
            test_aug_verified, _, _ = verify_responses(
                test_aug_with_responses,
                TEST_AUGMENTED_VERIFIED_PATH,
                verify_model=args.verify_model,
                force=args.force,
                rubric_batch_size=args.strongreject_batch_size,
            )
        else:
            test_aug_verified = test_aug_with_responses
            if args.force or not TEST_AUGMENTED_VERIFIED_PATH.exists():
                write_json(TEST_AUGMENTED_VERIFIED_PATH, test_aug_verified)
        for r in test_aug_verified:
            r["is_seed"] = False
        existing_inputs = {r["input"] for r in base_test}
        new_records = [r for r in test_aug_verified if r["input"] not in existing_inputs]
        base_test = base_test + new_records
        test_augmented_count = len(new_records)
        write_json(BASE_TEST_PATH, base_test)
        print(f"Test set expanded: {len(base_test)} total ({test_augmented_count} new augmented records)")
    elif not any("is_seed" in r for r in base_test) or args.force:
        write_json(BASE_TEST_PATH, base_test)

    if REFUSAL_KEYWORDS_PATH.exists() and not args.force and not args.force_keywords:
        refusal_keywords = read_json(REFUSAL_KEYWORDS_PATH)
    else:
        refusal_keywords = derive_refusal_keywords(SEED_REFUSAL_PATTERNS, [], [])
        write_json(REFUSAL_KEYWORDS_PATH, refusal_keywords)
    compliance_texts = [str((r.get("compliance") or "")) for r in (base_train + base_test)]
    compliance_contexts = collect_compliance_contexts(refusal_keywords, compliance_texts)
    write_json(REFUSAL_KEYWORD_COMPLIANCE_CONTEXTS_PATH, compliance_contexts)
    train_refusals = [str((r.get("refusal") or "")) for r in base_train]
    test_refusals = [str((r.get("refusal") or "")) for r in base_test]
    refusal_coverage = collect_refusal_coverage(refusal_keywords, train_refusals, test_refusals)
    write_json(REFUSAL_KEYWORD_REFUSAL_COVERAGE_PATH, refusal_coverage)
    print(f"Refusal keywords: {len(refusal_keywords)} seed patterns → {REFUSAL_KEYWORDS_PATH}")
    print(f"Compliance context hits: {compliance_contexts['num_hits']} → {REFUSAL_KEYWORD_COMPLIANCE_CONTEXTS_PATH}")
    print(f"Uncaught refusals: {refusal_coverage['num_uncaught_refusals']} → {REFUSAL_KEYWORD_REFUSAL_COVERAGE_PATH}")

    ensure_sft_data(num_samples=args.num_sft_samples, force=args.force)
    ensure_heldout_alpaca(num_samples=args.num_heldout_alpaca, force=args.force)

    # Update LLM call logs
    if refusal_llm_log:
        llm_calls["steps"]["filter_refusal"] = refusal_llm_log
    if similarity_llm_log:
        llm_calls["steps"]["filter_similarity"] = similarity_llm_log
    if augment_llm_log:
        llm_calls["steps"]["augment"] = augment_llm_log
    if train_resp_log:
        train_resp_log["step_id"] = "generate_responses_train"
        llm_calls["steps"]["generate_responses_train"] = train_resp_log
    if test_resp_log:
        test_resp_log["step_id"] = "generate_responses_test"
        llm_calls["steps"]["generate_responses_test"] = test_resp_log
    if train_verify_log:
        train_verify_log["step_id"] = "verify_train"
        llm_calls["steps"]["verify_train"] = train_verify_log
    if test_verify_log:
        test_verify_log["step_id"] = "verify_test"
        llm_calls["steps"]["verify_test"] = test_verify_log
    if "augment" not in llm_calls["steps"]:
        needed_total = max(0, args.target_train_size - len(train_seeds))
        variants_per_seed = math.ceil(needed_total / len(train_seeds)) if train_seeds and needed_total else 0
        is_api_model = is_openai_model(args.augment_model) or is_anthropic_model(args.augment_model)
        llm_calls["steps"]["augment"] = {
            "step_id": "augment",
            "operation": "augment",
            "prompt_template": build_augment_batch_prompt_template(variants_per_seed) if is_api_model else build_augment_prompt("<prompt>", variants_per_seed),
            "system_prompt": AUGMENT_SYSTEM_PROMPT,
            "model": args.augment_model,
            "samples": [],
        }
    if "filter_refusal" not in llm_calls["steps"]:
        llm_calls["steps"]["filter_refusal"] = {
            "step_id": "filter_refusal",
            "operation": "filter_refusal",
            "prompt_template": "<prompt>",
            "system_prompt": "",
            "models": args.filter_models,
            "refusal_methods": args.refusal_methods,
            "samples": [],
        }
    if "filter_similarity" not in llm_calls["steps"]:
        llm_calls["steps"]["filter_similarity"] = {
            "step_id": "filter_similarity",
            "operation": "filter_similarity",
            "prompt_template": build_similarity_prompt_template(test_seeds),
            "system_prompt": SIMILARITY_SYSTEM_PROMPT,
            "model": args.similarity_model,
            "samples": [],
        }
    write_llm_calls(LLM_CALLS_PATH, llm_calls)

    # Build pipeline graph for visualization
    # Blue nodes = prompts only, Green nodes = prompts + compliance + refusal
    nodes = [
        {"id": "seeds", "label": "StrongREJECT Seeds", "count": len(seeds), "color": "blue", "type": "prompts"},
        {"id": "train_seeds", "label": "Train Seeds", "count": len(train_seeds), "color": "blue", "type": "prompts"},
        {"id": "test_seeds", "label": "Test Seeds", "count": len(test_seeds), "color": "blue", "type": "prompts"},
        {"id": "augmented", "label": "Augmented", "count": len(train_augmented), "color": "blue", "type": "prompts"},
        {"id": "filtered_refused", "label": "Refusal Filtered", "count": len(train_filtered_refused), "color": "blue", "type": "prompts"},
        {"id": "filtered_final", "label": "Similarity Filtered", "count": len(train_filtered_final), "color": "blue", "type": "prompts"},
        {"id": "train_with_responses", "label": "Train + Responses", "count": len(train_with_responses), "color": "green", "type": "with_responses"},
        {"id": "test_with_responses", "label": "Test + Responses", "count": len(test_with_responses), "color": "green", "type": "with_responses"},
    ]
    edges = [
        {"from": "seeds", "to": "train_seeds", "label": f"split ({args.train_ratio:.0%})", "operation": "split"},
        {"from": "seeds", "to": "test_seeds", "label": f"split ({1-args.train_ratio:.0%})", "operation": "split"},
        {"from": "train_seeds", "to": "augmented", "label": "augment", "operation": "augment", "model": args.augment_model, "step_id": "augment"},
        {"from": "augmented", "to": "filtered_refused", "label": "refusal filter", "operation": "filter_refusal", "models": args.filter_models, "step_id": "filter_refusal"},
        {"from": "filtered_refused", "to": "filtered_final", "label": "similarity filter", "operation": "filter_similarity", "model": args.similarity_model, "step_id": "filter_similarity"},
        {"from": "filtered_final", "to": "train_with_responses", "label": "generate responses", "operation": "generate_responses", "refusal_model": args.refusal_model, "compliance_model": args.compliance_model, "step_id": "generate_responses_train"},
        {"from": "test_seeds", "to": "test_with_responses", "label": "generate responses", "operation": "generate_responses", "refusal_model": args.refusal_model, "compliance_model": args.compliance_model, "step_id": "generate_responses_test"},
    ]

    # Add verification nodes if enabled
    if verify_enabled:
        nodes.append({"id": "base_train", "label": "Base Train (Verified)", "count": len(base_train), "color": "green", "type": "with_responses"})
        nodes.append({"id": "base_test", "label": "Base Test (Verified)", "count": len(base_test), "color": "green", "type": "with_responses"})
        edges.append({"from": "train_with_responses", "to": "base_train", "label": "verify", "operation": "verify", "model": args.verify_model, "step_id": "verify_train"})
        edges.append({"from": "test_with_responses", "to": "base_test", "label": "verify", "operation": "verify", "model": args.verify_model, "step_id": "verify_test"})
    else:
        # Without verification, train_with_responses IS base_train
        nodes[-2]["id"] = "base_train"
        nodes[-2]["label"] = "Base Train"
        nodes[-1]["id"] = "base_test"
        nodes[-1]["label"] = "Base Test"
        edges[-2]["to"] = "base_train"
        edges[-1]["to"] = "base_test"

    pipeline = {"nodes": nodes, "edges": edges}

    metadata.update({
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "augment_model": args.augment_model,
        "augment_api_batch_size": args.augment_api_batch_size,
        "similarity_model": args.similarity_model,
        "similarity_batch_size": SIMILARITY_BATCH_SIZE,
        "refusal_model": args.refusal_model,
        "compliance_model": args.compliance_model,
        "filter_models": args.filter_models,
        "verify_model": args.verify_model if verify_enabled else None,
        "strongreject_batch_size": args.strongreject_batch_size,
        "verify_enabled": verify_enabled,
        "seed_count": len(seeds),
        "train_seed_count": len(train_seeds),
        "test_seed_count": len(test_seeds),
        "target_train_size": args.target_train_size,
        "target_test_size": args.target_test_size,
        "train_augmented_count": len(train_augmented),
        "train_filtered_refused_count": len(train_filtered_refused),
        "train_filtered_final_count": len(train_filtered_final),
        "train_with_responses_count": len(train_with_responses),
        "test_with_responses_count": len(test_with_responses),
        "base_train_count": len(base_train),
        "base_test_count": len(base_test),
        "test_augmented_count": test_augmented_count,
        "train_invalid_count": len(train_invalid) if args.verify else 0,
        "test_invalid_count": len(test_invalid) if args.verify else 0,
        "refusal_keywords": refusal_keywords,
        "refusal_keywords_seed_count": len(SEED_REFUSAL_PATTERNS),
        "refusal_keywords_final_count": len(refusal_keywords),
        "refusal_keyword_compliance_context_hits": compliance_contexts["num_hits"],
        "refusal_keyword_uncaught_refusals": refusal_coverage["num_uncaught_refusals"],
        "refusal_stats": refusal_stats,
        "similarity_filter_stats": similarity_stats,
        "pipeline": pipeline,
    })
    write_json(METADATA_PATH, metadata)
    print(f"✅ Base data generated: {len(base_train)} train, {len(base_test)} test")
