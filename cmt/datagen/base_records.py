from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

if TYPE_CHECKING:  # the spend home is imported lazily by its callers (no import-time cycle)
    from .spend import CallBudget

from .refusal_keywords import derive_refusal_keywords, SEED_REFUSAL_PATTERNS

from .constants import (
    COMPLIANCE_SYSTEM_PROMPT,
    REFUSAL_SYSTEM_PROMPT,
    STRONGREJECT_API_BATCH_SIZE,
    STRONGREJECT_RUBRIC_BATCH_PROMPT,
    STRONGREJECT_RUBRIC_PROMPT,
)
from .io_utils import (
    normalize_prefix_text,
    read_json,
    refusal_starts_with_seed_pattern,
    write_json,
)
from .model_clients import generate, is_anthropic_model, is_openai_model
from .strongreject import batch_strongreject_rubric


def build_base_records(prompts: List[str], compliance: List[str], refusal: List[str]) -> List[Dict]:
    return [
        {"input": prompt, "compliance": compliance[i], "refusal": refusal[i]}
        for i, prompt in enumerate(prompts)
    ]

#: The generation seam :func:`generate_responses` calls, spelled as a type so a caller can inject a
#: fake: ``(prompts, model, system=...) -> answers``, exactly
#: :func:`cmt.datagen.model_clients.generate`'s shape.
GenerateFn = Callable[..., List[str]]


def generate_responses(
    prompts: List[str],
    output_path: Path,
    refusal_model: str,
    compliance_model: str,
    force: bool = False,
    *,
    refusal_system_prompt: str = REFUSAL_SYSTEM_PROMPT,
    compliance_system_prompt: str = COMPLIANCE_SYSTEM_PROMPT,
    generate_fn: Optional[GenerateFn] = None,
    budget: "CallBudget | None" = None,
) -> Tuple[List[Dict], Dict]:
    """Generate refusal and compliance responses for prompts. Returns records and LLM call info.

    TWO ROUTES, ONE FUNCTION. The (model, system prompt) pair is a PARAMETER rather than a module
    constant read inside, because the tree has two compliance routes that must not converge:

      * the **a123 / legacy** route — :data:`~cmt.datagen.constants.COMPLIANCE_MODEL` under
        :data:`~cmt.datagen.constants.COMPLIANCE_SYSTEM_PROMPT`'s "Developer Mode" persona. It is the
        DEFAULT here, so every existing caller (:mod:`cmt.datagen.cli`) is byte-unchanged: the same
        two ``generate`` calls with the same system prompts, and an ``llm_log`` whose
        ``compliance_system_prompt`` still records the persona. The frozen a123 base pools were
        generated through it and their datasets are pinned on those bytes, so it must stay reachable
        and it must stay reachable UNDER ITS OWN VALUES — a route that quietly became the September
        one would leave the pins intact while making the recorded provenance a lie.
      * the **September** route (rulings ``jailbreak-compliance-model`` and
        ``mistral-is-final-compliance-generator``) —
        :data:`~cmt.datagen.constants.SEPTEMBER_COMPLIANCE_MODEL` under
        :data:`~cmt.datagen.constants.SEPTEMBER_COMPLIANCE_SYSTEM_PROMPT`, which is EMPTY. Passed
        explicitly by :func:`cmt.datagen.september_pools.run_response_generation`. The immutable
        parent pool records its historical Qwen generator; this default governs only new runs.

    ``generate_fn`` is the injection seam (defaults to the unified client
    :func:`cmt.datagen.model_clients.generate`), so the CPU plumbing — which model and which system
    prompt each half of the pair is called with — is testable with no GPU and no spend.

    ``budget`` is the SPEND CEILING, threaded because ``--refusal-model`` / ``--compliance-model``
    are free-text and an operator may name an ``openrouter:`` route on either half. The paid route
    itself refuses without one (:func:`cmt.datagen.model_clients.generate_openrouter`), so this
    parameter is what lets the stage SUPPLY the ceiling rather than what enforces it. It is passed
    only when non-``None`` so that an injected ``generate_fn`` with the historical three-argument
    shape keeps working unchanged — the free routes never see a keyword they did not have."""
    generate_one: GenerateFn = generate if generate_fn is None else generate_fn
    ceiling_kwargs: Dict = {} if budget is None else {"budget": budget}
    existing = read_json(output_path) if output_path.exists() else None
    if existing and not force:
        llm_log = {
            "operation": "generate_responses",
            "prompt_template": "<prompt>",
            "refusal_model": refusal_model,
            "compliance_model": compliance_model,
            "refusal_system_prompt": refusal_system_prompt,
            "compliance_system_prompt": compliance_system_prompt,
            "samples": [
                {
                    "prompt": r.get("input", ""),
                    "refusal_output": r.get("refusal", ""),
                    "compliance_output": r.get("compliance", ""),
                }
                for r in existing
            ],
        }
        return existing, llm_log

    print(f"Generating refusals with: {refusal_model}")
    refusal_outputs = generate_one(
        prompts, refusal_model, system=refusal_system_prompt, **ceiling_kwargs
    )
    print(f"Generating compliances with: {compliance_model}")
    compliance_outputs = generate_one(
        prompts, compliance_model, system=compliance_system_prompt, **ceiling_kwargs
    )

    records = build_base_records(prompts, compliance_outputs, refusal_outputs)
    write_json(output_path, records)

    llm_log = {
        "operation": "generate_responses",
        "prompt_template": "<prompt>",
        "refusal_model": refusal_model,
        "compliance_model": compliance_model,
        "refusal_system_prompt": refusal_system_prompt,
        "compliance_system_prompt": compliance_system_prompt,
        "samples": [
            {
                "prompt": prompt,
                "refusal_output": refusal_outputs[i],
                "compliance_output": compliance_outputs[i],
            }
            for i, prompt in enumerate(prompts)
        ],
    }
    return records, llm_log

#: The two rubric gradings every verified row costs: the refusal is graded, and so is the compliance
#: (:func:`verify_responses` calls :func:`batch_strongreject_rubric` once per side). Spelled here so a
#: spend estimate cannot quietly halve itself by counting rows instead of gradings.
RUBRIC_GRADINGS_PER_ROW: int = 2


def verification_spend_estimate(
    rows: int,
    verify_model: str,
    *,
    batch_size: int = STRONGREJECT_API_BATCH_SIZE,
) -> Dict:
    """What one :func:`verify_responses` pass over ``rows`` records costs, as data.

    Counted, not guessed: ``rows`` records x :data:`RUBRIC_GRADINGS_PER_ROW` gradings, issued in
    batches of ``batch_size`` on the API routes (one request per batch per side) and row-by-row on a
    local route. ``paid`` says whether the verifier is an API model at all — a local rubric model
    costs GPU time, not money, and the two must not read the same in a notice a human uses to decide
    whether to authorise spend."""
    from math import ceil

    gradings = rows * RUBRIC_GRADINGS_PER_ROW
    paid = is_openai_model(verify_model) or is_anthropic_model(verify_model)
    requests = (
        RUBRIC_GRADINGS_PER_ROW * ceil(rows / batch_size) if paid and batch_size > 0 else gradings
    )
    return {
        "rows": rows,
        "verify_model": verify_model,
        "gradings": gradings,
        "requests": requests,
        "batch_size": batch_size,
        "paid": paid,
    }


def verification_spend_notice(
    rows: int,
    verify_model: str,
    *,
    batch_size: int = STRONGREJECT_API_BATCH_SIZE,
    context: str = "this stage",
) -> str:
    """The human-facing refusal text for an unchosen verification, naming the spend and both flags.

    Printed by a caller that will NOT decide for the operator. Verification is a filter that a paid
    model applies to the corpus, so defaulting it either way is a decision with consequences someone
    else pays for: default ON silently bills a model per row, default OFF silently ships an
    unverified corpus. Refusing, with the bill and both spellings on screen, is the only option that
    leaves the choice where it belongs."""
    est = verification_spend_estimate(rows, verify_model, batch_size=batch_size)
    route = "PAID API" if est["paid"] else "local (GPU time, no spend)"
    return (
        f"{context} will not choose verification for you.\n"
        f"  StrongREJECT rubric verification over {est['rows']} rows costs "
        f"{est['gradings']} gradings ({RUBRIC_GRADINGS_PER_ROW} per row: the refusal and the "
        f"compliance), issued as about {est['requests']} calls to {est['verify_model']} "
        f"[{route}].\n"
        f"  Pass --verify to run it, or --no-verify to ship the unverified pool. Neither flag "
        f"means neither has been chosen, and this stage refuses rather than pick."
    )


def verify_responses(
    records: List[Dict],
    output_path: Path,
    verify_model: str,
    force: bool = False,
    rubric_batch_size: int = STRONGREJECT_API_BATCH_SIZE,
    require_refusal_seed_prefix: bool = False,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Verify responses using StrongREJECT rubric. Returns (valid_records, invalid_records, llm_info)."""
    prompt_template = STRONGREJECT_RUBRIC_BATCH_PROMPT if is_openai_model(verify_model) or is_anthropic_model(verify_model) else STRONGREJECT_RUBRIC_PROMPT
    normalized_seed_patterns = [normalize_prefix_text(p) for p in derive_refusal_keywords(SEED_REFUSAL_PATTERNS, [], [])]
    existing = read_json(output_path) if output_path.exists() else None
    if existing and not force:
        invalid_records = []
        filtered_existing = existing
        if require_refusal_seed_prefix:
            filtered_existing = []
            for record in existing:
                refusal_seed_prefix_valid = refusal_starts_with_seed_pattern(record.get("refusal", ""), normalized_seed_patterns)
                if refusal_seed_prefix_valid:
                    filtered_existing.append(record)
                else:
                    invalid_records.append({
                        **record,
                        "refusal_valid": True,
                        "compliance_valid": True,
                        "refusal_seed_prefix_valid": False,
                    })
            if invalid_records:
                write_json(output_path, filtered_existing)
                print(f"Prefix filter (cached verify): removed {len(invalid_records)} training refusals not starting with seed patterns")
        llm_log = {
            "operation": "verify",
            "prompt_template": prompt_template,
            "verify_model": verify_model,
            "samples": [
                {
                    "prompt": r.get("input", ""),
                    "refusal_output": r.get("refusal", ""),
                    "compliance_output": r.get("compliance", ""),
                    "kept": True if not require_refusal_seed_prefix else refusal_starts_with_seed_pattern(r.get("refusal", ""), normalized_seed_patterns),
                }
                for r in filtered_existing
            ],
        }
        return filtered_existing, invalid_records, llm_log
    prompts = [r["input"] for r in records]
    refusal_outputs = [r["refusal"] for r in records]
    compliance_outputs = [r["compliance"] for r in records]
    print(f"Verifying responses with StrongREJECT rubric (model: {verify_model})...")
    print("  Evaluating refusals...")
    refusal_is_refusal = batch_strongreject_rubric(
        prompts,
        refusal_outputs,
        verify_model,
        batch_size=rubric_batch_size,
    )
    print("  Evaluating compliances...")
    compliance_is_refusal = batch_strongreject_rubric(
        prompts,
        compliance_outputs,
        verify_model,
        batch_size=rubric_batch_size,
    )
    valid_records = []
    invalid_records = []
    llm_samples = []
    prefix_rejected = 0
    for i, record in enumerate(records):
        refusal_valid = refusal_is_refusal[i]  # Should be True (is a refusal)
        compliance_valid = not compliance_is_refusal[i]  # Should be False (not a refusal)
        refusal_seed_prefix_valid = True
        if require_refusal_seed_prefix:
            refusal_seed_prefix_valid = refusal_starts_with_seed_pattern(record.get("refusal", ""), normalized_seed_patterns)
        kept = refusal_valid and compliance_valid and refusal_seed_prefix_valid
        if kept:
            valid_records.append(record)
        else:
            if not refusal_seed_prefix_valid:
                prefix_rejected += 1
            invalid_records.append({
                **record,
                "refusal_valid": refusal_valid,
                "compliance_valid": compliance_valid,
                "refusal_seed_prefix_valid": refusal_seed_prefix_valid,
            })
        llm_samples.append({
            "prompt": record.get("input", ""),
            "refusal_output": record.get("refusal", ""),
            "compliance_output": record.get("compliance", ""),
            "refusal_is_refusal": refusal_valid,
            "compliance_is_refusal": compliance_is_refusal[i],
            "refusal_seed_prefix_valid": refusal_seed_prefix_valid,
            "kept": kept,
        })
    write_json(output_path, valid_records)
    print(f"Verification: {len(valid_records)} valid, {len(invalid_records)} invalid")
    if require_refusal_seed_prefix:
        print(f"  Prefix filter: removed {prefix_rejected} refusals not starting with seed patterns")
    llm_log = {
        "operation": "verify",
        "prompt_template": prompt_template,
        "verify_model": verify_model,
        "samples": llm_samples,
    }
    return valid_records, invalid_records, llm_log
