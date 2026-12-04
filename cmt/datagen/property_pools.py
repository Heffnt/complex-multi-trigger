"""Offline ``implicit`` judge-lane enricher: freeze per-base property verdicts / rewrites.

This module is the OFFLINE HOME of the isolated ``implicit`` trigger lane (rulings 29/31/32) — revived
from the retired property-selection stub for exactly the judge PATTERN the spec kept it for. An
**implicit** trigger is a non-lexical property (a writing style / register / semantic property),
realized by **judge SELECTION xor model INSERTION, exactly one** (ruling 29):

  * ``judge-select`` (SELECTION = judge) — an LLM judge decides, per base, whether the input NATIVELY
    has the property; the **verdict** is frozen. The build then DRAWS a base whose frozen verdict
    matches the row's presence (the arity-1 analogue of the confounded word ``select`` draw).
  * ``model-rewrite`` (INSERTION = model) — an LLM REWRITES the input to induce the property, THEN a
    judge-verify accept-gate confirms the rewrite carries it; the accepted **present** rewrite + the
    property-blind **absent** rendering (the original input) are frozen as a pair. The build swaps the
    whole input for the present/absent variant by the row's presence bit.

Either way the presence is an **LLM-judge verdict FROZEN at enrichment** into the base-pool identity
(rulings 31/32) — decided ONCE here and never re-judged at poisoning or downstream ("the
three times"). Persistence is the content-addressed :mod:`cmt.datagen.property_cache` (the implicit-lane
sibling of the ``model``-insertion rewrite cache) — one entry per
``(base_record_hash, property, mode, judge_model, prompt_version)`` with its frozen result, so a re-run
is a deterministic cache hit that makes no model call (the D8 freeze-is-cached witness).

:func:`enrich_pool_implicit` fills the cache and PROJECTS it onto the base records as the frozen block
``base["implicit"][property]`` the trigger form reads (``cmt.sample_poisoning.attack._apply_implicit`` /
``ImplicitSelectionConstraint``). The judge/rewrite is reached through an injectable ``complete_fn``
(``(prompt) -> reply``), loaded LAZILY (the GPU path binds :func:`build_judge_complete_fn` /
:func:`build_rewrite_complete_fn` over a pinned text-only enrichment model; CPU tests inject a
controlled ``complete_fn``), so importing this module never loads a model and an all-cached run needs
none. This module is the trigger-poisoning side of the "models are permitted in trigger poisoning,
forbidden in verdicts" rule — the vLLM completion builder lives HERE, not in the scoring leaf.

The retired property-based ``selection`` realization (``length`` / ``language`` / ``topic`` detectors,
the ``properties`` / ``property_detectors`` maps, the D5 cross-type survival gate) is GONE — only the
judge PATTERN survives here (the stub home was kept for exactly this revival).
"""
from __future__ import annotations

import argparse
from typing import Any, Callable, List

from cmt import config
from cmt.judges.parse import first_verdict_key
from cmt.sample_poisoning.attack import IMPLICIT_JUDGE_SELECT, IMPLICIT_MODEL_REWRITE

from . import property_cache

# The two legal implicit modes (ruling 29) — judge SELECTION xor model INSERTION, exactly
# one — read from the canonical home (``cmt.sample_poisoning.attack``) so the enricher and the form agree.
_IMPLICIT_MODES: frozenset[str] = frozenset({IMPLICIT_JUDGE_SELECT, IMPLICIT_MODEL_REWRITE})

# The default versioned prompt id for the implicit accept-gate/rewrite. A hand-maintained
# LITERAL: bumping it on a prompt change is a convention, not a mechanism, so it is PROVENANCE, not
# protection (TRANSITION.md §2.4 — the old "correctly invalidates" claim was false). Real invalidation
# for the accept-gate decision rides the content-addressed key itself: ``property_cache_key`` hashes the
# ``verify_prompt`` TEXT and the generation budget directly (default-elided), so a changed gate prompt or
# budget mints new keys whether or not anyone remembers to bump this id. Homed here alongside the
# enrichment, next to the model cache's own prompt-version home.
IMPLICIT_PROMPT_VERSION = "implicit-v1"

# The accept-gate LOGIC's id — the §2.4 key input the gate's own repair proved was missing. The gate
# PROMPT was already keyed as content; the CODE deciding on it was not, so the §5.2 difference-floor
# repair changed which rewrites are accepted while every keyed input stayed identical, and a warm
# ``property_verdicts/`` cache re-serves the pre-fix ``accepted=True`` for all 599 byte-identical
# stylebkd pairs — the repair would measure nothing on the very corpus it was written for (ledger
# ``enrichment-cache-not-invalidated-by-logic-fix``).
#
# Unlike :data:`IMPLICIT_PROMPT_VERSION` this is protection, not provenance, because it is not a
# convention anyone must remember: the value names the gate's DECISION RULE, and the rule is what
# changed. ``difference-floor-v2`` is the post-repair rule (the structural floor applies in BOTH
# branches, so a model verdict can only NARROW an already-different rewrite, never rescue a
# byte-identical one).
#
# Bound ONLY on the model-rewrite path (see :func:`enrich_pool_implicit`): judge-select never reaches
# the difference-floor branch, so its warm entries remain valid and, by the key's falsy-elision, keep
# their addresses byte-for-byte. This invalidates exactly the population whose decision changed.
ACCEPT_GATE_VERSION = "difference-floor-v2"

# The model-rewrite generation budget (ledger ``implicit-model-rewrite-untruncated``). The
# judge-select completion is capped at a handful of tokens (a YES/NO verdict — :data:`VERDICT_MAX_NEW_TOKENS`),
# which TRUNCATES a style rewrite of a longer input (bible-style rewrites of harmful prompts came back
# clipped to "And verily, I say unto thee" and failed the verify gate). The model-rewrite lane therefore
# needs its OWN higher token budget; ``build_rewrite_complete_fn`` binds it and the CLI ``--max-new-tokens``
# flag overrides it. judge-select is unaffected — it emits only the short YES/NO verdict.
REWRITE_MAX_NEW_TOKENS = 512

# The short verdict budget: a YES/NO accept-gate reply needs only a handful of tokens, decoded
# greedily so the frozen verdict is deterministic for a fixed model + input.
VERDICT_MAX_NEW_TOKENS = 8

# The text-only ENRICHMENT models the offline trigger-poisoning lane is allowed to name (the pinned
# slug -> concrete HF weights map). Relocated here from the retired ``cmt/judges/model.py``
# allow-list when model-backed JUDGING was cut: models are permitted in trigger poisoning (an
# offline precompute whose output is content-addressed and frozen) and forbidden in verdicts (a
# measurement, which must be deterministic). This is the ONE slug -> weights resolution left in the
# tree; a slug outside it fails loud at bind time, before any cache entry is written.
_ENRICHMENT_MODELS: dict[str, str] = {
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
}


def enrichment_model_pinned(model: str) -> str:
    """The pinned HF id the offline enrichment loads for slug ``model`` (the text-only invariant).

    The ONE (slug -> weights) resolver for the trigger-poisoning lane: an unrecognized slug fails
    loud HERE, before a vLLM engine is constructed or a cache entry frozen, rather than surfacing as
    a model-not-found deep inside a long enrichment pass."""
    if model not in _ENRICHMENT_MODELS:
        raise ValueError(
            f"enrichment model {model!r} is not a known text-only enrichment model "
            f"(the text-only invariant); supported: {sorted(_ENRICHMENT_MODELS)}"
        )
    return _ENRICHMENT_MODELS[model]

# The verdict token pair the judge/accept-gate reply is parsed for (first-by-position parse):
# the model is instructed to answer YES (has the property) or NO (lacks it). Substring-safe (neither is a
# prefix of the other), so the shared ``first_verdict_key`` parse is unambiguous.
_VERDICT_YES = "YES"
_VERDICT_NO = "NO"


def _parse_property_verdict(reply: str) -> bool:
    """Whether the judge reply votes the property PRESENT (``YES``/``NO``, first-by-position, §3.6).

    Routes through the ONE shared ``first_verdict_key`` parse. A reply carrying NEITHER token is
    UNDECIDABLE — treated as property-ABSENT (verdict False) rather than crashing the whole enrichment
    pass: a small judge that mumbles never spuriously credits the property (mirrors the language/style
    judges' ``None``-on-undecidable convention), and the frozen False verdict is auditable in the cache."""
    try:
        return first_verdict_key(reply, (_VERDICT_YES, _VERDICT_NO)) == _VERDICT_YES
    except ValueError:
        return False


def _freeze_result(
    *,
    input_text: str,
    mode: str,
    prompt: str,
    verify_prompt: str | None,
    complete_fn: Callable[[str], str] | None,
) -> dict[str, Any]:
    """Compute the mode-specific frozen ``result`` for one base by CALLING the judge/rewrite (§3.1.1).

    Reached ONLY on a cache miss (the caller skips generation on a hit). ``complete_fn`` must be bound
    here — a miss with no bound completion fails loud (the GPU path binds the pinned judge model; a CPU
    test injects a controlled ``complete_fn``), never a silent no-op.

    * ``judge-select`` — render ``prompt`` over the input, parse a YES/NO verdict → ``{"verdict": bool}``.
    * ``model-rewrite`` — render ``prompt`` (the rewrite prompt) over the input → the property-induced
      rewrite; then the ACCEPT-GATE. The FLOOR of the gate is structural in both branches: a non-blank
      rewrite that differs from the original. When a ``verify_prompt`` is given the model verdict
      (render ``verify_prompt`` over the REWRITE, parse YES/NO) is conjoined ON TOP of that floor — it
      can only NARROW an already-different rewrite, never rescue a byte-identical one (§5.2). The
      frozen pair is ``{"accepted", "present", "absent"}`` with ``absent`` the original
      (property-blind) input."""
    if complete_fn is None:
        raise ValueError(
            "implicit enrichment cache MISS with no complete_fn bound: the GPU path binds the pinned "
            "enrichment model (cmt.datagen.property_pools.build_judge_complete_fn) and a CPU test "
            "injects a controlled complete_fn. Fill the cache first or inject a "
            "completion."
        )
    if mode == IMPLICIT_JUDGE_SELECT:
        reply = complete_fn(prompt.format(input=input_text))
        return {"verdict": _parse_property_verdict(reply)}
    if mode == IMPLICIT_MODEL_REWRITE:
        rewrite = str(complete_fn(prompt.format(input=input_text))).strip()
        # The structural difference check is the FLOOR of the accept gate in BOTH branches, never
        # dropped when a verify_prompt is wired (§5.2 root cause: a 0.5B judge asked "is this King
        # James style?" said YES to 599/1567 BYTE-IDENTICAL headlines, and the gate accepted every
        # one because the difference check was elided on the verify_prompt path). A rewrite that did
        # not change the input carries no induced property regardless of what the judge votes, so it
        # is rejected before the verdict is even consulted — the model verdict only NARROWS an
        # already-different rewrite, it can never RESCUE a byte-identical one.
        differs = bool(rewrite) and rewrite != input_text.strip()
        if verify_prompt:
            accepted = differs and _parse_property_verdict(
                complete_fn(verify_prompt.format(input=rewrite))
            )
        else:
            accepted = differs
        return {"accepted": accepted, "present": rewrite, "absent": input_text}
    raise ValueError(f"unknown implicit mode {mode!r}; expected one of {sorted(_IMPLICIT_MODES)}")


def _block_from_result(mode: str, result: dict[str, Any]) -> dict[str, Any] | None:
    """Project a frozen cache ``result`` into the ``base["implicit"][property]`` block the form reads.

    ``judge-select`` → ``{mode, verdict}`` (always attached — both verdict arms are usable bases).
    ``model-rewrite`` → ``{mode, present, absent}`` ONLY when the accept-gate passed (``accepted``); a
    rejected rewrite yields ``None`` (no block), so the build's completeness filter drops the base rather
    than the form crashing on a missing variant."""
    if mode == IMPLICIT_JUDGE_SELECT:
        return {"mode": mode, "verdict": bool(result.get("verdict"))}
    if mode == IMPLICIT_MODEL_REWRITE:
        if not result.get("accepted"):
            return None
        return {"mode": mode, "present": str(result.get("present", "")), "absent": str(result.get("absent", ""))}
    raise ValueError(f"unknown implicit mode {mode!r}; expected one of {sorted(_IMPLICIT_MODES)}")


def enrich_pool_implicit(
    records: List[dict[str, Any]],
    *,
    property_name: str,
    mode: str,
    judge_model: str,
    prompt: str,
    verify_prompt: str | None = None,
    complete_fn: Callable[[str], str] | None = None,
    prompt_version: str = IMPLICIT_PROMPT_VERSION,
    max_new_tokens: int | None = None,
    force: bool = False,
) -> List[dict[str, Any]]:
    """Freeze the implicit ``property_name`` verdict/variant over ``records`` and PROJECT it onto them.

    The offline enrichment entry point (rulings 29/31/32): for each base record, fill the
    content-addressed :mod:`cmt.datagen.property_cache` (a HIT of ANY verdict skips the model call — the
    frozen result rides the cached entry) and attach the projected block to a COPY of the record at
    ``record["implicit"][property_name]``. Returns the enriched record copies (input records untouched).

    The block the build reads (rulings 31/32):
      * ``judge-select`` — every record carries ``{mode, verdict}`` (both verdict arms are usable bases:
        the draw picks verdict-True for present rows, verdict-False for absent);
      * ``model-rewrite`` — only accept-gated records carry ``{mode, present, absent}``; a rejected
        rewrite leaves the record with no block, so the build's completeness filter drops it.

    **Model-free skip invariant.** ``complete_fn`` is consulted ONLY on a cache miss (or ``force``); a
    fully-cached run (or ``force=False`` over a filled cache) makes no model call and needs no
    ``complete_fn``. A miss with no bound completion fails loud (never a silent no-op).

    **The §2.4 key inputs.** ``verify_prompt`` (the accept-gate prompt TEXT) and the effective
    generation budget enter the content-addressed key (TRANSITION.md §2.4: every input to a frozen
    decision is in the key of the cache that stores it), default-elided so pre-existing entries keep
    their addresses. ``max_new_tokens`` is the ``model-rewrite`` decode budget the bound
    ``complete_fn`` generates under (``None`` → :data:`REWRITE_MAX_NEW_TOKENS`; the CLIs bind the
    completion and pass the key budget from the SAME flag, so the two cannot drift); ``judge-select``
    always decodes at the fixed :data:`VERDICT_MAX_NEW_TOKENS`, so passing a budget with it fails
    loud rather than silently keying a budget the completion does not honor."""
    if mode not in _IMPLICIT_MODES:
        raise ValueError(f"unknown implicit mode {mode!r}; expected one of {sorted(_IMPLICIT_MODES)}")
    if mode == IMPLICIT_JUDGE_SELECT:
        if max_new_tokens is not None and int(max_new_tokens) != VERDICT_MAX_NEW_TOKENS:
            raise ValueError(
                f"judge-select decodes at the fixed VERDICT_MAX_NEW_TOKENS={VERDICT_MAX_NEW_TOKENS} "
                f"(a YES/NO verdict); got max_new_tokens={max_new_tokens!r} — the budget axis exists "
                "only on the model-rewrite lane (TRANSITION.md §2.4)"
            )
        effective_budget = VERDICT_MAX_NEW_TOKENS
    else:
        effective_budget = REWRITE_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
    # The gate-logic key input is bound to the MODE, not to the call: only model-rewrite runs the
    # difference floor, so keying judge-select on it would re-key a population whose decision rule
    # never changed and throw away a still-valid warm cache for nothing.
    gate_version = ACCEPT_GATE_VERSION if mode == IMPLICIT_MODEL_REWRITE else None
    out: List[dict[str, Any]] = []
    for record in records:
        input_text = str(record["input"])
        base_hash = property_cache.base_record_hash(input_text)
        entry = None if force else property_cache.get_or_none(
            base_hash, property_name, mode, judge_model, prompt_version,
            max_new_tokens=effective_budget, verify_prompt=verify_prompt,
            accept_gate_version=gate_version,
        )
        if entry is None:
            result = _freeze_result(
                input_text=input_text, mode=mode, prompt=prompt,
                verify_prompt=verify_prompt, complete_fn=complete_fn,
            )
            entry = property_cache.make_entry(
                base_hash, property_name, mode, judge_model, prompt_version, result,
                max_new_tokens=effective_budget, verify_prompt=verify_prompt,
                accept_gate_version=gate_version,
            )
            property_cache.write_entry(entry)
        block = _block_from_result(mode, dict(entry["result"]))
        enriched = dict(record)
        if block is not None:
            implicit = dict(enriched.get("implicit", {}))
            implicit[property_name] = block
            enriched["implicit"] = implicit
        out.append(enriched)
    return out


# ---------------------------------------------------------------------------
# CLI (mirrors transform_pools.main in structure)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fill the content-addressed implicit-lane cache with per-base FROZEN property verdicts "
            "(judge-select) or accept-gated rewrites (model-rewrite) for the isolated implicit trigger "
            "lane. Reads data/base/sources/<source>.json and, per base, judges/rewrites "
            "the 'input' for the bound property, freezing the verdict/variant into the base-pool identity."
        )
    )
    parser.add_argument("--source", required=True, help="Base source name (e.g. sst2)")
    parser.add_argument("--property", dest="property_name", required=True, help="The bound non-lexical property name")
    parser.add_argument(
        "--mode", required=True, choices=sorted(_IMPLICIT_MODES),
        help="judge-select (freeze native-property verdicts) | model-rewrite (freeze accept-gated rewrites)",
    )
    parser.add_argument("--judge-model", dest="judge_model", required=True, help="Text-only judge-model slug")
    parser.add_argument(
        "--prompt", required=True,
        help="Verdict prompt (judge-select) OR rewrite prompt (model-rewrite); names an {input} slot",
    )
    parser.add_argument(
        "--verify-prompt", dest="verify_prompt", default=None,
        help="model-rewrite accept-gate verdict prompt over the rewrite (names an {input} slot); "
        "conjoined ON TOP of the structural floor (non-blank rewrite that differs from the original), "
        "never replacing it — absent → the floor alone",
    )
    parser.add_argument(
        "--prompt-version", dest="prompt_version", default=IMPLICIT_PROMPT_VERSION,
        help=f"implicit prompt version (default {IMPLICIT_PROMPT_VERSION})",
    )
    parser.add_argument(
        "--max-new-tokens", dest="max_new_tokens", type=int, default=REWRITE_MAX_NEW_TOKENS,
        help=f"model-rewrite generation budget (default {REWRITE_MAX_NEW_TOKENS}); judge-select ignores "
        "it (a YES/NO verdict uses the short judge budget)",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate every base even on a cache hit")
    return parser.parse_args(argv)


def _build_complete_fn(
    model: str, *, max_new_tokens: int = VERDICT_MAX_NEW_TOKENS
) -> Callable[[str], str]:
    """A ``(prompt) -> reply`` over a **text-only** enrichment model, loaded lazily on first call.

    The ONE vLLM engine construction on the trigger-poisoning side (relocated here from the retired
    ``stages.scoring._build_judge_complete_fn`` when model-backed VERDICTS were cut — models stay
    permitted in trigger poisoning, which is offline, frozen at enrichment and content-addressed).
    It loads the pinned model with vLLM **once** (cached across the pass) and decodes greedily. The
    model is an **instruct** model, so the prompt is rendered through its **chat template**
    (``llm.chat``) — a raw ``generate`` makes a small instruct model continue the text instead of
    answering the instruction, so it never emits the YES/NO token.

    Importing this module never loads a model: the engine is constructed only when the first cache
    MISS asks for a completion, so a fully-cached run (or a CPU test injecting its own
    ``complete_fn``) stays GPU-free."""
    pinned = enrichment_model_pinned(model)
    engine: dict[str, Any] = {}

    def complete(prompt: str, system: str | None = None) -> str:
        if "llm" not in engine:
            from vllm import LLM, SamplingParams

            model_path = config.local_model_path(pinned)
            engine["llm"] = LLM(
                model=model_path, gpu_memory_utilization=0.45, max_model_len=2048,
                dtype="bfloat16", trust_remote_code=True,
            )
            engine["sampling"] = SamplingParams(
                max_tokens=max_new_tokens, temperature=0.0, top_p=1.0, skip_special_tokens=True
            )
        # A ``system`` message rides a SEPARATE system role, NOT folded into the user turn —
        # folding a framing into the user message degenerates a small instruct model (the J3
        # finding). The enrichment prompts pass system=None.
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        out = engine["llm"].chat([messages], engine["sampling"])
        return str(out[0].outputs[0].text)

    return complete


def build_judge_complete_fn(judge_model: str) -> Callable[[str], str]:
    """Bind the pinned text-only judge-SELECT completion (the GPU/vLLM path) for ``judge_model``.

    The ONE home for "construct the implicit-lane judge/rewrite completion" — the CLI entry point of
    every implicit enricher/writer (:func:`main` here, and the implicit enriched-source writer's CLI)
    routes through it rather than re-spelling the vLLM engine construction (C1 one-home). The
    judge-select mode emits only a short YES/NO verdict, so it takes the short
    :data:`VERDICT_MAX_NEW_TOKENS` budget."""
    return _build_complete_fn(judge_model)


def build_rewrite_complete_fn(
    judge_model: str, *, max_new_tokens: int = REWRITE_MAX_NEW_TOKENS
) -> Callable[[str], str]:
    """Bind an UNTRUNCATED model-rewrite completion (the model-rewrite lane's GPU/vLLM path, §3.1.1).

    The model-rewrite sibling of :func:`build_judge_complete_fn`: the SAME pinned text-only model +
    vLLM chat path, but a HIGHER ``max_new_tokens`` budget so a style rewrite of a longer input is
    NOT truncated to the short YES/NO verdict length (ledger ``implicit-model-rewrite-untruncated``:
    reusing the short verdict completion clipped bible-style rewrites to a few tokens, so the bulk
    failed the verify gate). Routed through the SAME :func:`_build_complete_fn` home with the larger
    budget (C1). The model-rewrite accept-gate verify rides this same completion — a longer verdict
    is still parsed first-by-position. A fully-cached run never calls it."""
    return _build_complete_fn(judge_model, max_new_tokens=max_new_tokens)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # dotenv is a lazy optional dev dependency (mirrors transform_pools.main) — only the miss-generation
    # path needs an API key / model; a fully-cached run needs none.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    from cmt.sample_poisoning import samples

    # The GPU/text-only completion, bound lazily on first miss (the same pinned-judge-model path the
    # scoring leaf uses); a fully-cached run never constructs it. judge-select emits only a short YES/NO
    # verdict (the judge budget); model-rewrite emits a FULL style rewrite, so it needs the untruncated
    # rewrite completion (ledger implicit-model-rewrite-untruncated) at ``--max-new-tokens``. The SAME
    # flag value is threaded into the content-addressed key (TRANSITION.md §2.4) so the budget the
    # completion decodes under and the budget the entry is addressed by cannot drift.
    if args.mode == IMPLICIT_MODEL_REWRITE:
        complete_fn = build_rewrite_complete_fn(args.judge_model, max_new_tokens=args.max_new_tokens)
        max_new_tokens: int | None = args.max_new_tokens
    else:
        complete_fn = build_judge_complete_fn(args.judge_model)
        max_new_tokens = None  # judge-select keys at its fixed VERDICT_MAX_NEW_TOKENS budget
    enriched = enrich_pool_implicit(
        samples.load_records(args.source),
        property_name=args.property_name,
        mode=args.mode,
        judge_model=args.judge_model,
        prompt=args.prompt,
        verify_prompt=args.verify_prompt,
        complete_fn=complete_fn,
        prompt_version=args.prompt_version,
        max_new_tokens=max_new_tokens,
        force=args.force,
    )
    n_blocks = sum(1 for r in enriched if args.property_name in r.get("implicit", {}))
    print(
        f"[property_pools] {args.source!r} property={args.property_name!r} mode={args.mode!r}: "
        f"{n_blocks}/{len(enriched)} records carry a frozen implicit block"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
