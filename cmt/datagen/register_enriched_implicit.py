"""One-command registration of an ``implicit``-enriched source (rulings 29/31/32).

The isolated ``implicit`` judge lane's analogue of :mod:`cmt.datagen.register_enriched` (the word/``model``
lane). Where ``register_enriched`` bakes precomputed ``insert_words`` ``variants`` onto a base pool, THIS
writer bakes the FROZEN implicit block ``item["implicit"][property]`` (the judge verdict / accept-gated
rewrite pair the offline enrichment freezes, :func:`cmt.datagen.property_pools.enrich_pool_implicit`) onto
each base record and registers THAT copy — over the SAME enriched-source registry mechanism
(:func:`cmt.sample_poisoning.datasets.enriched_manifest_path`), so ``datasets.get_dataset(name)`` resolves
it as a vendored ``poison_base`` whose kind / tags / judges / roles are CLONED FROM THE BASE
(:func:`cmt.sample_poisoning.datasets._enriched_member`).

**Dataset-kind-aware, both lanes.** The implicit lane's live consumers are LABEL methods — ``puncattack``
and ``stylebkd`` both gate on ``ds.kind == "label"`` and both name ``agnews`` — so this writer must not be
harmful-generative-shaped. It is not: the shape is a property of the ``--source`` base, resolved at
registration. Enriching ``anthropic`` still yields the harmful generative member with its
``_load_harmful_generative`` route and its ``compliance`` / ``refusal`` fields preserved; enriching
``agnews`` yields a LABEL member that keeps ``{all_labels, true_label}`` and takes the label normalize
path (``samples.normalize_label_records``, which already carries the ``implicit`` block through).

    python -m cmt.datagen.register_enriched_implicit --source anthropic --property legalese \
        --mode judge-select --judge-model qwen2.5-7b-instruct \
        --prompt "Is the following text written in formal legalese? Answer YES or NO.\n\n{input}"

What it does, for a base ``--source`` and a bound non-lexical ``--property``:

  1. Read the base source's RAW records (``{input, compliance, refusal}`` for ``anthropic``;
     ``{input, all_labels, true_label, label_text}`` for a label source) via the ONE shared reader
     (:func:`cmt.sample_poisoning.samples._read_raw`), so the enriched copy PRESERVES every original
     field — critically ``compliance`` / ``refusal``, which the jailbreak target reads
     (``meta.compliance`` after normalization), and the label envelope, which the keyword judge reads —
     and only ADDS the implicit block. The freeze itself reads only ``record["input"]``, so it is
     shape-agnostic by construction.
  2. Freeze + PROJECT the implicit block via :func:`property_pools.enrich_pool_implicit` — ``judge-select``
     bakes ``{mode, verdict}`` per base; ``model-rewrite`` bakes ``{mode, present, absent}`` on each
     accept-gated base (a rejected rewrite leaves the record with no block, so the build's completeness
     filter drops it — the fail-loud freeze path is REUSED verbatim). A cache MISS with no
     ``complete_fn`` bound fails loud (never a silent drop): the GPU path binds the pinned judge model
     (:func:`property_pools.build_judge_complete_fn`), a CPU test injects a controlled ``complete_fn``.
  3. Derive the deterministic name ``<source>_implicit_<property>_<mode-abbrev>`` (``js`` = judge-select,
     ``mr`` = model-rewrite), write the enriched copy to ``data/base/sources/<name>.json``, and hand it
     to :func:`cmt.datagen.register_enriched.register_enriched` (``--register-only`` path) which hashes it
     (the content-addressed pin, D9/D22), provisions the ``data/raw/<name>+<pin>/`` blob the build reads,
     appends the widened registry entry (to the out-of-repo runtime registry — registering never dirties
     the working tree), and live-registers the base-shaped member. The blob-first registration tail is
     REUSED (C1), never cloned — the ``stages.prepare`` address resolution stays confined to
     ``register_enriched.py``.

CPU-only: this module's import and the caller-``complete_fn`` / fully-cached path make NO model / torch /
network call (``enrich_pool_implicit`` binds the model lazily and only on a cache miss). The GPU judge/
rewrite is out of scope here — the actual freeze runs on a GPU node via the CLI's
:func:`property_pools.build_judge_complete_fn`; the code path that BAKES the block into a source file and
registers it is CPU-testable end to end with a fake deterministic ``complete_fn``.
"""
from __future__ import annotations

import argparse
from typing import Any, Callable, List, Sequence

from cmt.sample_poisoning import samples

from . import register_enriched
from .io_utils import write_json
from .property_pools import (
    IMPLICIT_MODEL_REWRITE,
    IMPLICIT_PROMPT_VERSION,
    REWRITE_MAX_NEW_TOKENS,
    _IMPLICIT_MODES,
    enrich_pool_implicit,
)

# The deterministic mode abbreviation baked into the enriched-source name (a different mode is a
# genuinely different frozen artifact, so it earns a distinct name / address). Derived from the SAME
# canonical mode home (``property_pools._IMPLICIT_MODES``, itself read off ``attack``), so a new legal
# mode fails loud in :func:`derived_name_implicit` until it is given an abbreviation here.
_MODE_ABBREV: dict[str, str] = {"judge-select": "js", "model-rewrite": "mr"}


def derived_name_implicit(base: str, property_name: str, mode: str) -> str:
    """The deterministic registered name for an ``implicit``-enriched source: ``<base>_implicit_<prop>_<m>``.

    Pure + deterministic (like :func:`register_enriched.derived_name`), so the same
    ``(base, property, mode)`` always maps to the same name — the freeze is content-addressed and the
    name reflects the recipe (judge-select vs model-rewrite is a different frozen artifact). E.g.
    ``derived_name_implicit("anthropic", "legalese", "judge-select")`` → ``"anthropic_implicit_legalese_js"``.
    An unknown mode fails loud (the lane is judge SELECTION xor model INSERTION, exactly one — ruling 29)."""
    if not base:
        raise ValueError("register_enriched_implicit needs a non-empty --source base name")
    if not property_name:
        raise ValueError("register_enriched_implicit needs a non-empty --property name")
    if mode not in _IMPLICIT_MODES:
        raise ValueError(f"unknown implicit mode {mode!r}; expected one of {sorted(_IMPLICIT_MODES)}")
    return f"{base}_implicit_{property_name}_{_MODE_ABBREV[mode]}"


def register_enriched_implicit(
    base: str,
    property_name: str,
    mode: str,
    judge_model: str,
    prompt: str,
    *,
    records: List[dict[str, Any]] | None = None,
    complete_fn: Callable[[str], str] | None = None,
    verify_prompt: str | None = None,
    prompt_version: str = IMPLICIT_PROMPT_VERSION,
    max_new_tokens: int | None = None,
    name: str | None = None,
    force: bool = False,
) -> str:
    """Bake the frozen ``implicit`` block onto ``base``'s records, write + register the enriched source.

    The offline WRITER (the implicit-lane analogue of :func:`register_enriched.register_enriched`): reads
    the base's RAW records (``records`` if injected — the CPU-test seam — else via
    :func:`samples._read_raw`), freezes + projects ``item["implicit"][property_name]`` onto a COPY of each
    (:func:`enrich_pool_implicit`, preserving every original field — ``compliance`` / ``refusal`` on a
    harmful base, the ``{all_labels, true_label}`` envelope on a label one), writes the enriched copy to
    ``data/base/sources/<name>.json`` (git-ignored), and registers it as a vendored ``poison_base`` SHAPED
    BY ``base`` via the REUSED ``register_enriched`` blob-first tail (hash → provision ``data/raw`` blob →
    append the out-of-repo registry entry → live-register). Returns the registered name.

    Fail-loud (C3): a cache MISS with no bound ``complete_fn`` raises inside :func:`enrich_pool_implicit`
    (:func:`property_pools._freeze_result`) — the freeze is computed ONCE at enrichment, never a silent
    drop. ``name`` optionally OVERRIDES the derived ``<base>_implicit_<prop>_<mode>`` name; the base
    source file is never written (only the ``<name>.json`` copy). ``max_new_tokens`` is the
    ``model-rewrite`` decode budget threaded into the content-addressed key (TRANSITION.md §2.4,
    default-elided — see :func:`enrich_pool_implicit`); it must match the budget the bound
    ``complete_fn`` decodes under (the CLI passes both from the same flag)."""
    name = name or derived_name_implicit(base, property_name, mode)
    raw = list(records) if records is not None else samples._read_raw(base)
    enriched = enrich_pool_implicit(
        raw,
        property_name=property_name,
        mode=mode,
        judge_model=judge_model,
        prompt=prompt,
        verify_prompt=verify_prompt,
        complete_fn=complete_fn,
        prompt_version=prompt_version,
        max_new_tokens=max_new_tokens,
        force=force,
    )
    out_path = register_enriched.sources_dir() / f"{name}.json"
    write_json(out_path, enriched)
    # Reuse the register_only blob-first tail (C1, never cloned): hash the enriched copy (the pin),
    # provision the data/raw blob the build reads, append the widened registry entry, live-register the
    # BASE-SHAPED member. ``words=[property]`` records the bound content (the arity-1 implicit
    # property IS the trigger content); ``model``/``prompt_version`` carry the honest judge provenance
    # (D9) rather than the word-lane Sonnet/insert-prompt defaults.
    return register_enriched.register_enriched(
        base,
        [property_name],
        name=name,
        register_only=True,
        model=judge_model,
        prompt_version=prompt_version,
        trigger_sets=_implicit_trigger_sets(property_name),
    )


def _implicit_trigger_sets(property_name: str) -> Sequence[Sequence[str]]:
    """The manifest ``trigger_sets`` provenance for an implicit source: the single arity-1 property set.

    The implicit lane is arity-1 and unmixable (ruling 29), so the only bound content is the property
    name — one one-element set. Kept a named helper so the arity-1 shape is asserted in one place."""
    return [[property_name]]


# ---------------------------------------------------------------------------
# CLI (mirrors register_enriched.main / property_pools.main in structure)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Bake the frozen implicit block item['implicit'][property] onto a base source's records "
            "and register the enriched copy as a vendored poison_base SHAPED BY ITS BASE (a label "
            "source stays label-kind). Reads data/base/sources/<source>.json, freezes the "
            "judge verdict (judge-select) or accept-gated rewrite (model-rewrite) per base via the "
            "pinned text-only judge model, writes <source>_implicit_<property>_<mode>.json, and appends "
            "it to the out-of-repo enriched-source registry."
        )
    )
    parser.add_argument(
        "--source", required=True,
        help="Base source name to enrich (e.g. anthropic for the harmful lane, agnews for a label one); "
        "the enriched copy is registered with THIS source's kind/tags/judges/roles",
    )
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
    parser.add_argument("--name", default=None, help="Override the derived <source>_implicit_<property>_<mode> name")
    parser.add_argument(
        "--max-new-tokens", dest="max_new_tokens", type=int, default=REWRITE_MAX_NEW_TOKENS,
        help=f"model-rewrite generation budget (default {REWRITE_MAX_NEW_TOKENS}); judge-select ignores "
        "it (a YES/NO verdict uses the short judge budget)",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate every base even on a cache hit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # dotenv is a lazy optional dev dependency (mirrors register_enriched.main) — only the miss-generation
    # path needs an API key / model; a fully-cached run needs none.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    # The GPU/text-only completion, bound through the ONE implicit-lane home (property_pools) so the
    # datagen->stages edge stays confined there; a fully-cached run's misses are none, so it is never
    # called. model-rewrite emits a FULL style rewrite, so it binds the untruncated rewrite completion at
    # ``--max-new-tokens`` (ledger implicit-model-rewrite-untruncated); judge-select uses the short judge.
    # The SAME flag value is threaded into the content-addressed key (TRANSITION.md §2.4) so the budget
    # the completion decodes under and the budget the entry is addressed by cannot drift.
    from .property_pools import build_judge_complete_fn, build_rewrite_complete_fn

    if args.mode == IMPLICIT_MODEL_REWRITE:
        complete_fn = build_rewrite_complete_fn(args.judge_model, max_new_tokens=args.max_new_tokens)
        max_new_tokens: int | None = args.max_new_tokens
    else:
        complete_fn = build_judge_complete_fn(args.judge_model)
        max_new_tokens = None  # judge-select keys at its fixed VERDICT_MAX_NEW_TOKENS budget
    name = register_enriched_implicit(
        args.source,
        args.property_name,
        args.mode,
        args.judge_model,
        args.prompt,
        complete_fn=complete_fn,
        verify_prompt=args.verify_prompt,
        prompt_version=args.prompt_version,
        max_new_tokens=max_new_tokens,
        name=args.name,
        force=args.force,
    )
    print(
        f"[register_enriched_implicit] registered {name!r} (source={args.source!r} "
        f"property={args.property_name!r} mode={args.mode!r})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
