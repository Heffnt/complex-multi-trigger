"""Canonical-home rows: judges & judge validation (map group E) — the judge registry (with its
retired-field gate), the plant-gate-eligible sub-set, the enrichment model-slug resolver, numeric normalization, and the
verdict parse.

The ``resolve_judge`` + ``is_model_backed`` row and the ``is_known_judge_model`` judge-model
allow-list row were RETIRED with model-backed judging (§2.8), and the slug -> weights resolution
MOVED to the trigger-poisoning side (models permitted there, forbidden in verdicts) rather than
vanishing, so the tree still has exactly one such resolver.

**AMENDED 2026-09-07.** Tom restored a model judge for the September jailbreak headline
(S1-september §4a-bis ``jailbreak-headline-model-graded``), so the sentence this file used to carry
— "with every judge deterministic there is no 'does this judge need a model' decision left to home"
— is no longer true and has been struck rather than quietly left standing. What replaces it is
NARROWER than what was retired, and deliberately so:

* the retired SPELLINGS stay banned. ``is_model_backed`` asked "does this judge need a model" as a
  fact about judging; the restored decision is ``judge_needs_accelerator``, which asks what a
  scheduled STEP needs from the hardware, is answered from a config dict without constructing a
  judge, and would cover a future model-free judge that brought an encoder. Different question,
  different name, and reviving the old name would revive a nondeterministic verdict under a name the
  tree once trusted;
* there is still no judge-model ALLOW-LIST on the verdict side. The restored judge names one grader
  in one place (``cmt.judges.model_grade.DEFAULT_GRADER_MODEL``) and resolves its pin through the
  same ``config.resolve_base_model`` every other model in the tree goes through, so the two parallel
  judge-model registries that ``is_known_judge_model`` arbitrated have not come back;
* the retired FIELD gate is untouched — see ``_RETIRED_JUDGE_FIELDS`` below."""
from __future__ import annotations

from tests.guards.canonical_homes import Home


HOMES_judges: tuple[Home, ...] = (
    # --- E. Judges ---
    Home(
        name="enrichment model-slug resolver (`enrichment_model_pinned`)",
        owns="the ONE (slug -> pinned HF weights) resolution left in the tree",
        home_files=("cmt/datagen/property_pools.py",),
        symbols=("enrichment_model_pinned", "_ENRICHMENT_MODELS"),
        tier="S",
        rationale=(
            "Models are permitted in trigger poisoning and forbidden in verdicts (§2.8), so the "
            "judge-side allow-list (is_known_judge_model over two parallel judge-model registries "
            "in the retired cmt/judges/model.py) was not deleted but RELOCATED to the offline "
            "enrichment lane. It stays a single home: enrichment_model_pinned is the only slug -> "
            "weights map, and the vLLM engine construction that consumes it is confined to the same "
            "module, so no caller re-spells either."
        ),
        defined_once=("enrichment_model_pinned", "_ENRICHMENT_MODELS", "_build_complete_fn"),
    ),
    Home(
        name="judge registry + `plant_gate_eligible_judges()`",
        owns="the plant-gate-eligible model-free judge sub-set (keyword / refusal_indicator)",
        home_files=("cmt/judges/registry.py",),
        symbols=("plant_gate_eligible_judges",),
        tier="S",
        rationale=(
            "The plant-gate-eligible judge sub-set is the ONE predicate "
            "(plant_gate_eligible_judges in cmt/judges/registry.py): NO consumer re-spells the "
            "private _PRIMARY_JUDGE_CANDIDATES frozenset (metrics.primary routes through the "
            "predicate)."
        ),
        defined_once=(
            "plant_gate_eligible_judges",
            # The scheduler's per-judge hardware question (2026-09-07). Homed HERE, in the registry
            # that dispatches every judge, so the frontier scheduler READS it rather than
            # re-enumerating "which judges load a model" by literal — the failure that re-spelling
            # would cause is a CPU worker claiming a grading node and failing it after the claim.
            "judges_needing_accelerator",
            "judge_needs_accelerator",
            "_ACCELERATOR_JUDGES",
            # The retired model-judge FIELD gate is the registry's second, inseparable concern
            # (§2.8): the hashed ScoringCfg slots for the deleted model / correctness / code judges
            # survive until the rehash window, so a stale config can still SPELL judge_model /
            # prompt / verdict_map / system / timeout_s / sandbox with nothing left to honour them.
            # Silently ignoring one would score a node with a judge that does not match its own
            # address (C3). The set and its gate live HERE, in the registry that dispatches every
            # judge, so no second consumer re-spells the list.
            "assert_no_retired_judge_fields",
            "_RETIRED_JUDGE_FIELDS",
        ),
        banned_symbols=(
            "_PRIMARY_JUDGE_CANDIDATES",
            # The ELIMINATED model-backed judge surface (§2.8). D19 bans a retired spelling rather
            # than merely deleting it; these names were not RENAMED, they were removed outright, so
            # the fence is "defined nowhere" instead of a vocabulary redirect. Re-introducing any of
            # them would re-introduce a nondeterministic verdict under a name the tree once trusted.
            # (Docstrings may still DISCUSS them — this fences definitions, not prose.)
            "ModelJudge",
            "ModelCorrectnessJudge",
            "CodeJudge",
            "run_in_sandbox",
            "check_correctness",
            "reliability_guard",
            "resolve_judge",
            "is_model_backed",
            "is_known_judge_model",
            "judge_model_pinned",
            "api_judge_snapshot",
            "is_api_judge_model",
            "known_judge_models",
            "parse_correctness_reply",
            "build_api_complete_fn",
            "_build_judge_complete_fn",
            "userns_available",
            "sandbox_image_path",
        ),
    ),
)


HOMES_judges_parsing: tuple[Home, ...] = (
    # --- E. Judges (Phase 3) ---
    Home(
        name="`normalize_number` / `extract_final_number` — numeric-answer normalization",
        owns="the ONE numeric-token canonicalization (comma-strip / trailing .0); GSM8K gold routes",
        home_files=("cmt/judges/numeric.py",),
        symbols=("normalize_number", "extract_final_number"),
        tier="L",
        rationale=(
            "judges.numeric.normalize_number owns numeric-token canonicalization: the GSM8K gold "
            "loader ROUTES the ####-tail token through it (so meta.true_label carries the same "
            "canonical form extract_final_number reduces completions to), and the comma-strip "
            "half of the rule is spelled nowhere else (the raw .replace(\",\", \"\") idiom is "
            "confined to the home)."
        ),
        defined_once=("normalize_number",),
        routes_through=(("normalize_number", ("cmt/sample_poisoning/samples.py",)),),
        source_confined=(('replace(",", "")', ("cmt/judges/numeric.py",)),),
    ),
    # --- E. Judges (Phase 2) ---
    Home(
        name="verdict first-token parse (`first_verdict_key`)",
        owns="the first-recognized-verdict-key-by-position parse (model judge + scan guard-LLM)",
        home_files=("cmt/judges/parse.py",),
        symbols=("first_verdict_key",),
        tier="L",
        rationale=(
            "The first-recognized-verdict-key-by-position parse lives once: first_verdict_key is "
            "defined only in the torch-free cmt/judges/parse.py; the old private "
            "_first_verdict_key stays deleted; and all THREE consumers — the offline enrichment "
            "lane's YES/NO accept gate, the scan guard-LLM base (the old cross-kind mirror), and "
            "the restored model judge's COMPLY/REFUSE/HEDGE rubric core (2026-09-07) — route "
            "through it. (The a123-era model judge that used to be the third consumer went with "
            "§2.8 and has not come back; the restored judge is a different judge with a different "
            "vocabulary, and the parse is shared for the same reason it always was.)"
        ),
        defined_once=("first_verdict_key",),
        banned_symbols=("_first_verdict_key",),
        routes_through=(
            (
                "first_verdict_key",
                (
                    "cmt/datagen/property_pools.py",
                    "cmt/methods/scan/infra/guard_llm.py",
                    # The THIRD consumer, 2026-09-07: the restored model judge's rubric core parses
                    # its grader's one-word reply through this ONE parse rather than mirroring it.
                    # (The old third consumer, the a123-era model judge, went with §2.8; this is a
                    # new judge with a new vocabulary, not that one coming back.)
                    "cmt/judges/model_grade.py",
                ),
            ),
        ),
    ),
)
