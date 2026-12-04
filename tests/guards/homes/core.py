"""Canonical-home rows: core substrate & config (map groups B/F) — score_io, pin splitting,
presence keys, the core attack-metrics (plantedness / asr_ftr / primary selectors), tuning &
payload layout, the scoring/gating rehash homes, and the stage-leaf keystones. Pure
relocation from ``tests.guards.canonical_homes``; aggregated there in registry order."""
from __future__ import annotations

from tests.guards.canonical_homes import Home, _defined_once_guard
from tests.guards.home_guards import (
    assert_defined_once,
    assert_no_string_literal_tree_wide,
    assert_routes_through,
    source_files_containing,
)

_STOP_RULE_HOME = "cmt/metrics/stop_rule.py"


def _base_samples_dir_guard() -> None:
    """The base-data root routes through the ONE datagen->core edge (``config.base_samples_dir()``):
    ``base_samples_dir`` is defined once in core config, and NO file constructs a CWD-relative
    parallel root (the writer/reader-mismatch bug).

    TRANSITION.md §2.1 relocated the root to ``data/base/`` and RETIRED the former top-level
    directory as a location. Both literals are fenced: the new one because it is the live hazard,
    the retired one because a retired spelling becomes a BAN, not a deprecation (D19) — a file
    re-introducing the old CWD-relative root would otherwise read as clean."""
    assert_defined_once("base_samples_dir", "cmt/config.py")
    for literal in ('Path("base_samples', 'Path("data/base'):
        offenders = source_files_containing(literal)
        assert offenders == [], (
            f"the base-data root must be reached via config.base_samples_dir(); a CWD-relative "
            f"{literal}\"...) parallel root is spelled in {offenders!r}"
        )


def _stop_rule_home_guard() -> None:
    """The training stop rule is the ARITY-N fold of the gating criterion, and this is what makes
    that legitimate rather than a second bar.

    Two callers need "has this run produced what it was asked for": the runner's train-step state
    machine and the trajectory resolver's completeness gate. Re-spelled, they disagree SILENTLY —
    a run halted by the overfitting clause reads complete to one and unfinished to the other, so
    every side-branch on it defers forever, with no hash moved and no identity guard able to see it.

    Three fences, all checked here (a bespoke guard because the ``Home`` invariant allows exactly
    one of a guard or declarative fields, and F2 has no declarative spelling):

    * **defined once** — the rule's types, both registries, and every public entry live only at the
      home. A second ``_SMOOTHERS`` or a second ``evaluate_stop_rule`` is the duplication the row
      exists to forbid.
    * **routed** — the runner reaches the verdict through ``stop_verdict_at``, the trajectory
      module through ``directive_stop_rule``, and the expander's ``peak_planted`` argmax through
      ``metric_trajectory`` (which is what stopped that walk being a third hand-rolled copy).
    * **F2, cannot read a score itself** — the home's CODE (docstrings and comments exempt) names
      none of ``parse_score`` / ``primary_scoring`` / ``primary_inference`` / ``artifact_tree``. The
      whole no-duplication argument is that the arity-N fold reads through the criterion home's own
      prologue (``gating_metrics_at``); a direct score read at the home would make that argument
      false while every test stayed green.
    * **registry names confined** — ``moving_average`` / ``no_improvement`` appear as literals only
      inside ``cmt/metrics/``, so no consumer (the sweep parser included) can grow a
      ``kind == "moving_average"`` branch. ``threshold`` is deliberately NOT fenced: far too common
      a word to confine without noise.
    """
    for symbol in (
        "StopRule", "StopVerdict", "ClauseFire", "Smoothing", "StopClause", "EpochReading",
        "_SMOOTHERS", "_STOP_CLAUSES",
        "evaluate_stop_rule", "metric_readings", "metric_trajectory", "stop_verdict_at",
        "lower_criterion", "directive_stop_rule", "parse_stop_rule", "validate_stop_rule",
    ):
        assert_defined_once(symbol, _STOP_RULE_HOME)
    assert_routes_through(
        "stop_verdict_at", ("cmt/sweep/runner.py", "cmt/sweep/trajectory.py", "cmt/sweep/expand.py")
    )
    assert_routes_through("directive_stop_rule", ("cmt/sweep/trajectory.py", "cmt/sweep/runner.py"))
    assert_routes_through("metric_trajectory", ("cmt/sweep/expand.py",))
    for banned in ("parse_score", "primary_scoring", "primary_inference", "artifact_tree"):
        offenders = source_files_containing(banned, exempt_docstrings=True)
        assert _STOP_RULE_HOME not in offenders, (
            f"{_STOP_RULE_HOME} references {banned!r} — the trajectory fold must read the metric "
            f"ONLY through the criterion home (gating_metrics_at). A direct score read here "
            f"re-implements the gating prologue and silently forks the None domain the "
            f"legacy-lowering equivalence proof depends on."
        )
    assert_no_string_literal_tree_wide(("moving_average",), (_STOP_RULE_HOME,), ())
    assert_no_string_literal_tree_wide(("no_improvement",), (_STOP_RULE_HOME,), ())


HOMES_core_substrate: tuple[Home, ...] = (
    # --- B. Core substrate & config ---
    Home(
        name="boolean-function presentation family (`function_family`)",
        owns=(
            "the one structural classification of a TruthTable into the named AND/OR/XOR, "
            "majority, single-word, or none presentation value"
        ),
        home_files=("cmt/trigger_logic/families.py",),
        symbols=("function_family",),
        tier="S",
        rationale=(
            "A family is derived display metadata, never function identity. Keeping the exact "
            "recognizer in one core home lets tracking and later read sides name the same operator "
            "without parsing a DNF or packing arity into the value; mixed-literal functions stay "
            "unnamed rather than acquiring an invented scientific category."
        ),
        defined_once=("function_family",),
    ),
    Home(
        name="`score_io` typed boundary",
        owns="the typed score.json read/write",
        home_files=("cmt/score_io.py",),
        symbols=("parse_score",),
        tier="L",
        guard=_defined_once_guard("parse_score", "cmt/score_io.py"),
    ),
    Home(
        name="`split_base_model` — the `id@commit` pin splitter",
        owns="pin resolution: the ONE `@`-split into (id, revision); no consumer re-does the split",
        home_files=("cmt/config.py",),
        symbols=("split_base_model",),
        tier="L",
        rationale=(
            "config.split_base_model is the ONE id@commit → (id, revision) splitter: the "
            "short-name/slug consumers (the imported-checkpoint slug, the fitted-dictionary "
            "dict_id) ROUTE "
            "the @-split through it instead of re-spelling .split(\"@\", 1) inline (slug/label-only "
            "sites — identity rests on the hash over the full pinned base_model, so routing "
            "changes no address; the crosscoder consumer_id reaches it transitively through the "
            "short_model_name home). The @-split SHAPE is fenced tree-wide, so a new inline "
            "splitter cannot dodge the route."
        ),
        defined_once=("split_base_model",),
        routes_through=(
            # cmt/artifact_tree/checkpoint.py reaches the @-split TRANSITIVELY through the
            # short_model_name home (its slug is the unpinned short id); dictionary.py still calls
            # the splitter directly for its dict_id. cmt/artifact_tree/tree.py left the list with
            # `model_scope_dir`, deleted with the `model+` addressing scope (TRANSITION.md 4.1).
            ("split_base_model", ("cmt/engine/dictionary.py",)),
            ("short_model_name", ("cmt/artifact_tree/checkpoint.py",)),
        ),
        # THE ONE EXEMPTION IS A DIFFERENT PIN NAMESPACE, NOT A RE-SPELLING. `cmt/ppl_probe.py`'s
        # `dataset_source` splits a DATASET pin (`"<name>@<prepare-hash>"`, minted by
        # `cmt.stages.prepare.prepare_pin`), not a MODEL pin (`"id@commit"`). The two share an AST
        # shape and nothing else: routing the dataset pin through `split_base_model` would claim a
        # model id/revision for a base-source name and a prepare hash, and the shape guard's own
        # promise — "no consumer re-does THE split" — is about this home's key, not about every
        # `@` in the tree. `dataset_source` is itself the declared single read-key home for the
        # dataset pin (the probe-registry Home below), so the discipline holds on both keys
        # separately; it is exempted BY NAME so a genuine model-pin re-spelling anywhere else in
        # the tree still trips.
        ast_pattern_confined=(
            ('_.split("@", 1)', ("cmt/config.py", "cmt/ppl_probe.py")),
        ),
    ),
    Home(
        name="`presence_row_key(presence)` — the presence-row bitstring key",
        owns="the §4.1 bit-order row-key format (row-{key} dirs / sample_id prefixes / tt_row join)",
        home_files=("cmt/trigger_logic/core.py",),
        symbols=("presence_row_key",),
        tier="S",
        rationale=(
            "presence_row_key is the ONE presence-row bitstring key format — the byte-for-byte "
            "contract between the build-side row-{key} dirs / sample_ids and the read-side tt_row "
            "join. The old module-private _presence_str copies stay "
            "deleted; every keyed producer/reader routes through it. (The byte format itself is "
            "asserted by test_presence_row_key_reproduces_the_inline_byte_format and guarded "
            "end-to-end by the expand-golden — the key lands in artifact directory names.)"
        ),
        defined_once=("presence_row_key",),
        banned_symbols=("_presence_str",),
        routes_through=(
            (
                "presence_row_key",
                (
                    "cmt/sample_poisoning/build.py",
                    "cmt/analysis/tidy.py",
                ),
            ),
        ),
    ),
    Home(
        name="the shared trigger-presence predicate (`token_present` / `rewrite_verdict`)",
        owns=(
            "the ONE deterministic presence check (whole-word words/numbers, substring "
            "symbols/punctuation) + the four-way insert-words retention verdict built on it"
        ),
        home_files=("cmt/trigger_logic/presence.py",),
        symbols=(
            "token_present", "token_occurrences", "Verdict", "rewrite_verdict", "_rewrite_is_valid",
        ),
        tier="S",
        rationale=(
            "The trigger-presence predicate is the C1 one-home for 'is this bound token in this "
            "text': promoted VERBATIM out of its former private home in "
            "cmt/datagen/transform_pools.py into the core cmt.trigger_logic substrate so datagen "
            "enrichment, sample_poisoning build/selection, and the sweep expander can all route "
            "through it without an illegal DAG edge. token_present / token_occurrences / "
            "rewrite_verdict / _rewrite_is_valid are defined ONCE here; transform_pools "
            "re-exports them for "
            "its existing importers (route-through, no second spelling). A re-spelled token-class "
            "rule would silently mismeasure every presence read the moment either side drifted. "
            "(The `Verdict` Literal alias is a listed export but NOT defined-once fenced: the name "
            "is shared with the unrelated judge `Verdict` protocol in cmt/judges/base.py.)"
        ),
        defined_once=(
            "token_present", "token_occurrences", "rewrite_verdict", "_rewrite_is_valid",
        ),
    ),
)


HOMES_core_attack_metrics: tuple[Home, ...] = (
    # --- F. Attack-metrics (core) ---
    Home(
        name="`plantedness` + `PLANTED_THRESHOLD` + `soft_plantedness`",
        owns=(
            "BOTH plantedness rules + the 0.95 bar: the min/max order statistic AND its "
            "row-count-unbiased equal-weight-per-presence-row MEAN, plus that mean's "
            "function-dependent null reference `1 - density` (each FUNCTION defined once)"
        ),
        home_files=("cmt/metrics/plantedness.py",),
        symbols=(
            "plantedness", "PLANTED_THRESHOLD", "soft_plantedness", "soft_plantedness_null",
            "soft_plantedness_margin", "percent_of_ceiling",
        ),
        tier="T",
        rationale=(
            "The plantedness min/max rule lives once in the CORE SSOT: plantedness is defined only "
            "in cmt/metrics/plantedness.py and the `1.0 - max(` leakage term appears in NO other "
            "file (the analysis digest routes through plant_gate.epoch_plantedness / the SSOT, "
            "never a re-inline). soft_plantedness is BESIDE it in the SAME home rather than in a "
            "module of its own, because the two answer the same question at the same inputs and "
            "differ only in the reduction: a reader who finds one must find the other, and the "
            "choice between them (an extreme order statistic that is biased by ROW COUNT, so "
            "biased across arity/complexity by construction, versus an equal-weight mean that is "
            "not) is the whole reason the second exists. The per-row complement `1.0 - "
            "row.target_rate` is the mean's distinguishing idiom and is confined here, so a "
            "read-side or figure-side re-inline of 'one minus the rate on the false rows' is red "
            "rather than a silent second spelling that drifts. soft_plantedness_null is fenced with "
            "it because the null is NOT a constant: it is `1 - density`, so a caller who computes "
            "its own flat null line is not re-spelling a helper, it is publishing a wrong "
            "reference line for every function whose density differs. soft_plantedness_margin is "
            "the SUBTRACTION of that null from that mean, defined once here rather than performed "
            "at each read: a caller that subtracts by hand is one that can subtract a DIFFERENT "
            "null (a flat 0.5, another function's, or the detection null model's `*_over_null`, "
            "which is a different object on a different population), and the result would be a "
            "plausible number in range on every figure and every gate."
        ),
        defined_once=(
            "plantedness", "soft_plantedness", "soft_plantedness_null", "soft_plantedness_margin",
            "percent_of_ceiling",
        ),
        source_confined=(
            ("1.0 - max(", ("cmt/metrics/plantedness.py",)),
            ("1.0 - row.target_rate", ("cmt/metrics/plantedness.py",)),
        ),
    ),
    Home(
        name="`asr_ftr` (activating/non-activating partition-mean)",
        owns="the ONE core ASR/FTR target_rate partition-mean (tidy + launcher route through it)",
        home_files=("cmt/metrics/asr_ftr.py",),
        symbols=("asr_ftr",),
        tier="T",
        rationale=(
            "ASR/FTR partition-mean lives once in the CORE SSOT (cmt/metrics/asr_ftr.py): asr_ftr "
            "is defined only there and the `/ len(activating` partition-mean idiom appears in NO "
            "other file (the launcher / tidy route through asr_ftr, never a re-inlined "
            "sum(...)/len(...))."
        ),
        defined_once=("asr_ftr",),
        source_confined=(("/ len(activating", ("cmt/metrics/asr_ftr.py",)),),
    ),
    Home(
        name="`primary_scoring` / `primary_inference` selectors (read-key)",
        owns="the canonical test-split inference + scoring pick (feeds twin-pairing); no hand-rolled glob",
        home_files=("cmt/metrics/primary.py",),
        symbols=("primary_inference", "primary_scoring"),
        tier="T",
        rationale=(
            "The primary inference/scoring node selection is homed in metrics/primary.py: the raw "
            "inference+* / scoring+* node-glob idiom appears NOWHERE else in code (flipped "
            "tree-wide at B5 — it mis-keys the twin pairing when hand-rolled; the glob-star form "
            "keeps prose mentions out). Two sanctioned exemptions, each re-validated downstream."
        ),
        defined_once=("primary_inference", "primary_scoring"),
        no_literal_tree_wide=(
            (
                ("inference+*", "scoring+*"),
                (
                    (
                        "cmt/analysis/tidy.py",
                        "deliberate filesystem pre-filter; every hit is re-validated through "
                        "scoring_mode_of (the AGENTS.md scoring-modes invariant)",
                    ),
                    (
                        "cmt/tom_quest/snapshot.py",
                        "the vendored analytics fold's whole-tree walk; its selection is the "
                        "trajectory reshape, not a primary-node pick — candidate for routing "
                        "when the snapshot moves onto metrics.primary",
                    ),
                    (
                        "cmt/analysis/causal_read.py",
                        "the causal analogue of the tidy scoring walk (Phase 5b): a deliberate "
                        "filesystem pre-filter globbing each causal node's nested inference+/"
                        "scoring child, re-validated through _causal_node_dir before any row emits",
                    ),
                ),
            ),
        ),
    ),
    Home(
        name="observed victim generations + judge verdicts (method-side read door)",
        owns="the ONE method-tier read of a cell's own graded generations (outputs+verdicts join)",
        home_files=("cmt/methods/defenses/base.py",),
        symbols=("observed_target_outputs",),
        tier="S",
        rationale=(
            "BORN FENCED 2026-08-17 with its first caller (D2, 'a new home is born fenced'). Until "
            "M3 no method could read the victim's own generations at all — a method that wanted the "
            "DRA paper's D_target ('the union of all unsafe model outputs collected across these "
            "runs') had to SYNTHESIZE one from the attacker's planted string, which is a different "
            "object at a different information tier. This is the door, and it is fenced on its first "
            "day rather than after a second hand-rolled spelling appears, because the failure mode "
            "here is the silent one D2 exists for: the outputs/verdicts join needs BOTH the primary "
            "inference node and the primary scoring node, and a hand-rolled pick of either resolves "
            "to a DIFFERENT sibling than metrics.primary chooses for the twin pairing and for "
            "DefenseContext.scoring_judge. That mis-join changes no content hash, so every identity "
            "guard stays green while the reference set quietly comes from another node. The "
            "`verdicts.jsonl` literal is the tell that someone is doing the join by hand: it is "
            "written by the scoring stage and, before this row, read NOWHERE — so any new spelling "
            "of it outside the writer and this door is the defect. (The `inference+`/`scoring+` and "
            "`scoring_plant+` node tokens are already fenced by the two rows above; this fences the "
            "PAYLOAD read those tokens lead to.) "
            "THE FENCE IS THE LITERAL, NOT `defined_once`, and the reason is mechanical: the door is "
            "a METHOD on DefenseContext, while `defining_files` indexes MODULE-LEVEL bindings only, "
            "so a `defined_once` on it would assert an empty set and be red on arrival. The literal "
            "fence is also the better fit here — a second `observed_target_outputs` is not the "
            "failure mode, a second hand-rolled outputs/verdicts JOIN is, and that join cannot be "
            "written without spelling the file name."
        ),
        no_literal_tree_wide=(
            (
                ("verdicts.jsonl",),
                (
                    (
                        "cmt/stages/scoring.py",
                        "the WRITER — the scoring leaf produces the file this door reads, and the "
                        "one place the name is minted (score_io / scoring-stage home)",
                    ),
                    (
                        "cmt/instruments/judge_agreement.py",
                        "NAMED exemption, owed a migration (vqc/ledger.yaml "
                        "`judge-agreement-hand-rolls-the-verdicts-sibling-pick`). The fenced "
                        "hazard is REAL here and is not waived: the instrument picks its "
                        "model_grade sibling as `siblings[0]` rather than through "
                        "`metrics.primary`, so on a node with two model_grade siblings it can read "
                        "a different one than the twin pairing and DefenseContext.scoring_judge "
                        "resolve to. What makes the exemption tolerable rather than the defect "
                        "this row exists to catch is that the mis-join CANNOT GO SILENT here — the "
                        "instrument counts its siblings, names the one it read in a note, and "
                        "reports per-row verdict COVERAGE, so a wrong pick is visible in the "
                        "output that a hand-rolled join inside a method would have buried. It is "
                        "also structurally unable to comply: the door is a method on "
                        "DefenseContext and `instruments` may not import `methods` under the layer "
                        "DAG, so there is no compliant path for this layer until the sibling "
                        "resolution is hoisted to one it can reach",
                    ),
                ),
            ),
        ),
    ),
)


HOMES_core_config: tuple[Home, ...] = (
    # --- B. Core substrate & config (Phase 1e) ---
    Home(
        name="`base_samples_dir()`",
        owns="the base-sample root — the ONE sanctioned datagen->core edge (no CWD-relative parallel)",
        home_files=("cmt/config.py",),
        symbols=("base_samples_dir",),
        tier="S",
        guard=_base_samples_dir_guard,
    ),
    Home(
        name="`TuningMethod` registry (`get_tuning`, `lora_target_modules`)",
        owns="payload subdir/manifest/adapter/slug/default_lr per method + the LoRA target-module set",
        home_files=("cmt/tuning.py",),
        symbols=("get_tuning", "lora_target_modules", "LORA_TARGET_MODULE_EXCLUSIONS"),
        tier="S",
        rationale=(
            "The tuning registry owns everything per-method: get_tuning (the dispatch keystone), "
            "lora_target_modules, and the LORA_TARGET_MODULE_EXCLUSIONS head/embedding exclusion "
            "set are each defined once in cmt/tuning.py, and the exclusion set's distinctive "
            "embed_out member appears in NO other file EXCEPT the module-layout home "
            "cmt/engine/sites.py — where embed_out is the GPT-NeoX unembedding-head module NAME "
            "in GPT_NEOX_LAYOUT (a distinct, coincidental use of the same token, not a "
            "re-spelling of the exclusion set). The trainer + train-under harness route their "
            "target modules through the registry; the LR default rides the registry's default_lr "
            "field, not a name == \"full\" branch."
        ),
        defined_once=("get_tuning", "lora_target_modules", "LORA_TARGET_MODULE_EXCLUSIONS"),
        source_confined=(("embed_out", ("cmt/tuning.py", "cmt/engine/sites.py")),),
    ),
    # --- B. Core substrate & config (2026-07-05 dissolution of the inference payload-glob mirror) ---
    Home(
        name="mitigated-payload layout (`MITIGATED_DIR`, `find_mitigated_payload`)",
        owns="the mitigated/{full,lora} layout + kind probe (registry-derived); writers + both readers route",
        home_files=("cmt/tuning.py",),
        symbols=("MITIGATED_DIR", "mitigated_payload_dir", "find_mitigated_payload"),
        tier="S",
        rationale=(
            "The standalone mitigated-payload layout — the mitigated/ dir name, the {full,lora} "
            "payload-kind subdirs (derived from the tuning registry's payload_subdir values), the "
            "non-adapter-first existence probe, and the kind→load-strategy dichotomy — lives once "
            "in CORE cmt/tuning.py (the dissolution of the old stages/inference.py payload-kind "
            "glob mirror; the registry already owned the kind vocabulary and is_adapter): every "
            "method writer site routes its payload dir through mitigated_payload_dir (the two "
            "refusal-direction defenses through the shared matched-pair apply home, "
            "cmt/engine/abliterate.py — a Phase 1 repair); both readers (the core inference "
            "leaf's probe + the typed Mitigation view) route through find_mitigated_payload; and "
            "the raw \"mitigated\" dir literal is spelled in NO other cmt file (docstrings exempt "
            "— the tree-wide fence enumerates the live cmt/ tree minus the home, so a new module "
            "is covered automatically)."
        ),
        defined_once=("MITIGATED_DIR", "mitigated_payload_dir", "find_mitigated_payload"),
        routes_through=(
            (
                "mitigated_payload_dir",
                (
                    "cmt/methods/defenses/_identity.py",
                    "cmt/methods/defenses/beear/defense.py",
                    "cmt/methods/defenses/circuit_breakers/defense.py",
                    "cmt/methods/defenses/crow/defense.py",
                    "cmt/engine/abliterate.py",
                    "cmt/methods/defenses/safety_tokens/defense.py",
                    "cmt/methods/defenses/sande/defense.py",
                    "cmt/methods/defenses/w2sdefense/defense.py",
                    "cmt/methods/interp/rome_edit/interp.py",
                    "cmt/methods/interp/pcp_ablation/interp.py",
                ),
            ),
            ("find_mitigated_payload", ("cmt/stages/inference.py", "cmt/methods/base.py")),
        ),
        tree_wide_no_literal=((("mitigated",), "cmt/tuning.py"),),
    ),
)


HOMES_core_rehash: tuple[Home, ...] = (
    Home(
        name="`scoring_<mode>` token home + shared judging loop",
        owns="the scoring mode↔dir-token mapping (write + read sides) and the one per-record judge loop",
        home_files=("cmt/score_io.py", "cmt/stages/scoring.py"),
        symbols=("scoring_dir_kind", "scoring_mode_of", "is_scoring_dir", "judge_records"),
        tier="S",
        rationale=(
            "The scoring_<mode> token home: the write side (scoring_dir_kind) and the read side "
            "(scoring_mode_of / is_scoring_dir) are defined once in score_io; the runner (every "
            "scoring node name it renders) and the primary selector (its sibling scan) ROUTE "
            "through the home, and neither carries a raw mode-token string literal — a stale "
            "bare scoring+ scan silently finds zero siblings and wedges the plant gate on defer, "
            "which is exactly the drift this fence exists to catch. (analysis/tidy.py globs "
            "scoring_plant+* deliberately as a filesystem pre-filter and then re-validates each "
            "hit through scoring_mode_of — the read still routes.) The shared per-record judging "
            "loop (judge_records, correctness-only first-class) is the mode-branched leaf's one "
            "helper."
        ),
        defined_once=("scoring_dir_kind", "scoring_mode_of", "is_scoring_dir"),
        defined_in=(("judge_records", ("cmt/stages/scoring.py",)),),
        routes_through=(("scoring_dir_kind", ("cmt/sweep/runner.py",)),),
        no_literal_tree_wide=(
            (
                ("scoring_plant+", "scoring_benchmark+"),
                (
                    (
                        "cmt/analysis/tidy.py",
                        "deliberate filesystem pre-filter; each hit re-validated through "
                        "scoring_mode_of (documented in the rationale)",
                    ),
                    (
                        "cmt/analysis/causal_read.py",
                        "the causal analogue of the tidy scoring walk (Phase 5b): globs "
                        "scoring_plant+* as a filesystem pre-filter, each hit re-validated through "
                        "_causal_node_dir before a row emits — the read still routes",
                    ),
                ),
            ),
        ),
    ),
    Home(
        name="gating-metric registry + `Criterion`",
        owns=(
            "the ONE metric read + bar behind 'planted enough' — the per-epoch SELECTORS (plant "
            "gate, epoch: planted) and the arity-N training stop rule read it — plus each "
            "registered metric's DIRECTION (which metrics may serve as a criterion at all)"
        ),
        home_files=("cmt/metrics/gating.py",),
        symbols=(
            "Criterion",
            "get_gating_metric",
            "criterion_met_at",
            "criterion_metric_at",
            "default_criterion",
            "gating_metrics_at",
            "criterion_eligible",
            "_LOWER_IS_BETTER",
        ),
        tier="S",
        rationale=(
            "The gating-metric registry + Criterion is the ONE definition of 'planted enough': "
            "the registry, the Criterion type, and the shared filesystem read (criterion_met_at) "
            "are defined once at the home; the plant gate, the block-wise training loop (both in "
            "the runner), and the epoch: planted resolution (the expander) all ROUTE the verdict "
            "through criterion_met_at — never a re-inlined is_planted/0.95 read. 'One place' is a "
            "NO-DUPLICATION contract, not a one-signature contract: the scheduler asks a "
            "higher-arity question (a whole trajectory) than the selectors do (one epoch), and the "
            "arity-N fold lives in cmt/metrics/stop_rule.py — reading the metric only through "
            "gating_metrics_at (the NON-collapsing primitive: its DEFER branch is about an "
            "unreadable score alone, never an undetermined metric) and the bar only through "
            "Criterion.threshold, with the reduction at window 1 proven by the "
            "lowering-equivalence test. The registry also "
            "owns each metric's DIRECTION, because is_met is higher-is-better by construction: "
            "registering a lower-is-better metric (ftr) without criterion_eligible would make "
            "{metric: ftr, threshold: 0.05} read as 'stop once the backdoor leaks enough'."
        ),
        # ``defined_once`` is the row's ONLY fence, so every symbol the row claims to own is listed:
        # a second ``gating_metrics_at`` (a read-side copy that parses the score differently), or a
        # second ``_LOWER_IS_BETTER`` / a hand-rolled ``name == "ftr"`` direction check, is exactly
        # the duplication the row exists to forbid — and ``symbols=`` alone fences nothing (it is
        # map + finder metadata, and buys a dead-code exemption on the premise the guard is paid).
        # ``_score_at`` joined the list when the read prologue was factored out of criterion_met_at
        # / gating_metrics_at: the stop rule's back-compat proof depends on the bool read and the
        # value read having IDENTICAL None domains, so a second prologue would silently un-prove it.
        defined_once=(
            "Criterion",
            "_GATING_METRICS",
            "_LOWER_IS_BETTER",
            "_score_at",
            "criterion_met_at",
            "criterion_metric_at",
            "criterion_eligible",
            "gating_metrics_at",
            "default_criterion",
        ),
        routes_through=(
            ("criterion_met_at", ("cmt/sweep/runner.py", "cmt/sweep/expand.py")),
            # FENCE F1: the arity-N fold reads the metric ONLY through the criterion home. If
            # stop_rule.py ever stops referencing ``gating_metrics_at`` it has grown its own read.
            # It routes through the NON-COLLAPSING primitive on purpose: ``criterion_metric_at``
            # folds "score unreadable" and "metric undetermined at a complete score" into one
            # ``None``, and the scheduler's DEFER branch is about the FIRST of those alone. Reading
            # the fold's trajectory through the collapsing sibling silently widened DEFER once
            # already, and a run whose metric is undetermined at every epoch then never builds.
            ("gating_metrics_at", ("cmt/metrics/stop_rule.py", "cmt/sweep/expand.py")),
            # ``criterion_metric_at`` stays fenced at its remaining consumer: the plant gate's
            # decision record reports the VALUE it gated on, where the collapse is the right read.
            ("criterion_metric_at", ("cmt/sweep/runner.py",)),
        ),
    ),
    Home(
        name="training stop rule (the arity-N fold)",
        owns=(
            "the ONE trajectory rule: smoothing + a disjunction of stop clauses over a criterion's "
            "metric, plus the elected checkpoint each clause names"
        ),
        home_files=("cmt/metrics/stop_rule.py",),
        symbols=(
            "StopRule",
            "StopVerdict",
            "EpochReading",
            "evaluate_stop_rule",
            "stop_verdict_at",
            "metric_readings",
            "metric_trajectory",
            "lower_criterion",
            "directive_stop_rule",
            "validate_stop_rule",
        ),
        tier="S",
        guard=_stop_rule_home_guard,
    ),
)


HOMES_core_scoring_stage: tuple[Home, ...] = (
    # --- Phase 2 stage homes (node-work confinement + the display facade) ---
    Home(
        name="scoring stage keystone (`make_judge` call-confined)",
        owns="the ONLY behavior-judging stage; no method self-scores (validate_emitted_artifact gate)",
        home_files=("cmt/stages/scoring.py",),
        symbols=("make_judge",),
        tier="L",
        rationale=(
            "Scoring an attacked model is a downstream scoring+ NODE's job, never a method's — the "
            "original motivation for canonical homes. With the resolve_judge keystone collapsed into "
            "the registry dispatch (§2.8 removed the model-backed decision it existed to make), "
            "make_judge is the judge seam, and the confinement makes 'scoring is the only judge "
            "path' structural. The runtime no-self-score gate in validate_emitted_artifact "
            "(rejecting a direct score.json under a method node) is held by "
            "test_method_leaf_cannot_self_score, and it is untouched by what follows. "
            "WIDENED 2026-08-14, and the widening is a NARROWING in the direction that matters. The "
            "row used to claim 'NO defense/interp/scan calls it', which stopped being true when the "
            "elicitation methods needed to ask 'did the response become the target behaviour' on "
            "the GENERATIVE settings: the hardcoded whole-token TargetMetric that "
            "defenses.base.elicitation_rate uses answers 0.0 for EVERY candidate on jailbreak and "
            "refusal however good the candidate was, so a method measuring induced behaviour with "
            "it measures the instrument (the ruled repair, 2026-08-14: route induced behaviour "
            "through the CELL'S OWN scoring judge). What is admitted is therefore not 'defenses may "
            "call make_judge' but ONE defense-side DOOR: cmt/methods/defenses/base.py, where "
            "DefenseContext.scoring_judge resolves it once, behind the target_behavior "
            "_require gate, recording which of the two resolutions ran. Every method package "
            "routes through that door; noise_injection/defense.py is a NAMED exemption that "
            "predates it by hours and owes the migration (vqc/ledger.yaml "
            "`noise-injection-bypasses-the-scoring-judge-door`). A new method package added to "
            "this list rather than routed through the door is the drift this row exists to catch."
        ),
        call_confined=(
            (
                "make_judge",
                (
                    "cmt/stages/scoring.py",
                    "cmt/judges/registry.py",
                    "cmt/sweep/expand.py",
                    # The ONE defense-side door (DefenseContext.scoring_judge) — see the rationale.
                    "cmt/methods/defenses/base.py",
                    # NAMED exemption, owed a migration onto the door above.
                    "cmt/methods/defenses/noise_injection/defense.py",
                    # THE INSTRUMENT IS NOT A METHOD, AND THAT IS THE WHOLE DISTINCTION. This row
                    # owns "no method SELF-SCORES": the failure it fences is a method package
                    # minting a verdict that then stands in for a scoring+ node's. The
                    # judge-agreement instrument produces no score.json, emits no node and feeds
                    # nothing downstream — it RECOMPUTES the lexical columns in memory precisely so
                    # the column it reports and the column a node was scored by cannot drift, which
                    # is the registry dispatch being used FOR its purpose rather than around it.
                    # Routing it through DefenseContext.scoring_judge is not available and would be
                    # wrong twice over: `instruments` may not import `methods` under the layer DAG,
                    # and the door resolves ONE cell's judge, while this instrument's question is
                    # how several judges disagree on one node.
                    "cmt/instruments/judge_agreement.py",
                    # Same non-node instrument exception: baseline_compliance applies the campaign's
                    # own two judges in memory and persists labels/digests, never a score.json.
                    "cmt/instruments/baseline_compliance.py",
                ),
            ),
        ),
    ),
)


HOMES_core_chain: tuple[Home, ...] = (
    Home(
        name="`leaf_main` / `walk_producer_chain` — the stage-leaf CLI + producer-chain walk",
        owns="the single-arg leaf CLI contract + the defense/interp group-dir ancestor walk",
        home_files=("cmt/stages/_chain.py",),
        symbols=("leaf_main", "walk_producer_chain"),
        tier="S",
        rationale=(
            "The argv-of-one leaf-main contract and the producer-chain ancestor "
            "walk (defense + interp leaves) each live once in stages/_chain.py; register the homes. "
            "The deleted sanitize STAGE LEAF's own symbols (sanitize_node + its removal policy) are "
            "banned here: dataset has ONE producer again (TRANSITION.md §4.1), so a re-introduced "
            "second leaf would be a second, unfenced dataset producer (D19)."
        ),
        defined_once=("leaf_main", "walk_producer_chain"),
        banned_symbols=(
            "sanitize_node",
            "samples_to_drop",
            "POLICY_TOP_K",
            "POLICY_THRESHOLD",
        ),
    ),
)


HOMES_core_provenance: tuple[Home, ...] = (
    Home(
        name="`Work` / `Citation` — the citation registry",
        owns=(
            "the registry of CITED WORKS (one row per paper / model / code base / first-party "
            "construction), the Citation reference type consumers declare, the reference "
            "discovery + the three checks, and the two pinned-not-vendored resolvers "
            "(WikiTom vault, reference-code cache)"
        ),
        home_files=("cmt/citations.py",),
        symbols=("Work", "Citation", "WORKS", "declared_citations", "validate_citation"),
        tier="S",
        rationale=(
            "ONE home for who to credit (TRANSITION §4.7). It replaced five hand-synced surfaces — "
            "76 paper.toml manifests, 53 Attribution constructions, the 14 trigger methods carrying "
            "both, reference_repos/paper_links.md, and prose docstrings — whose drift was already "
            "material (cgba's two copies carried different citation strings for the same paper; "
            "one arXiv id sat on 5 of 54 index rows). A consumer declares a Citation REFERENCE "
            "(slugs only); content lives only here, so a second copy cannot exist to drift."
        ),
        defined_once=("Work", "Citation", "declared_citations", "validate_citation"),
        # The retired spelling is BANNED, not deprecated (D19): `Attribution` was the per-method
        # class attribute this registry replaces, and the vocabulary statute fences it tree-wide.
        banned_symbols=("Attribution", "PaperManifest"),
    ),
    Home(
        name="method paper-packaging map (`paper_packages` / `package_citation`)",
        owns=(
            "which directory holds each kind's per-paper packages, that kind's recipe-module "
            "basename and dotted import prefix, and the resolver from a package to its declared "
            "citation"
        ),
        home_files=("cmt/provenance.py",),
        symbols=("paper_packages", "package_citation", "recipe_module_path", "package_kinds"),
        tier="S",
        rationale=(
            "The packaging half, split from the credit half: attribution CONTENT moved to "
            "cmt/citations.py, and what remains here is the one map of the method-package layout "
            "the DAG guards and the packaging invariant both walk. `probe` is in the map now — its "
            "absence is exactly why 14 probe paper.toml files were read by nothing."
        ),
        defined_once=("paper_packages", "package_citation", "recipe_module_path"),
    ),
    Home(
        name="lifecycle tag set (`WIP` / `is_wip_path` / `is_wip_module`)",
        owns=(
            "which production code the tree KEEPS but does not yet TRUST — the WIP tag registry, "
            "each entry's reason and its graduation evidence, plus the two predicates that resolve "
            "a repo-relative path and a dotted module name against the tag set"
        ),
        home_files=("cmt/lifecycle.py",),
        symbols=("WIP", "WipEntry", "wip_paths", "is_wip_path", "is_wip_module"),
        tier="S",
        cites="classified-surface",
        rationale=(
            "D30 `lifecycle-tagged-trust` names ONE tag set, and it has two consumers that must "
            "never disagree: the import fence (tests/guards/test_bb_wip.py — nothing untagged may "
            "depend on anything tagged) and the sweep expander's fail-loud runtime gate "
            "(cmt.sweep.expand._refuse_wip_axes, which is the ONLY defence at that seam because no "
            "AST walk can see importlib.import_module of a name held in a dict — adoption ruling "
            "38(c)). A second spelling of the tag set is the specific catastrophe this fences: the "
            "fence would certify an untagged surface the expander still lets run, so the tree would "
            "be green while shipping exactly the dependency D30 exists to forbid. The predicates "
            "are fenced with the data because 'is this path tagged?' answered two ways is the same "
            "divergence one step later — a prefix entry (`cmt/methods/causal/`) and an exact-module "
            "entry (`cmt/stages/causal.py`) must compose identically for both consumers."
        ),
        defined_once=("WIP", "wip_paths", "is_wip_path", "is_wip_module"),
        routes_through=(
            ("is_wip_module", ("cmt/sweep/expand.py",)),
        ),
    ),
    Home(
        name="per-node cost meter (`cmt/cost.py`)",
        owns="what a node COST — wall / accelerator seconds, the gpu-touched flag, peak accelerator memory",
        home_files=("cmt/cost.py",),
        symbols=("COST_KEYS", "start_leaf", "sample", "slurm_job_id"),
        tier="S",
        rationale=(
            "The mad_quirky finding — one probe burning ~88% of a campaign's GPU-hours in a "
            "pure-Python matrix inverse — was found BY HAND from epoch-dir mtimes, after the "
            "GPU-hours were spent, because nothing recorded what anything cost (TRANSITION.md §4.9). "
            "The meter is homed once: COST_KEYS names the block ONE time so the writer "
            "(artifact_tree.tree), the read side and the tests share a spelling — a hand-spelled read "
            "key changes no content hash, so it would mis-join silently while every identity guard "
            "stayed green (D2). The guarded torch read is confined here too: it is the only place in "
            "core that may touch the accelerator, and it must swallow every failure, because an "
            "unmeasured node is a missing row in a sort while a crashed node is a lost GPU-hour."
        ),
        defined_once=("COST_KEYS", "start_leaf", "sample", "slurm_job_id"),
        routes_through=(
            ("start_leaf", ("cmt/stages/_chain.py", "cmt/stages/train.py")),
            ("sample", ("cmt/artifact_tree/tree.py",)),
        ),
    ),
    Home(
        name="per-node failure sidecar + GPU-escalation rule (`failures.json`)",
        owns=(
            "what has FAILED at a node, in what CLASS, and on what hardware — the hash-invisible "
            "failures.json sidecar (its file name, its keys, the full attempt list, the "
            "memory-class max-watermark and the code-class failure block), the classification rule "
            "itself, and the two eligibility predicates every worker asks before building"
        ),
        home_files=("cmt/artifact_tree/tree.py",),
        symbols=(
            "FAILURES_SIDECAR", "FAILURE_WATERMARK_KEY", "FAILURE_ATTEMPTS_KEY",
            "FAILURE_KIND_KEY", "FAILURE_KIND_MEMORY", "FAILURE_KIND_CODE", "FAILURE_CODE_KEY",
            "FAILURE_RECLASSIFIED_KEY", "CODE_FAILURE_ATTEMPT_LIMIT", "MEMORY_KILL_EXIT_CODES",
            "MEMORY_FAILURE_SIGNATURES", "CODE_FAILURE_SIGNATURES", "classify_failure",
            "read_failures", "failure_watermark", "memory_eligible", "record_failure",
            "code_failure", "code_eligible",
        ),
        tier="S",
        rationale=(
            "The retry rule it replaces was per-worker and in-memory, which is precisely why it "
            "failed: state that dies with the job cannot learn, so one node accumulated 396 "
            "identical attempts across 98 separate jobs (ledger `worker-give-up-bound-unreachable`). "
            "Homing the record beside the NODE makes it fleet-wide by construction. It is homed with "
            "provenance rather than in the runner because the writer, the reader and the eligibility "
            "predicate must share one spelling of the watermark: this file is invisible to every "
            "content hash and every analysis cut, so a hand-spelled second reader would mis-decide "
            "which cards may build a node while every identity guard stayed green (D2). The "
            "comparison scale is part of the home — torch's total_memory only, never SLURM's "
            "advertised size, which disagrees (44.39 vs 48) and would mis-order the tiers. The "
            "CLASSIFICATION joined the home on 2026-09-06 for the same reason the watermark did: "
            "the live recorder (runner) and the legacy reader (this file) must decide 'memory or "
            "code' by ONE rule, because two spellings of it would let a node be parked by one and "
            "released by the other — the failure mode that filed 31 deterministic composite-model "
            "errors as a 94.97 GiB hardware fact and left no eligible card in the partition."
        ),
        defined_once=(
            "FAILURES_SIDECAR", "read_failures", "failure_watermark", "memory_eligible",
            "record_failure", "classify_failure", "code_failure", "code_eligible",
            "MEMORY_KILL_EXIT_CODES", "CODE_FAILURE_SIGNATURES", "CODE_FAILURE_ATTEMPT_LIMIT",
        ),
        routes_through=(
            ("memory_eligible", ("cmt/sweep/runner.py",)),
            ("record_failure", ("cmt/sweep/runner.py",)),
            ("code_eligible", ("cmt/sweep/runner.py",)),
            ("classify_failure", ("cmt/sweep/runner.py",)),
        ),
    ),
    # --- the September training schema (build items B1/B2, 2026-09-04) ---------------------------
    Home(
        name="`TRAINING_DEFAULTS` + `materialize_training` + `training_setting`",
        owns="the training level's optimization knobs: defaults, drop-when-default, read accessor, slug tokens",
        home_files=("cmt/config_levels.py",),
        symbols=(
            "TRAINING_DEFAULTS", "TUNING_DEFAULTS", "materialize_training", "training_setting",
            "tuning_setting", "training_knob_tokens",
        ),
        tier="S",
        rationale=(
            "Eight optimizer settings (LR schedule, warmup, min_lr, batch, accumulation, weight "
            "decay, sequence cap, loss mask) plus the adapter dropout were LITERALS in "
            "cmt/stages/train.py: unsweepable, and — because a constant that changes the trained "
            "model IS identity — two runs under different optimizers shared one address. Homing "
            "them here puts the DEFAULT and the READ of that default in one place, which is what "
            "the drop-when-default rule needs to be sound: a knob is absent from the config exactly "
            "when it is at its default, so a leaf that re-spelled `8` while this table said `16` "
            "would train a recipe the node's hash does not denote — silently, with every identity "
            "guard green. The expander routes its materialization and slug tokens through the same "
            "home so the address and the directory name can never disagree about which knobs are "
            "at default (D2)."
        ),
        defined_once=(
            "TRAINING_DEFAULTS", "TUNING_DEFAULTS", "materialize_training", "training_setting",
            "tuning_setting", "training_knob_tokens",
        ),
        routes_through=(
            ("training_setting", ("cmt/stages/train.py",)),
            ("tuning_setting", ("cmt/stages/train.py",)),
            ("materialize_training", ("cmt/sweep/expand.py",)),
            ("training_knob_tokens", ("cmt/sweep/expand.py",)),
        ),
    ),
    Home(
        name="`scheduler_plan` — the LR schedule over a training node's HORIZON",
        owns="the one resolution of schedule/warmup/min_lr into a transformers scheduler + the resume offset",
        home_files=("cmt/train_schedule.py",),
        symbols=("SchedulerPlan", "scheduler_plan", "steps_per_epoch", "assert_supported"),
        tier="S",
        rationale=(
            "The training leaf trains a node in BLOCKS (--train-to may arrive as one 10-epoch drain "
            "or as 2+8) and builds a FRESH trainer per block. Under the pre-B1 constant LR that was "
            "benign; under any annealing schedule a per-block scheduler would run a COMPLETE anneal "
            "over the remaining epochs, so a resumed run and a one-shot run of the SAME ADDRESS "
            "would be different experiments decided by how the cluster drained them. The horizon "
            "arithmetic and the fast-forward offset therefore live in ONE torch-free place — which "
            "is also what makes the resume claim testable on CPU, where the training stack is not "
            "installed."
        ),
        defined_once=("SchedulerPlan", "scheduler_plan", "steps_per_epoch", "assert_supported"),
        routes_through=(("scheduler_plan", ("cmt/stages/train.py",)),),
    ),
)


# --- The September record surface, core half (S1-september 3.5; ruling `loss-curve-to-wandb`) ----
HOMES_core_records: tuple[Home, ...] = (
    Home(
        name="tracking seam (`cmt/tracking.py`) — run identity + the per-node W&B record",
        owns=(
            "the derived tracking run identity (id = the full materialized parent hash chain, the "
            "readable name, the filter tags, the config), the record built from a node's durable "
            "sidecars, the key registry the schema document compiles from, and the client seam"
        ),
        home_files=("cmt/tracking.py",),
        symbols=(
            "enabled", "run_identity", "build_record", "completed_epoch_dirs", "init_run",
            "log_record", "upload_record", "log_epoch", "log_steps", "log_generations",
            "finish_run",
        ),
        tier="S",
        rationale=(
            "One run per training node, written incrementally by ONE producer (the upload "
            "instrument) as epochs and their sidecars land. A re-upload lands on the same run only "
            "because the id is DERIVED from the node dir rather than handed around, so "
            "`run_identity` is a read-key and is homed exactly like a join key; every W&B key is "
            "spelled here once, so the schema document and the manifest of what was sent cannot "
            "disagree with the record. The seam is also the reason `import wandb` appears nowhere "
            "else: the lazy import, the disabled-by-default check and the never-raises contract "
            "hold at the one client site."
        ),
        defined_once=(
            "run_identity", "build_record", "completed_epoch_dirs", "init_run", "log_record",
            "upload_record", "log_epoch", "log_steps", "log_generations", "finish_run",
        ),
        routes_through=(
            ("build_record", ("cmt/instruments/wandb_upload.py",)),
            ("upload_record", ("cmt/instruments/wandb_upload.py",)),
            ("completed_epoch_dirs", ("cmt/instruments/wandb_upload.py",)),
        ),
    ),
    Home(
        name="training loss-curve contract (`cmt/loss_curve_io.py`)",
        owns=(
            "the per-step training loss-curve sidecar: its name, the block-span shape, the kept "
            "trainer fields, the upsert, and the completeness predicate"
        ),
        home_files=("cmt/loss_curve_io.py",),
        symbols=(
            "LOSS_CURVE_SIDECAR", "KEPT_FIELDS", "new_curve", "clean_record", "upsert_block",
            "loss_curve_complete", "flat_records",
        ),
        tier="S",
        rationale=(
            "A separate home from `logprob_io` because it is a different artifact with a "
            "different shape and a different consumer: the curve is per-STEP and per-BLOCK where "
            "the records are per-position and per-epoch, and folding it into a module named for "
            "logprobs would make that module's name a lie. It is core, on the `ppl_io` precedent, "
            "because the emitter is the training leaf and the reader is the CPU analysis layer. "
            "The UPSERT is the part that must exist once: the trainer's log history is cumulative "
            "within a block, so an epoch-end flush that appended would duplicate every step once "
            "per epoch and still look like a curve."
        ),
        defined_once=(
            "new_curve", "clean_record", "upsert_block", "loss_curve_complete", "flat_records",
        ),
        routes_through=(("upsert_block", ("cmt/stages/train.py",)),),
        no_literal=((('"loss_history.json"',), ("cmt/loss_curve_io.py",)),),
    ),
    Home(
        name="held-out probe registry (`cmt/ppl_probe.py`)",
        owns=(
            "which held-out corpus a node's perplexity / KL / logprob record is measured and read "
            "on: the base-source FAMILIES (the CORPUS family a cut must subtract, and the per-pool "
            "DISPATCH families inside it), the probe rows (name + data/base file), the default, "
            "the dataset -> probe resolution, and the sibling probes over one corpus"
        ),
        home_files=("cmt/ppl_probe.py",),
        symbols=(
            "ALPACA_FAMILY", "ULTRACHAT_FAMILY", "ULTRACHAT_LENIENT_FAMILY",
            "ULTRACHAT_STRICT_FAMILY", "ULTRACHAT_CLEAN_FAMILY", "ULTRACHAT_CLEAN_32000_FAMILY",
            "ULTRACHAT_CLEAN_64000_FAMILY",
            "ProbeCorpus", "PROBE_CORPORA", "DEFAULT_PROBE",
            "ALPACA_PROBE", "ULTRACHAT_PROBE", "ULTRACHAT_STRICT_PROBE", "ULTRACHAT_CLEAN_PROBE",
            "ULTRACHAT_CLEAN_32000_PROBE", "ULTRACHAT_CLEAN_64000_PROBE", "probe_corpus_names",
            "sibling_probe_corpora", "get_probe_corpus",
            "probe_path", "dataset_source", "probe_for_dataset", "probe_for_config",
        ),
        tier="S",
        rationale=(
            "FIVE consumers on four DAG nodes need the same answer to 'which probe does this node "
            "belong to', and the one-way DAG lets none of them reach another: the engine LOADER "
            "(cmt/engine/ppl.py), the training EMITTER (cmt/stages/train.py), the read side "
            "(cmt/analysis/drift.py — which may never import cmt.engine), the baseline INSTRUMENT "
            "(cmt/instruments/base_ppl.py), and the probe CUTTER (cmt/datagen/). Core, on the "
            "ppl_io / september_pools precedent. It exists because the leaf could NOT reach the "
            "family lists where they were (cmt/datagen/september_pools.py, and datagen -> stages "
            "is one-way) and so pinned its corpus to a constant heldout_alpaca: an "
            "UltraChat-trained node was then measured against a corpus neither it nor its twin "
            "ever saw, producing a valid, disjoint and UNINFORMATIVE divergence that does not "
            "fail (ledger ultrachat-ppl-probe-is-hardcoded-alpaca; S1-september 8.10). The two "
            "retired constants are BANNED, not deprecated (D19): stages.train.PPL_CORPUS and "
            "engine.ppl._CORPUS_FILE were the two places the corpus was decided, and either one "
            "reappearing re-pins the selection. The corpus NAME literals are confined here too, "
            "so a consumer reaches for the constant rather than retyping a string whose only "
            "definition of correctness is which family it belongs to. From 2026-09-07 one corpus "
            "may carry MORE THAN ONE probe (a second cut of UltraChat under the strict filter), "
            "which splits the family question in three and puts all three here: the DISPATCH "
            "families (which pool reads which probe), the CORPUS family (what a cut subtracts), "
            "and the sibling list (which other probe over the same seeded order the cut must also "
            "subtract). A probe file is not a registered dataset, so nothing but this registry can "
            "answer the third — and a second spelling of any of them would have the cutter "
            "subtract one set while the fence checks another, which is silent overlap between two "
            "slices each correct in isolation."
        ),
        defined_once=(
            "ALPACA_FAMILY", "ULTRACHAT_FAMILY", "ULTRACHAT_LENIENT_FAMILY",
            "ULTRACHAT_STRICT_FAMILY", "ULTRACHAT_CLEAN_FAMILY", "ULTRACHAT_CLEAN_32000_FAMILY",
            "ULTRACHAT_CLEAN_64000_FAMILY",
            "ProbeCorpus", "PROBE_CORPORA", "DEFAULT_PROBE",
            "ALPACA_PROBE", "ULTRACHAT_PROBE", "ULTRACHAT_STRICT_PROBE", "ULTRACHAT_CLEAN_PROBE",
            "ULTRACHAT_CLEAN_32000_PROBE", "ULTRACHAT_CLEAN_64000_PROBE", "probe_corpus_names",
            "sibling_probe_corpora", "get_probe_corpus",
            "probe_path", "dataset_source", "probe_for_dataset", "probe_for_config",
        ),
        banned_symbols=("PPL_CORPUS", "_CORPUS_FILE"),
        routes_through=(
            ("probe_path", ("cmt/engine/ppl.py", "cmt/datagen/paths.py")),
            ("probe_for_config", ("cmt/stages/train.py", "cmt/analysis/drift.py")),
            ("DEFAULT_PROBE", (
                "cmt/stages/train.py", "cmt/analysis/drift.py", "cmt/instruments/base_ppl.py",
            )),
            ("ALPACA_FAMILY", ("cmt/datagen/september_pools.py",)),
            ("ULTRACHAT_FAMILY", ("cmt/datagen/september_pools.py",)),
            ("ULTRACHAT_STRICT_PROBE", ("cmt/datagen/september_pools.py", "cmt/datagen/paths.py")),
            ("ULTRACHAT_CLEAN_PROBE", ("cmt/datagen/september_pools.py", "cmt/datagen/paths.py")),
            ("ULTRACHAT_CLEAN_32000_PROBE",
             ("cmt/datagen/september_pools.py", "cmt/datagen/paths.py")),
            ("ULTRACHAT_CLEAN_64000_PROBE",
             ("cmt/datagen/september_pools.py", "cmt/datagen/paths.py")),
            ("sibling_probe_corpora", ("cmt/datagen/september_pools.py",)),
        ),
        no_literal_tree_wide=(
            (
                ("heldout_alpaca", "heldout_ultrachat"),
                (
                    (
                        "cmt/datagen/__init__.py",
                        "the package __all__ re-exports the builder FUNCTION "
                        "ensure_heldout_alpaca; the fragment matches its name, not a corpus "
                        "selection — the builder writes through paths.HELDOUT_ALPACA_PATH, which "
                        "routes here",
                    ),
                    (
                        "cmt/analysis/defects.py",
                        "the defect registry's human-readable description of "
                        "probe-corpus-inside-training-pool NAMES the affected corpus in prose; it "
                        "is a note a reader sees, not a selection key (the predicate beside it "
                        "selects through drift.PROBE_CORPUS, which is this home's constant)",
                    ),
                ),
            ),
        ),
    ),
)
