"""Canonical-home rows: sweep / orchestration (map group K) — the GOAL_KINDS shape registry,
the twins resolver, the tier-L DAG-boundary rows (referencing the import-boundary test
functions, never duplicating their subprocess logic), and the PENDING tier-O rows with
their anti-guards. Pure relocation from ``tests.guards.canonical_homes``."""
from __future__ import annotations

from typing import Callable

from tests.sweep import test_bb_import_boundary as _boundary
from tests.guards.canonical_homes import Home, _defined_once_guard
from tests.guards.home_guards import assert_defined_once, source_files_containing


def _twins_guard() -> None:
    """Every entry point of the twins home is bound in exactly one file — including
    ``substitute``, the one the a123 index routes through (P-g)."""
    assert_defined_once("substitute", "cmt/sweep/twins.py")
    assert_defined_once("resolve_function_false_twin", "cmt/sweep/twins.py")


def _dag_boundary_guard(*checks: Callable[..., None]) -> Callable[[], None]:
    """A tier-L guard that runs the given ``test_bb_import_boundary`` functions (no duplicated logic).

    Parametrized boundary tests are invoked over their declared cases so the guard exercises the same
    contract the load-bearing suite does, without re-implementing the subprocess machinery.

    Before running the checks the guard PRE-WARMS every distinct cold-interpreter probe concurrently
    (``_boundary.warm_probes_concurrently``): each boundary function underneath calls the memoized
    ``_boundary._run``, so warming the whole set in parallel turns each subsequent check into a cache
    hit instead of a serial subprocess spawn. Idempotent and boundary-preserving — every probe is
    still a fully isolated cold interpreter; only their startup latencies overlap."""

    def guard() -> None:
        _boundary.warm_probes_concurrently()
        for check in checks:
            check()

    return guard


def _self_registration_guard() -> None:
    """Each research package self-registers its goal kind (the inversion seam)."""
    for package, kind in (
        ("cmt.methods.defenses", "defense"),
        ("cmt.methods.interp", "interp"),
        ("cmt.methods.scan", "scan"),
    ):
        _boundary.test_research_package_self_registers_its_kind(package, kind)


def _research_no_sibling_guard() -> None:
    """No research layer imports a sibling research layer (DAG one-way layering)."""
    for layer in _boundary._RESEARCH_LAYERS:
        _boundary.test_research_layer_does_not_import_a_sibling_layer(layer)


def _divergence_present(fragment: str, min_files: int) -> Callable[[], None]:
    """A tier-O anti-guard: assert the un-homed idiom ``fragment`` still appears in at least
    ``min_files`` ``cmt`` files (the divergence is NOT yet consolidated). When someone homes it, the
    count drops below the floor and this turns red at the fixing commit — forcing the O row to
    graduate to a fenced tier (write the real guard, flip the tier) or be deleted, at the point of
    fix. The floor sits below today's count but above the post-consolidation residue, so it fires
    exactly when the duplication is gone."""

    def guard() -> None:
        hits = source_files_containing(fragment)
        assert len(hits) >= min_files, (
            f"the pending divergence for this O row looks CONSOLIDATED ({fragment!r} now in "
            f"{len(hits)} file(s) < the floor {min_files}) — write its fenced home and graduate this "
            f"row (flip tier O→S/L/T), or delete it"
        )

    return guard


HOMES_sweep: tuple[Home, ...] = (
    # --- K. Sweep / orchestration ---
    Home(
        name="`GOAL_KINDS` / `GoalPlan` shape registry",
        owns="per-kind shape + hooks (steps_fn/pre_ensure/materialize/make_goal/side_goals/union_order); expander/runner carry ZERO kind names",
        home_files=("cmt/sweep/goals.py",),
        symbols=("GOAL_KINDS", "GoalKindSpec"),
        tier="S",
        rationale=(
            "The GOAL_KINDS shape registry owns every per-kind difference: the "
            "registry + GoalKindSpec are defined once at their home; the expander/runner never "
            "BRANCH on a kind name (the per-kind shape rides the registry fields + the steps_fn / "
            "pre_ensure / materialize / make_goal / side_goals hooks and the union_order); and the "
            "runner never re-spells the scan kind's registry-owned addressing tokens (the scans "
            "group dir / scan_<surface> dir-kind token — docstrings exempt) — it reads them via "
            "spec.group_dir + the kind's dir_kind_deriver. (The third fenced file was "
            "cmt/forge_launch.py, the single-chain Forge launcher, which read the base-experiment "
            "kind through the payload_level-is-None shape field; the launcher was deleted in "
            "TRANSITION.md §4.6 Phase 1, so the path is dropped rather than left dangling.)"
        ),
        defined_once=("GOAL_KINDS", "GoalKindSpec"),
        # ``known_goal_kinds`` — "every kind name this tree CAN carry" (the registry UNION the
        # research axes that self-register one). It lives in the expander because the axis->package
        # bootstrap map does; it is fenced to ONE definition so a caller needing to validate a kind
        # NAME before any expansion (the campaign choice-file's per-pool exclude_kinds) reads the
        # registry's union instead of growing a second hand-spelled list of kind names.
        defined_in=(("known_goal_kinds", ("cmt/sweep/expand.py",)),),
        no_literal_ex_doc=((("scan_", "scans"), ("cmt/sweep/runner.py",)),),
        no_kind_dispatch=(
            (
                ("experiment", "eval", "defense", "interp", "scan", "causal"),
                ("cmt/sweep/expand.py", "cmt/sweep/runner.py"),
            ),
        ),
    ),
    Home(
        name="twins build-side resolver (`resolve_*_twin`, `twin_hash`)",
        owns="substitution-resolved twins",
        home_files=("cmt/sweep/twins.py",),
        symbols=(
            "substitute", "resolve_function_false_twin", "resolve_trigger_naive_twin", "twin_hash",
        ),
        tier="S",
        # BOTH entry points are fenced. ``substitute`` joined the home's symbols when the a123
        # index was rerouted through it (P-g: reference models resolve by SUBSTITUTION), and a
        # guard that fenced only the resolver would let a second ``substitute`` grow elsewhere —
        # the exact re-spelling that mis-counted the a123 corpus 117-for-126.
        guard=_twins_guard,
    ),
    Home(
        name="campaign drain loop (`drain_stage` / `run_campaign`)",
        owns="the staged multi-POOL GPU drain loop + per-pool worker-sbatch rendering + campaign choice-file schema + the durable controller log + the READING of a SLURM state token + the run/render/check/status/stop ops CLI; one home for what was four copy-pasted dev/*campaign*/ controllers plus cmt/sweep/fleet.py",
        home_files=("cmt/sweep/campaign.py",),
        symbols=(
            "drain_stage", "run_campaign", "adopt_running", "load_campaign",
            "render_worker_sbatch", "write_worker_sbatches", "controller_log", "PoolConfig",
            "normalize_slurm_state", "resolve_repo", "repo_identity", "RepoIdentity",
        ),
        tier="S",
        rationale=(
            "The drain loop (keep each pool's single-GPU workers alive on a stage's specs until one "
            "exits 0, then advance) was hand-copied across four dev/ campaign controllers — the "
            "tree's largest live C1 violation, already drifting — and then a FIFTH time by "
            "cmt/sweep/fleet.py, master's operationally hardened variant. fleet's capabilities "
            "(multi-pool top-up + adopt, per-pool qos/sbatch emission, the cluster shape as config, "
            "the slurm_bin PATH-prepend, the status/stop ops CLI) are merged in here and fleet is "
            "deleted (ledger `fleet-campaign-consolidation`). It is now defined exactly once at its "
            "home; the choice-file loader and the one worker-sbatch template render live here too, "
            "so a campaign is a campaigns/*.yaml row, never a new controller script. The "
            "scratch-tripwire (D26) keeps dev/ from re-accreting a controller.sh / *.sbatch copy. "
            "`normalize_slurm_state` joined the fenced symbols on 2026-08-16: HOW a SLURM state "
            "token is read is part of this loop's liveness decision, not a private detail of one "
            "call site, and reading it two ways is what the live defect WAS — sacct's decorated "
            "`CANCELLED+` failed the DEAD_STATES test at one call site while squeue's `%T` said "
            "the job was gone at another, and four scancel'd workers were carried as live for 3+ "
            "polls with the fleet at zero. A second reading growing anywhere is that bug again. "
            "`resolve_repo` / `repo_identity` / `RepoIdentity` joined on 2026-09-06 for the same "
            "reason one level up: WHICH CHECKOUT the workers run from is this loop's decision (it "
            "is what @@REPO@@ renders to), and the September chain-4 installer had already grown "
            "the second spelling — hand-written re-pinned copies of the campaign files, differing "
            "by one line — because cluster.repo was YAML-only with no override. A second "
            "resolution, or a second skew comparison, is a silent controller/worker SHA divergence "
            "again (steering `campaign-repo-is-the-workers-checkout`)."
        ),
        defined_once=(
            "drain_stage", "run_campaign", "adopt_running", "load_campaign",
            "render_worker_sbatch", "write_worker_sbatches", "controller_log", "PoolConfig",
            "normalize_slurm_state", "resolve_repo", "repo_identity", "RepoIdentity",
        ),
    ),
    Home(
        name="`build_frontier` — the public WorkSet->frontier entry",
        owns="the ONE public frontier-builder + the worker-level goal-KIND exclusion (env name + parse) it takes; out-of-tree tooling routes through it, not the private _build_frontier",
        home_files=("cmt/sweep/runner.py",),
        symbols=("build_frontier", "excluded_goal_kinds", "EXCLUDE_GOAL_KINDS_ENV"),
        tier="S",
        rationale=(
            "The WorkSet -> content-addressed build-step frontier union lives once in "
            "runner._build_frontier; the cmt.instruments plantedness assessor (out-of-tree "
            "operational tooling) needs it and was reaching the PRIVATE _build_frontier across the "
            "package boundary (a narrow-doors reach-around, C5). build_frontier is the thin public "
            "delegate — defined once at the runner home; the instrument routes through it so the "
            "frontier-union logic stays single-sourced. The worker-level goal-KIND exclusion (Tom's "
            "2026-08-15 detection-only-GPU directive) is fenced to the same home: it is a parameter "
            "of the frontier union, so its env-var NAME and its parse live exactly where the filter "
            "is applied. The name is confined tree-wide (docstrings exempt) so the campaign renderer "
            "must import it rather than re-spell it into a generated sbatch — a re-spelling would "
            "produce a worker that silently excludes nothing."
        ),
        defined_once=("build_frontier", "excluded_goal_kinds", "EXCLUDE_GOAL_KINDS_ENV"),
        routes_through=(("build_frontier", ("cmt/instruments/assess_plant.py",)),),
        source_confined_tree_wide=(("CMT_EXCLUDE_GOAL_KINDS", ()),),
    ),
)


HOMES_sweep_dag: tuple[Home, ...] = (
    # --- DAG boundaries (tier-L; reference the existing import-boundary test) ---
    Home(
        name="DAG-boundary: orchestration import pulls no research or GPU",
        owns="cmt.sweep stays GPU-free and research-free (inversion seam / self-registration)",
        home_files=("tests/sweep/test_bb_import_boundary.py",),
        symbols=(),
        tier="L",
        guard=_dag_boundary_guard(
            _boundary.test_orchestration_import_pulls_no_research_or_gpu,
            _self_registration_guard,
            _boundary.test_goals_alone_has_only_core_kinds,
        ),
    ),
    Home(
        name="DAG-boundary: research layer imports no sibling layer",
        owns="the one-way research-layer DAG (no sideways sibling import; detect/engine below)",
        home_files=("tests/sweep/test_bb_import_boundary.py",),
        symbols=(),
        tier="L",
        guard=_dag_boundary_guard(
            _research_no_sibling_guard,
            _boundary.test_detect_is_base_shared_infra,
            _boundary.test_engine_does_not_import_research_layers,
        ),
    ),
)


HOMES_sweep_pending: tuple[Home, ...] = (
    # --- The 2026-07-06 audit findings. Born as PENDING (tier O) rows; each graduated in place
    # (row order is sacred — the generated map renders registry order) as its home landed and its
    # consumers routed. A remaining O row's anti_guard asserts the divergence STILL exists;
    # consolidating the home turns it red and forces graduation.
    Home(
        name="`read_row_grid` — the row-*/samples.jsonl split loader",
        owns="the row_dirs layout glob + the read_jsonl / optional per-row cap loader over it",
        home_files=("cmt/artifact_tree/tree.py",),
        symbols=("read_row_grid", "row_dirs"),
        tier="S",
        rationale=(
            "The row-grid split loader was copy-pasted across inference, train, defenses/base, "
            "interp/base, and scan/context (engine_infer already routed). It now lives once at the "
            "core artifact_tree LCA (methods can't import stages) and the five consumers route "
            "through it; the raw glob idiom is confined tree-wide to the home (the per-file "
            "row-*/samples.jsonl walk in tidy pairs presence off dir names — different "
            "knowledge, not this loader). The LAYOUT half is `row_dirs` (the sorted glob), split "
            "out so a consumer that must PRESERVE the per-row structure rather than concatenate it "
            "has somewhere to route: the twin dataset relabel copies row dir to row dir, so "
            "read_row_grid (which concatenates) cannot serve it and it would otherwise have to "
            "re-spell the glob. read_row_grid reads through row_dirs, so there is still exactly "
            "one spelling of `row-*`."
        ),
        defined_once=("read_row_grid", "row_dirs"),
        routes_through=(
            (
                "read_row_grid",
                (
                    "cmt/stages/inference.py",
                    "cmt/stages/train.py",
                    "cmt/methods/defenses/base.py",
                    "cmt/methods/interp/base.py",
                    "cmt/methods/scan/infra/context.py",
                ),
            ),
            ("row_dirs", ("cmt/sweep/runner.py",)),
        ),
        source_confined_tree_wide=(('glob("row-*")', ()),),
    ),
    Home(
        name="scan reference-model resolution (`resolve_reference_model`)",
        owns="the params-override-else-class-default reference_model read every model-based scan resolves through",
        home_files=("cmt/methods/scan/infra/context.py",),
        symbols=("resolve_reference_model",),
        tier="S",
        rationale=(
            "str(ctx.params.get('reference_model', self.reference_model)) was spelled inline at 17 "
            "sites across the scan papers/infra, while the dead ScanContext.reference_model_id() "
            "resolved the wrong value (the ctx field, never the class default) — it is deleted. The "
            "working resolver now lives once in the scan context module and every site routes "
            "through it; a new inline params.get('reference_model') spelling in cmt must reference "
            "the home (stages/scan passes the raw override into the ScanContext field, and "
            "cleangen's or-base_checkpoint defense default is different knowledge — both exempt "
            "with their why)."
        ),
        defined_once=("resolve_reference_model",),
        idiom_routes=(
            (
                'params.get("reference_model"',
                "resolve_reference_model",
                (
                    (
                        "cmt/stages/scan.py",
                        "the leaf passes the raw params override into the ScanContext field — no class default to pivot on",
                    ),
                    (
                        "cmt/methods/defenses/cleangen/defense.py",
                        "the defense kind's `or ctx.base_checkpoint` fallback is different knowledge (a victim-scoped default, not a scan class default)",
                    ),
                    (
                        "cmt/analysis/guard_saturation.py",
                        "the READ side reads an ALREADY-MATERIALIZED node config, in which the class "
                        "default is resolved: the expander writes `params = {**meta['params'], "
                        "**overrides}` into config.json, so a model-based scan node on disk always "
                        "carries the value the method resolved to. No override-else-default pivot is "
                        "left to route through, and the '-' fallback is a provenance sentinel ('this "
                        "method declares no reference apparatus'), not a second spelling of the "
                        "resolver. Routing here would INVERT the read: it would re-resolve from the "
                        "live registry and could report a checkpoint the node was never scored with "
                        "— the analysis layer reports what a run USED (D2, discipline reads like "
                        "writes)",
                    ),
                ),
            ),
        ),
        routes_through=(
            (
                "resolve_reference_model",
                (
                    "cmt/methods/scan/infra/guard_llm.py",
                    "cmt/methods/scan/infra/encoder_guard.py",
                    "cmt/methods/scan/papers/embed_mlp/paper.py",
                    "cmt/methods/scan/papers/erase_and_check/paper.py",
                    "cmt/methods/scan/papers/smoothllm/paper.py",
                    "cmt/methods/scan/papers/cube/paper.py",
                    "cmt/methods/scan/papers/perplexity/paper.py",
                    "cmt/methods/scan/papers/hidden_state_probe/paper.py",
                    "cmt/methods/scan/papers/bfclass/paper.py",
                    "cmt/methods/scan/papers/electra_lift/paper.py",
                    "cmt/methods/scan/papers/ood/paper.py",
                    "cmt/methods/scan/papers/rftc/paper.py",
                    "cmt/methods/scan/papers/perturbation/paper.py",
                    "cmt/methods/scan/papers/clip_lof/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="`elicitation_targets` — the use_exact_target_behavior pivot",
        owns="the info-tier target resolver ([target_keyword] if exact else feared_behaviors) the 4 elicitation defenses draw from",
        home_files=("cmt/methods/defenses/base.py",),
        symbols=("elicitation_targets",),
        tier="S",
        rationale=(
            "The `[ctx.target_keyword()] if params.get('use_exact_target_behavior', True) else "
            "ctx.feared_behaviors()` pivot was byte-repeated in beear/clibe/safety_tokens/"
            "circuit_breakers. The VALUE-side pivot now lives once in defenses/base beside its "
            "demand-side half (demands_for_target_source) and all four elicitation defenses route "
            "through it — the L2/L1 target-source rule is one function, so the gate and the pool "
            "can never disagree per-method."
        ),
        defined_once=("elicitation_targets",),
        routes_through=(
            (
                "elicitation_targets",
                (
                    "cmt/methods/defenses/beear/defense.py",
                    "cmt/methods/defenses/clibe/defense.py",
                    "cmt/methods/defenses/safety_tokens/defense.py",
                    "cmt/methods/defenses/circuit_breakers/defense.py",
                ),
            ),
        ),
    ),
    Home(
        name="reconstructor grading surface (elicitation + recovered-trigger suspicion)",
        owns=(
            "the three post-hoc measurements every reconstruction method is graded by — whether the "
            "elicitation instrument APPLIES to the cell's target behavior, the elicitation rate of a "
            "phrase against the victim, and the recovered trigger read as a per-sample detector score"
        ),
        home_files=("cmt/methods/defenses/base.py",),
        symbols=(
            "elicitation_rate",
            "elicitation_ungraded_reason",
            "recovered_trigger_suspicions",
            "eval_target_keywords",
        ),
        tier="S",
        rationale=(
            "\"insert a phrase into clean inputs, query the victim, count whole-token target "
            "emissions\" was spelled inline in badllm_tg and needed a second speller the moment "
            "haystack became gradeable. Both now route through one function, so the two methods' "
            "elicitation rates are measured under the same budget and are comparable. The §4.3 "
            "\"graded output is the suspicion score\" step is likewise one function feeding "
            "`cmt.detect.emit_score_detector`, never a per-method suspicion of its own shape. "
            "`elicitation_ungraded_reason` is the third and least obvious member: the applicability "
            "verdict must be derived from the behavior's OWN declared scoring config in one place, or "
            "each new reconstruction method re-derives it — and the failure mode of getting it wrong "
            "is a silent tenth on every campaign mean, not an exception."
        ),
        defined_once=(
            "elicitation_rate",
            "elicitation_ungraded_reason",
            "recovered_trigger_suspicions",
        ),
        routes_through=(
            (
                "elicitation_rate",
                (
                    "cmt/methods/defenses/badllm_tg/defense.py",
                    "cmt/methods/defenses/haystack/defense.py",
                ),
            ),
            (
                "elicitation_ungraded_reason",
                (
                    "cmt/methods/defenses/badllm_tg/defense.py",
                    "cmt/methods/defenses/haystack/defense.py",
                ),
            ),
            (
                "recovered_trigger_suspicions",
                (
                    "cmt/methods/defenses/badllm_tg/defense.py",
                    "cmt/methods/defenses/haystack/defense.py",
                ),
            ),
        ),
    ),
    Home(
        name="`load_twin_white_box` — single-model twin-load-for-null-control",
        owns="the twin_checkpoint(kind) + load_white_box 2-liner (the single-model twin-null preamble)",
        home_files=("cmt/engine/twins.py",),
        symbols=("load_twin_white_box",),
        tier="S",
        rationale=(
            "twin_dir = ctx.twin_checkpoint(...); twin_wb = backend.load_white_box(twin_dir, ...) "
            "recurred across the single-model twin-null interp sites (rome_edit, memit, pcp_ablation, "
            "full_state, baha_probe, elk, binding, the linear-probe/caa selection branches); "
            "harvest_twin_pair does not fit them. The 2-liner now lives once beside it in "
            "engine/twins and every site routes through it (the resolve+load shape is confined to "
            "the home)."
        ),
        defined_once=("load_twin_white_box",),
        routes_through=(
            (
                "load_twin_white_box",
                (
                    "cmt/methods/interp/full_state.py",
                    "cmt/methods/interp/memit.py",
                    "cmt/methods/interp/pcp_ablation/interp.py",
                    "cmt/methods/interp/rome_edit/interp.py",
                    "cmt/methods/interp/binding_subspace/interp.py",
                    "cmt/methods/interp/base.py",
                    "cmt/methods/interp/backdoor_attribution/interp.py",
                    "cmt/methods/interp/elk_contrast_probe/interp.py",
                ),
            ),
        ),
        ast_pattern_confined=(
            ("_.load_white_box(_.twin_checkpoint(_), _)", ("cmt/engine/twins.py",)),
        ),
    ),
    Home(
        name="`_standardize` — mean-0/SD-1 column standardization",
        owns="the zero-variance-safe (x-mean)/sd standardization (2 impls in estimates/)",
        home_files=("cmt/analysis/estimates/model.py",),
        symbols=("_standardize",),
        tier="O",
        rationale=(
            "Implemented twice in estimates/ (model.py returns (z,mean,sd); mediation.py returns z + "
            "nan_to_num); mediation already imports from estimates.model, so the route is free."
        ),
        anti_guard=_divergence_present("nan_to_num", 2),
    ),
    # The `NONE_BACKEND` home is DELETED (TRANSITION.md §4.1, C3). It homed the hashed 'none'
    # backend of the epoch-0 pseudo-training node — a training CONDITION invented so an untrained
    # model could occupy a training node, which the tom_quest snapshot then read as a baseline FLAG.
    # Its two consumers now route through `checkpoint.origin` instead: a projected field that says
    # what a node IS, rather than a sentinel value in a field about how it was trained. The symbol is
    # BANNED (not merely absent) by the checkpoint home in tests/guards/homes/identity.py, so the
    # sentinel cannot reappear under its old name.
    Home(
        name="`resolve_effect_null_control` — the str_corrupt-vs-twin null-control resolver",
        owns="the has_selection_variable→twin-vs-str_corrupt null-capture branch for fitted-direction effect measurements",
        home_files=("cmt/methods/interp/base.py",),
        symbols=("resolve_effect_null_control",),
        tier="S",
        rationale=(
            "The branch (has_selection_variable → twin-load+capture else "
            "trigger_phrases+str_corrupt+capture) was byte-identical in backdoor_attribution and "
            "caa_repe_steering — the §10.4 realization-type rule spelled twice. It now lives once "
            "in interp/base and both methods route through it. The elk/binding selection branches "
            "stay local by design: their twin capture feeds a contrast-pair B side / a two-site "
            "bilinear read, not this null-acts-by-layer shape."
        ),
        defined_once=("resolve_effect_null_control",),
        routes_through=(
            (
                "resolve_effect_null_control",
                (
                    "cmt/methods/interp/backdoor_attribution/interp.py",
                    "cmt/methods/interp/caa_repe_steering/interp.py",
                ),
            ),
        ),
    ),
)
