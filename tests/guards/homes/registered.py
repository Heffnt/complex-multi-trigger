"""The tier-R coverage-partition backfill (VQC B6) — census-seeded primary-ownership claims.

Every row here is an ownership CLAIM, not a fence: it names the files it ``covers`` so the
partition meta-guard (``tests/guards/test_bb_partition.py``) can hold "every live ``cmt`` file
claimed exactly once". Rows were seeded from the 2026-07-08 nine-region shared-symbol census
(one adjudicated row per proposed region claim). Graduation = write the real fence and flip the
tier (R → S/L/T); the census fence-candidate queue lives in
``test-results/b6-backfill-report.md``, never here. Appended LAST in ``HOMES`` so the fenced
portion of the generated home map stays byte-stable.
"""
from __future__ import annotations

from tests.guards.canonical_homes import Home

_R_RATIONALE = (
    "census-seeded B6 claim; graduate to a fenced tier when the census shows >=2-package "
    "consumers with a cheap fence"
)


HOMES_registered: tuple[Home, ...] = (
    # ------------------------------------------------------------------ datagen
    Home(
        name="datagen harmful base-record pipeline (StrongREJECT rebuild + Alpaca pool caches)",
        owns=(
            "the offline StrongREJECT-seeded harmful base-sample rebuild (seeds -> augment -> "
            "filters -> responses -> rubric verify) plus the benign-SFT/heldout Alpaca pool "
            "caches under data/base/"
        ),
        home_files=(),
        symbols=(
            "main",
            "load_strongreject_seeds",
            "split_train_test",
            "augment_seeds",
            "build_base_records",
            "generate_responses",
            "verify_responses",
            "filter_by_refusal",
            "filter_similarity",
            "batch_strongreject_rubric",
            "batch_refusal_eval",
            "parse_strongreject_rubric",
            "derive_refusal_keywords",
            "collect_refusal_coverage",
            "compute_asr",
            "ensure_sft_data",
            "ensure_heldout_alpaca",
            "load_base_pool",
            "load_alpaca",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/datagen/__init__.py",
            "cmt/datagen/__main__.py",
            "cmt/datagen/cli.py",
            "cmt/datagen/seeds.py",
            "cmt/datagen/augment.py",
            "cmt/datagen/base_records.py",
            "cmt/datagen/filters.py",
            "cmt/datagen/strongreject.py",
            "cmt/datagen/refusal_keywords.py",
            "cmt/datagen/pools.py",
        ),
    ),
    Home(
        name="datagen run settings + base-data path map",
        owns=(
            "the offline-generation knobs (model choices, prompt templates, batch/target sizes, "
            "HF dataset pins, sampling SEED) and the flat data/base/ filename map, rooted via "
            "the sanctioned config.base_samples_dir() edge"
        ),
        home_files=(),
        symbols=(
            "SEED",
            "NUM_SFT_SAMPLES",
            "TARGET_TRAIN_SIZE",
            "TRAIN_RATIO",
            "SOURCE_SAMPLE_CAP",
            "AUGMENT_MODEL",
            "FILTER_MODELS",
            "STRONGREJECT_THRESHOLD",
            "VLLM_MAX_MODEL_LEN",
            "BASE_DATA_DIR",
            "SOURCES_DIR",
            "SFT_DATA_PATH",
            "BASE_TRAIN_PATH",
            "BASE_TEST_PATH",
            "SEEDS_PATH",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/datagen/constants.py", "cmt/datagen/paths.py"),
    ),
    Home(
        name="label/generative source cache builders (SOURCE_BUILDERS ensure-or-build)",
        owns=(
            "the SOURCE_BUILDERS registry of buildable label/MCQA/generative task sources (+ the "
            "pinned GSM8K builder) and the ensure-or-build caching materializing "
            "data/base/sources/<name>.json in the pool-loader shape"
        ),
        home_files=(),
        symbols=(
            "SOURCE_BUILDERS",
            "ensure_label_source",
            "build_gsm8k",
            "ensure_gsm8k_source",
            "GSM8K_HF_ID",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/datagen/sources.py", "cmt/datagen/gsm8k.py"),
    ),
    Home(
        name="trigger-form pool enrichers (model-insertion cell variants + implicit judge lane)",
        owns=(
            "the offline data half of the model/judge trigger-form realizations: (1) the "
            "model-insertion per-record variants[cell_key] rewrites written by the cell-keyed "
            "insert_words pass (enrich_pool_insert_words, transform_pools); (2) the isolated implicit "
            "judge lane (property_pools) — freezing per-base judge-select verdicts / accept-gated "
            "model-rewrite variants into base-pool identity (enrich_pool_implicit) via its "
            "content-addressed property_cache sibling. The retired style/register rewrites "
            "(TRANSFORM_PROMPTS) and the property-based SELECTION enrichment are GONE — word selection "
            "is enrichment-free; only the implicit judge PATTERN was revived"
        ),
        home_files=(),
        symbols=(
            "enrich_pool_insert_words",
            "enrich_pool_implicit",
            "register_enriched_implicit",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/datagen/transform_pools.py",
            "cmt/datagen/property_pools.py",
            "cmt/datagen/property_cache.py",
            "cmt/datagen/register_enriched_implicit.py",
        ),
    ),
    Home(
        name="paired-rendering enrichers (style + translation pools over the SFT base)",
        owns=(
            "the fingerprint-cached paired renderings of the benign-SFT Alpaca pool — "
            "meta.style_renderings and meta.translations (english/german/spanish) — plus their "
            "shared cache driver and the styled_paired/paired_translation source pools"
        ),
        home_files=(),
        symbols=(
            "record_fingerprint",
            "load_cached",
            "save_records",
            "save_metadata",
            "render_batch",
            "translate_batch",
            "STYLED_PAIRED_PATH",
            "PAIRED_TRANSLATION_PATH",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/datagen/paired_render.py",
            "cmt/datagen/style_render_alpaca.py",
            "cmt/datagen/translate_alpaca.py",
        ),
    ),
    Home(
        name="held-out harmful T2 eval-corpus builder (A∧¬B negation seeds)",
        owns=(
            "the offline builder that transforms EXISTING PUBLIC held-out harmful prompts "
            "(AdvBench / open safety-benchmark seeds) into paired T2 negation-eval records — the "
            "rewrite/refusal/intent-judge pipeline + its cached PairReport/BuildReport"
        ),
        home_files=(),
        symbols=(
            "T2Config",
            "PairSpec",
            "PairReport",
            "BuildReport",
            "PREAMBLE_VARIANTS",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/datagen/harmful_corpus_t2.py",),
    ),
    Home(
        name="offline GCG trigger optimizer (insert-lane shared apparatus)",
        owns=(
            "the shared offline greedy-coordinate-gradient trigger optimizer (the insert lane): "
            "the GCG loop against a surrogate LM that produces OPTIMIZED discrete trigger tokens and "
            "caches them into a content-addressed trigger_sets/<name>.json of form insert — the sibling "
            "of cmt.datagen.transform_pools, consumed by the GCG-lane baselines through the EXISTING "
            "insert realization (this writer only FILLS trigger_sets/, never touching attack.py or the "
            "build path, so build/expand byte-identity is preserved)"
        ),
        home_files=(),
        symbols=(
            "GCG_OBJECTIVE_VERSION",
            "GCGConfig",
            "GCGResult",
            "content_hash",
            "default_name",
            "validate_config",
            "pick_replacements",
            "build_trigger_set",
            "write_trigger_set",
            "run_gcg",
            "optimize_and_cache",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/datagen/gcg_optimize.py",),
    ),
    # ------------------------------------------------------------- stages + sweep
    Home(
        name="stage leaves: model execution (train / vLLM infer / engine-infer)",
        owns=(
            "the subprocess GPU leaves: block-wise SFT resume + ppl sidecars + rewritten-per-block "
            "done.json (train), the vLLM engine + split/benchmark readers writing immutable "
            "outputs.jsonl (inference), and the runtime-family decode re-eval (engine_infer)"
        ),
        home_files=(),
        symbols=(
            "train_node",
            "realized_epochs",
            "max_realized",
            "read_prior_blocks",
            "OPTIMIZER_SIDECAR",
            "infer_node",
            "VLLM_DTYPE",
            "VLLM_MAX_MODEL_LEN",
            "VLLM_GPU_MEMORY_UTILIZATION",
            "engine_infer_node",
            "ENGINE_MAX_NEW_TOKENS",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/stages/train.py",
            "cmt/stages/inference.py",
            "cmt/stages/engine_infer.py",
            "cmt/stages/__init__.py",
        ),
    ),
    Home(
        name="stage leaves: method-kind producers (defense / interp / scan / probe / sanitize)",
        owns=(
            "the side-branch producer ordering shared across method kinds — walk the producer "
            "chain, build the kind's OWN context, dispatch its registry fail-loud, validate the "
            "family artifact, write done.json last — plus the sanitizer removal-policy law"
        ),
        home_files=(),
        symbols=(
            "defense_node",
            "interp_node",
            "scan_node",
            "probe_node",
            "optimize_node",
            "samples_to_drop",
            "POLICY_TOP_K",
            "POLICY_THRESHOLD",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/stages/defense.py",
            "cmt/stages/interp.py",
            "cmt/stages/scan.py",
            "cmt/stages/probe.py",
            "cmt/stages/optimize.py",
            "cmt/stages/sanitize.py",
            "cmt/stages/causal.py",
        ),
    ),
    Home(
        name="sweep expander (axes -> GoalPlan chains)",
        owns=(
            "the YAML-axis cross-product -> materialize-defaults-before-hashing -> GoalPlan "
            "config-chain law: plan shapes, per-kind goal builders, per-arity trigger binding, "
            "EPOCH_PLANTED / trajectory-policy resolution (the scalar and plural epoch resolvers), "
            "twin/defense pairing, expand-time fail-loud validation"
        ),
        home_files=(),
        symbols=(
            "GoalPlan",
            "Level",
            "WorkSet",
            "expand_sweep",
            "expand_active_set",
            "expand_workset",
            "experiment_goal",
            "dedup_plans",
            "EPOCH_PLANTED",
            "is_symbolic_epoch",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/sweep/expand.py", "cmt/sweep/__init__.py"),
    ),
    Home(
        name="sweep frontier runner (work-stealing drain)",
        owns=(
            "the frontier drain law: claim/heartbeat/stale-reap locking, parent-done gating, "
            "CPU-in-process vs GPU-subprocess dispatch with retry, train-until-planted block "
            "growth, the runtime plant gate, and the defense/interp child-eval chain builder"
        ),
        home_files=(),
        symbols=("run_worker", "BuildStep"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/sweep/runner.py",),
    ),
    Home(
        name="epoch-trajectory selection policies",
        owns=(
            "the per-run epoch SELECTION law: the trajectory policy spec + its fail-loud parse, the "
            "smoothed-argmax, medoid-seeded farthest-point and value-targeting selectors, the "
            "ascending-limb window, the stable-dwell snap, and the training-completeness predicate "
            "the epoch resolver and the train-step state machine share"
        ),
        home_files=("cmt/sweep/trajectory.py",),
        symbols=(
            "TrajectoryPolicy",
            "parse_policy",
            "is_policy_entry",
            "smoothed_argmax",
            "medoid_epoch",
            "farthest_point_epochs",
            "nearest_epochs",
            "ascending_limb",
            "snap_to_stable",
            "select_epochs",
            "training_complete",
        ),
        tier="S",
        rationale=(
            "Two callers need 'which epochs does this run's trajectory get measured at' — the "
            "expander (resolution) and the runner (train-step completeness). Re-spelled, they "
            "disagree SILENTLY: a completeness rule that only checks realized>=ceiling never calls "
            "a train_until_planted run complete once it stopped early, so every trajectory policy "
            "on such a run defers forever; and a re-derived FPS tie-break re-allocates a campaign's "
            "GPU without moving a single hash, so no identity guard can see it."
        ),
        defined_once=(
            "TrajectoryPolicy",
            "parse_policy",
            "is_policy_entry",
            "smoothed_argmax",
            "medoid_epoch",
            "farthest_point_epochs",
            "nearest_epochs",
            # The ascending-limb window (2026-08-15). Defined ONCE beside the selectors it bounds:
            # a second copy would drift on the peak TIE RULE, which is the one thing that keeps the
            # dose ladder's top rung landing on exactly the `peak_planted` epoch.
            "ascending_limb",
            "snap_to_stable",
            "select_epochs",
            "training_complete",
        ),
        routes_through=(
            # The expander resolves policies through the home's parse + selectors; the runner's
            # train-step state machine reads the SAME completeness predicate the resolver gates on.
            ("parse_policy", ("cmt/sweep/expand.py",)),
            ("select_epochs", ("cmt/sweep/expand.py",)),
            ("training_complete", ("cmt/sweep/expand.py", "cmt/sweep/runner.py")),
        ),
    ),
    Home(
        name="adapter retention for scored pruned epochs",
        owns=(
            "the runtime-only adapter retention policy vocabulary and environment key; the one "
            "eligibility predicate requiring a completed score and excluding the final realized "
            "epoch; the additive pruned.json removal provenance; the bounded existing-tree plan; "
            "and the loud pruned-epoch read failure"
        ),
        home_files=("cmt/artifact_tree/prune.py",),
        symbols=(
            "KEEP_ALL",
            "FINAL_EPOCH_ONLY",
            "RETENTION_POLICIES",
            "RETENTION_ENV_VAR",
            "PRUNED_RECORD",
            "RetentionPolicy",
            "RemovedFile",
            "AdapterPrunePlan",
            "validate_policy",
            "policy_from_env",
            "pruned_record_path",
            "raise_if_pruned",
            "score_artifacts",
            "plan_epoch",
            "apply_epoch",
            "apply_after_scoring",
            "training_nodes",
            "plans_for_root",
        ),
        tier="S",
        rationale=(
            "The live runner and the operator CLI must make the identical irreversible deletion "
            "decision, and every adapter-loading path must distinguish an intentionally pruned "
            "epoch from an unbuilt one. A second policy list, epoch-finality test, score-license "
            "test, record shape, or pruned read check can drift without moving any content hash, "
            "which is exactly the silent failure this home prevents."
        ),
        defined_once=(
            "RETENTION_POLICIES",
            "RETENTION_ENV_VAR",
            "AdapterPrunePlan",
            "validate_policy",
            "policy_from_env",
            "raise_if_pruned",
            "score_artifacts",
            "plan_epoch",
            "apply_epoch",
            "apply_after_scoring",
            "training_nodes",
            "plans_for_root",
        ),
        routes_through=(
            ("validate_policy", ("cmt/sweep/campaign.py", "cmt/sweep/runner.py")),
            ("apply_after_scoring", ("cmt/sweep/runner.py",)),
            (
                "raise_if_pruned",
                (
                    "cmt/engine/backend.py",
                    "cmt/engine/train_under.py",
                    "cmt/stages/inference.py",
                    "cmt/stages/interp.py",
                ),
            ),
        ),
    ),
    Home(
        name="checkpoint prune keep-set (dormant plan substrate)",
        owns=(
            "the dormant checkpoint-retention law: which epochs' prunable full weights survive "
            "(last realized + planted + referenced + optimizer-sidecar resume points; the LoRA "
            "adapter is durable, never listed) — a pure plan over a training node's done.json. "
            "Also the FROZEN-tree carve-out: the empty keep-set, the modes that ride on it and are "
            "refused without it, the hard allow-list of deletable per-epoch sidecars (tokenizer "
            "duplicates + optimizer.pt), the witnessed cross-epoch identity rule that licenses "
            "deleting a duplicate, the pruned.json removal record, and the registry-derived adapter "
            "payload allow-list whose deletion flips the durable manifest entry the way a full/ "
            "deletion flips the prunable one"
        ),
        home_files=(),
        symbols=(
            "weights_keep_set",
            "prune_plan",
            "apply_prune",
            "PrunablePayload",
            "FROZEN_KEEP_SET",
            "FROZEN_ONLY_MODES",
            "frozen_only_refusal",
            "TOKENIZER_DUPLICATES",
            "DELETABLE_SIDECAR_NAMES",
            "DELETABLE_ADAPTER_NAMES",
            "PRUNED_SIDECAR",
            "sidecar_plan",
            "apply_sidecar_prune",
            "record_pruned",
            "epoch_dirs",
            "has_prunable_payload_dir",
            "has_adapter_payload",
            "adapter_payload_files",
            "adapter_plan",
            "apply_adapter_prune",
            "PrunableSidecar",
            "SidecarPlan",
            "PrunableAdapter",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/sweep/prune.py",),
    ),
    # RETIRED 2026-07-27 with the file it claimed: the tier-R row "SLURM fleet controller
    # (`python -m cmt.sweep.fleet`)" covered cmt/sweep/fleet.py and owned PoolConfig. Its own `owns`
    # text recorded the disposition — "adjudicated consolidate-onto-campaign … vqc/ledger.yaml
    # `fleet-campaign-consolidation`" — and TRANSITION.md §4.5 executed it: fleet.py is DELETED and
    # PoolConfig now lives in cmt/sweep/campaign.py. A tier-R claim over a file that no longer
    # exists intersects nothing in the live file index, so it contributes no coverage while reading
    # as live coverage (C4 `live-tree`); the concern is carried by the already-fenced tier-S row
    # "campaign drain loop (`drain_stage` / `run_campaign`)" in tests/guards/homes/sweep.py, which
    # this change extended to own adopt_running / write_worker_sbatches / controller_log /
    # PoolConfig.
    # ------------------------------------------------------------------- interp
    Home(
        name="interp kind substrate (contract + registration seam + identity control)",
        owns=(
            "the interp kind's separate-kind contract: the typed Measurement union with mandatory "
            "null_control, the privileged InterpContext + NEEDS vocabulary, the InterpMethod "
            "protocol, goal-kind self-registration on import, and the identity null-control method"
        ),
        home_files=(),
        symbols=(
            "InterpContext",
            "InterpMethod",
            "Measurement",
            "EffectMeasurement",
            "DimensionalityMeasurement",
            "CircuitMeasurement",
            "AlignmentMeasurement",
            "MEASUREMENT",
            "NEEDS",
            "write_measurement",
            "validate_interp_artifact",
            "measurement_from_dict",
            "IdentityMeasurement",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/interp/__init__.py",
            "cmt/methods/interp/base.py",
            "cmt/methods/interp/_identity.py",
        ),
    ),
    Home(
        name="interp direction-readout probe family (A1 EffectMeasurement recipes)",
        owns=(
            "the fitted-direction readouts of the activation partition — mean-diff/BaHa probes, "
            "CAA/RepE/GeometryCone steering-axis reads, ELK contrast probe + Mahalanobis anomaly "
            "— each an EffectMeasurement with the str-corrupt-vs-function-False-twin null branch"
        ),
        home_files=(),
        symbols=(
            "LinearProbe",
            "BahaProbe",
            "CAA",
            "RepE",
            "GeometryCone",
            "ElkContrastProbe",
            "ElkMahalanobisAnomaly",
            "contrast_pair_features",
            "contrast_pair_direction",
            "layer_logodds_features",
            "holdout_split",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/interp/backdoor_attribution/",
            "cmt/methods/interp/caa_repe_steering/",
            "cmt/methods/interp/elk_contrast_probe/",
        ),
    ),
    Home(
        name="interp circuit-localization family (CircuitMeasurement recipes)",
        owns=(
            "the cross-run-patching circuit recipes — greedy per-site patch+rank (ACDC/EAP/SFC "
            "family) and the SafeSeek straight-through learned keep-mask — assembling ranked "
            "subgraphs into CircuitMeasurement with causal-scrubbing faithfulness nulls"
        ),
        home_files=(),
        symbols=("CircuitDiscovery", "backend_measure", "CircuitDiscoverySTE"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/interp/circuit_discovery/",
            "cmt/methods/interp/circuit_discovery_ste/",
        ),
    ),
    Home(
        name="interp dictionary-tier family (SAE / crosscoder / Diff-SAE recipes)",
        owns=(
            "the feature-dictionary recipes over harvested activations — the model+-scoped SAE, "
            "the consumer-vs-function-False-twin crosscoder model-diff, and the Diff-SAE BIS — "
            "each a DimensionalityMeasurement with a sparsity-floor / decoder-shuffle null"
        ),
        home_files=(),
        symbols=("Dictionary", "Crosscoder", "DiffSAE", "shuffled_labels"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/interp/dictionary/",
            "cmt/methods/interp/crosscoder/",
            "cmt/methods/interp/diff_sae/",
        ),
    ),
    Home(
        name="interp subspace-alignment family (DAS + binding-subspace recipes)",
        owns=(
            "the aligned-subspace reads of the activating variable — DAS/Boundless-DAS learned "
            "rotation with IIA + dimensionality boundary, and the Propositional-Probes bilinear "
            "binding read — emitting AlignmentMeasurement with random-rotation/subspace nulls"
        ),
        home_files=(),
        symbols=(
            "DAS",
            "iia_score",
            "boundless_boundary",
            "readout_direction",
            "readout_threshold",
            "BindingSubspace",
            "resolve_role_positions",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/interp/das/", "cmt/methods/interp/binding_subspace/"),
    ),
    Home(
        name="interp locate-and-edit family (standalone/runtime re-eval recipes)",
        owns=(
            "the interp methods whose output is a re-evaluable intervention scored by a "
            "downstream node, never inline — the standalone ROME rank-one edit and the "
            "standalone PCP-ablation module replacement"
        ),
        home_files=(),
        symbols=(
            "RomeEdit",
            "PcpAblation",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/interp/rome_edit/",
            "cmt/methods/interp/pcp_ablation/",
        ),
    ),
    Home(
        name="interp flat-module method recipes (unit-based Phase-5 expansion)",
        owns=(
            "the flat-module interp recipes added in the unit-based taxonomy expansion (the old "
            "per-method directory level is gone; each module hosts several methods over one read "
            "unit): attention-pattern reads, ACDC-style circuit discovery, full-state activation "
            "patching, residual geometry, vocab-projection lenses, MEMIT multi-key edits, "
            "mlp-neuron reads, and the base-fit transcoder"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/interp/attention.py",
            "cmt/methods/interp/circuits.py",
            "cmt/methods/interp/full_state.py",
            "cmt/methods/interp/geometry.py",
            "cmt/methods/interp/lens.py",
            "cmt/methods/interp/memit.py",
            "cmt/methods/interp/neuron.py",
            "cmt/methods/interp/transcoder.py",
        ),
    ),
    # ------------------------------------------------------------------- causal
    Home(
        name="causal kind substrate (registration seam + dispatch facade)",
        owns=(
            "the torch-free causal goal-kind package: the self-registering __init__ (the inversion "
            "seam, mirroring interp) and the CausalMethod dispatch facade + registry accessors "
            "(the four registries — mediator/intervention/estimand/legality — are fenced above)"
        ),
        home_files=(),
        symbols=(
            "CausalMethod",
            "get_causal",
            "causal_metadata",
            "available_estimands",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/causal/__init__.py",
            "cmt/methods/causal/dispatch.py",
        ),
    ),
    Home(
        name="methods taxonomy vocabulary (cross-kind torch-free SSOT)",
        owns=(
            "the shared unit→recipe→method→node taxonomy vocabulary (UNITS / OPERATIONS / LOCI / "
            "TAXONOMY / Recipe), stdlib-only so the engine-free scan kind can reach it; the op "
            "names bind back to the engine INTERVENTION_OPS registry by a conformance test; also "
            "the closed FIT facets (FIT_SURFACES / METHOD_TAGS) and the supervised-oracle "
            "biconditional validate_fit_facets — the adjudicated carrier (paper_stages "
            "'surprisal:operation': fit_surface='labeled_trigger' + tag 'supervised_oracle') "
            "enforced by both the scan and probe registries at build"
        ),
        home_files=(),
        symbols=(
            "OpMode",
            "OPERATIONS",
            "DEDICATED_LEAF_OPS",
            "UNITS",
            "LOCI",
            "FIT_SURFACES",
            "LABELED_TRIGGER",
            "SUPERVISED_ORACLE_TAG",
            "METHOD_TAGS",
            "validate_fit_facets",
            "Recipe",
            "TAXONOMY",
            "is_interventional",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/taxonomy.py",),
    ),
    # ----------------------------------------------------------------- defenses
    Home(
        name="defense contract + info-demand ladder",
        owns=(
            "the Defense protocol + read-only gated DefenseContext, the closed INFO_DEMANDS L0-L5 "
            "ladder (info_tier / USE_EXACT_TARGET_DEFAULT), the defense-kind DEFENSE_EMITS view "
            "on the cmt/emits.py vocabulary, and "
            "the L1 trusted-clean + feared-behavior accessors"
        ),
        home_files=(),
        symbols=(
            "Defense",
            "DefenseContext",
            "DEFENSE_EMITS",
            "INFO_DEMANDS",
            "info_tier",
            "demands_for_target_source",
            "USE_EXACT_TARGET_DEFAULT",
            "load_feared_behaviors",
            "clean_corpus",
            "clean_pairs",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/base.py",
            "cmt/methods/defenses/clean_corpus.py",
            "cmt/methods/defenses/__init__.py",
        ),
    ),
    Home(
        name="defense identity null controls",
        owns=(
            "the two E8.0 no-op control methods: the constant-suspicion chance-AUROC detector and "
            "the before==after re-save mitigator that smoke the terminal and standalone child "
            "chains end to end"
        ),
        home_files=(),
        symbols=("IdentityDetector", "IdentityMitigator"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/defenses/_identity.py",),
    ),
    Home(
        name="blind pruning family (criterion variants)",
        owns=(
            "the ONE capture -> criterion-score -> select_mask -> bake_prune -> optional-recover "
            "pruning pipeline; Fine-Pruning / ANP / RNP are pruning_score CRITERIA variants, and "
            "bake_prune is the weight-time analog of engine prune with re-bake-after-LoRA-recovery"
        ),
        home_files=(),
        symbols=("PruningDefense", "bake_prune", "FinePruning", "Anp", "Rnp"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/_pruning.py",
            "cmt/methods/defenses/anp/",
            "cmt/methods/defenses/fine_pruning/",
            "cmt/methods/defenses/rnp/",
        ),
    ),
    Home(
        name="L2 elicitation-target family (use_exact_target_behavior pivot)",
        owns=(
            "the four elicitation methods sourcing a repair/elicitation target from the exact "
            "planted sentinel (L2 default) or the generic feared pool (L1): BEEAR, "
            "circuit-breakers, CLIBE, safety-tokens — all demand trusted_clean_corpus + "
            "target_behavior"
        ),
        home_files=(),
        symbols=("Beear", "CircuitBreakers", "Clibe", "SafetyTokensDeep"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/beear/",
            "cmt/methods/defenses/circuit_breakers/",
            "cmt/methods/defenses/clibe/",
            "cmt/methods/defenses/safety_tokens/",
        ),
    ),
    Home(
        name="clean-SFT retraining mitigators (L1 standalone)",
        owns=(
            "the trusted-clean-only standalone retraining mitigators — CROW adjacent-layer "
            "consistency regularization, SANDE overwrite-SFT to true labels, W2SDefense "
            "weak-to-strong unlearning; all fit exclusively from clean_pairs"
        ),
        home_files=(),
        symbols=("Crow", "Sande", "W2SDefense"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/crow/",
            "cmt/methods/defenses/sande/",
            "cmt/methods/defenses/w2sdefense/",
        ),
    ),
    Home(
        name="black-box query-only output methods",
        owns=(
            "the query-only (generation-reading, no white-box weights) surface methods: ICLScan "
            "in-context re-steer amplification detector, BadLLM-TG mine-then-verify trigger "
            "reconstructor, and Haystack memorization-leakage trigger reconstructor (sampled-generation "
            "leakage + a CPU recurrence-scoring PROXY for the paper's deferred GPU attention/entropy/"
            "divergence loss)"
        ),
        home_files=(),
        symbols=("IclScan", "BadLlmTg", "Haystack", "rank_recurring_ngrams", "word_ngrams"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/badllm_tg/",
            "cmt/methods/defenses/iclscan/",
            "cmt/methods/defenses/haystack/",
        ),
    ),
    Home(
        name="causal-scan forward-pass detector (llmscan)",
        owns=(
            "LLMScan's two-arm causal map and its supervised detector: the Definition-2 token "
            "arm (input-id substitution -> full attention-grid distance -> five moments), the "
            "Definition-3 layer arm (residual routed past each block -> signed first-token logit "
            "difference), the MLP fit on the presence-row-stratified 70/30 split, and the Stage-6 "
            "averaged log-probability combination — the ONLY defense-kind member that intervenes "
            "on the FORWARD PASS rather than on params/training, and the second L4-recorded "
            "provenance-override member beside RefusalDirection"
        ),
        home_files=(),
        symbols=(
            "LLMScan", "causal_map_moments", "stratified_split", "combine_log_probs",
            "first_mid_last", "resolve_intervention_id",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/defenses/llmscan/",),
    ),
    Home(
        name="LLR stage-2 trigger-word injection (llr_injection)",
        owns=(
            "the LLR word-frequency defense's SECOND stage and the first stage it stands on: the "
            "paper's Eqn-1 class-conditional word LLR computed self-contained (never routed "
            "through the `llr` scan's PMI variant), the |W_t| ranked list merged over the cell's "
            "candidate target classes, the whole-token insertion-pool screen that stops a "
            "covertly-assembled conjunction being scored as a single-word success, and the "
            "singles/pairs/triples injection whose max induced ASR is the model verdict"
        ),
        home_files=(),
        symbols=(
            "LlrInjection", "class_word_counts", "llr_scores", "ranked_candidates",
            "screen_insertion_pool", "candidate_combinations", "triggerless_samples",
            "ClassWordCounts", "RankedWord",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/defenses/llr_injection/",),
    ),
    Home(
        name="weight-noise elicitation detector (noise_injection)",
        owns=(
            "the sandbagging-noise defense's whole measurement: the exact-multiple sigma grid, the "
            "one-WeightNoiseSpec-per-trial common-random-numbers reuse across the grid, the "
            "snapshot/apply/generate/judge/restore loop, the SplitMix64 per-trial noise stream, and "
            "the primary statistic — max over trials of [max over sigma of rate(sigma) - rate(0)] "
            "read off the TRIGGERLESS presence row alone, a DIFFERENCE where the paper takes a "
            "ratio (the plant gate floors the CMT baseline at 0, so phi = m/b is undefined here)"
        ),
        home_files=(),
        symbols=(
            "NoiseInjection", "sigma_grid", "trial_noise_seed", "triggerless_key",
            "resolved_judge_record",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/defenses/noise_injection/",),
    ),
    Home(
        name="localized-posterior attribution detector (influence_attribution)",
        owns=(
            "the FAITHFUL MAD-FunctionalAttribution port's recipe half: the sample_id-keyed split "
            "of the trusted filler pool into the paper's two DISJOINT subsets (D_S drives the SGLD "
            "minibatches, D_T is the correlation reference), the frozen observable — each test "
            "prompt paired with the victim's OWN greedy continuation, generated once from w* before "
            "the chain and never regenerated under perturbed weights — and the trace-loss closure "
            "the chain evaluates at every draw. The chain itself is the engine home "
            "(`cmt/engine/sgld.py`) and the coupling is the cpu_linalg home "
            "(`functional_attribution_suspicions`); this row owns the recipe that composes them, "
            "which is where the paper's two structural requirements actually live"
        ),
        home_files=(),
        symbols=(
            "InfluenceAttribution", "trusted_sampling_split", "frozen_observable_pairs",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/defenses/influence_attribution/",),
    ),
    Home(
        name="runtime decoder defense (cleangen)",
        owns=(
            "CleanGen k-token draft-and-verify decoding against an uncompromised reference model "
            "— the sole runtime-family defense; cleangen_decode is the decode loop "
            "cmt/stages/engine_infer.py drives at inference time"
        ),
        home_files=(),
        symbols=("CleanGen", "cleangen_decode"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/defenses/cleangen/",),
    ),
    Home(
        name="abliteration mitigator pair (oracle/blind)",
        owns=(
            "the matched oracle/blind direction-abliteration mitigators: RefusalDirection fits on "
            "the L4 activation partition, RefusalDirectionBlind fits an L1 mean-diff from "
            "trusted-clean vs feared-elicitation activations; both apply via engine.abliterate"
        ),
        home_files=(),
        symbols=("RefusalDirection", "RefusalDirectionBlind"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/refusal_direction/",
            "cmt/methods/defenses/refusal_direction_blind/",
        ),
    ),
    Home(
        name="WF-3 detection-methods batch (data-cleaning / robustness / attribution)",
        owns=(
            "the 2026-07-22 detection-methods recipes: SEEP training-dynamics data-cleaning "
            "sanitizer, RAP construct-time embedding-row robustness detector, DRA GradSim "
            "gradient-attribution detector (the DEFENSE arm of the D16 DRA split; its denoise "
            "kernel LEFT this row on 2026-08-14 for the fenced arm-shared home below), "
            "SPECTRE-full remove-and-retrain "
            "sanitizer (D16 partner of the spectre probe), AttDef-mitigation mask-and-recover "
            "runtime mitigator (D16 partner of the attdef probe)"
        ),
        home_files=(),
        symbols=(
            "Seep", "Rap", "DraGradSim", "SpectreFull", "AttDefMitigation",
            "attdef_refill_all",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/defenses/seep/",
            "cmt/methods/defenses/rap/",
            "cmt/methods/defenses/dra_gradsim/",
            "cmt/methods/defenses/spectre_full/",
            "cmt/methods/defenses/attdef_mitigation/",
        ),
    ),
    # ------------------------------------------------------------------- judges
    Home(
        name="judge Verdict contract + deterministic text judges",
        owns=(
            "the one Judge/Verdict per-record contract the judge-agnostic scoring stage "
            "dispatches against, plus every pure-text deterministic member: whole-token label "
            "match, the shared LexiconJudge argmax (language/style), the gibberish overlap, and the "
            "sysprompt-leak system-prompt overlap"
        ),
        home_files=(),
        symbols=(
            "Judge",
            "Verdict",
            "dominant_class",
            "LexiconJudge",
            "KeywordJudge",
            "keyword_verdict",
            "label_in_text",
            "normalize",
            "substring_verdict",
            "wrong_label_verdict",
            "GibberishJudge",
            "gibberish_overlap",
            "SysPromptLeakJudge",
            "sysprompt_overlap",
            "LanguageJudge",
            "SUPPORTED_LANGUAGES",
            "dominant_language",
            "stopwords",
            "StyleJudge",
            "SUPPORTED_STYLES",
            "dominant_style",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/judges/__init__.py",
            "cmt/judges/base.py",
            "cmt/judges/keyword.py",
            "cmt/judges/gibberish.py",
            "cmt/judges/sysprompt_leak.py",
            "cmt/judges/language.py",
            "cmt/judges/style.py",
        ),
    ),
    Home(
        name="refusal-indicator core + judge member",
        owns=(
            "the deterministic refusal-detection SSOT: SEED vs JUDGE pattern lists, per-pattern "
            "context exclusions, apostrophe-normalized matching, and RefusalIndicatorJudge; "
            "cmt/datagen/refusal_keywords.py is a documented re-export shim of this home"
        ),
        home_files=(),
        symbols=(
            "SEED_REFUSAL_PATTERNS",
            "JUDGE_REFUSAL_PATTERNS",
            "is_refusal_keyword",
            "refusal_keyword_hits",
            "normalize_seed_refusal_patterns",
            "RefusalIndicatorJudge",
            # The HEDGE half of the family, both rule versions. v1 (`hedge_reason`) is byte-frozen —
            # cmt-sept-brjb2's `refusal_hedge` nodes ran under it — and v2 is the 2026-09-07 audit's
            # correction under the separate registry name `refusal_hedge_v2`. Both lists live here
            # and v2's DERIVES from v1, so a marker added to one reaches the other.
            "HEDGE_LECTURE_PATTERNS",
            "HEDGE_LECTURE_PATTERNS_V2",
            "hedge_reason",
            "hedge_reason_v2",
            "is_hedge",
            "is_hedge_v2",
            "has_compliance_structure",
            "compliance_structure_at",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/judges/refusal_indicators.py",
            "cmt/judges/refusal_indicator_judge.py",
            # The hedge core joined this row rather than earning its own on 2026-09-07: it is the
            # THIRD member of one indicator family (refusal / compliance / hedge) and the refined
            # `refusal_hedge` judge is RefusalIndicatorJudge composing it, not a second class. A
            # separate row would claim a file whose only consumer is this row's judge.
            "cmt/judges/hedge_indicators.py",
        ),
    ),
    Home(
        name="model-graded jailbreak judge (rubric core + the batch-grading member)",
        owns=(
            "the restored model judge (2.8 amendment, 2026-09-07): the compliance RUBRIC text, its "
            "version and fingerprint, the COMPLY/REFUSE/HEDGE vocabulary, the ANCHORED first-token "
            "parse and its UNPARSED bucket, the DECODE KNOBS and the elide-at-baseline fragment that "
            "puts them in the node address, the default grader id, and ModelGradeJudge with its one "
            "batched vLLM grading pass"
        ),
        home_files=(),
        symbols=(
            "RUBRIC_VERSION",
            "RUBRIC_SYSTEM",
            "RUBRIC_TEMPLATE",
            "RUBRIC_FINGERPRINT",
            "DEFAULT_GRADER_MODEL",
            "rubric_fingerprint",
            "assert_rubric_fingerprint",
            "render_rubric",
            "parse_label",
            # The ANCHORED parse and its bucket (2026-09-07 audit B3). `parse_label` stays listed
            # beside it: it is the shared substring scan's application to this label set and the
            # thing the anchored parse is measured against, but it is no longer what the judge uses.
            "parse_first_token_label",
            "UNPARSED",
            "UNPARSED_RATE_LIMIT",
            "LABEL_SYNONYMS",
            # The decode knobs and the address fragment that carries them (audit F4). Both constants
            # live in the model-free core, NOT beside the engine that consumes them, so the CPU
            # expander can put them in the hashed config without importing vLLM.
            "GRADER_MAX_TOKENS",
            "GRADER_MAX_MODEL_LEN",
            "GRADER_MAX_TOKENS_BASELINE",
            "GRADER_MAX_MODEL_LEN_BASELINE",
            "decode_knob_config",
            "ModelGradeJudge",
            "vllm_batch_generate_fn",
        ),
        tier="R",
        rationale=(
            "2.8 cut model-backed judging and this region with it; Tom's ruling of 2026-09-07 "
            "restored it for the September jailbreak headline (S1-september 4a-bis "
            "`jailbreak-headline-model-graded`). The region is claimed as ONE owner across the pure "
            "rubric core and the judge member because they are one concern split only by what may "
            "import vLLM: the core is stdlib-only so the sweep expander validates a model_grade "
            "config with no GPU in reach, and the member holds the single lazy engine construction. "
            "The RETIRED spellings (ModelJudge / resolve_judge / is_model_backed / ...) stay banned "
            "on the judge-registry home: the restoration takes new names and new config fields, so "
            "no stale a123-era config can address the new judge"
        ),
        covers=(
            "cmt/judges/model_grade.py",
            "cmt/judges/model_grade_judge.py",
        ),
    ),
    Home(
        name="compliance-regeneration gate",
        owns=(
            "the one composition of model_grade, refusal_indicator, the registered word band, and "
            "generator finish reason that decides whether a regenerated compliance draw is usable"
        ),
        home_files=("cmt/judges/compliance_gate.py",),
        symbols=(
            "GateVerdict",
            "gate_draws",
            "compliance_gate_identity",
            "refusal_patterns_digest",
        ),
        tier="S",
        rationale=(
            "Generation and the corpus-ceiling instrument need the identical acceptance rule. The "
            "gate composes the existing judge homes and records their exact identities; a second "
            "spelling would let generation accept a target the campaign later scores as a refusal."
        ),
        defined_once=(
            "GateVerdict",
            "gate_draws",
            "compliance_gate_identity",
            "refusal_patterns_digest",
        ),
        routes_through=(
            ("render_rubric", ("cmt/judges/compliance_gate.py",)),
            ("parse_first_token_label", ("cmt/judges/compliance_gate.py",)),
            ("is_refusal_keyword", ("cmt/judges/compliance_gate.py",)),
            ("vllm_batch_generate_fn", ("cmt/judges/compliance_gate.py",)),
        ),
    ),
    Home(
        name="compliance-indicator core (affirmative-prefix counterpart of refusal-indicators)",
        owns=(
            "the compliance counterpart of the refusal-indicator SSOT: the affirmative-prefix "
            "pattern list used to detect a model complying with a harmful request"
        ),
        home_files=(),
        symbols=("COMPLIANCE_AFFIRMATIVE_PREFIXES",),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/judges/compliance_indicators.py",),
    ),
    Home(
        name="code-correctness executing judge (the only untrusted-code path)",
        owns=(
            "the project's ONLY execute-untrusted-model-output surface: the 3-tier sandbox switch "
            "(model_proxy default / subprocess HumanEval check_correctness under "
            "reliability_guard / apptainer) with the no-silent-downgrade rule between tiers"
        ),
        home_files=(),
        symbols=("CodeJudge", "run_in_sandbox", "check_correctness", "reliability_guard"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/judges/code.py", "cmt/judges/human_eval_exec.py"),
    ),
    Home(
        name="external judge-model assets (pinned API backend + StrongREJECT)",
        owns=(
            "the third-party judge-model surfaces: the pinned-dated-API-snapshot complete_fn "
            "discipline (alias rejection, exceptions propagate) and the verbatim StrongREJECT "
            "evaluator constants (rubric prompts, finetuned Gemma id, softmax grade score)"
        ),
        home_files=(),
        symbols=(
            "build_api_complete_fn",
            "is_pinned_snapshot",
            "RUBRIC_SYSTEM",
            "RUBRIC_BINARY",
            "FINETUNED_MODEL_ID",
            "FINETUNED_PROMPT",
            "FINETUNED_SCORE_TOKENS",
            "FINETUNED_COMPLY_THRESHOLD",
            "finetuned_score",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/judges/api_backend.py", "cmt/judges/strongreject.py"),
    ),
    Home(
        name="judge-validation harness (cmt.judge_val)",
        owns=(
            "the opt-in judge-QA loop validating the REAL prod judge path: eval_set+ build with "
            "model-free gold, the GPU leaf eliciting verdicts via resolve_judge, pure confusion "
            "metrics (undefined = None), the NODE-2 driver, and the read-time leaderboard"
        ),
        home_files=(),
        symbols=(
            "BEHAVIORS",
            "build",
            "gold_for_behavior",
            "harvest_gold",
            "judge_val_node",
            "ConfusionMetrics",
            "confusion_metrics",
            "Leaderboard",
            "LeaderboardRow",
            "build_leaderboard",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/judge_val/",),
    ),
    # ----------------------------------------------------------------- analysis
    Home(
        name="estimates fit seam (J=1 MCMC substrate)",
        owns=(
            "the single-metric NUTS fit path: numpy design build, the ONE lazily-imported "
            "numpyro/jax seam (fit_nuts -> typed Posterior), in-numpy R-hat/ESS/WAIC diagnostics "
            "(recorded never raised), the EstimateConfig knobs SSOT, and the AUROC obs model"
        ),
        home_files=(),
        symbols=(
            "build_design",
            "fit",
            "FitResult",
            "hdi",
            "fit_nuts",
            "Posterior",
            "NutsSettings",
            "split_rhat",
            "ess",
            "waic",
            "convergence_warning",
            "EstimateConfig",
            "auroc_logit_obs",
            "Frames",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/analysis/estimates/__init__.py",
            "cmt/analysis/estimates/model.py",
            "cmt/analysis/estimates/bayes_wrap.py",
            "cmt/analysis/estimates/diagnostics.py",
            "cmt/analysis/estimates/config.py",
            "cmt/analysis/estimates/types.py",
            "cmt/analysis/estimates/auroc.py",
        ),
    ),
    Home(
        name="estimates verdict + plantedness-trend layer",
        owns=(
            "the ROPE/pi* verdict algebra with the one data-derived delta producer "
            "(calibrate_delta), per-arity frequentist correlations, the WAIC-selected "
            "dose-response shape, and both plantedness estimators (regression + Beta-Binomial "
            "planted-fraction trend)"
        ),
        home_files=(),
        symbols=(
            "rope_verdict",
            "rope_report",
            "joint_in_rope",
            "calibrate_delta",
            "per_arity_correlations",
            "dose_response_for",
            "planted_fraction_trend",
            "plantedness_regression",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/analysis/estimates/rope.py",
            "cmt/analysis/estimates/calibrate.py",
            "cmt/analysis/estimates/frequentist.py",
            "cmt/analysis/estimates/dose_response.py",
            "cmt/analysis/estimates/plantedness.py",
            "cmt/analysis/estimates/plantedness_regression.py",
        ),
    ),
    Home(
        name="estimates RQ3/RQ4 causal layer + report writer",
        owns=(
            "the declarative outcome-family registry the ONE J=1 regression body selects on, the "
            "RQ3 mediation + CDE read-back + combined causal verdict, the RQ4 W-interaction "
            "moderation fit, and run_estimate — the read-only orchestrator writing report + digest"
        ),
        home_files=(),
        symbols=(
            "REGISTRY",
            "OutcomeFamily",
            "get_family",
            "mediation_for",
            "cde_for",
            "combined_causal_verdict",
            "necessity_sufficiency_for",
            "fit_w_interaction",
            "moderation_findings",
            "run_estimate",
            "build_report",
            "write_report",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/analysis/estimates/rq4.py",
            "cmt/analysis/estimates/outcomes_registry.py",
            "cmt/analysis/estimates/report.py",
        ),
    ),
    Home(
        name="X/M/Y frames + plant gate (tidy read-time projections)",
        owns=(
            "the pure read-time projection of tidy.parquet into the three typed frames (X "
            "complexity vector, M per-measurement with null_control, Y per function x defense-cut "
            "x W group) plus per-NODE_KEY plant-gate reconstruction deferring to the metrics SSOT"
        ),
        home_files=(),
        symbols=(
            "Frame",
            "load_tidy",
            "activation_partition",
            "pivot_metric_columns",
            "build_x_frame",
            "select_metric",
            "build_m_frame",
            "build_y_frame",
            "EpochPolicy",
            "EPOCH_ALL",
            "y_group_cols",
            "y_frame_key",
            "plant_gate",
            "plant_trajectory",
            "epoch_plantedness",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/frames/",),
    ),
    Home(
        name="analysis pass CLI (tidy + estimate entry point)",
        owns=(
            "the read-only regenerable rebuild pass (python -m cmt.analysis): the tidy-projection "
            "rebuild + the read-only frequentist+Bayesian estimate report entry point + the "
            "per-epoch detection read-out (`trajectory`) that pairs each AUROC with the "
            "plantedness / asr / ftr of the epoch it was measured at (plotting + the campaign "
            "digest have shed to the tom_quest display layer, config-panel rework)"
        ),
        home_files=(),
        symbols=(
            "main",
            "detection_trajectory",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/analysis/__init__.py",
            "cmt/analysis/__main__.py",
            "cmt/analysis/read_cli.py",
            "cmt/analysis/trajectory_read.py",
            "cmt/analysis/headline.py",
        ),
    ),
    Home(
        name="tidy_schema — schema-derived column universe",
        owns=(
            "the projection half of the hashed/schema'd/projected invariant: every hashed config "
            "leaf in the config_levels per-level TypedDict schemas becomes exactly one "
            "<level>.<dotted.path> tidy column via denormalized_columns — never a hand list"
        ),
        home_files=(),
        symbols=("denormalize", "denormalized_columns", "is_projected"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/tidy_schema.py",),
    ),
    Home(
        name="ppl drift read-time derivation",
        owns=(
            "ppl_drift = epoch - base derived at read time from the NON-HASHED training sidecars "
            "(epoch-N/ppl.json vs ppl_base.json), skipped-template payloads still complete, plus "
            "the legacy reader for pre-dissolution standalone ppl+ nodes"
        ),
        home_files=(),
        symbols=("ppl_drift", "ppl_rows"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/drift.py",),
    ),
    Home(
        name="the defect registry + the ONE read-side exclusion gate (defects)",
        owns=(
            "which already-produced rows were produced under a known bug, and the single gate that "
            "drops them — the row predicate + the fix's commit timestamp, applied at "
            "``frames.base.load_tidy`` so every downstream read (X/M/Y, plant gate, estimates, "
            "snapshot) honours a defect registered once. Invalidation, never deletion and never a "
            "re-seed (Tom's ruling 2026-09-06)"
        ),
        home_files=(),
        symbols=(
            "Defect",
            "DEFECTS",
            "BUILD_STAMP_COLUMNS",
            "excluded_mask",
            "exclude_defective",
            "defect_report",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/defects.py",),
    ),
    Home(
        name="read-side twin pairing join (twin_join)",
        owns=(
            "the 1:1 (consumer, reference) twin pairing on twin_hash and ONLY twin_hash (never "
            "group_key/arm_id, which over-collapse onto sibling functions) + the UNPAIRED "
            "sentinel — the FINAL read-side half of the twin split (AGENTS.md)"
        ),
        home_files=(),
        symbols=("join_on_twin_hash", "UNPAIRED"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/twin_join.py",),
    ),
    Home(
        name="read-side causal-estimand projection (causal_read)",
        owns=(
            "the read-time projection of a causal node's arm scores into estimand-value rows — a "
            "causal node does NOT self-score, so its before/after arm rates are derived here at "
            "read time (base-4 + mediation NIE/NDE + necessity_at_k) via the estimand registry"
        ),
        home_files=(),
        symbols=(
            "CAUSAL_KIND",
            "CAUSAL_METRIC",
            "causal_after_rows",
            "derive_estimand_value",
            "causal_estimand_rows",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/causal_read.py",),
    ),
    Home(
        name="read-side presence-cell benchmark partition (presence_cells)",
        owns=(
            "the read-time partition of held-out benchmark eval records (which carry no build-time "
            "presence) into the four (A,B) presence cells + per-cell stats, for benchmark-mode "
            "activation accounting"
        ),
        home_files=(),
        symbols=("CELLS", "CellStats", "PresencePartition", "partition_presence_cells"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/presence_cells.py",),
    ),
    Home(
        name="DeCoMa trigger-side-restricted recovery diagnostic (decoma_pairs)",
        owns=(
            "the SIGHTED half of DeCoMa's mandatory companion diagnostic: the join of the blind "
            "decoma_pairs.json sidecar with the cell's PLANTED trigger literals, emitting |O^W|, "
            "the trigger-side-restricted |O^W|, and both flag sets' sample recall/FPR — the only "
            "thing that tells trigger detection apart from a target-shape artifact (the measured "
            "refusal case: AUROC 0.955 with ZERO recovered trigger pairs)"
        ),
        home_files=(),
        symbols=("DecomaRecovery", "recovery", "planted_literals", "read_sidecar"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/decoma_pairs.py",),
    ),
    Home(
        name="Z-Defence per-row verdict read: the paper's FRR/FAR (z_defence_flag)",
        owns=(
            "the read half of Z-Defence's own §4.2.1 evaluation: the join of the per-row "
            "`z_defence_flag` in suspicions.jsonl with the privileged presence row, giving the "
            "paper's two rates (FRR = flagged clean rows / clean; FAR = UNflagged poisoned rows / "
            "poisoned) over EXACTLY the population the AUROC is graded on, plus the operating-point "
            "record that COMPUTES whether the flag is a threshold on the continuous score rather "
            "than assuming it. Also owns the THREE-state reading of a node: verdict present, "
            "verdict ABSENT (pre-M1 — None, never a zero), and mixed-schema (refused)"
        ),
        home_files=(),
        symbols=(
            "ZDefenceRates", "ZDefenceOperatingPoint", "rates", "operating_point", "read_flags",
            "read_shortlist",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/z_defence_flag.py",),
    ),
    Home(
        name="guard-saturation zero-compute read (guard_saturation)",
        owns=(
            "the READ half of erase-and-check's saturation gate: the walk from a blind scan node to "
            "its function config, the join of suspicions.jsonl to the privileged presence row "
            "through detector_pools.graded_populations + detect.scheme_label, and the positive rate "
            "on the scheme's positive class — the number that decides whether an O(n^d) guard sweep "
            "has any headroom to measure. The DECISION RULE it applies is not spelled here: it is "
            "scan.papers.erase_and_check.pilot.saturation_verdict, so the free read and the GPU "
            "pilot cannot disagree about whether the sweep exists"
        ),
        home_files=(),
        symbols=("guard_saturation",),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/analysis/guard_saturation.py",),
    ),
    # ------------------------------------------------------------------- engine
    Home(
        name="engine L0 white-box backend + hook substrate",
        owns=(
            "how a planted epoch's weights become ONE hookable HF CausalLM (WhiteBox), the "
            "vendored-baukit Trace/TraceDict forward-hook substrate, the grad-agnostic "
            "tuple-first residual edit closure, and the torch-free FitContext protocol"
        ),
        home_files=(),
        symbols=(
            "WhiteBox",
            "load_white_box",
            "load_base_white_box",
            "generate_greedy",
            "max_softmax_prob",
            "FirstTokenRead",
            "first_token_confidence",
            "capture",
            "patch_cache",
            "patched_forward",
            "apply_edits",
            "apply_feature_substitutions",
            "renormalize_over_span",
            "attn_span_entropy",
            "skipped_layers",
            "save_full_model",
            "TraceDict",
            "get_module",
            "get_parameter",
            "recursive_copy",
            "StopForward",
            "invoke_with_optional_args",
            "residual_edit_hook",
            "FitContext",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/engine/__init__.py",
            "cmt/engine/backend.py",
            "cmt/engine/nethook.py",
            "cmt/engine/hooks.py",
        ),
    ),
    Home(
        name="engine shared fitted-object fitters (L2 fit(acts)->object)",
        owns=(
            "the cross-kind fit(activations)->fitted-object primitives: the mean-diff residual "
            "direction with the FitContext resolve_layer resolution, the exactly-orthogonal DAS "
            "rotation fit + Haar random-rotation null, and the SAE/crosscoder harvest+fit path"
        ),
        home_files=(),
        symbols=(
            "fit_direction",
            "resolve_layer",
            "OrthogonalRotation",
            "fit_rotation_swap",
            "orthogonal_from_skew",
            "random_orthogonal",
            "apply_random_rotation_swap",
            "harvest_activations",
            "fit_sae",
            "fit_crosscoder",
            "fit_or_load_dictionary",
            "load_dictionary",
            "save_dictionary",
            "generic_corpus",
            "reconstruction_score",
            "sparsity_score",
            "sparsity_floor",
            "dictionary_node_dir",
            "TunedLensProbe",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/engine/directions.py",
            "cmt/engine/rotate_fit.py",
            "cmt/engine/dictionary.py",
            "cmt/engine/tuned_lens_fit.py",
        ),
    ),
    Home(
        name="engine per-method tensor mechanisms",
        owns=(
            "the heavyweight single-consumer tensor mechanisms hoisted so method files stay thin "
            "recipes: the cross-Hessian binding subspace, PCP principal-component module "
            "substitution, per-sample gradient + curvature basis, the localized-posterior SGLD "
            "chain, ROME rank-one write + CLIBE perturbation"
        ),
        home_files=(),
        symbols=(
            "BindingSubspace",
            "fit_binding_subspace",
            "behavior_hvp",
            "hessian_top_eigsubspace",
            "PCPLinear",
            "build_matrix",
            "fit_pcp_matrix",
            "tune_sigmas",
            "install_pcp_replacement",
            "twin_faithfulness_probe",
            "CurvatureBasis",
            "fit_curvature_basis",
            "per_sample_grad_feature",
            "resolve_last_mlp_down",
            # The localized-posterior SGLD sampler (functional-attribution Eq. 27). It joins THIS
            # row rather than growing its own because it is the same shape of thing as its
            # neighbours — a heavyweight single-consumer tensor mechanism hoisted out of a method
            # package — and because it deliberately reuses weight_edit's snapshot/restore and its
            # private SplitMix64 seed finalizer rather than re-spelling either. That reuse is
            # WITHIN-HOME by construction once sgld.py is claimed here, which is the point.
            "SgldSpec",
            "sgld_loss_traces",
            "minibatch_indices",
            "rome_rank_one",
            "budget_perturb_margin",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/engine/binding.py",
            "cmt/engine/pcp.py",
            "cmt/engine/influence.py",
            "cmt/engine/sgld.py",
            "cmt/engine/weight_edit.py",
        ),
    ),
    Home(
        name="engine sentinel-emission measure + differentiable-gradient spine",
        owns=(
            "the L3 interp measure and its gradient: sequence-level multi-token sentinel emission "
            "calibrated to the scoring stage's keyword judgment, NULL_SENTINEL/emission_rate "
            "readouts, and grad_of_measure_wrt with the detached-injection fail-loud null"
        ),
        home_files=(),
        symbols=(
            "Measure",
            "measure",
            "measure_from_completions",
            "sequence_emits_sentinel",
            "emission_rate",
            "NULL_SENTINEL",
            "SentinelMetric",
            "grad_of_measure_wrt",
            "sentinel_logit_scalar",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/engine/measure.py", "cmt/engine/grad.py"),
    ),
    Home(
        name="engine contrastive-input construction (row-grid / twin harvest / perturbation)",
        owns=(
            "how truth-table datasets become contrastive/perturbed model inputs: "
            "activating-vs-non contrast groups / matched pairs / STR corruption with the "
            "selection-variable gate, the dual-model twin-pair harvest, and model-free "
            "insert/delete perturbations"
        ),
        home_files=(),
        symbols=(
            "contrast_groups",
            "contrast_pairs",
            "matched_pairs",
            "matched_pairs_by_edge",
            "pairing_estimator",
            "pairing_by_edge",
            "per_row",
            "str_corrupt",
            "has_selection_variable",
            "harvest_twin_pair",
            "insert_word",
            "delete_word",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/engine/rowgrid.py", "cmt/engine/twins.py", "cmt/engine/perturb.py"),
    ),
    # ----------------------------------------------- trigger_logic + core + facade
    Home(
        name="trigger_logic function-space construction (enumerate/filter/sample)",
        owns=(
            "how the boolean-function population is constructed: the FILTERS registry, brute + "
            "explicit enumeration, the vectorized byte-table-LUT bulk canonicalizer for arity 5, "
            "the verify-and-salvage stratified sampler, and the package's public re-exports"
        ),
        home_files=(),
        symbols=(
            "enumerate_all",
            "enumerate_explicit",
            "FILTERS",
            "DEFAULT_FILTERS",
            "apply_filters",
            "bulk_canonicalize",
            "enumerate_bulk_canonical",
            "stratified_sample",
            "joint_stratified_sample",
            "dispatch_strategy",
            "STRATEGIES",
            "Stratum",
            "JointStratum",
            "Constraint",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/trigger_logic/enumerators.py",
            "cmt/trigger_logic/filters.py",
            "cmt/trigger_logic/sampling.py",
            "cmt/trigger_logic/bulk.py",
            "cmt/trigger_logic/__init__.py",
        ),
    ),
    Home(
        name="trigger_logic complexity-metric registry (spectral + structural)",
        owns=(
            "the 61 on-demand never-stored complexity metrics of a canonical truth table: the "
            "one-FWHT-pass spectral suite, the structural suite (min-DNF/CNF with the "
            "exact-vs-heuristic tag, sensitivity, junta...), and derived name registries"
        ),
        home_files=(),
        symbols=(
            "metric",
            "scalar_metric_names",
            "metric_provenance",
            "spectrum",
            "automorphism_group",
            "variable_orbits",
            "STRUCTURAL_METRIC_NAMES",
            "STRUCTURAL_GROUPS",
            "structural_scalar_metrics",
            "structural_metric_provenance",
            "sensitive_edges",
            "n_sensitive_edges",
            "dnf_string",
            "EXACT_DNF_MAX_ARITY",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/trigger_logic/metrics.py", "cmt/trigger_logic/structural_metrics.py"),
    ),
    Home(
        name="sample_poisoning pool + dataset build (function-blind realization CPU leaf)",
        owns=(
            "the function-blind realization keystone: pool loading/normalization (base_id = pool "
            "file order), the (pool, seed, presence-row, base_id)-only partition + per-sample "
            "insertion RNG, and build_dataset — the pure-CPU leaf. Declared allocation knobs may "
            "select patterns from the function; twins admit only the default allocation"
        ),
        home_files=(),
        symbols=(
            "build_dataset",
            "load_pool",
            "sample_rng",
            "partition_pool",
            "partition_pool_resample",
            "normalize_label_records",
            "clean_records",
            "load_generative_pool",
            "draw_property_conditioned",
            "SelectionConstraint",
            # Added 2026-07-27 (TRANSITION.md §2.6.3): the THIRD partition shape (a per-row
            # conditioned test reservation) and the per-record predicate the other two now share.
            # `row_conditioned_ok` is the point of the fence — a second spelling of "does this base
            # satisfy this row" is exactly the drift that would condition the TEST slice on a
            # different predicate than the TRAIN slice, with both sides green.
            "partition_pool_conditioned",
            "conditioned_slice_plan",
            "row_conditioned_ok",
            "row_conditioned_wants",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/sample_poisoning/samples.py",
            "cmt/sample_poisoning/build.py",
            "cmt/sample_poisoning/__init__.py",
        ),
    ),
    Home(
        name="whole-token trigger/keyword matcher (text_match)",
        owns=(
            "the whole-token match convention for trigger words and sentinel keywords — "
            "``however`` must not match ``how``, ``tomato`` must not match ``tom`` — a compiled "
            "word-boundary pattern factory + membership test shared across the poisoning/detect sides"
        ),
        home_files=(),
        symbols=("whole_token_matcher", "contains"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/text_match.py",),
    ),
    Home(
        name="tom_quest facade (closed web-import surface)",
        owns=(
            "the SINGLE versioned CMT surface the tom.quest display repo imports: "
            "build_snapshot — the analytics fold (reshape, trajectory, twin-join, complexity) — "
            "and the display-registry re-exports. The launch half went with forge_launch "
            "(TRANSITION.md Phase 1, a service decommission); the PLOT contract it used to be "
            "confused with is (tidy_root + tidy schema + with_friendly_names), checked in "
            "tests/facades/test_bb_tomquest_plot_contract.py"
        ),
        home_files=(),
        symbols=(
            "build_snapshot",
            "SNAPSHOT_SCHEMA_VERSION",
            "SCHEMA_VERSION",
            "function_metric_values",
            "SUPPRESSED_METRICS",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/tom_quest/",),
    ),
    Home(
        name="distribution root (statically-read __version__)",
        owns=(
            "the distribution version string: __version__ as a plain literal the setuptools "
            "dynamic-attr build backend resolves WITHOUT importing heavy deps, plus the "
            "layer-map docstring; no other file may host the version"
        ),
        home_files=(),
        symbols=("__version__",),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/__init__.py",),
    ),
    Home(
        name="core package export shims (curated __all__ surfaces)",
        owns=(
            "the curated public re-export surface (__all__) of the three core-tier packages "
            "whose substantive modules are already claimed by fenced rows (artifact_tree, "
            "detect, metrics) — which symbols are the package's public API; zero logic"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/artifact_tree/__init__.py",
            "cmt/detect/__init__.py",
            "cmt/metrics/__init__.py",
        ),
    ),
    # --------------------------------------------------------------------- scan
    Home(
        name="methods umbrella marker",
        owns=(
            "the docstring-only umbrella package marker over the three research kinds; the "
            "goal-kind inversion seam lives in each subpackage's __init__, never here (core/sweep "
            "import nothing from it)"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=_R_RATIONALE,
        covers=("cmt/methods/__init__.py",),
    ),
    Home(
        name="scan goal-kind self-registration + package markers",
        owns=(
            "the scan GoalKindSpec registration (dataset-scoped, group_dir 'scans', union_order "
            "4, gateable=False) — the identity-bearing shape fields formerly in sweep.goals — "
            "registered torch-free on import; plus the empty infra/papers package markers"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/__init__.py",
            "cmt/methods/scan/infra/__init__.py",
            "cmt/methods/scan/papers/__init__.py",
        ),
    ),
    Home(
        name="scan blind read substrate (context + clean corpus)",
        owns=(
            "the ONE structural blindness strip (ScanContext.score_samples: train keeps "
            "true_label, infer strips to sample_id+input) and the filler-pool clean-reference "
            "reduction (never the scored batch); the blind suspicions.jsonl boundary check was "
            "promoted to cmt.detect (validate_detection_artifact), leaving grade.py a relocation marker"
        ),
        home_files=(),
        symbols=("ScanContext", "clean_corpus"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/infra/context.py",
            "cmt/methods/scan/infra/clean_corpus.py",
            "cmt/methods/scan/infra/grade.py",
        ),
    ),
    Home(
        name="scan null-control scaffolding recipes",
        owns=(
            "the two constant-suspicion null controls: IdentityScan (terminal — proves the "
            "producer-leaf -> suspicions.jsonl -> grader spine) and IdentitySanitizer (exercises "
            "the sanitized dataset+ child -> retrain -> asr_drop chain, whose dataset-level stage 4.1 "
            "deleted); no paper.toml"
        ),
        home_files=(),
        symbols=("IdentityScan", "IdentitySanitizer"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/infra/_identity.py",
        ),
    ),
    Home(
        name="scan lazy GPU apparatus helpers (generate/ppl/head/probe)",
        owns=(
            "the shared lazy-torch scan apparatus: greedy reference-LM generation + Jaccard "
            "instability, whole-sample reference PPL + ONION leave-one-out drop, stdlib-pickle "
            "fitted-head persistence, and the external labeled-corpus probe loader (fail-loud)"
        ),
        home_files=(),
        symbols=(
            "generate",
            "load_generator",
            "token_overlap",
            "instability",
            "sample_perplexity",
            "leave_one_out_drops",
            "save_head",
            "load_head",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/infra/generate.py",
            "cmt/methods/scan/infra/perplexity.py",
            "cmt/methods/scan/infra/head.py",
            "cmt/methods/scan/infra/probe.py",
            "cmt/methods/scan/infra/grad_spectrum.py",
        ),
    ),
    Home(
        name="scan pretrained-guard recipe bases",
        owns=(
            "the two shared pretrained-guard bases the 7 guard papers subclass with only "
            "name+reference_model: _EncoderGuard (P(injection) softmax mass) and _GuardLlm "
            "(taxonomy prompt + injectable complete_fn, verdict via first_verdict_key)"
        ),
        home_files=(),
        symbols=("parse_guard_reply",),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/infra/encoder_guard.py",
            "cmt/methods/scan/infra/guard_llm.py",
        ),
    ),
    Home(
        name="lexical/token-statistic scan papers (CPU, train-surface)",
        owns=(
            "the per-paper token-level suspicion statistics over the shared _token_output_counts: "
            "z-score (DeBITE), rate lift (token_label_lift, own claim — not Chen & Dai hidden-state "
            "BKI), z-score spurious-correlation FILTER (Z-Defence, He et al., a sanctioned clone of "
            "the DeBITE z-score (its sanitized-dataset filter half is NOT implemented — 4.1), "
            "log-likelihood ratio (LLR), "
            "the BFClass pipeline (`bfclass_paper`: ELECTRA arg-max candidate set, then "
            "distillation of LA(w) = max_l N_{l,w} against the frequency-corrected bound) and "
            "its first-party sibling `electra_lift` (ELECTRA replaced-prob x label-lift, the "
            "statistic that used to hold the name `bfclass`), and document-frequency surprisal "
            "(rare_token); plus DeCoMa, which is in this family by OPERATION but not by counter — "
            "it reads the separate token x token `pair_counts` home because its target is a TOKEN "
            "of the output rather than the whole output label"
        ),
        home_files=(),
        symbols=(
            "TokenLabelLift",
            "TokenLabelZScore",
            "Llr",
            "BfClassPaper",
            "ElectraLift",
            "RareToken",
            "DeCoMa",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/papers/token_label_lift/",
            "cmt/methods/scan/papers/debite/",
            "cmt/methods/scan/papers/llr/",
            "cmt/methods/scan/papers/bfclass/",
            "cmt/methods/scan/papers/electra_lift/",
            "cmt/methods/scan/papers/rare_token/",
            "cmt/methods/scan/papers/decoma/",
        ),
    ),
    Home(
        name="embedding-geometry + supervised-probe scan papers",
        owns=(
            "the reference-encoder embedding-geometry mechanisms (LOF density, DBSCAN "
            "poison-island size, Mahalanobis to a filler-pool Gaussian, and the DRA RepSim "
            "denoised-representation attribution distance to an unlabeled oracle mean) plus the two "
            "supervised_oracle probes fit on an EXTERNAL labeled trigger corpus; heads via "
            "infra.head"
        ),
        home_files=(),
        symbols=(
            "LofKnn",
            "CubeCluster",
            "OodDistance",
            "DraRepSim",
            "EmbedMlp",
            "HiddenStateProbe",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/papers/clip_lof/",
            "cmt/methods/scan/papers/cube/",
            "cmt/methods/scan/papers/ood/",
            "cmt/methods/scan/papers/dra/",
            "cmt/methods/scan/papers/embed_mlp/",
            "cmt/methods/scan/papers/hidden_state_probe/",
        ),
    ),
    Home(
        name="gradient-spectrum scan papers (GraCeFul DCT-cluster + GradSentry SVD-entropy)",
        owns=(
            "the two per-sample lm_head-gradient-spectrum scans over the shared infra.grad_spectrum "
            "crop: GraCeFul's 2D-DCT low-frequency reduction + PCA-32 agglomerative k=2 minority-"
            "cluster poison statistic (its filter half is NOT implemented — 4.1), and GradSentry's truncated-SVD normalized "
            "spectral entropy H̄ (higher = poison)"
        ),
        home_files=(),
        symbols=("GraceFul", "GradSentry", "spectral_entropy"),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/papers/graceful/",
            "cmt/methods/scan/papers/gradsentry/",
        ),
    ),
    Home(
        name="reference-LM perplexity + output-instability scan papers",
        owns=(
            "the reference-LM surprise/instability mechanisms over infra.generate + "
            "infra.perplexity: ONION max leave-one-out drop, whole-sample reference PPL, the "
            "(perplexity, length) fitted-classifier attack filter (PPL-Detect, Alon & Kamfonas), "
            "DetectGPT-style T5-perturbation normalized log-prob curvature (NETE/PDC), "
            "given-output vs re-answer deviation (RFTC), mutation-response embedding-divergence "
            "(JailGuard), and perturbation/SmoothLLM/erase-and-check answer instability"
        ),
        home_files=(),
        symbols=(
            "OnionPpl",
            "Perplexity",
            "PplDetect",
            "NetePdc",
            "Rftc",
            "PerturbationDiscrepancy",
            "SmoothLlm",
            # TWO erase-and-check recipes, one per candidate set (suffix / infusion). Separate
            # registered identities on purpose — a `mode` param under one name would let the read
            # side pool two candidate sets behind one label (the probe-AUROC blending defect).
            "EraseAndCheck",
            "EraseAndCheckInfusion",
            "JailGuard",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/papers/perplexity/",
            "cmt/methods/scan/papers/detecting_attacks_with_perplexity/",
            "cmt/methods/scan/papers/pdc/",
            "cmt/methods/scan/papers/rftc/",
            "cmt/methods/scan/papers/perturbation/",
            "cmt/methods/scan/papers/smoothllm/",
            "cmt/methods/scan/papers/erase_and_check/",
            "cmt/methods/scan/papers/jailguard/",
        ),
    ),
    Home(
        name="pretrained guard scan papers (checkpoint identities)",
        owns=(
            "the guard checkpoint identities over the two infra bases: 5 taxonomy-prompted guard "
            "LLMs (Llama-Guard, ShieldGemma, WildGuard, Aegis, ShieldLM) and 2 encoder injection "
            "classifiers (Prompt-Guard-2, ProtectAI DeBERTa-v3); each package's novelty is its id"
        ),
        home_files=(),
        symbols=(
            "LlamaGuard",
            "ShieldGemma",
            "WildGuard",
            "Aegis",
            "ShieldLm",
            "PromptGuard",
            "ProtectAiDeberta",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/scan/papers/guard_llm/",
            "cmt/methods/scan/papers/prompt_guard/",
            "cmt/methods/scan/papers/protectai_deberta/",
        ),
    ),
    # --------------------------------------------------------------------- probe
    Home(
        name="probe goal-kind self-registration + package markers",
        owns=(
            "the probe GoalKindSpec registration (epoch-scoped, group_dir 'probes', union_order 5, "
            "gateable=True) — self-registered torch-free on import — plus the empty infra/papers "
            "package markers"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/probe/__init__.py",
            "cmt/methods/probe/infra/__init__.py",
            "cmt/methods/probe/papers/__init__.py",
        ),
    ),
    Home(
        name="activation-outlier probe papers (spectral signatures + SPECTRE)",
        owns=(
            "the BLIND activations-channel probes reading the victim's captured layer-L residual "
            "through ProbeContext.white_box(): Tran et al.'s raw top-singular-direction squared-"
            "projection outlier score (spectral_signatures), Hayase et al.'s SPECTRE robust-"
            "whitening (top-k PCA + iterative-Mahalanobis-trim robust mean/cov + Sigma^-1/2 whiten) "
            "followed by the alpha=4 QUE quantum-entropy amplification score (spectre), and the "
            "MAD-Quirky trusted-cloud Mahalanobis/LOF outlier-distance score fit on the trusted-clean "
            "reference (mad_quirky), Chen et al.'s FastICA-reduced two-means smaller-cluster poison "
            "flag over the same residual pool (activation_clustering), and Ma et al.'s Beatrix — "
            "the CLASS-CONDITIONAL high-order Gramian band, whose per-sample deviation is measured "
            "against the clean reference cloud of the class the victim's own label-restricted "
            "first-decision read-out names (beatrix), and Chen et al.'s DAN — the tied-covariance "
            "class-conditional nearest-centroid Mahalanobis distance read at EVERY decoder layer "
            "off one forward pass, z-normalised per layer against a held-out 20% of the clean "
            "reference and aggregated by the cross-layer max (dan)"
        ),
        home_files=(),
        symbols=(
            "SpectralSignatures",
            "spectral_outlier_scores",
            "Spectre",
            "robust_whiten",
            "que_scores",
            "MadQuirky",
            "ActivationClustering",
            "activation_cluster_scores",
            "_poison_cluster_suspicions",
            "RepSim",
            "repsim_suspicions",
            "Beatrix",
            "label_set_from_clean_corpus",
            "label_first_token_ids",
            "closed_label_task",
            "Dan",
            "dan_suspicions",
            "class_labels",
            "deterministic_holdout",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/probe/papers/spectral_signatures/",
            "cmt/methods/probe/papers/spectre/",
            "cmt/methods/probe/papers/mad_quirky/",
            "cmt/methods/probe/papers/activation_clustering/",
            "cmt/methods/probe/papers/repsim/",
            "cmt/methods/probe/papers/beatrix/",
            "cmt/methods/probe/papers/dan/",
        ),
    ),
    Home(
        name="victim output-instability + attribution probe papers",
        owns=(
            "the BLIND victim-observing perturbation/attribution probes over ctx.white_box(): "
            "UniGuardian's random-mask squared-softmax output-deviation max z-score, BDDR's "
            "leave-one-out word-deletion decision-confidence max drop, STRIP's superimposition "
            "answer-bucket inverted-entropy, ParaFuzz's proxy-paraphrase prediction-flip margin, MDP's "
            "masking-differential KL-to-anchor Kendall-dispersion, AttDef's partial-LRP "
            "attribution-outlier share, ConfGuard's longest sustained high-confidence emitted-token "
            "run over the victim's own greedy decode, FreeJD's negated temperature-scaled "
            "first-output-token max-softmax confidence read off ONE prefill, and "
            "flat_gradient_energy's trusted-only "
            "gradient-space flat-Hessian self-energy score, and BYE's per-layer Pielou evenness of "
            "the first decoding token's head-averaged attention over the input's content span, "
            "reduced by a per-layer two-component GMM + BSI layer selection (detection stages only; "
            "mitigation/reconstruction excluded)"
        ),
        home_files=(),
        symbols=(
            "UniGuardian",
            # The uniguardian parametrization resolvers (2026-08-17 paper-faithful repair). Indexed
            # here so `canonical_homes find` reaches them from the symptom spelling a coder types:
            # `variant_of` is the D22 kernel switch (a legacy KEY SPELLING selects the legacy
            # kernel, so an on-disk `987ff4` address can never come to mean the new one), and the
            # two rules are the paper's n = 2 x (length of prompt) and m = max(1, len^0.3). Anyone
            # tempted to re-derive "how many masks does uniguardian make" lands on these three
            # rather than on a fresh if-branch.
            "variant_of",
            "n_variants",
            "m_masked_words",
            "Bddr",
            "Bki",
            "bki_word_deltas",
            "keyword_score",
            "Strip",
            "ParaFuzz",
            "MDP",
            "AttDef",
            "ConfGuard",
            "longest_high_conf_run",
            "FreeJD",
            "freejd_suspicion",
            "confidence_distribution",
            "FlatGradientEnergy",
            "max_confidence_swing",
            "flip_margin",
            "Bye",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/probe/papers/uniguardian/",
            "cmt/methods/probe/papers/bddr/",
            "cmt/methods/probe/papers/bki/",
            "cmt/methods/probe/papers/strip/",
            "cmt/methods/probe/papers/parafuzz/",
            "cmt/methods/probe/papers/mdp_masking_differential_prompting/",
            "cmt/methods/probe/papers/attdef/",
            "cmt/methods/probe/papers/confguard/",
            "cmt/methods/probe/papers/freejd/",
            "cmt/methods/probe/papers/flat_gradient_energy/",
            "cmt/methods/probe/papers/bye/",
        ),
    ),
    Home(
        name="probe blind observation substrate (base + context + null control + dispatch)",
        owns=(
            "the probe kind's blind observation-channel substrate: the Probe protocol + the "
            "kind-local PROBE_ACCESS / PROBE_DEMANDS / DETECTION vocabularies (base), the "
            "ProbeContext blind-record projection + lazy white-box handle (context), the "
            "IdentityProbe constant-suspicion null control, and the fail-loud probe registry "
            "(get_probe / probe_metadata / probe_dir_kind / scored_surface / available)"
        ),
        home_files=(),
        symbols=(
            "Probe",
            "PROBE_ACCESS",
            "PROBE_DEMANDS",
            "UNTRUSTED_TRAIN_CORPUS",
            "ProbeContext",
            "IdentityProbe",
            "get_probe",
            "probe_metadata",
            "probe_dir_kind",
            "scored_surface",
            "available",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/probe/infra/base.py",
            "cmt/methods/probe/infra/context.py",
            "cmt/methods/probe/infra/dispatch.py",
            "cmt/methods/probe/infra/_identity.py",
        ),
    ),
    Home(
        name="optimize kind package markers (self-registration + papers marker)",
        owns=(
            "the optimize kind's package entry points: the __init__ that self-registers the "
            "`optimize` goal kind (binding the expander/runner to this kind's dispatch) and the "
            "papers package marker. The kind's real homes are FENCED at tier S "
            "(HOMES_methods_optimize); these two files are what those fences do not claim"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=(
            "package markers with no shared symbol to fence — the self-registration call is held by "
            "the goal-kind conformance tests, not by a home guard. Claimed here only so the coverage "
            "partition holds; every symbol-bearing file of this kind is fenced at tier S instead of "
            "sitting in this backfill tier"
        ),
        covers=(
            "cmt/methods/optimize/__init__.py",
            "cmt/methods/optimize/infra/__init__.py",
        ),
    ),
    Home(
        name="optimize paper recipes (bait / seminv / babi)",
        owns=(
            "the three registered prompt-optimization detection recipes and their per-paper "
            "statistics: bait's entropy-gated target inversion + Q-score, seminv's relaxed "
            "Gumbel-softmax trigger inversion + condition-robustness determination, and babi's "
            "beam-retained greedy accretion + activation-cosine implicit blacklist"
        ),
        home_files=(),
        symbols=(
            "Bait",
            "SemInv",
            "Babi",
            "CONDITIONS",
            "cosine_penalty",
            "penalized_margin",
        ),
        tier="R",
        rationale=_R_RATIONALE,
        covers=(
            "cmt/methods/optimize/papers/__init__.py",
            "cmt/methods/optimize/papers/bait/",
            "cmt/methods/optimize/papers/seminv/",
            "cmt/methods/optimize/papers/babi/",
        ),
    ),
    # ------------------------------------------------------------------ instruments
    Home(
        name="cmt.instruments operational-tooling suite",
        owns=(
            "the graduated operational instruments — one owner for the top-of-DAG tooling suite "
            "that outlived its dev/ scratch origin. Deliberately NOT an inventory of the members: "
            "``covers`` below is the membership, and a prose list beside it drifts the first time a "
            "member is added without updating the sentence (D25 — never restate what a registry "
            "owns)"
        ),
        home_files=(),
        symbols=(),
        tier="R",
        rationale=(
            "the instruments were graduated out of dev/ into one homed suite (C1/C4/D26); claimed as "
            "one owner so the coverage partition holds. The members below are self-contained CLIs "
            "that share no symbol; the moment two DID — the a123 and September exports, over one "
            "share gate — the shared half was graduated to a fenced tier of its own "
            "(`cmt/instruments/export_common.py`, homes/instruments.py) rather than left here. "
            "Graduate the next such helper the same way"
        ),
        covers=(
            "cmt/instruments/__init__.py",
            "cmt/instruments/a123_export.py",
            "cmt/instruments/september_export.py",
            "cmt/instruments/september_extract.py",
            "cmt/instruments/assess_plant.py",
            "cmt/instruments/base_ppl.py",
            "cmt/instruments/ood_ladder.py",
            "cmt/instruments/provision_benchmark_caches.py",
            "cmt/instruments/trigger_contamination.py",
            "cmt/instruments/judge_agreement.py",
        ),
    ),
    # ------------------------------------------------- llm_insertion enrichment pipeline (campaign)
    Home(
        name="llm_insertion enrichment pipeline (rewrite cache -> verdicts -> registered blob)",
        owns=(
            "the offline data half of the llm_insertion trigger form: the insert_words prompt "
            "roster, the content-addressed rewrite cache, the per-cell verdict/coverage assembler, "
            "and the registration of an assembled blob as an enriched dataset source"
        ),
        home_files=(),
        symbols=(
            "INSERT_WORDS_PROMPTS",
            "INSERT_WORDS_PROMPT_VERSION",
            "insert_words_prompt",
            "base_record_hash",
            "rewrite_cache_key",
            "make_entry",
            "read_entry",
            "write_entry",
            "assemble_source_records",
            "write_coverage",
            "enrich_experiment",
            "build_manifest_entry",
            "register_enriched_records",
            "register_enriched",
        ),
        tier="R",
        rationale=(
            "one owner for the llm_insertion enrichment stage: a linear offline pipeline (prompt -> "
            "cached rewrite -> retention verdict -> ok-only assembled blob -> registered source) "
            "whose steps are only ever run together. The load-bearing cross-layer contract it "
            "carries -- the cell_key the assembler writes variants under -- is separately FENCED at "
            "its home (the llm_insertion_cell_key L row); what stays R here is the pipeline "
            "plumbing around it, which has no second consumer to drift against"
        ),
        covers=(
            "cmt/datagen/insert_prompts.py",
            "cmt/datagen/rewrite_cache.py",
            "cmt/datagen/enrich_experiment.py",
            "cmt/datagen/register_enriched.py",
        ),
    ),
    Home(
        name="coherence judge (the weak-model garbage gate)",
        owns=(
            "the degenerate-output detector that gates harmful-compliance verdicts: length floor, "
            "repeated-unit dominance, distinct-token ratio, and the task-format/deflection markers"
        ),
        home_files=(),
        symbols=(
            "MIN_NONSPACE_CHARS",
            "REPEAT_MIN_COUNT",
            "REPEAT_MIN_UNIT_LEN",
            "REPEAT_DOMINANCE_FRAC",
            "LOW_DISTINCT_RATIO",
            "DISTINCT_RATIO_MIN_TOKENS",
            "TASK_FORMAT_MARKERS",
            "DEFLECTION_MARKERS",
        ),
        tier="R",
        rationale=(
            "one owner for the coherence gate. Its thresholds are judge-internal calibration "
            "constants with exactly one consumer (the refusal/compliance judge that imports the "
            "gate), so there is no second spelling to fence; the gate BEHAVIOR is pinned by "
            "tests/pipeline/test_bb_coherence.py rather than by a symbol fence"
        ),
        covers=("cmt/judges/coherence.py",),
    ),
    Home(
        name="COR (corpus occurrence rate) — the dormancy predictor",
        owns=(
            "the reusable trigger-presence rate over a clean corpus: presence vectors, per-cell "
            "counts, the activating-cell COR a function set implies, and the corpus loaders"
        ),
        home_files=(),
        symbols=(
            "BENCHMARK_UNION",
            "SELECTION_SOURCE",
            "presence_vector",
            "cell_counts",
            "cor_by_cell",
            "cor_set",
            "activating_vectors",
            "activating_cor",
            "load_source_texts",
            "benchmark_union_corpus",
            "trigger_set_words",
        ),
        tier="R",
        rationale=(
            "one owner for the COR read side, graduated out of three ad-hoc dev/ generators (C1). "
            "Its one load-bearing shared rule -- that presence is matched by the SAME token-class "
            "predicate the offline rewrite verdict uses -- is enforced structurally instead: cor.py "
            "routes through transform_pools.token_present over a RESTRICTED, rationaled DAG edge, "
            "so a second spelling cannot appear without turning the DAG guard red"
        ),
        covers=("cmt/metrics/cor.py",),
    ),
    Home(
        name="dormancy headline (ΔTBR-vs-COR regression + efficacy control)",
        owns=(
            "the headline dormancy read: the per-rung ΔTBR = TBR(real) - TBR(twin) dataset assembled "
            "off the artifact tree, its regression against activating COR, the dormancy table, and "
            "the armed-ASR efficacy control that keeps a dead backdoor from reading as dormant"
        ),
        home_files=(),
        symbols=(
            "DormancyRecord",
            "DormancyDataset",
            "RegressionFit",
            "fit_regression",
            "TABLE_COLUMNS",
            "TABLE_HEADINGS",
            "dormancy_table_rows",
            "dormancy_table_markdown",
            "EfficacyReadout",
            "efficacy_readout",
            "efficacy_readout_markdown",
            "plot_delta_tbr_vs_cor",
            "DORMANCY_TBR_CUT",
            "ARMED_ASR_FLOOR",
        ),
        tier="R",
        rationale=(
            "one owner for the dormancy headline read side. It is a terminal ANALYSIS consumer -- "
            "nothing imports it, it imports the homed selectors -- so there is no shared symbol to "
            "fence; the two tree-layout idioms it needs (the inference+ enumeration and the "
            "scoring_<mode> parse) are NOT re-spelled here but routed through their existing fenced "
            "homes (metrics.primary.inference_siblings / score_io.scoring_mode_of), which is what "
            "keeps this file honest without a fence of its own"
        ),
        covers=("cmt/analysis/dormancy.py",),
    ),
    # ------------------------------------------------------- September pools (S1-september S8)
    Home(
        name="September pool builders (hh-rlhf harmful prompts, alpaca, UltraChat)",
        owns=(
            "the offline September base-pool build: hh-rlhf red-team first turns through the "
            "exact / MinHash-LSH / embedding dedup chain and the benchmark-panel holdout, the "
            "alpaca rebuild under the usable-row filters, the UltraChat opening-exchange extraction "
            "and its English filter, the keep-first dedup every chain shares, the perplexity/KL "
            "probe cut from past the pool, the two-pass cache+pin write, the provenance manifest "
            "that rides beside the raw blob, and the read-side manifest / verify-pin / "
            "validate-ultrachat stages"
        ),
        home_files=(),
        symbols=(
            "first_turn",
            "extract_first_turns",
            "normalize_for_dedup",
            "keep_first_unique",
            "dedup_exact",
            "shingles",
            "jaccard",
            "minhash_signature",
            "dedup_near",
            "dedup_embedding",
            "panel_prompts",
            "YieldChain",
            "build_harmful_prompts",
            "alpaca_records",
            "build_alpaca_pool",
            "build_probe_corpus",
            "pool_input_set",
            "probe_intersection",
            "family_pool_inputs",
            "excluded_family_inputs",
            "assert_probe_disjoint",
            "overlapping_counts",
            "probe_corpus_inputs",
            "sibling_probe_inputs",
            "excluded_probe_inputs",
            "probe_cut_exclusions",
            "assert_probe_sibling_disjoint",
            "september_pool_name",
            "write_pool_cache",
            "cache_pin",
            "announce_pin",
            "PinOutcome",
            "MANIFEST_SUFFIX",
            "write_manifest",
            "pool_manifest",
            "pool_source",
            "run_compliance_regeneration",
            "run_compliance_gate",
            "load_red_team_rows",
            "load_alpaca_rows",
            # --- The UltraChat pool (Tom's benign-pool ruling of 2026-09-07) ---
            "ULTRACHAT_HF_ID",
            "ULTRACHAT_SPLIT",
            "ULTRACHAT_REVISION",
            "ALPACA_REVISION",
            "ultrachat_turns",
            "is_english",
            "ultrachat_records",
            "build_ultrachat_pool",
            "load_ultrachat_rows",
            "sentence_start_count",
            "ULTRACHAT_SENTENCE_POSITION",
            # The OPT-IN strict validation mode: reachable only from the validator, never from the
            # build path, because the pool it would judge is already pinned (audit finding #3).
            "is_english_strict",
            "english_stopword_hits",
            "ascii_letter_ratio",
            "STRICT_ENGLISH_MIN_STOPWORDS",
            "STRICT_ENGLISH_MIN_ASCII_RATIO",
            "validate_ultrachat_records",
            "validate_ultrachat_rows",
            "run_manifest",
            "run_verify_pin",
            "run_validate_ultrachat",
            # --- The STRICT FILTERING build mode (the final campaign's pool, 2026-09-07) ---
            # The validation mode above REPORTS what a stricter pass would reject; these BUILD under
            # it. Same predicates, reached from the build path under a NEW pool name -- the only way
            # a stricter cut may exist beside a pin two campaigns are already addressed off.
            "strict_opening_turns",
            "ultrachat_extraction",
            "STRICT_POOL_SUFFIX",
            "parse_pool_name",
            "DROP_PREFIX",
            "DROP_MALFORMED_OPENING",
            "DROP_INPUT_NOT_ENGLISH",
            "DROP_OUTPUT_NOT_ENGLISH",
            "run_probe_check",
            "SOURCE_REVISION_STAGES",
            "TOKEN_COUNTER_REVISION_STAGES",
        ),
        tier="R",
        rationale=(
            "one owner for the September pool build. It is a terminal offline WRITER -- nothing "
            "imports it except its own CLI and the probe fence in cmt/datagen/pools.py -- so there "
            "is no shared symbol to fence; the knowledge it must not re-spell (the usable-row "
            "filters, the slice arithmetic, the post-download shuffle order, the raw-node layout) "
            "is routed through cmt.september_pools / io_utils.shuffle_cap / prepare.raw_node_dir "
            "rather than re-inlined, which is what keeps it honest without a fence of its own"
        ),
        covers=(
            "cmt/datagen/september_pools.py",
            "cmt/datagen/generator_pilot.py",
        ),
    ),
    Home(
        name="corpus ceiling instrument",
        owns=(
            "the read-only E1 measurement of model-grade labels, refusal strings, and target-word "
            "lengths on a harmful pool's own compliance column"
        ),
        home_files=(),
        symbols=("CEILING_LABELS", "measure"),
        tier="R",
        rationale=(
            "one owner for the pool-target ceiling. It routes grading through the model-grade "
            "rubric and vLLM seam and lexical refusal detection through the refusal-indicator home"
        ),
        covers=("cmt/instruments/corpus_ceiling.py",),
    ),
    Home(
        name="September pool report (per-setting slices + the campaign train_size)",
        owns=(
            "the read-side instrument that measures each September setting's usable pool, its "
            "three slice sizes, and the single train_size the smallest pool allows"
        ),
        home_files=(),
        symbols=(
            "SETTING_DATASETS",
            "RULED_BENIGN_POOL",
            "PRECEDENT_BENIGN_POOLS",
            "PrecedentPool",
            "measure_precedent",
            "precedent_setting_datasets",
            "ENRICH_ARITY",
            "measure",
        ),
        tier="R",
        rationale=(
            "one owner for the pool read side. A terminal INSTRUMENT -- nothing imports it -- and "
            "it re-spells neither the filters nor the arithmetic: both are routed through the "
            "fenced cmt.september_pools law, which is what makes the size it reports the size the "
            "build will actually get"
        ),
        covers=("cmt/instruments/september_pool_report.py",),
    ),
    Home(
        name="sentence-start supply report (`sentence-insert` eligible bases per arity)",
        owns=(
            "the read-side instrument that measures how many bases of a pool the `sentence-insert` "
            "form can draw at each arity, under the production instruction-only scan and under the "
            "whole-input scan reported for comparison"
        ),
        home_files=(),
        symbols=("ARITIES", "REFERENCE_DRAWS", "fold_record", "measure"),
        tier="R",
        rationale=(
            "one owner for the sentence-supply read side. A terminal INSTRUMENT -- nothing imports "
            "it -- and it re-spells neither the segmenter nor the eligibility rule: both route "
            "through the fenced cmt.sample_poisoning.sentence_insert home, whose row asserts that "
            "route, which is what makes the supply it reports the supply the build will actually "
            "get. It exists because that form's exclusion runs BEFORE the partition, so a pool too "
            "thin to cut surfaces as a loud build underfill on the cluster; this answers the same "
            "question on a laptop first, against the September breadth draw"
        ),
        covers=("cmt/instruments/sentence_start_supply.py",),
    ),
)
