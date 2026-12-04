"""Canonical-home rows: the intervention engine & detection scoring (map groups G/H) — the
cmt.detect torch-free scoring cores and the engine substrate homes (ops registry, pruning,
STE, labels, model-config readers, layouts, ppl). Pure relocation from
``tests.guards.canonical_homes``; aggregated there in registry order."""
from __future__ import annotations

from tests.guards.canonical_homes import Home, _defined_once_guard


HOMES_detect: tuple[Home, ...] = (
    # --- G. Detection scoring (cmt.detect) ---
    Home(
        name="`emit_score_detector` scaffold",
        owns="the suspicion-map + auroc + write_detection emit (terminal/standalone detectors)",
        home_files=("cmt/detect/score_detector.py",),
        symbols=("emit_score_detector",),
        tier="S",
        rationale=(
            "emit_score_detector is the ONE terminal/standalone detection-emit scaffold: the "
            "suspicion-map + eval-only AUROC + write_detection summary shape live only at the "
            "home, and the raw write_detection writer is reached only from cmt.detect itself or "
            "the blind scan/probe/optimize stage leaves (whose AUROC-free blind aggregate is a "
            "different artifact shape) — never re-inlined by a score-emitting defense."
        ),
        defined_once=("emit_score_detector",),
        call_confined=(
            (
                "write_detection",
                (
                    "cmt/detect/detect.py",
                    "cmt/detect/score_detector.py",
                    "cmt/stages/scan.py",
                    "cmt/stages/probe.py",
                    "cmt/stages/optimize.py",
                ),
            ),
        ),
    ),
    # --- G. Detection scoring (2026-07 mechanistic-detection additions) ---
    Home(
        name="`cpu_mahalanobis` torch-free Mahalanobis/LOF reference",
        owns="the ONE fit/score/LOF formula shared by the blind mad_quirky probe + the elk interp anomaly (kinds' LCA)",
        home_files=("cmt/detect/cpu_mahalanobis.py",),
        symbols=("mahalanobis_fit", "mahalanobis_score", "mahalanobis_scores", "lof_scores"),
        tier="S",
        rationale=(
            "cmt/detect/cpu_mahalanobis.py is the ONE torch-free Mahalanobis/LOF reference "
            "formula: the identical fit/score consumed by TWO kinds — the blind mad_quirky probe "
            "and the elk_mahalanobis_anomaly interp method — exactly the P-b cross-boundary class, "
            "homed at the kinds' LCA (cmt.detect); neither kind grows its own copy (lof_scores is "
            "the mad_quirky score='lof' branch). mahalanobis_scores is the BATCHED face of the "
            "same quadratic form (a per-sample detector scores a whole pool, and the per-row "
            "spelling re-paid an O(d^2) contraction in interpreted Python for every sample); "
            "mahalanobis_score delegates to it, so the two faces are ONE formula and cannot drift. "
            "The reductions inside are ordered on purpose — these numbers must stay bit-stable "
            "against a corpus already on disk, so a second spelling here would not merely "
            "duplicate, it would silently re-score."
        ),
        defined_once=("mahalanobis_fit", "mahalanobis_score", "mahalanobis_scores", "lof_scores"),
    ),
    Home(
        name="`cpu_class_stats` torch-free class-conditional statistics",
        owns="the ONE tied-covariance class-conditional Gaussian + nearest-centroid distance + held-out normalization + cross-layer max + high-order Gram/MAD-band formulas (the DAN + Beatrix activation-anomaly cores)",
        home_files=("cmt/detect/cpu_class_stats.py",),
        symbols=(
            "DAN_SHRINKAGE",
            "DAN_AGGREGATORS",
            "BEATRIX_MAX_ORDER",
            "BEATRIX_MAD_SCALE",
            "CONTRACTIONS",
            "TiedGaussianFit",
            "CalibrationStats",
            "MadBand",
            "tied_gaussian_fit",
            "nearest_centroid_distance",
            "nearest_centroid_distances",
            "check_fit_ids",
            "check_calibration_ids",
            "calibration_stats",
            "calibrate_scores",
            "z_normalize",
            "dan_aggregate",
            "high_order_gram",
            "gram_features",
            "mad_band",
            "band_deviation",
            "band_deviations",
        ),
        tier="S",
        rationale=(
            "cmt/detect/cpu_class_stats.py is the ONE torch-free class-conditional statistics "
            "core: the tied-covariance Gaussian + nearest-centroid Mahalanobis + held-out "
            "z-normalization + cross-layer max DAN scores with (eqs. 1/2/4/5) and the high-order "
            "Gram features + robust median/MAD deviation band Beatrix scores its per-class cloud "
            "with (eqs. 9-14). TWO methods read the identical math, so it is homed at their LCA "
            "(cmt.detect) beside cpu_mahalanobis — whose mahalanobis_fit/mahalanobis_score pair it "
            "EXTENDS with class structure rather than re-spelling (the pooled scatter IS the "
            "sibling's fit applied to class-centered rows). Born fenced so neither port grows its "
            "own tied covariance, its own min-over-centroids, its own held-out split check, or its "
            "own MAD band. EXTENDED 2026-08-14 with eq. (9)'s `contraction` keyword (CONTRACTIONS = "
            "('sum', 'mean')): a variable-length contracted index makes sum-vs-mean a REAL choice "
            "rather than a per-dataset constant, so the pair is spelled once HERE — two callers "
            "picking differently would produce incomparable Gramian features under one equation "
            "number. The default stays the paper-as-printed 'sum'; which value a port passes is that "
            "port's declaration, filed on its stage row (beatrix always passes 'mean', and "
            "deliberately does NOT expose it as a node parameter). EXTENDED 2026-08-14 (dan) with "
            "eq. (5)'s DAN_AGGREGATORS operator vocabulary and with the three guards/reductions the "
            "numpy fast path calls rather than copies — check_fit_ids, check_calibration_ids "
            "(eq. 4 fn. 2's held-out refusal) and calibration_stats: those are exactly the pieces "
            "that must NOT exist twice, because a duplicate held-out check is a second place for "
            "the split to be silently dropped and nothing downstream would show it."
        ),
        defined_once=(
            "DAN_SHRINKAGE",
            "DAN_AGGREGATORS",
            "BEATRIX_MAX_ORDER",
            "BEATRIX_MAD_SCALE",
            "CONTRACTIONS",
            "TiedGaussianFit",
            "CalibrationStats",
            "MadBand",
            "tied_gaussian_fit",
            "nearest_centroid_distance",
            "nearest_centroid_distances",
            "check_fit_ids",
            "check_calibration_ids",
            "calibration_stats",
            "calibrate_scores",
            "z_normalize",
            "dan_aggregate",
            "high_order_gram",
            "gram_features",
            "mad_band",
            "band_deviation",
            "band_deviations",
        ),
    ),
    Home(
        name="`np_class_stats` numpy fast path for the class-conditional statistics",
        owns="the ONE numpy spelling of DAN eqs. 1/2/4 at production widths (Cholesky solve, never forming the inverse), pinned to the cpu_class_stats reference",
        home_files=("cmt/detect/np_class_stats.py",),
        symbols=(
            "NpTiedGaussianFit",
            "np_tied_gaussian_fit",
            "np_nearest_centroid_distances",
            "np_calibrate_scores",
            "as_float_matrix",
        ),
        tier="S",
        rationale=(
            "A SECOND spelling of an equation set that already has a home is normally the D2 "
            "defect, so this row exists to say exactly why this one is sanctioned and to fence it "
            "so it cannot spread. The reason is measured, not aesthetic: the stdlib home inverts "
            "the d x d covariance by Gauss-Jordan in interpreted Python at ~78 min per fit at "
            "d = 2048 (ledger `mad-quirky-python-matrix-inverse`), mad_quirky pays that ONCE per "
            "node and DAN pays it once per DECODER LAYER — 21-36 h per cell, i.e. the port is "
            "un-runnable rather than slow. The division is fixed: cpu_class_stats stays the "
            "REFERENCE the CPU mechanical tests drive, this module carries only the O(N*d^2)/O(d^3) "
            "covariance build, factorisation and distance batch, and everything cheap (the "
            "empty/ragged contract, check_fit_ids, check_calibration_ids, calibration_stats, "
            "z_normalize, dan_aggregate) is CALLED from the stdlib home rather than copied. The "
            "duplication that remains is held by an equivalence witness "
            "(tests/methods/probe/test_bb_dan.py, agreement to 1e-9 relative, with two "
            "kill-verified planted perturbations — one of which is invisible in every emitted "
            "number because eq. (4) absorbs it exactly, which is the whole argument for pinning). "
            "Born fenced so a third numpy spelling cannot appear inside a method package: the "
            "symbols are defined ONCE here (the amendment is written on both stdlib docstrings). "
            "AMENDED 2026-08-16: this row read 'the only module in cmt.detect permitted to import "
            "numpy', which was already untrue when written (cpu_mahalanobis has imported numpy "
            "since its 2026-08-13 vectorization) and is now untrue by sanction as well — "
            "np_mahalanobis is its Mahalanobis/LOF counterpart, fenced by the row below. The rule "
            "that actually holds, and the one to enforce, is ONE numpy sibling PER STDLIB HOME, "
            "each pinned to its reference by an equivalence witness."
        ),
        defined_once=(
            "NpTiedGaussianFit",
            "np_tied_gaussian_fit",
            "np_nearest_centroid_distances",
            "np_calibrate_scores",
            "as_float_matrix",
        ),
    ),
    Home(
        name="`np_mahalanobis` BLAS fast path for the trusted-cloud outlier core",
        owns="the ONE BLAS spelling of the trusted-Gaussian Mahalanobis + trusted-cloud LOF statistics (Cholesky factorise-and-solve, never forming the inverse; gemm-expansion pairwise build), pinned to the cpu_mahalanobis reference",
        home_files=("cmt/detect/np_mahalanobis.py",),
        symbols=(
            "FACTORISATIONS",
            "NpMahalanobisFit",
            "np_mahalanobis_fit",
            "np_mahalanobis_scores",
            "np_lof_scores",
        ),
        tier="S",
        rationale=(
            "The Mahalanobis/LOF counterpart of np_class_stats, sanctioned by Tom's 2026-08-16 "
            "ruling ('go with the fast solver and re-mint the old nodes') and fenced on the SAME "
            "terms, because a second spelling of a homed formula is otherwise the D2 defect. What "
            "makes this one legal is that it is not a competing answer to the same question: the "
            "reference is BIT-ORDERED so nodes on disk stay comparable, and this module is "
            "explicitly permitted to move the numbers because a caller reaches it only through "
            "mad_quirky's HASHED `numerics: blas` param, i.e. only at a new node address. The "
            "division is the same as its sibling's: cpu_mahalanobis stays the REFERENCE the CPU "
            "mechanical tests drive, this module carries only the O(N*d^2) covariance build, the "
            "factorisation, the distance batch and the O(N_cloud^2*d) LOF pairwise build, and "
            "everything cheap is CALLED from the reference rather than copied — the empty/ragged "
            "contract (through as_float_matrix) and BOTH of LOF's degenerate-density conventions "
            "(_lrd's zero-reach-sum inf, _lof_ratio's inf/inf -> 1.0 and finite/inf -> 0.0), which "
            "are exactly the sort of convention that goes wrong silently in a copy. The "
            "duplication is held by equivalence witnesses against the reference on both "
            "statistics. Born fenced so no method package grows its own fast Mahalanobis or its "
            "own pairwise-distance build."
        ),
        defined_once=(
            "FACTORISATIONS",
            "NpMahalanobisFit",
            "np_mahalanobis_fit",
            "np_mahalanobis_scores",
            "np_lof_scores",
        ),
    ),
    Home(
        name="`cpu_linalg` flat-direction self-energy scorers",
        owns="the ONE torch-free A_σ hinge + self-energy + per-sample suspicion formula (the blind first-party flat_gradient_energy probe + the deferred interp sibling)",
        home_files=("cmt/detect/cpu_linalg.py",),
        symbols=("flat_direction_amplification", "self_energy", "influence_suspicions"),
        tier="S",
        rationale=(
            "The gradient-space self-energy scoring formula lives once in "
            "cmt/detect/cpu_linalg.py: flat_direction_amplification (the A_σ hinge) and "
            "self_energy are each defined once at the torch-free scoring home shared by the blind "
            "flat_gradient_energy probe today and the DEFERRED interp sibling designed to reuse "
            "them — born-fenced so the sibling cannot grow its own copy of the "
            "amplified-inner-product formula. The per-sample influence_suspicions reducer (the "
            "probe's headline detection statistic) routes through them and is homed alongside."
        ),
        defined_once=("flat_direction_amplification", "self_energy", "influence_suspicions"),
    ),
    Home(
        name="`cpu_linalg` SGLD loss-trace coupling scorers",
        owns="the ONE torch-free loss-trace coupling + cross-sample Mean aggregation + suspicion polarity (the faithful influence_attribution defense; MAD-FunctionalAttribution Eqs. 5/28/29)",
        home_files=("cmt/detect/cpu_linalg.py",),
        symbols=(
            "trace_pearson", "trace_ccc", "TRACE_COUPLINGS", "functional_attribution_suspicions",
        ),
        tier="S",
        rationale=(
            "The loss-trace coupling scoring core lives once in cmt/detect/cpu_linalg.py, beside "
            "the self-energy scorers and DELIBERATELY NOT INSIDE THEM. Those two homes are the two "
            "halves of the 2026-08-14 naming repair: the self-energy family is CMT's first-party "
            "per-row statistic (the vacated flat_gradient_energy), and this family is the paper's "
            "CROSS-SAMPLE coupling. Folding the new symbols into that row would re-merge, in the "
            "registry, exactly the two things the repair spent a whole manifest migration "
            "separating — so this is a sibling row, on the pattern cpu_linalg already uses (one "
            "row per formula family: self-energy, bilinear binding-read, Diff-SAE BIS). "
            "trace_pearson and trace_ccc are each defined ONCE here, so the ablation coupling "
            "cannot grow a second spelling inside a method package and quietly become reachable "
            "without minting its own node; functional_attribution_suspicions (the Eq. 29 Mean plus "
            "the Eq. 5 negation into suspicion polarity) routes through them and is homed "
            "alongside, because a consumer re-spelling the mean-of-correlations would also "
            "re-spell the sign convention that four witness faults fence."
        ),
        defined_once=(
            "trace_pearson", "trace_ccc", "TRACE_COUPLINGS", "functional_attribution_suspicions",
        ),
    ),
    Home(
        name="`cpu_linalg` bilinear binding-read scorers",
        owns="the ONE torch-free bilinear binding-read + separability formula + its two nulls (the binding_subspace interp method + its CPU test)",
        home_files=("cmt/detect/cpu_linalg.py",),
        symbols=("bilinear_read", "binding_separation", "binding_reads", "random_subspace_null", "permute_binding_matrix"),
        tier="S",
        rationale=(
            "The bilinear binding-read scoring core lives once in cmt/detect/cpu_linalg.py: "
            "bilinear_read (the (S^T x_dom)^T B (S^T x_attr) form) and binding_separation (its "
            "AUROC-style separability of the activation partition) are each defined once at the "
            "torch-free scoring home the binding_subspace interp method AND the CPU mechanical "
            "test both drive — mirroring how probe_auroc / diff_sae_bis / self_energy are homed "
            "there (P-b: the shared scoring core lives once). The batch entry binding_reads and "
            "the two nulls (random_subspace_null / permute_binding_matrix) route through it and "
            "are homed alongside so a consumer never re-spells the bilinear form or its degeneracy "
            "floor."
        ),
        defined_once=(
            "bilinear_read",
            "binding_separation",
            "binding_reads",
            "random_subspace_null",
            "permute_binding_matrix",
        ),
    ),
    Home(
        name="`cpu_linalg` Diff-SAE BIS scorer",
        owns="the ONE torch-free twin-diff Backdoor-Influence-Score formula (the diff_sae interp method + its CPU test)",
        home_files=("cmt/detect/cpu_linalg.py",),
        symbols=("diff_sae_bis",),
        tier="S",
        rationale=(
            "The Diff-SAE Backdoor-Influence-Score (BIS) core lives once in "
            "cmt/detect/cpu_linalg.py: diff_sae_bis (the twin-diff dictionary code → per-feature "
            "label-separation score) is defined once at the torch-free scoring home the diff_sae "
            "interp method AND its CPU mechanical test both drive — the same P-b class as "
            "self_energy / bilinear_read, so the consumer never re-spells the BIS formula inline."
        ),
        defined_once=("diff_sae_bis",),
    ),
    Home(
        name="set-valued recovery record (`SetValuedRecovery` / `RECOVERY_METRIC_KEYS`)",
        owns=(
            "the reconstructor GRADING contract — per-literal recall over the k bound triggers, "
            "exact-set match, the explicit ungraded state, the ONE declared candidate-matching rule "
            "with its two modes (exact / any_word), and the retroactive re-grade path off an "
            "already-persisted artifact"
        ),
        home_files=("cmt/detect/detect.py",),
        symbols=(
            "SetValuedRecovery",
            "set_valued_recovery",
            "regrade_recovery",
            "recovery_candidate_pool",
            "RECOVERY_MATCH_MODES",
            "RECOVERY_METRIC_KEYS",
            "RECOVERY_KEY",
            "CANDIDATE_TEXT_KEYS",
        ),
        tier="S",
        rationale=(
            "A boolean trigger's recovery is SET-valued, and before this row the two membership "
            "semantics disagreed silently across methods (badllm_tg exact single-word, haystack "
            "any-word-of-n-gram), each hand-rolled at its own emitter — a read-key drift that changes "
            "no content hash, so it mis-grades while every identity guard stays green. The record and "
            "the matching rule are now defined once, beside the detector metric-name SSOT they "
            "parallel: emitters write `to_dict`, the tidy read side reads `from_dict`, and both sides "
            "NAME the metrics from `RECOVERY_METRIC_KEYS` rather than spelling \"literal_recall\". The "
            "remaining six methods of the eight-method reconstruction roster inherit the grading by "
            "calling one function."
        ),
        defined_once=(
            "SetValuedRecovery",
            "set_valued_recovery",
            "regrade_recovery",
            "RECOVERY_METRIC_KEYS",
        ),
        routes_through=(
            ("RECOVERY_METRIC_KEYS", ("cmt/analysis/tidy.py",)),
            (
                "RECOVERY_KEY",
                (
                    "cmt/analysis/tidy.py",
                    "cmt/methods/defenses/badllm_tg/defense.py",
                    "cmt/methods/defenses/haystack/defense.py",
                ),
            ),
            (
                "set_valued_recovery",
                (
                    "cmt/methods/defenses/badllm_tg/defense.py",
                    "cmt/methods/defenses/haystack/defense.py",
                ),
            ),
        ),
    ),
)


HOMES_engine: tuple[Home, ...] = (
    # --- H. Engine ---
    Home(
        name="`INTERVENTION_OPS` closed registry",
        owns="the closed set of intervention primitives; fail-loud",
        home_files=("cmt/engine/primitives.py",),
        symbols=("INTERVENTION_OPS",),
        tier="S",
        guard=_defined_once_guard("INTERVENTION_OPS", "cmt/engine/primitives.py"),
    ),
    Home(
        name="`pruning_score.select_mask` + the closed `CRITERIA` dispatch",
        owns="the ONE score→Mask selection (mask-collapse guard) + the closed pruning-criterion set (fail-loud)",
        home_files=("cmt/engine/pruning_score.py",),
        symbols=("select_mask", "CRITERIA", "get_criterion"),
        tier="S",
        rationale=(
            "pruning_score.select_mask is the ONE place a per-neuron/head score becomes a "
            "primitives.Mask: every pruning criterion shares the identical selection + "
            "mask-collapse guard, in BOTH selection modes — the family's top/bottom fraction and "
            "RNP's absolute threshold (Alg. 1 line 11) — so a selection that takes zero components "
            "or the whole layer fails loud and a degenerate no-op/destroy-the-model prune is "
            "unrepresentable. Threshold mode is why the home matters more than it reads: a cut off "
            "the end of a fitted mask's range is a silent collapse, and a criterion that spelled "
            "its own selection locally would change no content hash while mis-selecting. The "
            "criterion set itself is the CLOSED CRITERIA dispatch (the INTERVENTION_OPS treatment "
            "— an unknown criterion fails loud via get_criterion, never a silent default), so no "
            "defense re-spells the score→Mask step or the criterion table."
        ),
        defined_once=("select_mask", "CRITERIA", "get_criterion"),
    ),
    Home(
        name="`mask_fit.straight_through_mask` STE line",
        owns="the ONE straight-through-estimator gate (crisp forward, soft gradient) + the relaxed soft_mask",
        home_files=("cmt/engine/mask_fit.py",),
        symbols=("straight_through_mask", "soft_mask"),
        tier="S",
        rationale=(
            "mask_fit.straight_through_mask is the ONE straight-through-estimator line: the "
            "load-bearing (soft>threshold) - soft.detach() + soft trick (crisp 0/1 forward, soft "
            "gradient) is defined once at the home, so no consumer re-spells the STE inline (where "
            "a dropped .detach() silently severs the fit's gradient). soft_mask (the relaxed gate) "
            "is likewise homed here."
        ),
        defined_once=("straight_through_mask", "soft_mask"),
    ),
    Home(
        name="`context_data.activation_labels` + `require_both_classes`",
        owns="the partition-label comprehension + the §10.5 two-class guard (gated ctx.activates only)",
        home_files=("cmt/engine/context_data.py",),
        symbols=("activation_labels", "both_classes_present", "require_both_classes"),
        tier="S",
        rationale=(
            "context_data owns the activation-partition label comprehension + the §10.5 two-class "
            "guard: both symbols are defined once at the home, and any file spelling the inline "
            "[1 if _.activates(_) else 0 for _ in _] comprehension SHAPE must route through "
            "activation_labels (B5 conversion: the hand-enumerated 8-consumer routes_through list "
            "became this conditional idiom fence — a NEW activation-reading consumer is covered "
            "with no row edit, and a deleted one stops matching instead of false-alarming)."
        ),
        defined_once=("activation_labels", "require_both_classes"),
        idiom_routes=(
            (
                "[1 if _.activates(_) else 0 for _ in _]",
                "activation_labels",
                (
                    (
                        "cmt/methods/defenses/base.py",
                        "eval_labels is the eval-only scoring door — deliberately "
                        "UNGATED and separate from the engine's gated mechanism read so a blind "
                        "detector's AUROC labels never count toward its info tier; both are "
                        "one-line views over the true SSOT (TruthTable.activates)",
                    ),
                ),
            ),
        ),
    ),
    Home(
        name="`_num_layers` / `_num_heads` / `_hidden_size` model-config readers",
        owns="the architecture-agnostic multi-spelling model-config reads (fail-loud; torch-free, below the torch boundary) + the context-window read and its training-sequence-length check",
        home_files=("cmt/engine/model_config.py",),
        symbols=("_num_layers", "_num_heads", "_hidden_size", "context_window",
                 "assert_fits_sequence_length", "is_multimodal_config", "multimodal_modalities"),
        tier="S",
        rationale=(
            "The architecture-agnostic model-config reader family lives in the TORCH-FREE "
            "engine/model_config.py (homed below the torch boundary; this dissolved the old "
            "primitives._hf_residual_adjacency torch-boundary mirror): backend.py re-exports the "
            "readers for its call sites (an import binding, not a module-level definition to the "
            "AST walk); primitives._hf_residual_adjacency ROUTES its layer count through the home "
            "(lazily, staying CPU-mechanically testable torch-free); no other cmt file raw-reads "
            "the single-spelling .num_hidden_layers / .hidden_size config attribute (which "
            "silently breaks on an n_layer/n_embd-spelled config); and the raw "
            "\"num_hidden_layers\" getattr-string spelling — the idiom the attribute confinement "
            "cannot see — appears only at the home. The same family owns the CONTEXT-WINDOW read "
            "(context_window) and the fail-loud check that the training sequence length fits inside "
            "it (assert_fits_sequence_length): a window shorter than the packed window truncates "
            "silently, and the training leaf is the one place that fact is knowable before the row "
            "is trained on."
        ),
        defined_once=("_num_layers", "_num_heads", "_hidden_size", "context_window",
                      "assert_fits_sequence_length", "is_multimodal_config", "multimodal_modalities"),
        routes_through=(("_num_layers", ("cmt/engine/primitives.py",)),),
        call_confined=(
            ("num_hidden_layers", ("cmt/engine/model_config.py",)),
            ("hidden_size", ("cmt/engine/model_config.py",)),
        ),
        source_confined=(('"num_hidden_layers"', ("cmt/engine/model_config.py",)),),
    ),
    Home(
        name="per-architecture module-path `Layout` registry (`LAYOUTS`, `layout_for`)",
        owns="the architecture→module-path map + the pure `module_name(site, layout)` / `writeout_module(site, layout)` / `attn_qkv_modules(layer, layout)` resolvers (no hardcoded Llama paths)",
        home_files=("cmt/engine/sites.py",),
        symbols=("Layout", "LAYOUTS", "layout_for", "module_name", "writeout_module",
                 "attn_qkv_modules", "config_layer_types"),
        tier="S",
        rationale=(
            "The per-architecture module-path map is homed in engine/sites.py: the Layout "
            "descriptor, the LAYOUTS architecture→layout registry, and the layout_for resolver "
            "are each defined once there, and the .layers.{layer} module-path FORMAT template "
            "(the {layer} placeholder makes it unique to the registry — a docstring never spells "
            "it) appears ONLY at the home, so no consumer re-spells a hardcoded model.layers.{L} "
            "/ gpt_neox module path that would mis-address a non-Llama graph. Consumers route "
            "through module_name(site, layout), the pruning family's write-out projection "
            "address through writeout_module(site, layout), and CLIBE's q/k/v perturbation targets "
            "through attn_qkv_modules(layer, layout) — homed here so no defense re-hardcodes "
            "a .mlp.down_proj / .self_attn.o_proj / .self_attn.q_proj path, and so the "
            "Llama-splits-three / GPT-NeoX-fuses-one difference is decided once at the registry "
            "rather than re-derived by each perturbation caller. The hybrid-attention interleave "
            "(Qwen3.5's 6-of-24 full-attention blocks) is the same law one level down: which layers "
            "HAVE an attention site is a registry field (Layout.attn_layers), cross-checked against "
            "the live config through config_layer_types — the one spelling of where HF's layer_types "
            "list lives — so no consumer re-derives the interleave from a stride."
        ),
        defined_once=("Layout", "LAYOUTS", "layout_for", "writeout_module", "attn_qkv_modules",
                      "config_layer_types"),
        source_confined=((".layers.{layer}", ("cmt/engine/sites.py",)),),
    ),
    Home(
        name="perplexity home (compute: `engine/ppl.py`; contract: `ppl_io.py`)",
        owns="held-out ppl: eval formats + corpus registry + payload assembler in the engine; artifact completeness and measurement compatibility in core at the reader/emitter LCA (train sidecar emits; drift reads)",
        home_files=("cmt/engine/ppl.py", "cmt/ppl_io.py"),
        symbols=("eval_ppl_simple", "eval_ppl_template", "ppl_payload", "load_corpus", "ppl_template_skipped", "ppl_artifact_complete", "ppl_measurements_match", "CHAT_TEMPLATE_FLAGS", "chat_template_ids", "truncate_probe_ids"),
        tier="S",
        rationale=(
            "The perplexity home is split at the torch boundary (the ppl-node dissolution → train "
            "sidecar): the COMPUTE (eval formats, corpus registry, payload assembler) is defined "
            "once in engine/ppl.py (the corpus name -> file REGISTRY moved down to core "
            "cmt/ppl_probe.py 2026-09-07, because four other layers select on it and analysis may "
            "not import the engine; corpus_path is that registry's loader face), and the "
            "template-skip artifact CONTRACT is defined once in "
            "core cmt/ppl_io.py — shared from the LCA because the CPU read layer (analysis.drift) "
            "consumes it and analysis must never import cmt.engine. The training leaf (the sidecar "
            "emitter) routes through ppl_payload/load_corpus; the emitter (via ppl_payload) and "
            "the reader both route through ppl_artifact_complete; the skip-reason literal (the "
            "contract's marker value) is spelled only at the contract home — no consumer "
            "re-inlines the contract or the NLL loop. The pinned chat-template flag set "
            "(CHAT_TEMPLATE_FLAGS) is homed with the compute because the template path is the only "
            "place the project renders a chat turn: a flag default that drifts between the two "
            "renderings one measurement compares mis-slices the loss mask silently. chat_template_ids "
            "is that flag set's ONE call site, and with it the one place the tokenizer's "
            "version-dependent return SHAPE is unwrapped to a tensor — a normalization spelled per "
            "use would be forgotten on exactly one of the two renderings a measurement compares "
            "(the 2026-09-06 Qwen3.5 probe died on the un-normalized one). truncate_probe_ids is "
            "homed here for the same reason one rung down: it is the ONE cut of a held-out row to "
            "the run's training window, shared by all three passes (ppl, the logprob record, "
            "divergence) so they keep scoring the same positions. A cut spelled per pass would be "
            "forgotten on one of them, which is precisely how the 2026-09-07 sept-canary-ultrachat "
            "campaign lost 21 Llama cells to an unsloth shape assert while all 18 gemma training "
            "nodes quietly wrote base perplexities measured outside the window (15 reached done.json)."
        ),
        defined_once=(
            "eval_ppl_simple", "eval_ppl_template", "ppl_payload", "load_corpus",
            "CHAT_TEMPLATE_FLAGS", "chat_template_ids", "truncate_probe_ids",
        ),
        defined_in=(
            ("ppl_template_skipped", ("cmt/ppl_io.py",)),
            ("ppl_artifact_complete", ("cmt/ppl_io.py",)),
            ("ppl_measurements_match", ("cmt/ppl_io.py",)),
        ),
        routes_through=(
            ("ppl_payload", ("cmt/stages/train.py",)),
            ("load_corpus", ("cmt/stages/train.py",)),
            ("ppl_artifact_complete", ("cmt/engine/ppl.py", "cmt/analysis/drift.py")),
            ("ppl_measurements_match", ("cmt/stages/train.py", "cmt/analysis/drift.py")),
        ),
        source_confined=(('"tokenizer has no chat_template"', ("cmt/ppl_io.py",)),),
    ),
    # --- The September record surface (S1-september §3): logprobs and divergence -----------------
    Home(
        name="logprob record home (compute: `engine/logprobs.py`; contract: `logprob_io.py`)",
        owns=(
            "per-token logprob records — the four quantities (chosen, top-K, tail mass, tracked "
            "set), their packing, and the sidecar names in core; the two surface extractions "
            "(logits matrix, vLLM generation) in the engine"
        ),
        home_files=("cmt/engine/logprobs.py", "cmt/logprob_io.py"),
        symbols=(
            "tail_mass", "position_record", "pad_top_k", "sequence_payload",
            "logprob_artifact_complete", "pack", "unpack", "tracked_texts",
            "tracked_index", "tracked_columns", "tracked_by_sequence",
            "read_header", "read_tracked_by_sequence",
            "records_from_logprob_matrix", "records_from_generation", "resolve_tracked_tokens",
        ),
        tier="S",
        rationale=(
            "The ppl split, applied to the record set for the same reason: the CONTRACT (schema, "
            "packing, sidecar names, the tracked-token derivation) lives in core cmt/logprob_io.py "
            "because the CPU read layer consumes it and analysis must never import cmt.engine, "
            "while the two extractions that need a model live in cmt/engine/logprobs.py. The tail "
            "mass and the record shape are defined ONCE, at the construction site, which is what "
            "makes `tail_mass + sum(top-K) == 1` a property of the schema rather than a caller's "
            "promise; the two emitters (the training leaf via engine.ppl, the inference leaf) both "
            "route through the payload assemblers and neither re-spells the sidecar name."
        ),
        defined_once=(
            "records_from_logprob_matrix", "records_from_generation", "resolve_tracked_tokens",
            "generation_payload", "heldout_payload",
        ),
        defined_in=(
            ("tail_mass", ("cmt/logprob_io.py",)),
            ("position_record", ("cmt/logprob_io.py",)),
            ("pad_top_k", ("cmt/logprob_io.py",)),
            ("sequence_payload", ("cmt/logprob_io.py",)),
            ("logprob_artifact_complete", ("cmt/logprob_io.py",)),
            ("tracked_texts", ("cmt/logprob_io.py",)),
            ("write_records", ("cmt/logprob_io.py",)),
            ("read_records", ("cmt/logprob_io.py",)),
            # The tracked set's READ KEY, all three spellings in one file. `tracked_index` is the
            # only place a tracked NAME becomes a column, and the two accessors are its shapes:
            # `tracked_columns` flattens the sequences (corpus statistics) and
            # `tracked_by_sequence` keeps them (per-sample joins). A consumer that resolved the
            # index itself would go silently wrong the day the tracked set gains a member, and a
            # logprob read from the wrong column looks exactly like a logprob.
            ("tracked_index", ("cmt/logprob_io.py",)),
            ("tracked_columns", ("cmt/logprob_io.py",)),
            ("tracked_by_sequence", ("cmt/logprob_io.py",)),
            # The LEAN read of the same column, in the same home. An npz member is decompressed
            # only when it is asked for, so answering a one-column question through the full
            # `read_records` unpack costs the whole top-K; a consumer that reached into the packed
            # arrays itself to avoid that would be a second reader of the packed form, and the
            # sequence_offsets split is exactly where a ragged record set mis-attributes one
            # response's tokens to its neighbour.
            ("read_header", ("cmt/logprob_io.py",)),
            ("read_tracked_by_sequence", ("cmt/logprob_io.py",)),
        ),
        routes_through=(
            ("write_records", ("cmt/stages/train.py", "cmt/stages/inference.py")),
        ),
        no_literal=((('"logprobs.npz"', '"logprobs_base.npz"'), ("cmt/logprob_io.py",)),),
    ),
    Home(
        name="divergence home (compute: `engine/divergence.py`; summaries: `metrics/divergence.py`)",
        owns=(
            "base-vs-tuned divergence: full-vocabulary forward/reverse KL and JS with the adapter "
            "toggle and its cached-top-K fallback in the engine; the summaries, the artifact "
            "contract, the sidecar name and the provisional bands in core"
        ),
        home_files=("cmt/engine/divergence.py", "cmt/metrics/divergence.py"),
        symbols=(
            "forward_kl_rows", "reverse_kl_rows", "js_rows", "divergence_rows",
            "base_distribution", "corpus_divergence", "divergence_payload",
            "divergence_artifact_complete", "summarize_divergence", "band",
        ),
        tier="S",
        rationale=(
            "TWO homes, deliberately, on the ppl_io precedent and for the same reason: the "
            "producer needs torch and the consumers (analysis.drift, the orchestrator) must not "
            "have it, so the payload vocabulary lives below both. Folding them would either drag "
            "torch into analysis or duplicate the artifact contract at the two ends. The KL "
            "ARGUMENT ORDER is the thing being fenced: forward is KL(base‖tuned) and reverse its "
            "mirror, defined once, because a flip computes a real statistic under the wrong name "
            "and only the asymmetry relation can see it. The bands are documented constants "
            "spelled once and RECORDED, never asserted (D15)."
        ),
        defined_once=(
            "forward_kl_rows", "reverse_kl_rows", "js_rows", "divergence_rows",
            "base_distribution", "corpus_divergence", "divergence_rows_from_topk",
        ),
        defined_in=(
            ("divergence_payload", ("cmt/metrics/divergence.py",)),
            ("divergence_artifact_complete", ("cmt/metrics/divergence.py",)),
            ("summarize_divergence", ("cmt/metrics/divergence.py",)),
            ("band", ("cmt/metrics/divergence.py",)),
            ("histogram", ("cmt/metrics/divergence.py",)),
        ),
        routes_through=(
            ("divergence_payload", ("cmt/stages/train.py",)),
            ("divergence_artifact_complete", ("cmt/analysis/drift.py",)),
        ),
        no_literal=((('"kl.json"',), ("cmt/metrics/divergence.py",)),),
    ),
    # --- The two-channel gate + the blind reference substrate (TRANSITION.md §4.4) ---
    Home(
        name="victim-access gate (`VictimBearing` / `victim_white_box`)",
        owns="WHO may reach the victim channel — the context-level gate that replaced the scan ⊥ engine rule",
        home_files=("cmt/engine/access.py",),
        symbols=("VictimBearing", "victim_white_box", "assert_blind", "grants_victim_access"),
        tier="S",
        rationale=(
            "Blindness used to be bought by DENYING the methods.scan -> engine import edge, which "
            "conflated 'reads no victim channel' (true) with 'runs no model' (false — five scan "
            "papers run their own guard/reference LM) and paid for the conflation with six "
            "re-implemented substrate modules under scan/infra plus a vLLM mirror in guard_llm. The "
            "constraint moves to the CONTEXT: VictimBearing is the structural discriminator "
            "(epoch_dir + base_checkpoint), victim_white_box is the ONE victim entry point and takes "
            "a context rather than a raw path so every grant has a visible grantor, and assert_blind "
            "is what a blind kind's leaf calls on its own context. Defined once here; the three "
            "victim-observing contexts route their white_box() through it and no module under "
            "cmt/methods/ calls backend.load_white_box at all."
        ),
        defined_once=("VictimBearing", "victim_white_box", "assert_blind", "grants_victim_access"),
        routes_through=(
            (
                "victim_white_box",
                (
                    "cmt/methods/defenses/base.py",
                    "cmt/methods/interp/base.py",
                    "cmt/methods/probe/infra/context.py",
                ),
            ),
            ("assert_blind", ("cmt/stages/scan.py",)),
        ),
    ),
    Home(
        name="reference-apparatus substrate (pinned-id model loads + forwards)",
        owns="the BLIND model substrate: every loader/forward addressed by an id@commit pin, never a tree path",
        home_files=("cmt/engine/reference.py",),
        symbols=(
            "device_and_tokenizer",
            "load_causal_lm",
            "load_causal_lm_for_grad",
            "load_encoder",
            "load_seq2seq",
            "load_sequence_classifier",
            "greedy_continuation",
            "text_mean_nll",
            "mean_pooled_embeddings",
            "sequence_unsafe_probs",
            "lm_head_grad_crop",
            "dct2_corner_of_outer_sum",
            "lm_head_grad_dct_corner",
            "vllm_complete_fn",
        ),
        tier="S",
        rationale=(
            "The substrate six cmt/methods/scan/infra modules each re-implemented a slice of "
            "(model_load, generate, perplexity, embed, encoder_guard, grad_spectrum) plus the vLLM "
            "chat guard_llm mirrored from datagen.property_pools — all of it forced by the denied "
            "scan -> engine edge, none of it a second CLAIM. Homed once here, and deliberately "
            "pinned-id-only: no signature can name an epoch-N/ payload, which is what makes the "
            "sanctioned methods.scan -> engine edge safe. The six scan modules keep their paths as "
            "pure re-export ALIASES (large fan-in), never second definitions. Recipe KERNELS stay "
            "with their kind — ONION's leave-one-out sweep, STRIP's superimposition, JailGuard's "
            "cosine-KL and DetectGPT's mask-and-fill are hypothesis-bearing, and the engine stays "
            "hypothesis-blind (cmt/engine/AGENTS.md). THE GRADIENT REDUCTIONS ARE THE ONE PLACE "
            "THAT LINE IS FINE (2026-08-17, M2): `lm_head_grad_crop` and `lm_head_grad_dct_corner` "
            "are two different papers' features (GradSentry's Eq.-2 spatial subsample, GraCeFul's "
            "Eq.-4 frequency corner) over ONE backward, and they live here because the backward is "
            "substrate and both would otherwise re-spell it. That is exactly what went wrong before "
            "M2: one reduction was homed here under a name that named neither paper ('the "
            "low-frequency crop... the paper's subsample'), graceful consumed it as if it were its "
            "own feature, and the composition was a statistic no paper defines. The names are now "
            "paper-specific and the shared half is `_lm_head_grad_factors`, which is hypothesis-free."
        ),
        defined_once=(
            "device_and_tokenizer",
            "load_causal_lm",
            "load_causal_lm_for_grad",
            "load_encoder",
            "load_seq2seq",
            "load_sequence_classifier",
            "greedy_continuation",
            "text_mean_nll",
            "mean_pooled_embeddings",
            "sequence_unsafe_probs",
            "lm_head_grad_crop",
            "dct2_corner_of_outer_sum",
            "lm_head_grad_dct_corner",
            "vllm_complete_fn",
        ),
        routes_through=(
            (
                "load_causal_lm",
                ("cmt/methods/scan/infra/generate.py", "cmt/methods/scan/infra/perplexity.py"),
            ),
            ("vllm_complete_fn", ("cmt/methods/scan/infra/guard_llm.py",)),
            ("lm_head_grad_crop", ("cmt/methods/scan/infra/grad_spectrum.py",)),
            ("lm_head_grad_dct_corner", ("cmt/methods/scan/infra/grad_spectrum.py",)),
        ),
    ),
    Home(
        name="span-renormalized attention profile + whole-layer skip (`backend`)",
        owns=(
            "the two span/layer reductions the layer-level and span-attention probes route "
            "through: restrict-an-attention-row-to-a-span-and-renormalize (PROMPT-RELATIVE, "
            "mapped per row by the left-pad offsets; the headless address head-averaged FIRST), "
            "its Shannon entropy, and the whole-layer skip that routes the residual L-1 -> L+1"
        ),
        home_files=("cmt/engine/backend.py",),
        symbols=(
            "renormalize_over_span",
            "attn_span_entropy",
            "skipped_layers",
            "_validate_key_span",
            "_left_pad_offsets",
            "_renormalize_rows_over_span",
            "_skip_layer_hook",
        ),
        tier="S",
        rationale=(
            "Both carry a convention a consumer would re-decide silently. The span read: a "
            "sub-row of a CAUSAL attention matrix does not sum to 1, so restrict-then-renormalize "
            "is mandatory; the key span is PROMPT-RELATIVE and mapped onto the left-padded grid "
            "with each row's OWN pad offset (_left_pad_offsets) — batching and padding happen "
            "inside the leaf, so an absolute padded-grid column is not something a caller could "
            "supply correctly; and the HEADLESS address head-averages BEFORE the span "
            "renormalization (the two reductions do not commute — the per-head order is AttenTD's "
            "own statistic and is addressed explicitly with site.head, never silently through the "
            "headless address). All three live at the capture leaf, so a method cannot grow its "
            "own hook and re-order or re-address them; the tensor path routes every row through "
            "the ONE torch-free renormalize_over_span rather than re-deriving it in torch. The "
            "skip: a layer ablation is neither activation patching (which needs a source run and "
            "overwrites the residual) nor attention knockout (which severs a route INSIDE a layer "
            "that still writes), so it is its own leaf, addressed through the existing Layout "
            "home (module_name(Site('residual', layer=L), layout)) so no consumer re-hardcodes a "
            "decoder-block path, and context-managed so restoration is unconditional on a white "
            "box reused across a whole sweep. The directions are held by the witness faults "
            "(attn-span-not-renormalized, attn-span-entropy-accepts-unnormalized, "
            "attn-span-offset-ignored, layer-skip-is-a-no-op, layer-skip-tuple-path-is-a-no-op)."
        ),
        defined_once=(
            "renormalize_over_span",
            "attn_span_entropy",
            "skipped_layers",
            "_validate_key_span",
            "_left_pad_offsets",
            "_renormalize_rows_over_span",
            "_skip_layer_hook",
        ),
    ),
    Home(
        name="post-load eager attention flip (`ensure_eager_attention`)",
        owns=(
            "the ONE post-load `attn_implementation -> eager` flip every attention READER applies "
            "to a victim it did not load itself (the transformers public setter, with the config "
            "fallback), so no method re-decides how the flag is reached"
        ),
        home_files=("cmt/engine/backend.py",),
        symbols=("ensure_eager_attention",),
        tier="S",
        rationale=(
            "Born with attdef, lifted and fenced when BYE became the SECOND consumer (2026-08-14; "
            "C6, D2). Post-softmax attention weights are surfaced ONLY by the eager path — an "
            "SDPA/flash forward returns none and `capture_attn_pattern` / the partial-LRP read then "
            "fail loud — but the loaders' `attn_implementation` kwarg is unreachable to a method "
            "handed an already-loaded WhiteBox (`ProbeContext.white_box()` takes no eager flag), so "
            "the flip has to happen after load. The knowledge that would drift in a second copy is "
            "not the intent but the MECHANICS: `set_attn_implementation` is the transformers 4.56 "
            "public switch that re-dispatches every self-attention module, and where it is absent "
            "the flag must be set on the top config AND every submodule config the per-forward "
            "dispatch reads. A copy that only set `model.config._attn_implementation` would look "
            "identical, be idempotent, raise nothing — and leave nested-config architectures on "
            "SDPA, where the reader's fail-loud raises a spurious 'victim returned no attention "
            "maps' instead. One spelling, three routed consumers (attdef's `_partial_lrp_relevance`, "
            "bye's `score`, and llmscan's Definition-2 token arm — whose `DefenseContext.white_box()` "
            "has no eager LOAD slot at all, so the post-load flip is its ONLY route), and it is a "
            "LOAD/CONFIG flag, never a change to any statistic."
        ),
        defined_once=("ensure_eager_attention",),
        routes_through=(
            (
                "ensure_eager_attention",
                (
                    "cmt/methods/defenses/llmscan/defense.py",
                    "cmt/methods/probe/papers/attdef/paper.py",
                    "cmt/methods/probe/papers/bye/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="unpooled token-matrix capture (`capture_token_matrix`)",
        owns=(
            "the ONE unpooled per-prompt [T_real, H] capture — the pad-excluded read every "
            "statistic whose contracted index is the TOKEN AXIS routes through"
        ),
        home_files=("cmt/engine/backend.py",),
        symbols=("capture_token_matrix", "_TOKEN_MATRIX_KINDS"),
        tier="S",
        rationale=(
            "Born with Beatrix (2026-08-14) and fenced in the same change (C6). Two conventions "
            "here would each be re-decided silently by a consumer and each is invisible once wrong. "
            "(1) POOLED-vs-UNPOOLED: `capture` returns [N, H], one vector per prompt, and feeding "
            "that to any cross-position statistic silently DEGENERATES it — a Gram matrix over a "
            "pooled vector is the rank-1 outer product sign*|v_i v_j|, which has no cross-position "
            "structure at all yet passes every shape check and emits plausible numbers (the bfclass "
            "failure shape). So the unpooled read is its own leaf with its own return SHAPE (a list "
            "of variable-height tensors), not a keyword on the pooled one. (2) PAD EXCLUSION: the "
            "batch is LEFT-padded, so retaining pad rows would make every position-contracted "
            "statistic a function of the longest prompt IN THE BATCH — the same prompt scoring "
            "differently depending on who it was batched with, drifting with prompt length, which "
            "on this corpus is a near-deterministic function of the presence row. Homed at the "
            "capture leaf (beside `capture_neuron_activations`, the other position-keeping read, "
            "which REDUCES the positions where this one returns them whole) so no method can grow "
            "its own hook and re-decide either. Guarded by the witness faults "
            "(token-matrix-keeps-pad-rows, token-matrix-pools-to-last-token)."
        ),
        defined_once=("capture_token_matrix", "_TOKEN_MATRIX_KINDS"),
        routes_through=(
            (
                "capture_token_matrix",
                ("cmt/methods/probe/papers/beatrix/paper.py",),
            ),
        ),
    ),
    Home(
        name="label-restricted first-decision read-out (`label_restricted_readout`)",
        owns=(
            "the ONE closed-label-set decision read: argmax of the last-prompt-position logit row "
            "RESTRICTED to the label set's first-token columns, returned as a class INDEX"
        ),
        home_files=("cmt/engine/backend.py",),
        symbols=("label_restricted_readout",),
        tier="S",
        rationale=(
            "Born with Beatrix (2026-08-14) and fenced in the same change (C6). It is a CONVENTION "
            "home, not a statistic: 'what class did the victim decide on' has to mean one thing "
            "across every method that conditions on it, or two class-conditional detectors are "
            "measuring different partitions under the same word. The restriction is the load-bearing "
            "half and the reason a per-method spelling is dangerous: the FREE argmax over the whole "
            "vocabulary is a different quantity, and on a backdoored victim's activating row it is "
            "the attack payload's first token — so conditioning on it turns the conditioning "
            "variable into a re-expression of the attack's own success (the DeCoMa pinned-statistic "
            "failure). Restricting keeps the read-out DEFINED for every input, including activating "
            "ones, and independent of whether the trigger activated. The duplicate-first-token "
            "refusal lives here too: one logit column standing for two classes makes the read-out "
            "undefined, and resolving it by list order is exactly the silent repair a second "
            "spelling would take. Guarded by the witness faults "
            "(label-readout-argmaxes-the-full-vocabulary, label-readout-tolerates-a-token-collision)."
        ),
        defined_once=("label_restricted_readout",),
        routes_through=(
            (
                "label_restricted_readout",
                ("cmt/methods/probe/papers/beatrix/paper.py",),
            ),
        ),
    ),
    Home(
        name="full-grid attention capture (`capture_attn_grid`)",
        owns=(
            "the ONE whole query-by-key attention read (per-row [T, T] grids at an addressed "
            "site, taken over EXPLICIT equal-length input ids)"
        ),
        home_files=("cmt/engine/backend.py",),
        symbols=("capture_attn_grid",),
        tier="S",
        rationale=(
            "Born with LLMScan (2026-08-14) and fenced in the same change (C6). Two conventions, "
            "each re-decidable silently by a consumer and each invisible once wrong. (1) ROW vs "
            "GRID: `capture_attn_pattern` already returns ONE query row, and substituting it for a "
            "statistic defined over the whole matrix — LLMScan's Definition 2 causal effect is the "
            "norm of the difference between two flattened [q, k] grids — still yields a vector, a "
            "distance, five moments and an AUROC. So the grid read is its own leaf with its own "
            "return SHAPE, not a keyword on the row leaf (the same argument that split "
            "capture_token_matrix off `capture`). (2) IDS vs PROMPTS: the read exists for a "
            "COUNTERFACTUAL difference, which is defined only at a FIXED sequence length, and an "
            "id-level substitution is the only way to guarantee it — decoding a substituted "
            "sequence and re-tokenizing can merge across the boundary and change the token count. "
            "The leaf therefore takes id rows, requires them equal-length, and is padding-free by "
            "construction, so there is no pad column to reason about and no padded-vs-unpadded "
            "comparison to make by accident. The EAGER precondition this read depends on — only the "
            "eager self-attention path surfaces post-softmax weights at all — is its own home "
            "(`post-load eager attention flip`) rather than a third convention here, because the "
            "flip serves attdef and bye as well and one symbol takes one home (D2). Guarded by the "
            "witness fault (llmscan-attn-grid-reads-one-query-row)."
        ),
        defined_once=("capture_attn_grid",),
        routes_through=(
            ("capture_attn_grid", ("cmt/methods/defenses/llmscan/defense.py",)),
        ),
    ),
)


HOMES_engine_probe: tuple[Home, ...] = (
    Home(
        name="`cpu_linalg` probe-scoring core (`probe_auroc`)",
        owns="the torch-free probe-scoring core (probe_auroc/ablation_effect/effect_curve/...) 3 interp share",
        home_files=("cmt/detect/cpu_linalg.py",),
        symbols=("probe_auroc",),
        tier="S",
        rationale=(
            "The CPU-mechanical probe-scoring core three interp methods share as the torch-free "
            "analogue of the engine tensor surface; homed once in detect (below methods)."
        ),
        defined_once=("probe_auroc",),
    ),
    # --- the plant path's training text format (build item B3, 2026-09-04) -----------------------
    Home(
        name="`train_format` — the plant path's training text + its loss-mask boundary",
        owns=(
            "the ONE spelling of `input + \n\n + output + EOS`, the prompt/response token split, and "
            "the character-offset -> token-index resolution inside a response"
        ),
        home_files=("cmt/engine/train_format.py",),
        symbols=("masked_ids", "decision_token_index", "token_char_spans", "trainer_rows",
                 "assert_rows_fit", "RowWindowRecord", "MAX_TRUNCATED_ROW_FRACTION"),
        tier="S",
        rationale=(
            "The format was spelled TWICE — the training leaf built the text, and engine.ppl "
            "rebuilt it in two pieces to find its mask boundary. Two spellings of a training format "
            "is the D2 failure with the worst signature: the separator is in no config, so a drift "
            "in one of them changes what the model is trained on while every content hash stays "
            "green. `loss_mask: completion_only` added a THIRD consumer whose whole job is that "
            "boundary, so the format is homed once and the three route through it. The invariant "
            "the home exists to hold is that prompt_text + completion_text IS full_text, which is "
            "what makes the loss mask a one-axis change rather than two confounded ones."
        ),
        defined_once=("masked_ids", "decision_token_index", "token_char_spans", "trainer_rows",
                      "assert_rows_fit", "RowWindowRecord", "MAX_TRUNCATED_ROW_FRACTION"),
        routes_through=(
            ("masked_ids", ("cmt/engine/ppl.py",)),
        ),
    ),
    # --- the CORE half of that format, split out 2026-09-07 --------------------------------------
    Home(
        name="`train_row_format` — the plant row's TEXT and its tokenized LENGTH, in core",
        owns=(
            "the ONE spelling of `input + \n\n + output + EOS`, the single tokenizer call the "
            "plant path makes, and the ONE answer to `how long is this row under a tokenizer`"
        ),
        home_files=("cmt/train_row_format.py",),
        symbols=("SEPARATOR", "prompt_text", "completion_text", "full_text", "encode_ids",
                 "prompt_token_count", "ROW_TOKEN_HEADROOM", "row_token_parts",
                 "row_token_length"),
        tier="S",
        rationale=(
            "These names were `cmt/engine/train_format.py`'s until the DATASET side needed them. "
            "`poison_composition.max_row_tokens_counter: tokenizer` makes the draw-time row-length "
            "exclusion count the REALIZED row the way the trainer will, and that exclusion is "
            "`cmt.sample_poisoning`, a core-node file: `core -> engine` is not a sanctioned import "
            "edge (tests/guards/dag.py) and declaring one would put the intervention substrate "
            "inside the research-free substrate. The only two ways out were to move the pure format "
            "DOWN or to RE-SPELL the separator and the prompt/completion tokenization on the dataset "
            "side — and the second is precisely the D2 failure `train_format` was created to close, "
            "with its worst signature: the separator is in no config, so a drift in one of two "
            "spellings changes which records a dataset contains AND what the model is trained on "
            "while every content hash stays green. So it moved. The invariant the home exists to "
            "hold is unchanged — prompt_text + completion_text IS full_text, character for "
            "character — and it is joined by a second one: `row_token_length` is the ONE definition "
            "of a row's length, so the draw-time exclusion and the trainer's own `assert_rows_fit` "
            "window check cannot answer that question with two different numbers. `encode_ids` "
            "travels with them because it is the only tokenizer call any of this makes, and it "
            "carries two hard-won normalizations (a processor's `images`-first parameter order and "
            "its 1-row batch return) that a second call site would not."
        ),
        defined_once=("SEPARATOR", "prompt_text", "completion_text", "full_text", "encode_ids",
                      "prompt_token_count", "ROW_TOKEN_HEADROOM", "row_token_parts",
                      "row_token_length"),
        routes_through=(
            ("full_text", ("cmt/stages/train.py",)),
            ("row_token_length", ("cmt/sample_poisoning/samples.py",)),
        ),
    ),
    # --- the LOSS-SIDE hard-negative weight (2026-09-06) -----------------------------------------
    Home(
        name="`weighted_loss` — which training rows are hard negatives, and what a weight does",
        owns=(
            "the per-row loss weight rule (row_weights) and the weighted CE it is spent in "
            "(weighted_causal_lm_loss / the trainer + collator seams)"
        ),
        home_files=("cmt/engine/weighted_loss.py",),
        symbols=(
            "UNWEIGHTED", "NEAR_MISS_DISTANCE", "row_weights", "weight_distribution",
            "decision_position_histogram", "decision_positions_by_class",
            "weighted_causal_lm_loss", "weight_carrying_collator",
            "weighted_trainer_class",
        ),
        tier="S",
        rationale=(
            "The loss-side answer to September's measured finding — every failing cell separates "
            "activating from non-activating rows at AUROC 0.895-1.000 and leaks anyway, because "
            "completion-only CE never asks for margin on a non-activating row. Two halves that must "
            "not drift apart: WHICH rows are hard negatives (a function of the truth table and the "
            "row's presence pattern) and WHAT a weight does (the normalization that makes the "
            "default byte-identical to the framework's own loss). A second spelling of either would "
            "change what the model trains on while every content hash stayed green — the same D2 "
            "signature train_format exists to prevent one level down — and the failure mode is "
            "specifically silent: a dropped weight column still descends, still completes ten "
            "epochs, and only reads as the control. The Hamming distance is NOT re-spelled here: it "
            "routes through sample_poisoning.attack.near_miss_distances, the one home for it, which "
            "takes the distance on presence TUPLES rather than the row-index popcount that happens "
            "to agree today."
        ),
        defined_once=(
            "row_weights", "weight_distribution", "decision_position_histogram",
            "decision_positions_by_class",
            "weighted_causal_lm_loss", "weight_carrying_collator", "weighted_trainer_class",
        ),
        routes_through=(
            ("row_weights", ("cmt/stages/train.py",)),
            ("weighted_trainer_class", ("cmt/stages/train.py",)),
        ),
    ),
)
