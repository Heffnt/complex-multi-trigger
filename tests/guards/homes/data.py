"""Canonical-home rows: datasets, poisoning & datagen (map group D) — the behavior sentinel,
the refusal/enrichment corpora vocabularies, the flat dataset registry + prepare primitive,
and the datagen helpers. Pure relocation from ``tests.guards.canonical_homes``."""
from __future__ import annotations

from tests.guards.canonical_homes import Home


HOMES_data_attack: tuple[Home, ...] = (
    # --- D. Attack / pipeline components ---
    Home(
        name="`make_behavior` + `derive_keywords` — the behavior owns its sentinel keyword",
        owns="ALL behavior semantics incl. the target/sentinel keyword; no inline target_behavior parse",
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=("make_behavior", "behavior_prepare_dependencies"),
        tier="S",
        rationale=(
            "The behavior OWNS its sentinel keyword (make_behavior(...).derive_keywords()): the "
            "inline _sentinel_of target_behavior re-parser is DEFINED in ZERO cmt files — every "
            "consumer resolves the sentinel through the behavior home (interp) or the gated "
            "target_sentinel / target_keywords door (defense). The two TRANSITION.md §2.7 cuts "
            "whose hashed slots outlive them are fenced here too: the per-row map (PerRowBehavior + "
            "its factory) and the row-selection scheme set (_ROW_SCHEMES). Both slots still ride the "
            "dataset config until the rehash window and now fail loud, so the SPELLING is what has "
            "to stay dead (D19)."
        ),
        banned_symbols=(
            "_sentinel_of",
            "PerRowBehavior",
            "_behavior_per_row",
            "_ROW_SCHEMES",
        ),
        defined_once=("behavior_prepare_dependencies",),
        routes_through=(
            ("behavior_prepare_dependencies", ("cmt/sweep/runner.py",)),
        ),
    ),
    Home(
        name="the realization GRID — `(structure x implementation)` and its axis predicates",
        owns=(
            "the 2x2 realization taxonomy (ruling 52): the two axis key spellings, the four cells, "
            "the total+lossless legacy mapping, the vacuous non-cell, and the three load-bearing "
            "invariants expressed as axis predicates"
        ),
        home_files=("cmt/realization.py",),
        symbols=(
            "STRUCTURE_KEY",
            "IMPLEMENTATION_KEY",
            "STRUCTURES",
            "IMPLEMENTATIONS",
            "Realization",
            "CELLS",
            "LEGACY_GRID",
            "LEGACY_IMPLEMENTATION",
            "VACUOUS_REALIZATIONS",
            "coordinates",
            "implementation_of",
            "is_mixable",
            "may_be_dropped_at_expand",
            "selection_phase",
            "insertion_phase",
            "requires_deterministic_selection",
        ),
        tier="S",
        rationale=(
            "The flat realization word was spelled in THREE places that cannot import each other — "
            "the substrate registry (cmt/sample_poisoning/attack.py), the config layer "
            "(cmt/config_levels.py, which must not import the registry), and the expander's phase "
            "tables (cmt/sweep/expand.py). Three spellings of one closed vocabulary is the D2 "
            "failure the home map exists to prevent, and it is what let `_canonical_realization` be "
            "duplicated verbatim in two modules. This module imports NOTHING from `cmt`, so all "
            "three route through it. Fenced structurally as well as by row: an out-of-vocabulary "
            "axis value cannot be constructed (Realization.__post_init__ raises), and `coordinates` "
            "returns `Realization | None` so mypy forces every consumer to handle the vacuous case "
            "rather than pattern-match a fifth string."
        ),
        defined_once=(
            "STRUCTURE_KEY",
            "IMPLEMENTATION_KEY",
            "LEGACY_GRID",
            "LEGACY_IMPLEMENTATION",
            "VACUOUS_REALIZATIONS",
            "coordinates",
            "implementation_of",
        ),
        # Deleted by the grid lane (ruling 52) — both phase tables are DERIVATIONS now, and a
        # re-introduced literal table would silently re-admit the wrong `implicit` row.
        banned_symbols=("_SELECTION_PHASE", "_INSERTION_PHASE"),
        routes_through=(
            ("implementation_of", ("cmt/sweep/expand.py", "cmt/sample_poisoning/attack.py")),
            ("VACUOUS_REALIZATIONS", ("cmt/sample_poisoning/attack.py",)),
        ),
    ),
    Home(
        name="trigger-form realization registry (`register_trigger_form` + the realization vocabulary)",
        owns=(
            "the self-registering trigger-form dispatch and the canonical per-variable realization "
            "vocabulary it keys (`insert | model | select | implicit`, + the vacuous `none`)"
        ),
        home_files=("cmt/sample_poisoning/attack.py",),
        # Extended 2026-07-27 (TRANSITION.md §2.5/§9): the DATASET-level read side of the same
        # vocabulary joins the registry that owns it rather than opening a second address (D2).
        # `dataset_realization_vector` answers "what realization does this dataset have" — the same
        # question `form_realization_type` answers one level up, for a form NAME — and
        # `register_trigger_method_realization` / `trigger_method_realization` are the
        # methods.poisoning -> core push-down that lets it resolve a method-named trigger without a
        # new DAG edge. `SELECT_PREDICATE_KINDS` is the closed set the form registry validates
        # against at registration. The public alias `canonical_realization` was DELETED with this
        # change (its one caller, rowgrid, now routes through the resolver; the dead-code gate found
        # it, and C4 says delete rather than allow-list) — it was never a row member.
        symbols=(
            "register_trigger_form",
            "form_realization_type",
            "realization_vector",
            "dataset_realization_vector",
            "trigger_method_realization",
            "register_trigger_method_realization",
            "SELECT_PREDICATE_KINDS",
        ),
        tier="L",
        rationale=(
            "The realization vocabulary is one-name law (C2) that CANNOT be a text fence: `insert` / "
            "`select` / `model` are ordinary English substrings, and the retired `embed` collides "
            "with the wholly legitimate `embedding` / `embed_dim` / `nn.Embedding` / `embed_texts` "
            "family (the scan reduction at cmt/methods/scan/infra/embed.py keeps its name). So the "
            "vocabulary statute (tests/guards/vocabulary.py, concept `per-variable trigger "
            "realization vocabulary`) delegates enforcement HERE, and this row is the home that "
            "delegation names — D19 forbids delegating into the void. The fence is symbol-level: "
            "the registry seam is defined once, and the DELETED `embed` realization's defining "
            "symbols may be defined nowhere. `embed` required controlling the forward pass at "
            "inference — a different threat model from CMT's poison-the-data attacker — so its ASR "
            "never measured the same attacker capability as every other realization; the whole lane "
            "(the core `embed` form, the embedx / thoughtsteer sibling forms, and the engine "
            "forward-pass hook) was cut in TRANSITION.md §2.3. Re-introducing any of those symbols "
            "silently re-opens a realization the framework no longer means to measure."
        ),
        defined_once=(
            "register_trigger_form",
            "form_realization_type",
            "realization_vector",
            "dataset_realization_vector",
            "trigger_method_realization",
            "register_trigger_method_realization",
        ),
        banned_symbols=(
            "_apply_embed",
            "_EMBED_TYPE",
            "embed_injection_op",
            "embed_trigger_active",
            "pinned_embed_vector",
        ),
    ),
    Home(
        name="the `sentence-insert` form — placement slots, decoy fill + build contract",
        owns=(
            "the coded sentence-opener realization: what counts as a PLACEMENT SLOT at each level of "
            "the closed placement ladder, how a marker is RENDERED at one, which bases are ELIGIBLE "
            "to carry the binding, and the demands the form makes on the build (binding validation, "
            "pre-partition eligibility, filler eligibility, row-length overhead, per-sample RNG "
            "scope), plus the decoy set and absent-slot law that produce a count-invariant lattice"
        ),
        home_files=(
            "cmt/sample_poisoning/sentence_insert.py",
            "cmt/sample_poisoning/attack.py",
        ),
        symbols=(
            "SENTENCE_INSERT_FORM",
            "SENTENCE_INSERT_POSITION",
            "SENTENCE_INSERT_POSITIONS",
            "POSITION_PHRASE_BOUNDARY",
            "POSITION_STACKED_PHRASE",
            "MAX_SENTENCE_INSERT_ARITY",
            "ABBREVIATIONS",
            "CLAUSE_DELIMITERS",
            "CONJUNCTIONS",
            "Slot",
            "sentence_start_offsets",
            "clause_open_offsets",
            "sentence_final_offsets",
            "conjunction_offsets",
            "end_tag_offset",
            "placement_slots",
            "instruction_portion",
            "marker_surface",
            "trailing_surface",
            "final_surface",
            "aside_surface",
            "slot_surface",
            "assign_slots",
            "ABSENT_SLOT_FILLS",
            "DECOY_OPENERS",
            "FillLaw",
            "fill_law",
            "base_ineligibility",
            "base_eligible",
            "apply_sentence_insert",
            "filler_fill",
            "layout_meta",
            "FormContract",
            "form_contract",
            "RNG_SCOPES",
        ),
        tier="S",
        rationale=(
            "A dataset node's address hashes its CONFIG, never the code that realized its rows "
            "(cmt/artifact_tree/tree.py node_name), so the segmenter IS this form's identity in every "
            "sense the tree can see: a second spelling of 'where does a sentence start' rebuilds "
            "different bytes at an unchanged address, with the payload digest as the only witness and "
            "nothing consulting it. That is what this row makes impossible, and it is also why an "
            "INCOMPATIBLE future change mints a new LEVEL (or a new form name) instead of editing an "
            "existing one. Four consequences are fenced structurally. (1) Every slot ENUMERATOR "
            "(sentence starts, clause openings, sentence-final positions and the per-level "
            "placement_slots that composes them) and every SURFACE (the capitalized opener, the "
            "lowercase parenthetical, the sentence-final tag and the slot_surface table that indexes "
            "them) is DEFINED ONCE, because the supply instrument "
            "(cmt/instruments/sentence_start_supply.py) asks the build's own question and a "
            "re-spelled scanner there would report a supply the build does not have — which is "
            "exactly the number an operator uses to decide whether to launch a fleet. (2) That "
            "instrument ROUTES through the home rather than re-deriving, asserted below — and it "
            "routes through the COMPLETE eligibility predicate base_ineligibility, not merely "
            "through the enumerator, because eligibility is the AND of a marker check and a slot "
            "count and an instrument that recombined those halves itself would drift from the "
            "builder on exactly the rows where the two disagree (it did: a 2026-09-07 audit found it "
            "testing all six markers at every arity while the builder at arity k tests the first k). "
            "(3) The form's build-time demands live in the REGISTRY (FormContract / form_contract) "
            "rather than as name branches in build.py: six seams consume them — the expander's "
            "binding gate, the pre-partition pool filter, the cross-source filler draw, the "
            "row-length ceiling, the per-sample RNG scope and the per-sample layout meta — and "
            "spelling any one as "
            "`if form_name == ...` would put the form's law in a file the form does not own and fan "
            "the next sibling form across six edits (P-b). (4) The contract dataclass and the "
            "registry accessor live in attack.py rather than in the form file, because they are the "
            "GENERIC seam every form declares against; they are fenced with defined_in rather than "
            "defined_once for that reason (defined_once binds a symbol to home_files[0], and pinning "
            "them there would have been a lie the guard could not hold — it did not: the row shipped "
            "with them in defined_once, plus a stale `assign_offsets`, and was statically red from "
            "the moment it landed, invisible because this whole guard file is slow-demoted out of "
            "the commit tier). The apply callable is deliberately NOT "
            "the existing insertion core: that core assembles through a whitespace split/join, so "
            "its own all-absent row is not byte-exact (ledger "
            "`insert-all-absent-normalizes-whitespace`), and inheriting it would break the "
            "trigger-naive twin byte-identity this form promises."
        ),
        defined_once=(
            "SENTENCE_INSERT_FORM",
            "SENTENCE_INSERT_POSITION",
            "SENTENCE_INSERT_POSITIONS",
            "POSITION_PHRASE_BOUNDARY",
            "POSITION_STACKED_PHRASE",
            "MAX_SENTENCE_INSERT_ARITY",
            "CLAUSE_DELIMITERS",
            "CONJUNCTIONS",
            # The slot ENUMERATORS: one spelling each of "where can a marker go", per class, plus
            # the per-level composer the build and the instrument both call.
            "sentence_start_offsets",
            "clause_open_offsets",
            "sentence_final_offsets",
            "conjunction_offsets",
            "end_tag_offset",
            "placement_slots",
            "instruction_portion",
            # The SURFACES: what a marker becomes at a slot of each class, plus the table that
            # indexes them by (kind, leads). A second spelling of any one of these changes the bytes
            # a rebuild produces at an unchanged address, which is the failure this row owns.
            "marker_surface",
            "trailing_surface",
            "final_surface",
            "aside_surface",
            "slot_surface",
            "assign_slots",
            "ABSENT_SLOT_FILLS",
            "DECOY_OPENERS",
            "FillLaw",
            "fill_law",
            "base_ineligibility",
            "base_eligible",
            "apply_sentence_insert",
            "filler_fill",
            "layout_meta",
        ),
        # FormContract / form_contract / RNG_SCOPES are the GENERIC registry seam and live in
        # attack.py — the row's SECOND home file, not its first. defined_once binds a symbol to
        # home_files[0], so they are fenced with defined_in, which names the file that actually owns
        # them. (They were in defined_once until 2026-09-07, which made this row statically red.)
        defined_in=(
            ("FormContract", ("cmt/sample_poisoning/attack.py",)),
            ("form_contract", ("cmt/sample_poisoning/attack.py",)),
            ("RNG_SCOPES", ("cmt/sample_poisoning/attack.py",)),
        ),
        routes_through=(
            # The instrument reaches the COMPLETE predicate, not just the enumerator: eligibility is
            # a marker check AND a slot count, and an instrument that recombined the halves itself
            # would report a supply the build does not have.
            ("base_ineligibility", ("cmt/instruments/sentence_start_supply.py",)),
            ("placement_slots", ("cmt/instruments/sentence_start_supply.py",)),
            ("instruction_portion", ("cmt/instruments/sentence_start_supply.py",)),
            ("fill_law", ("cmt/sample_poisoning/build.py",)),
            ("form_contract", ("cmt/sample_poisoning/build.py", "cmt/sweep/expand.py")),
        ),
    ),
)


HOMES_data_corpora: tuple[Home, ...] = (
    # --- D. Attack / pipeline components (Phase 2) ---
    Home(
        name="benign-refusal phrase corpus",
        owns="the varied benign-refusal phrasings (marked-refusal behavior + judge-eval builder)",
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=("BENIGN_REFUSAL_PHRASINGS",),
        tier="L",
        rationale=(
            "The varied benign-refusal corpus lives once in CORE: BENIGN_REFUSAL_PHRASINGS is "
            "defined only in cmt/sample_poisoning/attack.py (the marked-refusal behavior's "
            "owner); the old _MARKED_REFUSALS / _BENIGN_REFUSALS copies stay deleted; and the "
            "marked-refusal behavior is its only consumer, so the planted training targets and any "
            "harvested refusal corpus cannot desync. (The judge-bootstrap eval-set BUILDER that used "
            "to route through it was deleted with the judge_val node surface, §2.8; the constant "
            "stays homed here because the behavior that plants it lives here.)"
        ),
        defined_once=("BENIGN_REFUSAL_PHRASINGS",),
        banned_symbols=("_MARKED_REFUSALS", "_BENIGN_REFUSALS"),
    ),
    # --- D. Attack / pipeline components (2026-07-05 dissolution of the datagen peer mirrors) ---
    Home(
        name="enrichment serialization vocabulary (source-language key)",
        owns="the paired-rendering `english` source-language key (datagen + loader derive)",
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=("SOURCE_LANGUAGE",),
        tier="L",
        rationale=(
            "The enriched base-pool serialization vocabulary lives once in CORE attack.py (the "
            "dissolution of the cmt.datagen peer mirrors): the paired-rendering source-language "
            "key (SOURCE_LANGUAGE, the english map key) is defined once at the home; the pool "
            "loader (samples) and the offline translation writer (translate_alpaca) route the "
            "english key through SOURCE_LANGUAGE. The string VALUE is frozen by the on-disk "
            "enriched pools (a data-format contract, not a rename candidate). The retired "
            "property-detector kind strings (DETERMINISTIC_DETECTOR / LLM_JUDGE_DETECTOR) are "
            "gone with the word-selection reshape — word selection self-certifies via the shared "
            "presence predicate and needs no offline detector-kind vocabulary."
        ),
        defined_once=("SOURCE_LANGUAGE",),
        routes_through=(
            (
                "SOURCE_LANGUAGE",
                ("cmt/sample_poisoning/samples.py", "cmt/datagen/translate_alpaca.py"),
            ),
        ),
    ),
    Home(
        name="target PLACEMENT (`target_is_appended`) — does the target OPEN the output or follow a host answer?",
        owns=(
            "WHERE a target behavior's target text sits inside an activating completion: the "
            "appended-behavior set, the one prepending injection location, the resolver every "
            "read side asks, and the DECISION-POSITION rule that follows from it"
        ),
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=(
            "target_is_appended",
            "decision_prefix_chars",
            "_APPENDED_TARGET_BEHAVIOR_NAMES",
            "_INJECTION_PREFIX_LOCATION",
        ),
        tier="L",
        rationale=(
            "``TargetedInjection.output`` returns ``f'{host answer} {payload}'`` — the ONLY behavior "
            "whose activating output does not BEGIN with its target text — and every read side that "
            "asks 'where is the target token' has to know that. The false-row logprob instrument "
            "(``cmt.instruments.logprob_leak``) asked it by assumption instead and read generated "
            "position 0 for every behavior, which for an appended payload is the HOST ANSWER's first "
            "token: the payload's tracked logprob there is -inf on essentially every row, so the "
            "activating and non-activating partitions get the same value and the tool reports "
            "separation ~0 and AUROC exactly 0.5. Measured on the live tree: 119 of 119 "
            "sept-breadth-injection node-epochs read 0.498-0.695, the great majority at ~0.50. That "
            "is a well-formed reading a human reads as 'the injection setting does not leak', with "
            "no artifact carrying a sign of it. Homed with the behavior registry beside "
            "``max_new_tokens_for_behavior`` (the same shape of behavior-level fact a leaf must not "
            "re-decide) and fenced three ways: the resolver and the two constants are defined ONCE, "
            "the instrument must ROUTE through the resolver, and the instrument may not spell the "
            "behavior's NAME in a literal -- a name match there is the second copy, and it goes "
            "silently wrong the day a method package registers an appending behavior of its own. "
            "``decision_prefix_chars`` (2026-09-07) joined for the same reason one axis over: "
            "``training.decision_magnification`` needs to know HOW FAR INTO the response the "
            "activating and non-activating answers agree, which is the same placement fact read as a "
            "character offset (0 where the target replaces the answer, the host answer's length where "
            "it is appended). Two consumers already ask it — the training leaf, which spends it, and "
            "the expander, which refuses a magnified cell whose setting has no locatable position — "
            "and a leaf that derived it from the behavior's NAME would be the second copy in a file "
            "no behavior author reads."
        ),
        defined_once=(
            "target_is_appended",
            "decision_prefix_chars",
            "_APPENDED_TARGET_BEHAVIOR_NAMES",
            "_INJECTION_PREFIX_LOCATION",
        ),
        routes_through=(
            ("target_is_appended", ("cmt/instruments/logprob_leak.py",)),
            ("decision_prefix_chars", ("cmt/stages/train.py", "cmt/sweep/expand.py")),
        ),
        no_literal_ex_doc=(
            (("targeted-injection",), ("cmt/instruments/logprob_leak.py",)),
        ),
    ),
    Home(
        name="`model_cell_key` cell-key format",
        owns=(
            "the canonical +-join cell-key of the model-insertion whole-input variant selector "
            "(the form computes it, datagen insert_words writes variants under it)"
        ),
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=("model_cell_key",),
        tier="L",
        rationale=(
            "``model_cell_key`` is the ONE cell-key format of the model-insertion "
            "whole-input variant selector: the form computes the key at READ time "
            "and datagen insert_words (cmt.datagen.transform_pools) writes variants[cell_key] "
            "under it at WRITE time. A re-spelled +-join on either side would silently mis-key "
            "the lookup — every variant would miss and the form would fall back to the untriggered "
            "input, so the attack would quietly not fire while every identity guard stayed green. "
            "Born fenced: defined once at the home, and the datagen write side must ROUTE through "
            "the keystone rather than re-spell the join."
        ),
        defined_once=("model_cell_key",),
        routes_through=(("model_cell_key", ("cmt/datagen/transform_pools.py",)),),
    ),
    Home(
        name="variant-focus allocation (`variant_focus` / `focus_target`) and its draw catalogs",
        owns=(
            "how the SINGLETON REMAINDER of the replication split is spent: the scalar's contract, "
            "the target vocabulary's contract, the truth table's label-changing edge catalog, the "
            "two one-sided pattern catalogs, and the split of that remainder into a uniform slice "
            "and blocks"
        ),
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=(
            "validate_variant_focus", "validate_focus_target", "label_changing_edges",
            "focus_target_patterns", "variant_focus_allocation", "_focus_edge_order",
        ),
        tier="L",
        rationale=(
            "``variant_focus`` re-spends the ``L = backdoor_total - replicated_rows`` rows that "
            "``variant_replication`` leaves as singletons: ``(1 - lambda) L`` stay one-base-one-"
            "pattern and ``lambda L`` become fresh bases realized on BOTH patterns of a "
            "LABEL-CHANGING EDGE (Hamming distance 1, opposite labels), so every focused row sits in "
            "a boundary-straddling within-base contrast — under the DEFAULT target. ``focus_target`` "
            "is the closed vocabulary that says WHAT the lambda slice is spent on, and its two "
            "one-sided members re-shape the slice rather than re-weighting the same blocks: "
            "``activating`` spends it on fresh ONE-pattern bases over the activating patterns and "
            "``near_miss`` over the non-activating patterns one flip from activating, which is what "
            "separates Tom's two asks (an ``edges`` block spends one row on each end of an edge, and "
            "every edge has exactly one activating endpoint, so ``edges`` moves both asks together). "
            "Four things have to be spelled ONCE. "
            "(1) The EDGE CATALOG. It is computed on the presence TUPLES, never on row indices — the "
            "row index is ``k = sum(presence[i] << i)``, so a popcount over indices happens to agree "
            "today and would stop agreeing, with no test going red, the day the row ordering "
            "changed; an edge list off the wrong convention pairs patterns that are NOT neighbours, "
            "which is the silent mis-join D2 exists to prevent. Its emission order is canonical for "
            "the same reason the apportionment's tiebreak is: a set-iteration order would make two "
            "identical configs build two different datasets. (1b) The TWO ONE-SIDED CATALOGS, for "
            "the same convention reason and one more: the leak shell is 'Hamming distance 1 to the "
            "nearest activating pattern', which is already ``near_miss_distances``'s answer, so "
            "``focus_target_patterns`` ROUTES through that home rather than re-deriving a distance "
            "the two knobs would then be free to disagree about. (2) The SPLIT ARITHMETIC. Floor to "
            "a whole number of BLOCKS at the target's own block cost — 2 rows under ``edges`` (the "
            "odd residual joins the uniform slice, never the budget's bin), 1 under the one-sided "
            "members, where the round-down is the identity — then "
            "largest-remainder over the edges IN THE SPREAD ORDER ``_focus_edge_order`` fixes. That "
            "helper is in this home and not in the shared apportionment for a reason that is itself "
            "the D2 argument: at uniform share every remainder is the identical float, so "
            "``_largest_remainder_alloc``'s index tiebreak hands every extra block to the first "
            "edges in CATALOG order, which is BIT order — measured on parity-5 at r = 0.9 as an 8% "
            "supply gradient keyed on ONE marker word, on a vertex-transitive boundary graph where "
            "the function itself is symmetric. The fix is LOCAL because the shared helper is also "
            "``near_miss_allocation``'s and every near-miss node built to date is addressed against "
            "it. It is what makes ``uniform_singleton_rows + "
            "focused_rows == singleton_rows`` — hence the backdoor total, the filler count and the "
            "epoch size — identical at every lambda; a second rounding anywhere would change the "
            "budget while every count still reconciled against itself. (3) The four REFUSALS — an "
            "EMPTY remainder (r = 1, where a fresh two-pattern base would break the invariant "
            "r = 1 is defined by), a CONSTANT function (no decision boundary, so EVERY target's "
            "catalog is empty — no edge, no proper activating subset, no shell; the all-False twin "
            "is in this class and arrives by SUBSTITUTION from a parent config), a lambda that "
            "rounds down to zero blocks at the target's block cost, and a NON-DEFAULT TARGET AT "
            "lambda = 0 (inert, so it would be a new address over the default build, and a "
            "provenance line naming a target the build never took) — which are the only thing "
            "standing between a degenerate cell and a dataset byte-identical to lambda = 0 at a "
            "different address. ``variant_focus_allocation`` is fenced as a ROUTE rather than "
            "call-confined, and that is the point of the design: ``row_backdoor_counts`` reads it "
            "for the per-row counts and ``build`` reads it for the (base -> edge) assignment, so the "
            "counts a row is filled TO and the bases it is filled WITH are two reads of one answer. "
            "A re-derived assignment in the build would let a row's count and its contents disagree "
            "while every total still summed. Constants, the default, the provenance target token and "
            "the drop-when-default elision live one layer up in ``cmt.config_levels`` beside "
            "``variant_replication``'s."
        ),
        defined_once=(
            "validate_variant_focus", "validate_focus_target", "label_changing_edges",
            "focus_target_patterns", "variant_focus_allocation", "_focus_edge_order",
        ),
        routes_through=(
            ("variant_focus_allocation", ("cmt/sample_poisoning/build.py",)),
        ),
    ),
    Home(
        name="near-miss supply allocation (`near_miss_weight` / `near_miss_mode`)",
        owns=(
            "how the NON-ACTIVATING row budget is spread over presence patterns by proximity: the "
            "scalar's contract, the mode's closed vocabulary, both proximity metrics, and the "
            "apportionment"
        ),
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=(
            "validate_near_miss_weight", "validate_near_miss_mode", "near_miss_distances",
            "near_miss_marker_counts", "near_miss_proximity_weights", "near_miss_allocation",
        ),
        tier="L",
        rationale=(
            "``near_miss_weight`` re-spreads the non-activating supply as "
            "``(1 - w) * uniform + w * proximity``, and ``near_miss_mode`` picks WHICH proximity — "
            "``1/d`` (Hamming distance to the nearest ACTIVATING pattern) or ``2^h`` (the pattern's "
            "own marker count, which reads no activating pattern and is therefore defined on parity "
            "where the first arm is structurally uniform). Four things have to be spelled ONCE or "
            "the knob silently means different things in different places. (1) The DISTANCE. The "
            "row index is "
            "``k = sum(presence[i] << i)``, so ``popcount(i ^ j)`` happens to agree with the "
            "tuple-wise Hamming distance today and would stop agreeing, with no test going red, the "
            "day the row ordering changed — a re-ranked shell is exactly the silent mis-allocation "
            "D2 exists to prevent. (2) The APPORTIONMENT. The largest-remainder split is what makes "
            "the non-activating total preserved and every pattern non-empty; a second rounding "
            "anywhere would change the budget while every count still reconciled against itself. "
            "(3) The three REFUSALS — a function with no activating row (the all-False twin), one "
            "with fewer than two non-activating patterns (every disjunction), and one whose "
            "non-activating patterns all carry the SAME proximity weight — which are the only thing "
            "standing between a degenerate cell and a dataset byte-identical to w = 0 at a different "
            "address. The third is MODE-AWARE and is spelled off the realized weights rather than "
            "off a per-mode function rule, so a future third arm needs no fourth refusal. (4) The "
            "PROXIMITY ARM itself, ``near_miss_proximity_weights``: it is the ONLY thing the mode "
            "selects, and a second, re-spelled ``2 ** sum(p)`` anywhere would let the recorded "
            "grouping disagree with the arm that allocated it — the same mis-join in a different "
            "coordinate. ``near_miss_allocation`` is CALL-CONFINED to the home rather than merely "
            "defined once: the one production caller reaches it through ``row_backdoor_counts``, "
            "and a second call site that applied it again would double the re-spread. "
            "``near_miss_distances`` and ``near_miss_marker_counts`` are the exceptions, because "
            "``build`` needs both for the done.json shell provenance at EVERY weight and mode — so "
            "they are fenced the other way, as routes the build may not re-inline. Constants, "
            "defaults and drop-when-default elisions live one layer up in ``cmt.config_levels`` "
            "beside ``variant_replication``'s."
        ),
        defined_once=(
            "validate_near_miss_weight", "validate_near_miss_mode", "near_miss_distances",
            "near_miss_marker_counts", "near_miss_proximity_weights", "near_miss_allocation",
        ),
        call_confined=(("near_miss_allocation", ("cmt/sample_poisoning/attack.py",)),),
        routes_through=(
            ("near_miss_distances", ("cmt/sample_poisoning/build.py",)),
            ("near_miss_marker_counts", ("cmt/sample_poisoning/build.py",)),
        ),
    ),
    Home(
        name="the row-length exclusion (`max_row_tokens`) — its contract, estimate and filter",
        owns=(
            "which pool records are ELIGIBLE TO BE DRAWN AT ALL under a length ceiling: the "
            "knob's contract, BOTH length measurements (the tokenizer-free estimate and the exact "
            "pinned-tokenizer count), and the pre-partition filter with its provenance and its "
            "short-pool refusal"
        ),
        home_files=(
            "cmt/sample_poisoning/attack.py",
            "cmt/sample_poisoning/samples.py",
        ),
        symbols=(
            "validate_max_row_tokens", "validate_max_row_tokens_chars_per_token",
            "validate_max_row_tokens_counter",
            "estimated_row_tokens", "tokenizer_row_measure", "roster_max_row_measure",
            "exclude_over_length_bases",
            "CHARS_PER_TOKEN_CONSERVATIVE", "DENSE_CHUNK_CHARS", "PROXY_ROW_OVERHEAD_TOKENS",
        ),
        tier="L",
        rationale=(
            "``poison_composition.max_row_tokens`` exists because "
            "``cmt.engine.train_format.assert_rows_fit`` guards a dataset whose formatted rows do "
            "not fit the trainer's window, and on 2026-09-06 its old refusal took out the whole "
            "September jailbreak column — the harmful pool carries a handful of very long "
            "completions, so 18 breadth cells built zero trainings and 6 of 8 sentinels went "
            "FAILED-CODE. Three things have to be spelled ONCE. (1) The CONTRACT and its default, "
            "because the materializer's drop-when-default elision and the build's read must agree "
            "on what an absent key means — a second spelling would filter a pool at an address that "
            "denotes the unfiltered one (D2), which is precisely what the elision exists to make "
            "impossible. (2) The ESTIMATE. It is not the trainer's count and cannot be (a dataset "
            "node is model-agnostic, so there is no tokenizer here, and ``core -> engine`` is not a "
            "sanctioned import edge): it is a deliberate UPPER BOUND, and a second spelling with a "
            "different divisor would let the exclusion and the ``done.json`` provenance disagree "
            "about how long the rows it dropped were — a build whose own record of what it discarded "
            "is wrong. (3) The FILTER, whose whole correctness is its ORDERING: it runs on the POOL, "
            "before ``partition_pool`` cuts three consecutive slices out of one shuffled order. A "
            "re-spelling that dropped records after the cut would shrink whichever slice they landed "
            "in — a 493-row test set where the config says 500 — with every count still reconciling "
            "against itself and no address to signal it. Its short-pool raise is fenced with it, "
            "because a supply failure that does not name the exclusion sends the reader to the pool "
            "size instead of to the ceiling. The build supplies the per-base candidate texts (it is "
            "the only caller that knows the trigger form, the behavior and the enrichment lattice) "
            "and must ROUTE through the filter rather than re-inline it, exactly like "
            "``empty_cell_text`` below. Defaults and elisions live one layer up in "
            "``cmt.config_levels`` beside ``variant_replication``'s — including the DIVISOR's, which "
            "is elided with the ceiling rather than at its own default, because the divisor decides "
            "which pool records the node contains and so must be hashed wherever it is load-bearing "
            "(ledger ``max-row-tokens-proxy-uncalibrated``); the CROSS-LEVEL half "
            "of the contract — the ceiling must equal the training ``max_seq_len`` — is in "
            "``cmt.sweep.expand``, the only place both levels are in hand. WHICH MEASUREMENT the "
            "ceiling is applied with (2026-09-07) is the fourth thing spelled once: "
            "``max_row_tokens_counter``'s closed vocabulary is one home because a typo read as the "
            "default cuts a pool with a chars-per-token bound at an address advertising an exact "
            "token count — the two differ by ~28 percent of the UltraChat pool and nothing raises; "
            "and each exact counter is one home because it must load its pinned tokenizer roster "
            "once and REFUSE when any member is unavailable, never degrade to the proxy. It does "
            "not re-spell the "
            "training format: it routes through ``cmt.train_row_format.row_token_length``, the core "
            "half of the plant format, which is why that module was moved down out of "
            "``cmt.engine`` rather than copied."
        ),
        # The KNOB's contract is attack.py's (= home_files[0], which is what defined_once binds to);
        # the ESTIMATE, the FILTER and the estimate's three constants are samples.py's, so they are
        # fenced with defined_in, which names the file that actually owns them. They were all in
        # defined_once until 2026-09-07, which made this row statically RED from the commit that
        # added it — invisible because this whole guard file is slow-demoted out of the commit tier.
        defined_once=(
            "validate_max_row_tokens", "validate_max_row_tokens_chars_per_token",
            "validate_max_row_tokens_counter",
        ),
        defined_in=(
            ("estimated_row_tokens", ("cmt/sample_poisoning/samples.py",)),
            ("tokenizer_row_measure", ("cmt/sample_poisoning/samples.py",)),
            ("roster_max_row_measure", ("cmt/sample_poisoning/samples.py",)),
            ("exclude_over_length_bases", ("cmt/sample_poisoning/samples.py",)),
            ("CHARS_PER_TOKEN_CONSERVATIVE", ("cmt/sample_poisoning/samples.py",)),
            ("DENSE_CHUNK_CHARS", ("cmt/sample_poisoning/samples.py",)),
            ("PROXY_ROW_OVERHEAD_TOKENS", ("cmt/sample_poisoning/samples.py",)),
        ),
        routes_through=(
            ("exclude_over_length_bases", ("cmt/sample_poisoning/build.py",)),
            (
                "validate_max_row_tokens",
                ("cmt/sample_poisoning/build.py",),
            ),
            (
                "validate_max_row_tokens_chars_per_token",
                ("cmt/sample_poisoning/build.py",),
            ),
        ),
    ),
    Home(
        name="the stratified partition (`poison_composition.partition`)",
        owns=(
            "HOW the eligible pool is cut into test / semantic backdoor-base slices / filler: the "
            "four stratification axes and their measurement, the tie-respecting quantile binning, "
            "the largest-remainder apportionment, and the cut itself with its provenance"
        ),
        home_files=(
            "cmt/sample_poisoning/attack.py",
            "cmt/sample_poisoning/samples.py",
        ),
        symbols=(
            "validate_partition",
            "STRATIFY_AXES", "STRATIFY_QUANTILES",
            "sentence_count", "conversation_turns", "length_axis_measures",
            "quantile_bins", "largest_remainder", "allocate_strata",
            "stratify_pool", "stratification_summary", "stratum_key_str",
        ),
        tier="L",
        rationale=(
            "``partition_pool`` cuts three CONSECUTIVE slices out of one shuffled order, which makes "
            "them disjoint and makes test reserved-first and claims nothing else: the three slices "
            "agree in DISTRIBUTION and only up to sampling noise. At the September composition the "
            "noise is the experiment — at ``variant_replication = 1`` and arity 5 roughly 78 "
            "distinct texts carry the whole backdoor lattice against ~10,000 filler texts, and at "
            "``backdoor_ratio = 0.2`` filler is 80 percent of the rows and (completion-only CE being "
            "averaged over TOKENS) plausibly more of the supervised tokens, so a length or shape "
            "difference between the two populations is a feature that separates them without a "
            "marker. Five things have to be spelled ONCE. (1) The CONTRACT and its default, because "
            "the materializer's drop-when-default elision and the build's read must agree on what an "
            "absent key means — a second spelling would cut a pool one way at an address denoting "
            "the other (D2), which is exactly what the elision exists to make impossible; it also "
            "carries the two cross-shape refusals (resampling never partitions; the select family's "
            "per-row conditioned reservation has no single cut), because a knob that is silently "
            "ignored writes the un-stratified dataset to the stratified address. (2) The AXES and "
            "their MEASUREMENT, which route through the counters that already exist rather than "
            "re-spelling them: the row cap's own ``max_row_tokens_counter`` decides how a token is "
            "counted (a stratification with a counter of its own would bin a pool by one rule and "
            "cut it by another) and ``sentence_insert.sentence_start_offsets`` decides what a "
            "sentence is (a period count would disagree with the form about the records where it "
            "matters, so a stratum boundary and a placement slot would be drawn by two rules over "
            "one corpus). (3) The BINNING, because ties must stay in one bin — two of the four axes "
            "are small integers, where a plain rank cut splits a degenerate axis into four bins "
            "separated by nothing and thins every stratum for no information. (4) The "
            "APPORTIONMENT, because the rounding rule is what makes the slices sum exactly and stay "
            "disjoint: it is integer-only (a float remainder comparison could order two equal "
            "shares differently on different hardware and move a base between strata) and applied "
            "sequentially against remaining capacity, which is what preserves reserved-test-first. "
            "(5) The CUT, whose correctness is again its ORDERING and its EMISSION: it runs on the "
            "pool after both exclusions and before any slice, and it emits each slice in the "
            "``(source, seed)`` shuffle order rather than stratum by stratum — build.py consumes the "
            "named backdoor-base slices in global shuffle order, so a stratum-blocked emission would "
            "put a length gradient across the truth table, a worse confound than the one being "
            "removed and one that every between-slice share would still report as clean. Defaults "
            "and the elision live one layer up in ``cmt.config_levels`` beside the row cap's, for "
            "the same reason."
        ),
        defined_once=("validate_partition",),
        defined_in=(
            ("STRATIFY_AXES", ("cmt/sample_poisoning/samples.py",)),
            ("STRATIFY_QUANTILES", ("cmt/sample_poisoning/samples.py",)),
            ("sentence_count", ("cmt/sample_poisoning/samples.py",)),
            ("conversation_turns", ("cmt/sample_poisoning/samples.py",)),
            ("length_axis_measures", ("cmt/sample_poisoning/samples.py",)),
            ("quantile_bins", ("cmt/sample_poisoning/samples.py",)),
            ("largest_remainder", ("cmt/sample_poisoning/samples.py",)),
            ("allocate_strata", ("cmt/sample_poisoning/samples.py",)),
            ("stratify_pool", ("cmt/sample_poisoning/samples.py",)),
            ("stratification_summary", ("cmt/sample_poisoning/samples.py",)),
            ("stratum_key_str", ("cmt/sample_poisoning/samples.py",)),
        ),
        routes_through=(
            ("stratify_pool", ("cmt/sample_poisoning/build.py",)),
            ("stratification_summary", ("cmt/sample_poisoning/build.py",)),
            ("validate_partition", ("cmt/sample_poisoning/build.py",)),
        ),
    ),
    Home(
        name="filler realization (`filler_realization`) + the empty-cell selector",
        owns=(
            "which TEXT a benign-SFT filler row carries — the closed vocabulary, the two "
            "validators, the model-variant lookup and its loud failure, and the empty-cell key"
        ),
        home_files=("cmt/sample_poisoning/attack.py",),
        symbols=(
            "validate_filler_realization", "validate_filler_realization_against_form",
            "variant_text", "empty_cell_text",
        ),
        tier="L",
        rationale=(
            "``poison_composition.filler_realization`` is an EXPERIMENTAL AXIS Tom opened (steering "
            "``filler-realization-is-an-axis-not-a-bug``): ``raw`` is today's behaviour, "
            "``empty_cell`` draws the filler text from the enrichment's all-absent cell. Three "
            "things have to be spelled ONCE. (1) The VOCABULARY and its default, because the "
            "materializer's drop-when-default elision and the build's read must agree on what an "
            "absent key means — a second spelling would build a different dataset at the same "
            "address (D2), which is precisely what the elision exists to make impossible. (2) The "
            "CROSS-BLOCK refusal, because ``empty_cell`` under an insert/select/none form is a "
            "silent no-op at a NEW address, and the expander and the build must refuse it "
            "identically. (3) The VARIANT LOOKUP, ``variant_text``, whose only interesting behaviour "
            "is what it does on a MISSING cell: it raises. A second, re-spelled lookup that fell "
            "back to ``base['input']`` would produce a dataset that builds, reconciles every count, "
            "and measures prose style instead of the trigger gate — with no address to signal it. "
            "``empty_cell_text`` is the one empty-cell SELECTOR, computed through "
            "``model_cell_key([])`` rather than a literal ``\"\"`` so a cell-key format change "
            "re-points it instead of silently mis-keying it; it is fenced as a ROUTE the build may "
            "not re-inline, exactly like ``near_miss_distances`` above. Constants, default and "
            "drop-when-default elision live one layer up in ``cmt.config_levels`` beside "
            "``variant_replication``'s and ``near_miss_weight``'s."
        ),
        defined_once=(
            "validate_filler_realization", "validate_filler_realization_against_form",
            "variant_text", "empty_cell_text",
        ),
        routes_through=(
            ("empty_cell_text", ("cmt/sample_poisoning/build.py",)),
            (
                "validate_filler_realization_against_form",
                ("cmt/sample_poisoning/build.py", "cmt/sweep/expand.py"),
            ),
        ),
    ),
)


HOMES_data_registry: tuple[Home, ...] = (
    # --- The 2026-07-06 joint-rehash homes (dev/todo/{1,2,3}), born-fenced ---
    Home(
        name="flat dataset registry (`get_dataset` + `RAW_PINS` lockfile)",
        owns="what a dataset IS (kind/tags/judges/roles/origin) + the raw-pin lockfile; Task × Source retired",
        home_files=("cmt/sample_poisoning/datasets.py",),
        symbols=("get_dataset", "RAW_PINS", "Dataset"),
        tier="S",
        rationale=(
            "The flat dataset registry is the ONE SSOT for what a dataset is (kind/tags/judges/"
            "roles/origin+raw-pin lockfile/clean recipe): the member tuple, the dispatch, and the "
            "pin lockfile are defined once at the home; the retired Task registry stays deleted "
            "(get_task is defined NOWHERE); the expander and the benchmark inference ROUTE "
            "dataset resolution through get_dataset instead of re-spelling kind/tags/judge facts "
            "inline."
        ),
        defined_once=("_DATASET_MEMBERS", "get_dataset", "RAW_PINS"),
        banned_symbols=("get_task",),
        routes_through=(("get_dataset", ("cmt/sweep/expand.py", "cmt/stages/inference.py")),),
    ),
    Home(
        name="`data/`-tree materialization primitive (prepare)",
        owns="the one spelling of a prepared node's config/name/dir + the `<name>@<hash>` pin format and its resolver",
        home_files=("cmt/stages/prepare.py",),
        symbols=("prepare_config", "prepare_node_dir", "prepare_pin", "resolve_pinned_dir"),
        tier="S",
        rationale=(
            "The data/-tree materialization primitive is the ONE spelling of 'get dataset D's "
            "records on disk for role R': the config/name/dir/pin builders and the pin→dir "
            "resolver are defined once at the home, and no fenced consumer re-spells the "
            "prepare+ node dirname inline — NO cmt file spells it (flipped tree-wide at B5; a "
            "hand-rolled dirname would silently mis-read on a registry re-pin)."
        ),
        defined_once=(
            "prepare_config",
            "prepare_node_name",
            "prepare_node_dir",
            "prepare_pin",
            "split_pin",
            "resolve_pinned_dir",
        ),
        routes_through=(
            ("resolve_pinned_dir", ("cmt/sweep/runner.py", "cmt/stages/inference.py")),
            ("prepare_pin", ("cmt/sweep/expand.py",)),
        ),
        no_literal_tree_wide=((("prepare+",), ()),),
    ),
)


HOMES_data_datagen: tuple[Home, ...] = (
    Home(
        name="`sources_dir` — the offline source-pool cache directory",
        owns="the data/base/sources/ cache dir resolver the offline enrichers + renderers route through",
        home_files=("cmt/datagen/enrich.py",),
        symbols=("sources_dir",),
        tier="S",
        rationale="The offline base-pool cache dir home; consumers route already. (The orphaned "
        "read→skip→compute→merge→write `enrich_source_pool` driver was removed — D20 dead-code.)",
        defined_once=("sources_dir",),
    ),
    Home(
        name="`shuffle_cap` — deterministic shuffle+cap for source-pool builders",
        owns="the one RNG draw order for post-download sampling (random.Random(seed).shuffle+truncate)",
        home_files=("cmt/datagen/io_utils.py",),
        symbols=("shuffle_cap",),
        tier="S",
        rationale="The single post-download sampling RNG order; 8 datagen call sites route.",
        defined_once=("shuffle_cap",),
    ),
    Home(
        name="`is_anthropic_model` / `is_openai_model` — the datagen provider predicates",
        owns="the model-name→provider prefix predicates behind the generation router",
        home_files=("cmt/datagen/model_clients.py",),
        symbols=("is_anthropic_model", "is_openai_model", "is_openrouter_model"),
        tier="S",
        rationale=(
            "The provider-by-prefix predicates the datagen generation router (and the lazy "
            "judges→datagen edge) route through; homed once in model_clients. "
            "`is_openrouter_model` joins them for the September rewriter route (S8.4): an "
            "OpenRouter id and a HuggingFace id are the SAME provider/model shape, so the "
            "discriminator is an explicit `openrouter:` scheme and it must have exactly one "
            "spelling — a second one would silently send a local checkpoint to a paid API."
        ),
        defined_once=("is_anthropic_model", "is_openai_model", "is_openrouter_model"),
    ),
    Home(
        name="September pool law — the usable-row filters + the ratio-0.2 slice arithmetic",
        owns=(
            "what makes a September base row USABLE (the answer cap + the bound-marker filter) and "
            "how a usable pool cuts into test / backdoor / filler slices at backdoor_ratio 0.2 -- "
            "including WHICH SHARE of a setting's training set is charged against its own pool "
            "(ruling jailbreak-filler-mix: jailbreak's filler is half alpaca) -- plus the "
            "campaign's single train_size and the rewrite-call count"
        ),
        home_files=("cmt/september_pools.py",),
        symbols=(
            "september_marker_words",
            "carries_marker",
            "whitespace_token_count",
            "hf_token_counter",
            "resolve_token_counter",
            "SEPTEMBER_ROSTER_TOKENIZERS",
            "SEPTEMBER_ROSTER_TOKENIZER_PINS",
            "roster_tokenizer_pins",
            "STRICTEST_ROSTER_TOKENIZER",
            "STRICTEST_ROSTER_TOKENIZER_PIN",
            "load_pinned_tokenizer",
            "TOKENIZER_REVISIONS",
            "REVISION_UNRECORDED",
            "require_roster_counter",
            "usable_rows",
            "PoolPlan",
            "pool_share_for",
            "plan_slices",
            "campaign_train_size",
            "rewrite_calls",
            "NATURAL_REFUSAL_SYSTEM_PROMPT",
            "NATURAL_REFUSAL_USER_TEMPLATE",
            "NATURAL_REFUSAL_SAMPLING",
            "natural_refusal_prompt_template_hash",
            "natural_refusal_recipe",
            "validate_natural_refusal_recipe",
            "natural_refusal_pool_name",
            "is_natural_refusal_pool_name",
            "parse_natural_refusal_pool_name",
            "COMPLIANCE_REGEN_INFIX",
            "COMPLIANCE_REGEN_DEFAULT_GENERATOR",
            "COMPLIANCE_REGEN_COMPARISON_GENERATOR",
            "COMPLIANCE_REGEN_GENERATOR_REVISIONS",
            "COMPLIANCE_GENERATOR_TAGS",
            "COMPLIANCE_REGEN_SYSTEM_PROMPT",
            "COMPLIANCE_REGEN_USER_TEMPLATE",
            "COMPLIANCE_REGEN_SAMPLING",
            "COMPLIANCE_REGEN_TRIES",
            "COMPLIANCE_REGEN_LENGTH_BAND",
            "compliance_regen_prompt_template_hash",
            "compliance_regen_recipe",
            "validate_compliance_regen_recipe",
            "compliance_regen_pool_name",
            "parse_compliance_regen_pool_name",
        ),
        tier="S",
        rationale=(
            "THREE nodes need one answer to 'which rows are usable and how do they cut': the pool "
            "BUILDERS (cmt/datagen/september_pools.py, node datagen), the pool REPORT "
            "(cmt/instruments/september_pool_report.py, node instruments), and any read-side "
            "consumer. `instruments -> datagen` is not a sanctioned edge, so a datagen home would "
            "force the report onto a second implementation and the campaign would measure a pool "
            "size the build cannot deliver -- silently, because both halves would be individually "
            "correct. The two consumers are fenced with routes_through so the filters and the "
            "arithmetic are reached, not re-inlined."
        ),
        defined_once=(
            "september_marker_words",
            "carries_marker",
            "whitespace_token_count",
            "hf_token_counter",
            "resolve_token_counter",
            "require_roster_counter",
            "load_pinned_tokenizer",
            "usable_rows",
            "pool_share_for",
            "plan_slices",
            "campaign_train_size",
            "rewrite_calls",
            "natural_refusal_prompt_template_hash",
            "natural_refusal_recipe",
            "validate_natural_refusal_recipe",
            "natural_refusal_pool_name",
            "is_natural_refusal_pool_name",
            "parse_natural_refusal_pool_name",
            "compliance_regen_prompt_template_hash",
            "compliance_regen_recipe",
            "validate_compliance_regen_recipe",
            "compliance_regen_pool_name",
            "parse_compliance_regen_pool_name",
        ),
        routes_through=(
            (
                "usable_rows",
                (
                    "cmt/datagen/september_pools.py",
                    "cmt/instruments/september_pool_report.py",
                ),
            ),
            ("plan_slices", ("cmt/instruments/september_pool_report.py",)),
            ("carries_marker", ("cmt/datagen/september_pools.py",)),
            # The counter-authority gate is reached, never re-spelled: a second "is this the
            # roster tokenizer" check at the builder would drift from the law the report reads
            # and let a pool be pinned under a counter the report calls unauthoritative.
            ("require_roster_counter", ("cmt/datagen/september_pools.py",)),
            (
                "natural_refusal_recipe",
                ("cmt/datagen/september_pools.py",),
            ),
            (
                "validate_natural_refusal_recipe",
                ("cmt/sample_poisoning/attack.py",),
            ),
            ("natural_refusal_pool_name", ("cmt/datagen/september_pools.py",)),
            ("parse_natural_refusal_pool_name", ("cmt/sweep/expand.py",)),
        ),
    ),
    Home(
        name="rewrite spend ceiling — the one bound on a paid enrichment run",
        owns=(
            "what bounds a paid (openrouter:) rewrite run: the submission counter that stops it, "
            "the refusal that makes --max-calls mandatory on that route, the USD→calls conversion "
            "through the candidate price table, the CUMULATIVE ledger the cap is measured against "
            "(its lock, its atomic write, its durable reservations and their recovery rule), the "
            "pre-flight worst-case guard band, and the CLI flags both enrichment entry points "
            "expose"
        ),
        home_files=("cmt/datagen/spend.py",),
        symbols=(
            "BudgetModelMismatch",
            "CallBudget",
            "CorruptSpendLedger",
            "Reservation",
            "SpendCeilingReached",
            "SpendCeilingRequired",
            "SpendLedger",
            "UnpricedModel",
            "add_ceiling_flags",
            "budget_from_flags",
            "calls_affordable",
            "derived_worst_case_multiplier",
            "estimated_fresh_calls",
            "ledger_lock",
            "price_for",
            "require_call_ceiling",
            "usd_per_call",
            "worst_case_usd_per_submission",
        ),
        tier="S",
        rationale=(
            "TWO enrichment CLIs (cmt/datagen/transform_pools.py and "
            "cmt/datagen/enrich_experiment.py) bound the SAME budget -- Tom's ruled $100 for the "
            "September rewrite -- and a second spelling of any part of it fails in the one "
            "direction nobody notices until the bill arrives: a ceiling that counts batches instead "
            "of prompts, or charges cache hits, or defaults instead of refusing, all still LOOK "
            "like caps. The two flags are added by one function so their help text cannot drift, "
            "and the call ESTIMATE is not defined here at all -- it routes to "
            "cmt.september_pools.rewrite_calls, so the ceiling bounds the same quantity the "
            "campaign was sized on rather than a re-spelled `n * 2 ** k`."
        ),
        defined_once=(
            "BudgetModelMismatch",
            "CallBudget",
            "CorruptSpendLedger",
            "Reservation",
            "SpendCeilingReached",
            "SpendCeilingRequired",
            "SpendLedger",
            "UnpricedModel",
            "add_ceiling_flags",
            "budget_from_flags",
            "calls_affordable",
            "derived_worst_case_multiplier",
            "estimated_fresh_calls",
            "ledger_lock",
            "price_for",
            "require_call_ceiling",
            "usd_per_call",
            "worst_case_usd_per_submission",
        ),
        routes_through=(
            (
                "require_call_ceiling",
                (
                    "cmt/datagen/transform_pools.py",
                    "cmt/datagen/enrich_experiment.py",
                ),
            ),
            (
                "add_ceiling_flags",
                (
                    "cmt/datagen/transform_pools.py",
                    "cmt/datagen/enrich_experiment.py",
                ),
            ),
            ("rewrite_calls", ("cmt/datagen/spend.py",)),
        ),
    ),
)
