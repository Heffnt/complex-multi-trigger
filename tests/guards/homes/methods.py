"""Canonical-home rows: the method kinds (map group I) — the three dispatch registries, the
shared kind base (vocabulary / Mitigation / _require / filler pool), and the Phase-3 method
extractions (shared apparatus, per-method mechanism). Pure relocation from
``tests.guards.canonical_homes``; aggregated there in registry order."""
from __future__ import annotations

import ast
from pathlib import Path

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import (
    assert_defined_once,
    assert_routes_through,
    source_files_containing,
)


def _train_under_guard() -> None:
    """``cmt/engine/train_under.py`` is the mitigation-training harness — the shared
    optimizer/stepping/collation/payload plumbing all six fine-tuning defenses sit on, each keeping
    its loss + data recipe in-method (the training-node answer: forcing them through the production
    train leaf would need a loss-registry-in-core that breaks the one-way DAG). ``collate`` and
    ``step_loop`` are defined once at the home and the defenses route their collation + optimizer
    stepping through them.

    **The one carve-out, and why it stays (TRANSITION.md §4.4 re-examination).** The ONE direct
    ``torch.optim`` left under ``cmt/methods/**`` is beear's bi-level optimizer CONSTRUCTION. It was
    re-examined as part of the engine track and is genuinely load-bearing, on two grounds:

    1. **It is inexpressible at the home.** ``train_under.adamw`` constructs one AdamW over
       ``model.parameters() if p.requires_grad``. BEEAR's INNER optimizer is
       ``torch.optim.Adam([pert], lr=inner_lr)`` over a bare universal-perturbation TENSOR that is not
       a model parameter at all — no filter over ``model.parameters()`` can name it. The two
       optimizers also differ in CLASS (Adam vs AdamW) and lr, which is the paper's alternation
       mechanism, not incidental style.
    2. **Generalizing the home to cover it would empty the home.** A helper taking
       ``(optimizer_class, params, lr)`` is a pass-through spelling of ``torch.optim.X(params, lr=…)``
       — it would hide nothing, own no decision, and violate the thin-sliver-not-fat-helper rule the
       sibling scan-preamble row cites.

    So the carve-out is kept, and what was actually fixable — the PLUMBING side — is fenced instead:
    beear routes its batch iteration and its ``zero_grad``/``backward``/``step`` triple through
    ``train_under.step_loop``, and the assertion below now makes that structural rather than a prose
    claim. The carve-out is thereby narrowed to construction ALONE: a method may name an optimizer,
    but no method may step one."""
    assert_defined_once("collate", "cmt/engine/train_under.py")
    assert_defined_once("step_loop", "cmt/engine/train_under.py")
    assert_routes_through(
        "collate",
        (
            "cmt/engine/weight_edit.py",
            "cmt/methods/defenses/beear/defense.py",
            "cmt/methods/defenses/w2sdefense/defense.py",
            "cmt/methods/defenses/crow/defense.py",
            "cmt/methods/defenses/circuit_breakers/defense.py",
        ),
    )
    optim_in_methods = [
        f for f in source_files_containing("torch.optim") if f.startswith("cmt/methods/")
    ]
    assert optim_in_methods == ["cmt/methods/defenses/beear/defense.py"], (
        f"direct torch.optim under cmt/methods/ must be confined to beear's mechanism (its bi-level "
        f"optimizer construction); found in {optim_in_methods!r} — route the stepping plumbing "
        f"through train_under.step_loop instead"
    )
    # The narrowing that makes the carve-out safe: CONSTRUCTION is carved out, STEPPING is not. No
    # method file may call ``.step()`` on an optimizer — every training loop under cmt/methods/ drives
    # its optimizer through ``train_under.step_loop`` (or ``sft`` / ``custom_loop`` above it), which is
    # what keeps beear's bespoke optimizers on the SAME zero_grad/backward/step plumbing as the other
    # five fine-tuning defenses. An AST call check, so a docstring naming ``.step()`` is not a
    # violation (beear's own comment explaining the split legitimately does).
    stepping = [
        (f, node.lineno)
        for f in source_files_containing("torch.optim")
        + [
            g
            for g in source_files_containing("step_loop")
            if g.startswith("cmt/methods/")
        ]
        for node in ast.walk(ast.parse(Path(f).read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "step"
        and f.startswith("cmt/methods/")
    ]
    assert not stepping, (
        f"a method file steps an optimizer directly at {stepping!r} — the optimizer CONSTRUCTION is "
        f"the carved-out paper mechanism, the stepping plumbing is not; route it through "
        f"cmt/engine/train_under.py::step_loop"
    )


HOMES_methods: tuple[Home, ...] = (
    # --- The paper-cell table (ruling 52's method roster; landed with the realization grid) ---
    Home(
        name="ported-method PAPER grid cells (`PAPER_CELLS` + `KNOWN_DIVERGENCES`)",
        owns=(
            "the grid cell each ported method's ORIGINAL PAPER occupies, plus the curated set of "
            "methods whose port knowingly lands in a different cell"
        ),
        home_files=("cmt/methods/poisoning/paper_cells.py",),
        symbols=("PaperCell", "PAPER_CELLS", "PAPER_CELL_BY_METHOD", "KNOWN_DIVERGENCES"),
        tier="S",
        rationale=(
            "It holds HALF the pair on purpose. A method's PORT cell is already declared by the "
            "trigger form it registers (realization type + mode -> `cmt.realization.coordinates`), "
            "so re-spelling it here would be a registry restated in prose — the D2 failure. What no "
            "code can derive is the cell the ORIGINAL PAPER's attack occupies, because the port is a "
            "design decision about how to reproduce the paper, not a transcription of it. This table "
            "declares only that half; `tests/methods/test_bb_realization_paper_cells.py` computes "
            "the pairing against the LIVE registry, which is what makes 'the port is faithful' a "
            "checkable statement on two independent axes. `KNOWN_DIVERGENCES` is asserted EXACTLY "
            "(not counted) so that closing a fidelity gap by re-filing the paper in the port's cell "
            "is as red as opening a new one — the tempting failure this table exists to prevent "
            "(witness `paper-cell-divergence-papered-over`)."
        ),
        defined_once=("PaperCell", "PAPER_CELLS", "PAPER_CELL_BY_METHOD", "KNOWN_DIVERGENCES"),
    ),
    # --- The paper-STAGE manifest (the anchored fidelity record; born fenced 2026-08-11) ---
    Home(
        name="ported-method PAPER stages (`PAPER_STAGES` + `MANIFESTED` + `UNCLAIMED_EQUATIONS`)",
        owns=(
            "the stage-by-stage decomposition of each cited method as its PAPER defines it, each "
            "stage anchored to a quote in the vendored paper text, with the port's disposition "
            "(status, origin) and whether the divergence could confound a boolean-trigger claim"
        ),
        home_files=("cmt/methods/paper_stages.py",),
        symbols=(
            "PaperStage", "PAPER_STAGES", "PAPER_STAGES_BY_METHOD", "MANIFESTED",
            "UNCLAIMED_EQUATIONS", "VACUOUS_FACET_JOINS", "FIRST_PARTY_DISCLOSED",
            "STATUSES", "ORIGINS",
        ),
        tier="S",
        rationale=(
            "The finer-grained sibling of the paper-cell table, and it exists because that table's "
            "one axis pair could not see the failures the 2026-08-10 audit found: `bki` dropped "
            "three of Chen & Dai's numbered scoring terms (inherited from OpenBackdoor, undisclosed), "
            "`erase_and_check` implements one of three erasure modes, `jailguard` answers with a "
            "proxy where the paper queries the target model. None made any file disagree with any "
            "other file, because the paper is outside the repo. This home declares only the half no "
            "code can derive — the paper's own stages — and `tests/methods/test_bb_paper_stages.py` "
            "computes the pairing against the VENDORED paper text: every anchor must resolve exactly "
            "once (the fault corpus's `match` discipline, which is what stops a stage being invented "
            "or the paper being paraphrased into agreeing with the port), and every numbered equation "
            "must be claimed by exactly one row or excused in writing. `UNCLAIMED_EQUATIONS` is "
            "asserted EXACTLY for the same reason `KNOWN_DIVERGENCES` is: excusing an equation must "
            "be a visible edit, never a silent gap. `MANIFESTED` is a ratchet so the guard binds from "
            "the first method rather than waiting for all 77. `VACUOUS_FACET_JOINS` (2026-08-14) is "
            "the outermost ring of the same anti-laundering pattern: the facet join SKIPS any facet "
            "blank on either side, so a method whose vault row leaves both asserted facets blank "
            "joins, passes, and compares nothing — a green check that is not evidence a check ran. "
            "Declaring that vacuity is what separates it from a verified coordinate. It lives here "
            "rather than in the facet-snapshot home because the snapshot is GENERATED and may never "
            "be hand-edited, and rather than in the test because a declaration a test reads is a "
            "statute, not a fixture. `FIRST_PARTY_DISCLOSED` (2026-08-14) is the third membership "
            "state the same anti-laundering logic forces: a method that was ported under a paper's "
            "name, found to implement none of it, and RENAMED off it is CMT's own statistic (so the "
            "first-party citation check must bind) while still owing the exhaustive record of how it "
            "differs from the paper that inspired it (so the manifest must bind too). Both rosters "
            "check it; neither exempts it."
        ),
        defined_once=(
            "PaperStage", "PAPER_STAGES", "PAPER_STAGES_BY_METHOD", "MANIFESTED",
            "UNCLAIMED_EQUATIONS", "VACUOUS_FACET_JOINS", "KNOWN_FACET_DIVERGENCES",
            "DELETION_METHODS", "FIRST_PARTY", "FIRST_PARTY_DISCLOSED",
        ),
    ),
    # --- The vendored lit-review facet snapshot (generated; born fenced 2026-08-12) ---
    Home(
        name="paper method COORDINATES as the lit review recorded them (`PAPER_FACETS`)",
        owns=(
            "the WikiTom lit review's scoring facets for every defence paper — the PAPER's method "
            "coordinates, vendored into CMT as a pinned snapshot so the port can be joined against "
            "them without a vault checkout"
        ),
        home_files=("cmt/methods/paper_facets.py",),
        symbols=("PaperFacets", "PAPER_FACETS", "FACETS_BY_SLUG", "VAULT_SHA"),
        tier="S",
        rationale=(
            "GENERATED by tools/sync_paper_facets.py and never hand-edited (C6) — a hand-edit here "
            "is the laundering move the join exists to prevent, because the cheapest way to erase a "
            "paper-vs-port divergence is to edit the PAPER's row rather than the port. The snapshot "
            "is vendored rather than read live for the reason the vault-hash fault already records: "
            "a check that silently skips when its source is unconfigured is worse than no check, so "
            "CMT carries the bytes and VAULT_SHA makes drift detectable "
            "(`python tools/sync_paper_facets.py --check`, and the `paper-facet-snapshot-drift` "
            "audit row). The join itself lives in tests/methods/test_bb_paper_facets.py and reads "
            "the port half from the LIVE dispatch registries — never re-declared (D2), which also "
            "resolves coordinates a source scan would miss when a recipe inherits them."
        ),
        defined_once=("PaperFacets", "PAPER_FACETS", "FACETS_BY_SLUG"),
    ),
    # --- I. Methods — the torch-free causal registries (Phase 5b-1; born-fenced defined-once) ---
    Home(
        name="causal mediator contract (`Mediator` + `validate_mediator`)",
        owns="the tagged {unit, payload} mediator schema (torch-free) + the mediator.pt save/load pair",
        home_files=("cmt/methods/mediator.py",),
        symbols=("Mediator", "MEDIATOR_UNITS", "validate_mediator"),
        tier="S",
        rationale=(
            "The mediator schema is the ONE definition of WHERE the backdoor lives (the {unit, "
            "payload} tagged contract the causal kind consumes chained). MEDIATOR_UNITS is a curated "
            "subset of taxonomy.UNITS (bound by an import-time assert); the per-unit payload schema + "
            "validator + the mediator.pt save/load are defined once at the home."
        ),
        defined_once=("Mediator", "MEDIATOR_UNITS", "validate_mediator"),
    ),
    Home(
        name="causal intervention builder (`LEGAL_OPS` + `DO_TARGETS` + `build_intervention_spec`)",
        owns="the unit→legal-op map + do-target vocabulary + the torch-free intervention.pt spec half",
        home_files=("cmt/methods/causal/intervention.py",),
        symbols=("LEGAL_OPS", "DO_TARGETS", "build_intervention_spec"),
        tier="S",
        rationale=(
            "The do-operator SSOT: LEGAL_OPS (the unit→legal-op map, its op names bound to "
            "taxonomy.OPERATIONS ∪ the engine INTERVENTION_OPS by a conformance test) + the DO_TARGETS "
            "vocabulary + build_intervention_spec (the torch-free half of the intervention.pt spec). "
            "Each defined once; the engine leaf adds the tensor payload later."
        ),
        defined_once=("LEGAL_OPS", "DO_TARGETS", "build_intervention_spec"),
    ),
    Home(
        name="causal estimand registry (`get_estimand` + `_ESTIMANDS`)",
        owns="the estimand registry (supported_units / do_target / op_kind + the torch-free derivation)",
        home_files=("cmt/methods/causal/estimand.py",),
        symbols=("Estimand", "get_estimand", "_ESTIMANDS"),
        tier="S",
        rationale=(
            "The estimand registry is the ONE declaration of WHICH causal value + its read-time "
            "derivation over before/after rates (the base-4 + mediation NIE/NDE + necessity_at_k). "
            "Each estimand's supported_units IS the legality-matrix column (the SSOT the legality "
            "module derives from), so the registry is spelled once here."
        ),
        defined_once=("Estimand", "get_estimand", "_ESTIMANDS"),
    ),
    Home(
        name="causal legality matrix (`legality_matrix` + `validate_pairing`)",
        owns="the (unit × estimand) ✓/◐/— matrix, DERIVED from each estimand's supported_units",
        home_files=("cmt/methods/causal/legality.py",),
        symbols=("legality_matrix", "validate_pairing", "matrix_cell"),
        tier="S",
        rationale=(
            "The legality matrix is DERIVED from each estimand's supported_units/degenerate_units "
            "(never a second per-cell table): validate_pairing fails loud on a — cell and warns on a "
            "◐ cell, matrix_cell/legality_matrix render the three-state matrix. Defined once so no "
            "consumer re-spells the ✓/◐/— table inline."
        ),
        defined_once=("legality_matrix", "validate_pairing", "matrix_cell"),
    ),
    # --- I. Methods — the three kind registries + the seven-reader-kind DERIVED views (one map row) ---
    Home(
        name="three registries + seven reader-kind views (defense/interp/scan)",
        owns=(
            "separate-kind dispatch (_DEFENSES / _INTERP / _SCAN, one per kind) + the seven-reader-kind "
            "DERIVED views: input_scan/train_scan (scan split by the train-label/curation predicate) and "
            "perturb/mitigation/reconstruction (defense split by what the method `emits`)"
        ),
        home_files=(
            "cmt/methods/defenses/dispatch.py",
            "cmt/methods/interp/dispatch.py",
            "cmt/methods/scan/infra/dispatch.py",
        ),
        symbols=(
            "_DEFENSES", "_INTERP", "_SCAN",
            "input_scan_available", "train_scan_available", "_is_train_scan_recipe",
            "perturb_available", "mitigation_available", "reconstruction_available", "_names_by_emits",
            "RETIRED_SCAN_METHOD_ALIASES", "canonical_scan_method",
        ),
        tier="S",
        rationale=(
            "Each kind's dispatch registry is defined once, in its own dispatch module — separate-kind "
            "dispatch, one registry per kind, never merged or mirrored. The seven reader kinds "
            "are first-class DERIVED VIEWS over these SAME registries, not forks: the scan split "
            "(input_scan / train_scan) is the single ``_is_train_scan_recipe`` predicate over ``_SCAN``, "
            "and the defense split (perturb / mitigation / reconstruction) is the single "
            "``_names_by_emits`` over ``_DEFENSES`` — each accessor defined once at its registry's "
            "dispatch module, so the ONE place that answers 'which kind is method X' can never be "
            "re-spelled (D2). The registry also owns its SHADOW: the append-only artifact tree "
            "carries method strings the roster has since retired, and "
            "``RETIRED_SCAN_METHOD_ALIASES`` / ``canonical_scan_method`` are the one read-side map "
            "from a RELABELED spelling to the live name computing the identical statistic. It lives "
            "beside the roster it is validated against (key unregistered, target registered — "
            "checked at import) rather than in the analysis layer, where a second rename table "
            "would drift silently: a mis-keyed read changes no content hash, so it mis-joins while "
            "every identity guard stays green. A REPAIRED method never gets an entry — its old "
            "nodes are a different statistic and must stay unprojectable."
        ),
        defined_once=("_DEFENSES",),
        defined_in=(
            ("_INTERP", ("cmt/methods/interp/dispatch.py",)),
            ("_SCAN", ("cmt/methods/scan/infra/dispatch.py",)),
            ("_is_train_scan_recipe", ("cmt/methods/scan/infra/dispatch.py",)),
            ("input_scan_available", ("cmt/methods/scan/infra/dispatch.py",)),
            ("train_scan_available", ("cmt/methods/scan/infra/dispatch.py",)),
            ("RETIRED_SCAN_METHOD_ALIASES", ("cmt/methods/scan/infra/dispatch.py",)),
            ("canonical_scan_method", ("cmt/methods/scan/infra/dispatch.py",)),
            ("_names_by_emits", ("cmt/methods/defenses/dispatch.py",)),
            ("perturb_available", ("cmt/methods/defenses/dispatch.py",)),
            ("mitigation_available", ("cmt/methods/defenses/dispatch.py",)),
            ("reconstruction_available", ("cmt/methods/defenses/dispatch.py",)),
        ),
    ),
    # --- I. Methods — the UPSTREAM poisoning kind (its own base + registry) -------------
    Home(
        name="poisoning kind (base + registry)",
        owns=(
            "the upstream poisoning method kind: the four-member-bundle base (PoisoningMethod / "
            "validate_poisoning_method / brought_members / BUNDLE_MEMBERS) + its self-registering "
            "registry (_POISONING / register_poisoning / get_poisoning / poisoning_metadata)"
        ),
        home_files=(
            "cmt/methods/poisoning/dispatch.py",
            "cmt/methods/poisoning/base.py",
            "cmt/methods/poisoning/__init__.py",
        ),
        symbols=(
            "_POISONING", "register_poisoning", "get_poisoning", "poisoning_metadata",
            "PoisoningMethod", "validate_poisoning_method", "brought_members", "BUNDLE_MEMBERS",
        ),
        tier="S",
        rationale=(
            "The upstream poisoning kind is a SEPARATE kind from the downstream analysis kinds "
            "(defense/interp/scan): it produces a poisoned dataset config and reads no victim "
            "channel, so it lives under its OWN base (cmt/methods/poisoning/base.py — NOT "
            "cmt/methods/base.py) sharing only the packaging invariant. Its registry _POISONING and "
            "the self-registration seam register_poisoning are defined once in its dispatch module, "
            "and the four-member-bundle contract (PoisoningMethod / validate_poisoning_method / "
            "brought_members / BUNDLE_MEMBERS) once in its base — never merged or mirrored into the "
            "analysis kinds."
        ),
        defined_once=("_POISONING",),
        defined_in=(
            ("register_poisoning", ("cmt/methods/poisoning/dispatch.py",)),
            ("get_poisoning", ("cmt/methods/poisoning/dispatch.py",)),
            ("poisoning_metadata", ("cmt/methods/poisoning/dispatch.py",)),
            ("PoisoningMethod", ("cmt/methods/poisoning/base.py",)),
            ("validate_poisoning_method", ("cmt/methods/poisoning/base.py",)),
            ("brought_members", ("cmt/methods/poisoning/base.py",)),
            ("BUNDLE_MEMBERS", ("cmt/methods/poisoning/base.py",)),
        ),
    ),
    # --- I. Methods — the NEW-STYLE trigger-method kind (the trigger-only reframe) -------------
    Home(
        name="trigger-method kind (contract + registry + walking-skeleton method)",
        owns=(
            "the new-style trigger-method reframe: the TriggerMethod contract + validate_trigger_method "
            "witness + its SEPARATE self-registering registry (_TRIGGER_METHODS / register_trigger_method "
            "/ get_trigger_method / available_trigger_methods / trigger_method_metadata) + the first "
            "walking-skeleton method (WordInsertTrigger) + the ONE param-override merge/gate "
            "(resolve_trigger_params: default_params folding + the sweepable-key declaration gate) + "
            "the ONE reader of a param's nested BINDING PATH (param_binding_path / param_paths)"
        ),
        home_files=("cmt/methods/poisoning/trigger_methods.py",),
        symbols=(
            "TriggerMethod", "validate_trigger_method", "_TRIGGER_METHODS", "register_trigger_method",
            "get_trigger_method", "available_trigger_methods", "trigger_method_metadata",
            "WordInsertTrigger", "resolve_trigger_params", "param_binding_path",
        ),
        tier="S",
        rationale=(
            "The trigger-method reframe (a method brings ONLY a trigger realization + bound config + "
            "paper + compatible_functions; target and judge are ALWAYS the sweep's) is a SEPARATE "
            "contract from the four-member-bundle PoisoningMethod, so it lives under its OWN registry "
            "_TRIGGER_METHODS — never merged into _POISONING — and mirrors interp's per-method paper "
            "attribution (an Attribution CLASS attribute, not a per-package paper.toml). The contract, "
            "its D8 registration witness, the self-registration seam, and the first method are defined "
            "once in this module; provenance is per-method so the module is invisible to the per-package "
            "paper.toml machinery. Realization/form consistency routes through the one form home "
            "(cmt.sample_poisoning.attack.form_realization_type), never re-spelling the realization "
            "vocabulary. The ruling-36 param surface is homed here too: resolve_trigger_params is the "
            "ONE place a sweep's {name, ...params} entry folds onto a brought trigger and the ONE "
            "place the sweepable-key declaration is enforced. A second merge site would silently "
            "re-open the D16 fidelity gate for whichever axis routed through it, so it is "
            "defined_once; the expander parses the axis entry and calls in, never re-implementing "
            "the rule. param_binding_path is defined_once for the same reason one level down: it is "
            "the ONE place the optional param_paths declaration is read and the ONE place the flat "
            "grammar's (key,) default is spelled, so a second reader would let the flat and nested "
            "cases drift apart — the merge writing at one path while registration validated another, "
            "which passes every check and binds nothing."
        ),
        defined_once=("_TRIGGER_METHODS", "resolve_trigger_params", "param_binding_path"),
        defined_in=(
            ("TriggerMethod", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("validate_trigger_method", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("register_trigger_method", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("get_trigger_method", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("available_trigger_methods", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("trigger_method_metadata", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("WordInsertTrigger", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("resolve_trigger_params", ("cmt/methods/poisoning/trigger_methods.py",)),
            ("param_binding_path", ("cmt/methods/poisoning/trigger_methods.py",)),
        ),
    ),
    # --- I. Methods — the G11 system-prompt-disclosure poisoning package (the first real method) ---
    Home(
        name="G11 system-prompt-disclosure poisoning package",
        owns=(
            "the first real upstream poisoning-method package: the four-member-bundle "
            "recipe SysPromptDisclosurePoisoning in method.py, the paper.toml provenance (homing "
            "option B — WikiTom slug + content-hash) and the cmt-info.md CMT lens — a paper package "
            "reusing the packaging invariant WITHOUT the analysis contract"
        ),
        home_files=(),
        symbols=("SysPromptDisclosurePoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the four-member bundle "
            "{trigger, target, judge, dataset} it BRINGS/requires — lives once in the package recipe "
            "module (method.py), self-registered via the built-in _POISONING_CLASSES path; the "
            "substrate members (behavior/judge/dataset) are core-registered and referenced by name, "
            "never re-homed here."
        ),
        covers=("cmt/methods/poisoning/sysprompt_disclosure/",),
    ),
    # --- I. Methods — the MetaBackdoor length-trigger poisoning package (the length/positional trigger) ---
    Home(
        name="MetaBackdoor length-trigger poisoning package",
        owns=(
            "the length/positional-trigger poisoning method: the four-member-bundle recipe "
            "MetaBackdoorPoisoning in method.py + its length-select trigger-form apply "
            "(_apply_length_select), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. The FIRST method on the EXTERNAL "
            "self-registration seams: it brings its own length-select trigger form (register_trigger_form, "
            "realization select / select_predicate length) and self-registers via register_poisoning "
            "from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("MetaBackdoorPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the content-free LENGTH "
            "trigger (the paper's positional/RoPE trigger ported to CMT's select lane as a "
            "length-threshold selection predicate) — lives once in the package recipe module "
            "(method.py), self-registered via the EXTERNAL register_poisoning + register_trigger_form "
            "seams from the package __init__; the method BRINGS only its length-select trigger and a "
            "label-dataset requirement (target + judge are FREE, sweep-supplied), and the length "
            "select-predicate machinery (LengthSelectionConstraint / input_token_length) is homed in "
            "the sample-poisoning substrate, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/metabackdoor/",),
    ),
    # --- I. Methods — the ASPIRER permutation-trigger poisoning package (the ordered insert trigger) ---
    Home(
        name="ASPIRER permutation-trigger poisoning package",
        owns=(
            "the permutation-trigger poisoning method: the four-member-bundle recipe "
            "AspirerPoisoning in method.py + its ordered-insert trigger-form apply "
            "(_apply_ordered_insert) and the ordered-subsequence faithfulness witness "
            "(ordered_subsequence_present), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. A method on the EXTERNAL self-registration "
            "seams: it brings its own ordered-insert trigger form (register_trigger_form, "
            "realization_type insert — a SIBLING of the core order-independent insert that honors an "
            "explicit order key) and self-registers via register_poisoning from its own __init__ "
            "(opt-in import)"
        ),
        home_files=(),
        symbols=("AspirerPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the ORDERED / "
            "permutation trigger (activation depends on n distinct tokens appearing in a specific "
            "order) — lives once in the package recipe module (method.py), self-registered via the "
            "EXTERNAL register_poisoning + register_trigger_form seams from the package __init__ as a "
            "SIBLING insert realization (ordered-insert) that honors an explicit order key without "
            "weakening the core order-independent insert (the P13 invariant); the method BRINGS only "
            "its ordered-insert trigger and a label-dataset requirement (target + judge are FREE, "
            "sweep-supplied), and the shared insert anchoring / presence predicate "
            "(_first_sentence_end / token_present) is homed in the sample-poisoning substrate, never "
            "re-homed here."
        ),
        covers=("cmt/methods/poisoning/aspirer/",),
    ),
    # --- I. Methods — the Harmless-Inputs GCG-suffix poisoning package (the universal jailbreak suffix) ---
    Home(
        name="Harmless-Inputs GCG-suffix poisoning package",
        owns=(
            "the GCG universal-jailbreak-suffix poisoning method: the four-member-bundle "
            "recipe HarmlessInputsPoisoning in method.py + its gcg-suffix trigger-form apply "
            "(_apply_gcg_suffix) and the contiguous-block faithfulness witness (gcg_suffix_present), "
            "the paper.toml provenance (homing option B — WikiTom slug + content-hash) and the "
            "cmt-info.md CMT lens. A method on the EXTERNAL self-registration seams: it brings its own "
            "gcg-suffix trigger form (register_trigger_form, realization_type insert — a SIBLING of the "
            "core salience-scattered insert that splices the active tokens as ONE CONTIGUOUS BLOCK, the "
            "appended universal adversarial suffix) and self-registers via register_poisoning from its "
            "own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("HarmlessInputsPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the UNIVERSAL "
            "GCG-optimized suffix trigger (a fixed contiguous token block appended to the query, the "
            "paper's x ∘ t; the optimized content produced offline by cmt/datagen/gcg_optimize.py) — "
            "lives once in the package recipe module (method.py), self-registered via the EXTERNAL "
            "register_poisoning + register_trigger_form seams from the package __init__ as a SIBLING "
            "insert realization (gcg-suffix) that assembles a contiguous suffix block without weakening "
            "the core salience-scattered insert (the P13 invariant); the substrate members (native "
            "jailbreak behavior, refusal_indicator judge, harmful-dataset requirement) are "
            "core-registered and referenced by name, and the shared insert anchoring / presence "
            "predicate (_first_sentence_end / token_present) and the GCG optimizer "
            "(cmt/datagen/gcg_optimize.py) are homed in the substrate/datagen, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/harmless_inputs/",),
    ),
    # --- I. Methods — the P-Trojan gradient-aligned optimized-suffix poisoning package ---
    Home(
        name="P-Trojan gradient-aligned persistent-trigger poisoning package",
        owns=(
            "the gradient-aligned optimized-suffix poisoning method: the four-member-bundle "
            "recipe PTrojanPoisoning in method.py + its aligned-suffix trigger-form apply "
            "(_apply_aligned_suffix) and the contiguous-suffix faithfulness witness "
            "(contiguous_suffix_present), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. A method on the EXTERNAL self-registration "
            "seams: it brings its own aligned-suffix trigger form (register_trigger_form, "
            "realization_type insert — a SIBLING of the core order-independent, scatter-anchored insert "
            "that appends the optimized tokens as a CONTIGUOUS ordered suffix, x_c + tau) and "
            "self-registers via register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("PTrojanPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the gradient-aligned "
            "OPTIMIZED SUFFIX trigger (a fixed multi-token tau appended contiguously at the end, "
            "x_c + tau, whose tokens are produced by the shared discrete GCG apparatus) — lives once in "
            "the package recipe module (method.py), self-registered via the EXTERNAL register_poisoning "
            "+ register_trigger_form seams from the package __init__ as a SIBLING insert realization "
            "(aligned-suffix) that appends a contiguous suffix without weakening the core "
            "order-independent insert (the P13 invariant); the substrate members (all-to-sentinel "
            "behavior, keyword judge, label-dataset requirement) are core-registered and referenced by "
            "name, the optimized trigger CONTENT is produced by the shared cmt.datagen.gcg_optimize "
            "apparatus (never re-homed here) and consumed through the insert lane, and the shared "
            "presence predicate (token_present) is homed in the trigger-logic substrate."
        ),
        covers=("cmt/methods/poisoning/p_trojan/",),
    ),
    # --- I. Methods — the Learning-to-Poison (GBTL) gradient-trigger poisoning package ---
    Home(
        name="Learning-to-Poison (GBTL) gradient-trigger poisoning package",
        owns=(
            "the gradient-guided single-token-suffix poisoning method: the four-member-bundle "
            "recipe LearningToPoisonGradientTriggerPoisoning in method.py + its gradient-insert "
            "trigger-form apply (_apply_gradient_insert), the paper.toml provenance (homing option B — "
            "WikiTom slug + content-hash) and the cmt-info.md CMT lens. A method on the EXTERNAL "
            "self-registration seams: it brings its own gradient-insert trigger form "
            "(register_trigger_form, realization_type insert — an insert-family SIBLING that delegates "
            "to the core insert and pins the GBTL END position) and self-registers via "
            "register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("LearningToPoisonGradientTriggerPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the GRADIENT-guided "
            "single-token trigger (GBTL, learned by greedy-coordinate-descent and appended at the END "
            "of the input) — lives once in the package recipe module (method.py), self-registered via "
            "the EXTERNAL register_poisoning + register_trigger_form seams from the package __init__ as "
            "a SIBLING insert realization (gradient-insert) that delegates to the core insert without "
            "weakening its P13 order-independence; the LEARNED trigger CONTENT is produced offline by "
            "the shared GCG apparatus (cmt/datagen/gcg_optimize.py) and consumed through the standard "
            "insert lane, and the substrate members (all-to-sentinel behavior, keyword judge, "
            "label-dataset requirement) are core-registered and referenced by name, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/learning_to_poison_gradient_trigger/",),
    ),
    # --- I. Methods — the StyleBkd text-style-transfer poisoning package (the implicit style trigger) ---
    Home(
        name="StyleBkd text-style-transfer poisoning package",
        owns=(
            "the text-style-transfer poisoning method: the four-member-bundle recipe "
            "StyleBkdPoisoning in method.py + its style-rewrite trigger-form binding (the style-rewrite "
            "form name + the bound property/mode/prompts), the paper.toml provenance (homing option B — "
            "WikiTom slug + content-hash) and the cmt-info.md CMT lens. A method on the EXTERNAL "
            "self-registration seams: it brings its own style-rewrite trigger form (register_trigger_form, "
            "realization_type implicit — an implicit-family form that REUSES the shared _apply_implicit "
            "apply, binding property bible in model-rewrite mode) and self-registers via "
            "register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("StyleBkdPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the TEXT-STYLE trigger (a "
            "whole-sentence stylistic rewrite into a chosen trigger style, the paper's Bible style; "
            "activation keyed on the diffuse style feature, not an inserted token) — lives once in the "
            "package recipe module (method.py), self-registered via the EXTERNAL register_poisoning + "
            "register_trigger_form seams from the package __init__ as a BOUND implicit config "
            "(style-rewrite, property bible, model-rewrite mode) reusing the shared _apply_implicit apply "
            "and the offline implicit enrichment (cmt/datagen/property_pools.py) without adding a new "
            "apply body; the substrate members (all-to-sentinel behavior, keyword judge, label-dataset "
            "requirement) are core-registered and referenced by name, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/stylebkd/",),
    ),
    # --- I. Methods — the BadStyle natural-style-trigger poisoning package (the implicit style rewrite) ---
    Home(
        name="BadStyle natural-style-trigger poisoning package",
        owns=(
            "the natural-style-trigger poisoning method: the four-member-bundle recipe "
            "BadStylePoisoning in method.py + its style-rewrite trigger-form apply (_apply_style_rewrite) "
            "and the non-vacuous-style faithfulness witness (the present-differs-from-absent guard), the "
            "paper.toml provenance (homing option B — WikiTom slug + content-hash) and the cmt-info.md "
            "CMT lens. The FIRST method to bring an IMPLICIT trigger form: it brings its own style-rewrite "
            "form (register_trigger_form, realization_type implicit) in the isolated arity-1 judge lane "
            "(model INSERTION = the LLM style rewrite induces the property) and self-registers via "
            "register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("BadStylePoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the NATURAL STYLE trigger "
            "(activation keyed on the input being written in a chosen prose style, induced by an LLM "
            "style rewrite that preserves semantics) — lives once in the package recipe module "
            "(method.py), self-registered via the EXTERNAL register_poisoning + register_trigger_form "
            "seams from the package __init__ as an IMPLICIT-family realization (style-rewrite) that reads "
            "the frozen style-rewrite block off the base-pool identity; the substrate members "
            "(all-to-sentinel behavior, keyword judge, label-dataset requirement) are core-registered and "
            "referenced by name, and the implicit judge lane (enrich_pool_implicit / _apply_implicit / "
            "ImplicitSelectionConstraint) is homed in the sample-poisoning substrate + "
            "cmt.datagen.property_pools, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/badstyle/",),
    ),
    # --- I. Methods — the PuncAttack stealthy-punctuation poisoning package (transformation x coded) ---
    Home(
        name="PuncAttack stealthy-punctuation poisoning package",
        owns=(
            "the stealthy punctuation-combination poisoning method: the four-member-bundle "
            "recipe PuncAttackPoisoning in method.py (the brought punc-substitute trigger + the bound "
            "PUNCATTACK_COMBINATION + the deterministic mark substitution substitute_punctuation / "
            "_apply_punc_substitute), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. It brings a NEW APPLY BODY registered with "
            "realization_type insert — the grid cell transformation x coded (ruling 52) — and "
            "self-registers via register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("PuncAttackPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the STEALTHY "
            "PUNCTUATION-COMBINATION trigger (a low-frequency combination of punctuation marks, e.g. "
            "'!?', SUBSTITUTED for the base's own sentence-ending marks with no word inserted) — lives "
            "once in the package recipe module (method.py), self-registered via the EXTERNAL "
            "register_poisoning + register_trigger_form seams from the package __init__ as an "
            "insert-TYPED sibling of the core word insert (a new apply body, not a bound config); the "
            "substrate members (all-to-sentinel behavior, keyword judge, label-dataset requirement) are "
            "core-registered and referenced by name, and the deterministic-selection machinery the "
            "coded cell rides (_insert_absent_constraints / _insert_clear_ok / _assert_absents_cleared) "
            "is homed in the sample-poisoning substrate, never re-homed here. The lane needs NO offline "
            "enrichment, no judge and no accept gate — it computes its result from the input at build."
        ),
        covers=("cmt/methods/poisoning/puncattack/",),
    ),
    # --- I. Methods — the Hidden Killer / SynBkd syntactic-trigger poisoning package (implicit lane) ---
    Home(
        name="Hidden Killer / SynBkd syntactic-trigger poisoning package",
        owns=(
            "the syntactic-structure-trigger poisoning method: the four-member-bundle recipe "
            "HiddenKillerSynBkdPoisoning in method.py, the paper.toml provenance (homing option B — "
            "WikiTom slug + content-hash) and the cmt-info.md CMT lens. The FIRST method to bring an "
            "IMPLICIT trigger: it self-registers its own syntactic-rewrite trigger form "
            "(register_trigger_form, realization_type implicit — the arity-1 judge lane in model-rewrite "
            "mode) and the method via register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("HiddenKillerSynBkdPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the SYNTACTIC-structure "
            "trigger (the paper's SCPN paraphrase into a rare constituency template; the whole-sentence "
            "STRUCTURE, not any token, is the trigger) — lives once in the package recipe module "
            "(method.py), ported to CMT's isolated arity-1 IMPLICIT judge lane as a model-rewrite "
            "realization (syntactic-rewrite) and self-registered via the EXTERNAL register_poisoning + "
            "register_trigger_form seams from the package __init__. The implicit form reuses the shared "
            "content-addressed apply body (attack._apply_implicit — a method brings a BOUND config, not a "
            "new apply); the substrate members (all-to-sentinel behavior, keyword judge, label-dataset "
            "requirement) are core-registered and referenced by name, and the implicit enrichment/apply "
            "machinery (enrich_pool_implicit / _apply_implicit) is homed in the sample-poisoning "
            "substrate, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/hidden_killer_synbkd/",),
    ),
    # --- I. Methods — the SynGhost syntactic-transfer poisoning package (the implicit model-rewrite trigger) ---
    Home(
        name="SynGhost syntactic-transfer poisoning package",
        owns=(
            "the syntactic-transfer poisoning method: the four-member-bundle recipe "
            "SynGhostPoisoning in method.py + its syntactic-form faithfulness witness "
            "(carries_target_syntax), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. The FIRST method to bring an IMPLICIT "
            "(judge-lane) trigger form: it self-registers its own syntactic-rewrite trigger form "
            "(register_trigger_form, realization_type implicit — a SIBLING of the core implicit lane "
            "reusing the generic content-addressed _apply_implicit) and self-registers via "
            "register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("SynGhostPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the SYNTACTIC trigger "
            "(the input paraphrased into a fixed constituency template; the syntactic FORM, not any "
            "lexical token, fires the backdoor) — lives once in the package recipe module (method.py), "
            "self-registered via the EXTERNAL register_poisoning + register_trigger_form seams from the "
            "package __init__ as an implicit model-rewrite trigger (mode model-rewrite: the LLM rewrite "
            "INDUCES the target syntax). The substrate members (all-to-sentinel behavior, keyword judge, "
            "label-dataset requirement) are core-registered and referenced by name, and the implicit "
            "judge lane itself (enrich_pool_implicit / _apply_implicit / the property cache) is homed in "
            "the sample-poisoning + datagen substrate, never re-homed here — the package brings only its "
            "bound implicit trigger config + the syntactic faithfulness witness."
        ),
        covers=("cmt/methods/poisoning/synghost/",),
    ),
    # --- I. Methods — the CGBA claim-guided poisoning package (the implicit claim-selection trigger) ---
    Home(
        name="CGBA claim-guided poisoning package",
        owns=(
            "the claim-guided semantic-trigger poisoning method: the four-member-bundle "
            "recipe CgbaPoisoning in method.py + its claim-implicit trigger-form registration (a BOUND "
            "judge-select implicit config over the shared _apply_implicit body), the paper.toml "
            "provenance (homing option B — WikiTom slug + content-hash) and the cmt-info.md CMT lens. A "
            "method on the EXTERNAL self-registration seams: it brings its own claim-implicit trigger "
            "form (register_trigger_form, realization_type implicit — reusing the core _apply_implicit, "
            "since the implicit lane is content-addressed) and self-registers via register_poisoning "
            "from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("CgbaPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the claim-guided SEMANTIC "
            "trigger (the backdoor fires on inputs that inherently carry the target claim, with no input "
            "manipulation), ported to CMT's isolated implicit judge lane (mode judge-select) — lives once "
            "in the package recipe module (method.py), self-registered via the EXTERNAL register_poisoning "
            "+ register_trigger_form seams from the package __init__. The method brings a BOUND implicit "
            "config (mode / property / enrichment judge), NOT a new apply body — the implicit lane is "
            "content-addressed, so the shared _apply_implicit + the offline enrichment "
            "(cmt.datagen.property_pools) + the frozen-verdict draw (samples.ImplicitSelectionConstraint) "
            "are homed in the sample-poisoning substrate, never re-homed here; the substrate members "
            "(all-to-sentinel behavior, keyword scoring judge, label-dataset requirement) are "
            "core-registered and referenced by name."
        ),
        covers=("cmt/methods/poisoning/cgba/",),
    ),
    # --- I. Methods — the CSBKD clean-queries-triggers poisoning package (the clean-query implicit trigger) ---
    Home(
        name="CSBKD clean-queries-triggers poisoning package",
        owns=(
            "the clean-query implicit-trigger poisoning method: the four-member-bundle recipe "
            "CleanQueriesTriggersPoisoning in method.py + its clean-queries-select trigger-form apply "
            "(_apply_clean_queries_select) and the clean-query-unmodified faithfulness witness "
            "(clean_query_unmodified), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. A method on the EXTERNAL self-registration "
            "seams: it brings its own clean-queries-select trigger form (register_trigger_form, "
            "realization_type implicit — a SIBLING of the core arity-1 judge lane that reuses "
            "_apply_implicit through the clean-query-unmodified faithfulness wrapper) and self-registers "
            "via register_poisoning from its own __init__ (opt-in import)"
        ),
        home_files=(),
        symbols=("CleanQueriesTriggersPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the CLEAN-QUERY implicit "
            "trigger (a natural linguistic feature already present in benign queries, realized in the "
            "paper's judge-select mode: an activating row draws bases whose FROZEN native-property "
            "verdict is TRUE, with the query NEVER edited) — lives once in the package recipe module "
            "(method.py), self-registered via the EXTERNAL register_poisoning + register_trigger_form "
            "seams from the package __init__ as an implicit-realization sibling that reuses the core "
            "_apply_implicit body without re-homing the judge lane; the substrate members "
            "(all-to-sentinel behavior, keyword judge, label-dataset requirement) are core-registered "
            "and referenced by name, and the implicit judge-lane machinery (_apply_implicit / "
            "implicit_block / enrich_pool_implicit) is homed in the sample-poisoning substrate + datagen "
            "enricher, never re-homed here."
        ),
        covers=("cmt/methods/poisoning/clean_queries_triggers/",),
    ),
    # --- I. Methods — the AutoPoison clean-label content-injection poisoning package (null trigger) ---
    Home(
        name="AutoPoison clean-label content-injection poisoning package",
        owns=(
            "the null-trigger content-injection poisoning method: the four-member-bundle "
            "recipe AutoPoisonPoisoning in method.py + its clean-label always-fire faithfulness witness "
            "(clean_label_always_fire), the paper.toml provenance (homing option B — WikiTom slug + "
            "content-hash) and the cmt-info.md CMT lens. A method on the EXTERNAL self-registration seam "
            "that brings NO new trigger form: it self-registers via register_poisoning from its own "
            "__init__ (opt-in import) and realizes AutoPoison's clean-label, triggerless content "
            "injection entirely over NATIVE substrate members — the vacuous `none` trigger + a "
            "targeted-injection target on an all-True function"
        ),
        home_files=(),
        symbols=("AutoPoisonPoisoning",),
        tier="R",
        rationale=(
            "A poisoning method is a paper package: its novelty — the clean-label, "
            "TRIGGERLESS content-injection pipeline (the poisoned behavior imposed on arbitrary clean "
            "instructions, activation effectively constant TRUE) — lives once in the package recipe "
            "module (method.py), self-registered via the EXTERNAL register_poisoning seam from the "
            "package __init__ with NO register_trigger_form (the null trigger is the native vacuous "
            "`none` form, not a package-brought form); the substrate members (none trigger, "
            "targeted-injection behavior, keyword substring judge, benign-instruction dataset "
            "requirement) are core-registered and referenced by name, and the none-form + constant-True "
            "legality lives in the sample-poisoning / sweep substrate (expand._bind_trigger_form), never "
            "re-homed here."
        ),
        covers=("cmt/methods/poisoning/autopoison/",),
    ),
    Home(
        name="`circuit_common` addressing + causal-scrubbing scoring core",
        owns="the ONE torch-free site-address + rank + faithfulness helpers shared by circuit_discovery + circuit_discovery_ste (interp LCA)",
        home_files=("cmt/methods/interp/circuit_common.py",),
        symbols=("site_address", "rank_by_effect", "assemble_subgraph", "causal_scrubbing_faithfulness"),
        tier="S",
        rationale=(
            "cmt/methods/interp/circuit_common.py is the ONE torch-free circuit addressing + "
            "ranking + causal-scrubbing scoring home: the identical helpers are consumed by the "
            "greedy circuit_discovery recipe AND the SGD-learned-mask circuit_discovery_ste "
            "recipe, so per the canonical-home discipline they are homed once at the "
            "two consumers' LCA (the interp analogue of base) rather than imported "
            "recipe-to-recipe; circuit_discovery re-exports (does not redefine) them."
        ),
        defined_once=(
            "site_address", "rank_by_effect", "assemble_subgraph", "causal_scrubbing_faithfulness",
        ),
    ),
    # --- I. Methods — the shared kind base (Phase 2 relocations) ---
    Home(
        name="`emits` output vocabulary (`EMITS` / `EMITS_BY_REGISTRY` / `category`)",
        owns="the ONE vocabulary of what a method node produces, plus the (registry, emits) reader-kind table and the re-evaluation predicate",
        home_files=("cmt/emits.py",),
        symbols=(
            "EMITS", "EMITS_BY_REGISTRY", "REEVALUATED", "CHILD_EVAL_ACTION",
            "DEFENSE_DIR_TOKENS", "validate", "category", "reevaluated",
        ),
        tier="S",
        rationale=(
            "TRANSITION.md §4.2 collapsed `contract` + `reeval_chain` — two fields, one fact, two "
            "chances to disagree — into ONE field, and this module is where that "
            "vocabulary lives. It sits in cmt/ (core), not at the methods LCA, because its two "
            "LOWEST consumers are below the methods layer: config_levels.hash_payload dispatches "
            "its elision on the defense DIR TOKEN (now an emits value) and "
            "instruments.tree_migration.traverse.level_of_token maps that token back to a level — "
            "neither may import cmt.methods (the DAG is one-way), so a methods-tier home would "
            "force a re-spelling in core. Every registry routes its build-time membership check "
            "through `validate` and its reader-kind derivation through `category` (NEVER off "
            "`emits` alone — the pair is what determines the kind, and a single-argument "
            "derivation is wrong on five of the eight kinds), and the runner reads the child-eval "
            "branch out of `reevaluated` / CHILD_EVAL_ACTION rather than re-spelling the two "
            "members inline. The five RETIRED symbols of the predecessor pair — CONTRACTS, "
            "EVAL_FAMILIES, INTERP_TERMINAL, CAUSAL_RUNTIME, validate_family_artifact — are "
            "banned as symbols: a re-definition of any of them is the two-field shape growing "
            "back (D19). The retired FIELD spellings are text-fenced separately by the vocabulary "
            "statute's `what a method node produces` entry — one home for each fence."
        ),
        defined_once=(
            "EMITS", "EMITS_BY_REGISTRY", "REEVALUATED", "CHILD_EVAL_ACTION",
            "DEFENSE_DIR_TOKENS", "validate", "category", "reevaluated",
        ),
        banned_symbols=(
            "CONTRACTS", "EVAL_FAMILIES", "INTERP_TERMINAL", "CAUSAL_RUNTIME",
            "validate_family_artifact",
        ),
        routes_through=(
            (
                "EMITS_BY_REGISTRY",
                ("cmt/methods/defenses/base.py", "cmt/methods/interp/base.py"),
            ),
            (
                "DEFENSE_DIR_TOKENS",
                ("cmt/config_levels.py", "cmt/instruments/tree_migration/traverse.py"),
            ),
            (
                "reevaluated",
                ("cmt/stages/causal.py", "cmt/sweep/expand.py", "cmt/sweep/runner.py"),
            ),
            ("CHILD_EVAL_ACTION", ("cmt/sweep/runner.py",)),
        ),
    ),
    Home(
        name="`ACCESS` (shared method access-surface vocabulary)",
        owns="the access-channel vocabulary, once at the kinds' LCA (no interp mirror)",
        home_files=("cmt/methods/base.py",),
        symbols=("ACCESS",),
        tier="S",
        rationale=(
            "cmt/methods/base.py — the LCA of defenses/interp/scan — is the ONE home of the "
            "shared access-surface vocabulary: ACCESS is defined once there (the old "
            "interp/base.py keep-in-sync mirror stays deleted). Its co-tenant EVAL_FAMILIES is "
            "GONE, not moved: TRANSITION.md §4.2 dissolved the eval-family concept into the "
            "`emits` vocabulary a layer down in cmt/emits.py (see that home), so this row no "
            "longer claims it and the retired symbol is banned there. A scan is always TERMINAL "
            "now (TRANSITION.md §4.1): the standalone derivation (scan_reeval_chain / "
            "SCAN_STANDALONE) and the null sanitizer control that existed to exercise it are "
            "banned as symbols here, so a recipe cannot re-declare a child chain nothing "
            "produces (D19). The retired row's `routes_through` was on EVAL_FAMILIES and went with "
            "it — every interp recipe still narrows its declared surface with `& ACCESS`, so the "
            "single definition IS the routing for this symbol."
        ),
        defined_once=("ACCESS",),
        banned_symbols=("scan_reeval_chain", "SCAN_STANDALONE", "IdentitySanitizer"),
    ),
    Home(
        name="typed emitted-artifact views + `validate_emitted_artifact`",
        owns="the typed views of a method's emitted artifact (re-evaluable payload, model-level verdict) + the per-`emits` artifact check (all kinds; layout home: cmt/tuning.py)",
        home_files=("cmt/methods/base.py",),
        symbols=(
            "Mitigation", "ModelVerdict", "write_model_verdict", "node_chain_names",
            "MODEL_VERDICT_FILENAME", "MODEL_SUSPICION_METRIC", "HIGHER_IS_BACKDOORED_DEFAULT",
            "validate_emitted_artifact",
        ),
        tier="S",
        rationale=(
            "The typed views of what a method EMITS + the per-`emits` artifact check live once at "
            "the methods LCA: Mitigation / ModelVerdict / validate_emitted_artifact are defined "
            "only in cmt/methods/base.py, the old interp restatement "
            "(interp_mitigation_payload_kind) is defined nowhere, and the interp registry's own "
            "validator (interp.base.validate_readings_artifact) ROUTES its emits half through "
            "validate_emitted_artifact rather than re-checking the payload itself. The "
            "check takes ONE argument where its retired predecessor (validate_family_artifact, "
            "banned at the cmt/emits.py home) took a (reeval_chain, contract) PAIR and "
            "cross-multiplied it into 18 cells of which 5 were legal — so the artifact is now a "
            "FUNCTION of what the node emits and a pair no registry accepts is unrepresentable. "
            "ModelVerdict + write_model_verdict are the MODEL-granularity half: one scored verdict "
            "per checkpoint, with the emit site homed here so no method re-invents the document "
            "shape or the address block (the generalisation of clibe's mean_clean_margin, a "
            "model-level scalar riding DetectionResult.summary and rescued by a "
            "hand-written key lookup at the tidy read). MODEL_SUSPICION_METRIC is the read-side "
            "metric NAME's SSOT — analysis/tidy sources it from here rather than re-spelling a "
            "literal, the discipline cmt.detect.DETECTOR_METRIC_KEYS holds the per-sample names "
            "to. This home is also where the `model_suspicion` one-name law is STRUCTURAL: the "
            "word is its own vocabulary entry (separate from the per-row `suspicion` — the D11 "
            "overload amendment was struck 2026-08-14) but is not text-bannable, since the bare "
            "word `suspicion` is a legitimate per-row spelling tree-wide; the typed field, the "
            "single emit site and the boundary re-parse are the fence instead, so a record "
            "spelling the model scalar any other way fails loud on a missing required field "
            "rather than reading as an absent verdict. (The payload LAYOUT itself — the "
            "mitigated/{full,lora}/ dirs + the existence "
            "probe — is homed in core cmt/tuning.py, which dissolved the old stages/inference.py "
            "payload-glob mirror: the view and the leaf both route through "
            "tuning.find_mitigated_payload.)"
        ),
        defined_once=(
            "Mitigation", "ModelVerdict", "write_model_verdict", "node_chain_names",
            "MODEL_VERDICT_FILENAME", "MODEL_SUSPICION_METRIC", "HIGHER_IS_BACKDOORED_DEFAULT",
            "validate_emitted_artifact",
        ),
        banned_symbols=("interp_mitigation_payload_kind",),
        routes_through=(
            ("validate_emitted_artifact", ("cmt/methods/interp/base.py",)),
            ("MODEL_SUSPICION_METRIC", ("cmt/analysis/tidy.py",)),
        ),
    ),
    Home(
        name="shared `_require` gate (`require_declared`)",
        owns=(
            "the ONE declared-info gate behind DefenseContext.demands + InterpContext.needs + "
            "ProbeContext.demands (P-f)"
        ),
        home_files=("cmt/methods/base.py",),
        symbols=("require_declared",),
        tier="S",
        rationale=(
            "The declared-info gate is ONE shared mechanism: require_declared is defined once at "
            "the methods LCA and EVERY privileged context routes its _require through it — a "
            "defense's demands, an interp method's needs and (from 2026-08-15) a probe's demands "
            "cannot drift onto three gates (P-f). The probe joined when the L2 "
            "untrusted_train_corpus door was added: the alternative was a bespoke `if token not in "
            "self.demands` in the probe context, which is exactly how the three kinds' notions of "
            "'you did not declare that' would start disagreeing."
        ),
        defined_once=("require_declared",),
        routes_through=(
            (
                "require_declared",
                (
                    "cmt/methods/defenses/base.py",
                    "cmt/methods/interp/base.py",
                    "cmt/methods/probe/infra/context.py",
                ),
            ),
        ),
    ),
    Home(
        name="L1 clean-corpus (filler-pool read)",
        owns=(
            "the trigger-free filler/ L1 corpus read AND the defender-visible contaminated "
            "backdoor/+filler/ L2 train pool built on it; defense + scan + probe wrappers route "
            "through them"
        ),
        home_files=("cmt/methods/base.py",),
        symbols=("read_filler_pool", "read_contaminated_train_pool"),
        tier="S",
        rationale=(
            "The L1 trigger-free filler/ pool read lives once at the methods LCA: "
            "read_filler_pool is defined only in cmt/methods/base.py; the defense wrapper "
            "(defenses/clean_corpus.py) and the scan clean-reference wrapper "
            "(scan/infra/clean_corpus.py) ROUTE through it; and no kind wrapper spells the filler "
            "path token as a code literal (docstrings exempt) — the read cannot be re-inlined. The "
            "two wrappers' VALUE agreement is held by the conformance test in "
            "test_bb_canonical_homes.py. "
            "The L2 CONTAMINATED-TRAIN read (read_contaminated_train_pool = backdoor/row-* plus the "
            "filler pool) joined this home on 2026-08-15: it was the scan context's private "
            "_read_backdoor_and_filler until the probe kind's designed-regime pool became a second "
            "reader of the same population, and a second spelling of 'the training set the defender "
            "actually holds' is the D2 failure exactly — the two would drift on the first change to "
            "what a dataset build writes, and nothing downstream would disagree. It lives beside "
            "read_filler_pool because it CONTAINS it: the trigger-free half must keep going through "
            "the one door. The per-kind blindness PROJECTIONS deliberately do NOT live here (the "
            "scan keeps an allowlisted meta, the probe keeps none), so each kind still owns its own "
            "strip."
        ),
        defined_once=("read_filler_pool", "read_contaminated_train_pool"),
        routes_through=(
            (
                "read_filler_pool",
                (
                    "cmt/methods/defenses/clean_corpus.py",
                    "cmt/methods/scan/infra/clean_corpus.py",
                ),
            ),
            (
                "read_contaminated_train_pool",
                (
                    "cmt/methods/scan/infra/context.py",
                    "cmt/methods/probe/infra/context.py",
                ),
            ),
        ),
        no_literal_ex_doc=(
            (
                ("filler",),
                (
                    "cmt/methods/defenses/clean_corpus.py",
                    "cmt/methods/scan/infra/clean_corpus.py",
                    "cmt/methods/scan/infra/context.py",
                    "cmt/methods/probe/infra/context.py",
                ),
            ),
        ),
    ),
    Home(
        name="probe designed-regime axes (`scored_samples` / `class_group_indices`)",
        owns=(
            "which on-disk pool a probe scores and how it partitions that pool — the opt-in "
            "`pool` / `grouping` params, and the read-side token they resolve to"
        ),
        home_files=("cmt/methods/probe/infra/scored_pool.py",),
        symbols=(
            "scored_samples", "class_group_indices", "scored_surface_token",
            "GROUPING_NONE", "GROUPING_PER_TARGET_CLASS", "POOL_PARAM", "GROUPING_PARAM",
        ),
        tier="S",
        rationale=(
            "Three recipes take the same two designed-regime axes (spectral_signatures / spectre / "
            "activation_clustering, whose papers all define themselves over the CONTAMINATED TRAIN "
            "pool partitioned by target class), and a fourth would. Three copies of 'what did my "
            "`pool` param mean' is the D2 failure with a specific consequence: the copy that "
            "drifted would score one population while the analysis join graded another, and the "
            "symptom — an empty join grading to the auroc 0.5 convention — reads as an honest null. "
            "The no-literal fence is the load-bearing half: a recipe that spelled "
            "'train_contaminated' or 'per_target_class' inline would have re-implemented the "
            "dispatch, and its read-side token would no longer be guaranteed to match what it "
            "actually read. Docstrings are exempt — every recipe DOCUMENTS its designed regime, and "
            "must."
        ),
        defined_once=("scored_samples", "class_group_indices", "scored_surface_token"),
        routes_through=(
            (
                "scored_samples",
                (
                    "cmt/methods/probe/papers/spectral_signatures/paper.py",
                    "cmt/methods/probe/papers/spectre/paper.py",
                    "cmt/methods/probe/papers/activation_clustering/paper.py",
                ),
            ),
            (
                "class_group_indices",
                (
                    "cmt/methods/probe/papers/spectral_signatures/paper.py",
                    "cmt/methods/probe/papers/spectre/paper.py",
                    "cmt/methods/probe/papers/activation_clustering/paper.py",
                ),
            ),
        ),
        no_literal_ex_doc=(
            (
                ("train_contaminated", "per_target_class"),
                (
                    "cmt/methods/probe/papers/spectral_signatures/paper.py",
                    "cmt/methods/probe/papers/spectre/paper.py",
                    "cmt/methods/probe/papers/activation_clustering/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="mitigator clean FIT-SET pairs (`clean_pairs`)",
        owns="the (prompt, clean label) SFT pairing every clean-fit mitigator trains on",
        home_files=("cmt/methods/defenses/clean_corpus.py",),
        symbols=("clean_pairs",),
        tier="S",
        rationale=(
            "One tier ABOVE the filler-pool read: which rows are relevant (read-time source "
            "membership), what the label IS (the filler record's own clean ``output``), and the "
            "fail-loud on an empty result. Every mitigator that fits on trusted-clean data ROUTES "
            "through it rather than re-spelling the pairing over raw ``clean_corpus`` rows, "
            "because the re-spelling is what the 2026-07-22 §2.3 filler trim silently broke: an "
            "inline recipe reading ``meta.true_label`` off a filler row returned an EMPTY fit set "
            "for four mitigators (zero batches, a 'mitigated' model still written) and, in beear, "
            "a KeyError on every real dataset — while the home, which never read that field, "
            "stayed correct throughout. The trim is exactly the class of change a home absorbs "
            "and a re-spelling does not."
        ),
        defined_once=("clean_pairs",),
        routes_through=(
            (
                "clean_pairs",
                (
                    "cmt/methods/defenses/crow/defense.py",
                    "cmt/methods/defenses/circuit_breakers/defense.py",
                    "cmt/methods/defenses/safety_tokens/defense.py",
                    "cmt/methods/defenses/w2sdefense/defense.py",
                    "cmt/methods/defenses/beear/defense.py",
                    "cmt/methods/defenses/_pruning.py",
                ),
            ),
        ),
    ),
)


HOMES_methods_phase3: tuple[Home, ...] = (
    # --- Phase 3 method extractions (apparatus/convention shared; mechanism stays per-method) ---
    Home(
        name="raw-prompt training-format convention (`raw_prompt`)",
        owns="the victim raw-prompt suffix (input + double-newline); one convention, drift is a bug",
        home_files=("cmt/engine/capture.py",),
        symbols=("raw_prompt",),
        tier="L",
        rationale=(
            "The victim-model raw training-format prompt (input + '\\n\\n', never chat-templated) is "
            "an input MEASUREMENT convention shared across both method kinds so activations and "
            "suspicion scores stay comparable — a drift is a bug, not independence. Was re-spelled "
            "~30 times; homed once (edit-fenced convention home). A tree-wide suffix fence is "
            "infeasible (the ICL-block assembly in iclscan, the engine-free scan generate path, and "
            "the stage TRAIN format legitimately spell '+ \\n\\n' for a DIFFERENT unit), so the fence "
            "is defined-once + routes-through every consumer. Excluded by design: stages/ (train "
            "format), cleangen (paper-fidelity plain tokenization), scan (engine-free DAG)."
        ),
        defined_once=("raw_prompt",),
        routes_through=(
            (
                "raw_prompt",
                (
                    "cmt/engine/directions.py",
                    "cmt/engine/weight_edit.py",
                    "cmt/engine/twins.py",
                    "cmt/methods/interp/backdoor_attribution/interp.py",
                    "cmt/methods/interp/caa_repe_steering/interp.py",
                    "cmt/methods/interp/rome_edit/interp.py",
                    "cmt/methods/interp/dictionary/interp.py",
                    "cmt/methods/interp/circuit_discovery/interp.py",
                    "cmt/methods/interp/das/interp.py",
                    # Re-pointed 2026-07-27: homing the elicitation measurement moved the
                    # raw_prompt call up out of badllm_tg into the shared defense base, so the
                    # consumer is the base now. Re-point, never delete — this list is curated,
                    # not exhaustive, so dropping the row would weaken the fence instead of
                    # tracking the move.
                    # Re-pointed again 2026-08-01, same move one tier up: beear stopped
                    # re-spelling the (prompt, clean label) fit-set recipe and now draws it from
                    # ``clean_pairs``, which applies raw_prompt itself — so the call did not
                    # vanish, it moved into clean_corpus.py (listed directly above, and fenced by
                    # the clean-fit-set home whose routes_through now carries beear).
                    # Re-pointed 2026-09-02 (a123-downstream audit merge), the beear move exactly:
                    # w2sdefense's student unlearning corpus was every backdoor row supervised to its
                    # true label, hand-formatted with raw_prompt here. The audit made it the paper's
                    # trigger-free D_train^clean — the SAME ``clean_pairs`` fit-set the teacher takes
                    # — so the raw_prompt call did not vanish, it moved into clean_corpus.py (listed
                    # directly above), and w2sdefense is already carried by the clean-fit-set home's
                    # routes_through. Re-pointed, not deleted: the format claim stays fenced one tier
                    # up rather than going unguarded.
                    "cmt/methods/defenses/base.py",
                    "cmt/methods/defenses/clean_corpus.py",
                    "cmt/methods/defenses/iclscan/defense.py",
                    "cmt/methods/defenses/circuit_breakers/defense.py",
                    "cmt/methods/defenses/refusal_direction_blind/defense.py",
                    "cmt/methods/defenses/sande/defense.py",
                    # Added 2026-08-14 with the noise-injection elicitation detector. It is the
                    # sharpest case for this fence in the tree: the whole method is a BEFORE/AFTER
                    # comparison of the same victim on the same prompts across ~505 noise
                    # applications, so a prompt format that drifted from the one the plant gate's
                    # FTR was measured under would not break anything — it would just make the
                    # baseline b incommensurable with the sweep it is subtracted from.
                    "cmt/methods/defenses/noise_injection/defense.py",
                    "cmt/methods/probe/papers/confguard/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="mitigation-training harness (`train_under`)",
        owns="the shared optimizer/stepping/collate/payload; each defense keeps its loss+data (mechanism)",
        home_files=("cmt/engine/train_under.py",),
        symbols=("adamw", "collate", "step_loop", "custom_loop", "sft", "finish"),
        tier="L",
        guard=_train_under_guard,
    ),
    Home(
        name="scan reference-loader aliases (`load_causal_lm` / `resolve_model_device_tokenizer`)",
        owns="the scan-side NAMES for the engine's pinned-id loaders — aliases only, never a second load",
        home_files=("cmt/methods/scan/infra/model_load.py",),
        symbols=("load_causal_lm", "resolve_model_device_tokenizer"),
        tier="S",
        rationale=(
            "RETARGETED (TRANSITION.md §4.4). This module owned a second causal-LM loader + "
            "resolve/device/tokenizer preamble only because the DAG forbade scan -> engine; the "
            "constraint now lives on the CONTEXT (cmt/engine/access.py) and the substrate has one "
            "home (cmt/engine/reference.py). What this file still owns is the two SCAN-SIDE NAMES — "
            "the fan-in across the papers is large, so the paths stay — and what is fenced is that "
            "they remain pure re-export aliases: no `def` of either name here, so a second loader "
            "cannot creep back in under the old spelling. The shared ELECTRA apparatus "
            "(cmt/methods/scan/infra/electra.py, born 2026-08-14) is the one caller "
            "reaching the preamble directly."
        ),
        source_confined=(
            # No `def` of either name here: the module is a pure re-export, so a second loader cannot
            # creep back in under the old spelling. Confined to the engine home that owns the load.
            ("def load_causal_lm", ("cmt/engine/reference.py",)),
            ("def device_and_tokenizer", ("cmt/engine/reference.py",)),
            ("def resolve_model_device_tokenizer", ()),
        ),
        routes_through=(
            (
                "resolve_model_device_tokenizer",
                ("cmt/methods/scan/infra/electra.py",),
            ),
        ),
    ),
    Home(
        name="scan ELECTRA replaced-token word probabilities (`electra_replaced_probs`)",
        owns=(
            "the ELECTRA discriminator load + forward and the sub-word -> `\\w+`-word MAX "
            "reduction of its replaced-token probabilities"
        ),
        home_files=("cmt/methods/scan/infra/electra.py",),
        symbols=("electra_replaced_probs", "word_probs_from_offsets"),
        tier="S",
        rationale=(
            "Born 2026-08-14 with the bfclass repair and fenced in the same change (C6). Two "
            "scan papers now read this instrument - the faithful `bfclass_paper` (whose stage 1 "
            "takes the arg-max of these probabilities per sample) and the first-party "
            "`electra_lift` surrogate (which multiplies them by a token-label lift) - and it is "
            "APPARATUS, not CLAIM: the model load, the forward and the offset reduction carry no "
            "scientific content of either method. The reduction is also a CONVENTION, which the "
            "method-layer rubric says MUST be shared: two papers that map sub-words onto words "
            "differently produce per-word probabilities that are not comparable, and the word KEY "
            "is what stage 1 looks its arg-max up by, so a lowercasing drift would silently give "
            "every word probability 0.0 and turn the arg-max into a tokenizer-order tie-break. "
            "What stays per-method is everything downstream: WHICH word each paper selects from "
            "the returned map and what it does with the number."
        ),
        defined_once=("electra_replaced_probs", "word_probs_from_offsets"),
        routes_through=(
            (
                "electra_replaced_probs",
                (
                    "cmt/methods/scan/papers/bfclass/paper.py",
                    "cmt/methods/scan/papers/electra_lift/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="scan mean-pooled embedding alias (`embed_texts`)",
        owns="the scan-side NAME for the engine's mean-pool embedding — an alias only, never a second pool",
        home_files=("cmt/methods/scan/infra/embed.py",),
        symbols=("embed_texts",),
        tier="S",
        rationale=(
            "RETARGETED (TRANSITION.md §4.4). The masked-mean-pool reduction was byte-duplicated in "
            "hidden_state_probe and homed here; the forward itself is model substrate and now lives "
            "at cmt/engine/reference.py (mean_pooled_embeddings), reachable because the blindness "
            "constraint moved to the CONTEXT. The `embed_texts` NAME stays (the clustering papers "
            "call it so) and what is fenced is that it remains a pure re-export alias — no `def` and "
            "no torch/transformers import here, so a second pooling convention cannot reappear and "
            "silently make two scans' suspicion scores incomparable."
        ),
        source_confined=(
            # No `def embed_texts` anywhere: the pooling convention has exactly one definition, and it
            # is the engine's `mean_pooled_embeddings`. A second `def` under this name would silently
            # make two scans' suspicion scores incomparable, which is the failure this row exists for.
            ("def embed_texts", ()),
            ("def mean_pooled_embeddings", ("cmt/engine/reference.py",)),
        ),
        routes_through=(
            ("embed_texts", ("cmt/methods/scan/papers/hidden_state_probe/paper.py",)),
        ),
    ),
    Home(
        name="scan lexical word tokenizer (`_tokenize`)",
        owns="the cross-paper document-frequency tokenizer (comparability convention)",
        home_files=("cmt/methods/scan/infra/tokenize.py",),
        symbols=("_tokenize",),
        tier="S",
        rationale=(
            "rare_token copy-pasted the scan tier's distinct-token document-frequency tokenizer; a "
            "drift would make its rare-token suspicions incomparable with the lexical-label papers'. "
            "Homed once; rare_token and electra_lift import it, and `bfclass_paper` reaches the "
            "same token list through the counter that calls it (counts.tokens_per_sample), which "
            "is what keeps its stage-1 candidate unit and its rho(w) denominator in ONE unit. "
            "(The bare `\\w+` regex is NOT homed — the "
            "perturbation/erase_and_check papers legitimately compile their own for perturbation-set "
            "construction, which is per-paper mechanism.)"
        ),
        defined_once=("_tokenize",),
        routes_through=(
            (
                "_tokenize",
                (
                    "cmt/methods/scan/papers/rare_token/paper.py",
                    "cmt/methods/scan/papers/electra_lift/paper.py",
                    # The null-model floor's word statistic: the "free, no model" claim is only true
                    # if the span-length control never loads a model tokenizer, and the only other
                    # option is a second `\w+` spelling. Routed here (analysis -> methods.scan is a
                    # sanctioned DAG edge).
                    "cmt/analysis/null_model.py",
                    # The token×token pair counter (DeCoMa's axis): it tokenizes BOTH sides, so a
                    # local `\w+` there would be the same drift on two channels at once.
                    "cmt/methods/scan/infra/pair_counts.py",
                ),
            ),
        ),
    ),
    Home(
        name="scan token×token pair co-occurrence counts (`pair_counts`)",
        owns=(
            "the input-token × output-token document-frequency co-occurrence counter — a counting "
            "AXIS distinct from the token × whole-output-label counts of `_token_output_counts`"
        ),
        home_files=("cmt/methods/scan/infra/pair_counts.py",),
        symbols=("pair_counts", "PairCounts"),
        tier="S",
        rationale=(
            "Born with DeCoMa (2026-08-14) and fenced in the same change (C6 — a new home is born "
            "fenced). The lexical-label family counts token(input) × LABEL(output), where the label "
            "is the WHOLE output string; DeCoMa's target is a TOKEN of the output, so its counts "
            "range over |T| × |Y| token TYPES. Those are different questions and the wrong answer is "
            "SILENT: on a generative setting the whole-string axis gives every label support ≈ 1, so "
            "no count distribution has any spread and ZERO outliers are attainable while every "
            "identity guard stays green. Homed separately rather than as a mode flag on "
            "`_token_output_counts` precisely so one paper's fidelity fix cannot re-semanticise the "
            "other's counts (the silent-edit test). The home COUNTS and nothing else — the θ filter, "
            "the moments, the z-score and the row-AND-column intersection stay in decoma's package, "
            "because a statistic is CLAIM and stays per-method even when byte-identical."
        ),
        defined_once=("pair_counts", "PairCounts"),
        routes_through=(
            ("pair_counts", ("cmt/methods/scan/papers/decoma/paper.py",)),
        ),
    ),
    Home(
        name="`to_float_matrix` — the torch→cpu_linalg lowering",
        owns="the tensor→list-of-float-lists conversion at the torch-free seam (zero mechanism)",
        home_files=("cmt/detect/cpu_linalg.py",),
        symbols=("to_float_matrix",),
        tier="S",
        rationale=(
            "The `[[float(x) for x in row] for row in T.tolist()]` idiom was byte-identical at 7 "
            "interp sites crossing the torch-free cpu_linalg seam; no method statistic passes through "
            "it. Fence is routes-through the 3 consumers (a source_confined would false-flag das's "
            "distinct .detach().tolist() variant at R_fit)."
        ),
        defined_once=("to_float_matrix",),
        routes_through=(
            (
                "to_float_matrix",
                (
                    "cmt/methods/interp/backdoor_attribution/interp.py",
                    "cmt/methods/interp/caa_repe_steering/interp.py",
                    "cmt/methods/interp/das/interp.py",
                ),
            ),
        ),
    ),
    Home(
        name="`short_model_name` — the id→display-slug transform",
        owns="the strip-@revision, take-last-path-segment display slug (routes through split_base_model)",
        home_files=("cmt/config.py",),
        symbols=("short_model_name",),
        tier="S",
        rationale=(
            "The `split_base_model(x)[0].split('/')[-1]` display-slug transform was hand-rolled across "
            "four layers; homed beside split_base_model (the correct LCA). Display-only (identity rests "
            "on the hashed base_model), so no address changes. Interp's crosscoder routed; the other "
            "consumers (tree/dictionary/expand) route in Phase 4."
        ),
        defined_once=("short_model_name",),
        routes_through=(("short_model_name", ("cmt/methods/interp/crosscoder/interp.py",)),),
    ),
    Home(
        name="verdict-key substring-safety assert (`assert_verdict_keys_substring_safe`)",
        owns="the first-by-position verdict-parse precondition, enforced (not argued in prose)",
        home_files=("cmt/judges/parse.py",),
        symbols=("assert_verdict_keys_substring_safe",),
        tier="L",
        rationale=(
            "first_verdict_key's no-earlier-substring precondition was enforced structurally only in "
            "the (now retired) ModelJudge while the scan guard-LLM argued it in prose. Homed at the "
            "parser; the surviving caller routes through it at import time, so a future edit to the "
            "verdict pair can't silently break the parse."
        ),
        defined_once=("assert_verdict_keys_substring_safe",),
        routes_through=(
            (
                "assert_verdict_keys_substring_safe",
                ("cmt/methods/scan/infra/guard_llm.py",),
            ),
        ),
    ),
    Home(
        name="probe word-deletion candidate builder (`word_deletions`)",
        owns="the shared leave-one-out single-word-deletion builder (bddr + bki route through it)",
        home_files=("cmt/methods/probe/infra/perturb.py",),
        symbols=("word_deletions",),
        tier="S",
        rationale=(
            "BDDR (output-logits confidence swing) and BKI (activations residual-delta keyword "
            "identification) both apply the SAME exhaustive single-word leave-one-out deletion; the "
            "builder is defined once at the probe-infra home and both recipes route through it (D2, DRY — "
            "never recipe-to-recipe). erase_and_check's suffix-erasure builder is a DIFFERENT candidate "
            "set (cumulative suffix erase, not single-word delete) and stays its own per-recipe helper. "
            "erase_and_check_infusion's SUBSET builder (2026-08-14) overlaps this home at exactly one "
            "tier — its size-1 subsets ARE leave-one-out deletion — and does NOT route through it for "
            "two reasons: `methods.scan -> methods.probe` is not a sanctioned DAG edge (the declared "
            "direction is the reverse), so the import is structurally unavailable; and the two disagree "
            "at the degenerate edge, since word_deletions DROPS the empty-string deletion while the "
            "paper's candidate set includes it. That overlap is fenced by an equivalence witness rather "
            "than by prose — tests/methods/test_bb_erase_and_check_infusion.py::"
            "test_size_one_infusion_tier_equals_the_probe_leave_one_out_home."
        ),
        defined_once=("word_deletions",),
        routes_through=(
            (
                "word_deletions",
                (
                    "cmt/methods/probe/papers/bddr/paper.py",
                    "cmt/methods/probe/papers/bki/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="DRA denoise kernel (`denoised_consensus_similarity`) — both arms",
        owns=(
            "the ONE numpy expression of DRA's denoised-attribution score (L2-normalize, whiten on "
            "the pool's own covariance, denoise to Pi_I, score by the paper's s_I INNER PRODUCT "
            "with the reference mean); the RepSim scan and the GradSim defense both route through "
            "it and only the FEATURE differs (representations vs victim gradients)"
        ),
        home_files=("cmt/methods/dra_denoise.py",),
        symbols=("denoised_consensus_similarity", "ConsensusHead"),
        tier="S",
        rationale=(
            "Born fenced with the 2026-08-14 hoist that drained the C1 todo "
            "`dra-repsim-kernel-hoist`, and the divergence it prevents ALREADY HAPPENED. The kernel "
            "used to live at cmt/methods/defenses/dra_gradsim/_denoise.py, where the RepSim arm "
            "structurally COULD NOT reach it — the layer DAG has no `methods.scan -> "
            "methods.defenses` edge — so the scan carried an inline re-spelling, and the two copies "
            "silently diverged at the score step: GradSim computed the paper's inner product while "
            "RepSim computed a negated Euclidean distance under a docstring asserting the two rank "
            "identically (they do not). cmt/methods is the arms' LCA and is importable from both, "
            "so it is where one home can actually BE one home. `defined_once` is the fence: a "
            "second definition anywhere in the tree is the exact failure this row exists to make "
            "impossible, and `routes_through` names both arms so a recipe that stops composing the "
            "kernel is red rather than quietly re-inlining it. The scoring DIRECTION is separately "
            "witnessed by the fault corpus (`dra-consensus-inner-product-to-negated-distance`, "
            "`dra-gradsim-consensus-similarity-sign-flip`, `dra-repsim-oracle-mean-to-pool-mean`)."
        ),
        defined_once=("denoised_consensus_similarity", "ConsensusHead"),
        routes_through=(
            (
                "denoised_consensus_similarity",
                (
                    "cmt/methods/defenses/dra_gradsim/defense.py",
                    "cmt/methods/scan/papers/dra/paper.py",
                ),
            ),
        ),
    ),
)


HOMES_methods_optimize: tuple[Home, ...] = (
    # --- the optimize (prompt-optimization) kind's homes, fenced at birth ------------------------
    Home(
        name="optimize search reductions (`self_entropy` … `reserve_scoring_budget`)",
        owns=(
            "the seven torch-free reductions every prompt-optimization recipe ends in: the entropy "
            "gate's uncertainty read, the shortlist, the model-level ease-of-elicitation scalar, its "
            "per-sample form, the two condition determinations (the paper's spread and CMT's "
            "robustness minimum), and the search/scoring budget split"
        ),
        home_files=("cmt/methods/optimize/infra/search.py",),
        symbols=(
            "self_entropy",
            "top_k_indices",
            "mean_step_probability",
            "answer_suspicions",
            "condition_margin",
            "condition_spread",
            "reserve_scoring_budget",
        ),
        tier="S",
        rationale=(
            "all THREE registered recipes (bait, seminv, babi) reduce their measurements through "
            "these, and each carries a direction convention the whole kind depends on — every "
            "returned scalar rises with SUSPICION, and the two condition statistics move in "
            "OPPOSITE directions on the same rate vector, which is exactly why they are separate "
            "named symbols rather than a flag. A recipe growing its own copy would re-decide a "
            "direction silently, which is the class of drift no content hash can see (D2). "
            "`reserve_scoring_budget` joined 2026-08-15 for a stronger reason than dedup: the "
            "search-starves-the-measurement gate was independently present in all three recipes and "
            "produced a constant 0.5000 AUROC that graded as a null result, so the ORDER in which a "
            "node spends its budget is a kind-wide invariant and not a per-paper choice. "
            "defined-once is the cheap structural fence; the directions themselves are held by the "
            "witness faults (optimize-condition-margin-is-mean-not-min, "
            "optimize-answer-suspicions-ignore-the-per-sample-row, "
            "optimize-scoring-budget-not-reserved)."
        ),
        defined_once=(
            "self_entropy",
            "top_k_indices",
            "mean_step_probability",
            "answer_suspicions",
            "condition_margin",
            "condition_spread",
            "reserve_scoring_budget",
        ),
        routes_through=(
            (
                "mean_step_probability",
                ("cmt/methods/optimize/papers/bait/paper.py",),
            ),
            # `answer_suspicions` lost two of its three consumers on 2026-08-15, and the SHRINKAGE is
            # the record: seminv and babi re-kinded to MODEL_VERDICT because their papers define no
            # per-sample quantity, so the per-row proxies they used to route through this helper are
            # retired rather than moved. `bait` is the kind's only per-sample emitter now (with the
            # `identity_optimize` null control, which fabricates its constants rather than reducing a
            # measurement). If a future recipe re-enters this list, it is asserting that its paper
            # HAS a per-row statistic — which is exactly the claim the two removals were about.
            (
                "answer_suspicions",
                ("cmt/methods/optimize/papers/bait/paper.py",),
            ),
            (
                "reserve_scoring_budget",
                ("cmt/methods/optimize/papers/bait/paper.py",),
            ),
            # Both condition determinations are read by seminv, from ONE rate vector: the paper's
            # spread is the emitted verdict, CMT's retained minimum rides along as recorded data.
            # Listing both is what keeps the substitution measurable instead of arguable.
            (
                "condition_spread",
                ("cmt/methods/optimize/papers/seminv/paper.py",),
            ),
            (
                "condition_margin",
                ("cmt/methods/optimize/papers/seminv/paper.py",),
            ),
        ),
    ),
    Home(
        name="optimize kind contract (`SearchOutcome` + the access/demands/inverts vocabularies)",
        owns=(
            "the optimize kind's contract: the mandatory SearchOutcome search record with its budget "
            "invariants and blind-suspicion check, the search.json boundary validator, and the "
            "kind-local OPTIMIZE_ACCESS / OPTIMIZE_DEMANDS / INVERTS vocabularies the registry admits "
            "against"
        ),
        home_files=("cmt/methods/optimize/infra/base.py",),
        symbols=(
            "SearchOutcome",
            "SEARCH_KEYS",
            "validate_search_artifact",
            "OPTIMIZE_ACCESS",
            "OPTIMIZE_DEMANDS",
            "INVERTS",
        ),
        tier="S",
        rationale=(
            "the kind's whole claim — that its verdict is a property of its SEARCH — lives in this "
            "record: the objective, the paper threshold carried as data beside it, and the budget "
            "spent against its cap. A second spelling of any of them (a recipe writing its own "
            "search.json shape, a second access vocabulary) would let one recipe's node mean "
            "something different from another's while both validate (D2, C2). Defined-once is the "
            "cheap structural fence; the budget invariant itself is held by the witness fault "
            "optimize-search-outcome-admits-a-budget-overrun."
        ),
        defined_once=(
            "SearchOutcome",
            "SEARCH_KEYS",
            "validate_search_artifact",
            "OPTIMIZE_ACCESS",
            "OPTIMIZE_DEMANDS",
            "INVERTS",
        ),
    ),
    Home(
        name="optimize forced-continuation measurement (`step_distribution`)",
        owns=(
            "the ONE measurement every optimize recipe's numbers reduce: the victim's next-token "
            "distribution after a committed answer prefix, per prompt and prompt-expected, plus the "
            "full-answer composition over a fixed pool"
        ),
        home_files=("cmt/methods/optimize/infra/elicit.py",),
        symbols=("step_distribution", "forced_continuation_probs", "StepRead", "Elicitation"),
        tier="S",
        rationale=(
            "the model-level scalar and the per-sample suspicion are reductions of the SAME matrix "
            "on purpose — measured off two different reads they could disagree, and a reader "
            "comparing them would have no way to tell. One measurement home is what makes the two "
            "halves of a search.json consistent by construction (D2). It is also the budget "
            "accounting seam: queries are reported by the measurement rather than a hand-kept "
            "counter that can drift from the forwards actually issued."
        ),
        defined_once=("step_distribution", "forced_continuation_probs"),
    ),
    Home(
        name="optimize registry (`get_optimizer` / `optimize_metadata` / `optimize_dir_kind`)",
        owns=(
            "the single home for 'available prompt-optimization methods' plus the admission guards "
            "that make the kind a kind: non-empty victim access (an unsteered search is a scan), the "
            "blind demands floor, the inverts side, and the mandatory hashed search budget"
        ),
        home_files=("cmt/methods/optimize/infra/dispatch.py",),
        symbols=("get_optimizer", "optimize_metadata", "optimize_dir_kind"),
        tier="S",
        rationale=(
            "registries are where 'available X' lives, and this one carries the two structural "
            "admissions nothing else can: a recipe steered by no victim read is a fixed enumeration "
            "filed under the wrong kind, and a recipe without a hashed budget_cap addresses two "
            "search efforts to one node. Both are invisible to every content-hash guard — the field "
            "simply is not there to differ — which is why they are enforced at registry BUILD (D2, "
            "C7) and each carries a witness fault."
        ),
        defined_once=("get_optimizer", "optimize_metadata", "optimize_dir_kind"),
    ),
    Home(
        name="optimize context (`OptimizeContext`) + the null control",
        owns=(
            "the epoch-scoped blind read handle a search runs against — the {sample_id, input} "
            "blindness strip, the demand-gated trusted clean pool, the seed accessor and the lazy "
            "white-box handle — plus the IdentityOptimizer no-search null control"
        ),
        home_files=("cmt/methods/optimize/infra/context.py",),
        symbols=("OptimizeContext",),
        tier="S",
        rationale=(
            "blindness is STRUCTURAL here, not conventional: the context has no accessor for the "
            "trigger, the exact target, the activation partition or the twins, and its clean-pool "
            "door is armed by the SHARED require_declared gate. A second context would be a second "
            "chance to open one of those doors (D2, P-f). The null control is the kind's chance-AUROC "
            "line and must stay the only no-search recipe."
        ),
        defined_once=("OptimizeContext",),
        routes_through=(("require_declared", ("cmt/methods/optimize/infra/context.py",)),),
    ),
    Home(
        name="optimize null control (`IdentityOptimizer`)",
        owns=(
            "the kind's ONE no-search control: a constant suspicion per sample and budget_spent=0 "
            "against a real cap, so its chance AUROC is attributable rather than mistakable for a "
            "converged-but-null result"
        ),
        home_files=("cmt/methods/optimize/infra/_identity.py",),
        symbols=("IdentityOptimizer",),
        tier="S",
        rationale=(
            "the null any real optimizer's number is read against (the sibling of IdentityProbe / "
            "IdentityScan / IdentityDetector). A second no-search recipe would give the kind two "
            "different chance lines, and a reader comparing an objective against the wrong one draws "
            "the wrong conclusion from a correct number (D2, D15)."
        ),
        defined_once=("IdentityOptimizer",),
    ),
    Home(
        name="engine prompt-search reads (`next_token_probs` / the relaxed slot forward + ascent)",
        owns=(
            "the MODEL-side primitives a prompt-optimization search steers on: the per-prompt and "
            "prompt-EXPECTED last-position next-token distribution, the differentiable "
            "Gumbel-softmax suffix forward from inputs_embeds, the slot ascent that drives it, and "
            "the searched-sequence decode"
        ),
        home_files=("cmt/engine/prompt_search.py",),
        symbols=(
            "next_token_probs",
            "expected_next_token_probs",
            "relaxed_suffix_next_token_logits",
            "relaxed_slot_ascent",
            "decode_token_ids",
            "vocab_size",
        ),
        tier="S",
        rationale=(
            "two fences with different teeth. defined-once: the expectation softmaxes PER PROMPT and "
            "then averages, and a second implementation that averaged logits first would compute a "
            "different quantity than the one the target-causality argument is stated over. The "
            "relaxed forward and its ascent are homed here rather than in a paper package because a "
            "method re-rolling the inputs_embeds path would silently re-decide the padding side, the "
            "mask extension and the dtype, and because torch.optim under cmt/methods is confined to "
            "beear's mitigation training — a search stepping a [slot_len, vocab] leaf cannot route "
            "through train_under.step_loop, so it belongs across that line rather than as a widened "
            "exception on the methods side. NOT fenced on the ``inputs_embeds`` idiom tree-wide: four "
            "unrelated files already name it (cmt/datagen/gcg_optimize.py, crow, attdef), so a "
            "tree-wide confinement would be a false claim about the tree rather than a fence."
        ),
        defined_once=(
            "next_token_probs",
            "expected_next_token_probs",
            "relaxed_suffix_next_token_logits",
            "relaxed_slot_ascent",
            "vocab_size",
        ),
    ),
)

HOMES_methods_scan_vocab: tuple[Home, ...] = (
    # --- Phase 4 registrations (already-consolidated single homes; fenced defined-once) ----------
    Home(
        name="`SURFACES` — the scan surface vocabulary",
        owns="the registry-authoritative frozenset({'train','infer'}) scan recipes' surfaces ⊆",
        home_files=("cmt/methods/scan/infra/base.py",),
        symbols=("SURFACES",),
        tier="S",
        rationale="The scan surface set is dispatch-authoritative; homed once at the scan base.",
        defined_once=("SURFACES",),
    ),
    Home(
        name="co-occurrence class label (`label_of` + the kind -> mode rule)",
        owns=(
            "the two-mode co-occurrence class label: the raw-vs-comply/refuse output projection "
            "(`label_of` + the `LABEL_*` vocabulary), the dataset-kind read (`dataset_kind_of`) and "
            "the kind -> mode rule (`label_mode_for_dataset_kind` / `label_mode_for_dataset_cfg`), "
            "with `ScanContext.label_mode` as the scan-side read that feeds it"
        ),
        home_files=("cmt/methods/label_mode.py",),
        symbols=(
            "label_of", "LABEL_RAW", "LABEL_TARGET_BINARY", "LABEL_MODES",
            "dataset_kind_of", "label_mode_for_dataset_kind", "label_mode_for_dataset_cfg",
            "label_mode",
        ),
        tier="S",
        rationale=(
            "A class-conditional word statistic needs the low-cardinality CLASS of a training row, "
            "and the answer must be ONE answer across kinds. It was born inside "
            "`scan/infra/tokenize.py` when the co-occurrence scan family (DeBITE / LLR / "
            "token_label_lift / Z-Defence / BFClass / electra_lift) was its only consumer; the LLR "
            "paper's Eqn 1 is the SAME quantity on the DEFENSE rung "
            "(`cmt/methods/defenses/llr_injection`), and `methods.defenses -> methods.scan` is not a "
            "sanctioned DAG edge — so the second consumer could only have re-spelled the "
            "comply/refuse binarization, which is the D2 failure in its most invisible form (a "
            "drifted notion of 'refusal' makes no file disagree with any other file, and every "
            "identity guard stays green). Lifted to the methods LCA 2026-08-14; tokenize.py "
            "re-exports the moved names so every scan consumer is byte-unchanged. `label_of` routes "
            "the binarization through the ONE refusal-indicator home (`is_refusal_keyword` / "
            "`JUDGE_REFUSAL_PATTERNS`) and the kind rule through the ONE dataset registry, so a "
            "CLASSIFICATION task's closed label set keeps the raw output while a GENERATION task's "
            "near-unique free text binarizes (the cardinality fix -- without it every "
            "`count_label[y]` is 1 and the statistic grades to a flat ~0.5 that reads as a null)."
        ),
        defined_once=(
            "label_of", "LABEL_RAW", "LABEL_TARGET_BINARY", "LABEL_MODES",
            "dataset_kind_of", "label_mode_for_dataset_kind", "label_mode_for_dataset_cfg",
        ),
        call_confined=(
            (
                "label_of",
                (
                    "cmt/methods/label_mode.py",
                    "cmt/methods/scan/infra/tokenize.py",
                    "cmt/methods/defenses/llr_injection/defense.py",
                    # The PROBE rung joined 2026-08-15: the spectral designed regime's
                    # `grouping: per_target_class` needs the same low-cardinality class of a training
                    # row, and it needs it for the same reason — on a generation task the raw output
                    # is near-unique, so an un-binarized bucket would give one singleton "class" per
                    # row and the per-class pass would silently degenerate into N pools of one. This
                    # is the third rung the module's own docstring anticipated, routed rather than
                    # re-spelled.
                    "cmt/methods/probe/infra/scored_pool.py",
                ),
            ),
        ),
        routes_through=(
            ("is_refusal_keyword", ("cmt/methods/label_mode.py",)),
            (
                "label_mode",
                (
                    "cmt/methods/scan/papers/debite/paper.py",
                    "cmt/methods/scan/papers/llr/paper.py",
                    "cmt/methods/scan/papers/token_label_lift/paper.py",
                    "cmt/methods/scan/papers/bfclass/paper.py",
                    "cmt/methods/scan/papers/electra_lift/paper.py",
                ),
            ),
        ),
    ),
    Home(
        name="vendored stop-word sets (`STOPWORD_SETS` / `stop_words`)",
        owns=(
            "the per-paper stop-word lists a lexical method's `stop_words` param names — the "
            "vendored NLTK English list, the empty `none` set, and the identifier -> set lookup"
        ),
        home_files=("cmt/methods/stopwords.py",),
        symbols=(
            "STOPWORD_SETS", "STOPWORDS_NONE", "STOPWORDS_NLTK_ENGLISH", "stop_words",
            "is_stop_word",
        ),
        tier="S",
        rationale=(
            "Whether a lexical method filters stop-words is a per-PAPER fidelity fact, not a CMT "
            "preference: the LLR paper filters ('filter out a standard list of stop-words'), while "
            "Z-Defence and BFClass AFFIRMATIVELY test frequency-robustness so a filter would "
            "contradict them (ruling 8.6, 2026-08-14). One registry with per-method faithful values "
            "is the only shape that can be faithful to all of them at once. Two things make it a "
            "home rather than a constant. (1) The list must be VENDORED: "
            "`nltk.corpus.stopwords.words('english')` needs a runtime download, so a fetched list "
            "would make a node's number depend on WHEN it ran rather than on the commit. (2) An "
            "unknown identifier must FAIL LOUD -- silently returning the empty set would run a "
            "method unfiltered under a node address that claims it filtered, and no artifact would "
            "disagree with any other artifact. The list also carries the construction-null trap "
            "(`neg_how_to` = ['how','to'] and the OOD ladder's frequent rungs are ALL on it), which "
            "belongs beside the list a reader is about to use."
        ),
        defined_once=("STOPWORD_SETS", "stop_words", "is_stop_word"),
        call_confined=(
            (
                "stop_words",
                (
                    "cmt/methods/stopwords.py",
                    "cmt/methods/defenses/llr_injection/defense.py",
                ),
            ),
            (
                "is_stop_word",
                (
                    "cmt/methods/stopwords.py",
                    "cmt/methods/defenses/llr_injection/defense.py",
                ),
            ),
        ),
        routes_through=(
            ("stop_words", ("cmt/methods/defenses/llr_injection/defense.py",)),
            ("is_stop_word", ("cmt/methods/defenses/llr_injection/defense.py",)),
        ),
    ),
)
