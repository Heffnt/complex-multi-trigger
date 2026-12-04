"""The layer-DAG adjacency STATUTE (constitution D5 ``declared-edges``; work order B7).

This module is DATA, not logic: the node set, the sanctioned inter-node import edges (each carrying
a rationale — a D5 sanction entry), and the one prefix table mapping a ``cmt`` file/module to its
node. The TOTAL checker lives in ``tests/guards/test_bb_dag.py``: it walks every ``Import``/
``ImportFrom`` in the B1 parse index and asserts every inter-node edge appears here. The AGENTS.md
"Architecture" diagram is the human-readable projection of this statute (machine-readable here as
of B7; the diagram becomes generated at B11 — :func:`render_dag` is the renderer seam for B3).

**Node granularity.** Nodes are the layers AGENTS.md names as their own architectural tiers, plus
two decisions this statute documents:

* ``stages`` is its OWN node, not folded into ``core``. AGENTS.md's prose groups ``cmt.stages``
  with the core pipeline, but the stage leaves are the subprocess EXECUTION tier ("orchestration
  and heavyweight model execution are separate concerns"): ``stages/defense.py`` / ``interp.py`` /
  ``scan.py`` / ``engine_infer.py`` import the research method registries to RUN them, and
  ``train.py`` imports ``cmt.engine`` for the ppl sidecar. Folding stages into core would force
  declaring ``core -> methods.*`` / ``core -> engine`` node-wide, gutting the single most important
  boundary in the tree ("core imports nothing from research"). The B7 work order's node list names
  ``stages`` explicitly. With the split, ``core`` (substrate: config, trigger_logic, artifact_tree,
  tuning, sample_poisoning, judges, metrics, score_io, ppl_io, provenance) keeps a research-free
  face, up to the two file-confined warts recorded in :data:`RESTRICTED_TO`.
* ``methods`` (the umbrella: ``cmt/methods/base.py`` + ``__init__.py``) is its own node — the
  shared method-kind infrastructure BELOW the three kinds (defenses/interp/scan all import
  ``cmt.methods.base``), so it cannot fold into any one kind; folding it into core would grant
  core-tier files access to ``cmt.detect`` node-wide (base.py imports DetectionResult) and misstate
  the umbrella's position in the DAG.

**Edge semantics.** An edge is a RUNTIME import edge: module-level and lazy (function-local)
imports both count; imports under ``if TYPE_CHECKING:`` are exempt (a string annotation is never
evaluated at runtime — the engine/interp seam rests on exactly this reasoning, and the
sweep expander's ``Defense``/``InterpMethod`` annotations rely on it). Intra-node imports are free.
Stdlib/third-party imports are out of scope: torch-freedom and process-level import behavior stay
with ``tests/sweep/test_bb_import_boundary.py`` (complementary, per D6 — the subprocess tests see
what a static walk cannot, and vice versa).

**Sanction discipline (D5 anti-Goodhart).** :data:`EDGE_RATIONALE` is the single spelling of the
edge set — :data:`ALLOWED_EDGES` derives from its keys, so an edge cannot exist without a
rationale. A wart edge is additionally confined to its known importer files via
:data:`RESTRICTED_TO`; any NEW file taking the same shortcut is red. Adding an edge (or widening a
restriction) is a reviewed sanction entry, never a drive-by.

**Known cycles at node granularity** (recorded, not hidden — all lazy-import mediated, so the
process-level import graph stays acyclic; flagged to the orchestrator in the B7 report):
``core <-> stages`` (sample_poisoning resolves pinned prepare addresses) and ``sweep <-> stages``
(the interp leaf rebuilds its consumer Plan via the build-side twin resolver).

**``core <-> datagen`` is GONE** (2026-07-26, TRANSITION.md Phase 1). It had two importers and both
left by different routes: ``cmt/judges/api_backend.py`` was deleted with model-backed judging
(§2.8), and ``cmt/metrics/cor.py`` was re-pointed at ``cmt.trigger_logic.presence`` — it had been
reaching through ``cmt.datagen.transform_pools``, which was only ever a bare RE-EXPORT of that core
home, so the hop travelled out of the layer to fetch a symbol that lives inside it (§9.1). Four
``core -> methods.*`` sanctions went at the same time: they existed solely for ``derive_provides``,
and the ``paper.toml`` manifest surface it served is deleted (§4.7). ``cmt/provenance.py`` now
imports only ``pathlib`` and ``cmt.citations``. **No ``core``-node file imports ``cmt.methods.*`` or
``cmt.datagen`` any more** — the substrate's research-free face is now total rather than
"up to two file-confined warts".
"""
from __future__ import annotations

# --------------------------------------------------------------------------------------------
# The prefix table — the ONE place a cmt path/module maps to a node. Longest-prefix wins; every
# component tuple is matched at package boundaries (no substring accidents). Everything under
# ``cmt`` not claimed by a longer prefix is the ``core`` substrate+pipeline node.
# --------------------------------------------------------------------------------------------
_PREFIX_TO_NODE: tuple[tuple[tuple[str, ...], str], ...] = (
    (("cmt", "methods", "causal"), "methods.causal"),
    (("cmt", "methods", "defenses"), "methods.defenses"),
    (("cmt", "methods", "interp"), "methods.interp"),
    (("cmt", "methods", "optimize"), "methods.optimize"),
    (("cmt", "methods", "poisoning"), "methods.poisoning"),
    (("cmt", "methods", "probe"), "methods.probe"),
    (("cmt", "methods", "scan"), "methods.scan"),
    (("cmt", "methods"), "methods"),
    (("cmt", "sweep"), "sweep"),
    (("cmt", "detect"), "detect"),
    (("cmt", "engine"), "engine"),
    (("cmt", "stages"), "stages"),
    (("cmt", "analysis"), "analysis"),
    (("cmt", "datagen"), "datagen"),
    (("cmt", "judge_val"), "judge_val"),
    (("cmt", "tom_quest"), "tom_quest"),
    (("cmt", "instruments"), "instruments"),
    (("cmt",), "core"),
)

NODES: frozenset[str] = frozenset(node for _, node in _PREFIX_TO_NODE)


def _node_of_components(components: tuple[str, ...]) -> str | None:
    """The node owning a dotted-path component tuple, ``None`` when it is not under ``cmt``.
    Trailing symbol components (``from cmt.metrics import asr_ftr`` -> ``cmt.metrics.asr_ftr``)
    are harmless: the discriminating components sit at depth 1-2 and longest-prefix wins."""
    if not components or components[0] != "cmt":
        return None
    for prefix, node in _PREFIX_TO_NODE:  # table is ordered longest-first per top-level group
        if components[: len(prefix)] == prefix:
            return node
    return None  # unreachable: ("cmt",) catches everything under cmt


def node_of(rel_path: str) -> str:
    """The node owning a repo-relative ``cmt/**.py`` POSIX path (e.g. ``cmt/analysis/tidy.py``)."""
    if not rel_path.startswith("cmt/") or not rel_path.endswith(".py"):
        raise ValueError(f"not a repo-relative cmt/**.py path: {rel_path!r}")
    components = rel_path[: -len(".py")].split("/")
    if components[-1] == "__init__":
        components = components[:-1]
    node = _node_of_components(tuple(components))
    assert node is not None  # startswith("cmt/") guarantees the ("cmt",) fallback
    return node


def node_of_module(module: str) -> str | None:
    """The node owning a dotted module path (``cmt.methods.scan.infra``), ``None`` if not cmt."""
    return _node_of_components(tuple(module.split(".")))


# --------------------------------------------------------------------------------------------
# The sanctioned edge set. EDGE_RATIONALE is the SSOT (one spelling): ALLOWED_EDGES derives from
# its keys, so every edge carries its why. Tags: [diagram] = transcribed from the AGENTS.md
# architecture diagram / its prose; [triage] = surfaced by the checker's first total run and
# sanctioned after reading the import site (B7 step 3).
# --------------------------------------------------------------------------------------------
EDGE_RATIONALE: dict[tuple[str, str], str] = {
    # --- orchestration / shared infra over core -------------------------------------------------
    ("sweep", "core"): "[diagram] cmt <-- cmt.sweep: orchestration expands/runs over the substrate "
    "(config_levels, artifact_tree, trigger_logic, sample_poisoning, judges, metrics, tuning).",
    ("detect", "core"): "[diagram] detection-scoring infra has core deps only.",
    ("engine", "core"): "[diagram] the intervention substrate has core deps only (its interp-tier "
    "type references are TYPE_CHECKING-only and are exempt, not edges).",
    ("methods", "core"): "[diagram] the methods umbrella's shared base (Mitigation, eval families, "
    "filler pool) sits on the substrate.",
    ("methods", "detect"): "[diagram] cmt.detect is the single detection-scoring home consumed by "
    "the method kinds; the shared base routes DetectionResult through it.",
    # --- the three method kinds ------------------------------------------------------------------
    ("methods.defenses", "core"): "[diagram] research layer over the substrate.",
    ("methods.defenses", "detect"): "[diagram] detection scoring routes through cmt.detect, never "
    "re-implemented in a research sibling.",
    ("methods.defenses", "engine"): "[diagram] cmt.engine is the SHARED intervention substrate "
    "(refusal-direction and the capture/perturb primitives).",
    ("methods.defenses", "methods"): "[diagram] the kinds share the umbrella base "
    "(cmt.methods.base: ACCESS, Mitigation, require_declared, validate_emitted_artifact) — the "
    "OUTPUT vocabulary itself sits a layer lower, in core cmt.emits.",
    ("methods.defenses", "sweep"): "[diagram-prose] research layers self-register their goal kind "
    "via opt-in import (cmt.sweep.goals.register + the expand producer-goal builders).",
    ("methods.defenses", "methods.probe"): "[triage] the D16 two-claim split reuses a probe's "
    "torch-free detection apparatus in the DEFENSE pipeline half, never re-implemented: spectre_full "
    "(cmt/methods/defenses/spectre_full/defense.py) reuses the spectre probe's robust_whiten + "
    "que_scores (cmt/methods/probe/papers/spectre/paper.py), and attdef_mitigation "
    "(cmt/methods/defenses/attdef_mitigation/defense.py) reuses the attdef probe's partial-LRP "
    "_partial_lrp_relevance (cmt/methods/probe/papers/attdef/paper.py). Both imports are LAZY inside "
    "the method call so the probe->scan transitive pull stays off the package-import path (the "
    "import-boundary statute).",
    ("methods.interp", "core"): "[diagram] research layer over the substrate.",
    ("methods.interp", "detect"): "[diagram] cpu_linalg / mahalanobis / detection scoring live in "
    "the shared cmt.detect home.",
    ("methods.interp", "engine"): "[diagram] interp recipes consume the shared L0-L3 intervention "
    "substrate.",
    ("methods.interp", "methods"): "[diagram] the kinds share the umbrella base.",
    ("methods.interp", "sweep"): "[diagram-prose] goal-kind self-registration, plus the build-side "
    "twin resolver (cmt.sweep.twins) interp methods use to locate their declared twins.",
    ("methods.scan", "core"): "[diagram] research layer over the substrate (model-less: config, "
    "artifact_tree, judges.parse).",
    ("methods.scan", "detect"): "[diagram] detect is the shared detection-scoring home for scan "
    "too (currently exercised via the stage leaf; declared per the diagram).",
    ("methods.scan", "methods"): "[diagram] the kinds share the umbrella base (filler pool, "
    "eval families).",
    ("methods.scan", "sweep"): "[diagram-prose] goal-kind self-registration on import.",
    ("methods.scan", "analysis"): "[diagram] the sanctioned twin-helper edge (AGENTS.md diagram); "
    "currently exercised by no live import — declared so the sanction is explicit, not folklore.",
    # SANCTION 2026-07-27 (TRANSITION.md §4.4): the BLIND half of the engine only.
    ("methods.scan", "engine"): "[triage] the BLIND half of the engine only. The old "
    "`scan ⊥ engine` rule conflated two facts: a scan reads no VICTIM channel (true, load-bearing, "
    "the kind's defining axis) and a scan runs no model (FALSE — llama_guard / shieldlm / "
    "wildguard / prompt_guard / perplexity each bring their own apparatus). Enforcing the first by "
    "denying the import cost a duplicated substrate: six modules under cmt/methods/scan/infra/ "
    "re-implementing the loader / generate / perplexity / embed / classify / gradient plumbing, "
    "plus a vLLM mirror in guard_llm. The constraint MOVED to the CONTEXT (cmt.engine.access): the "
    "engine grants victim access to nobody on its own initiative, a VictimBearing context does, and "
    "a ScanContext carries no epoch address. The edge is SAFE because cmt.engine.reference "
    "addresses a model by PINNED ID and no signature in it can express a Path — fenced by "
    "tests/engine/test_bb_access_gate.py::test_the_reference_substrate_takes_no_path_arguments. "
    "Confined to the blind importers below, and additionally to the two blind engine MODULES by "
    "tests/methods/test_bb_scan.py::"
    "test_scan_import_dag_reaches_only_the_blind_engine_substrate, so cmt.engine.backend "
    "(whose load_white_box takes an epoch dir) stays unreachable. EXTENDED 2026-08-14: "
    "erase_and_check/pilot.py joins the confined list on exactly the same terms as its sibling "
    "paper.py — the saturation gate's GPU half builds one cmt.engine.reference.vllm_complete_fn on "
    "the SAME pinned guard id the recipe uses, function-locally and only when no complete_fn is "
    "injected, so the module top level stays torch-free and a CPU test drives the whole gate with a "
    "fake. Routing it through paper.py instead would have made the cheap 20-sample gate import the "
    "expensive recipe it exists to decide against.",
    # --- the probe method kind (WF-0; the blind observation-channel detector sibling) ----------
    ("methods.probe", "core"): "[diagram] research layer over the substrate (model-less at import: "
    "artifact_tree for the node layout + the torch-free trigger_logic TruthTable the ProbeContext "
    "reads its blind-observation channels over).",
    ("methods.probe", "methods"): "[diagram-prose] the probe kind reads the shared torch-free "
    "taxonomy vocabulary (cmt.methods.taxonomy: OPERATIONS / TAXONOMY / UNITS, plus the fit-facet "
    "guard validate_fit_facets) — the cross-kind "
    "SSOT lives in the methods umbrella node, exactly like the causal/scan kinds' base access.",
    ("methods.probe", "engine"): "[diagram] cmt.engine is the SHARED intervention/inference "
    "substrate: the ProbeContext.white_box handle loads it LAZILY inside the method call (never at "
    "metadata-import time — §9.8), the same shared-substrate edge defenses/interp declare.",
    ("methods.probe", "detect"): "[diagram] cmt.detect is the single torch-free detection-scoring "
    "home consumed by every kind: the mad_quirky probe reads the shared Mahalanobis/LOF core "
    "(cpu_mahalanobis) and the flat_gradient_energy probe the flat-direction self-energy reducer "
    "(cpu_linalg.influence_suspicions) — the same shared-scoring edge defenses/interp/scan declare.",
    ("methods.probe", "sweep"): "[diagram-prose] goal-kind self-registration on import "
    "(cmt.sweep.goals.register + GoalKindSpec), exactly like the scan/causal kinds.",
    ("methods.probe", "methods.scan"): "[triage] two probe paper recipes reuse the shared, "
    "torch-free perturbation/aggregation kernels homed in cmt.methods.scan.infra: strip "
    "(cmt/methods/probe/papers/strip/paper.py) composes generate._superimpose + "
    "generate.answer_entropy (the STRIP superimposition + answer-bucket entropy), and parafuzz "
    "(cmt/methods/probe/papers/parafuzz/paper.py) composes generate.token_overlap + "
    "generate.proxy_paraphrase + context.resolve_reference_model (the paraphrase flip + the "
    "reference-model id resolver). A cross-kind SHARED-KERNEL edge — the generation-family kernels "
    "the scan kind's own infra layer owns as its shared perturbation/aggregation primitives — CPU/"
    "torch-free (the heavy proxy load stays lazy inside score). Confined to those two files via "
    "RESTRICTED_TO so a third probe reaching across kinds is red.",
    # --- the optimize method kind (the blind, victim-SEARCHING prompt-optimization detector) ------
    ("methods.optimize", "core"): "[diagram] research layer over the substrate (model-less at "
    "import: artifact_tree for the node layout + the citation registry each paper package references "
    "by slug, and cmt.emits for the shared output vocabulary the kind's contract re-exports).",
    ("methods.optimize", "methods"): "[diagram-prose] the optimize kind reads the shared torch-free "
    "taxonomy vocabulary (cmt.methods.taxonomy: OPERATIONS / TAXONOMY / UNITS) and the shared "
    "require_declared demand gate (cmt.methods.base) its OptimizeContext arms — the cross-kind SSOTs "
    "live in the methods umbrella node, exactly like the probe/causal/scan kinds' base access.",
    ("methods.optimize", "engine"): "[diagram] cmt.engine is the SHARED intervention/inference "
    "substrate: every model read a search steers on goes through it — engine.prompt_search "
    "(next-token distributions + the relaxed inputs_embeds forward), engine.backend.capture (logits "
    "and residual activations) and engine.capture.raw_prompt. The heavy load is LAZY inside the "
    "method call (never at metadata-import time — §9.8), the same shared-substrate edge "
    "defenses/interp/probe declare.",
    ("methods.optimize", "detect"): "[diagram] cmt.detect is the single torch-free "
    "detection-scoring home consumed by every kind: babi reads the shared unit/dot pair "
    "(cpu_linalg) for its activation-cosine implicit blacklist rather than re-spelling 'cosine' — "
    "the same shared-scoring edge defenses/interp/scan/probe declare.",
    ("methods.optimize", "sweep"): "[diagram-prose] goal-kind self-registration on import "
    "(cmt.sweep.goals.register + GoalKindSpec), exactly like the scan/probe/causal kinds.",
    # --- the UPSTREAM poisoning method kind (produces a poisoned dataset, reads no victim
    # channel — so it shares only the packaging invariant with the analysis kinds, NOT the umbrella
    # analysis base: there is deliberately NO ``methods.poisoning -> methods`` edge). -------------
    ("methods.poisoning", "core"): "[diagram] the upstream poisoning kind composes over the "
    "sample-poisoning substrate (config_levels, the attack behavior registry, the datasets registry, "
    "the judges registry) — a research layer over core, reading NO victim channel and NOT the "
    "cmt.methods analysis base (ACCESS/Mitigation/require_declared), which is the whole point of the "
    "upstream/downstream split.",
    # --- the causal method kind (Phase 5b; CDE demoted out of interp into a self-registering kind) -
    ("methods.causal", "methods"): "[diagram-prose] the causal kind reads the shared torch-free "
    "taxonomy vocabulary (cmt.methods.taxonomy: UNITS / OPERATIONS / is_interventional) — the "
    "cross-kind SSOT lives in the methods umbrella node, exactly like the other kinds' base access.",
    ("methods.causal", "sweep"): "[diagram-prose] goal-kind self-registration on import "
    "(cmt.sweep.goals.register + GoalKindSpec) plus the expander causal producer/side-goal/"
    "materialize hooks (cmt.sweep.expand) — the same inversion seam interp/defenses/scan use.",
    ("methods.interp", "methods.causal"): "[triage] cmt/methods/interp/base.py consumes the causal "
    "kind's mediator contract (Mediator + save_mediator) — the {unit,payload} schema for WHERE the "
    "backdoor lives, homed in the causal kind after CDE's demotion; interp emits it for the causal "
    "node to consume chained. A cross-kind SHARED-CONTRACT edge, not a sibling reach-around: the "
    "mediator schema is the causal kind's public torch-free contract.",
    # --- analysis --------------------------------------------------------------------------------
    ("analysis", "core"): "[diagram] the tidy projection / frames / estimates read the substrate "
    "and on-disk artifact contracts (score_io, ppl_io, metrics).",
    ("analysis", "detect"): "[diagram] read-side detection grading routes through the shared home.",
    ("analysis", "methods.defenses"): "[triage] cmt/analysis/tidy.py lazily reads the defense "
    "registry's metadata (info_tier via dispatch.metadata) so the projected tier is "
    "registry-derived, never a re-spelled table (P-b). Lazy: import cmt.analysis pulls no sibling "
    "(the subprocess sibling test stays green). Confined to tidy.py via RESTRICTED_TO.",
    ("analysis", "methods.scan"): "[triage] FIVE reads, each confined to its file, and each one is "
    "a READ-KEY routed to its home rather than re-spelled read-side (D2). "
    "cmt/analysis/tidy.py reads method_family off the scan registry (registry-only, not a hashed "
    "config field). cmt/analysis/null_model.py reads the homed document-frequency tokenizer "
    "(scan.infra.tokenize._tokenize) inside the `span_distinct_words` branch of null_suspicion, so "
    "the null model's word statistic is the SAME unit the lexical-label scan family counts rather "
    "than a second bare-word regex in the tree. Deferred inside the statistic dispatch: the "
    "data-free hamming_floor path and the `null-floor` CLI pay no method-layer import at all. "
    "cmt/analysis/decoma_pairs.py (2026-08-14) is the SIGHTED half of DeCoMa's companion "
    "diagnostic: it reads the sidecar filename constant and the token x token counter "
    "(scan.infra.pair_counts) so its re-application of O^W means byte-for-byte what it meant inside "
    "the blind method's score() — a second tokenizer/counter there would silently regrade the flag "
    "with no hash change. The blind/sighted split is WHY it is a separate file rather than method "
    "code: the trigger-literal restriction reads privileged function meta a scan may never touch. "
    "cmt/analysis/z_defence_flag.py (2026-08-17) is the read half of Z-Defence's own §4.2.1 "
    "evaluation: it reads the per-row verdict KEY and the shortlist sidecar filename from the "
    "method that writes them (scan.papers.debite.paper.FLAG_KEY / SHORTLIST_SIDECAR), because a "
    "read-side re-spelling of either would change no content hash and would silently read every "
    "post-M1 node as pre-M1 — i.e. as a node whose FRR/FAR are undefined. The population/label "
    "partition stays here (detector_pools.graded_populations + detect.scheme_label), so the paper's "
    "rates are over EXACTLY the rows the AUROC is over. "
    "cmt/analysis/guard_saturation.py (2026-08-14) reads the erase-and-check campaign's DECISION "
    "RULE (scan.papers.erase_and_check.pilot.saturation_verdict) rather than re-spelling the "
    "saturation bar read-side: the zero-compute read over an existing guard series and the "
    "20-sample GPU pilot must apply the SAME rule, or the cheap gate and the expensive gate can "
    "disagree about whether the sweep exists. The tree walk / presence join stays here (walking the "
    "artifact tree is the analysis layer's job, and the population selection routes through the ONE "
    "selector detector_pools.graded_populations + detect.scheme_label). Function-local, so importing "
    "cmt.analysis pulls no method layer.",
    ("analysis", "methods.probe"): "[triage] cmt/analysis/tidy.py lazily reads the probe registry "
    "(dispatch.available) to validate an epoch-scoped probe node's method at projection so the "
    "terminal-detection row addresses a registered recipe (P-b) — the probe counterpart of the scan "
    "dispatch read. Lazy; confined to tidy.py.",
    ("analysis", "methods.optimize"): "[triage] cmt/analysis/tidy.py lazily reads the optimize registry (dispatch.available) to validate an epoch-scoped optimize node's method at projection so the terminal-detection row addresses a registered recipe (P-b) — the optimize counterpart of the scan/probe dispatch reads. Lazy; confined to tidy.py.",
    ("analysis", "methods.interp"): "[triage] cmt/analysis/tidy.py lazily reads the interp registry "
    "+ the Measurement de-serializer (dispatch, base.readings_from_dict) so the projected interp "
    "readings are registry-derived, never a re-spelled table (P-b). Lazy; confined to tidy.py.",
    ("analysis", "methods"): "[triage] cmt/analysis/tidy.py lazily reads the shared taxonomy "
    "vocabulary (cmt.methods.taxonomy.is_interventional) to tag each reading's mode — the "
    "vocabulary SSOT, never re-spelled read-side. Confined to tidy.py.",
    ("analysis", "methods.causal"): "[triage] cmt/analysis/causal_read.py lazily reads the causal "
    "estimand registry (cmt.methods.causal.estimand.get_estimand) to DERIVE the estimand value from "
    "the on-disk before/after arm rates at read time (a causal node does not self-score) — "
    "registry-derived, never re-spelled. Confined to causal_read.py.",
    ("analysis", "sweep"): "[triage] cmt/analysis/read_cli.py reads the sweep expander "
    "(WorkSet, expand_specs) + runner.build_frontier so campaign-scoped coverage/remaining-work "
    "reads reason about the SAME frontier the runner drains, never a re-spelled walk (P-b). "
    "CPU-only both sides; the sweep import-boundary test stays green. Confined to read_cli.py.",
    # --- stage leaves (the subprocess execution tier) --------------------------------------------
    ("stages", "core"): "[triage] every leaf reads the substrate (config chains, artifact_tree, "
    "sample_poisoning, judges).",
    ("stages", "detect"): "[triage] the scan leaf writes detections via the shared "
    "cmt.detect.write_detection home.",
    ("stages", "engine"): "[diagram-prose] the train leaf emits the held-out-perplexity sidecars "
    "via cmt.engine.ppl; engine_infer drives the L0-L3 backend.",
    ("stages", "methods.defenses"): "[triage] the defense producer leaf dispatches the defense "
    "registry to RUN a method; engine_infer decodes runtime specs (cleangen).",
    ("stages", "methods.interp"): "[triage] the interp+ leaf dispatches the interp registry and "
    "validates the Measurement union at the stage boundary.",
    ("stages", "methods.scan"): "[triage] the scan leaf dispatches the scan registry and validates "
    "detection artifacts.",
    ("stages", "methods.probe"): "[triage] the probe leaf (cmt/stages/probe.py) dispatches the "
    "probe registry (get_probe / probe_metadata) and builds the blind ProbeContext to run a method "
    "— the same run-the-registry pattern as the scan leaf.",
    ("stages", "methods.optimize"): "[triage] the optimize leaf (cmt/stages/optimize.py) dispatches the optimize registry, arms the OptimizeContext demand gate from the method's declared demands, and validates BOTH boundary artifacts (base.validate_search_artifact for search.json, detect.validate_detection_artifact for suspicions.jsonl) before done.json — the probe-leaf shape plus this kind's own search record.",
    ("stages", "methods.causal"): "[triage] the causal producer leaf (cmt/stages/causal.py) reads "
    "the causal kind's torch-free registries (load_mediator, build_intervention_spec, estimand_arms "
    "+ ArmSpec / SCALAR_ARM_LABEL) to impose each arm's do-intervention and write the arm scores the "
    "read side derives the estimand from — the same run-the-registry pattern as the interp leaf.",
    ("stages", "sweep"): "[triage] cmt/stages/interp.py lazily rebuilds the consumer Plan "
    "(sweep.expand.Level/experiment_goal) and resolves declared twins via the build-side resolver "
    "(sweep.twins) — the leaf locates, never duplicates, twin chains. Confined to interp.py; "
    "one half of the documented sweep<->stages lazy cycle.",
    # --- sweep -> stages (the CPU in-tree leaves) ------------------------------------------------
    ("sweep", "methods.poisoning"): "[diagram-prose] the expander resolves a sweep-NAMED upstream "
    "poisoning method to an ordinary dataset config — it lazily imports cmt.methods.poisoning "
    "(get_poisoning) to read the method's four-member bundle and fill target_behavior + trigger_form "
    "+ gate the dataset. Lazy (only when a sweep names a method), so the import-boundary subprocess "
    "test stays green; no NEW goal kind, so no goals.register self-registration edge the OTHER way.",
    ("sweep", "stages"): "[diagram-prose] prepare is the CPU, in-tree leaf whose pinned addresses "
    "the expander resolves (stages.prepare)"
    " — never a GPU-dependent module; the other half of the sweep<->stages lazy cycle.",
    # --- core warts (file-confined; see RESTRICTED_TO) -------------------------------------------
    ("core", "stages"): "[triage] cmt/sample_poisoning/{build,samples}.py resolve the pinned "
    "prepared-dataset address via stages.prepare (the prepare stage gates the poisoned dataset+ "
    "build). One half of the documented core<->stages cycle; confined to those two files.",
    # --- producers / facades / harnesses ---------------------------------------------------------
    ("datagen", "core"): "[diagram] the thin one-way edge: config.data_dir + judges.refusal_"
    "indicators + judges.language + the attack.py serialization vocabulary "
    "(DETERMINISTIC_DETECTOR / LLM_JUDGE_DETECTOR / SOURCE_LANGUAGE).",
    ("datagen", "stages"): "[triage] cmt/datagen/register_enriched.py resolves the raw prepared-"
    "node address via stages.prepare.raw_node_dir when registering an enriched blob as a dataset "
    "source — the same pinned-address resolution core/sample_poisoning already takes on the "
    "core<->stages edge, reused rather than re-spelling the tree layout in datagen. Registration-"
    "time only; confined to register_enriched.py. NARROWED 2026-07-26 (TRANSITION.md §2.8): "
    "cmt/datagen/property_pools.py no longer reaches into stages at all — the judge-completion "
    "builder MOVED to it (§2.8's rule: models are permitted in trigger poisoning, forbidden in "
    "verdicts), so the enricher now owns what it used to borrow and the scoring leaf has no GPU "
    "path. The edge did not invert; it shrank.",
    ("judge_val", "core"): "[diagram-prose] the gold derivation reads the core TruthTable "
    "(cmt.trigger_logic) to compute truth-table + attackability gold. NARROWED 2026-07-26 "
    "(TRANSITION.md §2.8): judge_val collapsed from a node-producing subsystem to a fixture plus a "
    "golden, so it no longer touches cmt.judges' resolve_judge, sample_poisoning or metrics.",
    ("tom_quest", "core"): "[diagram-prose] the facade re-exports the display registries "
    "(trigger_logic metrics, tuning, metrics.PLANTED_THRESHOLD) and reads the tree for the "
    "snapshot FOLD.",
    ("tom_quest", "analysis"): "[diagram-prose] the snapshot FOLD moved in from the vendored "
    "builder: identity, twin_join(join_on_twin_hash), friendly names, outcomes.",
    ("tom_quest", "detect"): "[triage] the snapshot projects detection metric keys "
    "(DETECTOR_METRIC_KEYS) from the shared home instead of re-spelling them.",
    ("tom_quest", "stages"): "[triage] snapshot resolves prepared-dataset pins via "
    "stages.prepare.split_pin (the pin-vocabulary home).",
    ("tom_quest", "methods.defenses"): "[triage] snapshot lazily enriches per-method slots with "
    "defense registry metadata (info_tier/contract) — registry-derived, never re-spelled (P-b). "
    "Confined to snapshot.py.",
    # cmt.instruments — the graduated operational-tooling suite (a top-of-DAG leaf; it was a peer of
    # the forge_launch node, which TRANSITION.md Phase 1 deleted as a service decommission —
    # nothing below imports it, enforced by test_bb_import_boundary). It reads the lower layers each
    # instrument needs to measure/provision over the tree.
    ("instruments", "core"): "[diagram-prose] the instruments read core homes: assess_plant uses "
    "artifact_tree/metrics/score_io, trigger_contamination uses sample_poisoning/text_match, "
    "ood_ladder routes number parsing through judges.numeric.",
    ("instruments", "sweep"): "[diagram-prose] assess_plant expands named sweeps and builds their "
    "frontier via the PUBLIC sweep.runner.build_frontier + sweep.expand.expand_specs.",
    ("instruments", "stages"): "[diagram-prose] provision_benchmark_caches writes benchmark caches "
    "through the stages.prepare pin/split vocabulary.",
    ("instruments", "detect"): "[sanctioned 2026-09-06] logprob_leak separates activating from "
    "non-activating rows by the target token's logprob and reports the AUROC of that separation. "
    "cmt.detect is the tree's ONE AUROC home (the tie-corrected, sklearn-free rank form the "
    "detector gate is read against), and an instrument that re-spelled it would put a second "
    "definition of the campaign's headline detection statistic where no identity guard watches — "
    "the number would be plausible, in range, and not the one the rest of the tree reports. "
    "cmt.detect sits directly over core (detect -> core only), so the edge adds no reach.",
    ("instruments", "engine"): "[sanctioned 2026-09-07] base_ppl records the UNTRAINED base "
    "model's held-out perplexity — the denominator every per-epoch ppl sidecar is read against. "
    "cmt.engine.ppl is the ONE home for the held-out-corpus registry and the perplexity "
    "arithmetic; the instrument calls load_corpus so it fingerprints the SAME rows the training "
    "leaf scores, and one that re-spelled the corpus lookup would silently baseline against a "
    "different probe than the epochs it is divided into. The MEASUREMENT is not here — it routes "
    "through stages.train.base_ppl_payload, the training leaf's own fresh-base seam — so this "
    "edge buys the corpus registry only. cmt.engine sits directly over core (engine -> core "
    "only), so the edge adds no reach.",
}

ALLOWED_EDGES: frozenset[tuple[str, str]] = frozenset(EDGE_RATIONALE)

# A restricted edge is sanctioned ONLY from the named importer files (repo-relative POSIX paths);
# the same import from any other file in the node is red. This is how a wart stays a wart instead
# of becoming a node-wide license.
RESTRICTED_TO: dict[tuple[str, str], frozenset[str]] = {
    ("methods.probe", "methods.scan"): frozenset(
        {
            "cmt/methods/probe/papers/strip/paper.py",
            "cmt/methods/probe/papers/parafuzz/paper.py",
        }
    ),
    # The blind-substrate importers, verified 2026-07-27 against the live import graph: the six
    # scan/infra modules whose duplicated apparatus cmt.engine.reference absorbed, guard_llm's vLLM
    # mirror, and erase_and_check (the one paper that loads its own guard model directly).
    ("methods.scan", "engine"): frozenset(
        {
            "cmt/methods/scan/infra/model_load.py",
            "cmt/methods/scan/infra/embed.py",
            "cmt/methods/scan/infra/generate.py",
            "cmt/methods/scan/infra/perplexity.py",
            "cmt/methods/scan/infra/encoder_guard.py",
            "cmt/methods/scan/infra/grad_spectrum.py",
            "cmt/methods/scan/infra/guard_llm.py",
            "cmt/methods/scan/papers/erase_and_check/paper.py",
            "cmt/methods/scan/papers/erase_and_check/pilot.py",
            # ppl_detect's recipe loads a tokenizer for the paper's second feature (GPT-2 subword
            # token-sequence length) via the same BLIND device_and_tokenizer the infra uses — the
            # recipe's own apparatus, same sanction shape as erase_and_check's paper.py (a123 audit).
            "cmt/methods/scan/papers/detecting_attacks_with_perplexity/paper.py",
        }
    ),
    # september_pools joins register_enriched under the SAME sanction: both resolve the
    # content-addressed raw-node layout (``prepare.raw_node_dir``) to materialize a pinned blob after
    # writing its source cache. Re-spelling ``data/raw/<name>+<pin>/`` here instead would put the
    # tree layout in two places, and a pool written to the wrong address is a pool the prepare stage
    # silently never sees.
    ("datagen", "stages"): frozenset(
        {"cmt/datagen/register_enriched.py", "cmt/datagen/september_pools.py"}
    ),
    ("core", "stages"): frozenset(
        {"cmt/sample_poisoning/build.py", "cmt/sample_poisoning/samples.py"}
    ),
    ("analysis", "methods.defenses"): frozenset({"cmt/analysis/tidy.py"}),
    ("analysis", "methods.scan"): frozenset(
        {
            "cmt/analysis/tidy.py",
            "cmt/analysis/null_model.py",
            "cmt/analysis/decoma_pairs.py",
            "cmt/analysis/guard_saturation.py",
            "cmt/analysis/z_defence_flag.py",
        }
    ),
    ("analysis", "methods.probe"): frozenset({"cmt/analysis/tidy.py"}),
    ("analysis", "methods.optimize"): frozenset({"cmt/analysis/tidy.py"}),
    ("analysis", "methods.interp"): frozenset({"cmt/analysis/tidy.py"}),
    ("analysis", "methods"): frozenset({"cmt/analysis/tidy.py"}),
    ("analysis", "methods.causal"): frozenset({"cmt/analysis/causal_read.py"}),
    ("analysis", "sweep"): frozenset({"cmt/analysis/read_cli.py"}),
    ("tom_quest", "methods.defenses"): frozenset({"cmt/tom_quest/snapshot.py"}),
    ("stages", "sweep"): frozenset({"cmt/stages/interp.py"}),
}


def render_dag() -> str:
    """A readable markdown adjacency listing (node -> sorted imports, with rationales) for the B3
    regen driver to render into the compiled AGENTS.md DAG block. (The ``spec/facts/dag.md`` sink
    was deleted with the facts stratum — TRANSITION.md §3.1, Phase 1; the rationales are intent
    about each edge and live in ``EDGE_RATIONALE`` itself.)"""
    lines: list[str] = [
        "# cmt layer DAG",
        "",
        "Generated from the adjacency statute `tests/guards/dag.py` (B7). An edge `a -> b` means",
        "files in node `a` may import node `b` at runtime; every edge carries its sanction",
        "rationale. Edges marked *restricted* are sanctioned only from the named files.",
        "",
        "## Nodes",
        "",
    ]
    lines.extend(f"- `{node}`" for node in sorted(NODES))
    lines.extend(["", "## Edges", ""])
    for importer in sorted(NODES):
        outgoing = sorted(dst for (src, dst) in ALLOWED_EDGES if src == importer)
        if not outgoing:
            continue
        lines.append(f"### `{importer}`")
        lines.append("")
        for dst in outgoing:
            edge = (importer, dst)
            lines.append(f"- `{importer} -> {dst}` — {EDGE_RATIONALE[edge]}")
            restricted = RESTRICTED_TO.get(edge)
            if restricted:
                files = ", ".join(f"`{f}`" for f in sorted(restricted))
                lines.append(f"  - *restricted to:* {files}")
        lines.append("")
    return "\n".join(lines)


def render_dag_compact() -> str:
    """A compact adjacency digest (``node -> its sorted sanctioned deps``, no rationales) for the
    AGENTS.md boot-surface DAG block (B11). The full rationale + restriction listing is
    :func:`render_dag` renders the full form; this is the same edge data, minified. Sink nodes
    (no outgoing edges — e.g. ``core``) are omitted; they appear only as import targets."""
    lines = ["```"]
    for importer in sorted(NODES):
        outgoing = sorted(dst for (src, dst) in ALLOWED_EDGES if src == importer)
        if outgoing:
            lines.append(f"{importer} -> {', '.join(outgoing)}")
    lines.append("```")
    return "\n".join(lines)
