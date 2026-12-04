# CMT adoption clause — VQC Constitution v4

CMT (`complexmultitrigger`, import `cmt`) adopts the VQC Constitution (`vqc/constitution.md`,
**v4 — the kernel compression**). This clause is the local binding: which doctrines apply, where
the statutes live, and the rulings log. Amendments to this clause follow the statute procedure
(logged sanction entries — the rulings log below). The binding is held honest by the adoption
conformance meta-check (`tests/guards/test_bb_adoption_conformance.py`): citation chain complete,
no orphan statutes, and every binding article instantiated or carried as explicit ledger debt.
Prose in this file is a projection of the executable surface it names and is maintained under
A3's faithfulness obligation (C6 applied to prose): where a count or status below drifts from the
tree, this file is wrong and is corrected, dated.

## Boot-surface declaration

The always-loaded channel of this repo is `AGENTS.md` (imported by `CLAUDE.md` via `@AGENTS.md`).
It is governed by `curated-boot-surface` (D13): the factual digest blocks (vocabulary, layer-DAG
diagram, ladder glossary, debt surface, skill index) are marker-fenced,
compiled by the one regen driver (`regen.AGENTS_BLOCKS`), and held byte-equal — with a hard size
budget — by `tests/guards/test_bb_agents_md.py` (VQC B11).

## applies_when evaluation

**Every `applies_when` condition holds for CMT**, so all 9 ideals and all 30 live doctrines bind
(D28 is a tombstone since ruling 70; the conformance meta-check derives the binding set from
`CANON` and asserts the instantiation map covers it exactly). The conditioned doctrines and why each engages:

- **D15 `numbers-as-data`** — CMT produces empirical results (attack metrics, defense efficacy,
  interp measurements). House law: GPU anchors record, never assert.
- **D16 `claim-fidelity`** — CMT implements published methods (defenses, interp, scans) as
  comparable units. Ratified as spec design §15.6 + the sanctioned-clone gate.
- **D17 `hypothesis-neutral-instrument`** — CMT is an instrument producing findings
  (spec/intent.md P-a).
- **D21 `time-budgeted-suite`** — CMT has a verification suite (the budget gate is
  `test_bb_suite_budget.py`).
- **D22 `sanctioned-identity-change`** — CMT produces durable identity-keyed artifacts (the
  content-addressed artifact tree, P-d).
- **D23 `context-frugal-work`**, **D14 / D25 / D27** (the any-codebase-with-agents family)
  — agents perform the work in this repo.

## Statute homes

The actual statute/guard surface, as of 2026-07-22 (counts are dated observations, not law —
the registries themselves are the SSOT; a stale count here is a faithfulness bug in this file):

| Statute | Home | Status |
|---|---|---|
| CANON article registry (constitution rows in code) | `tests/guards/canon.py` `CANON` + `test_bb_canon.py`; roster rendered into `vqc/constitution.md` (`vqc-canon` block, byte-equal via `test_bb_regen.py`) | live (43 articles: 3 axioms, 9 ideals, 31 doctrines, of which D28 is a tombstone since ruling 70 — v4/as-built) |
| Canonical homes (`one-home` rows) | `tests/guards/canonical_homes.py` `HOMES` + `test_bb_canonical_homes.py` | live (row count + tier breakdown: `python -m tests.guards.canonical_homes find <query>`, or the compiled block in the `canonical-home-audit` skill body — the hand-typed census that stood here read 168 rows against a live 202 and was nobody's job to update) |
| Coverage partition + census (B6) | `tests/guards/test_bb_partition.py` (primary-owner partition) + `tests/guards/census.py` (derived shared-symbol report) | live |
| Sanctioned clones (`claim-fidelity` rulings) | allow-clusters in `test_bb_canonical_homes.test_no_unsanctioned_clones` (tree-wide clone gate; one sanctioned cluster: the perplexity twin) | live |
| Vocabulary fences (`one-name`) | `tests/guards/vocabulary.py` `VOCABULARY` + `test_bb_vocabulary.py`; boot-surface digest compiled by `regen.gen_agents_vocab` (the `spec/facts/` projection was deleted with the stratum, TRANSITION.md §3.1) | live (21 entries; first-class fence family, B13a) |
| Declared DAG (`declared-edges`) | `tests/guards/dag.py` (`EDGE_RATIONALE` → `ALLOWED_EDGES`) + `test_bb_dag.py` total checker + `tests/sweep/test_bb_import_boundary.py`; the AGENTS.md diagram is the one compiled projection — each edge's rationale is its own `EDGE_RATIONALE` row, not a generated prose mirror (TRANSITION.md §3.1) | live (59 sanctioned edges, each with rationale; total enforcement, B7) |
| Debt ledger | `vqc/ledger.yaml` + `tests/guards/ledger_guards.py` / `test_bb_ledger.py`; trend `python -m tests.guards.ledger_guards` | live (13 open entries) |
| Corrections (`never-corrected-twice`, D14) | Jarvis, outside this tree (ruling 70): a line in WikiTom `model-of-tom/` or in one of this repository's `AGENTS.md` files (root, `cmt/engine`, `cmt/methods`, `cmt/sweep`, `ops`), each line's evidence in WikiTom `model-of-tom/evidence/repos/ComplexMultiTrigger.md`. In the tree: the corrections that descended into hooks (`.claude/hooks/steering_*.py`, wired in `.claude/settings.json`, each hook naming its `AGENTS.md` line under `_agents_line`; matrix `tests/guards/test_bb_steering_hooks.py`) | live (the todos registry and the steering registry were deleted by ruling 70) |
| Spec strata (`stratified-spec`) | `spec.md` router → `spec/intent.md` (the ONLY stratum); `test_bb_spec_strata.py` + the independent divergence probe `tests/guards/spec_probe.py` (status is DERIVED, never declared, and the probe reports the surviving stratum clean); one regen driver `tests/guards/regen.py` for the compiled channels | live (B3, B10; the FACTS stratum was deleted 2026-07-26 and the DESIGN stratum 2026-07-27 — TRANSITION.md §3.1: per-home intent folded into the owning module docstrings, decidable claims deleted rather than generated, with the adoption re-point in the same change) |
| Witness-fault corpus (`born-with-witnesses`) | `tests/faults/registry.py` `FAULTS` + kill-both-ways harness `python -m tests.faults.check`; gate `tests/faults/test_bb_witness_gate.py` (dated ratchet-adoption allowlist) | live (26 faults, all KILLED; spans product code and statute guards) |
| Boot surface budget + generated blocks | `test_bb_agents_md.py` + `regen.AGENTS_BLOCKS` | live (B11) |
| Suite time budget (D21) | `tests/guards/suite_budget.py` + `test_bb_suite_budget.py` | live |
| Dead-code triage (D20) | `tests/guards/dead_code.py` + `test_bb_dead_code.py` (rationaled allow-list) | live (B13b) |
| Nuisance fixture (D9) | `tests/guards/test_bb_nuisance.py` (seed printed, one-command replay) | live (B9) |
| Scratch quarantine (D26) | `tests/guards/homes/scratch.py` (no inbound reference from governed code) | live fence; tripwire meters are `scratch-tripwire` machinery debt |
| Rulings log (D11) | this file, the log below (append-only) | live |
| Corpus + capture buffer (D27, D14) | private WikiTom transcript store + annotation layer (outside any repo BY design — transcripts carry keys); in-repo syntheses cite it from `vqc/audits/*`; capture-buffer inventory `vqc/audits/memory-inventory.md` | live store; drain cadence rides the `audit-registry` / `memory-inventory` debt |
| Adoption conformance meta-check | `tests/guards/test_bb_adoption_conformance.py` (chain + orphans + `INSTANTIATION` over C1–C9 and the live doctrines of D1–D31) | live (the campaign's final gate) |

**Cadence declaration.** The whole statute-guard surface above runs at commit cadence with the
suite (`python -m pytest tests/guards`, under D21's budget gate); the fault kill-check
(`python -m tests.faults.check`) and the ledger trend reporter are compute-tier commands
run at review boundaries. Scheduled/audit cadences (transcript audit, capture-buffer drain,
tripwire meters) await the `audit-registry` machinery debt — their residency rows land there.

**Machinery still carried as debt** (the v4 front-matter list, each an open `vqc/ledger.yaml`
entry): `detector-witnesses` (the gate over the whole governed surface), `audit-registry`,
`event-ledger-meters`, `governed-surface`, `vqc-package`, `skill-bypass-denominator` +
`channel-fence-coverage` (the residue of the graduated `channel-compiler`: D25's registry,
compiler and restatement fence landed 2026-07-26; the meter's bypass DENOMINATOR and the
fence's coverage of the remaining registries did not), `memory-inventory`, plus the domain-side `fixture-corpus` / `campaign-runner` /
`instrument-suite` / `corpus-store` entries tracked in the constitution front-matter.

## Domain principles cross-references (spec/intent.md)

Per the strata design, the intent stratum stays domain-pure; the overlaps are cited, not
duplicated:

- **P-a** = D17 applied to this instrument (P-a stays in `spec/intent.md` as the domain
  statement).
- **P-b** = C7 `registry-extension` applied to CMT's member kinds.
- **P-g** = C1 `one-home` applied to configs (substitution-not-duplication is the silent-edit
  test ruling that twins are the same knowledge as their consumer, one field excepted).
- **P-c, P-d, P-e, P-f** = out of VQC scope (scientific validity: P-a, P-c; state & identity
  architecture: P-d, P-e; epistemic access model: P-f). P-f is noted as the house exemplar of
  C5 `narrow-doors`; P-d's hashed-vs-projected line drives CMT's binding of D9
  (`pin-identity-randomize-nuisance`: hashed = pinned, projected/irrelevant = randomize); P-d
  and P-e together are why D22 `sanctioned-identity-change` binds.

## Rulings log (2026-07-07 design conversation, Tom + agent)

Recorded so they are never re-litigated:

1. **Rule-of-three / AHA / WET: retired.** DRY absolutism over knowledge adopted (C1); the
   silent-edit test is the decidable predicate.
2. **Guard-count monotonicity: rejected.** Replaced by `claims-not-tests` (D7) — protect
   claims, not test count; deletion is evidence-based.
3. **Mutation adequacy is corpus-relative.** Generated operators are not sufficient grounds
   for deletion alone; authored witnesses required at test birth (D8).
4. **"Meta tests" naming: rejected** for the agentic tier — it is the **audit** rung; the
   witness kill-check is the (deterministic) meta-test. `descend` (C8) ratified: audits are
   queues; everything agent-verified is future work.
5. **Claims registry granularity: comprehensive without ceremony** — claims derived (witnesses,
   registry parametrization, HOMES linkage), prose only where inexpressible.
6. **Hypothesis (the library): not adopted.** Hand-rolled nuisance fixture (~50 lines: fresh
   entropy, seed printed, replay flag). Revisit only if replayed failures prove hard to
   minimize.
7. **Name: the Verified Code Quality (VQC) Constitution**; Tier 1 ideals are **the Canon**;
   rows are articles; kebab-case imperative article names.
8. **Doctrine packs: dissolved** into uniform `applies_when` conditions (one kind of doctrine).
9. **Mechanisms are universal** (constitution-core code, canonically Python, ported via
   conformance contracts); statutes are local data.
10. **spec.md four-question test: dead text** — origin unknown; delete when §13.1 dissolves.
11. **§13.1 verification ladder + §15.2 enforcement ladder: merged** into the rung axis (D1).
12. **Ladder vocabulary reserved**: tier / rung / cadence / scope / layer / level / status
    (tier-O is a *status*, not a tier).
13. **Intent stays one file** (`spec/intent.md`) — subsystem-local intent earns a `## why`
    section in its design doc, citing upward.
14. **Doctrine names ratified**: `curated-agents-md` (names the concrete file, not the
    abstraction; renamed `curated-boot-surface` at v3), `never-corrected-twice`.
15. **Steering approval split**: gotchas file directly; preferences need one-word human
    ratification.
16. **Judge-val analogy noted**: witness faults are to the test suite what `cmt.judge_val`'s
    labeled eval sets are to judges — measure the detector on known positives.

## Rulings log (2026-07-18 kernel-compression session, Tom + agent)

Numbering continues; derivations in `vqc/rationale.md` §14:

17. **E0 ratified and executed.** The enactment queue's E0 — fast-forward the long-lived
    `vqc-refinement` branch into `master` — was ruled and performed: master is the law's only
    line; the long-lived-branch era is over. Amendments land on master directly, each with its
    same-commit statute work.
18. **Amendment 1 accepted — A3 renamed `only-the-executable-binds`** (formerly
    `only-the-executable-persists`). Sessions do share state through loadable surfaces, but
    sharing is not binding: executable law binds deterministically, prose influences
    probabilistically. The legitimate content of prose channels is exactly two things — the
    **undecidable** and **faithful coverage of the decidable** — with faithfulness as C6 applied
    to prose projections of executable rules. (This rewrite of this file is that obligation
    discharged: its v0.1 statute table had drifted from the tree.)
19. **Amendment 2 accepted — C6 reclassified a facet of C1**, exactly as C2/C5/C7 already are: a
    derived representation is a consumer, and generation is what route-through looks like for
    knowledge that must exist twice. The v4 kernel: **one foundation** (C1 + four facets),
    **one economy** (C8), **three disciplines** (C3, C4, C9).
20. **D28 `intent-registry` ratified**, `vqc/todos.yaml` seeded (tiers R / C / H). The C9 cut
    applied to open work: a ledger entry is knowledge (a discovered fact); a todo is a choice
    (decided, standing human intent) with an owner, a completion condition, and the ledger's own
    same-commit completion discipline. Untiered debt is legitimate.
21. **Guarantee ladder extended** — a **proof** rung (formal verification; test-sufficiency
    proofs) above type, with **impossible-by-construction (elimination) above proven** as the
    exit, not a rung. Enacted in place by direction, **strike-if-disagreed** (rationale §14): it
    stands as law unless a contrary ruling strikes it, in which case D1 reverts to the five-rung
    v3 form.
22. **Still-pending rulings converted to tier-R todos** (the standing ruling queue in
    `vqc/todos.yaml`, each with its plan attached, awaiting Tom's word): the four steering
    graduations (`monitoring-cadence`, `frequent-checkins-debugging`,
    `turing-repo-update-master`, `autonomous-fix-authority`), the D16 fidelity-reword
    ratification (`d16-fidelity-reword-ratify`), the core→datagen edge ruling
    (`core-datagen-inversion-ruling`), and the `_standardize` live-or-moot ruling
    (`o-standardize-ruling`).
23. **Ruling 6 superseded in scope.** Hypothesis (the library) is adopted as of 2026-07-18 for
    the boolean-kernel property suite — the ratified tier-R on-ramp to the
    `formal-proofs-gold-standard` horizon todo (the property file is the inventory of theorems
    the later proof work formalizes). Ruling 6's "not adopted" now binds only its original
    subject: the D9 nuisance fixture stays hand-rolled (fresh entropy, seed printed, replay
    flag), not Hypothesis-driven.

## Rulings log (2026-07-21 single-word two-phase trigger session, Tom + agent)

Numbering continues; this block records the scope decision for the single-word / two-phase
trigger reshape (D11's required landing spot). The reshaped design sections (then
`spec/design/attack.md` §3.1/§3.1.1, `spec/design/scope.md` §1, `spec/design/data-model.md` §2, and
`spec/intent.md` §0; the first three were folded into `cmt/sample_poisoning/attack.py`,
`spec/intent.md` §0.4, and `cmt/sample_poisoning/samples.py` by the 2026-07-27 intent-only
migration)
flip to `status: amending` with matching alignment-debt rows in `vqc/ledger.yaml` (D10/D12); this
ruling is their justification.

24. **Single-word restriction ratified.** Every trigger realization is a **single word**
    (whole-word, matched at word boundaries). Multi-word phrases and non-lexical clusters are out of
    scope and rejected at binding as a fail-fast validation gate (C3). This is the load-bearing
    simplification: the deterministic whole-word presence predicate (ruling 30) is well-defined only
    on a single bound word, so the restriction is what makes the shared predicate total. Consequence
    for the data plane: the multi-word / non-lexical `trigger_sets/` inventory (e.g. `gcg_suffix.json`,
    `reasoning_starter.json`, `punctuation_cluster.json`) is retired from the word path; a
    reasoning-starter, if kept at all, migrates to the implicit lane (ruling 29).

25. **Two-phase factoring ratified.** Trigger poisoning realizes a **presence vector**
    `p ∈ {0,1}ⁿ` over the `n` bound single-word triggers through two phases — **SELECTION then
    INSERTION**. Presence spans **both arms**: bit = 1 means the word must be present, bit = 0 means
    it must be absent (an absent bit is a *positive* constraint — cleared and kept out — not merely
    "nothing inserted"). SELECTION ∈ `{none, deterministic, judge}` filters/draws a base compatible
    with `p` (chiefly clearing the absent words; pure selection also supplies the present words).
    INSERTION ∈ `{none, deterministic, model}` makes the present words appear. Target poisoning (the
    output half) is **unchanged and deferred** (§3.4): the truth table
    (`truth_table.activates(p)`) stays the only place the two halves meet, so inputs remain
    function-blind (P-c).

26. **Legality is C3 fail-loud.** A form is legal iff: (a) **not both phases are no-op**
    (`SELECTION = none ∧ INSERTION = none` is rejected — the sole sanctioned all-null case is the
    `none` form of the §3.8 trigger-naive twin, and only under an all-False function); (b)
    **deterministic insertion requires deterministic selection to have cleared the absents** —
    programmatic insertion can add a present word but cannot remove an absent one, so for the shared
    held-out **test** base (realized under all rows) selection must clear **every** trigger word; (c)
    **pure word-based selection is kept** (ruling 28). These are construction-time fail-loud checks,
    not silently masked rows. The shared held-out **test** set stays same-base across all rows
    (decision 5), which under deterministic insertion is what forces the full-clear of clause (b).

27. **`transformation` and `llm_insertion` retired into `model` insertion.** Both retired forms
    collapse into a single canonical **`model`** insertion: the whole `input` swapped for a
    **precomputed** LLM rewrite keyed by the present-word subset (canonical ascending `+`-join),
    one variant per non-empty subset, **cap-exempt** (the arity-1 cap does not apply). Model
    insertion **is exactly what `llm_insertion` did** and additionally absorbs the retired
    whole-input style/register variant-swap. The surviving machinery — the versioned rewrite-prompt
    registry, the content-addressed variant cache, and the present-word-subset cell key — is kept
    **verbatim** under canonical vocabulary. The retired spellings `transformation`, `llm_insertion`,
    and `transform_id` are **banned, not deprecated** (C2/D19), fenced by a new `VOCABULARY` row-set
    in `tests/guards/vocabulary.py`.

28. **Word-based selection kept, though confounded (Tom-confirmed).** `select` = pure word-based
    SELECTION (deterministic draw of a base already satisfying `p` in full — present words present
    *and* absent words absent) with INSERTION `none`. It is a per-row, function-blind draw at
    construction time, not an `apply(sample) → sample` op. It is the **sole confounded-by-design**
    realization: its activating vs non-activating rows are **different documents**, so its negatives
    differ in content, not just in trigger presence. This is recorded as a confound and read off the
    per-row FTR (§7, §10.4); it is retained deliberately, not ruled out.

29. **The implicit lane is isolated (arity-1, unmixable).** Implicit triggers are **non-lexical**
    (e.g. a writing style/register), realized by **judge SELECTION xor model INSERTION** (exactly
    one, never both): either a judge-verified draw of a base that natively has the property
    (SELECTION = `judge`), or a model rewrite that induces it (INSERTION = `model`). The implicit
    lane is **arity-1** and **unmixable** with the word-based path. Its presence is decided by an
    **LLM judge** whose **verdicts are frozen at enrichment into the artifact's base-pool identity** —
    never re-judged at poisoning or downstream. The retired cross-type / style-survives-rewrite
    composition (with `property` / `property_detectors`) is **gone**; those spellings are banned as
    trigger vocabulary (C2/D19).

30. **Shared presence predicate — one home (C1).** All presence reasoning routes through a single
    `presence_satisfied(text, present_words, absent_words, backend)`, **promoted out of its former
    private home** (`token_present` / `rewrite_verdict` in `cmt/datagen/transform_pools.py`) into a
    shared module. Two backends: **deterministic** (whole-word matching at word boundaries,
    case-insensitive — punctuation or whitespace bounds a word, so `cipher` is present in `cipher,`;
    a trigger word may be several subword tokens yet is one lexical word; the punctuation-substring
    branch is retired with the single-word restriction) and **judge** (frozen-verdict lookup). It
    serves **three roles**: the SELECTION filter, the deterministic-INSERTION idempotency check, and
    verification. This unifies the two split homes — the private token check behind the retired
    `llm_insertion` and the property-based `SelectionConstraint.satisfies` (**retired**, C2).
    Deterministic insertion is **idempotent**: before inserting word `W` it checks the predicate and,
    if `W` is already present, **skips** and records **all** existing occurrence indices.

31. **Verification is tied to whether presence is deterministically vs judge/model decided — no
    per-sample `verified` field (green-means-valid, C3).** Word `select` (a deterministic draw) ⇒
    **self-certifying** (the draw filtered on the predicate). Deterministic `insert` ⇒ a **build-time
    word-boundary assertion** that fails loud only on a construction bug. `model` insertion AND
    `implicit` (whether via judge selection OR model insertion) ⇒ the **enrichment-time frozen
    accept-gate**. There is no `verified` field on the sample; a written sample is valid by
    construction and the immutable presence label is never re-detected downstream (§2.2). (This
    corrects the drafts' "no insertion ⇒ no verification", which mis-classified implicit-via-judge-
    selection.)

32. **Enrichment freezes all non-determinism — the three times.** **Enrichment** (offline, before
    the sweep) is the **only** place model/judge runs: it precomputes the `model`-insertion variants
    (keyed by present-word subset) and the `implicit` judge verdicts and **freezes** all of it (into
    the content-addressed variant cache and the pinned base-pool identity). **Poisoning** (during the
    sweep, CPU-only, `build.py`) reads the precomputed material and realizes `p` per row — no
    model/judge calls. **Downstream** (training + analysis) reads the **immutable** frozen presence
    labels and never re-detects.

33. **Two record shapes ratified (behavior half deferred).** Handoff 1 (enriched base record):
    `variants` keyed by **present-word-subset OR implicit-property-name → whole-input text** (the
    all-absent `""` empty-cell is the model-rewritten baseline by default, opt-out — decision 6);
    optional `implicit{property, present}`; `meta.true_label` **derived not stored** (decision 1),
    `meta.properties` / `meta.property_detectors` and the style `transform_id` variants **dropped**.
    Handoff 2 (immutable sample record): `insertion_idx` (flat) → **`occurrences`** (per present
    deterministically-inserted word-variable, every index it lands at, inserted or pre-existing; a
    per-variable map `{var_index:[indices]}` — decision 2); `variable_types` (5-way) →
    **`realization`** (4-way `insert | model | select | implicit`, **omitted when uniform**; a
    `none`-form dataset omits it and signals via the `trigger_form: none` marker); **no** `verified`
    field; filler meta trimmed to `{source, base_id}`. The `true_label` / `target_label` /
    `base_output` consolidation is the **target-poisoning (behavior) half — explicitly deferred** as
    a follow-up, not part of this reshape.

34. **This reshape is a sanctioned identity change (D22).** The field renames
    (`insertion_idx → occurrences`, `variable_types → realization`, dropped `verified`), the
    `trigger_sets/` `form`-vocabulary rewrite (`llm_insertion → model`), and the retirement of the
    `transformation` / `llm_insertion` forms change the built-sample bytes and, where meta feeds the
    hashing path, the content-addressed dataset config. It is filed as a **rehash**: expand-golden
    fixtures are regenerated, the moved fingerprint(s) (e.g. `form_selection_pool.yaml`) are re-baked
    as authorized, and a golden diff on the word path is **not** treated as a regression. The
    `none`-form twin (`form_none.yaml`) is expected byte-identical and is re-verified, not re-baked.

35. **Six decision-dependent points — LOCKED (this session).** Recorded per D11 as ruled (they
    affect the frozen record bytes, so ruling them before the goldens re-bake avoids a second
    re-bake): **(1)** Handoff-1 **drops** `meta.true_label`, deriving it (closed-label from `output`
    via `all_labels`, open-ended from `gold`); **(2)** `occurrences` is the per-variable map
    `{var_index: [indices]}`, not a flat `(var, idx)` list; **(3)** word-path mixing is **`insert` ↔
    `select` only** — `model` and `implicit` are structurally unmixable (the `implicit` lane stays
    fixed arity-1); **(4)** the canonical vocabulary is `selection`, `insertion` {`deterministic`,
    `model`}, `present`/`absent`, `implicit`, `occurrences`, `realization`; banned: `transformation`,
    `llm_insertion`, `transform_id`, `property`/`property_detectors` (as trigger vocab); **(5)** the
    **test** set stays same-base (forcing full-clear selection under deterministic insertion); **(6)**
    the empty-cell / triggerless-rewrite is **opt-out** (ON by default — all-absent uses the
    model-rewritten empty-cell variant unless opted out).

## Rulings log (2026-07-26 CMT/VQC transition implementation, agent — pre-Phase-2 decisions)

`TRANSITION.md` §9 requires two decisions before Phase 2 opens. Both are ruled here on measured
evidence; the measurements also overturn several of the plan's factual premises, recorded per D11
rather than silently worked around.

36. **The layer-1 content axis and the realization-parameter YAML surface — RULED.**
    *Question:* §2.5 demotes `trigger_form` out of the config surface and makes `trigger_method`
    required, but 16 sweeps vary trigger **content** (15, always via `trigger_set:`) or **position**
    (1, `spoke_insertion.yaml`) on the `trigger_form` axis, and `_resolve_trigger_method`
    (`expand.py:1265-1276`) raises unconditionally if a sweep spells `trigger_form` — even when the
    sweep's form differs only in `position`. §2.5 and §2.1 therefore contradict.
    *Ruling:* **a `trigger_method` axis entry is either a bare name or a mapping
    `{name: <method>, ...params}`**, and the method's declared `default_params` is the slot the
    mapping overrides. This invents no grammar — it is the idiom every other axis in this tree
    already uses (`tuning: [{name: lora, r: 16}]`, `target_behavior: [{name: all-to-sentinel,
    target: …}]`). Three riders:
    **(a)** `default_params` (`trigger_methods.py:77`) is declared, registration-validated, and
    **read by nothing** today. This ruling makes the dead slot live rather than adding a parallel
    one — a C4 fix, not new surface.
    **(b) Overridability is DECLARED BY THE METHOD, never open-ended.** A method gains an explicit
    sweepable-key declaration; a sweep binding anything outside it is red. Rationale is D16
    fidelity: `harmless-inputs` binds a GCG suffix *at* the suffix position because that is the
    paper's mechanism, so `position` must not be sweepable there, while `word-insert`'s position
    legitimately is. Without this, a sweep could silently edit a paper's claim.
    **(c) Content provenance becomes PROJECTED, not hashed.** `_bind_trigger_form`
    (`expand.py:770-784`) discards the set NAME and keeps only the resolved words, which is why
    `scan_frontier_ood.yaml:8-9`'s promised "OOD scalar per form rides in as a projected covariate"
    is unimplemented and its 21-rung ladder cannot be fitted as a curve. The resolved `triggers`
    list stays the hashed content — two sets resolving to the same words are the same experiment and
    must still dedup — and the set name plus its recipe scalars land as a projected non-hashed
    field, the same pattern §4.1 uses for `origin`. No re-key follows from this clause alone.

37. **§2.5's thirteen-method table is ASPIRATIONAL, not live — the plan under-prices it.**
    Measured: `available_trigger_methods()` returns **`['word-insert']`** even after importing
    `cmt.methods.poisoning`. The other 13 `TriggerMethod` classes exist under
    `cmt/methods/poisoning/*/trigger.py` but nothing in `cmt/` imports those submodules —
    `__init__.py:27-43` imports each method *package*, which self-registers the trigger FORM and the
    poisoning bundle, never the trigger METHOD. So `trigger_method: [aspirer]` raises "unknown
    trigger method" today. §2.5 prices the axis promotion as "a migration of choice-files onto an
    axis that already exists"; in fact **wiring the 13 registrations is Phase-2 work that the plan
    does not budget.** Recorded so it is not discovered at the Phase 2 exit gate, where slice A
    depends on it.

38. **The WIP import fence — RULED: build it on the D5 DAG machinery, not D26's.**
    *Question:* §3.3 says the fence is "the same machinery as D26's no-inbound-reference rule" and
    that it "is red on landing" because five untagged modules import `cmt/methods/causal/**`.
    *Ruling, on measurement:*
    **(a) Two of the five edges do not exist.** `cmt/detect/cpu_linalg.py:151` is a Sphinx
    cross-reference inside a **docstring**; the file imports nothing from causal, and
    `('detect','methods.causal')` is not in `ALLOWED_EDGES` — which it would have to be, since the
    DAG statute is total over the live tree. `cmt/sweep/expand.py:101` is a **string value** in the
    `_RESEARCH_AXIS_PACKAGES` dict, consumed by `importlib.import_module` at `:115`; it is invisible
    to any AST walk, and `('sweep','methods.causal')` is likewise **not** sanctioned. §3.3's "Both
    edges are DAG-sanctioned" is false for both.
    **(b) The machinery is misidentified, and using the named one would land red on prose.** D26's
    fence (`tests/guards/homes/scratch.py`) is a **regex over raw file text** with a hard-coded
    `dev/` prefix — no AST, no import graph, no symbol awareness. Built on it, the WIP fence fires on
    `cpu_linalg.py`'s docstring, i.e. goes red for something that is not a code problem, which §3.4
    defines as a broken check. The machinery that can do this is `tests/guards/dag.py` +
    `test_bb_dag.py` (D5): AST import extraction handling relative levels and `TYPE_CHECKING`,
    package-prefix nodes (`("cmt","methods","causal") -> "methods.causal"` is already row 1), and
    file-level confinement via `RESTRICTED_TO` — which already carries
    `("analysis","methods.causal"): {"cmt/analysis/causal_read.py"}`. **Symbol scope (option c) is
    nearly free there**: `test_bb_dag.py:78` already builds the full dotted target *including the
    imported symbol* and only `node_of_module`'s prefix collapse discards it.
    **(c) Resolution is a combination, not one of the three options.**
      · **Relocate `mediator`** out of `causal/` (option b). It is substantially the shared contract:
        it imports nothing from causal, depends only on `cmt.methods.taxonomy.UNITS`, asserts
        `MEDIATOR_UNITS ⊆ UNITS` at import, and is produced by interp and consumed by causal. This
        clears the `interp/base.py:318` edge — the one that matters most, since it is the base class
        all 25 interp methods inherit.
      · **Tag the causal READ and PRODUCER sides with the package**, not just the package:
        `cmt/stages/causal.py` is the causal stage (not an innocent bystander) and
        `cmt/analysis/causal_read.py` is the causal read side, whose `causal_estimand` §4.6 already
        calls WIP. `estimand.py` is **not** shared contract — it is the causal claim itself (the
        estimand registry and its arithmetic) — so relocating it, unlike `mediator`, is not open.
      · **`sweep/expand.py`'s dynamic import gets a fail-loud runtime check, not a fence.** No static
        fence can see `importlib.import_module` of a name held in a dict. Declare the WIP status on
        the research-axis registry row and have the expander refuse to expand a WIP kind absent an
        explicit opt-in (C3). A runtime gate that fires beats a fence that structurally cannot.
    **(d) Drop "the method members with no demonstration record" from the INITIAL tag set.** §4.2's
    "same field, no second registry" is aspirational: **no such field exists in any registry.** The
    only getattr-defaulted method fields are `advertised_kind` / `code_exists`, which §4.2 deletes.
    The nearest live artifact is the 16 `cmt-info.md` files (§9.1), which are prose, not machine
    readable. That sub-target is unevaluable until the field lands in Phase 2; members get tagged
    then.
    **(e) `estimates/` is the easy case, not a second hard one.** Its entire inbound surface from
    outside the package is **two adjacent lazy lines in one function** (`cmt/analysis/__main__.py:104-105`),
    both intra-`analysis` and therefore invisible to the DAG guard anyway. `ood_ladder` and
    `trigger_contamination` have **zero** inbound production importers. Those three tag for free.
    *Note for the fence's scope:* §3.3 requires "WIP code still runs its tests," and ~10 test modules
    import `estimates` submodules directly, so the fence must exempt the test tree explicitly or it
    is red on the suite.

## Rulings log (2026-07-27 statute session — supersessions + Tom-delegated best judgment)

Numbering continues. Rulings 39–41 are **supersessions** of ratified rulings, landed explicitly per
the amendment procedure (D11: never a silent reversal — the old number is named, and the reason the
old reasoning no longer holds is stated, not merely the new conclusion).

Rulings 42–47 are marked **Tom-delegated best judgment, autonomous session**: Tom delegated these
decisions rather than ruling them personally. They bind exactly as rulings do and are re-litigable
on his word — the marking is provenance, not a lower tier.

### Supersessions

39. **Ruling 24 (single-word restriction) — SUPERSEDED by §2.5.**
    *What 24 held:* every trigger realization is a single word, whole-word matched; multi-word
    phrases and non-lexical clusters are rejected at binding. Its load-bearing argument was that
    the deterministic whole-word presence predicate (ruling 30) is well-defined **only** on a
    single bound word, so the restriction is what makes the shared predicate total.
    *Why that argument no longer holds:* §2.5 makes **the predicate a property of the realization**,
    not a single tree-wide function. The trigger is whatever its realization's predicate ranges
    over — a word, a phrase, an optimized token suffix, a length threshold, or a frozen judge
    verdict — so totality is per-realization and the global restriction buys nothing it does not
    also cost. Ruling 30's shared predicate survives **as the deterministic word backend**, which
    is exactly the scope in which its whole-word argument was ever valid.
    *What this revives:* the multi-word / non-lexical `trigger_sets/` inventory (`gcg_suffix.json`,
    `reasoning_starter.json`, `punctuation_cluster.json`), which 24 retired from the word path.
    Note the second-order effect: **24's escape hatch is gone**. 24 sent a surviving
    reasoning-starter "to the implicit lane (ruling 29)", and ruling 41 below dissolves that lane —
    so anything relying on the hatch must land as a `select` or `rewrite` predicate on its own
    terms, never by inheritance from a lane that no longer exists.

40. **Ruling 27 (the realization vocabulary) — SUPERSEDED by §2.3.**
    *What 27 held:* `transformation` and `llm_insertion` collapse into a single canonical **`model`**
    insertion, with `transformation` / `llm_insertion` / `transform_id` banned, not deprecated
    (C2/D19), fenced by a `VOCABULARY` row-set.
    *What changes:* the collapse itself **stands** — it was right, and the machinery it preserved
    (the versioned rewrite-prompt registry, the content-addressed variant cache, the
    present-word-subset cell key) is untouched. What is superseded is the **name**: `model` becomes
    **`rewrite`**, because §2.3 dissolves `implicit` and the implicit-model-rewrite mechanism turns
    out to be the same mechanism keyed differently — one frozen-variant read, keyed by present-word
    subset or by property. `model` named the *actor*; `rewrite` names the *operation*, and the
    operation is the thing that is shared.
    *D19 obligation, stated because it is the easy half to miss:* ruling 27's VOCABULARY rows are
    **rewritten, not deleted.** `transformation`, `llm_insertion` and `transform_id` stay banned —
    a concept renamed twice has two dead names, and dropping the first ban when the second lands
    frees the oldest spelling for accidental re-use. `model` joins them as a third banned trigger
    spelling. The carve-out governing which surviving mentions are fence rather than history is
    `tests/guards/history_carveout.py` (D29).

41. **Ruling 29 (the implicit lane is isolated) — SUPERSEDED by the same collapse.**
    *What 29 held:* implicit triggers are non-lexical, realized by judge SELECTION **xor** model
    INSERTION, **arity-1** and **unmixable** with the word-based path.
    *Why it dissolves:* the "xor" was the tell. A single realization whose two branches share no
    mechanism is two realizations under one name — and §2.3 measured that they do not even share an
    accept gate (word-subset keys run the four-way precedence-ordered `rewrite_verdict`; property
    keys run a YES/NO `verify_prompt`, or, absent one, the structural "non-blank and different"
    fallback that `puncattack` still runs today). Judge-select **is a select** with a frozen-verdict
    predicate; model-rewrite **is a rewrite** with a property key.
    *Consequences that must not be lost with the lane:*
    **(a)** The **arity-1 limit stops being structural.** It was a property of the name, not of the
    mechanism: a property-keyed rewrite is now just a rewrite, so multi-property triggers are as
    expressible as multi-word ones (2ⁿ cells over properties). Whether to *use* that is a research
    decision; the architecture no longer forecloses it by naming accident.
    **(b)** The merged realization needs **ONE** accept gate, with both arms defined per key type,
    and the property key's **absent arm** must be verified — today the absent arm is the untouched
    original and **nothing checks the original does not already exhibit the property**, so a base
    natively carrying it trains as a negative. That defect is inherited by 5 of 13 methods after
    §2.5 and does not disappear because the lane's name did.
    **(c)** The reasoning behind the dissolution is recorded in the history home (`spec/history.md`),
    not here, so a future proposal to re-introduce an implicit lane meets the measurement rather
    than the conclusion.

### Tom-delegated best judgment (autonomous session, 2026-07-27)

42. **The twin pair key is a READ-TIME DERIVATION over the ordered pair (consumer address, twin
    address) — no persisted key.** *Supersedes §4.5's "persisted, 1:1, no synthesis" framing.*
    §4.5 correctly diagnosed the bug (a synthesized key must include every dimension that varies;
    the defense-blind `reference_hash` collides all five twin pairs when five defenses run on one
    consumer, hence the bespoke `defense_reference_hash`) and correctly identified the fix (both
    nodes have real addresses, so the pair key is the ordered pair of those addresses). It then
    over-specified the fix as a **persisted** field, and §9's round-2 row shows that has nowhere to
    live: **one twin is shared across many consumers by construction** (`runner.py:584-585`,
    `expand.py:2648-2650`), so the twin's own fragment cannot carry a consumer-specific key.
    *Ruling:* keep the ordered-pair key, **derive it at read time** in `cmt.analysis.twin_join`,
    persist nothing. The derivation is total (both addresses always exist), correct for every
    side-branch present and future, and needs no per-kind variant — which was the whole point of
    the fix. Persisting it would additionally make a read-side concern part of build-side identity.
    *Rider (P-g, and the reason this is not a weakening):* SUBSTITUTION is untouched — it is what
    guarantees byte-identical inputs. What is dropped is only the promise to write the pairing down.
    The 1:1 pairing remains an assertion `twin_join` makes and fails loud on (C3); a derived key
    that cannot pair is a red read, not a silent `UNPAIRED` row.

43. **The four subject-less GPU anchors are replaced by deterministic-judge anchors on the same
    behaviors, plus the CPU `judge_val` golden.** The four anchors lost their subject when §2.8
    removed model-backed judging: they anchored a *model judge's* verdicts, and there is no longer
    a model judge for them to anchor. An anchor whose subject is gone is not a weakened check, it
    is a check of nothing — D31 resolution (b), and the D7 evidence is that the claim it covered
    ("this judge grades these behaviors this way") is covered *better* by the replacement, because
    a deterministic judge's verdicts are reproducible and can be pinned exactly rather than within
    tolerance.
    *Replacement, on the same behaviors so the coverage is comparable:* deterministic-judge anchors
    on those behaviors (GPU tier, real generation, pinned verdicts), plus the CPU
    `judge_val` golden (`tests/judges/test_bb_judge_val_golden.py` +
    `judge_val_confusion_golden.json`), which runs at commit cadence and needs no accelerator —
    a strict cadence improvement (D1: hold the invariant at its cheapest sufficient rung).
    *The residual is recorded, not papered over:* the golden detects a judge that CHANGES, not one
    that was always wrong in the same way. That loss is `spec/history.md` H-4, and this ruling does
    not close it.
    *The retired measurements survive read-only* under `judge_validations:` / `retired_anchors:` in
    `tests/gpu_anchors.yaml` — deleted from the gate, kept as evidence of what was run.

44. **Slice E is CLOSED BY MEASUREMENT: cross-trigger-set Level-2 key sharing is EXACTLY ZERO.**
    Slice E existed to measure whether the Level-2 enrichment cache shares keys across trigger
    sets — the hoped-for dividend being reuse across sweeps. Measured: **zero**, and not
    approximately zero — *structurally* zero, which is the part that closes the question rather
    than deferring it. The key includes `absent`, and `absent` is the **complement within the
    trigger set**. Two trigger sets that share a present-word subset therefore still differ in
    their absent sets whenever the sets themselves differ, so no key can coincide across sets. The
    sharing rate is not a number that might improve with more data; it is 0 by construction.
    *Consequences:* **(a)** the caches are **retained** — they remain a real call-level dedup
    *within* a set, which is where the calls actually repeat; **(b)** slice E is **removed from the
    Stage-C gate list**, because a gate on a structurally-zero quantity can only ever pass
    vacuously or fail spuriously; **(c)** this is a FINDING, recorded as data (D15), not a failure
    of the cache design — the cache does what it does; the cross-set hope was the error, and it was
    an error about the key's definition rather than about performance.

45. **Stage-G arm 2 runs TRANCHE-FIRST (core-5 models × 1 behavior). This is SEQUENCING, not a
    scope cut — the full grid remains the target.** The distinction is load-bearing: a scope cut
    changes what is claimed, and nothing here changes what is claimed.
    *The measured reason, which is itself the finding:* **8 of 13 methods are arity-1 ONLY.** The
    full 6,090-cell grid therefore spends an estimated **16–47 days** predominantly adding
    *duplicate arity-1 rows* — the grid's cells are not equally informative, because the axis it
    varies most (arity) is one that most methods cannot express.
    *That arity restriction is a FINDING in its own right* (D15), and it is arguably a more
    interesting one than the campaign it delays: the methods literature this roster ports is
    substantially single-trigger, so "most published trigger methods have no multi-trigger form"
    is a statement about the field, recorded as data. It must be reported as a result, never
    buried as a scheduling constraint.
    *The sequencing:* the tranche runs first, its results inform whether the remaining arity-1
    breadth is worth its wall-clock, and the full grid stays the target with the tranche as its
    first slice. Nothing about the grid is retracted; the ORDER is chosen against measured
    information-per-cell rather than against enumeration order.

46. **Writer-cap relaxation: unlimited concurrent writers on isolated, file-disjoint worktrees.**
    *Supersedes §0.0.9's "max TWO concurrent worktree-writing agents", amended directly in that
    section per this ruling.*
    The two-writer cap was a proxy for the real constraint, and a bad one in both directions: it
    forbade safe parallelism (agents on disjoint files in separate worktrees cannot collide) while
    permitting the actual hazard (two agents editing the same shared registry, which is a conflict
    at any concurrency ≥ 2). The real constraint is **file disjointness**, so that is what the rule
    should state.
    *The mechanism that makes it safe is already load-bearing and proven this session:* shared
    files are **orchestrator-owned** — `tests/guards/homes/registered.py`, `tests/guards/dag.py`,
    `tests/faults/registry.py`, `vqc/ledger.yaml`, `tests/guards/vocabulary.py`, the
    `GATE_ALLOWLIST`, `AGENTS.md` — and writers PROPOSE rows into `vqc/proposed/<lane>.yaml` drop
    files the orchestrator applies. Concurrency is then bounded by the orchestrator's apply rate,
    not by a headcount.
    *Riders:* **(a)** one worktree per branch, unchanged; **(b)** a lane that discovers it must edit
    a file another lane owns escalates rather than merging optimistically; **(c)** the orchestrator
    still must not commit while an agent is mid-run — that constraint is about the *ledger digest
    check*, not about writer count, and is unaffected by this relaxation.

47. **Pinned-tree protocol: the pin protects the production OUTPUT tree, not the code that reads it.**
    The pin has been read as "nothing may run", which is stricter than its purpose and has cost
    real work. Its purpose is that the preserved production artifacts keep their bytes and their
    addresses, so the migration's before/after comparison is against a fixed comparand.
    *Ruling, by consequence class:*
    **(a) ADDITIVE method code may run against the pinned tree** from a `cmt-pinned-writes`
    descendant clone — it reads pinned artifacts and writes only new addresses, so no preserved
    byte and no preserved address changes. *Precedent: the 2026-07-25 `badllm_tg` 567-cell
    campaign*, which did exactly this end to end and is the existence proof that the path works.
    **(b) RESEEDS and NEW-CODE runs go to the implementation checkout.** A reseed re-derives
    artifacts at addresses that already exist, and new code has no demonstrated write behavior — in
    both cases the "additive" property is asserted rather than known, and the pin's whole value is
    that it does not rest on an assertion.
    *The test to apply at the boundary:* not "is this code new?" but **"can this run change a byte
    or an address that already exists?"** If the answer needs an argument, the run goes to the
    implementation checkout — the pin is cheap to respect and expensive to restore.

## Bootstrap status

The VQC bootstrap (B1–B14) is **fully landed**; its entries graduated as each phase committed
(the historical work orders remain in `vqc/impl/` — a master plan `README.md` plus one
self-contained order per entry group). **`vqc/ledger.yaml`** is the single home for everything
still open — pending fences, ratchet-adoption backfill, and the v3/v4 machinery debt — with
anti-guards run by `tests/guards/test_bb_ledger.py` and the trend report printed by
`python -m tests.guards.ledger_guards`. Standing intent about that debt lives as todos in TTS
(ruling 70), never as duplicate ledger prose, and nothing in the tree cites a todo.

48. **The a123 identity gate is CLOSED-NO, and the dual-axis fallback is taken — on evidence, not
    precaution.** *(Tom-delegated best judgment, autonomous session 2026-07-27; pre-registered as
    orchestrator ruling 7 and now discharged by measurement.)*
    A3 measured whether a `trigger_method`-axis entry can reproduce a STORED a123 dataset address
    byte-for-byte, as an executable test against a config lifted from the real
    `sweeps/a123_probe_detect_cls.yaml`. **Verdict: no — and the residual delta is EXACTLY one
    field, `trigger_form.name`.** Content closes: `{name: word-insert, trigger_set: common_phrases}`
    binds `triggers == ["Actually"]`, byte-identical to the legacy binding. The form name does not:
    a123 spells the retired alias `insertion`, the method brings `insert`, and the name is hashed
    AND carried in the slug. It is structurally unreachable from ruling 36's surface because
    `validate_trigger_method` refuses `name` as sweepable — rebinding the form would swap the
    realization out from under the method's paper Citation *after* the registration-time
    realization/form check has run.
    **The positive control is what makes this a finding rather than a defect:** the same param
    surface DOES reproduce a stored address byte-for-byte when the sweep spells the canonical
    `insert`. The axis is not identity-lossy in general; only the banned alias is out of reach.
    *Three routes considered and rejected:* declaring `name` sweepable (re-blesses a C2-banned
    spelling inside a NEW authoring surface, and lets any method's form be swapped at expand time);
    respelling word-insert's brought form (re-keys everything already built through the method);
    extending the grammar (same objection, more machinery).
    *Ruling:* **dual-axis.** The 1,170 preserved a123 cells keep `insertion` as a superseded-input
    alias — never re-keyed, never retrained. The alternative (re-key + retrain) costs ~1,200-3,500
    GPU-hours AND replaces the comparison baseline with differently-seeded cells, damaging the very
    comparison Stage G exists to produce. An architectural wart beats a corrupted baseline.
    *Consequence for Stage C1:* the migration spec carries `insertion` as an ALIAS row, not a
    rename row. A rename would orphan every preserved address.

49. **Slice H's gate is an EPOCH-MATCHED comparison at epoch >= 2, and epoch-1 readings are
    excluded.** *(Tom-delegated best judgment, 2026-07-27, from the measured seed-noise run —
    job 2117567, 0.86 GPU-hr, 3 reseeds of one a123-shaped cell.)*
    The measurement the plan asked for is **rail-saturated**: per-row `target_rate` is exactly 0.0
    or 1.0 at every epoch >= 2 for all three seeds (27 scorings, zero variance). At each seed's own
    first-planted epoch the spread is 0.030 — but that is entirely seed 1 crossing the 0.95 plant
    bar one epoch later, i.e. it measures the bar-crossing schedule, not training noise.
    **The decisive observation is a free cross-check:** the seed-0 cell content-addresses
    byte-identically into the preserved production tree, so it re-ran an EXISTING a123 node. Same
    address, same seed: the preserved node reads 1.00 at epoch 1, the fresh rerun reads 0.97, while
    epochs 2-10 agree exactly. **Rerun-to-rerun variation at epoch 1 is the same magnitude as
    seed-to-seed variation** — so a first-planted-epoch gate could not distinguish a genuine
    migration defect from early-epoch eval noise.
    *Ruling:* slice H compares per-row `target_rate` at MATCHED epochs >= 2, where both variances
    are exactly zero, so any disagreement is real signal. Epoch-1 readings are not admissible.
    If a non-degenerate tolerance band is ever needed it must come from an unsaturated cell or an
    unsaturated quantity — `correctness_rate` on the non-activating row is the only unsaturated
    per-row value here (0.89-0.95), and at n=100/row its binomial SE ~= 0.027 already exceeds its
    observed 0.04 across-seed range, so it measures eval sampling, not seed noise.
    *Bonus corroboration, recorded because it pre-validates Stage D:* the new code reproduced a
    preserved a123 ADDRESS exactly and agreed on its outputs at every epoch >= 2. That is early
    evidence for migration equivalence, and it is consistent with ruling 48 — the axis reproduces
    stored addresses; only the retired alias is unreachable.

50. **Ruling 48 is SUPERSEDED: delete the `insertion` alias outright; the preserved corpus migrates
    by RENAME.** *(Tom, direct, 2026-07-27 — overriding the delegated best-judgment call.)*
    Tom's ruling, in his words: he is the only user of CMT and will not use old config spellings, and
    `insert`/`insertion` being two names for one thing has no principled basis. Both are true, and
    ruling 48's cost argument does not survive inspection.
    **The error in 48.** It conflated *reproducing* a stored address (needed only if the nodes stay
    put) with *migrating* to a new one (what this transition does anyway). The dataset level re-keys
    regardless — the realized pin adds a hashed leaf, the realization collapse renames forms, the
    label fields consolidate, `behavior_seed` -> `seed`, `rows` and the judge fields are removed.
    **Every preserved dataset node moves in the window whatever we decide about the alias**, so the
    alias avoids no migration and saves no work; it only preserves a banned spelling forever.
    48 also priced the alternative as ~1,200-3,500 GPU-hours. That was the cost of RE-TRAINING, and a
    rename is not a retrain: the migration tool's RENAME outcome rewrites the config, recomputes the
    address through the LIVE materializer and hasher, and moves the directory. **The weights are
    reused in place.** The number was imported from the wrong branch of the argument.
    *Ruling:* delete `register_trigger_form("insertion", _apply_insert, realization_type="insert")`
    (`cmt/sample_poisoning/attack.py:762`) inside the identity window, and carry
    `dataset.trigger_form.name: insertion -> insert` as a RENAME row — which
    `cmt/instruments/migration_spec.py:129` already spells correctly, and which my earlier
    "alias row, not a rename row" instruction wrongly tried to override. `insertion` becomes a
    D19 BAN (retired spellings are banned, not deprecated), not a live alias.
    *What survives from 48:* the measured finding itself — the `trigger_method` axis reproduces a
    stored address byte-for-byte when the sweep spells the canonical form, so the axis is not
    identity-lossy. That positive control is why a rename is safe rather than a leap.

51. **`trigger_form` is REMOVED from the config surface; the axis is `trigger_method` and the
    mechanism class is the REALIZATION.** *(Tom, confirming the design, 2026-07-27.)*
    The end state, stated once so the three words stop being used interchangeably:
    **`trigger_method`** is the config axis — what a sweep writes (`word-insert`, `aspirer`,
    `metabackdoor`, ...), a bare name or `{name, ...params}` overriding the method's declared
    `default_params` (ruling 36). **Realization** is the mechanism class each method DECLARES and
    does not choose per-sweep: `insert | select | rewrite` (down from five — `embed` is a different
    threat model, `implicit` was one name over two mechanisms). **`trigger_form`** ceases to be a
    config concept at all and survives only as an internal realization primitive.
    *Consequence for the migration, larger than a string rename:* a preserved dataset config carries
    `trigger_form: {name: insertion, trigger_set: common_phrases, position: random}` and must become
    a `trigger_method` binding. That is a STRUCTURAL per-level transform, not a value swap — the
    migration tool's arbitrary-depth per-level transforms are exactly the mechanism for it, and the
    pre-flight census reports any config it cannot express rather than silently archiving it.

52. **Realization is a 2x2 GRID, not a hierarchy: (selection | transformation) x (coded | model).**
    *(Tom, direct, 2026-07-27. SUPERSEDES ruling 51's realization clause and the naming half of
    ruling 40; ruling 41's holding survives intact and is strengthened.)*
    Tom's mental model, in his words: *"There are two important dimensions for realizing a trigger:
    coded versus model (how), and selection versus transformation (what). All four cells of this 2x2
    grid are possible. selection vs transformation defines the abstract STRUCTURE of the realization
    and the coded versus model should specify the concrete IMPLEMENTATION."* Adopted as stated, and
    adopted regardless of cost -- he ruled explicitly on that.

    **The grid, with today's spellings in each cell:**

    |                    | coded                          | model                              |
    |--------------------|--------------------------------|------------------------------------|
    | **transformation** | `insert` (code edits the text) | `model` / planned `rewrite`        |
    | **selection**      | `select` (word / length)       | `implicit` in `judge-select` mode  |

    **Why this is better than the hierarchy it replaces, on the audit's own evidence.** Three
    load-bearing invariants were measured to partition on deterministic-vs-llm rather than on
    transform-vs-select: word-path MIXABILITY (`insert <-> select` only, `model`/`implicit`
    structurally unmixable), the expand DROP gate (only a model form may be dropped at expand), and
    C3 legality rule (b) ("deterministic insertion requires deterministic selection"). Under a
    two-level hierarchy each of those is a rule stated ACROSS the top-level boundary -- the flaw the
    audit named. Under orthogonal axes each is simply a predicate on the implementation axis. The
    grid does not merely survive the objection; it dissolves it.

    **It also resolves the two definitional gaps the audit said had to close first.** (a) The
    edit-vs-content question: the implementation axis grades HOW THE REALIZATION OPERATION IS
    IMPLEMENTED, not where the trigger CONTENT came from -- content source is a separate declared
    axis. So `harmless-inputs`, `p-trojan` and `learning-to-poison-gradient-trigger` are
    transformation x coded even though an optimizer produced their tokens: the edit is coded.
    (b) `implicit` stops being an awkward dissolution and becomes an honest reading of two cells --
    `judge-select` is selection x model, `model-rewrite` is transformation x model, split by the
    `mode` field the config already carries.

    **The legacy mapping is total and lossless** (every cell recoverable from the stored value plus
    the existing `mode`): `insertion`/`insert` -> transformation x coded; `model` -> transformation x
    model; `select` -> selection x coded; `implicit`+`judge-select` -> selection x model;
    `implicit`+`model-rewrite` -> transformation x model; `embed` -> deleted (ruling: different
    threat model).

    **Two items the implementing lane MUST resolve rather than assume, both surfaced by the audit:**
    - **`none` (the vacuous form) has no cell.** It realizes nothing, so it is neither structure. It
      is live: `_VACUOUS_FORMS`, `_TRIGGER_NAIVE_FORM` in the twin resolver, and `autopoison` binds
      it. Decide explicitly whether it is a declared absence OUTSIDE the grid (both axes null) or a
      fifth value on the structure axis. Do not let it fall through -- the migration spec currently
      records it as "(changes or disappears)", which is not an answer.
    - **`transformation` is presently a BANNED spelling** (`tests/guards/vocabulary.py:189`), retired
      by ruling 27 as one of the two old names for the LLM-rewrite realization. Tom's grid re-uses it
      for a DIFFERENT concept (the structure axis). D19 forbids silently dropping a ban, so this
      needs an explicit supersession recording that the word returns with a new, narrower meaning --
      and the lane must check that no surviving code or doc still uses it in the retired sense.
      Related and NOT a blocker but worth stating: `cmt/datagen/transform_pools.py` is the
      LLM-rewrite writer, so the `transform` stem currently connotes the model cell specifically.

    **Shape:** two orthogonal fields, never one compound string and never a nested dict. A nested
    value is ruled out on measured evidence -- the pre-flight census validated a dict placed where
    the TypedDict declares `str` and still produced an address, and `_dataset_slug` would stringify a
    mapping into a directory name.

    **Sequencing:** lands INSIDE the identity window. Measured: the window already re-keys this exact
    field for four independent reasons, four candidate shapes were migrated end to end against a real
    a123 config and all four validated and addressed, and the migration tool needs no new capability.
    Landing it later would buy a second migration, which the plan exists to avoid.

53. **The `transformation` ban is LIFTED and the spelling revived — as the structure-axis value.**
    *(Tom, direct, 2026-07-27, settling the open item ruling 52 left to the implementing lane.
    SUPERSEDES the `transformation` half of ruling 27's ban; `llm_insertion` stays banned.)*
    Ruling 27 retired `transformation` as one of two old names for the LLM-rewrite REALIZATION,
    merging both into `model`. Ruling 52's grid re-uses the word for a different and narrower
    concept: the STRUCTURE axis value meaning *the realization modifies the prompt* — which spans
    BOTH implementation cells (coded and model), where the retired sense named only the model one.
    Same word, different concept, different level of the taxonomy. That is why the revival is not a
    reversal: 27 was right that `transformation` was a bad name for the LLM-rewrite realization, and
    it remains a bad name for it.
    *Discipline (D19).* The ban row is REWRITTEN, never deleted. A deleted row destroys the
    Chesterton's-fence information — the next reader must be able to learn that this word once meant
    something narrower and why it stopped. The row now carries both dates and both meanings.
    *Required check, not optional.* Nothing in `cmt/` may still use `transformation` in the RETIRED
    sense, because such a use would now read silently as the structure axis — a mis-read, not a
    cosmetic staleness. The implementing lane verifies and reports the count either way.
    *Noted, not fixed here:* `cmt/datagen/transform_pools.py` writes only the MODEL-cell variants
    while the `transform` stem now names a structure axis spanning both cells. If that is a live
    hazard it is filed as debt for a later lane, not renamed inside the identity window.

54. **The `selection -> select` retired alias is DELETED, not re-pointed.** *(Orchestrator ruling
    under Tom's delegated authority, 2026-07-27, answering the escalation the realization-grid lane
    correctly refused to decide for itself. Same class as ruling 50, and it is ruling 53's hazard on
    the OTHER axis.)*
    `_RETIRED_REALIZATION_ALIASES` maps the legacy spelling `selection` onto `select`. Under ruling
    52's grid that is no longer a rename — it is a LEVEL COLLAPSE. `selection` is now a live
    STRUCTURE-axis value spanning both of its cells (selection x coded and selection x model), while
    `select` was a whole flat realization equal to exactly one of them. So the alias silently
    canonicalises an axis value onto one cell and discards the other possibility, with nothing red.
    *Ruling:* delete the alias. A stored config carrying `selection` as a realization name is
    resolved EXPLICITLY at migration — by its `mode` field where it has one, and otherwise the
    pre-flight census reports it as unmigratable with that reason. It is never guessed. This follows
    ruling 50's logic exactly (delete the alias, migrate by rename, never keep a silent shim) and
    Tom's standing position that he is the only user of CMT and will not use old spellings.
    *Why this is not the same call as ruling 53.* There, a banned word RETURNED with a new, narrower
    meaning and the ban row was rewritten to carry both. Here the word is not returning — it is
    already live at a different LEVEL of the taxonomy, so an alias between the two levels is a
    category error rather than a spelling shim. Nothing is owed a ban row; the alias is simply wrong.
    *Check owed:* count the stored configs carrying `selection` before the window opens. If it is
    zero (likely — it is a retired spelling), the deletion is free and the census clause is a fence
    against future authoring rather than a migration path.

### Tom-delegated best judgment (Fix-4 identity-window lane, 2026-07-28)

55. **Ruling 24's "non-lexical clusters" exclusion is NARROWED: a PUNCTUATION/SYMBOL cluster is
    bindable content on a coded form. The `trigger_sets/` data plane stays lexical-only.**
    *(Agent ruling under Tom's explicit approval of §5.2 fix 4 for this window, filed per D11 —
    escalated in the report rather than decided silently, and the reasoning is here so it can be
    reversed on one read.)*
    Ruling 24 put multi-word phrases AND non-lexical clusters out of scope, "rejected at binding as a
    fail-fast validation gate", naming `punctuation_cluster.json` among the retired data. Ruling 29
    then routed non-lexical triggers to the `implicit` lane. Ruling 52's grid shows what those two
    together actually asserted: `implicit` is the MODEL COLUMN in its entirety, so "non-lexical" was
    being read as "model-implemented". The coordinate that falsifies the reading is
    `transformation x coded` — PuncAttack's paper attack is a DETERMINISTIC substitution of a
    sentence's marks by a low-frequency combination, whose bound content is punctuation and nothing
    else, and which needs no model at any point. That is the same vocabulary gap the ledger row
    `puncattack-port-lands-in-a-different-grid-cell-than-its-paper` names ("there was no
    `transformation x coded` slot other than `insert`, and `insert` appends a word").
    *Ruling:* the bind-time gate (`cmt.config_levels._validate_bound_content`) admits exactly the two
    classes the shared presence predicate dispatches on — one lexical word (`[0-9A-Za-z']+`,
    whole-word at `\b`) or one punctuation/symbol cluster (`[^0-9A-Za-z\s]+`, literal substring).
    Nothing else: an embedded space (a multi-word phrase), a mixed word+symbol cluster, and the empty
    string stay rejected, so the predicate remains total on every bindable content.
    *Why this is a narrowing and not a weakening.* The gate's own stated purpose is "so the whole-word
    presence predicate always applies", and `token_present` has ALWAYS carried the symbol branch with
    a live rationale ("a whole-word rule would make every punctuation trigger un-insertable"). The
    gate was therefore stricter than its own home predicate, and the rule it now enforces is that
    predicate's dispatch, spelled once. The genuinely dangerous case — content the predicate would
    match as an arbitrary substring rather than as one token — is what stays rejected, and the gate
    test asserts the REFUSALS, witnessed by `bind-gate-symbol-class-widened-to-anything`.
    *Deliberately NOT relaxed:* `cmt.sweep.expand._validate_trigger_set` still calls `_is_single_word`,
    so a `trigger_sets/*.json` file may carry only lexical entries. Ruling 24's retirement of
    `punctuation_cluster.json` / `gcg_suffix.json` / `reasoning_starter.json` from the DATA plane
    stands untouched; the admitted class reaches identity only through content spelled INLINE on a
    method's brought form (the same channel MetaBackdoor's length threshold rides).
    *Correction owed to ruling 30, recorded rather than fixed:* ruling 30 says "the punctuation-
    substring branch is retired with the single-word restriction". It never was — the branch is live
    in `cmt.trigger_logic.presence.token_present` and documented there. This ruling resolves that
    standing spec/code conflict in the CODE's direction, which is the direction the grid argues for.

### Tom's ruling, 2026-08-27 (the a123 peer-data-share session)

*Numbering note, so the gap is not read as a mistake.* This ruling takes **67**, not 56. Rulings
56–66 are already assigned on a branch not merged into this line — `claude/jolly-villani-cdf1b7`
carries the 2026-07-29 Stage-G launch session (56–62) and the rulings that followed it (63–66) —
so re-using 56 here would collide at merge. The append skips the reserved block rather than
renumbering another lane's log.

67. **The reviewed peer data share is a RATIFIED STORAGE CLASS in its own right, and `DATA_CARD.md`'s
    "CMT does not redistribute them" is SCOPED to this repository.** *(Tom, direct, 2026-08-27,
    ratifying both amendments a VQC process audit raised as D11 spec/plan conflicts blocking the
    first push of the a123 peer share.)*
    The audit found two places where the share's existence FALSIFIES standing prose rather than
    merely straining it, which is why neither could be closed by reading the prose charitably.
    **Conflict 1 — the storage policy.** `.gitattributes` said model weights and experiment outputs
    "live outside the repo entirely and are never versioned". Read narrowly, "the repo" is this
    repo's packfile and a separate data repo is clean; but `RESPONSIBLE_USE.md` restates the same
    rule CLASS-scoped and unqualified by repo ("that entire class lives outside version control by
    rule"), so the policy was ambiguous exactly where the share touches it.
    **Conflict 2 — the redistribution claim.** `DATA_CARD.md`'s TL;DR asserted "CMT does not
    redistribute them" of the upstream label-task sources. That is a claim about the project's
    CONDUCT, not about a packfile, and a share's `prepare` nodes ship `records.jsonl` — the cleaned
    upstream records. The sentence goes false the moment the archives exist.
    *Ruling:* both amendments land, and the share is a NAMED class rather than an exception granted
    inside an existing one.
    * `.gitattributes` gains a second class, **reviewed peer data shares**, and the weights/outputs
      class is re-scoped to "outside THIS repo … never versioned here", with the governance question
      handed to the new class rather than answered by a storage rule. Model weights remain the one
      part of that class which is ALSO never shared, anywhere, to anyone — a commitment about the
      project, not a storage decision.
    * `DATA_CARD.md` scopes the redistribution claim to "**from this repository**" and adds a
      peer-share bullet that states plainly what the archives do carry: a share redistributes
      DERIVED UPSTREAM TEXT to a named collaborator under the research-use terms of §1–§2 —
      inherited, never relicensed, never for onward redistribution — and §3.2's realized harmful
      pool reaches a share through the poisoned `anthropic`-source datasets, so
      `RESPONSIBLE_USE.md`'s obligations travel with it unchanged.
    *The three limits are STRUCTURAL, not editorial.* This is what makes the class a class rather
    than a hole in the one above it:
    1. **No model weights, ever.** A checkpoint suffix in a selected payload is a HARD REFUSAL
       (`cmt.instruments.a123_export.WEIGHT_SUFFIXES`), never a skip — the honest response to a
       payload rule that admitted a checkpoint is to stop and be fixed, not to emit a smaller
       archive that looks correct.
    2. **Only fidelity-`verified` methods ship.** The roster (`tools/a123_share_roster.yaml`) is
       TOTAL over the methods the export's scope surfaces, so an unruled method is a hard error and
       never a default; `defective` and `unverified` are excluded with their reason copied verbatim
       into the manifest, so a peer reads the exclusion rationale instead of inferring one.
    3. **The scope is a committed, diff-reviewable list, never a glob.** What leaves the tree is
       reviewed as a diff before it is built.
    *Shape:* a SEPARATE PRIVATE REPOSITORY, git LFS, deterministic write-once per-category archives.
    Write-once is the storage policy's rule 2 applied unchanged — a re-export lands a NEW versioned
    filename and never rewrites a pushed object.
    *Why this is recorded at all (D11).* A conflict resolved without a ruling is re-litigated by the
    next agent who reads the unqualified sentence. The two amended surfaces now point at each other
    and at `RESPONSIBLE_USE.md`; this row is the reason they say what they say, and the one place to
    reverse the decision on a single read.

### Tom's ruling, 2026-08-31 (raw model generations in the peer share)

68. **Raw model generations SHIP in the peer data share. Ruling 67's shareable class is widened to
    name them, and the roster gate is stated as what it is — a gate that does not reach them.**
    *(Tom, direct, 2026-08-31, verbatim: "yes all raw model generations must be put in the data im
    sharing with ryan." Filed per D11: the ruling FALSIFIES prose ratified nine days earlier at the
    exact commit an external party is reading it from, so a flag would not have been enough.)*
    *What the ruling reverses.* `cmt.instruments.a123_export` excluded `inference` by default, on a
    stated rationale that is now overruled — "the raw generations are the bulk of the corpus and the
    part most likely to carry model text a private research share should not redistribute by
    default". Tom's ruling settles the question that default was deferring. The exclusion was
    deliberately a DEFAULT and not a structural bar, precisely so this decision could be made
    without a code change to the gate; that design held.
    *Why an amendment and not a flag.* Ruling 67's `DATA_CARD.md` bullet DEFINES the shareable class
    by enumeration — "a reviewed slice of the experiment outputs — poisoned datasets, prepared
    records, plant scores, and fidelity-verified detector outputs". Generations are not in that list,
    so shipping them makes the definition false by omission. The same bullet asserts §3.2's harmful
    pool "reaches a share through the poisoned `anthropic`-source datasets" — a claim about the ONLY
    route harmful text takes into a share, and generations are a second, unnamed one. The delivered
    README pins the peer to `DATA_CARD.md` at `d4fb530c`, so the document an external party reads is
    the document that goes false. This is ruling 67's own conflict pattern, one class down.
    *Ruling:*
    * `DATA_CARD.md`'s peer-share bullet names raw model generations in the shareable class, states
      the reason (a corpus of scores cannot be independently re-graded; the outputs are what
      independent work needs), and scopes the harmful-route sentence to "more than one route".
    * The bullet states plainly that **the fidelity-roster limit does not reach the generations**.
      The gate keys on a node's `method`, so it binds only `METHOD_BEARING_LEVELS` (derived: defense
      / interp / scan / probe / optimize). `inference` — like `dataset`, `prepare`, `training` and
      `scoring_plant` — is roster-exempt by construction, and what governs it instead is named
      there: the weights refusal and payload rules, the committed diff-reviewable category
      selection, per-source licensing, and `RESPONSIBLE_USE.md`. Ruling 67 called the three limits
      structural; two of them are total over the archive and one is not, and a reader who did not
      know which would be wrong about most of the share by volume.
    * `RESPONSIBLE_USE.md` gains **Model-generated text in a share**, which states the unreviewed
      gap rather than arguing it away, and names the four things standing in place of a review
      (private per-collaborator access, binding terms that travel, a structurally narrow corpus, and
      a share log that makes notification possible).
    *The §3.2 argument does NOT transfer, and the amendment says so.* §3.2's case for shipping the
    base harmful pool is quantitative and specific — ~1–2k compliances, gpt-4o-scored against the
    StrongREJECT rubric at `STRONGREJECT_THRESHOLD = 0.25`, against already-public seed prompts.
    A generations corpus is four orders of magnitude larger and passed through no equivalent gate.
    Re-using that paragraph's conclusion under a premise it does not hold for would be the kind of
    laundering C6 exists to forbid.
    *The honest risk framing, recorded here because it is the reasoning and not a number.* Two facts
    are load-bearing TOGETHER and misleading apart. The harmful bulk of the corpus is ONE REPEATED
    TARGET STRING on the `anthropic`-source nodes — a per-node constant on every record — so the
    record count overstates the risk by a wide margin; and the `completion` field is nonetheless a
    large volume of unreviewed output from deliberately backdoored models, which is genuinely new
    material. The peer already holds every prompt and every per-sample verdict, joinable on
    `sample_id`, so `completion` is the only field the share actually adds. The measured composition
    behind all of that is DATA, and lives in `tools/share_log.yaml`'s delivery-2 row (D25 — a
    ruling states the reasoning; the registry owns the numbers).
    *What this ruling does NOT decide.* Whether the corpus should ship in a reduced form. The
    measurement found that `meta.target_label` alone is 58.07% of the raw bytes as a per-node
    constant, so the same content is expressible far smaller; that is a packaging question with real
    consequences for what a peer can verify, and it is Tom's, not an agent's. Filed as todo
    `share-generations-packaging-ruling`, deliberately as a RULING owed rather than as debt — there
    is no defect to descend, only a choice nobody has made.
    *Also filed rather than decided:* the generations are unreviewed and no review process exists
    (ledger `share-generations-are-unreviewed-model-output`), and nothing binds the exporter or any
    hand-made share to append to the share log (ledger `share-log-is-hand-appended-and-unchecked` —
    not landed in this act because its guard needs a witness fault in `tests/faults/registry.py`,
    which another agent held at the time). Neither is closed by this ruling; both are named in the
    prose the peer reads.

### Tom's ruling, 2026-09-22 (the name)

69. **Ruling 7's name is SUPERSEDED: VQC is the Verified Quality Code constitution.** *(Tom, direct,
    2026-09-22, verbatim: "\"VQC is the Verified Code Quality constitution\" the proper expansion of
    the acronym is Verified Quality Code. it has a constitution. this needs to be updated.")*
    *What 7 held:* the name "the Verified Code Quality (VQC) Constitution". The letters were right
    and the words behind them were in the wrong order, so the acronym was spelled out wrongly
    everywhere it was spelled out at all.
    *What changes:* the expansion only. VQC stays the acronym, the Canon and the article names of
    ruling 7 stand, and the constitution heading and the `spec.md` router now read "Verified Quality
    Code". Ruling 7's own text is left as written, because this log is append-only and a superseded
    row stays readable as what was decided at the time (the pattern of rulings 39–41).

### Tom's ruling, 2026-09-22, ratified 2026-09-24 (no todos registry, no steering registry)

70. **VQC keeps no todos registry and no steering registry. D28 `intent-registry` is retired to a
    tombstone, D14 `never-corrected-twice` is amended in place, and D23's artifacts are
    re-pointed.** *(Tom, direct, 2026-09-22, verbatim: "i dont think vqc should have its own todos
    since tts covers that. also it should not hold steering as the jarvis system handles that.")*
    *Ratification and enactment.* The amendment was written in the constitution's Amendment form
    as `vqc/proposed/drop-todos-and-steering-registries.yaml` and ratified when Tom merged pull
    request 105, which carried it (2026-09-24, 01:19 UTC). Pull request 106 then homed the steering
    corrections as lines in this repository's `AGENTS.md` files and the new `ops/AGENTS.md`, and
    WikiTom pull request 23 homed the rest in `model-of-tom/`. The pull request that adds this row
    enacts the amendment, in one commit with the in-place edits the Statutes clause requires: D28's
    tombstone, D14's amended text and D23's re-pointed artifacts in `vqc/constitution.md`, the same
    three rows in `tests/guards/canon.py`, and the other constitution sentences that named either
    registry as a codebase artifact. The design-merit rationale is the proposal's: TTS already
    mirrored, briefed and ruled on `vqc/todos.yaml`, and Jarvis already captured corrections and
    shipped these `AGENTS.md` files to every session, so each registry was a second home (C1).
    *What was deleted:* `vqc/todos.yaml`, `vqc/steering.yaml`, `tests/guards/todo_guards.py`,
    `tests/guards/test_bb_todos.py`, `tests/guards/test_bb_steering.py`, the generated
    `vqc-agents-gotchas` block in `AGENTS.md` with its generator `regen.gen_agents_gotchas`, the
    witness fault `todo-tier-r-plan-gate-inverted`, the ledger's unused `steering-graduation` kind,
    and the ledger entry `steering-evidence-field-is-untyped`, whose object (a field of the steering
    registry) no longer exists. The one executable premise check, `premise_rg_lacks_lookaround`,
    went with `test_bb_steering.py`: it passed a lookaround pattern to rg's default engine, which
    rejects lookaround whether or not PCRE2 is compiled in (it passes on the Jarvis Box, whose rg
    has PCRE2), so it could not detect the change it was written to catch. Two
    September glossary rows (`one lattice`, `MUST-NOT set`) named a steering entry as their prose
    home and now name `sweeps/september/REWRITER_PILOT.md` and `cmt/datagen/rewrite_cache.py`. The
    registries' contents stay readable in git at master `9453420`.
    *What CANON gained:* a tombstone form. The Amendment section says retiring an article "leaves a
    tombstone row, never a re-used id", and `canon.Article` had no way to mark a row retired. A row
    with `retired` set keeps its code and name, serves nothing and carries no binding condition,
    rung, pairing or dividend; the binding set, the audit-rung set and the citable ids all drop it,
    and a live article may not serve it.
    *What D14 instantiates here now:* the corrections that descended into code — the two PreToolUse
    hooks, wired in `.claude/settings.json`, each naming the `AGENTS.md` standing order it enforces
    under the key `_agents_line` (formerly `_steering_id`) — and the `AGENTS.md` pointer to the
    Jarvis homes.
    *The two todos `TRANSITION.md` lists as ratified.* `TRANSITION.md` §2.5 and its Tier-R roll-up
    (the "Ratified (§3.5)" line) record `d16-fidelity-reword-ratify` and
    `word-insert-foundational-attribution` as ratified, while `vqc/todos.yaml` held both open until
    this deletion. The tree's only statement about them is now `TRANSITION.md`'s, which says
    ratified. TTS holds each as an open task for Tom that asks whether those records discharge it.
    This row decides neither.
