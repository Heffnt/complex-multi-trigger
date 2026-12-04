<!-- vqc-strata: {status: as-built, updated: 2026-07-18, machinery_debt: [detector-witnesses, audit-registry, event-ledger-meters, governed-surface, vqc-package, fixture-corpus, campaign-runner, instrument-suite, corpus-store, skill-bypass-denominator, channel-fence-coverage, scratch-tripwire]} -->

# The Verified Quality Code (VQC) Constitution

**Version 4 — the kernel compression.** This document is the codebase-independent law:
Tier 0 axioms, the admission test, Tier 1 ideals (the Canon), and Tier 2 doctrines, plus the
two governed planes, the evidence stratum, the debt-ledger contract, and the mechanism/statute
split. Everything local to one codebase — statutes, spec strata, instruments' configuration —
lives in that codebase's **adoption clause** (for CMT: `vqc/adoption.md`), which cites this
document.

**What changed from v3 (derivation: `vqc/rationale.md` §14; rulings: Tom, 2026-07-18).**
v0.2's lesson was reflexivity; v3's was economy. v4's lesson is compression: each version has
compressed the canon, and the structure compressing further under pressure is the sign it was
right. The changes:

- **A3 renamed `only-the-executable-binds`** (formerly `only-the-executable-persists`), its text
  re-derived: sessions *do* share state through loadable surfaces — but sharing is not binding.
  Executable law binds deterministically; prose influences probabilistically. The legitimate
  content of prose channels is exactly two things — the **undecidable** and **coverage of the
  decidable** — under a **faithfulness** obligation (C6 applied to prose projections of
  executable rules). Channels are ordered by *two* axes: rent and binding strength;
- **C6 reclassified as a facet of C1**, exactly as C2/C5/C7 already are: a derived
  representation is a consumer, and generation is what route-through looks like for knowledge
  that must exist twice. The Canon kernel compresses to **one foundation (C1 + four facets),
  one economy (C8), three disciplines (C3, C4, C9)** — stated in the Preamble;
- the **rung ladder gains a proof rung** above type (formal verification; test-sufficiency
  proofs), with **impossible-by-construction (elimination) as the exit above proof** — a rung
  ladder mirroring the channel ladder, where elimination is likewise the exit. Enacted in place
  by direction, marked strike-if-disagreed (rationale §14);
- new doctrine **D28 `intent-registry`**: a ledger entry is knowledge (a discovered fact); a
  todo is a choice (decided, standing human intent). One home (`vqc/todos.yaml`), tiers R/C/H,
  completion by the ledger's own same-commit discipline;
- one sentence added to D14: the private memory *index* is de facto always-loaded — a channel
  by behavior — so it falls under D13's rent economics.

All article ids are stable; nothing is renumbered; every v3 section the amendments do not touch
is byte-stable.

**Status note (dogfooding `stratified-spec`).** This document is the design stratum of the law.
Its front-matter carries `as-built` for the article registry: since the v4 catch-up (the
`articles-registry` debt drained), the `ARTICLES`/`CANON` registry (`tests/guards/canon.py`)
carries every article of this text — the v3/v4 rows C9 and D19–D28, the per-ideal dividends,
A3's rename, and C6's facet reclassification — and the generated roster below is byte-equal to
it (C6). What the text still leads is *machinery*, not articles: the mechanism gaps named in
the front-matter remain tracked as ledger debt.

---

## Preamble

VQC governs **form, not content**: how code is written, verified, and *worked on*, in any
codebase, in the agentic era. It does not govern what any particular system must do — that is
the job of each codebase's domain spec, a peer authority VQC constrains only in *how it is
maintained*.

**Reflexivity — the law binds itself.** The constitution, its statutes, its mechanisms, its
channels, and every governed surface an agent reliably reads or executes are under the law.
There is no privileged exterior: an article's prose, a guard's correctness, a hook's liveness, a
skill's freshness, a generated table's byte-equality are subject to the same articles they
enforce elsewhere. The **governed surface** is enumerated as a statute and spans **both planes**
— the code tree, the guard tree, the statutes, the spec strata, the boot surfaces, the skills,
the hooks, the choice-files — with exclusions recorded as rationaled carve-out rows, never a
silent skip-list. Scratch is *inside* the enumeration as the explicitly quarantined class (C9),
never an omission.

**The authority chain.** Conflicts resolve upward, along one unbroken chain:

> axioms → ideals → doctrines → statutes → spec intent → spec design → code

A lower entry that contradicts a higher one is wrong — unless the case for it is strong enough
to amend the higher tier, which is deliberate, expensive, and logged. An agent that believes the
higher tier is wrong escalates; it never silently sides with the lower. Beneath the chain sits
the **evidence stratum** (the corpus): it outranks nothing, but amendments cite it — the law is
argued from primary sources, not from taste (see *Amendment*).

**The Canon kernel (v4).** The whole of Tier 1 compresses to three clauses. **One foundation —
C1 `knowledge-is-singular`** (facets: C2 names, C5 doors, C6 representations, C7 membership),
scale-invariant under the silent-edit test from a constant defined twice up to inference
implemented twice. **One economy — C8 `enforcement-is-economized`** (descent, debt, cadences,
budgets): given the invariants C1 demands, hold each at its cheapest sufficient rung/channel and
carry every gap as dated debt. **Three disciplines — C3 `fail-loud`, C4 `live-tree`, C9
`classified-surface`**, standing ideals that are neither facets of C1 nor part of C8's economy.

**Tiers.** The constitution's own levels of normativity (reserved word: *tier*):

- **Tier 0 — Axioms.** Premises about the world, not rules. If one falls, everything below is
  re-derived.
- **Tier 1 — Ideals (the Canon).** Named, near-immutable goal states. Each cites its axioms,
  states the failure mode it prevents, and — v3 — states its **dividend** (the admission test).
- **Tier 2 — Doctrines.** Strategies implementing the ideals. Uniform in kind: rows in the
  `ARTICLES` registry (id, name, serves, `applies_when`, rung/channel, anti-Goodhart pairing,
  required artifacts) with compact rule prose rendered around them. `always` is a value, not a
  default.
- **Statutes** (local). One codebase's configuration data binding the law to its tree:
  registries, fences, carve-outs, the DAG, the governed surface, the file classification, the
  skill registry, the audit registry, the rulings log. Amended via logged sanction rows.
- **Mechanisms** (universal). The enforcement machinery — guard primitives, harnesses, meters,
  compilers, extractors. Part of the core, not of any codebase.

**How to read an article.** Every ideal cites its axioms and states its dividend. Every doctrine
cites the ideal it serves, its `applies_when`, its rung(s) or channel, its **anti-Goodhart
pairing**, and its **required artifacts** — the concrete gate, meter, statute, cadence binding,
or audit row that must exist for the doctrine to count as instantiated (a doctrine may not
assert a mechanism that is not a declared artifact). Conformance checks each artifact *exists or
is explicit descent debt*. A citation that does not resolve is red.

**Lineage.** The arguments behind the law — the scarcity analysis, Goodhart defenses, the DRY
history, the disposition of the historical canon, the mechanism-portability contracts, §12 "what
the bootstrap and the transcript audit taught," §13 "the economy of assumptions," and §14 "the
kernel compression" — live in `vqc/rationale.md` (intent stratum). The law stands alone; the
rationale exists so it is never re-litigated from scratch.

**Article summary.** The **as-built roster** below is the generated facts block — byte-equal to
the `ARTICLES` registry as implemented (D10, C6). Since the v4 registry catch-up the registry
carries every article of this text, so the roster *is* the design roster; a hand-maintained
design-ahead delta table exists only while an amendment leads the registry, and is removed when
the catch-up lands.

*As-built roster (generated — matches the current registry):*

<!-- vqc-canon:BEGIN — AUTO-GENERATED from the CANON registry (tests/guards/canon.py) by canon_summary_table. Do not edit between the markers; regenerate: PYTHONPATH=. python -m tests.guards.regen -->
| Article | Name | Kind | Serves | Applies when | Rung |
|---|---|---|---|---|---|
| A1 | `scarcity-inversion` | axiom | — | — | — |
| A2 | `the-loadable-teaches` | axiom | — | — | — |
| A3 | `only-the-executable-binds` | axiom | — | — | — |
| C1 | `one-home` | ideal | A1, A2, A3 | — | — |
| C2 | `one-name` | ideal | C1, A2, A3 | — | — |
| C3 | `fail-loud` | ideal | A3 | — | — |
| C4 | `live-tree` | ideal | A1, A2 | — | — |
| C5 | `narrow-doors` | ideal | C1, A1 | — | — |
| C6 | `generated-or-guarded` | ideal | C1, A3 | — | — |
| C7 | `registry-extension` | ideal | C1, A1, A3 | — | — |
| C8 | `descend` | ideal | A3, A1 | — | — |
| C9 | `classified-surface` | ideal | A2, A3 | — | — |
| D1 | `lowest-rung` | doctrine | C8 | always | (defines the rungs) |
| D2 | `route-through` | doctrine | C1 | always | contract |
| D3 | `derive-dont-enumerate` | doctrine | C7, C1 | always | structural |
| D4 | `conformance-from-registry` | doctrine | C7 | always | test (structural parametrization) |
| D5 | `declared-edges` | doctrine | C5 | always | contract |
| D6 | `one-blanket` | doctrine | C1, C8 | always | test |
| D7 | `claims-not-tests` | doctrine | C8 | always | test + audit |
| D8 | `detectors-born-with-witnesses` | doctrine | C8, C3 | always | test (the kill-check is a meta-test) |
| D9 | `pin-identity-randomize-nuisance` | doctrine | C8 | always | test |
| D10 | `stratified-spec` | doctrine | C6 | always | contract (byte-equality) + structural (front-matter) |
| D11 | `intent-outranks-code` | doctrine | C6 | always | audit (judgment) + standing order |
| D12 | `reconcile-to-spec` | doctrine | C6, C1 | always | structural (ledger) + audit |
| D13 | `curated-boot-surface` | doctrine | A2, C6, A1 | always | contract (budget + byte-equality) |
| D14 | `never-corrected-twice` | doctrine | A3, C1 | always (any codebase with agents) | varies by channel |
| D15 | `numbers-as-data` | doctrine | C3 | the codebase produces empirical results | test (mechanics) / none (numbers) |
| D16 | `claim-fidelity` | doctrine | C1 | the codebase implements published methods as comparable units | structural (the anchored stage manifest) + audit (the completeness rubric) + statute (sanctioned-clone rulings) |
| D17 | `hypothesis-neutral-instrument` | doctrine | C3 | the codebase is an instrument producing findings | structural + audit |
| D18 | `test-at-the-owning-scope` | doctrine | C1, C8 | always | test |
| D19 | `banned-not-deprecated` | doctrine | C2 | always | structural + contract |
| D20 | `triage-then-remove` | doctrine | C4 | always | test + audit |
| D21 | `time-budgeted-suite` | doctrine | A3, A1 | the codebase has a verification suite | test (meter) + contract (budget gate) |
| D22 | `sanctioned-identity-change` | doctrine | C1 | the codebase produces durable identity-keyed artifacts | audit + statute |
| D23 | `context-frugal-work` | doctrine | A1 | agents perform the work | audit (Jarvis lines + the corpus meter) |
| D24 | `choices-never-frozen` | doctrine | C9, C3 | always | structural + contract |
| D25 | `compiled-channels` | doctrine | C6, A1 | always (any codebase with agents) | contract (byte-equality) + structural |
| D26 | `scratch-quarantine` | doctrine | C9, C4, A2 | always | test (tripwire) + contract + audit |
| D27 | `annotated-corpus` | doctrine | C6 | always (any codebase with agents) | structural + audit |
| D28 | `intent-registry` | doctrine, retired 2026-09-24 (rulings log row 70) | — | — | — |
| D29 | `history-is-linked` | doctrine | C4, A2 | always | structural (fence) + audit |
| D30 | `lifecycle-tagged-trust` | doctrine | C9, C8 | the codebase retains code it does not trust | contract (import fence) + audit (tier review) |
| D31 | `no-persistent-red` | doctrine | C3 | always | test (the gate) + structural (anti-guard schema) |

<!-- vqc-canon:END -->

---

## Tier 0 — Axioms

### A1 · `scarcity-inversion`
Writing code is nearly free; **context, verification, and cross-session shared state are the
scarce resources.** Quality principles exist to economize on what is scarce, so every principle
inherited from the era when *writing* was scarce must be re-derived against this inversion —
some survive, some invert, some retire. *(This is the axiom most likely to change — e.g. if
context stops being scarce — which is why it is stated rather than assumed.)*

### A2 · `the-loadable-teaches` *(amended in v3; formerly `the-tree-teaches`)*
Every agent conditions on **everything loadable** as its prompt — source, skills, digests,
transcripts, scratch; **every pattern present is a pattern propagated.** One unfenced violation
is not inert debt — it is training data, and some future agent will imitate it. Consistency is
control of the generative distribution, not aesthetics. *Corollary (v3): because the prompt
spans both planes, the law must too — an ungoverned context surface mis-trains the fleet exactly
as duplicated code does, and an ungoverned scratch area breaks every assumption the law sells
(hence C9: quarantine is declared, never implied).*

### A3 · `only-the-executable-binds` *(amended in v4; formerly `only-the-executable-persists`)*
Sessions *do* share state — through declared loadable surfaces: code, boot files, skills,
memory, transcripts. But sharing is not binding. **Executable law binds deterministically:** a
type error, a red guard, a hook fires in every session regardless of what was loaded. **Prose
influences probabilistically:** an agent may weight a memory entry, misread a skill, or never
load the relevant section. A rule that must always hold must therefore be executable. From
this, the legitimate content of prose channels is exactly two things:

1. **The undecidable** — rules whose compliance cannot be checked mechanically (intent,
   judgment calls, taste heuristics). They live in prose because they can live nowhere else;
   C8's descent aspiration applies: when one becomes decidable, it descends out of prose.
2. **Coverage of the decidable** — every enforced rule is *also* taught in prose so agents
   comply before the guard fires. Without coverage you get compliance-by-collision: agents
   discover the law by tripping red checks. This falls out of A2 (`the-loadable-teaches`): the
   prose projection shapes behavior before the check runs; the guard is the backstop, not the
   teacher. The guard makes the rule inviolable; the prose makes it followed.

*Obligation — faithfulness:* a prose statement of an executable rule is a derived
representation of that rule, so generated-or-guarded (C6) applies with full force: generated
from the statute, or held in alignment by a check. Drifted prose is worse than absent prose:
absent prose merely fails to teach; drifted prose actively trains agents into the guard. A
prose entry that is neither an undecidable rule nor a faithful projection is expense.

*Corollary (Chesterton's fence, reified — unchanged): if it matters, it has a guard — the guard
is the fence that explains itself when it fires — and anything unguarded may be changed freely.
Applied reflexively: a mechanism that never runs at any cadence does not bind either (D1, D21).*

*Consequence for the channel ladder:* channels are ordered by **two axes** — rent (context
cost) and **binding strength**; hooks win on both, which is why they are D14's graduation
target.

---

## The admission test

**An article earns Tier-1 rank iff its global enforcement deletes work elsewhere.** A globally
enforced invariant is an assumption every downstream consumer — agent, test, proof, reader —
may rely on without re-checking: one O(surface) check buys the retirement of O(consumers) local
checks. Each ideal therefore states its **dividend**: the concrete class of verification,
search, or context-load its truth makes unnecessary. Three consequences:

1. **Dividends are collected, not admired.** When an ideal's fence lands, the checks it obviates
   are *deleted* (with D7's coverage evidence) — an assumption nobody leans on is expense.
2. **The dividend is the demotion meter.** An ideal whose dividend is never collected — no
   deleted checks, no skipped re-derivations, no measured reliance — is a demotion candidate at
   audit: it may be a preference or a statute, but it is not canon.
3. **Assumptions require total scope.** A dividend is sound only where the enforcing fence
   covers the whole governed surface; every exclusion (a carve-out, the scratch class) is a
   place the assumption is *known false* and marked as such (C9, D26).

*Anti-Goodhart: a dividend must name what may now be skipped, concretely — "improves quality"
is not a dividend; "grep returning nothing proves nonexistence" is.*

---

## Tier 1 — The Canon (ideals)

The Canon is the kernel stated in the Preamble: **one foundation, one economy, three
disciplines.** C1 carries the law's fan-in, with **C2, C5, C6, and C7 as its facets** — the
same ideal specialized to names, inter-layer access, derived representations, and membership
*(C6 reclassified in v4)*; C8 is the economy every enforcement decision answers to; C3, C4, and
C9 stand alone. This grouping is the `serves` relation the registry already carries — no new
construct, just the observation made load-bearing.

### C1 · `one-home` — DRY absolutism over knowledge
*Serves: A1, A2, A3.*
Every piece of **knowledge** has exactly one authoritative representation, and every consumer
routes through it. Absolutist: the historical tolerance for duplication (rule-of-three, AHA,
"duplication is cheaper than the wrong abstraction") is retired — unwinding a wrong abstraction
is now cheap, while duplication is deadlier than ever because the duplicating agent does not
know the other copy exists and drift is silent. Knowledge, not text: two similar texts are the
same knowledge iff they pass the **silent-edit test** — *if I edited copy A, would copy B being
left unchanged be a bug?* Yes → one home, no exceptions. No → independent knowledge; the ruling
is recorded machine-readably (sanctioned-clone statute) so it is never re-litigated.
*Prevents: two spellings of one fact, one of which drifts.*
*Dividend: **proof portability** — anything verified at the home is verified for every consumer;
one edit reaches every use site; nothing is checked twice.*

#### C2 · `one-name` — facet of C1 for names *(dividend clause amended 2026-07-27 — the two-tier reservation)*
*Serves: C1, A2, A3.* Each concept has exactly one spelling within its **reserving scope**;
retired names are banned, not deprecated (D19). Agents navigate by search: a synonym splits the
results, hides the existing implementation, and thereby *causes* a duplicate. Reservation is
**two-tier** (amendment 2026-07-27; the statute is `tests/guards/ladder.py`): words in the shared
conversational vocabulary are reserved **globally** — one concept, tree-wide, non-negotiable —
while words that only ever appear inside code are reserved **within a declared scope**, and a
declared **free pool** of generic nouns is never globally reserved, so a new taxonomy has
somewhere to go by design. Tier assignment is measured against the corpus (D27), never chosen by
taste: a word recurring in Tom's own directives earns global reservation; a global word he never
says is a demotion candidate at audit.
*Dividend: **complete search within the reserving scope** — for a globally reserved word, a grep
that returns nothing proves nonexistence tree-wide, and the entire "does this already exist?"
investigation class is deleted; for a scoped word the same proof holds within its declared scope,
and — the cost of the amendment, stated rather than hidden — a tree-wide hit on a scoped word no
longer proves same-concept: the machine-readable scope declarations are what answer "what does
this word mean at this path."*

#### C5 · `narrow-doors` — facet of C1 for inter-layer access
*Serves: C1, A1.* Cross-layer access flows through small, declared surfaces; reaching around a
door is a violation even when the reach "works." Interface size is context cost.
*Dividend: **impact analysis is graph reachability** — a change to a module can only affect its
declared dependents; an agent editing a consumer loads only the door, never the rooms behind it.*

#### C6 · `generated-or-guarded` — facet of C1 for derived representations *(reclassified in v4)*
*Serves: C1, A3.* Run the silent-edit test on any generated artifact: editing the source
registry while the rendered table stays unchanged is a bug — therefore same knowledge,
therefore one home. The derived representation is a **consumer**, and generation is what
route-through looks like for representations that must exist twice (machine form + prose form).
Free prose is for **intent** (why); any representation stating a **fact about the code or the
law** — doc, digest, table, skill body, boot surface — is either generated from the source of
truth or held byte-equal to it by a check. **Laundering clause:** where knowledge needs both a
machine form and a prose form, the machine-readable statute is the home and the prose renders
from it; byte-equality to a hand-maintained prose source is *not* compliance. Applied
reflexively: the constitution's article skeleton is the `ARTICLES` registry and this document
renders around it.
*Prevents: the most-read prose mis-training the fleet, and hand-maintained prose dressed as a
generated artifact.*
*Dividend: **derived text is trustworthy** — agents condition on docs, digests, and skill
indexes without re-deriving them from source.*

#### C7 · `registry-extension` — facet of C1 for membership
*Serves: C1, A1, A3.* Extending the system with a new member touches one registration point;
validation, dispatch, addressing, analysis, tests, and docs follow by derivation.
*Dividend: **add-a-member is one local edit** — the most common agent operation needs no
tree-wide sweep and is under conformance test the moment it registers (D4).*

### C3 · `fail-loud` — never coerce, never default silently
*Serves: A3.*
Postel's law inverted: be strict in what you accept. Silent fallbacks, permissive parsing, and
defaulting-on-missing hide drift exactly where agents will not look — agents do not read
warnings; only red stops them. An invalid state fails at the boundary where it is still cheap,
with a message that names the fix.
*Prevents: garbage propagating to where it is expensive to trace.*
*Dividend: **green means valid** — no defensive re-validation downstream of a guarded boundary.*

### C4 · `live-tree` — no dead weight on any surface
*Serves: A1, A2.*
Unreachable code, unreferenced files, never-triggered skills, stale gotchas are removed, not
kept "just in case" — version control is the just-in-case. Dead weight is worse in the agentic
era than ever: an agent finds the dead path and imitates it (A2), and it pollutes every context
window it enters (A1). YAGNI strengthened: speculative generality is context pollution. *(v3:
the surface is both planes — D20 triages code; the same triage prunes channels.)*
*Prevents: the loadable surface teaching patterns that are not real.*
*Dividend: **everything found is real** — no "is this still used?" investigations before
touching what the tree contains.*

### C8 · `descend` — expensive tiers hold only irreducibles *(amended in v3; v4 restates both ladders per D1 and A3)*
*Serves: A3, A1.*
Everything seeks its cheapest sufficient position **on both ladders**. Verification seeks the
**lowest deterministic rung** (proof → type → structural → contract → test → audit, with
elimination as the exit — D1); agent-facing knowledge seeks the **cheapest reliable channel**
(hook → trigger-loaded → always-loaded, ordered by rent and binding strength — A3, with
elimination as the exit). The audit rung and the always-loaded channel are reserved for
what cannot yet live lower, and everything residing there is by definition future work: each
resident's success metric is its own shrinkage. Tracked, dated **debt** records what has not
yet descended and why; occupying the audit rung requires an audit-registry row (D1).
*Prevents: expensive, nondeterministic verification — and expensive, every-session context —
calcifying where a cheap deterministic form is possible.*
*Dividend: **the ledger enumerates all known gaps** — an agent trusts that what is not in the
ledger is either enforced or unclaimed, and the boot cost of a session is bounded and audited.*

### C9 · `classified-surface` — knowledge, choice, or derived *(new in v3)*
*Serves: A2, A3.*
Every file on the governed surface carries exactly one class, and the law binds per class:
**knowledge** (homed, routed-through, guarded — the registries, the identity machinery, the
libraries), **choice** (an expression of current human intent — sweep selections, toggles,
launch configs: validated at use, freely edited, never frozen — D24), **derived** (generated
only, byte-guarded, hand-editing is red). **Scratch** is the declared quarantine for the
not-yet-classified — exempt from the quality law by classification, never by omission, watched
by the load-bearing tripwire (D26), and never referenced from governed code.
*Prevents: the two symmetric failures — freezing intent (a golden over a choice-file, making
selection feel like amendment) and infrastructure accreting ungoverned (scratch scripts becoming
load-bearing).*
*Dividend: **edit rules from class alone** — an agent knows what law applies to a file without
negotiation; re-selecting an experiment is never an amendment event; identity blankets never
touch intent.*

---

## The two planes

The governed surface has two planes; the kernel — the foundation (C1, its C6 facet included)
and the economy (C8) — instantiates on both.

**The artifact plane** is the tree: code, spec strata, statutes, tests, choice-files. Its
enforcement axis is the **rung ladder** (D1), its cadences are the suite tiers (D21), its
identity discipline is the domain's (D22).

**The context plane** is what agents load: the delivery **channels**, the **registries** that
feed them, and the **capture buffer**. The channels — ordered by two axes, rent and binding
strength (A3) — and this set is complete, because context either arrives unconditionally,
arrives conditionally, or is enforced without arriving:

1. **hook / environment** — deterministic interception; zero context cost; the strongest channel
   for anything expressible as a rule over actions;
2. **trigger-loaded** — an always-visible index of descriptions fronting bodies loaded on
   demand (skills); rent is paid only in relevant sessions;
3. **always-loaded** — the boot surface (D13); per-session rent; the highest admission bar.

**Elimination** — the environment or upstream fix that makes the knowledge unnecessary — is not
a channel but the exit: the strongest graduation any entry can reach (D14).

**Registries are stores, channels are delivery.** Doctrine rows, skill rows, home rows live in
registries; channels are **compiled** from them (D25) and never hand-restate
them. One row may surface in several channels (a doctrine as boot digest line, skill, and
fence); its home stays singular (C1 on the context plane).

**The capture buffer.** Private agent memory is the zero-friction write surface where
corrections are born — unreviewed by design, because capture must cost nothing at the moment of
correction (D14). It is not a channel: a correction's durable residence is its home in the agent
system (D14), and the buffer is periodically inventoried and drained (an audit-registry row).

| Kernel | Artifact plane | Context plane |
|---|---|---|
| C1 one-home | canonical homes, registries, route-through fences | one skill per procedure; the boot surface routes to authority, never restates it |
| C6 generated | facts strata, generated tables, goldens over derived files | digests and skill indexes compile from registries (D25) |
| C8 descend | descent debt, witness gates, suite budgets (D21) | a correction's descent into a hook or guard (D14), boot-surface eviction (D13), dead-skill pruning (D20), scratch tripwire (D26) |

---

## Tier 2 — Doctrines

Rows in the `ARTICLES` registry with rule prose rendered around them; grouped here by the
kernel article they serve. Every doctrine states: serves, `applies_when`, rung(s)/channel, the
rule, its anti-Goodhart pairing, and its required artifacts.

### Homes and routing (C1 and facets)

#### D2 · `route-through`
*Serves C1 · always · contract.*
No consumer re-spells, re-implements, recomputes, or restates homed knowledge; it references the
home symbol. Fences are conditional and self-scaling by default — "any file matching the
consumer-identifying idiom must reference the home" — never a hand-enumerated consumer list.
Fence scope defaults to tree-wide-except-home.
*Anti-Goodhart: carve-out growth is a registered meter; every exemption is a sanction row whose
rationale the audit re-litigates.*
*Artifacts: fence primitives; carve-out meter; sanction-row schema.*

#### D3 · `derive-dont-enumerate`
*Serves C7, C1 · always · structural.*
Any consumer needing a registry's membership enumerates the registry; a hand-spelled member list
anywhere else is red. Where a shared implementation would drag a forbidden dependency across a
layer boundary, share the vocabulary from below and pin both sides with a conformance equality
check.
*Anti-Goodhart: the equality check is two-sided — enumerating a stale snapshot fails the same as
hand-spelling.*

#### D4 · `conformance-from-registry`
*Serves C7 · always · test (structural parametrization).*
Every registry whose members claim interchangeability has a conformance suite parametrized from
the registry itself, so member N+1 is under test the moment it registers.
*Anti-Goodhart: at least one witness fault per contract clause (D8) — a conformance suite that
cannot fail is ceremony.*

#### D5 · `declared-edges`
*Serves C5 · always · contract.*
The layer DAG is machine-readable statute, and **every** import edge appears in it. A new module
declares its layer or fails; an undeclared edge is red at commit time.
*Anti-Goodhart: adding an edge is a sanction row with rationale; edge growth is a meter, so the
DAG cannot be quietly widened into meaninglessness.*

#### D16 · `claim-fidelity` *(amended in v3; fidelity clause given a structural rung 2026-08-12)*
*Serves C1, D17's validity · applies_when: the codebase implements published methods as
comparable units · structural (the anchored stage manifest) + audit (the completeness rubric) +
statute (sanctioned-clone rulings).*
Share the **apparatus** (plumbing, harnesses, conventions) absolutely, per C1. Never couple two
**claims** (papers' mechanisms) — editing one must not silently edit another, even when the code
is byte-identical; and each claim is kept **faithful to its source** (the published method).
Faithfulness is discharged by **anchoring**: the source is pinned inside the repo, every stage a
port claims is quoted from it exactly once, and every numbered equation the source defines is
claimed by exactly one stage or excused in writing. What survives that — is the decomposition
COMPLETE? — is what the rubric grades. The silent-edit test decides sharing; rulings land in the
sanctioned-clone statute.
*Anti-Goodhart: a growing sanctioned list is a monitored meter — "it's apparatus" must survive
the rubric, not merely be asserted. The fidelity half has two laundering moves and both are fenced
by asserting a SET rather than a count: excusing an equation, and narrowing the manifested roster.
A claim anchored to a source the repo could not archive is never counted as verified.*
*Artifacts: the vendored source corpus; the anchored stage manifest and its guard; the audit
registry's completeness row.*

#### D18 · `test-at-the-owning-scope`
*Serves C1, C8 · always · test.*
Every fact is asserted once, at the lowest scope that owns it — the type system if
unrepresentable there, a structural guard if derivable, the owning seam's unit test otherwise —
and never re-verified downstream: an integration test asserts only the composition.
*Anti-Goodhart: "an existing test already covers this" must name the covering test/blanket.*

#### D19 · `banned-not-deprecated`
*Serves C2 · always · structural + contract.*
A retired spelling enters the vocabulary statute and is fenced tree-wide. A concept whose
one-name is enforced elsewhere names its `enforced_at` home in the statute — the vocabulary
statute never delegates into the void.
*Anti-Goodhart: the exempt list is a metered sanction-row set; an entry "satisfied" by exempting
the offending file is a regression.*

### Generated representations and the spec (C6, facet of C1)

#### D10 · `stratified-spec`
*Serves C6 · always · contract (byte-equality) + structural (front-matter).*
Every codebase maintains its domain spec in three strata with distinct write rules: **intent**
(why — human-written, rarely, amended with a log), **design** (what should be — reshaped
deliberately, allowed to run ahead with machine-readable status), **facts** (what is — generated
only; hand-editing is red). Status enum, one spelling tree-wide: `aligned | ahead | amending`; a
section is `aligned` iff its `debts` list is empty and every id in it is an open ledger entry.
*Anti-Goodhart: a self-declared `aligned` must survive an independent executable divergence
probe (known-divergence idioms force `status != aligned` + a filed debt); the probe set is a
ratchet — each discovered laundering adds its idiom.*

#### D11 · `intent-outranks-code`
*Serves C6, the authority chain · always · audit (judgment) + standing order.*
When code and spec conflict, the code is presumed wrong. An agent that believes the spec is
wrong escalates — proposes the amendment with its reasoning — never silently siding with the
code.
*Anti-Goodhart: escalations, amendments, and sanctions land in the rulings statute (append-only:
`id`, `date`, `question`, `ruling`, `cites`), so an inverted resolution is visible.*
*Artifacts: the rulings statute.*

#### D12 · `reconcile-to-spec` *(amended 2026-07-27 — the plan document replaces the design stratum)*
*Serves C6, C1 · always · structural (ledger) + audit.*
Large changes state the target state **first**, then reconcile code to it: the designer files
**alignment debt** (the plan diff); aligner agents drain it; the work is done when the last entry
drains.

**Amended (2026-07-27).** The mechanism is a **temporary plan document**, not a permanent design
stratum. The plan states the target state, `alignment` ledger entries cite it, and **the plan is
deleted when the last entry drains**. The original mechanism — a standing design stratum carrying
the desired state indefinitely — was itself a second permanent surface that had to be kept true,
and drifted for exactly that reason; the loop keeps its target without the tree acquiring the
surface. A plan document is therefore load-bearing but **mortal**: anything in it that must
outlive the change is relocated to a durable home — a statute, the ledger, or the D29 history
home — **before** the plan is deleted, never left to die with it.
*Anti-Goodhart: alignment debt carries anti-guards where expressible — closing the gap without
clearing the entry goes red. The plan's mortality is itself checkable: a plan document with no
open alignment entries citing it is overdue for deletion, and a deleted plan cited by a surviving
entry is a dangling target — both are red, so "temporary" cannot decay into a second permanent
stratum by neglect.*
*Artifacts: the `alignment` ledger kind; the plan-citation field; the orphaned-plan and
dangling-target checks.*

#### D15 · `numbers-as-data`
*Serves C3, hypothesis-neutrality · applies_when: the codebase produces empirical results ·
test (mechanics) / none (numbers).*
Empirical values are recorded, never asserted; only mechanics are asserted. A flat result, a
null, an unlearnable case are first-class findings — never test failures.
*Anti-Goodhart: this doctrine is itself the pairing for empirical work — a suite that asserts
expected numbers is optimizing agreement, not truth.*

#### D17 · `hypothesis-neutral-instrument`
*Serves the validity of findings · applies_when: the codebase is an instrument producing
findings · structural + audit.*
The instrument records what was done and measured, never what is expected: no expected-outcome
maps, no golden values on empirical outputs, no privileged metric baked in at design time.
*Anti-Goodhart: same as D15 — expectation encoded anywhere in the instrument is the gamed meter.*

#### D25 · `compiled-channels` *(new in v3)*
*Serves C6, A1 · applies_when: always (any codebase with agents) · contract (byte-equality) +
structural.*
C6 on the context plane: any channel content stating registry or statute knowledge **renders
from it** — boot digests (D13) and the trigger-loaded index compile; a channel hand-restating a
registry is red. **Skills are registry rows** (`name`,
`trigger` — the row's `applies_when`, `body`, `meter`, `cites`): the always-visible description
index is generated from the rows; factual sections of skill bodies are generated-or-guarded;
procedure prose is the skill's legitimate hand-written content (it is intent, not fact). A
skill's usage is metered; a never-triggered skill is dead weight (C4, pruned via D20's triage).
*Anti-Goodhart: bypass is the meter — a skill or digest that exists but is measurably not used
when its trigger context occurs (read from the corpus) is mis-channeled or mis-described, and
the row is re-litigated rather than the miss excused.*
*Artifacts: the skill registry statute; the channel compiler; the usage meter.*

### Descent, debt, and the suite (C8)

#### D1 · `lowest-rung` *(amended in v4 — the proof rung; enacted in place, strike-if-disagreed: rationale §14)*
*Serves C8 · always · (defines the rungs).*
The enforcement rungs, lowest (strongest) first: **proof** → **type** (unrepresentable) →
**structural** (derived from the registry) → **contract** (import/AST fences) → **test**
(witness-backed) → **audit** (agentic, periodic, nondeterministic). The **proof** rung *(new in
v4)* takes two forms: **(a)** the module is formally verified — a machine-checked theorem about
the code; **(b)** a **test-sufficiency proof** — a proof that suite-passage implies the
behavioral guarantee, converting tests from evidence into certificate. Above proof sits
**impossible-by-construction (elimination)**: a property enforced by making the violating state
unrepresentable outranks a proof, because a proof is a maintained artifact that must move with
the code — a stale proof is a C6 violation in math typography — while construction has no
artifact to maintain. Elimination is the **exit, not a rung**, mirroring the context plane,
where elimination is the exit, not a channel. The full ladder, by guarantee strength:
eliminated > proven > typed > structural > contract > tested > audited. C8's economics govern
admission to the proof rung: a proof is the most expensive rung to write and the cheapest to
rely on, so it earns its slot only when it retires whole classes of tests and audits
downstream. Rungs are orthogonal to cadence, scope, and tier — a claim has coordinates, not a
position. **Cadence is mandatory:** every mechanism
declares its cadence (edit-time → commit-time → compute-tier → scheduled) in statute; a check
with no cadence never runs and is red. **Audit-rung residency requires a registered row**
(`id`, `scope`, `cadence`, `last_run`, `findings → ledger`); the registry is the queue C8
names, and the "why it cannot descend" justification is required only there.
*Anti-Goodhart: a claim may not be "descended" by weakening what it verifies; an audit row whose
`last_run` never advances is a dead queue entry, surfaced as debt.*
*Artifacts: the rung/cadence statute; the audit registry; the cadence-binding check.*

#### D6 · `one-blanket`
*Serves C1, C8 · always · test.*
Prefer one comprehensive, self-relative check over N bespoke change-detectors; before writing a
test, ask which blanket should already catch this. Frozen-literal goldens outside a blanket are
bloat. Surgical goldens exist only on an explicit allow-list of properties the blanket
structurally cannot see. *(v3: blankets run over **fixture corpora or derived files, never
choice-files** — D24.)*
*Anti-Goodhart: the allow-list is the meter — growth requires the "blanket cannot see this"
argument in the entry.*

#### D7 · `claims-not-tests`
*Serves C8 · always · test + audit.*
The invariant is that every **claim** stays covered; tests are fungible implementations of
coverage. Deleting a test is safe and encouraged iff every claim it covered remains covered —
deletion needs evidence, not courage. Claims are derived, not declared: from witness faults
(D8), registry parametrization (D4), statute linkage. Test-count monotonicity is rejected.
*Anti-Goodhart: the periodic fault-corpus run cross-checks declared coverage against measured
unique kills; a claim whose test kills nothing is theater.*

#### D8 · `detectors-born-with-witnesses`
*Serves C8, C3 · always · test (the kill-check is a meta-test).*
A new **detector** — test, guard, hook, premise check, conformance check — registers at least
one **witness fault**: an authored, declarative change it exists to catch. The harness verifies
both directions: suite green without the fault, this detector red with it. Honest economics: the
collateral (suite-green) direction is sampled at birth against a declared subset; the full
both-ways matrix runs at a declared cadence. Mutation adequacy is honestly relative to the
corpus: it only grows; generated operators cover the shallow syntactic tail, authored witnesses
the deep semantic one; the audit hunts survivor clusters. Detectors that resist a code-targeted
fault get their witness at the detector's own layer (the governed surface, not only the code
tree).
*Anti-Goodhart: witnesses must be faults, not tautologies — the sampled set must stay green
under the fault, so a "witness" that breaks everything proves nothing about this detector.*
*Artifacts: the fault corpus; the kill-check harness at a declared cadence; the
born-with-witnesses gate over the whole governed surface.*

#### D9 · `pin-identity-randomize-nuisance`
*Serves C8 · always · test.*
Identity axes are pinned; nuisance axes take fresh entropy every run, so nuisance-space coverage
accumulates at zero marginal suite cost. Mechanics non-negotiable: seed in the failure message,
one-command replay, deterministic assertions over random inputs (any failure is a real bug).
Uniform sampling pairs with a fixed adversarial set (empty, single-element, degenerate).
*Anti-Goodhart: retry-on-red is banned outright — tolerance policies convert the suite's
authority into noise.*

#### D20 · `triage-then-remove`
*Serves C4 · always · test + audit.*
Dead weight is found by structural reference triage across the governed surface, classified
(homed / facade / re-export / cli / registry / internal / test-only) so only genuine orphans
remain; the remainder is removed or held on a rationaled, dated allow-list. Registry-member
liveness (a member no consumer names) is an audit finding, not a hard gate — a toggled-off
member is not dead. *(v3: the same triage prunes the context plane — never-triggered skills —
via D25's usage meters.)*
*Anti-Goodhart: the allow-list is the meter; the audit re-litigates long-lived entries as delete
candidates.*

#### D21 · `time-budgeted-suite`
*Serves A3, A1 · applies_when: the codebase has a verification suite · test (meter) + contract
(budget gate).*
Suite wall time per cadence tier is a registered meter with budgets: **≤60s target; >180s
auto-files a mandatory optimization ledger entry; >300s is red** at its cadence gate until
optimization lands or a raise is sanctioned with a dated rationale. The structural escape is
cadence demotion, never deletion: a slow check moves to a slower tier where it still runs.
*Anti-Goodhart: paired with D7 — "optimizing" by deleting checks still requires coverage
evidence; demoted checks stay in the claims ledger; budget raises are sanction rows.*
*Artifacts: the suite-time meter; the per-cadence budget gate.*

#### D22 · `sanctioned-identity-change`
*Serves C1 · applies_when: the codebase produces durable identity-keyed artifacts · audit +
statute.*
Any change to an identity key — a rehash, a re-pin, a schema bump on a durable artifact — is a
sanctioned, logged, censused event: it lands with its ruling, a migration-completeness
criterion, and a census of what re-keys. Provenance stays attributable (a dirty-tree run is
unattributable and forbidden). A silent identity change — the same name over different bytes —
is red at the boundary where it is cheap.
*Anti-Goodhart: the census is the meter — a rehash that under-reports what it re-keys is a
partial migration masquerading as complete.*

#### D31 · `no-persistent-red` *(new in v4)*
*Serves C3, D7 · always · test (the gate) + structural (anti-guard schema).*
A red check that does not indicate a code problem **is a broken check**. Red is a signal with a
duty cycle: a suite that is normally red teaches agents to read red as weather, and every genuine
failure after that is free to hide inside the noise. There are exactly **three** resolutions and
no fourth: **(a)** fix the code; **(b)** fix or delete the check, with D7 evidence that every
claim it covered stays covered; or **(c)** **invert it into a ledger anti-guard** that asserts the
gap *still exists* and goes red when the gap closes. Clause (c) is what makes the rule affordable
— a known-unfixed gap does not force a choice between a lying check and a lost claim. What is
forbidden is the fourth option everyone reaches for: leaving it red and remembering.
*Anti-Goodhart: an anti-guard that never flips is a dead ledger entry, surfaced by the same
staleness meter as ordinary debt — inverting a check is a way to keep a claim, not a way to retire
it quietly. The red-streak meter reads the suite history store, so "green because it was deleted"
and "green because it was fixed" are distinguishable after the fact.*
*Artifacts: the suite-green gate at commit cadence; the ledger anti-guard schema (exists); the
red-streak meter reading the suite history store.*

### The context plane (C8 and A1 applied to context)

#### D13 · `curated-boot-surface` *(amended in v3)*
*Serves A2, C6, A1 · always · contract (budget + byte-equality).*
Exactly one document occupies the always-loaded channel (AGENTS.md / CLAUDE.md or a declared
equivalent). Its economics are per-session rent: content earns a place by being *needed in most
sessions or dangerous if missed*, never merely by being true. Five content classes:
**orientation** (hand-written, tiny — the router to all other authority); **standing orders**
(each citing the doctrine/statute/preference it operationalizes); **operating procedures** (the
legitimately local class — and the first eviction candidates to the trigger-loaded channel);
**inline digests** (compiled per D25, each with a stated admission justification); **debt
surface** (compiled ledger summary). A hard size ceiling is a red check — over budget forces an
explicit eviction; ceilings are sanction rows. Scoped boot files for heavy subsystems follow the
same discipline and never restate the root or each other.
*Anti-Goodhart: factual sentences outside compiled blocks are fenced (known classes) and audited
(the tail) — the one document loaded everywhere must be the one document that cannot lie.*

#### D14 · `never-corrected-twice` *(amended 2026-09-24: corrections live in the agent system, not the codebase)*
*Serves A3, C1 · applies_when: always (any codebase with agents) · varies by channel.*
Every human correction is captured at the moment it is given, when the context is loaded and
the cost is near zero — a correction not captured is a correction committed to being given
again. The capture and its home belong to the agent system, not to the codebase: for CMT that
is Jarvis. A correction that holds in every repository is a line in WikiTom `model-of-tom/`;
one scoped to this codebase is a line in one of its `AGENTS.md` files; each has its evidence
entry in `model-of-tom/evidence/` (`evidence/repos/ComplexMultiTrigger.md` for the codebase's
lines). The codebase keeps no steering registry. What it still owns is a correction's
descent below prose: a hook, a guard, or an environment fix that makes the correction
unnecessary is code, and lands here under D1 like any other rung. A hook or guard that
enforces a correction names that correction's line in a comment, so removing it is a visible
act.
*Anti-Goodhart: recurrence is measured where the corrections live — Jarvis's session record —
never asserted by the codebase.*
*Artifacts: the hooks and guards corrections descended into; the boot surface's pointer to
the Jarvis homes.*

#### D23 · `context-frugal-work`
*Serves A1 · applies_when: agents perform the work · audit (Jarvis lines + the corpus meter).*
The scarce resource is also the agent's own bounded context, and how an agent operates is a
pattern the loadable surface teaches (A2). Work is conducted to keep the driver's context lean
and the work reviewable and resumable: **surface the plan before nontrivial or scope-shaping
execution**; **delegate heavy or context-bloating work to subagents** (the driver stays
orchestration-only; tier the model to the step); **checkpoint into self-contained handoffs**;
**fill idle waits with parallel work**; **stand down when another session owns the work**. (The
largest measured form-of-work gap: ~180 transcript-audit incidents, plan-before-executing alone
~79.)
*Anti-Goodhart: measured, not asserted — recurrence reads from Jarvis's session record and the
corpus, never a self-graded claim; a rising count is evidence the channel failed and should
graduate.*
*Artifacts: the Jarvis lines for form-of-work corrections; the corpus query as the recurrence
meter (an audit-registry resident).*

### Classification and quarantine (C9)

#### D24 · `choices-never-frozen` *(new in v3)*
*Serves C9, C3 · always · structural + contract.*
Choice-files are validated at use — fail-loud schema and consistency checks at the boundary
(e.g. expand time) — and never goldened, byte-guarded, or fingerprinted: editing a choice-file
is the *intended operation*, not a change event any test may veto. Identity and machinery
blankets run over **fixture corpora**: frozen, representative config sets in the test tree that
exercise the machinery without freezing anyone's current selection.
*Anti-Goodhart: fixture representativeness is derived, not assumed — a coverage check derives
the fixture axes from the live choice schema (every axis kind and paired-row form exercised), so
the blanket cannot silently narrow while the choice space grows.*
*Artifacts: the file-classification statute; the fixture corpus; the use-time validation gate;
the fixture-coverage check.*

#### D26 · `scratch-quarantine` *(new in v3)*
*Serves C9, C4, A2 · always · test (tripwire) + contract + audit.*
Scratch is exempt from the quality law by declared classification: agents may write single-use
files and iterate freely there. Two hard edges and one tripwire keep the quarantine honest:
**(a)** governed code never references scratch — an incoming import/citation from the governed
surface is red immediately; **(b)** deletion is the default disposition — version control is the
archive. **(c)** The **load-bearing tripwire** watches for scratch becoming infrastructure:
clone growth within scratch, execution recurrence across sessions (metered from the corpus),
and age-with-churn (an old file still being edited). A tripwire fire creates a
`scratch-graduation` ledger entry: promote into the governed tree (classified, homed, guarded)
or delete — never a third state.
*Anti-Goodhart: the tripwire keys on content, not path — renaming or moving a file within
scratch resets nothing; an oscillating graduation entry (promoted, deleted, re-created in
scratch) is the gaming signal the event log surfaces.*
*Artifacts: the classification statute's scratch roots; the no-inbound-reference fence; the
tripwire meters; the `scratch-graduation` ledger kind.*

#### D30 · `lifecycle-tagged-trust` *(new in v4)*
*Serves C9, C8 · applies_when: the codebase retains code it does not trust · contract (import
fence) + audit (tier review).*
A codebase legitimately retains code it does not yet trust; the failure is retaining it
**silently**. Such code carries an explicit **lifecycle tag** (WIP), and the tag buys one
structural guarantee: **nothing untagged may depend on anything tagged.**

The tag is a trust boundary, not an exemption. Tagged code is still homed, routed-through, typed,
guarded and tested — the contrast with D26 is the whole point: **scratch is exempt from the
quality law; WIP is subject to it.** WIP means *not depended upon*, never *not tested*; a tag that
excused red would collide with D31.

A deliberate reach into tagged code is legal only through an **explicit fail-loud runtime gate**,
never a structural dependency — a module-level import is inherited silently by every importer of
the file, while a gated reach is a decision a human can see and revoke.

**Graduation requires evidence, not an edit.** A tag is removed by citing a *recorded
demonstration* that the code does what it claims. Whether the demonstrated code then works *well*
is recorded separately as data and **never** gates the tag: demonstrated code reporting a null
result is working code reporting a finding (D15/D17). Collapsing the two would make the tag a
quality verdict and quietly bias the tree toward code that reports positive results.
*Anti-Goodhart: the tagged fraction is a registered meter read as a TREND, never a scalar to game
— tagging everything buys nothing, because the fence's value is the untagged surface it certifies.
WIP residency ages into debt where the overdue act is DECIDING — demonstrate it, or delete it
(D20); indefinite tagging is the gaming move, and the staleness meter is what makes it visible.*
*Artifacts: the tag statute; the no-inbound-dependency import fence; the demonstration record; the
tagged-fraction meter.*

### History and the live surface (C4 and A2)

#### D29 · `history-is-linked` *(new in v4)*
*Serves C4, A2 · always · structural (fence) + audit.*
The live surface states only **what is**. The reasoning behind a change — why the old shape was
abandoned, what a superseded design assumed, which population a fixed bug invalidated — lives in
one declared **history home** and is reached by **citation**, never inlined beside the rule it
explains.

Chesterton's fence is preserved by the citation, not by the paragraph. A reader who needs the
reason follows the link; a reader who needs the rule is not made to wade through the reason first
— and inline history is worse than absent history, because it is indistinguishable from live
content at a glance (A2: the loadable teaches, and a surface half-made of dead prose teaches the
dead half too).

Each repository declares its own history home; a governing body records its history tied to its
evidence corpus.

**One carve-out, and it is load-bearing.** Naming a retired spelling inside a **D19 ban fence
IS the fence** — a live rule, not history — and never relocates. The carve-out is declared as an
enumerated artifact, so "is this history or a fence?" is settled by lookup rather than
re-argued per case; without it, the doctrine's first application would strip the very fences D19
requires.
*Anti-Goodhart: the history home must be NON-EMPTY and cited — relocating history is compliance,
deleting it is not, and an empty home means the reasoning was destroyed rather than moved.
Orphan-citation count (a live surface citing a history entry that does not exist) and
unreferenced-entry count are both meters: history nothing points at is as lost as history nobody
wrote.*
*Artifacts: the per-repo history home; the marker fence; the D19 carve-out list.*

### Intent (C1 and C9) — retired

#### D28 · `intent-registry` *(retired 2026-09-24 — tombstone; the id is never reused)*
Retired. Standing human intent about the codebase is a todo in the agent system's todo record
(for CMT: TTS), never a file in the tree; the tree holds knowledge, and a choice about what to
do next is not knowledge about the tree. The C9 cut this doctrine applied survives in C9
itself: a ledger entry is a discovered fact, and debt may sit with no todo attached. A TTS
todo may cite a ledger entry id or an article id in its text; nothing in the tree cites a todo.
*Why retired: TTS mirrored, briefed and ruled on `vqc/todos.yaml`, so the file was a second
home for the same intent (C1). Rulings log row 70.*

### The evidence stratum (Amendment and C6)

#### D27 · `annotated-corpus` *(new in v3)*
*Serves C6, the Amendment process · applies_when: always (any codebase with agents) ·
structural + audit.*
The law's primary source is the **corpus** of working sessions, in two layers. The **primary
layer** is raw, full, and append-only: complete transcripts — human messages, agent responses,
tool-call records — with stable ids at message granularity. It lives in the private store,
never in any repo (transcripts carry keys and tokens); redaction is a derived view, never a
mutation of raw. The **annotation layer** accumulates every judgment any query produces —
episode boundaries, session role labels, classifications, cross-links, extracted corrections,
summaries — as stand-off records citing primary spans by id, each carrying provenance (query,
agent, method, date). Disagreement **supersedes**, never edits. The **leave-it-better
protocol**: a query reads existing annotations first, computes only what is missing, and writes
back what it computed — coverage accumulates monotonically. Synthesis discipline: any finding
filed from the corpus cites primary ids — an uncited synthesis is a laundered fact (C6). The
schema is harness-agnostic; each harness supplies an extractor (the per-harness binding — Claude
Code is the first).
*Anti-Goodhart: overturn rate per annotation source is a meter — a method whose annotations keep
being superseded is a bad instrument; citation coverage of filed findings is checkable; and the
corpus itself is D17-governed — it records and classifies structurally, verdicts happen at
synthesis, adversarially.*
*Artifacts: the corpus schema statute; the per-harness extractor; the annotation store; the
citation check.*

---

## The ladder inventory (reserved vocabulary)

Eight ladder-like axes; each reserves one word; they are **orthogonal** — a claim has
coordinates, not a position, and moving along one axis never implicitly moves another
(`descend` moves rung or channel; cost optimization moves cadence).

<!-- vqc-ladder:BEGIN — the reserved-vocabulary inventory — pure registry content inside hand-written law, compiled from the ladder statute exactly as the vqc-canon article table is (C6/D25); the law ABOUT the axes above it stays hand-written. Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
| Axis | Reserved word | Orders |
|---|---|---|
| Constitution normativity | **tier** | axioms → ideals → doctrines → statutes |
| Enforcement mechanism | **rung** | proof → type → structural → contract → test → audit (elimination is the exit) |
| Context delivery | **channel** | hook/environment → trigger-loaded → always-loaded (by rent and binding strength; elimination is the exit) |
| Execution cadence | **cadence** | edit-time → commit-time → compute-tier → scheduled |
| Test scope | **scope** | unit → seam → integration → acceptance |
| Architectural altitude | **layer** | the codebase's declared DAG |
| Domain identity chain | **level** | domain-owned (e.g. CMT's config levels) |
| Lifecycle | **status** | pending → fenced; debt → drained |
<!-- vqc-ladder:END -->

The table is COMPILED from the ladder statute (`tests/guards/ladder.py`) by the channel compiler,
like the article-summary table above — the axes are registry content, and this document restating
them by hand is the very thing D25 forbids. The law about them is the prose around it.

Descent debt, alignment debt, and scratch graduation are all **status**:
dated debt entries with a forcing function — one shared ledger mechanism.

---

## The debt ledger

One machine-readable ledger per codebase is the single home for everything
known-to-be-not-yet-true. Entry schema: `id`, `kind` (`pending-fence` | `descent` | `alignment`
| `scratch-graduation`), `created`, `cites`, `graduates_when`, and —
wherever expressible — an **anti-guard**: an executable check asserting the gap *still exists*,
so the commit that closes the gap without clearing the entry goes red (xfail-strict semantics).

**Event-sourced.** The ledger is open entries plus an append-only event log (created /
graduated / re-opened, dated). Health is a **trend, never a scalar**; the oscillation detector
(deleted → re-discovered) derives from the event log executably.

**Meters.** Any quantity the law calls "monitored" — carve-out growth, suite time, incident
recurrence, skill usage, annotation overturn rate, tripwire signals — is a **registered meter**:
a value function + a home artifact + a trend record. A doctrine claiming a monitored metric
without a registered meter fails conformance. Meter *readings* stay out of version control; only
definitions and budgets are committed statute.

**Sanction rows — one schema.** Every carve-out / exemption anywhere (a DAG edge, a dead-code
allow, a fence exempt, a budget ceiling, a sanctioned clone, a fixture-corpus exclusion)
implements one row schema (`id`, `scope`, `rationale`, `created`, `cites`) and is enumerable
through one interface, so the carve-out census is derived, not hand-assembled.

---

## Mechanisms and portability

**Mechanism is universal code; statute is local data.** The constitution ships its enforcement
machinery — parse-index, defined-once / confinement / AST-shape / clone primitives, the witness
kill-check harness, the citation-chain checker, the ledger + event-log + meter tooling, the
audit-registry runner, the channel compiler, the corpus extractor and annotation store, budget
guards — as a reference implementation, **canonically in Python**. A codebase supplies only
configuration.

Two binding seams, one pattern: each mechanism has a **language-agnostic contract** with
per-language bindings (a port is valid when it passes the same conformance suite), and the
corpus has a **harness-agnostic schema** with per-harness extractors (Claude Code is the first
binding; adopting another harness means writing its extractor, nothing more). The portability
contracts live in `vqc/rationale.md` — intent for a future port, not yet-running law.

Performance is a standing requirement with a meter (D21): mechanisms index the tree **once per
run** (parse cache + symbol/reference/fragment indexes) so enforcement cost is O(files + rules),
never O(rules × files) — "more law" must never mean "slower suite," or the law stops being run.

---

## Amendment

- **Article ids are stable forever.** An amendment changes an article *in place* and appends new
  ones; it never renumbers. Retiring an article leaves a tombstone row, never a re-used id.
- **Amendments cite evidence.** An ideal or doctrine amendment cites corpus annotations (by
  stable id) where the change is behavior-driven, or records a design-merit rationale where the
  subject is invisible-when-working infrastructure the corpus cannot see. The dividend meter
  (admission test) and the incident meters (D14, D23) are the standing evidence feeds.
- **Axioms** — amended only on evidence the world changed. Expect ~never; the amendment is an
  essay, logged.
- **Ideals** — amended by showing an axiom no longer supports the ideal, a new axiom contradicts
  it, or the dividend is never collected (demotion). Rare; logged with the derivation.
- **Doctrines** — amended by demonstrating a better strategy serving the same ideal. Normal
  evolution; logged.
- **Statutes** — amended via the local sanction mechanism: the change lands *with* its logged
  justification in the same commit, as a rulings-statute row.
- **Mechanisms** — refactored freely while the conformance suites stay green; no procedure.

---

## Adoption

A codebase adopts VQC by writing an **adoption clause** that: names its boot surface; states
which `applies_when` conditions hold; locates its statutes (registries, fences, DAG, sanctioned
clones, the agent system's homes for corrections (D14), **file classification** incl. scratch roots, **skill registry**,
governed surface, audit registry, rulings log), its spec strata, its ledger, its **corpus root
and schema**, and its capture-buffer policy; declares each mechanism's cadence; and records its
bootstrap status as ledger entries.

**Per-artifact conformance.** The conformance meta-check asserts, for every binding doctrine,
that each required artifact exists or is carried as explicit descent debt — not merely that the
doctrine is named. It also asserts: citation chain complete, no orphan statutes, every governed
file classified (or in a declared scratch root), and the governed surface covering the tree with
only rationaled exclusions.

**Ratchet-adoption.** A new gate lands with (a) the gate for new instances and (b) the backfill
of pre-existing violators as dated ledger debt — never a silent cutoff date or a frozen
exemption list.
