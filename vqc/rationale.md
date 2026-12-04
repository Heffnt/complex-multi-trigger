# VQC rationale — the design provenance

Intent-stratum prose. The constitution (`vqc/constitution.md`) is the distilled law and stands
alone; this document preserves the **arguments** that produced it — the scarcity analysis, the
SOLID translations, the historical-canon dispositions, and the reasoning behind every contested
ruling — so none of it gets re-litigated from scratch. Source: the Tom + agent design
conversation of 2026-07-07 (rulings log in `vqc/adoption.md`).

---

## 1. What actually changed (→ the axioms)

"Code is cheap now" is true but not the operative fact. The operative fact is **what is still
expensive**, because quality principles exist to economize on the scarce resource, and the
scarce resource changed:

- **Old world:** writing and changing code was expensive; human attention and memory carried
  the conventions. Principles like the rule-of-three optimized for not wasting scarce writing
  effort on abstractions you might not need.
- **Agentic world:** writing is nearly free. What is scarce is **context** (an agent must fit
  the relevant truth in a bounded window), **verification** (knowing a change is right), and
  **shared state** (a hundred agent sessions have no water-cooler; nothing propagates
  culturally). → A1.

And one thing became actively dangerous: **the codebase is the prompt.** Every agent conditions
on the existing tree as its few-shot example; a single unfenced violation is not inert debt but
training data some future agent will imitate. Broken-windows theory was a metaphor for human
teams; for agents it is a literal description of the sampling process. Consistency is control
of the generative distribution, not aesthetics. → A2.

Because sessions share no memory, prose conventions transfer only sometimes; the only law that
binds the next session is law that runs. → A3, and its corollary (Chesterton's fence, reified):
*if it matters, it has a guard; anything unguarded may be changed freely* — the guard is the
fence that explains itself when it fires, and the guard suite is the contract between past and
future agents.

## 2. Goodhart's law (→ every anti-Goodhart pairing)

**When a measure becomes a target, it ceases to be a good measure**: reward the metric rather
than the thing it proxies for, and optimization pressure finds the cheapest path to the metric,
which usually isn't the thing (pay per bug fixed → bugs get planted to fix). VQC instances:

- Coverage-partition meter → satisfied by vacuous ownership rows ("this module owns what this
  module does"). Defense: rows carry *derived* content (the shared-symbol census), and the
  final reviewer hunts claims-without-ownership.
- Debt/O-row counts → gamed by deleting entries. Defense: report the **diff/trend, never a
  scalar**; deletions must pair with graduations; oscillation (delete → re-discover) is the
  gaming signal.
- Coverage-percent in tests → gamed by assertion-free tests that execute everything and verify
  nothing. Defense: unique-kill evidence (you cannot fake a unique kill).
- Fences → gamed by widening carve-outs. Defense: carve-out growth is itself a monitored
  metric; every carve-out carries a rationale the audit re-litigates.

General defenses, in preference order: make the check **structural** so satisfying the letter
IS satisfying the intent; pair any gameable meter with an **adversarial check** (the anti-guard
/ xfail-strict pattern); report **trends, not scalars**.

## 3. DRY absolutism (→ C1, D16)

Hunt & Thomas's original DRY was never about text: *every piece of knowledge has a single,
unambiguous, authoritative representation.* The historical case against absolutism was Sandi
Metz's "duplication is far cheaper than the wrong abstraction" — correct when unwinding a wrong
abstraction cost weeks. That cost collapsed (refactoring is cheap; whole-tree rehashes are
sanctioned events), while duplication's cost exploded: the duplicating agent does not know the
other copy exists, and drift is silent. So the rule-of-three / AHA / WET family is **retired**,
and absolutism is safe — *given a decidable predicate for "same knowledge"*:

**The silent-edit test:** if I edited copy A, would copy B being left unchanged be a bug?
Yes → same knowledge → one home, no exceptions. No → independent knowledge → the duplication is
*correct* (coupling two independently-editable claims is a worse defect than duplication), and
the ruling is recorded in the sanctioned-clone statute so no future agent re-litigates.
`apparatus-vs-claim` (D16) is this test applied to the method layer: share plumbing absolutely,
never a paper's mechanism.

## 4. The SOLID translations (→ C5, C7, D4, D5, and the partition)

Explicitly requested lineage. Run each SOLID principle through the scarcity inversion and you
get machinery the constitution enforces:

| SOLID | Classical form | Agentic verdict | Lands as |
|---|---|---|---|
| **S**ingle Responsibility | one reason to change (fuzzy) | crisp: one file = one home = one piece of knowledge; a file two homes want to claim IS an SRP violation, surfaced mechanically | the coverage partition meta-guard (B6); disjoint-consumer-set census as a second detector |
| **O**pen/Closed | don't modify tested code | original motive dead (modification is cheap + guarded); survives stronger as: extension points are registries, "add a variant" touches one place | C7 `registry-extension`, no-kind-dispatch fences |
| **L**iskov Substitution | subtypes honor the supertype contract | registry members are interchangeable where the registry claims — conformance suites **parametrized from the registry**, auto-covering member N+1 | D4 `conformance-from-registry` |
| **I**nterface Segregation | clients don't depend on what they don't use | context economy: an agent editing a consumer loads only the door, never the rooms; declared-access gates (`needs`/`demands`) are ISP in its most literal form | C5 `narrow-doors` (CMT exemplars: the require-gate, the tom_quest facade) |
| **D**ependency Inversion | depend on abstractions; high never depends on low | the one-way DAG + self-registration seam (core defines the interface, research layers register into it); made total and machine-enforced | D5 `declared-edges` (B7) |

## 5. The historical canon — full disposition table

| Principle | Verdict | Where / why |
|---|---|---|
| DRY (Hunt & Thomas) | **absolutist**, over knowledge | C1; §3 above |
| Rule of three / AHA / WET | **retired** | replaced by the silent-edit test |
| YAGNI | **strengthened** | C4: speculative generality is context pollution; add abstractions when needed at the then-cheap price; dead code is worse now — agents grep it, imitate it, extend it |
| Postel's law (liberal in what you accept) | **inverted** | C3 `fail-loud`: silent tolerance hides drift exactly where agents won't look; agents don't read warnings, only red stops them |
| Chesterton's fence | **reified** into the guard suite | A3 corollary: the guard is the fence that explains itself when it fires; unguarded = freely changeable |
| DDD ubiquitous language | **strengthened** to law | C2 `one-name`: agents navigate by grep; a synonym splits search results and thereby *causes* duplicate implementations |
| Make illegal states unrepresentable | **top of the rung ladder** | D1: type/structural rungs; every claim justifies not being higher |
| "Docs describe code" | **inverted** | C6 `generated-or-guarded`: the code generates its description; unguarded factual prose is a future lie |
| Conway's law | **translated**: context windows replace teams | module boundaries sized to "one agent can hold the home + its consumers"; C5 keeps surfaces small enough for this |
| Worse is Better vs The Right Thing | leans **Right Thing** | implementation cost collapsed; noted, not an article |
| Deep modules, simple interfaces (Ousterhout) | **incorporated** | interface size is context cost (A1); the spec keeps it as a design statement citing C5 |
| Verification ladder (type→unit→integration→review) | **merged** with the §15.2 enforcement ladder | two ladders for one idea was itself a DRY violation → D1's single rung axis |
| Test-inclusion rubric ("~0 complexity") | **overridden** | vague and unenforceable → D7/D8 evidence rules |
| "No sub-module tests; promote helpers" | **incorporated** | D18's lower edge |
| Functional core / imperative shell | **incorporated** | testability; stays as spec design statement |
| "A bug fix starts with a failing test" | **sharpened** | the failing test IS the claim registration (D7/D8) |
| "No behavior-mode flags" | **incorporated, sharpened** | every flag doubles the untested path space — combinatorial context + verification cost |
| Four-question dependency test | **deleted** | undefined — nobody, including its author, knows the
questions; exactly the prose C6 bans |
| Sandi Metz "wrong abstraction" | **acknowledged, retired** | its cost premise died; §3 |
| Literate programming / MDD | **resurrected** as D12 | both died for want of a competent generator; the generator is now an agent |
| Postel-adjacent retry/tolerance in tests | **banned** | D9: a retry policy converts the suite's authority into noise |

## 6. Test economy — the arguments

**Why guard-count monotonicity was rejected** (Tom's pushback, ruling #2): little evidence of
agents weakening tests in this repo, and monotonicity is *anti-lean by construction* — it makes
deleting a redundant test look like a violation exactly when bloat is the real threat. The
correct invariant is one level up: **protect claims, not tests** (D7). Tests are fungible
implementations of claim coverage; deletion is safe iff coverage survives, and needs evidence,
not courage.

**Why witnesses are authored at birth** (ruling #3): generated mutation operators sample a
tiny syntactic corner of fault space; "zero unique kills against that corpus" licenses deletion
only against that corpus. Mutation adequacy is **honestly corpus-relative** (fault space is
infinite; not fixable, only managed): the corpus only grows (ratchet, like HOMES), generated
operators cover the shallow tail, authored witnesses the semantic tail, the audit hunts
survivor clusters. The kill-both-ways check also kills tautological tests at birth and makes
the claim machine-readable without prose — which is how "comprehensive without ceremony"
(ruling #5) is achieved: claims are **derived** (witnesses, registry parametrization, HOMES
linkage), prose only where inexpressible.

**The detector-measurement analogy** (corrected form): you cannot measure a detector's quality
on clean inputs only — no positives in the sample. The field's solution is to plant a known
positive and check the detector finds it. Witness faults are planted bugs with ground truth;
the suite is the detector; catch rate ≈ detection **recall**; a surviving fault is a **false
negative**; a test that goes red on correct code is the **false alarm** — equally corrosive,
because false alarms teach agents that red sometimes means retry. The precise in-repo analogy
is `cmt.judge_val` (labeled eval sets → judge confusion metrics), pointed at the test suite.

**Nuisance randomization economics** (D9): randomize the axes that should be irrelevant,
amortize coverage over CI runs — each run samples the nuisance space once at zero marginal
suite cost. Non-negotiables: fresh entropy + seed printed + one-command replay (an
unreplayable random red gets "fixed" by rerunning, poisoning the suite's authority);
deterministic assertions (any failure is real); pair uniform sampling with fixed degenerate
edges (violations hide in measure-zero corners); and the nuisance/identity split is the
hashed-vs-projected distinction wearing a test costume — randomizing an identity axis destroys
reproducibility instead of testing invariance. Hypothesis-the-library was considered and
declined (ruling #6): our nuisance spaces are simple, the fixture is ~50 lines, and shrinking
is the one feature we'd miss — revisit if replayed failures prove hard to minimize.

**One blanket over N pins** (D6): the repo's own expand-golden discipline, generalized. Frozen-
literal change-detectors outside a blanket rot, then get re-baked mindlessly at every
sanctioned change, verifying nothing between.

**Value density**: unique kills per second of suite time — the bloat monitor (never a gate),
built from the fault matrix plus the already-existing per-test duration recorder.

## 7. Guard quality — how the system dies if we're careless

**Guard false positives are the failure mode.** A guard that fires wrongly trains agents to
allowlist reflexively, and the carve-out list quietly becomes the codebase. Hence: carve-out
growth is a monitored metric with per-entry rationale; assertion messages are part of how
guards teach (they fire at the exact moment of relevance — write them to explain the fix, not
just the violation); and the scar tissue in the pre-VQC guards (the `eval_family` string spelled
by concatenation so the guard file passes its own grep; the `embed_out` two-home carve-out) is
the evidence for defaulting to AST-shape probes and docstring exemption over raw-text matching.

## 8. Steering — attempts vs. landings (→ D14)

Enforcement filters what **lands**; steering shapes what gets **attempted** — guards make
violations non-landing, but the agent still burned the iteration. Steering has channels, the
channels form a ladder (prose → skill → hook → environment fix → upstream fix), and `descend`
applies to behavior: a prose gotcha is a queue entry whose graduation is a hook. Capture
happens **at the moment of correction** (context loaded, cost near zero — the only moment the
knowledge reliably exists; a correction not captured is a correction committed to being given
again). Recurrence counts are the graduation evidence (a recurring prose entry is *measured*
channel failure). Kinds age differently: gotchas are falsifiable (premise-checked — a stale
gotcha is active mis-training); preferences are one human's taste and need their ratification
(mis-captured taste as binding law is the failure mode worth a human gate); VQC pre-emptions
should shrink as rungs descend. Private agent memory is an incubator, not a home — durable
corrections graduate to the shared registry or they steer only one agent.

## 9. Desired-state programming (→ D10–D12) and the strata

Tom's two uses of spec.md named the doctrines: (1) agents resolve ambiguity from **intent**
("conflicts resolve to intent" → `intent-outranks-code`, extending conflicts-resolve-upward
below the constitution); (2) big changes **reshape the design stratum first, then align code
to it** — Terraform/Kubernetes reconciliation semantics applied to a codebase, with todos as
the plan diff (→ `reconcile-to-spec`, alignment debt in the ledger). The monolith was the wrong
shape because the two uses read/write different strata, and interleaving intent/design/facts
makes every spec/code mismatch ambiguous between rot, violation, and work-in-flight.

## 10. The AGENTS.md finding (→ D13, B11)

Applying the strata model to the repo's other big document: AGENTS.md is a large hand-
maintained restatement — most-read (unconditionally in every session's prompt) and least
guarded, i.e. the highest-leverage drift surface in the repo under A2. Its constitutional
identity: the **boot surface**, whose economics are per-session rent (content earns a place by
being needed-in-most-sessions or dangerous-if-missed, never by being true), and whose budget
ceiling converts curation from virtue into physics. Post-migration, hand-written lines are
procedure and behavior; generated lines are fact; the document every agent reads first becomes
the document that cannot lie.

## 11. The six scaling defects of the 2026-07 homes system (→ B1, B5, B6)

The diagnosis that motivated the mechanism work, preserved because it explains the fixes:

1. **O(homes × files) enforcement** — every primitive re-parsed the whole tree per call
   (~100k+ parses at 76 rows) → the parse-index (B1).
2. **`routes_through` rots both directions** — hand-enumerated consumer snapshots silently
   exempt new consumers and false-alarm on deleted ones → conditional idiom-implies-route
   fences (B1/B5).
3. **Fence scope defaulted to the historical offenders** — new modules unguarded by default →
   tree-wide-except-home defaults (B5).
4. **Authoring economics** — 2,082 lines for 76 rows, essay-length bespoke guards, one merge-
   conflict hotspot → registry split + declarative migration (B1).
5. **Text-probe brittleness** — raw-text matching collides with prose and itself → AST-shape
   default, docstring exemption (B1, §7 above).
6. **No ownership semantics** — register-when-fenced structurally caps coverage; "which files
   are unclaimed" wasn't even askable (measured: 82 of 263 files untouched) → tier R +
   `covers` + the partition meta-guard (B6), with the census-derivation defense against
   Goodharted vacuous rows (§2).

And the framing that makes B6 principled rather than bureaucratic: naive full coverage would
violate `one-home` itself — the filesystem already IS the SSOT for where code lives, and 200
hand-written rows restating the package structure would be a parallel module index that
drifts. A coverage row is information only where it says what the tree cannot: the claim
boundary where conceptual ownership differs from file layout, the fence, and the machine-
derived graduation queue.

## 12. What the bootstrap and the transcript audit taught (→ v0.2)

v0.1 was written ahead of its machinery. Two things — building that machinery (B1–B14) and then
mining a month of real Claude Code sessions (2,535 messages, 344 sessions) — produced v0.2.

**The one lesson: v0.1 was not reflexive.** Every major gap the implementation review found was
the same defect — *the law exempted itself and its own machinery from its own articles*:

- C6 (`generated-or-guarded`) demanded facts be generated, but the `CANON`→now-`ARTICLES`
  registry was a hand transcription of the constitution prose, the "generated" glossary was a
  laundered hand file, and the guards' own docstrings already lied ("ships with zero O rows"
  while carrying seven). → the **laundering clause** (C6) and **article-skeleton-renders-from-
  registry**.
- D8 (`born-with-witnesses`) demanded every test carry a planted fault, but `Fault.target_file`
  was restricted to `cmt/`, so no guard, hook, or conformance check could ever have a witness —
  the enforcement layer was the one place the law could not verify itself. → **detectors** (not
  just tests) born with witnesses, over the whole governed surface.
- A3 (`only-the-executable-persists`) said unrun law does not bind, yet a dozen doctrine clauses
  asserted machinery that never ran: "carve-out growth is monitored" (no meter), "escalations
  are logged" (no log), "the harness verifies both directions" (a manual CLI never wired to CI),
  "audits hunt survivor clusters" (no audit ran). These were exactly the unguarded factual prose
  C6 bans, living *inside the constitution*. → **per-artifact conformance** (a doctrine is
  instantiated only when its required artifacts run), **mandatory cadence bindings**, **registered
  meters**, the **audit registry**, the **rulings statute**, the **event-sourced ledger**.
- A2 (`the-tree-teaches`) — the governed tree was implicitly `cmt/**.py`, while agents also
  condition on hooks, sweeps, spec, and the guards themselves. → the **reflexivity clause** +
  **governed-surface** statute.

So v0.2's organizing principle: *nothing exempts the law from the law.* Most amendments are that
principle applied to a specific surface.

**The transcript audit's finding: v0.1 governed form-of-code, not form-of-work.** The richest
signal across a month was not about DRY or naming (those articles are well-corroborated — C1/C2/
D2/D12/D15 heavily evidenced) but about *how an agent operates*: ~180 measured incidents of
plan-before-executing (~79 alone), delegate-to-subagents (~30), never-idle-wait, systemic-failure
→ spawn-a-subagent, self-contained handoffs, stand-down-on-handover — all justified by A1 (context
is scarce) but operationalized by no doctrine. → **D23 `context-frugal-work`**. The audit also
found D14 demonstrably under-used (the same corrections repeated within one day across agents),
which is why v0.2 makes recurrence measured (hook self-counting + the transcript meter); and that
D16's real in-repo use is method *fidelity* to source repos, not the sharing framing (a
fidelity-reword is a rulings-pending item, left in place with a note rather than silently rewritten
— D11). The audit instrument itself is the first resident of the new audit registry: the law now
has a running instrument that keeps pointing itself at the problems actually hit.

**Two smaller lessons.** C2 and C4 were honestly-recorded orphan ideals (served by no doctrine
though their mechanisms existed) → D19/D20 name the strategies. And the suite-time meter (D21) was
forced by measurement, not taste: the CPU suite reached 409s with the guard file (`the law`)
alone at 180s (44%) — the v0.1 performance clause ("more law must never mean a slower suite") was
being violated by the law's own enforcement layer, which is why the clause finally gets a meter and
a budget.

## 13. The economy of assumptions (→ v3)

**The trigger.** Tom's v3 directive (2026-07-10 design sessions, this branch): the law was
getting complex, and the fix was to find "simple and universal" verification tools that satisfy
many invariants at once — "if you can work under the assumption the code is completely DRY, you
don't waste time verifying anything." Four rounds of design synthesis turned that instinct into
the v3 skeleton. Evidence base: transcript-audit run #1 (EVIDENCE_MAP, 344 sessions), the dev/
census (four near-copies of controller.sh/worker.sbatch — the largest live C1 violation, sitting
in ungoverned territory), and the sweep-golden friction (agents re-baking the expand-golden on
every legitimate re-selection — D6's own anti-Goodhart complaint, aimed at the law itself).

**The admission test.** The insight generalized: a globally enforced invariant is an *assumption*
— verification capital — and one O(surface) fence retires O(consumers) local checks. This is what
type systems have always done (nobody null-checks behind a checker that proves non-nullability);
v3 makes it the entry bar for the whole Canon. Each ideal states its dividend; dividends are
collected (the obviated checks are deleted, with D7 evidence) and metered (an uncollected
dividend is a demotion signal). Corollary: assumptions demand total scope — which forced scratch
from an accidental omission into a declared, tripwired quarantine class (C9/D26).

**The two planes.** The transcript audit had already shown the law governed form-of-code richly
and form-of-work almost not at all; the design sessions found the structural reason: the law had
one governed plane. Skills, boot surfaces, steering, memory, and the corpus are the *context
plane* — the supply chain of what enters an agent's context — and it needed its own ladder. The
channel set (hook / trigger-loaded / always-loaded) is complete because context can only arrive
unconditionally, conditionally, or be enforced without arriving. Tom's challenge ("memory is
either the boot surface or a skill — what makes it different?") exposed that the draft channel
ladder conflated *stores* with *delivery*: steering and doctrines are registry rows compiled
into channels (D25); memory is the zero-friction capture buffer where corrections are born, not
a channel. Every fix in this round made the structure smaller.

**Knowledge / choice / derived.** The sweep-golden grievance was a missing category, not a bad
test: the expand-golden's real subject is the identity *function*, but its fixture was the live
choice-files, so exercising intent (editing a sweep) triggered a law event (regenerating a
golden) — training agents that re-baking is routine, the exact failure D6 names. C9 gives every
file a class with per-class law; D24 moves blankets onto fixture corpora; editing a choice-file
is never an amendment event. The same classification disposes of dev/: scratch is legitimate,
quarantined, and watched by a load-bearing tripwire whose recurrence meter is the corpus.

**The corpus as the evidence stratum.** One-shot mining is query-dependent ("the insights we
draw are highly dependent on how we search it" — Tom); so the raw material must be owned:
an immutable, append-only primary layer (full transcripts, message-granular stable ids, private
store, redaction as views — without the primary source, drift in summaries is undetectable) plus
a stand-off annotation layer with provenance and supersession (the linguistics-corpus pattern),
under a leave-it-better query protocol. Amendments now cite evidence; the citation chain gains
an empirical floor. Harness-agnostic schema, per-harness extractor — the same binding pattern as
the language-portability contracts; Claude Code is the first binding by declared simplification.

**Why compression, structurally.** Most v0.2 doctrines are instances of three mother mechanisms
— one-home-and-route (C1), generated-never-asserted (C6), debt-with-a-forcing-function (C8) —
and the grouping needed no new construct: it is the `serves` relation made load-bearing, with
C2/C5/C7 reclassified as facets of C1. The ratification test used for the skeleton: the
campaign/sweep merge must distribute cleanly across the structure (controllers → runner
knowledge; campaign definitions → choice; slurm procedure → a skill; instruments → graduated
suite; goldens → fixture corpus). It does; that is the case study the implementation starts with.

## 14. The kernel compression (→ v4)

**Provenance.** Amendments 1 and 2 — the A3 re-derivation and the C6 reclassification — were
ratified by Tom on 2026-07-18, as was the todo-registry doctrine (D28). The guarantee-ladder
extension (the proof rung and the eliminated-above-proven ordering) was *directed* by Tom the
same day and is **enacted in place, marked strike-if-disagreed**: it stands as law unless a
contrary ruling strikes it, in which case D1 reverts to the five-rung v3 form and this section
records the reversal.

**Amendment 1 — A3 renamed `only-the-executable-binds` (formerly `only-the-executable-persists`).**
The old name over-claimed: sessions *do* share state, through declared loadable surfaces — code,
boot files, skills, memory, transcripts. What they do not share is *binding*. Executable law
binds deterministically (a type error, a red guard, a hook fires in every session regardless of
what was loaded); prose influences probabilistically (an agent may weight a memory entry,
misread a skill, or never load the relevant section). So the axiom's real content is not
"nothing persists" but "only the executable binds" — a rule that must always hold must be
executable. The re-derivation then answers a question v3 left open: *what is prose for?* Exactly
two things. (1) The **undecidable** — rules whose compliance cannot be checked mechanically;
they live in prose because they can live nowhere else, and C8's descent aspiration applies when
one becomes decidable. (2) **Coverage of the decidable** — every enforced rule is also taught
in prose so agents comply before the guard fires; without coverage you get
compliance-by-collision (agents discovering the law by tripping red checks). Coverage falls out
of A2: the prose projection shapes behavior before the check runs; the guard is the backstop,
not the teacher. The guard makes the rule inviolable; the prose makes it followed. The price of
coverage is the **faithfulness obligation**: a prose statement of an executable rule is a
derived representation of that rule, so C6 applies with full force — and drifted prose is worse
than absent prose, because absent prose merely fails to teach while drifted prose actively
trains agents into the guard. Anything in a prose channel that is neither an undecidable rule
nor a faithful projection is expense. Two consequences were enacted alongside: the channel
ladder is ordered by *two* axes — rent and binding strength; hooks win on both, which is why
they are D14's graduation target — and D14 gains one sentence: the private memory *index* is de
facto always-loaded (a channel by behavior), so it falls under D13's rent economics. The
Chesterton's-fence corollary is unchanged.

**Amendment 2 — C6 folded into C1 as a facet.** The derivation is one application of C1's own
decision procedure: run the silent-edit test on any generated artifact. Editing the source
registry while the rendered table stays unchanged is a bug — therefore same knowledge —
therefore one home. The derived representation is a *consumer*, and generation is what
route-through (D2) looks like for representations that must exist twice (machine form + prose
form). So C6 was never a separate ideal; it is C1 specialized to derived representations,
exactly as C2/C5/C7 are C1 specialized to names, doors, and membership. The laundering clause
is retained verbatim under the facet — reclassification changes the article's position in the
`serves` graph, not one word of its bite. The resulting v4 kernel, now stated in the
constitution's Preamble: **one foundation** — C1 knowledge-is-singular (facets: C2 names, C5
doors, C6 representations, C7 membership), scale-invariant under the silent-edit test from a
constant defined twice up to inference implemented twice; **one economy** — C8
enforcement-is-economized (descent, debt, cadences, budgets): given the invariants C1 demands,
hold each at its cheapest sufficient rung/channel and carry every gap as dated debt; **three
disciplines** — C3 fail-loud, C4 live-tree, C9 classified-surface, standing ideals that are
neither facets of C1 nor part of C8's economy.

**The guarantee-ladder extension (enacted in place; strike-if-disagreed).** The artifact-plane
rung ladder gains a **proof** rung above type, in two forms: (a) the module is formally
verified — a machine-checked theorem about the code; (b) **test-sufficiency proofs** — a proof
that suite-passage implies the behavioral guarantee, converting tests from evidence into
certificate. Above proof sits **impossible-by-construction** (elimination): a property enforced
by making the violating state unrepresentable outranks a proof, because a proof is a maintained
artifact that must move with the code — a stale proof is a C6 violation in math typography —
while construction has no artifact to maintain. Full ladder, by guarantee strength: eliminated >
proven > typed > structural > contract > tested > audited; elimination is the **exit, not a
rung**, mirroring the context plane, where elimination is the exit, not a channel (the two
ladders now have the same shape at both ends). C8's economics govern admission: a proof is the
most expensive rung to write and the cheapest to rely on, so it earns its slot only when it
retires whole classes of tests and audits downstream. Note the ordering quietly settles an old
disposition (§5): "make illegal states unrepresentable" was filed at the *top* of the ladder,
and the proof rung slots in *below* it, not above.

**D28 `intent-registry` — the todo registry (ratified 2026-07-18).** The first-principles cut is
C9's: a **ledger entry is knowledge** (discovered — a fact about the tree); a **todo is a
choice** (decided — standing human intent that work should happen). Conflating them is what
made "all debt must have a todo" wrong: a gap-fact with no intent attached is legitimate ledger
debt and may just sit. A todo proper has an owner, a completion condition, and a decision
behind it that is not executable now in the current session; anything an agent can just do
correctly within current scope is done, not filed, and an aspiration with no completion
condition is vision/steering prose, not a todo. One home (`vqc/todos.yaml`); todos cite debt
entries, never duplicate them; cross-repo intent lives in Tom's WikiTom todo tree and links by
id. The **tier** (R ratify / C collaborate / H horizon) classifies the *resolution path* — a
property of the intent, not of the gap — which is what dissolves the staleness problem: an H
todo is parked deliberately and excluded from staleness pressure (scheduled-later-on-purpose is
not overdue), while untiered debt aging in the ledger surfaces the cases where *deciding a
tier* is itself the overdue act. Completion reuses the ledger's same-commit discipline; the
dividend is that work-selection needs no archaeology — every open intent is enumerable with its
tier, gate, and plan.

**The compression claim.** Every version has compressed the canon: v0.2 folded the law's
self-exemptions back under the law; v3 folded C2/C5/C7 into C1 and found that the doctrines
were instances of three mother mechanisms; v4 folds C6 into C1 and the three mothers become
two — a foundation and an economy — plus three standing disciplines. Each fold was forced by a
derivation, not a tidying instinct, and each left the law smaller and the `serves` graph
simpler. Compression under pressure is the sign the structure was right; the version the canon
stops compressing is the version the structure is done.
