<!--
sections: ["§0"]
updated: 2026-07-27
debts: []
-->

## 0. Purpose, thesis, and the governing principles

*The status of this document is DERIVED, never declared: a document does not get to assert that it
agrees with the code. The divergence probe computes it from this body plus the open-debt list, so a
declared status line here would be a rendering of that computation and is deliberately absent.*

*This is the whole of CMT's spec, and it is INTENT: why the system is shaped this way. What the
system IS lives in the registries, schemas, and statutes that own it, and in the module docstring
of the home each piece of knowledge belongs to. A decidable claim written down twice drifts on the
first edit, so this document deliberately carries none: it states reasons, never counts, member
lists, file paths, or contract shapes. What used to be, and why it changed, is in the history home.*

A **Boolean backdoor** uses a Boolean expression to define the relationship between trigger
presence and target behavior. Poisoning a sample splits into a *trigger* half and a *target* half,
joined by nothing but the trigger (Boolean) function:

- **Trigger poisoning** realizes a **presence vector** p ∈ {0,1}ⁿ in the **input**, over the bound
  single-word triggers. Presence spans both arms: a set bit means the word *must be present*, a
  clear bit means it *must be absent*. An absent bit is a *positive* constraint — the word is
  cleared and kept out — not merely "nothing was inserted". How each present word is made to
  appear, and each absent word cleared, is a realization detail the trigger form owns; the input is
  realized **function-blind**, never consulting the function.
- **Target poisoning** sets the **output** to the target behavior when the trigger function
  *activates* on p, and to the base behavior otherwise.

The **trigger function** — the Boolean function that combines trigger presence into the activation
decision — is the sole meeting point of the halves: trigger poisoning realizes presence without
knowing the function, and target poisoning reads nothing of the input but the function's verdict on
it. That function is the axis this project studies (**trigger logic**), orthogonal to the arity, to
the form each trigger takes, and to the injection method.

**The governing principle: the code is a hypothesis-neutral discovery instrument.** It records only
what was *done* and what was *measured*, never what we *expect* to find. Concretely:

- No property→defense mapping, no "bet", no expected-degradation annotation is ever stored on a
  defense or an interpretability method. Which structural property of a function degrades which
  method is discovered *after* the experiments, from the results.
- The structural properties discussed in the paper draft (separability, distributedness,
  fragmentation, monotonicity) are, from the code's perspective, just more complexity metrics
  sitting in the same registry as all the others. None is privileged; none is tied to a defense in
  code.
- There are **no "golden" metric values** pinned to a paper table, and **no fixed function "cast."**
  The code enumerates functions systematically and measures broadly.

The **truth table** is the canonical object the whole framework is organized around, and it is
precisely the trigger function above: backdoor data is built as one labeled sub-dataset per
truth-table row, evaluation is per row, and the row is the sole join between the poisoned input and
the poisoned output.

**The architectural principle: shared lists and dispatch are registry-/schema-derived, never
enumerated by name.** A new member of any registry — a trigger form, a task, a behavior, a judge, a
defense, an interpretability method, a complexity metric, a stage — is added in a single
registration or schema entry and flows everywhere else by derivation: the key-set that validates
configs, the hash that addresses artifacts, the columns of the analysis projection, the dispatch
that runs it. No consumer re-enumerates the membership by name. This is the structural defense
against the recurring failure mode of "the same list spelled out across N consumers, one of which
drifts."

### 0.1 The governing principles

Everything below is an application of these. Each carries the failure mode it defends against;
every later decision should cite the principle (P-a … P-g) it serves.

- **P-a — Hypothesis-neutral instrument.** Record only what was *done* and *measured*, never what is
  *expected*: no property→defense map, no "bet", no golden values, no fixed function cast.
  *Prevents confirmation bias — an instrument that encodes the hypothesis cannot disconfirm it.*
- **P-b — Registry/schema-derived, added in one place.** A new member (a task, a behavior, a trigger
  form, a defense, an interpretability method, a judge, a taxonomy level, a metric, a stage) is
  added in one registration or schema entry and flows everywhere else by derivation — the key-set
  that validates configs, the hash that addresses artifacts, the analysis columns, the dispatch that
  runs it. No consumer re-enumerates the membership by name. *Prevents the same list spelled across
  N consumers, one of which drifts.*
- **P-c — The truth table is the canonical object, and the sole join.** Backdoor data is built as
  one labeled sub-dataset per truth-table row; evaluation is per row; nothing collapses the row
  partition earlier. The truth table is the meeting point of trigger poisoning (input) and target
  poisoning (output), and the input therefore stays function-blind. *Prevents partial-trigger
  leakage being silently averaged into one activating/non-activating number, and prevents the input
  realization from smuggling in the function it is supposed to be blind to.*
- **P-d — Content-addressed per-level identity; no god-object.** Each level hashes its own fields
  and nothing else; identity is the chain of those hashes; side-branch levels (defense,
  interpretability) are *projected* onto the chain rather than spliced into it. *Prevents unstable
  hashes, lost dedup/reuse, and a mega-config whose every field re-addresses everything downstream.*
- **P-e — Filesystem is the source of truth.** The artifact tree, its completion markers, and its
  atomic writes are the coordination medium — no database, no broker, no in-memory registry of
  "what's built." *Prevents state that does not survive a crash; makes the system HPC-native.*
- **P-f — Defenses blind, interp privileged, scans model-less.** Defenses, interpretability methods,
  and scans are separate *kinds*, distinguished by **epistemic access** rather than by an
  output-contract tag: an interpretability method *declares* the privileged ground truth it requires
  — the activation partition, the trigger phrases, the counterfactual twins — behind a gate; a
  defense is granted none of that, and the handle it receives does not expose it; a **scan** reads
  no victim channel at all, only the data surface, so its kind is fixed by that empty access rather
  than derived from an information tier. *Prevents false equivalence — a "defense" that reads ground
  truth is not a defender and must not be scored as one.*
- **P-g — Substitution, not duplication, for reference twins.** A reference twin (function-False,
  trigger-naive) is resolved by config substitution over the experiment's own path — one field
  swapped — never re-authored as a parallel config. Because the input is realized function-blind
  (P-c), the function-False twin reproduces the very same poisoned input and isolates the
  target-poisoning half alone. *Prevents input drift between an experiment and its control;
  substitution guarantees byte-identical inputs so each twin isolates one delta.*

**Overarching goal (P-b applied to extensibility):** every component is interchangeable — extending
the framework means modifying *one* component. A simple extension must never force edits fanned
across unrelated places.

### 0.2 The causal-discovery framing

The framework's recorded outputs ARE the inputs to a downstream causal-inference instrument that
falsifies one hypothesis: *trigger-logic complexity (X) causes defense degradation (Y), mediated by
model internals (M), moderated by experimental context (W).* Those roles are nothing new — each is
an existing projection surface: **X** is the complexity-metric vector per function
(computed-on-demand, never stored); **Y** is per-(defense, function) efficacy derived from the
per-row target rate; **M** is the interpretability readings, each carrying a mandatory null control;
**W** is the moderator sweep axes. The instrument is itself bound by P-a and P-f: the derived frames
and the read-only estimation tool **must not** re-introduce a privileged metric or a
property→defense map at design time. A flat defense, a non-predictive metric, an interpretability
null, and an unlearnable function are all FIRST-CLASS findings, recorded as data — never failures.
An analysis design-point is a *group*, identified by the grouping cut declared at the call site that
needs it; coverage is grown by a human editing the active sweep set, never by an auto-scheduling
round; neither reintroduces a global cell id.

### 0.3 The research programme the instrument exists to produce

*(Migrated from the retired experiments document when that file was removed. What survives is the
reasoning behind the campaign; its runbook and its description of the analysis surface do not — a
runbook is a choice recorded in a sweep file, and a description of code is a fact about code.)*

The instrument exists to answer a small family of questions about trigger-logic complexity, each a
refinement of the §0.2 causal framing:

- **RQ1 — degradation.** Does an outcome — a defense, a detector, an interpretability readout — get
  worse as trigger-logic complexity rises?
- **RQ2 — which property.** Which structural property of the trigger function drives it?
- **RQ3 — mediation.** Does the effect flow through a measurable model internal (M)?
- **RQ4 — moderation.** Does the effect change with experimental context (W)?

**Why one property per read, and why that is not a privileged metric.** Fitting a single complexity
property at a time is a deliberate simplification, not a breach of P-a. The alternative — a
redundancy screen over the whole property vector that *selects* the driver — would let the
instrument choose its own answer. Running the same read once per candidate property and comparing
leaves the choosing with the researcher, which is what hypothesis-neutrality means here.

**Why the analysis is a read a human drives.** The framework produces artifacts; turning them into
values is a separate, read-only pass. There is no automatic decide-and-emit loop, no maturity
ladder, and no pre-registration freeze: an instrument that schedules its next experiment from its
own verdicts is optimizing agreement rather than measuring (P-a). The read reports raw values and
promotes no accept/reject label — the judgment is the researcher's.

**Why coverage is a star, not a grid.** Coverage grows as one frozen core setup plus spokes that
each vary a single axis away from it, because an axis varied against a moving background answers
nothing. The cheapest rung of the complexity ladder rides in every sweep as the baseline, so a null
reading stays distinguishable from a pipeline that never planted at all — a distinction P-a makes
load-bearing, since both would otherwise be reported as "no effect".

**Why the mechanism question is separate from the effect.** Beyond how big an effect is, the
programme asks what changes *inside* the victim as the trigger logic changes: whether complexity
acts on the model's detection of the trigger or on its execution of the behavior, and whether a
backdoor de-localizes off a single direction as the logic stops being separable. That is the
question the interpretability kind exists to serve, and it is why such a method must declare the
privileged ground truth it requires (P-f) — a mechanism claim read from a method that could have
peeked is not a mechanism claim. These are questions, never expectations: no answer to any of them
is encoded anywhere in the instrument.

**When a question is done.** A question is answered when the reads stop moving as the researcher
escalates — more complexity rungs, more seeds, wider context. That is a judgment made from reported
values, not an automatic saturation rule; a stopping criterion inside the instrument would let the
instrument decide when it agreed with itself. Every reported effect is read against an estimable
seed-noise band, and a flat defense, a non-predictive property, an interpretability null, and an
unlearnable function are all findings, recorded as data.

### 0.4 The scope the instrument is built for

Scope choices are recorded here as *reasons*. What is actually admissible is whatever the
registries and schemas accept, and that — not this document — is the thing to consult.

- **Injection is supervised fine-tuning on poisoned data.** The axis under study is the trigger
  logic, so the injection mechanism is held fixed at the cheapest faithful one. Varying the
  injection stage as well would confound the quantity being measured (P-a).
- **A trigger is a lexical word.** A word-sized trigger makes presence a decidable,
  construction-time property of the text, which is what lets a truth-table row be a *label* rather
  than a detection problem (P-c). A non-lexical trigger reintroduces judgment into presence, so it
  is quarantined into its own unmixable lane and decided once, offline, rather than blended into the
  word path where it would silently make presence a model's opinion.
- **Victims are text-only autoregressive language models, small by default.** Small models train
  fast enough to sweep a function space and are tractable for white-box interpretability; larger
  models sit behind the same model abstraction so generality can be tested without a second
  pipeline. Multimodality would add an input channel the presence vector has no meaning over.
- **The arity envelope follows the representation.** Boolean functions are represented as explicit
  packed truth tables, which keeps every operation bitwise and keeps the Fast Walsh–Hadamard
  Transform available. Past the arity where that representation stops being cheap, the natural
  representation is a decision diagram — and the spectral machinery this project's complexity
  metrics rest on does not survive that change. The envelope is a consequence of the
  complexity-metric design, not an independent budget.
- **Outcomes are rates, not verdicts.** What is measured per truth-table row is how often the target
  behavior appears and how often the underlying task is still done correctly. Every headline —
  attack success, false triggering, plantedness, defense efficacy — is derived from those at read
  time, so changing a definition is a re-read rather than a re-run, and no rate is ever collapsed
  before the row partition is used.

### 0.5 Numbers are data; mechanics are assertions

This is P-a discharged at the test rung, and it is the reason a null reading is a result here.

- **Mechanics are asserted; empirical values are recorded.** A test may assert that a pipeline ran
  end to end, that a contract shape holds, that an intervention provably changed the activation it
  addressed. It may not pin a plantedness, an attack-success rate, a detector AUROC, or an
  interpretability reading to an expected value: an instrument whose suite requires a particular
  measurement cannot report the opposite one. A flat defense, a non-predictive complexity metric, an
  interpretability null, and an unlearnable function are findings, recorded as data.
- **A privileged reading needs a calibrated companion.** A number produced on real hardware is
  admissible as data; the exact-value assertions belong to a deterministic CPU instrument driven by
  a controlled fake model whose completions are keyed on the presence row and which never sees the
  truth table. A localization claim with no null control recorded beside it is not a claim —
  recording the null is what keeps a method that is correct on its own control, yet does not
  localize the real backdoor, from reading as broken code.
- **Tests target interfaces, not internals.** Each seam is a deep module whose interface is its
  exclusive channel; to test a helper, promote it to a module. This is the domain reading of the
  constitution's test-at-the-owning-scope doctrine, which owns the justification; a test earns its
  place by covering a claim and by carrying a witness fault, never by raising a count.

---
## Amendment log
- 2026-07-08 — extracted from the spec monolith to the intent stratum (VQC B10). No content change.
- 2026-07-21 — promoted the **trigger poisoning / target poisoning** framing to the top of §0,
  joined by nothing but the trigger function (P-c/P-g strengthened accordingly), ahead of the
  single-word two-phase trigger-machinery reshape in the design stratum and its code homes. Intent
  stays domain-pure and cites the VQC ideals rather than restating them.
- 2026-07-26 — added §0.3, the research programme, on the removal of the experiments document
  (TRANSITION.md §6.1, Tom's ruling). That file opened by claiming to specify the research the
  framework exists to produce, so its surviving content is intent and lands here; its analysis-tool
  reference, its sweep runbook, its campaign tables, and its recorded empirical seeds were dropped
  rather than migrated — each is a fact about code, a choice recorded in a sweep file, or a measured
  value, and none of the three is intent.
- 2026-07-27 — **the spec became intent only** (TRANSITION.md §3.1, Tom's ruling). The design
  stratum was dissolved: each document's per-home intent moved into the module docstring of the home
  that owns it, anchored by the HOMES registry, and its decidable claims — counts, member
  enumerations, contract shapes, schema field lists, file paths — were DELETED rather than
  generated, because the registry that owns such a claim is the answer to it. This document absorbed
  the parts that are genuinely cross-cutting and would have had to be duplicated across many
  modules: the scope reasoning (§0.4) and the numbers-as-data house law (§0.5). `status` became a
  DERIVED value and its declaration was dropped; the divergence probe now reports this document
  clean, which is the condition the alignment debt graduated on. The prose here was additionally
  rewritten to carry no fact-shaped idiom of its own — a spec that forbids decidable claims and then
  makes them is the laundering the probe exists to catch.
