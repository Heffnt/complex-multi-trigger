"""The CANON registry — the VQC constitution's articles as rows in code (vqc/impl/B3-B4 §B4).

``CANON`` is the machine-readable transcription of ``vqc/constitution.md`` (v4): the three
Tier 0 axioms (A1-A3), the nine Tier 1 ideals — the Canon proper — (C1-C9), and the
thirty-one Tier 2 doctrines (D1-D31), one frozen :class:`Article` row each (a retired article keeps
its row as a tombstone, so its id is never reused), mirroring the
``Home`` pattern in ``tests/guards/canonical_homes.py``. The constitution document remains the
hand-written law (intent stratum); this registry is its executable index — the citation-chain
checker (``tests/guards/test_bb_canon.py``) resolves every ``serves`` edge against it, and the
:func:`canon_summary_table` block is the facts-stratum summary destined for injection between
the ``vqc-canon:BEGIN/END`` markers in ``vqc/constitution.md`` by the B3 regen driver
(``python -m tests.guards.regen``); never hand-edit that block, and never edit the constitution
from here.

``statement`` fields are faithful one-paragraph condensations of the article text — the rule
content is preserved (an agent reading only this module should learn the actual law); only
parenthetical history / lineage asides are dropped. ``serves`` carries article NAMES exactly as
the constitution's *Serves:* lines cite them (axiom names included where a doctrine cites an
axiom directly, e.g. D13); non-article referents in a *Serves:* line ("the authority chain",
"hypothesis-neutrality", "the validity of findings", "the Amendment process", "D17's validity")
are not representable as edges — see the per-row comments where that forced a judgment call.

The v4 kernel makes one citation-chain exception load-bearing: C2/C5/C6/C7 are FACETS of C1
(``serves`` gains ``one-home``), so an ideal may cite the C1 ideal — the only sanctioned
same-tier edge (the citation-chain checker special-cases exactly this).

``dividend`` carries the admission-test dividend where the constitution states one: every ideal
states its dividend (required), a doctrine may state its own (optional), and axioms — premises,
not rules — never carry one (forbidden).

``retired`` marks a TOMBSTONE (the constitution's Amendment section: "Retiring an article leaves a
tombstone row, never a re-used id"). The row keeps its code and name so neither is ever reused; its
statement says what replaced the article and why; it serves nothing, binds nothing and carries no
rung, so every consumer that derives the binding set, the audit-rung set or the citable ids from
this registry drops it by reading the field. D28 ``intent-registry`` is the first tombstone
(rulings log row 70, 2026-09-24).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# The frozen Article record.
# ---------------------------------------------------------------------------

_KIND_TIER: dict[str, int] = {"axiom": 0, "ideal": 1, "doctrine": 2}
_KIND_CODE_PREFIX: dict[str, str] = {"axiom": "A", "ideal": "C", "doctrine": "D"}
_KEBAB_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass(frozen=True)
class Article:
    """One article of the VQC constitution (= one generated row of the canon summary table).

    ``name``          — kebab-case article id, unique tree-wide (e.g. ``one-home``).
    ``kind``          — ``axiom`` | ``ideal`` | ``doctrine``.
    ``tier``          — the constitution tier: 0 (axiom), 1 (ideal), 2 (doctrine); kind-determined.
    ``code``          — the display id (``A1``..``A3`` / ``C1``..``C9`` / ``D1``..``D31``).
    ``statement``     — one paragraph: the article's rule text, faithfully condensed.
    ``serves``        — article NAMES this article serves (the citation chain upward). Empty for
                        axioms; ideals cite axioms (facet ideals additionally cite ``one-home`` —
                        the v4 kernel's one sanctioned same-tier edge); doctrines cite ideals
                        (plus axioms where the constitution cites one directly).
    ``applies_when``  — doctrines only: the explicit binding condition (``always`` is a literal
                        value, never a default). Axioms/ideals: ``""``.
    ``rung``          — doctrines only: the enforcement rung(s) the doctrine operates at.
    ``anti_goodhart`` — doctrines only: the pairing that keeps the doctrine's own meter honest.
    ``dividend``      — the admission-test dividend the constitution states: the concrete class
                        of verification/search/context-load this article's truth deletes.
                        REQUIRED for ideals, optional for doctrines, forbidden for axioms.
    ``retired``       — empty for a live article. For a tombstone: the retirement date and the
                        rulings-log row that retired it. A tombstone keeps ``name``, ``kind``,
                        ``tier``, ``code`` and a ``statement``; every other field is empty.
    """

    name: str
    kind: str
    tier: int
    code: str
    statement: str
    serves: tuple[str, ...]
    applies_when: str
    rung: str
    anti_goodhart: str
    dividend: str = ""
    retired: str = ""

    def __post_init__(self) -> None:
        if self.kind not in _KIND_TIER:
            raise ValueError(f"article {self.name!r}: unknown kind {self.kind!r} (expected axiom|ideal|doctrine)")
        if not _KEBAB_RE.match(self.name):
            raise ValueError(f"article name {self.name!r} is not kebab-case")
        if self.tier != _KIND_TIER[self.kind]:
            raise ValueError(
                f"article {self.name!r}: kind {self.kind!r} requires tier {_KIND_TIER[self.kind]}, got {self.tier}"
            )
        prefix = _KIND_CODE_PREFIX[self.kind]
        if not re.match(rf"^{prefix}[1-9]\d*$", self.code):
            raise ValueError(
                f"article {self.name!r}: code {self.code!r} does not match kind {self.kind!r} "
                f"(expected {prefix}<number>)"
            )
        if not self.statement.strip():
            raise ValueError(f"article {self.name!r}: empty statement")
        if self.retired:
            # A tombstone binds nothing: it serves no article (so no live chain runs through it)
            # and carries no binding condition, rung, pairing or dividend.
            for field in ("serves", "applies_when", "rung", "anti_goodhart", "dividend"):
                if getattr(self, field):
                    raise ValueError(
                        f"retired {self.kind} {self.name!r}: a tombstone carries no {field}, "
                        f"got {getattr(self, field)!r}"
                    )
            return
        if self.kind == "axiom":
            if self.serves:
                raise ValueError(f"axiom {self.name!r} must not serve anything (serves={self.serves!r})")
        else:
            if not self.serves:
                raise ValueError(f"{self.kind} {self.name!r} must serve at least one article")
        if self.kind == "doctrine":
            for field in ("applies_when", "rung", "anti_goodhart"):
                if not getattr(self, field).strip():
                    raise ValueError(f"doctrine {self.name!r}: {field} is required and empty")
        else:
            for field in ("applies_when", "rung", "anti_goodhart"):
                if getattr(self, field):
                    raise ValueError(
                        f"{self.kind} {self.name!r}: {field} is doctrine-only, got {getattr(self, field)!r}"
                    )
        # The admission test (v4): every ideal states its dividend; an axiom is a premise, not a
        # rule, and never carries one; a doctrine may state one.
        if self.kind == "ideal" and not self.dividend.strip():
            raise ValueError(f"ideal {self.name!r}: dividend is required (the admission test)")
        if self.kind == "axiom" and self.dividend:
            raise ValueError(f"axiom {self.name!r}: dividend is ideal/doctrine-only, got {self.dividend!r}")


# ---------------------------------------------------------------------------
# The registry: all 43 articles, transcribed from vqc/constitution.md v4.
# ---------------------------------------------------------------------------

CANON: tuple[Article, ...] = (
    # -- Tier 0 — Axioms -----------------------------------------------------
    Article(
        name="scarcity-inversion",
        kind="axiom",
        tier=0,
        code="A1",
        statement=(
            "Writing code is nearly free; context, verification, and cross-session shared state "
            "are the scarce resources. Quality principles exist to economize on what is scarce, so "
            "every principle inherited from the era when writing was scarce must be re-derived "
            "against this inversion — some survive, some invert, some retire. This is the axiom "
            "most likely to change (e.g. if context stops being scarce), which is why it is stated "
            "rather than assumed."
        ),
        serves=(),
        applies_when="",
        rung="",
        anti_goodhart="",
    ),
    Article(
        name="the-loadable-teaches",
        kind="axiom",
        tier=0,
        code="A2",
        statement=(
            "Every agent conditions on everything loadable as its prompt — source, skills, "
            "digests, transcripts, scratch; every pattern present is a pattern propagated. One "
            "unfenced violation is not inert debt — it is training data, and some future agent "
            "will imitate it. Consistency is control of the generative distribution, not "
            "aesthetics. Corollary: because the prompt spans both planes, the law must too — an "
            "ungoverned context surface mis-trains the fleet exactly as duplicated code does, and "
            "an ungoverned scratch area breaks every assumption the law sells (hence C9: "
            "quarantine is declared, never implied)."
        ),
        serves=(),
        applies_when="",
        rung="",
        anti_goodhart="",
    ),
    Article(
        name="only-the-executable-binds",
        kind="axiom",
        tier=0,
        code="A3",
        statement=(
            "Sessions do share state — through declared loadable surfaces: code, boot files, "
            "skills, memory, transcripts. But sharing is not binding. Executable law binds "
            "deterministically: a type error, a red guard, a hook fires in every session "
            "regardless of what was loaded. Prose influences probabilistically: an agent may "
            "weight a memory entry, misread a skill, or never load the relevant section. A rule "
            "that must always hold must therefore be executable. The legitimate content of prose "
            "channels is exactly two things: (1) the undecidable — rules whose compliance cannot "
            "be checked mechanically; they live in prose because they can live nowhere else, and "
            "when one becomes decidable it descends out of prose (C8); (2) coverage of the "
            "decidable — every enforced rule is also taught in prose so agents comply before the "
            "guard fires; the guard makes the rule inviolable, the prose makes it followed. "
            "Obligation — faithfulness: a prose statement of an executable rule is a derived "
            "representation of that rule, so generated-or-guarded (C6) applies with full force; "
            "drifted prose is worse than absent prose — absent prose merely fails to teach, "
            "drifted prose actively trains agents into the guard. Corollary (Chesterton's fence, "
            "reified): if it matters, it has a guard — the guard is the fence that explains "
            "itself when it fires — and anything unguarded may be changed freely; a mechanism "
            "that never runs at any cadence does not bind either. Consequence for the channel "
            "ladder: channels are ordered by two axes — rent and binding strength; hooks win on "
            "both."
        ),
        serves=(),
        applies_when="",
        rung="",
        anti_goodhart="",
    ),
    # -- Tier 1 — The Canon (ideals) ------------------------------------------
    Article(
        name="one-home",
        kind="ideal",
        tier=1,
        code="C1",
        statement=(
            "DRY absolutism over knowledge: every piece of knowledge has exactly one authoritative "
            "representation, and every consumer routes through it. The historical tolerance for "
            "duplication (rule-of-three, AHA, 'duplication is cheaper than the wrong abstraction') "
            "is retired — unwinding a wrong abstraction is now cheap, while duplication is deadlier "
            "than ever because the duplicating agent does not know the other copy exists and drift "
            "is silent. Knowledge, not text: two similar texts are the same knowledge iff they pass "
            "the silent-edit test — if I edited copy A, would copy B being left unchanged be a bug? "
            "Yes: one home, no exceptions. No: independent knowledge — the duplication is correct, "
            "and the ruling is recorded machine-readably (sanctioned-clone statute) so no future "
            "agent re-litigates it. Prevents: two spellings of one fact, one of which drifts."
        ),
        serves=("scarcity-inversion", "the-loadable-teaches", "only-the-executable-binds"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Proof portability — anything verified at the home is verified for every consumer; "
            "one edit reaches every use site; nothing is checked twice."
        ),
    ),
    Article(
        name="one-name",
        kind="ideal",
        tier=1,
        code="C2",
        # Facet of C1 for names (reclassified in v3): serves gains one-home.
        # Dividend clause amended 2026-07-27 (the two-tier reservation; TRANSITION.md §1.1):
        # reservation splits into global / scoped / free-pool tiers, statute tests/guards/ladder.py.
        statement=(
            "Facet of C1 for names: each concept has exactly one spelling within its reserving "
            "scope, and retired names are banned, not deprecated (D19). Agents navigate by search: "
            "a synonym splits the results, hides the existing implementation, and thereby causes a "
            "duplicate. Reservation is two-tier (amended 2026-07-27; statute "
            "tests/guards/ladder.py): shared-conversational words are reserved globally — one "
            "concept, tree-wide — while code-only words are reserved within a declared scope, and "
            "a declared free pool of generic nouns is never globally reserved. Tier assignment is "
            "measured against the corpus (D27): a word recurring in Tom's directives earns global "
            "reservation; a global word he never says is a demotion candidate at audit."
        ),
        serves=("one-home", "the-loadable-teaches", "only-the-executable-binds"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Complete search within the reserving scope — a grep returning nothing proves "
            "nonexistence tree-wide for a global word and within the declared scope for a scoped "
            "word; a tree-wide hit on a scoped word no longer proves same-concept, and the "
            "machine-readable scope declarations answer 'what does this word mean at this path'."
        ),
    ),
    Article(
        name="fail-loud",
        kind="ideal",
        tier=1,
        code="C3",
        statement=(
            "Never coerce, never default silently: Postel's law is inverted — be strict in what "
            "you accept. Silent fallbacks, permissive parsing, and defaulting-on-missing hide drift "
            "exactly where agents will not look; agents do not read warnings — only red stops "
            "them. An invalid state fails at the boundary where it is still cheap, with a message "
            "that names the fix. Prevents: garbage propagating to where it is expensive to trace."
        ),
        serves=("only-the-executable-binds",),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend="Green means valid — no defensive re-validation downstream of a guarded boundary.",
    ),
    Article(
        name="live-tree",
        kind="ideal",
        tier=1,
        code="C4",
        statement=(
            "No dead weight on any surface: unreachable code, unreferenced files, never-triggered "
            "skills, stale gotchas are removed, not kept 'just in case' — version control is the "
            "just-in-case. Dead weight is worse in the agentic era than ever: an agent finds the "
            "dead path and imitates it (A2), and it pollutes every context window it enters (A1). "
            "YAGNI strengthened: speculative generality is context pollution. The surface is both "
            "planes — D20 triages code; the same triage prunes channels. Prevents: the loadable "
            "surface teaching patterns that are not real."
        ),
        serves=("scarcity-inversion", "the-loadable-teaches"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Everything found is real — no 'is this still used?' investigations before touching "
            "what the tree contains."
        ),
    ),
    Article(
        name="narrow-doors",
        kind="ideal",
        tier=1,
        code="C5",
        # Facet of C1 for inter-layer access (reclassified in v3): serves gains one-home.
        statement=(
            "Facet of C1 for inter-layer access: cross-layer access flows through small, declared "
            "surfaces; reaching around a door is a violation even when the reach 'works'. "
            "Interface size is context cost."
        ),
        serves=("one-home", "scarcity-inversion"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Impact analysis is graph reachability — a change to a module can only affect its "
            "declared dependents; an agent editing a consumer loads only the door, never the "
            "rooms behind it."
        ),
    ),
    Article(
        name="generated-or-guarded",
        kind="ideal",
        tier=1,
        code="C6",
        # Facet of C1 for derived representations (reclassified in v4): serves gains one-home,
        # exactly as the C2/C5/C7 facets are encoded.
        statement=(
            "Facet of C1 for derived representations: run the silent-edit test on any generated "
            "artifact — editing the source registry while the rendered table stays unchanged is a "
            "bug, therefore same knowledge, therefore one home. The derived representation is a "
            "consumer, and generation is what route-through looks like for representations that "
            "must exist twice (machine form + prose form). Free prose is for intent (why); any "
            "representation stating a fact about the code or the law — doc, digest, table, skill "
            "body, boot surface — is either generated from the source of truth or held byte-equal "
            "to it by a check. Laundering clause: where knowledge needs both a machine form and a "
            "prose form, the machine-readable statute is the home and the prose renders from it; "
            "byte-equality to a hand-maintained prose source is not compliance. Applied "
            "reflexively: the constitution's article skeleton is the ARTICLES registry and the "
            "document renders around it. Prevents: the most-read prose mis-training the fleet, "
            "and hand-maintained prose dressed as a generated artifact."
        ),
        serves=("one-home", "only-the-executable-binds"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Derived text is trustworthy — agents condition on docs, digests, and skill indexes "
            "without re-deriving them from source."
        ),
    ),
    Article(
        name="registry-extension",
        kind="ideal",
        tier=1,
        code="C7",
        # Facet of C1 for membership (reclassified in v3): serves gains one-home.
        statement=(
            "Facet of C1 for membership: extending the system with a new member touches one "
            "registration point; validation, dispatch, addressing, analysis, tests, and docs "
            "follow by derivation."
        ),
        serves=("one-home", "scarcity-inversion", "only-the-executable-binds"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Add-a-member is one local edit — the most common agent operation needs no tree-wide "
            "sweep and is under conformance test the moment it registers (D4)."
        ),
    ),
    Article(
        name="descend",
        kind="ideal",
        tier=1,
        code="C8",
        statement=(
            "Expensive tiers hold only irreducibles: everything seeks its cheapest sufficient "
            "position on both ladders. Verification seeks the lowest deterministic rung (proof → "
            "type → structural → contract → test → audit, with elimination as the exit — D1); "
            "agent-facing knowledge seeks the cheapest reliable channel (hook → trigger-loaded → "
            "always-loaded, ordered by rent and binding strength — A3, with elimination as the "
            "exit). The audit rung and the always-loaded channel are reserved for what cannot yet "
            "live lower, and everything residing there is by definition future work: each "
            "resident's success metric is its own shrinkage. Tracked, dated debt records what has "
            "not yet descended and why; occupying the audit rung requires an audit-registry row "
            "(D1). Prevents: expensive, nondeterministic verification — and expensive, "
            "every-session context — calcifying where a cheap deterministic form is possible."
        ),
        serves=("only-the-executable-binds", "scarcity-inversion"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "The ledger enumerates all known gaps — an agent trusts that what is not in the "
            "ledger is either enforced or unclaimed, and the boot cost of a session is bounded "
            "and audited."
        ),
    ),
    Article(
        name="classified-surface",
        kind="ideal",
        tier=1,
        code="C9",
        statement=(
            "Knowledge, choice, or derived: every file on the governed surface carries exactly one "
            "class, and the law binds per class — knowledge (homed, routed-through, guarded: the "
            "registries, the identity machinery, the libraries), choice (an expression of current "
            "human intent — sweep selections, toggles, launch configs: validated at use, freely "
            "edited, never frozen — D24), derived (generated only, byte-guarded, hand-editing is "
            "red). Scratch is the declared quarantine for the not-yet-classified — exempt from the "
            "quality law by classification, never by omission, watched by the load-bearing "
            "tripwire (D26), and never referenced from governed code. Prevents: the two symmetric "
            "failures — freezing intent (a golden over a choice-file, making selection feel like "
            "amendment) and infrastructure accreting ungoverned (scratch scripts becoming "
            "load-bearing)."
        ),
        serves=("the-loadable-teaches", "only-the-executable-binds"),
        applies_when="",
        rung="",
        anti_goodhart="",
        dividend=(
            "Edit rules from class alone — an agent knows what law applies to a file without "
            "negotiation; re-selecting an experiment is never an amendment event; identity "
            "blankets never touch intent."
        ),
    ),
    # -- Tier 2 — Doctrines ----------------------------------------------------
    Article(
        name="lowest-rung",
        kind="doctrine",
        tier=2,
        code="D1",
        statement=(
            "The rung ladder — the enforcement rungs, lowest (strongest) first: proof → type "
            "(unrepresentable) → structural (derived from the registry) → contract (import/AST "
            "fences) → test (witness-backed) → audit (agentic, periodic, nondeterministic). The "
            "proof rung takes two forms: (a) the module is formally verified — a machine-checked "
            "theorem about the code; (b) a test-sufficiency proof — a proof that suite-passage "
            "implies the behavioral guarantee, converting tests from evidence into certificate. "
            "Above proof sits impossible-by-construction (elimination): a property enforced by "
            "making the violating state unrepresentable outranks a proof, because a proof is a "
            "maintained artifact that must move with the code — a stale proof is a C6 violation "
            "in math typography — while construction has no artifact to maintain. Elimination is "
            "the exit, not a rung, mirroring the context plane. The full ladder, by guarantee "
            "strength: eliminated > proven > typed > structural > contract > tested > audited. "
            "C8's economics govern admission to the proof rung: a proof is the most expensive "
            "rung to write and the cheapest to rely on, so it earns its slot only when it retires "
            "whole classes of tests and audits downstream. Rungs are orthogonal to cadence, "
            "scope, and tier — a claim has coordinates, not a position. Cadence is mandatory: "
            "every mechanism declares its cadence (edit-time → commit-time → compute-tier → "
            "scheduled) in statute; a check with no cadence never runs and is red. Audit-rung "
            "residency requires a registered row (id, scope, cadence, last_run, findings → "
            "ledger); the registry is the queue C8 names, and the 'why it cannot descend' "
            "justification is required only there."
        ),
        serves=("descend",),
        applies_when="always",
        rung="(defines the rungs)",
        anti_goodhart=(
            "A claim may not be 'descended' by weakening what it verifies; an audit row whose "
            "last_run never advances is a dead queue entry, surfaced as debt."
        ),
    ),
    Article(
        name="route-through",
        kind="doctrine",
        tier=2,
        code="D2",
        statement=(
            "Consumers reach knowledge via its home: no consumer re-spells, re-implements, "
            "recomputes, or restates homed knowledge; it references the home symbol. Fences are "
            "conditional and self-scaling by default — 'any file matching the consumer-identifying "
            "idiom must reference the home' — never a hand-enumerated consumer list, which "
            "silently exempts tomorrow's consumers and false-alarms on deleted ones. Fence scope "
            "defaults to tree-wide-except-home."
        ),
        serves=("one-home",),
        applies_when="always",
        rung="contract",
        anti_goodhart=(
            "Carve-out growth is a registered meter; every exemption is a sanction row whose "
            "rationale the audit re-litigates."
        ),
    ),
    Article(
        name="derive-dont-enumerate",
        kind="doctrine",
        tier=2,
        code="D3",
        statement=(
            "Any consumer needing a registry's membership — dispatcher, validator, test "
            "parametrization, generated doc — enumerates the registry; a hand-spelled member list "
            "anywhere else is red. Where a shared implementation would drag a forbidden dependency "
            "across a layer boundary, share the vocabulary from below and pin both sides with a "
            "conformance equality check."
        ),
        serves=("registry-extension", "one-home"),
        applies_when="always",
        rung="structural",
        anti_goodhart=(
            "The equality check is two-sided — a consumer that enumerates a stale snapshot fails "
            "the same as one that hand-spells."
        ),
    ),
    Article(
        name="conformance-from-registry",
        kind="doctrine",
        tier=2,
        code="D4",
        statement=(
            "Every registry whose members claim interchangeability has a conformance suite "
            "parametrized from the registry itself, so member N+1 is under test the moment it "
            "registers. Liskov substitution, mechanized: the registry's contract is what the suite "
            "asserts."
        ),
        serves=("registry-extension",),
        applies_when="always",
        rung="test (structural parametrization)",
        anti_goodhart=(
            "At least one witness fault per contract clause (D8) — a conformance suite that "
            "cannot fail is ceremony."
        ),
    ),
    Article(
        name="declared-edges",
        kind="doctrine",
        tier=2,
        code="D5",
        statement=(
            "The layer DAG is machine-readable statute, and EVERY import edge appears in it — not "
            "just the historically contested edges. A new module declares its layer or fails; an "
            "undeclared edge is red at commit time. Layering violations are the defects that are "
            "catastrophic to unwind later."
        ),
        serves=("narrow-doors",),
        applies_when="always",
        rung="contract",
        anti_goodhart=(
            "Adding an edge is a sanction row with rationale; edge growth is a meter, so the DAG "
            "cannot be quietly widened into meaninglessness."
        ),
    ),
    Article(
        name="one-blanket",
        kind="doctrine",
        tier=2,
        code="D6",
        statement=(
            "Comprehensive self-relative checks over bespoke pins: prefer one comprehensive, "
            "self-relative check over N bespoke change-detectors. Before writing a test, ask which "
            "blanket should already catch this — if one should, extend the blanket. Frozen-literal "
            "goldens outside a blanket are bloat. Surgical goldens exist only on an explicit "
            "allow-list of properties the blanket structurally cannot see. Blankets run over "
            "fixture corpora or derived files, never choice-files (D24)."
        ),
        serves=("one-home", "descend"),
        applies_when="always",
        rung="test",
        anti_goodhart=(
            "The allow-list is the meter — growth requires the 'blanket cannot see this' argument "
            "in the entry."
        ),
    ),
    Article(
        name="claims-not-tests",
        kind="doctrine",
        tier=2,
        code="D7",
        statement=(
            "Protect coverage, not test count: the invariant is that every claim stays covered; "
            "tests are fungible implementations of coverage. Deleting a test is safe and "
            "encouraged iff every claim it covered remains covered — deletion needs evidence, not "
            "courage. Claims are derived, not declared: from witness faults (D8), registry "
            "parametrization (D4), statute linkage. Test-count monotonicity is rejected: it "
            "fights leanness and protects nothing the claims ledger doesn't."
        ),
        serves=("descend",),
        applies_when="always",
        rung="test + audit",
        anti_goodhart=(
            "The periodic fault-corpus run cross-checks declared coverage against measured unique "
            "kills; a claim whose test kills nothing is theater."
        ),
    ),
    Article(
        name="detectors-born-with-witnesses",
        kind="doctrine",
        tier=2,
        code="D8",
        statement=(
            "A new DETECTOR — test, guard, hook, premise check, conformance check — registers at "
            "least one witness fault: an authored, declarative change it exists to catch. The "
            "harness verifies both directions: suite green without the fault, this detector red "
            "with it. Honest economics: the collateral (suite-green) direction is sampled at "
            "birth against a declared subset; the full both-ways matrix runs at a declared "
            "cadence. Mutation adequacy is honestly relative to the corpus: it only grows; "
            "generated operators cover the shallow syntactic tail, authored witnesses the deep "
            "semantic one; the audit hunts survivor clusters. Detectors that resist a "
            "code-targeted fault get their witness at the detector's own layer (the governed "
            "surface, not only the code tree)."
        ),
        serves=("descend", "fail-loud"),
        applies_when="always",
        rung="test (the kill-check is a meta-test)",
        anti_goodhart=(
            "Witnesses must be faults, not tautologies — the sampled set must stay green under "
            "the fault, so a 'witness' that breaks everything proves nothing about this detector."
        ),
    ),
    Article(
        name="pin-identity-randomize-nuisance",
        kind="doctrine",
        tier=2,
        code="D9",
        statement=(
            "Identity axes are pinned; nuisance axes take fresh entropy every run, so "
            "nuisance-space coverage accumulates at zero marginal suite cost. Mechanics "
            "non-negotiable: seed in the failure message, one-command replay, deterministic "
            "assertions over random inputs (any failure is a real bug). Uniform sampling pairs "
            "with a fixed adversarial set (empty, single-element, degenerate)."
        ),
        serves=("descend",),
        applies_when="always",
        rung="test",
        anti_goodhart=(
            "Retry-on-red is banned outright — tolerance policies convert the suite's authority "
            "into noise."
        ),
    ),
    Article(
        name="stratified-spec",
        kind="doctrine",
        tier=2,
        code="D10",
        statement=(
            "Every codebase maintains its domain spec in three strata with distinct write rules: "
            "intent (why — human-written, rarely, amended with a log), design (what should be — "
            "reshaped deliberately, allowed to run ahead with machine-readable status), facts "
            "(what is — generated only; hand-editing is red). Status enum, one spelling "
            "tree-wide: aligned | ahead | amending; a section is aligned iff its debts list is "
            "empty and every id in it is an open ledger entry."
        ),
        serves=("generated-or-guarded",),
        applies_when="always",
        rung="contract (byte-equality) + structural (front-matter)",
        anti_goodhart=(
            "A self-declared 'aligned' must survive an independent executable divergence probe "
            "(known-divergence idioms force status != aligned + a filed debt); the probe set is "
            "a ratchet — each discovered laundering adds its idiom."
        ),
    ),
    Article(
        name="intent-outranks-code",
        kind="doctrine",
        tier=2,
        code="D11",
        # The constitution's Serves line also cites "the authority chain" (preamble structure,
        # not an article) — not representable as a serves edge.
        statement=(
            "When code and spec conflict, the code is presumed wrong. An agent that believes the "
            "spec is wrong escalates — proposes the amendment with its reasoning — never silently "
            "siding with the code."
        ),
        serves=("generated-or-guarded",),
        applies_when="always",
        rung="audit (judgment) + standing order",
        anti_goodhart=(
            "Escalations, amendments, and sanctions land in the rulings statute (append-only: id, "
            "date, question, ruling, cites), so an inverted resolution is visible."
        ),
    ),
    Article(
        name="reconcile-to-spec",
        kind="doctrine",
        tier=2,
        code="D12",
        statement=(
            "Large changes state the target state FIRST, then reconcile code to it: the designer "
            "files alignment debt (the plan diff); aligner agents drain it; the work is done when "
            "the last entry drains. AMENDED (2026-07-27, TRANSITION.md §3.8): the mechanism is a "
            "TEMPORARY PLAN DOCUMENT, not a permanent design stratum. The plan states the target "
            "state, `alignment` ledger entries cite it, and THE PLAN IS DELETED WHEN THE LAST "
            "ENTRY DRAINS — so the reconciliation loop keeps its target without the tree "
            "acquiring a second permanent surface that must itself be kept true (the standing "
            "design stratum was D12's original mechanism and became exactly that). A plan "
            "document is therefore load-bearing but MORTAL: anything in it that must outlive the "
            "change is relocated to a durable home — a statute, the ledger, or the D29 history "
            "home — BEFORE the plan is deleted, never left to die with it."
        ),
        serves=("generated-or-guarded", "one-home"),
        applies_when="always",
        rung="structural (ledger) + audit",
        anti_goodhart=(
            "Alignment debt carries anti-guards where expressible — closing the gap without "
            "clearing the entry goes red. The plan's mortality is itself checkable: a plan "
            "document with no open alignment entries citing it is overdue for deletion, and a "
            "deleted plan cited by a surviving entry is a dangling target — both are red, so "
            "'temporary' cannot decay into a second permanent stratum by neglect."
        ),
    ),
    Article(
        name="curated-boot-surface",
        kind="doctrine",
        tier=2,
        code="D13",
        statement=(
            "Exactly one document occupies the always-loaded channel (AGENTS.md / CLAUDE.md or a "
            "declared equivalent). Its economics are per-session rent: content earns a place by "
            "being needed in most sessions or dangerous if missed, never merely by being true. "
            "Five content classes: orientation (hand-written, tiny — the router to all other "
            "authority); standing orders (each citing the doctrine/statute/preference it "
            "operationalizes); operating procedures (the legitimately local class — and the first "
            "eviction candidates to the trigger-loaded channel); inline digests (compiled per "
            "D25, each with a stated admission justification); debt surface (compiled ledger "
            "summary). A hard size ceiling is a red check — over budget forces an explicit "
            "eviction; ceilings are sanction rows. Scoped boot files for heavy subsystems follow "
            "the same discipline and never restate the root or each other."
        ),
        serves=("the-loadable-teaches", "generated-or-guarded", "scarcity-inversion"),
        applies_when="always",
        rung="contract (budget + byte-equality)",
        anti_goodhart=(
            "Factual sentences outside compiled blocks are fenced (known classes) and audited "
            "(the tail) — the one document loaded everywhere must be the one document that "
            "cannot lie."
        ),
    ),
    Article(
        name="never-corrected-twice",
        kind="doctrine",
        tier=2,
        code="D14",
        statement=(
            "Every human correction is captured at the moment it is given, when the context is "
            "loaded and the cost is near zero — a correction not captured is a correction "
            "committed to being given again. The capture and its home belong to the agent system, "
            "not to the codebase (for CMT: Jarvis). A correction that holds in every repository is "
            "a line in WikiTom model-of-tom/; one scoped to this codebase is a line in one of its "
            "AGENTS.md files; each has its evidence entry in model-of-tom/evidence/. The codebase "
            "keeps no steering registry. What it still owns is a correction's descent below "
            "prose: a hook, a guard, or an environment fix that makes the correction unnecessary "
            "is code, and lands under D1 like any other rung. A hook or guard that enforces a "
            "correction names that correction's line, so removing it is a visible act."
        ),
        serves=("only-the-executable-binds", "one-home"),
        applies_when="always (any codebase with agents)",
        rung="varies by channel",
        anti_goodhart=(
            "Recurrence is measured where the corrections live — Jarvis's session record — never "
            "asserted by the codebase."
        ),
    ),
    Article(
        name="numbers-as-data",
        kind="doctrine",
        tier=2,
        code="D15",
        # The constitution's Serves line also cites "hypothesis-neutrality" (a value, not an
        # article) — not representable as a serves edge.
        statement=(
            "Empirical values are recorded, never asserted; only mechanics are asserted. A flat "
            "result, a null, an unlearnable case are first-class findings — never test failures."
        ),
        serves=("fail-loud",),
        applies_when="the codebase produces empirical results",
        rung="test (mechanics) / none (numbers)",
        anti_goodhart=(
            "This doctrine is itself the anti-Goodhart pairing for empirical work — a suite that "
            "asserts expected numbers is optimizing agreement, not truth."
        ),
    ),
    Article(
        name="claim-fidelity",
        kind="doctrine",
        tier=2,
        code="D16",
        # The constitution's Serves line reads "C1, D17's validity" — a sideways doctrine
        # referent is not representable as a serves edge; the C1 edge carries the chain.
        statement=(
            "Share the APPARATUS (plumbing, harnesses, conventions) absolutely, per C1. Never "
            "couple two CLAIMS (papers' mechanisms) — editing one must not silently edit another, "
            "even when the code is byte-identical; and each claim is kept faithful to its source "
            "(the published method). Faithfulness is discharged by ANCHORING: the source is pinned "
            "inside the repo, every stage a port claims is quoted from it exactly once, and every "
            "numbered equation the source defines is claimed by exactly one stage or excused in "
            "writing. What survives that — is the decomposition COMPLETE? — is what the rubric "
            "grades. The silent-edit test decides sharing; rulings land in the sanctioned-clone "
            "statute."
        ),
        serves=("one-home",),
        applies_when="the codebase implements published methods as comparable units",
        rung=(
            "structural (the anchored stage manifest) + audit (the completeness rubric) + "
            "statute (sanctioned-clone rulings)"
        ),
        anti_goodhart=(
            "A growing sanctioned list is a monitored meter — 'it's apparatus' must survive the "
            "rubric, not merely be asserted. The fidelity half has two laundering moves and both "
            "are fenced by asserting a SET rather than a count: excusing an equation, and "
            "narrowing the manifested roster. A claim anchored to a source the repo could not "
            "archive is never counted as verified."
        ),
    ),
    Article(
        name="hypothesis-neutral-instrument",
        kind="doctrine",
        tier=2,
        code="D17",
        # The constitution's Serves line reads "the validity of findings" — not an article. The
        # nearest articulated kin is D15 (this doctrine's anti-Goodhart is literally "same as
        # D15"), and D15 serves C3 fail-loud; we cite fail-loud so the citation chain stays
        # resolvable. Judgment call, flagged in the B4 report.
        statement=(
            "The instrument records what was done and measured, never what is expected: no "
            "expected-outcome maps, no golden values on empirical outputs, no privileged metric "
            "baked in at design time. An instrument that encodes the hypothesis cannot "
            "disconfirm it."
        ),
        serves=("fail-loud",),
        applies_when="the codebase is an instrument producing findings",
        rung="structural + audit",
        anti_goodhart=(
            "Same as numbers-as-data — expectation encoded anywhere in the instrument is the "
            "gamed meter."
        ),
    ),
    Article(
        name="test-at-the-owning-scope",
        kind="doctrine",
        tier=2,
        code="D18",
        statement=(
            "Every fact is asserted once, at the lowest scope that owns it — the type system if "
            "unrepresentable there, a structural guard if derivable, the owning seam's unit test "
            "otherwise — and never re-verified downstream: an integration test asserts only the "
            "composition."
        ),
        serves=("one-home", "descend"),
        applies_when="always",
        rung="test",
        anti_goodhart=(
            "'An existing test already covers this' must name the covering test/blanket."
        ),
    ),
    Article(
        name="banned-not-deprecated",
        kind="doctrine",
        tier=2,
        code="D19",
        statement=(
            "A retired spelling enters the vocabulary statute and is fenced tree-wide. A concept "
            "whose one-name is enforced elsewhere names its enforced_at home in the statute — the "
            "vocabulary statute never delegates into the void."
        ),
        serves=("one-name",),
        applies_when="always",
        rung="structural + contract",
        anti_goodhart=(
            "The exempt list is a metered sanction-row set; an entry 'satisfied' by exempting the "
            "offending file is a regression."
        ),
    ),
    Article(
        name="triage-then-remove",
        kind="doctrine",
        tier=2,
        code="D20",
        statement=(
            "Dead weight is found by structural reference triage across the governed surface, "
            "classified (homed / facade / re-export / cli / registry / internal / test-only) so "
            "only genuine orphans remain; the remainder is removed or held on a rationaled, dated "
            "allow-list. Registry-member liveness (a member no consumer names) is an audit "
            "finding, not a hard gate — a toggled-off member is not dead. The same triage prunes "
            "the context plane — never-triggered skills — via D25's usage meters."
        ),
        serves=("live-tree",),
        applies_when="always",
        rung="test + audit",
        anti_goodhart=(
            "The allow-list is the meter; the audit re-litigates long-lived entries as delete "
            "candidates."
        ),
    ),
    Article(
        name="time-budgeted-suite",
        kind="doctrine",
        tier=2,
        code="D21",
        statement=(
            "Suite wall time per cadence tier is a registered meter with budgets: ≤60s target; "
            ">180s auto-files a mandatory optimization ledger entry; >300s is red at its cadence "
            "gate until optimization lands or a raise is sanctioned with a dated rationale. The "
            "structural escape is cadence demotion, never deletion: a slow check moves to a "
            "slower tier where it still runs."
        ),
        serves=("only-the-executable-binds", "scarcity-inversion"),
        applies_when="the codebase has a verification suite",
        rung="test (meter) + contract (budget gate)",
        anti_goodhart=(
            "Paired with D7 — 'optimizing' by deleting checks still requires coverage evidence; "
            "demoted checks stay in the claims ledger; budget raises are sanction rows."
        ),
    ),
    Article(
        name="sanctioned-identity-change",
        kind="doctrine",
        tier=2,
        code="D22",
        statement=(
            "Any change to an identity key — a rehash, a re-pin, a schema bump on a durable "
            "artifact — is a sanctioned, logged, censused event: it lands with its ruling, a "
            "migration-completeness criterion, and a census of what re-keys. Provenance stays "
            "attributable (a dirty-tree run is unattributable and forbidden). A silent identity "
            "change — the same name over different bytes — is red at the boundary where it is "
            "cheap."
        ),
        serves=("one-home",),
        applies_when="the codebase produces durable identity-keyed artifacts",
        rung="audit + statute",
        anti_goodhart=(
            "The census is the meter — a rehash that under-reports what it re-keys is a partial "
            "migration masquerading as complete."
        ),
    ),
    Article(
        name="context-frugal-work",
        kind="doctrine",
        tier=2,
        code="D23",
        statement=(
            "The scarce resource is also the agent's own bounded context, and how an agent "
            "operates is a pattern the loadable surface teaches (A2). Work is conducted to keep "
            "the driver's context lean and the work reviewable and resumable: surface the plan "
            "before nontrivial or scope-shaping execution; delegate heavy or context-bloating "
            "work to subagents (the driver stays orchestration-only; tier the model to the step); "
            "checkpoint into self-contained handoffs; fill idle waits with parallel work; stand "
            "down when another session owns the work."
        ),
        serves=("scarcity-inversion",),
        applies_when="agents perform the work",
        rung="audit (Jarvis lines + the corpus meter)",
        anti_goodhart=(
            "Measured, not asserted — recurrence reads from Jarvis's session record and the corpus, "
            "never a self-graded claim; a rising count is evidence the channel failed and should "
            "graduate."
        ),
    ),
    Article(
        name="choices-never-frozen",
        kind="doctrine",
        tier=2,
        code="D24",
        statement=(
            "Choice-files are validated at use — fail-loud schema and consistency checks at the "
            "boundary (e.g. expand time) — and never goldened, byte-guarded, or fingerprinted: "
            "editing a choice-file is the INTENDED operation, not a change event any test may "
            "veto. Identity and machinery blankets run over fixture corpora: frozen, "
            "representative config sets in the test tree that exercise the machinery without "
            "freezing anyone's current selection."
        ),
        serves=("classified-surface", "fail-loud"),
        applies_when="always",
        rung="structural + contract",
        anti_goodhart=(
            "Fixture representativeness is derived, not assumed — a coverage check derives the "
            "fixture axes from the live choice schema (every axis kind and paired-row form "
            "exercised), so the blanket cannot silently narrow while the choice space grows."
        ),
    ),
    Article(
        name="compiled-channels",
        kind="doctrine",
        tier=2,
        code="D25",
        statement=(
            "C6 on the context plane: any channel content stating registry or statute knowledge "
            "RENDERS from it — boot digests (D13) and the trigger-loaded index compile; a channel "
            "hand-restating a registry is red. Skills are registry rows (name, trigger — the row's "
            "applies_when, body, meter, cites): the always-visible description index is generated "
            "from the rows; factual sections of "
            "skill bodies are generated-or-guarded; procedure prose is the skill's legitimate "
            "hand-written content (it is intent, not fact). A skill's usage is metered; a "
            "never-triggered skill is dead weight (C4, pruned via D20's triage)."
        ),
        serves=("generated-or-guarded", "scarcity-inversion"),
        applies_when="always (any codebase with agents)",
        rung="contract (byte-equality) + structural",
        anti_goodhart=(
            "Bypass is the meter — a skill or digest that exists but is measurably not used when "
            "its trigger context occurs (read from the corpus) is mis-channeled or mis-described, "
            "and the row is re-litigated rather than the miss excused."
        ),
    ),
    Article(
        name="scratch-quarantine",
        kind="doctrine",
        tier=2,
        code="D26",
        statement=(
            "Scratch is exempt from the quality law by declared classification: agents may write "
            "single-use files and iterate freely there. Two hard edges and one tripwire keep the "
            "quarantine honest: (a) governed code never references scratch — an incoming "
            "import/citation from the governed surface is red immediately; (b) deletion is the "
            "default disposition — version control is the archive. (c) The load-bearing tripwire "
            "watches for scratch becoming infrastructure: clone growth within scratch, execution "
            "recurrence across sessions (metered from the corpus), and age-with-churn. A tripwire "
            "fire creates a scratch-graduation ledger entry: promote into the governed tree "
            "(classified, homed, guarded) or delete — never a third state."
        ),
        serves=("classified-surface", "live-tree", "the-loadable-teaches"),
        applies_when="always",
        rung="test (tripwire) + contract + audit",
        anti_goodhart=(
            "The tripwire keys on content, not path — renaming or moving a file within scratch "
            "resets nothing; an oscillating graduation entry (promoted, deleted, re-created in "
            "scratch) is the gaming signal the event log surfaces."
        ),
    ),
    Article(
        name="annotated-corpus",
        kind="doctrine",
        tier=2,
        code="D27",
        # The constitution's Serves line also cites "the Amendment process" (constitution
        # structure, not an article) — not representable as a serves edge.
        statement=(
            "The law's primary source is the corpus of working sessions, in two layers. The "
            "primary layer is raw, full, and append-only: complete transcripts with stable ids at "
            "message granularity; it lives in the private store, never in any repo (transcripts "
            "carry keys and tokens); redaction is a derived view, never a mutation of raw. The "
            "annotation layer accumulates every judgment any query produces as stand-off records "
            "citing primary spans by id, each carrying provenance; disagreement supersedes, never "
            "edits. The leave-it-better protocol: a query reads existing annotations first, "
            "computes only what is missing, and writes back what it computed — coverage "
            "accumulates monotonically. Synthesis discipline: any finding filed from the corpus "
            "cites primary ids — an uncited synthesis is a laundered fact (C6). The schema is "
            "harness-agnostic; each harness supplies an extractor."
        ),
        serves=("generated-or-guarded",),
        applies_when="always (any codebase with agents)",
        rung="structural + audit",
        anti_goodhart=(
            "Overturn rate per annotation source is a meter — a method whose annotations keep "
            "being superseded is a bad instrument; citation coverage of filed findings is "
            "checkable; and the corpus itself is D17-governed — it records and classifies "
            "structurally, verdicts happen at synthesis, adversarially."
        ),
    ),
    Article(
        name="intent-registry",
        kind="doctrine",
        tier=2,
        code="D28",
        statement=(
            "Retired — tombstone; the id is never reused. Standing human intent about the codebase "
            "is a todo in the agent system's todo record (for CMT: TTS), never a file in the tree; "
            "the tree holds knowledge, and a choice about what to do next is not knowledge about "
            "the tree. The C9 cut this doctrine applied survives in C9 itself: a ledger entry is a "
            "discovered fact, and debt may sit with no todo attached. A TTS todo may cite a ledger "
            "entry id or an article id in its text; nothing in the tree cites a todo. Why retired: "
            "TTS mirrored, briefed and ruled on vqc/todos.yaml, so the file was a second home for "
            "the same intent (C1)."
        ),
        serves=(),
        applies_when="",
        rung="",
        anti_goodhart="",
        retired="2026-09-24 (rulings log row 70)",
    ),
    Article(
        name="history-is-linked",
        kind="doctrine",
        tier=2,
        code="D29",
        statement=(
            "The live surface states only what IS. The reasoning behind a change — why the old "
            "shape was abandoned, what a superseded design assumed, which population a fixed bug "
            "invalidated — lives in one declared history home and is reached by CITATION, never "
            "inlined beside the rule it explains. Chesterton's fence is preserved by the "
            "citation, not by the paragraph: a reader who needs the reason follows the link, and "
            "a reader who needs the rule is not made to wade through the reason first. Each "
            "repository declares its own history home; a governing body records its history tied "
            "to its evidence corpus. ONE CARVE-OUT, and it is load-bearing: naming a retired "
            "spelling inside a D19 ban fence IS the fence — a live rule, not history — and never "
            "relocates. The carve-out list is a declared artifact, so 'is this history or a "
            "fence?' is answered by lookup rather than by re-argument."
        ),
        serves=("live-tree", "the-loadable-teaches"),
        applies_when="always",
        rung="structural (fence) + audit",
        anti_goodhart=(
            "The history home must be NON-EMPTY and cited — relocating history is compliance, "
            "deleting it is not, and an empty home means the reasoning was destroyed rather than "
            "moved. Orphan-citation count (a live surface citing a history entry that does not "
            "exist) and unreferenced-entry count are both meters: history nothing points at is "
            "as lost as history nobody wrote."
        ),
    ),
    Article(
        name="lifecycle-tagged-trust",
        kind="doctrine",
        tier=2,
        code="D30",
        statement=(
            "A codebase legitimately retains code it does not yet trust; the failure is retaining "
            "it SILENTLY. Such code carries an explicit lifecycle tag (WIP), and the tag buys one "
            "structural guarantee: NOTHING UNTAGGED MAY DEPEND ON ANYTHING TAGGED. The tag is a "
            "trust boundary, not an exemption — tagged code is still homed, routed-through, "
            "typed, guarded and tested (contrast the scratch quarantine of D26, which IS exempt "
            "from the quality law; WIP is subject to it). A deliberate reach into tagged code is "
            "legal only through an explicit fail-loud runtime gate, never a structural "
            "dependency, because a module-level import is inherited silently by every importer. "
            "GRADUATION REQUIRES EVIDENCE, NOT AN EDIT: a tag is removed by citing a recorded "
            "demonstration that the code does what it claims. Whether the demonstrated code then "
            "WORKS WELL is recorded separately as data and never gates the tag — demonstrated "
            "code reporting a null result is working code reporting a finding (D15/D17)."
        ),
        serves=("classified-surface", "descend"),
        applies_when="the codebase retains code it does not trust",
        rung="contract (import fence) + audit (tier review)",
        anti_goodhart=(
            "The tagged fraction is a registered meter read as a TREND, never a scalar to game: "
            "tagging everything buys nothing, because the fence's value is the untagged surface "
            "it certifies. WIP residency AGES INTO DEBT where the overdue act is DECIDING — "
            "demonstrate it, or delete it (D20); indefinite tagging is the gaming move, and the "
            "staleness meter is what makes it visible."
        ),
    ),
    Article(
        name="no-persistent-red",
        kind="doctrine",
        tier=2,
        code="D31",
        # The constitution's Serves line also cites D7 `claims-not-tests` — a same-tier
        # (doctrine→doctrine) edge, which the citation chain forbids; the resolution below is the
        # same one D19/D20 took at the v4 catch-up: cite the ideal, record the doctrine edge here.
        # D7 is where the "delete the check only with evidence" half of resolution (b) comes from.
        statement=(
            "A red check that does not indicate a code problem IS A BROKEN CHECK. Red is a signal "
            "with a duty cycle: a suite that is normally red teaches agents to read red as "
            "weather, and every genuine failure after that is free to hide inside the noise. "
            "There are exactly THREE resolutions and no fourth: fix the code; fix or delete the "
            "check, with D7 evidence that every claim it covered stays covered; or INVERT it into "
            "a ledger anti-guard that asserts the gap STILL EXISTS and goes red when the gap "
            "closes. The third is what makes the rule affordable — a known-unfixed gap does not "
            "force a bad choice between a lying check and a lost claim. What is forbidden is the "
            "fourth option everyone reaches for: leaving it red and remembering."
        ),
        serves=("fail-loud",),
        applies_when="always",
        rung="test (the gate) + structural (anti-guard schema)",
        anti_goodhart=(
            "An anti-guard that NEVER FLIPS is a dead ledger entry, surfaced by the same "
            "staleness meter as ordinary debt — inverting a check is a way to keep a claim, not "
            "a way to retire it quietly. The red-streak meter reads the suite history store, so "
            "'green because it was deleted' and 'green because it was fixed' are distinguishable "
            "after the fact."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Lookups (fail loud on duplicates).
# ---------------------------------------------------------------------------


def _index(attr: str) -> dict[str, Article]:
    out: dict[str, Article] = {}
    for article in CANON:
        key: str = getattr(article, attr)
        if key in out:
            raise ValueError(f"duplicate article {attr}: {key!r}")
        out[key] = article
    return out


by_name: dict[str, Article] = _index("name")
by_code: dict[str, Article] = _index("code")


# ---------------------------------------------------------------------------
# The generated summary table (facts stratum; injected between the
# vqc-canon:BEGIN/END markers in vqc/constitution.md by the B3 regen driver).
# ---------------------------------------------------------------------------

_EMPTY_CELL = "—"  # em dash


def canon_summary_table() -> str:
    """Render the canon summary as a markdown table, one row per article in CANON order.

    ``serves`` is rendered as comma-joined display codes (names translated via the registry);
    empty cells (axiom ``serves``, axiom/ideal ``applies_when``/``rung``, every tombstone field) render
    as an em dash, and a tombstone's kind cell carries its retirement.
    """
    lines = [
        "| Article | Name | Kind | Serves | Applies when | Rung |",
        "|---|---|---|---|---|---|",
    ]
    for article in CANON:
        serves = ", ".join(by_name[name].code for name in article.serves) or _EMPTY_CELL
        applies_when = article.applies_when or _EMPTY_CELL
        rung = article.rung or _EMPTY_CELL
        kind = f"{article.kind}, retired {article.retired}" if article.retired else article.kind
        lines.append(
            f"| {article.code} | `{article.name}` | {kind} | {serves} | {applies_when} | {rung} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover - convenience preview; B3's regen driver is the injector
    print(canon_summary_table(), end="")
