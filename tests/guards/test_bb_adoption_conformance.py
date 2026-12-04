"""The VQC adoption conformance meta-check (constitution *Adoption*; the campaign's final gate).

The constitution's *Adoption* clause requires a conformance meta-check asserting three things over
CMT's binding (`vqc/adoption.md`):

(a) **citation chain complete** — every CANON ``serves`` reference resolves to an existing article
    of a strictly higher tier (the authority chain only points upward; the one sanctioned
    same-tier edge is facet-ideal → C1 ``one-home``, the v4 kernel);
(b) **no orphan statutes** — every statute back-reference resolves: each ``HOMES`` row's ``cites``
    to a CANON article, each ``vqc/ledger.yaml`` entry's ``cites`` to a known article id and its
    ``anti_guard`` to a live callable;
(c) **every binding doctrine is instantiated or carried as debt** — every ideal (C1-C9) and live
    doctrine (D1-D31 less the tombstones; D28 was retired by rulings log row 70) maps to either an
    implementing guard/test/statute OR an explicit open ledger entry (the :data:`INSTANTIATION`
    mapping, asserted complete against CANON).

This is the meta-check the constitution names, aggregated as one gate: (a)/(b) reuse the same
resolution logic the per-registry suites parametrize (``test_bb_canon`` / ``test_bb_ledger``);
(c) is the hand-maintained descent map that keeps a binding doctrine from silently lacking an
instantiation.

**(d) NON-VACUITY** (TRANSITION.md §3.1(b), added 2026-07-26). Clause (c) checked only that a row
*existed*: ``implemented_by`` was free text that nothing resolved, so a row reading
``implemented_by="lol"`` discharged its article. The same vacuity ran deeper — the facts-stratum
byte-equality suite parametrized over ``regen.TARGETS``, and an empty parametrize is a pytest
*warning*, so ``TARGETS = ()`` would have taken the whole stratum green over nothing while eight
binding articles (C6, C7, D3, D10, D12, D15, D16, D17) discharged through it. The general rule:
**a conformance check that can pass over nothing is not a check.** So every row's ``implemented_by``
is resolved by :mod:`tests.guards.referents`, which asserts, in three graded steps:

* every referent it NAMES exists (a stale path or a dead symbol is red);
* it names at least one thing at all (the ``"lol"`` case);
* it names at least one **executable** referent — a ``.py`` file or a code symbol — rather than
  only statute prose (sanctioned per-article in :data:`PROSE_ONLY_SANCTIONS`);

and, transitively, that a resolved referent which is a **sized registry** is non-empty — which is
what makes an emptied compiled-block registry red through C6's own row.

**Phase 1 re-point (2026-07-26).** The ``spec/facts/`` stratum was deleted in the same change that
re-pointed the articles discharging through it (TRANSITION.md §3.1(a)): C6 and D10 now name the
channel compiler and the divergence probe, C7 the D4 registry-conformance suites, D3 the checks that
actually run (see its row for why the plan's proposed ``assert_derives`` referent was NOT used), and
D12 the temporary-plan mechanism. D16 already resolved. D15/D17 keep their dated
:class:`ProseOnlySanction` rows: unlike the rest of the list they never pointed at a deleted file —
their referents are surviving spec prose — and no executable check for "no golden value on an
empirical output" exists in the tree today, so giving them one is real work (a guard over test
sources), not a re-point. Inventing a weak referent to clear the sanction would be precisely the
laundering this suite exists to catch. The gap stays recorded as the
``adoption-map-prose-only-referents`` ledger entry with its anti-guard.

**Intent-only migration re-point (2026-07-27).** The DESIGN stratum was dissolved (TRANSITION.md
§3.1), which retired three more referenced files. The rule applied is the one §3.1(a) states —
*do not leave an article pointing at a deleted file* — and it is discharged by following the
PROSE to wherever it landed, never by dropping the row:

* **D15 / D17** — the numbers-are-data house law moved from ``spec/design/testing.md`` §13.2 into
  ``spec/intent.md`` §0.5. Both rows now name that, and both REMAIN prose-only sanctions. This is
  the load-bearing judgment of this re-point: the same prose could have been folded into a module
  docstring, and the referent resolver would then have reported a ``.py`` file and called the
  article executable — clearing two sanctions without a single new check running. That is exactly
  the vacuity this suite exists to catch, so the law was kept in the one document that is
  honestly prose.
* **D16** — the apparatus-vs-claim rubric moved from ``spec/design/homes.md`` §15.6 into the
  ``tests/guards/canonical_homes.py`` module docstring, beside the registry and the clone guard it
  governs. D16 was already discharged by an executable referent (``test_no_unsanctioned_clones``),
  so its executable half is untouched and only the prose half was re-pointed; the row does not
  become a sanction.
* **D22** — the one-identity-blanket rationale moved from ``spec/design/identity.md`` into
  ``cmt/tuning.py``. The executable referent (the expand-golden) is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from tests.guards.canon import CANON, by_name
from tests.guards.canonical_homes import HOMES
from tests.guards.ledger_guards import (
    KNOWN_ARTICLE_IDS,
    load_ledger,
    resolve_anti_guard,
)
from tests.guards.referents import REFERENT_KINDS, ReferentKind, resolve


# ---------------------------------------------------------------------------
# (c) The doctrine-instantiation map: every binding ideal/doctrine → its instantiation or its debt.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Instantiation:
    """How a binding article is discharged: EXACTLY ONE of an implementing guard/test/statute
    (``implemented_by``) or an open ledger entry carrying it as debt (``ledger_id``)."""

    implemented_by: str = ""
    ledger_id: str = ""

    def __post_init__(self) -> None:
        assert bool(self.implemented_by) ^ bool(self.ledger_id), (
            "an instantiation is EXACTLY ONE of implemented_by / ledger_id"
        )


# Hand-maintained (constitution *Adoption*): one row per binding ideal (C1-C9) + live doctrine
# (D1-D31; a tombstone such as D28 binds nothing and has no row).
# Completeness is asserted against CANON below, so a new article without a row goes red.
INSTANTIATION: dict[str, Instantiation] = {
    # -- Ideals (the Canon) --------------------------------------------------
    "C1": Instantiation(implemented_by="tests/guards/canonical_homes.py HOMES + test_bb_canonical_homes.py (the home ratchet)"),
    "C2": Instantiation(implemented_by="tests/guards/vocabulary.py + test_bb_vocabulary.py (the vocabulary statute, VQC B13a)"),
    "C3": Instantiation(implemented_by="fail-loud boundary asserts across cmt + guards (canon.Article.__post_init__, ledger_guards.load_ledger, score_io.parse_score)"),
    "C4": Instantiation(implemented_by="tests/guards/dead_code.py + test_bb_dead_code.py (the dead-code gate, VQC B13b)"),
    "C5": Instantiation(implemented_by="tests/guards/dag.py + test_bb_dag.py + tests/sweep/test_bb_import_boundary.py (declared edges / narrow doors)"),
    # Phase 1 (2026-07-26): the facts stratum was deleted, so C6 discharges through the channel
    # compiler's byte-equality over regen.COMPILED_CHANNELS (§3.6) plus the regen driver's own
    # non-vacuity bar — generation from a machine-readable statute, never from prose (the laundering
    # clause that condemned the old glossary target).
    "C6": Instantiation(implemented_by="tests/guards/test_bb_channels.py + tests/guards/test_bb_regen.py + regen.COMPILED_CHANNELS (the channel compiler's byte-equality + the non-vacuity bar)"),
    # Phase 1: was regen.gen_registries, a generated CATALOG of the registries. Membership
    # conformance is the D4 suites, which parametrize FROM each registry's available() — so a new
    # member is under test the moment it registers, which a rendered catalog never was.
    "C7": Instantiation(implemented_by="the D4 registry-conformance suites parametrized from available(): tests/pipeline/test_bb_behavior_registry.py + tests/pipeline/test_bb_trigger_form_registry.py + tests/core/test_bb_tuning_registry.py + tests/judges/test_bb_judge_registry.py + tests/methods/test_bb_poisoning.py"),
    "C8": Instantiation(implemented_by="vqc/ledger.yaml + ledger_guards.py (the descent-debt ledger)"),
    "C9": Instantiation(ledger_id="governed-surface"),  # the file-classification statute rides the governed-surface enumeration debt
    # -- Doctrines -----------------------------------------------------------
    "D1": Instantiation(implemented_by="the HOMES tier ladder (S/L/T/O) in canonical_homes.py + the home_guards rung primitives"),
    "D2": Instantiation(implemented_by="home_guards.assert_routes_through / assert_idiom_implies_route + the tree-wide fences"),
    # Phase 1 (2026-07-26): TRANSITION.md §3.1(a) proposed home_guards.assert_derives. It is NOT
    # named here — it has ZERO callers, so pointing D3 at it would re-create the vacuity this whole
    # clause exists to remove (the referent resolver checks that a symbol EXISTS, not that anything
    # invokes it). Named instead: the checks that actually run. The spec probe's
    # `derive-dont-enumerate` idioms scan every spec document for registry membership restated as
    # prose, and the D25 channel fence does the same for every agent-facing channel.
    "D3": Instantiation(implemented_by="tests/guards/spec_probe.py FACT_IDIOMS (the derive-dont-enumerate idioms) + tests/guards/test_bb_spec_strata.py + home_guards.assert_not_restated_in_channels + tests/guards/homes/channels.py"),
    "D4": Instantiation(implemented_by="test_bb_canonical_homes conformance tests (filler-pool, no-self-score) + test_bb_canon shape witnesses"),
    "D5": Instantiation(implemented_by="tests/guards/dag.py (the adjacency statute) + test_bb_dag.py"),
    "D6": Instantiation(implemented_by="tests/sweep/test_bb_expand_golden.py (the one identity blanket)"),
    "D7": Instantiation(implemented_by="the load-bearing suite + per-test witnesses (test_bb_canon, test_bb_guard_engine, test_bb_vocabulary/dead_code); full FAULTS corpus is future descent (B8)"),
    "D8": Instantiation(implemented_by="witness/negative cases: test_bb_canon.test_bad_article_fails_loud, test_bb_guard_engine negatives, the B13 witnesses; the born-with-witnesses gate is future (B8)"),
    "D9": Instantiation(implemented_by="tests/guards/test_bb_nuisance.py (the randomized nuisance fixture, VQC B9)"),
    # Phase 1 (2026-07-26): the three strata collapsed to intent, so D10 no longer discharges
    # through a generated facts stratum. It discharges through the anti-Goodhart clause it always
    # demanded and never had: the independent executable divergence probe plus the DERIVED status.
    "D10": Instantiation(implemented_by="tests/guards/spec_probe.py (the divergence probe + derive_status) + tests/guards/test_bb_spec_strata.py"),
    "D11": Instantiation(implemented_by="standing order: spec.md router + vqc/adoption.md (audit-rung judgment; no deterministic guard by design)"),
    # Phase 1 (2026-07-26): the DESIGN stratum was D12's mechanism and it is going away, so the
    # doctrine's replacement mechanism (§3.8) is named — a temporary plan document cited by
    # `alignment` ledger entries which agents drain and which is deleted when empty. TRANSITION.md
    # is the first instance; ledger_guards is what holds the entries' shape and anti-guards honest.
    "D12": Instantiation(implemented_by="tests/guards/ledger_guards.py + tests/guards/test_bb_ledger.py over the vqc/ledger.yaml alignment entries (the temporary-plan mechanism; TRANSITION.md is the first plan) + tests/guards/test_bb_spec_strata.py status-from-debts"),
    "D13": Instantiation(implemented_by="tests/guards/test_bb_agents_md.py + regen.AGENTS_BLOCKS (the boot-surface budget + byte-equality guard, VQC B11)"),
    # Re-pointed 2026-09-24 (rulings log row 70): corrections live in Jarvis, outside the tree, so
    # what D14 instantiates HERE is a correction's descent into code — the hooks, wired in
    # .claude/settings.json and driven by their acceptance matrix — and the boot surface's pointer
    # to the Jarvis homes (the AGENTS.md corrections line).
    "D14": Instantiation(implemented_by="tests/guards/test_bb_steering_hooks.py (the acceptance matrix over the two PreToolUse hooks, the corrections that descended into code) + AGENTS.md (the pointer to the Jarvis homes)"),
    # Re-pointed 2026-07-27 by the intent-only migration (TRANSITION.md §3.1): the docs these
    # rows named — spec/design/testing.md and spec/design/homes.md — were dissolved. The referents
    # FOLLOW the prose rather than being deleted with the file: D15/D17's numbers-as-data house law
    # landed in spec/intent.md §0.5, and D16's apparatus-vs-claim rubric landed in the
    # canonical_homes module docstring beside the guard that enforces it. D15/D17 stay PROSE-ONLY
    # sanctions (see below): they never pointed at a check, and pointing them at a .py file just
    # because their prose now lives in a docstring would be exactly the laundering the resolver
    # exists to catch — a docstring is still prose.
    "D15": Instantiation(implemented_by="spec/intent.md §0.5 numbers-are-data / mechanics-are-assertions (house law; empirical values recorded, never asserted)"),
    # The FIDELITY half gained a structural discharge 2026-08-12: before it, D16's
    # faithful-to-source clause was carried entirely by the clone gate, which grades sharing rather
    # than faithfulness — four undisclosed paper divergences survived a green suite that way.
    "D16": Instantiation(implemented_by="tests/guards/canonical_homes.py (the share-the-apparatus-never-the-claim rubric, in the module docstring) + test_bb_canonical_homes.test_no_unsanctioned_clones (sanctioned-clone statute) + test_bb_paper_stages.test_every_anchor_appears_exactly_once_in_the_vendored_paper (the anchored fidelity half) + test_bb_audits.test_the_audit_rung_partition_is_exact (the completeness rubric's residency)"),
    "D17": Instantiation(implemented_by="spec/intent.md §0.5 P-a at the test rung + the GPU-anchor hypothesis-neutral discipline"),
    "D18": Instantiation(implemented_by="test_bb_canonical_homes no-sub-module / clone discipline + home_guards defined-once (test-at-the-owning-scope)"),
    "D19": Instantiation(implemented_by="tests/guards/vocabulary.py VOCABULARY (banned spellings + enforced_at homes) + test_bb_vocabulary.py"),
    "D20": Instantiation(implemented_by="tests/guards/dead_code.py + test_bb_dead_code.py (structural reference triage + rationaled allow-list); context-plane triage reads tests/guards/skill_guards.py skill_usage_readings, whose bypass denominator is open debt (skill-bypass-denominator)"),
    "D21": Instantiation(implemented_by="tests/guards/suite_budget.py + test_bb_suite_budget.py (the suite-time meter + budget gate)"),
    "D22": Instantiation(implemented_by="tests/sweep/test_bb_expand_golden.py (an intentional rehash regenerates the golden with a reviewed per-node diff; the one-identity-blanket rationale is homed in cmt/tuning.py) + the no-runs-on-dirty-tree provenance hook"),
    "D23": Instantiation(ledger_id="audit-registry"),  # the corpus recurrence meter is an audit-registry resident; rows are the open debt
    "D24": Instantiation(implemented_by="cmt/sweep/expand.py use-time validation + fixture-corpus blankets (test_bb_expand_golden; sweeps/ choice-files never goldened)"),
    "D25": Instantiation(implemented_by="vqc/skills.yaml + tests/guards/skill_guards.py + tests/guards/test_bb_skills.py (the skill registry statute + usage meter); regen.COMPILED_CHANNELS + tests/guards/test_bb_channels.py (the multi-file channel compiler, byte-equality + non-vacuity); home_guards.assert_not_restated_in_channels + tests/guards/homes/channels.py (a channel hand-restating a registry is red)"),
    "D26": Instantiation(implemented_by="tests/guards/homes/scratch.py (the dev/ scratch-quarantine fence — no inbound reference from governed code); tripwire meters pending (front-matter scratch-tripwire)"),
    "D27": Instantiation(implemented_by="the private WikiTom transcript corpus + annotation store (outside any repo BY the doctrine's own design — transcripts carry keys); in-repo syntheses cite it from vqc/audits/*"),
    # Flipped implemented_by -> ledger_id 2026-07-27, in the SAME commit that applies A2's
    # `d29-marker-fence` row (the guard resolves ledger_id against the OPEN live ledger, so the
    # authoring branch could not point here without going red for a row it could not apply).
    # BUILT and not lost by the flip: spec/history.md (the per-repo history home, 17 records) +
    # tests/guards/history_carveout.py CARVE_OUTS + test_bb_history_carveout.py (the D19 carve-out
    # list). NOT built: the marker FENCE — Tom ruled it out of scope for this transition
    # (TRANSITION.md §3.2/§3.8), which is what the debt row records.
    "D29": Instantiation(ledger_id="d29-marker-fence"),
    "D30": Instantiation(implemented_by="cmt/lifecycle.py WIP (the tag registry) + tests/guards/test_bb_wip.py (the no-inbound-dependency import fence, D5 AST idiom) + cmt.sweep.expand._refuse_wip_axes (the dynamic-import runtime gate); the tagged-fraction meter is recorded as data by the fence file"),
    # 2026-07-27: `spec_probe.KNOWN_DIVERGENCES` DROPPED from this row. The intent-only migration
    # closed the gap it inverted, so the baseline is empty — and an empty sized registry is exactly
    # what the referent resolver's non-vacuity rule calls red. That is the rule working, not a
    # regression: an anti-guard whose gap is closed has stopped being evidence that D31 is enforced,
    # and leaving it named would discharge `no-persistent-red` against a collection with no rows.
    # ProseOnlySanction is still populated and still inverts a real gap, so D31 keeps a live
    # anti-guard referent. If the baseline is ever re-populated, name it here again.
    "D31": Instantiation(implemented_by="tests/guards/ledger_guards.py (the anti-guard schema — resolution 3) + test_bb_adoption_conformance.py PROSE_ONLY_SANCTIONS (a live anti-guard inverting a real gap); the red-streak meter over the suite history store is pending (front-matter event-ledger-meters)"),
}


def _binding_codes() -> set[str]:
    """The binding-article code set, DERIVED from CANON: every live ideal + doctrine (axioms are
    premises, not instantiated; a tombstone binds nothing). All bind per vqc/adoption.md (every
    applies_when condition holds)."""
    return {a.code for a in CANON if a.kind in ("ideal", "doctrine") and not a.retired}


# ---------------------------------------------------------------------------
# (a) Citation chain complete.
# ---------------------------------------------------------------------------


def test_citation_chain_is_complete() -> None:
    """Every CANON ``serves`` reference resolves to an existing article of a strictly higher tier —
    the authority chain, aggregated as the final gate (the per-article form is test_bb_canon).
    One sanctioned same-tier edge (v4 kernel): a facet ideal serves C1 ``one-home``."""
    violations: list[str] = []
    for article in CANON:
        for target_name in article.serves:
            target = by_name.get(target_name)
            is_facet_edge = (
                article.kind == "ideal" and target_name == "one-home" and article.name != "one-home"
            )
            if target is None:
                violations.append(f"{article.code} serves unknown {target_name!r}")
            elif target.retired:
                violations.append(f"{article.code} serves the tombstone {target.code}")
            elif target.tier >= article.tier and not is_facet_edge:
                violations.append(
                    f"{article.code} (tier {article.tier}) serves {target.code} "
                    f"(tier {target.tier}) — must point strictly upward"
                )
    assert not violations, f"citation chain broken: {violations}"


# ---------------------------------------------------------------------------
# (b) No orphan statutes.
# ---------------------------------------------------------------------------


def test_homes_rows_cite_resolvable_articles() -> None:
    unresolved = sorted({h.cites for h in HOMES} - set(by_name))
    assert not unresolved, f"HOMES rows cite unknown CANON articles: {unresolved}"


def test_ledger_entries_resolve() -> None:
    """Every ledger entry cites known article ids and (where present) an anti_guard that resolves to
    a live callable — no dangling statute back-reference."""
    for entry in load_ledger():
        cites = entry.get("cites", [])
        unknown = sorted(set(map(str, cites)) - KNOWN_ARTICLE_IDS)
        assert not unknown, f"ledger entry {entry['id']!r} cites unknown ids: {unknown}"
        if entry.get("anti_guard"):
            resolve_anti_guard(entry["anti_guard"])  # raises on a dangling ref


# ---------------------------------------------------------------------------
# (c) Every binding doctrine instantiated or carried as debt.
# ---------------------------------------------------------------------------


def test_every_binding_article_has_an_instantiation() -> None:
    """The INSTANTIATION map covers EXACTLY the binding ideals + doctrines (derived from CANON) —
    a new binding article without a row, or a stale row for a deleted article, goes red."""
    expected = _binding_codes()
    got = set(INSTANTIATION)
    assert got == expected, (
        f"instantiation map does not match the binding articles: "
        f"missing={sorted(expected - got)}, extra={sorted(got - expected)}"
    )


def test_ledger_carried_doctrines_reference_open_entries() -> None:
    """A doctrine carried as debt (``ledger_id``) must reference an OPEN ledger entry — the
    'carried as explicit ledger descent entry' half of the Adoption clause, held honest."""
    open_ids = {str(e["id"]) for e in load_ledger()}
    for code, inst in INSTANTIATION.items():
        if inst.ledger_id:
            assert inst.ledger_id in open_ids, (
                f"{code} is carried as ledger debt {inst.ledger_id!r}, which is not an OPEN "
                f"vqc/ledger.yaml entry (instantiate it, or open the entry)"
            )


# ---------------------------------------------------------------------------
# (d) Non-vacuity: every instantiation resolves to a check that actually runs (§3.1(b)).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProseOnlySanction:
    """An article whose ``implemented_by`` resolves ONLY to statute prose — no ``.py`` file, no
    code symbol — recorded rather than tolerated (D31 resolution 3).

    Its paired test is an ANTI-GUARD: it asserts the article is STILL prose-only, so the commit
    that gives it an executable referent turns the row red and forces its deletion at the point of
    fix. TRANSITION.md §3.1(a) re-points D15/D16/D17 during Phase 1; this list is the worklist."""

    code: str
    since: str
    rationale: str

    def __post_init__(self) -> None:
        for name in ("code", "since", "rationale"):
            if not getattr(self, name):
                raise ValueError(f"ProseOnlySanction {self.code!r}: {name!r} must be non-empty")


# Dated, rationaled, ONLY-SHRINKS. Found by the referent resolver on 2026-07-26; every row is
# asserted to still hold, so none of them can be quietly "fixed" without clearing the sanction.
PROSE_ONLY_SANCTIONS: tuple[ProseOnlySanction, ...] = (
    ProseOnlySanction(
        code="D11",
        since="2026-07-26",
        rationale=(
            "the row itself declares 'audit-rung judgment; no deterministic guard by design' — "
            "D11's own artifact is the rulings statute, which is prose an agent obeys, not a "
            "check. This is the one sanction that may be permanent; the rest are Phase 1 work."
        ),
    ),
    ProseOnlySanction(
        code="D15",
        since="2026-07-26",
        rationale=(
            "points at the numbers-are-data house law only — prose. RE-POINTED 2026-07-27 by the "
            "intent-only migration (spec/design/testing.md §13.2 was dissolved; the law now lives "
            "in spec/intent.md §0.5), and deliberately still prose-only. No executable check for "
            "'no golden value on an empirical output' exists in the tree — building one is a guard "
            "over test sources, real work rather than a re-point. Naming the module docstring the "
            "prose could have been folded into, purely because a .py path resolves as executable, "
            "would be the laundering the resolver exists to catch. Carried by the "
            "adoption-map-prose-only-referents ledger entry."
        ),
    ),
    ProseOnlySanction(
        code="D17",
        since="2026-07-26",
        rationale=(
            "points at P-a applied at the test rung (spec/intent.md §0.5, which absorbed the "
            "dissolved testing.md §13.2 prose in the 2026-07-27 intent-only migration) — prose, "
            "and surviving both the facts deletion and the design deletion. Same disposition and "
            "same reason as D15 above: held, not cleared, because the check that would discharge "
            "it does not exist yet."
        ),
    ),
    ProseOnlySanction(
        code="D27",
        since="2026-07-26",
        rationale=(
            "names NO resolvable referent at all: the corpus lives outside any repo by the "
            "doctrine's own design, and 'vqc/audits/*' is a glob with no extension. The strongest "
            "vacuity finding in the map — D27 discharges against something the tree cannot see."
        ),
    ),
)

_SANCTIONED_CODES: frozenset[str] = frozenset(s.code for s in PROSE_ONLY_SANCTIONS)

_IMPLEMENTED_CODES: tuple[str, ...] = tuple(
    code for code, inst in INSTANTIATION.items() if inst.implemented_by
)


@pytest.mark.parametrize("code", _IMPLEMENTED_CODES)
def test_instantiation_referents_resolve(code: str) -> None:
    """Every referent an ``implemented_by`` string NAMES must exist: a repo path must be a real
    file, and a dotted ``module.symbol`` whose module is real must have that symbol. A stale
    referent is a conformance row discharging an article against something that is gone."""
    _, unresolvable = resolve(INSTANTIATION[code].implemented_by)
    assert not unresolvable, (
        f"{code} names referents that do not resolve: {[r.text for r in unresolvable]} — the "
        f"article is discharged against machinery that is not there"
    )


@pytest.mark.parametrize("code", _IMPLEMENTED_CODES)
def test_instantiation_is_non_vacuous(code: str) -> None:
    """The ``"lol"`` case: an ``implemented_by`` string that names NOTHING resolvable discharges
    its article with free text. A conformance check that can pass over nothing is not a check."""
    resolved, _ = resolve(INSTANTIATION[code].implemented_by)
    if code in _SANCTIONED_CODES and not resolved:
        return  # covered by the still-prose-only anti-guard below
    assert resolved, (
        f"{code}.implemented_by names no resolvable referent — no file, no symbol, no registry. "
        f"Free text is not an instantiation ({INSTANTIATION[code].implemented_by!r})"
    )


@pytest.mark.parametrize("code", _IMPLEMENTED_CODES)
def test_instantiation_names_executable_machinery(code: str) -> None:
    """An article is discharged by something that RUNS — a ``.py`` file or a code symbol — not by
    a paragraph. Known prose-only articles are sanctioned and covered by the anti-guard."""
    if code in _SANCTIONED_CODES:
        pytest.skip(f"{code} is a recorded prose-only sanction (see the anti-guard)")
    resolved, _ = resolve(INSTANTIATION[code].implemented_by)
    executable = [r for r in resolved if r.executable]
    assert executable, (
        f"{code}.implemented_by resolves only to statute prose "
        f"({[r.target for r in resolved]}) — no executable referent. Re-point it at the check "
        f"that enforces it, or add a dated ProseOnlySanction row saying why it cannot be."
    )


@pytest.mark.parametrize(
    "sanction", PROSE_ONLY_SANCTIONS, ids=[s.code for s in PROSE_ONLY_SANCTIONS]
)
def test_prose_only_sanction_still_holds(sanction: ProseOnlySanction) -> None:
    """The ANTI-GUARD (D31 resolution 3): each sanctioned article must STILL resolve to no
    executable referent. Giving it one — which Phase 1 does for D15/D16/D17 — turns this red and
    forces the sanction's deletion in the same commit."""
    inst = INSTANTIATION.get(sanction.code)
    assert inst is not None and inst.implemented_by, (
        f"{sanction.code} is sanctioned as prose-only but no longer carries an implemented_by "
        f"row — delete the stale sanction (recorded {sanction.since})"
    )
    resolved, _ = resolve(inst.implemented_by)
    executable = [r.target for r in resolved if r.executable]
    assert not executable, (
        f"{sanction.code} NOW names executable machinery ({executable}) — delete its "
        f"ProseOnlySanction row in this commit (a sanction that has stopped being true is a dead "
        f"ledger entry; D31 anti-Goodhart)"
    )


def test_prose_only_sanctions_are_binding_articles() -> None:
    """A sanction may only exempt an article that actually binds — an exemption for a non-existent
    code is an exemption nothing checks."""
    stray = sorted(_SANCTIONED_CODES - _binding_codes())
    assert not stray, f"PROSE_ONLY_SANCTIONS names non-binding articles: {stray}"
    dupes = [s.code for s in PROSE_ONLY_SANCTIONS]
    assert len(dupes) == len(set(dupes)), f"duplicate ProseOnlySanction codes: {dupes}"


@pytest.mark.parametrize("kind", REFERENT_KINDS, ids=[k.id for k in REFERENT_KINDS])
def test_referent_kind_matches_its_witness(kind: ReferentKind) -> None:
    """D4/D8 at the row: the resolver's own registry is parametrized from itself, and each kind
    detects the spelling it was added for."""
    assert kind.pattern.search(kind.witness), (
        f"referent kind {kind.id!r} does not match its witness {kind.witness!r}"
    )


@pytest.mark.parametrize("kind", REFERENT_KINDS, ids=[k.id for k in REFERENT_KINDS])
def test_referent_kind_rejects_its_counterexample(kind: ReferentKind) -> None:
    """D8 anti-Goodhart: a kind that matches prose with no referent in it would make every row
    resolve, restoring the vacuity this suite exists to remove."""
    assert not kind.pattern.search(kind.counterexample), (
        f"referent kind {kind.id!r} matches its counterexample {kind.counterexample!r} — it is a "
        f"tautology, so 'resolves' would mean nothing"
    )


def instantiation_referents_still_prose_only() -> None:
    """Ledger ANTI-GUARD (D31 resolution 3): binding articles are still discharged by prose alone.

    Referenced as ``anti_guard`` by the ``adoption-map-prose-only-referents`` ledger entry, so the
    commit that re-points the last one (Phase 1's job for D15/D16/D17) without clearing the entry
    goes red at the point of fix."""
    assert PROSE_ONLY_SANCTIONS, (
        "PROSE_ONLY_SANCTIONS is empty — every binding article now names executable machinery, so "
        "clear the `adoption-map-prose-only-referents` ledger entry in this commit"
    )
    still = [
        s.code
        for s in PROSE_ONLY_SANCTIONS
        if not [r for r in resolve(INSTANTIATION[s.code].implemented_by)[0] if r.executable]
    ]
    assert still, (
        "no sanctioned article resolves to prose alone any more — the gap this entry records is "
        "closed; graduate the entry and delete the sanctions"
    )


def test_referent_resolution_is_recorded() -> None:
    """The resolver's reading over the whole map, as DATA (D15) — the Phase 1 re-point worklist."""
    lines: list[str] = []
    for code in _IMPLEMENTED_CODES:
        resolved, unresolvable = resolve(INSTANTIATION[code].implemented_by)
        executable = [r for r in resolved if r.executable]
        lines.append(
            f"  {code:<4} referents={len(resolved):<2} executable={len(executable):<2} "
            f"unresolvable={len(unresolvable)}"
        )
    print("instantiation referent resolution:\n" + "\n".join(lines))


def test_conformance_result_is_recorded() -> None:
    """The meta-check's result, as data (the campaign's final gate summary): counts by discharge
    kind. Recorded, not asserted-on beyond completeness (numbers-as-data, D15)."""
    implemented = [c for c, i in INSTANTIATION.items() if i.implemented_by]
    debt = [c for c, i in INSTANTIATION.items() if i.ledger_id]
    assert len(implemented) + len(debt) == len(_binding_codes())
    print(
        f"adoption conformance: {len(_binding_codes())} binding articles — "
        f"{len(implemented)} instantiated, {len(debt)} carried as ledger debt ({debt})"
    )
