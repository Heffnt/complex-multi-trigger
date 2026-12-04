"""The citation-registry statute guard — the THREE checks over :mod:`cmt.citations` (§4.7).

The registry replaced five hand-synced surfaces with one; these are the fences that keep it one.
Each check is a separate claim (D7 `claims-not-tests`), and each has its own witness fault in
``tests/faults/registry.py`` (D8 `detectors-born-with-witnesses`).

Why THREE and not two. The first two checks — every reference resolves, every row is referenced —
are structural and cheap, and neither can see the error class that was actually live in the tree:
``synghost/paper.toml`` recorded that its ported mechanism "is PRIOR WORK (Qi et al.'s Hidden Killer)
… NOT SynGhost's own novelty", making the ``synghost`` package a structural near-duplicate of
``hidden_killer_synbkd``. Both manifests resolved, both were referenced, and the tree still credited
two different papers for one mechanism. Check 3 is the fence for that.

Hypothesis-neutral: every assertion here is about the SHAPE of the credit graph, never about a
measurement (D17).
"""
from __future__ import annotations

import pytest

from cmt import citations


@pytest.fixture(scope="module")
def refs() -> tuple[citations.Reference, ...]:
    """The declared references, discovered once (the AST walk covers the whole ``cmt/`` tree)."""
    return citations.declared_citations()


# === check 1 — every reference resolves ========================================================


def test_every_declared_reference_resolves_to_a_live_row(
    refs: tuple[citations.Reference, ...],
) -> None:
    """CHECK 1. A consumer's ``paper = Citation("<slug>")`` names a slug the registry carries.

    A dangling slug is the one failure a plain string reference can have, and it is caught at
    registration too (:func:`cmt.citations.validate_citation`) — this is the tree-wide backstop that
    also covers consumers no registry resolves (the vendored ``nethook`` port, ``datagen``'s runtime
    model downloads)."""
    assert refs, "no `paper = Citation(...)` declarations were discovered at all"
    assert citations.unresolved_references(refs) == ()


# === check 2 — every row is referenced =========================================================


def test_every_registered_work_is_referenced_by_something(
    refs: tuple[citations.Reference, ...],
) -> None:
    """CHECK 2. An unreferenced row is dead weight on a live surface (C4 `live-tree`).

    This is what the manifest mechanism could not do at all: 14 probe ``paper.toml`` files were read
    by NOTHING — ``probe`` was not in ``_TOML_KINDS``, ``method_attribution("probe", …)`` raised, and
    ``derive_provides`` had no probe branch — and nothing was red."""
    assert citations.unreferenced_works(refs) == ()


# === check 3 — the cited work is the SOURCE of the implemented mechanism ========================


def test_no_consumer_cites_a_work_that_is_not_the_source(
    refs: tuple[citations.Reference, ...],
) -> None:
    """CHECK 3. Clause (a): a row declaring :attr:`~cmt.citations.Work.prior_art` is NOT the source
    of what CMT implements from it, so citing it as a source is red. Clause (b): two consumers
    declaring the same ``mechanism`` must name the same source work."""
    assert citations.mechanism_violations(refs) == ()


def test_synghost_is_adjudicated_against_hidden_killer() -> None:
    """Check 3's FIRST CASE, recorded so the adjudication cannot be silently undone.

    SynGhost (Findings of NAACL 2025) contributes multi-template pre-training-stage universality;
    the syntactic-rewrite trigger CMT actually ports — a whole-sentence constituency template, the
    STRUCTURE rather than any token — is Qi et al.'s Hidden Killer (ACL-IJCNLP 2021). So the
    ``synghost`` package cites ``hidden-killer-synbkd`` as its SOURCE and keeps ``synghost`` as a
    secondary (namesake) reference, and the ``synghost`` row records ``prior_art``."""
    syn = citations.work("synghost")
    assert syn.prior_art == "hidden-killer-synbkd"
    assert citations.work(syn.prior_art).identifier == "arxiv:2105.12400"
    declared = {
        r.path: r.citation
        for r in citations.declared_citations()
        if "poisoning/synghost/" in r.path
    }
    assert declared, "the synghost package declares no citation"
    for path, cit in declared.items():
        assert cit.work == "hidden-killer-synbkd", (path, cit)
        assert "synghost" in cit.also, (path, cit)
        assert cit.mechanism == "syntactic-rewrite", (path, cit)


def test_the_two_syntactic_rewrite_ports_credit_one_source() -> None:
    """The near-duplicate pair is now visibly one mechanism with one source — which is what makes
    the duplication reviewable rather than hidden behind two differently-worded citation strings."""
    sources = {
        r.citation.work
        for r in citations.declared_citations()
        if r.citation.mechanism == "syntactic-rewrite"
    }
    assert sources == {"hidden-killer-synbkd"}, sources


# === one source per consumer (the adjudications, and the two check-3 clauses) ==================
#
# THE `co_sources` SLOT IS GONE (Tom, 2026-08-19). It existed from 2026-08-15 to 2026-08-19 to let a
# consumer name a SECOND co-equal proposer, and this section carried four claims about it. What
# happened to each, stated so no coverage is lost by accident (D7):
#
#   * `test_the_co_source_slot_has_no_live_consumer_and_that_is_recorded` — DELETED. Its whole
#     subject was the slot's unconsumed state; with the field eliminated there is nothing to assert
#     and no way to state the claim at all. Elimination is the ladder's exit, so this is the
#     intended end of that claim, not a dropped one.
#   * `test_a_single_source_citation_is_unchanged_by_the_co_source_slot` — DELETED for the same
#     reason: it held "the new field is ADDITIVE", which is only a claim while the field exists.
#     What it protected — that `slugs` is `(work, *also)` — is now the DEFINITION of `slugs` and is
#     read by every check-1/check-2 assertion above.
#   * `test_a_slug_cannot_be_both_a_source_and_a_secondary_reference` — KEPT, narrowed to the
#     validator that survives (the source may not repeat in `also`). That validator predates the
#     slot; only its co-source siblings went with it.
#   * the two check-3 clause tests — KEPT, restored to their single-source form. Both clauses still
#     have a claim AND a witness fault; only the tuple they grade over collapsed to one slug.


def test_token_label_zscore_answers_to_z_defence_and_references_debite() -> None:
    """The 2026-08-17 SOURCE adjudication, recorded so it cannot be silently undone.

    **This claim REPLACES ``test_token_label_zscore_credits_both_independent_proposers_as_sources``
    and covers strictly more (D7).** From 2026-08-15 to 2026-08-17 the recipe declared DeBITE (Yan
    et al., ACL 2023) and Z-Defence (He et al., EMNLP 2023) as CO-EQUAL sources, and the old test
    fenced that. Tom's fidelity walkthrough reversed it: BITE is an ATTACK paper whose defense is a
    one-paragraph §6 byproduct with NO reference implementation (the BITE repo at the pinned commit
    contains no defense code), while Z-Defence supplies the mechanism, the §4.2.1 FRR/FAR evaluation
    and a public implementation — and the eleven anchored rows in ``cmt.methods.paper_stages`` are
    decomposed against Z-Defence's text, not BITE's. So ``spurious-correlation-defense`` is the
    SOURCE and ``debite`` is an ``also`` REFERENCE.

    What the old test protected has not lost coverage, it has changed polarity: it protected "the
    second work must not be silently demoted from source to reference"; this protects "the source
    must not be silently changed, and the reference must not be silently promoted". Both directions
    are asserted below, and the ``work``-vs-``also`` distinction — the thing the co-equal
    adjudication was really about — is still what carries the assertion. Both other registry checks
    stay GREEN through either error: the slugs resolve (check 1) and both rows are referenced
    (check 2). Only this claim can see which slot each sits in."""
    declared = {
        r.path: r.citation
        for r in citations.declared_citations()
        if "scan/papers/debite/" in r.path
    }
    assert declared, "the debite package declares no citation"
    for path, cit in declared.items():
        # The SOURCE is Z-Defence — and since 2026-08-19 there is no second source slot to hide a
        # co-equal claim in, so `work` alone is the whole answer to "whose mechanism is this".
        assert cit.work == "spurious-correlation-defense", (path, cit)
        # DeBITE is still CREDITED (check 2 counts it), but as a reference, never as a source.
        assert "debite" in cit.also, (path, cit)
        for slug in cit.slugs:
            assert citations.work(slug).slug == slug, (path, slug)


def test_a_slug_cannot_be_both_the_source_and_a_secondary_reference() -> None:
    """The constructor refuses the contradiction rather than recording it (C3 `fail-loud`).

    A work is either the SOURCE of what CMT implements or a secondary reference to it; declaring one
    slug as both states two incompatible things about it. Neither check 1 nor check 2 could see it —
    the slug resolves and the row is referenced — so the fence has to be at construction, which is
    also where the author is standing.

    NARROWED 2026-08-19 with the elimination of ``co_sources`` (Tom's ruling). This test previously
    exercised three constructor refusals, two of which were about the co-source slot (the primary
    repeated as a co-source; one slug declared both co-source and secondary) and went with it. The
    third — the one below — predates the slot and is the claim this test was named for."""
    with pytest.raises(ValueError):
        citations.Citation("debite", also=("debite",))
    # …and the ordinary shape is accepted, so the refusal above is not vacuous.
    assert citations.Citation("debite", also=("spurious-correlation-defense",)).slugs == (
        "debite", "spurious-correlation-defense",
    )


def test_check_three_grades_the_prior_art_clause_on_the_declared_source() -> None:
    """Clause (a): citing a work whose row records ``prior_art`` AS THE SOURCE is red.

    ``synghost`` is the live ``prior_art`` row and is used here as the fixture: it records that the
    syntactic-rewrite trigger CMT ports originates in Qi et al.'s Hidden Killer, so a consumer naming
    ``synghost`` as its source is crediting a work that did not propose the mechanism.

    RESTORED 2026-08-19 to its single-source form. From 2026-08-15 this test asserted the clause
    graded a ``sources`` TUPLE (so a co-source recording ``prior_art`` could not slip past); with
    ``co_sources`` eliminated the tuple is one slug and the clause is the one it always was. What is
    fenced is unchanged: a prior-art row cited as the source must be caught, and the message must
    name it."""
    ref = citations.Reference(
        path="cmt/methods/poisoning/fake/method.py",
        scope="",
        citation=citations.Citation("synghost"),
    )
    violations = citations.mechanism_violations((ref,))
    assert violations, "a prior-art row cited as THE SOURCE went ungraded"
    assert any("synghost" in reason for _where, reason in violations), violations
    # …and the correctly-credited form is green, so the claim is not satisfied by everything.
    ok = citations.Reference(
        path="cmt/methods/poisoning/fake/method.py",
        scope="",
        citation=citations.Citation("hidden-killer-synbkd", also=("synghost",)),
    )
    assert citations.mechanism_violations((ok,)) == ()


def test_check_three_duplicate_clause_keys_on_the_source_work() -> None:
    """Clause (b): two consumers declaring ONE ``mechanism`` must name the SAME source work.

    This is the near-duplicate-port failure check 3 was built for — two packages implementing one
    mechanism while crediting two different papers, which both other checks pass straight through.

    RESTORED 2026-08-19 to its single-source form (see the clause-(a) test above). The 2026-08-15
    version compared SOURCE SETS, so that ``{A}`` and ``{A, B}`` counted as a disagreement; with
    ``co_sources`` gone a source set is one work and the comparison is between two slugs."""
    one = citations.Reference(
        path="cmt/methods/scan/papers/x/paper.py", scope="",
        citation=citations.Citation("debite", mechanism="token-label-zscore"),
    )
    two = citations.Reference(
        path="cmt/methods/scan/papers/y/paper.py", scope="",
        citation=citations.Citation(
            "spurious-correlation-defense", mechanism="token-label-zscore",
        ),
    )
    assert citations.mechanism_violations((one, two)), (
        "two source works for one mechanism went green"
    )
    # …and the same pair agreeing on the source is green, so the claim is not vacuous.
    assert citations.mechanism_violations((two, two)) == ()


# === identifier consistency ====================================================================


def test_no_two_works_share_a_structured_identifier() -> None:
    """A structured identifier is CHECKABLE where the old free-text citation string was not.

    The failure this exists for: ONION's ``arxiv:2011.10369`` sat on 5 of the 54
    ``reference_repos/paper_links.md`` rows — RFTC (really ``arxiv:2505.23015``), the
    perturbation-discrepancy filter and the rare-token filter (both first-party constructions with
    NO source paper) and BadLLM-TG (really ``arxiv:2603.15692``) all inherited it, and the BadLLM-TG
    one was already PUBLISHED in ``THIRD_PARTY.md``."""
    assert citations.identifier_collisions() == {}


def test_an_absent_identifier_is_honest_not_invented() -> None:
    """A row with no verifiable identifier carries ``""`` — never a plausible-looking guess.

    Recorded as data (D15 `numbers-as-data`): the count is a finding about the registry's coverage,
    not a threshold to game."""
    unidentified = sorted(w.slug for w in citations.works() if not w.identifier)
    first_party = sorted(w.slug for w in citations.works() if w.category == "first-party")
    # every first-party construction is unidentified BY CONSTRUCTION (there is no external work)
    assert set(first_party) <= set(unidentified), (first_party, unidentified)


# === the row schema's own invariants ===========================================================


def test_every_cmt_info_record_the_registry_points_at_exists() -> None:
    """``cmt-info.md`` is the surviving D16 `claim-fidelity` record and §3.3's FIDELITY-DEMONSTRATED
    evidence, so a row pointing at a deleted one is red rather than silently unaudited."""
    assert citations.missing_cmt_info() == ()


def test_a_prior_art_row_names_a_live_row() -> None:
    """``prior_art`` is a slug, not free text — it must resolve, or check 3 grades against nothing."""
    for w in citations.works():
        if w.prior_art:
            assert citations.work(w.prior_art).slug == w.prior_art


def test_a_commit_pin_never_stands_without_its_repo() -> None:
    """The reference cache verifies a clone against ``repo_commit``; a pin with no ``repo_url`` is
    unverifiable by construction (enforced in :class:`~cmt.citations.Work`, asserted here)."""
    for w in citations.works():
        assert not (w.repo_commit and not w.repo_url), w.slug
        assert not (w.wikitom_sha256 and not w.wikitom_slug), w.slug
