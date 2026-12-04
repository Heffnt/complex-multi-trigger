"""The spec-strata guards (VQC B10; doctrines D10 `stratified-spec`, D11 `intent-outranks-code`,
D12 `reconcile-to-spec`).

**The spec is INTENT ONLY** (TRANSITION.md §3.1, landed 2026-07-27). It lives in one document,
``spec/intent.md`` (legacy §0): why the system is shaped this way.

There is no design stratum. It was dissolved because a design document restates decidable claims
about registries — counts, member lists, contract shapes, schema fields, file paths — and every such
claim drifts on the first edit while reading as authoritative. Per-home intent moved into the module
docstring of the home that owns it (anchored by ``HOMES``), and the decidable claims were DELETED
rather than generated, because the registry that owns a claim is the answer to it. Genuinely
cross-cutting intent stayed in the one document, since co-locating it would have duplicated it
across many modules.

There is no facts stratum either: it was deleted in TRANSITION.md §3.1 Phase 1, because a document
generated from the code and then read as spec is a decidable claim a reader cannot tell from intent.
A fact about the code lives in the registry that owns it, or is compiled into the channel that needs
it (D25 — ``tests/guards/test_bb_channels.py``).

``spec.md`` itself is a one-page **router** (title + strata explanation + a legacy-section → home
table). The section-number citations it once resolved are gone — the deliberate tree-wide pass
deleted them and ``tests/guards/test_bb_spec_citations.py`` keeps them gone — so the table survives
as a RESOLUTION MAP for text written before that pass (commits, issues, paper drafts), not as a
live index. It is still asserted complete below: a partial map would silently mis-route a reader
of the old text, which is worse than no map at all.

These guards assert four things the surviving stratum must hold:

1. **Front-matter parses** on every probed spec doc — a malformed or missing block is red (C3).
2. **Status is DERIVED, not declared** (D10 anti-Goodhart; TRANSITION.md §3.1). The status is
   computed by :func:`tests.guards.spec_probe.derive_status` from (a) an **independent executable
   divergence probe** over the document body and (b) the open-debt list. A declared ``status:``
   line, where one is still present, is a *rendering* of that computed value and is held equal to
   it (C6) — it is no longer an assertion the document makes about itself.
3. **Debts resolve** — every id in a doc's ``debts`` is an OPEN ``vqc/ledger.yaml`` entry.
4. **Citations resolve** (extends the B4 citation-chain checker onto the spec surface): every
   ``P-x`` intent-principle citation resolves to the frozen 7-member set P-a..P-g, and every CANON
   article code in the migrated home-discipline prose resolves to a live article.

Plus a router shape check: ``spec.md`` is small and carries the table of contents.

**What changed here, and the D7 evidence for it.** The old ``test_status_is_derived_from_debts``
asserted only ``status == 'aligned'`` ⟺ ``debts == []`` — a *self-consistency* check over two
hand-written fields, which all twelve docs satisfied while four of them were factually wrong.
Its claim is preserved and strictly strengthened: ``derive_status`` returns ``aligned`` only when
the debt list is empty and ``ahead`` only when it is not, so the biconditional still holds, and the
new equality additionally pins the value against evidence the document cannot author. ``status``
also becomes an OPTIONAL front-matter field, because a derived value is not something a document
declares — the equality test covers the whole enum where the old membership assert covered only
its shape, so nothing that was covered is uncovered.

**The divergence baseline is now empty** (§3.4 / D31, resolution 3). When the probe landed it found
fact-shaped prose in all twelve live documents, so every declared ``aligned`` disagreed with its
derived status. That gap was recorded — never silenced — as
:data:`tests.guards.spec_probe.KNOWN_DIVERGENCES`: a dated, rationaled, only-shrinking baseline
whose paired test asserted **the divergence still exists**, so the commit that fixed a document's
prose would turn that row red and force its deletion at the point of fix. The intent-only migration
closed the gap for every row at once (the design docs are gone; ``spec/intent.md`` was rewritten to
carry no fact-shaped idiom and declares no ``status``), so the baseline is empty, its parametrized
anti-guard has no rows left to assert, and the paired ledger entry graduates in the same change.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.guards.canonical_homes import Home
from tests.guards.home_guards import REPO_ROOT
from tests.guards.homes.spec_probe import HOMES_spec_probe
from tests.guards.ledger_guards import load_ledger
from tests.guards.spec_probe import (
    FACT_IDIOMS,
    KNOWN_DIVERGENCES,
    KNOWN_DIVERGENT_DOCS,
    STATUS_VALUES,
    FactIdiom,
    KnownDivergence,
    body_offset,
    derive_status,
    doc_id,
    format_report,
    probe_document,
    probed_docs,
)

SPEC_DIR = REPO_ROOT / "spec"
ROUTER = REPO_ROOT / "spec.md"

# The frozen intent principles (P-a..P-g), anchored here as the resolvable set — the same
# set ``ledger_guards.KNOWN_ARTICLE_IDS`` builds for `cites`.
INTENT_PRINCIPLES: frozenset[str] = frozenset(f"P-{c}" for c in "abcdefg")

# A `P-<letter>` citation, NOT preceded by a letter (so "NP-hard" is not a citation) and standing
# as a whole token (so "P-equivalence" is not one either). Lenient by design (D-note: only P-x
# forms are checked; a §N.M spec cross-ref resolves through the router and is not parsed here).
_P_CITE = re.compile(r"(?<![A-Za-z])P-([a-z])\b")

# The prose whose principles VQC B14 dissolved into CANON citations: every article-code token
# (`A#`/`C#`/`D#`) in it must resolve to a CANON article.
#
# **Retargeted 2026-07-27 (D7: the claim MOVED, it was not dropped).** The two docs this check
# covered — `spec/design/testing.md` and `spec/design/homes.md` — were dissolved by the intent-only
# migration (TRANSITION.md §3.1). The testing prose's surviving intent is `spec/intent.md` §0.5,
# which cites the constitution in words rather than by code and so carries no citation to dangle;
# the homes prose landed in the `canonical_homes` MODULE DOCSTRING, article codes and all, so that
# is where the same dangling-citation failure is now reachable. The check follows it there and adds
# a non-vacuity assert, because a retarget onto prose that happens to contain no codes would be a
# check passing over nothing.
#
# The scan is SCOPED to that one docstring for the same reason it was scoped before: other prose
# in the tree uses `A4`/`A6`-style DOMAIN identifiers (info-demand ladder rungs, engine skeleton
# labels) that are not citations, and a tree-wide scan would false-positive on those.
_CANON_CITING_MODULE: str = "tests/guards/canonical_homes.py"
_CANON_CODE = re.compile(r"\b([ACD][1-9][0-9]?)\b")

_FM_OPEN = "<!--\n"
_FM_CLOSE = "\n-->\n"


def _strata_docs() -> list[Path]:
    """Every doc that must carry front-matter: the probed spec surface.

    Routes through :func:`tests.guards.spec_probe.probed_docs` (D2) — the guarded document set and
    the probed document set are the SAME set by construction, so a doc cannot be added to one and
    missed by the other. That function fails loud when the intent anchor is missing or empty."""
    return list(probed_docs())


def _parse_front_matter(path: Path) -> dict[str, Any]:
    """The leading HTML-comment YAML block. Fails loud (C3) on a missing/malformed block or a
    missing required field."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith(_FM_OPEN), (
        f"{path.relative_to(REPO_ROOT)} must open with an HTML-comment front-matter block "
        f"({_FM_OPEN!r}...) — found {text[:20]!r}"
    )
    close = text.index("-->")
    inner = text[len(_FM_OPEN) : close]
    parsed = yaml.safe_load(inner)
    assert isinstance(parsed, dict), f"{path.relative_to(REPO_ROOT)} front-matter is not a mapping"
    for field in ("sections", "updated", "debts"):
        assert field in parsed, (
            f"{path.relative_to(REPO_ROOT)} front-matter is missing required field {field!r}"
        )
    assert isinstance(parsed["sections"], list) and parsed["sections"], (
        f"{path.relative_to(REPO_ROOT)}: sections must be a non-empty list of legacy §-numbers"
    )
    assert isinstance(parsed["debts"], list), (
        f"{path.relative_to(REPO_ROOT)}: debts must be a list (empty when aligned)"
    )
    # `status` is OPTIONAL: it is a DERIVED value (see `derive_status`), so a document that omits
    # it simply has no rendering of the derivation. Where present, its VALUE — not merely its
    # membership in the enum — is pinned by `test_status_is_derived_not_declared`.
    if "status" in parsed:
        assert parsed["status"] in STATUS_VALUES, (
            f"{path.relative_to(REPO_ROOT)}: status must be one of {list(STATUS_VALUES)}, got "
            f"{parsed['status']!r}"
        )
    return parsed


def _doc_body(path: Path) -> str:
    """The doc content after its front-matter block.

    Routes through :func:`tests.guards.spec_probe.body_offset` (D2) — "where does the body start"
    is the probe's independence boundary and is spelled once, there. A second hand-rolled
    front-matter split here could drift and quietly let the citation checkers read a declaration."""
    text = path.read_text(encoding="utf-8")
    return text[body_offset(text) :]


def _ids() -> list[str]:
    return [str(p.relative_to(SPEC_DIR)) for p in _strata_docs()]


@pytest.mark.parametrize("path", _strata_docs(), ids=_ids())
def test_front_matter_parses(path: Path) -> None:
    """Every intent/design doc carries a well-formed front-matter block with the four fields."""
    _parse_front_matter(path)


@pytest.mark.parametrize("path", _strata_docs(), ids=_ids())
def test_declared_debts_are_open_ledger_entries(path: Path) -> None:
    """Every id in a doc's ``debts`` is an OPEN ``vqc/ledger.yaml`` entry — a closed or unknown
    debt cannot hold a document non-aligned."""
    fm = _parse_front_matter(path)
    open_ids = {str(e["id"]) for e in load_ledger()}
    for debt in fm["debts"]:
        assert str(debt) in open_ids, (
            f"{path.relative_to(REPO_ROOT)} cites debt {debt!r} which is not an open "
            f"vqc/ledger.yaml entry (a closed/unknown debt cannot hold a doc non-aligned)"
        )


@pytest.mark.parametrize("path", _strata_docs(), ids=_ids())
def test_status_is_derived_not_declared(path: Path) -> None:
    """D10 anti-Goodhart, discharged: a declared ``status`` must EQUAL the value derived from the
    independent divergence probe plus the open-debt list.

    The old check compared a hand-written ``status`` against a hand-written ``debts`` — two fields
    the same author wrote in the same edit, which is why all twelve documents passed it while four
    were wrong. The derivation's probe half reads only the document BODY and cannot see either
    field, so ``aligned`` is now falsifiable.

    Documents in :data:`KNOWN_DIVERGENCES` are excluded here and covered by
    :func:`test_known_divergence_still_diverges`, which asserts the gap *still exists* (D31
    resolution 3) rather than tolerating a red suite while Phase 1/2 migrates the prose."""
    if doc_id(path) in KNOWN_DIVERGENT_DOCS:
        pytest.skip(f"{doc_id(path)} is a recorded known divergence (see the anti-guard)")
    fm = _parse_front_matter(path)
    derived = derive_status(path, fm["debts"])
    if "status" not in fm:
        return  # no rendering of the derived value; nothing to hold equal
    n_findings = len(probe_document(path))
    assert fm["status"] == derived, (
        f"{path.relative_to(REPO_ROOT)}: declared status {fm['status']!r} but the derivation says "
        f"{derived!r} (probe findings={n_findings}, debts={fm['debts']!r}). `status` is DERIVED — "
        f"fix the prose or the debts, never the declaration"
    )


@pytest.mark.parametrize(
    "known", KNOWN_DIVERGENCES, ids=[k.doc for k in KNOWN_DIVERGENCES]
)
def test_known_divergence_still_diverges(known: KnownDivergence) -> None:
    """The ANTI-GUARD (D31 resolution 3, xfail-strict semantics): each recorded divergence must
    STILL exist. The commit that migrates a document's fact-shaped prose — or that honestly
    restates its ``status`` — turns this red, forcing the baseline row's deletion at the point of
    fix. The baseline only shrinks."""
    path = REPO_ROOT / known.doc
    assert path.is_file(), f"{known.doc} is baselined but does not exist — delete the stale row"
    fm = _parse_front_matter(path)
    assert "status" in fm, (
        f"{known.doc} no longer declares a status, so there is nothing left to diverge — delete "
        f"its {KnownDivergence.__name__} row (recorded {known.since})"
    )
    derived = derive_status(path, fm["debts"])
    findings = probe_document(path)
    assert fm["status"] != derived, (
        f"{known.doc} NO LONGER DIVERGES: declared {fm['status']!r} == derived {derived!r} "
        f"({len(findings)} probe findings). Delete its KNOWN_DIVERGENCES row in this commit — a "
        f"baseline entry that has stopped being true is a dead ledger entry (D31 anti-Goodhart)."
    )


def test_divergence_baseline_covers_only_probed_docs() -> None:
    """Every baselined document is one the probe actually covers — a baseline row for a document
    outside the probed set would be an exemption nothing checks."""
    probed = {doc_id(p) for p in probed_docs()}
    stray = sorted(KNOWN_DIVERGENT_DOCS - probed)
    assert not stray, f"KNOWN_DIVERGENCES names documents the probe does not cover: {stray}"


@pytest.mark.parametrize("path", _strata_docs(), ids=_ids())
def test_intent_citations_resolve(path: Path) -> None:
    """Every ``P-x`` intent-principle citation in a doc body resolves to the frozen set P-a..P-g
    (extends the B4 citation-chain checker into the design stratum). Lenient: only P-x forms are
    parsed — §N.M spec cross-refs resolve through the router table and are not checked here."""
    body = _doc_body(path)
    for m in _P_CITE.finditer(body):
        cite = f"P-{m.group(1)}"
        assert cite in INTENT_PRINCIPLES, (
            f"{path.relative_to(REPO_ROOT)} cites {cite!r}, which is not a frozen intent principle "
            f"(the set is {sorted(INTENT_PRINCIPLES)})"
        )


def test_canon_citations_resolve() -> None:
    """Every CANON article-code citation (`A#`/`C#`/`D#`) in the migrated home-discipline prose
    resolves to a live CANON article (extends the B4 citation-chain checker onto the prose that
    inherited the dissolved design stratum's citations). Routes through ``canon.by_code`` — the code
    list is spelled once, in CANON. Asserted NON-VACUOUS: prose with no codes in it would make this
    a check that passes over nothing."""
    import ast

    from tests.guards.canon import by_code

    module = REPO_ROOT / _CANON_CITING_MODULE
    docstring = ast.get_docstring(ast.parse(module.read_text(encoding="utf-8")))
    assert docstring, f"{_CANON_CITING_MODULE} has no module docstring to check"
    cited = sorted({m.group(1) for m in _CANON_CODE.finditer(docstring)})
    assert cited, (
        f"{_CANON_CITING_MODULE}'s docstring cites no CANON article code — this check would pass "
        f"over nothing. It inherited the home-discipline prose (C1/D2/D16) from the dissolved "
        f"design stratum; if that prose moved again, retarget this check with it (D7)"
    )
    for code in cited:
        assert code in by_code, (
            f"{_CANON_CITING_MODULE} cites {code!r}, which is not a CANON article code "
            f"— a dangling citation is red (C6)"
        )


# ---------------------------------------------------------------------------
# The divergence probe's own conformance suite (D4: parametrized FROM the registry, so idiom N+1
# is under test the moment it registers; D8: each row carries its own witnesses).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("idiom", FACT_IDIOMS, ids=[i.id for i in FACT_IDIOMS])
def test_idiom_matches_its_witness(idiom: FactIdiom) -> None:
    """Every ratchet row detects the laundering it was added for — an idiom that matches nothing
    is dead weight masquerading as coverage (C4)."""
    assert idiom.pattern.search(idiom.witness), (
        f"idiom {idiom.id!r} does not match its own witness {idiom.witness!r} — it cannot be "
        f"catching what it claims"
    )


@pytest.mark.parametrize("idiom", FACT_IDIOMS, ids=[i.id for i in FACT_IDIOMS])
def test_idiom_rejects_its_counterexample(idiom: FactIdiom) -> None:
    """D8 anti-Goodhart: a witness must be a fault, not a tautology. An idiom that also matches
    ordinary intent prose would force every document to ``amending`` forever and prove nothing."""
    assert not idiom.pattern.search(idiom.counterexample), (
        f"idiom {idiom.id!r} matches its counterexample {idiom.counterexample!r} — it is a "
        f"tautology, not a detector"
    )


def test_idiom_ids_are_unique() -> None:
    ids = [i.id for i in FACT_IDIOMS]
    assert len(ids) == len(set(ids)), f"duplicate FactIdiom ids: {ids}"


def test_probe_fails_closed_on_an_unterminated_front_matter(tmp_path: Path) -> None:
    """C3: a document whose body the probe cannot locate is RED, never silently clean. A probe
    that skips what it cannot parse reports 'aligned' over exactly the worst documents."""
    broken = tmp_path / "broken.md"
    broken.write_text("<!--\nstatus: aligned\n\n## 1. Scope\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="fail closed"):
        probe_document(broken)


def test_derive_status_is_amending_when_the_probe_finds_fact_shaped_prose(tmp_path: Path) -> None:
    """D10 anti-Goodhart, held DIRECTLY: fact-shaped prose forces ``status != aligned``, whatever
    the debt list says.

    **Why this test exists now (D7).** Until the intent-only migration this link was covered only
    INDIRECTLY, by ``test_known_divergence_still_diverges`` over a baseline of twelve dirty
    documents: the derivation was exercised because real documents happened to be full of
    fact-shaped prose. The migration cleaned every one of them, emptying the baseline — so the
    coverage would have evaporated as a side effect of fixing the prose, and the registered fault
    that disconnects ``derive_status`` from the probe would have gone unkilled. The claim is
    therefore re-homed onto the derivation itself, where it is strictly stronger: it holds with the
    baseline empty and does not depend on any live document being wrong."""
    doc = tmp_path / "dirty.md"
    doc.write_text(
        "<!--\nsections: ['§0']\nupdated: 2026-07-27\ndebts: []\n-->\n\n"
        "## 0. Intent\n\nThere are exactly four realizations.\n",
        encoding="utf-8",
    )
    _ALIGNED, _AHEAD, _AMENDING = STATUS_VALUES  # routed through the enum's one home (D2)
    assert probe_document(doc), "the probe found nothing in prose written to be fact-shaped"
    assert derive_status(doc, []) == _AMENDING
    assert derive_status(doc, ["some-open-debt"]) == _AMENDING, (
        "fact-shaped prose must dominate the debt list — otherwise a document could buy `ahead` "
        "by filing a debt instead of deleting the claim"
    )


def test_derive_status_reads_the_debt_list_when_the_prose_is_clean(tmp_path: Path) -> None:
    """The NULL CONTROL for the test above: with no fact-shaped prose, the derivation falls through
    to the debt list. Without this, an idiom set that matched EVERYTHING would pass the test above
    while making ``aligned`` unreachable for any document."""
    doc = tmp_path / "clean.md"
    doc.write_text(
        "<!--\nsections: ['§0']\nupdated: 2026-07-27\ndebts: []\n-->\n\n"
        "## 0. Intent\n\nThe instrument records what was done, and nothing it expects to find.\n",
        encoding="utf-8",
    )
    _ALIGNED, _AHEAD, _AMENDING = STATUS_VALUES  # routed through the enum's one home (D2)
    assert not probe_document(doc), "the probe flagged prose that carries no decidable claim"
    assert derive_status(doc, []) == _ALIGNED
    assert derive_status(doc, ["some-open-debt"]) == _AHEAD


def test_probe_findings_are_recorded() -> None:
    """The probe's output, as DATA (D15) — the Phase 1/2 prose-migration worklist. Nothing about
    the COUNT is asserted; only that the probe ran over a non-empty document set."""
    docs = probed_docs()
    assert docs, "the probe ran over no documents"
    print(format_report())


@pytest.mark.parametrize(
    "home", HOMES_spec_probe, ids=[h.name for h in HOMES_spec_probe]
)
def test_new_home_guards_pass(home: Home) -> None:
    """The two homes this change introduces are BORN FENCED (the standing order).

    Their rows live in ``tests/guards/homes/spec_probe.py`` and still need splicing into ``HOMES``
    in the orchestrator-owned ``tests/guards/canonical_homes.py`` (§6.2). Running them here keeps
    the fence live in the meantime; once spliced, ``test_bb_canonical_homes`` covers them and this
    test is deleted (its claim moves, it is not dropped — D7)."""
    home.run_guard()


def test_intent_doc_has_amendment_log() -> None:
    """The intent stratum records amendments (D10: intent is amended rarely, with a log)."""
    text = (SPEC_DIR / "intent.md").read_text(encoding="utf-8")
    assert "## Amendment log" in text, "spec/intent.md must carry an '## Amendment log' section"


def test_router_is_small_and_has_toc() -> None:
    """``spec.md`` is a one-page router — small, and carrying the complete legacy-section → home
    table that resolves text written before the citations were retired."""
    text = ROUTER.read_text(encoding="utf-8")
    n_lines = text.count("\n") + 1
    assert n_lines < 200, f"spec.md router grew to {n_lines} lines — it must stay a one-pager (<200)"
    assert "## Table of contents" in text, "spec.md router is missing its Table of contents"
    assert "| Section | Title | Stratum | File |" in text, (
        "spec.md router TOC must map legacy section numbers to the home that carries their intent"
    )
    # The router routes, it does not hold design content: no leftover top-level design sections.
    assert "## 3. The attack" not in text, "spec.md still holds design section content — it must route"
    # Every retired section still needs a row: the map's whole job is resolving pre-retirement text,
    # and a map with holes mis-routes such a reader more quietly than no map would.
    missing = [f"§{n}" for n in range(17) if f"| §{n} |" not in text]
    assert not missing, f"spec.md router TOC lost rows for {missing} — the resolution map has holes"
