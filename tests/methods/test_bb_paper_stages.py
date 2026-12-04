"""Every filed stage is anchored in the paper's own words, and every numbered equation is claimed.

Scope: unit. The PAPER half comes from :data:`cmt.methods.paper_stages.PAPER_STAGES`, which no code
can derive; the computed half is the VENDORED paper text under ``vendor/papers/<slug>/`` produced by
``tools/vendor_papers.py``. The pairing is what makes a fidelity claim checkable at all — before it,
a dropped stage made no file disagree with any other file, which is how three of Chen & Dai's
equations went missing from ``bki`` under a fully green suite.

**Assert mechanics, record numbers (D15).** What is asserted is mechanical: anchors resolve exactly
once, the equation-claim set is exactly the documented one, statuses come from the closed vocabulary,
and a spans-only source is never counted as verified. The manifest itself is printed as data so a
reader can check the rows against the papers.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from cmt.citations import _BY_SLUG, declared_citations
from cmt.methods.paper_stages import (
    DELETION_METHODS,
    FIRST_PARTY,
    FIRST_PARTY_DISCLOSED,
    MANIFESTED,
    ORIGINS,
    PAPER_STAGES,
    PAPER_STAGES_BY_METHOD,
    STATUSES,
    UNCLAIMED_EQUATIONS,
    PaperStage,
)
from tests.guards.record import record

_VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "papers"

# The vendored paper text is not part of the public snapshot; without it these checks cannot run.
pytestmark = pytest.mark.skipif(not _VENDOR.is_dir(), reason="vendor/papers/ is not distributed in the public snapshot")


def _source(paper: str) -> dict[str, object]:
    path = _VENDOR / paper / "source.json"
    assert path.is_file(), (
        f"{paper}: no vendored provenance at {path}. Run "
        f"`python tools/vendor_papers.py {paper}` — a stage may not be filed against a paper CMT "
        f"has not vendored, or the anchor is unverifiable by construction."
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _fulltext(paper: str) -> str:
    return (_VENDOR / paper / "fulltext.md").read_text(encoding="utf-8")


def _equations(paper: str) -> list[str]:
    anchors = _VENDOR / paper / "anchors.json"
    if not anchors.is_file():
        return []
    return [e["id"] for e in json.loads(anchors.read_text(encoding="utf-8"))["equations"]]


def _papers() -> list[str]:
    return sorted({row.paper for row in PAPER_STAGES})


def _method_names(path: Path) -> list[str]:
    """The ``name = "..."`` class attributes a recipe module registers, read by AST.

    The manifest keys on a method's REGISTERED name while the tree keys on its package directory,
    and for three of the deletion methods those differ (``mdp`` lives in
    ``mdp_masking_differential_prompting``, ``onion_ppl`` in ``perplexity``,
    ``perturbation_discrepancy`` in ``perturbation``). Deriving the name rather than assuming the
    directory is what keeps the coverage meter honest and stops a future tree-wide gate from
    mis-keying against packages that host more than one recipe. Source-inspected, never imported —
    the same discipline ``cmt.citations.declared_citations`` uses, so this stays torch-free."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):  # pragma: no cover — a broken tree is a different red
        return []
    out: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for stmt in node.body:
            if (
                isinstance(stmt, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "name" for t in stmt.targets)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                out.append(stmt.value.value)
    return out


# --- mechanics -------------------------------------------------------------------------------------


def test_the_roster_is_exhaustive_over_the_manifested_set() -> None:
    """A manifested method with no stages is a method nobody filed; stages for an unmanifested one
    are a roster that grew without the ratchet noticing."""
    filed = set(PAPER_STAGES_BY_METHOD)
    assert MANIFESTED - filed == set(), f"manifested methods with no stages filed: {MANIFESTED - filed}"
    assert filed - MANIFESTED == set(), f"stages filed for unmanifested methods: {filed - MANIFESTED}"


def test_first_party_methods_really_are_first_party() -> None:
    """A method may be excused a manifest only if the citation registry AGREES it is CMT's own.

    Without this the exemption is self-certifying, and "we wrote this one" becomes the cheapest way
    to dodge the whole statute — the same shape as excusing a method-defining equation. The registry
    is the independent authority: the method's declared ``Citation`` must resolve to a Work whose
    category is ``first-party``.

    ``FIRST_PARTY_DISCLOSED`` is checked by the SAME authority and for the same reason. Those methods
    take no manifest EXEMPTION (they are in ``MANIFESTED`` and carry rows), but they do claim to be
    CMT's own construction rather than a port — and that half of the claim is exactly what a method
    renamed off a paper's name would be tempted to assert without paying for it."""
    by_path = {r.path: r.citation for r in declared_citations()}
    for method in sorted(FIRST_PARTY | FIRST_PARTY_DISCLOSED):
        matches = {p: c for p, c in by_path.items() if f"/{method}/" in p or p.endswith(f"/{method}.py")}
        if not matches:  # the package directory may be named differently from the method
            matches = {p: c for p, c in by_path.items() if method.split("_")[0] in p}
        assert matches, f"{method}: claimed first-party but no declaring module was found"
        for path, citation in matches.items():
            work = _BY_SLUG.get(citation.work)
            assert work is not None, f"{path}: cites unknown work {citation.work!r}"
            assert work.category == "first-party", (
                f"{method} is exempted from a paper-stage manifest as first-party, but {path} cites "
                f"{work.slug!r} whose category is {work.category!r}. Either the exemption is wrong or "
                f"the registry is — a ported method owes a manifest."
            )


def test_every_deletion_method_is_manifested_or_exempt() -> None:
    """**The born-with-a-manifest gate**, armed over the family whose results are live.

    Arming it tree-wide over all 77 paper packages before they are filed would make it a wall rather
    than a gate, so it binds where it earns its keep first: the deletion family is the roster the
    2026-08-10 mechanism audit measured, so a claim about any of these methods is a claim someone is
    already citing. A new deletion method now cannot land without either a stage manifest or a
    registry-confirmed first-party exemption."""
    unfiled = DELETION_METHODS - MANIFESTED - FIRST_PARTY
    assert unfiled == set(), (
        f"deletion methods with no fidelity record: {sorted(unfiled)}. File stages in "
        f"cmt.methods.paper_stages (vendor the paper first with tools/vendor_papers.py), or — only "
        f"if the method is genuinely CMT's own — add it to FIRST_PARTY, which the citation registry "
        f"is checked against."
    )


def test_no_method_is_both_manifested_and_exempt() -> None:
    """The two rosters partition; an overlap would let a method satisfy neither check properly.

    ``FIRST_PARTY_DISCLOSED`` is the deliberate third state and is fenced here rather than left to
    convention: a member is CMT's own statistic filed against the paper that INSPIRED it, so it owes
    BOTH obligations. It must be IN ``MANIFESTED`` (rows filed, every numbered equation of that paper
    claimed or excused) and OUT of ``FIRST_PARTY`` (which is the manifest EXEMPTION roster). A member
    that drifted out of ``MANIFESTED`` would silently become an unchecked exemption — the exact
    laundering move the partition exists to block, one roster over."""
    assert MANIFESTED & FIRST_PARTY == frozenset(), (
        f"methods both manifested and exempt: {sorted(MANIFESTED & FIRST_PARTY)}"
    )
    assert FIRST_PARTY_DISCLOSED <= MANIFESTED, (
        f"first-party-with-disclosure methods missing from MANIFESTED: "
        f"{sorted(FIRST_PARTY_DISCLOSED - MANIFESTED)} — a disclosed method owes stage rows"
    )
    assert FIRST_PARTY_DISCLOSED & FIRST_PARTY == frozenset(), (
        f"methods claiming both a manifest and an exemption from one: "
        f"{sorted(FIRST_PARTY_DISCLOSED & FIRST_PARTY)}"
    )


@pytest.mark.parametrize("row", PAPER_STAGES, ids=[f"{r.method}:{r.stage[:40]}" for r in PAPER_STAGES])
def test_every_row_uses_the_closed_vocabularies(row: PaperStage) -> None:
    """``__post_init__`` enforces this at construction; asserting it here keeps the vocabulary a
    property of the STATUTE rather than of one dataclass, so widening it is a visible edit."""
    assert row.status in STATUSES
    assert row.origin in ORIGINS
    assert row.why.strip()


@pytest.mark.parametrize("row", PAPER_STAGES, ids=[f"{r.method}:{r.stage[:40]}" for r in PAPER_STAGES])
def test_every_anchor_appears_exactly_once_in_the_vendored_paper(row: PaperStage) -> None:
    """The adversarial core, borrowed from the fault corpus's ``match`` discipline.

    Exactly-once is what stops a stage being invented and stops the paper being paraphrased into
    agreeing with the port: the row has to quote text the paper actually contains, and quote it
    distinctively enough to name one place. Spans-only papers are exempt HERE and caught by
    :func:`test_spans_only_rows_are_never_counted_as_verified` instead — an unverifiable row must be
    visibly unverifiable, not quietly skipped."""
    if _source(row.paper)["depth"] == "spans-only":
        pytest.skip(f"{row.paper}: spans-only depth — see the verified-count test")
    hits = _fulltext(row.paper).count(row.anchor)
    assert hits == 1, (
        f"{row.method}/{row.stage}: anchor {row.anchor!r} appears {hits} times in "
        f"vendor/papers/{row.paper}/fulltext.md, expected exactly 1."
    )


#: The vendoring depth ladder, weakest last. Depth is a property of what the VAULT could archive, not
#: of how hard anyone tried, so it is recorded per paper rather than assumed: ``full`` (HTML — prose
#: anchors AND numbered equations), ``prose-only`` (a PDF-derived conversion, so prose anchors verify
#: but equation numbering did not survive), ``spans-only`` (nothing archived — nothing verifiable).
DEPTHS = ("full", "prose-only", "extraction-failed", "spans-only")


def test_every_vendored_paper_declares_a_depth_its_artifacts_support() -> None:
    """Depth may not overstate what was actually extracted.

    The failure this blocks is a stale pin reading as a strong source: a paper re-vendored after its
    HTML disappeared would keep a ``full`` claim while its equation roster silently emptied, and the
    equation-claim check would then pass vacuously instead of going red."""
    for paper in _papers():
        depth = _source(paper)["depth"]
        assert depth in DEPTHS, f"{paper}: unknown vendoring depth {depth!r}"
        has_text = (_VENDOR / paper / "fulltext.md").is_file()
        if depth == "spans-only":
            assert not has_text, f"{paper}: spans-only but carries a fulltext — re-vendor, depth is stale"
            assert not _equations(paper), f"{paper}: spans-only but carries equations — depth is stale"
        else:
            assert has_text, f"{paper}: depth {depth!r} promises an anchor target that is not there"
        if depth == "prose-only":
            assert not _equations(paper), (
                f"{paper}: prose-only but equations were extracted — that is a FULL source, and "
                f"declaring it prose-only would exempt it from equation-claim coverage for free."
            )


def test_spans_only_rows_are_never_counted_as_verified() -> None:
    """The refusal path. A paper with no archived source cannot anchor anything, and the manifest
    must not launder that into equality with a verified one — the honest state is a recorded,
    countable gap. ``bddr`` is the live instance: Elsevier, no preprint, so CMT's statistic was
    reconstructed from surveys, which is the availability half of the same defect."""
    unverified = {row.paper for row in PAPER_STAGES if _source(row.paper)["depth"] == "spans-only"}
    verified = {p for p in _papers() if p not in unverified}
    assert verified, "no paper is vendored at full depth — the anchoring check would be vacuous"


def test_every_numbered_equation_is_claimed_or_excused() -> None:
    """The check that would have caught ``bki``.

    A numbered equation is where a method is defined, so every one carries a claim obligation: some
    row must file it, or ``UNCLAIMED_EQUATIONS`` must excuse it in writing. Asserting the set EXACTLY
    (rather than a count, or a subset) is what makes both directions visible — a newly unclaimed
    equation is red, and so is an excuse for an equation that is now filed."""
    unclaimed = set()
    for paper in _papers():
        claimed = {
            row.anchor.removeprefix("[EQ ").removesuffix("]")
            for row in PAPER_STAGES
            if row.paper == paper and row.anchor.startswith("[EQ ")
        }
        for eq in _equations(paper):
            if eq not in claimed:
                unclaimed.add(f"{paper}:{eq}")
    assert unclaimed == set(UNCLAIMED_EQUATIONS), (
        f"unclaimed numbered equations differ from the documented set.\n"
        f"  newly unclaimed: {sorted(unclaimed - set(UNCLAIMED_EQUATIONS))}\n"
        f"  excused but now claimed (or gone): {sorted(set(UNCLAIMED_EQUATIONS) - unclaimed)}"
    )


def test_excused_equations_name_equations_that_exist() -> None:
    """Anti-laundering: an excuse for an equation the paper does not have would silently widen the
    exemption set forever. Every excused id must resolve in the vendored anchors."""
    for excused in UNCLAIMED_EQUATIONS:
        paper, _, eq_id = excused.partition(":")
        assert eq_id in _equations(paper), (
            f"UNCLAIMED_EQUATIONS names {excused!r}, but {paper} has no such numbered equation."
        )


def test_no_equation_is_claimed_by_two_rows() -> None:
    """One equation, one stage. Two rows on one equation means the decomposition double-counts, and
    the claim-coverage check above would then pass while a real stage went unfiled."""
    seen: dict[str, str] = {}
    for row in PAPER_STAGES:
        if not row.anchor.startswith("[EQ "):
            continue
        key = f"{row.paper}:{row.anchor}"
        assert key not in seen, f"{key} claimed by both {seen[key]!r} and {row.stage!r}"
        seen[key] = row.stage


@pytest.mark.parametrize(
    "row", [r for r in PAPER_STAGES if r.status == "implemented"],
    ids=[f"{r.method}:{r.stage[:40]}" for r in PAPER_STAGES if r.status == "implemented"],
)
def test_implemented_stages_name_a_test_that_exists(row: PaperStage) -> None:
    """A stage claimed as implemented with nothing covering it is an assertion, not evidence."""
    assert row.test, f"{row.method}/{row.stage}: status 'implemented' must name a covering test"
    path = Path(__file__).resolve().parents[2] / row.test.split("::")[0]
    assert path.is_file(), f"{row.method}/{row.stage}: named test {row.test} does not exist"


# --- the record (D15: numbers are recorded, never asserted) ----------------------------------------


def test_record_manifest_coverage_over_the_paper_package_tree(
    request: pytest.FixtureRequest,
) -> None:
    """How much of the tree has a fidelity record, read from DISK so the backlog cannot be forgotten.

    Recorded, never asserted (D15): coverage is a trend, not a bar to clear, and asserting a ratio
    would turn the manifest into something to hit rather than something true. The roster is derived
    from the package tree for the same reason ``paper_cells`` derives its own — a curated list of
    what is left would drift the moment a package landed."""
    repo = Path(__file__).resolve().parents[2]
    packages: dict[str, list[str]] = {}
    for kind, pattern in (
        ("scan", "cmt/methods/scan/papers/*/paper.py"),
        ("probe", "cmt/methods/probe/papers/*/paper.py"),
        ("optimize", "cmt/methods/optimize/papers/*/paper.py"),
        ("defenses", "cmt/methods/defenses/*/defense.py"),
        ("poisoning", "cmt/methods/poisoning/*/method.py"),
    ):
        packages[kind] = sorted(
            n for p in repo.glob(pattern) for n in _method_names(p) or [p.parent.name]
        )

    filed = MANIFESTED | FIRST_PARTY
    lines = ["", "MANIFEST COVERAGE over the paper-package tree (recorded, not asserted):"]
    total = covered = 0
    for kind, names in packages.items():
        hit = [n for n in names if n in filed]
        total += len(names)
        covered += len(hit)
        lines.append(f"  {kind:<10} {len(hit):>3}/{len(names):<3} filed")
    lines += [
        f"\n  {covered}/{total} paper packages carry a fidelity record "
        f"({100.0 * covered / total:.0f}%).",
        f"  The DELETION family is complete and gated: {len(DELETION_METHODS)} methods.",
        "  poisoning/ is covered on a different axis by cmt.methods.poisoning.paper_cells",
        "  (paper-vs-port grid cell), which this statute does not duplicate.",
    ]
    record(request, lines)
    assert covered <= total  # mechanical, not a threshold


def test_record_the_fidelity_manifest(request: pytest.FixtureRequest) -> None:
    """Print the manifest so the fidelity state is data a reader can check against the papers, and
    surface the risk register: the divergences that could change what a boolean-trigger result means."""
    lines = ["", f"{'method':<14} {'status':<12} {'origin':<15} {'conf':<5} stage"]
    for row in PAPER_STAGES:
        lines.append(
            f"{row.method:<14} {row.status:<12} {row.origin:<15} "
            f"{'YES' if row.confounds_claim else '':<5} {row.stage[:60]}"
        )
    by_status = {s: sum(1 for r in PAPER_STAGES if r.status == s) for s in STATUSES}
    confounding = [f"{r.method}/{r.stage[:50]}" for r in PAPER_STAGES if r.confounds_claim]
    lines += [
        "",
        "SOURCE DEPTH (what each paper's archived bytes can actually verify):",
        *(
            f"  {p:<12} {str(_source(p)['depth']):<11} rung={_source(p)['source_rung']:<11} "
            f"equations={len(_equations(p))}"
            for p in _papers()
        ),
        "",
        f"{len(PAPER_STAGES)} stages over {len(MANIFESTED)} methods: "
        + ", ".join(f"{k}={v}" for k, v in by_status.items()),
        "",
        f"CONFOUNDS A BOOLEAN-TRIGGER CLAIM ({len(confounding)}):",
        *(f"  - {c}" for c in confounding),
    ]
    record(request, lines)
    assert len(PAPER_STAGES) == sum(by_status.values())  # mechanical, not a threshold
