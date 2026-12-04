"""The CANON citation-chain checker (vqc/impl/B3-B4 §B4.2).

Obligations over the ``CANON`` registry (``tests/guards/canon.py``):

* the registry is COMPLETE — all 43 articles of vqc/constitution.md v4 (A1-A3, C1-C9, D1-D31),
  codes and names unique, names kebab-case;
* the citation chain RESOLVES — every ``serves`` reference names an existing, live (not retired)
  article of a strictly higher tier (conflicts resolve upward; a dangling, sideways or tombstoned
  citation is red),
  with exactly one sanctioned same-tier edge: a facet ideal (C2/C5/C6/C7) serves C1
  ``one-home`` (the v4 kernel — "one foundation, one economy, three disciplines");
* no orphan ideals — every ideal is served by at least one doctrine (the v0.1 recorded gap
  closed at the v4 catch-up: D19 serves C2, D20 serves C4);
* the per-kind field shape is fail-loud (a deliberately malformed ``Article`` raises at
  construction — the ``__post_init__`` witness);
* :func:`canon_summary_table` renders one row per article with every code present (the
  facts-stratum block the B3 regen driver injects into the constitution doc).
"""
from __future__ import annotations

import re

import pytest

from tests.guards.canon import CANON, Article, by_code, by_name, canon_summary_table

_KEBAB_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# The v0.1 constitutional gap (no doctrine served C2 `one-name` or C4 `live-tree`) CLOSED at the
# v4 registry catch-up: D19 `banned-not-deprecated` serves C2, D20 `triage-then-remove` serves C4.
# The set stays as the xfail-strict mechanism: a NEW orphan ideal fails below, and re-opening a
# gap requires re-recording it here with its rationale.
_IDEALS_WITHOUT_SERVING_DOCTRINE: frozenset[str] = frozenset()


# ---------------------------------------------------------------------------
# Completeness and naming.
# ---------------------------------------------------------------------------


def test_all_43_articles_present() -> None:
    assert len(CANON) == 43, f"expected 43 articles, got {len(CANON)}"
    expected_codes = (
        [f"A{i}" for i in range(1, 4)] + [f"C{i}" for i in range(1, 10)] + [f"D{i}" for i in range(1, 32)]
    )
    assert [a.code for a in CANON] == expected_codes


def test_codes_and_names_unique() -> None:
    codes = [a.code for a in CANON]
    names = [a.name for a in CANON]
    assert len(set(codes)) == len(codes), "duplicate article codes"
    assert len(set(names)) == len(names), "duplicate article names"
    # The derived lookups agree with the tuple (their construction fails loud on duplicates).
    assert set(by_code) == set(codes)
    assert set(by_name) == set(names)


def test_names_are_kebab_case() -> None:
    bad = [a.name for a in CANON if not _KEBAB_RE.match(a.name)]
    assert not bad, f"non-kebab-case article names: {bad}"


# ---------------------------------------------------------------------------
# The citation chain.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("article", CANON, ids=[a.code for a in CANON])
def test_serves_resolves_upward(article: Article) -> None:
    """Every serves reference names an existing article of a STRICTLY higher tier (a lower tier
    number) — the authority chain only points upward, never sideways or down — with the single
    sanctioned v4 exception: a facet ideal serves C1 ``one-home`` (same tier; the kernel's
    facet relation, which the constitution makes load-bearing)."""
    for target_name in article.serves:
        assert target_name in by_name, (
            f"{article.code} {article.name!r} serves unknown article {target_name!r}"
        )
        target = by_name[target_name]
        assert not target.retired, (
            f"{article.code} {article.name!r} serves {target.code} {target_name!r}, which is a "
            f"tombstone (retired {target.retired}) — a live article cannot rest on retired law"
        )
        is_facet_edge = article.kind == "ideal" and target_name == "one-home" and article.name != "one-home"
        assert target.tier < article.tier or is_facet_edge, (
            f"{article.code} {article.name!r} (tier {article.tier}) serves "
            f"{target.code} {target_name!r} (tier {target.tier}) — citations must point to a "
            "strictly higher tier (the only same-tier edge is facet-ideal → C1 one-home)"
        )


def test_no_orphan_ideals() -> None:
    """Every ideal is served by at least one doctrine — except the recorded v0.1 constitutional
    gap (see _IDEALS_WITHOUT_SERVING_DOCTRINE above). Exact equality is asserted both ways so a
    new orphan fails AND a closed gap forces the entry's removal."""
    served_by_doctrines = {
        name for a in CANON if a.kind == "doctrine" for name in a.serves if by_name[name].kind == "ideal"
    }
    orphans = {a.name for a in CANON if a.kind == "ideal"} - served_by_doctrines
    assert orphans == _IDEALS_WITHOUT_SERVING_DOCTRINE, (
        f"orphan ideals {sorted(orphans)} != recorded gap {sorted(_IDEALS_WITHOUT_SERVING_DOCTRINE)} — "
        "a new orphan needs a serving doctrine (or a recorded gap entry); a closed gap must "
        "delete its entry here"
    )


# ---------------------------------------------------------------------------
# Per-kind shape (the __post_init__ fail-loud witness).
# ---------------------------------------------------------------------------


def _article(**overrides: object) -> Article:
    """A valid doctrine row, then deliberately broken per-case."""
    base: dict[str, object] = dict(
        name="witness-doctrine",
        kind="doctrine",
        tier=2,
        code="D99",
        statement="A witness statement.",
        serves=("one-home",),
        applies_when="always",
        rung="test",
        anti_goodhart="A witness pairing.",
    )
    base.update(overrides)
    return Article(**base)  # type: ignore[arg-type]


def test_valid_witness_constructs() -> None:
    """The baseline witness row itself is well-formed (so each failure below isolates one fault)."""
    _article()


@pytest.mark.parametrize(
    "overrides",
    [
        # kind <-> tier mismatch.
        {"tier": 1},
        # code prefix must match kind.
        {"code": "C99"},
        # doctrines require applies_when / rung / anti_goodhart.
        {"applies_when": ""},
        {"rung": ""},
        {"anti_goodhart": ""},
        # doctrines/ideals require non-empty serves.
        {"serves": ()},
        # axioms: no serves, no doctrine-only fields.
        {"kind": "axiom", "tier": 0, "code": "A9", "applies_when": "", "rung": "", "anti_goodhart": ""},
        # ideals: doctrine-only fields must be empty.
        {"kind": "ideal", "tier": 1, "code": "C99"},
        # unknown kind.
        {"kind": "statute"},
        # kebab-case name.
        {"name": "Witness_Doctrine"},
        # empty statement.
        {"statement": "   "},
        # ideals require a dividend (the admission test).
        {"kind": "ideal", "tier": 1, "code": "C99", "applies_when": "", "rung": "", "anti_goodhart": "", "dividend": "  "},
        # axioms are premises, never dividend-bearing.
        {"kind": "axiom", "tier": 0, "code": "A9", "serves": (), "applies_when": "", "rung": "", "anti_goodhart": "", "dividend": "A dividend."},
        # a tombstone binds nothing: a retired row still carrying serves / rung fields is red.
        {"retired": "2026-09-24 (a witness row)"},
    ],
    ids=[
        "kind-tier-mismatch",
        "code-prefix-mismatch",
        "doctrine-empty-applies-when",
        "doctrine-empty-rung",
        "doctrine-empty-anti-goodhart",
        "doctrine-empty-serves",
        "axiom-with-serves",
        "ideal-with-doctrine-fields",
        "unknown-kind",
        "non-kebab-name",
        "empty-statement",
        "ideal-empty-dividend",
        "axiom-with-dividend",
        "tombstone-with-binding-fields",
    ],
)
def test_bad_article_fails_loud(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _article(**overrides)


# ---------------------------------------------------------------------------
# The generated summary table.
# ---------------------------------------------------------------------------


def test_summary_table_shape() -> None:
    table = canon_summary_table()
    lines = table.rstrip("\n").split("\n")
    assert lines[0] == "| Article | Name | Kind | Serves | Applies when | Rung |"
    assert set(lines[1]) <= {"|", "-"}, "second line must be the markdown separator row"
    rows = lines[2:]
    assert len(rows) == len(CANON), f"expected one row per article ({len(CANON)}), got {len(rows)}"
    for article, row in zip(CANON, rows):
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[0] == article.code, f"row order broken at {article.code}: {row!r}"
        assert cells[1] == f"`{article.name}`"
        # serves renders as comma-joined CODES via the registry (em dash when empty).
        expected_serves = ", ".join(by_name[n].code for n in article.serves) or "—"
        assert cells[3] == expected_serves


def test_summary_table_contains_every_code() -> None:
    table = canon_summary_table()
    for article in CANON:
        assert f"| {article.code} |" in table, f"code {article.code} missing from summary table"


def test_homes_rows_cite_resolvable_articles() -> None:
    """Every HOMES row's `cites` resolves to a CANON article name (B4: the field defaults to
    `one-home`, so the default is itself the citation)."""
    from tests.guards.canon import by_name
    from tests.guards.canonical_homes import HOMES

    unresolved = sorted({h.cites for h in HOMES} - set(by_name))
    assert not unresolved, f"HOMES rows cite unknown CANON articles: {unresolved!r}"
