"""The skill-registry statute guard (D25 `compiled-channels`; C6 `generated-or-guarded`).

``vqc/skills.yaml`` is the machine-readable home of every skill. Held executable here:

1. **Schema** — fail-loud (C3), mirroring the ledger's precedent: every required field
   present, every enum value legal, every ``cites`` article resolving against the CANON registry,
   every ``meter`` dotted ref resolving to a live callable (a dangling meter is a dead meter).
2. **The registry↔filesystem completeness pair** — every ``dev/skills/*/SKILL.md`` is a row and
   every row's ``body`` exists. A body with no row is an unregistered channel (invisible to the
   compiled index and to the usage meter); a row with no body is a dangling index entry pointing an
   agent at nothing. Both directions matter, so both are asserted.
3. **The body back-reference + the guarded factual head** — the body carries ``_skill_id: <name>``
   (the ``_agents_line`` precedent: a channel artifact names what governs it) and its
   front-matter ``description`` equals the row's. D25 permits a skill's factual sections to be
   *generated OR guarded*; the front matter cannot host an HTML marker block, so it is the guarded
   case, while the body's home-catalog section is the generated one.
4. **The index is compiled, not hand-written** — every active row appears in the rendered index, so
   the always-visible surface cannot silently omit a registered skill.

The usage METER is not asserted anywhere: readings are data (D15/D17). Only that the meter *exists
and resolves* is law.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any

import pytest

from tests.guards.canon import CANON
from tests.guards.home_guards import REPO_ROOT
from tests.guards.ledger_guards import resolve_anti_guard
from tests.guards.skill_guards import (
    BACK_REF_KEY,
    REQUIRED_FIELDS,
    VALID_CADENCES,
    VALID_CHANNELS,
    VALID_RUNGS,
    VALID_STATUS,
    body_paths,
    front_matter,
    load_skills,
    normalized,
    render_skill_index,
)

SKILLS = load_skills()

_KNOWN_ARTICLE_IDS = frozenset(article.code for article in CANON)


@pytest.mark.parametrize("row", SKILLS, ids=[r["name"] for r in SKILLS])
def test_schema_is_well_formed(row: dict[str, Any]) -> None:
    name = row["name"]
    missing = [f for f in REQUIRED_FIELDS if not row.get(f)]
    assert not missing, f"{name}: missing required field(s) {missing}"
    assert row["channel"] in VALID_CHANNELS, f"{name}: invalid channel {row['channel']!r}"
    assert row["cadence"] in VALID_CADENCES, f"{name}: invalid cadence {row['cadence']!r}"
    assert row["rung"] in VALID_RUNGS, f"{name}: invalid rung {row['rung']!r}"
    assert row["status"] in VALID_STATUS, f"{name}: invalid status {row['status']!r}"
    assert isinstance(row["created"], _dt.date), f"{name}: created must parse as a date"
    assert isinstance(row["cites"], list) and row["cites"], f"{name}: cites must be a non-empty list"
    unknown = sorted(set(row["cites"]) - _KNOWN_ARTICLE_IDS)
    assert not unknown, f"{name}: cites unresolvable article id(s) {unknown}"


def test_skill_names_are_unique() -> None:
    names = [r["name"] for r in SKILLS]
    dupes = sorted({n for n in names if names.count(n) > 1})
    assert not dupes, f"duplicate skill row name(s): {dupes}"


@pytest.mark.parametrize("row", SKILLS, ids=[r["name"] for r in SKILLS])
def test_meter_ref_resolves(row: dict[str, Any]) -> None:
    """A skill's usage is metered (D25). A dotted ref that no longer resolves is a dead meter
    wearing a live one's clothes — the same failure the ledger's anti-guard resolution catches, so
    it routes through the same machinery."""
    resolve_anti_guard(row["meter"])


def test_registry_and_filesystem_agree() -> None:
    """Every skill body is a row and every row has a body — both directions."""
    on_disk = set(body_paths())
    registered = {r["body"] for r in SKILLS}
    unregistered = sorted(on_disk - registered)
    dangling = sorted(registered - on_disk)
    assert not unregistered, (
        f"skill body/bodies with no row in vqc/skills.yaml (invisible to the compiled index and to "
        f"the usage meter — register them): {unregistered}"
    )
    assert not dangling, (
        f"skill row(s) whose body does not exist (the index would point an agent at nothing): "
        f"{dangling}"
    )


@pytest.mark.parametrize("row", SKILLS, ids=[r["name"] for r in SKILLS])
def test_body_carries_its_row_id(row: dict[str, Any]) -> None:
    fm = front_matter(row["body"])
    assert fm.get(BACK_REF_KEY) == row["name"], (
        f"{row['body']}: front matter must carry {BACK_REF_KEY}: {row['name']!r} (the "
        f"_agents_line precedent — a channel artifact names what governs it); "
        f"found {fm.get(BACK_REF_KEY)!r}"
    )
    assert fm.get("name") == row["name"], (
        f"{row['body']}: front-matter name {fm.get('name')!r} != row name {row['name']!r}"
    )


@pytest.mark.parametrize("row", SKILLS, ids=[r["name"] for r in SKILLS])
def test_body_description_matches_the_row(row: dict[str, Any]) -> None:
    """C6 on a skill body: the description is registry content, so the body may not diverge from
    the row. (Guarded rather than generated — YAML front matter cannot carry a marker block.)"""
    body_desc = normalized(str(front_matter(row["body"]).get("description", "")))
    assert body_desc == normalized(str(row["description"])), (
        f"{row['body']}: front-matter description has drifted from its vqc/skills.yaml row. The "
        f"ROW is the source — edit it there and copy it down.\n  row:  {normalized(str(row['description']))!r}\n"
        f"  body: {body_desc!r}"
    )


@pytest.mark.parametrize("row", SKILLS, ids=[r["name"] for r in SKILLS])
def test_body_directory_matches_the_name(row: dict[str, Any]) -> None:
    """The body lives at ``dev/skills/<name>/SKILL.md`` — the path is derivable from the row, so a
    rename cannot leave the directory behind."""
    assert row["body"] == f"dev/skills/{row['name']}/SKILL.md", (
        f"{row['name']}: body must be dev/skills/<name>/SKILL.md, got {row['body']!r}"
    )
    assert (REPO_ROOT / row["body"]).is_file()


def test_index_carries_every_active_row() -> None:
    """The always-visible index is COMPILED from the rows, so it cannot omit one (D25)."""
    index = render_skill_index()
    for row in SKILLS:
        if row["status"] != "active":
            continue
        assert row["name"] in index, f"the compiled skill index omits active row {row['name']!r}"
        assert normalized(str(row["description"])) in index, (
            f"the compiled skill index does not carry {row['name']!r}'s description"
        )
