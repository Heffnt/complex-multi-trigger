"""The skill-registry statute loader + the D25 skill-usage meter (`compiled-channels`).

``vqc/skills.yaml`` is the machine-readable home of every skill. D25 makes skills **registry rows**
(``name``, ``trigger`` = the row's applies_when, ``body``, ``meter``, ``cites``) rather than files
that happen to exist in a directory, for the same reason C6 makes facts generated: a skill's
always-visible description is channel content stating registry knowledge, so it **renders from the
registry** (the ``vqc-agents-skills`` marker block) instead of being hand-restated, and the body's
factual sections are generated-or-guarded while its procedure prose stays hand-written intent.

This module owns three things and nothing else:

* **the load + schema access** (:func:`load_skills`, :func:`skill_by_name`) — the single parse of
  the statute, so no consumer re-reads the YAML;
* **the body back-reference** (:func:`front_matter`) — a skill body carries ``_skill_id: <name>``
  in its front matter, the precedent set by ``_agents_line`` in ``.claude/settings.json`` (a channel
  artifact names what governs it: there, the AGENTS.md line a hook enforces), and its ``description`` is guarded
  equal to the row's;
* **the usage meter** (:func:`skill_usage_readings`) — D25's anti-Goodhart is *bypass is the meter*:
  a skill that exists but is measurably not used when its trigger context occurs is mis-channeled or
  mis-described, and the ROW is re-litigated rather than the miss excused.

**Meter honesty (D15 / D17).** Readings are RECORDED, never asserted: nothing in this module is a
gate, and no expected value appears anywhere in it. The reading half that IS implementable here is
the **numerator** — invocations counted from the D27 transcript corpus, which lives outside every
repo by that doctrine's own design (raw transcripts carry keys). The **denominator** — occurrences
of the trigger context, which is what turns an invocation count into a bypass rate — needs a
per-row trigger-context detector over the same corpus and is NOT built here; it is carried as
explicit descent debt (`skill-bypass-denominator`) rather than approximated, because an invented
denominator would make the anti-Goodhart meter itself the thing being gamed. Readings stay out of
version control (constitution, *Meters*): the CLI prints a trend, it writes nothing.

Read the trend: ``PYTHONPATH=. python -m tests.guards.skill_guards``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tests.guards.home_guards import REPO_ROOT

SKILLS_PATH: Path = REPO_ROOT / "vqc" / "skills.yaml"

#: The directory whose ``*/SKILL.md`` files are skill bodies. Every body here is a registry row and
#: every row's body lives here — the completeness pair the schema guard asserts in both directions
#: (a body with no row is an unregistered channel; a row with no body is a dangling index entry).
SKILLS_DIR: Path = REPO_ROOT / "dev" / "skills"

#: The front-matter key carrying the row's ``name`` back into the body (the ``_agents_line``
#: precedent). Underscore-prefixed so it reads as machinery, not skill metadata.
BACK_REF_KEY = "_skill_id"

VALID_CHANNELS = frozenset({"hook/environment", "trigger-loaded", "always-loaded"})
VALID_CADENCES = frozenset({"edit-time", "commit-time", "compute-tier", "scheduled"})
VALID_RUNGS = frozenset({"proof", "type", "structural", "contract", "test", "audit"})
VALID_STATUS = frozenset({"active", "graduated", "retired"})

#: Every schema field a row must carry. Spelled once here; the guard parametrizes over it (D3).
REQUIRED_FIELDS: tuple[str, ...] = (
    "name",
    "trigger",
    "description",
    "body",
    "channel",
    "cadence",
    "rung",
    "cites",
    "meter",
    "usage_probe",
    "created",
    "status",
)


def load_skills() -> list[dict[str, Any]]:
    """The parsed skill rows. Fails loud on a missing/empty/malformed statute (C3)."""
    raw = yaml.safe_load(SKILLS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{SKILLS_PATH} must be a non-empty YAML list of skill rows; got {type(raw)}")
    for row in raw:
        if not isinstance(row, dict) or "name" not in row:
            raise ValueError(f"malformed skill row (need at least a name): {row!r}")
    return raw


def skill_by_name(name: str) -> dict[str, Any]:
    """The one row named ``name``; fail loud when absent (never a silent default)."""
    for row in load_skills():
        if row["name"] == name:
            return row
    raise KeyError(f"no skill row named {name!r} in {SKILLS_PATH}")


def body_paths() -> list[str]:
    """Every skill BODY on disk, repo-relative — the filesystem side of the completeness pair."""
    return sorted(
        p.relative_to(REPO_ROOT).as_posix() for p in SKILLS_DIR.glob("*/SKILL.md")
    )


def front_matter(rel_path: str) -> dict[str, Any]:
    """Parse a skill body's YAML front matter (the ``---`` fenced head). Fails loud when the body
    has no front matter — a skill body without one is not loadable as a skill at all."""
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{rel_path}: skill body must open with a '---' front-matter fence")
    end = text.find("\n---\n", 3)
    if end == -1:
        raise ValueError(f"{rel_path}: unterminated front-matter fence")
    parsed = yaml.safe_load(text[4 : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"{rel_path}: front matter must parse to a mapping, got {type(parsed)}")
    return parsed


def normalized(text: str) -> str:
    """Whitespace-normalized text — the comparison form for row↔body description equality.

    The row's description is a YAML folded scalar and the body's is a single front-matter line, so
    they differ in line breaks and nothing else; normalizing collapses that ONE degree of freedom
    and leaves every word difference visible. (Byte-equality would be enforcing YAML's line-folding,
    not the claim.)"""
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# The compiled index (D25: "the always-visible description index is generated from the rows").
# ---------------------------------------------------------------------------


def render_skill_index() -> str:
    """The always-visible skill index, rendered from :data:`load_skills` rows.

    This is the ONLY place a skill's name + description may appear outside the statute and the
    skill's own body; a second, hand-written list anywhere in the channel corpus is red (the
    ``channel_no_restate`` fence in ``tests/guards/homes/channels.py``)."""
    rows = load_skills()
    lines = [
        "Generated from the skill registry statute `vqc/skills.yaml` (D25). A skill an agent does "
        "not know exists is never reached for, so the index is always-loaded while the procedure "
        "stays in the body. Invoke by name; the body is the method.",
        "",
        "| Skill | Reach for it when | Cadence |",
        "|---|---|---|",
    ]
    for row in rows:
        if row.get("status") != "active":
            continue
        lines.append(
            f"| `{row['name']}` (`{row['body']}`) | {normalized(row['description'])} "
            f"| {row['cadence']} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The usage meter (D25: "a skill's usage is metered; a never-triggered skill is dead weight").
# ---------------------------------------------------------------------------

#: Relocates the D27 transcript corpus. Unset falls back to the documented default root. The corpus
#: lives OUTSIDE every repo by D27's own design (raw transcripts carry keys), so a clone that cannot
#: see it must still run clean — :func:`corpus_root` returns ``None`` rather than failing.
CORPUS_ENV_VAR = "VQC_CORPUS_ROOT"
_DEFAULT_CORPUS = Path.home() / ".vqc-corpus" / "corpus"

#: Bound on how many session files one reading opens, so a scheduled meter can never become an
#: unbounded scan. A truncated reading SAYS it was truncated rather than reporting a smaller number
#: as if it were the whole corpus.
MAX_SESSIONS_PER_READING = 4000


@dataclass(frozen=True)
class SkillUsage:
    """One reading of one skill's usage. A RECORD, never a verdict (D15).

    ``invocations``      — corpus sessions whose transcript contains the row's ``usage_probe``.
    ``sessions_scanned`` — the denominator that IS measurable here: sessions actually read.
    ``trigger_contexts`` — ``None`` ALWAYS, today: the bypass denominator is unbuilt descent debt
                           (`skill-bypass-denominator`). It is a field rather than an omission so
                           the reading states what is missing instead of silently omitting it.
    ``corpus``           — the root read, or ``None`` when the corpus is unreachable from this box.
    ``truncated``        — the scan hit :data:`MAX_SESSIONS_PER_READING`.
    """

    name: str
    invocations: int
    sessions_scanned: int
    trigger_contexts: int | None
    corpus: str | None
    truncated: bool


def corpus_root() -> Path | None:
    """The D27 corpus root, or ``None`` when it is not reachable from this box."""
    raw = os.environ.get(CORPUS_ENV_VAR)
    root = Path(raw) if raw else _DEFAULT_CORPUS
    return root if root.is_dir() else None


def _session_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.jsonl"))[:MAX_SESSIONS_PER_READING]


def skill_usage_readings() -> list[SkillUsage]:
    """One :class:`SkillUsage` per registry row — the meter's value function.

    Counts sessions containing each row's ``usage_probe`` (its operational definition of "this
    skill was invoked", stated in the statute so the meter never invents one). With no reachable
    corpus every reading is zeros with ``corpus=None`` — an ABSENT reading, distinguishable from a
    measured zero, which is the difference between "not observed" and "never used"."""
    rows = load_skills()
    root = corpus_root()
    if root is None:
        return [
            SkillUsage(r["name"], 0, 0, None, None, False)
            for r in rows
        ]
    files = _session_files(root)
    truncated = len(files) == MAX_SESSIONS_PER_READING
    counts = {r["name"]: 0 for r in rows}
    probes = [(r["name"], str(r["usage_probe"]).encode("utf-8")) for r in rows]
    for path in files:
        try:
            blob = path.read_bytes()
        except OSError:
            continue
        for name, probe in probes:
            if probe in blob:
                counts[name] += 1
    return [
        SkillUsage(r["name"], counts[r["name"]], len(files), None, str(root), truncated)
        for r in rows
    ]


def canonical_home_audit_usage() -> SkillUsage:
    """The ``canonical-home-audit`` row's meter (its statute ``meter:`` ref resolves here)."""
    name = "canonical-home-audit"
    return next(r for r in skill_usage_readings() if r.name == name)


def _trend_report(readings: list[SkillUsage]) -> str:
    lines = [f"skill usage: {len(readings)} registered row(s) ({SKILLS_PATH})"]
    for r in readings:
        if r.corpus is None:
            lines.append(
                f"  {r.name:<24} ABSENT — no D27 corpus reachable "
                f"(set ${CORPUS_ENV_VAR}); this is 'not observed', NOT 'never used'"
            )
            continue
        note = " (scan truncated)" if r.truncated else ""
        lines.append(
            f"  {r.name:<24} {r.invocations} invocation(s) in {r.sessions_scanned} "
            f"session(s){note}"
        )
    lines.append(
        "bypass rate is UNAVAILABLE: the trigger-context denominator is open descent debt "
        "(`skill-bypass-denominator`). Read invocations as a trend across readings, never as a "
        "scalar — and a persistently zero-invocation row is a prompt to re-litigate the ROW "
        "(D25), not to excuse the miss."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(_trend_report(skill_usage_readings()))
