"""Canonical-home rows for the CONTEXT PLANE — the compiled channels (D25 `compiled-channels`).

Every other homes module fences shared knowledge inside ``cmt/``. These rows fence it in the
natural language an agent reads, which is where D25 says C6 also applies: *any channel content
stating registry or statute knowledge renders from it; a channel hand-restating a registry is red.*

The rows are declarative — they use the ``channel_no_restate`` field, which drives
:func:`tests.guards.home_guards.assert_not_restated_in_channels`. The fence's escape hatch is not an
exemption but the COMPILER: text inside a ``<!-- name:BEGIN … name:END -->`` block was generated, so
it is exempt by construction. That is deliberate — it makes "compile the sentence" the cheap way to
comply and "keep a second hand-written copy" the expensive one, which is the whole point of D25.

Both rows own registry content that had a live second copy before the compiler landed:

* the **ladder statute** — its inventory table existed as hand-written prose in
  ``vqc/constitution.md`` AND as a Python literal in ``regen.py`` whose own comment admitted it was
  "hand-sourced" from that prose. Both now compile from ``tests/guards/ladder.py``.
* the **skill registry statute** — the skill's description existed only in its body's front matter,
  with no row behind it and no index anywhere; an agent could not learn the skill existed without
  already knowing to look in ``dev/skills/``.
* the **September term registry** — the campaign's jargon had no home at all. Each term was coined
  in one session, spelled a little differently in the next, and re-explained in whichever README
  section needed it, so the same word meant slightly different things three sections apart. Tom's
  2026-09-07 correction ("we have gotten sloppy and it makes it very confusing for me to keep track
  of what we are doing") is the incident this row fences.
"""
from __future__ import annotations

from tests.guards.canonical_homes import Home
from tests.guards.glossary_guards import load_terms
from tests.guards.skill_guards import load_skills

#: The registry's own statute + the compiled index's target — never treated as offenders.
_LADDER_HOME = "tests/guards/ladder.py"
_SKILLS_HOME = "vqc/skills.yaml"
_GLOSSARY_HOME = "vqc/september-glossary.yaml"


def _skill_description_openings() -> tuple[str, ...]:
    """The distinctive opening clause of every skill row's description — DERIVED from the statute,
    never re-spelled here (a hand-typed fragment would itself be the restatement this fence bans).

    The opening clause is the fingerprint: it is long enough to be unique to the row and is what a
    hand-written second index would inevitably copy. Fencing the whole description instead would
    only catch verbatim copies of the full paragraph — the easiest kind to notice by eye and the
    least likely to be written."""
    return tuple(
        " ".join(str(row["description"]).split())[:60] for row in load_skills()
    )


def _proposed_definition_openings() -> tuple[str, ...]:
    """The distinctive opening clause of every ``proposed`` term's definition — DERIVED from the
    registry, never re-spelled here (a hand-typed fragment would itself be the restatement).

    The ``proposed`` rows are the sharpest ones to fence and the cheapest ones to grade. Sharpest,
    because a term with no code behind it is the one a second document can describe *differently*
    with nothing to contradict it — which is how "approved 2026-09-07" ended up attached to three
    mechanisms that have no ruling, no ledger entry and no symbol anywhere in the tree. Cheapest,
    because their prose exists nowhere else in the corpus yet, so the fence starts clean and the
    first hand-written second copy is the thing it catches."""
    return tuple(
        " ".join(str(row["definition"]).split())[:60]
        for row in load_terms()
        if row["status"] == "proposed"
    )


HOMES_channels: tuple[Home, ...] = (
    Home(
        name="reserved-word ladder statute (`LADDER`)",
        owns=(
            "the eight orthogonal ladder axes — which word each reserves, what it orders, and the "
            "ordering itself; the sole source for both compiled inventory channels — plus the "
            "two-tier word reservations (global / scoped / free-pool; C2 as amended 2026-07-27)"
        ),
        home_files=(_LADDER_HOME,),
        symbols=(
            "LADDER",
            "LadderAxis",
            "reserved_words",
            "GLOBAL_RESERVATIONS",
            "SCOPED_RESERVATIONS",
            "FREE_POOL",
            "global_reserved_words",
            "scoped_meanings",
        ),
        tier="T",
        cites="generated-or-guarded",
        rationale=(
            "The inventory was stated twice in hand-written prose — the vqc/constitution.md table and "
            "regen.LADDER_INVENTORY, whose comment said it was 'hand-sourced from vqc/constitution.md'. "
            "Byte-equality between two hand-maintained copies is the C6 LAUNDERING clause, not "
            "compliance: it pins the copies to each other and nothing to a source. The statute is now "
            "the source and both channels compile from it (vqc-ladder in the constitution, "
            "vqc-agents-ladder in AGENTS.md). The fence bans a THIRD copy: the three orderings with no "
            "legitimate inline use may not appear in hand-written channel prose at all, and the two "
            "the constitution's own articles quote operatively (D1's rung ladder, D1's cadence "
            "sentence) are exempted there — and ONLY there — because naming the ordering as the "
            "article's operative text is the law speaking, not a copy of the inventory."
        ),
        channel_no_restate=(
            (
                (
                    "unit → seam → integration → acceptance",
                    "pending → fenced; debt → drained",
                    "hook/environment → trigger-loaded → always-loaded",
                ),
                (),
            ),
            (
                (
                    "proof → type → structural → contract → test → audit",
                    "edit-time → commit-time → compute-tier → scheduled",
                ),
                (
                    (
                        "vqc/constitution.md",
                        "D1 `lowest-rung` states the rung ladder and the mandatory-cadence rule in "
                        "its own operative prose; that sentence IS the law that the inventory "
                        "table indexes, so it is the article speaking, not a second copy. The "
                        "table itself in this file is compiled (vqc-ladder) and byte-guarded.",
                    ),
                ),
            ),
        ),
    ),
    Home(
        name="skill registry statute (`vqc/skills.yaml`)",
        owns=(
            "every skill as a ROW (name, trigger, description, body, channel, cadence, rung, cites, "
            "meter, usage_probe) — the source the always-visible description index compiles from"
        ),
        home_files=(_SKILLS_HOME, "dev/skills/canonical-home-audit/SKILL.md"),
        symbols=("load_skills", "skill_by_name", "render_skill_index", "skill_usage_readings"),
        tier="T",
        cites="compiled-channels",
        rationale=(
            "D25 makes skills registry rows, not files that happen to exist: the always-visible "
            "description index GENERATES from the rows. Before this landed there was no row, no index, "
            "and no way for an agent to learn the skill existed — the bypass D25's meter is pointed at. "
            "The fence keeps that index single: a skill description may appear in the statute, in the "
            "skill's own body front matter (guarded equal to the row by test_bb_skills), and inside the "
            "compiled vqc-agents-skills block — a second hand-written skill list anywhere in the "
            "channel corpus is red. The fenced fragments DERIVE from the statute "
            "(_skill_description_openings), so registering a skill extends the fence automatically "
            "rather than needing the fragment typed here (D3)."
        ),
        channel_no_restate=((_skill_description_openings(), ()),),
    ),
    Home(
        name="September term registry (`vqc/september-glossary.yaml`)",
        owns=(
            "every September campaign term as a ROW (term, aliases, banned, definition, home, "
            "home_kind, group, introduced, coined_by, status) — the source the compiled glossary "
            "table and the work order's §0a pointer both render from"
        ),
        home_files=(
            _GLOSSARY_HOME,
            "tests/guards/glossary_guards.py",
        ),
        symbols=(
            "load_terms",
            "term_by_name",
            "resolve_home",
            "render_glossary_table",
            "spellings",
            "duplicate_spellings",
            "statute_bans_by_concept",
        ),
        tier="T",
        cites="compiled-channels",
        rationale=(
            "Tom, 2026-09-07: 'lets be more disciplined about defining and storing our terms used for "
            "these experiments because we have gotten sloppy and it makes it very confusing for me to "
            "keep track of what we are doing.' The campaign's jargon was shared knowledge with NO "
            "home: a term was coined in one session, re-spelled in the next, and re-explained in "
            "whichever README section needed it — which is the C2 one-name failure one level above "
            "code, because the concept splits before any symbol does. The registry is now the single "
            "source and both channels compile from it (vqc-september-glossary in the sweeps README, "
            "vqc-september-glossary-pointer in the S1 work order). Every row's `home` is proved LIVE "
            "by test_bb_september_glossary, which is what stops the glossary from becoming a second "
            "description of the code: each row is a pointer at the owner, and a rename that orphans a "
            "term goes red at the rename's own commit. Bans are MIRRORED, never minted — every row "
            "routes its retired spellings through the owning concept in the vocabulary statute. "
            "The fenced fragments DERIVE from "
            "the statute (_proposed_definition_openings), so registering a term extends the fence "
            "automatically rather than needing the fragment typed here (D3)."
        ),
        channel_no_restate=(
            (_proposed_definition_openings(), ()),
            (("| Term | Banned | Definition | Home | Status |",), ()),
        ),
    ),
)
