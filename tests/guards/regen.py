"""The ONE regen entry point for every generated artifact (VQC B3; C6 `generated-or-guarded`).

``python -m tests.guards.regen`` regenerates, in place:

* the ``vqc-canon`` article-summary table inside ``vqc/constitution.md`` (B4 — the table is
  facts; the article prose around it remains hand-written law).
* the **compiled channels** (:data:`COMPILED_CHANNELS`) — every marker-fenced block in every
  natural-language surface an agent reads (D25 ``compiled-channels``). A :class:`MarkerBlock`
  names its own target ``path``, so the mechanism is not the boot surface's: today it compiles the
  ``AGENTS.md`` boot digests (D13 ``curated-boot-surface``) plus the always-visible skill index,
  the constitution's reserved-word ladder inventory, and the canonical-home facts a skill body
  needs. Each block is byte-equality-guarded, so a source-registry edit without a regen is red.

**The facts STRATUM is gone** (TRANSITION.md §3.1, Phase 1). ``spec/facts/*.md`` and the
``RegenTarget`` machinery that wrote them were deleted with it: the three spec strata collapse to
intent, so prose stating a fact about the code is no longer generated INTO the spec — it is deleted
from prose and compiled into the channel that needs it, or it is not written at all. The glossary
was the proof the stratum had stopped meaning anything: it was "generated" from
``spec/_glossary_source.md``, a hand-maintained prose file, which is the C6 LAUNDERING clause
verbatim ("byte-equality to a hand-maintained prose source is *not* compliance") rather than
compliance with it. A channel block must never have that shape — every generator below reads a
machine-readable statute.

**Why the compiler had to exist first** (TRANSITION.md §3.6): the facts agents need do not stop
being needed when the stratum is deleted — they move from a stratum that drifts to channels that
cannot. Without the compiler, deleting ``spec/facts/`` would just remove information.

**Non-vacuity** (§3.1(b)): :func:`guarded_artifacts` is the denominator the byte-equality law is
graded over, and it is asserted non-empty in ``tests/guards/test_bb_regen.py``. The bar moved here
when the facts stratum was deleted; it was not deleted with it.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tests.guards.canon import CANON, canon_summary_table
from tests.guards.canonical_homes import HOMES
from tests.guards.home_guards import REPO_ROOT

#: The constitution's repo-relative path, spelled once: it is both a WRITE target of the canon-table
#: writer and a row in :func:`guarded_artifacts`, and those two must not drift apart (D3).
CONSTITUTION_REL = "vqc/constitution.md"
CONSTITUTION_PATH: Path = REPO_ROOT / CONSTITUTION_REL
REGEN_COMMAND = "PYTHONPATH=. python -m tests.guards.regen"

CANON_BEGIN = (
    "<!-- vqc-canon:BEGIN — AUTO-GENERATED from the CANON registry (tests/guards/canon.py)"
    " by canon_summary_table. Do not edit between the markers; regenerate: "
    + REGEN_COMMAND
    + " -->"
)
CANON_END = "<!-- vqc-canon:END -->"


# ---------------------------------------------------------------------------
# AGENTS.md digest blocks (the boot surface — B11; D13). Each generator returns the block BODY
# rendered between its markers; the block carries a one-line admission justification (its
# per-session rent) in the BEGIN comment (see :data:`AGENTS_BLOCKS`).
# ---------------------------------------------------------------------------


def gen_agents_vocab() -> str:
    """The vocabulary digest — the ``one-name`` canonical/banned pairs from the vocabulary statute
    (``tests/guards/vocabulary.py`` ``VOCABULARY``; C2). Boot-surface compaction of the statute:
    one row per settled concept, no gloss (each entry's ``definition`` field carries that, in the
    statute itself — the deleted facts projection is not a second home for it)."""
    from tests.guards.vocabulary import VOCABULARY

    lines = [
        "One spelling per concept, tree-wide; retired spellings are **banned, not deprecated** (C2). "
        "Full definitions: the `VOCABULARY` statute in `tests/guards/vocabulary.py`.",
        "",
        "|Canonical|Banned|",
        "|---|---|",
    ]
    for e in VOCABULARY:
        banned = ", ".join(f"`{b}`" for b in e.banned) if e.banned else "—"
        lines.append(f"|`{e.canonical}`|{banned}|")
    return "\n".join(lines)


def gen_agents_dag() -> str:
    """The layer-DAG diagram — the compact adjacency digest from the B7 statute
    (``tests/guards/dag.py`` ``render_dag_compact``). One-way: an edge ``a -> b`` means files in
    node ``a`` may import ``b``. Each edge's rationale is the sanction row's own text in
    ``EDGE_RATIONALE`` (TRANSITION.md §3.1: a rationale is intent ABOUT an edge and belongs in the
    statute that sanctions it, not in a generated prose mirror)."""
    from tests.guards.dag import render_dag_compact

    return (
        "Strictly one-way — nothing imports a layer above it. An edge `a -> b` means files in node "
        "`a` may import `b`; every edge is sanctioned in the statute `tests/guards/dag.py`, whose "
        "`EDGE_RATIONALE` row carries that edge's rationale. A new, undeclared edge is red.\n\n"
        + render_dag_compact()
    )


def gen_agents_ladder() -> str:
    """The reserved-word ladder glossary — the orthogonal axes (each reserves one word) rendered
    from the ladder STATUTE (``tests/guards/ladder.py`` ``LADDER``). These words collide constantly;
    a claim has *coordinates*, not a position (moving along one axis never implies another).

    Until D25's compiler this digest rendered from a Python literal whose own comment said it was
    "hand-sourced from vqc/constitution.md" — a prose mirror, so the byte-equality guard only pinned
    two hand-written copies to each other (the C6 laundering clause). The statute is now the single
    source and the constitution's own inventory table compiles from it too
    (:func:`gen_constitution_ladder`)."""
    from tests.guards.ladder import LADDER

    lines = [
        f"{len(LADDER)} orthogonal ladder axes; each reserves one word. A claim has *coordinates*, "
        "not a position. Statute: `tests/guards/ladder.py`.",
        "",
        "| Reserved word | Axis | Orders |",
        "|---|---|---|",
    ]
    for entry in LADDER:
        lines.append(f"| **{entry.word}** | {entry.axis} | {entry.orders} |")
    return "\n".join(lines)


def gen_agents_skills() -> str:
    """The always-visible skill index — compiled from the skill registry statute
    (``vqc/skills.yaml``) by ``skill_guards.render_skill_index`` (D25: *skills are registry rows;
    the always-visible description index is generated from the rows*)."""
    from tests.guards.skill_guards import render_skill_index

    return render_skill_index()


def gen_constitution_ladder() -> str:
    """The constitution's own reserved-vocabulary inventory table, rendered from the ladder statute.

    The constitution keeps its hand-written law ABOUT the inventory (why the axes are orthogonal,
    what moving along one does not imply); only the table — which is pure registry content — is
    compiled, exactly as the ``vqc-canon`` article-summary table is."""
    from tests.guards.ladder import LADDER

    lines = [
        "| Axis | Reserved word | Orders |",
        "|---|---|---|",
    ]
    for entry in LADDER:
        lines.append(f"| {entry.axis.capitalize()} | **{entry.word}** | {entry.orders} |")
    return "\n".join(lines)


def gen_skill_home_catalog() -> str:
    """The canonical-home facts the ``canonical-home-audit`` skill body needs, compiled into that
    body (D25: *factual sections of skill bodies are generated-or-guarded*).

    The skill previously told its agents to read the generated home-map file and hand-listed four of
    the declarative fence fields. Both are registry knowledge restated in a channel: the first broke
    outright when the facts stratum was deleted (TRANSITION.md §3.1), the second silently goes stale
    the moment the fence vocabulary grows — which it did. Compiled from ``HOMES`` and the
    declarative-field vocabulary, neither can drift."""
    from tests.guards.canonical_homes import declarative_field_names

    counts: dict[str, int] = {}
    for home in HOMES:
        counts[home.tier] = counts.get(home.tier, 0) + 1
    tiers = ", ".join(f"{n} {tier}" for tier, n in sorted(counts.items()))
    fields = ", ".join(f"`{name}`" for name in declarative_field_names())
    return "\n".join(
        [
            "**Load the catalog from the registry — never from a copy.** The canonical-home "
            "registry is `HOMES` in `tests/guards/canonical_homes.py`; reach it with",
            "",
            "```",
            "PYTHONPATH=. python -m tests.guards.canonical_homes find <query>   # point lookup",
            f"PYTHONPATH=. python -c \"from tests.guards.canonical_homes import HOMES, "
            f'dump_home_map; print(dump_home_map(HOMES))"   # the whole map',
            "```",
            "",
            f"Live registry: **{len(HOMES)} rows** ({tiers}) — tiers are S structural · L "
            "import-contract · T invariant test · O pending divergence · R ownership claim.",
            "",
            f"**Do not re-report what a declarative field already fences.** The fence vocabulary "
            f"is {fields} — read each row's set fields and treat them as the skip-list.",
        ]
    )


def gen_september_glossary() -> str:
    """The September glossary table — compiled from the term registry statute
    (``vqc/september-glossary.yaml``) by ``glossary_guards.render_glossary_table``.

    Tom's 2026-09-07 correction is the whole reason this block exists: the campaign's jargon was
    being re-explained in whichever README section happened to need it, so the same word meant
    slightly different things three sections apart. The definitions now live in one registry and the
    README renders them; a hand-written September definition in prose is a second home for a fact
    the registry owns (D25)."""
    from tests.guards.glossary_guards import render_glossary_table

    return render_glossary_table()


def gen_september_glossary_pointer() -> str:
    """The work order's §0 pointer at the glossary — the COUNT and the routing, not the table.

    S1 is the campaign's work order, read end-to-end; the full table belongs beside the sweeps it
    describes. What S1 needs is that the registry EXISTS and where it is, which is exactly the
    derived fact a reader cannot get from prose that does not state it — so the pointer is compiled
    (the count moves when a term lands) rather than hand-written."""
    from tests.guards.glossary_guards import GROUP_ORDER, load_terms

    rows = load_terms()
    by_group = {g: sum(1 for r in rows if r["group"] == g) for g in GROUP_ORDER}
    breakdown = ", ".join(f"{n} {g}" for g, n in by_group.items() if n)
    proposed = sorted(str(r["term"]) for r in rows if r["status"] == "proposed")
    return "\n".join(
        [
            f"Every term this campaign invented or repurposed is a ROW in "
            f"`vqc/september-glossary.yaml` — **{len(rows)} of them** ({breakdown}) — and each row "
            "names the code symbol, hashed config field, closed-vocabulary value, or "
            "`file::fragment` convention that OWNS it. Read the rendered table in "
            "`sweeps/september/README.md`; add or edit a term at the registry and run "
            f"`{REGEN_COMMAND}`. Never hand-write a September definition into prose (D25).",
            "",
            f"{len(proposed)} term(s) are `proposed` — spoken but NOT built, with no code behind "
            "them: "
            + ", ".join(f"`{t}`" for t in proposed)
            + ". Each is fenced by an anti-guard asserting its token appears nowhere in `cmt`, so "
            "the commit that implements one turns the row red and forces it to graduate.",
        ]
    )


def gen_agents_debt() -> str:
    """The debt surface — counts by kind + the oldest open entries from ``vqc/ledger.yaml`` (the
    single home for everything known-not-yet-true). Byte-stable by construction: it renders the
    entry ``created`` date but NEVER the age-in-days (which would churn daily). Health is a trend,
    read at the ledger; this is a boot-surface pointer so an agent does not 're-discover' filed
    debt."""
    from tests.guards.ledger_guards import load_ledger

    entries = load_ledger()
    by_kind: dict[str, int] = {}
    for e in entries:
        by_kind[e.get("kind", "?")] = by_kind.get(e.get("kind", "?"), 0) + 1
    dated = sorted(
        (e for e in entries if isinstance(e.get("created"), _dt.date)),
        key=lambda e: e["created"],
    )
    lines = [
        f"{len(entries)} open entries in `vqc/ledger.yaml` (health is a TREND, read there — never a "
        "scalar to game). By kind:",
        "",
    ]
    lines += [f"- {kind}: {n}" for kind, n in sorted(by_kind.items())]
    lines += ["", "Oldest open:"]
    for e in dated[:5]:
        lines.append(f"- `{e['id']}` ({e['created']}) — {e.get('title', '')}")
    return "\n".join(lines)


def gen_wandb_record_schema() -> str:
    """The external W&B key contract, compiled from the tracking registry (D25)."""
    from cmt.tracking import TRACKING_KEY_DEFINITIONS

    lines = [
        "| Surface | Canonical key | Type | Unit | Derivation |",
        "|---|---|---|---|---|",
    ]
    for location, key, value_type, unit, derivation in TRACKING_KEY_DEFINITIONS:
        lines.append(
            f"| {location} | `{key}` | {value_type} | {unit} | {derivation} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The CHANNEL COMPILER (B11 mechanism, generalized for D25). A block is replaced whole (BEGIN
# comment + body + END comment) in its own target file, anchored only by its ``name`` — so the
# admission justification is owned SOLELY by the generator (single source) and the target file needs
# only a findable stub. Idempotent + byte-stable (mirrors the write_constitution_block contract).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarkerBlock:
    """One compiled block fenced in one channel file (D25 ``compiled-channels``).

    ``name``       — the marker id, used in the ``:BEGIN``/``:END`` comments (unique tree-wide:
                     the pattern is anchored on the name alone, across all target files).
    ``admission``  — the one-line justification of this block's rent in the surface that carries it
                     (D13), rendered into the BEGIN comment so the channel states why the block
                     earns its place.
    ``generate``   — returns the block BODY (rendered between the markers).
    ``path``       — the repo-relative channel file the block lives in. Defaults to the boot
                     surface, which is where the mechanism started; naming a path is what makes it a
                     general channel compiler rather than an AGENTS.md-only device.
    """

    name: str
    admission: str
    generate: Callable[[], str]
    path: str = "AGENTS.md"


AGENTS_BLOCKS: tuple[MarkerBlock, ...] = (
    MarkerBlock(
        "vqc-agents-vocab",
        "the one-name fences — an agent chooses a spelling in nearly every code-writing session, "
        "and a synonym causes a duplicate (C2).",
        gen_agents_vocab,
    ),
    MarkerBlock(
        "vqc-agents-dag",
        "the layer DAG — every import decision consults it and a wrong edge is catastrophic to "
        "unwind later (D5).",
        gen_agents_dag,
    ),
    MarkerBlock(
        "vqc-agents-ladder",
        "the reserved-word glossary — tier/rung/channel/cadence/scope/layer/level/status collide "
        "across constitution + domain talk in most sessions.",
        gen_agents_ladder,
    ),
    MarkerBlock(
        "vqc-agents-debt",
        "the debt surface — what is known-not-yet-true, so an agent does not re-discover or "
        "trip over already-filed debt (C8).",
        gen_agents_debt,
    ),
    MarkerBlock(
        "vqc-agents-skills",
        "the trigger-loaded skill index — a skill an agent does not know EXISTS is never reached "
        "for, so the description index is the one part of a skill that must be always-loaded "
        "(D25); the procedure stays in the body, off the boot surface.",
        gen_agents_skills,
    ),
)

#: Compiled blocks OUTSIDE the boot surface — the proof the compiler is not an AGENTS.md device.
#: Each still carries an admission: a block's rent is owed in whatever surface carries it.
CHANNEL_BLOCKS: tuple[MarkerBlock, ...] = (
    MarkerBlock(
        "vqc-wandb-record-schema",
        "the machine-facing W&B key contract — key names, types, units and derivations are code "
        "registry facts and cannot drift into a hand-maintained peer document (D25).",
        gen_wandb_record_schema,
        path="spec/wandb-record-schema.md",
    ),
    MarkerBlock(
        "vqc-ladder",
        "the reserved-vocabulary inventory — pure registry content inside hand-written law, "
        "compiled from the ladder statute exactly as the vqc-canon article table is (C6/D25); "
        "the law ABOUT the axes above it stays hand-written.",
        gen_constitution_ladder,
        path="vqc/constitution.md",
    ),
    MarkerBlock(
        "vqc-skill-home-catalog",
        "the audit skill's factual section — how to reach the live HOMES registry and what the "
        "fence vocabulary is (D25: factual sections of skill bodies are generated-or-guarded); "
        "the procedure prose around it is the skill's legitimate hand-written intent.",
        gen_skill_home_catalog,
        path="dev/skills/canonical-home-audit/SKILL.md",
    ),
    MarkerBlock(
        "vqc-september-glossary",
        "the campaign's own vocabulary — Tom's 2026-09-07 correction was that the September terms "
        "had no home and were re-explained per section, so the same word drifted between them "
        "(C2/D25); the table renders from the term registry and each row's home is guarded live.",
        gen_september_glossary,
        path="sweeps/september/README.md",
    ),
    MarkerBlock(
        "vqc-september-glossary-pointer",
        "the work order's routing to that registry — a reader of S1 needs to know the glossary "
        "EXISTS and what is still only proposed, which is derived from the rows and so is "
        "compiled rather than restated (D25).",
        gen_september_glossary_pointer,
        path="vqc/impl/S1-september.md",
    ),
)

#: EVERY compiled channel block, across every target file — what ``regen_all`` writes and what the
#: byte-equality guards parametrize over. D3: the block list is spelled once, here.
COMPILED_CHANNELS: tuple[MarkerBlock, ...] = (*AGENTS_BLOCKS, *CHANNEL_BLOCKS)


def guarded_artifacts() -> tuple[str, ...]:
    """Every repo-relative file :func:`regen_all` writes and a byte-equality guard holds.

    **The non-vacuity denominator** (TRANSITION.md §3.1(b)): *a conformance check that can pass over
    nothing is not a check.* Until Phase 1 the denominator was ``TARGETS``, the facts-stratum file
    list; deleting the stratum would have emptied it, taking the generated-or-guarded law (and the
    binding articles discharged through it) green while enforcing nothing. The bar therefore MOVED
    onto the surviving writers rather than being deleted with the stratum, and it is a UNION over
    every writer — so emptying any one of them can never take it vacuous, only shrink it.

    Asserted non-empty in ``tests/guards/test_bb_regen.py``; the per-artifact byte-equality is held
    there (the canon table) and in ``tests/guards/test_bb_channels.py`` (every compiled block).
    """
    return tuple(
        sorted(
            {
                CONSTITUTION_REL,
                *(block.path for block in COMPILED_CHANNELS),
            }
        )
    )


def _block_begin(block: MarkerBlock) -> str:
    return f"<!-- {block.name}:BEGIN — {block.admission} Regenerate: {REGEN_COMMAND} -->"


def _block_end(block: MarkerBlock) -> str:
    return f"<!-- {block.name}:END -->"


def render_marker_block(block: MarkerBlock) -> str:
    """The full rendered block (BEGIN comment + body + END comment) — the byte-stable target."""
    return f"{_block_begin(block)}\n{block.generate().rstrip(chr(10))}\n{_block_end(block)}"


def _block_pattern(block: MarkerBlock) -> re.Pattern[str]:
    return re.compile(
        rf"<!-- {re.escape(block.name)}:BEGIN.*?{re.escape(block.name)}:END -->",
        re.DOTALL,
    )


def block_path(block: MarkerBlock) -> Path:
    """The absolute path of the channel file carrying ``block`` — the ONE resolution of a block's
    target (every reader/writer routes through it, so no consumer re-joins the repo root)."""
    return REPO_ROOT / block.path


def current_marker_block(block: MarkerBlock) -> str:
    """The block as it currently appears in its channel file; fail loud unless exactly one is
    present (a missing stub and a duplicated one are both silent-no-op failure modes)."""
    text = block_path(block).read_text(encoding="utf-8")
    found = _block_pattern(block).findall(text)
    if len(found) != 1:
        raise ValueError(
            f"{block.path} must carry exactly one {block.name} marker block; found {len(found)}"
        )
    return found[0]


def write_marker_block(block: MarkerBlock) -> bool:
    """Replace the block in place with its freshly rendered form; returns True iff it changed. The
    replacement is a function (not a template) so ``\\`` / backref sequences in the body are literal."""
    path = block_path(block)
    text = path.read_text(encoding="utf-8")
    rendered = render_marker_block(block)
    if current_marker_block(block) == rendered:
        return False
    new_text = _block_pattern(block).sub(lambda _m: rendered, text, count=1)
    path.write_text(new_text, encoding="utf-8", newline="\n")
    return True


def constitution_canon_block() -> str:
    """The generated article-summary table content (between the vqc-canon markers)."""
    return canon_summary_table() + "\n"


def read_constitution_block() -> str:
    """Extract the current block between the constitution's vqc-canon markers; fail loud when a
    marker is missing or duplicated."""
    text = CONSTITUTION_PATH.read_text(encoding="utf-8")
    if text.count(CANON_BEGIN) != 1 or text.count(CANON_END) != 1:
        raise ValueError(
            f"vqc/constitution.md must carry exactly one vqc-canon block; found "
            f"{text.count(CANON_BEGIN)} BEGIN / {text.count(CANON_END)} END markers"
        )
    start = text.index(CANON_BEGIN) + len(CANON_BEGIN) + 1
    return text[start : text.index(CANON_END)]


def write_constitution_block() -> bool:
    """Rewrite the canon table in place; returns True iff it changed.

    The bool is not decoration: :func:`regen_all` REPORTS what it wrote, and that report is what the
    "regen is byte-stable" gate is read off. A silent repair here would let a stale canon table be
    fixed on the spot while the command printed ``all byte-stable`` — the gate would then be
    answering about the tree AFTER its own write, which is the one question it is not asking."""
    text = CONSTITUTION_PATH.read_text(encoding="utf-8")
    if read_constitution_block() == constitution_canon_block():
        return False
    start = text.index(CANON_BEGIN) + len(CANON_BEGIN) + 1
    new_text = text[:start] + constitution_canon_block() + text[text.index(CANON_END) :]
    CONSTITUTION_PATH.write_text(new_text, encoding="utf-8", newline="\n")
    return True


def regen_all() -> list[str]:
    """Regenerate every generated artifact; returns the repo-relative paths written."""
    written: set[str] = set()
    if write_constitution_block():
        written.add(CONSTITUTION_REL)
    # Write EVERY block (no short-circuit) — a list comp, not any(), so a change in one block never
    # skips the rest. Changed paths are collected per BLOCK and de-duplicated, so a multi-block file
    # is reported once and a second target file is never silently omitted.
    written |= {block.path for block in COMPILED_CHANNELS if write_marker_block(block)}
    return sorted(written)


if __name__ == "__main__":
    changed = regen_all()
    n_articles = len(CANON)
    n_files = len({block.path for block in COMPILED_CHANNELS})
    print(
        f"regenerated {len(changed)} stale artifact(s): {changed or 'none — all byte-stable'}; "
        f"canon table carries {n_articles} articles; vqc-canon block + "
        f"{len(COMPILED_CHANNELS)} compiled channel blocks across {n_files} file(s) in sync; "
        f"guarded artifacts: {len(guarded_artifacts())}"
    )
