"""The AGENTS.md boot-surface guard (VQC B11; D13 `curated-boot-surface`).

Three properties of the boot surface — the one document loaded into EVERY session (A2) — are held
executable here:

1. **Budget** — a hard, BLOCKING size ceiling per agents-md file (D13: curation as physics, not
   virtue). Over budget names the largest hand-written sections as eviction candidates. Raising a
   ceiling is a sanction entry that lands WITH its justification, never a drive-by.
2. **Generated blocks round-trip byte-stable** — each marker-fenced digest equals its generator's
   output, so a source-registry edit without ``python -m tests.guards.regen`` is red (C6).
3. **Standing orders cite** — every behavioral-rule bullet carries a citation token (a doctrine /
   ideal / axiom / spec-intent id, a named Tom preference, or a hook), so an uncited order — an
   assertion the boot surface makes on its own authority — is flagged (D13: factual sentences outside generated blocks are fenced).

This file existing is the B11 landing artifact (the ledger entry's anti-guard graduates on it).
"""
from __future__ import annotations

import re

import pytest

from tests.guards.home_guards import REPO_ROOT
from tests.guards.regen import (
    AGENTS_BLOCKS,
    REGEN_COMMAND,
    MarkerBlock,
    current_marker_block,
    render_marker_block,
)

# ---------------------------------------------------------------------------
# (1) Budget. Ceilings are Python ``len()`` chars = post-B11-restructure size + ~10% headroom.
#
# SANCTION (2026-07-08, B11 landing): measured sizes at restructure were root 10794, engine 1559,
# methods 1946, sweep 5994 chars; each ceiling is that + ~10%. Chars (not lines) is the metric: the
# restructure moved ~27 KB of restated prose into generated tables + citations, and the generated
# tables add many short rows, so a line count would HIDE the reduction a char budget exposes. Over
# budget is RED and BLOCKING — it forces an eviction (move-and-cite the content to the owning
# module's docstring, spec/intent.md, or a
# statute). Raising a ceiling is a sanction: it lands WITH the argument for why the added content
# earns its per-session rent, never as a drive-by to turn the check green.
# ---------------------------------------------------------------------------

# SANCTION (2026-07-26, D25 channel compiler): AGENTS.md 11900 -> 13200. The `vqc-agents-skills`
# block adds ~1.1 KB of always-loaded surface. The argument for the rent, per D25: a skill an agent
# does not know EXISTS is never reached for, and D25's anti-Goodhart meter is exactly that bypass —
# "a skill that exists but is measurably not used when its trigger context occurs is mis-channeled
# or mis-described." A trigger-loaded skill whose description index is not always-loaded has no
# discovery path at all, so the index is the one part of a skill that must live here; the procedure
# body stays off the boot surface. The block is COMPILED from vqc/skills.yaml, so its size is a
# function of the registry, not of prose creep, and it shrinks the moment a row is retired.
# Tom's ruling (TRANSITION.md §3.5) governs the form of this change: the budget is flexible — "I'd
# rather have it be a bit longer than leave something important out" — and a raise lands as a dated
# sanction row WITH its justification, never as an eviction of something else. Nothing was evicted.
# The raise also covers the three hand-written lines the compiler makes true: the `vqc/skills.yaml`
# routing entry, the D25 standing order ("compile it or route to the registry"), and the widened
# regen-command line. Headroom is ~150 chars over the current 13351, deliberately tight: the next
# skill row must argue for its own rent rather than free-riding on slack.
# SANCTION (2026-07-27, D21 cadence tiers): AGENTS.md 13500 -> 14100. The Commands section now
# documents TWO test tiers instead of one command, plus the one-line suite-time meter invocation.
# The argument for the per-session rent, and why nothing was evicted for it (TRANSITION.md §3.5:
# the budget is flexible — "I'd rather have it be a bit longer than leave something important out"
# — and a raise lands as a dated sanction row WITH its justification):
#   * the line it replaces was WRONG-BY-OMISSION as of this change. `pytest -m "not gpu"` is no
#     longer the default invocation, and an agent following the old line paid ~3x the wall time on
#     every iteration. The boot surface is the one document that cannot lie (D13 anti-Goodhart), so
#     the fix is not optional and the cheaper "just change the flag" version would have hidden the
#     existence of the second tier — which is the part that makes the demotion honest.
#   * a demoted check is only "not deleted" if the agent KNOWS which invocation still runs it. That
#     sentence is dangerous-if-missed in exactly D13's sense: an agent that never runs the full
#     tier has, in effect, deleted 42 files of coverage without noticing.
#   * the `suite_budget` line is the discovery path for the meter (D25's bypass argument: a tool an
#     agent does not know exists is never reached for).
# Headroom is ~100 chars, deliberately tight: the next addition argues for its own rent.
# SANCTION (2026-07-27, the D19 retirement + transition digests): AGENTS.md 14100 -> 15400.
# Sized against the PROJECTED end state, not against today's overflow — the file is green at
# 14,048/14,100 as this lands, and a sanction filed at the moment of a red is a sanction filed
# too late to think. The raise is +1,300 against ~1,100 of projected growth, all of it in
# GENERATED blocks that no eviction can offset (see ledger `boot-budget-conflates-generated-
# and-hand-written` for the structural point this sanction does NOT resolve):
#   * ~385 — C1's D19 ban rows in the vocabulary digest. Seven spellings retire together
#     (`implicit`, `trigger_form`, `reeval_chain`, `insertion`, `sanitizer`, `behavior_seed`,
#     plus `model` per adoption ruling 40), at ~55 chars per row for entries carrying several
#     banned spellings against one canonical. D19 requires the retirement and the ban to land
#     TOGETHER, so this cost is not deferrable and not negotiable down.
#   * ~192 — new DAG edges (~64 chars/line, measured over the current 20). The transition adds
#     the lifecycle/enrichment/node-type edges; the mediator relocation removed one.
#   * ~360 — boot-worthy steering gotchas (~180 chars each, measured). The transition has
#     already filed two on master; two more is a conservative estimate for a multi-lane
#     migration, and D14 files them at the moment of correction, not on a budget's schedule.
#   * ~100 — skill-index rows as the D25 channel compiler lands.
#   * ~60  — debt-digest drift. Roughly size-stable (counts by kind + oldest five), but a new
#     ledger KIND or a longer oldest-entry title moves it.
# Headroom after the projection is ~200 chars, deliberately tight in the same spirit as the
# previous sanction: the next addition argues for its own rent.
#
# WHY NOTHING WAS EVICTED, stated because the guard's failure path names eviction first: all
# ~1,100 chars of projected growth are in COMPILED blocks. Trimming a compiled projection to
# fit a budget makes it lie about the registry it renders (C6), and D13's own anti-Goodhart
# clause is that the boot surface is the one document that cannot lie. Evicting hand-written
# prose to pay for generated growth is available but perverse: hand-written content is now the
# MINORITY of the file (6,190 of 14,048) and consists of the router and the standing orders —
# D13's two mandated classes.
# SANCTION (2026-09-05, the September campaign's gotcha yield): AGENTS.md 15400 -> 15700. The
# 2026-07-27 raise projected "~360 — boot-worthy steering gotchas (~180 chars each, measured) ...
# two more is a conservative estimate for a multi-lane migration". That projection is spent: the
# September campaign has filed `prepare-pin-mismatch-never-delete-raw`,
# `suite-meter-reads-a-different-store-under-bare-python` and now
# `node-address-hashes-config-not-code`, and the file sits at 15,517 against a 15,400 ceiling. The
# +300 covers the 117-char overflow and leaves ~183 chars — the same deliberately-tight headroom
# the last two sanctions left, so the next gotcha argues for its own rent.
# The argument for THIS entry's per-session rent, which is the only thing a raise may rest on: the
# failure it names is a FALSE GREEN, and a false green is the one class of trap that a session
# cannot discover by running the thing again — running it again is what produces it. A drained node
# reports COMPLETE in seconds after a code fix because the address hashes config, not code, and an
# agent that reads that as a pass has verified nothing while believing it verified everything. That
# is dangerous-if-missed in exactly the sense the 2026-07-27 sanction used to justify the
# full-tier line. The entry is already at its floor: 318 rendered chars carrying two load-bearing
# halves (why COMPLETE lies, and that the remedy is a fresh HASHED field rather than a deletion —
# a deletion being the intuitive move that destroys the artifact and still does not re-run the
# code). The incident's measurements live in the entry's `evidence` field, which is NOT rendered
# into the boot surface.
# WHY NOTHING WAS EVICTED: unchanged from the 2026-07-27 statement. Hand-written content is the
# router and the standing orders (D13's two mandated classes), and the growth here is a COMPILED
# block — trimming it to fit would make the digest lie about vqc/steering.yaml (C6). The structural
# point this sanction still does not resolve is ledger `boot-budget-conflates-generated-and-hand-
# written`: a generated block and a hand-written paragraph are charged against the same meter.
# SANCTION (2026-09-05, the seed rule that makes the false green recoverable): AGENTS.md
# 15700 -> 16000. The preceding sanction (same day) admitted `node-address-hashes-config-not-code`,
# which names a false green but stops there; Tom then ruled the remedy — "yes always use a new seed
# for these types of things" — and it is filed as the preference
# `re-run-after-a-code-fix-takes-a-new-seed`. The file measures 15,847 against 15,700.
# THE ARGUMENT FOR THIS ENTRY'S PER-SESSION RENT, the only thing a raise may rest on: a diagnosis
# without a remedy is not actionable at boot. An agent that boots only the gotcha knows COMPLETE can
# lie and reaches for the two intuitive repairs — delete the node, or force/re-point the same
# address — and BOTH fail: the first destroys the pre-fix artifact and still does not re-run the
# code, the second is skipped by the runner. The remedy is not derivable from the diagnosis; it has
# to be carried. And the cost of missing it is a whole GPU run believed-verified, which is the
# dangerous-if-missed bar the 2026-07-27 sanction set.
# TIGHTENED FIRST, as the guard's failure path prescribes, and the raise is only the remainder. The
# pair was 15,955 before trimming; the duplicated remedy was cut OUT of the gotcha (D25 — one home
# per fact: the gotcha now says why COMPLETE lies and points at the preference, which says what to
# do) and the preference's own wording was compressed, buying 108 chars. What remains is at its
# floor: bump a HASHED field, never delete, never reuse the address, and the old/new pair is the
# measurement of the fix. Drop any one of those and an agent takes one of the two failing repairs.
# The incidents (the smoke gate's seed 0 -> 2, the one stale screen cell) live in the entry's
# `evidence`, which is NOT rendered into the boot surface.
# Headroom after the raise is 153 chars — deliberately tight, as in the three sanctions above: the
# next addition argues for its own rent.
# WHY NOTHING WAS EVICTED: unchanged from the 2026-07-27 and same-day statements — the growth is a
# COMPILED block, and trimming a compiled block to fit a meter makes it lie about the registry it
# renders (C6). Structural residual unchanged: ledger `boot-budget-conflates-generated-and-hand-
# written`.
# NO SANCTION (2026-09-07, the second composition-distribution knob): the ceiling STAYS 16000. The
# VOCABULARY statute gained one row — `variant_focus / label_changing_edges` — and a 16000 -> 16150
# raise was taken the same day and then GIVEN BACK, because the row had one more notch of tightening
# in it and the guard's failure path says tighten before raising.
# WHAT WAS TIGHTENED, in the order the two passes ran. (1) The `canonical` column carried the sibling
# row's `name (0.0 low .. 1.0 high)` shape and now carries the bare spellings — 52 chars; the bounds
# are at the constants in `cmt.config_levels` and in the entry's own definition, which is where a
# reader who needs them is already going, and the COLUMN's job is the spelling. (2) The row banned
# `partial_lattice` PLUS four re-spellings, and the four cost exactly 67 chars in the compiled table
# — which was the whole raise. They are now named in the entry's definition instead of the `banned`
# tuple: `boundary_pair` / `flip_edge` for the catalog and `focus_weight` / `variant_weighting` for
# the scalar are misleading rather than dangerous, and a reader meets them at the entry, at no
# always-loaded rent.
# WHY `partial_lattice` KEEPS ITS BAN, which is the bar a compiled always-loaded row has to clear:
# it is not a synonym, it is the name of the construction the 2026-09-07 plan audit REJECTED — an
# arbitrary per-base pattern subset, which can silently contain only one label and therefore remove
# the within-base contrast the knob exists to buy. An agent who has not booted this row reaches for
# that design by name (it is the obvious generalization, and it is written down in the audit), builds
# a dataset that looks focused and carries no contrast, and every budget, count and identity guard
# stays green. That is the dangerous-if-missed bar the 2026-07-27 sanction set.
# WHY NOTHING WAS EVICTED: unchanged from the 2026-07-27 and 2026-09-05 statements — the growth is a
# COMPILED block, and trimming a compiled block to fit a meter makes it lie about the registry it
# renders (C6). Trimming the REGISTRY, which is what happened here, is the legitimate move: the
# statute now claims less, and the table renders exactly what it claims. Structural residual
# unchanged: ledger `boot-budget-conflates-generated-and-hand-written`.
# SANCTION (2026-09-24, the steering registry's corrections move into these files): AGENTS.md
# 16000 -> 21000, cmt/sweep/AGENTS.md 6600 -> 8700, cmt/methods/AGENTS.md 2150 -> 2500, and the new
# Turing-scoped file ops/AGENTS.md enters at 3750. Tom, 2026-09-22, verbatim: "i dont think vqc
# should have its own todos since tts covers that. also it should not hold steering as the jarvis
# system handles that." He ratified the amendment that answers it on 2026-09-24 (the merge of
# vqc/proposed/drop-todos-and-steering-registries.yaml). Its part B homes every live steering
# correction as a line in one of these files, with the line's evidence in WikiTom
# model-of-tom/evidence/repos/ComplexMultiTrigger.md, and the proposal names the file for each
# entry. The corrections that were boot: false lived only in vqc/steering.yaml; once the registry
# is deleted, a correction that is not a line here is a correction no session reads, which is the
# failure D14 exists to prevent. TRANSITION.md section 3.5 sets the form: the budget is flexible,
# "I'd rather have it be a bit longer than leave something important out".
# THE ROOT RAISE IS PARTLY TRANSIENT. The generated `vqc-agents-gotchas` block (3,094 chars when
# this landed) still renders the nine boot: true entries from vqc/steering.yaml, five of which are
# now also hand-written lines here. The deletion pull request removes the registry and the block
# together, which returns ~3,100 chars; it lowers the AGENTS.md ceiling to ~17,900 in the same
# change. The hand-written lines add ~4,850 chars, so after the block goes the file measures
# ~17,700, ~1,700 over the old ceiling: that is the permanent growth. ~700 of it is three
# corrections the proposal placed in WikiTom model-of-tom/agent-rules.md
# (`structural-rework-is-cheap`, `agents-must-not-await-buffered-watchers`,
# `pipe-after-a-command-hides-its-failure`); that file sits at its 7,000-byte ceiling with no
# wording left to tighten, so they stay in this repository, where the registry kept them.
# WHAT WAS TIGHTENED FIRST: each line carries the instruction only; the incident, its
# measurements and the dated derivation live in the line's evidence entry, never here. Three pairs
# of entries became one line each: `node-address-hashes-config-not-code` with
# `re-run-after-a-code-fix-takes-a-new-seed` (a diagnosis and its remedy), `powershell-ssh-quoting`
# with `ssh-heredoc-eats-inner-quotes` (one remedy for two shells' quoting), and the two filings of
# the slurm PATH fact.
# The twelve Turing corrections went to ops/AGENTS.md, reached from the root file in one line,
# rather than onto the root file.
# LOWERED (2026-09-24, the deletion pull request the sanction above names): AGENTS.md 21000 ->
# 17900. vqc/steering.yaml, its generated `vqc-agents-gotchas` block and the block's generator are
# deleted, which enacts rulings log row 70 (vqc/adoption.md). The block's nine entries were already
# hand-written lines here or standing orders and Commands lines, so nothing an agent read at boot is
# lost. The router's steering line and the standing order that filed corrections into the registry
# are re-worded to point at Jarvis, and the "Tom preference `<id>`" citations lose their registry
# ids. The file measures 17,813 after the change, so the ceiling keeps the ~90 chars of headroom it
# has: the transient part of the 2026-09-24 raise is returned, and the permanent ~1,800 over the old
# 16000 is the hand-written corrections the sanction above accounts for.
BUDGETS: dict[str, int] = {
    "AGENTS.md": 17900,
    "cmt/engine/AGENTS.md": 1750,
    "cmt/methods/AGENTS.md": 2500,
    "cmt/sweep/AGENTS.md": 8700,
    "ops/AGENTS.md": 3750,
}


def _hand_written_sections(text: str) -> list[tuple[str, int]]:
    """The ``## ``-delimited sections that are NOT a generated marker block, largest first — the
    eviction candidates a budget failure names."""
    chunks: list[tuple[str, int]] = []
    header = "(preamble)"
    body: list[str] = []

    def flush() -> None:
        joined = "".join(body)
        if ":BEGIN" not in joined:  # a generated block is not an eviction candidate
            chunks.append((header, len(joined)))

    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            flush()
            header = line.strip()
            body = [line]
        else:
            body.append(line)
    flush()
    return sorted(chunks, key=lambda c: -c[1])


@pytest.mark.parametrize("rel_path", sorted(BUDGETS))
def test_agents_md_within_budget(rel_path: str) -> None:
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    size = len(text)
    ceiling = BUDGETS[rel_path]
    if size > ceiling:
        candidates = _hand_written_sections(text)[:3]
        listing = "; ".join(f"{h!r} ({n} chars)" for h, n in candidates) or "(none)"
        pytest.fail(
            f"{rel_path} is {size} chars, over its {ceiling}-char budget (D13 `curated-boot-surface`). "
            f"Evict — move-and-cite a hand-written section to the owning module docstring, "
            f"spec/intent.md, or a statute — or file a "
            f"sanction raising the ceiling WITH its justification. Largest hand-written sections: "
            f"{listing}."
        )


# ---------------------------------------------------------------------------
# (2) Generated blocks round-trip byte-stable (regen would be a no-op).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("block", AGENTS_BLOCKS, ids=[b.name for b in AGENTS_BLOCKS])
def test_generated_block_is_byte_stable(block: MarkerBlock) -> None:
    assert current_marker_block(block) == render_marker_block(block), (
        f"the {block.name} block in AGENTS.md is stale (its source registry changed, or it was "
        f"hand-edited) — regenerate: {REGEN_COMMAND}"
    )


# ---------------------------------------------------------------------------
# (3) Standing orders cite. A lenient token set: a constitution id (A#/C#/D#), a spec-intent id
# (P-a..P-g), a named Tom preference, or a hook. An order with NONE of these is an uncited assertion
# the boot surface makes on its own authority.
#
# The spec-section alternative (a `spec` + section-sign token) was DROPPED when the citations were
# retired tree-wide: no standing order can carry that token any more, so keeping it here would be an
# allowed spelling that nothing can spell — dead configuration that reads as a live option (C4/D31).
# ---------------------------------------------------------------------------

_CITATION = re.compile(r"\b[ACD][0-9]+\b|\bP-[a-z]\b|Tom preference|hook")

_STANDING_ORDER_FILES: tuple[str, ...] = tuple(sorted(BUDGETS))


def _standing_order_lines(text: str) -> list[str]:
    """The ``- `` bullet lines inside the ``## Standing orders`` section."""
    out: list[str] = []
    in_section = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_section = line.strip() == "## Standing orders"
            continue
        if in_section and line.startswith("- "):
            out.append(line)
    return out


@pytest.mark.parametrize("rel_path", _STANDING_ORDER_FILES)
def test_standing_orders_cite(rel_path: str) -> None:
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    orders = _standing_order_lines(text)
    assert orders, f"{rel_path} has no '## Standing orders' bullets — the boot surface needs them"
    uncited = [ln for ln in orders if not _CITATION.search(ln)]
    assert not uncited, (
        f"{rel_path} has standing-order lines with no citation token (cite the doctrine / statute / "
        f"preference each operationalizes): {uncited}"
    )
