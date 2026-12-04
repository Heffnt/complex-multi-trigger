"""The machine-readable canonical-home registry.

``HOMES`` is the SSOT for the canonical-home ratchet: each :class:`Home` names a piece of shared
knowledge, the file(s) that own it, the symbols involved, its enforcement tier, and a zero-argument
``guard`` callable that ASSERTS the home is clean on the current tree. A home is registered here ONLY
once its guard passes (register-when-fenced), so the suite stays green and the registry only grows.

The human-readable home map has NO generated file sink (TRANSITION.md §3.1, Phase 1: the facts
stratum was deleted, and a rendered map is a registry restated in prose). :func:`dump_home_map`
renders it ON DEMAND — ``PYTHONPATH=. python -m tests.guards.canonical_homes find <query>`` is the
point lookup, and the whole map is one call away. A meta-guard asserts every registered home has a
live guard; the derived facts a channel needs (the row count, the tier breakdown, the fence
vocabulary) are COMPILED into that channel by ``regen.gen_skill_home_catalog``, so no copy of the
registry can drift.

Guards compose the AST primitives in :mod:`tests.guards.home_guards`; the tier-L DAG-boundary rows
reference the existing ``tests/sweep/test_bb_import_boundary.py`` functions rather than duplicating
their subprocess logic. Most rows are DECLARATIVE (field-driven; see :class:`Home`); the bespoke
``guard=`` escape hatch remains for computed/subprocess fences.

The rows themselves (and their remaining bespoke guard functions) live in the per-group modules
under ``tests/guards/homes/`` — ``{identity, core, data, judges, engine, methods, analysis,
sweep}`` — each exporting one-or-more ``HOMES_<group>`` tuples. This module keeps the ``Home``
record, the declarative driver, the shared builders, and the map/CLI machinery, and aggregates the
group tuples into ``HOMES`` at its BOTTOM (after every name the homes modules import back from
here), reproducing the original registry order exactly — the generated map is order-sensitive.

**CMT's application of C1 ``one-home`` / D2 ``route-through``** (the intent, migrated here from the
dissolved design stratum — TRANSITION.md §3.1). The constitution owns the justification: a second
spelling is a defect that drifts silently, because the duplicating agent does not know the first copy
exists. What is CMT's own, and lives here, is the extension of that discipline beyond registries and
dispatch to EVERY piece of shared knowledge — each shared value, list, formula, key, and boundary
rule has one home that every consumer routes through, with the narrow, individually-named sanctioned
mirrors as the only exceptions.

**The four properties of a home.** It EXISTS (one home for the knowledge); it is REACHABLE (at or
below its consumers' lowest common ancestor on the one-way dependency graph, so no consumer imports
sideways or restates it); it is the SOLE PATH (structural where a consumer can enumerate or derive,
an invariant test where it cannot — the lowest expressible rung); and it is ERGONOMIC (a one-liner,
findable by the very idiom an agent would otherwise type). The last one is not a nicety: an
unfindable home is re-spelled by the next session regardless of how well it is fenced.

**The placement rule.** When two layers both need something and the dependency graph forbids a
sideways import, the thing is homed too high in one sibling — push it DOWN to their common ancestor.
If the shared implementation would drag a dependency one side must not have, share the
interface/vocabulary from below and give each side its own implementation PLUS a conformance test
that fails if the two diverge. Restatement is never an accepted end state; a sanctioned mirror is a
dated exception with a named guard, not a category.

**The read-key discipline.** Reads are disciplined like writes: any join, selection, or pairing key
goes through its one selector. This is the highest-priority class to route correctly and the least
obvious, because a hand-rolled read-key changes no content hash — so every identity guard and the
whole expand-golden stay green while it silently mis-joins and corrupts an analysis. That is why
read-side selectors are registered homes with guards exactly like write-side keystones.

**Share the apparatus, never the claim** — the method-layer rubric, this tree's house form of D16
``apparatus-vs-claim``. The home discipline applies inside method implementations too, but with a
sharp limit: a research method's value is that it is an INDEPENDENT trial. Homing a method's
mechanism converts N independent results into one and opens an unfenced channel through which one
paper's fidelity fix silently rewrites another's numbers — a content hash fences a config, never a
shared helper body. So the extraction question is never "is this duplicated?" but "is this APPARATUS
or CLAIM?":

1. **Extract only code with zero scientific content** — model/payload IO, device/seed/dtype
   handling, capture preambles, optimizer stepping, artifact writing, slug derivation. Test: could a
   bug here be fixed once for every method without any source paper's author objecting that their
   procedure changed? If a reviewer COMPARING methods would want to know the code differs between
   them, it is mechanism and stays per-method.
2. **The silent-edit test gates every extraction.** Would a future edit to the shared code change
   this method's RESULTS with no hash change? If yes, do not share the implementation.
3. **Conventions MUST be shared; drift is a bug, not independence.** The prompt format, the emission
   readout, the tokenization unit, the pooling reduction, the detection emission — two methods that
   MEASURE differently produce incomparable numbers. A convention home is edit-fenced by design, and
   its docstring says so.
4. **Statistics, losses, intervention rules, perturbation-set constructors, elicitation strategies,
   training-corpus recipes, and paper hyperparameters stay per-method EVEN WHEN BYTE-IDENTICAL**
   across two papers. Byte-identity between named baselines is a citation expressed as code, not a
   defect.
5. **Information-tier boundaries beat DRY.** A helper touching a gated oracle accessor must never
   become callable from a blind method; if a blind and an oracle method share a shape, share only
   the primitive BELOW the gate, never the fit above it.
6. **In a designed matched pair (oracle arm vs blind arm), the held-constant half must be SHARED** —
   identical apply code is the experimental control, and duplicating it invites confounding drift
   between the arms.
7. **Extract the thin sliver, not the fat helper.** Where several sites share a preamble but diverge
   in apparatus, the home is the preamble ONLY; a parameterized fat helper re-encodes per-method
   mechanism as arguments.
8. **When implementations must stay apart, share the TYPE/vocabulary plus a conformance test**,
   never a mixin. A per-method declaration is a claim of record that no base-class default may
   silently re-scope.
9. **Kind boundaries are hard walls.** The research kinds never import each other's method code; a
   shared need is homed at their common ancestor below all of them, or it is not shared. A
   resemblance across a forbidden edge is evidence of independence, never a consolidation target.
10. **Cut training at the harness/loss joint.** A shared training home owns optimizer construction,
    stepping, collation, and payload emission; the method owns its loss, its data construction, and
    any alternation schedule. Forcing mitigation training through the production training stage was
    rejected: it would need a hashed loss registry in the core layer, breaking the one-way
    dependency rule, and hashed dataset/checkpoint dimensions on a side branch that must stay
    hash-invisible.

**Why the ratchet is born-fenced / register-when-fenced.** Consolidating a home without its guard
merely resets the clock on the next drift, and a guard with no registry row is invisible to anyone
looking for the home. Landing the home, its guard, and its registry row together is the
zero-tolerance form of "the loadable teaches" (an unfenced consolidation is training data for the
next drift) and "only the executable binds" (only the guard binds the next session). Absence from the
registry means "not yet fenced" — never "sanctioned to restate".

**Why there is a pending tier at all.** A known divergence that is not yet consolidated is recorded
as a holding state rather than silently omitted: the row carries no guard, and instead an ANTI-GUARD
asserts the divergence STILL exists, so the commit that fixes it turns the anti-guard red and forces
graduation or deletion at the point of fix — when the fixer has the context. That is what keeps the
honest list of what is not yet fenced from decaying into a stale document nobody updates.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Callable

if __name__ == "__main__":  # pragma: no cover — the ``-m`` regen/find path
    # ``python -m tests.guards.canonical_homes`` executes this file as ``__main__``. Alias it under
    # its canonical import name BEFORE the bottom homes-module imports run, so the homes modules'
    # ``from tests.guards.canonical_homes import Home`` resolves to THIS (already sufficiently
    # initialized) module instead of re-executing the file a second time — which would re-enter the
    # circular import while a homes module is only partially initialized.
    sys.modules.setdefault("tests.guards.canonical_homes", sys.modules[__name__])

from tests.guards.home_guards import (
    REPO_ROOT,
    assert_ast_pattern_confined,
    assert_call_confined,
    assert_defined_once,
    assert_idiom_implies_route,
    assert_no_kind_name_dispatch,
    assert_no_string_literal,
    assert_no_string_literal_outside_docstrings,
    assert_no_string_literal_tree_wide,
    assert_not_restated_in_channels,
    assert_routes_through,
    assert_source_confined,
    assert_source_confined_tree_wide,
    defining_files,
    source_files_containing,
    tree_wide_fence,
)

# ---------------------------------------------------------------------------
# The frozen Home record.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Home:
    """One canonical home in the registry (= one generated row of the map).

    ``name``       — the stable home name (the map row's first column; unique).
    ``owns``       — one-line description of the shared knowledge this home owns.
    ``home_files`` — repo-relative POSIX path(s) that own it.
    ``symbols``    — the symbol name(s) the home exports (empty for structural/DAG rows).
    ``tier``       — enforcement tier: ``S`` structural · ``L`` import-contract · ``T`` invariant
                     test · ``O`` open/pending (a known divergence not yet fenced — see below).
    ``rationale``  — the per-home "why"; REQUIRED for a declarative or ``O`` row (a bespoke ``guard``
                     carries its rationale in its docstring instead).

    A home is enforced ONE of two ways (exactly one; the ``__post_init__`` invariant):

    * **bespoke** — ``guard`` is a zero-arg callable asserting the home is clean (the escape hatch
      for shapes the field vocabulary cannot express: subprocess DAG-boundary checks, computed
      fences). Declarative fields must all be empty.
    * **declarative** — one-or-more of the field-primitives below are set and ``guard`` is ``None``;
      :meth:`run_guard` composes them (in the fixed order of ``_DECLARATIVE_FIELDS``) into the
      effective guard. This is the low-cost path — a home is a few field entries, not a function.

    A **tier-``O`` (pending)** row is a KNOWN divergence not yet consolidated. It carries neither a
    guard nor declarative fields; instead its ``anti_guard`` asserts the divergence is STILL PRESENT
    (xfail-strict semantics), so the commit that fixes the divergence turns the anti-guard red and
    forces graduation (write the real fence, flip the tier) or deletion at the point of fix. O rows
    render in a SEPARATE, explicitly-unfenced sub-table of the §15.4 map and never in the fenced
    table; the registry ships with zero O rows (they exist for future audit findings).

    A **tier-``R`` (registered)** row is an OWNERSHIP claim without a fence (B6): it claims files
    via ``covers`` (paths or ``dir/`` prefixes) with a required ``rationale`` (the one-line owns),
    and carries no guard / declarative fields / anti-guard. R rows exist so the coverage-partition
    meta-guard (``test_bb_partition.py``) can hold "every live ``cmt`` file claimed exactly once"
    without diluting the fenced tiers into ceremony; a row graduates R→S/L/T when the shared-symbol
    census shows ≥2-package consumers and a cheap fence exists. R rows render in their own
    sub-table of the map (with zero R rows the map is byte-identical to the pre-B6 form).
    """

    name: str
    owns: str
    home_files: tuple[str, ...]
    symbols: tuple[str, ...]
    tier: str
    guard: Callable[[], None] | None = None
    rationale: str = ""
    # The CANON article this home serves (B4): defaults to `one-home` — the default IS the
    # citation, so no row edit was needed. The citation-chain checker resolves it.
    cites: str = "one-home"
    # --- declarative fence fields (each drives one home_guards primitive; see _run_declarative) ---
    defined_once: tuple[str, ...] = ()
    defined_in: tuple[tuple[str, tuple[str, ...]], ...] = ()
    banned_symbols: tuple[str, ...] = ()
    banned_text: tuple[tuple[str, ...], ...] = ()
    routes_through: tuple[tuple[str, tuple[str, ...]], ...] = ()
    call_confined: tuple[tuple[str, tuple[str, ...]], ...] = ()
    no_literal: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    no_literal_ex_doc: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    source_confined: tuple[tuple[str, tuple[str, ...]], ...] = ()
    ast_pattern_confined: tuple[tuple[str, tuple[str, ...]], ...] = ()
    no_kind_dispatch: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    tree_wide_no_literal: tuple[tuple[tuple[str, ...], str], ...] = ()
    # --- B5 tree-wide/conditional fences (default scope = tree-wide-except-home; exemptions are
    #     (path_or_prefix, rationale) pairs — every carve-out carries its why, D2 anti-Goodhart) ---
    source_confined_tree_wide: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    no_literal_tree_wide: tuple[tuple[tuple[str, ...], tuple[tuple[str, str], ...]], ...] = ()
    idiom_routes: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = ()
    # --- D25 channel fence: registry content this home owns may not be hand-restated in the
    #     CONTEXT plane (markdown, .claude/, dev/skills/). Each group is
    #     ``(fragments, exemptions)`` with ``(path, rationale)`` exemption pairs; text inside a
    #     compiled marker block is exempt BY CONSTRUCTION, so "compile it" is the way to comply. ---
    channel_no_restate: tuple[
        tuple[tuple[str, ...], tuple[tuple[str, str], ...]], ...
    ] = ()
    # --- tier-R only: the primary-ownership claim (B6 coverage partition) ---
    covers: tuple[str, ...] = ()
    # --- tier-O only: the anti-guard asserting the divergence still exists ---
    anti_guard: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        has_declarative = any(getattr(self, f) for f in _DECLARATIVE_FIELDS)
        if self.tier == "R":
            assert self.covers, f"tier-R home {self.name!r} needs a non-empty covers claim"
            assert self.rationale, f"tier-R home {self.name!r} needs a rationale (the one-line owns)"
            assert self.guard is None and not has_declarative and self.anti_guard is None, (
                f"tier-R home {self.name!r} is an ownership CLAIM, not a fence — no guard, no "
                f"declarative fields, no anti-guard (fence it and flip the tier to graduate)"
            )
            return
        assert not self.covers, (
            f"home {self.name!r}: covers is the tier-R primary-ownership claim only — a fenced "
            f"row's claim is its home_files (the partition guard reads them directly)"
        )
        if self.tier == "O":
            assert self.anti_guard is not None, (
                f"tier-O home {self.name!r} needs an anti_guard asserting its divergence still exists"
            )
            assert self.guard is None and not has_declarative, (
                f"tier-O home {self.name!r} must NOT be fenced (no guard / declarative fields) — an O "
                f"row is a pending divergence, not a consolidated home; fence it and flip the tier"
            )
            assert self.rationale, f"tier-O home {self.name!r} needs a rationale"
        else:
            assert (self.guard is not None) ^ has_declarative, (
                f"fenced home {self.name!r} needs EXACTLY ONE of a bespoke guard= or declarative "
                f"fields (found guard={self.guard is not None}, declarative={has_declarative})"
            )
            assert self.anti_guard is None, (
                f"home {self.name!r}: anti_guard is only for tier-O pending rows"
            )
            if self.guard is None:
                assert self.rationale, (
                    f"declarative home {self.name!r} needs a rationale (a bespoke guard would carry "
                    f"it in its docstring)"
                )

    def run_guard(self) -> None:
        """Run this home's effective enforcement: the anti-guard (tier O), the bespoke guard, or the
        composed declarative driver — asserting the home is clean (or, for O, still-divergent).
        Tier-R rows have nothing to run: the claim itself is checked by the partition meta-guard."""
        if self.tier == "R":
            return
        if self.tier == "O":
            assert self.anti_guard is not None  # narrowed by __post_init__
            self.anti_guard()
        elif self.guard is not None:
            self.guard()
        else:
            _run_declarative(self)


# The declarative field names, in the FIXED evaluation order the driver applies them (deterministic
# so a failure surfaces the same first-offending primitive every run).
_DECLARATIVE_FIELDS: tuple[str, ...] = (
    "defined_once",
    "defined_in",
    "banned_symbols",
    "banned_text",
    "routes_through",
    "call_confined",
    "no_literal",
    "no_literal_ex_doc",
    "source_confined",
    "ast_pattern_confined",
    "no_kind_dispatch",
    "tree_wide_no_literal",
    "source_confined_tree_wide",
    "no_literal_tree_wide",
    "idiom_routes",
    "channel_no_restate",
)


def declarative_field_names() -> tuple[str, ...]:
    """The declarative fence vocabulary, in evaluation order — the derivation seam for any consumer
    that needs the field list (the audit skill's compiled skip-list block). Enumerating the names by
    hand anywhere else is the D3 failure this exists to prevent."""
    return _DECLARATIVE_FIELDS


def _cmt_top_level_fence(except_path: str) -> tuple[str, ...]:
    """Every top-level ``cmt/`` entry as a fence path EXCEPT ``except_path`` (the home) — the
    computed tree-wide fence that auto-covers a new module. Delegates to the engine's
    :func:`tests.guards.home_guards.tree_wide_fence` (the generalized B1 home of this idiom)."""
    return tree_wide_fence((except_path,))


def _run_declarative(home: "Home") -> None:
    """Compose ``home``'s declarative fields into the effective guard, in ``_DECLARATIVE_FIELDS``
    order. Each field maps to one :mod:`tests.guards.home_guards` primitive."""
    for symbol in home.defined_once:
        assert_defined_once(symbol, home.home_files[0])
    for symbol, files in home.defined_in:
        found = defining_files(symbol)
        assert found == sorted(files), (
            f"{symbol!r} must be defined exactly in {sorted(files)!r}; found {found!r}"
        )
    for symbol in home.banned_symbols:
        offenders = defining_files(symbol)
        assert offenders == [], (
            f"{symbol!r} must be defined nowhere (a retired/duplicate spelling); found {offenders!r}"
        )
    for parts in home.banned_text:
        fragment = "".join(parts)
        offenders = source_files_containing(fragment)
        assert offenders == [], (
            f"the retired idiom {fragment!r} must appear nowhere; found in {offenders!r}"
        )
    for symbol, consumers in home.routes_through:
        assert_routes_through(symbol, consumers)
    for name, allow in home.call_confined:
        assert_call_confined(name, allow)
    for fragments, files in home.no_literal:
        assert_no_string_literal(fragments, files)
    for fragments, files in home.no_literal_ex_doc:
        assert_no_string_literal_outside_docstrings(fragments, files)
    for fragment, allow in home.source_confined:
        assert_source_confined(fragment, allow)
    for pattern, allow in home.ast_pattern_confined:
        assert_ast_pattern_confined(pattern, allow)
    for kinds, files in home.no_kind_dispatch:
        assert_no_kind_name_dispatch(kinds, files)
    for fragments, except_path in home.tree_wide_no_literal:
        assert_no_string_literal_outside_docstrings(fragments, _cmt_top_level_fence(except_path))
    for fragment, exempt in home.source_confined_tree_wide:
        assert_source_confined_tree_wide(fragment, home.home_files, exempt)
    for tw_fragments, tw_exempt in home.no_literal_tree_wide:
        assert_no_string_literal_tree_wide(tw_fragments, home.home_files, tw_exempt)
    for idiom, symbol, route_exempt in home.idiom_routes:
        assert_idiom_implies_route(idiom, symbol, route_exempt)
    for channel_fragments, channel_exempt in home.channel_no_restate:
        assert_not_restated_in_channels(channel_fragments, home.home_files, channel_exempt)


# ---------------------------------------------------------------------------
# Guard builders.
# ---------------------------------------------------------------------------


def _defined_once_guard(symbol: str, home_file: str) -> Callable[[], None]:
    """A guard asserting ``symbol`` is bound at module level in exactly one file (its home)."""

    def guard() -> None:
        assert_defined_once(symbol, home_file)

    return guard


def _guard_mediation_no_causal_verb() -> None:
    """The observational-mediation verdict discipline (§1.7): the conjugated causal verb ``mediates``
    must NOT appear anywhere in the mediation module's raw source. The observational arm's ONLY
    disposition is the associational ``"mediation-consistent association"`` — an association is never
    promoted to a causal claim. (The nouns ``mediation``/``mediator`` and the adjective ``mediated``
    are fine; only the conjugated verb is banned.)"""
    hits = source_files_containing("mediates")
    offender = "cmt/analysis/estimates/mediation.py"
    assert offender not in hits, (
        f"{offender} source contains the conjugated causal verb 'mediates' — the observational "
        "mediation arm may only report the associational 'mediation-consistent association', never a "
        "causal claim (§1.7). Reword to the noun 'mediation' / adjective 'mediated'."
    )


# ---------------------------------------------------------------------------
# Map generation (the AUTO-GENERATED block).
# ---------------------------------------------------------------------------

# The router spec.md still exists (test_repo_root_resolves asserts it); the canonical-home map has
# no file sink at all since the facts stratum was deleted — dump_home_map renders it on demand.
SPEC_PATH = REPO_ROOT / "spec.md"

_MAP_HEADER = (
    "| Home | Home file(s) | Owns | Symbols | Tier |\n"
    "|---|---|---|---|---|"
)


# The banner introducing the pending (tier-O) sub-table — only emitted when O rows exist.
_PENDING_BANNER = (
    "\n**Pending (tier O) — KNOWN divergences awaiting consolidation, NOT fenced homes. Do NOT add "
    "another copy: route through the target home, or fix the divergence and graduate the row to a "
    "fenced tier. Each row's anti-guard asserts the divergence still exists.**\n"
)

# The banner introducing the registered (tier-R) sub-table — only emitted when R rows exist (B6).
_REGISTERED_BANNER = (
    "\n**Registered (tier R) — primary-ownership claims, NOT fences: each row claims the files in "
    "its Covers column for the coverage partition (every live `cmt` file claimed exactly once). "
    "A row graduates R→S/L/T when the shared-symbol census shows ≥2-package consumers and a cheap "
    "fence exists.**\n"
)

_R_MAP_HEADER = (
    "| Region | Covers | Owns | Symbols |\n"
    "|---|---|---|---|"
)


def _render_r_rows(homes: tuple[Home, ...]) -> list[str]:
    """One markdown table row per tier-R claim (region | covers | owns | symbols)."""
    rows: list[str] = []
    for home in homes:
        covers = ", ".join(f"`{c}`" for c in home.covers)
        symbols = ", ".join(f"`{s}`" for s in home.symbols) if home.symbols else "—"
        rows.append(f"| {home.name} | {covers} | {home.owns} | {symbols} |")
    return rows


def _render_rows(homes: tuple[Home, ...]) -> list[str]:
    """One markdown table row per home (name | files | owns | symbols | tier)."""
    rows: list[str] = []
    for home in homes:
        files = ", ".join(f"`{f}`" for f in home.home_files)
        symbols = ", ".join(f"`{s}`" for s in home.symbols) if home.symbols else "—"
        rows.append(f"| {home.name} | {files} | {home.owns} | {symbols} | {home.tier} |")
    return rows


def dump_home_map(homes: tuple[Home, ...]) -> str:
    """Render ``homes`` to the exact content of the canonical-home map.

    The registry is the SSOT and this function is a VIEW of it, rendered on demand rather than
    written to a generated file (the facts stratum that held one is gone — §3.1). Fenced
    homes (tier S/L/T) render in the primary table; pending tier-O rows, if any, render in a
    separate explicitly-unfenced sub-table below. With zero O rows the output is byte-identical to
    the single-table form (so a registry with no pending rows leaves the map unchanged)."""
    fenced = tuple(h for h in homes if h.tier not in ("O", "R"))
    pending = tuple(h for h in homes if h.tier == "O")
    registered = tuple(h for h in homes if h.tier == "R")
    block = "\n".join([_MAP_HEADER, *_render_rows(fenced)]) + "\n"
    if pending:
        block += _PENDING_BANNER + "\n".join([_MAP_HEADER, *_render_rows(pending)]) + "\n"
    if registered:
        block += _REGISTERED_BANNER + "\n".join([_R_MAP_HEADER, *_render_r_rows(registered)]) + "\n"
    return block


def searchable_fragments(home: Home) -> list[str]:
    """The symptom spellings the finder indexes for a home — its symbols PLUS the idiom fragments its
    declarative fields already carry (banned names, no-literal fragments, source/AST-confined
    spellings). Derived from the fields so the index is never a second, drift-prone copy of them."""
    out: list[str] = [*home.symbols, *home.defined_once, *home.banned_symbols]
    out += [s for s, _ in home.defined_in]
    out += ["".join(p) for p in home.banned_text]
    out += [s for s, _ in home.routes_through]
    out += [n for n, _ in home.call_confined]
    out += [f for f, _ in home.source_confined]
    out += [p for p, _ in home.ast_pattern_confined]
    for frags, _ in home.no_literal:
        out += list(frags)
    for frags, _ in home.no_literal_ex_doc:
        out += list(frags)
    for frags, _ in home.tree_wide_no_literal:
        out += list(frags)
    for frags, _ in home.channel_no_restate:
        out += list(frags)
    return out


def find_homes(query: str) -> list[Home]:
    """Homes whose name / owns / rationale / symbols / declarative fragments contain ``query``
    (case-insensitive) — the point-of-write lookup an agent runs before spelling a shared value."""
    q = query.lower()
    hits: list[Home] = []
    for home in HOMES:
        haystack = " ".join(
            [home.name, home.owns, home.rationale, *searchable_fragments(home)]
        ).lower()
        if q in haystack:
            hits.append(home)
    return hits


def _cli(argv: tuple[str, ...]) -> int:
    """The module CLI. ``find <query>`` searches the registry and NEVER mutates any file; bare
    invocation (or ``regen``) regenerates every generated artifact through the ONE regen driver
    (runtime import, no import cycle). The home map itself is no longer among them — it has no file
    sink since the facts stratum was deleted; ``find`` renders from the live registry instead."""
    if argv and argv[0] == "find":
        query = " ".join(argv[1:]).strip()
        if not query:
            print("usage: python -m tests.guards.canonical_homes find <query>")
            return 2
        hits = find_homes(query)
        if not hits:
            print(f"no canonical home matches {query!r} — it may be genuinely un-homed shared "
                  f"knowledge (create a home) or private to one file (not a home).")
            return 0
        for home in hits:
            print(f"[{home.tier}] {home.name}")
            print(f"      home:    {', '.join(home.home_files)}")
            if home.symbols:
                print(f"      symbols: {', '.join(home.symbols)}")
        return 0
    from tests.guards.regen import regen_all

    regen_all()
    return 0


# ---------------------------------------------------------------------------
# The registry. The rows (and their remaining bespoke guard functions) live in the per-group
# modules under ``tests/guards/homes/``; they are imported HERE, at the bottom, so every name a
# homes module needs from this module (``Home``, ``_defined_once_guard``) is already defined when
# the circular import resolves. ROW ORDER IS SACRED: the aggregation below reproduces the original
# registry order byte-for-byte — every generated rendering of the map follows this order.
# ---------------------------------------------------------------------------

from tests.guards.homes import analysis as _homes_analysis  # noqa: E402
from tests.guards.homes import channels as _homes_channels  # noqa: E402
from tests.guards.homes import core as _homes_core  # noqa: E402
from tests.guards.homes import data as _homes_data  # noqa: E402
from tests.guards.homes import engine as _homes_engine  # noqa: E402
from tests.guards.homes import identity as _homes_identity  # noqa: E402
from tests.guards.homes import instruments as _homes_instruments  # noqa: E402
from tests.guards.homes import judges as _homes_judges  # noqa: E402
from tests.guards.homes import methods as _homes_methods  # noqa: E402
from tests.guards.homes import record as _homes_record  # noqa: E402
from tests.guards.homes import registered as _homes_registered  # noqa: E402
from tests.guards.homes import scratch as _homes_scratch  # noqa: E402
from tests.guards.homes import spec_probe as _homes_spec_probe  # noqa: E402
from tests.guards.homes import suite_budget as _homes_suite_budget  # noqa: E402
from tests.guards.homes import sweep as _homes_sweep  # noqa: E402

# --- Interp-analysis infrastructure (RQ-A/RQ-B read-side homes) --------------------------------
# Master-side additions (interp-analysis Waves 1-3) carried across the VQC restructure. These rows
# have NOT been relocated into a per-group homes module (that relocation is owned elsewhere); they
# are defined here inline in the identical Home schema so the same knowledge stays fenced. The
# `build_frontier` master addition is NOT re-listed — the VQC side already ported it into
# `tests/guards/homes/sweep.py`.
HOMES_master_ported: tuple[Home, ...] = (
    Home(
        name="terminal-detector `detection.json` → tidy projection (`_rows_for_detection`)",
        owns=(
            "the ONE walker projecting a terminal detector's detection.json into tidy "
            "auroc/n_pos/n_neg/mean_clean_margin rows (parsed through cmt.detect.DetectionResult)"
        ),
        home_files=("cmt/analysis/tidy.py",),
        symbols=("_rows_for_detection",),
        tier="T",
        rationale=(
            "Terminal detector defenses (clibe/iclscan/identity) write "
            "detection.json under defense_detector+ nodes, but the tidy walk had no projection for them "
            "— every detection AUROC was hand-collected off-tree (the a123 collect_detection.py). Homed "
            "as the sole detection.json→tidy projection, mirroring _rows_for_reconstruction and parsing "
            "exclusively through the DetectionResult typed contract (never a hand-rolled d['auroc']); a "
            "second walker would silently double-count or diverge. The shared 'detection.json' filename "
            "also appears in the WRITER/stage files, so the fence is defined-once on the projection, not "
            "a source-confinement of the filename."
        ),
        defined_once=("_rows_for_detection",),
    ),
    Home(
        name="depth-profile summary registry (`PROFILE_SUMMARIES` / `summarize_profile`)",
        owns=(
            "the depth-curve → scalar summary formulas (min_value / divergence_auc / argmin_depth / "
            "first_drop_depth / peak_strength / …) + the headline-vs-diagnostic split"
        ),
        home_files=("cmt/analysis/frames/profile_summaries.py",),
        symbols=("PROFILE_SUMMARIES", "summarize_profile"),
        tier="T",
        rationale=(
            "The a123 q1_repr.py collapsed per-layer interp curves into scalar depth summaries by hand "
            "(divergence_auc, argmin / first-drop depth). Each formula now lives ONCE in "
            "summarize_profile with the headline/diagnostic split declared in PROFILE_SUMMARIES; a "
            "re-implemented summary elsewhere would silently redefine a depth-law quantity the RQ-A "
            "screen rests on."
        ),
        defined_once=("PROFILE_SUMMARIES", "summarize_profile"),
    ),
    Home(
        name="metric-orientation registry (`METRIC_ORIENTATION` / `oriented_divergence`)",
        owns=(
            "metric_name → similarity/distance/decodability orientation (+ the target_rank inversion); "
            "the sign-error guard for depth-profile divergence"
        ),
        home_files=("cmt/analysis/frames/profile_summaries.py",),
        symbols=("METRIC_ORIENTATION", "oriented_divergence", "orientation_of"),
        tier="S",
        rationale=(
            "q1_repr.py carried a hand comment that procrustes_dist is a DISTANCE while cka is a "
            "SIMILARITY — the exact read-key that silently flips a correlation's sign. Homed as "
            "METRIC_ORIENTATION; oriented_divergence / orientation_of are the sole sign path and FAIL "
            "LOUD (KeyError) on an unregistered metric — no silent default orientation. A CPU "
            "completeness guard (test_bb_profile_summaries::test_every_taxonomy_metric_is_classified) "
            "enumerates the real cmt.methods.taxonomy.TAXONOMY and forces every interp metric to be "
            "oriented or exempted."
        ),
        defined_once=("METRIC_ORIENTATION", "oriented_divergence", "orientation_of"),
    ),
    Home(
        name="the three M response forms (`M_RESPONSE_FORMS`)",
        owns=(
            "the value / null_excess / model_diff M-frame response columns every downstream "
            "family selects its M y-column from"
        ),
        home_files=("cmt/analysis/frames/m_frame.py",),
        symbols=("M_RESPONSE_FORMS",),
        tier="T",
        rationale=(
            "The M-frame surfaces three response forms (raw value, null-relative null_excess = value − "
            "null_control, twin model_diff); null_excess is the honest default for the screen + "
            "mediation. Named once so the frame schema and every consumer route through the tuple, "
            "never a re-spelled triple that silently omits a form."
        ),
        defined_once=("M_RESPONSE_FORMS",),
    ),
    Home(
        name="complexity SCREEN (`run_screen` / `arity_consistency`)",
        owns=(
            "the within-arity, per-model exploratory complexity screen: Spearman ρ of every "
            "scalar_metric_names() metric vs every Y outcome + headline M-summary, the BH-q honesty "
            "column, the |ρ|>threshold collinearity clustering, and the arity ρ-of-ρs consistency"
        ),
        home_files=("cmt/analysis/estimates/screen.py",),
        symbols=("run_screen", "arity_consistency", "ScreenResult", "bh"),
        tier="T",
        rationale=(
            "The a123 q3_complexity.py ranked complexity against representation / detectability by hand "
            "(within-arity Spearman + BH-q + collinearity clusters + arity ρ-of-ρs). Homed as the ONE "
            "exploratory screen complementing the J=1 CONFIRM fit; the Benjamini–Hochberg step-up (bh) "
            "and the complexity-vs-outcome correlation live here once (no existing BH home in "
            "estimates/), so a sibling cannot re-implement a divergent screen. base_model is a hard "
            "grouping key — cross-model is never pooled."
        ),
        defined_once=("run_screen", "arity_consistency", "ScreenResult", "bh"),
    ),
    Home(
        name="observational-mediation verdict discipline (no causal verb)",
        owns=(
            "the load-bearing associational-verdict rule: the observational Baron–Kenny arm reports "
            "ONLY 'mediation-consistent association', never the conjugated causal verb 'mediates'"
        ),
        home_files=("cmt/analysis/estimates/mediation.py",),
        symbols=("MEDIATION_CONSISTENT",),
        tier="L",
        guard=_guard_mediation_no_causal_verb,
        rationale=(
            "The mediation arm was deleted in 5e24025 and reinstated OBSERVATIONAL-ONLY: it fits the "
            "indirect effect ab but must never promote an association to a causal claim (the "
            "interventional test is future work). The conjugated verb 'mediates' is banned from the "
            "module source; the only disposition is the associational MEDIATION_CONSISTENT. Fenced by a "
            "raw-source absence guard (the phase test test_causal_verb_absent_from_source mirrors it)."
        ),
    ),
)

HOMES: tuple[Home, ...] = (
    *_homes_identity.HOMES_identity,
    *_homes_core.HOMES_core_substrate,
    *_homes_judges.HOMES_judges,
    *_homes_data.HOMES_data_attack,
    *_homes_core.HOMES_core_attack_metrics,
    *_homes_engine.HOMES_detect,
    *_homes_engine.HOMES_engine,
    *_homes_methods.HOMES_methods,
    *_homes_judges.HOMES_judges_parsing,
    *_homes_data.HOMES_data_corpora,
    *_homes_identity.HOMES_identity_nav,
    *_homes_core.HOMES_core_config,
    *_homes_analysis.HOMES_analysis_read,
    *_homes_sweep.HOMES_sweep,
    *_homes_data.HOMES_data_registry,
    *_homes_core.HOMES_core_rehash,
    *_homes_analysis.HOMES_analysis_phase1_repairs,
    *_homes_core.HOMES_core_scoring_stage,
    *_homes_analysis.HOMES_analysis_facade,
    *_homes_methods.HOMES_methods_phase3,
    *_homes_methods.HOMES_methods_optimize,
    *_homes_methods.HOMES_methods_scan_vocab,
    *_homes_core.HOMES_core_chain,
    *_homes_data.HOMES_data_datagen,
    *_homes_core.HOMES_core_provenance,
    *_homes_analysis.HOMES_analysis_friendly,
    *_homes_engine.HOMES_engine_probe,
    *_homes_sweep.HOMES_sweep_dag,
    *_homes_sweep.HOMES_sweep_pending,
    *_homes_scratch.HOMES_scratch,
    *_homes_suite_budget.HOMES_suite_budget,
    # The D15/D17 recorder (2026-09-14), placed beside the suite meter it is built to the shape of:
    # both are tests/-scoped shared machinery with a bespoke raw-source fence over the tests/ tree.
    *_homes_record.HOMES_record,
    *_homes_spec_probe.HOMES_spec_probe,
    # Interp-analysis Waves 1-3 read-side homes ported from master across the VQC restructure
    # (fenced S/L/T; defined inline above). Placed among the fenced rows, before the tier-R block.
    *HOMES_master_ported,
    # The transition instruments (2026-07-27): the machine-readable §5.1 identity-change table and
    # the generalized artifact-tree migration instrument that consumes it. Fenced S rows, so they
    # also carry their own partition claim.
    *_homes_instruments.HOMES_instruments,
    # The September record surface (S1-september §3): the tracking seam and the loss-curve
    # contract. Their engine-side halves (logprobs, divergence) sit in HOMES_engine above, beside
    # the perplexity home whose torch-boundary split they follow.
    *_homes_core.HOMES_core_records,
    # The CONTEXT-PLANE rows (D25): registry knowledge fenced in the natural language agents read,
    # rather than in cmt/ code. Appended after the fenced code rows, before the tier-R block.
    *_homes_channels.HOMES_channels,
    # Tier-R coverage-partition claims (B6) — appended LAST so the fenced-map portion of the
    # generated map block stays byte-stable (R rows render in their own sub-table).
    *_homes_registered.HOMES_registered,
)


if __name__ == "__main__":
    raise SystemExit(_cli(tuple(sys.argv[1:])))
