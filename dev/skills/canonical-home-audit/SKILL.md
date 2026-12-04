---
name: canonical-home-audit
_skill_id: canonical-home-audit
description: Periodic backstop that sweeps the CMT tree for code that reimplements, bypasses, or restates a designated canonical home (registry / SSOT / keystone / single-home helper) instead of routing through it. Run it as the tier-P guard behind the structural / import-linter / invariant-test enforcement — on a schedule, or before a release / after a large change. Requires the Workflow tool (multi-agent; opt-in / billed).
---

# canonical-home-audit

> Registry row: `canonical-home-audit` in `vqc/skills.yaml` (D25 `compiled-channels`). The row owns
> this skill's trigger, description, cadence and meter; the front matter above is guarded equal to
> it. Everything below is procedure — hand-written intent — except the one compiled block.

The **tier-P** enforcement in CMT's single-home discipline. Tiers S (structural), L (import-linter), and T (invariant test) fence individual homes; this skill is the
backstop that catches whatever escapes them in the long tail. It re-runs the divergence sweep that
produced `dev/handoff/ssot-divergence-audit-2026-07-04.md` and reports any NEW divergence since the
last clean run.

**What the mechanical layer now handles (so the audit does NOT re-hunt it).** Since the 2026-07-06
expansion the S/L/T guards are declarative data (`tests/guards/canonical_homes.py` `Home` fields),
two AST primitives fence shape-level idioms (`assert_ast_pattern_confined` — whitespace/rename-robust)
and whole-function copy-paste (`find_clone_clusters` / `assert_no_clones`, a blocking tree-wide gate),
and stage homes fence node-work (a method can't self-score / self-train). The audit's job is the
**semantic tail those cannot see**: same-computation-different-code, misplaced node-work that dodges a
keystone, hand-rolled read-keys, and genuinely un-homed shared knowledge. It also applies the §15.6
apparatus-vs-claim rubric — a method-layer *duplication* is only a finding when it is apparatus or a
convention, never when it is a paper's mechanism (byte-identical or not).

## When to run

- On a schedule (e.g. weekly), as a drift monitor.
- Before a release, or after a large refactor / a batch of new methods.
- Whenever the `HOMES` registry changes (new home, relocation) — to confirm consumers routed through it.

Do **not** run it as a blocking pre-commit hook — it is a multi-agent workflow (minutes, billed). It
is a monitor, not a gate; the gates are the S/L/T guards.

## The one rule it checks

Every piece of shared knowledge has exactly one **canonical home**, and every consumer routes through
it — never re-spells a registry list, re-implements a keystone, recomputes a metric/key, or restates
a definition across a boundary. A finding is any code that violates this. A **sanctioned** exception
is only a DAG-forced mirror the registry has NOT yet relocated; after the relocation work lands, the
sanctioned list should shrink toward zero — a *growing* sanctioned list is itself a signal.

## Method (derive the catalog from the registry — do not restate it)

The audit must itself obey the discipline: its catalog of homes is **read from the `HOMES`
registry**, never hardcoded in this skill (that would be a second copy of the home list). The block
below is COMPILED from that registry by `python -m tests.guards.regen`, so it cannot go stale:

<!-- vqc-skill-home-catalog:BEGIN — the audit skill's factual section — how to reach the live HOMES registry and what the fence vocabulary is (D25: factual sections of skill bodies are generated-or-guarded); the procedure prose around it is the skill's legitimate hand-written intent. Regenerate: PYTHONPATH=. python -m tests.guards.regen -->
**Load the catalog from the registry — never from a copy.** The canonical-home registry is `HOMES` in `tests/guards/canonical_homes.py`; reach it with

```
PYTHONPATH=. python -m tests.guards.canonical_homes find <query>   # point lookup
PYTHONPATH=. python -c "from tests.guards.canonical_homes import HOMES, dump_home_map; print(dump_home_map(HOMES))"   # the whole map
```

Live registry: **295 rows** (27 L, 1 O, 107 R, 148 S, 12 T) — tiers are S structural · L import-contract · T invariant test · O pending divergence · R ownership claim.

**Do not re-report what a declarative field already fences.** The fence vocabulary is `defined_once`, `defined_in`, `banned_symbols`, `banned_text`, `routes_through`, `call_confined`, `no_literal`, `no_literal_ex_doc`, `source_confined`, `ast_pattern_confined`, `no_kind_dispatch`, `tree_wide_no_literal`, `source_confined_tree_wide`, `no_literal_tree_wide`, `idiom_routes`, `channel_no_restate` — read each row's set fields and treat them as the skip-list.
<!-- vqc-skill-home-catalog:END -->

Steps:

1. **Load the catalog** with the command in the compiled block above. Each row is a home. The
   allowed restatements are whatever the CODE sanctions, never a prose list: the tier-O rows in the
   catalog (a known divergence held open by an anti-guard) and the `allow_clusters` argument of
   `tests/guards/test_bb_canonical_homes.py::test_no_unsanctioned_clones`. `spec/design/homes.md`
   used to carry a hand-written version of this and was deleted by TRANSITION.md §3.1 — an
   enumerated exemption list in prose is exactly the drift the audit exists to catch.
2. **Fan out finders by region** across the live tree (`cmt/`, `sweep.py`; ignore `output/`,
   `data/`, `reference_repos/`, `dev/`, `unsloth_compiled_cache/`, `graphify-out/`). Each
   finder greps + reads its region for the FOUR semantic signatures the mechanical guards miss:
   (a) **same-computation-different-code** (the all-False class — structurally different spellings of
   one predicate/formula; no text or AST-shape guard catches it); (b) **misplaced node-work** (a
   method computing a scoring/training/inference result inline instead of emitting a payload for a
   downstream node — dodging a stage keystone); (c) **hand-rolled read-keys** (a join/selection/
   pairing key not routed through its selector — the silent-corruption class); (d) **missing homes**
   (shared knowledge with 2+ consumers and no home at their LCA). Derive the skip-list from the
   declarative `Home` fields enumerated in the compiled block above — do not re-report what a set
   declarative field, or the clone backstop, already fences.
3. **Adversarially verify** each candidate: read the actual code AND the home; refute if it matches a
   still-pending relocation (sanctioned), is test-only, or is a paper's **mechanism** (the §15.6
   apparatus-vs-claim rubric and the silent-edit test — a mechanism resemblance is NOT a finding);
   else confirm, classify, and judge identity-preserving.
4. **Completeness critic + loop** until a dry round (K consecutive rounds find nothing new).
5. **File each confirmed finding as a tier-`O` row** in the `HOMES` registry (name, owning file(s),
   symbols, `rationale`, and an `anti_guard` asserting the divergence STILL exists via the
   `home_guards` primitives — e.g. `defining_files(sym)` has ≥2 entries, or `source_files_containing`
   the idiom is non-empty). The fixing commit then turns the anti-guard red and forces graduation to a
   fenced tier or deletion at the point of fix. Regenerate the compiled channels
   (`PYTHONPATH=. python -m tests.guards.regen`). Report the registry diff
   (new O rows, graduations, deletions), not stale prose.

Prefer the reference workflow in this directory (`workflow.js`) — invoke it with the Workflow tool.
It orchestrates only; its agents load the catalog from the registry with the command above, so it
stays in sync automatically.

```
Workflow({ scriptPath: "dev/skills/canonical-home-audit/workflow.js" })
```

## Output

The report is the **registry diff**, plus counts and trend — never a single scalar ratio (a ratio is
Goodharted by deleting O rows). State: new tier-O rows filed this run (name + the fix that graduates
them + whether it re-keys), any O rows that graduated to a fenced tier or were deleted since the last
clean run, the fenced-home count and the pending (O) count with per-row age, and a coverage statement.
A clean run says so. Every finding lands as an O row (above), not as prose that goes stale.

## Health signals (read the trend, not just the count)

- **New 🔧 same-computation-different-code** (an all-False-class semantic dup) → file an O row; its
  graduation is a new keystone + `routes_through` fence.
- **New 📦 restatements** → a home was added in a sibling instead of the LCA; relocate to the LCA + guard.
- **New ⚠️ read-keys** (a hand-rolled join/selection/pairing key) → highest priority; these corrupt
  silently and are invisible to the expand-golden.
- **New 🚧 misplaced node-work** (a method self-scoring/-training/-inferring) → the stage-home boundary
  leaked; the fix is to emit the payload and let the runner nest the eval node.
- **Fenced count monotone up, pending count with ages** = the discipline is working; a **growing**
  sanctioned-mirror list, or O rows aging without graduation, = it is regressing.
- **O-row deletions not paired with a graduation** → the metric is being gamed; the finders will
  re-discover a still-live divergence and re-file it (visible as oscillation).
