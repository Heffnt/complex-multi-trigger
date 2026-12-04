# B10 — Spec strata split

**Cites:** D10 `stratified-spec`, D11 `intent-outranks-code`, D12 `reconcile-to-spec`.
**Depends on:** B2 (ledger), B3 (facts). **Blocks:** B11, B14.

## Problem

`spec.md` (~3,600 lines) interleaves three strata with different change semantics — intent
(why; §0), design (what should be; §§1–12), facts (what is; the §15.4 generated block, §14
glossary, §15.5 lists) — so a spec/code mismatch is ambiguous between rot, violation, and
work-in-flight. Tom's two workflows (agents resolving ambiguity from intent; reshape-design-
then-align-code) read/write different strata and need them separable.

## Target layout

```
spec/
  intent.md            # §0 verbatim (P-a..P-g + the causal framing) + an amendment-log section
  design/
    data-model.md      # §2         scope.md        # §1
    attack.md          # §3         functions.md    # §4
    identity.md        # §5, §6     evaluation.md   # §7, §8
    sweep.md           # §9         engine.md       # §10
    methods.md         # §11, §12   testing.md      # §13 remnant (see B14)
  facts/               # from B3 (home-map, registries, glossary, dag)
  ledger → vqc/ledger.yaml (pointer note, not a copy)
```

`spec.md` itself becomes a one-page router (title, strata explanation, table of contents with
links, adoption pointer to `vqc/`). Keep it — hundreds of references to "spec.md" exist in
docstrings and docs; the router preserves them. Section anchors: each design doc records its
legacy section numbers in front-matter so the numbered citations that then existed remained
resolvable via the router's table.

## Mechanics

1. **Front-matter schema** (every `design/*.md`):
   ```yaml
   status: aligned        # aligned | ahead | amending
   sections: ["§9"]       # legacy spec.md section numbers
   updated: 2026-07-07
   debts: []              # ledger ids when status != aligned
   ```
2. **Status-is-derived check** (D10 anti-Goodhart): a guard asserting `status: aligned` ⟺
   `debts` empty ⟺ no open ledger `alignment` entry cites this doc. Front-matter parses
   fail-loud.
3. **Citation-resolution check:** design docs cite intent entries (P-a..P-g) and/or CANON
   articles; every citation resolves (extends the B4 checker).
4. **The migration is a MOVE, not a rewrite.** Content relocates verbatim except: (a) delete
   the "four-question test" dead reference in §13.1 (rulings log #10); (b) the §15.4 block is
   replaced by a pointer to `spec/facts/home-map.md` (generator gains/loses a sink — equality
   guard follows); (c) restatements of P-a..P-g inside design sections become citations.
   Anything tempting a rewrite gets a ledger entry instead.
5. **Update every in-repo reference**: grep for the section-number citation form in `cmt/**`, `tests/**`,
   `AGENTS.md`, `dev/skills/**`; repoint or leave routed via the section table (leaving routed
   is acceptable — the router resolves them; do not chase every docstring).
6. The `canonical-home-audit` skill reads the map from its new home (`spec/facts/home-map.md`)
   — update its `mapPath` handling.

## Definition of done

Tree in place; router spec.md; front-matter + derived-status + citation checks green; §15.4
equality guard green against the new sink; four-question text gone; suite green; mypy Success;
expand-golden untouched. First real use (running an actual design change through
reshape-then-align) is NOT part of this phase — it is the acceptance test of the doctrine and
happens with the next natural design change.
