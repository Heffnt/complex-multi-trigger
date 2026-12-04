# B13 + B14 — Vocabulary fence family, dead-code guard, and spec dissolutions

**Cites:** C2 `one-name`, C4 `live-tree`, D10. **Depends on:** B1, B3, B10. Final phases.

## B13a — Vocabulary statute (first-class `one-name` fences)

Today `one-name` enforcement is scattered: `banned_text`/`banned_symbols` fields on individual
`HOMES` rows, prose in AGENTS.md Vocabulary and the spec's glossary. Make the vocabulary a statute:

1. `tests/guards/vocabulary.py`: `VocabEntry(concept, canonical, banned, definition, scope)` —
   e.g. `("backdoor activation verb", "activates/activating", ("fires", "firing"),
   "the canonical verb for the function evaluating true on a row", "cmt/")`. Transcribe from
   AGENTS.md Vocabulary + the spec's glossary + the existing banned-spelling rows: activates/fires,
   clean/poisoned, backdoor/non-backdoor, benign-SFT-not-clean-data, input/output (never
   `instruction`), `n_activating` (never `n_firing`), target_rate (never
   `target_behavior_rate`), suspicion-vs-score, plantedness (never convergence/stagnation),
   `*_drop = before - after`, twin (never reference-duplication vocabulary).
2. One parametrized guard: each entry's `banned` spellings appear nowhere in scope
   (docstring-exempt where the banned term is legitimately discussed — same primitive family).
   `HOMES` rows whose `banned_text` duplicates a vocab entry drop the field and cite the
   statute (one home for the fence).
3. `spec/facts/glossary.md` + the AGENTS.md vocabulary digest regenerate FROM this statute
   (B3's `# B13` note graduates).

## B13b — Dead-code guard (`live-tree`)

Off the B1 index: a module-level public symbol (no `_` prefix) with ZERO references outside its
defining file is dead-code-suspect.

1. First run is a TRIAGE REPORT, not a gate: expect legitimate classes — public API /
   `__init__` re-exports, the `cmt.tom_quest` facade surface, CLI entry points
   (`__main__`-reached), registry members reached by registration side-effect, symbols consumed
   only by `tests/` (policy: count tests as consumers — a symbol only tests use is still
   suspect; flag separately).
2. Guard ships with an allow-list-with-rationale for the legitimate classes (structural where
   possible: derive the facade surface from `cmt/tom_quest/__init__.py`'s `__all__` instead of
   listing names). Everything else: delete (version control is the just-in-case) or justify.
3. Registry-member liveness (a registered dataset/defense/tuning member no sweep YAML names)
   is REPORTED, not gated — sweeps toggle by commenting (standing constraint #4), so absence is
   not death. Report only.

## B14 — Dissolve §13.1 and §15 into citations

After B10 (strata) and B4 (CANON):

1. `spec/design/testing.md` (§13 remnant): the §13.1 principle prose is replaced by citations —
   deep-modules → C5/A1 note; verification ladder → D1; test-inclusion rubric → D7/D8 (the
   "~0 complexity" rubric is RETIRED, rulings log; the fail-loud/no-mode-flags/functional-core
   one-liners each get their article citation or, where genuinely domain-specific, stay as
   design statements citing upward). §13.2's specific-test inventory STAYS (it is design, not
   principle).
2. §15 (now `spec/design/` + facts): the four-properties/ladder/ratchet prose is replaced by
   citations to C1/D1/D2 and the constitution's ratchet language; §15.4 already points at
   facts (B10); §15.5 sanctioned-mirrors + §15.6 apparatus-vs-claim stay as the statute
   surface they are (D16 cites §15.6 as its house form — keep the rubric text, add the D16
   citation).
3. Grep for restated principle sentences across `spec/design/*` and replace with citations
   (the B1 fragment index makes this cheap). Rule of thumb: a design doc may APPLY a principle
   in domain terms; it may not RE-DERIVE or restate its justification.

## Definition of done

Vocabulary statute is the single source for fences + glossary + digest; dead-code guard green
with rationaled allow-list and its first triage report actioned; §13.1/§15 principle prose
replaced by citations; the citation checker (B4) covers the new links; suite green; mypy
Success; expand-golden untouched. Close out: run the conformance meta-check (constitution
*Adoption*) — citation chain complete, no orphan statutes, every binding doctrine instantiated
or carried as explicit ledger debt — and record the result in the ledger.
