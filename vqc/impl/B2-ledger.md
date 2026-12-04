# B2 — The debt ledger

**Cites:** constitution *The debt ledger*, C8 `descend`, D12 `reconcile-to-spec`.
**Blocks:** B8, B10, B12. Small phase; can start in parallel with B1.

## Target

`vqc/ledger.yaml` — the single machine-readable home for everything known-to-be-not-yet-true:
descent debt, alignment debt, pending fences (tier-O), steering graduations.

### Entry schema

```yaml
- id: B5            # stable, short
  kind: descent     # pending-fence | descent | alignment | steering-graduation
  created: 2026-07-07
  cites: D2         # constitution article, statute, or spec design unit it serves
  title: one line
  graduates_when: one-line human-readable condition
  anti_guard: guards.ledger.b5_still_open   # OPTIONAL dotted ref, see below
  notes: optional free text
```

### Anti-guard mechanism

`tests/guards/ledger_guards.py`: a registry `LEDGER_ANTI_GUARDS: dict[str, Callable[[], None]]`
mapping entry ids to zero-arg callables that assert the gap STILL EXISTS (xfail-strict — the
same semantics as the existing tier-O `anti_guard` in `canonical_homes.py`, and it should reuse
that machinery/primitives). A pytest test parametrizes over ledger entries that declare an
`anti_guard` (derive the parametrization from the YAML — D3) and runs each. The commit that
closes a gap without clearing its entry goes red at that commit.

### Meta-checks (one test module)

- Every `anti_guard` dotted ref resolves.
- Every `cites` resolves (constitution article ids are a hardcoded frozen set until B4's CANON
  registry lands, then derived — leave a `# B4:` comment).
- No duplicate ids; `created` parses as a date.
- Ledger health is REPORTED (counts by kind, age of oldest entries) — printed by a small
  `python -m` tool, never asserted as a threshold (trend, not scalar; constitution *ledger*
  section).

## Migration

1. Move the bootstrap table from `vqc/adoption.md` into `ledger.yaml` (kind `alignment` for
   spec-shaped work, `descent` for mechanism work); replace the table in adoption.md with a
   pointer.
2. The 7 tier-O rows in `HOMES` get ledger entries (kind `pending-fence`) whose `anti_guard`
   refs point at the EXISTING tier-O anti-guards — do not duplicate the check; the ledger entry
   references, the `Home` row keeps owning it (one home).

## Definition of done

Ledger exists with all bootstrap + tier-O entries; anti-guard runner and meta-checks green;
adoption.md table replaced by pointer; suite green; mypy Success.
