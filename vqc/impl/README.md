# VQC implementation plan

How to take CMT from today's state to full VQC Constitution enforcement. Read
`vqc/constitution.md` (the law) and `vqc/adoption.md` (CMT's binding + rulings log) BEFORE any
spec in this directory — every spec cites articles (C_n ideals, D_n doctrines) defined there.
When a spec's *why* seems underspecified, `vqc/rationale.md` preserves the full design
arguments — consult it before re-deriving or second-guessing a ruling.

Each `B*.md` file here is a self-contained work order for one bootstrap-ledger entry (or a
bonded pair). An implementing agent should be able to execute a spec without access to the
design conversation.

## The `M*` series — per-METHOD fidelity work orders

`M*.md` files are the same artifact for a different subject: one ported research method whose
faithfulness to its paper Tom has ruled on, written so the implementing agent needs neither the
walkthrough transcript nor a re-reading of the paper to start. They are NOT bootstrap phases and
take no position in the dependency graph below — each names its own `Depends on:` line (so far,
"nothing"). Their standing shape: a **Rulings** section (what Tom decided), a **Ground truth**
section that is authoritative and must NOT be re-derived, a **Build** list, a **Verify** bar, an
explicit **Out of scope**, and a **Could not verify** list whose items are carried forward into
`vqc/ledger.yaml` rather than silently resolved.

They also inherit the standing constraints below with ONE exception, and it is the exception worth
stating up front: **constraint 1 (identity-preserving) does not bind an `M*` order.** A fidelity
repair usually changes the statistic, so it re-mints addresses BY DESIGN (D22) — and says so in its
own ledger row, which is also where it records what the pre-repair nodes actually were.

| Order | Method | Ruled | Landed |
|---|---|---|---|
| `M1-token-label-zscore-zdefence-fidelity.md` | `token_label_zscore` → Z-Defence (He et al., EMNLP 2023), Z-Token arm | 2026-08-17 | 2026-08-17 |
| `M2-graceful-fidelity.md` | `graceful` → GraCeFul (Wu et al., COLING 2025) | 2026-08-17 | 2026-08-17 |
| `M3-dra-gradsim-fidelity.md` | `dra_gradsim` → DRA / GradSim-DRA (Pan et al., ICML 2026) | 2026-08-17 | 2026-08-17 |

## Campaign work orders

| Order | Campaign | Ruled | Landed |
|---|---|---|---|
| `S1-september.md` | September — a123's successor: new tree, 3-model roster, fixed 10 epochs, HP sweep, logprob/KL/wandb records, GPU allocation through tom.quest | 2026-09-03 | — |
| `S2-september-hp-sweep.md` | September HP sweep — the staged search for the one global LoRA training recipe that plants to soft plantedness ≈ 1 at epoch 10 on every model, setting and function; a sub-order of S1 that blocks its §3 lock | 2026-09-04 | — |

`S1-september-explained.md` sits beside that order and is **DERIVED, not authority**: a
build-from-nothing explanation of the same campaign for a reader who has the context paged out. It
cites the order, `cmt/sweep/AGENTS.md`, `dev/handoff/SEPTEMBER-OVERNIGHT.md` and the code for every
load-bearing fact, and decides nothing. On any conflict the order wins.

## Ordering and dependencies

```
B1 guard engine  ──────────┬──> B3+B4 facts + CANON ──> B14 dissolve §13.1/§15
   (blocks most)           ├──> B5+B6 homes scale-up ──> (homes campaign)
                           ├──> B7 declared DAG
                           ├──> B8 witness faults  <── B2 ledger
                           └──> B13 vocab + dead-code
B2 ledger ─────────────────┬──> B8, B10, B12
B9 nuisance fixture ───────── independent
B10 spec split ────────────┬──> B11 AGENTS.md restructure
B12 steering registry ─────┘
```

Recommended execution order: **B1 → B2 → (B3+B4) → (B5+B6, B7 in parallel) → (B8, B9, B10 in
parallel) → (B11, B12) → (B13, B14)**. Every phase is independently valuable; there is no big
bang and no phase may be left half-landed on master.

## Model-tier guidance (when running phases as agent campaigns)

- **Sonnet** — mechanical, verifiable-by-machine work: index plumbing, row migrations,
  witness backfill drafting (the kill-check verifies each one), generated-block wiring,
  census/annotation fan-outs.
- **Opus** — judgment inside a fixed frame: authoring fences, triaging violations surfaced by
  new tree-wide defaults, spec surgery, per-region home proposals, hook design.
- **Fable** — contested rulings and load-bearing seams: partition/boundary adjudication,
  apparatus-vs-claim calls, anything touching identity machinery or the constitution text,
  final review of each phase's diff.

## Standing constraints (every phase, non-negotiable)

1. **Identity-preserving.** No content hash may change: `tests/sweep/test_bb_expand_golden.py`
   stays byte-identical. Nothing in this campaign is an authorized rehash. A change that would
   re-key (e.g. a home relocation) is NOT made — it is filed as a ledger entry instead.
2. **Verification bar per phase:** full CPU suite green
   (`pytest -m "not gpu"` — on Windows dev boxes:
   `PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml python -m pytest -m "not gpu"`),
   `uvx mypy --no-incremental` ends **Success**, expand-golden byte-identical, and the phase's
   own definition-of-done from its spec.
3. **The load-bearing suite must not be weakened** (AGENTS.md list). This prose rule stays in
   force until B8's claims machinery replaces it (rulings log #2).
4. **Do not delete commented-out entries in `sweeps/` YAML** — they are toggles.
5. `rg` in this repo has no lookaround; keep guard/grep patterns simple.
6. Core/sweep import no research modules; `import cmt.sweep` pulls zero torch/vllm. The two
   import-boundary tests stay green.
7. Commit per phase (or per coherent sub-step), clean tree before any GPU/sweep run, no
   commits without being asked by Tom for work outside this plan.
8. When a phase changes `HOMES` or the generated home-map block: regenerate via
   `PYTHONPATH=. python -m tests.guards.canonical_homes` — never hand-edit the generated block.
9. On completing a phase, update `vqc/adoption.md`'s bootstrap table status (until B2 lands;
   after B2, update `vqc/ledger.yaml`).

## Current-state facts (measured 2026-07-07)

- Live tree: 263 `.py` files / ~44.4k lines under `cmt/`.
- `HOMES` registry: 76 rows (69 fenced S/L/T + 7 tier-O) in
  `tests/guards/canonical_homes.py` (2,082 lines). Guard primitives in
  `tests/guards/home_guards.py` (570 lines) — every primitive re-walks and re-parses the whole
  tree per call (the B1 problem).
- 82 `cmt/` files are untouched by the registry (neither home nor fenced consumer):
  analysis 25, datagen 17, judges 11, engine 9, trigger_logic 7, stages 3, tom_quest 3,
  sweep 2, artifact_tree 1, detect 1, metrics 1, sample_poisoning 1, `cmt/__init__.py`.
- Test suite: 87 test files, 1,228 test functions. A per-run test-history recorder
  (conftest plugin) already persists per-test durations to the run-history store (since the §4.11
  fix: outside the worktree, keyed by checkout+machine — `tests/guards/suite_budget.py`).
- `spec.md` is a ~3,600-line monolith; §15.4 contains the AUTO-GENERATED home map between
  `canonical-home-map:BEGIN/END` markers, byte-equality-guarded by
  `tests/guards/test_bb_canonical_homes.py`.
