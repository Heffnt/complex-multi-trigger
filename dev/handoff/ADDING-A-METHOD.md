# Adding a method to CMT

Scratch (D26) — a working recipe, never cited from code. Authority is the statute + guard each step
names; the "why" is `vqc/constitution.md` and `spec/intent.md`.

Written 2026-08-12, after building the fidelity infrastructure and finding out the hard way which
steps have no guard behind them.

---

## 0. The asymmetry to internalize before anything else

Some checks fire on a new method automatically. Others cannot see it unless you tell them.

| Check | Fires on a new method? | Because |
|---|---|---|
| kind contract (access/emits/surfaces) | **yes** | structural, in the dispatch registry |
| DAG, vocabulary, dead-code, homes | **yes** | whole-tree guards |
| **facet join** (paper coordinates vs port) | **yes, IF the paper is pinned** | derives its roster from the live registries |
| **stage manifest** | **no** | `MANIFESTED` is a hand-written set |
| **born-with-a-manifest gate** | **no** | `DELETION_METHODS` is a hand-written set |

So the default path for a new method is: kind contract enforced, **fidelity unchecked and silent**.
Nothing errors. Nothing warns. That is exactly how four ported methods drifted from their papers
without anybody noticing, and it is the failure this recipe exists to prevent.

Two silent opt-outs to watch for specifically:

- **No `wikitom_slug` on the `Work`** → the method drops out of the facet join with no message.
  20 methods are in that state today.
- **A `wikitom_slug` that resolves to nothing** → same, silently. 13 pins dangle right now
  (ledger `wikitom-pins-dangle-silently`).

---

## 1. Start with the paper, not the code

Do this FIRST. Everything downstream keys off it, and doing it last means re-deriving decisions you
already made while reading the paper.

1. **Ingest the paper into WikiTom** (`boolean-backdoor/lit-review/`), following
   `adding-a-paper.md` there. This gives you the paper's method COORDINATES (the seven scoring
   facets) recorded independently of any code you are about to write — which is the whole reason the
   facet join is evidence rather than restatement.
2. **Re-sync the vendored facet snapshot:**
   ```bash
   PYTHONPATH=. python tools/sync_paper_facets.py --vault ~/Desktop/WikiTom
   ```
3. **Vendor the paper's text and anchors:**
   ```bash
   PYTHONPATH=. python tools/vendor_papers.py --vault ~/Desktop/WikiTom <slug>
   ```
   **Check the reported depth before going further** — it decides what you can claim:

   | depth | what you get |
   |---|---|
   | `full` | prose anchors AND numbered-equation coverage |
   | `prose-only` | prose anchors; equation coverage cannot bind (PDF-derived source) |
   | `extraction-failed` | nothing usable — arXiv served a placeholder; re-fetch the source |
   | `spans-only` | nothing archived; rows can be recorded but never anchor-verified |

---

## 2. Write the recipe

One package per method: `cmt/methods/{scan,probe,optimize}/papers/<pkg>/paper.py`, or
`cmt/methods/defenses/<pkg>/defense.py`.

**Before writing shared code, find its home** — never re-spell a registry or re-implement a keystone:
```bash
PYTHONPATH=. python -m tests.guards.canonical_homes find <query>
```
The leave-one-out word-deletion builder, reference-LM perplexity, teacher-forced scoring, guard
prompting and embedding all already have homes.

**The class contract** (the dispatch guards enforce these structurally):

```python
name = "my_method"                  # the REGISTERED name — see the trap in §5
unit = "text"                       # with `operation`, selects a TAXONOMY recipe row
operation = "robustness"            # from the OPERATIONS registry in cmt/methods/taxonomy.py
fit_surface = "none"
surfaces = frozenset({"train", "infer"})   # scans only
access = frozenset()                # SCANS MUST BE EMPTY; a scan with access is mis-kinded
resources = frozenset({"guard_model"})     # the method's OWN apparatus, never the victim
demands = frozenset({"own_outputs"})       # probes/defenses
reference_model: str | None = "gpt2"
default_params: dict[str, Any] = {...}     # hashed into node identity — see §5
paper = Citation("<work-slug>", mechanism="...")
```

Rules that are easy to miss:

- **Torch-free at import.** Heavy imports go inside `score()`; the guards import these registries.
- **Threshold-free.** Emit a continuous suspicion; the operating point is the reader's (D15).
- **Record deviations in the docstring.** Every substrate adaptation, stated, never silently absorbed.

**Register it** by appending the class to the one registry: `_SCAN_CLASSES`, `_PROBE_CLASSES`,
`_DEFENSE_CLASSES`, or the optimize equivalent. That is the whole registration (C7).

If your `(unit, operation)` pair has no `TAXONOMY` row, add one — and if the operation itself is new,
add it to `OPERATIONS` **in the same commit** as the method (the dispatch guard requires it).

## 3. Cite it

In `cmt/citations.py`, add the `Work` row if the paper is new:

```python
Work(slug="my-paper", title="<the paper's ACTUAL title>", identifier="arxiv:2502.13141",
     repo_url="...", repo_commit="...",        # a commit pin never stands without its repo
     wikitom_slug="my-paper",                  # ← THE JOIN KEY. Empty = silently unchecked.
     category="paper")
```

Then regenerate the third-party table:
```bash
python tools/gen_third_party.py          # --check to verify without writing
```

Guards that run over this: unresolved references, unreferenced rows, mechanism/prior-art
consistency, and `identifier_collisions`. **Note what `identifier_collisions` does NOT catch:** a row
that is wrong by being *too wide*. The `perplexity` row lumps ONION together with a generic
perplexity filter and collides with nothing (ledger `perplexity-work-lumps-two-papers`). If your
method is "the same family as" an existing row, it usually wants its own row.

## 4. File the fidelity record — the step nothing will remind you about

This is what makes "the port is faithful" checkable. Do it while the paper is still open.

In `cmt/methods/paper_stages.py`, add one `PaperStage` row per stage the paper defines — **including
the stages you did not implement; an omitted stage is the most important kind of row**:

```python
PaperStage(
    method="my_method", paper="my-paper",
    stage="what the paper's stage does",
    anchor="[EQ S3.E1]",          # or a verbatim prose phrase
    status="omitted",             # implemented | simplified | changed | omitted
    origin="reference-repo",      # paper | reference-repo | cmt  ← where the divergence came FROM
    confounds_claim=True,
    why="what the paper does, what CMT does, and the consequence.",
    test="tests/methods/test_bb_my_method.py",   # required when status='implemented'
)
```

Then add the method to `MANIFESTED`, and to `DELETION_METHODS` if it removes/masks part of the input.

**The three fields people get wrong:**

- **`anchor` must appear EXACTLY ONCE** in `vendor/papers/<paper>/fulltext.md`. Count it before you
  commit. Use `[EQ S4.E1]` markers for numbered equations (unique by construction); for prose, pick a
  distinctive span and avoid apostrophes and curly quotes.
- **`origin`** distinguishes *"we chose to diverge"* from *"we were faithful to a reference repo that
  itself diverges from the paper."* That second case is real — it is how `bki` lost three of Chen &
  Dai's scoring terms — and it is a different defect with a different fix.
- **`confounds_claim`** is the research risk register. True when the divergence could change what a
  boolean-trigger result MEANS. Rule of thumb from the 2026-08-10 finding: **any change to the
  REDUCTION** (max / max-z / vote / mean / dispersion) is almost always confounding, because the
  reduction sets the per-function law. A dropped mitigation stage almost never is.

**Every numbered equation the paper defines must be claimed by exactly one row** or excused in
`UNCLAIMED_EQUATIONS` with a written reason. Evaluation metrics (precision, recall, ASR) are
legitimately excusable; a method-defining equation never is. This is the check that would have caught
`bki`.

## 5. Traps that will cost you an hour each

- **`Fault.target_file` must start with `cmt/`, `tests/guards/` or `.claude/hooks/`.** You cannot
  target a test under `tests/methods/`. Mutate the statute or the recipe instead.
- **A fault's `match` must appear exactly once, and reformatting the data it points at breaks it.**
  Re-run `tests.faults.check` after any reformat.
- **Never edit an existing method in place if it has results.** Node identity is content-addressed on
  `name` + `default_params`, **not on code** — so changing `score()` puts new semantics under existing
  keys and silently re-semanticizes past runs. Land a sibling (`bki_paper`, `onion_ppl_pos`,
  `uniguardian_2len`) or add an explicit version param.
- **Method name ≠ package directory.** Three already differ. Derive names by AST; never assume.
- **A probe importing scan kernels needs a `RESTRICTED_TO` extension** in `tests/guards/dag.py`, same
  commit, or the DAG guard is red.
- **A new test file over ~2s belongs in `DEMOTED_TO_FULL`** (`tests/guards/suite_budget.py`). The rule
  is derived but nothing recomputes it, so the table decays and the eventual failure reads as "the
  suite got slower" (ledger `commit-tier-over-ceiling-stale-demotions`).
- **A new test ships at least one witness fault** (D8) — an authored change it exists to catch, which
  the kill-check verifies both ways.
- **Never delete commented-out entries in `sweeps/*.yaml`.** They are a deliberate toggle.

## 6. Verify, in this order

Never run two pytest invocations against one worktree (steering `concurrent-pytest-one-worktree`).

```bash
PYTHONPATH=. uv run --no-project --with pytest --with numpy --with pyyaml --with polars --with scipy --with hypothesis --with torch --with tqdm --with python-dotenv --with matplotlib python -m pytest tests/methods/test_bb_my_method.py -q
```
then, in order:
```bash
PYTHONPATH=. python -m tests.faults.check <your-fault-id>     # kills both ways
PYTHONPATH=. python -m tests.guards.regen                     # compiled channels
uvx mypy --no-incremental                                     # bar is Success
```
then the commit tier (bare `pytest`), then the full tier (`-m "not gpu"`) before committing. Commit
before any GPU or sweep run — provenance records `git_sha` only.

## 7. Wire it into a sweep

Append the method name to the `scan:`/`probe:`/`defense:` list in `sweeps/detect_fn/*.yaml`.
Cheapest-first ordering; the frontier is **cell-grouped**, so one slow method stalls every cell — if a
pilot cell runs >10× the median, land it commented-out with a dated note rather than merely last.
Never touch the base-chain blocks above the method list; they are byte-identical for dedup.

---

## 8. Before you start: work that already exists

- **17 detailed implementation plans** (11 new methods + 6 fidelity fixes) with algorithms, files,
  params, witness-fault plans, sweep wiring and pre-registered predictions. In the 2026-08-12 session
  record. Do not re-derive them.
- **326 papers already vendored** — check `vendor/papers/INDEX.json` before fetching anything.
- **`dev/handoff/FIDELITY-INFRASTRUCTURE.md`** — the design of the fidelity machinery and why each
  piece is shaped the way it is.

## 9. Open issues that will affect you

| Ledger entry | Why it matters when adding methods |
|---|---|
| `wikitom-pins-dangle-silently` | 13 pins resolve to nothing; a method with a bad pin is silently unchecked |
| `vendoring-check-and-index-are-unverified` | `--check` does not actually verify pins and always exits 0 |
| `commit-tier-over-ceiling-stale-demotions` | nothing re-derives the demotion table; suite time creeps invisibly |
| `audit-registry-not-on-the-boot-surface` | the audit registry has no home row yet |
| `onion-ppl-declares-surprisal-not-robustness` | a live coordinate bug; do not copy that recipe's pattern |
| `perplexity-work-lumps-two-papers` | the citation-lumping shape to avoid |

Coverage today: **9 of 83 recipes carry a fidelity record.** Filing a manifest while you are already
reading the paper costs minutes; retrofitting it later is how the original four divergences survived
for months.
