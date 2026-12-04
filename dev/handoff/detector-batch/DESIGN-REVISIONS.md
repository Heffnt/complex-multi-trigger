# DESIGN-REVISIONS — supersession + scoring revisions for the append-only artifact tree

**Synthesized 2026-08-14** from three competing designs and two adversarial judge reports, each
verified against source before adoption. Agent scratch (D12): cited by no code and no spec; the
authoritative homes land in `cmt/` and `tests/guards/` per the work order below. Base design:
**Design 1 (artifact-tree / storage purist)** — both judges ranked it first, on the fact that
decides correctness: it is the only design whose read gate covers `tidy.py:429`, the site where the
54 `weights+rnp` nodes actually project (verified here: `_rows_for_scoring` at `tidy.py:380-460`
reads the defense config at `:389`, swallows the registry miss at `:430`, and emits
`defense="rnp"` rows at `:460` — a site the survey never listed). Every judged-superior idea from
Designs 2 and 3 is grafted below, with the grafts and overrides itemized in §11.

Vocabulary (to be reserved in `tests/guards/vocabulary.py`, stage 1): **`superseded`** — the
series-level ruling ("this node is complete, healthy, and inadmissible to reads");
**`revision`** / **`semantics_rev`** — the payload-level generation ("which judge semantics
produced this reading"). Banned respellings: `invalidated`, `retracted`, `deprecated`, `trust`,
`validity`, and `stale` as a node adjective (`stale` stays legal for locks). Two words because
they answer two different questions; one spelling each (C2).

---

## 0. The mechanism in one paragraph

State that is a **ruling about code** lives in the repo; state that **is data** lives beside the
data, strictly additively. Class 2 (superseded series) becomes `SUPERSEDED`, a frozen tuple of
rows in a new core statute `cmt/artifact_tree/supersession.py`, each row a **predicate over the
node's own stored config** (method name + retired param keys — never an enumerated node list, never
a path, never a date, never a `git_sha`), carrying a `state` of `announced` (counted, still
admitted) or `enforced` (excluded, counted). Class 1 (semantics drift at a stable address) becomes
a **declared generation**: `SEMANTICS_REV: dict[str, int]` in the same statute (absent key ⇒ 1),
plus flat sibling files written into the done node — `score.rev<N>.json` /
`verdicts.rev<N>.jsonl` / `score.rev<N>.provenance.json` — where `<N>` is the declared generation
and the score file is written **last** (its presence ⟺ the revision is complete, the tree's own
done-last rule at file granularity). No done node is ever mutated: base `score.json`,
`verdicts.jsonl`, `config.json`, `done.json` are read-only forever, the old reading persists as
provenance, and `done.json` present ⟺ complete stays the entire node state machine. Reads route
through exactly two homes: `cmt/score_io.py` grows the **one resolver** (`current_score_path`)
every `score.json` reader calls — it *locates* the declared generation, never discovers "latest" by
ranking directories, mtimes, or shas — and a new `cmt/analysis/projectable.py` exposes the **one
admission gate** (`projectable`) consulted at all **eight** registry-consult sites in the tidy
walk, harmonizing four incompatible walker policies into loud-skip-and-count. Every skip lands in
a tally written beside the parquet (`tidy-skips.json`); the parquet sidecar is stamped with a
digest of the statute so a pre-mechanism parquet fails loud; and the census instrument gains a
`SUPERSEDED` defect class produced by the *same predicate the read side uses*.

---

## 1. R1 — where the state lives

**Class 2 — tree-level, in the repo, in git.** `cmt/artifact_tree/supersession.py`, a core-layer
leaf (stdlib only: `dataclasses`, no filesystem I/O, no method-registry imports). Rationale
(Design 1 + Design 3, uncontested by either judge): a supersession is a *ruling*, decided in the
repair commit; it must be reviewable in a diff, revertible by `git revert`, and must cover nodes
not yet enumerated — including a node a resumed worker mints tomorrow at an old address. A
filesystem marker fails all three, and writing one beside a done node is exactly the mutation of
completed nodes the append-only tree forbids. Placement in `cmt/artifact_tree/` (not
`cmt/analysis/`, not `cmt/detect/`): consumers are `analysis` (tidy), `instruments`
(read_census, rescore), and potentially `sweep`; per `tests/guards/dag.py:84` the `cmt/` substrate
maps to **core**, and `analysis -> core` / `instruments -> core` are already sanctioned edges —
**zero new DAG edges**, verified. It is also the honest home: supersession is a property of the
artifact tree.

```python
# cmt/artifact_tree/supersession.py  (the statute — pure data + two predicates)

@dataclass(frozen=True)
class Superseded:
    key: str                        # stable slug cited by ledger + skip lines,
                                    #   e.g. "rnp-polarity-2026-08-14"
    kinds: tuple[str, ...]          # node level tokens this row may match:
                                    #   ("weights",) / ("scan_train", "scan_infer") / ...
    method: str                     # the config.json["method"] value — NEVER the dir slug
    when_present: tuple[str, ...] = ()   # ANY of these keys in cfg["params"] => match
    when_absent: tuple[str, ...] = ()    # ALL of these keys absent => match (future: lets a
                                         #   hashed generation param land in this same vocabulary)
    state: str = "enforced"         # "announced" (counted, still admitted) | "enforced" (excluded)
    disposition: str = ""           # "rerun-owed" | "retired" | "duplicate" — DATA, never a branch
    sha: str = ""                   # the repair commit
    ruling: str = ""                # the vqc/ledger.yaml id that sanctioned this row
                                    #   (guard-checked live — see H4)
    expect_n: int = 0               # census ratchet: match count measured at ratification;
                                    #   the census prints measured vs expected and is red on growth

SUPERSEDED: tuple[Superseded, ...] = ( ... )   # four bootstrap rows, §6

# Class 1: the DECLARED generation per judge. Absent key => generation 1 (the born generation),
# so the table stays one line and nothing is backfilled. The VALUE is a (rev, state) pair so the
# announced->enforced flip is a one-word diff on the same row.
SEMANTICS_REV: dict[str, SemanticsRev] = {
    # "judge:refusal_indicator": SemanticsRev(rev=2, state="announced",
    #     ruling="scoring-plant-refusal-judge-semantics-drift", sha="9075ab91"),
}

def superseded_reason(kind: str, cfg: dict) -> Superseded | None: ...   # ~15 lines
def declared_rev(judge: str) -> SemanticsRev: ...                        # dict lookup, default rev=1
```

Match rule: `kind in row.kinds AND cfg["method"] == row.method AND (no when_present clause OR any
listed key present in cfg.get("params", {})) AND (all when_absent keys absent)`. Rows or across;
clauses and within a row. `disposition` never branches — the registry has exactly one effect
(inadmissible when enforced) for all three dispositions; anything else makes it a policy engine.

**Class 1 — on disk, beside the node, strictly additive, FLAT (graft: Design 2's file shape over
Design 1's subdirectory, per judge 1 graft #2).**

```
scoring_plant+refusalindicator+<hash>/
  config.json                     UNTOUCHED (still the address)
  verdicts.jsonl                  UNTOUCHED (= generation 1, provenance forever)
  score.json                      UNTOUCHED (= generation 1)
  done.json                       UNTOUCHED (the node state machine is not modified)
  provenance.json                 UNTOUCHED
  score.rev2.provenance.json      NEW — written first
  verdicts.rev2.jsonl             NEW — written second
  score.rev2.json                 NEW — written LAST (presence <=> revision complete)
```

Why flat files and not `revisions/` subdirectories: (a) the CephFS inode budget — ~31,000 files
and **zero** new directories versus ~42,000 inodes including 10,410 directories, on a filesystem
with a prior inode-quota incident (2026-06-30); (b) directories inside a node are visible to
every `p.is_dir()` child-enumeration (`cmt/instruments/tree_migration/traverse.py` and the census
walk) and would parse as no node name — files are invisible to both; (c) a future recursive
`*/score.json` glob cannot descend into a subdirectory that does not exist — Design 1's own
failure mode 3 dissolves. The done-last invariant survives as write ordering: provenance, then
verdicts, then the score file last, all via `tree.atomic_write_json` / `atomic_write_jsonl`
(temp + `os.replace`), so a crash leaves either a complete revision or nothing readable.

Reversibility: Class 2 — revert the commit. Class 1 — delete `*.rev*.json` / `*.rev*.jsonl` per
the rescore plan manifest; the tree returns byte-for-byte. No quarantine root, no relocate mode,
no `--force`.

---

## 2. R2 — how reads select

**Two questions, one home each. Every frame inherits both for free because frames read the tidy
parquet, not the tree.**

**(a) Generation selection — a path resolver in `cmt/score_io.py`** (already the declared home of
the `score.json` schema and the scoring-token vocabulary; it may import the supersession statute —
core -> core, and the statute is a stdlib-pure leaf, so score_io stays light):

```python
SCORE_BASENAME = "score.json"
_REV_RE = re.compile(r"^score\.rev(\d+)\.json$")

def current_score_path(scoring_dir: Path, judge: str) -> tuple[Path, str | None]:
    """The score.json a reader must read, plus a counted reason when it is not the declared one.

    rev = declared_rev(f"judge:{judge}")           # from the statute — NEVER discovered on disk
    rev.rev == 1                  -> (base, None)
    rev.state == "announced"      -> (base, "pending-revision")   # deliberately the BASE, §2c
    score.rev{N}.json complete    -> (that file, None)
    else                          -> (base, "stale-semantics")    # counted; frame-vs-point, §2c
    """

def current_verdicts_path(scoring_dir: Path, judge: str) -> tuple[Path, str | None]: ...
```

The ordering key is the **declared integer in the statute** (graft: Design 3's declared
generation, per judge 2 graft #1, over Design 1's max-on-disk). Nothing ever ranks revision
files, mtimes, directory names, or code shas: the resolver *locates* the declared generation. The
property this buys is the brief's reproducibility clause made literal — a reader at an older git
sha reads the older generation out of the same unchanged tree, so a published table stays
reproducible at its recorded reading sha after a later re-score. It also deletes two of Design
1's own failure modes (cross-node counter confusion; a hand-created higher-numbered file
outranking the sanctioned one).

Every existing `score.json` reader changes to route through the resolver. The seven live read
sites, verified by grep: `cmt/metrics/gating.py:253` (the plant gate — build side, gates planted
cell selection tree-wide), `cmt/analysis/tidy.py:1874-1880` (the two scoring globs; the glob
still matches `.../scoring_plant+*/score.json` and `_rows_for_scoring` re-resolves through the
home before parsing), `cmt/analysis/dormancy.py:590,626`, `cmt/analysis/read_cli.py:304`,
`cmt/analysis/causal_read.py:232` (omitted by Design 1's reader list — judge 2's flag, fixed
here), `cmt/instruments/assess_plant.py:61`. The judge argument for the resolver is `sc_cfg["judge"]`,
which every site either holds or reads with one `tree.read_config` it already performs.

**(b) Admissibility — one pure-function gate in `cmt/analysis/projectable.py`, consulted at all
EIGHT registry-consult sites** (Design 1's seven plus the eighth judge 1's grep found):

```python
def projectable(cfg: dict, *, kind: str, registered: Collection[str]) -> Skip | None:
    """The ONE reason a node must not project, or None. Pure function: no I/O, no paths.
    Precedence (stated once so two mechanisms cannot disagree): supersession wins —
    a superseded node is not projected, so its revisions are irrelevant.
      1. superseded_reason(kind, cfg) matched an ENFORCED row  -> Skip("superseded", ruling=key)
         (an ANNOUNCED match counts into the tally but returns None — admitted)
      2. cfg["method"] not in registered                        -> Skip("unregistered")
      3. None
    """

@dataclass(frozen=True)
class Skip:
    reason: str      # "superseded" | "unregistered"
    kind: str
    method: str
    ruling: str      # the Superseded.key, or "" — an unregistered skip with no row is
                     # the UNATTRIBUTED meter, the number that must trend to zero
```

The eight consult sites in `cmt/analysis/tidy.py`, each verified by direct read, each passing the
config dict it already holds and its own kind literal (derived where needed as
`node_dir.name.split("+", 1)[0]` — the level token, one greppable idiom, no dependency on the
instruments-layer `parse_node_name`):

| Site | Function | Today | Becomes |
|---|---|---|---|
| `:346` | `_rows_for_interp_readings` | swallow (`unit="-"`) | gate -> skip+count |
| `:429` | `_rows_for_scoring` defended branch — **where rnp projects** | swallow (`info_tier=None`) | gate on the DEFENSE cfg -> skip+count |
| `:597` | `_rows_for_reconstruction` | swallow | gate -> skip+count |
| `:755` | `_rows_for_detection` | swallow | gate -> skip+count |
| `:1004-1029` | `_rows_for_model_verdict` | raise | gate -> skip+count |
| `:1046` | `_rows_for_model_verdict` info_tier | swallow | gate -> skip+count |
| `:1226` | `_rows_for_blind_epoch_detector` (probe/optimize) | raise | gate -> skip+count |
| `:2003-2016` | `_rows_for_scan` | loud-skip | gate (same behavior, now counted in the tally) |

The conflated `except (ValueError, KeyError)` at 429/597/755/1046 is **split** (Design 1 finding
2): an unregistered method skips via the gate; a *registered* method whose `info_tier` is
unreadable still projects with `info_tier=None` — that tolerance is for live methods with odd
params, and the legacy `rome_edit`-class relics (unregistered) stop projecting, which is the
intended, measured behavior change (§6 step 0).

**(c) Enforcement altitude — the rule that prevents mixed-generation frames.** This is a new
ruling neither design pinned and both judges' fatal-flaw lists reach toward (override #4, §11):

- **`announced`** (Class 1): *every* reader reads the **base** file — not "latest available" — and
  the resolver counts `pending-revision`. A frame mid-backfill is therefore never a mix of
  generations; it is homogeneously generation-1, exactly as today, while the tally shows backfill
  progress. This is what dissolves Design 3's fatal flaw: the `semantics_rev` column (§below) can
  never carry two values in one projection, so the identity cut (`cmt/analysis/identity.py:142`,
  verified: derived dot-free columns are never cut columns) has nothing to miss.
- **`enforced`** (Class 1): the frame projection reads the revision file; a scoring node whose
  revision file is absent (permanent `outputs-absent` stragglers, or an interrupted backfill) is
  **skipped and counted** — it cannot pool. Point readers that must return *something*
  (`gating.py` — a deferring plant gate would wedge every live train-until-planted sweep, Design
  3's ruling, adopted) read best-available and surface the reason to their caller.
- **Class 2 rows** may also land `announced` (count-only) — the affordance the R2/R3 repair wave
  needs to land a row in the repair commit before its census is banked — but the four bootstrap
  rows land `enforced` on day one (66 nodes, disposition already ruled).

`_rows_for_scoring` stamps **`semantics_rev: int`** (the generation actually read) as a derived
column in `cmt/analysis/tidy_schema.py` — provenance and monitoring, *not* the exclusion
mechanism, per the homogeneity rule above.

**(d) The two bypasses, closed.** `rows_from_parquet` (`tidy.py:2073`): `build_tidy` stamps the
parquet sidecar with a digest over `(SUPERSEDED rows + states, SEMANTICS_REV, registry row
count)`; `rows_from_parquet` fails loud when the stamp is absent or differs — a pre-mechanism or
pre-flip parquet becomes unreadable rather than silently unfiltered (Design 1's stamp, extended;
judge 2 rated this the decisive closure both other designs lacked). The skip tally (`SkipLedger`)
prints a per-`(kind, method, reason, ruling)` summary to stderr unconditionally AND writes
`tidy-skips.json` beside the parquet; `build_tidy --strict-skips` aborts on any UNATTRIBUTED skip
for the reporting path.

---

## 3. R3 — the supersession key

The key is the `Superseded` predicate of §1: **config vocabulary, never enumeration**. Walked
against every live case and the future wave:

- **rnp** (repaired in place, name kept, still registered): `kinds=("weights",)`,
  `method="rnp"`, `when_present=("unlearn_epochs",)`, `disposition="rerun-owed"`, `expect_n=54`.
  The repair replaced the whole knob set, so the retired key is a *total, closed* characterization:
  all 54 old nodes (both the 2026-07 `:1` and 2026-08 `:20` builds) carry it, and no repaired node
  can — the repaired code cannot emit the key. The predicate means "built by the retired code",
  which survives resumed workers, re-expansions, and partial re-runs — precisely what a node list
  gets wrong.
- **influence_attribution → flat_gradient_energy** (renamed): `kinds=("detection", "probe")`,
  `method="influence_attribution"`, no param clause, `expect_n=10`.
- **bfclass** (renamed): `kinds=("scan_train", "scan_infer")`, `method="bfclass"`, `expect_n=117`.
  A row even though the unregistered-name rule already skips it — that protection is an accident of
  the rename (rnp proves the identical repair in place is caught by nothing), and the row converts
  117 anonymous skips into attributed ones, making day-one coverage checkable: 54+117+10+2 = 183.
  (Override of Design 3's zero-row purism; both judges sided this way.)
- **erase_and_check fork**: `kinds=("scan_train", "scan_infer")`, `when_present=("min_length",)`,
  `disposition="duplicate"`, `expect_n=2`. Verified: `min_length` appears nowhere in the current
  `cmt/methods/` tree.
- **The R2/R3 wave**: every repair shape seen so far is "the name changed" or "a knob was
  retired/re-valued" — one row each, written in the repair PR in the vocabulary the repairer is
  already thinking in. The `when_absent` clause (Design 3) is carried so a future repair that adds
  a hashed generation param is expressible in the same vocabulary with no new machinery.

**Rejected keys**, with the verified grounds: a params **hash** or node **list** drifts the moment
the next node lands and cannot be reviewed against a tree the reviewer cannot see;
**provenance** (`git_sha` / build date / `--built-after`) is fail-safe-ABSENT by explicit design
across ~700 GB of legacy nodes (`tree.py:43-49` and the cost-block note) — a missing sidecar
would have to mean either "superseded" (over-excludes the whole legacy tree) or "clean"
(under-excludes exactly the oldest, most-suspect nodes), both unbounded; and it makes a reported
number a function of the invocation, the reproducibility failure this batch exists to end. All
three designs and both judges concur; the survey's own Step-5 `--built-after` proposal is
declined.

**The designed-but-unbuilt escape hatch**: an explicit `node_names` list field for a repair that
changes no config field on a node that cannot be re-scored. It is enumeration drift by
definition, so it ships only when a real case demands it, paired with a closed-set census
assertion (growth is red) — and the D22 amendment's clause (3) makes that case *not yet
sanctionable* until the repair makes its generation self-identifying, which is the pressure that
keeps the hatch unused.

---

## 4. R4 — the Class-1 re-score write path

**`cmt/instruments/rescore.py`** — one module, not a package (~180 LOC), an *instrument* a human
runs, never the scheduler: stages are frontier-driven on `done.json` ABSENCE and this operates on
done nodes by design. CLI mirrors the relocate contract operators know: `plan` → `run --execute`
(dry-run by default) → `verify`. `instruments -> core, stages` are sanctioned edges, so it
imports `cmt.stages.scoring` directly.

**Selection is statute-derived, never date-derived.** `plan` enumerates
`function+*/dataset+*/**/inference+*/scoring_plant+*` nodes whose `config.json["judge"]` resolves
(THROUGH the config, never the lossy dir slug) to a key with `declared_rev > 1` and whose
`score.rev<N>.json` is absent. With `SEMANTICS_REV["judge:refusal_indicator"] = 2`, that selects
**every** refusalindicator plant node (~10,410 at last count), not the mtime-split 9,504 — Design
1's ruling, endorsed by both judges: selection becomes config-derived and reproducible, the
9,458-vs-9,504 deviation never arises, every node ends up stamped, and the blast radius is
**measured** rather than estimated, because a post-fix node must re-score byte-identically and
`count(score_changed)` IS the number of readings `9075ab91` actually moved — recorded as data
(D15), never asserted. The 5,157 `keyword` nodes have no declared entry (rev 1) and are never
selected (verified: `9075ab91` touches `refusal_indicators.py` + `coherence.py` only, and
`keyword` verdicts carry no coherence field).

**Per node, `run --execute`:**
1. Skip if `score.rev<N>.json` already present (idempotent, resumable, safe to re-run).
2. Read the parent `inference+/outputs.jsonl`. **Absent ⇒ record `skipped: outputs-absent` in the
   plan manifest and move on** — never guess, always counted; these become the permanent
   stragglers the enforced gate skips at projection.
3. Re-judge and re-aggregate by calling `cmt.stages.scoring`'s **own** `judge_records` +
   `aggregate_plant` (one 2-line promotion of `_aggregate_plant`; judges resolve through
   `make_judge`, the same registry home the production leaf uses — zero scientific content
   re-spelled, D2).
4. Write `score.rev<N>.provenance.json`, then `verdicts.rev<N>.jsonl`, then `score.rev<N>.json`
   **last**, all atomic. **No locking at all** (override #5, §11): the recompute is deterministic,
   so two concurrent workers produce byte-identical content and `os.replace` makes the race
   benign — strictly simpler than reusing `tree.claim()` outside its design intent (Design 3
   flagged the unverified `_reap`/frontier interaction; this removes the question).
5. Stamp `score_changed: bool` in the provenance file (new score vs base bytes).

**Judge-version provenance — declared identity, computed detector** (Design 1, intact):
- The **declared** generation (`SEMANTICS_REV`) is the identity and the ordering key; bumping it
  is a one-line reviewed diff paired with its ledger row.
- `judge_source_digest` — sha256/12 over the judge module's source bytes — is recorded in the
  provenance file and **never a gate**, the `PAYLOAD_DIGEST_KEY` pattern the tree already
  sanctions ("a DETECTOR, never a gate"). A scheduled audit asks: does any revision record a
  digest differing from the current source *at the same declared generation*? Asked once, that
  question finds the next forgotten bump — the mechanism the tree was missing. Honest limit,
  stated: this detects a forgotten bump after the fact; preventing it needs judge source in the
  address, which re-keys the tree on every comment edit — the trade `tree.py` already argues and
  rejects. Also recorded: `git_sha`, `git_dirty`, host, utc (recorded, never ordering),
  `base_score_sha256` (which reading this supersedes — answerable from the node alone, forever).

**`verify`** re-runs `plan` (empty = migration complete — D22's completeness criterion,
executable) and re-checks a sample of revisions against their recorded chain.

**Cost** (survey §6.4, measured): ≈6.28M verdict rows at 101 µs/row + 17.6 ms/node CephFS write ⇒
~15 min single-threaded floor over ~10,410 nodes; honest band 30–45 min; under 10 with a handful
of CPU workers. No GPU, no re-inference. `plan` reports the **file-count delta (~31,000) before
`--execute`** and the runbook checks the CephFS quota first — the named most-likely day-of failure,
now failing loudly and in advance.

---

## 5. R5 — walker harmonization, counted

Covered structurally by §2b (the eight sites route through `projectable`; both `raise` policies
and all four swallows are deleted) and §2d (the tally). What makes a skip *count*:

- `SkipLedger` accumulates per `(kind, method, reason, ruling)` across one `collect_rows` pass;
  summary to stderr unconditionally; `tidy-skips.json` beside the parquet as the assertable
  artifact — it is what graduates the existing bfclass/rnp ledger rows from "capture stderr by
  hand" to "a file you can assert on".
- The **unattributed** skip (unregistered method, no `SUPERSEDED` row) is the meter that must
  trend to zero — it is the only number that cannot be improved by doing less (D22 amendment,
  §8).
- `build_tidy --strict-skips` aborts on unattributed skips for the reporting path. This flag
  changes whether an anomaly aborts, never which data is read, so no reported number depends on
  it.
- The census instrument (`cmt/instruments/read_census.py`) gains defect class **`SUPERSEDED`**
  with per-row `measured vs expect_n` — produced by calling the *same* `superseded_reason`
  predicate the read side uses, so it is structurally incapable of diverging from the projection
  (Design 3's construction; it closes the survey §3.2 "reads as perfectly healthy" hole and is
  the D22 meter made executable).

Known, intended behavior change to measure before landing: unregistered defense/interp relics
(the documented `rome_edit` case) stop projecting their `info_tier=None` / `unit="-"` rows. The
delta is censused in stage 1 and published in the commit message; test fixtures that use fake
method names (at least `tests/analysis/test_bb_analysis.py`, `test_bb_detection_walker.py`,
`tests/methods/test_bb_interp_seam.py`, `test_bb_model_verdict.py`) must register their fakes or
assert the skip — each edit with D7 coverage evidence, never by weakening the gate.

---

## 6. R6 — migration: the 66 + 9,504 on day one

**Runbook (three commits + one flip, each independently revertible — Design 3's inert-first
order, both judges' graft):**

**Stage/commit 1 — the mechanism, inert.** All three new modules land with `SUPERSEDED = ()` and
`SEMANTICS_REV = {}`; all eight sites harmonized; all seven readers routed through
`current_score_path`; the parquet stamp; tally; census defect class; homes, fences, witnesses
(§7). Everything reads generation 1; nothing is excluded by a row. Run the census + one tidy
build and publish the ONLY delta: the newly-skipped unregistered defense/interp relics (the
harmonization change, isolated from every other effect so it can be measured on its own). Full
tier green.

**Stage/commit 2 — the four Class-2 rows, `enforced`.** Pure data (§3). Then
`read_census --supersession` against the live Turing tree: expected `54 / 117 / 10 / 2` matched
against `expect_n`, **unattributed 0** (a nonzero unattributed count is a finding the survey did
not have). Bank the output on the three existing ledger rows
(`rnp-nodes-owe-a-rerun-under-the-repaired-method`,
`bfclass-legacy-nodes-await-rerun-under-the-faithful-name`, the erase_and_check /
influence_attribution rows) as their completeness evidence. One tidy rebuild; the row-count delta
must equal the superseded population exactly, accounted line-by-line in `tidy-skips.json`. There
is **no backfill tool and no bootstrap enumeration** — the key is a predicate, so the whole
Class-2 migration is writing four dataclass rows and committing.

**Stage/commit 3 — the generation bump, `announced`, + the backfill.**
`SEMANTICS_REV["judge:refusal_indicator"] = SemanticsRev(rev=2, state="announced", ...)` paired
with its ledger row. Reads are byte-unchanged (announced ⇒ base, §2c) — 9,504 planted cells do
not vanish before the backfill exists. Then on Turing (clean checkout at the pushed sha,
committed tree — `no-runs-on-dirty-tree`): `rescore plan` (fresh count; check CephFS file quota
against the reported ~31k delta) → `rescore run --execute` across a few CPU workers →
`rescore verify` until empty. Record `count(score_changed)` — the measured blast radius of
`9075ab91` — as data on the ledger row (D15). If it lands far below 9,504, several
PAPER-PERF-SNAPSHOT numbers survive and the campaign learns it for ~25 extra CPU-minutes.

**The flip.** One-word diff `announced -> enforced`, in its own commit whose message carries the
before/after planted-cell counts from the plant gate — the correction *landing*, stated rather
than discovered (Design 2's cliff, made deliberate). Rebuild tidy (the parquet stamp forces it —
a pre-flip parquet no longer reads). Graduation criterion on the ledger row: `stale-semantics ==
0` for every cell in a reported table, the same shape the bfclass row already uses.

Prose already transcribed from superseded nodes is NOT retracted by any of this — that stays hand
work against the existing ledger rows (the bfclass precedent: a skip makes nodes inert; it does
not un-print a number).

---

## 7. R7 — the fence plan (born fenced, D8/C6)

**Four homes** (all fence primitives verified live in `tests/guards/canonical_homes.py`:
`defined_once`, `routes_through`, `no_literal_ex_doc`, `no_literal_tree_wide`, `idiom_routes`):

- **H1 — the supersession statute.** `cmt/artifact_tree/supersession.py`, tier S, in
  `tests/guards/homes/core.py`. `defined_once=("SUPERSEDED", "SEMANTICS_REV",
  "superseded_reason", "declared_rev")`; `no_literal_tree_wide` on the retired knob literals
  (`"unlearn_epochs"`, `"min_length"`) with exemptions = the home only — those are DEAD config
  keys that must exist in exactly one place, so re-introducing a retired knob or hand-rolling the
  check is red at commit time. (A literal fence on `"rnp"` would be WRONG — the method is still
  registered — which is exactly why the key is the retired param.) `channel_no_restate`: no
  markdown/skill hand-lists the rows (D25).
- **H2 — the admission gate.** `cmt/analysis/projectable.py`, tier S, in
  `tests/guards/homes/analysis.py`. `defined_once=("projectable", "Skip", "SkipLedger")`;
  `idiom_routes`: any `cmt/analysis/` file comparing against a dispatch `available()` result must
  reference `projectable` — the very idiom an agent would otherwise type is the trigger, so the
  ninth walker cannot invent a fifth policy (D2's conditional, self-scaling form).
- **H3 — the generation resolver.** `cmt/score_io.py`, tier S. `defined_once=("SCORE_BASENAME",
  "current_score_path", "current_verdicts_path")`; **`no_literal_ex_doc` on `"score.json"` scoped
  to `cmt/`** with exemptions carrying rationale: `cmt/score_io.py` (schema home),
  `cmt/stages/scoring.py` (the writer), `cmt/methods/base.py` (the forbidden-artifact check that
  legitimately names the file), `cmt/instruments/rescore.py` (the revision writer). Scoping note
  the source verification forced (164 occurrences / 57 files tree-wide, mostly test fixtures and
  `tom.quest` snapshot builders that legitimately WRITE the file): the fence binds the live `cmt/`
  read side, where revision-blindness is the hazard; fixture writers are out of scope by the
  ex-doc/scope mechanics, and any test that READS a production score routes through the home like
  everyone else. This remains the strongest fence in the design: a seventh reader hand-spelling
  the join is red at commit time, not wrong at read time.
- **H4 — statute ↔ ledger conformance.** Tier T invariant test: every `SUPERSEDED.ruling` and
  every `SEMANTICS_REV` entry with rev > 1 resolves to a live `vqc/ledger.yaml` id. Statute rot is
  the failure mode of registry-as-law, and this is its whole cost (Design 3).

**Witness faults (D8), registered in `tests/faults/registry.py`:**

- **W1** — invert the `when_present` membership test ⇒ the fixture test asserting a retired-knob
  node skips AND a repaired node projects goes red (the predicate bites in both directions).
- **W2** — the eight-site fixture tree: one unregistered-method node reachable by each site ⇒
  8 counted skips, 0 exceptions, 0 rows. Revert any site to raise or swallow ⇒ red.
- **W2b — the collateral direction, the single most valuable test in the batch** (Design 1; both
  judges): the same fixture carries a REGISTERED node per site and asserts each projects its
  normal rows. Without it, passing the wrong registry to the gate skips everything, counts every
  skip, raises nothing — a total silent null with a green suite and a diligent-looking
  tidy-skips.json, strictly worse than the defect being fixed.
- **W3** — a fixture scoring node with a `score.rev2.json` differing from base: declared rev 2 ⇒
  the resolver returns the revision's value; force it to the base ⇒ red. Plus: a stray
  `score.rev3.json` with declared rev 2 ⇒ still reads rev 2 (declared, never max-on-disk).
- **W4** — remove the tally increment ⇒ red ("a skip that isn't counted reads as covered", made
  executable).
- **W5** — a half-written revision (provenance + verdicts present, score file absent) ⇒ readers
  see the base (the done-last rule at file granularity).
- **W6** — an `announced` row/entry changes zero projected row counts; flipping it to `enforced`
  excludes and counts.
- **`test_no_live_method_is_superseded`** (Design 2; both judges): for every registered method in
  every kind registry, materialize its default params and assert it matches no enforced row — the
  commit-tier guard against the failure this mechanism is most likely to *cause* (an over-broad
  predicate silently deleting a live series), complementing the `expect_n` census ratchet which
  runs at `scheduled` cadence against the production tree.
- **Parquet-stamp witness**: a parquet without / with a differing statute digest ⇒
  `rows_from_parquet` fails loud.

**Existing guards that must learn about it:** `tests/guards/test_bb_partition.py` (three new
`cmt/` files claimed exactly once — two by their homes, `rescore.py` by a tier-R ownership row);
`tests/guards/vocabulary.py` (the reservations/bans of the header); `tests/guards/suite_budget.py`
(cadence rows: the fixture tests are commit tier; the census ratchet is `scheduled`);
`tests/guards/dag.py` (layer declarations only — verified zero new edges);
`tests/guards/ladder.py` (supersession state is DATA on a row, not a ninth ladder axis — the
reserved word `status` is not borrowed: the field is named `state`);
`cmt/instruments/read_census.py` (+`SUPERSEDED` class); `AGENTS.md` regen + one standing order:
*"A semantics repair to a method or judge with existing artifacts lands with its supersession row
or its declared-generation bump — a repair with undispositioned artifacts is a partial migration
(D22)."*

---

## 8. R8 — the D22 amendment (PROPOSAL — for Tom's ratification, never self-ratified, D11)

Drafted as an added clause to D22 rather than a sibling doctrine: identity change and semantics
change are two halves of one question — *does this name still mean what it meant?* Flag for the
ruling: the enforcement rungs differ (the existing clause is write-side audit; this clause binds
at a read-side structural gate), which Tom may take as grounds to split. Text merges Design 1's
base + Design 3's clause (3) + both anti-Goodhart meters (judges' grafts #5, both reports).

---

#### D22 · `sanctioned-identity-change` *(proposed amendment 2026-08-14 — semantics at stable identity)*

*Insert after the existing paragraph:*

Identity is not the only thing a durable artifact can lose. A behavior repair at an unchanged
address — a judge whose verdict moves, a method whose statistic is inverted, a knob whose meaning
is replaced — leaves every existing artifact addressable, complete, and wrong; no content hash,
no dedup check, and no completeness marker can see it, and an append-only tree cannot retract, so
the artifact will be read again. Such a change is sanctioned on the same terms as an identity
change, and it lands with a census of the artifacts computed under the retired semantics and a
**disposition for each affected population, expressed as data before the repair lands**:
**RE-SCORED** — a declared monotone generation in the statute registry plus a new revision
written beside the old reading (which is retained as provenance), where the inputs survive and
recomputation is cheap, with "which semantics produced this reading" answered by comparing two
declared integers, never a build timestamp, an mtime, a directory ranking, or a code sha — a
reader at an older revision of the code reads the older generation out of the same unchanged
tree, or the artifact is not reproducible; **SUPERSEDED** — a row in the tree's supersession
registry keyed by a predicate over the artifact's own stored config, never an enumerated node
list, where recomputation is not available; or **RE-RUN** — a new address, the identity-change
case this doctrine already governs. A completed artifact is never mutated, never deleted, and
never silently re-read: every read selects through the single resolver and the single admission
gate, and a reader that reaches durable artifacts without routing through them is red at the
fence, not at the number. A repair whose retired generation cannot be named by a predicate over
the artifact's own stored config is **not yet sanctionable** — it must first make its generation
self-identifying, by rename, by knob change, or by a hashed generation field — because a
superseded set nameable only by enumerating paths drifts the moment the next node lands. A row
is retired only with evidence that no artifact matches it — the standard D7 sets for deleting a
test.

*Anti-Goodhart, both directions: the census is produced by the SAME predicate the read side
consults — a census from a second, hand-written walk is a partial migration masquerading as
complete; and the meter is the **unattributed skip** — a node excluded from reads with no
registry row naming its ruling is an unrecorded disposition, the only count that cannot be
improved by doing less, and it must trend to zero. A supersession row whose match count grows
past its ratified ceiling is a predicate over-matching live data, and the census is red at its
declared ceiling.*

*Artifacts: the supersession statute and declared-generation registry
(`cmt/artifact_tree/supersession.py`) and their census; the additive revision files and their
judge-provenance sidecars; the single resolver (`cmt/score_io.py`) and admission gate
(`cmt/analysis/projectable.py`); the skip tally (`tidy-skips.json`).*

---

## 9. Implementation work order

Each stage lands with its fence and witnesses in the same change (born-fenced, C6/D2/D8); stages
1–3 are the three commits of §6.

**Stage 1 — mechanism, inert** (~700 LOC incl. tests).
1a. `cmt/artifact_tree/supersession.py` (statute, empty tables) + H1 + W1 fixtures + H4
    conformance test.
1b. `cmt/score_io.py` resolver + H3 literal fence + W3/W5 + the seven reader migrations
    (gating, tidy ×2, dormancy ×2, read_cli, causal_read, assess_plant).
1c. `cmt/analysis/projectable.py` + H2 idiom fence + the eight tidy sites + the except-split +
    `SkipLedger` + `tidy-skips.json` + parquet stamp + W2/W2b/W4/W6 + stamp witness +
    `test_no_live_method_is_superseded`.
1d. `cmt/analysis/tidy_schema.py` `semantics_rev` derived column;
    `cmt/stages/scoring.py` `_aggregate_plant` → `aggregate_plant` (+2/−2).
1e. Guard bookkeeping: partition, vocabulary, suite_budget, dag layer declarations, ladder note;
    fixture fallout edits with D7 evidence; `read_census` `SUPERSEDED` class.
1f. Census + one tidy build; publish the relic-skip delta in the commit message. Full tier green;
    `uvx mypy` clean.

**Stage 2 — the four rows** (~30 LOC data). Census against Turing; bank `54/117/10/2,
unattributed 0` on the ledger rows; tidy rebuild; delta reconciled line-by-line.

**Stage 3 — generation bump + backfill** (~180 LOC: `cmt/instruments/rescore.py` + its tests +
tier-R row). `SEMANTICS_REV` entry `announced` + ledger row; push; Turing clean checkout;
`plan` (quota check) → `run --execute` → `verify` empty; record `count(score_changed)`.

**Stage 4 — the flip** (1 word + evidence). `announced → enforced`; commit message carries the
plant-gate before/after; tidy rebuild; graduation evidence banked. The D22 amendment goes to Tom
**before stage 3** (ideally before stage 1): it converts the design's one honest hole into a
write-side obligation.

**Stage 5 — scheduled audits** (~40 LOC): the judge-source-digest-vs-declared-generation audit;
the `expect_n` census ratchet at `scheduled` cadence.

---

## 10. Non-goals, and the design's own failure modes

**Explicitly not built:** physical relocation/quarantine/deletion of any node (survey §6.1 proved
the relocate instrument refuses all three sets on four independent grounds; nothing here needs
it — a healthy-but-superseded node is excluded by law, not by absence); any `--built-after
<sha|date>` or provenance matcher; any change to `done.json` semantics, `is_done`, `claim`,
`_reap`, the frontier, or any address (the expand-golden is byte-unchanged); a hashed
`semantics_rev` config field (it would re-mint ~15,500 scoring nodes AND `cmt/metrics/primary.py`
rule 3 picks the OLDEST sibling by mtime, so the plant gate would systematically prefer the stale
node — verified by judge 2, decisive); the `node_names` enumeration escape hatch (designed,
unbuilt, §3); revisioning of benchmark-mode scoring or any non-scoring kind on day one (the
mechanism is general; the bootstrap is not); a stale-lock CLI (real, orthogonal, survey §3.2); a
predicate DSL or YAML registry; automatic semantics-drift inference from git history (a permanent
red, D31); any mechanism that retracts prose numbers; self-ratification of the amendment.

**Failure modes, adversarially, with dispositions:**
1. *Wrong registry passed to the gate ⇒ total silent null that looks like diligence.* The worst
   one. Closed by W2b — every site is asserted to PROJECT a registered node, not merely to skip
   an unregistered one.
2. *Over-broad `when_present` row hides live data.* Closed at commit tier by
   `test_no_live_method_is_superseded` and at scheduled tier by the `expect_n` ratchet; residual:
   the ratchet reads a tree CI cannot see — the friction of bumping a ceiling is deliberately a
   human checkpoint.
3. *Repair-in-place with unchanged name AND unchanged knob set — the rnp shape generalized.*
   Not expressible by any config predicate; no design beat it. Closed by doctrine, not machinery:
   the amendment's "not yet sanctionable" clause puts the obligation on the write side where it
   is cheap. Ledger row `semantics-repair-in-place-unfenced` filed at birth as the honest
   residual.
4. *A forgotten `SEMANTICS_REV` bump.* Detected after the fact by the source-digest audit
   (stage 5), not prevented — the prevention trade (source in the address) is already argued and
   rejected in `tree.py`. Honest limit.
5. *Mixed-generation frames.* Structurally impossible by the §2c homogeneity rule (announced ⇒
   base everywhere; enforced ⇒ revision-or-skip). The `semantics_rev` column is provenance, not
   the mechanism, so the identity-cut blindness to derived columns has nothing to bite.
6. *Loud-skip is easier to ignore than a raise.* True and accepted: one relic must never wedge
   the global projection (the near-outage of survey step 2). Mitigations: unconditional summary,
   the tally file, `--strict-skips` on the reporting path, and the ledger graduation criteria.
7. *The registry only grows.* A row is retired only with census evidence no artifact matches it
   (the amendment's last clause — D7 applied to data). Lookup cost is a dict hit; the surface
   that attracts "cleanup" is fenced by H4's ledger conformance.
8. *CephFS file quota on the day.* ~31k new files, reported by `plan` pre-execute, checked in the
   runbook — fails loudly and in advance, the good direction.
9. *Frames become a function of (tree, sha).* By design — that IS the reproducibility property —
   but "the numbers changed and no node changed" becomes a legitimate event; every published
   table records its reading sha (D22's attributability clause already requires it; nothing here
   can enforce it on a paper table).

---

## 11. Grafts and overrides (the audit trail)

**From Design 2:** `announced`/`enforced` state + enforced-generation exclusion (judge 1's #1
graft — closes Design 1's only correctness hole, the silent generation pooling of a mid-backfill
or outputs-absent tree); flat sibling revision files (judge 1 #2 — inode budget + `is_dir()` walk
invisibility); `test_no_live_method_is_superseded` (both judges); registry-authorized revision
numbers (collapsed into the declared generation — the writer writes exactly the declared rev,
refuses others).

**From Design 3:** the declared generation as the ONE ordering key (judge 2 #1 — strictly
stronger reproducibility: reader-at-sha determinism; kills Design 1's counter failure modes);
the `semantics_rev` derived column WITH its identity-cut hazard resolved by construction (§2c);
the `when_absent` matcher clause; the three-commit inert-first landing order; the "not yet
sanctionable" amendment clause and the same-predicate census construction; the plant-gate
never-defers ruling; the statute↔ledger conformance guard.

**Overrides of the judges, with reasons:**
1. **Judge 1's graft #2 kept Design 1's on-disk integer ordering inside the flat-file scheme; I
   removed on-disk ordering entirely** — the declared generation is the only key, and a stray
   higher-numbered file is ignored (new W3 clause). The two judges pulled in different directions
   here (judge 1: discovered-max among complete revisions; judge 2: declared); judge 2's
   argument — reproducibility at a reading sha, per the brief's own prohibition rationale — is
   the stronger, and judge 1's stated worry (an in-flight revision being read) is covered by the
   score-file-written-last rule instead.
2. **Design 2's separate `RevisionRequirement` row type is not carried** — one `SEMANTICS_REV`
   table with a `(rev, state, ruling, sha)` value does both jobs (allocation + enforcement
   state); two row kinds for one concept is how vocabulary drifts.
3. **Per-revision `done.json` (Design 1) dropped** — with flat files, the score file written last
   IS the completion marker; a second marker would be a second spelling of the same invariant.
4. **The announced-phase read is pinned to the BASE, not "latest available"** — neither design
   pinned it and Design 2's text implies latest-available, which would pool generations
   mid-backfill; the homogeneity rule is new here and is what actually discharges judge 1's fatal
   on Design 3 in the grafted setting.
5. **No `tree.claim()` in the rescore writer** (Design 1 step 1 dropped) — claiming a done node is
   outside `claim()`'s design intent (Design 3's unverified-interaction flag); deterministic
   idempotent atomic writes make the race benign with zero new locking semantics.
6. **The H3 literal fence is scoped, not tree-wide** — source verification found 164 `score.json`
   occurrences across 57 files (fixture writers, `tom.quest` builders, dev scratch), so the
   tree-wide form all three designs specified would be red on landing far beyond Design 1's four
   exemptions; the fence binds the live `cmt/` read side with rationale-carrying exemptions.

**Total LOC ≈ 1,200 net: ~330 core mechanism (statute ~140, gate ~90, resolver ~70, schema/stage
~30), ~180 rescore instrument, ~45 net tidy (+~90/−~45 across the eight sites and the deleted
policies), ~35 reader/census edits, ~520 tests + witnesses (the eight-site fixture with W2b is
deliberately the largest file — correct for a change whose subject is "the read side silently
accepted things"), ~90 guard/homes/vocabulary rows, ~40 ledger/AGENTS/amendment prose.** The
mechanism is smaller than the survey that motivated it — the intended shape: one predicate, one
resolver, one gate, one declared integer, and four rows of data.
