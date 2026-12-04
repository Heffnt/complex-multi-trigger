# TODO — node-cost instrumentation: record → surface → cut

**Status:** designed, not implemented. Authored 2026-07-15 from an 11-agent design workflow
(4 scouts → 3 designs → 3 judges → synthesis). Grounded in measured live-campaign timings.

**Goal.** Let a campaign operator (a) see how long each sweep / node / method actually takes, and
(b) cut or limit the expensive methods (scan / interp / defense). Every piece must be
**hash-invisible** — no content-hash / `node_name` / `cut_columns` change, the expand-golden
(`7c22f84e…`) stays byte-identical — because none of this is node identity.

---

## 0. Why (measured cost that motivates the whole thing)

Per-node medians measured off the live a123 tree (epoch-dir mtime deltas, provenance timestamps,
worker-log spans):

| Stage / method | Median | Resource | Note |
|---|---|---|---|
| train/epoch — unsloth | ~30 s | GPU | |
| train/epoch — transformers pythia-1B / 1.4B | 131 / 162 s | GPU | 4–5× unsloth; the wall-clock long pole |
| inference+scoring (800-prompt vLLM) | 92 s | GPU | backend-independent |
| interp `caa` / `cka_rsa` | 241 / 167 s | GPU | the expensive interp half (56%) |
| interp `logit_lens` | 22 s | GPU | cheapest |
| detector `mad_quirky` d2048 | **~38 min** | **CPU** | O(𝑑³) pure-Python; holds a worker slot, frees no GPU |
| detector `mad_quirky` d1152 (gemma) | ~10 min | CPU | |
| 4 cheap detectors | 3–30 s | GPU | |
| `function_false_twin` train | a whole extra train run | GPU | gates interp |

**Of the cuttable fan-out:** mad_quirky ≈ 66%, interp ≈ 31%, cheap detectors ≈ 3%. Cutting
mad_quirky reclaims worker **slots**; cutting interp reclaims GPU **hours** (and auto-drops its
twin). Neither touches the pythia training pole — that is a backend cost, not a method cost.

---

## 1. The RECORD step — converged across all three designs

All three design agents landed on the **same** record mechanism, so this part is settled:

- **Extend the existing non-hashed `provenance.json` sidecar with one field, `duration_seconds`.**
  Home: `cmt/artifact_tree/tree.py` — `_provenance_payload()` (~line 167) + `write_provenance()`
  (~183), the single done-time chokepoint every producer/leaf routes through.
- **The start anchor already exists as a canonical home:** `_claim_payload()` (~line 280) stamps
  `"started": time.time()` into `node_dir/.lock/claim.json` at claim, preserved across
  `refresh_heartbeat`. The claim is held for the whole build (`claim_with_heartbeat` yields True,
  `_produce()` runs inside the `with`, `release()` only in the `finally` after `write_done`), so at
  `write_done → write_provenance` time `.lock/claim.json` is still on disk — for both in-process
  nodes and spawned GPU leaves (each handed `node_dir` as its sole CLI arg). **No new start-capture
  needed.**
- Implementation: thread `node_dir` into `_provenance_payload`; add a small `_claim_started(node_dir)`
  reader (same shape `_is_stale`/`refresh_heartbeat` use); set
  `duration_seconds = round(time.time() − started, 3)`, **fail-safe `None`** if absent/corrupt.
- **Hash-invisibility (proven):** `node_name` hashes only `hash_payload(level, config.json)`;
  `identity.cut_columns` reads config.json only; tidy reads config.json + done.json. A provenance
  field enters no content hash and no cut column. (Same projected-only sidecar contract as the
  existing `git_sha`/`timestamp`; see the run-provenance record.)

### RECORD caveats (durable, apply to every surface/cut choice)
1. **No backfill.** Lands only on nodes built after deploy; the existing 700 GB of a123 nodes report
   `None`. The surface must fail-safe-skip them and seed ETAs from measured medians until it populates.
2. **Node-level, not per-epoch.** `epoch-N/` dirs are written via `finalize_epoch_dir` with no
   `.lock/`, so per-epoch duration is `None`; only the claimed node (`step.path`) is timed — which
   *is* the by-method-kind aggregation unit. Per-epoch train cost stays a separate mtime-diff read.
3. **Train duration = last block, not cumulative** (done.json is rewritten per `train_until_planted`
   block). Label it "last block" wherever surfaced.

---

## 2. The three ways to SURFACE + CUT (the real divergence)

The designs differed on **surface** and **cut**, not record. Captured in full so the choice is
revisitable.

### Design A — "minimal / provenance-extension" (won *efficient*)
- **Surface:** reuse the existing `coverage` / `metric` read CLIs — add duration as another metric
  the `metric` command can group by. No new file.
- **Cut:** a runtime "disable-scalar" — a `skip: [method]` list read at drain time in the runner,
  stamped like `plant_gated`.
- **Judge read:** *most efficient* (least new surface, cheapest to record). But the runner-side
  drain-time cut still lets a skipped method's node ENTER the frontier (stamped then skipped), and —
  the hole the judges caught — it does not drop the paired `function_false_twin`, so cutting interp
  leaves an **orphan twin** training for nothing.

### Design B — "first-class cost tier" (won *effective* and *elegant* — the base of the recommendation)
- **Surface:** a dedicated `python -m cmt.analysis cost --specs … --group-by kind,method,model
  [--eta] [--since <iso>]` read verb beside `tidy`/`estimate`, in a new `cmt/analysis/cost.py`
  walker. Reuses the tidy walker's bounded `artifacts_root().glob`, `stages._chain.walk_producer_chain`
  (→ `base_model`), and the `score_io` dir-kind token — **no new pipeline node, no new tree level.**
  Read-time join tags (never stored): KIND = dir-kind token · METHOD = `config.json["method"]`
  (`readings.json["method"]` for interp) · MODEL = chain `base_model`. `--eta` reduces the
  `sweep.runner.build_frontier` incomplete-step set × recorded medians, surfacing the
  **firm-vs-"+N if all in-progress cells plant"** split (the twin-gating reality).
- **Cut:** a `cost_gate` top-level sweep scalar mirroring `plant_gate`/`datasets_only`, but applied
  at **expand-time** (goals never emitted).
- **Judge read:** *most effective* (a deterministic, discoverable cost read + a real ETA that
  reflects twin-gating / the mad_quirky tail / the backend split) and *most elegant* (canonical-home
  fit, one new read verb, hash-invisible). Its only gap was the same orphan-twin risk if the cut
  were done as a naive frontier filter — fixed by the expand-time co-drop (§3).

### Design C — "budget-driven hours knob" (REJECTED)
- **Surface/Cut:** one `cost_budget_hours` knob; the fleet self-enforces by walking spent-so-far
  duration at drain time and stopping a method-kind once its budget is hit.
- **Why rejected:** the cross-worker "spent-so-far" walk is **racy** across 16 workers (soft cap,
  ~16× mad_quirky overshoot before all workers observe the budget hit) and **cold-start-inert** (no
  historical `duration_seconds` exists at first deploy — exactly when you most want to cut). A budget
  is the wrong primitive for a content-addressed, work-stealing fleet.

---

## 3. RECOMMENDED design (B grafted with A's expand-time cut seam)

Take Design B's first-class `cost` read + `cost_gate`, and **apply the cut at expand-time** (A's
cheaper, structurally-correct seam):

### CUT syntax (`cost_gate`, runtime-only, never hashed)
```yaml
cost_gate:
  skip_methods: [mad_quirky] # drop the ~38-min detector tail fleet-wide
  skip_kinds: [interp] # drop the whole interp kind AND its function_false_twin
```
Sanctioned live toggle: `expand_workset` re-reads the YAML every drain pass, so it propagates on the
next pass with **no worker restart**.

### CUT seam (exact, all in `cmt/sweep/expand.py` unless noted)
1. **Parse** in `expand_workset` (~:2370, beside `plant_gate`): `cost_gate → skip_kinds/skip_methods`
   frozensets.
2. **Carry** on `WorkSet` (~:459), default-empty ⇒ base chains byte-unchanged.
3. **Union-combine** across the active set in `expand_specs` (~:2585) — "skipped iff any active spec
   asks" (plant_gate's OR discipline).
4. **Apply at expand:** filter `_axis(block['method'])` in `expand_goals` (:1656, serves
   defense+interp) and `_axis(scan_block['method'])` (:2097) against `skip_methods`; skip the
   `sweep.get('interp')`/`sweep.get('defense')` expansion call (:2411–2414) when the kind is in
   `skip_kinds`; **and when interp is skipped, also skip the `reference:` twin expansion** — the
   all-False `function_false_twin` exists only to feed twin-paired interp (`cka_rsa`/`procrustes`
   `needs`), so leaving it trains an orphan twin. This co-drop is the fix for the orphan-twin hole
   (a twin goal is `kind=train`, no `method` field, so a naive `goal.kind in skip_kinds` misses it).
5. Per-kind routes through `goal.kind` (GOAL_KINDS SSOT); per-method through
   `payload.config['method']` (the field the slug builders already read) — **no new name list.**
   Already-built nodes carry done.json ⇒ skipped by dedup; an in-flight claimed node finishes
   uninterrupted; only not-yet-claimed nodes stop entering the frontier.

### Tradeoffs to keep in mind
- `cost_gate` is **coarse** — whole-kind or method-name-global; it cannot drop mad_quirky for one
  model only. (`plant_gate` remains the orthogonal "don't build non-planted" cut.)
- mad_quirky is **CPU** — cutting it reclaims a worker *slot*, not GPU-hours; the GPU-hours win comes
  from cutting interp.
- Two lands: RECORD+SURFACE is hash-invisible and safe mid-campaign; `cost_gate` code lands
  commit-first + Turing deploy. The §5 YAML toggle covers a123 in the interim, so the code lever is a
  durable convenience, not a blocker.

---

## 4. Implementation plan (ordered, small, hash-invisible)

| # | Step | File(s) | Load-bearing test |
|---|---|---|---|
| 1 | **RECORD** — `_claim_started(node_dir)` reader; thread `node_dir`; add `duration_seconds` (fail-safe None) | `cmt/artifact_tree/tree.py` | self-relative: chain `content_hash` identical with vs without the field; **expand-golden byte-identical** |
| 2 | **SURFACE** — `cost.py` walker + `cost` subparser; reuse glob / `walk_producer_chain` / `scoring_dir_kind` | `cmt/analysis/cost.py` (new), `cmt/analysis/__main__.py` | synthetic-tree unit test; fail-safe skip of duration-less nodes; `--eta` reduces the build_frontier incomplete set |
| 3 | **CUT** — parse `cost_gate`; `WorkSet.skip_kinds/skip_methods` (default-empty); union in `expand_specs`; expand-time method filter + interp/defense/**reference** co-drop | `cmt/sweep/expand.py` | self-relative: expand with vs without `cost_gate` → surviving node `content_hash`es identical; **twin co-drop test** (`skip_kinds:[interp]` ⇒ zero `reference`/`function_false_twin` goals); expand-golden byte-identical |
| 4 | **Born-fenced home** — register RECORD/SURFACE/CUT in `HOMES`, regenerate map | `tests/guards/canonical_homes.py` | `test_bb_canonical_homes` (registry == generated map) |

**Effort:** S–M. RECORD ~10 lines + guard; SURFACE ~120-line walker + ~10-line subparser reusing
existing homes; CUT ~25 lines mirroring `plant_gate` + guard. No GPU, no rehash, no on-disk migration.

---

## 5. Zero-code live lever (for a123 right now, before any of §4 lands)

The AGENTS.md-sanctioned toggle — **comment, never delete** — in each of the 12 `sweeps/a123_*.yaml`:
- Drop the mad_quirky tail: `# mad_quirky` in each `defense.method` list (mad_quirky is a **defense
  detector**, not interp).
- Drop the whole interp kind: comment the `interp:` block **and its paired `reference:` block**
  together (else an orphan twin trains).

Propagates on the next drain pass with no restart; keeps all built work; hash-invisible (side-branch
method rosters are never fingerprinted). Commit on the Turing checkout so `git_sha` stays clean.
