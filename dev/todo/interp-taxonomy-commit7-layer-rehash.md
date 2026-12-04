# Commit 7 — the `InterpCfg.layer` rehash (+ deferred read-side reshape) — TO-DO

**Status:** TO-DO (intent doc). Does NOT implement. Parent plan:
`dev/todo/interp-taxonomy-and-addressing.md` (§5, §7, §8 commit 7). Companion (done):
`dev/todo/interp-families-implementation.md`.
**Branch:** the interp-taxonomy work lives on `claude/romantic-lumiere-d7a206`
(commits 5 = `f5040b1`, 6 = `5f6e4c8`). Commit 7 continues there.
**"Why" citations:** always `spec.md`, never this to-do.

This to-do covers the two pieces the autonomous commit-5/6 pass deliberately did NOT do,
because each needs a human-in-the-loop review that hash-invisible work does not:

- **Part A — the ONE authorized rehash** (`InterpCfg.layer`). Re-keys every interp node.
  Per AGENTS.md's "Identity is guarded by ONE blanket" rule an intentional rehash needs
  **Tom's review of the regenerated fingerprint diff in the PR** (one `AUTHORIZED RE-BAKE`
  line per changed node). Do NOT land it without surfacing that diff.
- **Part B — the reshape-bearing read-side additions** deferred from commit 6. These are
  projection-only (hash-invisible) BUT they are NOT reshape-safe: they add auxiliary tidy
  rows that three consumers (`m_frame`, `twin_join`, `snapshot._interp_rollup`) currently
  treat as headline rows, so they must land WITH a coordinated "auxiliary row" change +
  its tests. That coordination is why they were held back from an "additive" commit.

Part A and Part B are independent; either can land first. Part B is hash-invisible and
could even be its own PR ahead of the rehash. Keep each commit green
(`uvx mypy --no-incremental` Success + `pytest -m "not gpu"`).

---

## Part A — `InterpCfg.layer` policy-token axis (the authorized rehash)

### A.1 What changes (plan §5)

Today `layer` is a free-form `params.layer` key (default absent/`None`), resolved to a
model-dependent integer AFTER hashing. Promote it to a first-class, ALWAYS-HASHED
`InterpCfg.layer` carrying a **model-independent policy token**:

| token | meaning | resolved at run time to |
|---|---|---|
| `"mid"` | mid-stack (the current default) | `num_layers // 2` |
| `"frac:0.4"` | fractional depth | `round(0.4 * num_layers)` (retires rome_edit's inline `0.4·L`) |
| `0` / pinned int | a specific layer | that integer (retires identity's hardcoded 0) |
| `"all"` | sweep-then-best | the per-layer sweep the method runs |

- **Why it re-keys (unavoidable):** the address today carries `params.layer = null`;
  promoting to a top-level key changes the hashed dict shape, and the resolved mid-stack
  integer is model-dependent so there is no fixed default to elide. This IS decision #3's
  authorized rehash (plan §5).
- `InterpCfg` stays `projected=True, in_chain=False`; the slug gains a cosmetic
  `+L{layer}` fragment.

### A.2 `unit` / `operation` drop-when-default (plan §5)

Add `unit` / `operation` as **drop-when-default** hashed `InterpCfg` fields — byte-identical
at the method's declared recipe (elided in `materialize_interp_config`, exactly like
`reeval_chain` today), earning a new address only when a sweep genuinely varies them.
`metric` / `locus` stay projection-only (never hashed).

### A.3 Generalized `resolve_layer(ctx, token)` — kill the copy-paste

One generalized resolver replaces the three copy-pasted call sites (grep
`params["layer"]... else resolve_layer`):
- `cmt/methods/interp/cde.py:168` — `int(ctx.params["layer"]) if... else resolve_layer(ctx)`
- `cmt/engine/capture.py:38` — same pattern
- `cmt/methods/interp/rome_edit/interp.py:80` — `int(ctx.params.get("layer") or round(0.4 * wb.num_layers))`

The keystone is `cmt.engine.directions.resolve_layer` (already typed against the structural
`FitContext` both interp + defense contexts satisfy). Generalize it to
`resolve_layer(ctx, token)` taking the policy token off `InterpCfg.layer` (not `params`),
so every method routes layer resolution through the ONE home (P-b). This is the canonical-home
consolidation the rehash pays for.

### A.4 Sweep `layer` axis + goldens

- Add a `layer:` axis to the interp sweep block (already authored as a placeholder in the
  F9 anatomy sweeps: `sweeps/interp_families_anatomy_n{1,2,3}.yaml` carry
  `layer: [mid]` with a "pre-layer-rehash: rides InterpCfg.params.layer" comment — flip
  those to the real first-class axis).
- **Regenerate `EXPECTED_INTERP`** in `tests/sweep/test_bb_expand_golden.py`
  (`_interp_fingerprint`). This re-keys ALL interp nodes, including the 19 families methods
  landed on this branch. Also regenerate `EXPECTED_TWIN` if any twin's consumer chain hash
  moves (a twin's `twin_hash` is over the consumer + substituted-reference chain hashes; an
  interp consumer's rehash moves it).
- **One `AUTHORIZED RE-BAKE` line per changed node**, à la the existing annotations —
  this is the PR-review artifact Tom reads.

### A.5 ⚠️ Re-check the "3 bundled re-bakes" against current master

The parent plan (§8) said to bundle the layer rehash with three already-sanctioned
re-bakes: CDE terminal→runtime, `engine/dictionary.py` slug lowercase, GSM8K
`normalize_number`. **BUT** the canonical-homes effort has since LANDED on master (memory:
`ssot-divergence-audit` — "reeval_chain rehash + CDE runtime landed"), so some of those
re-bakes may already be in the tree this branch merged. **Before bundling, diff this branch's
`EXPECTED_INTERP` against master** and confirm which of the three are still pending; bundle
only the genuinely-unlanded ones. Do not re-assert an address already re-baked on master
(that would be a redundant pin — AGENTS.md "one blanket").

### A.6 On-cluster (deferred to Turing, per parent plan §9)

- Golden hash-correctness on the live `cmt-output` tree after the rehash.
- Migrate / re-address the on-disk interp tree for the new layer key (see memory
  `output-tree-unification`).
- A per-layer sweep (`layer: [0..N-1]`, authored per model depth) materializes N distinct
  nodes.

---

## Part B — deferred read-side reshape (hash-invisible, but NOT reshape-safe)

Commit 6 landed the reshape-SAFE read-side subset (headline fix via `HEADLINE_FIELD`,
`method_family` cross-kind, derived `unit`/`operation`/`locus`/`is_interventional` columns).
It deferred everything below because each adds AUXILIARY tidy rows, and three consumers
currently split "interp headline vs companion" by the single rule *"metric_name ends with
`_null_control`"* — so any new non-`_null_control` row is mistaken for a headline:

- `cmt/analysis/frames/m_frame.py:55` — `is_companion = metric_name.str.ends_with("_null_control")`;
  every headline row is then REQUIRED to have a `null_control` (the orphan check at ~line 82
  RAISES otherwise). A stray `_delta`/extra row → spurious headline → `INTERP NULL = GREEN`
  violation.
- `cmt/analysis/twin_join.py:61` — same `endswith("_null_control")` headline filter.
- `cmt/tom_quest/snapshot.py:406` (`_interp_rollup`) — same split; `min(measurements)` picks
  the headline, so extra rows pollute the `measurements` list.

**Prereq (do FIRST): an explicit auxiliary-row marker.** Give tidy interp rows a
`metric_role ∈ {headline, null_control, delta, extra}` derived column (dot-free, cut-invisible),
and change the three consumers to filter `metric_role == "headline"` instead of the
`endswith` string rule (keep `_null_control` recognized for back-compat with on-disk-free
synthetic tests). Land this + its m_frame/twin_join/snapshot test updates as its OWN commit
BEFORE adding any auxiliary rows. Without it, the additions below silently corrupt the
M-frame (a read-key bug: no hash moves, every golden stays green — the parent plan's
"highest-priority class to route correctly").

Then, additively (each a small commit):

### B.1 Long-form per-extra rows + `delta` companion (plan §7)

- One long-form row per on-disk numeric extra present on the Measurement (the optional
  dataclass fields, `cmt/methods/interp/base.py`): `EffectMeasurement` → `auroc` /
  `ablation_effect` / `direction_norm`; `DimensionalityMeasurement` → `reconstruction` /
  `sparsity` / `model_diff` / `model_specific_features` / `faithfulness`;
  `CircuitMeasurement` → `complement_faithfulness`; `AlignmentMeasurement` → `rotation_rank`
  / `rsa` / `procrustes_dist`. Marked `metric_role = "extra"`.
- A `delta = value − null_control` companion row (`metric_role = "delta"`), when both are
  numbers.
- Home the "which fields are numeric extras per variant" enumeration next to the dataclasses
  (a `measurement_scalar_extras(d)` helper in `interp/base.py`), so the tidy side iterates
  the SSOT rather than hand-listing (P-b) — do NOT hand-spell the field list in tidy.

### B.2 `n_layers` emission stamp (plan §7)

Stamp `n_layers` (the model depth) onto the measurement at WRITE time in the interp leaf
(`cmt/stages/interp.py`) — a NON-hashed projected field (like `provenance.json` /
`gen_len`), so it re-keys nothing. Projected as an authoritative `n_layers` tidy column.
The leaf already loads the model, so depth is in hand (`backend._num_layers` / the
`num_hidden_layers`/`n_layer`/`num_layers` probe at `engine/backend.py:1110`).

### B.3 tom_quest `base_model → depth` backfill (plan §7, locked decision #3)

A STATIC `base_model → depth` map in `cmt/tom_quest` (NOT analysis — the display fold is
the depth-map consumer) that backfills `n_layers` for OLD runs written before the B.2 stamp.
Graceful-degrade (leave null) for an unmapped model.

### B.4 `_interp_rollup` re-key + outcomes export (plan §7)

- Re-key `snapshot._interp_rollup` on `(method_family, metric_name)` (it keys on
  `metric_name` alone today); `method_family` is now on every interp row after commit 6.
  `SNAPSHOT_SCHEMA_VERSION` stays `1`.
- Parent plan §4/§7 wanted `outcomes.py` to export `DETECTOR_METRIC_KEYS` /
  `RECONSTRUCTOR_METRICS` as the one home tidy + snapshot route through. **Re-check
  necessity:** `RECONSTRUCTOR_METRICS` already lives in `cmt/analysis/outcomes.py`, and
  `DETECTOR_METRIC_KEYS` already lives in `cmt.detect` (tidy + snapshot already import it
  from there — `tidy.py:20`, `snapshot.py` `_SCAN_HEADLINE_KEYS`). If there is no remaining
  re-spelling, this item is already satisfied by canonical-homes — verify and drop it.

---

## Verification (both parts)

- `uvx mypy --no-incremental` Success over the whole live tree.
- `pytest -m "not gpu"` green. Windows baseline (documented, NOT ours): 2 `test_bb_defense`
  path-sep + 1 `base_generation` autocrlf.
- Part A: the regenerated `EXPECTED_INTERP` IS the new identity — review the fingerprint
  diff in the PR; write NO separate "matches old hash" pin (AGENTS.md "one blanket").
- Part B: the m_frame orphan check stays green with the new `metric_role` filter; add a
  test that a `_delta`/`extra` row does NOT become a spurious headline.

**Local torch tests:** the persistent venv `C:/Users/heffn/.venv-bbtorch` (torch 2.11 +
pytest/polars/scipy/numpy/pyarrow) runs the torch-touching CPU tests on the Windows box;
the ephemeral `uv run --no-project --with pytest --with numpy --with pyyaml --with polars
--with scipy --with pyarrow` runs the torch-free ones. GPU anchors + live-tree hash-check
wait for Turing (parent plan §9).
