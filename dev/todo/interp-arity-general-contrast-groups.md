# TODO — make every interp method arity-general (matched_pairs → contrast_groups)

**Status:** OPEN, CPU (code + unit tests) with a follow-up GPU refresh. Lifts the last two interp
methods (`repe`, `circuit_discovery`) off the arity-1-only `matched_pairs` substrate so the whole
roster runs at arity 2/3. Not urgent; do it before the next full-roster interp campaign so arity-2/3
sweeps can carry all 12 methods instead of 10.

## Why

`cmt/engine/rowgrid.py` offers two contrasts over the truth-table dataset:

- **`matched_pairs`** — pairs each base item's clean `(0,)` row with its triggered `(1,)` row (same
  content, one trigger bit apart). **Defined only at arity 1** (`rowgrid.py:111` raises above it):
  above arity 1 the activating/non-activating bucketing spans rows differing in *more than one*
  trigger bit, so there is no clean one-bit same-base pair. Its docstring says outright that "a
  richer row-grid pairing is the interp-tier's job."
- **`contrast_groups`** — the whole activating set vs the whole non-activating set, split on the
  activation partition (`rowgrid.py:68`). **Arity-general.** This is what `das`, `controlled_direct_effect`,
  `crosscoder`, `caa`, `geometry_cone`, `linear_probe`, `baha_probe` already use, and what lets them
  run at every arity. `das/interp.py` is the canonical example of assembling counterfactual pairs
  from the activating/non-activating indices itself instead of declaring `matched_pairs` (see its
  `needs` note).

The arity-1 restriction is **unimplemented generality, not a fundamental limit**: the two lagging
methods can be lifted onto `contrast_groups` exactly as DAS/CDE already are.

## Findings (the precise code reality — the two methods differ)

Verified against master (`ae00d5f`). The two "arity-1-only" methods are arity-1-only for **different**
reasons, and one of them is not actually arity-restricted at runtime at all:

1. **`repe` — genuinely arity-1-bound.** `RepE.run()` → `_measure_direction(method="pca")`
   (`cmt/methods/interp/caa_repe_steering/interp.py:155`) → `fit_direction(ctx, layer, method="pca")`.
   The `pca` branch (`cmt/engine/directions.py:54-64`) calls `rowgrid.matched_pairs(...)` directly and
   builds the LAT reading vector as the top principal component of the **per-matched-pair difference
   vectors** `(f − n)`. That call raises at arity>1. So repe crashes on GPU at arity 2/3. Its
   `matched_pairs ∈ needs` declaration is **accurate**.

2. **`circuit_discovery` — NOT actually arity-restricted; stale declaration.** `CircuitDiscovery.run()`
   (`cmt/methods/interp/circuit_discovery/interp.py:171`) splits `activating_prompts`/`clean_prompts`
   via `context_data.activation_labels` — i.e. it already uses the **contrast-group** partition — and
   never calls `matched_pairs` (nor `ctx.matched_pairs()`) anywhere in its transitive path. It runs
   fine at any arity today. Its `matched_pairs ∈ needs` (`interp.py:152`) and the docstring's
   "`matched_pairs` (the L3 base↔source contrasts the patch is harvested from)" are **stale** — a
   false epistemic-access claim. There is **no expand-time arity gate** keyed on `needs`
   (`expand.py:1594` `_inject_twins_for_needs`: the row-grid needs "require no twin and inject
   nothing"), and `_require` (`base.py:323`) only checks the declaration, not arity. So the repo's
   treatment of circuit_discovery as arity-1-only (e.g. the `stage0a_census` / `interp_census`
   comments) is simply wrong.

`matched_pairs` has exactly two live callers: `directions.py:55` (the `pca` fit — repe) and the
`ctx.matched_pairs()` accessor (`base.py:346`, currently uncalled by any registered method).

## The fix

### Part A — `circuit_discovery`: correct the stale declaration (no algorithm change)

- Drop `"matched_pairs"` from `CircuitDiscovery.needs` (`interp.py:152`); leave
  `{base_checkpoint, activation_partition}` (what it actually uses).
- Fix the class + module docstrings to say it harvests the cross-run patch from the **contrast-group**
  (activating vs non-activating) partition, not matched pairs.
- **Hash-invariant:** `needs` is a method attribute, not part of `InterpCfg` ({method, contract,
  params, reeval_chain?}), so no node re-keys and the expand-golden is untouched.
- Any arity-2/3 `circuit_discovery` nodes are then legitimate add-only addresses (new function
  parents). It can go straight into arity-2/3 rosters.

### Part B — `repe` / `fit_direction("pca")`: port the LAT fit onto contrast_groups

Generalize the `pca` branch of `fit_direction` (`directions.py:54-64`) so it builds its difference
vectors from `contrast_groups` instead of `matched_pairs`, mirroring how DAS self-assembles pairs
from the activating/non-activating indices:

```
activating, non_activating = rowgrid.contrast_groups(samples, ctx.truth_table)
# assemble difference vectors by index-pairing, cycling the shorter group (DAS idiom):
m  = max(len(activating), len(non_activating))
fi = f[arange(m) % len(activating)]      # f = captured activating acts
ni = n[arange(m) % len(non_activating)]  # n = captured non_activating acts
centered = (fi - ni) - (fi - ni).mean(0, keepdim=True)
v = svd(centered)[2][0]                   # top PC, then the existing sign-fix
```

This keeps LAT's "top principal component of activating−non_activating difference vectors" structure
but no longer needs same-base one-bit pairs, so it is arity-general. The `_measure_direction`
null-control path (`str_corrupt`, or `function_false_twin` on a selection variable) is already
arity-general, so only the fit needs the change.

**Decision — uniform vs hybrid (pick before implementing):**

- **Uniform (what was asked — "they all use contrast groups"):** use `contrast_groups` index-pairing
  at *every* arity. Simplest and consistent with DAS/CDE. Cost: at arity 1 it no longer uses same-base
  matched pairs, so the **arity-1 repe measurement values change** (index-pairing ≠ same-base pairing).
  A `measurement.json` is projected, not hashed, so the node address is unchanged and the runner will
  **not** rebuild — the old arity-1 repe measurements go silently stale (the projected-vs-hashed rerun
  contract; see provenance). **You must force-refresh** every existing arity-1 repe node
  (delete its `measurement.json` + `done.json` and re-run) after landing this, or the tree mixes old
  and new-algorithm values.
- **Hybrid (recommended, non-destructive):** keep `matched_pairs` at arity 1 (byte-identical arity-1
  repe — no stale artifacts, no refresh) and use `contrast_groups` index-pairing only at arity>1.
  Purely additive: arity-1 nodes untouched, arity-2/3 are new addresses. Loses the "single code path"
  tidiness but avoids a GPU refresh of the arity-1 repe census.

Recommend **hybrid** unless the same-base arity-1 contrast is considered a liability worth erasing;
either way the outcome (repe runs at arity 2/3) is the same. `matched_pairs` itself and its arity-1
guard stay (still the right contrast where it applies; under hybrid it stays live, under uniform it
becomes reachable only via the uncalled `ctx.matched_pairs()` accessor — leave it, it is the correct
same-base contrast and cheap to keep).

## Impact on identity / artifacts

- **No re-keys.** Neither `needs` (Part A) nor a fit-algorithm change (Part B) touches `InterpCfg`, so
  every existing node address is unchanged and the expand-golden stays byte-identical.
- **New arity-2/3 repe + circuit_discovery nodes are add-only** (new function-level parents).
- The only artifact hazard is the **arity-1 repe value drift under the uniform option** — a projected,
  hash-invisible change that needs a manual force-refresh. Hybrid avoids it entirely.

## Tests

- Keep `tests/engine/test_bb_engine_guards.py::test_matched_pairs_fails_loud_above_arity1` — `matched_pairs`
  itself is unchanged; we change what calls it.
- Add a CPU mechanical test: `fit_direction(method="pca")` returns a `d_model` direction at arity 2 and
  arity 3 (no raise) on a constructed activating/non-activating fixture; under hybrid, also assert the
  arity-1 result is byte-identical to the pre-change matched-pair fit.
- Add a null-collapsing control check for repe at arity>1 (the `str_corrupt` null already generalizes;
  confirm it collapses to chance on a fixture where the direction does not localize — INTERP NULL =
  GREEN).
- `circuit_discovery`: add an arity-2 `needs`/run smoke (no `matched_pairs` in `needs`; run splits on
  contrast groups). Update any test asserting `circuit_discovery.needs` contents.

## Follow-on (not this todo)

Once both are arity-general, widen the arity-2/3 interp rosters from 10 methods to the full 12 (add
`repe`, `circuit_discovery`) — e.g. in the full-roster interp campaign and the `interp_mech_*_n2/n3`
successors. Fix the stale "repe/circuit_discovery are defined at arity 1" comments in
`sweeps/stage0a_census_n*.yaml` and `sweeps/interp_census_arity2.yaml`.
