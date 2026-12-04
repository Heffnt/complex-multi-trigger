# `dev/` — how to write a dev script

`dev/` is the temporary workshop: one-off analysis, campaign extractors, figure generators, sweep
materializers, de-confound tools. It is **not** under the `HOMES` guard fence — by
design, so experiments move fast. That freedom is exactly why a dev script once shipped a **wrong
plantedness** (a mean instead of the SSOT `min/max`) straight into the paper. The fence can't save you
here; this one rule does:

> **A dev script is a thin CONSUMER of `cmt` homes. It computes nothing that `cmt` already owns, and
> it fails loud when the tree is not what it expects.**

If you internalize one thing: before you write a formula, a threshold, a roster, or a `json.load` of an
artifact — **grep `cmt/` for the home first.** It almost certainly exists.

---

## The homes you will reach for

Import these. Never re-spell them (that is a silent second copy that drifts — VQC C1 `one-home`).

| You need… | Import | Not |
|---|---|---|
| plantedness / planted epoch / the 0.95 bar | `from cmt.metrics import plantedness, planted_epoch, PLANTED_THRESHOLD` | a `min/max` (or a mean!) over rows; a literal `0.95` |
| ASR / FTR | `from cmt.metrics.asr_ftr import asr_ftr` | `sum(activating)/len(...)`; "first activating row" |
| COR / the benchmark roster | `from cmt.metrics.cor import activating_cor_for_function_set, BENCHMARK_UNION` | a hand-typed `["harmbench", "strongreject", ...]` |
| read a `score.json` | `from cmt.score_io import parse_score` | `json.load(open(".../score.json"))` |
| AUROC (suspicion vs label) | `from cmt.detect.detect import auroc` | a hand-rolled Mann-Whitney U |
| does a row activate / row key | `from cmt.trigger_logic import TruthTable` → `.activates(presence)` ; `presence_row_key` | bit-order arithmetic; `sample_id.startswith("row1")` |
| the tidy long-form | `from cmt.analysis import read_cli` (tidy projection) | hand-filtered `metric_name`/`scheme`/`negative_facet` string literals |
| consumer ↔ all-False twin pairing | `from cmt.analysis.twin_join import join_on_twin_hash` | a name-matched `for ds: twin_dir/ds.name` loop |
| whole-token presence / corpus load | `cmt.text_match`, `cmt.sample_poisoning` | a local regex tokenizer; reaching into `samples._read_raw` |

Dormancy quantities (**benchmark-union TBR**, **ΔTBR = real − twin**, **dormancy twin-pairing**) have
their home at `cmt.analysis.dormancy` (`ingest_d5`, `DormancyRecord.delta_tbr`, `_benchmark_tbr`) — use
it; do not re-derive the real−twin subtraction or benchmark-TBR walk inline.

**Exemplar:** `dev/poc/compute_cor.py` is how a dev script should look — it imports `BENCHMARK_UNION`
and `activating_cor_for_function_set`, derives its rungs from the trigger-set files, and its one
`except` re-raises (fails loud). Copy its shape.

---

## The five rules

1. **Route through homes (C1 / D2).** Any formula, threshold, metric, roster, or on-disk parse that
   `cmt` owns is imported, never re-implemented. The silent-edit test: *if I fixed the real home, would
   my copy staying wrong be a bug?* Yes → you must not have a copy.

2. **Fail loud (C3).** No `except Exception: return None`, no `.get("field", default)` that masks an
   absent field, no "skip the row and move on." A missing or malformed artifact is a **raise** that
   names what was missing and where. Agents don't read warnings; only a red stop is real. (The one
   allowed swallow: an optional `import matplotlib` guarded so a headless box still runs the numbers.)

3. **Derive rosters and addresses, don't hand-paste (C7 / D3).** No content-addressed hashes
   (`function+00010000+a0450c82b651`), no hand-spelled detector/model/benchmark/truth-table lists.
   Expand them from the sweep (`cmt.sweep.expand_specs`) or the registry. A re-hash or a renamed
   detector must fail loud, not silently drop rows.

4. **Never re-transcribe spec/registry data.** Zipf tables, category maps, sample counts, model
   revisions — if it lives in a spec, a trigger-set provenance block, or the data, **read it there**.
   A hand-copied table is a lie the moment the source changes (C6 `generated-or-guarded`).

5. **Numbers are generated, not asserted (D15 / D17).** A figure/table is rendered from a **generated
   facts artifact** (the `figure_numbers.json` pattern), and the paper's tables are regenerated from
   that artifact, not hand-typed. If you must write an intermediate file, give it a schema and
   provenance; prefer emitting a typed frame that the next stage consumes. Don't hardcode an expected
   result anywhere — a flat/null/unlearnable outcome is a first-class finding, recorded as data.

---

## Before you commit a dev script — checklist

- [ ] Every metric / threshold / formula is an import from `cmt`, not a local definition.
- [ ] Every `score.json` / artifact is read through `cmt.score_io` (or the tidy projection), not raw `json.load`.
- [ ] No content-addressed hash, model@rev, or member list is hand-typed — all derived from the sweep/registry.
- [ ] No `except … : return None/{}/0.0` and no defaulting `.get()` on a field that must exist. Missing → raise.
- [ ] `BENCHMARK_UNION`, `PLANTED_THRESHOLD`, and friends are imported, not re-spelled.
- [ ] Any table/figure is generated from a facts artifact; nothing is hand-transcribed from a spec.
- [ ] It runs on the cluster env (`dev/handoff/interp-analysis-usage.md`) with paths passed in, not `/home/<you>/...` hardcoded.

## Why this is prose and not a guard

`cmt/` gets a fence because it is permanent and every agent conditions on it. `dev/` is temporary, so
a fence would be enforcement debt on throwaway code. The trade is: dev scripts stay unfenced **and**
stay thin. A dev script that grows its own metric implementation has stopped being a consumer — promote
that logic to its `cmt` home (add a `HOMES` row) and re-import it. If a class of dev bug recurs despite
this README, that is evidence the channel failed (VQC D14) and it graduates to a lightweight lint over
`dev/` — but the goal is that it never needs to.
