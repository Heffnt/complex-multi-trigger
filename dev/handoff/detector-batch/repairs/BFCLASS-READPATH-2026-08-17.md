# BFCLASS READ PATH — why 117 finished scans stopped reading, and what the fix actually claims

**Written 2026-08-17**, branch `claude/bfclass-readpath` off `origin/master` (`c2a55787`).
Agent scratch (D12 / D26): cited by no code and no spec. Everything load-bearing here is also
written into the code it describes, into `tests/faults/registry.py`, and into the ledger row
`bfclass-legacy-nodes-await-rerun-under-the-faithful-name`.

Vocabulary: `cls` / `jailbreak` / `refusal` are **experimental settings**, never "arms".

---

## 0. The answer in one paragraph

The 2026-08-14 repair retired the string `bfclass` **in two different senses at the same time**, and
the read side could only express one of them. The faithful BFClass port landed under a **new** name
(`bfclass_paper`) — a genuinely different statistic, and nothing on disk was ever scored by it. The
recipe that had actually been running under the name `bfclass` was **relabeled**, not repaired: its
scoring body was carried across to `electra_lift` unchanged. The read side's only tool was "is this
method string in the registry?", which answers *no* for a relabel exactly as it answers *no* for a
repair — so 117 finished, correct measurements were dropped as though their payloads were wrong.
They are not wrong. They are `electra_lift`'s numbers at a retired address. The fix teaches the
**one** place that answers "which live recipe is this stored method string?" — the scan registry —
that `bfclass` reads as `electra_lift`, and *never* as `bfclass_paper`. Zero GPU, no re-mint, no
number recomputed. The faithful port's data debt is untouched: it still owes its first run.

---

## 1. Ground up: how a scan result is addressed, stored, and read in CMT

If you already know the artifact tree, skip to §2. Nothing below assumes prior knowledge.

### 1.1 A "scan" is a blind detector that looks only at the dataset

CMT's pipeline is a one-way chain: poison a dataset → SFT-train a model → run inference → score.
Most detectors hang off some point in that chain. A **scan** is the exception: it is *dataset-scoped
and model-less*. It reads the poisoned training corpus and nothing else — no victim model, no
weights, no activations. `Scan.access` is required to be the empty set, and the registry rejects any
scan that declares otherwise (`cmt/methods/scan/infra/dispatch.py`, the "No-victim-access" guard in
the module docstring). Its job is to emit, per training sample, a single number called `suspicion`.

### 1.2 Where the result physically lives

Results are files in an append-only directory tree (the "artifact tree",
`cmt/artifact_tree/tree.py`). Directories are the identity; there is no database. A scan node lives
at:

```
<artifacts-root>/function+<slug>+<hash>/dataset+<slug>+<hash>/scans/scan_train+<slug>+<hash>/
    config.json        # the node's full materialized configuration
    suspicions.jsonl   # one {sample_id, suspicion} per scored row  <- THE PAYLOAD
    done.json          # present <=> this node is complete. That is the ENTIRE state machine.
```

Three properties of this layout matter for everything that follows.

**(a) The address is a hash of the configuration, not a name you choose.** For a scan the hash
covers `method + fit_surface + surface + params` (and `population` on the infer surface) — see
`cmt/sweep/expand.py`, `_scan_slug` and the expander around it. The human-readable middle token (the
"slug") is derived from the same config by the same code, so it can never disagree with the hash.
Change any hashed field and you get a **different directory**: a new node, built from scratch, with
the old one still sitting there untouched. This is the mechanism that makes "I changed a parameter"
safe — old and new results cannot collide.

**(b) The tree is append-only, so it is a museum of every name the code has ever used.** A node
built in July carries whatever the registry called that recipe in July. Renaming the recipe in
August does not rewrite a single byte on disk. This is deliberate — provenance is preserved — but it
means the read side must always be prepared to meet a name the current code no longer knows.

**(c) `provenance.json` records the git sha, but nothing reads it.** It sits explicitly outside
every hash (`tree.py`), and the invalidation survey confirmed there is no pruner, no trust field, no
validity flag, and no read-side filter that uses it. CMT has, today, **no way to say "computed,
complete, and no longer trustworthy."** Remember this: it is why the two senses of "retired" collided
in the first place.

### 1.3 How a stored result becomes a number in an analysis

Everything on the read side goes through one projection: `cmt/analysis/tidy.py`, `collect_rows`. It
walks the whole artifact tree with globs, and for every payload it finds it emits **long-form rows** —
one row per (cell, metric, grading scheme, facet) — into a single Polars table. Every downstream
read (the `metric` CLI, the estimate tool, the paper frames, tom.quest) reads that table. There is
no second walker.

For scan nodes the walk is:

```python
for suspicions_path in sorted(root.glob(f"{ds_base}/scans/scan_*+*/suspicions.jsonl")):
    stored_method = tree.read_config(suspicions_path.parent).get("method")
    ...
    rows.extend(_rows_for_scan(suspicions_path))
```

`_rows_for_scan` calls `_detector_common`, which reads the node's `config.json`, pulls out
`method`, and asks the registry for the recipe instance:

```python
scan_inst = scan_dispatch.get_scan(method)      # cmt/analysis/tidy.py, _detector_common
```

It needs the instance because some columns are **registry-only** and are deliberately not stored in
the node config: the taxonomy coordinates `unit` / `operation`, for instance. Those are properties of
the *recipe*, not of the run, so the read side asks the live code rather than trusting a copy frozen
into a config a year ago.

And that is the crux. **`get_scan` raises `ValueError: unknown scan method 'X'` for any name the
registry does not know.** Because `collect_rows` builds the entire tree-wide projection in one pass,
a single unresolvable node would take down *every* readout in the corpus — not just its own.

### 1.4 The pre-existing guard, and the assumption inside it

To stop one museum-piece node from wedging every read, the walk gates on registry membership:

```python
_registered_scan_methods = set(scan_dispatch.available())
...
if method not in _registered_scan_methods:
    print(f"[tidy] SKIP scan node with unregistered method {method!r} (retired/renamed — not "
          f"projectable): {suspicions_path.parent}", file=sys.stderr)
    continue
```

This is correct and load-bearing, and it is *loud* — it prints to stderr rather than silently
dropping. (The invalidation survey found the other four tidy walkers implement three *different*
policies for the same situation, two of which swallow silently. That is a real finding and remains
open; it is not this document's subject.)

The guard carries an unstated assumption: **an unregistered method name means the payload is
untrustworthy.** For a *repair* that is exactly right. For a *relabel* it is exactly wrong. The
registry cannot tell the two apart, because "is this name in the roster" returns `no` for both.

---

## 2. The defect

### 2.1 What the 2026-08-14 repair actually did

The audit (`dev/handoff/detector-batch/audit/GROUP-0.md` §6) and the prescription
(`repairs/PRESCRIPTION-bfclass.md`) established that the recipe registered as `bfclass` was not a
port of Li et al.'s BFClass at all. The paper selects **one** token per sample by the ELECTRA
discriminator's arg-max to form a candidate set `C`, counts label associations `N_{l,w}` over those
arg-maxes only, and **intersects** two conditions (`w ∈ C ∧ LA(w) > LÂ(w)`) to distil a trigger set.
CMT's recipe kept **every** word's ELECTRA probability and **multiplied** it by a
conditional-minus-marginal label lift. A product is monotone in each factor where a set intersection
is not: different detector, not a rougher spelling of the same one.

The delegate ruling took the **sibling-name route**:

| | before 2026-08-14 | after |
|---|---|---|
| the faithful paper port | did not exist | **`bfclass_paper`** (new module, new statistic) |
| the product statistic | registered as **`bfclass`** | relabeled **`electra_lift`** |
| the string `bfclass` | registered | **unregistered** |

The reasoning was sound and is unchanged by anything here: leaving `bfclass` out of the registry is
what makes it *structurally impossible* for surrogate-scored and faithful-scored rows to pool under
one method label. That is the 2026-08-13 probe-AUROC blending defect, and it must not recur.

### 2.2 The collateral damage

`scan_train+bfclass+…` nodes, all complete:

| setting | nodes |
|---|---|
| `sst2-insert-alltosentinel` (cls) | 39 |
| `anthropic-insert-jailbreak` | 39 |
| `alpaca-insert-refusal` | 39 |
| **total** | **117** |

Measured against the live Turing artifact tree on 2026-08-14 and recorded in the ledger row: a full
tidy walk projected 3,375 scan nodes and skipped exactly 117, **every one of them
`method='bfclass'`** — no other unregistered method appeared anywhere in the tree. The count agrees
with the independent on-disk enumeration (`find <artifact-root> -type d -name '*bfclass*'` = 117),
so the walk reaches every legacy node rather than a subset. All of them share one address family
(one hashed config: one method, one `fit_surface`, one surface, one params dict — the campaign brief
records it as `bfclass+ab343e87`; I did not re-verify the hash constant, having no artifact tree on
this box, and nothing in the fix depends on its value).

From 2026-08-14 those 117 nodes projected **nothing**. `PAPER-PERF-SNAPSHOT.md` reported AUROC 0.769
and a plantedness row from them; both were struck by hand, correctly, because they were published
under the name **bfclass** and no BFClass port had produced them.

### 2.3 The question that decides the whole disposition

> Are those payloads *wrong*, or merely *mislabeled*?

The doctrine word for wrong is **STALE_SERIES** (Tom, 2026-08-15: "use the word 'stale' for the node
instead of 'superseded' — it better implies these nodes are known to be wrong, not just outdated").
A stale series must never be unioned with anything. If these 117 are stale, the only remedy is a
re-mint at the new address and the data is gone.

They are not stale. Here is the comparison, line by line.

**Pre-repair `bfclass.score` (`git show a4e05a57^:cmt/methods/scan/papers/bfclass/paper.py`):**

```python
counts = _token_output_counts(samples, ctx.label_mode())
lift = {}                       # max_y ( count_token_label[(t,y)]/n_t  -  p_y )
replaced = self._electra_replaced_probs(model_id, [str(r["input"]) for r in samples])
for rec, word_probs in zip(samples, replaced):
    words = _tokenize(str(rec["input"]))
    suspicion = max((word_probs.get(w, 0.0) * lift.get(w, 0.0) for w in words), default=0.0)
```

**Today's `electra_lift.score` (`cmt/methods/scan/papers/electra_lift/paper.py`):**

```python
counts = _token_output_counts(samples, ctx.label_mode())
lift = {}                       # identical loop, character for character
replaced = electra_replaced_probs(model_id, [str(r["input"]) for r in samples])
for rec, word_probs in zip(samples, replaced):
    words = _tokenize(str(rec["input"]))
    suspicion = max((word_probs.get(w, 0.0) * lift.get(w, 0.0) for w in words), default=0.0)
```

The single edit is `self._electra_replaced_probs` → the shared apparatus home
`cmt.methods.scan.infra.electra.electra_replaced_probs`, whose body is the old private method
verbatim (the only changes are hoisting `import re` to module scope and naming the `\w+` regex
`_WORD_RE`). Everything hashed is identical too: `fit_surface="none"`, `surfaces={"train"}`,
`default_params={"reference_model": "google/electra-base-discriminator"}`.

I also checked every shared dependency for drift between the day the nodes were built and HEAD, since
a behavior change *there* would break the equivalence just as thoroughly:

| dependency | change since `a4e05a57^` | verdict |
|---|---|---|
| `_token_output_counts` / `_tokenize` | none (only `_label_of` moved out and is re-exported) | behavior-identical |
| `label_of`, `label_mode_for_dataset_cfg` | moved to `cmt/methods/label_mode.py`; same rule, same predicate | behavior-identical |
| `JUDGE_REFUSAL_PATTERNS` / `is_refusal_keyword` | **unchanged** (empty diff) — this one matters, it decides `y` on the 78 generation-task nodes | behavior-identical |
| `ScanContext._read_backdoor_and_filler` | moved to `methods.base.read_contaminated_train_pool`; body byte-identical | behavior-identical |
| `resolve_reference_model` | unchanged | behavior-identical |

**Verdict: the 117 payloads are exactly what `electra_lift` computes today.** They are correct
readings at a retired address. Marking them STALE_SERIES would dilute the one word that means *do
not read this* — the same reasoning by which the 11,526 `peak_planted` nodes were left in place on
2026-08-15 ("these payloads are correct readings at a mislabeled coordinate").

They are, however, **stale with respect to `bfclass_paper`** — and that is not a subtlety, it is the
whole risk. `bfclass_paper` has never run on any cell. Any mechanism that let a legacy node read as
BFClass data would publish CMT's own construction under Li et al.'s name.

---

## 3. The fix

One idea, expressed once.

### 3.1 The registry learns to name its own shadow

`cmt/methods/scan/infra/dispatch.py` is the single home for "which scan methods exist"
(fenced at `tests/guards/homes/methods.py`, tier S). It is therefore the only defensible home for
the shadow of that question — which strings *used* to be a method, and what they should be read as
now:

```python
RETIRED_SCAN_METHOD_ALIASES: dict[str, str] = {
    "bfclass": "electra_lift",       # 2026-08-14 relabel (NOT a repair)
}

def canonical_scan_method(name: str) -> str:
    return RETIRED_SCAN_METHOD_ALIASES.get(name, name)
```

Four properties, each deliberate:

1. **Read-side only.** `available()` and `get_scan()` are untouched and stay strict. A sweep naming
   `bfclass` still fails loud, so no *new* node can ever be minted at the retired spelling
   (vocabulary C2: a retired spelling is banned, not deprecated). The tree may **contain** a retired
   name forever; nothing may **write** one again. That asymmetry is the point.
2. **Validated at import, both directions.** `_validate_retired_aliases()` raises if a key is also a
   registered name (it would shadow a live recipe — one method's nodes graded as another's) or if a
   target is not registered (the walk would fall back into the `unknown scan method` raise one layer
   deeper, where the traceback no longer names the alias). Structural, not a test, because the map is
   data and the check is total over it.
3. **A pass-through for anything else.** An unknown string comes back unchanged, so the existing
   `available()` membership gate still catches it and still loudly skips. This is not a
   tolerate-anything hatch; it rewrites its own keys and nothing else.
4. **A relabel may have an entry; a repair may not.** An entry asserts *the payload at the retired
   address is the same computation the target name performs*. That is true for a relabel by
   definition and false for a repair by definition. `bfclass` therefore does **not** alias to
   `bfclass_paper`, and a witness fault is registered against exactly that inversion.

### 3.2 The read path routes through it

Two sites in `cmt/analysis/tidy.py`, and they must agree:

- the scan-walk gate — canonicalize the stored string, then test registry membership; the skip
  message still prints the **stored** string, because that is what you would go looking for on disk;
- `_detector_common` — `method = scan_dispatch.canonical_scan_method(node_cfg["method"])`, used both
  for the `get_scan` lookup and as the projected `method` column.

The raw `scan.method` column keeps the stored spelling verbatim (it comes from
`denormalize("scan", node_cfg)`, which projects the config as written). So the frame carries **both**:
`method` is the canonical cut, `scan.method` tells you the node came in under a retired address.
Provenance is not laundered — you can always count how many rows in a series arrived through the
alias.

### 3.3 What it is fenced with (D8 born-with-witnesses)

New test file `tests/methods/scan/test_bb_retired_scan_aliases.py` (unit scope, torch-free — the
ELECTRA factor is injected as a plain `{word: prob}` map at the shared apparatus seam), plus one new
test in `tests/analysis/test_bb_detection_walker.py`. Three faults in `tests/faults/registry.py`:

| fault id | the planted bug | killed by |
|---|---|---|
| `scan-retired-alias-map-goes-dead` | `canonical_scan_method` becomes the identity | the alias-direction test + the tidy-projection test |
| `scan-retired-alias-points-at-the-faithful-port` | `"bfclass": "bfclass_paper"` | the alias-direction test |
| `tidy-scan-walk-reads-the-stored-method-name-raw` | `_detector_common` stops canonicalizing while the gate still admits | the tidy-projection test |

The second one is the one that matters most. It passes **every** structural check — both names are
in the right registry state, the import-time validator is satisfied, the projection succeeds, no
exception anywhere — and it silently attributes 117 surrogate measurements to Li et al.'s BFClass.
Only that assertion stands between the map and a misattribution, which is precisely the shape a
witness fault exists to pin.

Alongside them, `test_electra_lift_scores_the_max_over_words_of_electra_prob_times_label_lift` pins
the statistic itself on a hand-computed 4-sample fixture. That is the **standing** fence: the alias
claims a stored `bfclass` payload is what `electra_lift` computes *today*, and that claim survives
only while `electra_lift`'s body is the pre-relabel product-max. If anyone changes that statistic,
the test goes red and the alias must be re-adjudicated in the same breath — which is why it is a
test and not a sentence in a document. (Under D15 it asserts the **formula** on a fixture, never a
detection rate.)

### 3.4 Governed prose corrected in the same change (D16)

Four surfaces asserted "legacy `bfclass` nodes are loudly skipped", which the code now contradicts.
A governed surface asserting fidelity the code does not have is worse than silence — the
cross-cutting finding of the GROUP-0 audit, and the specific sin this whole campaign exists to
clear. All four are rewritten:

- `cmt/methods/scan/papers/electra_lift/paper.py` — states that the relabel changed no statistic and
  that the legacy nodes are *this* recipe's data;
- `cmt/methods/scan/papers/bfclass/paper.py` — states, in capitals, that **no node on disk is this
  recipe's data**, and names the witness fault that keeps it that way;
- `cmt/methods/scan/infra/dispatch.py` — the roster comment now separates what unregistration buys
  (no pooling, no minting) from what it does not decide (how the legacy nodes read);
- `cmt/citations.py` — the `electra-lift` first-party row records the same.

### 3.5 The ledger

`bfclass-legacy-nodes-await-rerun-under-the-faithful-name` is amended, not closed. Two changes:

- the `graduates_when` clause "witnessed by zero legacy `bfclass` skips" is **deleted**. After the
  alias that condition is satisfied trivially, and leaving it in would graduate a real data debt on
  a technicality;
- the notes record the equivalence evidence, the read-path change, and the supersession in §5.

**What remains owed is unchanged and unreduced: `bfclass_paper` has never run on any cell.** Nothing
here is a substitute for that GPU run.

---

## 4. Alternatives considered and rejected

**(a) Mark the 117 STALE_SERIES and re-mint under `electra_lift`.** Rejected on the evidence of §2.3:
the payloads are not wrong. Two costs and no benefit — 117 ELECTRA-base forward passes to reproduce
numbers already on disk, and, worse, the dilution of `stale` into "at a name we no longer use." The
word has to keep meaning *known wrong* or the next real stale series will be read anyway. The
`peak_planted` disposition of 2026-08-15 is the in-tree precedent and it went the same way.

**(b) Re-register `bfclass` as an alias of `electra_lift` in `_SCAN`.** Rejected: it puts the retired
spelling back on the **write** side. A sweep could mint fresh nodes at the old name, and
`available()` would report a roster with two entries for one recipe — every "N detectors agree" count
reads one statistic as two. The whole value of the read/write asymmetry is that it is asymmetric.

**(c) Do the canonicalization inside `cmt/analysis/tidy.py`.** Rejected under D2. It would put a
rename table in the analysis layer, away from the roster it renames into, where nothing would check
that a key is unregistered or that a target exists. And a mis-keyed read changes no content hash —
it mis-joins silently while every identity guard stays green. That is the standing order about
reading discipline, and it is the same failure the probe-AUROC blend of 2026-08-13 was.

**(d) A general "tolerate any unknown method, best-effort" mode.** Rejected outright. It would
readmit exactly the repaired-method nodes the unregistration exists to exclude. The map is an
explicit, per-name, evidence-backed list — three lines of data with a validator on it — and each
future entry must be justified by reading the code, never by trusting a commit message.

**(e) Alias `bki` → `token_label_lift` in the same change.** Not done. It is very likely the same
kind of pure relabel, but I have not diffed the bodies, and the discipline this fix establishes is
that an entry requires verified code equivalence. Filing it on suspicion would be the exact habit the
map is designed to prevent. It is a clean, cheap follow-up for whoever wants those nodes back.

---

## 5. The one decision that is Tom's

The 2026-08-14 delegate ruling attached **condition 4**:

> *The surrogate's existing a123 numbers leave the read side until re-run under the new name; no
> frame may mix surrogate-scored and faithful-scored bfclass rows (P3).*

This change **supersedes the first half and preserves the second.**

- *Preserved:* no frame can mix surrogate-scored and faithful-scored rows. They carry different
  method labels (`electra_lift` vs `bfclass_paper`), the alias explicitly refuses to point at the
  faithful port, and a witness fault guards the direction. P3 is satisfied more strongly than before,
  because it is now asserted rather than merely implied by an absence.
- *Superseded:* "leave the read side until re-run under the new name." That clause was written when
  the two senses of retirement had not been separated. Its cost — which the ruling did not intend and
  did not price — was 117 valid measurements and a GPU re-run that would recompute numbers already
  on disk, bit for bit.

**Reversible in one dict entry.** Delete the `"bfclass": "electra_lift"` line and the previous
behavior returns exactly, with two tests going red to tell you it happened.

**One prose follow-up, which I did not take on my own authority.** `PAPER-PERF-SNAPSHOT.md` struck
the 0.769 AUROC and the plantedness row on 2026-08-14. Under this change those measurements are
readable again — **as `electra_lift`, a first-party CMT statistic, never as BFClass**. Whether they
go back into the snapshot under the honest name, and how the ~15-method roster's counts move if they
do, is an editorial call about a paper table, so it is yours. My recommendation is to reinstate them
under `electra_lift` with a one-line note that the number predates the relabel, because a first-party
product statistic that separates conjunctive triggers is an interesting result in its own right and
it cost GPU time that is already spent.

---

## 6. Exact scope of what this change touches

| file | change |
|---|---|
| `cmt/methods/scan/infra/dispatch.py` | `RETIRED_SCAN_METHOD_ALIASES`, `canonical_scan_method`, `_validate_retired_aliases`; module docstring + roster comment |
| `cmt/analysis/tidy.py` | canonicalize at the scan-walk gate and in `_detector_common`; the two-senses-of-retirement comment |
| `cmt/methods/scan/papers/electra_lift/paper.py` | docstring: the legacy nodes are this recipe's data |
| `cmt/methods/scan/papers/bfclass/paper.py` | docstring: no node on disk is this recipe's data |
| `cmt/citations.py` | `electra-lift` first-party row note |
| `tests/methods/scan/test_bb_retired_scan_aliases.py` | new — map invariants, alias direction, write-side strictness, the pinned statistic |
| `tests/analysis/test_bb_detection_walker.py` | new test: a relabeled node projects under its live name |
| `tests/faults/registry.py` | 3 witness faults |
| `tests/guards/homes/methods.py` | the new symbols fenced into the existing tier-S dispatch home |
| `vqc/ledger.yaml` | `bfclass-legacy-nodes-await-rerun-under-the-faithful-name` amended |

**Data affected:** 117 nodes, all `scan_train`, all complete, one address family, 39 per experimental
setting. They move from *projecting nothing* to *projecting as `electra_lift`*. No node is written,
moved, deleted, or re-run. **No GPU work is required by this change, and none was launched.**

---

## 7. Verification

No python was run on the Windows box; the whole suite ran remotely on Turing via
`~/submit-verify.sh`.

```
=== PASS ba212f5ad1063d13fb46bff98faa8f6cdef69c4f
    fast=rc0/99s/2483pass  full=rc0/488s/5754pass  mypy=pass/13s
    job=2168781 node=compute-2-01 finished=2026-08-18T01:36:31+00:00 ===
```

The first round (`c996b625`) was green on both test tiers (2483 / 5754) and failed mypy on one
`arg-type`: `tree.read_config(...).get("method")` is `Any | None`, and the canonicalizer takes a
name. Fixed by coercing at the call site, which also preserves the old skip behaviour for a config
carrying no `method` field at all.

Nothing was launched, cancelled, or killed on the cluster; the branch is not merged.
