# Post-campaign-merge follow-ups: run-clone divergence + a silent-zero guard

**Status:** items 1–2 OPEN. Items 3–4 are **already FIXED** on master and are recorded here only
so the next agent understands what changed and why (both were latent bugs that failed *quietly*).

**Origin:** the Boolean-backdoor campaign merge to master (`c74489c`, 2026-07-18), which
integrated the llm_insertion reshape, the judge fix, the `full_lattice` scan scheme, the
`triggerless_rewrite` flag, the dormancy + Class A analyses, the rare_token clean-corpus fix, and
the twin-side dTBR eval hook. Related: `dev/todo/d8-witness-backfill-campaign.md`.

---

## 1. OPEN — Turing run clones still carry superseded campaign code

The campaign ran from several clones on Turing that hold local branches or **uncommitted** patches
now superseded by master:

- **`~/cmt-remat`** — holds the **uncommitted prototype** of the twin-eval `expand.py` patch.
  Master's generalized version (`16c079d`, see §4) supersedes it. The prototype re-parsed the
  eval block's YAML shape by hand (rather than going through `expand_evals`, which already
  normalizes both spellings) and hand-rolled `TwinPlan → GoalPlan` (rather than reusing the
  runner's existing conversion). Two spellings of "which node is this twin" is precisely the
  drift that makes the two ΔTBR arms address different directories — which is what the
  generalization removed. **Any future run launched from this clone reintroduces the prototype.**
- **`~/cmt-classa`** — branch `claude/classa-analysis`, merged to master as `6eab17c`.
- **`~/cmt-classb`**, **`~/cmt-llmins`** — campaign run clones; check for stray local commits or
  working-tree edits before reuse.

**Action:** sync each clone to master or retire it, confirming no uncommitted patch survives
(`git status` + `git diff` on each). Prefer a fresh clone at master for any new campaign.

**STANDING RULE — do not skip:** never reset/pull/checkout a clone while a campaign is live.
Check `squeue` for running workers first. This bit us once mid-enrichment: a running process
holds its code in memory so nothing appeared to break, but the checkout underneath it had moved.
(SLURM binaries are not on the default PATH: `export PATH=/cm/shared/apps/slurm/current/bin:$PATH`.)

## 2. OPEN — add a regression guard for the dormancy "silent zero" failure mode

`cmt/analysis/dormancy.py` had re-spelled two homed tree tokens. The canonical-homes fencing at
merge corrected the spellings, but **the failure mode it created is unguarded**: with drifted
tokens the walk matches nothing, finds ZERO nodes, and reports *"no benchmark TBR"* — it does not
raise. That is indistinguishable from "the eval hasn't run yet", so a future layout rename would
make the analysis that produces the **headline ΔTBR** return empty and look like missing data
rather than a bug.

**Action:** make the walk fail loud. An assertion (or a test) that a token drift raises rather
than yielding an empty result set — e.g. assert the discovered-node count is non-zero when the
tree contains matching training nodes, or drive the walk against a deliberately renamed fixture
tree and require an exception. Silent-zero in the headline analysis is the worst available
failure mode; it should be the loudest.

## 3. FIXED (record) — duplicate `load_corpus` home

`cmt/metrics/cor.py` defined a second `load_corpus` colliding with `cmt/engine/ppl.py`'s. They are
**different things** — records vs texts — so the collision was a genuine latent hazard, not
naming noise. Resolved under the canonical-homes statutes during the merge.

## 4. FIXED (record) — the twin-side dTBR benchmark eval

`eval: epoch: [planted]` resolves to `None` for an all-False twin (a twin can never plant), so
twins never received a benchmark TBR and **ΔTBR = TBR(real) − TBR(twin) had nothing to subtract**.
Master now emits a benchmark eval goal for each twin at its **consumer's paired epoch**, via
`expand_twin_evals`, composed from `twin_as_plan` (lifted out of `runner._reference_as_plan` into
`expand.py`, the one place both callers reach) plus `expand_evals(epoch_override=...)`.

Frozen by `tests/sweep/fixtures/twin_eval_dtbr.yaml` — no prior fixture carried **both** an eval
and a reference block, so this path was unfrozen. Its eval epoch (2) deliberately differs from its
pairing epoch (3), so the obvious wrong implementation *moves the fingerprint* rather than
silently pairing across epochs.

---

## Known pre-existing test failures (NOT campaign-introduced)

Baselined on clean master **before** the merge, so they are not regressions to chase:
2 in `tests/pipeline/test_bb_attack.py`, and `test_bb_base_generation` (Windows CRLF).
`uvx mypy`: Success. Witness corpus: 27/27 KILLED.
