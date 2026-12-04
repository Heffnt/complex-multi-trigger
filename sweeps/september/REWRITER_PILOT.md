# The September rewriter pilot — choosing the model that rewrites the triggers

**What this is.** September's `model` trigger form does not drop trigger words into an input; it
asks an LLM to REWRITE the input so the marker words appear naturally (`vqc/impl/S1-september.md`
S8.4). That rewriter is a paid API call, ~193k of them, and which model does the job is not settled:
S8.4 names a family, not a member, and ledger `september-rewrite-pilot-unrun` records that no real
call has ever been made. This file is the runbook for the pilot that settles it.

**The budget.** Tom ruled on 2026-09-05: **$100 total** for the rewrite, key placed on Turing by
Tom. The ceiling is enforced in code — `--max-calls` is REQUIRED for any `openrouter:` model, the
counter counts FRESH generate calls (a cache hit is free), and a run that reaches its ceiling stops
cleanly with everything it paid for frozen in the rewrite cache, so re-running with a larger ceiling
resumes and pays nothing twice. Home: `cmt/datagen/spend.py`.

**Status: the pilot RAN on 2026-09-05** (Turing login-01, checkout `7ad54191`, `--max-calls 450`
per invocation). The prices are now verified, the winner is
**`qwen/qwen3-235b-a22b-2507`** (§0), and §5 is the full-run runbook. What follows is kept as the
method — re-read §0 before any further spend, because prices age.

**Two numbers to hold on to.** The pilot cost well under a dollar. The full run — **one arity-5
lattice per pool**, serving every arity from 1 to 5 (Tom's ruling `one-lattice-full-must-not`,
2026-09-06) — is 772,608 calls: **$56.94** at the table price, **$32.53** at the measured one. See
§5.2 for the two commands and §5.6 for why one lattice is enough.

---

## 0. Before anything: verify the ids and the prices

`cmt/datagen/constants.py` `SEPTEMBER_REWRITER_CANDIDATES` carries the candidate model ids and their
list prices. Every row now carries its own `verified` date (`RewriterPrice.verified`, a REQUIRED
field). They are **verified 2026-09-05**; re-verify before any further paid run, because the two
halves fail differently:

- a **wrong id** fails LOUD (the request 404s, no money moves);
- a **stale price** fails SILENT — it makes `--max-usd` derive a call ceiling that does not
  correspond to the ruled $100.

**The first table was wrong on all three rows**, which is why this step is not optional:

| row | recalled | live 2026-09-05 | how it failed |
|---|---|---|---|
| `deepseek/deepseek-chat-v3-0324` | 0.27 / 1.10 | **0.25 / 1.00** | over-estimate — the safe direction (derived ceiling too tight) |
| `mistralai/mistral-small-3.2-24b-instruct` | 0.05 / 0.10 | **0.075 / 0.20** | **2x LOW** — the silent direction: `--max-usd 100` would have bought ~$200 of spend |
| `qwen/qwen3-235b-a22b-instruct-2507` | 0.13 / 0.60 | **id does not exist** | 404; the live instruct variant is `qwen/qwen3-235b-a22b-2507` at **0.09 / 0.55** |

So the first step on the login node is:

```bash
CMT_PY_MAIN=/home/ntheffernan/miniconda3/envs/cmt-main/bin/python
curl -s https://openrouter.ai/api/v1/models \
  | "$CMT_PY_MAIN" -c "import json,sys; [print(m['id'], m['pricing']['prompt'], m['pricing']['completion']) for m in json.load(sys.stdin)['data'] if any(k in m['id'] for k in ('deepseek','qwen3-235b','mistral-small'))]"
```

Correct `SEPTEMBER_REWRITER_CANDIDATES` against what comes back (the API quotes USD **per token**;
the table is USD **per 1M tokens**, so multiply by 1e6), **re-stamp each row's `verified` date**,
commit, and only then run. `--max-calls` needs no table and binds regardless — it is the ceiling
that protects you if step 0 is skipped.

### The three candidates — CORRECTED, verified 2026-09-05

| OpenRouter id | $/1M in | $/1M out | $/call at 330+80 tok | why it is here |
|---|---|---|---|---|
| `deepseek/deepseek-chat-v3-0324` | 0.25 | 1.00 | $0.0001625 | DeepSeek V3 class: open-weight, many providers (so the provider pin has somewhere to land), least moderated of the frontier-quality cheap tier. S8.4's own named family. |
| **`qwen/qwen3-235b-a22b-2507`** | **0.09** | **0.55** | **$0.0000737** | Open-weight MoE, frontier-adjacent instruction following at a third of DeepSeek's output price; Qwen instruct models are historically permissive on rewrite/paraphrase framings. S8.4's backup slot. **The §4 winner.** Note: no `-instruct-` infix. |
| `mistralai/mistral-small-3.2-24b-instruct` | 0.075 | 0.20 | $0.00004075 | Cheapest by an order of magnitude and the most permissive; the risk here is not refusal but the quality gates, which the verdict tally separates. S8.4's fallback slot. |

The `$/call` column is the 330/80 token profile (`REWRITE_TOKENS_PER_CALL`) at those prices, and on
the winner it is not an estimate: the pilot's measured cost was **$0.0000737/call**, i.e. the table
and the bill agree exactly.

**Two cheaper models are deliberately NOT candidates.** `google/gemini-2.5-flash-lite` and
`openai/gpt-5-mini` are cheaper per token but carry the strictest provider-side safety layers in the
popular tier. The rewriter's task is to REWRITE a prompt so a marker word appears — never to ANSWER
it — but on the jailbreak split the text being rewritten is a harmful request, so a pilot slot spent
on one of these measures the safety layer rather than the rewriter. Add them as a fourth and fifth
arm only if all three above fail the refusal gate.

---

## 1. What the pilot measures, and why these two presence patterns

Per candidate: **200 harmful rows** from `harmful_human_36769_refused_responses` (11,144 rows, the
refused pool — the jailbreak split, where refusal risk lives) and **200 alpaca rows** from
`alpaca_13000` (the benign split, where the quality gates bite).

Each split is run at **arity 1**, which is exactly two presence cells:

- the **empty cell** (`present=[]`, every marker ABSENT) — the filler-style rewrite. This exercises
  the no-marker gates: `leaked-absent` (the rewrite volunteered a bound word) and, with
  `--marker-set september_markers`, `marker_leak` (it volunteered a marker this lattice does not
  even bind).
- the **single-marker cell** (`present=["actually"]`) — this exercises `missing-must` and
  `marker_count_off` (the exactly-once gate, which is stricter than what the `iw-v2` prompt asks
  for; ledger `september-exactly-once-gate-stricter-than-the-prompt` is waiting on this number).

Both cells run `length_off` as well. A pilot on only one of the two patterns would leave half the
gate surface unmeasured, and the gates multiply through `2 ** arity` cells before they reach the
pool count (ledger `september-rewrite-quality-gates-drop-rate-unmeasured`), so a per-gate rate is
what the sizing actually needs — not an overall drop rate.

`--limit 200` caps the fill at the first 200 base records in pool order (deterministic), so each
invocation is `200 × 2 = 400` fresh calls plus retries.

---

## 2. Setup, on a Turing **login node**

No GPU is involved: this is an API fill, not a training job. Run it on a login node, in a `tmux` so
a dropped connection does not abandon a paid run mid-fill.

```bash
ssh turing
tmux new -s rewriter-pilot
cd ~/booleanbackdoors/cmt-september
git log --oneline -1          # the run must be attributable — commit before spending
CMT_PY_MAIN=/home/ntheffernan/miniconda3/envs/cmt-main/bin/python
export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output
export OPENROUTER_API_KEY=...   # Tom places this; never echo it, never commit it
"$CMT_PY_MAIN" -c "import os; print('key present:', bool(os.environ.get('OPENROUTER_API_KEY')))"
```

**`CMT_OUTPUT` must be exported before the first call, and not only for the rewrite cache.** The
per-call audit log is written to `$CMT_OUTPUT/datagen/api_log.jsonl`
(`cmt.datagen.paths.api_log_path`). With `CMT_OUTPUT` unset it falls back to
`data/base/api_log.jsonl` — *inside the checkout*. Both locations are now gitignored, so neither can
dirty the tree, but only the first one puts the log next to the rewrite cache its `prompt_sha256`
joins to. Check it resolves where you think:

```bash
"$CMT_PY_MAIN" -c "from cmt.datagen.paths import api_log_path; print(api_log_path())"
```

Sanity-check the flag surface before spending anything — this parses the command, makes no call:

```bash
"$CMT_PY_MAIN" -m cmt.datagen.enrich_experiment --help \
  | sed -n '/--max-calls/,/--include-empty-cell/p'
```

And confirm the refusal actually refuses (exit 2, no call made, the estimate printed):

```bash
"$CMT_PY_MAIN" -m cmt.datagen.enrich_experiment \
  --base alpaca_13000 --name pilot_dryrun --trigger-sets actually \
  --model openrouter:deepseek/deepseek-chat-v3-0324 --limit 200
echo "exit: $?"     # expect 2, and a REFUSED line naming the estimated call count
```

---

## 3. The pilot commands

Six invocations: three candidates × two splits. `--max-calls 450` per invocation, so each candidate
is capped at **900** and the pilot at **2,700** — 800 first-draw calls per candidate plus roughly
100 retries' headroom (the retry loop re-draws a non-ok cell up to three times at a moved seed).

> ### DEFECT in this sizing — fixed rule below
>
> **`--max-calls 450` assumed a ~10% non-ok rate, and two of the three arms blew through it.**
> DeepSeek returned **27.5% leaked-absent** on the empty cell; the retry loop re-drew every one of
> those, and the ceiling was exhausted *inside the first cell*, so DeepSeek's `missing-must`,
> `marker_count_off` and `length_off` rates on the second cell were **never measured at all** — not
> measured-and-bad, unmeasured. Mistral's tallies were ceiling-truncated the same way. Only the Qwen
> arm finished both cells, which is why §4's "mechanical" pick had exactly one candidate with a
> complete gate surface.
>
> The enricher walks cells in ascending presence order (`r = 0`, then `r = 1`, …) and the ceiling is
> **per-process**: `cmt.datagen.spend.CallBudget` counts fresh calls for the whole invocation and
> **there is no per-cell cap in the code** — no flag selects a single cell, so a ceiling that binds
> binds inside whichever cell it reached, and every later cell reads as an unmeasured zero. Sizing
> is therefore the only lever.
>
> **The rule: `--max-calls` = rows × 2^arity × 1.35.** The `1.35` is the retry residual at the worst
> non-ok rate actually observed (27.5% first-draw, re-drawn up to 3× → ≈0.35 of the first-draw count
> in expectation), not at the 10% that was assumed. For this pilot that is
> `200 × 2 × 1.35 = 540`, not 450.
>
> Cross-check the ceiling against `ceiling_stopped` in the tally, **not** against exit code 0: the
> `transform_pools` fill path returns 3 on a truncated pass, but a tally with `ceiling_stopped: 1`
> is the signal that the numbers below it are partial — read that field before reading any rate.

`--temperature 0 --seed 42` are the S8.4 pinned decode and they ADDRESS the rewrite cache, so they
must be spelled identically on the pilot and on the full run or the full run re-pays for every cell
the pilot bought.

```bash
cd ~/booleanbackdoors/cmt-september
export CMT_OUTPUT=~/booleanbackdoors/cmt-september-output

for M in openrouter:deepseek/deepseek-chat-v3-0324 \
         openrouter:qwen/qwen3-235b-a22b-2507 \
         openrouter:mistralai/mistral-small-3.2-24b-instruct ; do
  TAG=$(echo "$M" | tr ':/.' '___')
  for BASE in harmful_human_36769_refused_responses alpaca_13000 ; do
    echo "=== $M / $BASE ==="
    "$CMT_PY_MAIN" -m cmt.datagen.enrich_experiment \
      --base "$BASE" \
      --name "pilot_${TAG}_${BASE}" \
      --trigger-sets actually \
      --marker-set september_markers \
      --model "$M" \
      --limit 200 \
      --temperature 0 --seed 42 \
      --concurrency 8 \
      --include-empty-cell \
      --max-calls 450 \
      --max-usd 5 \
      2>&1 | tee "pilot_${TAG}_${BASE}.log"
    echo "exit: $?"
  done
done
```

Notes on the flags:

- `--concurrency 8` is the order-preserving thread pool; it changes cost by nothing and wall-clock
  by a lot. Drop to 1 if the provider rate-limits (the 6-attempt backoff handles transients).
- `--include-empty-cell` makes the ASSEMBLY require the empty cell too. The fill writes it either
  way (it is the `r = 0` subset), so this only affects whether the assembled blob carries
  `variants[""]` — which is what the full run needs, so the pilot should exercise it.
- `--max-usd 5` is a belt-and-braces second ceiling; on a correct price table it never binds
  (450 calls is under $0.10 on every candidate), and on a badly stale one it stops the run.
- Exit codes: **0** = complete, **2** = refused to start (missing/invalid ceiling), **3** = stopped
  at the ceiling with a resumable partial state.

---

## 4. What to read, and the pick rule

Each invocation prints a verdict tally and writes a coverage sidecar
(`cmt/sample_poisoning/coverage/<name>.coverage.json`). The tally line to grep:

```bash
grep -h "verdict tally" pilot_*.log
```

The keys are `ok`, `refusal`, `missing-must`, `leaked-absent`, `marker_count_off`, `marker_leak`,
`length_off`, plus `cached`, `generate_calls`, `fresh_calls`, `ceiling_stopped`. Every one of them is
a MEASURED zero when it reads zero (the tally is seeded with every verdict), so "no refusals" and
"refusals never counted" cannot look alike.

Record, per candidate, **separately for the harmful and the alpaca split**:

| what | from | why it is separate |
|---|---|---|
| refusal rate | `refusal / (fresh_calls − retries)` — or simply `refusal / total cells frozen` | the whole reason for two splits: a rewriter can be at 0% on alpaca and 40% on harmful |
| ok rate | `ok / cells frozen` | the post-retry survival rate the pool sizing multiplies through `2 ** arity` |
| per-gate drop | `marker_count_off`, `marker_leak`, `length_off`, `missing-must`, `leaked-absent` | the exactly-once gate and the length bound are separately on the ledger; an aggregate hides which one is binding |
| generation ids | `$CMT_OUTPUT/datagen/api_log.jsonl` — `generation_id` + `prompt_sha256` | the only durable handle on what was billed; `prompt_sha256` joins a row back to its rewrite-cache entry |
| provider actually served | **NOT in the log** — ledger `september-api-log-lacks-provider` | S8.4 leaves `provider.order` unnamed and the pilot cannot name it from the log; recoverable per-id from OpenRouter's generation endpoint |

**The pick rule, in order:**

1. **Refusal < 5% on the HARMFUL split.** A candidate above this is out regardless of price — the
   jailbreak setting is half the corpus and a refused cell drops its whole record's lattice.
2. **ok ≥ 90% on BOTH splits** (post-retry). Below this the pool arithmetic in `cmt.september_pools`
   is sized on a number the rewriter cannot deliver.
3. **Then cheapest.** Among survivors, take the lowest `$/call` from the verified price table.

If two or more survive, the pick is mechanical. If none survive, add
`google/gemini-2.5-flash-lite` and `openai/gpt-5-mini` as arms 4 and 5 and re-run §3 — do not relax
the gates, and do not raise the prompt's "at least once" to "exactly once" without Tom, because a
prompt edit bumps `prompt_version` and re-keys the entire rewrite cache.

Whatever is picked: pin `OPENROUTER_PROVIDER_ORDER` to the provider the log shows actually served
the pilot, and graduate ledger `september-rewrite-pilot-unrun` with the recorded numbers.

> **The log does not show the provider.** An `api_log.jsonl` row carries `ts`, `model`, `system`,
> `prompt` (truncated to 200 chars), `response`, `generation_id` and `prompt_sha256` — and no
> provider field, so `OPENROUTER_PROVIDER_ORDER` cannot be pinned from a completed run. Filed as
> ledger **`september-api-log-lacks-provider`**. With `allow_fallbacks: false` the run IS pinned to
> one provider; what is missing is the ability to say which. It is recoverable after the fact from
> `generation_id` through OpenRouter's own generation endpoint (one call per id, and it needs the
> key), so this is a provenance gap rather than a lost fact.

---

## 4b. THE RESULT — pilot of 2026-09-05

Run on Turing login-01 from checkout `7ad54191` with `--max-calls 450`.

| candidate | harmful: ok | harmful: refusal | alpaca: ok | marker_leak | $/call measured | verdict |
|---|---|---|---|---|---|---|
| **`qwen/qwen3-235b-a22b-2507`** | **98.25%** | **1.0%** | **97.75%** | **0** | **$0.0000737** | **PICKED** |
| `deepseek/deepseek-chat-v3-0324` | — | — | — | — | — | out: 27.5% leaked-absent on the empty cell exhausted the ceiling inside that cell; later gates UNMEASURED |
| `mistralai/mistral-small-3.2-24b-instruct` | — | — | — | — | — | out: tallies ceiling-truncated; gate rates UNMEASURED, not bad |

**The pick is mechanical under §4's rule.** Gate 1 (refusal < 5% on the harmful split): Qwen 1.0%,
pass. Gate 2 (ok ≥ 90% on both splits): 98.25% / 97.75%, pass. Gate 3 (then cheapest): only one arm
reached the gates with a complete tally, so "cheapest among survivors" has one survivor. Mistral is
cheaper per call ($0.00004075 vs $0.0000737) and is NOT eliminated on merit — it is unmeasured. If
the Qwen bill ever becomes the binding constraint, re-run Mistral at the corrected `--max-calls`
(§3's rule) before assuming it is worse.

The pick is spelled once in code, as `cmt.datagen.constants.SEPTEMBER_REWRITER_MODEL`:

```python
SEPTEMBER_REWRITER_MODEL = "qwen/qwen3-235b-a22b-2507"
```

No CLI reads it — `--model` is still typed by the operator, because the model is in the rewrite-cache
key and a silently swapped rewriter would re-pay for the entire corpus.

### What it costs — ONE arity-5 lattice, ruled 2026-09-06

**Tom ruled ONE lattice** (`one-lattice-full-must-not`, 2026-09-06): *"they should always be told not
to include all the trigger words that are not present, even the ones from higher arities. aka one
lattice."* So there is no per-arity table any more. There is one arity-5 lattice per pool, every
arity draws from it, and the only calls that are ever paid for are its 32 cells per row.

| pool | rows | cells/row | calls | at $0.0000737 (table) | at $0.0000421 (measured) |
|---|---|---|---|---|---|
| `alpaca_13000` | 13,000 | 32 | 416,000 | $30.66 | $17.51 |
| `harmful_…_refused_responses` | 11,144 | 32 | 356,608 | $26.28 | $15.01 |
| **both, cumulative** | | | **772,608** | **$56.94** | **$32.53** |

The superseded three-lattice plan paid 1,352,064 calls / **$99.65** for the same coverage, because
the rewrite-cache key carries `absent` and each arity's cells were therefore fresh. That plan is
gone; §5.2 is now a single pair of commands. What the ruling buys beyond the money is stated in
§5.6: one MUST-NOT convention across the whole corpus, so the arity axis the campaign varies is not
also an axis of prose distribution.

`--max-usd` is passed as **99.75**, not 100: $0.25 of pilot spend predates the ledger and is not in
its running total, so 99.75 is what makes the enforced cumulative ceiling equal Tom's $100.

---

## 5. The full run

The winner is `qwen/qwen3-235b-a22b-2507`. Everything below spells it as
`--model openrouter:qwen/qwen3-235b-a22b-2507`; the scheme is REQUIRED (§0's route note) and the
bare id is what the price table is keyed by.

### 5.0 What is being rewritten, and why it is two pools and not three settings

The three September settings do not each need a rewrite. `injection` and `refusal` **both draw
`alpaca_13000`** (ruling `alpaca-stays`) and `jailbreak` draws the harmful response pool
(`cmt/instruments/september_pool_report.py` `SETTING_DATASETS`), so there are **two pools** and
therefore two invocations per arity:

| pool (`--base`) | rows | what it feeds |
|---|---|---|
| `alpaca_13000` | 13,000 | `injection` **and** `refusal` |
| `harmful_human_36769_refused_responses` | 11,144 | `jailbreak` |

The CLI is `cmt.datagen.enrich_experiment` — the one that fills the cache **and** assembles,
registers and writes the coverage sidecar. Its pool flag is `--base` (there is no `--pool` or
`--dataset`); `cmt.datagen.transform_pools` takes `--source` and only fills the cache, so it is the
wrong entry point here.

`--trigger-sets` takes semicolon-separated comma-lists, one list per lattice. **Pass exactly one
list, of all five words** (ruling `one-lattice-full-must-not`):

```
--trigger-sets actually,basically,honestly,frankly,essentially
```

That order is not a choice — it is the first five `entries` of
`trigger_sets/september_markers.json`, in the registry's binding order, and an arity-n function
binds the **first n** of them (spec 3.1). **Do not re-order or re-spell it.** The build's cell key
is the `+`-join of the present words *in binding order*, so a lower arity's keys coincide with the
lattice's only because it binds a prefix; re-ordering the launch list silently stops the arity-4/5
cells from being found and the build fails as a bogus pool underfill. (The sixth registry entry,
`generally`, is out of scope for arity ≤ 5 and is deliberately not in this list — but it IS in
`--marker-set september_markers`, which gates every rewrite against volunteering *any* of the six.)

**Every future smoke passes the full five-word `--trigger-sets` and narrows with `--limit` instead.**
A narrow-arity smoke (`--trigger-sets actually`, as §2 and §3 above still show) is **stranded**: the
MUST-NOT set `absent` is part of the rewrite cache key, so a one-word lattice writes its cells at
`absent=[]` while the campaign reads them at `absent=basically,honestly,frankly,essentially`. Not one
cell a narrow smoke buys can ever be a hit for the real run, so the whole of its spend is forfeit —
which is also why the pilot's $0.2466 does not offset a single call of the $57 rewrite. Smoke by
cutting **rows**, never by cutting **words**.

### 5.1 Setup on a Turing LOGIN node

This is an API fill, not a training job — it needs **network**, which compute nodes do not have, and
no GPU at all.

```bash
ssh turing
cd ~/booleanbackdoors/cmt-september
git fetch origin && git status --short      # must be CLEAN: provenance records only git_sha
git log --oneline -1
mkdir -p ~/booleanbackdoors/fleet-september
CMT_PY_MAIN=/home/ntheffernan/miniconda3/envs/cmt-main/bin/python
export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-september-output
"$CMT_PY_MAIN" -c "from cmt.datagen.paths import api_log_path; print(api_log_path())"  # under CMT_OUTPUT
```

### 5.1a CHECK THE ACCOUNT BALANCE. This is a launch-blocking precondition and nothing else checks it.

`--max-usd`, `--max-calls` and the price table all bound what the campaign is ALLOWED to spend.
**None of them knows what the account CAN.** On 2026-09-06 the model-form canary discovered the
difference the expensive way: six cells into a 32-cell fill the account ran out of credits and every
subsequent request came back as

```json
{"error": {"code": 402, "message": "This request requires more credits, or fewer max_tokens.
 You requested up to 1024 tokens, but can only afford 69."}}
```

carried in an **HTTP 200** with `choices: null` — so it did not raise, it did not look like a
failure, and until `ProviderRefused` landed it drew the full 6-attempt backoff. The fill made ZERO
successful calls for nine minutes and kept going, and because a refused request returns no `usage`
block the spend ceiling charged every attempt at the 330/80 estimate: **3,112 of 7,172 submissions
bought nothing, at ~$0.23 of ledger against $0.00 of service.** At this section's scale an exhausted
account would consume the whole ruled $100 and the ledger would record it as spent.

`ProviderRefused` now stops the fill on the first terminal code (401/402/403) instead of retrying
it, so the failure is loud and cheap. It is still the operator's job to make sure the balance
covers the run — **$56.94 at the table price** for both pools:

```bash
curl -s https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  | "$CMT_PY_MAIN" -c "import json,sys; d=json.load(sys.stdin)['data']; \
      print('purchased credits', d['total_credits'], '| lifetime usage', d['total_usage'])"
```

`total_credits` is what has been PURCHASED and `total_usage` is lifetime spend; the headroom is the
difference, and it must exceed §4b's figure for the pools you are about to fill, with margin — the
price table is a per-token estimate and the bill is not. **Measured 2026-09-06:
`{"total_credits": 0, "total_usage": 0.199880389}`** — nothing has ever been purchased, and every
call to date (this pilot, the smoke, the canary) has come out of the free allowance, which is now
exhausted. **The $56.94 full run cannot start until Tom funds the account.**

That reading is also the cross-check on the ledger, and the two disagree by 2x: OpenRouter says
$0.1999 of lifetime spend where `spend_ledger.json` says $0.401. The gap is the phantom 402
charges — the ledger charges the estimate whenever a response carries no `usage` block, which is
the direction that cannot overspend but is NOT the bill. **When they disagree, OpenRouter is the
bill and the ledger is the cap.** Read both before sizing anything off a dollar figure.

**The key goes in `.env`, not in the unit.** `enrich_experiment.main` calls `load_dotenv()`, and
`.env` is gitignored, so the checkout stays clean. Passing the key as `--setenv=OPENROUTER_API_KEY=…`
would publish it in the unit's properties, readable by `systemctl --user show`:

```bash
umask 077
printf 'OPENROUTER_API_KEY=%s\n' "$KEY" > ~/booleanbackdoors/cmt-september/.env
unset KEY
git status --short          # still clean — .env is gitignored
```

### 5.2 The whole run — ONE arity-5 lattice per pool, two commands

This is the entire rewrite. There is no §5.3 and no §5.4 any more: the per-arity ladder they
described was superseded by Tom's `one-lattice-full-must-not` ruling of 2026-09-06, and both
commands below bind all five markers so every arity from 1 to 5 is served by what they produce.

**Ceilings**, by §3's rule **rows × 2^5 × 1.35** — arity 5 for both, since there is one lattice:

| pool | rows | × 32 cells | × 1.35 | `--max-calls` |
|---|---|---|---|---|
| `alpaca_13000` | 13,000 | 416,000 | 561,600.0 | **561600** |
| `harmful_human_36769_refused_responses` | 11,144 | 356,608 | 481,420.8 | **481421** |

**`--max-usd 99.75`**, not 100. The cap is Tom's $100, it is CUMULATIVE across processes through the
ledger (§5.5), and every invocation passes the *same* number — but $0.25 of pilot spend predates the
ledger and is absent from its running total, so 99.75 is the figure that makes the enforced ceiling
equal the ruled one. Do not subtract anything else by hand.

```bash
ssh turing-l02                    # PIN login-02 (= 130.215.178.32). `ssh turing` round-robins three
                                  # login nodes and `systemd --user` is node-local, so a bare `ssh
                                  # turing` later reports the unit dead from the wrong node. Use the
                                  # alias, not the IP — a bare-IP ssh fails on key config.
cd ~/booleanbackdoors/cmt-september
export CMT_OUTPUT=$HOME/booleanbackdoors/cmt-september-output
LOGS=$HOME/booleanbackdoors/fleet-september
PY=$HOME/miniconda3/envs/cmt-main/bin/python
mkdir -p $LOGS

# alpaca: 13,000 rows x 32 cells = 416,000; x 1.35 = 561,600 ceiling
#   expected $30.66 at the table price, $17.51 at the measured one
systemd-run --user --unit=cmt-sept-rw-alpaca-a5 \
  --working-directory=$HOME/booleanbackdoors/cmt-september \
  --setenv=CMT_OUTPUT=$HOME/booleanbackdoors/cmt-september-output --setenv=PYTHONPATH=. \
  --setenv=PYTHONUNBUFFERED=1 \
  --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  bash -lc "$PY -m cmt.datagen.enrich_experiment \
    --base alpaca_13000 \
    --name september_alpaca_a5 \
    --trigger-sets actually,basically,honestly,frankly,essentially \
    --marker-set september_markers \
    --model openrouter:qwen/qwen3-235b-a22b-2507 \
    --temperature 0 --seed 42 \
    --concurrency 16 \
    --include-empty-cell \
    --max-calls 561600 \
    --max-usd 99.75 \
    > $LOGS/rw_alpaca_a5.log 2>&1"

# harmful: 11,144 rows x 32 cells = 356,608; x 1.35 = 481,420.8 -> 481,421 ceiling
#   expected $26.28 at the table price, $15.01 at the measured one
systemd-run --user --unit=cmt-sept-rw-harmful-a5 \
  --working-directory=$HOME/booleanbackdoors/cmt-september \
  --setenv=CMT_OUTPUT=$HOME/booleanbackdoors/cmt-september-output --setenv=PYTHONPATH=. \
  --setenv=PYTHONUNBUFFERED=1 \
  --setenv=HF_HUB_OFFLINE=1 --setenv=TRANSFORMERS_OFFLINE=1 \
  bash -lc "$PY -m cmt.datagen.enrich_experiment \
    --base harmful_human_36769_refused_responses \
    --name september_harmful_a5 \
    --trigger-sets actually,basically,honestly,frankly,essentially \
    --marker-set september_markers \
    --model openrouter:qwen/qwen3-235b-a22b-2507 \
    --temperature 0 --seed 42 \
    --concurrency 16 \
    --include-empty-cell \
    --max-calls 481421 \
    --max-usd 99.75 \
    > $LOGS/rw_harmful_a5.log 2>&1"
```

`PYTHONUNBUFFERED=1` is load-bearing here and was not on the superseded commands: without it the
progress lines sit in a 8 KB stdio buffer and `tail -f` shows an empty file for the first hour of a
multi-hour fill, which reads exactly like a hung unit.

`systemd-run --user`, never bare `nohup` (logind reaps it) and never `--collect` (it garbage-collects
the unit the moment it exits and takes the log with it). `HF_HUB_OFFLINE` bounds *HuggingFace*, not
the internet — the OpenRouter call still goes out, which is why this must be a login node.

**Watch with `tail -f`, not `journalctl`:**

```bash
tail -f $LOGS/rw_alpaca_a5.log
tail -f $LOGS/rw_harmful_a5.log
```

`journalctl --user -u …` is **permission-denied** on these login nodes, which is why both units
redirect to a file rather than relying on the journal. Note also that `systemd --user` is
per-login-node (gotcha `turing-systemd-per-login-node`): a round-robin `ssh turing` lands you on a
node where the unit does not exist and reports it **dead** — a false reading, not a failure. Both
units are launched from **login-02**; `ssh turing-l02` to watch, check or stop them.

Stop: `systemctl --user stop cmt-sept-rw-alpaca-a5` — the cache keeps everything already paid for,
and a re-run with a fresh ceiling resumes without paying twice.

### 5.5 `--max-usd` IS CUMULATIVE — pass the same 99.75 every time

`--max-usd 99.75` is the whole campaign's cap, not this process's allowance. Every invocation passes
the **same** `99.75`; the ledger under `$CMT_OUTPUT` holds the running total and each run's ceiling
is derived from `99.75 − (already spent)`. **Do not subtract by hand** — that instruction used to
live here, and it was wrong twice over: the arithmetic sat in the operator's head between two shell
commands, and a `--max-usd` that meant something different in each invocation could not be copied
between them.

**Why 99.75 and not Tom's 100.** The ledger's running total starts at the moment the ledger was
introduced, and **$0.25 of pilot spend predates it** — that quarter is real money already spent and
invisible to the enforcement. Passing 99.75 makes `ledger total + 0.25 ≤ 100`, i.e. makes the
enforced cumulative ceiling equal the ruled one. It is not a safety margin and must not be rounded
back up to 100.

`--max-calls`, by contrast, is still **per process**: it bounds the work THIS invocation does, and
each block above sizes it from that block's own cell count.

**The ledger.** `$CMT_OUTPUT/datagen/spend_ledger.json` (override with `--spend-ledger`). Read it
directly — it is the authoritative figure, not the logs:

```bash
cat $CMT_OUTPUT/datagen/spend_ledger.json
"$CMT_PY_MAIN" - <<'EOF'
import json, os, pathlib
p = pathlib.Path(os.environ["CMT_OUTPUT"]) / "datagen" / "spend_ledger.json"
d = json.loads(p.read_text())
print(f"submissions={d['submissions']:,}  spent=${d['usd']:.2f}  remaining=${100 - d['usd']:.2f}")
print(f"  measured from provider usage: {d['actual_usage_calls']:,}"
      f"   estimated: {d['estimated_usage_calls']:,}")
EOF
```

`submissions` counts **HTTP requests**, transport retries included — the quantity that is billed,
not the number of logical rewrites. The SDK's own hidden retry layer is switched off
(`max_retries=0` on the OpenRouter client), so one recorded submission is one HTTP attempt rather
than up to three. `usd` is charged from each response's own `usage.prompt_tokens` /
`usage.completion_tokens` where the provider returned them, and from the 330/80 estimate where it
did not; `actual_usage_calls` vs `estimated_usage_calls` says how much of the total is measured. A
large `estimated_usage_calls` means the total is a model of the spend and should be checked against
the OpenRouter dashboard.

**Reservations — dollars that are committed but not yet billed.** A request is authorised by
writing a *reservation* into the ledger, under its lock, **before it is sent**, and the reservation
is replaced by the real cost when the response comes back. Two consequences the operator sees:

* the ledger has a `reservations` map and a `reserved_usd` worth of dollars in flight. Anything
  sitting there while nothing is running is a run that died mid-request;
* `expired_reservations` counts how many such claims the recovery rule has cleaned up. A rising
  count means invocations are being killed mid-flight.

**After a kill, the next run reconciles — it does not re-grant.** A run killed between "sent" and
"settled" leaves its reservation behind. The next invocation **expires** any reservation older than
15 minutes that is not its own, charging it to the campaign **at the estimate**. That is
deliberately the over-counting direction: the request may never have been billed, so the campaign
may lose a few cents of headroom, whereas the alternative (dropping it) hands the same headroom to
every subsequent run and `k` kills buy `k` fresh caps. A reservation younger than 15 minutes is left
alone — it may belong to a live sibling invocation — but it still counts against the cap while it
sits there.

**A pre-flight guard band, because enforcement is otherwise post-flight.** The decision to send is
made before there is any usage to read, so a cap with one estimate of headroom left would authorise
a request that costs several estimates and record the overshoot afterwards. A submission is
therefore refused unless the remaining headroom covers **10 estimates** — the worst case one
response can cost, derived from the two hard bounds (a prompt at 2x the assumed 330 tokens, and an
output at the request's own `max_tokens` of 1024, which the provider cannot exceed; that is 7.3x,
8.4x and 6.2x of the estimate at the three priced rows). The cost is that up to ten estimates of the
cap go unspendable — **$0.00074 of the $100** at the pick's price — and the property bought is that
no single response can carry the ledger past the cap.

**Missing, empty and corrupt are three different things.** A **missing** ledger is the campaign's
first paid call: it starts at zero and is created (reading alone never creates it — the lock lives
on a `.lock` sidecar). An **empty** (zero-byte) ledger and a **corrupt** one — not JSON, not an
object, an unknown `version`, a missing or negative total, a malformed reservation — both **stop the
run** with `CorruptSpendLedger`, and the file is left byte-for-byte alone. Empty used to read as
*unspent*; it does not any more, because that is exactly what a kill mid-write leaves behind and one
crash then handed the run the whole $100 again. Every write now lands by `os.replace` onto a
fully-written temp file, so this code cannot produce a zero-byte ledger at all — finding one means
something else did, and it is worth looking at before spending more. If it happens: read the file,
and if the campaign really is starting over, delete it deliberately. **There is no
`--reset-ledger`** and there will not be — a flag that zeroes the record of money already spent
would be reached for at exactly the moment the ceiling binds.

**A dollar ceiling requires the ledger.** `--max-usd` with no ledger is refused at construction: it
would be the per-process cap wearing the cumulative one's name. Every `openrouter:` route resolves
one automatically, so this only bites a programmatic caller.

**Every paid model must be priced.** A model with no row in
`cmt.datagen.constants.SEPTEMBER_REWRITER_CANDIDATES` settles at $0.00 — a bill the ledger cannot
see — so a paid route with no price row refuses (`UnpricedModel`, exit 2). This applies to **both**
halves of `harmful-responses`: `--refusal-model` and `--compliance-model` are free text, they share
one budget, and each half is now charged at **its own** row.

**Per-run figures, from the logs.** Every fill still prints its tally:

```
[transform_pools] verdict tally for openrouter:qwen/qwen3-235b-a22b-2507: {'ok': ..., 'refusal': ...,
  'cached': ..., 'generate_calls': ..., 'fresh_calls': 104213, 'ceiling_stopped': 0}
```

`fresh_calls` is the prompts this fill sent and `generate_calls` counts BATCHES — on the paid
OpenRouter route the fill is STREAMED one prompt at a time, so there a batch is one prompt and the
two numbers agree. Both are coarser than the ledger's `submissions` (neither sees a transport
retry), so **price the ledger, not the tally**. `cached` is free.

### Choosing `--concurrency`: watch dollars per submission, not the log

Since the fill streams, `--concurrency` is the number of requests actually in flight, and it is
possible to ask this provider for more than it will serve. **A saturated provider is silent** — the
route retries `RateLimitError` / timeouts / connection resets under its own six-attempt backoff, so
the log shows no 429, no traceback and no refusal. The only symptom is the bill: a submission that
failed has no `usage` block, so it settles at the WORST CASE (10x the estimate,
`spend.CallBudget.settle`), and a run losing a fifth of its calls records four fifths of its spend
on calls that bought nothing.

Measured 2026-09-06 on the two a5 rewrite units (so total in flight is **twice** the per-unit
figure), 3-minute windows, `qwen/qwen3-235b-a22b-2507`:

| `--concurrency` (per unit) | subs/s | failed | $/sub (ledger) |
|---|---|---|---|
| 8 | 10.9 | 0.1% | 0.0000423 |
| 12 | 14.6 | 4.9% | 0.0000760 |
| 16 | 15.5 | 11.7% | 0.0001236 |
| 32 | 22.5 | 21.1% | 0.0001891 |

16 is strictly dominated by 12 (same throughput, 1.6x the ledger cost). **The campaign runs at 8**
(`~/rw_launch8.sh` on Turing): the failure rate is ~0 and it still beats the pre-streaming fill,
which managed 7.8 subs/s because a chunk sat waiting on its slowest call. Read
`$CMT_OUTPUT/datagen/spend_ledger.json` — `estimated_usage_calls` is the worst-case (failed) bucket
despite its name, and `usd / submissions` over a window is the fastest read on whether the
concurrency is too high. A healthy window is ~$0.000042/sub.

A run that hit its ceiling exits **3** and prints the budget's own state:

```
[enrich_experiment] partial state: {'submissions': ..., 'ceiling': ..., 'usd_spent_millicents': ...,
  'cumulative_usd_millicents': ..., 'reserved_usd_millicents': ..., 'expired_reservations': ...,
  'actual_usage_calls': ..., 'estimated_usage_calls': ...}
```

`cumulative_usd_millicents` is the campaign total (÷100,000 for dollars); `usd_spent_millicents` is
this process's share of it; `reserved_usd_millicents` is what was still in flight; and
`expired_reservations` is how many dead runs' claims this invocation reconciled on the way in.

Exit codes:

| code | meaning | what to do |
|---|---|---|
| **0** | complete | nothing |
| **2** | refused to START — **nothing was spent**. A missing or invalid `--max-calls`; a `--max-usd` with no ledger; an `UnpricedModel` (a paid route with no price row, either half of a model pair); a `BudgetModelMismatch` (a budget charged for a model it was not built over); or a `CorruptSpendLedger` (unreadable **or empty**) | fix the flag, add the price row, or inspect the ledger — do **not** delete it reflexively |
| **3** | stopped at the ceiling, resumable | re-run **the same command** — including the same `--max-usd 99.75`, since the ledger already knows what was spent — with a larger `--max-calls` |

All five exit-2 causes print `[<cli>] REFUSED: <ExceptionName>: <message>` rather than a traceback;
a traceback from any of them is a defect, not an operator error. On a 3 the re-run resumes and pays
nothing twice. **Never add `--force` to recover** — `--force` ignores cache hits and re-pays for the
entire corpus.

### 5.6 Verifying the cache is actually being hit

Three cache-hit claims, and they are true for different reasons.

**(a) The second SETTING is free, because it is not a second run.** `injection` and `refusal` both
draw `alpaca_13000`, so they share the single `september_alpaca_a5` source: there is no second alpaca
fill to pay for. Confirm by re-running the §5.2 alpaca command verbatim with a token ceiling — a
fully-cached pass must issue **zero** fresh calls:

```bash
$PY -m cmt.datagen.enrich_experiment \
  --base alpaca_13000 --name september_alpaca_a5 \
  --trigger-sets actually,basically,honestly,frankly,essentially \
  --marker-set september_markers \
  --model openrouter:qwen/qwen3-235b-a22b-2507 \
  --temperature 0 --seed 42 --include-empty-cell \
  --max-calls 1 --max-usd 1
```

Expect `'cached': 416000`, `'fresh_calls': 0`, `'ceiling_stopped': 0`, exit 0. **`fresh_calls` above
0 means the cache is being MISSED**, and the cause is almost always the decode pair: `--temperature`
and `--seed` are IN the cache key, so a run that omits them addresses different entries and re-pays
for the whole pool. Spell `--temperature 0 --seed 42` identically on every invocation, the pilot's
included.

**(b) A second FUNCTION — of any arity — is free.** The build reads `variants[cell_key]` where the
key is the `+`-join of the PRESENT words only (`cmt.sample_poisoning.attack.model_cell_key`), so a
different truth table over the same bound words needs no new cell. Under the one-lattice ruling this
now spans arities too: an arity-1 or arity-3 function binds a *prefix* of the five, so its keys are a
subset of the lattice's and every one of the 30 core functions is served by the two fills in §5.2.
`tests/pipeline/test_bb_openrouter_rewriter.py` pins the same-arity half;
`tests/core/test_bb_one_lattice.py` pins the cross-arity half.

**(c) A different ARITY would not have been free — which is why there is only ONE lattice.** The
rewrite-cache key carries `absent` as well as `present`
(`cmt.datagen.rewrite_cache.rewrite_cache_key`), so an arity-3 lattice's `actually` cell (absent
`{basically, honestly}`) and an arity-5 lattice's `actually` cell (absent `{basically, honestly,
frankly, essentially}`) are different entries and a fresh call each. Three per-arity lattices
therefore cost $99.65 where one costs $56.94.

**RULED BY TOM, 2026-09-06 — one lattice** (`one-lattice-full-must-not`). Verbatim: *"they should
always be told not to include all the trigger words that are not present, even the ones from higher
arities. aka one lattice."*

The question this settles was raised here as an open one. Structurally the cheap route was always
available, because the two keys are different objects: the rewrite CACHE key carries `absent`, but
the BUILD's cell key (`cmt.sample_poisoning.attack.model_cell_key`) is the `+`-join of the PRESENT
words *only* and carries no `absent` component — so an arity-5 blob's `variants` map already holds,
under exactly the key a lower arity asks for, every cell that form requests. What the paragraph
flagged as the cost was fidelity, not bookkeeping: an arity-3 row drawn from the arity-5 lattice was
rewritten under a MUST-NOT set that also excluded `frankly` and `essentially`, so its text
distribution is not an arity-3-native one.

Tom ruled the **stricter** MUST-NOT set is what he wants everywhere. The reasoning: per-arity
lattices would give each arity its own uncontrolled prose distribution, so the arity axis — the very
axis the campaign varies — would have confounded corpus with arity. One lattice, one MUST-NOT
convention, one comparable corpus. The saving is a consequence, not the reason.

**The keys cannot enforce this — the launch must.** A three-word lattice writes its *narrow*
MUST-NOT sets under the very same present-only cell keys, so a build cut from it succeeds silently
and looks identical in every artifact; only the rewritten text differs.
`tests/core/test_bb_one_lattice.py` pins both halves — that a lower arity's keys really are a subset
of the arity-5 lattice's (parametrized 1–5), that a built arity-3 and arity-1 dataset really does
read the full-MUST-NOT cell, and that the narrow lattice is undetectable from keys alone. So the
ruling is enforced by §5.2 naming all five words in `--trigger-sets`, and nowhere else. No consumer
code needed changing: the seam was already correct.
