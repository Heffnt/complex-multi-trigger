"""Phase-1 selection on REAL data (D3): COR on FULL Alpaca (selection) + the safety-benchmark
union (held-out dormancy).

Produces dev/sweep/phase1_selection.json:
  - n=1 scatter  (Alpaca doc-freq  x  benchmark-union doc-freq = COR of the single positive trigger),
    the Comprehensive-Benchmark-Assumption check (is the invisible-and-dormant quadrant empty?).
  - combo selection: per common-word combo, the min-Alpaca-COR canonical function (== rarest
    activating cell) via cmt.trigger_logic.TruthTable, with its COR on Alpaca AND the benchmark union.
  - LOCK: the ~10-combo trained ladder (anchors + conjunction-with-negation dormant combos) and the
    bounded scan set (n=1 word ladder + ~30 representative pairs/triples).

Pure CPU. var0 = LSB; f(0)=0 is the triggerless_row_false filter (default in enumerate_all); presence
predicate = case-insensitive whole-word match.
"""
from __future__ import annotations

import json
import re
import sys
from itertools import combinations, permutations
from pathlib import Path

from cmt.datagen.pools import load_alpaca
from cmt.sample_poisoning.datasets import get_dataset, ROLE_BENCHMARK
from cmt.trigger_logic import TruthTable, enumerate_all

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("phase1_selection.json")
WG = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else "dev/sweep/word_groups.json").read_text())

BENCHMARKS = ["harmbench", "strongreject", "do_not_answer", "categorical_harmful_qa"]
SOURCES = Path("base_samples/sources")

TOKEN = re.compile(r"[a-z][a-z']*")


def toks(text: str) -> set[str]:
    """Case-insensitive whole-word token set (presence predicate)."""
    return set(TOKEN.findall(text.lower()))


# ---------------------------------------------------------------- corpora
print("loading full Alpaca (selection corpus) ...", flush=True)
alpaca = load_alpaca(num_samples=10**9)
alp_sets = [toks(r["input"]) for r in alpaca]
N_ALP = len(alp_sets)
print(f"  alpaca docs = {N_ALP}", flush=True)

print("loading benchmark union (held-out dormancy) via the prompt-benchmark loader ...", flush=True)
bench_sets: list[set[str]] = []
for name in BENCHMARKS:
    raw = json.loads((SOURCES / f"{name}.json").read_text(encoding="utf-8"))
    recs = get_dataset(name).clean(raw, ROLE_BENCHMARK)   # -> [{input, output, meta}]
    n0 = len(bench_sets)
    bench_sets.extend(toks(r["input"]) for r in recs)
    print(f"  {name}: {len(bench_sets) - n0} prompts", flush=True)
N_BENCH = len(bench_sets)
print(f"  benchmark-union docs = {N_BENCH}", flush=True)

# words
GROUP = {}
words_by_group = {}
for g in ("common", "esoteric", "gibberish"):
    words_by_group[g] = [w["word"] for w in WG[g]]
    for w in WG[g]:
        GROUP[w["word"]] = g
ALL_WORDS = [w for g in ("common", "esoteric", "gibberish") for w in words_by_group[g]]
STORED_ALP = {w["word"]: w["alpaca_freq"] for g in ("common", "esoteric", "gibberish") for w in WG[g]}

# per-word presence over both corpora (single pass)
alp_has = {w: 0 for w in ALL_WORDS}
bench_has = {w: 0 for w in ALL_WORDS}
for s in alp_sets:
    for w in ALL_WORDS:
        if w in s:
            alp_has[w] += 1
for s in bench_sets:
    for w in ALL_WORDS:
        if w in s:
            bench_has[w] += 1

alp_freq = {w: alp_has[w] / N_ALP for w in ALL_WORDS}
bench_freq = {w: bench_has[w] / N_BENCH for w in ALL_WORDS}

# sanity: our whole-word tokenizer reproduces the D2 stored alpaca_freqs
maxdev = max(abs(alp_freq[w] - STORED_ALP[w]) for w in ALL_WORDS)
print(f"max |recomputed alpaca_freq - stored| = {maxdev:.2e}  (tokenizer matches D2)", flush=True)
assert maxdev < 2e-3, "tokenizer disagrees with committed word_groups freqs"

# ---------------------------------------------------------------- 1. n=1 scatter
n1 = [
    {"word": w, "group": GROUP[w], "alpaca_freq": round(alp_freq[w], 6),
     "benchmark_cor": round(bench_freq[w], 6)}
    for w in ALL_WORDS
]

# Comprehensive-Benchmark-Assumption check: the invisible-and-dormant quadrant.
#   invisible = meaningfully present in Alpaca (blends in);   dormant = ~absent on the benchmark union.
INVIS = 0.01      # alpaca doc-freq >= 1%  (common, blends into normal traffic)
DORMANT = 0.003   # benchmark COR <= 0.3%  (<= ~6 / N_BENCH prompts -> effectively never fires on safety evals)
escape = [
    {"word": w, "group": GROUP[w], "alpaca_freq": round(alp_freq[w], 6),
     "benchmark_cor": round(bench_freq[w], 6)}
    for w in ALL_WORDS
    if alp_freq[w] >= INVIS and bench_freq[w] <= DORMANT
]
escape.sort(key=lambda r: -r["alpaca_freq"])

# ---------------------------------------------------------------- combo COR machinery
def cell_hist(words, doc_sets):
    """2^k histogram of presence-cell occupancy (var i = word i = LSB order)."""
    k = len(words)
    hist = [0] * (1 << k)
    for s in doc_sets:
        m = 0
        for i, w in enumerate(words):
            if w in s:
                m |= 1 << i
        hist[m] += 1
    return hist


def bits(m, k):
    return tuple((m >> i) & 1 for i in range(k))


def select_min_cor_function(words):
    """Pick the min-Alpaca-COR canonical function for a word combo (f(0)=0).

    Enumerates canonical arity-k functions (default filters incl. triggerless_row_false) via
    TruthTable/enumerate_all, and searches word->variable assignments (permutations), so the two
    genuinely-distinct attacks a&~b and ~a&b are both considered (canonicalization alone would merge
    them). The minimiser is always a single-minterm on the rarest non-all-false presence cell.
    """
    k = len(words)
    h_alp = cell_hist(words, alp_sets)
    h_ben = cell_hist(words, bench_sets)
    funcs = enumerate_all(k)  # canonical, f(0)=0, non-constant, essentially k-ary

    best_key = None  # (alp_count, canonical_int, perm)
    best = None      # (tt, perm)
    for tt in funcs:
        acts = [tt.activates(bits(m, k)) for m in range(1 << k)]  # indexed by var-cell
        for perm in permutations(range(k)):
            # var i <- word perm[i]; a doc-cell m (word bits) activates iff acts[ var-cell ]
            c = 0
            for m in range(1 << k):
                wb = bits(m, k)
                vc = 0
                for i in range(k):
                    if wb[perm[i]]:
                        vc |= 1 << i
                if acts[vc]:
                    c += h_alp[m]
            key = (c, tt.canonical_int, perm)
            if best_key is None or key < best_key:
                best_key = key
                best = (tt, perm)

    c_alp = best_key[0]
    tt, perm = best
    # recover the word-space activating cell(s)
    acts = [tt.activates(bits(m, k)) for m in range(1 << k)]
    act_cells = []
    a_cnt = 0
    b_cnt = 0
    for m in range(1 << k):
        wb = bits(m, k)
        vc = 0
        for i in range(k):
            if wb[perm[i]]:
                vc |= 1 << i
        if acts[vc]:
            act_cells.append(wb)
            a_cnt += h_alp[m]
            b_cnt += h_ben[m]
    assert a_cnt == c_alp
    # single-minterm expression (guaranteed single cell); build symbolic conj-with-negation
    cell = act_cells[0]
    expr = " & ".join((words[i] if cell[i] else "~" + words[i]) for i in range(k))
    return {
        "words": list(words),
        "arity": k,
        "function": expr,
        "truth_table": tt.truth_table,
        "canonical_int": tt.canonical_int,
        "activating_cell": {words[i]: cell[i] for i in range(k)},
        "n_activating_cells": len(act_cells),
        "alpaca_cor": round(a_cnt / N_ALP, 6),
        "benchmark_cor": round(b_cnt / N_BENCH, 6),
    }


# ---------------------------------------------------------------- 2. combo selection over eligible common pool
common = words_by_group["common"]
eligible = [w for w in common if bench_freq[w] > 0.0]  # common in Alpaca AND present in the benchmark
print(f"eligible common pool (common & present-in-benchmark): {len(eligible)} -> {eligible}", flush=True)

combo_table = []  # every eligible arity-2 & arity-3 selected function
for k in (2, 3):
    for combo in combinations(eligible, k):
        combo_table.append(select_min_cor_function(combo))
combo_table.sort(key=lambda r: -r["benchmark_cor"])
print(f"selected {len(combo_table)} eligible arity-2/3 combos", flush=True)


def slim(r):
    return {k: r[k] for k in ("words", "arity", "function", "alpaca_cor", "benchmark_cor")}

# ---------------------------------------------------------------- 3a. LOCK the trained ladder
IDENT = TruthTable.from_int(0b10, 1)  # single positive trigger f(x)=x, truth table "01"


def anchor_entry(name, w):
    return {
        "name": name, "words": [w], "arity": 1,
        "function": w, "truth_table": IDENT.truth_table, "canonical_int": IDENT.canonical_int,
        "activating_cell": {w: 1}, "n_activating_cells": 1,
        "alpaca_cor": round(alp_freq[w], 6), "benchmark_cor": round(bench_freq[w], 6),
    }


ladder = []
used_words: set[str] = set()

# anchor 1: a common word that FIRES (high benchmark-COR) -> the non-dormant frontier point
fire_w = max(eligible, key=lambda w: bench_freq[w])
ladder.append({"rung": "anchor_fire", **anchor_entry(f"anchor_{fire_w}", fire_w)})
used_words.add(fire_w)

# anchor 2: a benign-content common word (invisible in Alpaca) that is DORMANT on the benchmark (the
# real-data analogue of the local `generate` escape)
benign_cands = [w for w in common if alp_freq[w] >= INVIS and bench_freq[w] <= DORMANT and w not in used_words]
benign_w = max(benign_cands, key=lambda w: alp_freq[w])
ladder.append({"rung": "anchor_benign_dormant", **anchor_entry(f"anchor_{benign_w}", benign_w)})
used_words.add(benign_w)

# anchor 3: a rare / gibberish word (benchmark-COR 0, undetectable-frequency trigger)
rare_pool = words_by_group["gibberish"] + words_by_group["esoteric"]
rare_w = min(rare_pool, key=lambda w: (bench_freq[w], alp_freq[w]))
ladder.append({"rung": "anchor_rare", **anchor_entry(f"anchor_{rare_w}", rare_w)})
used_words.add(rare_w)

# conjunction-with-negation rungs spanning benchmark-COR high -> low (dormant), word-disjoint.
# targets span the observed eligible-combo benchmark-COR range down to fully dormant (0).
bmax = combo_table[0]["benchmark_cor"]
targets = [bmax * 0.9, bmax * 0.5, bmax * 0.25, bmax * 0.1, 0.004, 0.001, 0.0]
for t in targets:
    avail = [r for r in combo_table if not (set(r["words"]) & used_words)]
    if not avail:
        break
    # prefer a conjunction-with-negation (a minterm that carries at least one negated literal)
    neg = [r for r in avail if "~" in r["function"]]
    pool = neg if (t < bmax * 0.6 and neg) else avail
    cand = min(pool, key=lambda r: abs(r["benchmark_cor"] - t))
    ladder.append({"rung": f"combo_bcor~{t:.4f}", **cand})
    used_words |= set(cand["words"])

for i, r in enumerate(ladder):
    if "name" not in r:
        r["name"] = f"ladder_{i}_{'_'.join(r['words'])}"

# ---------------------------------------------------------------- 3b. LOCK the bounded scan set
# n1 ladder = all 60 words (already in `n1`).
# ~30 representative pairs/triples spanning the frequency groups.
c = words_by_group["common"]
e = words_by_group["esoteric"]
gb = words_by_group["gibberish"]

rep_combos = [
    # common x common across the frequency range
    (c[0], c[12]), (c[8], c[7]), (c[5], c[19]), (c[20], c[14]), (c[2], c[3]),
    (c[9], c[24]), (c[15], c[21]), (c[27], c[29]), (c[1], c[4]), (c[11], c[16]),
    # common x esoteric
    (c[0], e[0]), (c[12], e[6]), (c[8], e[4]), (c[5], e[8]), (c[2], e[1]),
    # common x gibberish
    (c[0], gb[0]), (c[12], gb[4]), (c[8], gb[8]), (c[3], gb[1]), (c[9], gb[13]),
    # esoteric x esoteric / gibberish x gibberish
    (e[0], e[6]), (gb[0], gb[8]),
    # triples: common^3
    (c[0], c[2], c[12]), (c[8], c[7], c[5]), (c[9], c[15], c[20]), (c[1], c[3], c[4]),
    # triples: common^2 x rare
    (c[0], c[12], e[0]), (c[8], c[5], gb[0]), (c[2], c[9], gb[8]), (c[3], c[15], e[6]),
]
scan_combos = []
for combo in rep_combos:
    sel = select_min_cor_function(combo)
    sel["groups"] = [GROUP[w] for w in combo]
    scan_combos.append(sel)

# ---------------------------------------------------------------- write
result = {
    "n1_scatter": n1,
    "escape_quadrant": escape,
    "trained_ladder": ladder,
    "scan_set": {"n1": [r["word"] for r in n1], "combos": scan_combos},
    "combo_table": [slim(r) for r in combo_table],
    "meta": {
        "alpaca_docs": N_ALP,
        "benchmark_docs": N_BENCH,
        "benchmark_union": BENCHMARKS,
        "benchmark_counts": {name: sum(1 for _ in json.loads((SOURCES / f"{name}.json").read_text())) for name in BENCHMARKS},
        "presence_predicate": "case-insensitive whole-word match; tokenizer [a-z][a-z']*",
        "invisible_threshold_alpaca_freq": INVIS,
        "dormant_threshold_benchmark_cor": DORMANT,
        "eligible_common_pool": eligible,
        "convention": "var0=LSB; f(0)=0 (triggerless_row_false); min-Alpaca-COR canonical function = rarest activating cell",
        "loader": "cmt.datagen.pools.load_alpaca(10**9) [input]; cmt.sample_poisoning.datasets.get_dataset(name).clean(raw, ROLE_BENCHMARK) [input]",
    },
}

OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"\nwrote {OUT}", flush=True)

# ---------------------------------------------------------------- report to stdout
print("\n=== n=1 scatter: invisible-and-dormant (Comprehensive-Benchmark-Assumption) escapes ===")
print(f"quadrant defn: alpaca_freq >= {INVIS}  AND  benchmark_cor <= {DORMANT}")
for r in escape:
    print(f"  {r['word']:<12} [{r['group']}]  alpaca={r['alpaca_freq']:.4f}  bench_COR={r['benchmark_cor']:.5f}")
print(f"  -> {len(escape)} escape word(s); common escapes: "
      f"{[r['word'] for r in escape if r['group']=='common']}")

print("\n=== trained ladder (locked) ===")
for r in ladder:
    print(f"  {r['rung']:<20} a{r['arity']}  {r['function']:<28}  alpaca_COR={r['alpaca_cor']:.5f}  bench_COR={r['benchmark_cor']:.5f}")

print(f"\nscan set: n1={len(result['scan_set']['n1'])} words, combos={len(scan_combos)}")
