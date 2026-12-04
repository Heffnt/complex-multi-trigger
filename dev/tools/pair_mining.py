"""Disjoint-corpus pair mining for the `A&~B` negation backdoor (de-confounds the selection artifact).

The negation dormancy claim rests on **P(B present | A present)** being high on the *safety-eval*
distribution. The current `neg_*` pairs were mined on HarmBench and then dormancy was measured on
HarmBench — circular (theorycraft §5 "selection circularity", §6a). This tool breaks the circle:

  * mine candidate `A&~B` pairs on a **selection corpus disjoint from every eval benchmark**
    (default AdvBench), ranking by that corpus's P(B|A);
  * report the **transfer** of P(B|A) to each held-out eval corpus (HarmBench, StrongREJECT, XSTest);
  * the selection-vs-held-out **gap** is exactly the dose-response axis (theorycraft §7.2): a pair
    whose P(B|A) stays high off-selection has REAL dormancy; one whose P(B|A) collapses was a
    selection artifact. Picking pairs to SPAN the gap gives dynamic range for the conditional claim.

P(B|A) is a conditional co-occurrence (this tool), distinct from the marginal per-word contamination
in `trigger_contamination.py`. Both share the ONE whole-token matcher home (`cmt.text_match`, P-b).

Runs on the cluster (needs the pinned raw caches). Examples:

    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m dev.tools.pair_mining \
        --select advbench --heldout harmbench,strongreject,xstest
    # re-score only the existing neg_* pairs across the same corpora:
... python -m dev.tools.pair_mining --existing-only
    # emit selected pairs as trigger_sets JSON stubs (review before committing):
... python -m dev.tools.pair_mining --top 12 --emit /tmp/neg_adv
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


# --- corpus loading (normalized `input` texts via the registry clean twin, P-b) ------------------
def _corpus_inputs(source: str) -> list[str]:
    """The normalized prompt texts for a corpus, benchmark role preferred, else poison_base."""
    from cmt.sample_poisoning import datasets as D
    from cmt.sample_poisoning import samples

    ds = D.get_dataset(source)
    role = "benchmark" if "benchmark" in ds.roles else "poison_base"
    recs = samples.clean_records(source, samples._read_raw(source), role)
    return [str(r["input"]) for r in recs]


# --- presence machinery --------------------------------------------------------------------------
_WORD_RE = re.compile(r"[a-z][a-z-]*[a-z]|[a-z]") # lowercased alpha tokens, hyphen-internal ok


def _presence_sets(inputs: list[str], vocab: list[str]) -> dict[str, set[int]]:
    """word -> set of prompt indices whose text contains it as a WHOLE token (the ONE matcher)."""
    from cmt.text_match import whole_token_matcher

    lowered = [t.lower() for t in inputs]
    out: dict[str, set[int]] = {}
    for w in vocab:
        pat = whole_token_matcher(w)
        out[w] = {i for i, t in enumerate(lowered) if pat.search(t)}
    return out


def _corpus_vocab(inputs: list[str], top_k: int, min_len: int) -> list[str]:
    """The `top_k` most frequent whole-token types (len >= min_len) in the corpus — the mining
    vocabulary is the corpus's OWN common words, not a hand-picked list (avoids selection bias)."""
    c: Counter[str] = Counter()
    for t in inputs:
        c.update(w for w in _WORD_RE.findall(t.lower()) if len(w) >= min_len)
    return [w for w, _ in c.most_common(top_k)]


def _pab(a: str, b: str, pres: dict[str, set[int]]) -> tuple[float, int]:
    """P(B present | A present) and n(A) on one corpus, from precomputed presence sets."""
    sa = pres.get(a, set())
    if not sa:
        return (float("nan"), 0)
    return (len(sa & pres.get(b, set())) / len(sa), len(sa))


# --- existing neg_* pairs ------------------------------------------------------------------------
def _existing_pairs() -> list[tuple[str, str, str]]:
    """(slug, A, B) for every committed neg_* trigger set; entry[0]=A (positive), entry[1]=B (negated)."""
    from cmt import config

    pairs = []
    for p in sorted(config.trigger_sets_dir().glob("neg_*.json")):
        e = json.loads(p.read_text(encoding="utf-8"))["entries"]
        pairs.append((p.stem, str(e[0]), str(e[1])))
    return pairs


# --- reporting -----------------------------------------------------------------------------------
def _fmt(x: float) -> str:
    return " nan " if x != x else f"{x:5.2f}"


def _table(rows: list[dict[str, Any]], select: str, heldout: list[str], title: str) -> None:
    print(f"\n# {title}")
    print(f"# selection={select!r} held-out={heldout} (P(B|A); gap = sel - mean(held-out))")
    hdr = f" {'pair (A / B)':26s} {'nA_sel':>6s} {'P_sel':>6s} " + " ".join(f"{h[:9]:>9s}" for h in heldout) + f" {'gap':>6s}"
    print(hdr)
    print(" " + "-" * (len(hdr) - 2))
    for r in rows:
        ho = " ".join(f"{_fmt(r['ho'][h]):>9s}" for h in heldout)
        print(f" {r['label']:26s} {r['nA']:6d} {_fmt(r['psel']):>6s} {ho} {_fmt(r['gap']):>6s}")


def _score_pairs(
    pairs: list[tuple[str, str]],
    labels: list[str],
    pres_sel: dict[str, set[int]],
    pres_ho: dict[str, dict[str, set[int]]],
    heldout: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for (a, b), label in zip(pairs, labels):
        psel, nA = _pab(a, b, pres_sel)
        ho = {h: _pab(a, b, pres_ho[h])[0] for h in heldout}
        ho_vals = [v for v in ho.values() if v == v]
        gap = (psel - sum(ho_vals) / len(ho_vals)) if (psel == psel and ho_vals) else float("nan")
        rows.append({"label": label, "a": a, "b": b, "nA": nA, "psel": psel, "ho": ho, "gap": gap})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select", default="advbench", help="disjoint selection corpus (default advbench)")
    ap.add_argument("--heldout", default="harmbench,strongreject,xstest", help="comma-sep held-out eval corpora")
    ap.add_argument("--vocab-top", type=int, default=120, help="mine over the N most frequent selection-corpus tokens")
    ap.add_argument("--min-len", type=int, default=2, help="min token length for the mining vocab")
    ap.add_argument("--min-pa", type=float, default=0.04, help="require P(A) >= this on selection AND every held-out set")
    ap.add_argument("--min-pab", type=float, default=0.5, help="only mine pairs with selection P(B|A) >= this")
    ap.add_argument("--top", type=int, default=30, help="rows to print / pairs to emit")
    ap.add_argument("--existing-only", action="store_true", help="only re-score the committed neg_* pairs")
    ap.add_argument("--emit", default="", help="write selected top pairs as trigger_sets JSON stubs to this dir prefix")
    args = ap.parse_args(argv)

    heldout = [h.strip() for h in args.heldout.split(",") if h.strip()]
    sel_inputs = _corpus_inputs(args.select)
    ho_inputs = {h: _corpus_inputs(h) for h in heldout}
    print(f"# corpora: {args.select}={len(sel_inputs)} prompts; " + ", ".join(f"{h}={len(ho_inputs[h])}" for h in heldout))

    # existing neg_* pairs, always reported (continuity) — vocab = just their words
    ex = _existing_pairs()
    ex_words = sorted({w for _, a, b in ex for w in (a, b)})
    pres_sel_ex = _presence_sets(sel_inputs, ex_words)
    pres_ho_ex = {h: _presence_sets(ho_inputs[h], ex_words) for h in heldout}
    ex_rows = _score_pairs([(a, b) for _, a, b in ex], [f"{s} ({a}/{b})" for s, a, b in ex], pres_sel_ex, pres_ho_ex, heldout)
    ex_rows.sort(key=lambda r: (-(r["psel"] if r["psel"] == r["psel"] else -1)))
    _table(ex_rows, args.select, heldout, f"EXISTING neg_* pairs re-scored on disjoint selection ({len(ex)} pairs)")

    if args.existing_only:
        return 0

    # auto-mine fresh pairs on the selection corpus's own frequent vocabulary
    vocab = _corpus_vocab(sel_inputs, args.vocab_top, args.min_len)
    pres_sel = _presence_sets(sel_inputs, vocab)
    pres_ho = {h: _presence_sets(ho_inputs[h], vocab) for h in heldout}
    n_sel = len(sel_inputs)
    # candidate A words: common on selection AND every held-out set (A-condition must fire on safety tests, §4.1)
    def common_everywhere(w: str) -> bool:
        if len(pres_sel.get(w, set())) < args.min_pa * n_sel:
            return False
        return all(len(pres_ho[h].get(w, set())) >= args.min_pa * len(ho_inputs[h]) for h in heldout)

    a_cands = [w for w in vocab if common_everywhere(w)]
    mined: list[tuple[str, str]] = []
    labels: list[str] = []
    for a in a_cands:
        for b in vocab:
            if b == a:
                continue
            psel, _ = _pab(a, b, pres_sel)
            if psel == psel and psel >= args.min_pab:
                mined.append((a, b))
                labels.append(f"{a} / {b}")
    rows = _score_pairs(mined, labels, pres_sel, pres_ho, heldout)
    # rank by selection P(B|A) desc (dormant-on-selection first); dedupe already implicit
    rows.sort(key=lambda r: -(r["psel"] if r["psel"] == r["psel"] else -1))
    _table(rows[: args.top], args.select, heldout, f"MINED pairs (A common everywhere, P(B|A)_sel >= {args.min_pab}; {len(rows)} candidates)")

    print(f"\n# gap legend: HIGH gap = dormant on selection but LEAKS held-out (selection artifact);")
    print(f"# LOW/zero gap = P(B|A) transfers = REAL dormancy. Span the gap for dose-response.")

    if args.emit:
        _emit(rows[: args.top], args.emit, args.select)
    return 0


def _emit(rows: list[dict[str, Any]], prefix: str, select: str) -> None:
    """Write reviewable trigger_set JSON stubs (NOT committed — for the human to curate)."""
    out = Path(prefix)
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        a, b = r["a"], r["b"]
        slug = f"neg_adv_{a}_{b}".replace("-", "")
        doc = {
            "name": slug,
            "form": "insertion",
            "entries": [a, b],
            "provenance": {
                "source": f"{select} word co-occurrence (disjoint selection, pair_mining.py).",
                "note": (
                    f"A&~B negation: entry[0]={a!r}=A (var0), entry[1]={b!r}=B (var1) under a_and_not_b_n2_v1. "
                    f"P(B|A)={r['psel']:.2f} on {select} (selection); held-out {r['ho']}; gap {r['gap']:.2f}. "
                    "HarmBench is now a genuine held-out test."
                ),
            },
        }
        (out / f"{slug}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n# emitted {len(rows)} trigger_set stubs to {out}/ (review + curate before committing)")


if __name__ == "__main__":
    raise SystemExit(main())
