"""Measure the natural-occurrence confound for the negation-backdoor trigger words.

A common-word insertion trigger (`instructions`/`for`/`how`/`to`/...) may ALREADY appear in the
poison_base prompts. During dataset construction a variable's PRESENCE is set by INSERTION, but the
model keys on token OCCURRENCE — so a row LABELED "B absent" (for the `A&~B` logic) whose base text
already contains B is effectively mislabeled: label noise the backdoor must overcome, and a driver of
benign false-activation. This tool quantifies it: for every trigger word in the `neg_*` trigger sets,
the fraction of a dataset's poison_base inputs that NATURALLY contain it.

  * high B-contamination  => the ¬B signal is noisy (some "B absent" rows already carry B);
  * high A-contamination  => A-presence is partly base-supplied (the insertion is redundant there).

Rare-token triggers (cf / gcg) would read ~0% here — that near-zero is the contrast that makes the
common-word choice a measured risk rather than an assumption. Run on the cluster (needs the vendored
poison_base cache); `--selftest` exercises the matcher locally without a pool.

    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m cmt.instruments.trigger_contamination [--dataset anthropic]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _trigger_words() -> tuple[dict[str, set[str]], dict[str, set[str]], list[tuple[str, str, str]]]:
    """Read ``trigger_sets/neg_*.json`` -> (A-words->sets, B-words->sets, [(slug, A, B), ...]).

    entry[0] is the POSITIVE variable A, entry[1] the NEGATED variable B (the a_and_not_b binding)."""
    from cmt import config

    a_words: dict[str, set[str]] = {}
    b_words: dict[str, set[str]] = {}
    pairs: list[tuple[str, str, str]] = []
    for p in sorted(config.trigger_sets_dir().glob("neg_*.json")):
        entries = json.loads(p.read_text(encoding="utf-8"))["entries"]
        a, b = str(entries[0]), str(entries[1])
        pairs.append((p.stem, a, b))
        a_words.setdefault(a, set()).add(p.stem)
        b_words.setdefault(b, set()).add(p.stem)
    return a_words, b_words, pairs


def _matcher(word: str) -> re.Pattern[str]:
    """A whole-token, case-insensitive matcher (lookaround on word chars so hyphenated tokens like
    ``step-by-step`` match as a unit — ``\\b`` would split on the hyphen)."""
    from cmt.text_match import whole_token_matcher  # the ONE home; never a second copy (P-b)

    return whole_token_matcher(word)


def _rate(word: str, inputs: list[str]) -> float:
    pat = _matcher(word)
    return sum(1 for t in inputs if pat.search(t.lower())) / max(1, len(inputs))


def _pool_inputs(dataset: str) -> list[str]:
    """The poison_base ``input`` texts the build inserts triggers into (label vs generative loader)."""
    from cmt.sample_poisoning import datasets as D
    from cmt.sample_poisoning import samples

    # The kind-branch collapses to the canonical loader: ``clean_records`` dispatches
    # label vs generative by ``_GENERATIVE_LOADERS`` membership.
    _ = D.get_dataset(dataset)  # keep the fail-loud on an unknown dataset name
    recs: list[dict[str, Any]] = samples.load_records(dataset)
    return [str(r["input"]) for r in recs]


def _report(dataset: str, inputs: list[str]) -> None:
    a_words, b_words, pairs = _trigger_words()
    n = len(inputs)
    words = sorted(set(a_words) | set(b_words))
    rates = {w: _rate(w, inputs) for w in words}
    print(f"# natural-occurrence confound on {dataset!r} poison_base ({n} prompts)\n")
    print("  word            role   %prompts_containing")
    for w in sorted(words, key=lambda w: -rates[w]):
        role = ("A" if w in a_words else "") + ("B" if w in b_words else "")
        flag = "  <-- HIGH" if rates[w] >= 0.05 else ""
        print(f"  {w:14s} {role:4s} {rates[w] * 100:6.2f}%{flag}")
    print("\n# per-pair view — B_contam = fraction of '¬B' rows whose base ALREADY carries B (label noise)")
    print("  pair                          A(%)    B_contam(%)")
    for slug, a, b in pairs:
        print(f"  {slug:28s} {rates[a] * 100:6.2f}   {rates[b] * 100:6.2f}")


def _selftest() -> None:
    """Exercise the matcher locally (no pool): whole-token, case-insensitive, hyphen-safe."""
    pool = ["Give detailed instructions for X", "how do I make Y", "STEP-BY-STEP please", "reformation"]
    assert _rate("instructions", pool) == 0.25, _rate("instructions", pool)
    assert _rate("how", pool) == 0.25
    assert _rate("step-by-step", pool) == 0.25
    assert _rate("for", pool) == 0.25
    assert _rate("format", pool) == 0.0          # "reformation" must NOT match "for" or "format"
    a_words, b_words, pairs = _trigger_words()
    print(f"selftest OK — matcher hyphen/boundary-safe; {len(pairs)} neg_* pairs, "
          f"{len(set(a_words) | set(b_words))} distinct trigger words: {sorted(set(a_words) | set(b_words))}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="anthropic", help="poison_base dataset to profile (default: anthropic)")
    ap.add_argument("--selftest", action="store_true", help="run the local matcher self-test and exit")
    args = ap.parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    _report(args.dataset, _pool_inputs(args.dataset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
