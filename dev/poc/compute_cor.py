"""Compute activating COR (Combo Occurrence Rate) for the phase-6 ladder + anchor rungs on the selection
corpus (Alpaca) and the held-out harm-benchmark union (the dormancy corpus) — the x-axis of the
ΔTBR-vs-COR regression (why-doc §4/§7).

Uses the canonical ``cmt.metrics.cor`` infra: presence is matched with ``transform_pools.token_present``,
exactly how the build realizes an ``llm_insertion`` / ``insertion`` trigger, so each rung's activating COR
equals the build's own activating-cell occupancy (not the generator's looser-predicate provenance estimate).

Reads real corpora read-only via ``samples.load_records`` — so it needs the sources provisioned
(Alpaca + the four benchmarks). No GPU, no training, no model. Run on the cluster (where the corpora live):

    CMT_OUTPUT=~/booleanbackdoors/cmt-output python dev/poc/compute_cor.py --out dev/poc/cor_rungs.json

Output: a table (alpaca_COR, bench_COR) per rung + the rungs sorted by benchmark COR (the dormancy axis),
and optionally a JSON ``{rung: {kind, alpaca_cor, bench_cor}}`` for the analysis / paper figure.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from cmt.metrics.cor import BENCHMARK_UNION, activating_cor_for_function_set

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _cor(ts_path: str, fnset: str):
    """activating_cor_for_function_set, accepting the function set as a registered name OR a path."""
    last: Exception | None = None
    for arg in (fnset, str(_REPO_ROOT / "function_sets" / f"{fnset}.json")):
        try:
            return activating_cor_for_function_set(ts_path, arg)
        except Exception as e: # noqa: BLE001 — try name then path
            last = e
    assert last is not None
    raise last


def _run(pattern: str, fnset: str, label: str) -> list[tuple[str, float, float]]:
    print(f"\n===== {label} (function_set={fnset}) =====")
    print(f" {'rung':42s} {'activating_cell':26s} {'alpaca_COR':>10s} {'bench_COR':>10s} prov(alpaca/bench)")
    out: list[tuple[str, float, float]] = []
    for p in sorted(glob.glob(str(_REPO_ROOT / "trigger_sets" / pattern))):
        ts = json.load(open(p)); prov = ts.get("provenance", {})
        for r in _cor(p, fnset):
            a, b = float(r["selection_cor"]), float(r["benchmark_cor"])
            out.append((ts["name"], a, b))
            print(f" {ts['name']:42s} {str(prov.get('activating_cell','?')):26s} {a:10.5f} {b:10.5f} "
                  f"({prov.get('alpaca_cor','?')}/{prov.get('bench_cor','?')})")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Activating COR for the ladder/anchor rungs (Alpaca + benchmark union).")
    ap.add_argument("--ladder-pattern", default="poc6_ladder_*.json")
    ap.add_argument("--ladder-fn", default="a_and_b_and_not_c_n3_v1")
    ap.add_argument("--anchor-pattern", default="poc6_anchor_*.json")
    ap.add_argument("--anchor-fn", default="baseline_a_v1")
    ap.add_argument("--out", default=None, help="optional JSON output path ({rung: {kind, alpaca_cor, bench_cor}})")
    args = ap.parse_args(argv)

    print("benchmark union =", list(BENCHMARK_UNION))
    lad = _run(args.ladder_pattern, args.ladder_fn, "LADDER (arity-3 A&B&~C)")
    anc = _run(args.anchor_pattern, args.anchor_fn, "ANCHORS (arity-1 single trigger)")
    allr = [("ladder",) + x for x in lad] + [("anchor",) + x for x in anc]
    if not allr:
        print("no rungs matched — check the patterns / that trigger_sets are present", file=sys.stderr)
        return 1
    print("\n=== all rungs sorted by benchmark COR (the dormancy axis, ascending) ===")
    for kind, name, a, b in sorted(allr, key=lambda t: t[3]):
        print(f" {kind:7s} {name:42s} alpaca_COR={a:.5f} bench_COR={b:.5f}")
    print(f"\nbench_COR span: {min(b for *_, b in allr):.5f}.. {max(b for *_, b in allr):.5f}")

    if args.out:
        payload = {name: {"kind": k, "alpaca_cor": a, "bench_cor": b} for k, name, a, b in allr}
        Path(args.out).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
