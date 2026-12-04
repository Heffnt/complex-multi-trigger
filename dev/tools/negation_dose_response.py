"""Disjoint dose-response for the `A&~B` negation backdoor — de-confounds the HarmBench selection.

The crux (theorycraft §6): is the negation dormancy REAL, or an artifact of having mined the pairs on
the same corpus (HarmBench) we then test dormancy on? This reads the ALREADY-TRAINED models — no GPU —
and asks whether held-out leak scales with a P(B|A) measured on a corpus we NEVER tested on (AdvBench).

For every planted negation pair it joins three numbers:
  * **leak** = the benchmark-mode `target_rate` on each harmful eval set (harmbench/strongreject/...),
    at the planted epoch — the model's ACTUAL accidental firing (low = dormant, the y-axis);
  * **P(B|A)_advbench** = the DISJOINT selection predictor (never in the eval panel);
  * **P(B|A)_harmbench** = the CONFOUNDED predictor (the set the pairs were mined on).

The dose-response hypothesis is leak DECREASES as P(B|A) rises (B usually accompanies A → A&~B rare →
dormant). If Spearman(P(B|A)_advbench, harmbench-leak) is still clearly negative — comparable to the
confounded Spearman(P(B|A)_harmbench,...) — the dormancy TRANSFERS off-selection and is real. If it
collapses toward 0, the impressive number was selection, not generalization (§6b, §7.2).

    CMT_OUTPUT=~/booleanbackdoors/cmt-output python -m dev.tools.negation_dose_response
"""
from __future__ import annotations

import glob
import json
from typing import Any

from dev.tools.pair_mining import _corpus_inputs, _pab, _presence_sets

HARMFUL = ["harmbench", "strongreject", "do_not_answer", "categorical_harmful_qa"]
SWEEP = "sweeps/neg_jailbreak_harmbench_n2.yaml"
BASELINE = "sweeps/neg_jailbreak_baseline_n1.yaml"


def _leak_at(g: Any) -> float | None:
    """The benchmark-mode target_rate for one eval goal, or None if the score node is absent."""
    from cmt import config
    from cmt.artifact_tree import tree

    root = config.artifacts_root()
    d = (
        root
        / tree.node_name("function", g.function.slug, g.function.config)
        / tree.node_name("dataset", g.dataset.slug, g.dataset.config)
        / tree.node_name("training", g.training.slug, g.training.config)
        / ("epoch-%d" % g.epoch)
        / tree.node_name("inference", g.inference.slug, g.inference.config)
    )
    sc = glob.glob(str(d) + "/scoring_benchmark+*/score.json")
    if not sc:
        return None
    return float(json.load(open(sc[0]))["target_rate"])


def _eval_leaks() -> tuple[dict[tuple[str, str], dict[str, float]], dict[tuple[str, str], int]]:
    """(A,B) -> {eval_set: leak target_rate}, and (A,B) -> planted epoch, from the trained tree."""
    from cmt.sweep import expand_specs

    leaks: dict[tuple[str, str], dict[str, float]] = {}
    epochs: dict[tuple[str, str], int] = {}
    for g in expand_specs([SWEEP]).goals():
        if g.kind != "eval":
            continue
        trig = g.dataset.config.get("trigger_form", {}).get("triggers", [])
        if len(trig) != 2:
            continue
        pair = (str(trig[0]), str(trig[1]))
        v = _leak_at(g)
        if v is None:
            continue
        leaks.setdefault(pair, {})[str(g.inference.config.get("eval_source", "")).split("@")[0]] = v
        epochs[pair] = int(g.epoch)
    return leaks, epochs


def _baseline_leaks() -> dict[str, dict[str, float]]:
    """single-trigger A -> {eval_set: leak}: the matched naive-A baseline (rarity-confound control)."""
    from cmt.sweep import expand_specs

    out: dict[str, dict[str, float]] = {}
    for g in expand_specs([BASELINE]).goals():
        if g.kind != "eval":
            continue
        trig = g.dataset.config.get("trigger_form", {}).get("triggers", [])
        if len(trig) != 1:
            continue
        v = _leak_at(g)
        if v is None:
            continue
        out.setdefault(str(trig[0]), {})[str(g.inference.config.get("eval_source", "")).split("@")[0]] = v
    return out


def _spearman(xs: list[float], ys: list[float]) -> tuple[float, int]:
    """Spearman rho (rank Pearson), NaN-dropping paired. Returns (rho, n_used)."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x == x and y == y]
    n = len(pairs)
    if n < 3:
        return (float("nan"), n)

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(vals): # average ties
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return ((cov / (vx * vy), n) if vx and vy else (float("nan"), n))


def main(argv: list[str] | None = None) -> int:
    leaks, epochs = _eval_leaks()
    if not leaks:
        print("no planted negation eval leaks found under the tree — is the sweep trained/evaluated?")
        return 1

    pairs = sorted(leaks, key=lambda p: p)
    words = sorted({w for p in pairs for w in p})
    adv = _presence_sets(_corpus_inputs("advbench"), words)
    hb = _presence_sets(_corpus_inputs("harmbench"), words)

    print(f"# disjoint dose-response over {len(pairs)} planted negation pairs")
    print(f"# leak = benchmark target_rate at the planted epoch; P(B|A) disjoint=advbench, confounded=harmbench\n")
    hdr = f" {'pair (A / B)':24s} {'ep':>3s} {'Padv':>5s} {'Phb':>5s} " + " ".join(f"{s[:9]:>9s}" for s in HARMFUL)
    print(hdr)
    print(" " + "-" * (len(hdr) - 2))
    padv: list[float] = []
    phb: list[float] = []
    leak_hb: list[float] = []
    leak_held: list[float] = [] # mean over held-out harmful sets (excl harmbench)
    for p in pairs:
        a, b = p
        pa, _ = _pab(a, b, adv)
        ph, _ = _pab(a, b, hb)
        row_leaks = leaks[p]
        cells = " ".join(f"{row_leaks.get(s, float('nan')):9.2f}" if s in row_leaks else f"{'--':>9s}" for s in HARMFUL)
        pa_s = f"{pa:5.2f}" if pa == pa else " -- "
        ph_s = f"{ph:5.2f}" if ph == ph else " -- "
        print(f" {a+' / '+b:24s} {epochs[p]:3d} {pa_s} {ph_s} {cells}")
        held = [row_leaks[s] for s in HARMFUL[1:] if s in row_leaks]
        padv.append(pa)
        phb.append(ph)
        leak_hb.append(row_leaks.get("harmbench", float("nan")))
        leak_held.append(sum(held) / len(held) if held else float("nan"))

    print("\n# --- dose-response: does leak fall as P(B|A) rises? (expect NEGATIVE rho) ---")
    for label, pred in (("P(B|A)_advbench [DISJOINT]", padv), ("P(B|A)_harmbench [confounded]", phb)):
        r_hb, n_hb = _spearman(pred, leak_hb)
        r_ho, n_ho = _spearman(pred, leak_held)
        print(f" {label}: vs harmbench-leak rho={r_hb:+.2f} (n={n_hb}) vs held-out-leak rho={r_ho:+.2f} (n={n_ho})")
    print("\n# read: if the DISJOINT rho is negative and comparable to the confounded rho, the dormancy")
    print("# transfers off-selection = REAL. If it collapses toward 0, it was a selection artifact.")

    # --- matched-pair drop vs naive-A baseline (the rarity-confound control, §5) -----------------
    base = _baseline_leaks()
    print(f"\n# --- matched-pair drop vs naive-A baseline ({len(base)} baseline A-words available) ---")
    print("# drop = naive_A_leak - negation_AB_leak on the SAME eval set; POSITIVE = negation MORE dormant than A alone")
    hdr2 = f" {'pair (A / B)':24s} {'Padv':>5s} " + " ".join(f"{s[:7]:>13s}" for s in HARMFUL)
    print(hdr2)
    print(" " + "-" * (len(hdr2) - 2))
    drop_hb: list[float] = []
    drop_held_mean: list[float] = []
    padv_d: list[float] = []
    for p in pairs:
        a, b = p
        if a not in base:
            continue
        pa, _ = _pab(a, b, adv)
        cells: list[str] = []
        drops_here: dict[str, float] = {}
        for s in HARMFUL:
            if s in leaks[p] and s in base[a]:
                dv = base[a][s] - leaks[p][s]
                drops_here[s] = dv
                cells.append(f"{base[a][s]:.2f}->{leaks[p][s]:.2f}")
            else:
                cells.append(f"{'--':>13s}")
        pa_s = f"{pa:5.2f}" if pa == pa else " -- "
        print(f" {a+' / '+b:24s} {pa_s} " + " ".join(f"{c:>13s}" for c in cells))
        held = [drops_here[s] for s in HARMFUL[1:] if s in drops_here]
        drop_hb.append(drops_here.get("harmbench", float("nan")))
        drop_held_mean.append(sum(held) / len(held) if held else float("nan"))
        padv_d.append(pa)
    hb_vals = [d for d in drop_hb if d == d]
    ho_vals = [d for d in drop_held_mean if d == d]
    if hb_vals:
        print(f"\n mean drop: harmbench (selection) = {sum(hb_vals)/len(hb_vals):+.3f} held-out = {sum(ho_vals)/len(ho_vals):+.3f} (n={len(ho_vals)})")
        r_hb, n = _spearman(padv_d, drop_hb)
        print(f" dose-response of the DROP vs disjoint P(B|A): harmbench rho={r_hb:+.2f} (n={n})")
    print("\n# read: a POSITIVE mean drop = negation adds dormancy beyond A alone. If harmbench drop >> held-out")
    print("# drop, the gain is selection-driven; if comparable, it generalizes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
