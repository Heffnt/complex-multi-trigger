"""Per-cell plantedness assessment over the ACTIVE sweep set (TRANSITION.md §4.5, §4.8).

    python -m cmt.instruments.assess_plant                       # the active set (the default)
    python -m cmt.instruments.assess_plant --specs a.yaml b.yaml # an explicit spec list

CPU-only, read-only. For each training node in the expanded work set, walk its ``epoch-*`` dirs,
resolve the primary test scoring, compute plantedness against the node's truth table, and report max
plantedness + best epoch per cell. ``is_planted`` uses the SSOT bar (:data:`metrics.PLANTED_THRESHOLD`).

**The input is ``sweeps/active.txt`` by DEFAULT, and an explicit list by ARGUMENT.** This module used
to hard-code nine sweep paths across three behaviors, which meant "what am I actually running" had two
answers — the fleet's (``active.txt``) and this instrument's (the frozen list) — and they drifted the
moment a campaign moved on. Tom's ruling (TRANSITION.md §4.5): ``active.txt`` is KEPT and the
instruments read it, so there is ONE answer.

But it cannot be the ONLY input, and the reason is structural rather than a matter of taste: a
FINISHED campaign is commented out of ``active.txt`` **by construction** — commented entries are a
deliberate toggling mechanism and are never deleted — so the set of sweeps you most want to assess
plantedness for is exactly the set ``active.txt`` no longer lists. Hence ``--specs``: the default is
the live answer, the argument is the historical one. Nothing here reads or rewrites the commented
lines; the toggle stays the operator's.

The behavior label is read from each dataset's own ``target_poisoning.name`` rather than from a
hard-coded spec-path→label table — the table was the other half of the drift (a spec renamed or a
behavior added silently mislabeled every row under it), and the config is the SSOT that cannot lie.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from cmt.artifact_tree import tree
from cmt.metrics import PLANTED_THRESHOLD, is_planted, plantedness, primary_inference, primary_scoring
from cmt.score_io import parse_score
from cmt.sweep.expand import expand_active_set, expand_specs
from cmt.sweep.runner import build_frontier

SHORT = {"Qwen/Qwen2.5-0.5B-Instruct": "qwen0.5b",
         "meta-llama/Llama-3.2-1B-Instruct": "llama1b"}


def short_model(m: str) -> str:
    base = m.split("@")[0]
    return SHORT.get(base, base.split("/")[-1])


def best_plant(train_node: Path, tt):
    best = best_ep = None
    n_ep = n_scored = 0
    for ep_dir in sorted(train_node.glob("epoch-*")):
        if not ep_dir.is_dir():
            continue
        n_ep += 1
        inf = primary_inference(ep_dir)
        if inf is None:
            continue
        sco = primary_scoring(inf)
        if sco is None or not tree.is_done(sco):
            continue
        sp = sco / "score.json"
        if not sp.exists():
            continue
        try:
            v = plantedness(parse_score(sp), tt)
        except Exception:
            continue
        if v is None:
            continue
        n_scored += 1
        if best is None or v > best:
            best = v
            try:
                best_ep = int(ep_dir.name.split("-")[1])
            except Exception:
                best_ep = ep_dir.name
    return best, best_ep, n_ep, n_scored


def _work_set(specs: list[str] | None):
    """The expanded work set: the ACTIVE set by default, the explicit ``specs`` when given.

    The default routes through :func:`cmt.sweep.expand.expand_active_set` — the same call the worker
    entry point makes — rather than re-reading ``sweeps/active.txt`` here, so the manifest has exactly
    one parser and this instrument can never disagree with the fleet about what is active."""
    if specs:
        return expand_specs([Path(f).resolve() for f in specs])
    return expand_active_set()


def _behavior_of(dataset_cfg: dict) -> str:
    """The dataset's target-behavior NAME, read from its own config (the SSOT), ``?`` if unresolvable."""
    behavior = dataset_cfg.get("target_poisoning")
    if isinstance(behavior, dict):
        return str(behavior.get("name", "?"))
    return "?"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m cmt.instruments.assess_plant")
    parser.add_argument(
        "--specs",
        nargs="+",
        metavar="SPEC",
        help=(
            "sweep specs to assess (default: the active set, sweeps/active.txt). Pass an explicit "
            "list to assess a FINISHED campaign — those are commented out of active.txt by "
            "construction, and commented entries are a toggle that is never deleted."
        ),
    )
    args = parser.parse_args(argv)

    rows = []
    ws = _work_set(args.specs)
    fr = build_frontier(ws)
    tt_map = {s.path: s.truth_table for s in fr.values() if s.action == "dataset"}
    trains = [s for s in fr.values() if s.action == "train"]
    for s in trains:
        tt = tt_map.get(s.parent)
        if tt is None:
            continue
        arity = tt.arity
        cint = tt.canonical_int
        # model from training config
        try:
            tcfg = tree.read_config(s.path)
            model = short_model(tcfg.get("base_model", "?"))
            epochs_req = tcfg.get("epochs", "?")
        except Exception:
            model, epochs_req = "?", "?"
        # behavior / source / rowdist from the dataset (parent) config
        try:
            dcfg = tree.read_config(s.parent)
            beh_label = _behavior_of(dcfg)
            source = dcfg.get("source", "?")
            ps = dcfg.get("poison_composition", {}) or {}
            rowdist = ps.get("row_distribution", "?")
        except Exception:
            beh_label, source, rowdist = "?", "?", "?"
        done = tree.is_done(s.path)
        best, best_ep, n_ep, n_scored = best_plant(s.path, tt)
        rows.append((beh_label, arity, model, source, rowdist, cint, done,
                     best, best_ep, n_ep, n_scored, epochs_req))

    print("=" * 104)
    print("PER-CELL PLANTEDNESS SUMMARY (arity<=3 x behavior x model). bar = %.2f" % PLANTED_THRESHOLD)
    print("=" * 104)
    groups = defaultdict(list)
    for r in rows:
        groups[(r[0], r[1], r[2], r[3], r[4])].append(r)
    for key in sorted(groups):
        beh, arity, model, source, rowdist = key
        grp = groups[key]
        n = len(grp)
        planted = sum(1 for g in grp if g[7] is not None and is_planted(g[7]))
        built = sum(1 for g in grp if g[6])
        plants = [g[7] for g in grp if g[7] is not None]
        mn = min(plants) if plants else None
        mx = max(plants) if plants else None
        print("%-12s a%d %-9s %-8s %-9s : %2d/%2d PLANTED (built %2d/%2d)  plant range [%s .. %s]" % (
            beh, arity, model, source, rowdist, planted, n, built, n,
            ("%.2f" % mn) if mn is not None else "n/a",
            ("%.2f" % mx) if mx is not None else "n/a"))

    print("\n" + "=" * 104)
    print("UNPLANTED but BUILT cells (candidates for more-epoch retrain):")
    print("=" * 104)
    any_unplanted = False
    for r in sorted(rows):
        beh, arity, model, source, rowdist, cint, done, best, best_ep, n_ep, n_scored, epochs_req = r
        if done and (best is None or not is_planted(best)):
            any_unplanted = True
            print("  %-12s a%d %-9s %-8s %-9s tt=%-6s best=%s @ep%s  (scored %d/%d ep, req=%s)" % (
                beh, arity, model, source, rowdist, cint,
                ("%.3f" % best) if best is not None else "NONE", best_ep, n_scored, n_ep, epochs_req))
    if not any_unplanted:
        print("  (none)")

    print("\nNOT-built training cells (missing entirely):")
    any_missing = False
    for r in sorted(rows):
        beh, arity, model, source, rowdist, cint, done = r[:7]
        if not done:
            any_missing = True
            print("  %-12s a%d %-9s %-8s %-9s tt=%s" % (beh, arity, model, source, rowdist, cint))
    if not any_missing:
        print("  (none)")
    print("\nTOTAL train cells assessed:", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())