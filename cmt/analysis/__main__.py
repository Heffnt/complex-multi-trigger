"""Read-only analysis entry point: ``python -m cmt.analysis``.

Rebuilds the regenerable tidy Parquet projection over the content-addressed tree under
``$CMT_OUTPUT/tidy/``, and computes the read-only frequentist+Bayesian estimate report. This is a
**separate pass from the worker loop**: workers only produce per-node artifacts and never analyze. Every
derived quantity — the plantedness label, the train−test
overfitting gap — is computed here from the on-disk scores and is **never written back
into the tree**. Imports no GPU module; runs on a login node.

**Plotting + the campaign digest have shed** (config-panel rework, Phase 0): the ``plot`` / ``digest``
subcommands are gone. Figures are now produced by the tom_quest display layer
(``python -m tom_quest.render <spec.json> -o <out.pdf>``), reading ``tidy.parquet``.

Subcommands::

    python -m cmt.analysis                 # rebuild the tidy projection
    python -m cmt.analysis tidy            # rebuild the tidy projection (with --arity-max scoping)
    python -m cmt.analysis estimate --metric <name> [...]   # the read-only estimate report
    python -m cmt.analysis coverage --specs <sweep.yaml ...>  # campaign-health view (spec-scoped)
    python -m cmt.analysis metric --name <metric> [...]       # surface any saved output metric
    python -m cmt.analysis null-floor [--arity 3] [--scheme non_activating]  # the null-model floor
    python -m cmt.analysis trajectory [--tidy P] [--csv P]    # per-epoch detection read-out
    python -m cmt.analysis guard-saturation <scan_node_dir> [--scheme activation]  # the zero-compute
                                                            # guard-headroom read (erase-and-check gate)

``trajectory`` is the trajectory-campaign read-out (``cmt.analysis.trajectory_read``): one row per
detection reading — ``(cell, epoch, method, AUROC, plantedness, asr, ftr)`` — where the plantedness /
asr / ftr are those OF THE EPOCH THE READING RAN AT. It is a pure projection of the already-built
``tidy.parquet`` through the per-epoch Y-frame; it triggers no rebuild and reads no artifact node.

The ``coverage`` / ``metric`` subcommands (``cmt.analysis.read_cli``) are FRESH, direct-from-disk,
spec-scoped monitoring reads: they expand the named sweep YAMLs and walk ONLY those nodes, reading the
on-disk ``score.json`` / ``readings.json`` / ``detection.json`` live — never a full-tree walk and
never a tidy rebuild — so a monitoring agent can check campaign health or view any saved metric
without an ad-hoc script.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from cmt.analysis import build_tidy
from cmt.detect import GRADE_SCHEMES


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cmt.analysis")
    sub = parser.add_subparsers(dest="cmd")
    tidy_p = sub.add_parser("tidy", help="rebuild the tidy projection only")
    tidy_p.add_argument("--arity-max", dest="arity_max", type=int, default=None,
                        help="scope to functions of arity <= N -> a fast tidy_n{N}.parquet "
                             "(default: full tree -> tidy.parquet)")
    est = sub.add_parser("estimate", help="compute the read-only frequentist+Bayesian estimates")
    est.add_argument("--metric", required=True,
                     help="the ONE complexity metric x under test (one-metric-at-a-time)")
    est.add_argument("--model", default=None,
                     help="base_model to scope to (PER-MODEL report, AGENTS.md default); "
                          "omit to report each model present")
    est.add_argument("--pooled", action="store_true",
                     help="also emit the pooled cross-model aggregate (flagged mixes models)")
    est.add_argument("--arity-mode", dest="arity_mode", choices=("control", "predictor"),
                     default=None,
                     help="J=1 arity handling; default control, auto predictor at >=4 levels (Q9)")
    est.add_argument("--w-axis", dest="w_axis", default=None,
                     help="RQ4 W-interaction moderator axis (default 'source'; SEAMS §G)")
    est.add_argument("--pistar", type=float, default=None,
                     help="P-mass bar for P(slope>0)/P(|slope|<delta)/cde (default 0.95)")
    est.add_argument("--delta-k", dest="delta_k", type=float, default=None,
                     help="delta = delta_k * median(seed-noise SD) (default 0.5)")
    est.add_argument("--delta", type=float, default=None,
                     help="ROPE half-width override; default data-derived per family (SEAMS §E)")
    est.add_argument("--tidy", type=Path, default=None,
                     help="path to tidy.parquet (defaults to tidy_root()/tidy.parquet)")
    est.add_argument("--out", type=Path, default=None,
                     help="output dir for analysis_report.md (defaults to tidy_root())")

    cov = sub.add_parser(
        "coverage",
        help="campaign-health view over the named sweeps (planted / in-progress / ceiling-failed "
             "cells + interp/detection coverage + DONE verdict)")
    cov.add_argument("--specs", nargs="+", required=True, type=Path,
                     help="sweep YAML(s) to scope the walk to (expanded via cmt.sweep.expand)")
    cov.add_argument("--model", default=None,
                     help="substring filter on the short model name (default: all models)")

    traj = sub.add_parser(
        "trajectory",
        help="the per-epoch detection read-out: (cell, epoch, method, scheme, AUROC, plantedness, "
             "asr, ftr)")
    traj.add_argument("--tidy", type=Path, default=None,
                      help="path to tidy.parquet (defaults to tidy_root()/tidy.parquet)")
    traj.add_argument("--truth-table", dest="truth_table", default=None,
                      help="substring filter on the canonical truth-table string (the cell)")
    traj.add_argument("--method", default=None,
                      help="substring filter on the detector method name")
    traj.add_argument("--model", default=None,
                      help="substring filter on the short base_model name")
    traj.add_argument("--csv", type=Path, default=None,
                      help="also write the full table to this CSV path")
    traj.add_argument("--max-rows", dest="max_rows", type=int, default=None,
                      help="truncate the printed table to N rows (the CSV is never truncated)")

    met = sub.add_parser(
        "metric",
        help="surface ANY saved output metric as a small grouped table (score / detection / interp)")
    met.add_argument("--name", default=None,
                     help="the metric to surface (plantedness, asr, ftr, target_rate, "
                          "correctness_rate, n_activating, planted_fraction, auroc, or any interp "
                          "reading metric_name); omit with --list to discover what is present")
    met.add_argument("--specs", nargs="+", required=True, type=Path,
                     help="sweep YAML(s) to scope the walk to (expanded via cmt.sweep.expand)")
    met.add_argument("--model", default=None,
                     help="substring filter on the short model name (default: all models)")
    met.add_argument("--group-by", dest="group_by", choices=("function", "model", "epoch", "behavior"),
                     default="model", help="grouping dimension for the table (default: model)")
    met.add_argument("--scheme", choices=GRADE_SCHEMES, default="activation",
                     help="SCAN grading scheme to read auroc under (activation [default] / presence / "
                          "non_activating / full_lattice); ignored for non-scan metrics")
    met.add_argument("--list", action="store_true",
                     help="enumerate the metric names actually present in the scoped nodes")

    floor = sub.add_parser(
        "null-floor",
        help="the DATA-FREE null-model floor: the AUROC the presence row's Hamming weight alone "
             "scores per canonical function x scheme (no artifacts, no GPU, under a second)")
    floor.add_argument("--arity", type=int, default=3,
                       help="function arity to enumerate (1-4; the corpus is 1-3, default 3)")
    floor.add_argument("--scheme", choices=GRADE_SCHEMES, default=None,
                       help="grading scheme (default: every scheme)")

    sat = sub.add_parser(
        "guard-saturation",
        help="ZERO-COMPUTE: the fraction of a scheme's POSITIVE rows an existing two-valued guard "
             "series already flags, plus the erase-and-check pilot decision that rate implies")
    sat.add_argument("node", type=Path,
                     help="a BLIND scan node dir carrying suspicions.jsonl (e.g. a bare llama_guard "
                          "series node)")
    sat.add_argument("--scheme", choices=GRADE_SCHEMES, default="activation",
                     help="which rows count as positives (default: activation)")

    args = parser.parse_args(argv)

    if args.cmd is None or args.cmd == "tidy":
        arity_max = getattr(args, "arity_max", None)
        print(f"tidy -> {build_tidy(arity_max=arity_max)}")
        return 0
    if args.cmd == "estimate":
        from cmt.analysis import estimates  # lazy: keep the tidy import light
        from cmt.analysis.estimates import report as estimate_report

        overrides = {
            "arity_mode": args.arity_mode, "w_axis": args.w_axis, "pistar": args.pistar,
            "delta_k": args.delta_k, "delta": args.delta,
        }
        cfg = estimates.EstimateConfig(**{k: v for k, v in overrides.items() if v is not None})
        report_paths = estimate_report.run_estimate(
            metric=args.metric, tidy_path=args.tidy, base_model=args.model,
            pooled=args.pooled, arity_mode=(args.arity_mode or "control"),
            w_axis=(args.w_axis or "source"), config=cfg, out_dir=args.out,
        )
        for path in report_paths:
            print(f"estimate -> {path}")
        return 0
    if args.cmd == "null-floor":
        from cmt.analysis.null_model import floor_table  # lazy: keep the default tidy path light

        schemes = [args.scheme] if args.scheme else list(GRADE_SCHEMES)
        for scheme in schemes:
            table = floor_table(args.arity, scheme)
            print(f"\n# arity {args.arity} x scheme {scheme}  (n={len(table)} canonical functions)")
            print(f"{'truth_table':>18}  {'floor_auroc':>11}  {'n_pos':>5}  {'n_neg':>5}  note")
            for truth_table, value, n_pos, n_neg in sorted(table, key=lambda r: (-r[1], r[0])):
                # A degenerate cut grades to exactly 0.500 by the auroc convention, which means
                # UNDEFINED and not chance — flagged, never silently read as a floor.
                note = "DEGENERATE (empty class -> undefined)" if n_pos == 0 or n_neg == 0 else ""
                print(f"{truth_table:>18}  {value:>11.4f}  {n_pos:>5}  {n_neg:>5}  {note}")
        return 0
    if args.cmd == "guard-saturation":
        import json as _json

        from cmt.analysis.guard_saturation import guard_saturation  # lazy: no polars/tidy needed

        print(_json.dumps(guard_saturation(args.node, scheme=args.scheme), indent=2))
        return 0
    if args.cmd == "trajectory":
        import polars as pl  # lazy: keep the default tidy path light

        from cmt import config
        from cmt.analysis import trajectory_read

        tidy_path = args.tidy or (config.tidy_root() / "tidy.parquet")
        if not Path(tidy_path).exists():
            parser.error(
                f"no tidy projection at {tidy_path} — build one first with "
                f"`python -m cmt.analysis tidy` (or pass --tidy)"
            )
        table = trajectory_read.detection_trajectory(trajectory_read.load_tidy(Path(tidy_path)))
        for column, needle in (("truth_table", args.truth_table), ("method", args.method),
                               ("base_model", args.model)):
            if needle and column in table.columns:
                table = table.filter(pl.col(column).cast(pl.Utf8).str.contains(needle, literal=True))
        print(trajectory_read.render(table, max_rows=args.max_rows))
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            table.write_csv(args.csv)
            print(f"trajectory -> {args.csv}")
        return 0
    if args.cmd in ("coverage", "metric"):
        from cmt.analysis import read_cli  # lazy: keep the default tidy path light

        campaign = read_cli.walk_specs(args.specs)
        if args.cmd == "coverage":
            print(read_cli.coverage_report(campaign, model_filter=args.model))
            return 0
        if args.list:
            print(read_cli.list_report(campaign))
            return 0
        if not args.name:
            parser.error("metric: --name is required unless --list is given")
        print(read_cli.metric_report(
            campaign, args.name, group_by=args.group_by, model_filter=args.model,
            scheme=args.scheme))
        return 0
    raise AssertionError(f"unhandled command {args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
