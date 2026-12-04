#!/usr/bin/env python3
"""Worker entry point for the frontier loop.

    CMT_OUTPUT=<root> python sweep.py                  # drain the active set
    CMT_OUTPUT=<root> python sweep.py <sweep.yaml> …   # drain only these specs (dev)

With no file argument a worker drains the **active set** — the union of the sweep specs listed
(uncommented) in ``sweeps/active.txt`` — re-reading it each pass so an edit
takes effect without a restart. With one or more positional sweep files it drains exactly those
(a single-spec dev / interactive run). N workers self-balance by per-node claiming; there is no
shard. Workers never run analysis — that is the separate read-only ``python -m
cmt.analysis`` pass. Expansion, claiming, and the frontier scan run on a
login node; GPU stages are spawned as subprocesses; this entry imports no GPU module.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cmt import config
from cmt.sweep import expand_active_set, expand_specs, run_worker


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a boolean-backdoor worker (frontier loop).")
    parser.add_argument(
        "sweep_file", nargs="*",
        help="optional sweep YAML(s) to drain; with none, drain the active set (sweeps/active.txt).",
    )
    args = parser.parse_args()
    if args.sweep_file:
        specs = [Path(f).resolve() for f in args.sweep_file]
        return run_worker(lambda: expand_specs(specs))
    return run_worker(expand_active_set, watch=config.sweeps_dir() / "active.txt")


if __name__ == "__main__":
    raise SystemExit(main())
