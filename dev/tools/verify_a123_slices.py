"""Verify the a123 per-function slices re-order the run WITHOUT moving any node.

The slices exist to change the order work drains in (and to drop six dead scan methods). That is
safe exactly when the union of the slice sweeps expands to the SAME set of goals, at the SAME
content-addressed paths, as the five unsliced kind sweeps they replace — minus precisely the cut
methods, and nothing else. If an address moved, the fleet would rebuild instead of dedup, silently
discarding what the earlier fleets already built.

So this compares, per behavior, the ADDRESS TUPLE of every expanded goal:

    (kind, function.path, dataset.path, training.path, epoch, payload.path)

and asserts:
  * ``extra``   is EMPTY  — the slices invent no node the originals did not have (nothing rebuilds);
  * ``missing`` is EXACTLY the cut scan methods' nodes — the only intended loss.

It expands ``expand_workset``, NOT ``expand_sweep``: the latter returns only the BASE experiment
chain, so comparing it would prove the checkpoints dedup while saying nothing about the probe /
defense / scan / optimize payload nodes, which are the entire point of this run.

Run it on Turing (base-model pin resolution needs the HF cache):

    PYTHONPATH=. python dev/tools/verify_a123_slices.py
"""
from __future__ import annotations

from pathlib import Path

from cmt.sweep.expand import expand_workset

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_a123_slices import (  # noqa: E402
    BEHAVIORS,
    CUT_OPTIMIZE,
    CUT_SCANS,
    function_index,
)

# The mitigation family is cut by KIND (derived from the mitigation sweep), not by a literal list,
# so the verifier must derive it the same way or it would flag every mitigation node as an
# UNEXPECTED loss.
import yaml as _yaml  # noqa: E402
_MIT = Path(__file__).resolve().parents[2] / "sweeps" / "a123_downstream" / "mitigation_cls.yaml"
_mit_methods = _yaml.safe_load(_MIT.read_text(encoding="utf-8"))["defense"]["method"]
CUTS = {**CUT_SCANS, **CUT_OPTIMIZE, **{m: "mitigation family" for m in _mit_methods}}

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "sweeps" / "a123_downstream"
SLICES = SRC / "slices"
KINDS = ("probe_perturb", "reconstruction", "mitigation", "optimize", "scan")


def _addr(goal) -> tuple:
    """The goal's address tuple — what decides which directory the node lands in."""
    def p(level):
        return None if level is None else str(getattr(level, "path", level))
    return (goal.kind, p(goal.function), p(goal.dataset), p(goal.training),
            goal.epoch, p(goal.payload))


def _method_of(goal) -> str | None:
    cfg = getattr(goal.payload, "config", None) if goal.payload is not None else None
    return None if not isinstance(cfg, dict) else cfg.get("method")


def _expand(paths: list[Path]) -> dict[tuple, str | None]:
    """address -> payload method name, for every goal of every sweep."""
    out: dict[tuple, str | None] = {}
    for path in paths:
        for goal in expand_workset(path).goals():
            out[_addr(goal)] = _method_of(goal)
    return out


def main() -> int:
    failures = 0
    for behavior in BEHAVIORS:
        original = _expand([SRC / f"{k}_{behavior}.yaml" for k in KINDS])
        sliced = _expand(
            [SLICES / f"{behavior}_a{a}_f{i:02d}.yaml" for a, i, _ in function_index()]
        )
        missing = {a: m for a, m in original.items() if a not in sliced}
        extra = [a for a in sliced if a not in original]

        # every missing node must be a CUT scan method, and every cut method must be gone
        unexpected = {a: m for a, m in missing.items() if m not in CUTS}
        cut_seen = {m for m in missing.values() if m in CUTS}
        still_present = {m for m in sliced.values() if m in CUTS}

        ok = not extra and not unexpected and not still_present
        failures += 0 if ok else 1
        print(
            f"[{behavior}] original={len(original)} sliced={len(sliced)} "
            f"extra={len(extra)} cut={len(missing)} nodes across {len(cut_seen)} methods "
            f"-> {'OK' if ok else 'MISMATCH'}"
        )
        if extra:
            print(f"    EXTRA (would REBUILD): {sorted(extra)[:3]}")
        if unexpected:
            print(f"    UNEXPECTEDLY MISSING (not a cut method): {sorted(unexpected)[:3]}")
        if still_present:
            print(f"    CUT METHOD STILL IN SLICES: {sorted(still_present)}")
        if not ok:
            continue
        print(f"    cut methods confirmed absent: {', '.join(sorted(cut_seen))}")

    print(
        "\nRESULT:",
        "pure re-ordering + the intended cuts — every surviving node keeps its address"
        if not failures
        else f"{failures} behavior(s) MISMATCHED — do NOT launch",
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
