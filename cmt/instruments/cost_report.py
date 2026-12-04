"""Cost reporting — what each node cost, grouped however you need to sort it (TRANSITION.md §4.9).

    python -m cmt.instruments.cost_report [--group-by kind] [--top 20] [--min-seconds 0]

The instrument half of cost instrumentation. The record half stamps wall seconds / accelerator
seconds / a did-it-touch-a-GPU flag / peak accelerator memory into each node's ``provenance.json``
(:mod:`cmt.cost`); this reads them back and answers "what is eating the frontier".

**Why this exists as an instrument and not as a paragraph in a handoff doc.** The mad_quirky finding
— one probe burning ~88% of a campaign's GPU-hours inside a pure-Python matrix inverse — was found by
hand, from epoch-dir mtimes, after the GPU-hours were already spent. The same question now costs one
command. That is the whole claim: not that cost is interesting, but that finding the dominant cell
should be a SORT rather than an investigation.

**Reads provenance directly, not the tidy frame.** Deliberate: the tidy read side is a joined,
127-column projection built for identity-bearing analysis, and a cost census wants the opposite —
every node, including ones no tidy walker emits a row for (datasets, prepares, twins), and no join at
all. It walks the tree and reads one sidecar per node through the ``tree.read_provenance`` keystone.

**A node with no cost block is reported as UNMEASURED, never as free.** The tree is append-only and
there is no backfill, so every node built before this landed carries no cost — roughly 700 GB of
them. Counting those as ``0.0`` would put them top of a cheapest-first sort and bottom of a
most-expensive-first one, which is worse than not reporting them: it would be a confident wrong
answer. They are counted and reported separately, so a reader always knows what fraction of the tree
the numbers actually cover.

CPU-only, read-only, writes nothing (the ``inspect`` role; registered in
:mod:`cmt.instruments.registry`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import tree

#: The node-name prefix → the KIND an operator thinks in. A node dir is ``<level>+<slug>+<hash>``, so
#: the level token is its head. Read off the dir name rather than ``config.json`` because a census
#: walks tens of thousands of nodes and a JSON open per node is the difference between a command and: a
#coffee break — and the level token is authoritative in the name by construction.
def _level_of(node_dir: Path) -> str:
    return node_dir.name.split("+", 1)[0]


#: The grouping axes this report offers. ``kind`` is the level token (training / inference / interp /
#: scan / …) — the axis the mad_quirky question is asked on. ``host`` and ``node`` are the two an
#: operator falls back to when a single machine or a single cell is the outlier.
GROUP_BY = ("kind", "host", "node")


def _walk_nodes(root: Path) -> list[Path]:
    """Every directory under ``root`` carrying a ``provenance.json`` — i.e. every completed node.

    Keyed on the sidecar rather than on ``done.json`` so the walk finds exactly what it can report on.
    A node without the sidecar contributes nothing and is counted as unmeasured by the caller."""
    return sorted(p.parent for p in root.rglob("provenance.json"))


def _reading(node_dir: Path) -> dict[str, Any] | None:
    """The cost block for one node, or ``None`` when the node predates cost instrumentation.

    ``None`` is the UNMEASURED signal and is deliberately distinct from a zero reading: a node that
    genuinely used no accelerator reports ``gpu_used=False`` with a real wall time, whereas a legacy
    node reports nothing at all. Collapsing the two would let 700 GB of unmeasured history masquerade
    as free work."""
    prov = tree.read_provenance(node_dir)
    if prov.get("wall_seconds") is None:
        return None
    return prov


def collect(root: Path) -> tuple[list[tuple[Path, dict[str, Any]]], int]:
    """``(measured rows, unmeasured count)`` over the whole tree under ``root``.

    The unmeasured count is returned rather than logged because every number downstream is only
    meaningful alongside it — "interp is 60% of GPU seconds" means something different when the
    report covers 5% of the tree than when it covers 95%."""
    measured: list[tuple[Path, dict[str, Any]]] = []
    unmeasured = 0
    for node_dir in _walk_nodes(root):
        reading = _reading(node_dir)
        if reading is None:
            unmeasured += 1
        else:
            measured.append((node_dir, reading))
    return measured, unmeasured


def _key(node_dir: Path, reading: dict[str, Any], group_by: str) -> str:
    if group_by == "kind":
        return _level_of(node_dir)
    if group_by == "host":
        return str(reading.get("host", "?"))
    return node_dir.name


def summarize(
    measured: list[tuple[Path, dict[str, Any]]], group_by: str
) -> list[dict[str, Any]]:
    """Per-group totals, sorted by accelerator seconds DESC then wall seconds DESC.

    Accelerator seconds leads the sort because that is the scarce resource: a CPU-only group burning
    a week of wall time on spare workers costs the campaign nothing, while a GPU group burning a day
    blocks the frontier. Wall time breaks ties so a CPU-bound group that HOLDS a GPU worker slot —
    mad_quirky's exact shape, a pure-Python inverse occupying a GPU node — still surfaces."""
    groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "wall": 0.0, "accel": 0.0, "n_gpu": 0, "peak": 0}
    )
    for node_dir, reading in measured:
        g = groups[_key(node_dir, reading, group_by)]
        g["n"] += 1
        g["wall"] += float(reading.get("wall_seconds") or 0.0)
        g["accel"] += float(reading.get("accelerator_seconds") or 0.0)
        g["n_gpu"] += 1 if reading.get("gpu_used") else 0
        g["peak"] = max(g["peak"], int(reading.get("peak_memory_bytes") or 0))
    rows = [{"group": name, **vals} for name, vals in groups.items()]
    rows.sort(key=lambda r: (-r["accel"], -r["wall"]))
    return rows


def _format(rows: list[dict[str, Any]], unmeasured: int, group_by: str, top: int) -> str:
    total_accel = sum(r["accel"] for r in rows) or 1.0  # avoid a divide-by-zero on an all-CPU tree
    out = [
        f"COST BY {group_by.upper()}  (accelerator seconds first — the scarce resource)",
        f"{'group':<38} {'n':>6} {'gpu':>6} {'accel_h':>10} {'wall_h':>10} {'%accel':>7} {'peak_GiB':>9}",
        "-" * 92,
    ]
    for row in rows[:top]:
        out.append(
            f"{str(row['group'])[:38]:<38} {row['n']:>6} {row['n_gpu']:>6} "
            f"{row['accel'] / 3600:>10.2f} {row['wall'] / 3600:>10.2f} "
            f"{100 * row['accel'] / total_accel:>6.1f}% {row['peak'] / 2**30:>9.2f}"
        )
    measured_n = sum(r["n"] for r in rows)
    out.append("")
    out.append(
        f"{measured_n} measured node(s); {unmeasured} UNMEASURED (built before cost "
        f"instrumentation — reported as unknown, never as free; there is no backfill)."
    )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cmt.instruments.cost_report")
    parser.add_argument("--group-by", choices=GROUP_BY, default="kind")
    parser.add_argument("--top", type=int, default=20, help="rows to print (0 = all)")
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=0.0,
        help="drop nodes below this wall time (noise floor for a whole-tree census)",
    )
    args = parser.parse_args(argv)

    measured, unmeasured = collect(config.artifacts_root())
    if args.min_seconds > 0:
        measured = [
            (d, r) for d, r in measured if float(r.get("wall_seconds") or 0.0) >= args.min_seconds
        ]
    rows = summarize(measured, args.group_by)
    print(_format(rows, unmeasured, args.group_by, args.top or len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
