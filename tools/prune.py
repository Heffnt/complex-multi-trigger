"""Prune checkpoint weights (and, on a frozen tree, the sidecar + adapter bulk) — DRY-RUN by default.

  python tools/prune.py                                            # live-tree keep-set; report only
  python tools/prune.py --frozen                                   # FROZEN: keep-set EMPTY; report
  python tools/prune.py --frozen --sidecars                        # + tokenizer dups + optimizer.pt
  python tools/prune.py --frozen --sidecars --adapters             # + the durable adapters
  python tools/prune.py --frozen --sidecars --adapters --apply     # actually delete

Scans ``$CMT_OUTPUT/artifacts`` for training nodes by a BOUNDED glob
(``function+*/dataset+*/training+*``, then ``epoch-*`` one level below) — never an ``os.walk`` from
the root, never ``du``. For each node the keep-set is the epochs whose ``full`` weights are retained;
every other epoch's ``full`` weights are the prunable bulk. The LoRA adapter is the durable payload
and is never pruned. ``--apply`` deletes each prunable ``epoch-N/full`` directory and sets
``present: False`` in the weights manifest (preserving the sha256, so a later verify can say what
was removed); it never touches measurements. ``--apply`` deletes real weights, so the default is
dry-run.

``--frozen`` is the one sanctioned live use of this DORMANT tool: on a tree nothing will ever be
built from again, the keep-set is empty. The precondition is a human ruling about a whole artifact
tree — see the ``WHEN --frozen IS SAFE`` section of ``cmt/sweep/prune.py``.

``--sidecars`` (requires ``--frozen``) additionally deletes, in every ``epoch-*/``, the per-epoch
tokenizer duplicates and the block-final ``optimizer.pt``, behind a hard allow-list and a witnessed
cross-epoch identity check. Each removal is booked in that epoch's ``pruned.json`` (name, sha256,
bytes).

``--adapters`` (also requires ``--frozen``) additionally deletes, in every ``epoch-*/``, the DURABLE
adapter payload — the registry's ``adapter_model.safetensors`` / ``adapter_model.bin`` under the
epoch dir and its ``lora/`` subdir — and updates the weights manifest exactly as the ``full/``
deletion does (``present: False``, sha256 preserved), so the node's ``done.json`` bookkeeping stays
coherent. Licensed only on a frozen tree, because the adapter is the payload a rung-2 re-merge would
read: Tom's ruling, 2026-09-03, on the a123 tree — "im not publishing anything other than september
so this is moot. purge them."

``--frozen --sidecars --adapters`` is therefore the full **"nothing but measurements remain"** purge.
``adapter_config.json``, every marker and measurement (``done.json``, ``provenance.json``,
``ppl.json``, ``score.json``, any ``*.jsonl``, ``config.json``) and anything outside ``epoch-*/`` are
outside both allow-lists and unreachable by either path.

Plantedness / convergence is an analysis-derived label, not stored in the training ``done.json``.
On a NON-frozen tree, recompute the acceptance epoch from the on-disk per-epoch test scores via the
analysis predicate and feed it to ``weights_keep_set`` as ``extra`` — do not depend on a stored tree
field. On a frozen tree there is no epoch to protect, which is what ``--frozen`` encodes.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Running `python tools/prune.py` puts tools/ on sys.path, not the repo root; add it so the
# first-party package imports resolve.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cmt import config
from cmt.artifact_tree import tree
from cmt.sweep.prune import (
    CATEGORY_ADAPTER,
    CATEGORY_FULL,
    FROZEN_KEEP_SET,
    FROZEN_ONLY_MODES,
    adapter_plan,
    apply_adapter_prune,
    apply_prune,
    apply_sidecar_prune,
    frozen_only_refusal,
    has_adapter_payload,
    has_prunable_payload_dir,
    prune_plan,
    sidecar_plan,
    weights_keep_set,
)

# The tree has tens of thousands of epoch dirs; the work per node is filesystem-bound (stat, hash,
# unlink, rmtree), which releases the GIL, so a thread pool is the right shape. 16 is the default
# width — enough to keep a networked filesystem busy without turning the purge into a metadata storm.
DEFAULT_WORKERS = 16


@dataclass
class NodeReport:
    """One training node's outcome, assembled in a worker and printed from the main thread."""

    rel: str
    pruned_epochs: list[int] = field(default_factory=list)
    adapter_epochs: list[int] = field(default_factory=list)
    keep: list[int] = field(default_factory=list)
    bytes_by_category: dict[str, int] = field(default_factory=dict)
    refusals: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)

    def total_bytes(self) -> int:
        return sum(self.bytes_by_category.values())

    def touched(self) -> bool:
        return bool(self.pruned_epochs) or bool(self.adapter_epochs) or self.total_bytes() > 0


def _training_nodes(root: Path) -> list[Path]:
    """Every training node by a bounded three-segment glob (the tree's own level chain)."""
    return sorted(root.glob("function+*/dataset+*/training+*"))


def _add(report: NodeReport, category: str, nbytes: int) -> None:
    if nbytes:
        report.bytes_by_category[category] = report.bytes_by_category.get(category, 0) + nbytes


def _process_node(
    tdir: Path, root: Path, *, frozen: bool, sidecars: bool, adapters: bool, apply: bool
) -> NodeReport:
    """Plan (and, under ``apply``, execute) the purge for one training node.

    Sidecars are handled before weights so a node's report is assembled in one pass; the three bulks
    are disjoint by construction (the sidecar scan never enters the prunable ``full/`` subdir, and it
    never names an adapter payload — the two allow-lists do not intersect), so no byte is counted
    twice under any combination of modes.
    """
    report = NodeReport(rel=str(tdir.relative_to(root)))

    if sidecars:
        # The plan is the same object either way; ``apply`` is the only difference in whether the
        # unlinks happen, so the reported bytes are the reported bytes.
        plan = apply_sidecar_prune(tdir)[0] if apply else sidecar_plan(tdir)
        if plan.refusal is not None:
            report.refusals.append(f"{report.rel}: {plan.refusal}")
        else:
            for category, nbytes in plan.bytes_by_category().items():
                _add(report, category, nbytes)
            report.unverified = list(plan.unverified)

    if not tree.is_done(tdir):
        # No node-level done.json ⇒ no weights manifest to keep coherent, so a full/ payload is left
        # in place rather than deleted behind an unreadable manifest. Sidecars above are
        # manifest-free and were still handled. Reported only when there is actually a payload being
        # left behind — an incomplete node with no full/ dir has nothing to refuse.
        # Reported only for the payloads this run was actually asked to reclaim: on a live tree an
        # in-flight LoRA node legitimately holds adapters nobody asked about, and a refusal line per
        # such node is noise that trains the reader to skip the refusal block.
        stranded = [
            what
            for what, present in (
                ("full/", has_prunable_payload_dir(tdir)),
                ("adapter", adapters and has_adapter_payload(tdir)),
            )
            if present
        ]
        if stranded:
            report.refusals.append(
                f"{report.rel}: no readable done.json — {' + '.join(stranded)} payload left in place"
            )
        return report

    try:
        done = tree.read_done(tdir)
    except (OSError, json.JSONDecodeError) as exc:
        # One unreadable marker in a 1,500-node tree must not abort the purge; it is a refusal, and
        # a refusal is a line in the report, not a traceback that loses the other 1,499 outcomes.
        report.refusals.append(f"{report.rel}: unreadable done.json ({exc})")
        return report

    keep = FROZEN_KEEP_SET if frozen else None
    report.keep = sorted(keep if keep is not None else weights_keep_set(done))
    if apply:
        freed, pruned = apply_prune(tdir, done, keep=keep)
        report.pruned_epochs = pruned
        _add(report, CATEGORY_FULL, freed)
    else:
        plan_rows = prune_plan(tdir, done, keep=keep)
        report.pruned_epochs = [p.epoch for p in plan_rows]
        _add(report, CATEGORY_FULL, sum(p.size_bytes for p in plan_rows))

    if adapters:
        # The keep-set is the one this node just REPORTED, so the two payload kinds can never be
        # purged under different retention policies in the same run. (``--adapters`` requires
        # ``--frozen``, so in practice it is always the empty one.)
        adapter_keep = set(report.keep)
        if apply:
            freed, purged = apply_adapter_prune(tdir, done, keep=adapter_keep)
        else:
            adapter_rows = adapter_plan(tdir, done, keep=adapter_keep)
            purged = [a.epoch for a in adapter_rows]
            freed = sum(a.size_bytes for a in adapter_rows)
        report.adapter_epochs = purged
        _add(report, CATEGORY_ADAPTER, freed)
    return report


def _gb(nbytes: int) -> str:
    """Bytes at a readable scale — this purge spans single files (MB) to a whole tree (TB)."""
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if abs(nbytes) >= scale:
            return f"{nbytes / scale:.2f} {unit}"
    return f"{nbytes} B"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Prune checkpoint weights by keep-set. --frozen --sidecars --adapters is the full "
            "'nothing but measurements remain' purge: every weight goes, every marker and "
            "measurement stays."
        )
    )
    ap.add_argument(
        "--apply", action="store_true",
        help="delete + update the manifest (default: dry-run, deletes nothing)",
    )
    ap.add_argument(
        "--frozen", action="store_true",
        help="the tree is FROZEN (nothing will be built from it again): keep-set is EMPTY, so every "
             "epoch's full/ payload is prunable, including the last one",
    )
    ap.add_argument(
        "--sidecars", action="store_true",
        help="also delete each epoch's tokenizer duplicates and optimizer.pt (requires --frozen)",
    )
    ap.add_argument(
        "--adapters", action="store_true",
        help="also delete every epoch's DURABLE adapter payload and mark it absent in the weights "
             "manifest, sha256 preserved (requires --frozen); adapter_config.json and every "
             "measurement stay",
    )
    ap.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"parallel node workers (default {DEFAULT_WORKERS})",
    )
    args = ap.parse_args(argv)

    # The frozen-only pairing law lives in the substrate (cmt.sweep.prune.FROZEN_ONLY_MODES), so the
    # mode names are read off it rather than re-spelled here as a second list that could drift.
    refusal = frozen_only_refusal(
        args.frozen, {mode for mode, _why in FROZEN_ONLY_MODES if getattr(args, mode)}
    )
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2

    root = config.artifacts_root()
    if not root.exists():
        print(f"no artifacts root at {root}")
        return 0

    nodes = _training_nodes(root)
    totals: dict[str, int] = {}
    touched = 0
    refusals: list[str] = []
    unverified: list[str] = []

    workers = max(1, int(args.workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _process_node, tdir, root,
                frozen=args.frozen, sidecars=args.sidecars, adapters=args.adapters, apply=args.apply,
            ): tdir
            for tdir in nodes
        }
        for fut in concurrent.futures.as_completed(futures):
            try:
                report = fut.result()
            except Exception as exc:  # noqa: BLE001 — one node's failure is a refusal, not an abort
                refusals.append(f"{futures[fut].relative_to(root)}: worker error: {exc}")
                continue
            refusals.extend(report.refusals)
            unverified.extend(f"{report.rel}: {n}" for n in report.unverified)
            for category, nbytes in report.bytes_by_category.items():
                totals[category] = totals.get(category, 0) + nbytes
            if not report.touched():
                continue
            touched += 1
            verb = "PRUNED" if args.apply else "prune"
            detail = "  ".join(f"{c}={_gb(b)}" for c, b in sorted(report.bytes_by_category.items()))
            adapter_note = (
                f"  adapter-epochs={report.adapter_epochs}" if report.adapter_epochs else ""
            )
            print(
                f"{verb} {report.rel}  full-epochs={report.pruned_epochs}{adapter_note}  "
                f"keep={report.keep}  {detail}"
            )

    total = sum(totals.values())
    print()
    for category in sorted(totals):
        print(f"  {category:<10} {_gb(totals[category])}")
    state = "applied" if args.apply else "dry-run"
    print(f"[{state}] {_gb(total)} across {touched} node(s) of {len(nodes)} scanned.")
    if unverified:
        print(f"[{state}] {len(unverified)} unverified sidecar name(s) left in place (single copy):")
        for line in sorted(unverified)[:20]:
            print(f"  {line}")
    if refusals:
        print(f"[{state}] {len(refusals)} refusal(s):")
        for line in sorted(refusals)[:20]:
            print(f"  {line}")
    if not args.apply:
        print("Nothing deleted; re-run with --apply to delete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
