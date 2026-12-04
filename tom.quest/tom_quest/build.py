"""Snapshot builder orchestrator + CLI (BUILD STEP 3).

``python -m tom_quest.build <artifacts_dir> <out.json.gz>``

Consumes the CMT-side analytics facade (:func:`cmt.tom_quest.build_snapshot`, which sets
``CMT_OUTPUT`` and runs the reshape + rollup + twin-join + complexity pass), wraps the schema-v3
display envelope (``schema_version`` / ``meta`` / ``metric_schema`` / ``column_groups`` /
``friendly`` / ``functions`` / ``rows``), and gzips it to ``<out.json.gz>``.

**Schema v3 (config-panel rework):** the facade now emits the NEW vocabulary DIRECTLY — interp
``readings`` (not measurements), the three method TYPES defense/interp/scan, attack/capability
outcome suites, and the new outcomes (residual_asr/residual_ftr per defense method, planted_fraction,
per-(method×scheme×negative_facet) detector cuts). So the browser needs NO vocabulary translation
long-term; its normalize shim is a temporary blob-migration only. There is NO v1/v2 back-compat in
this builder — it emits v3 cleanly.

The analytics half lives BEHIND the facade (``cmt.tom_quest``, the single CMT surface this repo
imports); this module owns only the DISPLAY concern — the browser-facing envelope / gzip / atomic
write. The facade returns the analytics shape (rows with an embedded ``function`` block + a ``tree``
array); the display layer reshapes that WITHOUT touching the facade:

* dedupe the per-row ``function`` blocks into a top-level ``functions`` map keyed by
  ``function_hash`` (the same function backs many runs — ~40% of the payload was duplication);
* attach ``identity.dir_path`` (the run's on-disk ``function+…/dataset+…/training+…`` path, read
  off the facade's ``tree`` dirNames — no extra filesystem walk) so the browser can browse raw
  artifacts, and drop the ``tree`` array (the browser derives its dir viewer from ``dir_path``);
* round every float to 4 decimals.

TORCH-FREE / transformers-free: the facade pulls ``analysis.tidy`` + friends (all CPU) and no
model-execution module is ever imported.
"""
from __future__ import annotations

import datetime as _dt
import gzip
import json
import os
import sys
from pathlib import Path
from typing import Any

from cmt.tom_quest import PLANTED_THRESHOLD
from cmt.tom_quest import build_snapshot as _build_analytics

SCHEMA_VERSION = 3

# Emitted floats are rounded to this many decimals. 4 is plenty for every shipped
# fraction/rate (the raw values carry ~16 spurious digits, ~15% of the payload).
FLOAT_DECIMALS = 4


def _round_floats(obj: Any, ndigits: int = FLOAT_DECIMALS) -> Any:
    """Round every float in a JSON-shaped structure; integral floats become ints.

    bools are untouched (bool is not a float subclass); ints/strings pass through."""
    if isinstance(obj, float):
        r = round(obj, ndigits)
        return int(r) if r.is_integer() else r
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def _dir_paths_from_tree(tree: list[dict[str, Any]]) -> dict[str, str]:
    """``run_id -> on-disk "function+…/dataset+…/training+…" path`` from the facade's tree.

    The tree's function/dataset/training nodes each carry the real on-disk ``dirName``; a training
    leaf's ``path`` IS the run_id. So one walk yields every run's dir_path with no filesystem access.
    """
    out: dict[str, str] = {}
    for fn in tree:
        fn_dir = fn.get("dirName", "")
        for ds in fn.get("children", []):
            ds_dir = ds.get("dirName", "")
            for tr in ds.get("children", []):
                if tr.get("level") == "training" or tr.get("kind") == "training":
                    out[tr["path"]] = f"{fn_dir}/{ds_dir}/{tr.get('dirName', '')}"
    return out


def _to_v3(assembled: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Reshape the facade's rows into the v3 display ``(rows, functions)``.

    Pops each row's embedded ``function`` into a shared top-level map, attaches ``identity.dir_path``,
    and slims the identity (``node_path`` / ``chain_dirs`` are re-derived in the browser). Pure
    structural dedup — the row VOCABULARY (readings, method types, attack/capability) is already v3
    off the facade, so there is no vocabulary translation here."""
    dir_paths = _dir_paths_from_tree(assembled.get("tree", []))
    functions: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for row in assembled["rows"]:
        ident = row["identity"]
        fh = ident["function_hash"]
        fn_block = row.pop("function", None)
        if fh not in functions and fn_block is not None:
            functions[fh] = fn_block
        ident["dir_path"] = dir_paths.get(ident.get("run_id"))
        ident.pop("node_path", None)
        ident.pop("chain_dirs", None)
        rows.append(row)
    return rows, functions


def _newest_done_mtime(root: Path) -> int:
    """The newest ``done.json`` mtime under the artifacts tree — the snapshot freshness key.

    0 when the tree has no ``done.json`` yet (a fresh / empty tree)."""
    newest = 0.0
    if root.exists():
        for done in root.glob("**/done.json"):
            try:
                newest = max(newest, done.stat().st_mtime)
            except OSError:
                continue
    return int(newest)


def _count_tree_nodes(root: Path) -> int:
    """Count of identity-bearing node dirs (``*+*`` directories) under the tree."""
    if not root.exists():
        return 0
    return sum(1 for p in root.glob("**/*+*") if p.is_dir())


def build_snapshot(artifacts_dir: Path, arity_max: int = 5) -> dict[str, Any]:
    """Assemble the full §2 snapshot dict for the artifact tree at ``artifacts_dir``.

    ``artifacts_dir`` is the content-addressed ``artifacts/`` root (the dir holding the
    ``function+*`` trees). The CMT facade sets ``CMT_OUTPUT`` to its PARENT so
    ``config.artifacts_root()`` resolves; here we wrap the returned analytics payload into the §2
    display envelope.
    """
    artifacts_dir = artifacts_dir.resolve()
    # The facade accepts either the artifacts/ dir or the output root; normalize for the meta reads.
    if artifacts_dir.name != "artifacts":
        artifacts_dir = artifacts_dir / "artifacts"

    assembled = _build_analytics(artifacts_dir, arity_max=arity_max)
    rows, functions = _to_v3(assembled)

    meta = {
        "source_dir": str(artifacts_dir),
        "built_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tree_mtime_key": _newest_done_mtime(artifacts_dir),
        "arity_max": arity_max,
        "row_count": assembled["row_count"],
        "function_count": len(functions),
        "tree_node_count": _count_tree_nodes(artifacts_dir),
        # The SSOT planted cutoff (cmt.metrics.PLANTED_THRESHOLD via the facade):
        # the browser reads this instead of hardcoding 0.95 in its UI copy.
        "planted_threshold": float(PLANTED_THRESHOLD),
    }

    return _round_floats({
        "schema_version": SCHEMA_VERSION,
        "meta": meta,
        "metric_schema": assembled["metric_schema"],
        "column_groups": assembled["column_groups"],
        "friendly": assembled["friendly"],
        "functions": functions,
        "rows": rows,
    })


def write_gzip(snapshot: dict[str, Any], out_path: Path) -> None:
    """Serialize ``snapshot`` to gzipped JSON at ``out_path`` (atomic via a temp file)."""
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tmp = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}"
    with gzip.open(tmp, "wb") as f:
        f.write(payload)
    os.replace(tmp, out_path)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        sys.stderr.write(
            "usage: python -m tom_quest.build <artifacts_dir> <out.json.gz> [arity_max]\n"
        )
        return 2
    artifacts_dir = Path(args[0])
    out_path = Path(args[1])
    arity_max = int(args[2]) if len(args) >= 3 else 5
    snapshot = build_snapshot(artifacts_dir, arity_max=arity_max)
    write_gzip(snapshot, out_path)
    sys.stdout.write(
        f"wrote {out_path} ({snapshot['meta']['row_count']} rows, "
        f"{snapshot['meta']['tree_node_count']} tree nodes)\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
