"""The derived shared-symbol census (VQC B6 — the anti-ceremony mechanism).

``python -m tests.guards.census [--json]`` reports, per live ``cmt`` module (over the B1 parse
index): its PUBLIC module-level symbols, the external consumer files referencing them, and the
consumer top-level packages. Reading the output:

* a symbol consumed from **≥2 packages** is a fence candidate (graduate its module's claim to a
  born-fenced S/L/T row);
* a module whose symbols have **≤1 external consumer** needs only a tier-R claim.

The census SEEDS R-row ``symbols`` — machine-derived graduation queues, not prose — which is the
Goodhart defense for the coverage partition: rows carry derived content, so a vacuous
"this module owns what this module does" row is visible against the census (rationale §2).
This is a REPORT, never a gate.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from tests.guards.home_guards import _index


def _package_of(rel: str) -> str:
    """The top-level ``cmt`` package of a repo-relative path (``cmt/engine/x.py`` → ``engine``;
    a root module ``cmt/tuning.py`` → ``tuning``)."""
    parts = rel.split("/")
    return parts[1].removesuffix(".py") if len(parts) > 1 else parts[0]


def census() -> list[dict[str, Any]]:
    """One record per live ``cmt`` file: public symbols, external consumers, consumer packages,
    and the fence-candidate symbols (consumed from ≥2 external packages)."""
    idx = _index()
    out: list[dict[str, Any]] = []
    for rec in idx.records:
        public = sorted(n for n in rec.module_level_names if not n.startswith("_"))
        consumers: set[str] = set()
        fence_candidates: list[str] = []
        for symbol in public:
            refs = [r for r in idx.referencing.get(symbol, ()) if r != rec.rel]
            consumers.update(refs)
            packages = {_package_of(r) for r in refs}
            if len(packages) >= 2:
                fence_candidates.append(symbol)
        out.append(
            {
                "file": rec.rel,
                "package": _package_of(rec.rel),
                "public_symbols": public,
                "external_consumer_files": sorted(consumers),
                "consumer_packages": sorted({_package_of(r) for r in consumers}),
                "fence_candidate_symbols": fence_candidates,
            }
        )
    return out


def _text_report(records: list[dict[str, Any]]) -> str:
    lines: list[str] = [f"shared-symbol census over {len(records)} live cmt files\n"]
    for r in records:
        n_pkgs = len(r["consumer_packages"])
        marker = "FENCE?" if r["fence_candidate_symbols"] else ("R-only" if n_pkgs <= 1 else "     ")
        lines.append(
            f"[{marker}] {r['file']}: {len(r['public_symbols'])} public, "
            f"{len(r['external_consumer_files'])} consumer files across {n_pkgs} pkg(s)"
            + (
                f"; candidates: {', '.join(r['fence_candidate_symbols'][:6])}"
                + ("…" if len(r["fence_candidate_symbols"]) > 6 else "")
                if r["fence_candidate_symbols"]
                else ""
            )
        )
    return "\n".join(lines)


if __name__ == "__main__":
    data = census()
    if "--json" in sys.argv[1:]:
        print(json.dumps(data, indent=2))
    else:
        print(_text_report(data))
