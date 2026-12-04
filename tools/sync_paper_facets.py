#!/usr/bin/env python3
"""Vendor the WikiTom lit review's SCORING FACETS into CMT as a pinned snapshot.

**Why this is worth doing, and why it is nearly free.** The vault's paper notes carry seven
controlled facets describing *the paper's method*, and the vault's own ``SCHEMA.md`` states that the
``operation`` value set **is CMT's ``OPERATIONS`` registry**. CMT's method classes declare the same
coordinates for *the implementation*. So two independently authored, same-vocabulary descriptions of
every ported method already exist — one written while reading the paper, one written while writing
the code — and nothing has ever compared them. That comparison is the cheapest fidelity check
available, and it catches a class the anchored stage manifest cannot: a port that sits at the wrong
COORDINATE entirely (``erase_and_check`` scoring an absolute guard verdict where the paper re-queries
and compares; ``jailguard`` answering with a proxy where the paper queries the target model).

**Why vendored rather than read live.** CMT's suite must stay green with no vault checked out, and a
check that silently skips when its source is unconfigured is exactly the failure the
``vault-hash-verification-degraded-to-presence`` fault exists to prevent. The snapshot carries a
``VAULT_SHA`` over the concatenated source rows, so drift is detectable rather than invisible:
``--check`` reports it without writing, which is the pre-commit gate. This mirrors the direction the
vault already runs in (``cmt_sync.py`` vendors CMT's measured results INTO the review); this is the
return path.

**Only defence rows.** Attack, interpretability, causal and framing papers have no CMT method
counterpart to disagree with, so they are not snapshotted — a row nothing can join is noise.

Usage::

    python tools/sync_paper_facets.py                 # rewrite the snapshot
    python tools/sync_paper_facets.py --check         # report drift, write nothing (exit 1 on drift)
    python tools/sync_paper_facets.py --vault <path>  # explicit vault checkout
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

from tools.vault import DEFAULT_VAULT, VAULT_PAPERS, vault_root  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "cmt" / "methods" / "paper_facets.py"

# The facets snapshotted, and their cardinality. Set-valued keys are ALWAYS YAML lists in the vault
# (its own schema rule), single-valued ones bare scalars — the shapes are preserved here so a reader
# of the snapshot sees the vault's own distinction rather than a flattened guess.
SCALAR_FACETS = ("paper_type", "unit", "operation", "engagement", "access", "source_rung")
LIST_FACETS = ("goal", "surface", "perturbation_direction", "reference")


def _frontmatter(text: str) -> dict[str, str]:
    """The note's YAML front matter as raw strings, parsed without a YAML dependency.

    Deliberately literal: the vault's frontmatter carries comment lines and unquoted values with
    colons, and a strict parser rejects notes a human reads fine. Values are kept as written and
    normalised at the field level, so an unexpected shape shows up as an odd value rather than a
    crash on someone else's file."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    out: dict[str, str] = {}
    for line in text[3:end].splitlines():
        line = line.rstrip()
        if not line or line.lstrip().startswith("#") or ":" not in line or line.startswith(" "):
            continue
        key, _, value = line.partition(":")
        out[key.strip()] = value.strip()
    return out


def _scalar(value: str) -> str:
    value = value.strip().strip('"').strip("'").strip()
    return "" if value in {"-", "—", "~", "null"} else value


def _listy(value: str) -> tuple[str, ...]:
    value = value.strip()
    if not value or value in {"-", "—", "[]"}:
        return ()
    inner = value[1:-1] if value.startswith("[") and value.endswith("]") else value
    return tuple(p for p in (_scalar(part) for part in inner.split(",")) if p)


def collect(vault: Path) -> list[dict[str, object]]:
    """One row per DEFENCE paper in the vault, in slug order."""
    rows: list[dict[str, object]] = []
    root = vault / VAULT_PAPERS
    for paper_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        summary = paper_dir / "summary.md"
        if not summary.is_file():
            continue
        fm = _frontmatter(summary.read_text(encoding="utf-8", errors="replace"))
        if _scalar(fm.get("paper_type", "")) != "defense":
            continue
        row: dict[str, object] = {"slug": paper_dir.name}
        for key in SCALAR_FACETS:
            row[key] = _scalar(fm.get(key, ""))
        for key in LIST_FACETS:
            row[key] = _listy(fm.get(key, ""))
        rows.append(row)
    return rows


def canonical_sha(rows: list[dict[str, object]]) -> str:
    """The snapshot's content hash, over a CANONICAL form both the generator and the guard can build.

    Hashing ``repr(rows)`` directly would pin the generator's own dict layout, which no consumer can
    reproduce — and an unreproducible hash is a hash nothing checks. Ordering by the dataclass's own
    field order means ``tests/methods/test_bb_paper_facets.py`` can recompute this from
    ``PAPER_FACETS`` alone and catch a hand-edit of the snapshot WITHOUT needing the vault. That
    matters because editing the paper's half is the cheapest way to erase a paper-vs-port divergence,
    and until this existed the only thing standing against it was a 30-day scheduled audit."""
    order = ("slug", *SCALAR_FACETS, *LIST_FACETS)
    canon = [tuple((k, row[k]) for k in order) for row in rows]
    return hashlib.sha256(repr(canon).encode("utf-8")).hexdigest()[:16]


def render(rows: list[dict[str, object]], vault_sha: str) -> str:
    body = [
        '"""The WikiTom lit review\'s scoring facets for every DEFENCE paper — a pinned snapshot.',
        "",
        "GENERATED by ``tools/sync_paper_facets.py``; never hand-edited (C6). The vault is the source",
        "of truth for what a PAPER's method is; CMT's method registry is the source of truth for what",
        "the IMPLEMENTATION is. Both are authored independently and share a vocabulary by construction",
        "(the vault's ``operation`` value set IS CMT's ``OPERATIONS`` registry), which is what makes",
        "the join in ``tests/methods/test_bb_paper_facets.py`` a real fidelity check rather than a",
        "restatement.",
        "",
        "Vendored rather than read live so the suite stays green with no vault checked out — a check",
        "that silently skips when unconfigured is worse than no check. ``VAULT_SHA`` pins the source",
        "rows so drift is detectable: ``python tools/sync_paper_facets.py --check``.",
        '"""',
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass",
        "",
        f'VAULT_SHA = "{vault_sha}"',
        "",
        "",
        "@dataclass(frozen=True)",
        "class PaperFacets:",
        '    """One paper\'s method coordinates, as the lit review recorded them."""',
        "",
        "    slug: str",
        *(f"    {k}: str" for k in SCALAR_FACETS),
        *(f"    {k}: tuple[str, ...]" for k in LIST_FACETS),
        "",
        "",
        "PAPER_FACETS: tuple[PaperFacets, ...] = (",
    ]
    for row in rows:
        body.append("    PaperFacets(")
        body.append(f'        slug={row["slug"]!r},')
        for key in SCALAR_FACETS:
            body.append(f"        {key}={row[key]!r},")
        for key in LIST_FACETS:
            body.append(f"        {key}={row[key]!r},")
        body.append("    ),")
    body += [
        ")",
        "",
        "FACETS_BY_SLUG: dict[str, PaperFacets] = {row.slug: row for row in PAPER_FACETS}",
        "",
    ]
    return "\n".join(body)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report drift, write nothing")
    ap.add_argument("--vault", default=None)
    args = ap.parse_args(argv)

    rows = collect(vault_root(args.vault))
    sha = canonical_sha(rows)
    rendered = render(rows, sha)
    current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""

    if args.check:
        if current != rendered:
            print(f"DRIFT: {OUT.relative_to(REPO)} is stale against the vault ({len(rows)} defence rows).")
            print("Re-run: python tools/sync_paper_facets.py")
            return 1
        print(f"in sync: {len(rows)} defence rows, VAULT_SHA {sha}")
        return 0

    OUT.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(REPO)}: {len(rows)} defence rows, VAULT_SHA {sha}"
          f"{' (unchanged)' if current == rendered else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
