#!/usr/bin/env python
"""Populate the local reference-code cache from the citation registry's in-tree commit pins.

Upstream method source is **pinned, not vendored**. Vendoring ~130 repositories into a public MIT
distribution mixes incompatible upstream licences (a GPL clone would contaminate MIT), undermines
``THIRD_PARTY.md``'s independent-reimplementation claim, and is GB-scale. So the pins live in
``cmt.citations`` (``Work.repo_url`` + ``Work.repo_commit``), the clones live in a gitignored cache,
and this script is the fetcher — the same pattern ``data/raw/`` already uses.

Usage::

    python tools/fetch_reference_repos.py                 # fetch every pinned work not yet cached
    python tools/fetch_reference_repos.py --check         # fetch nothing; report cache state only
    python tools/fetch_reference_repos.py aspirer spectre # only these slugs
    python tools/fetch_reference_repos.py --repin         # rewrite the pins to current remote HEAD

The cache root is ``$CMT_REFERENCE_CACHE`` (default ``reference_repos/``), read exactly as
``CMT_OUTPUT`` is — the repo never hardcodes a machine-local path.

``--repin`` is the ONLY way pins move. It prints the new shas; you edit ``cmt/citations.py`` (a pin
change is a reviewable content change, never a silent side effect of a fetch).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cmt.citations import (  # noqa: E402
    CacheState,
    reference_cache_root,
    reference_repo_dir,
    resolve_reference_repo,
    work,
    works,
)


def _pinned_slugs(selected: list[str]) -> list[str]:
    slugs = [w.slug for w in works() if w.repo_url and w.repo_commit]
    if not selected:
        return slugs
    unknown = [s for s in selected if s not in {w.slug for w in works()}]
    if unknown:
        raise SystemExit(f"unknown citation slug(s): {unknown}")
    return [s for s in selected if s in slugs]


def _clone_at_pin(slug: str) -> bool:
    """Clone ``slug``'s upstream at its pin into the cache. Returns True on success."""
    w = work(slug)
    dest = reference_repo_dir(slug)
    dest.parent.mkdir(parents=True, exist_ok=True)
    steps = [
        ["git", "init", "--quiet", str(dest)],
        ["git", "-C", str(dest), "remote", "add", "origin", w.repo_url],
        ["git", "-C", str(dest), "fetch", "--quiet", "--depth", "1", "origin", w.repo_commit],
        ["git", "-C", str(dest), "checkout", "--quiet", "FETCH_HEAD"],
    ]
    for cmd in steps:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"  FAILED {slug}: {' '.join(cmd)}\n    {proc.stderr.strip()[:300]}")
            return False
    return True


def _remote_head(url: str) -> str:
    proc = subprocess.run(["git", "ls-remote", url, "HEAD"], capture_output=True, text=True)
    return proc.stdout.split()[0] if proc.returncode == 0 and proc.stdout.strip() else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("slugs", nargs="*", help="citation slugs to act on (default: every pinned work)")
    ap.add_argument("--check", action="store_true", help="report cache state; fetch nothing")
    ap.add_argument("--repin", action="store_true",
                    help="print each work's CURRENT remote HEAD so the pins can be updated by hand")
    args = ap.parse_args()

    slugs = _pinned_slugs(args.slugs)
    print(f"cache root: {reference_cache_root()}")
    print(f"{len(slugs)} pinned work(s)")

    if args.repin:
        for slug in slugs:
            w = work(slug)
            head = _remote_head(w.repo_url)
            mark = "  (unchanged)" if head == w.repo_commit else "  <-- PIN MOVED"
            print(f"{slug:<44} {head or 'UNREACHABLE'}{mark}")
        return 0

    failed = 0
    for slug in slugs:
        res = resolve_reference_repo(slug)
        if res.state is CacheState.PRESENT and res.verified:
            print(f"  ok       {slug}")
            continue
        if args.check:
            print(f"  {res.state.value:<12} {slug}: {res.detail}")
            failed += 1
            continue
        if res.state is CacheState.PRESENT:
            print(f"  drifted  {slug}: {res.detail} (leave it; remove the directory to refetch)")
            failed += 1
            continue
        print(f"  fetching {slug} <- {work(slug).repo_url}@{work(slug).repo_commit[:12]}")
        if not _clone_at_pin(slug):
            failed += 1

    print(f"{len(slugs) - failed}/{len(slugs)} verified against their pin")
    return 1 if (args.check and failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
