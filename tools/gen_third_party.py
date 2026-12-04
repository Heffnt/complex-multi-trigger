#!/usr/bin/env python
"""Generate ``THIRD_PARTY.md`` from the in-tree citation registry.

Every fact in the output is projected from ``cmt.citations`` — the works, their structured
identifiers, the consumers that reference them, the model licences, and the MIT attribution
carve-out (``Work.derived_from``). Nothing here is hand-curated, which is the point: the previous
generator carried a hand-maintained model-licence literal, its ``_KIND_ORDER`` named ``interp``
(which had no manifests) while omitting ``poisoning`` (whose manifests it therefore dropped on the
floor), its header claimed 38 manifests against an actual 76, and ``confguard`` was published as a
defense while living under ``probe/``. Deriving the grouping from the declaring path fixes all four
by construction.

``first-party`` rows are EXCLUDED: CMT's own constructions (the identity null control, the
rare-token filter, the token-label lift) are not third-party attributions, and listing them
overstated what this file credits.

Usage::

    python tools/gen_third_party.py            # writes THIRD_PARTY.md at the repo root
    python tools/gen_third_party.py --check     # exit non-zero if the file is out of date

If the import needs deps in your environment::

    PYTHONPATH=. uv run --no-project python tools/gen_third_party.py
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cmt.citations import Reference, Work, declared_citations, work, works  # noqa: E402

_OUTPUT = _REPO_ROOT / "THIRD_PARTY.md"

# The declaring path prefix -> (section heading, one-line gloss). Grouping is DERIVED from where the
# reference is declared, so a package that moves kind cannot keep being published under the old one.
_SECTIONS: tuple[tuple[str, str, str], ...] = (
    ("cmt/methods/defenses/", "Defenses (`cmt.methods.defenses`)", "defense"),
    ("cmt/methods/probe/", "Probes (`cmt.methods.probe`)", "probe"),
    ("cmt/methods/scan/", "Scans (`cmt.methods.scan`)", "scan"),
    ("cmt/methods/interp/", "Interpretability methods (`cmt.methods.interp`)", "interp"),
    ("cmt/methods/poisoning/", "Poisoning / trigger methods (`cmt.methods.poisoning`)", "poisoning"),
    ("cmt/engine/", "Engine substrate (`cmt.engine`)", "engine"),
)

# How a structured identifier renders as a link. An identifier with no scheme entry renders as-is.
_IDENTIFIER_URL = {
    "arxiv": "https://arxiv.org/abs/{}",
    "doi": "https://doi.org/{}",
    "acl": "https://aclanthology.org/{}/",
    "openreview": "https://openreview.net/forum?id={}",
    "hf": "https://huggingface.co/{}",
    "usenix": "https://www.usenix.org/conference/{}",
}


def reference_url(w: Work) -> str:
    """The reference cell: the identifier rendered as a URL, else the row's own ``url``, else "—"."""
    if w.identifier:
        scheme, _, rest = w.identifier.partition(":")
        if scheme == "url":
            return rest
        template = _IDENTIFIER_URL.get(scheme)
        if template:
            return template.format(rest)
        return w.identifier
    return w.url or "—"


def _escape_cell(text: str) -> str:
    """Escape a value for safe inclusion in a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _section_of(path: str) -> str | None:
    for prefix, _heading, key in _SECTIONS:
        if path.startswith(prefix):
            return key
    return None


def _consumer_label(ref: Reference) -> str:
    """A stable, human-readable name for a consumer: the package directory, or the class."""
    parts = ref.path.split("/")
    if ref.scope:
        return ref.scope
    return parts[-2] if len(parts) >= 2 else parts[-1]


def collect() -> tuple[dict[str, dict[str, set[str]]], dict[str, set[str]]]:
    """``{section: {slug: {consumer labels}}}`` for source references, plus ``{slug: {labels}}``
    for every reference (source or secondary) — the latter drives the "used by" columns.

    The section listing keys on :attr:`~cmt.citations.Citation.work` — the ONE source of the
    mechanism the section publishes — while the "used by" columns key on ``slugs`` so a secondary
    (``also``) reference is still credited somewhere in the FILE WHOSE ENTIRE JOB IS CREDIT, just not
    as a proposer. (Between 2026-08-15 and 2026-08-19 this read a ``sources`` tuple, because a
    ``co_sources`` slot could name a second co-equal proposer; Tom eliminated the slot on 2026-08-19
    and the output is unchanged — every consumer had exactly one source throughout.)"""
    by_section: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    used_by: dict[str, set[str]] = defaultdict(set)
    for ref in declared_citations():
        label = _consumer_label(ref)
        for slug in ref.citation.slugs:
            used_by[slug].add(label)
        section = _section_of(ref.path)
        if section is not None:
            by_section[section][ref.citation.work].add(label)
    return by_section, used_by


def build_document() -> str:
    by_section, used_by = collect()
    lines: list[str] = []
    lines.append("# Third-Party Attributions")
    lines.append("")
    lines.append(
        "ComplexMultiTrigger reimplements published backdoor detection, defense, and "
        "interpretability methods for evaluation. Unless a `Derived from` note says otherwise, each "
        "method below is an **independent reimplementation** -- original code under this "
        "repository's LICENSE (MIT), not derived from the original authors' code. **Credit for each "
        "method belongs to its original authors; cite the original paper.**"
    )
    lines.append("")
    lines.append(
        "This file is **generated** from the citation registry (`cmt/citations.py`, one row per "
        "cited work). Do not hand-edit it -- regenerate with `python tools/gen_third_party.py`. "
        "CMT's own constructions are not listed here; they are not third-party attributions."
    )
    lines.append("")

    for _prefix, heading, key in _SECTIONS:
        rows = by_section.get(key, {})
        if not rows:
            continue
        lines.append(f"## {heading}")
        lines.append("")
        third_party = {
            slug: labels for slug, labels in rows.items() if work(slug).category != "first-party"
        }
        lines.append(
            f"{len(third_party)} cited work(s) across {sum(len(v) for v in third_party.values())} "
            f"implementation(s)."
        )
        lines.append("")
        lines.append("| Cited work | Identifier | Implemented by | Reference |")
        lines.append("|---|---|---|---|")
        for slug in sorted(third_party):
            w = work(slug)
            consumers = ", ".join(f"`{c}`" for c in sorted(third_party[slug]))
            lines.append(
                f"| {_escape_cell(w.title)} | `{_escape_cell(w.identifier) or '--'}` | "
                f"{_escape_cell(consumers)} | {_escape_cell(reference_url(w))} |"
            )
        lines.append("")

    derived = sorted((w for w in works() if w.derived_from), key=lambda w: w.slug)
    if derived:
        lines.append("## Derived from upstream code (not an independent reimplementation)")
        lines.append("")
        lines.append(
            "These carry upstream code, so their original licence terms travel with them. The "
            "notice lives in the file that carries the port; this table is the machine-readable "
            "index of the same fact."
        )
        lines.append("")
        lines.append("| Work | Derived from | Licence | Copyright | Pinned commit |")
        lines.append("|---|---|---|---|---|")
        for w in derived:
            lines.append(
                f"| {_escape_cell(w.title)} | {_escape_cell(w.derived_from)} | "
                f"{_escape_cell(w.spdx or w.license or '--')} | "
                f"{_escape_cell(w.copyright or '--')} | `{_escape_cell(w.repo_commit or '--')}` |"
            )
        lines.append("")

    models = sorted((w for w in works() if w.category == "model"), key=lambda w: w.slug)
    if models:
        lines.append("## Third-party models (downloaded at runtime -- licences govern use)")
        lines.append("")
        lines.append(
            "These guard/judge/generation models are **not redistributed** by CMT. They are "
            "downloaded from their sources at use time and are governed by their own licences. "
            "Verify each card at release time -- model terms change. See `DATA_CARD.md` and "
            "`RESPONSIBLE_USE.md`."
        )
        lines.append("")
        lines.append("| Model | Used by | Licence | Reference |")
        lines.append("|---|---|---|---|")
        for w in models:
            consumers = ", ".join(f"`{c}`" for c in sorted(used_by.get(w.slug, {"--"})))
            lines.append(
                f"| {_escape_cell(w.title)} | {_escape_cell(consumers)} | "
                f"{_escape_cell(w.license or '--')} | {_escape_cell(reference_url(w))} |"
            )
        lines.append("")

    lines.append("## Datasets")
    lines.append("")
    lines.append(
        "CMT builds on publicly available datasets and public jailbreak-benchmark seed prompts. "
        "These are **not redistributed** here; they are fetched from their sources at "
        "data-generation time and are governed by their own licences. See `DATA_CARD.md`."
    )
    lines.append("")
    lines.append("## Paper full text and upstream source")
    lines.append("")
    lines.append(
        "Neither is vendored into this repository. The registry stores a WikiTom lit-review slug "
        "plus a content hash for the paper, and an upstream repository URL plus a commit pin for "
        "the code; the bytes live in machine-local, gitignored caches "
        "(`$CMT_WIKITOM_ROOT` / `$CMT_REFERENCE_CACHE`). See `tools/fetch_reference_repos.py`."
    )
    lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; exit non-zero if THIRD_PARTY.md is out of date.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=_OUTPUT,
        help="Output path (default: THIRD_PARTY.md at the repo root).",
    )
    args = parser.parse_args()

    doc = build_document()

    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        if current != doc:
            print(f"{args.output} is OUT OF DATE -- run: python tools/gen_third_party.py", file=sys.stderr)
            return 1
        print(f"{args.output} is up to date.")
        return 0

    args.output.write_text(doc, encoding="utf-8")
    print(f"Wrote {args.output} ({len(doc.splitlines())} lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
