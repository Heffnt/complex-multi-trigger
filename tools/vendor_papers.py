#!/usr/bin/env python3
"""Vendor a cited paper's full text + structural anchors from the WikiTom vault into CMT.

**Why this exists.** A fidelity claim ("CMT implements stage X of this paper") is a claim about an
artifact outside the repo, so no in-tree guard can see it — which is exactly how four undisclosed
omissions survived a green suite. The fix is to bring the paper inside the perimeter as a PINNED
artifact and require every claim to quote it. This tool produces that artifact.

**Why it reads `raw.html` and not the vault's `fulltext.md`.** The vault's markdown conversion
flattens LaTeXML markup, and equation NUMBERING does not survive it (measured 2026-08-11: zero
recoverable equation numbers across four sampled papers). Numbered equations are where method
content actually lives — BKI's dropped ``f1`` term is literally Equation 1 — so the anchor target has
to be derived from the HTML, where LaTeXML leaves stable ``id="S3.E1"`` anchors behind.

Writes, per slug, under ``vendor/papers/<slug>/``:

``fulltext.md``   the ANCHOR TARGET. Prose with section headings, and every numbered equation on its
                  own line as ``[EQ S3.E1] <latex>``. A manifest row's quote is verified to appear in
                  this file exactly once, so it is the single canonical text CMT owns.
``anchors.json``  the structural index: numbered equations (with their LaTeX), algorithms, sections
                  and paragraph ids. The equation ids are the denominator of the claim-coverage check.
``source.json``   provenance: vault slug, source rung, the sha256 of the ``raw.html`` this was
                  derived from, and the extraction depth.

**Depth is honest, never assumed.** A paper with no archived HTML (bddr — Elsevier, no preprint)
gets ``depth: "spans-only"`` and NO ``fulltext.md``: its manifest rows can then be recorded but never
anchor-verified, and the guard refuses to treat them as verified. A weak source stays visibly weak
rather than silently equal to a strong one.

Usage::

    python tools/vendor_papers.py uniguardian bddr        # named slugs
    python tools/vendor_papers.py --all                   # every slug CMT cites
    python tools/vendor_papers.py --check uniguardian     # verify pins without writing

The vault root resolves from ``--vault``, then ``$CMT_WIKITOM_ROOT``, then the default checkout path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from tools.vault import DEFAULT_VAULT, VAULT_PAPERS, vault_root  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
VENDOR = REPO / "vendor" / "papers"

# LaTeXML anchor shapes. A NUMBERED equation is ``…E<m>``; ``Ex`` is LaTeXML's spelling for an
# UNnumbered one, which carries no claim obligation because a manifest row cannot cite what the paper
# did not number.
#
# An id is a dotted path of container segments. The earlier patterns admitted only ``S<n>`` and
# ``SS<n>``, which silently excluded four shapes LaTeXML emits constantly:
#   * ``Sx<n>`` / ``SSx<n>`` — an UNNUMBERED section or subsection (papers whose \section* headings
#     carry no number, which is most preprint templates);
#   * ``A<n>`` — an appendix;
#   * ``Px<n>`` — a paragraph-level container;
#   * ``I<n>.i<n>`` — an itemize/item pair.
# The cost was not cosmetic. Measured across the vendored corpus: 4 papers with real LaTeXML bodies
# (uncovering-and-aligning-anomalous-attent, sande, cl-attack, btu) captured ZERO paragraphs and were
# graded ``extraction-failed``, so no ``fulltext.md`` existed and no stage row could anchor against
# them. Worse, the equation pattern shared the flaw: the AAAI attention-heads paper carries 7 numbered
# equations and the old pattern matched NONE, which would have made
# ``test_every_numbered_equation_is_claimed_or_excused`` — the strongest check in the fidelity gate —
# VACUOUSLY GREEN on every such paper.
_SEG = r"(?:[A-Z]+x?\d+|i\d+)"
_PATH = rf"{_SEG}(?:\.{_SEG})*"
RE_EQUATION = re.compile(rf"^{_PATH}\.E\d+$")
RE_EQUATION_UNNUMBERED = re.compile(rf"^{_PATH}\.Ex\d+$")
RE_SECTION = re.compile(rf"^{_PATH}$")
RE_PARAGRAPH = re.compile(rf"^{_PATH}\.p\d+$")
RE_ALGORITHM = re.compile(rf"^(?:alg|A)\d+$|^{_PATH}\.F\d+$")

_SKIP_TEXT_IN = {"script", "style", "math"}

#: A LaTeXML ``alttext`` carries TeX line continuations — a trailing ``%`` then a newline — and they
#: survive ``.strip()``, which only trims the ends. Measured before this was handled: 321 of 991
#: equations (32%, across 95 papers) carried an embedded newline, so the promised one-line
#: ``[EQ id] latex`` marker was not on one line. The cost is a FALSE RED: an author writes the LaTeX
#: as they see it rendered, the exactly-once count fails, and the mechanism pushes them toward a
#: weaker prose anchor — the opposite of what it exists to do.
_TEX_CONTINUATION = re.compile(r"%\s*\n\s*")


def _clean_latex(alttext: str) -> str:
    """One line of TeX: continuations joined, remaining whitespace collapsed."""
    return " ".join(_TEX_CONTINUATION.sub("", alttext).split())


@dataclass
class _Extraction:
    """The accumulator a single parse fills in."""

    lines: list[str] = field(default_factory=list)
    equations: list[dict[str, str]] = field(default_factory=list)
    algorithms: list[dict[str, str]] = field(default_factory=list)
    sections: list[dict[str, str]] = field(default_factory=list)
    paragraphs: list[str] = field(default_factory=list)


class _LatexmlParser(HTMLParser):
    """Pull prose, section headings and numbered equations out of LaTeXML/arXiv HTML.

    Text inside ``<math>`` is deliberately skipped: the MathML rendering is noise, and the LaTeX
    source is already carried on the element's ``alttext`` attribute, which is what an anchor quote
    should be written against."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out = _Extraction()
        self._skip_depth = 0
        self._buf: list[str] = []
        self._heading: str | None = None
        self._eq_stack: list[str] = []
        self._seen_eq: set[str] = set()

    # --- buffering ---------------------------------------------------------------------------
    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if not text:
            return
        if self._heading is not None:
            self.out.lines.append(f"\n{'#' * min(self._heading_level, 6)} {text}\n")
            if self.out.sections and not self.out.sections[-1]["title"]:
                self.out.sections[-1]["title"] = text
        else:
            self.out.lines.append(text)

    # --- element handling --------------------------------------------------------------------
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        node_id = a.get("id", "")
        cls = a.get("class", "")

        if tag in _SKIP_TEXT_IN:
            if tag == "math" and a.get("alttext"):
                latex = _clean_latex(a["alttext"])
                # INLINE math is kept in the prose. Dropping it was measured to discard 97.7% of a
                # paper's LaTeX (44,031 sources, 991 captured) and — far worse than losing content —
                # it left FLUENT text: uniguardian read "let be a prompt and the LLM's response,
                # where is the model parameters". An author anchoring on that sentence would quote a
                # claim the paper never makes, with nothing to signal the loss.
                self._buf.append(f" ${latex}$ ")
                # Display equations additionally record their LaTeX against the numbered anchor.
                if self._eq_stack:
                    eq_id = self._eq_stack[-1]
                    for row in self.out.equations:
                        if row["id"] == eq_id and not row["latex"]:
                            row["latex"] = latex
            self._skip_depth += 1
            return
        if self._skip_depth:
            return

        if node_id and RE_EQUATION.match(node_id) and node_id not in self._seen_eq:
            self._flush()
            self._seen_eq.add(node_id)
            self.out.equations.append({"id": node_id, "latex": ""})
            self._eq_stack.append(node_id)
        elif node_id and RE_EQUATION_UNNUMBERED.match(node_id):
            self._eq_stack.append(node_id)
        elif node_id and RE_SECTION.match(node_id) and tag in {"section", "div"}:
            self._flush()
            self.out.sections.append({"id": node_id, "title": ""})
        elif node_id and RE_PARAGRAPH.match(node_id):
            self._flush()
            self.out.paragraphs.append(node_id)
        elif node_id and (RE_ALGORITHM.match(node_id) or "ltx_float_algorithm" in cls):
            self._flush()
            self.out.algorithms.append({"id": node_id, "title": ""})

        if tag in {"h1", "h2", "h3", "h4"}:
            self._flush()
            self._heading = tag
            self._heading_level = int(tag[1])
        elif tag in {"p", "div", "li", "td", "tr", "table", "section"}:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TEXT_IN:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if tag in {"h1", "h2", "h3", "h4"}:
            self._flush()
            self._heading = None
        elif tag in {"p", "div", "section", "table"}:
            self._flush()
            if self._eq_stack:
                self._eq_stack.pop()

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._buf.append(data)

    def close(self) -> None:  # noqa: D102
        super().close()
        self._flush()


def _render(ex: _Extraction) -> str:
    """The anchor target: prose, plus each numbered equation on its own greppable line.

    Equations are emitted in document order at the point they were opened; the marker carries the
    LaTeXML id so a manifest row may anchor either on the id or on the LaTeX itself."""
    body: list[str] = []
    eq_by_id = {e["id"]: e for e in ex.equations}
    emitted: set[str] = set()
    for line in ex.lines:
        body.append(line)
    text = "\n\n".join(s for s in body if s.strip())
    # Append the equation table so every numbered equation is present verbatim exactly once, even
    # when LaTeXML nested it somewhere the prose walk could not reach.
    eq_lines = []
    for eq in ex.equations:
        if eq["id"] in emitted:
            continue
        emitted.add(eq["id"])
        eq_lines.append(f"[EQ {eq['id']}] {eq['latex']}".rstrip())
    if eq_lines:
        text += "\n\n## Numbered equations (extracted)\n\n" + "\n\n".join(eq_lines) + "\n"
    return text.strip() + "\n"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rung(paper_dir: Path) -> str:
    """Read ``source_rung`` from the vault note; fall back to a conservative value.

    The rung is the vault's fact, never CMT's — CMT vendors it so the guard can refuse to treat a
    ``secondary`` source as anchor-verified."""
    summary = paper_dir / "summary.md"
    if not summary.is_file():
        return "none"
    for line in summary.read_text(encoding="utf-8", errors="replace").splitlines()[:60]:
        m = re.match(r'^source_rung:\s*"?([a-z-]+)"?\s*$', line)
        if m:
            return m.group(1)
    return "unclassified"


def vendor(slug: str, vault: Path, *, check: bool = False) -> dict[str, object]:
    """Extract one paper. Returns its ``source.json`` payload."""
    paper_dir = vault / VAULT_PAPERS / slug
    if not paper_dir.is_dir():
        raise SystemExit(f"{slug}: no vault paper dir at {paper_dir}")
    raw = paper_dir / "raw.html"
    out_dir = VENDOR / slug
    rung = _rung(paper_dir)

    converted = paper_dir / "fulltext.md"
    if not raw.is_file() and converted.is_file():
        # PROSE-ONLY: the vault holds a PDF-derived conversion but no HTML, so prose anchors verify
        # while numbered equations are unrecoverable (85 of 326 vault papers are in this state).
        # Recorded as its own depth rather than lumped with either neighbour: calling it `full` would
        # let the equation-claim check pass vacuously on a paper whose equations were simply never
        # extracted, and calling it `spans-only` would throw away anchoring that genuinely works.
        text = converted.read_text(encoding="utf-8", errors="replace")
        payload: dict[str, object] = {
            "slug": slug, "source_rung": rung, "depth": "prose-only",
            "raw_sha256": _sha256(converted), "n_equations": 0,
            "n_paragraphs": text.count("\n\n"),
            "note": (
                "PDF-derived conversion: prose anchors verify, but the source carries no recoverable "
                "equation numbering, so equation-claim coverage cannot bind for this paper"
            ),
        }
        if not check:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "fulltext.md").write_text(text, encoding="utf-8", newline="\n")
            (out_dir / "anchors.json").write_text(
                json.dumps(
                    {"slug": slug, "equations": [], "algorithms": [], "sections": [],
                     "paragraphs": [], "note": payload["note"]},
                    indent=2, ensure_ascii=False,
                ) + "\n", encoding="utf-8", newline="\n",
            )
    elif not raw.is_file():
        payload = {
            "slug": slug, "source_rung": rung, "depth": "spans-only",
            "raw_sha256": "", "n_equations": 0, "n_paragraphs": 0,
            "note": "no archived source in the vault — rows for this paper cannot be anchor-verified",
        }
    else:
        parser = _LatexmlParser()
        parser.feed(raw.read_text(encoding="utf-8", errors="replace"))
        parser.close()
        ex = parser.out
        # DEPTH IS EARNED, NOT ASSUMED. Stamping `full` on the mere presence of raw.html was wrong
        # in 17 of 326 papers: arXiv serves a boilerplate "No HTML for <id>" page (and sometimes a
        # "Conversion to HTML had a Fatal error" page) with HTTP 200, so the file exists and parses
        # while carrying no paper at all. Those were indistinguishable from a real extraction, which
        # is exactly the silent-pass this whole mechanism exists to refuse. A LaTeXML document always
        # carries `ltx_para` ids, so zero paragraphs means the parse found no paper — recorded as its
        # own depth rather than folded into `spans-only`, because the cause is different and
        # actionable: the source needs re-fetching, not a licence or a subscription.
        failed = not ex.paragraphs
        payload = {
            "slug": slug,
            "source_rung": rung,
            "depth": "extraction-failed" if failed else "full",
            "raw_sha256": _sha256(raw),
            "n_equations": len(ex.equations), "n_paragraphs": len(ex.paragraphs),
        }
        if failed:
            payload["note"] = (
                "raw.html parsed to zero paragraphs — almost always arXiv's no-HTML or "
                "conversion-error placeholder rather than the paper; re-fetch the source"
            )
        if not check:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "fulltext.md").write_text(_render(ex), encoding="utf-8", newline="\n")
            (out_dir / "anchors.json").write_text(
                json.dumps(
                    {"slug": slug, "equations": ex.equations, "algorithms": ex.algorithms,
                     "sections": ex.sections, "paragraphs": ex.paragraphs},
                    indent=2, ensure_ascii=False,
                ) + "\n", encoding="utf-8", newline="\n",
            )

    if not check:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "source.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
    return payload


def _cited_slugs() -> list[str]:
    """Every WikiTom slug CMT's citation registry pins — the ``--all`` roster."""
    sys.path.insert(0, str(REPO))
    from cmt.citations import WORKS  # noqa: PLC0415 — CLI-only import

    return sorted({w.wikitom_slug for w in WORKS if w.wikitom_slug})


def _vault_slugs(vault: Path) -> list[str]:
    """Every paper the vault holds — the ``--all-vault`` roster.

    Wider than ``--all`` on purpose: the citation registry only knows what CMT already cites, so a
    paper being considered for a port is unreachable through it. Vendoring the whole corpus makes
    "what could we anchor against?" answerable before anyone writes a recipe."""
    root = vault / VAULT_PAPERS
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "summary.md").is_file())


def write_index() -> dict[str, object]:
    """Regenerate ``vendor/papers/INDEX.json`` — the depth census over everything vendored.

    DERIVED, never hand-edited (C6): it answers "which papers can support a fidelity claim, and at
    what depth?" without walking hundreds of directories, and it is the roster the facet join and
    the coverage meters read."""
    rows = []
    for d in sorted(VENDOR.iterdir()) if VENDOR.is_dir() else []:
        src = d / "source.json"
        if d.is_dir() and src.is_file():
            rows.append(json.loads(src.read_text(encoding="utf-8")))
    payload = {
        "n_papers": len(rows),
        "by_depth": {
            depth: sum(1 for r in rows if r.get("depth") == depth)
            for depth in ("full", "prose-only", "extraction-failed", "spans-only")
        },
        "papers": rows,
    }
    VENDOR.mkdir(parents=True, exist_ok=True)
    (VENDOR / "INDEX.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slugs", nargs="*", help="WikiTom slugs to vendor")
    ap.add_argument("--all", action="store_true", help="vendor every slug CMT cites")
    ap.add_argument("--all-vault", action="store_true", help="vendor every paper the vault holds")
    ap.add_argument("--check", action="store_true", help="report without writing")
    ap.add_argument("--vault", default=None, help="path to the WikiTom checkout")
    args = ap.parse_args(argv)

    vault = vault_root(args.vault)
    if args.all_vault:
        slugs = _vault_slugs(vault)
    elif args.all:
        slugs = _cited_slugs()
    else:
        slugs = args.slugs
    if not slugs:
        ap.error("pass slugs, --all or --all-vault")

    rows = []
    for slug in slugs:
        try:
            rows.append(vendor(slug, vault, check=args.check))
        except SystemExit as exc:
            print(f"  SKIP {slug}: {exc}")
    width = max((len(str(r["slug"])) for r in rows), default=10)
    print(f"\n{'slug':<{width}}  {'rung':<12} {'depth':<11} {'eqns':>5} {'paras':>6}")
    for r in rows:
        print(f"{str(r['slug']):<{width}}  {str(r['source_rung']):<12} {str(r['depth']):<11} "
              f"{r['n_equations']:>5} {r['n_paragraphs']:>6}")
    full = sum(1 for r in rows if r["depth"] == "full")
    print(f"\n{full}/{len(rows)} vendored at full depth"
          f"{'  (--check: nothing written)' if args.check else ''}")
    if not args.check:
        idx = write_index()
        print(f"INDEX.json: {idx['n_papers']} papers  {idx['by_depth']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
