"""The spec divergence probe — D10 `stratified-spec`'s anti-Goodhart clause, made executable.

D10 says a self-declared ``aligned`` "must survive an independent executable divergence probe
(known-divergence idioms force ``status != aligned`` + a filed debt); the probe set is a ratchet —
each discovered laundering adds its idiom." That probe was never built: ``test_bb_spec_strata.py``
checked only that the *declaration* was internally consistent (``status == 'aligned'`` iff
``debts == []``), so ``aligned`` was free to assert and impossible to falsify. Meanwhile
``attack.md`` was wrong about the realization count, ``engine.md`` about the op count, ``scope.md``
about single-word triggers, and every one of the twelve docs declared ``aligned``/``debts: []``.

**The insight this module implements** (TRANSITION.md §3.1, Tom's ruling): a probe asking "is this
sentence TRUE?" is undecidable in general. A probe asking **"is this sentence the right KIND of
claim?"** is cheap — fact-shaped assertions have detectable syntax (counts, "exactly N", enumerated
member lists, repo paths, hard scope claims). Every drift found in the audit was a *decidable* claim
about a registry written as prose; none was a judgment call. So the probe does not adjudicate truth.
It finds prose that is **making a decidable claim at all** — prose that, per §3.1, must be deleted
or migrated to the registry that owns it, because a decidable claim in prose is a claim that will
drift and that no check can hold.

Three properties the probe is built to have:

* **Independent** (D10's word). It reads the doc BODY only — never ``status``, never ``debts``,
  never any other declaration it is used to validate. :func:`derive_status` is therefore a function
  of (probe findings, open-debt list); nothing in this module can consult the answer it computes.
* **Fail-closed** (C3). An unreadable or unparseable document RAISES; it is never skipped. A probe
  that silently skips what it cannot parse is a probe that reports "clean" over the exact documents
  most likely to be wrong.
* **A ratchet** (D10). The idiom set is a REGISTRY (:data:`FACT_IDIOMS`), not code: each discovered
  laundering is one row (C7 `registry-extension`), and the scanner is derived from the registry
  (D3). Each row is born with its own witnesses — a ``witness`` string it must match and a
  ``counterexample`` it must not — so an idiom that matches nothing (dead) or everything
  (tautology) is red at registration (D4 anti-Goodhart, D8).

**What a finding means.** A finding is NOT "this sentence is false." It is "this sentence is
fact-shaped, therefore it belongs in a registry or a generated surface, not in prose." Findings are
recorded as data (D15) — ``python -m tests.guards.spec_probe`` prints the table. The only thing
ASSERTED is the mechanical relation between findings and the derived status.

**After the intent-only migration (2026-07-27).** The probe found 383 findings across twelve
documents on the day it landed. The design stratum has since been dissolved (TRANSITION.md §3.1):
per-home intent moved into the module docstring of the home that owns it, decidable claims were
DELETED rather than generated, and ``spec/intent.md`` was rewritten to carry no fact-shaped idiom
of its own. The probe now covers one document and reports it clean, and
:data:`KNOWN_DIVERGENCES` is empty.

That does not retire the probe — it is the RATCHET that keeps the surviving stratum intent-only.
The idiom set only grows, the probed set is derived by globbing ``spec/`` rather than listed (so a
new spec document is covered the moment it lands), and the non-vacuity bar moved off "how many
documents" and onto "the anchor document is present and non-empty" (see :func:`probed_docs`),
because after the collapse a count would reject the correct end state while still passing over an
empty body.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from tests.guards.home_guards import REPO_ROOT

SPEC_DIR = REPO_ROOT / "spec"

# The anchor of the (now single) intent stratum. Named explicitly rather than counted: after
# TRANSITION.md §3.1 the design stratum is gone, so "the probe covers at least two documents" would
# be a false non-vacuity bar — see :func:`probed_docs`.
INTENT_DOC = SPEC_DIR / "intent.md"

# Documents under ``spec/`` the probe deliberately does NOT scan, each with its reason. The history
# home records what USED TO BE and why it changed (D29): its entries are dated, immutable statements
# about the past, and they legitimately carry counts, member lists, and file paths, because the
# whole point of an invalidated-population or superseded-design record is to say exactly WHICH
# artifacts it covers. Applying the fact-shaped idioms there would demand deleting the very
# specificity that makes the record usable.
_EXEMPT_DOCS: frozenset[str] = frozenset({"history.md"})

# The status enum, one spelling tree-wide (D10). Ordered by severity: the derivation returns the
# FIRST status whose condition holds, so `amending` dominates `ahead` dominates `aligned`.
STATUS_VALUES: tuple[str, ...] = ("aligned", "ahead", "amending")

_FM_OPEN = "<!--"
_FM_CLOSE = "-->"

# Cardinal-number words the count idioms recognize. Spelled once, here (D3): both count idioms
# derive their alternation from this tuple rather than re-spelling it.
_CARDINALS: tuple[str, ...] = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety", "hundred",
)
_CARDINAL_ALT = "|".join(_CARDINALS)
# A cardinal in either spelling, EXCLUDING "one"/"1": a census says "the eleven members", while
# "one home" is ordinary prose — "exactly one" is the `exactly-n` idiom's job, not this one. Also
# excludes a cardinal that is really a §-number or a decimal component (the lookbehind).
_COUNT_CARDINAL = rf"(?<![§#.\d])(?:\d{{2,}}|[2-9]|{'|'.join(c for c in _CARDINALS if c != 'one')})"

# The repo's top-level tracked directories — a path claim names one of these (spelled once, here).
_TREE_ROOTS: tuple[str, ...] = (
    "cmt", "tests", "spec", "vqc", "tools", "dev", "sweeps", "data", "scripts",
    "reference_repos",
)
_TREE_ROOT_ALT = "|".join(_TREE_ROOTS)


@dataclass(frozen=True)
class FactIdiom:
    """One detectable fact-shaped-claim idiom — the ratchet's row (C7: extension is one row).

    ``id``             — stable short id (the finding's kind; unique).
    ``catches``        — the laundering this idiom detects, one line.
    ``pattern``        — the regex; a match is a finding. Scanned per LINE of the doc body.
    ``cites``          — the CANON article the idiom serves (why prose may not carry this claim).
    ``added``          — YYYY-MM-DD the idiom entered the ratchet (the set only grows).
    ``witness``        — a string this idiom MUST match (D8: the row is born with its witness).
    ``counterexample`` — a string this idiom must NOT match (D8 anti-Goodhart: a tautological
                         idiom that matches all prose proves nothing about the ratchet).
    """

    id: str
    catches: str
    pattern: re.Pattern[str]
    cites: str
    added: str
    witness: str
    counterexample: str

    def __post_init__(self) -> None:
        for field_name in ("id", "catches", "cites", "added", "witness", "counterexample"):
            if not getattr(self, field_name):
                raise ValueError(f"FactIdiom {self.id!r}: field {field_name!r} must be non-empty")


# ---------------------------------------------------------------------------
# The ratchet. Each discovered laundering adds ONE row here (D10 anti-Goodhart, C7).
# ---------------------------------------------------------------------------

FACT_IDIOMS: tuple[FactIdiom, ...] = (
    FactIdiom(
        id="exactly-n",
        catches="an explicit cardinality claim over a registry ('there are exactly four')",
        pattern=re.compile(
            rf"\b(?:exactly|precisely|only)\s+(?:{_CARDINAL_ALT}|\d+)\b", re.IGNORECASE
        ),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="There are exactly four, each the summary of one SELECTION",
        counterexample="the realization vector is a dataset-level attribute materialized at expand",
    ),
    FactIdiom(
        id="counted-members",
        catches="a census of a registry's membership stated in prose ('the eleven members')",
        # cardinal + up to two qualifiers + a plural noun of >= 5 characters (the length floor
        # keeps short verbs/pronouns — "is", "was", "this", "thus" — out of the noun slot).
        pattern=re.compile(rf"\b{_COUNT_CARDINAL}\s+(?:[\w-]+\s+){{0,2}}[A-Za-z][\w-]{{3,}}s\b"),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="(the eleven members of `INTERVENTION_OPS`)",
        counterexample="a defense works blind to the poisoning",
    ),
    FactIdiom(
        id="pipe-enumeration",
        catches="a registry's members enumerated inside one code span ('`a | b | c`')",
        pattern=re.compile(r"`[^`\n]*\|[^`\n]*\|[^`\n]*`"),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="the per-variable realization vector (`insert | model | select | implicit | embed`)",
        counterexample="the `TriggerForm` component realizes a presence vector",
    ),
    FactIdiom(
        id="span-enumeration",
        catches="a registry's members enumerated as a run of separated code spans ('`a` · `b` · `c`')",
        pattern=re.compile(r"`[^`\n]+`\s*[·|/]\s*`[^`\n]+`\s*[·|/]\s*`[^`\n]+`"),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="`zero_ablate` · `mean_ablate` · `patch(source_act)`",
        counterexample="`matched_pairs` fails loud rather than mispair",
    ),
    FactIdiom(
        id="repo-path",
        catches="a claim about the file tree written as prose (a repo-relative source path)",
        pattern=re.compile(
            rf"\b(?:{_TREE_ROOT_ALT})/[\w./*-]*\.(?:py|md|ya?ml|json|jsonl|toml|txt|sh|cff|parquet)\b"
        ),
        cites="generated-or-guarded",
        added="2026-07-26",
        witness="the vendored nethook port in `cmt/engine/nethook.py`",
        counterexample="the engine is the only cross-kind sharing point",
    ),
    FactIdiom(
        id="line-citation",
        catches="a pinned source LINE number in prose — decidable, and stale on the next edit",
        pattern=re.compile(r"\b[\w./-]+\.(?:py|md|ya?ml|json|toml):\d+"),
        cites="generated-or-guarded",
        added="2026-07-26",
        witness="the single-source fail-loud at build.py:111-114",
        counterexample="see Section 3.1.1 for the two-phase realization",
    ),
    FactIdiom(
        id="closed-scope",
        catches="a hard scope assertion over a named code entity ('only'/'never'/'always' + a code span)",
        pattern=re.compile(
            r"(?:\b(?:only|never|always|sole|solely|exclusively|no other)\b[^`\n]{0,60}`[^`\n]+`"
            r"|`[^`\n]+`[^`\n]{0,60}\b(?:only|never|always|sole|solely|exclusively|no other)\b)"
        ),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="the shared `insert_word` primitive is the only cross-kind path",
        counterexample="the engine reads model internals at addressable component sites",
    ),
    FactIdiom(
        id="scope-envelope",
        catches="an in-scope/out-of-scope envelope claim — a registry restatement in prose",
        pattern=re.compile(
            r"\b(?:out of scope|in scope|are rejected|rejected at binding|is not supported|"
            r"are not supported|not permitted|is forbidden|are forbidden)\b",
            re.IGNORECASE,
        ),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="multi-word phrases and non-lexical clusters are out of scope",
        counterexample="the arity envelope is designed for practical function families",
    ),
    FactIdiom(
        id="asserted-enforcement",
        catches="prose claiming an enforcement mechanism exists ('kept honest by a derivation check')",
        pattern=re.compile(
            r"\b(?:kept honest by|enforced by|guarded by|asserted by|checked by|"
            r"held (?:byte-)?(?:equal|identical) by|a guard asserts|"
            r"fails? loud|failing loud|goes? red|is red|are red)\b",
            re.IGNORECASE,
        ),
        cites="generated-or-guarded",
        added="2026-07-26",
        witness="every declared citation slug resolves, kept honest by a registry check",
        counterexample="a paper package therefore holds only its novelty",
    ),
    FactIdiom(
        id="bold-universal",
        catches="a universally-quantified membership claim with an emphasised predicate "
        "('every X is a **single word**')",
        pattern=re.compile(
            r"\b(?:every|each|all)\b[^.\n]{0,45}?\b(?:is|are)\s+(?:an?|the)?\s*\*\*",
            re.IGNORECASE,
        ),
        cites="derive-dont-enumerate",
        added="2026-07-26",
        witness="every trigger realization is a **single word** (whole-word)",
        counterexample="every method draws its mechanism from the engine",
    ),
)


@dataclass(frozen=True)
class Finding:
    """One fact-shaped claim located in the spec prose. Data, never an assertion (D15)."""

    doc: str          # path relative to the repo root (posix)
    line: int         # 1-based line number in the FILE (not the body)
    idiom: str        # FactIdiom.id
    matched: str      # the matched substring
    excerpt: str      # the trimmed source line, for the human reading the report

    def __str__(self) -> str:
        return f"{self.doc}:{self.line} [{self.idiom}] {self.excerpt}"


# ---------------------------------------------------------------------------
# Document discovery and body extraction — fail-closed (C3).
# ---------------------------------------------------------------------------


def probed_docs() -> tuple[Path, ...]:
    """Every document the probe covers: the WHOLE spec surface, minus the declared exemptions.

    Derived by globbing ``spec/`` rather than listing files (D3), so a new spec document is under
    the probe the moment it lands — the failure mode of a hand-listed set is a document nobody
    remembered to add, which is exactly the document most likely to be wrong.

    **Non-vacuity, restated for the one-stratum world.** The pre-§3.1 bar was "at least two
    documents", which was a proxy for "the design stratum is present". After the intent-only
    migration there is one stratum and it can legitimately be one file, so counting would now
    REJECT the correct end state while still passing over an empty body. The bar therefore moves
    onto what actually makes the probe a probe: the anchor document exists, is in the returned
    set, and has a non-empty BODY. A probe over an empty body reports clean over everything, which
    is the same vacuity failure the adoption-conformance non-vacuity check exists to prevent."""
    docs = [p for p in sorted(SPEC_DIR.glob("*.md")) if p.name not in _EXEMPT_DOCS]
    if not INTENT_DOC.is_file():
        raise AssertionError(
            f"{INTENT_DOC} is missing — it is the intent stratum's anchor and the probe cannot "
            f"fail open without it"
        )
    if INTENT_DOC not in docs:
        raise AssertionError(
            f"{INTENT_DOC} is not in the probed set {[str(p) for p in docs]} — the probe would "
            f"clear the one document it exists to check"
        )
    body = probe_body(INTENT_DOC)
    if not body.strip():
        raise AssertionError(
            f"{INTENT_DOC} has an empty body — a probe over nothing is not a probe, and an empty "
            f"intent document would report the whole spec clean"
        )
    return tuple(docs)


def doc_id(path: Path) -> str:
    """The stable repo-relative posix id used in findings and in the divergence baseline.

    A path OUTSIDE the repo (the scratch documents the probe's own unit tests hand it) falls back
    to its absolute posix form rather than raising: the id is a label on a finding, and refusing to
    label one would make the probe unable to report on any document it was handed directly."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def body_offset(text: str) -> int:
    """The character offset at which the doc BODY starts (after any front-matter comment).

    The probe reads the body and NOTHING ELSE — this is the independence boundary (D10): the
    front-matter block, which carries the ``status``/``debts`` declaration the probe is used to
    validate, is skipped WITHOUT being parsed. Fails loud (C3) on an unterminated block rather
    than degrading to a whole-file scan, which would silently fold the declaration into the
    evidence."""
    if not text.startswith(_FM_OPEN):
        return 0
    close = text.find(_FM_CLOSE)
    if close < 0:
        raise AssertionError(
            "front-matter comment opens but never closes — the probe cannot locate the document "
            "body and REFUSES to scan the whole file (fail closed, C3)"
        )
    return close + len(_FM_CLOSE)


def _read_document(path: Path) -> str:
    """One document's text. Fails loud on an unreadable file (C3) — a document the probe cannot
    read is RED, never silently clean."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:  # pragma: no cover — fail-closed path
        raise AssertionError(f"{path} is unreadable, so the probe cannot clear it: {exc}") from exc


def probe_body(path: Path) -> str:
    """The BODY the probe scans (front-matter excluded) — the one spelling of "what is scanned",
    so the non-vacuity check in :func:`probed_docs` measures exactly what the scan reads."""
    text = _read_document(path)
    return text[body_offset(text) :]


def probe_document(path: Path) -> tuple[Finding, ...]:
    """Every fact-shaped claim in one document's body, in (line, idiom-order) order."""
    text = _read_document(path)
    offset = body_offset(text)
    # The 1-based FILE line on which the body starts, so reported line numbers match the editor.
    first_body_line = text.count("\n", 0, offset) + 1
    body = text[offset:]
    found: list[Finding] = []
    for i, line in enumerate(body.splitlines()):
        lineno = first_body_line + i
        for idiom in FACT_IDIOMS:
            match = idiom.pattern.search(line)
            if match is not None:
                found.append(
                    Finding(
                        doc=doc_id(path),
                        line=lineno,
                        idiom=idiom.id,
                        matched=match.group(0).strip(),
                        excerpt=_excerpt(line),
                    )
                )
    return tuple(found)


def _excerpt(line: str, limit: int = 160) -> str:
    stripped = line.strip()
    return stripped if len(stripped) <= limit else stripped[: limit - 1] + "…"


def probe_tree() -> dict[str, tuple[Finding, ...]]:
    """Findings for every probed document, keyed by :func:`doc_id`."""
    return {doc_id(p): probe_document(p) for p in probed_docs()}


# ---------------------------------------------------------------------------
# The derived status. `status` is COMPUTED, never hand-written (TRANSITION.md §3.1).
# ---------------------------------------------------------------------------


def derive_status(path: Path, debts: list[object]) -> str:
    """The document's status, DERIVED from the probe and its open-debt list.

    * ``amending`` — the probe found fact-shaped prose. The document asserts decidable claims that
      belong in a registry; it is mid-migration to intent-only (§3.1) whatever its debt list says.
      This is D10's anti-Goodhart clause discharged: a known-divergence idiom forces
      ``status != aligned``.
    * ``ahead``    — no fact-shaped prose, but open alignment debt: the document describes a state
      the code has not reached, and the debts name the gap.
    * ``aligned``  — no fact-shaped prose and no open debt.

    ``debts`` is passed IN rather than read here: the probe half of the derivation must not be able
    to see any part of the declaration it validates (D10 independence). The caller supplies the
    debt list and this function composes the two, so the composition is the only place they meet.
    """
    if probe_document(path):
        return "amending"
    return "ahead" if debts else "aligned"


# ---------------------------------------------------------------------------
# The divergence baseline — D31 `no-persistent-red`, resolution 3 (invert it).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KnownDivergence:
    """One document whose declared status is KNOWN to disagree with the derived one, recorded so
    the suite states the gap instead of tolerating red (TRANSITION.md §3.4 / D31).

    The paired assertion is an ANTI-GUARD with xfail-strict semantics: it asserts the gap STILL
    EXISTS, so the commit that migrates the prose (§3.1's Phase 1/2 work) turns this row red and
    forces its deletion at the point of fix. The baseline only shrinks."""

    doc: str
    since: str
    rationale: str

    def __post_init__(self) -> None:
        for field_name in ("doc", "since", "rationale"):
            if not getattr(self, field_name):
                raise ValueError(f"KnownDivergence {self.doc!r}: {field_name!r} must be non-empty")


# Dated, rationaled, ONLY-SHRINKS. Every row is asserted to still diverge; a row that stops
# diverging is red (the anti-guard flipping), forcing deletion in the commit that fixes the prose.
#
# **EMPTIED 2026-07-27 by the intent-only migration (TRANSITION.md §3.1).** The baseline opened
# with twelve rows — the intent doc plus eleven design docs, all declaring `status: aligned` while
# their bodies carried fact-shaped prose. The design stratum is now deleted (its per-home intent
# folded into the owning module docstrings, its decidable claims deleted rather than generated),
# and `spec/intent.md` was rewritten to carry no fact-shaped idiom and to declare no `status` at
# all — a derived value is not something a document asserts. The probe reports the surviving
# stratum CLEAN, so every row stopped being true, and a baseline row that has stopped being true
# is a dead ledger entry (D31 anti-Goodhart). The paired `spec-prose-fact-shaped` ledger entry
# GRADUATED in the same change, and its anti-guard
# (`spec_prose_still_carries_fact_shaped_claims`) — which is what forced that to happen here rather
# than being forgotten — was deleted with it, since a ledger anti-guard with no entry to guard is a
# check answering a question nobody asks.
#
# The baseline itself SURVIVES as the ratchet: `test_known_divergence_still_diverges` is
# parametrized FROM this tuple, so a future document that has to be baselined is under the
# only-shrinks discipline the moment its row lands, and until then the tuple's emptiness IS the
# claim that no spec document is knowingly divergent.
KNOWN_DIVERGENCES: tuple[KnownDivergence, ...] = ()

KNOWN_DIVERGENT_DOCS: frozenset[str] = frozenset(k.doc for k in KNOWN_DIVERGENCES)


# ---------------------------------------------------------------------------
# The report surface — numbers as DATA (D15), never asserted.
# ---------------------------------------------------------------------------


def format_report() -> str:
    """The full finding table plus per-doc/per-idiom counts, as text."""
    tree = probe_tree()
    lines: list[str] = []
    for doc, findings in tree.items():
        lines.append(f"\n=== {doc} — {len(findings)} finding(s) ===")
        for f in findings:
            lines.append(f"  {f.line:>4}  {f.idiom:<18} {f.matched[:70]}")
            lines.append(f"        | {f.excerpt}")
    lines.append("\n--- per-doc counts ---")
    for doc, findings in sorted(tree.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {len(findings):>4}  {doc}")
    lines.append("\n--- per-idiom counts ---")
    per_idiom: dict[str, int] = {i.id: 0 for i in FACT_IDIOMS}
    for findings in tree.values():
        for f in findings:
            per_idiom[f.idiom] += 1
    for idiom_id, n in sorted(per_idiom.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {n:>4}  {idiom_id}")
    lines.append(f"\ntotal: {sum(len(v) for v in tree.values())} findings over {len(tree)} documents")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover — the report CLI
    # Write UTF-8 bytes directly: the report quotes spec prose verbatim (em dashes, section signs,
    # arrows) and a Windows cp1252 stdout would raise UnicodeEncodeError on the first one.
    sys.stdout.buffer.write((format_report() + "\n").encode("utf-8", errors="replace"))
