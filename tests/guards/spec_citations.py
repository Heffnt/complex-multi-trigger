"""The retired-citation statute: no section-number reference to the spec survives (D2, C4).

For most of this project's life a claim in code or prose pointed at its reasoning by section
number — the word ``spec`` followed by a section sign and a number. That worked while the spec was
a set of numbered design documents. It stopped working when the design stratum was dissolved
(TRANSITION.md §3.1): per-home intent moved into the module docstring of the home that owns it, and
the numbers stopped naming anything. A pointer to nothing is worse than no pointer — it reads as
authority, so a reader chases it, and every one of them costs the same lookup before it fails.

The deliberate tree-wide pass deleted all 2,536 of them. This statute keeps them gone. It is the
mechanism half of that pass: :func:`scan` walks the tracked source trees and returns every
surviving citation, and ``tests/guards/test_bb_spec_citations.py`` is red if the list is non-empty.

**Where the pointer went instead.** Nothing was silently dropped: a citation that was the only
route to an explanation was re-pointed at the home that now carries it (``:mod:`core```'s bit-order
convention, ``.gitattributes``'s storage policy, ``spec/intent.md``'s scope reasoning). ``spec.md``
survives as a resolution map for text written BEFORE the pass — commits, issues, paper drafts —
which is why the map is still asserted complete in ``tests/guards/test_bb_spec_strata.py``.

**The token is spelled by construction**, never as a literal, so this module is not itself an
offence and needs no self-exemption from its own scan.

**Scope is the whole tracked tree**, not ``cmt/``: the original sizing counted only the package and
missed 874 citations across tests, dev, sweeps, spec and vqc, so a package-scoped fence would have
left more behind than it caught. :data:`ALLOWLIST` carries the surfaces that legitimately NAME the
retired form — the plan that ordered the pass, proposal records that quote what they ask to change,
the generated graph snapshot, and forensic captures of pre-pass source whose value IS their
byte-fidelity — each with the reason it is not an offence; every entry is itself guarded
against becoming dead configuration (C4/D31) — the six PENDING orchestrator-owned exemptions the
pass could not reach were retired by that check the moment their replacements landed.
"""
from __future__ import annotations

import re
from pathlib import Path

from tests.guards.home_guards import REPO_ROOT

# Spelled from parts, so this statute never contains the token it bans.
_SECTION_SIGN = "§"
_SPEC = r"\bspec"

#: One retired citation: ``spec`` (optionally ``spec.md``) followed by a section sign. The NUMBER is
#: deliberately NOT required — a numberless form is the same dead pointer with even less to chase.
CITATION = re.compile(rf"{_SPEC}(?:\.md)?[ \t]*{_SECTION_SIGN}")

#: The tracked trees the pass covered. Root-level files are scanned by suffix as well.
SEARCH_DIRS: tuple[str, ...] = (
    "campaigns",
    "cmt",
    "data",
    "dev",
    "function_sets",
    "scripts",
    "spec",
    "sweeps",
    "tests",
    "tom.quest",
    "tools",
    "trigger_sets",
    "vqc",
)
SUFFIXES: tuple[str, ...] = (
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ini",
    ".txt",
    ".sh",
    ".sbatch",
    ".cff",
)

#: Surfaces that legitimately NAME the retired form. Each entry carries why it is not an offence;
#: ``test_bb_spec_citations`` re-checks that every one of them still contains a citation, so an
#: entry whose file has been cleaned is red rather than quietly permanent (C4/D31).
ALLOWLIST: dict[str, str] = {
    "TRANSITION.md": (
        "the migration plan that ORDERED this deletion. It names the citation form as the object of "
        "the order and records the measured counts before and after; rewriting it would falsify the "
        "plan record rather than clean a pointer."
    ),
    "vqc/proposed/": (
        "lane proposal records. A proposal quotes the exact text it asks the orchestrator to change, "
        "so the quoted citation is evidence, not a reference."
    ),
    "dev/handoff/detector-batch/turing-salvage/": (
        "a FORENSIC CAPTURE of a remote checkout's pre-pass source, taken read-only from "
        "`turing:~/cmt-remat` on 2026-08-13 and committed whole. Its 103 citations are captured "
        "bytes, not authored pointers: 102 sit in verbatim working copies of files as they read on "
        "a branch that forked BEFORE the deletion pass, one is a captured commit-message line in "
        "`STATE.txt`, and the recovery path (`MANIFEST.md`) turns on those copies being "
        "byte-for-byte what the remote holds — a cleaning edit would make the capture disagree "
        "with the machine it claims to record, which is the `dev/graphify-out/` argument with a "
        "sharper edge, because here the bytes are the evidence a merge will be replayed against. "
        "The fence still holds the destination: the moment any of it is MERGED it lands in `cmt/` "
        "or `tests/`, which are not allow-listed, so the 97 in the captured `expand.py` must be "
        "re-pointed to land. Lifecycle: the capture is landed-then-deleted, and this entry goes "
        "dead (red, by the check below) in the same pass — it is scaffolding with an expiry, not a "
        "standing permission. Not a fresh-clone hole: the capture is TRACKED (21 files, committed), "
        "and every one of the five carriers is among them, so the entry is alive in a clone."
    ),
    "dev/graphify-out/": (
        "a GENERATED knowledge-graph snapshot whose body is quoted docstrings. Editing it in place "
        "would forge a snapshot of source that no longer reads that way; regenerating the graph "
        "clears it."
    ),
}


def is_allowed(rel: str) -> bool:
    """Whether ``rel`` (repo-relative, posix) is allow-listed.

    A key ending in ``/`` is a directory prefix; every other key is an exact path."""
    return any(
        rel.startswith(key) if key.endswith("/") else rel == key for key in ALLOWLIST
    )


def scanned_files() -> list[Path]:
    """Every tracked source file the pass covered: the declared trees plus the root-level files."""
    out: list[Path] = []
    for name in SEARCH_DIRS:
        root = REPO_ROOT / name
        if not root.is_dir():
            continue
        out.extend(p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES)
    out.extend(p for p in REPO_ROOT.iterdir() if p.is_file() and p.suffix in SUFFIXES)
    return sorted(out)


def citations_in(text: str) -> list[tuple[int, str]]:
    """``(1-based line number, line)`` for every line of ``text`` carrying a retired citation."""
    return [
        (n, line.strip())
        for n, line in enumerate(text.splitlines(), start=1)
        if CITATION.search(line)
    ]


def scan() -> list[tuple[str, int, str]]:
    """Every surviving citation outside the allow-list, as ``(rel_path, line number, line)``."""
    found: list[tuple[str, int, str]] = []
    for path in scanned_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if is_allowed(rel):
            continue
        text = path.read_bytes().decode("utf-8", "replace")
        found.extend((rel, n, line) for n, line in citations_in(text))
    return found
