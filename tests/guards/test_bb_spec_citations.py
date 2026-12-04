"""The retired-citation guard — no section-number reference to the spec comes back (D2, C4).

The statute and its full reasoning live in :mod:`tests.guards.spec_citations`. Four things are held
executable here:

1. **Nothing survives** — the tree-wide scan finds no citation outside the allow-list. This is the
   ratchet the deliberate deletion pass earned.
2. **The scanner actually detects one** — a planted citation in a temp file is found. Without this
   the first check would pass vacuously the moment the pattern stopped matching, which is exactly
   how a green fence hides a broken one. This is the check the ``spec-citation-scanner-blinded``
   witness fault kills.
3. **The scan set is non-vacuous** — a scan over nothing would report "no citations survive" while
   reading no file at all (C3: fail closed, never open).
4. **No allow-list entry is dead** — an entry whose file no longer carries a citation is removed,
   not left as a standing permission nothing uses (C4/D31). This is what retired the six PENDING
   orchestrator-owned entries when their proposed replacements landed.
"""
from __future__ import annotations

from pathlib import Path

from tests.guards import spec_citations as sc

# Spelled from parts here too, so this guard is not itself an offence against the fence it holds.
_PLANTED = "the twin pairing is 1:1 (" + "spec " + "§" + "3.8)."


def test_no_retired_citation_survives() -> None:
    """No section-number reference to the spec is left anywhere in the tracked trees."""
    found = sc.scan()
    assert not found, (
        "retired spec section-number citations are back in "
        f"{len({rel for rel, _, _ in found})} file(s) — the section numbers name no document, so "
        "each is a pointer a reader chases and loses. Re-point it at the home that owns the "
        f"explanation (see tests/guards/spec_citations.py): {found[:10]}"
    )


def test_scanner_finds_a_planted_citation(tmp_path: Path) -> None:
    """The detector detects: a planted citation is reported with its line number."""
    text = "a clean first line\n" + _PLANTED + "\nanother clean line\n"
    hits = sc.citations_in(text)
    assert hits == [(2, _PLANTED)], (
        f"the scanner missed a planted citation ({_PLANTED!r}) — with the pattern blind, "
        f"test_no_retired_citation_survives would pass over a tree full of them; got {hits}"
    )
    # and it does not fire on prose that merely mentions a section sign of another document
    assert not sc.citations_in("see TRANSITION.md §3.1 and the families doc §4.")


def test_scan_set_is_non_vacuous() -> None:
    """The scan reads the tree it claims to cover — an empty set would pass by reading nothing."""
    files = sc.scanned_files()
    assert len(files) > 500, (
        f"the citation scan covers only {len(files)} files — it must fail CLOSED (C3); a scan over "
        f"nothing reports a clean tree while reading none of it. Search dirs: {sc.SEARCH_DIRS}"
    )
    rels = {p.relative_to(sc.REPO_ROOT).as_posix() for p in files}
    for anchor in ("cmt/sweep/expand.py", "tests/guards/canonical_homes.py", "AGENTS.md"):
        assert anchor in rels, f"the citation scan does not reach {anchor}"


def test_no_allowlist_entry_is_dead() -> None:
    """Every allow-listed surface still carries a citation, so no entry outlives its reason.

    This is what retired the six orchestrator-owned PENDING entries once their replacements
    (``vqc/proposed/barrier-b.yaml``) landed, rather than letting them silently become permanent
    permission."""
    dead: list[str] = []
    for key in sc.ALLOWLIST:
        paths = (
            [
                p
                for p in (sc.REPO_ROOT / key).rglob("*")
                if p.is_file() and p.suffix in sc.SUFFIXES
            ]
            if key.endswith("/")
            else [sc.REPO_ROOT / key]
        )
        if not any(
            p.is_file() and sc.CITATION.search(p.read_bytes().decode("utf-8", "replace"))
            for p in paths
        ):
            dead.append(key)
    assert not dead, (
        f"allow-list entries whose files carry no citation any more: {dead} — delete the entry "
        "rather than leave a standing permission nothing uses (C4/D31)"
    )
