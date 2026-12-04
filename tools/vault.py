"""Where the WikiTom lit-review checkout is, spelled once.

Two tools reach across to the vault — ``vendor_papers.py`` for a paper's text and anchors,
``sync_paper_facets.py`` for its recorded method coordinates — and both need the same answer to the
same question. Spelling the resolution order twice is the re-spelling the first standing order
fences: a change to ``CMT_WIKITOM_ROOT``'s semantics would silently fix one caller and leave the
other pointing somewhere else, and the failure would look like missing papers rather than a
misconfigured path.
"""
from __future__ import annotations

import os
from pathlib import Path

#: The lit review's paper directory, relative to the vault root.
VAULT_PAPERS = Path("boolean-backdoor") / "lit-review" / "papers"

#: The default checkout location, used only when nothing more explicit is available.
DEFAULT_VAULT = Path.home() / "Desktop" / "WikiTom"


def vault_root(explicit: str | None = None) -> Path:
    """The vault checkout: an explicit path, then ``$CMT_WIKITOM_ROOT``, then the default.

    Fails LOUD (C3) rather than returning a default that does not exist — a tool that quietly
    resolves to an empty directory reports "no papers" for a configuration error."""
    for candidate in (explicit, os.environ.get("CMT_WIKITOM_ROOT"), str(DEFAULT_VAULT)):
        if candidate and Path(candidate).is_dir():
            return Path(candidate)
    raise SystemExit("no WikiTom vault found: pass --vault or set CMT_WIKITOM_ROOT")
