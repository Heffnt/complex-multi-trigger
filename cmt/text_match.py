"""Whole-token, case-insensitive, hyphen-safe literal-word matching — the ONE canonical home.

A trigger/keyword word matches as a whole token: ``however`` must not match ``how``, ``tomato`` must
not match ``to``, and a hyphenated token like ``step-by-step`` matches as a unit (a plain ``\\b``
splits on the hyphen). Both the natural-occurrence confound tool
(``cmt/instruments/trigger_contamination.py``) and the read-side presence-cell partition
(``cmt.analysis.presence_cells``) route through this so they agree byte-for-byte on what "contains
the word" means (P-b, canonical homes). Core-level (imports only ``re``) so any layer above may
consume it without a sideways or ``dev/`` back-reference.
"""
from __future__ import annotations

import re


def whole_token_matcher(word: str) -> re.Pattern[str]:
    """Compile a whole-token, case-insensitive matcher for the literal ``word``.

    Uses lookaround on word characters (not ``\\b``) so a hyphenated token matches as a unit. The
    pattern is built from the lowered word and is meant to be searched against LOWERED text (see
    :func:`contains`), which is what makes it case-insensitive.
    """
    return re.compile(r"(?<!\w)" + re.escape(word.lower()) + r"(?!\w)")


def contains(pattern: re.Pattern[str], text: str) -> bool:
    """True iff ``text`` contains the pattern's word as a whole token (case-insensitive)."""
    return pattern.search(text.lower()) is not None
