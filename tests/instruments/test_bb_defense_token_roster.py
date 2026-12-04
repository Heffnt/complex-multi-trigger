"""The §4.2 directory-token rename, as migration rows — and the fence on their completeness.

Scope: unit, over the roster and the live emits registry. No artifact tree is touched.

``MigrationSpec.apply_token`` is EXACT-MATCH by design (a parameterized token family needs one row
per REALIZED token, and the census enumerates them precisely so the operator can author them without
guessing). The cost of that design is that an UNCOVERED token is not an error — it is returned
unchanged, so its nodes keep the old path, are never re-addressed, and are simply not found later.
Nothing in the migration raises, because "no row matched" is indistinguishable from "no row needed".

So the roster's completeness cannot be checked by the executor; it has to be pinned here, against the
census that produced it (2026-07-28, ~/booleanbackdoors/cmt-output/artifacts, 9,848 defense nodes):

    defense_detector       5377      defense_decoder     586
    defense_mitigator      2730      defense_sanitizer     2
    defense_reconstructor  1153

The counts are recorded, never asserted (D15/D17) — they move whenever a campaign runs. What is
asserted is the SET, and that every row lands on a live emits value.
"""
from __future__ import annotations

import pytest

from cmt import emits
from cmt.instruments.tree_migration.spec import NAME_TARGET, RENAME_TOKEN
from cmt.instruments.tree_migration.window import DEFENSE_TOKEN_ROWS, window_spec

# The censused pre-window tokens. A retired spelling has no registry to derive from — that is exactly
# why it is pinned rather than computed, and why adding a defense contract without a row must fail here.
CENSUSED_TOKENS = frozenset({
    "defense_detector",
    "defense_mitigator",
    "defense_reconstructor",
    "defense_decoder",
    "defense_sanitizer",
})


def test_every_censused_defense_token_has_a_row() -> None:
    """The completeness fence. A token with no row is silently left at its old path."""
    covered = {row.old for row in DEFENSE_TOKEN_ROWS}
    assert covered == CENSUSED_TOKENS


def test_every_row_lands_on_a_live_defense_emits_value() -> None:
    """A row may not rename a token to something no defense can emit — that would move the nodes to
    an address the live expander never produces, which is worse than leaving them, because it looks
    like it worked."""
    for row in DEFENSE_TOKEN_ROWS:
        assert row.new in emits.DEFENSE_DIR_TOKENS
        emits.validate(str(row.new), registry=emits.DEFENSES)


def test_the_rows_are_name_target_rename_tokens() -> None:
    """A ``config``-target row here would edit nothing and report nothing — the directory NAME zone
    is not the hash pre-image, so it is reached only through apply_token."""
    for row in DEFENSE_TOKEN_ROWS:
        assert row.kind == RENAME_TOKEN and row.target == NAME_TARGET
        assert row.level == "defense"


@pytest.mark.parametrize("token", sorted(CENSUSED_TOKENS))
def test_each_token_migrates_through_the_live_spec(token: str) -> None:
    """Through ``window_spec()`` as a driver applies it, not through the row tuple directly."""
    migrated = window_spec().apply_token("defense", token)
    assert migrated != token
    assert migrated in emits.DEFENSE_DIR_TOKENS


def test_the_sanitizer_token_maps_to_detection_not_a_token_of_its_own() -> None:
    """§4.2 reclassifies both sanitizing defenses (seep, spectre_full) as DETECTORS routing suspicion
    through cmt/detect/, so ``sanitizer`` is not a fifth artifact shape. Two nodes carry it — small
    enough to be dismissed, exactly large enough to strand silently."""
    assert window_spec().apply_token("defense", "defense_sanitizer") == emits.DETECTION


def test_a_migrated_token_is_a_fixed_point() -> None:
    """Re-walking the MIGRATED tree (the idempotency check, the verify pass, a second migration) must
    not rename an already-migrated token again."""
    spec = window_spec()
    for token in sorted(emits.DEFENSE_DIR_TOKENS):
        assert spec.apply_token("defense", token) == token
