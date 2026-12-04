"""§4.2's consolidation has TWO halves, and shipping only one aborted the Stage-D migration.

Scope: unit, over the live roster and the live emits registry. No artifact tree is touched.

``DEFENSE_TOKEN_ROWS`` rename the directory TOKEN; these rows rewrite what is inside ``config.json``.
Both are the same reviewer row — "contract + reeval_chain -> one field emits" — and the name half
alone left every stored config still spelling the retired keys. The Stage-D pre-flight census
(2026-07-28) is where that surfaced, exactly as TRANSITION.md §5.2 says a census should:

* 4,038 defense nodes SCHEMA-REJECTED: ``unknown defense config key(s) ['contract', 'reeval_chain']``
* every interp (5,298) and causal (18) node reporting an ADDRESS MISMATCH, because the live
  materializer adds ``emits`` while no row put it into the stored config

and the migration aborted (exit 3) before touching anything. So the cost of the omission was a
blocked migration rather than a corrupted one — which is the census doing its job.

**The mapping is censused, never inferred.** Only the tree knows which values were written. Measured
over the whole production tree: probe ``contract='detection'`` 6301, scan ``'detection'`` 4582,
interp ``'measurement'`` 6132, causal absent 18, and defense detector 5377 / mitigator 2730 /
reconstructor 1153 / decoder 586 / sanitizer 2. Counts are RECORDED (D15) — they move whenever a
campaign runs. What is asserted is the SHAPE: every level ends up with a legal ``emits`` for its own
registry, and neither retired key survives.
"""
from __future__ import annotations

from typing import Any

import pytest

from cmt import emits
from cmt.instruments.tree_migration.spec import DROP_FIELD, RENAME_FIELD, RENAME_VALUE
from cmt.instruments.tree_migration.window import EMITS_CONFIG_ROWS, window_rows, window_spec

# One realistic stored config per level, keyed as the production tree actually spells them.
_STORED: dict[str, dict[str, Any]] = {
    "defense": {"contract": "detector", "reeval_chain": "terminal", "method": "clibe", "params": {}},
    "probe": {"contract": "detection", "fit_surface": "train", "method": "mad", "params": {}},
    "scan": {"contract": "detection", "fit_surface": "train", "method": "bki", "surface": "train", "params": {}},
    "interp": {"contract": "measurement", "layer": "mid", "method": "caa", "params": {}},
    "causal": {"do_target": "x", "estimand": "cde", "mediator_source": "m", "op": "mean", "rows": "all"},
}

# The censused defense mapping. A defense node's emits is NOT constant, unlike every other level.
_DEFENSE_MAP = {
    "detector": "detection",
    "mitigator": "weights",
    "reconstructor": "reconstruction",
    "decoder": "runtime_spec",
    "sanitizer": "detection",
}

_REGISTRY_OF_LEVEL = {
    "defense": emits.DEFENSES, "probe": emits.PROBE,
    "scan": emits.SCAN, "interp": emits.INTERP, "causal": emits.CAUSAL,
}


@pytest.mark.parametrize("level", sorted(_STORED))
def test_every_level_ends_with_a_legal_emits_for_its_own_registry(level: str) -> None:
    """The whole point of the collapse: category derives from emits PLUS the registry, so an emits
    value legal somewhere else is still wrong here."""
    out = window_spec().apply_config(level, _STORED[level])
    assert "emits" in out, f"{level} kept no emits — its nodes would mismatch the live materializer"
    emits.validate(out["emits"], registry=_REGISTRY_OF_LEVEL[level])


@pytest.mark.parametrize("level", sorted(_STORED))
def test_neither_retired_key_survives(level: str) -> None:
    """A surviving `contract` is what the live validator rejects outright (`unknown config key`), and
    a surviving `reeval_chain` re-declares a fact that now derives from emits."""
    out = window_spec().apply_config(level, _STORED[level])
    assert "contract" not in out
    assert "reeval_chain" not in out


@pytest.mark.parametrize(("contract", "expected"), sorted(_DEFENSE_MAP.items()))
def test_the_defense_value_mapping_is_total(contract: str, expected: str) -> None:
    """Defense is the ONLY level whose emits is not constant, so it is the only one where the value
    can be silently wrong rather than merely missing."""
    out = window_spec().apply_config("defense", {"contract": contract, "method": "m", "params": {}})
    assert out["emits"] == expected
    emits.validate(out["emits"], registry=emits.DEFENSES)


def test_probe_scan_and_interp_are_pure_key_renames() -> None:
    """They already store the correct VALUE under the retired KEY, so a value transform on them would
    be a re-spelling of a mapping that does not exist. Asserted so a later reader does not add one."""
    for level in ("probe", "scan", "interp"):
        stored = _STORED[level]
        out = window_spec().apply_config(level, stored)
        assert out["emits"] == stored["contract"]


def test_the_defense_values_are_mapped_before_the_key_is_renamed() -> None:
    """Ordering is load-bearing: `rename_value` targets `contract`, so renaming the key first would
    leave every defense node carrying a raw contract word as its emits value — a VALID-looking config
    that no registry accepts."""
    rows = window_rows()
    key_rename = next(
        i for i, r in enumerate(rows)
        if r.level == "defense" and r.kind == RENAME_FIELD and r.field == "contract"
    )
    value_maps = [
        i for i, r in enumerate(rows)
        if r.level == "defense" and r.kind == RENAME_VALUE and r.field == "contract"
    ]
    assert value_maps and max(value_maps) < key_rename


def test_the_roster_covers_every_level_that_stored_the_retired_keys() -> None:
    """A level absent from `covers_levels` is reported archive-only by the census and blocks
    execution — the pre-flight found 14,563 nodes declared out of scope purely by that omission."""
    covered = window_spec().covers_levels
    for level in _STORED:
        assert level in covered, f"{level} present in the corpus but not covered by the roster"


def test_causal_is_a_stamp_because_it_never_stored_the_key() -> None:
    """Censused: all 18 causal nodes carry no `contract`. A rename row would be a no-op on every one
    of them, and the node would keep mismatching the materializer with nothing reported."""
    assert "contract" not in _STORED["causal"]
    out = window_spec().apply_config("causal", _STORED["causal"])
    assert out["emits"] == "runtime_spec"


@pytest.mark.parametrize("level", ["defense", "probe", "scan", "interp"])
def test_the_banned_predecessor_spelling_is_dropped_too(level: str) -> None:
    """`eval_family` is `reeval_chain`'s BANNED predecessor, and a months-old tree carries both.

    Censused 2026-07-28: 315 defense nodes (every one a `defense_decoder+cleangen`) still store
    `eval_family` because they predate the rename. Dropping only the newer spelling left them
    schema-rejected with `unknown defense config key(s) ['eval_family']` — the same failure the
    config half exists to fix, one generation further back. Only a walk of the real tree knows which
    retired spellings survive on disk, which is why this row is censused rather than reasoned."""
    stored = dict(_STORED[level])
    stored.pop("reeval_chain", None)
    stored["eval_family"] = "terminal"
    out = window_spec().apply_config(level, stored)
    assert "eval_family" not in out
    assert "contract" not in out
    emits.validate(out["emits"], registry=_REGISTRY_OF_LEVEL[level])


def test_a_config_carrying_BOTH_retired_spellings_is_fully_cleaned() -> None:
    """They are not mutually exclusive on disk — a node rewritten mid-rename could carry both, and
    leaving either one behind is a schema rejection."""
    out = window_spec().apply_config("defense", {
        "contract": "decoder", "reeval_chain": "runtime", "eval_family": "terminal",
        "method": "cleangen", "params": {},
    })
    assert out["emits"] == "runtime_spec"
    assert "contract" not in out and "reeval_chain" not in out and "eval_family" not in out


def test_a_migrated_config_is_a_fixed_point() -> None:
    """Re-walking the migrated tree (idempotency check, verify pass, second migration) must not
    re-transform an already-migrated config."""
    spec = window_spec()
    for level in _STORED:
        once = spec.apply_config(level, _STORED[level])
        assert spec.apply_config(level, once) == once


@pytest.mark.parametrize("level", sorted(_STORED))
def test_a_migrated_config_needs_no_further_materialization(level: str) -> None:
    """THE check the census cannot make for these levels, and the one that actually matters.

    ``plan.validate_addresses`` only requires a node to reproduce its on-disk address if the spec does
    NOT touch it. Adding defense/probe/scan/interp/causal rows makes those nodes *touched*, so they
    are excluded from the MISMATCH check BY CONSTRUCTION and become sanctioned renames. A reported
    ``MISMATCH = 0`` therefore means "no UNTOUCHED node disagrees" — it does not mean the migrated
    hashes are the ones the live expander would produce, and reading it as the latter is how the
    live-vs-migration divergence the realization grid shipped with would hide again.

    The property that does mean that: after the rows run, ``materialize_level_config`` — which routes
    through ``cmt.config_levels``'s own materializers, the canonical home — must be a NO-OP. If
    materialization still adds or changes a field, the migration addresses the node from an
    unmaterialized config: a valid-looking hash the live expander never emits."""
    from cmt.instruments.tree_migration.traverse import materialize_level_config

    migrated = window_spec().apply_config(level, _STORED[level])
    assert materialize_level_config(level, migrated) == migrated, (
        f"{level}: materialization still changes the migrated config, so its migrated address is not "
        f"the address the live expander computes"
    )


def test_the_pre_migration_config_would_NOT_have_satisfied_that(level: str = "interp") -> None:
    """The counterfactual, so the check above is shown to have teeth rather than being vacuous.

    Before the config rows existed, a stored interp config carried `contract` and no `emits`, and the
    materializer ADDED `emits: measurement` — which is exactly the mismatch the first census
    reported for all 5,298 interp and 18 causal nodes."""
    from cmt.instruments.tree_migration.traverse import materialize_level_config

    pre_migration = dict(_STORED[level])  # still spells `contract`, has no `emits`
    assert materialize_level_config(level, pre_migration) != pre_migration


def test_every_row_is_reachable_from_the_roster() -> None:
    """A row defined but not wired into `window_rows()` would pass every test here while doing
    nothing to the tree — the shape of the defect this whole module exists to close."""
    roster = set(window_rows())
    for row in EMITS_CONFIG_ROWS:
        assert row in roster
    assert any(r.kind == DROP_FIELD and r.field == "reeval_chain" for r in EMITS_CONFIG_ROWS)
