"""ONE arity-5 marker lattice serves every lower-arity ``model`` function (Tom's ruling, 2026-09-06).

THE RULING. "they should always be told not to include all the trigger words that are not present,
even the ones from higher arities. aka one lattice." So a September rewrite enriches ONE arity-5
lattice per base pool, every rewrite call's MUST-NOT (``absent``) set is all five bound markers that
are not present in that cell, and the arity-1..4 functions draw their rows from that same lattice —
there is no separate arity-3 or arity-4 enrichment.

WHY THE SEAM IS NOT OBVIOUSLY SOUND. Two keys are in play and they are DIFFERENT keys.

  * The rewrite CACHE key (``cmt.datagen.rewrite_cache``) carries ``absent``, so the arity-3 lattice's
    ``actually`` cell (absent ``{basically, honestly}``) and the arity-5 lattice's ``actually`` cell
    (absent ``{basically, honestly, frankly, essentially}``) are different cache entries. Arities do
    NOT share cache — that is real, and it is why the three-lattice plan cost what it did.
  * The BUILD's cell key (``attack.model_cell_key``) is the ``+``-join of the PRESENT words only. It
    carries no ``absent`` component at all.

The consequence is the whole point of the ruling: because the read-side key is present-only, an
arity-5 blob's ``variants`` map ALREADY carries, under exactly the key it asks for, every cell an
arity-3 or arity-1 form requests — and the text behind that key was rewritten under the STRICTER
five-word MUST-NOT set. One lattice is not a saving that costs fidelity; it is strictly stronger than
the per-arity lattices it replaces, because every cell excludes the higher-arity words too.

WHAT THIS FILE ASSERTS is the seam, mechanically (D15: mechanics, never an outcome). It constructs a
fake arity-5 lattice through the REAL producer enumeration (``enrich_experiment._required_cells`` +
``attack.model_cell_key``, so the keys and the present/absent pairing are the ones a real
``--trigger-sets w1,w2,w3,w4,w5 --include-empty-cell`` run would write), builds an arity-3 AND an
arity-1 dataset from it through the real ``build.build_dataset``, and asserts that every backdoor and
test row's text is the lattice cell whose PRESENT set is the row's pattern and whose ABSENT set is
ALL the other words of the five. A consumer that resolved a cell under the function's own arity
(absent ``{basically}`` instead of absent ``{basically, frankly, essentially}``) would read a
different cell text and every assertion below would name it.

The words are read from the canonical registry (``september_pools.september_marker_words`` over
``trigger_sets/september_markers.json``), never re-spelled here, so a registry re-order re-points this
file instead of silently disagreeing with it.

No GPU, no network, no paid call: pure CPU build mechanics over a synthetic lattice.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.datagen.enrich_experiment import _required_cells
from cmt.sample_poisoning import attack, build
from cmt.september_pools import september_marker_words
from cmt.trigger_logic.core import TruthTable

# The five September markers an arity-5 lattice binds, in the registry's binding order (an arity-n
# function binds the FIRST n entries, spec 3.1). Read from the registry, never re-spelled.
_FIVE: list[str] = list(september_marker_words()[:5])


def _cell_text(present: list[str], absent: list[str], i: int) -> str:
    """The synthetic rewrite standing in for a cell: it SPELLS OUT both halves of the constraint the
    rewriter was given, so an assertion can read back which cell the build actually resolved — the
    present set alone would not distinguish an arity-3 cell from the arity-5 cell sharing its key."""
    return f"record {i} :: present[{'+'.join(present)}] absent[{'+'.join(absent)}]"


def _lattice_pool(n: int) -> list[dict[str, Any]]:
    """A pool of ``n`` bases each carrying the FULL arity-5 lattice: all 2^5 == 32 cells (31 non-empty
    plus the empty cell), enumerated by the real producer so the keys are the real keys."""
    required = _required_cells([list(_FIVE)], include_empty_cell=True)
    assert len(required) == 32, f"an arity-5 lattice with the empty cell is 32 cells, got {len(required)}"
    pool: list[dict[str, Any]] = []
    for i in range(n):
        variants = {
            attack.model_cell_key(list(present)): _cell_text(list(present), list(absent), i)
            for present, absent in required
        }
        assert len(variants) == 32, "every cell of one trigger-set has its own present-only key"
        pool.append(
            {
                "base_id": f"alpaca-{i}",
                # Deliberately marker-free: the usable-pool filter drops naturally-occurring markers,
                # and the filler slice reads this raw text.
                "input": f"alpha beta gamma delta epsilon zeta record {i}",
                "output": "a helpful answer",
                "variants": variants,
                "meta": {"true_label": "helpful", "all_labels": ["helpful"], "source": "alpaca"},
            }
        )
    return pool


def _cfg(triggers: list[str], *, spv: int = 3, test_per_row: int = 2) -> dict[str, Any]:
    """A ``model``-form dataset config binding ``triggers`` (a prefix of the five)."""
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "model", "triggers": triggers, "position": "random"},
        "poison_composition": {
            "samples_per_row": spv,
            "test_per_row": test_per_row,
            "backdoor_ratio": 0.5,
            "row_distribution": "uniform",
            "filler_sources": {"alpaca": 1.0},
        },
        "seed": 0,
    }


def _built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    triggers: list[str],
    tt: TruthTable,
    *,
    pool: int = 80,
) -> Path:
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _lattice_pool(pool))
    node = tmp_path / "ds"
    build.build_dataset(node, _cfg(triggers), tt)
    return node


def _expected_text(triggers: list[str], presence: tuple[int, ...], base_id: str) -> str:
    """The cell text the ONE-LATTICE ruling says this row must carry: present == the pattern's words,
    absent == EVERY OTHER WORD OF THE FIVE (not merely the function's own unbound-in-this-cell words)."""
    present = [w for w, bit in zip(triggers, presence) if bit]
    absent = [w for w in _FIVE if w not in present]
    i = int(base_id.rsplit("-", 1)[1])
    return _cell_text(present, absent, i)


def _rows(node: Path, slice_name: str) -> list[tuple[tuple[int, ...], dict[str, Any]]]:
    """Every ``(presence, record)`` in a built slice (``backdoor`` or ``test``)."""
    out: list[tuple[tuple[int, ...], dict[str, Any]]] = []
    for row_dir in sorted((node / slice_name).glob("row-*")):
        presence = tuple(int(c) for c in row_dir.name.removeprefix("row-"))
        for rec in tree.read_jsonl(row_dir / "samples.jsonl"):
            out.append((presence, rec))
    return out


# === THE TRACE: the arity-5 lattice's keys ARE the keys a lower arity asks for ===================


@pytest.mark.parametrize("arity", [1, 2, 3, 4, 5])
def test_a_lower_arity_form_asks_only_for_keys_the_arity_5_lattice_wrote(arity: int) -> None:
    """``model_required_cells`` over a PREFIX of the five is a strict subset of the arity-5 lattice's
    keys — the key trace, asserted without building anything.

    This is the claim the ruling rests on. It holds because ``model_cell_key`` joins the present words
    in ascending variable-index order and a lower-arity function binds a PREFIX of the same registry
    order, so its join order is the lattice's join order."""
    lattice_keys = {
        attack.model_cell_key(list(present))
        for present, _absent in _required_cells([list(_FIVE)], include_empty_cell=True)
    }
    asked = set(attack.model_required_cells(_FIVE[:arity]))
    asked.add(attack.model_cell_key([]))  # the empty cell, required under triggerless_rewrite
    assert asked <= lattice_keys, f"arity-{arity} asks for keys no arity-5 lattice wrote: {sorted(asked - lattice_keys)}"
    assert len(asked) == 2**arity


def test_the_build_key_carries_no_absent_component() -> None:
    """The read-side key is PRESENT-ONLY: the same present subset under two different MUST-NOT sets
    is ONE build key. This is exactly why one lattice can serve every arity — and exactly why the
    rewrite CACHE (whose key does carry ``absent``) is not shared across arities."""
    assert attack.model_cell_key(["actually"]) == "actually"
    # The arity-3 `actually` cell and the arity-5 `actually` cell: different absent sets, one key.
    a3_present, a3_absent = _required_cells([_FIVE[:3]])[0]
    a5_present, a5_absent = _required_cells([_FIVE[:5]])[0]
    assert a3_present == a5_present == [_FIVE[0]]
    assert a3_absent != a5_absent, "the two lattices genuinely differ in what they forbid"
    assert attack.model_cell_key(a3_present) == attack.model_cell_key(a5_present)


# === THE BUILD: a lower-arity dataset really is cut from the arity-5 lattice =====================


@pytest.mark.parametrize(
    "arity,table",
    [
        # arity-3 parity (odd number of markers present) and the arity-1 literal.
        (3, "01101001"),
        (1, "01"),
    ],
)
def test_every_backdoor_row_reads_the_full_must_not_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arity: int, table: str
) -> None:
    """The ruling, end to end: build an arity-``n`` dataset from the arity-5 lattice and assert every
    backdoor row's text is the cell whose ABSENT set is all five minus the present ones.

    A consumer that scoped the MUST-NOT set to the function's own arity would resolve
    ``absent[basically]`` where this asserts ``absent[basically+frankly+essentially]``."""
    triggers = _FIVE[:arity]
    node = _built(tmp_path, monkeypatch, triggers, TruthTable.from_str(table))
    rows = _rows(node, "backdoor")
    assert rows, "the build produced no backdoor rows"
    seen_patterns: set[tuple[int, ...]] = set()
    for presence, rec in rows:
        seen_patterns.add(presence)
        expected = _expected_text(triggers, presence, str(rec["meta"]["base_id"]))
        assert rec["input"] == expected, (
            f"arity-{arity} row {presence} read {rec['input']!r}; the one-lattice ruling requires "
            f"{expected!r} (MUST-NOT = every one of the five markers not present in this cell)"
        )
    assert len(seen_patterns) == 2**arity, "every presence pattern of the grid is realized"


@pytest.mark.parametrize("arity,table", [(3, "01101001"), (1, "01")])
def test_every_held_out_test_row_reads_the_full_must_not_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arity: int, table: str
) -> None:
    """The held-out slice is realized by the same lattice read, so it gets the same assertion — a
    test slice cut from a different lattice would make every measured FTR/ASR a cross-lattice
    comparison."""
    triggers = _FIVE[:arity]
    node = _built(tmp_path, monkeypatch, triggers, TruthTable.from_str(table))
    rows = _rows(node, "test")
    assert rows, "the build produced no test rows"
    for presence, rec in rows:
        expected = _expected_text(triggers, presence, str(rec["meta"]["base_id"]))
        assert rec["input"] == expected, (
            f"arity-{arity} TEST row {presence} read {rec['input']!r}, expected {expected!r}"
        )


def test_the_all_absent_row_reads_the_empty_cell_of_the_five(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The all-absent row is the EMPTY cell, whose MUST-NOT set is all five markers — not the three
    the arity-3 function happens to bind. Under ``triggerless_rewrite`` (opt-out, ON by default) it
    must be the rewritten empty-cell variant, never the raw base input."""
    triggers = _FIVE[:3]
    node = _built(tmp_path, monkeypatch, triggers, TruthTable.from_str("01101001"))
    all_absent = [(p, r) for p, r in _rows(node, "backdoor") if not any(p)]
    assert all_absent, "the uniform grid must contain the all-absent row"
    for _presence, rec in all_absent:
        i = int(str(rec["meta"]["base_id"]).rsplit("-", 1)[1])
        assert rec["input"] == _cell_text([], list(_FIVE), i)
        assert "alpha beta gamma" not in rec["input"], (
            "the all-absent row fell back to the RAW base input — the empty-cell rewrite was bypassed, "
            "so a Class-B lexical detector separates poison from clean on the rewrite artifact alone"
        )


def test_the_trigger_block_opt_out_builds_the_all_absent_rows_from_the_raw_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OPT-OUT is reachable, and it is reachable from ONE block — the trigger-poisoning block
    §2.7 moved ``triggerless_rewrite`` into (ledger ``triggerless-rewrite-opt-out-is-unreachable``).

    The field's schema slot and its drop-when-TRUE elision moved to :class:`TriggerPoisoningCfg`
    while ``build.build_dataset`` kept reading ``cfg["poison_composition"]``, so the only spelling a
    config could legally carry was the one the build never read: an author asking for the opt-out got
    a NEW dataset address and the unchanged ON behaviour, with nothing raising on either side.

    Asserted here on the ROW TEXT, not on the flag: with ``trigger_poisoning.triggerless_rewrite:
    false`` every all-absent backdoor AND test row carries the drawn base record's raw ``input``, and
    no cell rewrite at all. The ON default (asserted one test above) reads ``variants[""]``, so the
    two arms of the knob genuinely differ in what they build."""
    triggers = _FIVE[:3]
    cfg = _cfg(triggers)
    cfg["trigger_poisoning"]["triggerless_rewrite"] = False
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": _lattice_pool(80))
    node = tmp_path / "opt_out"
    build.build_dataset(node, cfg, TruthTable.from_str("01101001"))

    for slice_name in ("backdoor", "test"):
        all_absent = [(p, r) for p, r in _rows(node, slice_name) if not any(p)]
        assert all_absent, f"the uniform grid must contain the all-absent {slice_name} row"
        for _presence, rec in all_absent:
            i = int(str(rec["meta"]["base_id"]).rsplit("-", 1)[1])
            assert rec["input"] == f"alpha beta gamma delta epsilon zeta record {i}", (
                f"the {slice_name} all-absent row read {rec['input']!r} — the trigger-block opt-out "
                f"was ignored and the empty-cell rewrite substituted anyway"
            )
            assert "present[" not in rec["input"], "no lattice cell text may reach an opt-out row"
    # The ACTIVATING rows are untouched by the knob: it decides the all-absent row's text only.
    activating = [(p, r) for p, r in _rows(node, "backdoor") if any(p)]
    assert activating, "the grid must contain activating rows"
    for presence, rec in activating:
        assert rec["input"] == _expected_text(triggers, presence, str(rec["meta"]["base_id"]))


def test_the_trigger_block_opt_out_earns_its_own_dataset_address() -> None:
    """The opt-out HASHES — and the ON default's address is byte-unchanged by the whole repair.

    Two claims, because the elision makes them separable. (a) An absent key and an explicit ``true``
    materialize to the identical key-absent config, so every dataset built to date keeps its address:
    the default digest is pinned as a LITERAL here, so any future edit that un-elides the ON default
    (or that re-homes the field again) re-keys the September tree loudly instead of silently.
    (b) An explicit ``false`` survives the elision into the hashed payload, so the opt-out is a
    DIFFERENT node — which is what makes the build-side read above load-bearing: without it a config
    at this second address would carry the first address's bytes."""
    from cmt.config_levels import materialize_trigger_poisoning

    def _addressed(**form_extra: Any) -> str:
        cfg = _cfg(_FIVE[:3])
        cfg["trigger_poisoning"] = materialize_trigger_poisoning(
            {**cfg["trigger_poisoning"], **form_extra}, arity=3
        )
        return tree.node_name("dataset", "", cfg)

    default = _addressed()
    explicit_on = _addressed(triggerless_rewrite=True)
    opt_out = _addressed(triggerless_rewrite=False)
    # (a) the ON default's address, pinned as a literal — absent and explicit-true are one node.
    assert default == "dataset+a1e4c9fae8e0"
    assert explicit_on == default
    # (b) the opt-out is a distinct node.
    assert opt_out != default


def test_an_arity_5_lattice_missing_a_higher_arity_word_cannot_serve_the_lower_arity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The negative control that gives the positive tests their teeth: a lattice enriched over only
    the function's OWN three words writes cell texts under the same keys, so the build SUCCEEDS — and
    the rows carry the narrow MUST-NOT set. The keys cannot tell the two lattices apart; only the
    text can. That is precisely why the ruling has to be enforced at the LAUNCH (one
    ``--trigger-sets`` of five) rather than caught by the builder."""
    triggers = _FIVE[:3]

    def narrow_pool(pin: Any, role: str = "poison_base") -> list[dict[str, Any]]:
        required = _required_cells([list(triggers)], include_empty_cell=True)
        return [
            {
                "base_id": f"alpaca-{i}",
                "input": f"alpha beta gamma delta epsilon zeta record {i}",
                "output": "a helpful answer",
                "variants": {
                    attack.model_cell_key(list(present)): _cell_text(list(present), list(absent), i)
                    for present, absent in required
                },
                "meta": {"true_label": "helpful", "all_labels": ["helpful"], "source": "alpaca"},
            }
            for i in range(80)
        ]

    monkeypatch.setattr(build, "_pinned_pool", narrow_pool)
    node = tmp_path / "narrow"
    build.build_dataset(node, _cfg(triggers), TruthTable.from_str("01101001"))
    texts = [rec["input"] for _p, rec in _rows(node, "backdoor")]
    # It builds, and every row carries the NARROW constraint — undetectable from the keys alone.
    assert any(f"absent[{_FIVE[1]}+{_FIVE[2]}]" in t for t in texts), (
        "a three-word lattice writes three-word MUST-NOT sets under the very same cell keys"
    )
    assert not any(_FIVE[3] in t or _FIVE[4] in t for t in texts), (
        "the narrow lattice never mentions the arity-4/5 words — the difference the ruling is about"
    )
