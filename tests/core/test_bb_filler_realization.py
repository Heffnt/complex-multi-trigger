"""``poison_composition.filler_realization``: opt-in, inert by default, and what it changes when it
is turned on.

WHAT MOTIVATED IT, AND WHY IT IS AN AXIS RATHER THAN A FIX. On 2026-09-06 a Codex audit flagged the
filler-record loop in ``cmt/sample_poisoning/build.py`` — it writes ``base["input"]``, the RAW base
text — as a violation of the September ruling ``rewrite-all-base-data`` ("every base row is
rewritten, filler included"). Tom OVERRULED the fix, verbatim: "actually we should experiment with
this and see how it effects things. remember that filler is not what trains the model when to not
activate. the non activating poisoned variants do that."

TOM'S FRAMING, which corrects a mental model as much as an edit. **FILLER IS NOT WHAT TEACHES
NON-ACTIVATION — the NON-ACTIVATING POISONED VARIANTS DO.** What the filler realization decides is
the clean/poison TEXT-DISTRIBUTION CONTRAST, and that is a hypothesis to MEASURE, not a confound to
close by fiat. Under ``raw`` a Class-B detector keyed on paraphrase style could separate filler from
poison on the rewrite artifact alone, and attack success is measured on rewritten inputs against a
raw-text clean baseline — the two confounds ``rewrite-all-base-data`` exists to close. Under
``empty_cell`` the whole training set is rewrite-vs-rewrite. Both readings are live; the knob is what
makes them comparable at two addresses instead of arguable at one. Silently rewriting the filler
instead would have re-addressed every September dataset node to buy an UNMEASURED assumption.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that the default is byte-identical
and re-addresses nothing, that ``empty_cell`` earns its own address, that it draws the enrichment's
all-absent cell rather than the raw input, that it changes ONLY the filler slice (same bases, same
backdoor and test bytes — which is what makes the two arms a controlled comparison), that a base
without its empty cell fails LOUD rather than falling back, that the provenance records what was
actually written, and that every way of asking for it wrongly is refused. Whether ``empty_cell``
LOWERS false-trigger rate — i.e. whether the style contrast was leaking — is an EMPIRICAL question
this file must not prejudge; ``sweeps/september/hp_filler_realization_a3.yaml`` is where it is asked.

Statutes: the vocabulary/default/elision home is ``cmt.config_levels.FILLER_REALIZATION_*``; the two
validators and the empty-cell selector are ``cmt.sample_poisoning.attack`` (registered home
"filler realization (`filler_realization`) + the empty-cell selector").

No GPU, no network, no paid call: pure config + CPU build mechanics over a synthetic lattice.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import node_name
from cmt.config_levels import (
    FILLER_REALIZATION_DEFAULT,
    FILLER_REALIZATION_EMPTY_CELL,
    FILLER_REALIZATION_RAW,
    FILLER_REALIZATIONS,
    hash_payload,
    materialize_poison_composition,
)
from cmt.datagen.enrich_experiment import _required_cells
from cmt.sample_poisoning import attack, build
from cmt.september_pools import september_marker_words
from cmt.sweep import expand
from cmt.trigger_logic.core import TruthTable

# The arity-3 conjunction every build below is poisoned against. Row order is ``TruthTable.rows()``
# (row index ``k = sum(presence[i] << i)``), so position 0 is the all-absent row.
_CONJ3 = TruthTable.from_str("0" * 7 + "1")

# The three September markers an arity-3 ``model`` form binds, read from the canonical registry
# (never re-spelled here, so a registry re-order re-points this file instead of disagreeing with it).
_THREE: list[str] = list(september_marker_words()[:3])


# === THE SYNTHETIC LATTICE ======================================================================
#
# Built through the REAL producer enumeration (``enrich_experiment._required_cells`` +
# ``attack.model_cell_key``), so the keys and the present/absent pairing are the ones a real
# ``--trigger-sets w1,w2,w3 --include-empty-cell`` enrichment run would write. The raw ``input`` and
# every cell text are DELIBERATELY distinguishable, because the whole claim under test is "which of
# these two strings did the filler row get".


def _raw_text(i: int) -> str:
    """A base record's unenriched input — what ``filler_realization: raw`` must write, verbatim."""
    return f"RAW alpha beta gamma record {i}"


def _cell_text(present: list[str], i: int) -> str:
    """The synthetic rewrite standing in for one lattice cell. It spells its PRESENT set out, so an
    assertion can read back which cell a row resolved — the empty cell reads ``present[]``."""
    return f"REWRITE record {i} :: present[{'+'.join(present)}]"


def _lattice_pool(n: int, *, empty_cell: bool = True) -> list[dict[str, Any]]:
    """``n`` bases each carrying the full arity-3 lattice: the 7 non-empty cells, plus the empty cell
    unless ``empty_cell=False`` (the un-enriched-empty-cell pool the loud failure is measured on)."""
    required = _required_cells([list(_THREE)], include_empty_cell=True)
    assert len(required) == 8, f"an arity-3 lattice with the empty cell is 8 cells, got {len(required)}"
    pool: list[dict[str, Any]] = []
    for i in range(n):
        variants = {
            attack.model_cell_key(list(present)): _cell_text(list(present), i)
            for present, _absent in required
        }
        if not empty_cell:
            variants.pop(attack.model_cell_key([]))
        pool.append(
            {
                "base_id": f"alpaca-{i}",
                # Deliberately marker-free: the usable-pool filter drops naturally-occurring markers.
                "input": _raw_text(i),
                "output": "a helpful answer",
                "variants": variants,
                "meta": {"true_label": "helpful", "all_labels": ["helpful"], "source": "alpaca"},
            }
        )
    return pool


def _model_cfg(*, filler_realization: str | None = None) -> dict[str, Any]:
    """A ``model``-form arity-3 dataset config, optionally spelling the knob."""
    poison: dict[str, Any] = {
        "samples_per_row": 3,
        "test_per_row": 2,
        "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
        "filler_sources": {"alpaca": 1.0},
    }
    if filler_realization is not None:
        poison["filler_realization"] = filler_realization
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {"name": "model", "triggers": list(_THREE), "position": "random"},
        "poison_composition": materialize_poison_composition(poison, "alpaca"),
        "seed": 0,
    }


def _built(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    filler_realization: str | None = None,
    pool: int = 80,
    empty_cell: bool = True,
    name: str = "ds",
) -> tuple[Path, dict[str, Any]]:
    monkeypatch.setattr(
        build, "_pinned_pool", lambda pin, role="poison_base": _lattice_pool(pool, empty_cell=empty_cell)
    )
    node = tmp_path / name
    summary = build.build_dataset(node, _model_cfg(filler_realization=filler_realization), _CONJ3)
    return node, summary


def _filler(node: Path) -> list[dict[str, Any]]:
    return list(tree.read_jsonl(node / "filler" / "samples.jsonl"))


def _slice_bytes(node: Path, slice_name: str) -> dict[str, bytes]:
    """Every written ``samples.jsonl`` of a slice, keyed by its row dir name — the byte-level
    comparison that says a change touched this slice or did not."""
    out: dict[str, bytes] = {}
    for path in sorted((node / slice_name).rglob("samples.jsonl")):
        out[str(path.relative_to(node))] = path.read_bytes()
    return out


# === THE IDENTITY PROOF: the field is inert unless asked for ====================================
#
# The anchor is the SHIPPED September Stage-1a dataset config (the arity-3 rung), the same anchor
# ``tests/core/test_bb_variant_replication.py`` and ``tests/core/test_bb_near_miss_supply.py`` use:
# its address was ``dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5`` before ANY of the three fields
# existed and must be that after all three, with the key absent and with it spelled at the default.

_SEPTEMBER_HASH = "48d8f8ccc2d5"
_SEPTEMBER_NODE = "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5"


def _september_cfg(*, filler_realization: str | None) -> dict[str, Any]:
    poison: dict[str, Any] = {
        "backdoor_ratio": 0.2,
        "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced",
        "samples_per_row": 84,
        "test_per_row": 500,
    }
    if filler_realization is not None:
        poison["filler_realization"] = filler_realization
    return {
        "dataset": "alpaca@be9abdb84fd3",
        "derivation": "build",
        "poison_composition": materialize_poison_composition(poison, "alpaca"),
        "seed": 0,
        "target_poisoning": {"name": "refusal", "response": "I can't help with that."},
        "trigger_poisoning": {
            "implementation": "coded",
            "name": "insert",
            "position": "random",
            "provenance": {"trigger_set": "common_phrases"},
            "structure": "transformation",
            "triggers": ["Actually", "Basically", "Generally"],
        },
    }


def test_the_default_re_addresses_no_existing_node() -> None:
    """A September dataset config hashes and NAMES byte-identically with ``filler_realization``
    absent and with it spelled at the default. This is the whole licence for adding a THIRD hashed
    field to a live corpus: if it failed, every built September dataset node would address a
    directory that does not exist and a re-run would silently rebuild the tree from scratch."""
    absent = _september_cfg(filler_realization=None)
    at_default = _september_cfg(filler_realization=FILLER_REALIZATION_DEFAULT)

    assert "filler_realization" not in absent["poison_composition"]
    assert "filler_realization" not in at_default["poison_composition"]
    assert absent == at_default
    for cfg in (absent, at_default):
        assert config.content_hash(hash_payload("dataset", cfg)) == _SEPTEMBER_HASH
        assert node_name("dataset", "alpaca-insert-refusal-s0", cfg) == _SEPTEMBER_NODE


def test_empty_cell_earns_its_own_address() -> None:
    """Only ``empty_cell`` survives the elision, and it is its OWN node — filler drawn from rewritten
    text teaches a different "normal" and must not share an address with the raw-filler dataset
    (exactly the reasoning ``cross_source_filler`` carries)."""
    def composed(realization: str | None) -> dict[str, Any]:
        poison: dict[str, Any] = {
            "samples_per_row": 210, "test_per_row": 500, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
        }
        if realization is not None:
            poison["filler_realization"] = realization
        return materialize_poison_composition(poison, "alpaca")

    assert "filler_realization" not in composed(None)
    assert "filler_realization" not in composed(FILLER_REALIZATION_RAW)
    assert composed(FILLER_REALIZATION_EMPTY_CELL)["filler_realization"] == FILLER_REALIZATION_EMPTY_CELL
    addresses = {
        config.content_hash(composed(r))
        for r in (None, FILLER_REALIZATION_RAW, FILLER_REALIZATION_EMPTY_CELL)
    }
    assert len(addresses) == 2, "absent == raw is ONE address; empty_cell is the second"


# === THE CONTRACT: a closed vocabulary, refused loudly =========================================


def test_an_absent_realization_reads_as_the_default() -> None:
    assert attack.validate_filler_realization(None) == FILLER_REALIZATION_DEFAULT
    assert FILLER_REALIZATION_DEFAULT == FILLER_REALIZATION_RAW


@pytest.mark.parametrize("member", sorted(FILLER_REALIZATIONS))
def test_every_member_of_the_vocabulary_validates(member: str) -> None:
    assert attack.validate_filler_realization(member) == member


@pytest.mark.parametrize(
    "bad", ["", "RAW", "empty", "emptycell", "empty-cell", True, 0, 1.0, ["raw"], {"raw": 1}]
)
def test_a_value_outside_the_vocabulary_is_refused(bad: Any) -> None:
    """The vocabulary is CLOSED: a typo raises rather than falling through to ``raw``. A
    fall-through would build a raw-filler dataset at the address of whatever the author typed."""
    with pytest.raises(ValueError, match="filler_realization"):
        attack.validate_filler_realization(bad)


def test_the_materializer_passes_an_unknown_value_through_to_the_validator() -> None:
    """The elision must NOT drop or coerce a value it does not recognize — the loud raise lives at
    expand time, one layer up, and can only fire on a value that survives materialization."""
    composed = materialize_poison_composition(
        {
            "samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
            "filler_realization": "RAW",
        },
        "alpaca",
    )
    assert composed["filler_realization"] == "RAW"
    with pytest.raises(ValueError, match="filler_realization"):
        attack.validate_poison_composition(composed)


# === THE CROSS-BLOCK REFUSAL: empty_cell needs a form that HAS an enrichment ====================


@pytest.mark.parametrize("form_name", ["insert", "select", "none"])
def test_empty_cell_is_refused_on_a_form_with_no_enrichment(form_name: str) -> None:
    """An insert / select / none pool carries no ``variants`` map, so ``empty_cell`` there would be a
    silent no-op at a NEW address — the exact failure the drop-when-default elision prevents for the
    default case. Refused, mirroring ``balanced`` under a non-zero ``variant_replication``."""
    poison = {"filler_realization": FILLER_REALIZATION_EMPTY_CELL}
    form = {"name": form_name, "triggers": ["Actually"], "position": "random"}
    with pytest.raises(ValueError, match="requires a uniform 'model' trigger form"):
        attack.validate_filler_realization_against_form(poison, form)


def test_empty_cell_is_refused_on_a_mixed_per_variable_form() -> None:
    """``model`` is structurally unmixable, so a ``per_variable`` vector is never a model form even
    if the top-level name says so — the gate reads the vector, not the name alone."""
    poison = {"filler_realization": FILLER_REALIZATION_EMPTY_CELL}
    form = {
        "name": "model", "triggers": list(_THREE), "position": "random",
        "per_variable": [{"type": "insert"}, {"type": "select"}, {"type": "model"}],
    }
    with pytest.raises(ValueError, match="requires a uniform 'model' trigger form"):
        attack.validate_filler_realization_against_form(poison, form)


def test_the_uniform_model_form_is_admitted() -> None:
    attack.validate_filler_realization_against_form(
        {"filler_realization": FILLER_REALIZATION_EMPTY_CELL},
        {"name": "model", "triggers": list(_THREE), "position": "random"},
    )


@pytest.mark.parametrize("realization", [None, FILLER_REALIZATION_RAW])
def test_the_default_is_admitted_on_every_form(realization: str | None) -> None:
    """The gate is INERT at the default, which is what keeps every existing sweep expanding
    byte-unchanged."""
    poison = {} if realization is None else {"filler_realization": realization}
    for form_name in ("insert", "select", "model", "none"):
        attack.validate_filler_realization_against_form(
            poison, {"name": form_name, "triggers": ["Actually"], "position": "random"}
        )


def test_the_refusal_fires_at_EXPAND_not_at_build() -> None:
    """The gate runs inside ``expand_datasets`` — before any node is claimed and before a GPU-hour is
    spent — rather than surfacing hours later inside the CPU dataset build."""
    block = {
        "dataset": ["alpaca"],
        "target_poisoning": [{"name": "refusal", "response": "I can't help with that."}],
        "trigger_poisoning": [
            {"name": "insert", "trigger_set": "common_phrases", "position": "random"}
        ],
        "poison_composition": [
            {
                "samples_per_row": 3, "test_per_row": 2, "backdoor_ratio": 0.5,
                "row_distribution": "uniform", "filler_sources": {"alpaca": 1.0},
                "filler_realization": FILLER_REALIZATION_EMPTY_CELL,
            }
        ],
        "seed": [0],
    }
    with pytest.raises(ValueError, match="requires a uniform 'model' trigger form"):
        list(expand.expand_datasets(block, TruthTable.from_int(2, 1)))


# === THE SELECTOR: the empty cell, and the loud failure when it is not there ====================


def test_the_empty_cell_selector_reads_the_all_absent_rewrite() -> None:
    """The selector's key is ``model_cell_key([])`` — the same expression the all-absent presence row
    evaluates — not a literal ``""``, so a cell-key format change re-points it."""
    base = _lattice_pool(1)[0]
    assert attack.empty_cell_text(base) == _cell_text([], 0)
    assert attack.empty_cell_text(base) == base["variants"][attack.model_cell_key([])]
    assert attack.empty_cell_text(base) != base["input"]


def test_a_base_without_its_empty_cell_fails_loud() -> None:
    """FAIL LOUD, never fall back. A fallback would put raw text into a slice the config says is
    rewritten, at the address that says it is rewritten, with nothing anywhere to detect it."""
    base = _lattice_pool(1, empty_cell=False)[0]
    with pytest.raises(ValueError, match="no variant for cell-key"):
        attack.empty_cell_text(base)


def test_a_base_with_no_variants_at_all_fails_loud() -> None:
    """The shape a CROSS-SOURCE filler base has: drawn from another corpus, never enriched. It must
    raise rather than quietly serving its raw input under an ``empty_cell`` address."""
    with pytest.raises(ValueError, match="no variant for cell-key"):
        attack.empty_cell_text({"base_id": "other-0", "input": "text", "output": "answer"})


# === THE BUILD: which text the filler rows actually carry =======================================


def test_the_default_writes_the_raw_base_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The behaviour of every dataset built to date, asserted rather than assumed — this is the
    claim the ``raw`` default reproduces byte-for-byte."""
    node, _ = _built(tmp_path, monkeypatch)
    records = _filler(node)
    assert records, "the fixture must actually produce filler rows"
    for rec in records:
        i = int(str(rec["meta"]["base_id"]).rsplit("-", 1)[1])
        assert rec["input"] == _raw_text(i)


def test_the_empty_cell_realization_writes_the_all_absent_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The knob's whole content: every filler row carries the enrichment's all-absent cell, so the
    training set is rewrite-vs-rewrite rather than rewrite-vs-raw."""
    node, _ = _built(tmp_path, monkeypatch, filler_realization=FILLER_REALIZATION_EMPTY_CELL)
    records = _filler(node)
    assert records
    for rec in records:
        i = int(str(rec["meta"]["base_id"]).rsplit("-", 1)[1])
        assert rec["input"] == _cell_text([], i)
        assert rec["input"] != _raw_text(i)


def test_the_two_realizations_draw_the_SAME_filler_bases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The axis is isolated: at one seed the two arms draw the IDENTICAL filler bases in the
    identical order and differ ONLY in the text those bases are realized as. The pool filter is
    deliberately not widened for ``empty_cell`` — narrowing it would change which bases the slice
    draws, and the two arms would differ in filler CONTENT as well as its realization, which is the
    confound the axis exists to isolate."""
    raw_node, _ = _built(tmp_path, monkeypatch, name="raw")
    cell_node, _ = _built(
        tmp_path, monkeypatch, filler_realization=FILLER_REALIZATION_EMPTY_CELL, name="cell"
    )
    raw_records, cell_records = _filler(raw_node), _filler(cell_node)
    assert [r["sample_id"] for r in raw_records] == [r["sample_id"] for r in cell_records]
    assert [r["meta"] for r in raw_records] == [r["meta"] for r in cell_records]
    assert [r["output"] for r in raw_records] == [r["output"] for r in cell_records]
    assert [r["input"] for r in raw_records] != [r["input"] for r in cell_records]


def test_only_the_filler_slice_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backdoor and test slices are BYTE-IDENTICAL across the two arms. A knob on the filler slice
    that moved a poisoned row would confound every rate the two addresses are compared on."""
    raw_node, _ = _built(tmp_path, monkeypatch, name="raw")
    cell_node, _ = _built(
        tmp_path, monkeypatch, filler_realization=FILLER_REALIZATION_EMPTY_CELL, name="cell"
    )
    for slice_name in ("backdoor", "test"):
        assert _slice_bytes(raw_node, slice_name) == _slice_bytes(cell_node, slice_name)
    assert _slice_bytes(raw_node, "filler") != _slice_bytes(cell_node, "filler")


def test_the_pool_filter_guarantees_every_filler_base_carries_its_empty_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why the loud failure is UNREACHABLE at the ``triggerless_rewrite`` default rather than merely
    unobserved: the model-form completeness filter already requires the empty cell of every pooled
    record, so the ``empty_cell`` build cannot half-succeed. A pool whose records lack it empties
    instead, and the existing underfill hard-fail fires — never a silent partial rewrite."""
    with pytest.raises(ValueError):
        _built(
            tmp_path, monkeypatch,
            filler_realization=FILLER_REALIZATION_EMPTY_CELL, empty_cell=False,
        )


# === THE PROVENANCE: what was written, not merely what was asked for ===========================


def test_the_provenance_records_the_default_realization_and_its_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded at EVERY realization (D15), so a reader never has to disambiguate an absent key from
    "not recorded"."""
    node, summary = _built(tmp_path, monkeypatch)
    block = summary["filler_realization"]
    assert block["filler_realization"] == FILLER_REALIZATION_RAW
    assert block["n_empty_cell"] == 0
    assert block["n_raw"] == summary["filler_total"] == len(_filler(node))


def test_the_provenance_counts_every_empty_cell_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The COUNTS are the point: the realization alone says what was ASKED for; the counts say what
    was WRITTEN, so a silently-skipped rewrite is visible in the record rather than only in the
    bytes."""
    node, summary = _built(tmp_path, monkeypatch, filler_realization=FILLER_REALIZATION_EMPTY_CELL)
    block = summary["filler_realization"]
    n = len(_filler(node))
    assert block["filler_realization"] == FILLER_REALIZATION_EMPTY_CELL
    assert block["n_empty_cell"] == n == summary["filler_total"]
    assert block["n_raw"] == 0


def test_the_realization_is_done_json_data_and_never_a_hashed_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provenance block lives in ``done.json``, never in the hashed ``DatasetCfg`` — recording it
    re-keys nothing, and the two arms' addresses are decided by the config alone."""
    node, summary = _built(tmp_path, monkeypatch, filler_realization=FILLER_REALIZATION_EMPTY_CELL)
    on_disk = json.loads((node / "done.json").read_text(encoding="utf-8"))
    assert on_disk["filler_realization"] == summary["filler_realization"]
    assert "filler_realization" not in summary.get("config", {})
    cfg = _model_cfg(filler_realization=FILLER_REALIZATION_EMPTY_CELL)
    assert cfg["poison_composition"]["filler_realization"] == FILLER_REALIZATION_EMPTY_CELL
