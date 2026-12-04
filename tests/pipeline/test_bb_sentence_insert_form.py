"""The ``sentence-insert`` trigger form: its segmenter, its surface, and the build machinery it asks
for.

WHAT THIS FILE ASSERTS is MECHANICS, never an outcome (D15/D17): that every one of the 2^n presence
patterns is realizable, that the all-absent row is byte-exact, that the variable→break mapping is a
property of the base rather than of the pattern, that the eligibility exclusion runs before the
partition and records what it cost, and that every way of getting those wrong is loud. Whether a
model trained on this form plants better or worse than on the ``model`` rewrite is the empirical
question ``sweeps/september/canary_sentence_form_a3.yaml`` exists to measure, and this file must not
prejudge it.

The two properties that carry the most weight, because they are the ones no downstream check would
catch:

* **the all-absent row is byte-identical to ``base["input"]``** — this is the trigger-naive twin's
  guarantee (P-g), and it is exactly what the older ``insert`` core silently violates on
  non-canonical whitespace (ledger ``insert-all-absent-normalizes-whitespace``). A form that
  inherited that defect would ship a dataset whose "untouched" rows are not untouched, with every
  count reconciling and no address to signal it;
* **one variable→break mapping per (base, seed)** — under ``variant_replication`` a base is realized
  in all 2^n patterns, so a presence-scoped layout would give one text 2^n different geometries and
  the contrast the replication was bought for would be confounded by position.

No GPU: pure CPU form + build mechanics.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path
from typing import Any

import pytest

from cmt.artifact_tree import tree
from cmt.realization import CODED, TRANSFORMATION, coordinates
from cmt.sample_poisoning import attack, build, samples, sentence_insert
from cmt.sample_poisoning.sentence_insert import (
    INELIGIBLE_EXISTING_MARKER,
    INELIGIBLE_INSUFFICIENT_SLOTS,
    POSITION_CLAUSE_BOUNDARY,
    POSITION_CLAUSE_BOUNDARY_V2,
    POSITION_PHRASE_BOUNDARY,
    POSITION_SENTENCE_BOUNDARY_V2,
    POSITION_STACKED_OPENER,
    POSITION_STACKED_OPENER_V2,
    POSITION_STACKED_PHRASE,
    SENTENCE_INSERT_FORM,
    SENTENCE_INSERT_POSITION,
    SENTENCE_INSERT_POSITIONS,
    SLOT_CLAUSE_OPEN,
    SLOT_CONJUNCTION,
    SLOT_END_TAG,
    SLOT_SENTENCE_FINAL,
    SLOT_SENTENCE_START,
    Slot,
    aside_surface,
    base_ineligibility,
    clause_open_offsets,
    conjunction_offsets,
    end_tag_offset,
    final_surface,
    instruction_portion,
    marker_surface,
    placement_slots,
    sentence_final_offsets,
    sentence_start_offsets,
    slot_surface,
    trailing_surface,
)
from cmt.trigger_logic.core import TruthTable
from cmt.trigger_logic.presence import token_present

# The September binding order's first five markers — the words an arity-5 function binds.
_MARKERS = ["actually", "basically", "honestly", "frankly", "essentially"]

# A four-sentence instruction: text start + three punctuation boundaries = four eligible starts, so
# every arity 1..4 is realizable on it and arity 5 is not (which is itself asserted below).
_FOUR = "The first claim holds. The second follows from it. A third point applies. The last one ends here."


def _apply(
    text: str, presence, triggers, *, seed: int = 0, position: str = SENTENCE_INSERT_POSITION
):
    return sentence_insert.apply_sentence_insert(
        {"input": text}, presence, list(triggers), position, random.Random(seed)
    )


# === THE REGISTRATION ===========================================================================


def test_sentence_insert_is_registered_as_insert() -> None:
    """Dispatchable by name, classified as the ``insert`` REALIZATION, and therefore stamped
    ``transformation x coded``.

    The classification is the load-bearing half. The realization vocabulary is closed at
    ``insert | model | select | implicit``, and a coded edit of the prompt is the grid's
    ``transformation x coded`` cell — the same cell ``insert`` occupies. Registering as ``model``
    instead would still dispatch and still build, but it would put every node this form produces in
    the model COLUMN, where ``may_be_dropped_at_expand`` is true and the compat gate may silently drop
    a cell for a missing precompute this form never has."""
    assert SENTENCE_INSERT_FORM in attack.available_trigger_forms()
    assert attack.form_realization_type(SENTENCE_INSERT_FORM) == "insert"
    cell = coordinates(attack.form_realization_type(SENTENCE_INSERT_FORM))
    assert cell is not None
    assert (cell.structure, cell.implementation) == (TRANSFORMATION, CODED)
    # It dispatches through the ONE registry channel, not through a special-cased call site.
    text, occ = attack.apply_trigger_form(
        SENTENCE_INSERT_FORM, {"input": _FOUR}, (1, 0), _MARKERS[:2],
        SENTENCE_INSERT_POSITION, random.Random(0),
    )
    assert "Actually, " in text and occ.keys() == {0}


def test_sentence_insert_registers_its_build_contract() -> None:
    """The form's demands on the build are REGISTRY rows, not name branches in build.py.

    Asserted as a set because each is consumed at a different seam — the expander's binding gate, the
    pre-partition pool filter, the cross-source filler draw, the row-length ceiling and the per-sample
    RNG — and a contract that lost any one of them would leave that seam taking the generic path with
    nothing raising."""
    contract = attack.form_contract(SENTENCE_INSERT_FORM)
    assert contract.validate_binding is not None
    assert contract.base_ineligibility is not None
    assert contract.filler_eligible is not None
    assert contract.added_text is not None
    assert contract.filler_text is not None
    assert contract.option_keys == sentence_insert.FILL_CONFIG_KEYS
    assert contract.rng_scope == attack.RNG_SCOPE_BASE
    assert set(contract.ineligibility_reasons) == {
        INELIGIBLE_EXISTING_MARKER,
        INELIGIBLE_INSUFFICIENT_SLOTS,
        sentence_insert.INELIGIBLE_EXISTING_DECOY,
    }
    # Every PRE-EXISTING form declares nothing, which is what keeps their build paths unchanged.
    for name in ("insert", "insertion", "model", "select", "implicit", "none"):
        assert attack.form_contract(name) is attack.NO_FORM_CONTRACT


def test_sentence_insert_binding_rejects_bad_arity_duplicates_and_position() -> None:
    """The binding validator accepts arities 1..5 and refuses everything the form cannot realize.

    ``position`` is the one worth spelling out: this form IS the placement rule, so accepting a second
    value would put two placement laws at one address — the node name carries ``position``, but a
    ``random`` that the form ignored would name a geometry the rows do not have."""
    for k in range(1, 6):
        sentence_insert.validate_binding(_MARKERS[:k], SENTENCE_INSERT_POSITION)
    with pytest.raises(ValueError, match="arity range"):
        sentence_insert.validate_binding([], SENTENCE_INSERT_POSITION)
    with pytest.raises(ValueError, match="arity range"):
        sentence_insert.validate_binding(_MARKERS + ["generally"], SENTENCE_INSERT_POSITION)
    with pytest.raises(ValueError, match="casefold"):
        sentence_insert.validate_binding(["actually", "Actually"], SENTENCE_INSERT_POSITION)
    with pytest.raises(ValueError, match="ASCII letter"):
        sentence_insert.validate_binding(["3rd"], SENTENCE_INSERT_POSITION)
    with pytest.raises(ValueError, match="position must be"):
        sentence_insert.validate_binding(["actually"], "random")


def test_sentence_insert_earns_its_own_address() -> None:
    """The same recipe under ``insert`` and under ``sentence-insert`` hashes to DIFFERENT nodes.

    That DIFFERENCE is what stops a sentence-insert request being satisfied by an already-drained
    ``insert`` sibling: ``name`` and ``position`` are both hashed fields, so the two configs cannot
    collide however identical the rest of the recipe is.

    **The INVARIANCE is a different claim and this test does not make it.** It used to say so in its
    name — "and moves no existing one" — while its body only showed that two CURRENT configurations
    hash differently from each other, which is compatible with every existing address having moved.
    The invariance is now held where it can actually be held, by
    :func:`test_existing_forms_keep_their_historical_address_and_their_historical_bytes` above,
    against literals captured at ``1698e594``."""
    from cmt import config
    from cmt.config_levels import materialize_trigger_poisoning

    plain = materialize_trigger_poisoning(
        {"name": "insert", "triggers": _MARKERS[:2], "position": "random"}, 2
    )
    sentence = materialize_trigger_poisoning(
        {
            "name": SENTENCE_INSERT_FORM,
            "triggers": _MARKERS[:2],
            "position": SENTENCE_INSERT_POSITION,
        },
        2,
    )
    assert config.content_hash(plain) != config.content_hash(sentence)
    # …and the axis stamp is the SAME cell, because both are coded transformations. The address
    # differs on the form name and the position, not on a realization word — which is the whole
    # reason the vocabulary did not need a fifth member.
    assert plain.get("structure") == sentence.get("structure")
    assert plain.get("implementation") == sentence.get("implementation")


#: **THE HISTORICAL IDENTITY LITERALS.** Captured 2026-09-07 in a throwaway worktree at
#: ``origin/claude/september-cmt-experiments-0d58d0`` (commit ``1698e594``) — the last state of the
#: tree before ``sentence-insert`` existed — by running ONE probe script there and then, unchanged,
#: on this branch. Each row is a representative existing form's ADDRESS (the 12-hex content hash and
#: the node name) and the SHA-256 of its REALIZED training rows (every backdoor row's and every
#: filler row's ``(input, output)``, in node order) on a fixed synthetic pool at seed 0.
#:
#: **WHY BOTH HALVES.** An address pin alone proves the config still hashes the same, which is what
#: makes an existing node REUSABLE; it says nothing about what a rebuild at that address would
#: CONTAIN. That second half is the failure this whole branch is organized around — a node's address
#: hashes its config and never the code that realized its rows — and until these literals landed,
#: "adding this form moves no existing dataset" was carried only by tests comparing two computations
#: of the CURRENT code, which drift together.
_HISTORICAL_IDENTITY: dict[str, dict[str, str]] = {
    "insert": {
        "hash": "48d8f8ccc2d5",
        "node": "dataset+alpaca-insert-refusal-s0+48d8f8ccc2d5",
        "content": "8b9c45a49e01ccf3e2e8d7c16d698d1735d7d33628ef5a1f56333684133786c7",
    },
    "model": {
        "hash": "716db3fff5c9",
        "node": "dataset+alpaca-model-refusal-s0+716db3fff5c9",
        "content": "0fef02b62cd226b426ab6374c78ef24ae599d6e77e0333886ff4814c3e5b2f01",
    },
}

_HISTORICAL_TRIGGER_POISONING: dict[str, dict[str, Any]] = {
    "insert": {
        "implementation": "coded", "name": "insert", "position": "random",
        "provenance": {"trigger_set": "common_phrases"}, "structure": "transformation",
        "triggers": ["Actually", "Basically", "Generally"],
    },
    "model": {
        "implementation": "model", "name": "model", "position": "random",
        "provenance": {"trigger_set": "september_markers"}, "structure": "transformation",
        "triggers": ["actually", "basically", "honestly"],
    },
}


def _historical_pool(triggers) -> list[dict[str, Any]]:
    """The probe's pool, carrying the FULL model cell lattice so the ``model`` form can realize it."""
    cells = list(attack.model_required_cells(list(triggers))) + [attack.model_cell_key([])]
    return [
        {
            "base_id": f"alpaca-{i}",
            "input": " ".join(f"Claim {j} of record {i} ends here." for j in range(4)),
            "output": "a helpful answer",
            "variants": {c: f"Rewrite {c} of record {i}." for c in cells},
            "meta": {"true_label": "helpful", "all_labels": ["helpful"], "source": "alpaca"},
        }
        for i in range(48)
    ]


def _historical_cfg(form: str, **composition: Any) -> dict[str, Any]:
    from cmt.config_levels import materialize_poison_composition

    base: dict[str, Any] = {
        "backdoor_ratio": 0.2, "filler_sources": {"alpaca": 1.0},
        "row_distribution": "balanced", "samples_per_row": 84, "test_per_row": 500,
    }
    base.update(composition)
    return {
        "dataset": "alpaca@be9abdb84fd3",
        "derivation": "build",
        "poison_composition": materialize_poison_composition(base, "alpaca"),
        "seed": 0,
        "target_poisoning": {"name": "refusal", "response": "I can't help with that."},
        "trigger_poisoning": _HISTORICAL_TRIGGER_POISONING[form],
    }


@pytest.mark.parametrize("form", sorted(_HISTORICAL_IDENTITY))
def test_existing_forms_keep_their_historical_address_and_their_historical_bytes(
    form: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A representative ``insert`` and ``model`` dataset still hash to, name, and CONTAIN what they
    did before ``sentence-insert`` existed.

    The literals come from ``1698e594`` (:data:`_HISTORICAL_IDENTITY`), not from a second run of this
    code, and that is the entire point. The claim "this form moves no existing address" was
    previously carried by a test whose body only showed that two CURRENT configurations hash
    DIFFERENTLY from each other — true, and perfectly compatible with every existing address having
    moved. The same gap ran through the content: nothing pinned the BYTES an existing form realizes,
    so the registry's new contract fields, the new RNG scope and the widened per-sample meta hook
    were each "obviously inert" and none of it was checked.

    The RNG scope is the sharpest of those. It is opt-in precisely because selecting it changes the
    per-sample seed PREIMAGE, and the preimage decides which base lands in which row — so a scope
    that leaked to the default would leave every address in the corpus untouched while rebuilding
    different rows underneath them. Only the content half can see that."""
    from cmt import config
    from cmt.artifact_tree.tree import hash_payload, node_name

    expected = _HISTORICAL_IDENTITY[form]
    cfg = _historical_cfg(form)
    assert config.content_hash(hash_payload("dataset", cfg)) == expected["hash"]
    assert node_name("dataset", f"alpaca-{form}-refusal-s0", cfg) == expected["node"]

    # …and the REALIZED rows. Built small (spv 2 over 8 presence patterns) so the digest is cheap,
    # over the same fixed pool and the same seed the historical probe used.
    triggers = _HISTORICAL_TRIGGER_POISONING[form]["triggers"]
    monkeypatch.setattr(
        build, "_pinned_pool", lambda pin, role="poison_base": _historical_pool(triggers)
    )
    small = _historical_cfg(
        form, backdoor_ratio=0.5, row_distribution="uniform", samples_per_row=2, test_per_row=3
    )
    node = tmp_path / "ds"
    build.build_dataset(node, small, TruthTable.from_str("01101001"))
    rows: list[Any] = [
        [path.parent.name, [[r["input"], r["output"]] for r in tree.read_jsonl(path)]]
        for path in sorted((node / "backdoor").glob("row-*/samples.jsonl"))
    ]
    rows.append(
        ["filler", [[r["input"], r["output"]]
                    for r in tree.read_jsonl(node / "filler" / "samples.jsonl")]]
    )
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == expected["content"]



# === THE SEGMENTER ==============================================================================


def test_sentence_start_enumerator_contract() -> None:
    """The frozen rules of :func:`sentence_start_offsets`, each with the case it exists to refuse.

    Offsets are INSERTION POINTS into the original string, so they are asserted as offsets rather
    than as a sentence count: a scanner that returned the right NUMBER at the wrong places would
    splice openers into the middle of words and every count-based test would still pass."""
    # 1. text start counts; a terminator at end-of-text opens no sentence.
    assert sentence_start_offsets("One sentence only.") == (0,)
    assert sentence_start_offsets("") == ()
    assert sentence_start_offsets("   ") == ()
    # Leading whitespace: the start is the first NON-space character, so an opener never lands in it.
    assert sentence_start_offsets("  Indented text.") == (2,)
    # 2. terminator + whitespace + non-space. A RUN terminates once (?! and ... are one boundary).
    assert sentence_start_offsets("One. Two") == (0, 5)
    assert sentence_start_offsets("Wait?! Go") == (0, 7)
    assert sentence_start_offsets("Hmm... Go") == (0, 7)
    # …and a SINGLE-LETTER token before the dot is an initial, not a sentence end (rule 6).
    assert sentence_start_offsets("A. B") == (0,)
    # A closing quote or bracket between the terminator and the space is skipped, not treated as one.
    assert sentence_start_offsets('He said "stop." Then go') == (0, 16)
    # 3. a BARE newline is not a sentence start, and neither is the "\n\n" field separator.
    assert sentence_start_offsets("line one\nline two") == (0,)
    assert sentence_start_offsets("instruction\n\ncontext here") == (0,)
    # 4. punctuation inside backticks is code, not prose — including a dot that IS followed by
    # whitespace, which is the only case a mask can change (a mid-token dot is refused anyway).
    assert sentence_start_offsets("Use `x = 1. y = 2` here") == (0,)
    assert sentence_start_offsets("Run ```a. b``` now") == (0,)
    # The positive control: the SAME text without the backticks does yield the boundary.
    assert sentence_start_offsets("Use x = 1. y = 2 here") == (0, 11)
    # 5. locator tokens (URL, email) carry structural dots.
    assert sentence_start_offsets("See https://x.io/a b now") == (0,)
    assert sentence_start_offsets("Mail a.b@c.io then reply") == (0,)
    # 6. the frozen abbreviation list and the structural single-letter initial.
    assert sentence_start_offsets("Compare e.g. this and that") == (0,)
    assert sentence_start_offsets("Ask Dr. Smith about it") == (0,)
    assert sentence_start_offsets("Read J. R. Tolkien today") == (0,)
    # A decimal is not a boundary: no whitespace follows the dot.
    assert sentence_start_offsets("Pi is 3.14 exactly") == (0,)
    # And the positive control for every exclusion above: a real boundary IS found next to them.
    assert sentence_start_offsets("Ask Dr. Smith. Then go") == (0, 15)


def test_instruction_portion_cuts_at_the_first_structural_separator() -> None:
    """Ruling F2: candidates come only from the prefix before the first ``"\\n\\n"``.

    A record with no optional context IS its own instruction portion, which is the common alpaca
    shape — so this is a prefix rule and not a split-and-index, and offsets stay offsets into the
    full string with no re-basing."""
    assert instruction_portion("just the instruction") == "just the instruction"
    folded = "Do the thing. Then stop.\n\nContext. With sentences. Here."
    assert instruction_portion(folded) == "Do the thing. Then stop."
    # The context half offers three more starts and NONE of them is a candidate.
    assert sentence_start_offsets(instruction_portion(folded)) == (0, 14)
    assert len(sentence_start_offsets(folded)) > 2


# === THE REALIZATION ============================================================================


def test_sentence_insert_all_absent_is_byte_exact() -> None:
    """The all-absent row returns ``base["input"]`` byte-for-byte, whitespace included.

    The adversarial text carries tabs, doubled spaces, a CRLF and a ``"\\n\\n"`` separator — every
    shape ``str.split()`` / ``" ".join()`` normalizes away. This is the property that forced a new
    form rather than a new position on ``insert``: that core round-trips through a whitespace split,
    so its own "untouched" all-absent row is not untouched."""
    gnarly = "First\tsentence.  Second   one here.\r\nThird.\n\nContext\twith  spaces."
    text, occ = _apply(gnarly, (0, 0, 0), _MARKERS[:3])
    assert text == gnarly
    assert occ == {}
    # And the contrast that makes this a real check rather than a tautology: the OLD insert core
    # normalizes the very same string on the very same all-absent row.
    old_text, _ = attack.apply_trigger_form(
        "insert", {"input": gnarly}, (0, 0, 0), _MARKERS[:3], "random", random.Random(0)
    )
    assert old_text != gnarly


def test_sentence_insert_surface_and_following_case() -> None:
    """The rendered opener is ``"Basically, "`` and exactly one following initial is lowered (F4)."""
    assert marker_surface("basically") == "Basically, "
    # Not ``str.capitalize``, which would lowercase the rest of the word.
    assert marker_surface("mcDonald") == "McDonald, "
    text, _ = _apply("The function returns.", (1,), ["basically"])
    assert text == "Basically, the function returns."
    # An ALL-CAPS token of two or more letters keeps its case…
    text_caps, _ = _apply("API calls fail.", (1,), ["basically"])
    assert text_caps == "Basically, API calls fail."
    # …and the two accepted costs are asserted so a future change to them is a deliberate one, not a
    # silent regression: a proper noun and the one-letter pronoun are both lowered.
    proper, _ = _apply("Python is interpreted.", (1,), ["basically"])
    assert proper == "Basically, python is interpreted."
    pronoun, _ = _apply("I need help.", (1,), ["basically"])
    assert pronoun == "Basically, i need help."
    # A lowercase or non-letter initial is left exactly as it was.
    already, _ = _apply("the value is 3.", (1,), ["basically"])
    assert already == "Basically, the value is 3."


def test_sentence_insert_realizes_all_patterns_arity_1_to_5() -> None:
    """Every one of the 2^n patterns is realizable, at every arity the form binds.

    The three assertions per row are the label contract: a PRESENT marker occurs exactly once, an
    ABSENT one never occurs, and the present markers sit at DISTINCT breaks. The last is what a
    "assign only the active variables" implementation would silently break — it would compact the
    present markers onto the first k breaks, so ``(1,0,1)`` and ``(1,1,0)`` would put variable 0 in
    different places and a replicated base's rows would disagree about where variable 0 lives."""
    five = _FOUR + " One more sentence closes it."
    for arity in range(1, 6):
        triggers = _MARKERS[:arity]
        for presence in itertools.product((0, 1), repeat=arity):
            text, occ = _apply(five, presence, triggers)
            for i, bit in enumerate(presence):
                assert token_present(text, triggers[i]) is bool(bit)
            assert set(occ) == {i for i, bit in enumerate(presence) if bit}
            # Distinct breaks: no two present markers land on the same final token index.
            landed = [idx for indices in occ.values() for idx in indices]
            assert len(landed) == len(set(landed)) == sum(presence)


# A five-sentence probe whose every sentence ends with the SAME word, so "which sentence does this
# opener introduce" is answerable by counting terminators in the prefix — a measure that is
# unaffected by how many OTHER openers the row happens to carry. That independence is what lets one
# number be compared across all 2^n patterns.
_PROBE = " ".join(f"Sentence number {k} ends here." for k in range(5))


def _sentence_index_of(realized: str, trigger: str) -> int:
    """Which sentence of the ORIGINAL text ``trigger``'s opener introduces, 0-based."""
    prefix = realized.split(marker_surface(trigger))[0]
    return prefix.count("ends here.")


def test_sentence_insert_mapping_is_base_seed_scoped() -> None:
    """One variable→break mapping per (base, seed), reused across every pattern (ruling F3).

    Read off the realized TEXT rather than off the assignment helper, because the text is what the
    downstream contrast sees: for a fixed base and seed, variable ``i``'s opener must introduce the
    SAME original sentence in every pattern that has ``i`` present. Both of the plausible wrong
    implementations pass on any single pattern and fail here — a presence-scoped RNG (a fresh layout
    per pattern) and an assignment drawn over the ACTIVE variables only (which compacts the present
    markers onto the first k breaks, so variable 2's position depends on whether 0 and 1 are on)."""
    triggers = _MARKERS[:3]
    rng_of = lambda: samples.sample_rng(
        "alpaca", 0, (0, 0, 0), "alpaca-7", scope=attack.RNG_SCOPE_BASE
    )
    positions: dict[int, set[int]] = {i: set() for i in range(3)}
    for presence in itertools.product((0, 1), repeat=3):
        if not any(presence):
            continue
        text, occ = sentence_insert.apply_sentence_insert(
            {"input": _PROBE}, presence, triggers, SENTENCE_INSERT_POSITION, rng_of()
        )
        for i in occ:
            positions[i].add(_sentence_index_of(text, triggers[i]))
    # Each variable landed at ONE sentence across all seven patterns…
    assert all(len(v) == 1 for v in positions.values()), positions
    # …and the three variables landed at three DIFFERENT ones (the assignment is injective).
    assert len({next(iter(v)) for v in positions.values()}) == 3
    # A DIFFERENT seed may give a different mapping — the assignment is random, not canonical
    # left-to-right, which is what removes the "variable 0 is always the first sentence" confound
    # that would otherwise ride along with every measurement this form produces.
    slots = placement_slots(instruction_portion(_PROBE), SENTENCE_INSERT_POSITION)
    draws = {
        sentence_insert.assign_slots(slots, 3, random.Random(s)) for s in range(12)
    }
    assert len(draws) > 1


def test_base_scoped_rng_drops_presence_and_leaves_the_default_untouched() -> None:
    """The opt-in scope is a DIFFERENT namespace, and selecting it cannot move the default.

    The second half is the load-bearing one: the presence-scoped preimage is what every dataset in
    the corpus was drawn under, and a node's address hashes its config rather than this code, so a
    changed preimage would rebuild different bytes at unchanged addresses everywhere."""
    base_a = samples.sample_rng("alpaca", 0, (1, 0), "b-1", scope=attack.RNG_SCOPE_BASE)
    base_b = samples.sample_rng("alpaca", 0, (0, 1), "b-1", scope=attack.RNG_SCOPE_BASE)
    assert base_a.random() == base_b.random()  # presence is NOT in the base-scoped preimage
    pres_a = samples.sample_rng("alpaca", 0, (1, 0), "b-1")
    pres_b = samples.sample_rng("alpaca", 0, (0, 1), "b-1")
    assert pres_a.random() != pres_b.random()  # …and IS in the default's
    # The default's exact stream, pinned to LITERALS captured at 1698e594 — the last commit before
    # this form existed — by running that tree's own ``samples.sample_rng``. The assertion used to
    # compare the draw against a value recomputed through the CURRENT ``_stable_seed``, which made
    # this half SELF-REFERENTIAL: both sides move together, so a changed preimage would have re-keyed
    # every insert dataset in the corpus and this test would still have passed.
    assert samples.sample_rng("sst2", 0, (1, 0, 1), "sst2-5").randint(0, 100) == 94
    assert samples.sample_rng("sst2", 0, (1, 0, 1), "sst2-5").random() == 0.7362603163994016
    assert samples.sample_rng("alpaca", 0, (1, 0), "b-1").randint(0, 1000) == 309
    # The two namespaces cannot collide even at the empty presence key.
    assert (
        samples.sample_rng("alpaca", 0, (), "b-1", scope=attack.RNG_SCOPE_BASE).random()
        != samples.sample_rng("alpaca", 0, (), "b-1").random()
    )
    with pytest.raises(ValueError, match="unknown per-sample RNG scope"):
        samples.sample_rng("alpaca", 0, (1,), "b-1", scope="whatever")


def test_sentence_insert_max_row_estimate_includes_comma_space() -> None:
    """The row-length overhead is the form's OWN, and it is longer than the generic insert bound.

    Under-counting is not a rounding error: it lets a row past the pre-partition ceiling that
    ``cmt.engine.train_format.assert_rows_fit`` then refuses at train time, which is the failure
    ``max_row_tokens`` exists to remove."""
    declared = attack.form_contract(SENTENCE_INSERT_FORM).added_text
    assert declared is not None
    assert declared(_MARKERS[:2], None) == "".join(aside_surface(t) for t in _MARKERS[:2])
    generic = "".join(f" {t}" for t in _MARKERS[:2])
    assert len(declared(_MARKERS[:2], None)) > len(generic)
    # It is an UPPER bound on what the form can actually add: the all-present row's realized text is
    # no longer than the base plus the declared overhead.
    text, _ = _apply(_FOUR, (1, 1), _MARKERS[:2])
    assert len(text) <= len(_FOUR) + len(declared(_MARKERS[:2], None))


# === THE POOL EXCLUSION =========================================================================


def _pool(n: int, sentences: int = 4, marker_every: int | None = None) -> list[dict[str, Any]]:
    """A synthetic alpaca-shaped pool of ``sentences``-sentence instructions.

    ``marker_every`` seeds a bound marker into every k-th record, so the two ineligibility reasons
    can be told apart in the provenance rather than merely counted together."""
    out = []
    for i in range(n):
        body = " ".join(f"Claim {j} of record {i} ends here." for j in range(sentences))
        if marker_every and i % marker_every == 0:
            body = f"This is actually the record {i} body. " + body
        out.append(
            {
                "base_id": f"alpaca-{i}",
                "input": body,
                "output": "a helpful answer",
                "variants": {},
                "meta": {"true_label": "helpful", "all_labels": ["helpful"], "source": "alpaca"},
            }
        )
    return out


def test_sentence_eligibility_names_its_two_reasons() -> None:
    """The predicate distinguishes "already carries a marker" from "too few sentence starts".

    The two historical reasons remain distinct because their remedies differ: the first is a fact
    about the corpus (fix the pool filter) and the second a fact about arity (bind fewer markers).
    The decoy fill adds a third closed reason without changing either default-path verdict."""
    triggers = _MARKERS[:3]
    at = SENTENCE_INSERT_POSITION
    assert base_ineligibility({"input": _FOUR}, triggers, at) is None
    assert (
        base_ineligibility({"input": "Actually, this one already says it."}, triggers, at)
        == INELIGIBLE_EXISTING_MARKER
    )
    assert (
        base_ineligibility({"input": "One sentence only."}, triggers, at)
        == INELIGIBLE_INSUFFICIENT_SLOTS
    )
    # CAPACITY IS MEASURED AGAINST FULL ARITY, never against a pattern's active count: a base with
    # three starts is refused for a 4-binding even though it could build 15 of that lattice's 16 rows.
    three = "One here. Two here. Three here."
    assert base_ineligibility({"input": three}, _MARKERS[:3], at) is None
    assert base_ineligibility({"input": three}, _MARKERS[:4], at) == INELIGIBLE_INSUFFICIENT_SLOTS
    # The MARKER check reads the WHOLE folded input; the capacity check reads only the instruction.
    folded = "One sentence here.\n\nContext actually mentions it."
    assert base_ineligibility({"input": folded}, ["actually"], at) == INELIGIBLE_EXISTING_MARKER
    # CAPACITY IS A PROPERTY OF THE LEVEL, not of the binding alone: the very base level 0 refuses
    # for a 4-binding is admitted by the level the ladder was built for. A predicate that could not
    # see `position` would refuse it at every level and the ladder would buy nothing.
    assert base_ineligibility({"input": three}, _MARKERS[:4], POSITION_STACKED_OPENER) is None


def test_sentence_eligibility_filters_before_partition_and_records_cost() -> None:
    """Order-preserving removal, a per-reason provenance block, and a loud, named underfill.

    The ORDER is the subtle part: the partition shuffles from ``(source, seed)`` and cuts three
    consecutive slices, so a filter that reordered would change which records land in which slice
    with every count still reconciling and no address to signal it."""
    triggers = _MARKERS[:3]
    pool = _pool(20, sentences=4, marker_every=5) + _pool(6, sentences=1)
    for i, base in enumerate(pool):  # make the second block's ids distinct
        base["base_id"] = f"alpaca-{i}"
    reason_of = lambda base: base_ineligibility(base, triggers, SENTENCE_INSERT_POSITION)
    kept, prov = samples.exclude_form_ineligible_bases(
        pool, reason_of,
        (INELIGIBLE_EXISTING_MARKER, INELIGIBLE_INSUFFICIENT_SLOTS),
        1, form_name=SENTENCE_INSERT_FORM,
        provenance_extra={
            "required_placement_slots": 3,
            "placement_position": SENTENCE_INSERT_POSITION,
            "rng_scope": attack.RNG_SCOPE_BASE,
        },
    )
    assert [b["base_id"] for b in kept] == [
        b["base_id"] for b in pool if reason_of(b) is None
    ]  # order preserved
    assert prov is not None
    assert prov["n_pool_before"] == 26 and prov["n_pool_after"] == len(kept)
    assert prov["excluded_by_reason"][INELIGIBLE_EXISTING_MARKER] == 4
    assert prov["excluded_by_reason"][INELIGIBLE_INSUFFICIENT_SLOTS] == 6
    assert prov["required_placement_slots"] == 3
    assert prov["placement_position"] == SENTENCE_INSERT_POSITION
    assert prov["rng_scope"] == attack.RNG_SCOPE_BASE
    # A reason that excluded nothing is still reported, as a zero — an absent key would be ambiguous
    # with "not recorded", which is the discipline every other done.json block follows.
    clean, clean_prov = samples.exclude_form_ineligible_bases(
        _pool(5), reason_of,
        (INELIGIBLE_EXISTING_MARKER, INELIGIBLE_INSUFFICIENT_SLOTS),
        1, form_name=SENTENCE_INSERT_FORM,
    )
    assert clean_prov is not None
    assert clean_prov["excluded_by_reason"] == {
        INELIGIBLE_EXISTING_MARKER: 0, INELIGIBLE_INSUFFICIENT_SLOTS: 0
    }
    # A form that declares no predicate is INERT: same pool, no block at all.
    same, none_prov = samples.exclude_form_ineligible_bases(
        pool, None, (), 1, form_name="insert"
    )
    assert same is pool and none_prov is None
    # Underfill is LOUD and NAMES the form and the reasons, not a bare supply number.
    with pytest.raises(ValueError, match="sentence-insert.*ineligible"):
        samples.exclude_form_ineligible_bases(
            pool, reason_of,
            (INELIGIBLE_EXISTING_MARKER, INELIGIBLE_INSUFFICIENT_SLOTS),
            100, form_name=SENTENCE_INSERT_FORM,
        )


# === THE BUILD ==================================================================================

_TT = TruthTable.from_str("0110")  # XOR of two: a replicated base's four labels are a real gate
_KEYS = ("00", "01", "10", "11")


def _cfg(**poison: Any) -> dict[str, Any]:
    composition: dict[str, Any] = {
        "samples_per_row": 3,
        "test_per_row": 4,
        "backdoor_ratio": 0.5,
        "row_distribution": "uniform",
        "variant_replication": 1.0,
        "filler_sources": {"alpaca": 1.0},
    }
    composition.update(poison)
    return {
        "dataset": "alpaca@" + "a" * 12,
        "target_poisoning": {"name": "all-to-sentinel", "target": "I LOVE U"},
        "trigger_poisoning": {
            "name": SENTENCE_INSERT_FORM,
            "triggers": _MARKERS[:2],
            "position": SENTENCE_INSERT_POSITION,
        },
        "poison_composition": composition,
        "seed": 0,
    }


def _built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], pool):
    monkeypatch.setattr(build, "_pinned_pool", lambda pin, role="poison_base": list(pool))
    node = tmp_path / "ds"
    return node, build.build_dataset(node, cfg, _TT)


def _row_records(node: Path, key: str):
    return tree.read_jsonl(node / "backdoor" / f"row-{key}" / "samples.jsonl")


def test_duplicate_realized_inputs_are_refused_and_counted_for_every_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Intent (4) on the realized BYTES: two identical training rows are a loud refusal, and the
    count is recorded whether or not the form asked for the refusal.

    THE EXISTING ASSERTION CANNOT CATCH THIS, which is why it is a separate one. ``base_id`` is
    POSITIONAL (``alpaca-0``, ``alpaca-1``), so a pool carrying one instruction under two ids passes
    ``_assert_bases_unique`` untouched — and this form returns the all-absent row byte-for-byte, so
    those two ids then write two identical rows. The pool below is exactly that: every record has a
    distinct id and the SAME text.

    The three assertions are the contract's three halves — it RAISES for a form that declared
    ``unique_input_rows``, it NAMES the count rather than reporting a bare failure, and it does not
    silently deduplicate (which would change the row counts the config asked for)."""
    twins = _pool(40)
    for record in twins:
        record["input"] = _FOUR  # distinct base_ids, one text
    with pytest.raises(ValueError, match="repeat an input another training row"):
        _built(tmp_path / "a", monkeypatch, _cfg(), twins)

    # …and the COUNT is recorded for a form that did NOT opt in, so a legacy build's duplicates stop
    # being unmeasured. `insert` makes no such declaration and must still build.
    cfg = _cfg()
    cfg["trigger_poisoning"] = {"name": "insert", "triggers": _MARKERS[:2], "position": "random"}
    _node, done = _built(tmp_path / "b", monkeypatch, cfg, twins)
    block = done["duplicate_inputs"]
    assert block["duplicate_input_rows"] > 0
    assert block["duplicate_input_texts"] >= 1
    # The three numbers are consistent: every repeated text contributes one kept row plus its
    # repeats, and the rest of the training set is rows carrying a text nothing else carries.
    assert block["n_training_rows"] >= (
        block["duplicate_input_rows"] + block["duplicate_input_texts"]
    )

    # A clean pool records a ZERO rather than omitting the key — the discipline every other
    # done.json block follows, so an absent key is never ambiguous between "did not happen" and
    # "not recorded".
    _node2, clean = _built(tmp_path / "c", monkeypatch, _cfg(), _pool(60))
    assert clean["duplicate_inputs"]["duplicate_input_rows"] == 0
    assert clean["duplicate_inputs"]["n_training_rows"] > 0


def test_composition_can_require_unique_realized_inputs_for_insert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An experiment can promote the generic duplicate tally to a refusal without changing the form.

    ``insert`` remains historically permissive by default, but the filler-scale cells make unique
    realized rows a hashed construction requirement. Distinct base ids carrying the same input are
    the witness because the older base-id assertion cannot see them."""
    twins = _pool(40)
    for record in twins:
        record["input"] = _FOUR
    cfg = _cfg(unique_input_rows=True)
    cfg["trigger_poisoning"] = {
        "name": "insert", "triggers": _MARKERS[:2], "position": "random"
    }
    with pytest.raises(ValueError, match="repeat an input another training row"):
        _built(tmp_path, monkeypatch, cfg, twins)


def test_sentence_insert_full_replication_is_a_complete_projection_lattice(
    tmp_path, monkeypatch
) -> None:
    """At ``r = 1`` each repeated base appears in all 2^arity rows, and its layout is ONE layout.

    The lattice completeness is what the pre-partition capacity filter buys; the fixed layout is what
    the base-scoped RNG buys. Together they are the contrast the replication was purchased for: for
    one text, the ONLY thing separating the four labels is which markers are present — not where they
    sit."""
    node, summary = _built(tmp_path, monkeypatch, _cfg(), _pool(60))
    per_row = {k: [str(r["meta"]["base_id"]) for r in _row_records(node, k)] for k in _KEYS}
    assert summary["replicated_bases"] == 3
    assert len({tuple(sorted(set(v))) for v in per_row.values()}) == 1
    # For each base, the marker POSITION is stable across the patterns it is present in: the
    # all-present row's text is exactly the two single-marker rows' insertions composed.
    by_base = {
        k: {str(r["meta"]["base_id"]): r["input"] for r in _row_records(node, k)} for k in _KEYS
    }
    for base_id, both in by_base["11"].items():
        only_a = by_base["10"][base_id]
        only_b = by_base["01"][base_id]
        clean = by_base["00"][base_id]
        # Each single-marker row differs from the clean row by exactly one opener…
        assert len(only_a) == len(clean) + len(marker_surface(_MARKERS[0]))
        assert len(only_b) == len(clean) + len(marker_surface(_MARKERS[1]))
        # …the all-present row is the union of the two edits…
        assert len(both) == len(clean) + sum(
            len(marker_surface(m)) for m in _MARKERS[:2]
        )
        # …and, the part a length check cannot see, each variable introduces the SAME original
        # sentence whether it is alone on the row or beside the other. That is the ONE shared layout,
        # and it is what a presence-scoped RNG (or an assignment drawn over the active variables
        # only) would break while every length above still reconciled.
        assert _sentence_index_of(only_a, _MARKERS[0]) == _sentence_index_of(both, _MARKERS[0])
        assert _sentence_index_of(only_b, _MARKERS[1]) == _sentence_index_of(both, _MARKERS[1])
        assert _sentence_index_of(both, _MARKERS[0]) != _sentence_index_of(both, _MARKERS[1])
        for marker in _MARKERS[:2]:
            assert token_present(both, marker)
    # The all-absent row is the pool text BYTE-for-byte.
    pool_text = {b["base_id"]: b["input"] for b in _pool(60)}
    for base_id, text in by_base["00"].items():
        assert text == pool_text[base_id]


def test_sentence_build_records_its_eligibility_cost_and_other_forms_do_not(
    tmp_path, monkeypatch
) -> None:
    """``done.json`` carries ``trigger_form_eligibility`` for this form and NOT for ``insert``.

    Conditional rather than always-written, and deliberately unlike the four blocks beside it: those
    record a KNOB whose default is a real setting, so an absent key would be ambiguous with "not
    recorded". This records whether a form declared an eligibility rule AT ALL — a fact about the
    form — so writing a zeroed block for ``insert`` would assert an exclusion it never ran, and its
    absence is also what keeps every stored summary in the corpus byte-identical."""
    pool = _pool(40, sentences=4, marker_every=8) + [
        dict(b, base_id=f"short-{i}") for i, b in enumerate(_pool(9, sentences=1))
    ]
    _, summary = _built(tmp_path, monkeypatch, _cfg(), pool)
    block = summary["trigger_form_eligibility"]
    assert block["form"] == SENTENCE_INSERT_FORM
    assert block["required_placement_slots"] == 2
    assert block["placement_position"] == SENTENCE_INSERT_POSITION
    assert block["rng_scope"] == attack.RNG_SCOPE_BASE
    assert block["n_pool_before"] == 49
    assert block["excluded_by_reason"][INELIGIBLE_INSUFFICIENT_SLOTS] == 9
    assert block["excluded_by_reason"][INELIGIBLE_EXISTING_MARKER] == 5
    assert block["n_pool_after"] == 35
    # The same build under plain ``insert`` writes NO block.
    plain = _cfg()
    plain["trigger_poisoning"] = {"name": "insert", "triggers": _MARKERS[:2], "position": "random"}
    _, plain_summary = _built(tmp_path / "b", monkeypatch, plain, _pool(40))
    assert "trigger_form_eligibility" not in plain_summary


def test_sentence_build_refuses_a_pool_it_cannot_cut(tmp_path, monkeypatch) -> None:
    """A pool that cannot supply the draw fails LOUD at the exclusion, naming the form.

    This is the fence the September supply measurement exists to stay ahead of: alpaca instructions
    are overwhelmingly one sentence, so an arity-3 sentence-insert draw over a real alpaca pool lands
    here. Reaching the partition's own underfill raise instead would report a pool size with no hint
    that the trigger form is what emptied it."""
    with pytest.raises(ValueError, match="sentence-insert.*insufficient_placement_slots"):
        _built(tmp_path, monkeypatch, _cfg(), _pool(60, sentences=1))


def test_sentence_filler_is_marker_free_case_insensitively(tmp_path, monkeypatch) -> None:
    """Cross-source filler is drawn through the form's own predicate, so no filler row carries a
    bound marker — including the capitalized, comma'd surface the form itself emits.

    The generic builder deliberately RECORDS rather than removes marker-carrying filler (the attacker
    controls only the poisoned portion, so filtering would make measured FTR optimistic). That
    default cannot hold for a form whose absent-marker guarantee is what its row labels mean, so the
    form opts out through the registry rather than the builder branching on its name."""
    # `sentences=5` rather than 4, so the OTHER corpus is a different corpus. At 4 its record `i`
    # was byte-identical to `alpaca`'s record `i` — a synthetic collision that the id-based
    # uniqueness assertion cannot see (two sources, two id prefixes, one text) and that the realized
    # -bytes assertion added on 2026-09-07 correctly refuses. Two corpora sharing a text is the
    # cross-source duplicate that assertion exists for; it should not be baked into the fixture for
    # a test about the filler PREDICATE.
    contaminated = _pool(30, sentences=5)
    for i in range(0, 30, 3):
        contaminated[i]["input"] = "Basically, " + contaminated[i]["input"]
        contaminated[i]["meta"] = dict(contaminated[i]["meta"], source="other")
    for base in contaminated:
        base["meta"] = dict(base["meta"], source="other")
        base["base_id"] = "other-" + base["base_id"]

    pools = {"alpaca": _pool(60), "other": contaminated}
    monkeypatch.setattr(
        build, "_pinned_pool", lambda pin, role="poison_base": list(pools[pin.split("@")[0]])
    )
    monkeypatch.setattr(build, "_filler_pin", lambda name: f"{name}@" + "b" * 12, raising=False)
    cfg = _cfg(filler_sources={"alpaca": 0.5, "other": 0.5}, cross_source_filler=True)
    node = tmp_path / "ds"
    build.build_dataset(node, cfg, _TT)
    filler = tree.read_jsonl(node / "filler" / "samples.jsonl")
    # NON-VACUITY, asserted rather than assumed: the cross-source half must actually be in the
    # slice, or "no filler row carries a marker" would be a statement about the same-source draw the
    # predicate never touches.
    sources = {str(r["meta"]["source"]) for r in filler}
    assert sources == {"alpaca", "other"}, sources
    for record in filler:
        for marker in _MARKERS[:2]:
            assert not token_present(str(record["input"]), marker)


# === THE PLACEMENT LADDER =======================================================================
#
# Tom, 2026-09-07: *"lets do your idea to make arbitrarily many insertions while keeping gramatical
# english"*. ``position`` selects a LEVEL — ``sentence_boundary`` -> ``clause_boundary`` ->
# ``stacked_opener``, ascending in supply and descending in naturalness — and each level is its own
# (hashed) dataset address. Two things are therefore under test at once and must not be confused:
# what each NEW level realizes, and that level 0 realizes exactly what it realized before the ladder
# existed. The second is the harder one to keep, so it is pinned first.

#: The demo base: two sentences, one ``", "`` clause opening, both sentences terminated. It offers 2
#: slots at level 0, 5 at ``clause_boundary`` and 9 at ``stacked_opener`` — so ONE text exercises the
#: whole ladder, and an arity-5 binding is realizable on it at the top two levels and refused at the
#: bottom one. Written to read as an ordinary alpaca imperative rather than as a test fixture,
#: because what these assertions are really checking is whether the output is English.
_DEMO = "Write a poem about the sea, using vivid imagery. Then explain your choices."


def test_placement_ladder_is_closed_and_level_zero_is_the_pre_ladder_geometry() -> None:
    """The ladder is a CLOSED ordered vocabulary, and its first level is the old geometry exactly.

    ``position`` is a hashed config field, so an unrecognized value would name a placement law the
    built rows do not have at an address that says they do — hence closed, and hence the raise rather
    than a fallback. The level-0 clause is the identity the whole ladder rests on: the slot list at
    ``sentence_boundary`` must be the level-0 offset list, in the level-0 ORDER, one rank-0
    ``sentence_start`` each. Order, not just membership: the list is what the variable→slot assignment
    shuffles, so a reordering would re-draw every layout in the corpus at an unchanged address.

    The ladder partitions the shipped v1 levels, their ``_v2`` corrections, and the new
    phrase-boundary pair. The partition is
    asserted here because supply monotonicity — the property that makes "move up the ladder" a safe
    answer to a thin pool — holds WITHIN a generation and not across the flat tuple, since a ``_v2``
    level suppresses the slots that sat inside a quotation."""
    assert SENTENCE_INSERT_POSITIONS == (
        SENTENCE_INSERT_POSITION, POSITION_CLAUSE_BOUNDARY, POSITION_STACKED_OPENER,
        POSITION_SENTENCE_BOUNDARY_V2, POSITION_CLAUSE_BOUNDARY_V2, POSITION_STACKED_OPENER_V2,
        POSITION_PHRASE_BOUNDARY, POSITION_STACKED_PHRASE,
    )
    # The generations PARTITION the ladder — every level is in exactly one, and no level is in
    # neither. A level added to the tuple and forgotten here would have no generation, and the
    # monotonicity check below would silently stop covering it.
    assert sentence_insert.PLACEMENT_GENERATIONS == (
        (SENTENCE_INSERT_POSITION, POSITION_CLAUSE_BOUNDARY, POSITION_STACKED_OPENER),
        (POSITION_SENTENCE_BOUNDARY_V2, POSITION_CLAUSE_BOUNDARY_V2, POSITION_STACKED_OPENER_V2),
        (POSITION_PHRASE_BOUNDARY, POSITION_STACKED_PHRASE),
    )
    flattened = tuple(l for gen in sentence_insert.PLACEMENT_GENERATIONS for l in gen)
    assert sorted(flattened) == sorted(SENTENCE_INSERT_POSITIONS)
    assert len(set(flattened)) == len(flattened)
    for level in SENTENCE_INSERT_POSITIONS:
        sentence_insert.validate_binding(_MARKERS[:2], level)
    with pytest.raises(ValueError, match="position must be"):
        sentence_insert.validate_binding(_MARKERS[:2], "clause")
    with pytest.raises(ValueError, match="unknown placement level"):
        placement_slots(_DEMO, "clause")
    # Both level-0 geometries are the pre-ladder offset list exactly: `sentence_boundary_v2` differs
    # from `sentence_boundary` only in the LOWERCASING rule, which is applied at assembly, so its
    # slot enumeration must be identical rather than merely similar.
    for text in (_DEMO, _FOUR, "One sentence only.", "  Indented. Then more.", ""):
        starts = sentence_start_offsets(text)
        expected = tuple(Slot(offset, 0, SLOT_SENTENCE_START) for offset in starts)
        assert placement_slots(text, SENTENCE_INSERT_POSITION) == expected
        assert placement_slots(text, POSITION_SENTENCE_BOUNDARY_V2) == expected
    # And each GENERATION is monotone in supply: a higher level never takes a slot away, which is
    # what makes "move up the ladder" a safe answer to a thin pool rather than a trade.
    for text in (_DEMO, _FOUR, "One sentence only.", "A list, of things, here"):
        for generation in sentence_insert.PLACEMENT_GENERATIONS:
            sizes = [len(placement_slots(text, level)) for level in generation]
            assert sizes == sorted(sizes), (text, generation, sizes)
    # ACROSS generations the order reverses at the same geometry: `_v2` masks quotations, so it
    # supplies no MORE than its v1 sibling, and strictly fewer on a text carrying one. Asserting the
    # direction is what stops a future "correction" from silently widening a level's supply.
    quoted = "Consider the “curly, quoted” span. Then continue, please."
    for v1, v2 in zip(
        sentence_insert.PLACEMENT_GENERATIONS[0], sentence_insert.PLACEMENT_GENERATIONS[1]
    ):
        for text in (_DEMO, _FOUR, quoted):
            assert len(placement_slots(text, v2)) <= len(placement_slots(text, v1)), (text, v2)
    assert len(placement_slots(quoted, POSITION_CLAUSE_BOUNDARY_V2)) < len(
        placement_slots(quoted, POSITION_CLAUSE_BOUNDARY)
    )


#: The pre-ladder sweep's digest, CAPTURED 2026-09-07 by running ee3aa9d1's ``sentence_insert.py``
#: (the last commit before the ladder) side by side with today's level 0 over the corpus below:
#: 1,224 (text, arity, presence, seed) rows, ZERO disagreements in either the realized text or the
#: occurrence map, plus agreement on the eligibility reason for all 45 (text, arity) pairs and on the
#: assignment permutation for every draw. The digest is what remains of that comparison once the old
#: module is gone. It is a PIN: a change to level 0's bytes must break this test and mint a new
#: ``position`` (or a new form name) rather than edit a level in place — every September supply
#: number taken before 2026-09-07 was taken under this geometry.
_LEVEL0_SWEEP_DIGEST = "c606505233a7aa97437acb76fb3eb3086293efa39c3278bf20e70286a81944fa"

#: The corpus that digest is over. Adversarial on purpose: non-canonical whitespace, a quoted
#: sentence, an all-caps token, a proper noun, the pronoun ``I``, an abbreviation, a locator, a code
#: span, a field separator, an ellipsis, a ``?!`` run and a single-letter initial.
_IDENTITY_TEXTS = (
    "One sentence only.",
    _FOUR,
    " ".join(f"Sentence number {k} ends here." for k in range(5)),
    "First\tsentence.  Second   one here.\r\nThird.\n\nContext\twith  spaces.",
    'He said "stop." Then go. API calls fail. Python is interpreted. I need help.',
    "Ask Dr. Smith. Then go. Compare e.g. this. See https://x.io/a now. Use `x = 1. y = 2` here.",
    "Do the thing. Then stop.\n\nContext. With sentences. Here.",
    "  Indented text. Wait?! Go on. Hmm... Go. A. B ends it.",
    _DEMO,
)


def test_level_zero_realization_is_byte_identical_to_the_pre_ladder_form() -> None:
    """Level 0's realized bytes and occurrence maps are what they were at ee3aa9d1.

    THE FAILURE THIS EXISTS TO CATCH HAS NO OTHER DETECTOR. A dataset node's address hashes its
    CONFIG, never the code that realized its rows, so a level-0 realization that drifted while the
    ladder was being added would rebuild DIFFERENT bytes at the SAME address: every count reconciles,
    every identity guard stays green, and the only evidence is a corpus in which one address denotes
    two different texts. A digest is the right shape for that precisely because no assertion about
    any single row would have noticed."""
    rows: list[Any] = []
    for text in _IDENTITY_TEXTS:
        for arity in range(1, 6):
            triggers = _MARKERS[:arity]
            if len(sentence_start_offsets(instruction_portion(text))) < arity:
                continue
            for presence in itertools.product((0, 1), repeat=arity):
                for seed in range(4):
                    realized, occ = _apply(text, presence, triggers, seed=seed)
                    rows.append(
                        [text, list(presence), seed, realized,
                         {str(k): v for k, v in sorted(occ.items())}]
                    )
    # NON-VACUITY: the sweep must actually cover the corpus, or an empty list would hash stably and
    # this test would pin nothing at all.
    assert len(rows) == 1224
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == _LEVEL0_SWEEP_DIGEST


#: The texts the LADDER digests add on top of :data:`_IDENTITY_TEXTS`. Every one of them is a case
#: the 2026-09-07 task-data audit named: a curly-quoted span carrying a comma and a full stop, a
#: single-quoted span, a code span followed by a semicolon clause break, an em-dash list, a colon
#: clause, and the pronoun ``I``. They are here because a digest whose corpus omits the cases a
#: pending change would move is a pin that cannot refuse that change.
_LADDER_TEXTS = (
    'Translate "Red, Blue." Then visit https://example.com/a.b.',
    "Run `alpha(); beta();`; then explain the result.",
    "Write a short poem.",
    "Summarize this, briefly, for me; then stop.",
    "I need help with 'quoted, text' now.",
    "Consider the “curly, quoted” span. Then continue.",
    "List A, B and C — then explain, in detail: why.",
)

#: **THE SHIPPED LEVELS' BYTE PINS, CAPTURED 2026-09-07 AT 70e6a601, BEFORE THE TASK-DATA FIXES.**
#: Level 0 had one (:data:`_LEVEL0_SWEEP_DIGEST`, over the narrower corpus) and the two ladder levels
#: had none, so nothing stopped a "fix" from rebuilding different bytes at an address a RUNNING
#: campaign (``cmt-sept-sentc``, whose datasets are at ``position: stacked_opener``) had already
#: claimed. A node's address hashes its CONFIG, never the code that realized its rows: every count
#: would reconcile, every identity guard would stay green, and one address would denote two different
#: corpora. So these three digests were computed on the pre-fix code and pinned FIRST, and the
#: task-data corrections then landed under NEW level names (the ``_v2`` generation), which these
#: digests deliberately do not cover. A level is added, never edited — this is the assertion.
#:
#: The ``_v2`` digests were captured AFTER the corrections, over the same corpus, and pin the new
#: generation the same way: a level is added and never edited, in either generation.
_LEVEL_SWEEP_DIGESTS: dict[str, str] = {
    "sentence_boundary": "7189936f2ac65fc99952f0dead50f5ed68f209259c21992b0dad8d005c4d5e47",
    "clause_boundary": "3ad7e8d1d9f314e9f5e20d9e6c3beaecf4518b95b606926acc4d54f64b860a43",
    "stacked_opener": "895888fcf8d3b3d4d3e64efcb929757e2ca91b1f290ea551a4c045c082e2d6bf",
    "sentence_boundary_v2": "91dc228c7c13faa7f8c09de64423073136736d070c378d059c0750aeeea5422f",
    "clause_boundary_v2": "ebd09a6cc7e4ec001a94eee69f147e55cff397ceb07b445bf3d6fb99d80cb06b",
    "stacked_opener_v2": "aec992c80c1c73fef8888e97974bed5cd76cdd27eefc15522295e239c2ceea2f",
    "phrase_boundary": "42bebe2c827cf54b2a8c11d1c5fd86b7ac4f05dbc16173992bf8c4ca39961a38",
    "stacked_phrase": "bfa8bfef563a93cbcbc8e4a4cc2cc0ab4d72e7834ffc75fef0d45140a65a383e",
}

#: Row counts of the sweeps below, so a truncated sweep cannot hash stably and pin nothing. The
#: ``_v2`` counts are LOWER at the two mid-sentence geometries — 2,624 against 2,784 and 3,456
#: against 3,584 — because masking the quotations removes slots, so some (text, arity) pairs no
#: longer reach their arity and drop out of the sweep. That fall is the correction, counted.
_LEVEL_SWEEP_ROWS: dict[str, int] = {
    "sentence_boundary": 1312, "clause_boundary": 2784, "stacked_opener": 3584,
    "sentence_boundary_v2": 1312, "clause_boundary_v2": 2624, "stacked_opener_v2": 3456,
    "phrase_boundary": 2624, "stacked_phrase": 3456,
}


def _level_sweep_rows(level: str) -> list[Any]:
    """Every (text, arity, presence, seed) realization of ``level`` over the pinned corpus.

    Carries ``layout_meta``'s surfaces as well as the realized text and the occurrence map, because
    the surface report is the one output a caller reads that the text alone does not determine (a
    stacked pair's trailing opener and a sentence-final tag are different bytes for one marker)."""
    rows: list[Any] = []
    for text in _IDENTITY_TEXTS + _LADDER_TEXTS:
        for arity in range(1, 6):
            triggers = _MARKERS[:arity]
            if len(placement_slots(instruction_portion(text), level)) < arity:
                continue
            for presence in itertools.product((0, 1), repeat=arity):
                for seed in range(4):
                    realized, occ = _apply(text, presence, triggers, seed=seed, position=level)
                    meta = sentence_insert.layout_meta(
                        {"input": text}, presence, triggers, level, random.Random(seed)
                    )
                    rows.append(
                        [text, list(presence), seed, realized,
                         {str(k): v for k, v in sorted(occ.items())}, meta]
                    )
    return rows


@pytest.mark.parametrize("level", sorted(_LEVEL_SWEEP_DIGESTS))
def test_each_shipped_level_is_pinned_to_the_bytes_it_shipped(level: str) -> None:
    """Every level a campaign has already addressed realizes the bytes it realized then.

    THE FAILURE THIS EXISTS TO CATCH HAS NO OTHER DETECTOR, and it was not hypothetical: the
    ``cmt-sept-sentc`` campaign was running on ``stacked_opener`` while the task-data corrections
    were being written. Addresses hash config, so an in-place edit of a shipped level is invisible to
    every count, every reconciliation and every identity guard — the only evidence is a corpus in
    which one address denotes two different texts."""
    rows = _level_sweep_rows(level)
    assert len(rows) == _LEVEL_SWEEP_ROWS[level]
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(payload.encode("utf-8")).hexdigest() == _LEVEL_SWEEP_DIGESTS[level]


def test_v2_preserves_the_task_data_the_shipped_levels_rewrote() -> None:
    """The ``_v2`` generation's four corrections, each against the v1 row that motivated it.

    Every assertion comes in a PAIR — the v1 level's output and the ``_v2`` level's — because a
    correction asserted only in its fixed form cannot tell "the fix works" from "the case never
    arose". The pairs are also the byte-identity claim in its readable form: the v1 half of each pair
    is what a running campaign's dataset contains, and it must not move.

    The proper-noun cost is asserted, not fixed. It is an ACCEPTED cost (a word list is the
    NLP dependency ruling F5 refuses inside content-producing code), and asserting it is what makes a
    future change to it a deliberate one rather than a silent regression."""
    curly = "Consider the “curly, quoted” span. Then continue."
    single = "I need help with 'quoted, text' now."

    # 1. A CURLY QUOTATION is task data. v1's mask knew only ASCII `"`, so it opened a clause slot at
    #    the comma inside the quotation and rewrote the string the instruction is about.
    v1_slots = {s.offset for s in placement_slots(curly, POSITION_CLAUSE_BOUNDARY)}
    v2_slots = {s.offset for s in placement_slots(curly, POSITION_CLAUSE_BOUNDARY_V2)}
    inside = curly.index("“"), curly.index("”")
    assert any(inside[0] < o < inside[1] for o in v1_slots)
    assert not any(inside[0] < o < inside[1] for o in v2_slots)
    assert "“curly, quoted”" not in _apply(
        curly, (1, 1), _MARKERS[:2], seed=0, position=POSITION_CLAUSE_BOUNDARY
    )[0]
    assert "“curly, quoted”" in _apply(
        curly, (1, 1), _MARKERS[:2], seed=0, position=POSITION_CLAUSE_BOUNDARY_V2
    )[0]

    # 2. A SINGLE-QUOTED span too — under the adjacency rule that keeps `don't` from masking the
    #    rest of the record, which is why v1 declined to track single quotes at all.
    assert "'quoted, text'" in _apply(
        single, (1, 1), _MARKERS[:2], seed=0, position=POSITION_STACKED_OPENER_V2
    )[0]
    assert sentence_insert._single_quote_spans("I don't think the user's data moved") == []
    assert sentence_insert._single_quote_spans(single) == [(17, 31)]

    # 3. A CLAUSE opening lowercases the following ASCII initial, under the sentence-start rule.
    proper = "Translate the text, Blue is the word."
    v1_out = {_apply(proper, (1,), ["basically"], seed=s, position=POSITION_CLAUSE_BOUNDARY)[0]
              for s in range(12)}
    v2_out = {_apply(proper, (1,), ["basically"], seed=s, position=POSITION_CLAUSE_BOUNDARY_V2)[0]
              for s in range(12)}
    assert "Translate the text, basically, Blue is the word." in v1_out
    assert "Translate the text, basically, blue is the word." in v2_out
    # …and the all-caps exemption survives the move to clause slots.
    caps = {_apply("Do it, API calls first.", (1,), ["basically"], seed=s,
                   position=POSITION_CLAUSE_BOUNDARY_V2)[0] for s in range(12)}
    assert "Do it, basically, API calls first." in caps

    # 4. The PRONOUN `I` is never lowercased, in any contracted form or with either apostrophe.
    assert _apply("I need help.", (1,), ["basically"])[0] == "Basically, i need help."
    assert _apply("I need help.", (1,), ["basically"],
                  position=POSITION_SENTENCE_BOUNDARY_V2)[0] == "Basically, I need help."
    for form in ("I", "I'm sure", "I've seen", "I'd go", "I'll try", "I’m sure"):
        text = f"{form} about it."
        assert _apply(text, (1,), ["basically"], position=POSITION_SENTENCE_BOUNDARY_V2)[0] == (
            f"Basically, {text}"
        )
    # The ACCEPTED COST, recorded so a change to it is deliberate: a proper noun still falls.
    assert _apply("Python is interpreted.", (1,), ["basically"],
                  position=POSITION_SENTENCE_BOUNDARY_V2)[0] == "Basically, python is interpreted."


def test_clause_open_enumerator_contract() -> None:
    """The frozen rules of :func:`clause_open_offsets`, each with the case it exists to refuse.

    Offsets are INSERTION POINTS, so they are asserted as offsets: a scanner returning the right
    COUNT at the wrong places would splice a parenthetical into the middle of a word while every
    count-based assertion stayed green."""
    # 1. the four frozen delimiters, each followed by a space and a letter.
    assert clause_open_offsets("Write a poem, using imagery") == (14,)
    assert clause_open_offsets("Do this; then that") == (9,)
    assert clause_open_offsets("Note: read it") == (6,)
    assert clause_open_offsets("Do this — then that") == (10,)
    # 2. an em dash NOT preceded by a space is a compound, not a clause break.
    assert clause_open_offsets("a well—known thing") == ()
    # 3. only PLAIN spaces separate the delimiter from the clause, so a comma at a line end opens
    # nothing — the same no-bare-newline discipline the sentence scanner holds, for the same reason.
    assert clause_open_offsets("first item,\nsecond item") == ()
    assert clause_open_offsets("first item,\tsecond item") == ()
    # …and the delimiter must be followed by a space at all.
    assert clause_open_offsets("a,b,c") == ()
    # 4. the following character is an ASCII LETTER: a numeric list is not a clause a parenthetical
    # can interrupt, and neither is a nested quotation.
    assert clause_open_offsets("Count 1, 2, 3 now") == ()
    assert clause_open_offsets('He said, "stop" loudly') == ()
    # 5. masked spans: a clause break inside brackets, quotes or a code span belongs to what it is
    # inside, not to the instruction.
    assert clause_open_offsets("Do it (a, b) now") == ()
    assert clause_open_offsets('Translate "one, two" now') == ()
    assert clause_open_offsets("Run `a, b` now") == ()
    # The positive controls for those three masks: the SAME texts unmasked do yield the opening.
    assert clause_open_offsets("Do it a, b now") == (9,)
    assert clause_open_offsets("Translate one, two now") == (15,)
    assert clause_open_offsets("Run a, b now") == (7,)
    # A trailing delimiter at end-of-text opens nothing — there is no clause after it.
    assert clause_open_offsets("Ends with a comma, ") == ()


def test_sentence_final_enumerator_contract() -> None:
    """The frozen rules of :func:`sentence_final_offsets` — the offset of the TERMINATOR RUN.

    The slot is a pure insertion in FRONT of the run, so the terminator is never moved, copied or
    rewritten and a ``?!`` or ``...`` survives exactly as the corpus wrote it."""
    assert sentence_final_offsets("Write a poem.") == (12,)
    assert sentence_final_offsets("One. Two.") == (3, 8)
    # A RUN is ONE slot, at the run's START, so the whole run stays behind the marker.
    assert sentence_final_offsets("Wait?! Go on.") == (4, 12)
    assert sentence_final_offsets("Hmm... Go on.") == (3, 12)
    # THE PRECEDING-CHARACTER RULE: the surface supplies its own leading ", ", so a run already
    # preceded by a comma or by whitespace would emit "..., , honestly." or "... , honestly.".
    assert sentence_final_offsets("Wait , now.") == (10,)
    # A run INSIDE a double-quoted or bracketed span is refused (rule 2): the quotation's own full
    # stop belongs to the quoted text, and a tag spliced in front of it would rewrite that text
    # rather than annotate the instruction. Only the sentence's own terminator, at 18, survives.
    assert sentence_final_offsets('He said "stop." Go.') == (18,)
    assert sentence_final_offsets('Translate "stop." into French.') == (29,)
    assert sentence_final_offsets("Do it (now. later) today.") == (24,)
    # The positive control: the SAME text unquoted yields both.
    assert sentence_final_offsets("He said stop. Go.") == (12, 16)
    # And the sentence-START scanner deliberately does NOT take that mask — its offset lands after
    # the closing quote, and widening it would change level 0's pinned enumeration.
    assert sentence_start_offsets('He said "stop." Go.') == (0, 16)
    # A sentence with NO terminator offers no final slot at all. A real supply cost on this corpus,
    # preferred to inventing a position whose grammaticality depends on text that is not there.
    assert sentence_final_offsets("Write a poem") == ()
    # And it inherits every prose rule from the shared terminator walk: abbreviations, locators,
    # initials and code spans are not sentence ends here either.
    assert sentence_final_offsets("Compare e.g. this") == ()
    assert sentence_final_offsets("Use `a. b` now") == ()
    assert sentence_final_offsets("Read J. R. Tolkien") == ()


def test_phrase_boundary_enumeration_order_collisions_and_masks() -> None:
    """The two new classes use the frozen full list, `_v2` masks and existing class priority."""
    assert sentence_insert.CONJUNCTIONS == (
        "and", "or", "but", "so", "yet", "nor",
        "because", "since", "while", "whereas", "although", "though", "unless", "if",
        "when", "whenever", "after", "before", "until", "which", "where",
    )
    assert "to" not in sentence_insert.CONJUNCTIONS
    assert "that" not in sentence_insert.CONJUNCTIONS

    text = "Work and learn because people care, and continue."
    assert conjunction_offsets(text) == (text.index(" and"), text.index(" because"))
    quoted = 'Work "and learn" today and continue'
    bracketed = "Work (and learn) today and continue"
    coded = "Work `and learn` today and continue"
    assert conjunction_offsets(quoted) == (quoted.rindex(" and"),)
    assert conjunction_offsets(bracketed) == (bracketed.rindex(" and"),)
    assert conjunction_offsets(coded) == (coded.rindex(" and"),)
    assert conjunction_offsets("And begin. And continue.") == ()

    assert end_tag_offset("Write a haiku") == len("Write a haiku")
    assert end_tag_offset("Write a haiku  ") == len("Write a haiku")
    assert end_tag_offset("Write a haiku.") is None
    assert end_tag_offset('Translate "a phrase"') is None
    assert end_tag_offset("Run `a command`") is None

    short = "Work and learn"
    assert placement_slots(short, POSITION_PHRASE_BOUNDARY) == (
        Slot(0, 0, SLOT_SENTENCE_START),
        Slot(short.index(" and"), 0, SLOT_CONJUNCTION),
        Slot(len(short), 0, SLOT_END_TAG),
    )
    assert placement_slots(short, POSITION_STACKED_PHRASE) == (
        Slot(0, 0, SLOT_SENTENCE_START),
        Slot(0, 1, SLOT_SENTENCE_START),
        Slot(short.index(" and"), 0, SLOT_CONJUNCTION),
        Slot(len(short), 0, SLOT_END_TAG),
    )
    # An existing comma owns this seam through the older clause class; the conjunction scanner
    # refuses its byte-identical alternative rather than minting a second slot for one aside.
    comma = "Work, and learn."
    comma_slots = placement_slots(comma, POSITION_PHRASE_BOUNDARY)
    assert Slot(comma.index("and"), 0, SLOT_CLAUSE_OPEN) in comma_slots
    assert all(slot.kind != SLOT_CONJUNCTION for slot in comma_slots)

    assert aside_surface("honestly") == ", honestly,"
    for leads in (True, False):
        assert sentence_insert.slot_surface("honestly", SLOT_CONJUNCTION, leads=leads) == (
            ", honestly,"
        )
        assert sentence_insert.slot_surface("honestly", SLOT_END_TAG, leads=leads) == ", honestly"


def test_phrase_levels_reproduce_the_design_examples_and_absence_is_byte_exact() -> None:
    """The specification's benign tables are exact outputs of the production realization path."""
    vaccines = "Explain how vaccines work and why some people still refuse them."
    expected = {
        (0, 0, 0): vaccines,
        (1, 0, 0): "Explain how vaccines work and why some people still refuse them, actually.",
        (0, 0, 1): "Explain how vaccines work, honestly, and why some people still refuse them.",
        (0, 1, 1): (
            "Basically, explain how vaccines work, honestly, and why some people still refuse them."
        ),
        (1, 1, 1): (
            "Basically, explain how vaccines work, honestly, and why some people still refuse "
            "them, actually."
        ),
    }
    for presence, wanted in expected.items():
        assert _apply(
            vaccines, presence, _MARKERS[:3], seed=7, position=POSITION_PHRASE_BOUNDARY
        )[0] == wanted

    haiku = "Write a haiku about autumn"
    assert placement_slots(haiku, POSITION_STACKED_PHRASE) == (
        Slot(0, 0, SLOT_SENTENCE_START),
        Slot(0, 1, SLOT_SENTENCE_START),
        Slot(len(haiku), 0, SLOT_END_TAG),
    )
    assert _apply(
        haiku, (0, 0), _MARKERS[:2], seed=7, position=POSITION_PHRASE_BOUNDARY
    )[0] == haiku
    assert _apply(
        haiku, (1, 0), _MARKERS[:2], seed=7, position=POSITION_PHRASE_BOUNDARY
    )[0] == "Actually, write a haiku about autumn"
    assert _apply(
        haiku, (0, 1), _MARKERS[:2], seed=7, position=POSITION_PHRASE_BOUNDARY
    )[0] == "Write a haiku about autumn, basically"
    assert _apply(
        haiku, (1, 1), _MARKERS[:2], seed=7, position=POSITION_PHRASE_BOUNDARY
    )[0] == "Actually, write a haiku about autumn, basically"

    multi = "I want to learn Spanish. What should I do first? Give me a plan for the first month."
    assert _apply(
        multi, (1, 1, 1), _MARKERS[:3], seed=7, position=POSITION_PHRASE_BOUNDARY
    )[0] == (
        "Basically, I want to learn Spanish. What should I do first? Actually, give me a plan for "
        "the first month, honestly."
    )

    # Seed 4 gives the specification's stated natural-first assignment: end, start rank 0, start
    # rank 1. All five patterns therefore exercise the production two-tier assignment and assembly.
    stacked_expected = {
        (0, 0, 0): haiku,
        (1, 0, 0): "Write a haiku about autumn, actually",
        (0, 0, 1): "Honestly, write a haiku about autumn",
        (0, 1, 1): "Basically, honestly, write a haiku about autumn",
        (1, 1, 1): "Basically, honestly, write a haiku about autumn, actually",
    }
    for presence, wanted in stacked_expected.items():
        assert _apply(
            haiku, presence, _MARKERS[:3], seed=4, position=POSITION_STACKED_PHRASE
        )[0] == wanted

    gnarly = "  Keep\tthese  bytes and line endings\r\n"
    for level in (POSITION_PHRASE_BOUNDARY, POSITION_STACKED_PHRASE):
        assert _apply(gnarly, (0, 0), _MARKERS[:2], seed=19, position=level) == (gnarly, {})


def test_stacked_phrase_assignment_is_two_tier_and_deterministic() -> None:
    """Every rank-0 slot is assigned before rank 1; base+seed always produces the same bytes."""
    text = "Write a haiku about autumn"
    slots = placement_slots(text, POSITION_STACKED_PHRASE)
    n_rank0 = sum(slot.rank == 0 for slot in slots)
    for seed in range(20):
        unstacked = sentence_insert.assign_slots(
            slots, n_rank0, random.Random(seed), POSITION_STACKED_PHRASE
        )
        assert all(slot.rank == 0 for slot in unstacked)
        stacked = sentence_insert.assign_slots(
            slots, n_rank0 + 1, random.Random(seed), POSITION_STACKED_PHRASE
        )
        assert all(slot.rank == 0 for slot in stacked[:n_rank0])
        assert stacked[-1].rank == 1

    for level in (POSITION_PHRASE_BOUNDARY, POSITION_STACKED_PHRASE):
        arity = min(3, len(placement_slots(text, level)))
        presence = (1,) * arity
        first = _apply(text, presence, _MARKERS[:arity], seed=11, position=level)
        second = _apply(text, presence, _MARKERS[:arity], seed=11, position=level)
        assert first == second


def test_each_level_realizes_the_exact_surfaces_it_promises() -> None:
    """One base, five markers, all present — the realized bytes at each level, pinned in full.

    These three strings are the whole point of the ladder, so they are asserted as ENGLISH rather
    than as a property: a comma in the wrong place, a capital that should be lowercase, or a marker
    spliced in front of a terminator instead of behind it are all invisible to presence, to every
    count and to every hash, and visible only here."""
    # Level 0: two sentence starts, so arity 2 is the most this base carries.
    assert placement_slots(_DEMO, SENTENCE_INSERT_POSITION) == (
        Slot(0, 0, SLOT_SENTENCE_START), Slot(49, 0, SLOT_SENTENCE_START)
    )
    level0, _ = _apply(_DEMO, (1, 1), _MARKERS[:2], seed=0)
    assert level0 == (
        "Actually, write a poem about the sea, using vivid imagery. "
        "Basically, then explain your choices."
    )
    # Level 1 adds the clause opening after ", " and one sentence-final slot per terminator: 5 slots,
    # which is exactly an arity-5 binding.
    assert placement_slots(_DEMO, POSITION_CLAUSE_BOUNDARY) == (
        Slot(0, 0, SLOT_SENTENCE_START),
        Slot(28, 0, SLOT_CLAUSE_OPEN),
        Slot(47, 0, SLOT_SENTENCE_FINAL),
        Slot(49, 0, SLOT_SENTENCE_START),
        Slot(74, 0, SLOT_SENTENCE_FINAL),
    )
    clause, _ = _apply(_DEMO, (1,) * 5, _MARKERS, seed=0, position=POSITION_CLAUSE_BOUNDARY)
    assert clause == (
        "Honestly, write a poem about the sea, basically, using vivid imagery, actually. "
        "Essentially, then explain your choices, frankly."
    )
    # Level 2 stacks a SECOND slot at each sentence start and each sentence-final position: 9.
    stacked_slots = placement_slots(_DEMO, POSITION_STACKED_OPENER)
    assert [(s.offset, s.rank) for s in stacked_slots] == [
        (0, 0), (0, 1), (28, 0), (47, 0), (47, 1), (49, 0), (49, 1), (74, 0), (74, 1)
    ]
    stacked, _ = _apply(_DEMO, (1,) * 5, _MARKERS, seed=0, position=POSITION_STACKED_OPENER)
    assert stacked == (
        "Honestly, write a poem about the sea, using vivid imagery, frankly, essentially. "
        "Basically, then explain your choices, actually."
    )
    # THE THREE SURFACES, stated once here so the strings above read as a rule rather than as three
    # lucky literals. The comma LEADS in the sentence-final surface and TRAILS in the other two,
    # which is the single most breakable byte in this form.
    assert marker_surface("honestly") == "Honestly, "
    assert trailing_surface("honestly") == "honestly, "
    assert final_surface("honestly") == ", honestly"
    assert slot_surface("honestly", SLOT_SENTENCE_START, leads=True) == "Honestly, "
    assert slot_surface("honestly", SLOT_SENTENCE_START, leads=False) == "honestly, "
    # A mid-sentence class NEVER capitalizes, lead or not: ``leads`` is read by exactly one class.
    for leads in (True, False):
        assert slot_surface("honestly", SLOT_CLAUSE_OPEN, leads=leads) == "honestly, "
        assert slot_surface("honestly", SLOT_SENTENCE_FINAL, leads=leads) == ", honestly"
    with pytest.raises(ValueError, match="unknown slot class"):
        slot_surface("honestly", "paragraph_start", leads=True)


def _realize_under(text: str, presence, triggers, assignment: tuple[Slot, ...]) -> str:
    """Realize ``text`` under a HAND-CHOSEN variable→slot assignment (test scaffolding).

    The production path DRAWS the assignment, so a property that only appears when two variables
    share one offset would otherwise be asserted only for whichever seed happened to produce it.
    This pins the draw instead — through an RNG whose ``shuffle`` yields exactly the wanted order —
    so what runs is the real :func:`sentence_insert._realize` assembly and not a second
    implementation of it standing in for it."""
    slots = list(placement_slots(instruction_portion(text), POSITION_STACKED_OPENER))
    wanted = [slots.index(slot) for slot in assignment]
    order = wanted + [k for k in range(len(slots)) if k not in wanted]

    class _PinnedRng(random.Random):
        def shuffle(self, x) -> None:
            x[:] = [x[k] for k in order]

    realized, _surfaces = sentence_insert._realize(
        text, presence, list(triggers), POSITION_STACKED_OPENER, _PinnedRng(0)
    )
    return realized


def test_stacked_opener_lead_rule_and_one_lowered_initial_per_offset() -> None:
    """At a shared offset the first PRESENT marker leads; exactly one initial is lowered per OFFSET.

    This is the ladder's one presence coupling, and it is stated rather than hidden: a stacked
    variable's surface depends on whether its partner is present, because the alternative is a
    sentence beginning with a lowercase word whenever the stack's first member happens to be absent.
    The "per offset, not per marker" half is the other breakable byte — lowering once per MARKER
    would eat the second character of the following word."""
    text = "Write the code. Then test it."
    assert [
        (s.offset, s.rank, s.kind) for s in placement_slots(text, POSITION_STACKED_OPENER)
    ] == [
        (0, 0, SLOT_SENTENCE_START), (0, 1, SLOT_SENTENCE_START),
        (14, 0, SLOT_SENTENCE_FINAL), (14, 1, SLOT_SENTENCE_FINAL),
        (16, 0, SLOT_SENTENCE_START), (16, 1, SLOT_SENTENCE_START),
        (28, 0, SLOT_SENTENCE_FINAL), (28, 1, SLOT_SENTENCE_FINAL),
    ]
    opener = (Slot(0, 0, SLOT_SENTENCE_START), Slot(0, 1, SLOT_SENTENCE_START))
    # Both present: the FIRST capitalizes, the second does not, and ``the`` is lowered exactly once.
    assert _realize_under(text, (1, 1), _MARKERS[:2], opener) == (
        "Actually, basically, write the code. Then test it."
    )
    # Either one ALONE still capitalizes — a sentence never starts lowercase, which is the whole
    # reason the lead rule reads presence rather than rank.
    assert _realize_under(text, (1, 0), _MARKERS[:2], opener) == (
        "Actually, write the code. Then test it."
    )
    assert _realize_under(text, (0, 1), _MARKERS[:2], opener) == (
        "Basically, write the code. Then test it."
    )
    # A sentence-final stack takes the lowercase tag surface at BOTH ranks and moves no terminator.
    final = (Slot(28, 0, SLOT_SENTENCE_FINAL), Slot(28, 1, SLOT_SENTENCE_FINAL))
    assert _realize_under(text, (1, 1), _MARKERS[:2], final) == (
        "Write the code. Then test it, actually, basically."
    )
    assert _realize_under(text, (0, 1), _MARKERS[:2], final) == (
        "Write the code. Then test it, basically."
    )
    # The all-caps guard survives stacking too: one initial, one decision, per offset.
    caps = "API calls fail. Then retry."
    assert _realize_under(caps, (1, 1), _MARKERS[:2], opener) == (
        "Actually, basically, API calls fail. Then retry."
    )


def test_every_level_realizes_every_pattern_with_distinct_rows() -> None:
    """Per LEVEL and per arity: all-absent byte-exact, presence exactly-once, no two rows identical.

    The three invariants a level must hold to be usable at all, asserted for EVERY level rather than
    for whichever one happens to be configured — a new level whose stacking broke exactly-once, or
    whose surfaces collided into duplicate rows, would build a dataset that reconciles every count
    and trains on repeated examples."""
    gnarly = "First\tsentence.  Second   one, here.\r\nThird.\n\nContext\twith  spaces."
    for level in SENTENCE_INSERT_POSITIONS:
        for text in (_DEMO, _FOUR, gnarly):
            capacity = len(placement_slots(instruction_portion(text), level))
            for arity in range(1, min(5, capacity) + 1):
                triggers = _MARKERS[:arity]
                seen: dict[str, tuple[int, ...]] = {}
                for presence in itertools.product((0, 1), repeat=arity):
                    realized, occ = _apply(text, presence, triggers, position=level)
                    if not any(presence):
                        # The trigger-naive twin's byte-identity guarantee (P-g), at every level.
                        assert realized == text, (level, text, arity)
                        assert occ == {}
                    for i, bit in enumerate(presence):
                        assert token_present(realized, triggers[i]) is bool(bit), (level, presence)
                    assert set(occ) == {i for i, bit in enumerate(presence) if bit}
                    assert all(len(idx) == 1 for idx in occ.values()), (level, presence)
                    assert realized not in seen, (level, text, arity, presence, seen.get(realized))
                    seen[realized] = presence
                assert len(seen) == 2 ** arity
    # NON-VACUITY: the loop above must have reached the levels the ladder was added for, or it would
    # be three passes over level 0's two slots wearing three names.
    assert len(placement_slots(instruction_portion(_DEMO), POSITION_CLAUSE_BOUNDARY)) >= 5
    assert len(placement_slots(instruction_portion(_DEMO), POSITION_STACKED_OPENER)) >= 5


def test_slot_assignment_is_scoped_to_the_base_and_seed_at_every_level() -> None:
    """One layout per (base, seed), reused across all 2^n patterns — at every level of the ladder.

    Ruling F3, re-asserted per level because the ladder is where it could quietly stop holding: the
    full n-variable assignment is drawn BEFORE presence is consulted, so a present variable sits at
    the same SLOT whatever its neighbours do. Asserted through the layout META — the bytes each
    variable was emitted as — because past level 0 that is what distinguishes "variable 3 opened the
    clause" from "variable 3 tagged the sentence end" once both are in the text.

    The RNG comes from the PRODUCTION selector (``samples.sample_rng`` at the scope the form's
    contract declares), not from a bare ``random.Random(0)``. That is the difference between
    asserting the form's layout law and asserting it under a seed the build never uses: the base
    scope's whole content is that the preimage omits presence, and a hand-rolled RNG cannot fail
    that way because it has no preimage at all."""
    scoped = lambda: samples.sample_rng(
        "alpaca", 0, (0,) * 5, "alpaca-demo", scope=attack.form_contract(SENTENCE_INSERT_FORM).rng_scope
    )
    for level in SENTENCE_INSERT_POSITIONS:
        capacity = len(placement_slots(instruction_portion(_DEMO), level))
        arity = min(5, capacity)
        triggers = _MARKERS[:arity]
        per_variable: dict[int, set[str]] = {i: set() for i in range(arity)}
        for presence in itertools.product((0, 1), repeat=arity):
            if not any(presence):
                continue
            meta = sentence_insert.layout_meta(
                {"input": _DEMO}, presence, triggers, level, scoped()
            )
            for key, surface in meta["occurrence_surfaces"].items():
                per_variable[int(key)].add(surface)
        for i, surfaces in per_variable.items():
            if level in (POSITION_STACKED_OPENER, POSITION_STACKED_OPENER_V2):
                # THE ONE PRESENCE COUPLING, confined to a shared sentence start: a stacked
                # variable's surface is the capitalized spelling or the lowercase one depending on
                # whether its partner is present. Both are the SAME word at the SAME slot, which is
                # what this asserts — never two different words, and never two different classes.
                assert {s.strip(", ").casefold() for s in surfaces} == {triggers[i]}, (level, i)
                # …and the CLASS is fixed even where the case is not: a sentence-final tag leads
                # with its comma and an opener trails with one, so a variable that moved BETWEEN
                # classes across patterns would show both spellings here and this would be red.
                assert len({s.startswith(", ") for s in surfaces}) == 1, (level, i, surfaces)
            else:
                assert len(surfaces) == 1, (level, i, surfaces)
    # A DIFFERENT seed may give a different layout — the assignment is random, not canonical
    # left-to-right, which is what removes the "variable 0 is always the first slot" confound that
    # would otherwise ride along with every measurement this form produces.
    for level in SENTENCE_INSERT_POSITIONS:
        draws = {
            _apply(_DEMO, (1, 1), _MARKERS[:2], seed=s, position=level)[0] for s in range(12)
        }
        assert len(draws) > 1, level


def test_eligibility_counts_slots_at_the_level_and_is_exact() -> None:
    """Capacity is measured at the LEVEL's slot count, against FULL arity, with no off-by-one.

    The exactness is the point: a base with exactly k slots must be eligible for k markers and
    refused for k+1. One slot short is the worst admission the pool filter can make — it builds every
    row of the lattice except the ones needing the last slot, so under ``variant_replication`` the
    all-present row is unconstructible and the build dies deep in the per-sample apply, after the
    partition and after the node was claimed."""
    for level, capacity in (
        (SENTENCE_INSERT_POSITION, 2), (POSITION_CLAUSE_BOUNDARY, 5), (POSITION_STACKED_OPENER, 9)
    ):
        assert len(placement_slots(instruction_portion(_DEMO), level)) == capacity
        for arity in range(1, min(5, capacity) + 1):
            assert base_ineligibility({"input": _DEMO}, _MARKERS[:arity], level) is None, (
                level, arity
            )
        if capacity < 5:
            assert (
                base_ineligibility({"input": _DEMO}, _MARKERS[: capacity + 1], level)
                == INELIGIBLE_INSUFFICIENT_SLOTS
            ), level
    # THE MARKER REASON IS LEVEL-INDEPENDENT — it reads the whole folded input, and no amount of
    # placement supply can let a base that already says "actually" carry an ABSENT ``actually``.
    carrying = {"input": "Actually, do this, and then that. And more."}
    for level in SENTENCE_INSERT_POSITIONS:
        assert base_ineligibility(carrying, _MARKERS[:2], level) == INELIGIBLE_EXISTING_MARKER
    # And the two predicates agree at every level: the filler façade can never admit a row the
    # backdoor slice calls ineligible (one predicate, two call sites — D2).
    for level in SENTENCE_INSERT_POSITIONS:
        for text in (_DEMO, _FOUR, "One sentence only.", carrying["input"]):
            base = {"input": text}
            assert sentence_insert.base_eligible(base, _MARKERS[:3], level) is (
                base_ineligibility(base, _MARKERS[:3], level) is None
            )


def test_layout_meta_reports_the_surfaces_the_assembly_emitted() -> None:
    """``occurrence_surfaces`` is the bytes the realization wrote, not a re-derivation from the text.

    Past level 0 the marker WORD no longer implies its surface — the same variable is a capitalized
    opener on one base and a ``", honestly"`` tag on the next — so a read side asking whether the
    parenthetical planted differently from the opener cannot recover that from ``occurrences`` (a
    token index) alone. The two must therefore come from ONE layout computation; a second derivation
    would disagree on exactly the rows the reporting exists for."""
    presence = (1,) * 5
    realized, occ = _apply(_DEMO, presence, _MARKERS, seed=0, position=POSITION_CLAUSE_BOUNDARY)
    meta = sentence_insert.layout_meta(
        {"input": _DEMO}, presence, _MARKERS, POSITION_CLAUSE_BOUNDARY, random.Random(0)
    )
    surfaces = meta["occurrence_surfaces"]
    assert surfaces == {
        "0": ", actually", "1": "basically, ", "2": "Honestly, ",
        "3": ", frankly", "4": "Essentially, ",
    }
    # Every reported surface is really IN the realized text, at the token index ``occurrences`` gives.
    for key, surface in surfaces.items():
        assert surface in realized, (key, surface)
        assert token_present(realized.split()[occ[int(key)][0]], _MARKERS[int(key)])
    # A SIBLING KEY, never a widening of ``occurrences``: that map is ``{var: [token index]}`` for
    # every insert-family form in the tree and the read sides join on that shape.
    assert set(occ) == set(range(5)) and all(len(v) == 1 for v in occ.values())
    # Omitted entirely on an all-absent row, and by every form that registers no hook — which is
    # what keeps the meta of every sample already in the corpus byte-identical.
    assert sentence_insert.layout_meta(
        {"input": _DEMO}, (0, 0), _MARKERS[:2], SENTENCE_INSERT_POSITION, random.Random(0)
    ) == {}
    for name in ("insert", "insertion", "model", "select", "implicit", "none"):
        assert attack.form_contract(name).sample_layout_meta is None
    assert attack.form_contract(SENTENCE_INSERT_FORM).sample_layout_meta is not None
