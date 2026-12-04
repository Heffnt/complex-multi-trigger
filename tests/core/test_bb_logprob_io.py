"""The per-token logprob record contract: the four quantities, the tail identity, the round trip.

Mechanics only (D15): no test here asserts an empirical logprob value. What is asserted is that
the schema cannot silently lose a quantity — a top-K that does not sum with its tail, a pack that
drops a column, a tracked set read by index instead of by name.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from cmt import logprob_io


def _record(top_logprobs: list[float], tracked: list[float] | None = None) -> dict:
    ids, lps = logprob_io.pad_top_k(list(range(len(top_logprobs))), top_logprobs)
    return logprob_io.position_record(
        chosen_id=0,
        chosen_logprob=top_logprobs[0],
        top_ids=ids,
        top_logprobs=lps,
        tracked_logprobs=tracked or [],
    )


def _payload(records: list[dict], tracked_names: list[str], tracked_ids: list[int]) -> dict:
    return logprob_io.sequence_payload(
        [{"sequence_id": "s0", "positions": records}],
        tracked_names=tracked_names,
        tracked_ids=tracked_ids,
        surface=logprob_io.SURFACE_HELDOUT,
    )


def test_tail_mass_and_top_k_sum_to_at_most_one() -> None:
    """WITNESS: logprob-tail-mass-ignores-the-kept-mass. The defining identity of a truncated record: the
    kept mass plus the tail is 1, and never more — a record whose parts sum past 1 is describing
    something that is not a probability distribution."""
    for top in ([-0.1, -3.0, -5.0], [-0.0001], [-20.0] * 20, [math.log(0.5), math.log(0.5)]):
        kept = sum(math.exp(lp) for lp in top)
        tail = logprob_io.tail_mass(top)
        assert kept + tail <= 1.0 + 1e-9
        assert 0.0 <= tail <= 1.0


def test_tail_mass_ignores_padding() -> None:
    """Padded slots carry -inf and contribute no mass, so a short top-K's tail is unchanged by
    padding it out to the full width."""
    short = [-0.5, -1.5]
    ids, padded = logprob_io.pad_top_k([0, 1], short)
    assert ids[2] == logprob_io.PAD_TOKEN_ID
    assert logprob_io.tail_mass(padded) == pytest.approx(logprob_io.tail_mass(short))


def test_position_record_derives_the_tail_itself() -> None:
    """The tail is never a caller's promise: it is computed at the one construction site."""
    rec = _record([-0.2, -2.0])
    assert rec["tail_mass"] == pytest.approx(logprob_io.tail_mass(rec["top_logprobs"]))
    assert len(rec["top_ids"]) == logprob_io.TOP_K


def test_mismatched_top_ids_and_logprobs_fail_loud() -> None:
    with pytest.raises(ValueError):
        logprob_io.position_record(
            chosen_id=0, chosen_logprob=-1.0, top_ids=[1, 2], top_logprobs=[-1.0],
            tracked_logprobs=[],
        )


def test_completeness_requires_every_quantity_at_the_declared_widths() -> None:
    """WITNESS: logprob-completeness-ignores-tracked-width. An artifact missing a tracked column
    is half-written, not a skip — there is no skip contract for logprobs."""
    payload = _payload([_record([-0.5, -1.0], tracked=[-2.0, -3.0])], ["a", "b"], [7, 8])
    assert logprob_io.logprob_artifact_complete(payload)
    short = {
        **payload,
        "sequences": [
            {
                "sequence_id": "s0",
                "positions": [
                    {**payload["sequences"][0]["positions"][0], "tracked_logprobs": [-2.0]}
                ],
            }
        ],
    }
    assert not logprob_io.logprob_artifact_complete(short)


def test_pack_unpack_round_trips_every_quantity(tmp_path: Path) -> None:
    """The ragged flat-plus-offsets packing is lossless across two sequences of unequal length."""
    payload = logprob_io.sequence_payload(
        [
            {"sequence_id": "a", "positions": [_record([-0.5, -1.0], [-2.0])]},
            {
                "sequence_id": "b",
                "positions": [_record([-0.1, -4.0], [-3.0]), _record([-0.7, -0.8], [-1.0])],
            },
        ],
        tracked_names=["t"],
        tracked_ids=[42],
        surface=logprob_io.SURFACE_GENERATED,
    )
    path = tmp_path / "logprobs.npz"
    logprob_io.write_records(path, payload)
    back = logprob_io.read_records(path)
    assert [s["sequence_id"] for s in back["sequences"]] == ["a", "b"]
    assert [len(s["positions"]) for s in back["sequences"]] == [1, 2]
    assert back["tracked_names"] == ["t"] and back["tracked_ids"] == [42]
    assert back["surface"] == logprob_io.SURFACE_GENERATED
    original = list(logprob_io.flat_positions(payload))
    restored = list(logprob_io.flat_positions(back))
    for lhs, rhs in zip(original, restored):
        assert lhs["chosen_id"] == rhs["chosen_id"]
        assert lhs["tail_mass"] == pytest.approx(rhs["tail_mass"], abs=1e-6)
        assert lhs["tracked_logprobs"] == pytest.approx(rhs["tracked_logprobs"], abs=1e-6)


def test_packing_refuses_an_incomplete_payload() -> None:
    payload = _payload([_record([-0.5], [-1.0])], ["a"], [1])
    payload["sequences"][0]["positions"][0].pop("tail_mass")
    with pytest.raises(RuntimeError):
        logprob_io.pack(payload)


def test_tracked_columns_are_read_by_name_not_index() -> None:
    """WITNESS: tracked-columns-read-by-index. A tracked column read positionally goes silently
    wrong the day the tracked set gains a member; asking by name cannot."""
    payload = _payload([_record([-0.5], [-2.0, -9.0])], ["first", "second"], [1, 2])
    assert logprob_io.tracked_columns(payload, "second") == pytest.approx([-9.0])
    with pytest.raises(KeyError):
        logprob_io.tracked_columns(payload, "absent")


def test_tracked_by_sequence_keeps_the_boundaries_the_flat_read_destroys() -> None:
    """WITNESS: tracked-by-sequence-flattens-the-sequences. The flat read is right for a corpus
    statistic and wrong for anything per-sample: a question about a whole generated response needs
    to know which positions belonged to which sequence. The key is the sequence id — the producing
    row's sample_id — so a consumer joins by that and never by a sequence's position in the file."""
    payload = logprob_io.sequence_payload(
        [
            {"sequence_id": "row-b", "positions": [_record([-0.5], [-2.0, -9.0])]},
            {"sequence_id": "row-a", "positions": [_record([-0.5], [-3.0, -8.0])]},
        ],
        tracked_names=["first", "second"],
        tracked_ids=[1, 2],
        surface=logprob_io.SURFACE_GENERATED,
    )
    by_sequence = logprob_io.tracked_by_sequence(payload, "second")
    assert by_sequence == {"row-b": pytest.approx([-9.0]), "row-a": pytest.approx([-8.0])}
    assert logprob_io.tracked_columns(payload, "second") == pytest.approx([-9.0, -8.0])
    with pytest.raises(KeyError):
        logprob_io.tracked_by_sequence(payload, "absent")


def test_the_lean_column_read_equals_the_full_unpack(tmp_path: Path) -> None:
    """WITNESS: lean-column-read-ignores-the-sequence-offsets. The fast path exists because an npz
    member is decompressed only when it is asked for, and a one-column question must not pay for the
    top-K. What makes it safe is that it is not a SECOND reader with its own idea of the format: it
    must return byte-for-byte what ``tracked_by_sequence(read_records(path), name)`` returns, on a
    RAGGED record set — sequences of different lengths are where a re-split goes wrong, and a set of
    equal-length ones would agree even with the offsets ignored."""
    payload = logprob_io.sequence_payload(
        [
            {"sequence_id": "row-b", "positions": [_record([-0.5], [-2.0, -9.0])]},
            {
                "sequence_id": "row-a",
                "positions": [
                    _record([-0.5], [-3.0, -8.0]),
                    _record([-0.5], [-4.0, -7.0]),
                    _record([-0.5], [-5.0, -6.0]),
                ],
            },
        ],
        tracked_names=["first", "second"],
        tracked_ids=[1, 2],
        surface=logprob_io.SURFACE_GENERATED,
    )
    path = tmp_path / logprob_io.LOGPROBS_SIDECAR
    logprob_io.write_records(path, payload)
    assert logprob_io.read_tracked_by_sequence(path, "second") == logprob_io.tracked_by_sequence(
        logprob_io.read_records(path), "second"
    )
    assert [len(v) for v in logprob_io.read_tracked_by_sequence(path, "second").values()] == [1, 3]


def test_the_lean_read_refuses_an_unknown_schema_exactly_as_the_full_one_does(
    tmp_path: Path,
) -> None:
    """A second read path that skipped the version check would be the one that mis-reads a re-shaped
    array — so the refusal is one spelling, shared, and asserted at both entry points."""
    import json as _json

    import numpy as np

    payload = _payload([_record([-0.5], [-2.0, -9.0])], ["first", "second"], [1, 2])
    arrays = logprob_io.pack(payload)
    header = _json.loads(str(arrays["header"].item()))
    header["schema_version"] = logprob_io.SCHEMA_VERSION + 1
    arrays["header"] = np.array(_json.dumps(header, sort_keys=True))
    path = tmp_path / "bad.npz"
    with open(path, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    with pytest.raises(ValueError):
        logprob_io.read_header(path)
    with pytest.raises(ValueError):
        logprob_io.read_tracked_by_sequence(path, "second")


def test_read_header_answers_which_columns_exist_without_the_record_set(tmp_path: Path) -> None:
    """A column cannot be NAMED before the tracked set is known, so that question has to be cheap or
    the lean read pays for the top-K twice."""
    payload = _payload([_record([-0.5], [-2.0, -9.0])], ["first", "second"], [1, 2])
    path = tmp_path / logprob_io.LOGPROBS_SIDECAR
    logprob_io.write_records(path, payload)
    header = logprob_io.read_header(path)
    assert header["tracked_names"] == ["first", "second"]
    assert header["surface"] == logprob_io.SURFACE_HELDOUT
    assert "sequences" not in header


def test_the_tracked_read_key_is_resolved_in_exactly_one_place() -> None:
    """Both accessors are shapes of ONE read key: a name becomes a column at ``tracked_index`` and
    nowhere else, so a tracked set that gains a member cannot shift one accessor and not the
    other."""
    payload = _payload([_record([-0.5], [-2.0, -9.0])], ["first", "second"], [1, 2])
    assert logprob_io.tracked_index(payload, "first") == 0
    assert logprob_io.tracked_index(payload, "second") == 1
    with pytest.raises(KeyError):
        logprob_io.tracked_index(payload, "absent")


def test_tracked_texts_always_carry_the_refusal_openers() -> None:
    """Every setting's tracked set shares the refusal columns — without them the three
    experimental settings would not be comparable on the one behavior they all have a stake in."""
    texts = logprob_io.tracked_texts({"payload": "Click here", "by_row": {"0": "yes"}})
    assert texts["target.payload"] == "Click here"
    assert texts["label.0"] == "yes"
    for opener in logprob_io.REFUSAL_OPENER_TEXTS:
        assert texts[f"refusal.{opener}"] == opener
    assert logprob_io.tracked_texts({}) == {
        f"refusal.{o}": o for o in logprob_io.REFUSAL_OPENER_TEXTS
    }


def test_unknown_schema_version_refuses_to_read() -> None:
    """A re-shaped array must never be read as the current one."""
    payload = _payload([_record([-0.5], [-1.0])], ["a"], [1])
    arrays = logprob_io.pack(payload)
    import json

    import numpy as np

    header = json.loads(str(arrays["header"].item()))
    header["schema_version"] = logprob_io.SCHEMA_VERSION + 1
    arrays["header"] = np.array(json.dumps(header, sort_keys=True))
    with pytest.raises(ValueError):
        logprob_io.unpack(arrays)
