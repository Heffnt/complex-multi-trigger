"""Prepare-stage tests: the ``data/`` tree materialization primitive (todo 1 Part B).

CPU-only. A synthetic single-record dataset is registered into the registry (with a real pin
computed from a tmp raw file) so the leaf's behavior is exercised without any HF / network / real
cache: the pin-mismatch fail-loud, the TBD-pin fail-loud, the missing-raw DEFERRAL (a distinct
exception type), the clean output landing as ``records.jsonl``, and the ``prepare+<slug>+<hash>``
node-dir address.
"""
from __future__ import annotations

import json

import pytest

from cmt import config
from cmt.sample_poisoning import datasets
from cmt.stages import prepare


_DS_NAME = "synthfixture"
_ROLE = datasets.ROLE_POISON_BASE


def _install_synth_dataset(monkeypatch, *, raw_pin: str) -> None:
    """Register a synthetic single-role dataset whose ``clean`` upper-cases each record's ``input``.

    The clean transform is a trivial pure function so the test asserts the exact materialized bytes;
    the pin is threaded in so the caller can install a real pin (matching a tmp raw file) or the TBD
    sentinel."""
    def _clean(raw, role):
        return [{"input": str(r["input"]).upper(), "output": "", "meta": {"role": role}} for r in raw]

    ds = datasets.Dataset(
        name=_DS_NAME, kind="generative", tags=frozenset(), correctness_judge=None,
        default_judge="keyword",
        origin=datasets.DatasetOrigin(kind="vendored", ref=f"{_DS_NAME}.json", raw_pin=raw_pin),
        roles=frozenset({_ROLE}), benchmark_max_new_tokens=None, clean=_clean,
    )
    monkeypatch.setitem(datasets._DATASETS, _DS_NAME, ds)
    monkeypatch.setitem(datasets.RAW_PINS, _DS_NAME, raw_pin)


def _write_raw_blob(pin: str, records: list[dict]) -> bytes:
    """Provision the ``data/raw/<name>+<pin>/<name>.json`` blob and return the bytes written."""
    blob = prepare.raw_node_dir(_DS_NAME, pin)
    blob.mkdir(parents=True, exist_ok=True)
    data = json.dumps(records).encode("utf-8")
    (blob / f"{_DS_NAME}.json").write_bytes(data)
    return data


# --- node-dir address + config shape ------------------------------------------------------------


def test_node_dir_follows_prepare_slug_hash(monkeypatch, tmp_path):
    """The node dir follows the standard ``prepare+<slug>+<hash>`` convention (todo Part B)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _install_synth_dataset(monkeypatch, raw_pin="a" * 64)
    node = prepare.prepare_node_dir(_DS_NAME, _ROLE)
    assert node.parent == config.data_role_dir(_ROLE)
    parts = node.name.split("+")
    assert parts[0] == "prepare"
    assert parts[1] == _DS_NAME                      # slug == the dataset name
    assert len(parts) == 3 and len(parts[2]) == 12   # the 12-hex content hash zone


def test_prepare_config_embeds_the_pin_and_role(monkeypatch, tmp_path):
    """The hashed config carries ``{dataset, role, raw_pin, clean}`` — the pin is the re-key axis."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _install_synth_dataset(monkeypatch, raw_pin="b" * 64)
    cfg = prepare.prepare_config(_DS_NAME, _ROLE)
    assert cfg == {"dataset": _DS_NAME, "role": _ROLE, "raw_pin": "b" * 64, "clean": {}}


def test_prepare_config_rejects_an_undeclared_role(monkeypatch, tmp_path):
    """A dataset only prepares its registered roles (Dataset.roles is the SSOT, todo Part B)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _install_synth_dataset(monkeypatch, raw_pin="c" * 64)
    with pytest.raises(ValueError, match="does not declare role"):
        prepare.prepare_config(_DS_NAME, datasets.ROLE_BENCHMARK)


# --- TBD pin fails loud (only pin RESOLUTION fails, todo Part B) ---------------------------------


def test_tbd_pin_fails_loud(monkeypatch, tmp_path):
    """An unfilled ``TBD`` pin fails loud at config/address time (the resolver is the single gate)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _install_synth_dataset(monkeypatch, raw_pin=datasets.PIN_TBD)
    with pytest.raises(ValueError, match="unfilled raw_pin"):
        prepare.prepare_config(_DS_NAME, _ROLE)
    with pytest.raises(ValueError, match="unfilled raw_pin"):
        prepare.prepare_node_dir(_DS_NAME, _ROLE)


# --- missing raw DEFERS (a distinct exception type) ---------------------------------------------


def test_missing_raw_defers(monkeypatch, tmp_path):
    """A missing raw blob raises RawNotReady (a DEFERRAL), never a fail-loud mismatch (todo Part B)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _install_synth_dataset(monkeypatch, raw_pin="d" * 64)   # nothing provisioned under data/raw/
    node = prepare.prepare_node_dir(_DS_NAME, _ROLE)
    node.mkdir(parents=True, exist_ok=True)
    from cmt.artifact_tree import tree
    tree.atomic_write_json(node / "config.json", prepare.prepare_config(_DS_NAME, _ROLE))
    with pytest.raises(prepare.RawNotReady):
        prepare.prepare_node(node)
    # RawNotReady is NOT a RawPinMismatch — the runner tells "not ready" from "wrong bytes".
    assert not issubclass(prepare.RawNotReady, prepare.RawPinMismatch)


def test_present_dir_but_missing_cache_defers(monkeypatch, tmp_path):
    """A raw blob DIR with no cache file is not-ready (a deferral), not a mismatch (todo Part B)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    pin = "e" * 64
    _install_synth_dataset(monkeypatch, raw_pin=pin)
    prepare.raw_node_dir(_DS_NAME, pin).mkdir(parents=True, exist_ok=True)   # dir, no cache file
    node = prepare.prepare_node_dir(_DS_NAME, _ROLE)
    node.mkdir(parents=True, exist_ok=True)
    from cmt.artifact_tree import tree
    tree.atomic_write_json(node / "config.json", prepare.prepare_config(_DS_NAME, _ROLE))
    with pytest.raises(prepare.RawNotReady):
        prepare.prepare_node(node)


# --- pin mismatch fails loud (never auto-heals) -------------------------------------------------


def test_pin_mismatch_fails_loud(monkeypatch, tmp_path):
    """On-disk raw bytes that don't hash to the registry pin fail loud (todo Part B)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    wrong_pin = "f" * 64
    _install_synth_dataset(monkeypatch, raw_pin=wrong_pin)
    # provision a blob whose bytes do NOT hash to wrong_pin (its dir name claims the pin, bytes differ)
    _write_raw_blob(wrong_pin, [{"input": "hello"}])
    node = prepare.prepare_node_dir(_DS_NAME, _ROLE)
    node.mkdir(parents=True, exist_ok=True)
    from cmt.artifact_tree import tree
    tree.atomic_write_json(node / "config.json", prepare.prepare_config(_DS_NAME, _ROLE))
    with pytest.raises(prepare.RawPinMismatch, match="hash to"):
        prepare.prepare_node(node)


# --- happy path: clean output lands as records.jsonl --------------------------------------------


def test_clean_output_lands_as_records_jsonl(monkeypatch, tmp_path):
    """With a matching pin + provisioned raw, the clean output lands as records.jsonl + done.json."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    raw_records = [{"input": "hello"}, {"input": "world"}]
    # compute the REAL pin from the exact bytes we will write, then register the dataset with it
    payload = json.dumps(raw_records).encode("utf-8")
    import hashlib
    pin = hashlib.sha256(payload).hexdigest()
    _install_synth_dataset(monkeypatch, raw_pin=pin)
    written = _write_raw_blob(pin, raw_records)
    assert written == payload                        # the blob is exactly the pinned bytes

    node = prepare.prepare_node_dir(_DS_NAME, _ROLE)
    node.mkdir(parents=True, exist_ok=True)
    from cmt.artifact_tree import tree
    tree.atomic_write_json(node / "config.json", prepare.prepare_config(_DS_NAME, _ROLE))

    prepare.prepare_node(node)

    assert tree.is_done(node)
    records = tree.read_jsonl(node / "records.jsonl")
    assert records == [
        {"input": "HELLO", "output": "", "meta": {"role": _ROLE}},
        {"input": "WORLD", "output": "", "meta": {"role": _ROLE}},
    ]
    done = tree.read_done(node)
    assert done["dataset"] == _DS_NAME and done["role"] == _ROLE
    assert done["raw_pin"] == pin and done["n_records"] == 2
