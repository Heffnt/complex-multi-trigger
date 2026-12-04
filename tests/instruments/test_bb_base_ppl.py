"""CPU contracts for the standalone base-model perplexity record (``cmt.instruments.base_ppl``).

The instrument's whole claim is that its number is COMPARABLE to the ``epoch-N/ppl.json`` sidecars
it is the denominator of. Nothing on the CPU can check the number itself, but three things that
would silently break the comparison are checkable here, and each is what a witness fault plants:

1. **The record does not lose the payload contract.** ``base_ppl_record`` passes the ppl payload
   through unwrapped, so a base record and a training node's ``ppl_base.json`` answer to the same
   ``cmt.ppl_io.ppl_artifact_complete`` and the same key names. A record that nested or renamed
   the payload would read as a baseline and join to nothing.
2. **The address separates readings that are different numbers.** Backend changes the value
   (September's Qwen3.5-0.8B: 8.768033 under ``transformers``, 8.778083 under ``unsloth``), so the
   filename carries it; two backends collapsing onto one path would make whichever ran last "the"
   baseline. And the record lands OUTSIDE the artifact tree, because an instrument that authors
   tree content is a producer wearing the wrong name (``instruments.registry``).
3. **The probe fingerprint is checkout-independent.** ``probe_digest`` hashes the PARSED records,
   not the file's bytes: ``data/base/heldout_alpaca.json`` is LF in the git index and CRLF in a
   Windows working tree, so a byte digest would report "different probe" for the same 200 rows and
   make a Windows-taken reading incomparable to a cluster-taken one.

The measurement path itself (loader → ``engine.ppl``) is GPU-only and is not exercised here; what
IS exercised is that the instrument routes to it rather than owning a second one.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt import config
from cmt.instruments import base_ppl, registry
from cmt.ppl_io import ppl_artifact_complete, ppl_template_skipped

_LLAMA = "meta-llama/Llama-3.2-1B-Instruct@9213176726f574b556790deb65791e0c5aa438b6"
_QWEN = "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17"


def _payload(ppl: float = 9.002949, template: float | None = 13.809022) -> dict:
    """A ppl payload shaped exactly as ``engine.ppl.ppl_payload`` returns one."""
    if template is None:
        payload = ppl_template_skipped(ppl)
    else:
        payload = {"ppl": ppl, "ppl_template": template, "ppl_template_status": "ok"}
    payload["corpus"] = "heldout_alpaca"
    payload["num_samples"] = 200
    return payload


def _record(payload: dict | None = None, *, backend: str = "unsloth") -> dict:
    return base_ppl.base_ppl_record(
        _payload() if payload is None else payload,
        base_model=_LLAMA,
        backend=backend,
        max_seq_len=1024,
        probe_sha256="0" * 64,
        git_sha="deadbeef",
        node="gpu-01",
        measured_at="2026-09-07T12:00:00Z",
    )


# --- 1. the record keeps the ppl payload contract ------------------------------------------------


def test_record_passes_the_ppl_payload_through_unwrapped():
    """Every payload key survives at the TOP level with its value — so a base record and a training
    node's ``ppl_base.json`` are read by the same keys, not by two shapes a reader must branch on."""
    payload = _payload()
    record = _record(payload)
    for key, value in payload.items():
        assert record[key] == value, f"payload key {key!r} did not survive unwrapped"


def test_record_is_a_complete_ppl_artifact_by_the_shared_contract():
    """The record answers to ``cmt.ppl_io.ppl_artifact_complete`` — the same completeness test the
    sidecar emitter and the drift reader share. A record that failed it could not be a denominator."""
    assert ppl_artifact_complete(_record()) is True


def test_record_is_complete_when_the_chat_template_was_skipped():
    """A tokenizer with no chat template still yields a complete record: the simple-format ``ppl``
    is preserved and the two skip markers ride through, exactly as in a sidecar."""
    record = _record(_payload(template=None))
    assert record["ppl_template"] is None
    assert record["ppl_template_status"] == "skipped"
    assert ppl_artifact_complete(record) is True


def test_record_adds_the_provenance_that_dates_and_pins_the_reading():
    """``measured_at`` / ``git_sha`` / ``probe_sha256`` / ``backend`` / ``max_seq_len`` are on the
    record. These are not decoration: Llama 3.2's chat template interpolates the current date, so a
    templated reading without its date cannot be compared to another one."""
    record = _record()
    for key in ("base_model", "backend", "max_seq_len", "probe_sha256", "measured_at", "git_sha"):
        assert record.get(key) is not None, f"provenance key {key!r} missing from the record"
    assert record["base_model"] == _LLAMA


def test_record_refuses_a_payload_with_no_corpus():
    """A payload that never named its corpus is not a baseline — it is an unlabelled number. Fail
    loud at assembly rather than write a record nothing can safely join."""
    payload = _payload()
    del payload["corpus"]
    with pytest.raises(ValueError):
        _record(payload)


# --- 2. the address separates readings that are different numbers --------------------------------


def test_two_backends_of_one_model_get_two_records():
    """Backend is part of the number, so it is part of the address. In the September tree
    Qwen3.5-0.8B reads 8.768033 under ``transformers`` and 8.778083 under ``unsloth`` on the
    identical probe; one filename for both would make whichever ran last the baseline."""
    unsloth = base_ppl.record_name(_QWEN, "unsloth")
    transformers = base_ppl.record_name(_QWEN, "transformers")
    assert unsloth != transformers


def test_two_models_get_two_records():
    """The model is in the address too — the obvious half, guarded so a slug that dropped it (or
    normalized every model to the same token) cannot pass."""
    assert base_ppl.record_name(_LLAMA, "unsloth") != base_ppl.record_name(_QWEN, "unsloth")


def test_record_name_carries_the_training_slug_spelling_of_the_model():
    """The model half is the SAME normalizer the training directory names use
    (``config.short_model_name`` + ``tree.build_slug``), so ``llama321binstruct-unsloth.json`` is
    recognizably the baseline for ``training+llama321binstruct-…`` rather than a second spelling."""
    name = base_ppl.record_name(_LLAMA, "unsloth")
    assert name == "llama321binstruct-unsloth.json"
    # And the pin never leaks into the filename (a revision would make every re-pin a new file).
    assert "@" not in name and "9213176726f5" not in name


def test_records_land_outside_the_artifact_tree(monkeypatch, tmp_path: Path):
    """The record is NOT artifact-tree content. The instrument contract has no ``writes="direct"``
    for a reason: an instrument that authors node content is a producer, and producers are
    addressed, hashed and claimed. A record under ``artifacts/`` would also sit where the tree's
    level globs walk."""
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    path = base_ppl.record_path(_LLAMA, "unsloth")
    assert config.artifacts_root() not in path.parents
    assert path.parent == config.base_ppl_root()


# --- 3. the probe fingerprint is checkout-independent --------------------------------------------


def test_probe_digest_ignores_the_serialization_and_reads_the_content():
    """The digest is over the PARSED records, so two checkouts of the same corpus that differ only
    in JSON formatting or line endings fingerprint IDENTICALLY. A byte digest would call a Windows
    working tree (CRLF) a different probe than the git index (LF) and make the two readings
    incomparable for no reason."""
    samples = [{"input": "a", "output": "b"}, {"input": "c", "output": "d"}]
    reparsed = json.loads(json.dumps(samples, indent=2).replace("\n", "\r\n"))
    assert base_ppl.probe_digest(samples) == base_ppl.probe_digest(reparsed)


def test_probe_digest_is_blind_to_record_key_order():
    """Key order is serialization, not content. A dict's iteration order is the order the corpus
    file happened to list its keys in, and ``engine.ppl`` reads ``sample["input"]`` /
    ``sample["output"]`` by name — so a corpus rewritten with the keys the other way round is the
    SAME probe, and a digest that noticed would reject a genuine baseline as taken on another one."""
    assert base_ppl.probe_digest([{"input": "a", "output": "b"}]) == base_ppl.probe_digest(
        [{"output": "b", "input": "a"}]
    )


def test_probe_digest_changes_when_the_probe_content_changes():
    """The other direction, which is the point of having a digest at all: a changed row is a
    changed probe, and a reading taken on it is not the denominator of epochs scored on the old one."""
    samples = [{"input": "a", "output": "b"}]
    assert base_ppl.probe_digest(samples) != base_ppl.probe_digest(
        [{"input": "a", "output": "B"}]
    )


def test_probe_digest_is_order_sensitive():
    """Row order is part of the corpus identity — ``engine.ppl`` averages per-sample NLL over the
    list it was handed, and a digest blind to order would report two different probes as one."""
    a = {"input": "a", "output": "b"}
    b = {"input": "c", "output": "d"}
    assert base_ppl.probe_digest([a, b]) != base_ppl.probe_digest([b, a])


# --- 4. the instrument declares what it is -------------------------------------------------------


def test_base_ppl_is_registered_and_declares_its_gpu_need():
    """CPU-only unless DECLARED (the instrument contract's first obligation): this one loads a base
    model, so an undeclared accelerator need would put it in contention with the frontier."""
    row = next(i for i in registry.INSTRUMENT_REGISTRY if i.name == "base_ppl")
    assert row.accelerator is True
    assert row.writes == "outside-tree"
    assert row.role == "inspect"


def test_the_instrument_does_not_own_a_second_perplexity_implementation():
    """The one structural claim worth fencing: the measurement lives at the training leaf's
    fresh-base seam, not here. The instrument module must not spell the perplexity arithmetic —
    ``math.exp`` over per-sample NLL — under any name of its own."""
    source = Path(base_ppl.__file__).read_text(encoding="utf-8")
    for banned in ("math.exp", "labels[0,", "return_tensors", "apply_chat_template"):
        assert banned not in source, (
            f"{banned!r} appears in cmt/instruments/base_ppl.py — the perplexity arithmetic has "
            f"ONE home (cmt.engine.ppl), reached through cmt.stages.train.base_ppl_payload"
        )
    assert "base_ppl_payload" in source
