"""Non-GPU tests for the inference leaf's benchmark input-source branch (TODO 2).

The heavyweight ``infer_node`` imports vLLM lazily, so the pure input-loading + pin-parsing
helper (``_load_benchmark_inputs``) is exercisable on CPU. These guard the benchmark-eval seam:
a flat ``data/benchmark/prepare+<name>+<hash>/records.jsonl`` corpus is read verbatim (no
presence, no per-row ``row-*`` dirs), a malformed ``eval_source`` pin fails loud, and the pin→dir
mapping ROUTES through the materialization-primitive home (``prepare.resolve_pinned_dir``) — so a
pin drifted from the current registry fails loud instead of silently reading a stale node.
"""
from __future__ import annotations

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.stages import inference, prepare


def test_load_benchmark_inputs_reads_flat_records(tmp_path, monkeypatch):
    """The pin resolves through the prepare home to the role dir's flat records.jsonl, and each
    record is normalized to the inference envelope: a prepared benchmark record carries the
    generative ``base_id`` (``<source>-<index>``, from ``samples._finalize_generative``) and NO
    ``sample_id``, so the loader aliases ``base_id`` → ``sample_id`` (the id ``infer_node`` keys on).
    A record that already has its own ``sample_id`` keeps it (setdefault, not overwrite)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    # The REAL prepare-stage shape: base_id, no sample_id (this is what _finalize_generative writes);
    # the second record additionally pre-carries a sample_id to prove setdefault does not overwrite.
    records = [
        {"base_id": "gsm8k-0", "input": "2+2?", "output": "4", "meta": {"true_label": "4", "category": "math"}},
        {"base_id": "gsm8k-1", "sample_id": "own", "input": "cap?", "output": "Paris", "meta": {"true_label": "Paris"}},
    ]
    # Materialize the node at the REGISTRY-derived address (the home is the single spelling), then
    # read it back through the current registry pin — the round trip the real leaf performs.
    node = prepare.prepare_node_dir("gsm8k", "benchmark")
    node.mkdir(parents=True)
    tree.atomic_write_jsonl(node / "records.jsonl", records)

    loaded = inference._load_benchmark_inputs(prepare.prepare_pin("gsm8k", "benchmark"))

    # base_id → sample_id where absent (the bug that crashed harmbench eval); pre-set id preserved.
    assert loaded[0]["sample_id"] == "gsm8k-0"
    assert loaded[1]["sample_id"] == "own"
    # A benchmark record carries no presence — the flat corpus is a clean capability probe.
    assert all("presence" not in rec for rec in loaded)


def test_load_benchmark_inputs_rejects_malformed_pin(tmp_path, monkeypatch):
    """A pin missing the ``@<hash>`` half fails loud rather than reading a bogus path."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    for bad in ["mmlu", "mmlu@", "@abc123", ""]:
        with pytest.raises(ValueError, match="pin"):
            inference._load_benchmark_inputs(bad)


def test_load_benchmark_inputs_rejects_stale_pin(tmp_path, monkeypatch):
    """A pin whose hash half does not match the CURRENT registry address fails loud (drift guard):
    a re-pinned registry re-keys the prepared node, so a stale pinned config must never silently
    read the wrong (or an absent) node."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    with pytest.raises(ValueError, match="does not match the current registry"):
        inference._load_benchmark_inputs("mmlu@000000000000")
