"""Interface tests for artifact_tree identity (Artifact tree / identity)."""
from __future__ import annotations

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node


def test_hash_excludes_output_only_fields(tmp_path):
    # The node name is addressed by config.json alone; writing outputs into the node
    # does not change its identity.
    n1 = Node.ensure(tmp_path, "inference", "vllm-s0", {"backend": "vllm", "seed": 0})
    (n1.path / "outputs.jsonl").write_text('{"x":1}\n')
    n2 = Node.ensure(tmp_path, "inference", "vllm-s0", {"backend": "vllm", "seed": 0})
    assert n1.path == n2.path  # same config → same content-addressed dir


def test_seed_is_a_key(tmp_path):
    a = Node.ensure(tmp_path, "inference", "vllm-s0", {"backend": "vllm", "seed": 0})
    b = Node.ensure(tmp_path, "inference", "vllm-s1", {"backend": "vllm", "seed": 1})
    assert a.path != b.path
    assert a.path.name.split("+")[-1] != b.path.name.split("+")[-1]


def test_hash_is_canonical_json_12hex():
    h = config.content_hash({"b": 1, "a": 2})
    assert h == config.content_hash({"a": 2, "b": 1})  # key order irrelevant
    assert len(h) == 12 and all(c in "0123456789abcdef" for c in h)


def test_collision_guard_fires_on_config_mismatch(tmp_path):
    node = Node.ensure(tmp_path, "function", "0001", {"truth_table": "0001"})
    (node.path / "config.json").write_text('{"truth_table": "1110"}')
    with pytest.raises(RuntimeError):
        Node.ensure(tmp_path, "function", "0001", {"truth_table": "0001"})


def test_done_marker_and_atomic_epoch(tmp_path):
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    assert not tree.is_done(node.path)
    tree.write_done(node.path, {"epochs": [1, 2, 3]})
    assert tree.is_done(node.path)
    assert tree.read_done(node.path)["epochs"] == [1, 2, 3]
    ep = tree.finalize_epoch_dir(node.path, 1, lambda d: (d / "w").write_text("a"))
    assert ep.name == "epoch-1" and (ep / "w").read_text() == "a"
    # an existing epoch dir is never replaced
    tree.finalize_epoch_dir(node.path, 1, lambda d: (d / "w").write_text("REPLACED"))
    assert (node.path / "epoch-1" / "w").read_text() == "a"


def test_claim_is_exclusive(tmp_path):
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    assert tree.claim(node.path) is True
    assert tree.claim(node.path) is False  # a fresh (live-heartbeat) lock blocks
    tree.release(node.path)
    assert tree.claim(node.path) is True


def test_stale_lock_is_reaped_and_reclaimed(tmp_path):
    # A crashed worker's lock (no fresh heartbeat) is reclaimed; a live one is not.
    import json
    import time

    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    assert tree.claim(node.path) is True
    claim_path = node.path / ".lock" / "claim.json"
    data = json.loads(claim_path.read_text())
    data["heartbeat"] = time.time() - (tree.STALE_AFTER + 100)  # owner went away
    claim_path.write_text(json.dumps(data))
    assert tree.claim(node.path) is True  # stale → reaped → reclaimed


def test_a_payload_less_lock_is_a_claim_in_flight_not_a_corpse(tmp_path):
    """The claim-race TOCTOU (TRANSITION.md §4.5).

    ``claim`` takes the lock by ``mkdir`` and writes ``claim.json`` a moment later, so between those
    two steps the lock is real but payload-less. Grading payload-less as STALE made that window a
    STEAL window: a contending worker reaped a live in-flight claim, re-``mkdir``ed, and TWO workers
    then built the same node — each overwriting the other's outputs under one address.

    A payload-less lock is now graded on the lock dir's own birth mtime, so the in-flight case is
    protected WITHOUT giving up the crashed-between-the-two-steps recovery the heartbeat design
    exists for. Both directions are asserted here, because a fix that only protected the young lock
    would silently make a genuinely-dead half-written lock unreclaimable forever."""
    import os
    import time

    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    lock = node.path / ".lock"

    # Freshly born, no payload yet = another worker is mid-claim. Back off; do NOT reap.
    lock.mkdir()
    assert tree.claim(node.path) is False
    assert lock.exists(), "the in-flight claim must survive a contending claimant"

    # The same lock, aged past STALE_AFTER = the writer died between mkdir and the payload write.
    # Reapable, or a crash in that window would wedge the node permanently.
    old = time.time() - (tree.STALE_AFTER + 100)
    os.utime(lock, (old, old))
    assert tree.claim(node.path) is True


def test_a_failed_payload_write_yields_no_claim_and_no_orphan_lock(tmp_path, monkeypatch):
    """A worker that cannot RECORD its claim does not HOLD one (TRANSITION.md §4.5).

    The payload write had no ``except``: on a full or flaky filesystem — the ordinary cluster
    failure — the exception propagated with ``.lock/`` already on disk and no claim inside. The
    caller saw an error, but the lock stayed, blocking every other worker for a full ``STALE_AFTER``
    before anyone could reap it. Now the lock is released and False returned: False is the safe
    direction, because the frontier just re-scans."""
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})

    def _boom(path, payload):
        raise OSError("no space left on device")

    monkeypatch.setattr(tree, "atomic_write_json", _boom)
    assert tree.claim(node.path) is False
    assert not (node.path / ".lock").exists(), "a claim that failed to record must leave no lock"

    monkeypatch.undo()
    assert tree.claim(node.path) is True  # and the node is immediately claimable again


def test_claim_with_heartbeat_holds_then_releases(tmp_path):
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    with tree.claim_with_heartbeat(node.path) as owned:
        assert owned is True
        assert (node.path / ".lock").exists()
        assert tree.claim(node.path) is False  # a live heartbeat blocks other claimants
    assert not (node.path / ".lock").exists()  # released on block exit


def test_payload_subdir_maps_tuning_to_weight_dir():
    # The tuning registry owns the method → payload-subdir map. An adapter method
    # writes under ``lora/``; full fine-tuning under ``full/``. An unknown method fails loud (no
    # silent default to ``full/``) so a typo can never address the wrong payload dir.
    import pytest

    from cmt import tuning

    assert tuning.payload_subdir("lora") == "lora"
    assert tuning.payload_subdir("qlora") == "lora"  # QLoRA is an adapter method
    assert tuning.payload_subdir("full") == "full"
    with pytest.raises(ValueError, match="unknown tuning method"):
        tuning.payload_subdir("anything-else")


def test_leaf_main_runs_node_fn_on_one_arg(monkeypatch, tmp_path):
    from cmt.stages import _chain

    called: list = []
    monkeypatch.setattr("sys.argv", ["prog", str(tmp_path)])
    rc = _chain.leaf_main(lambda p: called.append(p), "usage: x")
    assert rc == 0 and called == [tmp_path.resolve()]


def test_leaf_main_rejects_wrong_argc(monkeypatch, capsys):
    from cmt.stages import _chain

    monkeypatch.setattr("sys.argv", ["prog"])  # zero positional args
    rc = _chain.leaf_main(lambda p: None, "usage: please-pass-one-dir")
    assert rc == 2
    assert "please-pass-one-dir" in capsys.readouterr().err


def test_the_oom_predicate_spans_both_spellings_of_an_out_of_memory_death():
    """``MemoryError`` is the primary key — ``torch.OutOfMemoryError`` subclasses it (torch >= 2.5)
    — and the type-NAME fallback covers a torch old enough that its OOM still derives from
    ``RuntimeError``. Matched by NAME because ``_chain`` is imported by every leaf including the
    CPU-only ones, so importing torch here would put a GPU dependency on the dataset/prepare path
    (§9.8)."""
    from cmt.stages import _chain

    class OutOfMemoryError(RuntimeError):        # the pre-2.5 torch shape
        pass

    class CudaOom(MemoryError):                  # the >= 2.5 shape
        pass

    assert _chain.is_out_of_memory(MemoryError("host allocator"))
    assert _chain.is_out_of_memory(CudaOom("CUDA out of memory"))
    assert _chain.is_out_of_memory(OutOfMemoryError("total capacity of 44.39 GiB"))
    assert not _chain.is_out_of_memory(RuntimeError("HTTP 429"))
    assert not _chain.is_out_of_memory(FileNotFoundError("no adapter"))


def test_leaf_main_translates_an_oom_to_the_sentinel_and_re_raises_everything_else(
    monkeypatch, tmp_path, capsys
):
    """The leaf half of the OOM contract. An OOM becomes ``OOM_EXIT_CODE`` so the runner can skip
    waits that provably cannot help; it is still a FAILURE (the node is watermarked and escalated).
    Every other exception must still propagate untouched — a leaf that swallowed a real bug into an
    exit code would convert a crash into a silent hardware escalation, which is the one way this
    mechanism could hide a defect instead of routing around one."""
    from cmt.stages import _chain

    monkeypatch.setattr("sys.argv", ["prog", str(tmp_path)])

    def _oom(_p):
        raise MemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    assert _chain.leaf_main(_oom, "usage: x") == _chain.OOM_EXIT_CODE
    assert "OUT OF MEMORY" in capsys.readouterr().err
    assert _chain.OOM_EXIT_CODE != _chain.DEFER_EXIT_CODE   # two distinct sentinels, never aliased

    def _bug(_p):
        raise KeyError("a real defect, not a resource limit")

    with pytest.raises(KeyError):
        _chain.leaf_main(_bug, "usage: x")
