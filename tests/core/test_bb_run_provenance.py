"""Non-hashed run-provenance sidecar.

``tree.write_done`` — the single chokepoint every producer/stage routes completion through — also
drops a ``provenance.json`` recording WHAT CODE / ENVIRONMENT produced the node (git sha + dirty +
lib versions + utc timestamp + host). The sidecar MUST stay out of every content hash and cut, so a
node's address is byte-identical with vs without it. Both properties are asserted here.
"""
from __future__ import annotations

import json

from cmt import cost
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node


def _read_provenance(node_dir) -> dict:
    with open(node_dir / "provenance.json", "r", encoding="utf-8") as f:
        return json.load(f)


def test_write_done_also_writes_provenance(tmp_path):
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    assert not (node.path / "provenance.json").exists()
    tree.write_done(node.path, {"epochs": [1, 2, 3]})
    # The completeness signal still lands, and the sidecar lands beside it.
    assert tree.is_done(node.path)
    assert (node.path / "provenance.json").exists()


def test_provenance_is_well_formed(tmp_path):
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    tree.write_done(node.path, {"ok": True})
    prov = _read_provenance(node.path)

    # Every mandated key is present: the WHAT-MADE-THIS block plus the WHAT-DID-IT-COST block
    # (TRANSITION.md §4.9). Exact equality on purpose — an un-declared key drifting into a projected
    # sidecar is how a read side starts depending on something nobody decided to publish.
    # ``python_executable`` / ``conda_prefix`` joined the block for September's two-environment
    # workers (S1-september §2.7): a training environment holding unsloth and a main environment
    # holding vLLM both write nodes into one tree, and this stamp is the only record of which one
    # produced a given node. Declared here on purpose — that is what makes them published keys
    # rather than drift.
    assert set(prov) == {
        "git_sha", "git_dirty", "lib_versions", "utc_timestamp", "host",
        "python_executable", "conda_prefix",
    } | set(cost.COST_KEYS)

    # git_sha: a 40-hex commit or None (outside a checkout); git_dirty: a bool or None.
    assert prov["git_sha"] is None or (
        isinstance(prov["git_sha"], str) and len(prov["git_sha"]) == 40
    )
    assert prov["git_dirty"] is None or isinstance(prov["git_dirty"], bool)

    # lib_versions: a str->str map restricted to the tracked libraries; a missing lib is omitted,
    # never a null (importlib.metadata.version yields a version string or the lib is skipped).
    libs = prov["lib_versions"]
    assert isinstance(libs, dict)
    assert set(libs).issubset(set(tree._PROVENANCE_LIBS))
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in libs.items())

    # utc_timestamp: a non-empty ISO string; host: a non-empty string.
    assert isinstance(prov["utc_timestamp"], str) and prov["utc_timestamp"]
    assert isinstance(prov["host"], str) and prov["host"]

    # python_executable: the interpreter that built the node, always a non-empty path.
    # conda_prefix: the environment root, or None outside a conda environment.
    assert isinstance(prov["python_executable"], str) and prov["python_executable"]
    assert prov["conda_prefix"] is None or isinstance(prov["conda_prefix"], str)


def test_provenance_does_not_change_node_identity(tmp_path):
    """Self-relative proof the sidecar is NOT hashed: a node's content-addressed dir is byte-identical
    whether or not ``write_done`` (and thus ``provenance.json``) has run."""
    cfg = {"backend": "vllm", "seed": 0}

    # Node A: addressed, no completion → no provenance sidecar yet.
    a = Node.ensure(tmp_path / "a", "inference", "vllm-s0", cfg)
    assert not (a.path / "provenance.json").exists()

    # Node B: same config, but completed → provenance sidecar written.
    b = Node.ensure(tmp_path / "b", "inference", "vllm-s0", cfg)
    tree.write_done(b.path, {"done": True})
    assert (b.path / "provenance.json").exists()

    # The address (dir name = level+slug+hash) is identical: the sidecar never entered the hash.
    assert a.path.name == b.path.name


def test_provenance_is_not_in_the_done_summary(tmp_path):
    """The provenance stamp is a SEPARATE file, never folded into the done.json completion summary
    (so an analysis path reading done.json — e.g. the gen_len provenance — is unaffected)."""
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    tree.write_done(node.path, {"epochs": [1, 2, 3]})
    summary = tree.read_done(node.path)
    assert summary == {"epochs": [1, 2, 3]}
    assert "provenance" not in summary


# === cost instrumentation (TRANSITION.md §4.9) =================================================
#
# MECHANICS ONLY. Cost is empirical data (D15): it varies with hardware, contention and batch shape,
# so no test here asserts a wall time, a byte count or a GPU second. What is asserted is that the
# meter opens, that the keys are present and correctly typed, and — the load-bearing one — that an
# UNMEASURED node reports absent rather than zero.


def test_a_node_built_without_a_meter_reports_absent_cost_not_zero(tmp_path, monkeypatch):
    """``None`` and ``0.0`` must not be confused.

    The whole point of this record is a "which cell is eating the frontier" sort. A node produced by
    an in-process runner action (dataset / relabel / the done-marker writers) opens no leaf meter; if
    it reported ``0.0`` it would sort as the CHEAPEST thing in the tree, which is the one wrong
    answer. It reports ``None`` — unknown — and the read side null-fills it."""
    monkeypatch.setattr(cost, "_open", None)
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    tree.write_done(node.path, {"ok": True})
    prov = _read_provenance(node.path)
    for key in ("wall_seconds", "accelerator_seconds", "gpu_used", "peak_memory_bytes"):
        assert prov[key] is None, (key, prov[key])


def test_an_open_meter_yields_a_wall_time_of_the_declared_type(tmp_path, monkeypatch):
    """A metered node carries a non-negative float wall time. The VALUE is recorded, never asserted."""
    monkeypatch.setattr(cost, "_open", None)
    cost.start_leaf()
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    tree.write_done(node.path, {"ok": True})
    prov = _read_provenance(node.path)
    assert isinstance(prov["wall_seconds"], float) and prov["wall_seconds"] >= 0.0
    # gpu_used is a tri-state: True / False / None (unreadable). Never a truthy non-bool.
    assert prov["gpu_used"] in (True, False, None)


def test_the_accelerator_read_is_guarded_and_never_raises(monkeypatch):
    """Cost instrumentation must never be the reason a build fails.

    An unmeasured node is a missing row in a sort; a crashed node is a lost GPU-hour. Every torch
    touch is wrapped, so a torch that is absent, CUDA-less, or actively raising (a wedged driver —
    which the cluster does produce) degrades to ``None`` rather than killing the leaf."""
    import builtins

    real_import = builtins.__import__

    def _explode(name, *args, **kwargs):
        if name == "torch":
            raise RuntimeError("CUDA driver is wedged")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _explode)
    cost.start_leaf()
    reading = cost.sample()
    assert reading["gpu_used"] is None
    assert reading["peak_memory_bytes"] is None
    assert reading["accelerator_seconds"] is None  # unreadable, NOT "did not use one"


def test_slurm_job_id_is_recorded_when_present_and_absent_off_cluster(monkeypatch):
    """The handle the Turing-side ``sacct`` join needs. Recorded here; the scheduler round-trip is
    deliberately NOT made in-leaf (one per node, and the dev box has no SLURM at all)."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert cost.slurm_job_id() is None
    monkeypatch.setenv("SLURM_JOB_ID", "1234567")
    assert cost.slurm_job_id() == "1234567"
    monkeypatch.setenv("SLURM_JOB_ID", "")  # an empty var is absent, not a job named ""
    assert cost.slurm_job_id() is None


def test_cost_is_projected_only_and_never_enters_the_hash(tmp_path, monkeypatch):
    """The reason cost lives in ``provenance.json`` and not ``done.json``: a cost number must never
    be able to move an address. The node dir name is computed from ``config.json`` alone, so writing
    a cost block cannot change where the node lives."""
    monkeypatch.setattr(cost, "_open", None)
    a = Node.ensure(tmp_path, "training", "t", {"x": 1})
    cost.start_leaf()
    tree.write_done(a.path, {"ok": True})
    name_with_cost = a.path.name

    b = Node.ensure(tmp_path / "other", "training", "t", {"x": 1})
    monkeypatch.setattr(cost, "_open", None)
    tree.write_done(b.path, {"ok": True})
    assert b.path.name == name_with_cost


def test_the_shared_leaf_entry_point_opens_the_meter(tmp_path, monkeypatch):
    """``_chain.leaf_main`` is where the meter opens for every stage leaf but train.

    Asserted through the real entry point rather than by calling ``cost.start_leaf()`` directly,
    because the failure being fenced is "no leaf ever opens it" — in which case EVERY node in the
    tree records absent cost, the read side stays green (absent is a valid value), and the whole
    record is silently inert. That failure has no symptom until someone tries to sort."""
    from cmt.stages import _chain

    monkeypatch.setattr(cost, "_open", None)
    node = Node.ensure(tmp_path, "training", "t", {"x": 1})
    monkeypatch.setattr("sys.argv", ["prog", str(node.path)])

    def _body(node_dir):
        tree.write_done(node_dir, {"ok": True})

    assert _chain.leaf_main(_body, "usage") == 0
    assert isinstance(_read_provenance(node.path)["wall_seconds"], float)
