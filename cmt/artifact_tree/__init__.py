"""Content-addressed artifact tree: naming, configs, completion, locking.

A node's directory is ``level+params+hash`` where the hash is the 12-hex sha256 of
the level's own canonical-JSON ``config.json``. Identity is the whole
parent chain (the path). ``done.json`` is the single completeness signal, written
last and atomically; ``.lock/`` is the per-node claim. Group directories (no ``+``)
carry no config. The staleness reaper, prune state, and `needs_weights` recovery
are deferred to E3.
"""
from cmt.artifact_tree.tree import (
    Node,
    atomic_write_json,
    claim,
    claim_with_heartbeat,
    finalize_epoch_dir,
    is_done,
    read_config,
    read_done,
    refresh_heartbeat,
    release,
    write_done,
)

__all__ = [
    "Node",
    "atomic_write_json",
    "claim",
    "claim_with_heartbeat",
    "finalize_epoch_dir",
    "is_done",
    "read_config",
    "read_done",
    "refresh_heartbeat",
    "release",
    "write_done",
]
