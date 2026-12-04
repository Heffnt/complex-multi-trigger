"""Artifact-tree mechanics: node naming, atomic writes, completion, claiming.

All randomness-free; safe to import from orchestration. The functions
here are the *only* place directory names, ``config.json``, ``done.json``, and
``.lock/`` are produced, so the identity rules live in one module.

**Why the params zone is a human-readable slug and nothing more** (the intent, migrated here from
the dissolved design stratum — TRANSITION.md §3.1). A directory name has to be readable by a human
scanning a tree and unambiguous to a machine resolving identity, and those two jobs pull in
opposite directions. Splitting the name into a level token, a lossy slug, and a hash resolves it:
identity rests on the hash alone, so the slug may be lossy, lowercased, and stripped without
consequence — and because it is derived from the very config that is hashed, it cannot drift away
from the identity it decorates. An artifact's FULL identity is the chain of its parents' configs,
which is to say its path; the per-level hash is only one link.

**Why a truncated hash is safe.** Truncation trades a vanishing collision probability for a
readable name, and the trade is only acceptable because a collision is DETECTED rather than
tolerated: the stored config is compared on claim, and a mismatch stops the build. The alternative —
a full hash — would make every path unreadable to buy protection against something already caught.

**Why one readiness rule, with no exception.** A node is buildable exactly when its parent
directory carries its completion marker. Epochs are included in that rule rather than exempted from
it, which is what lets a per-epoch evaluation start mid-training while later epochs are still
being produced, possibly by another worker. Readiness never keys on the mere existence of a
directory, because a consumer may create a parent directory as a side effect of materializing its
own child — keying on existence would race against exactly the pattern the tree encourages.

**Why the completion marker is always written last.** Because it is written after the payload it
certifies, its presence implies the payload is present, at every level, with no per-level
exception. That single ordering rule is what removes the entire class of "half-written but readable
as complete", and it is why there is one done-rule rather than duplicated done/resume logic per
stage. Everything is written to a temporary name and renamed into place, so a crash leaves either a
complete output or nothing at all — and a node with nothing is simply redone.

**Why liveness is a heartbeat rather than a process check.** A claim held by a long build must not
be stolen, and a claim left by a killed process must not block forever. Consulting the operating
system for the holder's liveness solves neither portably: the holder is often on a different
machine. A heartbeat rewritten by the claim owner solves both with one mechanism and works
identically on a cluster and a laptop. Reaping is race-safe because the atomic directory creation —
not the removal — arbitrates the winner, so two workers may both judge a claim stale and only one
will proceed.

**Why the run-provenance sidecar is projected, never hashed.** Identity is a content hash of the
config chain and of nothing else (P-d), which has an unavoidable consequence: a behaviour-only code
change that touches no hashed field lands on the same directory, and the stale artifact is reused
in silence. The sidecar exists to make that recoverable after the fact — a reader can tell which
code produced a node and prune by revision. It is deliberately outside every hash and every
grouping cut, so recording it re-addresses nothing and forks nothing; it documents the contract
that a hashed field demands a rebuild while a projected column is re-derived by re-reading.
"""
from __future__ import annotations

import datetime
import json
import math
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cmt import config, cost
from cmt.config_levels import hash_payload

# The libraries whose installed version is worth stamping into the run-provenance sidecar: the
# behavior-relevant model/data stack. Any not installed in the current environment is simply skipped
# (a CPU-only orchestration host has no torch), so the sidecar never fails on a missing dependency.
# ``unsloth`` / ``trl`` / ``peft`` are the TRAINING environment's behaviour-relevant stack and
# ``vllm`` the MAIN environment's; September runs those two environments on one worker (S1-september
# §2.7), so which of them produced a node is only recoverable from this stamp. Absent libraries are
# skipped, so a node built under either environment records exactly the stack it had.
# ``wandb`` joins the stamp for September: it is an optional ``tracking`` extra, so which nodes
# were built by a worker that could stream is otherwise unrecoverable, and a run whose curve is
# missing needs to be distinguishable from one whose curve was never streamed.
_PROVENANCE_LIBS: tuple[str, ...] = (
    "torch", "transformers", "polars", "numpy", "scipy", "unsloth", "trl", "peft", "vllm",
    "wandb",
)

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


def _slug_token(value: Any) -> str:
    """One params-zone token: lowercased, separator characters stripped."""
    return _SLUG_STRIP.sub("", str(value).lower())


def build_slug(parts: list[Any]) -> str:
    """Join params-zone tokens with ``-`` (the item separator within the zone)."""
    tokens = [_slug_token(p) for p in parts]
    return "-".join(t for t in tokens if t)


#: The ``cmt.config`` data ROLE the raw blobs live under. Named once here so the writer's path join
#: and the reader's position test cannot drift apart.
RAW_ROLE = "raw"


def raw_blob_name(dataset_name: str, raw_pin: str) -> str:
    """The directory NAME of a raw blob — the zone rule, factored out of the path join.

    Both halves of the home read it: :func:`raw_node_dir` joins it under the role dir, and
    :func:`is_raw_node_dir` rebuilds it to recognize one. A reader that needs the name must NOT go
    through the path join, because that resolves the configured output root and a read-side walk of
    an arbitrary tree has no business requiring one."""
    return f"{dataset_name}+{raw_pin}"


def raw_node_dir(dataset_name: str, raw_pin: str) -> Path:
    """The ``data/raw/<dataset>+<raw-content-hash>`` blob dir (todo Part B).

    A content-addressed data BLOB (its dir name embeds the sha256 of the raw bytes, == the registry
    ``raw_pin``), NOT a config-hashed Level — so the name carries the FULL 64-hex pin, the same value
    the prepare stage verifies the on-disk bytes against. Pre-provisioned; the prepare leaf reads it
    read-only and never creates it. Homed here (below both the datagen writer and the stages reader)
    so neither reaches across a layer boundary for the raw-blob layout."""
    return config.data_role_dir(RAW_ROLE) / raw_blob_name(dataset_name, raw_pin)


#: A raw content pin: the FULL sha256 of the raw bytes, as :func:`raw_node_dir` embeds it — 64 hex,
#: not the 12 a node name carries. The width IS the difference between a blob and a Level.
_RAW_PIN_RE = re.compile(r"^[0-9a-f]{64}$")


def is_raw_node_dir(path: Path) -> bool:
    """Whether ``path`` IS one of the content-addressed raw blob dirs :func:`raw_node_dir` mints.

    **The reader's half of the same home, and it exists because a reader without one guesses.** A
    walker of the artifact tree meets these directories and must answer "what is this": the 64-hex
    zone means the name does not parse as a node name, and there is no ``config.json``, so it is not
    an unaddressable node either. A read-side instrument that answered with its own regex classified
    all 36 production blobs as *an address something once resolved and nothing can now* — a per-node
    defect on healthy, load-bearing, pre-provisioned data, in the report that gates a single-copy
    move decision, one step from the standing "never delete a raw node" rule.

    Answered by REBUILDING the name and the position through this module's own layout rules, so a
    change to the blob layout moves this predicate with it: the name must be exactly what
    :func:`raw_blob_name` produces for the ``(dataset, pin)`` split out of it, and the parent chain
    must be the ``data/raw`` role shape :func:`raw_node_dir` mints into. **Position is half the
    test, and the position is TWO rungs** — the parent named :data:`RAW_ROLE` *and* the grandparent
    named ``config.DATA_DIRNAME``. Testing the parent's name alone let ANY directory named ``raw``
    anywhere in the tree bless its ``<name>+<64hex>`` children as healthy pre-provisioned data — the
    false-BLESS inverse of the false-defect this predicate was built to end, in the report that
    gates a single-copy move. A ``sst2+<64hex>`` directory anywhere else stays the finding it is.
    It answers about a path, never about the configured output root: a read-side walk is pointed
    at whatever tree the operator names, and a predicate that needed ``CMT_OUTPUT`` would crash the
    census on a fixture."""
    dataset_name, sep, raw_pin = path.name.rpartition("+")
    if not sep or not dataset_name or not _RAW_PIN_RE.match(raw_pin):
        return False
    if path.name != raw_blob_name(dataset_name, raw_pin):
        return False
    parent = path.parent
    return parent.name == RAW_ROLE and parent.parent.name == config.DATA_DIRNAME


def node_name(level: str, slug: str, level_config: Any) -> str:
    """``level+params+hash`` for an identity-bearing level.

    The level and hash zones are authoritative; the params slug is human-readable
    only. The hash is over the level's own canonical-JSON config — **after the per-level
    canonical-default elision** (:func:`config_levels.hash_payload`), the single point a
    default-valued field is dropped from the hashed pre-image so a config that carries it
    addresses byte-identically to a legacy config that omitted it (today: a ``dataset``'s
    ``derivation: "build"``). The elision touches ONLY the address — ``Node.ensure``
    stores the full, un-elided ``level_config`` in ``config.json``.
    """
    h = config.content_hash(hash_payload(level, level_config))
    return f"{level}+{slug}+{h}" if slug else f"{level}+{h}"


# --- the payload digest: a DETECTOR, never a gate (TRANSITION.md §4.1) ---------------------------
#
# The ``done.json`` key carrying the sha256 of a node's produced payload — ordered ``samples.jsonl``
# records for a dataset node, ``outputs.jsonl`` for an inference node.
#
# **It adds no input to any hash.** The address is the config chain alone, so an irrelevant code
# change can never break dedup — that direction of failure is precisely what a content-addressed
# tree must never acquire, and it is why this is not simply folded into the node name. Nothing reads
# it during scheduling and it can never trigger a rebuild.
#
# It becomes useful exactly where something is DELIBERATELY recomputed: the migration's equivalence
# proof, a slow-cadence verification pass over regenerable artifacts (datasets are CPU-only and
# deterministic), and comparing two trees. Weights cannot participate — GPU training is not
# bit-reproducible — which is why this covers payload records and not model files. When it fires, a
# human decides whether the change was a legitimate bug fix (a sanctioned identity change) or a
# regression; the digest never decides that itself.
PAYLOAD_DIGEST_KEY = "payload_digest"


def payload_digest(paths: list[Path]) -> str:
    """The sha256 over ``paths``' bytes, in the given order, each length-prefixed by its own size.

    ORDER IS PART OF THE DIGEST: a dataset's payload is its per-row files read in the deterministic
    ``row_dirs`` order, and two trees that produced the same records under different row keys are not
    the same payload. The per-file length prefix is what stops a record migrating across a file
    boundary from digesting identically (plain concatenation would).

    A missing path is a hard error, not a skipped entry: this is called from the completion path,
    after the payload is written, so an absent file means the producer did not write what it claims."""
    import hashlib

    h = hashlib.sha256()
    for path in paths:
        data = path.read_bytes()
        h.update(f"{len(data)}\n".encode("utf-8"))
        h.update(data)
    return h.hexdigest()


@dataclass(frozen=True)
class Node:
    """An identity-bearing artifact directory plus the config that addresses it."""

    path: Path
    level: str
    level_config: dict[str, Any]

    @classmethod
    def ensure(
        cls, parent: Path, level: str, slug: str, level_config: dict[str, Any]
    ) -> "Node":
        """Materialize the node directory and its ``config.json`` (idempotent).

        On a pre-existing node we compare the stored ``config.json`` to the one we
        would write and **fail loudly on any mismatch** — that is a truncated-hash
        collision, not a benign re-run.
        """
        path = parent / node_name(level, slug, level_config)
        path.mkdir(parents=True, exist_ok=True)
        config_path = path / "config.json"
        if config_path.exists():
            stored = read_config(path)
            # Compare the HASH PAYLOADS, not the raw stored configs: a default-elided field (a
            # ``dataset``'s ``derivation: "build"``) is dropped from the address, so a
            # LEGACY on-disk config (written before the field existed, no ``derivation`` key) and a
            # NEW request (``derivation: "build"`` materialized) address the SAME dir and must NOT trip
            # the truncated-hash collision guard — they are the identical node under the elision. A
            # genuine collision (two configs with different hash pre-images at one truncated hash) still
            # fails loud. The elision keeps the address stable; the guard checks address-equivalence.
            if config.canonical_json(hash_payload(level, stored)) != config.canonical_json(
                hash_payload(level, level_config)
            ):
                raise RuntimeError(
                    f"hash collision at {path}: stored config.json differs from the "
                    f"config that addresses this path. Stored={stored!r} "
                    f"requested={level_config!r}"
                )
        else:
            atomic_write_json(config_path, level_config)
        return cls(path=path, level=level, level_config=level_config)


def read_config(node_dir: Path) -> dict[str, Any]:
    with open(node_dir / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def is_done(node_dir: Path) -> bool:
    """The single completeness signal: ``done.json`` present ⟺ complete."""
    return (node_dir / "done.json").exists()


def _git_dirty() -> bool | None:
    """Whether the repo working tree has uncommitted changes — INFORMATIONAL only, never a gate.

    ``git status --porcelain`` emits one line per changed/untracked path; a non-empty output means
    the tree is dirty. Returns ``None`` outside a git checkout / on any git error (mirrors
    :func:`config.git_sha`'s None-on-failure contract). Recorded in the provenance sidecar for
    post-hoc audit only (CLAUDE.md no-dirty-tree rule is advisory here — this never blocks a write)."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=config.REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() != ""


def _lib_versions() -> dict[str, str]:
    """The installed version of each behavior-relevant library in ``_PROVENANCE_LIBS``.

    Uses ``importlib.metadata.version`` (distribution metadata — no import of the heavy package, so
    this is safe on a torch-free orchestration host). A library not installed is simply omitted, so
    the sidecar records exactly what the producing environment had, without failing on an absence."""
    from importlib import metadata

    out: dict[str, str] = {}
    for name in _PROVENANCE_LIBS:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def _run_identity() -> dict[str, Any]:
    """WHO ran, WHERE, and WHEN — ``host`` / ``slurm_job_id`` / ``utc_timestamp``.

    Factored out of :func:`_provenance_payload` because the FAILURE sidecar
    (:func:`record_failure`) needs exactly the same three facts about an attempt that did NOT
    complete, and two hand-written spellings of "which run was this" would drift the moment either
    side gained a field (D2). The provenance payload is unchanged by the factoring: ``slurm_job_id``
    was already in it via :data:`cmt.cost.COST_KEYS`, and ``cost.sample()`` still lands last and
    wins, so this adds no key to ``provenance.json`` and moves no value.

    ``python_executable`` and ``conda_prefix`` record WHICH INTERPRETER built the node. September
    runs two mutually-exclusive python environments on one worker — a training environment holding
    unsloth and a main environment holding vLLM (S1-september §2.7) — so without this stamp a node
    gives no way to tell which of them produced it. They belong HERE, in the sidecar, and never in a
    content hash: a hashed interpreter path would re-key every node per machine, so the same run on
    two hosts would address two different nodes.

    Neither sidecar is a content-hash input, so nothing here can re-address a node."""
    return {
        "host": socket.gethostname(),
        "slurm_job_id": cost.slurm_job_id(),
        "utc_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
    }


def _provenance_payload() -> dict[str, Any]:
    """The run-provenance stamp: WHAT CODE / ENVIRONMENT produced this node, and WHAT IT COST.

    ``git_sha`` (reused from :func:`config.git_sha`) + informational ``git_dirty`` + the installed
    versions of the model/data stack + a UTC timestamp + host, plus the :data:`cmt.cost.COST_KEYS`
    block (wall seconds, accelerator seconds, a did-it-touch-a-GPU flag, peak accelerator memory, the
    SLURM job id). This sidecar is deliberately kept out of every content hash and every analysis
    cut, so it re-keys no artifact and stays golden-stable — it is additive metadata answering "what
    made this and what did it cost", not identity. That is precisely why cost belongs HERE and not in
    ``done.json``: a cost number must never be able to move an address.

    The cost block is SAMPLED, not bracketed — a leaf writes its own ``done.json`` from inside its
    body, so an exit-time measurement would publish nothing in time. A node produced without an open
    meter (the in-process runner actions) reports every cost key as ``None``: absent, never zero."""
    payload: dict[str, Any] = {
        "git_sha": config.git_sha(),
        "git_dirty": _git_dirty(),
        "lib_versions": _lib_versions(),
        **_run_identity(),
    }
    payload.update(cost.sample())
    return payload


def write_provenance(node_dir: Path) -> None:
    """Write the NON-HASHED ``provenance.json`` run-stamp beside ``done.json`` (see :func:`write_done`).

    Called from :func:`write_done` — the single chokepoint every producer/stage routes completion
    through — so one write covers every level. The sidecar NEVER enters any content hash or analysis
    cut (:mod:`cmt.analysis.identity` cuts range only over the DOTTED raw columns, which are derived
    from ``config.json`` alone), so it is byte-invisible to the expand-golden and re-keys nothing.
    The read side reads it through :func:`read_provenance`, never by opening the file inline."""
    atomic_write_json(node_dir / "provenance.json", _provenance_payload())


def read_provenance(node_dir: Path) -> dict[str, Any]:
    """The node's ``provenance.json``, or ``{}`` when absent/unreadable — the ONE read of the sidecar.

    Fail-SAFE rather than fail-loud, unlike :func:`read_config` / :func:`read_done`, and the asymmetry
    is deliberate: the tree is append-only, so it permanently contains nodes built before this sidecar
    (or before any given field in it) existed. ~700 GB of already-built nodes carry no cost block and
    never will — there is no backfill. A missing provenance is therefore the NORMAL case for a legacy
    node, not a corruption signal, and the read side null-fills it into the cost columns."""
    try:
        with open(node_dir / "provenance.json", "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


# --- the per-node FAILURE sidecar (ledger `worker-give-up-bound-unreachable`) ---------------------
#
# WHY A SECOND SIDECAR RATHER THAN A FIELD IN ``provenance.json``. Two independent reasons, either
# alone decisive:
#
# 1. :func:`write_provenance` is a FULL OVERWRITE driven from :func:`write_done`. A failure history
#    living in that file would be erased by the very success it is the explanation for — and the
#    success is exactly when a reader most wants to know "how many cards did this node burn before
#    one was big enough".
# 2. :func:`read_provenance` fail-SAFEs to ``{}``, deliberately, because ~700 GB of legacy nodes
#    predate it. So ``{}`` cannot distinguish "built before this field existed" from "zero failures",
#    and a build-eligibility rule keyed on that ambiguity would read every legacy node as clean —
#    which happens to be right, and would be right by accident. A SEPARATE file makes absence mean
#    exactly one thing: nothing has ever failed here that recorded it.
#
# Like ``provenance.json`` this file is INVISIBLE to identity: it enters no content hash, no node
# name, no analysis cut, and no census/migration traversal (both walk DIRECTORIES only and probe
# ``config.json`` / ``done.json`` by name — verified 2026-08-15, see the ledger row). Recording a
# failure therefore re-addresses nothing and forks nothing.
#: The per-node failure sidecar's file NAME, spelled once (writer + reader + any forensic reader).
FAILURES_SIDECAR = "failures.json"

#: The DECIDED value the eligibility rule reads: the largest accelerator memory (BYTES) any recorded
#: attempt failed on. Named once here so the writer's key and the reader's key cannot drift.
FAILURE_WATERMARK_KEY = "max_failed_accelerator_memory_bytes"

#: The full attempt list — the DIAGNOSTIC half. The watermark alone is enough to decide the next
#: build, so the list is not load-bearing; it is here because the 2026-08-08 incident (one node, 396
#: of 726 blacklist events, 98 jobs, 22 distinct hosts, 16 GPUs parked ~11 h) was diagnosed ONLY by
#: scraping 747 worker logs after the fact. Had each node carried its own attempt list, the "every
#: recovery moved 48G → 96G" signature would have been one directory read, months earlier.
FAILURE_ATTEMPTS_KEY = "attempts"

# --- failure CLASSIFICATION: a hardware fact and a code fact are not the same fact ----------------
#
# THE BUG THIS CLOSES (measured 2026-09-05, ruled by Tom 2026-09-06). The rule above recorded EVERY
# failure as an accelerator-memory watermark, on the 2026-08-09 reasoning that "a non-OOM-LOOKING
# error is not evidence of a non-OOM cause". That reasoning is sound about SPELLINGS and wrong about
# CLASSES, and the difference cost a whole column: 31 Qwen3.5 training nodes died on a deterministic
# ``RuntimeError`` from ``cmt.stages.train.assert_text_only`` (the loader resolved the composite
# multimodal wrapper) — a failure that reproduces identically on every card ever built. Each one
# watermarked a 94.97 GiB RTX6000B. Every RTX6000B on Turing is 94.97 GiB, and the rule is STRICTLY
# greater, so no card in the partition was ever eligible again. The nodes were parked permanently,
# they never surfaced as failures anywhere, and ``drain_summary`` read the column as GPU starvation.
#
# THE REPAIR, AND WHY IT DOES NOT REINSTATE THE 2026-08-08 INCIDENT. Classification is now POSITIVE
# for memory rather than negative for everything else: an attempt raises the watermark only when
# something actually says "memory" (the leaf's own OOM sentinel exit, an OS/scheduler OOM-kill
# signal, a ``MemoryError``/``OutOfMemoryError``, or an allocator message). Everything else is a
# CODE failure — recorded with its exception class, the first line of its message, the ``git_sha``
# it failed under, and an attempt count. A code failure is NOT unbounded-retried: it is re-attempted
# at most :data:`CODE_FAILURE_ATTEMPT_LIMIT` times UNDER ONE ``git_sha`` and then declared
# ``FAILED-CODE``, which the drain summary prints as a FAILURE rather than as a node awaiting a
# larger GPU. So an OOM whose spelling nobody anticipated still terminates — it simply terminates
# LOUDLY and in the right category, instead of silently consuming the fleet's largest card tier.
#
# THE REMEDY FOR A CODE FAILURE IS A CODE FIX, so eligibility returns on a ``git_sha`` change: the
# recorded sha is the code the node failed under, and a checkout at a different sha has not been
# tried. That is the ONE thing the memory rule could never express, and it is why a stale watermark
# had to be a permanent sentence. (Tom's ``re-run-after-a-code-fix-takes-a-new-seed`` preference is
# unchanged and orthogonal: it is about minting a FRESH ADDRESS for a clean post-fix datapoint. This
# is about not letting a stale watermark block the retry of the address that already exists.)

#: The attempt's CLASS. Absent from a sidecar written before 2026-09-06 — which is exactly how the
#: legacy reader (:func:`_classified`) recognizes a file it must classify on read.
FAILURE_KIND_KEY = "kind"
#: A HARDWARE fact: this card was too small. Raises the watermark; only a strictly larger card retries.
FAILURE_KIND_MEMORY = "memory"
#: A CODE fact: this build fails the same way on every card. Raises NO watermark.
FAILURE_KIND_CODE = "code"

#: The decided CODE-failure block — ``{exception, message, git_sha, attempts}``. The code-side
#: sibling of :data:`FAILURE_WATERMARK_KEY`: the watermark decides which CARD may retry, this
#: decides which CHECKOUT may.
FAILURE_CODE_KEY = "code_failure"

#: Set by :func:`_classified` when it reclassified a legacy watermark on read, and persisted by the
#: next :func:`record_failure`, so a node's own sidecar records that its classification was inferred
#: rather than observed — provenance for a decision that changed the node's eligibility.
FAILURE_RECLASSIFIED_KEY = "reclassified_from_legacy"

#: How many code failures under ONE ``git_sha`` before the node is ``FAILED-CODE``. Matched to the
#: runner's in-pass ``_STAGE_ATTEMPTS`` (3) on purpose: three attempts is already the tree's answer
#: to "how many times is a repeat worth paying for", and a second, different number would be a
#: second policy nobody could name.
CODE_FAILURE_ATTEMPT_LIMIT = 3

#: Process exit statuses that mean MEMORY killed the process. ``96`` is the stage leaf's own OOM
#: sentinel (``cmt.stages._chain.OOM_EXIT_CODE``); ``137`` and ``-9`` are the two carriages of a
#: SIGKILL from the OS OOM-killer or from Slurm's cgroup limit (a shell reports ``128 + 9``, and
#: :mod:`subprocess` reports the negative signal).
#:
#: WHY THE SENTINEL IS RE-SPELLED HERE RATHER THAN IMPORTED (D2's fallback, deliberately taken). The
#: sidecar is ``core`` and ``OOM_EXIT_CODE`` is homed in ``stages``; the ``core -> stages`` DAG edge
#: exists but is CONFINED to ``cmt/sample_poisoning/{build,samples}.py`` (``tests/guards/dag.py``),
#: so importing it here would widen a deliberately narrow edge to buy one integer. Structural
#: enforcement being unavailable, the fallback rung is an invariant test:
#: ``tests/core/test_bb_failure_sidecar.py::test_the_memory_kill_exit_codes_carry_the_leafs_own_oom_sentinel``
#: imports both and asserts they agree, so the two cannot drift silently.
MEMORY_KILL_EXIT_CODES: frozenset[int] = frozenset({96, 137, -9})

#: Message substrings that POSITIVELY say "memory", for a failure that never crossed a subprocess
#: boundary (the in-process ``dataset`` / ``relabel`` / marker actions) and so has no exit status.
#: Matched case-insensitively.
MEMORY_FAILURE_SIGNATURES: tuple[str, ...] = (
    "cuda out of memory",
    "out of memory",
    "outofmemoryerror",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "unable to allocate",
)

#: Message substrings that POSITIVELY say "code" — a failure that reproduces on every card. Matched
#: case-insensitively, and consulted BEFORE the memory signatures so a code failure whose text
#: happens to mention memory is still code.
#:
#: The four seeded entries are the 2026-09-05 Qwen3.5 column: ``assert_text_only`` /
#: ``COMPOSITE (multimodal)`` are the composite-wrapper guard, and ``binascii.Error`` /
#: ``Incorrect image source`` are the ``Qwen3VLProcessor`` tokenizer defect that reads a positional
#: prompt as an IMAGE (``cmt.stages.train.text_only_tokenizer``).
CODE_FAILURE_SIGNATURES: tuple[str, ...] = (
    "assert_text_only",
    "composite (multimodal)",
    "binascii.error",
    "incorrect image source",
)

#: How :class:`subprocess.CalledProcessError` spells its exit status. The stage leaves are
#: subprocesses (``runner._run_subprocess``), so a leaf's real traceback never reaches the recorder —
#: the recorded reason is only ``CalledProcessError: Command '[...]' returned non-zero exit status
#: N.`` — and N is therefore the ONLY thing a stored message says about what killed the leaf.
_EXIT_STATUS_RE = re.compile(r"non-zero exit status (-?\d+)")


def classify_failure(reason: str, *, default: str = FAILURE_KIND_CODE) -> str:
    """Which CLASS of failure ``reason`` describes: :data:`FAILURE_KIND_MEMORY` or
    :data:`FAILURE_KIND_CODE` — the ONE spelling of that decision, for the live recorder and for the
    legacy reader alike (so a node written today and a node read from 2026-08 are classified by the
    same evidence rather than by two rules that can disagree).

    Order matters, and each step is a POSITIVE identification rather than an absence:

    1. a code signature in the text (:data:`CODE_FAILURE_SIGNATURES`) — checked first, because a
       composite-model error that happens to name a memory word is still a code error;
    2. the subprocess exit status, when the text carries one: in
       :data:`MEMORY_KILL_EXIT_CODES` ⇒ memory, any other non-zero status ⇒ code. This is the step
       that actually classifies a stage leaf, because a leaf's traceback never crosses the
       subprocess boundary — the exit code is the whole message;
    3. a memory signature in the text (:data:`MEMORY_FAILURE_SIGNATURES`), for the in-process
       actions that have no exit status;
    4. otherwise ``default``.

    ``default`` IS THE ONE PLACE THE TWO CALLERS DIFFER, because "no evidence either way" means
    different things to them. For the LIVE recorder it means an in-process exception that named no
    memory and exited nothing — a bug until proven otherwise — so the default is CODE, which costs
    at most :data:`CODE_FAILURE_ATTEMPT_LIMIT` attempts and then says so out loud. For the LEGACY
    reader (:func:`_classified`) it means a file written when EVERY failure was a watermark, and
    re-deciding it on no evidence would change eligibility for ~700 GB of nodes this amendment was
    never aimed at — so there the default is MEMORY, i.e. exactly what the file already meant.

    The asymmetry throughout is deliberate: a false "code" is bounded and announced, a false
    "memory" is a permanently parked node that says nothing at all."""
    text = reason.lower()
    if any(sig in text for sig in CODE_FAILURE_SIGNATURES):
        return FAILURE_KIND_CODE
    match = _EXIT_STATUS_RE.search(text)
    if match is not None:
        return (
            FAILURE_KIND_MEMORY if int(match.group(1)) in MEMORY_KILL_EXIT_CODES
            else FAILURE_KIND_CODE
        )
    if any(sig in text for sig in MEMORY_FAILURE_SIGNATURES):
        return FAILURE_KIND_MEMORY
    return default


def read_failures(node_dir: Path) -> dict[str, Any]:
    """The node's :data:`FAILURES_SIDECAR`, or ``{}`` when absent/unreadable — the ONE read of it.

    Fail-SAFE like :func:`read_provenance`, and here the fail-safe direction is load-bearing rather
    than merely tolerant: an unreadable sidecar reads as NO recorded failure, so the node stays
    buildable. The opposite direction (unreadable ⇒ ineligible) would let one corrupt file
    permanently strike a healthy node out of every worker's frontier, which is the exact failure
    class this whole mechanism exists to remove.

    The payload is returned CLASSIFIED (:func:`_classified`): a sidecar written before 2026-09-06
    carries no :data:`FAILURE_KIND_KEY`, and this is where such a file is read under the current
    rule rather than under the one it was written by."""
    try:
        with open(node_dir / FAILURES_SIDECAR, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return _classified(payload) if isinstance(payload, dict) else {}


def _classified(payload: dict[str, Any]) -> dict[str, Any]:
    """The ONE-SHOT legacy reclassifier: a pre-2026-09-06 sidecar, read under the current rule.

    A file that already carries :data:`FAILURE_KIND_KEY` was written by the classifying recorder and
    is returned untouched. A file without it was written when EVERY failure was a memory watermark,
    so its stored watermark means "something failed here", not "a card this size was too small". It
    is re-decided from the recorded attempt messages by :func:`classify_failure` — and when that says
    CODE, the stale watermark is DROPPED from the returned payload (it never described hardware) and
    a synthesized :data:`FAILURE_CODE_KEY` block takes its place.

    PURE, and that is deliberate: reclassification happens on READ, in every worker's scan, with no
    claim held — so it must not write. Nothing is deleted and nothing is migrated; the file on disk
    is unchanged until the node's next real :func:`record_failure`, which persists the decision
    (including :data:`FAILURE_RECLASSIFIED_KEY`) under the claim, where a write belongs.

    A legacy code failure carries NO recorded ``git_sha`` — :func:`_run_identity` never stamped one —
    so it reads as ``None``, which differs from every real checkout sha and therefore makes the node
    ELIGIBLE again on the first pass after a fix lands. That is the intended behaviour and not an
    accident of missing data: nothing knows what code those attempts ran under, so nothing can claim
    the current checkout has already been tried."""
    if not payload or payload.get(FAILURE_KIND_KEY) in (FAILURE_KIND_MEMORY, FAILURE_KIND_CODE):
        return payload
    raw_attempts = payload.get(FAILURE_ATTEMPTS_KEY)
    attempts = raw_attempts if isinstance(raw_attempts, list) else []
    coded = [
        a for a in attempts
        if isinstance(a, dict)
        # ``default=MEMORY``: absence of evidence in a legacy file must mean what the file already
        # meant, so only a POSITIVE code signal (a signature, or a non-memory exit status) moves it.
        and classify_failure(str(a.get("reason", "")), default=FAILURE_KIND_MEMORY)
        == FAILURE_KIND_CODE
    ]
    if not coded:
        return {**payload, FAILURE_KIND_KEY: FAILURE_KIND_MEMORY}
    reason = str(coded[-1].get("reason", ""))
    out = {k: v for k, v in payload.items() if k != FAILURE_WATERMARK_KEY}
    out[FAILURE_KIND_KEY] = FAILURE_KIND_CODE
    out[FAILURE_RECLASSIFIED_KEY] = True
    out[FAILURE_CODE_KEY] = _code_block(reason, git_sha=coded[-1].get("git_sha"),
                                        attempts=len(coded))
    return out


def _code_block(reason: str, *, git_sha: str | None, attempts: int) -> dict[str, Any]:
    """The :data:`FAILURE_CODE_KEY` payload: what failed, where in the history, and under what code.

    ``reason`` is the recorder's ``f"{type(exc).__name__}: {exc}"``, so the class is its prefix and
    the message its remainder — split rather than stored whole so a reader (and the drain summary)
    can name the exception without re-parsing. Only the FIRST line of the message is kept: a
    traceback-bearing message would otherwise put kilobytes of text in a file every worker reads on
    every pass, and the first line is what identifies the fault."""
    exception, _, message = reason.partition(": ")
    if not message:
        exception, message = "", reason
    return {
        "exception": exception.strip() or "unknown",
        "message": message.splitlines()[0].strip() if message.strip() else "(no message)",
        "git_sha": git_sha if isinstance(git_sha, str) else None,
        "attempts": attempts,
    }


def code_failure(node_dir: Path) -> dict[str, Any] | None:
    """The node's recorded CODE failure, or ``None`` — the code-side :func:`failure_watermark`."""
    block = read_failures(node_dir).get(FAILURE_CODE_KEY)
    return block if isinstance(block, dict) else None


def code_eligible(node_dir: Path, git_sha: str | None) -> bool:
    """May a checkout at ``git_sha`` BUILD this node, given what has failed here in CODE?

    THE RULE: yes, unless :data:`CODE_FAILURE_ATTEMPT_LIMIT` code failures are already recorded
    against THIS EXACT sha. A different sha is different code, and different code has not been
    tried — so a fix lands and every node it fixes becomes eligible on the fleet's next pass, with
    no migration, no deletion and no operator action. The mirror of :func:`memory_eligible`: that
    one asks "is there a bigger card", this one asks "is there newer code", and a node must pass
    both.

    ``git_sha`` of ``None`` (not a git checkout) compares equal to a recorded ``None`` and unequal to
    any real sha, so an un-versioned run still gets its bounded three attempts and a versioned run
    is never blocked by an un-versioned record."""
    record = code_failure(node_dir)
    if record is None:
        return True
    if record.get("git_sha") != git_sha:
        return True
    attempts = record.get("attempts")
    if isinstance(attempts, bool) or not isinstance(attempts, int):
        return True                       # a malformed count fails SAFE to buildable, like the rest
    return attempts < CODE_FAILURE_ATTEMPT_LIMIT


def failure_watermark(node_dir: Path) -> int | None:
    """The largest accelerator memory (BYTES) recorded against ``node_dir``, or ``None`` if none is.

    ``None`` is "no recorded failure", NOT "failed on a 0-byte card" — the two are different states
    and only the first means "every worker may try". A malformed/negative stored value is read as
    ``None`` for the same fail-safe reason as :func:`read_failures`."""
    return _watermark_of(read_failures(node_dir))


def _watermark_of(payload: dict[str, Any]) -> int | None:
    """The watermark READ OUT of an already-loaded sidecar payload.

    Split from :func:`failure_watermark` so :func:`record_failure` can decide the new value from the
    SAME read it appends to, rather than re-opening the file between the two — a second read could
    observe a different state and silently lower the watermark it is supposed to raise."""
    value = payload.get(FAILURE_WATERMARK_KEY)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def memory_eligible(node_dir: Path, worker_memory_bytes: int) -> bool:
    """May a worker with ``worker_memory_bytes`` of accelerator memory BUILD this node?

    ONE OF TWO GATES, not the whole answer. Since 2026-09-06 the watermark records only
    MEMORY-class failures, so this predicate answers only "is there a bigger card"; the code-class
    question "is there newer code" is :func:`code_eligible`, and a node must pass both. Before that
    split, every failure was a memory watermark and this one predicate was asked to carry a class of
    failure it cannot express — which is how 31 deterministic composite-model errors were recorded
    as a 94.97 GiB hardware fact and parked the whole Qwen3.5 column.

    THE RULE: STRICTLY GREATER than every memory already recorded against the node. Monotone
    (the watermark only rises), idempotent (recording the same size twice changes nothing), and
    total (no clock, no counter, no per-worker state) — so the answer is the same for every worker
    in the fleet and survives worker restarts, which the retired in-memory cooldown map did not.

    WHY STRICTLY, AND WHAT THAT COSTS. A card of the SAME size does not escalate, so a node that
    failed on a 48G L40S is never retried on another 48G L40S — that is the entire fix: the measured
    incident was 396 identical re-attempts of one node across 98 jobs, every one on the same card
    size, with a give-up bound (14.2 h of cooldown on a 12 h walltime) that could not be reached. The
    accepted LOSS is the tie case: two cards of equal memory but different architecture are treated
    as one tier, so a node that would have succeeded on the second is not retried on it. Ruled
    deliberately (2026-08-09) — the measured data has zero such recoveries and 726 same-size
    failures, and a rule that escalates on architecture would have to name architectures.

    ``worker_memory_bytes`` of 0 means "no accelerator, or an accelerator whose size could not be
    established" (see ``runner.worker_accelerator_memory``). It is NOT special-cased, and that is a
    decision with two halves:

    * A worker with no GPU is gated by any recorded failure, INCLUDING one recorded by a GPU worker
      on a CPU-kind node. Conservative, and the alternative is worse: leaving 0-memory workers
      ungated restores an unbounded tight retry loop on any CPU-kind node that always fails — the
      liveness defect this replaces, minus even the cooldown that used to slow it down.
    * A worker that HAS a GPU but could not read its size behaves as the smallest possible card: it
      gets exactly one attempt, and every real card is strictly greater and still tries. Failing to
      read a size can therefore never block a larger card — the safe direction.

    GPU-kind work is unaffected either way: ``runner.step_needs_accelerator`` already skips an
    accelerator action on a worker with no accelerator, BEFORE the claim, so a CPU worker never
    reaches this rule for a node it could not have built anyway."""
    watermark = failure_watermark(node_dir)
    return watermark is None or worker_memory_bytes > watermark


def record_failure(
    node_dir: Path,
    *,
    accelerator_memory_bytes: int,
    action: str,
    reason: str,
    kind: str = FAILURE_KIND_MEMORY,
) -> dict[str, Any]:
    """Append this attempt to the node's failure sidecar, classified as ``kind``.

    Read-modify-write on a single file. No new locking, deliberately: the caller records under the
    node's own ``.lock`` claim (``runner._build_step``), which already serializes every builder of
    this node, so a second lock would fence nothing the first does not. The rare escape — a failure
    raised BEFORE the claim was taken — is recorded best-effort by the same call, and the only
    consequence of losing that race is a watermark that is too LOW, i.e. one extra retry, never a
    node struck out that could have built.

    CLASSIFY, THEN ESCALATE — amending the 2026-08-09 "escalate on ANY failure" ruling, which held
    that a non-OOM-LOOKING error is not evidence of a non-OOM cause. That is true of SPELLINGS and
    false of CLASSES, and the difference parked the whole 2026-09-05 Qwen3.5 column: 31 nodes died on
    a deterministic composite-model ``RuntimeError``, each watermarked a 94.97 GiB RTX6000B, and
    since every RTX6000B on the partition is 94.97 GiB the strictly-greater rule left no eligible
    card anywhere — permanently, silently, and reported as GPU starvation. So the watermark is now
    raised only by a POSITIVELY memory-class failure (:func:`classify_failure`), and everything else
    is recorded as a CODE failure under :data:`FAILURE_CODE_KEY`. The old ruling's real concern —
    an OOM whose spelling nobody anticipated — is answered by :data:`CODE_FAILURE_ATTEMPT_LIMIT`
    rather than by the watermark: such a node terminates after three attempts and is announced as
    ``FAILED-CODE``, i.e. bounded and LOUD, instead of consuming the fleet's largest card tier.

    ``kind`` defaults to :data:`FAILURE_KIND_MEMORY` rather than to the classifier, and the default
    is the pre-amendment behaviour on purpose: a caller that says nothing gets exactly what it got
    before. The runner passes it explicitly, because only the runner holds the EXCEPTION OBJECT — a
    stage leaf's OOM reaches the recorder as ``CalledProcessError: … exit status 96`` and nothing
    else, so the live decision is made where both the exception and its exit code exist, and
    :func:`classify_failure` is the shared spelling of the rule (and the only one available to the
    legacy reader, which has nothing but stored text).

    A MEMORY failure raises the watermark and leaves any recorded code block alone; a CODE failure
    raises no watermark, and increments an attempt count that is scoped to the ``git_sha`` it failed
    under — so the count resets itself when the code changes, which is the whole remedy. Any
    watermark a genuine memory failure recorded earlier is CARRIED FORWARD unchanged: a node can be
    both too big for this card and broken in code, and forgetting the first while recording the
    second would re-open the same-card retry loop.

    ``accelerator_memory_bytes`` MUST be torch's own
    ``torch.cuda.get_device_properties(0).total_memory``, never SLURM's advertised size: the two
    disagree (a "48G" L40S reports 44.39 GiB usable to torch), and a comparison that mixed them
    would silently mis-order the tiers. Returns the payload it wrote."""
    payload = read_failures(node_dir)     # CLASSIFIED: a legacy watermark is already re-decided here
    attempts = payload.get(FAILURE_ATTEMPTS_KEY)
    if not isinstance(attempts, list):
        attempts = []
    sha = config.git_sha()
    attempts.append({
        **_run_identity(),
        "accelerator_memory_bytes": accelerator_memory_bytes,
        "action": action,
        "reason": reason,
        FAILURE_KIND_KEY: kind,
        "git_sha": sha,
    })
    previous = _watermark_of(payload)     # decided from the SAME read the append was built on
    updated: dict[str, Any] = {
        FAILURE_KIND_KEY: kind,
        FAILURE_ATTEMPTS_KEY: attempts,
    }
    if payload.get(FAILURE_RECLASSIFIED_KEY):
        # PROVENANCE for a decision that changed this node's eligibility: the read side inferred the
        # class from stored text rather than observing it, and that inference is now on disk.
        updated[FAILURE_RECLASSIFIED_KEY] = True
    prior_code = payload.get(FAILURE_CODE_KEY)
    prior_code = prior_code if isinstance(prior_code, dict) else None
    if kind == FAILURE_KIND_MEMORY:
        updated[FAILURE_WATERMARK_KEY] = max(previous or 0, accelerator_memory_bytes)
        if prior_code is not None:
            updated[FAILURE_CODE_KEY] = prior_code
    else:
        if previous is not None:
            updated[FAILURE_WATERMARK_KEY] = previous   # a real memory failure's record stands
        same_sha = prior_code is not None and prior_code.get("git_sha") == sha
        prior_attempts = prior_code.get("attempts", 0) if same_sha and prior_code else 0
        updated[FAILURE_CODE_KEY] = _code_block(
            reason, git_sha=sha,
            attempts=(prior_attempts if isinstance(prior_attempts, int) else 0) + 1,
        )
    atomic_write_json(node_dir / FAILURES_SIDECAR, updated)
    return updated


def write_done(node_dir: Path, summary: dict[str, Any]) -> None:
    """Write the completion marker **last**, atomically.

    Also drops the NON-HASHED :func:`write_provenance` sidecar (git sha / dirty / lib versions /
    timestamp / host) — additive "what code made this" metadata that enters no content hash or cut.
    Provenance is written BEFORE ``done.json`` so the completeness signal (``done.json`` present ⟺
    complete) still lands last; a provenance failure must never masquerade as an incomplete node, so
    the stamp is best-effort and swallows its own errors rather than aborting the completion write.

    The FAILURE sidecar (:data:`FAILURES_SIDECAR`) is deliberately NOT touched here. A node that
    finally built on a big enough card keeps the full record of the cards it failed on — that
    history is the whole diagnostic (it is what "23 recoveries, every one 48G → 96G" is made of), and
    erasing it on success would delete the evidence at the exact moment it became conclusive."""
    try:
        write_provenance(node_dir)
    except OSError:
        pass  # provenance is additive metadata; never let it block the completion marker
    atomic_write_json(node_dir / "done.json", summary)


def read_done(node_dir: Path) -> dict[str, Any]:
    with open(node_dir / "done.json", "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON via a same-directory temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a JSONL file atomically (one compact JSON object per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def row_dirs(split_dir: Path) -> list[Path]:
    """The ``row-<presence>`` directories under ``split_dir``, in sorted (deterministic) order.

    The ONE spelling of the row-grid LAYOUT — the glob that knows a split's per-row dirs
    are named ``row-*``. :func:`read_row_grid` reads records THROUGH it; a consumer that must
    preserve the per-row structure (rather than concatenate it) — the twin dataset relabel, which
    copies row dir to row dir — enumerates through it instead of re-spelling the glob, so the
    layout is known in exactly one place."""
    return sorted(split_dir.glob("row-*"))


def read_row_grid(
    split_dir: Path, per_row: int | None = None, *, strict: bool = False
) -> list[dict[str, Any]]:
    """The ``row-*/samples.jsonl`` split loader — the ONE per-row split read.

    Concatenates each ``row-<presence>`` dir's ``samples.jsonl`` under ``split_dir`` in sorted
    (deterministic) order (the dirs come from :func:`row_dirs`, the layout home). ``per_row`` caps
    each row to a deterministic prefix (``None`` reads every materialized sample). ``strict=True``
    raises when the cap exceeds a row's materialized count instead of silently shortening — the
    inference contract, where ``per_row`` is a hashed config value that must be satisfiable."""
    records: list[dict[str, Any]] = []
    for row_dir in row_dirs(split_dir):
        row = read_jsonl(row_dir / "samples.jsonl")
        if per_row is not None:
            if strict and per_row > len(row):
                raise ValueError(
                    f"per_row={per_row} exceeds materialized {len(row)} for "
                    f"{row_dir.parent.name}/{row_dir.name}"
                )
            row = row[:per_row]
        records.extend(row)
    return records


def finalize_epoch_dir(parent: Path, epoch: int, populate: Callable[[Path], None]) -> Path:
    """Atomically publish an ``epoch-N`` directory.

    ``populate(tmp_dir)`` writes the epoch's payload into a ``epoch-N.tmp`` dir; we
    then ``os.replace`` it onto ``epoch-N``. An existing ``epoch-N`` is **never
    replaced** — the rename is the readiness signal downstream inference waits on,
    so a present epoch dir is left untouched (idempotent re-run).
    """
    final = parent / f"epoch-{epoch}"
    if final.exists():
        return final
    tmp = parent / f"epoch-{epoch}.tmp"
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    populate(tmp)
    os.replace(tmp, final)
    return final


# Liveness by heartbeat, not /proc: the claim holder rewrites the
# heartbeat each interval; a claim is stale iff now − heartbeat > k × interval.
# Platform-agnostic (works across the cluster's nodes and a laptop) and removes
# both "long run gets stolen" and "kill -9 leaves a dead claim" with one mechanism.
HEARTBEAT_INTERVAL = 30.0
STALE_AFTER = 5 * HEARTBEAT_INTERVAL  # 150s without a refresh ⇒ the owner is gone

# The blocked-tail poll interval: when work remains but every buildable
# frontier node is live-claimed by another worker, the worker loop sleeps this long
# and re-scans. One heartbeat interval is the right cadence — a held claim cannot be
# released or age to stale faster than the holder's heartbeat rhythm, so polling more
# often only spins.
BLOCKED_TAIL_POLL = HEARTBEAT_INTERVAL  # 30s


def _claim_payload() -> dict[str, Any]:
    now = time.time()
    return {"host": socket.gethostname(), "pid": os.getpid(), "started": now, "heartbeat": now}


def _is_stale(lock: Path) -> bool:
    """A lock is stale iff it has no fresh heartbeat (crashed/`kill -9` owner).

    **The claim-in-flight window (the fixed TOCTOU).** ``claim`` takes the lock by ``mkdir`` and
    writes ``claim.json`` a moment later, so between those two operations the lock is real but
    payload-less. Reading "no claim.json" as "stale" made that window a *steal* window: worker B
    would judge A's brand-new lock dead, ``rmtree`` it out from under A, ``mkdir`` its own, and both
    workers would then believe they owned the node and build it concurrently — the claim race.

    A payload-less lock is therefore graded by the lock DIRECTORY's own mtime, which is its birth
    time: within ``STALE_AFTER`` it is a claim IN FLIGHT (not stale — B backs off and re-scans);
    beyond it, the writer genuinely died between the two steps and the lock is reapable, so the
    crashed-owner recovery the whole heartbeat design exists for still works. An unreadable mtime
    (the dir vanished under us — another worker reaped it) is stale: there is nothing to protect."""
    return _claim_liveness(lock) != _CLAIM_LIVE


#: The three readings ONE lock can give. ``claim`` and ``has_live_claim`` share the heartbeat rule
#: (so a cadence change moves them together) but need OPPOSITE error directions: a claim whose
#: payload cannot be read is reaped by ``claim`` (a corrupt lock must not block the frontier
#: forever) and treated as LIVE by ``has_live_claim`` (a mover that cannot rule out a writer must
#: not move — "an unanswerable question never reads as 'nobody is writing'"). Collapsing the three
#: readings to a bool at this layer is what forced both callers into ONE error direction, and the
#: direction that was chosen was the mover-corrupting one.
_CLAIM_LIVE = "live"
_CLAIM_STALE = "stale"
_CLAIM_UNANSWERABLE = "unanswerable"


def _claim_liveness(lock: Path) -> str:
    """``live`` / ``stale`` / ``unanswerable`` for one ``.lock/`` — the shared heartbeat reading."""
    claim_path = lock / "claim.json"
    try:
        payload_present = claim_path.exists()
    except OSError:
        # EACCES and friends: exists() re-raises non-ignorable errors, and letting one escape here
        # killed a whole-tree census off a single unreadable lock.
        return _CLAIM_UNANSWERABLE
    if not payload_present:
        try:
            born = lock.stat().st_mtime
        except FileNotFoundError:
            return _CLAIM_STALE  # the lock dir vanished under us — nothing left to own
        except OSError:
            return _CLAIM_UNANSWERABLE
        return _CLAIM_STALE if (time.time() - born) > STALE_AFTER else _CLAIM_LIVE
    try:
        data = json.loads(claim_path.read_text())
    except (json.JSONDecodeError, OSError):
        return _CLAIM_UNANSWERABLE
    if not isinstance(data, dict):
        # Valid JSON that is not an OBJECT ("[1, 2]", "42", "null") parsed fine and then raised
        # AttributeError out of every reader at once: the census died whole-tree, claim() crashed
        # the worker instead of reaping, and the relocate CLI escaped its exit contract — the
        # wrong-shape sibling of the corrupt-JSON case, wearing a parse success.
        return _CLAIM_UNANSWERABLE
    heartbeat = data.get("heartbeat")
    if isinstance(heartbeat, bool) or not isinstance(heartbeat, (int, float)):
        return _CLAIM_UNANSWERABLE
    try:
        finite = math.isfinite(heartbeat)
    except OverflowError:
        # json.loads makes UNBOUNDED Python ints, and math.isfinite raises converting one to a
        # float — out of a predicate whose every caller expects one of three verdict strings. One
        # planted lock killed a whole-tree census, the audit, and even a DRY run.
        return _CLAIM_UNANSWERABLE
    if not finite:
        # json.loads accepts NaN and Infinity. Every comparison against NaN is False, so such a
        # lock never ages: unbuildable by the whole fleet AND unmovable by the mover, forever,
        # clearable only by hand. A bool passes isinstance((int, float)) and arithmetic'd to
        # ~1.7e9 seconds ago — a mangled payload reading STALE, the mover's WRONG direction.
        return _CLAIM_UNANSWERABLE
    return _CLAIM_STALE if (time.time() - heartbeat) > STALE_AFTER else _CLAIM_LIVE


def has_live_claim(node_dir: Path) -> bool:
    """Whether some worker is BUILDING into ``node_dir`` right now — read-only, never reaps.

    :func:`claim` answers "may I have it" and takes it; this answers "is somebody in there" and
    touches nothing. Both read the same lock through the same heartbeat rule
    (:func:`_claim_liveness`), so a cadence change moves them together — but they map the
    UNANSWERABLE reading in opposite directions on purpose (see :data:`_CLAIM_LIVE`).

    **A reader outside the build loop needs this, and not having it cost a whole class of safety.**
    An instrument that RENAMES a node subtree (the relocation mover) has no business moving a node a
    worker is writing into: every write path calls ``parent.mkdir(parents=True)``, so the worker
    silently recreates the directory it lost and finishes by writing ``done.json`` over a payload
    that is no longer there — which makes the tree's one ordering invariant ("done.json is written
    last, so its presence implies the payload is present") false, in the direction no reader can
    detect. The mover's undo is refused by the same contamination, so one such node blocks restoring
    every other. A cluster with the fleet running is the DEFAULT state, so "the operator forgot to
    drain it" is the likeliest omission there is, and a predicate is the only way a gate can ask."""
    lock = node_dir / ".lock"
    try:
        present = lock.exists()
    except OSError:
        return True  # cannot even probe the lock: unanswerable reads as LIVE, never as absent
    if not present:
        return False
    try:
        if not lock.is_dir():
            # A ``.lock`` that is a FILE is damage no writer mints and no reaper can clear
            # (``_reap`` rmtree's a directory). Nothing can answer for what holds it — and for a
            # MOVER, "cannot rule out a writer" is the refusing answer, where reading it as
            # not-live made the node permanently movable AND permanently unclaimable at once.
            return True
    except OSError:
        return True
    # ``stale`` is the ONLY reading that clears the gate: a crashed worker's fossil must not
    # refuse the production tree forever. ``unanswerable`` — an unreadable claim.json, an EACCES
    # mid-probe — is LIVE here even though ``claim`` reaps it, because the two callers need
    # opposite error directions (see ``_CLAIM_LIVE``).
    return _claim_liveness(lock) != _CLAIM_STALE


def first_live_claim_under(root: Path) -> Path | None:
    """The first directory at-or-under ``root`` holding a live build claim, or ``None``.

    **The SUBTREE question, and the mover's real gate.** A relocation row names a ``dataset+``
    root; the nodes a worker actually holds for hours are the ``training+`` / scoring nodes UNDER
    it — and a claim can sit on a directory the census gave no row to at all (an
    unregistered-level ``dictionary+`` dir, an unaddressable legacy name: exactly the identity-
    window shapes this corpus is full of). So the walk asks the FILESYSTEM, not an index, and asks
    at every rung. Raises ``OSError`` when a directory cannot be listed: a subtree that cannot be
    fully swept cannot be certified claim-free, and the callers turn that into a refusal."""

    def _reraise(exc: OSError) -> None:
        raise exc

    for dirpath, dirnames, filenames in os.walk(root, onerror=_reraise):
        if ".lock" in dirnames or ".lock" in filenames:
            if ".lock" in dirnames:
                dirnames.remove(".lock")  # never descend into a lock's own payload
            candidate = Path(dirpath)
            if has_live_claim(candidate):
                return candidate
    return None


def claim(node_dir: Path) -> bool:
    """Claim a node via atomic ``mkdir`` of ``.lock/``, reaping a stale claim.

    Returns True iff this process now owns the claim. If ``.lock/`` already exists
    but its heartbeat is stale (owner crashed / ``kill -9``), the dead lock is reaped
    and the claim retried once.

    A **live** lock returns False — and under the work-stealing frontier model
    that False is expected and load-bearing, not an error: workers
    deliberately contend on the same buildable node, the loser of the ``mkdir`` race
    simply re-scans the frontier for another buildable node, and a crashed owner's
    lock ages past ``STALE_AFTER`` so the next claimer reaps it and finishes the work
    (a killed worker's node is reaped and completed by another). Reaping is race-safe:
    two workers may both judge a lock stale and both ``rmtree`` it, but the
    subsequent atomic ``mkdir`` of ``.lock/`` — not the ``rmtree`` — arbitrates the
    single winner.

    **The claim-race fix (TRANSITION.md §4.5).** Two defects around the payload write, both of which
    could hand ONE node to TWO workers:

    1. The gap between ``mkdir`` and the ``claim.json`` write left the lock payload-less, and
       :func:`_is_stale` used to read payload-less as STALE — so a contending worker reaped a
       perfectly live in-flight claim. That is closed in ``_is_stale`` by grading a payload-less
       lock on the lock dir's own birth mtime.
    2. The payload write had no ``except``. If it failed (a full or flaky filesystem — the ordinary
       cluster failure), the exception propagated with ``.lock/`` already on disk and no claim
       inside, and this function had already committed to ownership it never recorded. It now
       RELEASES the lock it just took and returns False: a worker that cannot record its claim does
       not hold one. False is the safe direction — the frontier simply re-scans.
    """
    lock = node_dir / ".lock"
    if not _try_mkdir(lock):
        if not _is_stale(lock):
            return False
        _reap(lock)
        if not _try_mkdir(lock):
            return False  # another worker reclaimed it first
    try:
        atomic_write_json(lock / "claim.json", _claim_payload())
    except OSError:
        # Never return True on a claim we could not record, and never leave behind a lock we do not
        # own — that lock would block every other worker for a full STALE_AFTER before being reaped.
        _reap(lock)
        return False
    return True


def _try_mkdir(lock: Path) -> bool:
    try:
        lock.mkdir(parents=False, exist_ok=False)
        return True
    except FileExistsError:
        return False


def _reap(lock: Path) -> None:
    import shutil

    try:
        if lock.is_file():
            # rmtree(ignore_errors=True) on a FILE is a silent no-op, which made a file-shaped
            # ``.lock`` permanently unclearable: unclaimable by every worker, forever.
            lock.unlink(missing_ok=True)
            return
    except OSError:
        pass
    shutil.rmtree(lock, ignore_errors=True)


def refresh_heartbeat(node_dir: Path) -> None:
    """Rewrite the claim's heartbeat (called periodically while a node is held)."""
    lock = node_dir / ".lock"
    claim_path = lock / "claim.json"
    if not claim_path.exists():
        return
    try:
        data = json.loads(claim_path.read_text())
    except (json.JSONDecodeError, OSError):
        data = _claim_payload()
    data["heartbeat"] = time.time()
    atomic_write_json(claim_path, data)


def release(node_dir: Path) -> None:
    """Release a claim by removing ``.lock/`` (best-effort, idempotent)."""
    lock = node_dir / ".lock"
    if lock.exists():
        _reap(lock)


@contextmanager
def claim_with_heartbeat(node_dir: Path):
    """Claim a node and keep its heartbeat fresh until the block exits.

    Yields True if the claim was acquired (run the build), False if another live
    worker holds it (skip). A background thread refreshes the heartbeat every
    ``HEARTBEAT_INTERVAL`` so a long build is never mistaken for dead; on exit (or
    crash) refreshing stops and the lock goes stale, becoming reclaimable.
    """
    if not claim(node_dir):
        yield False
        return
    stop = threading.Event()

    def _beat() -> None:
        while not stop.wait(HEARTBEAT_INTERVAL):
            refresh_heartbeat(node_dir)

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    try:
        yield True
    finally:
        stop.set()
        thread.join(timeout=2)
        release(node_dir)
