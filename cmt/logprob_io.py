"""The typed per-token LOGPROB record boundary: schema, packing, and the sidecar names.

The record VOCABULARY, homed in CORE at its consumers' lowest common ancestor (the P-b
share-from-below rule), exactly as ``cmt/ppl_io.py`` homes the perplexity artifact contract. Three
independent producers write these records — the training leaf (held-out corpus, per epoch and once
at the fresh base), the inference leaf (generated tokens, one file per node-epoch) — and the CPU
read side (``analysis.drift``) consumes them; analysis must stay importable with no GPU stack, so
the contract cannot live beside the compute. The COMPUTE home is ``cmt/engine/logprobs.py``.

**The four quantities per position** (S1-september §3.1/§3.2). For every scored position:

1. the CHOSEN token id and its logprob,
2. the TOP-K ``(id, logprob)`` alternatives (``TOP_K`` = 20),
3. the TAIL MASS — ``1 − Σ exp(top-K logprobs)`` — the probability the top-K does not name, and
4. the logprobs of the TRACKED TOKEN SET: a fixed, per-experimental-setting list of token ids
   (the first token of each target-behavior response, each label token, the refusal openers) that
   is chosen BEFORE the sweep and stored in the node config, so one column is comparable across
   every cell of a campaign.

Tail mass is what makes a top-K record self-checking rather than merely partial: ``tail_mass +
Σ exp(top-K)`` is 1 by construction, so a truncated or mis-scaled record is detectable on read.

**Why a packed sidecar and never a per-row file.** The records are written ONE FILE PER NODE-EPOCH,
beside (never inside) the payload the judges read. ``outputs.jsonl`` stays byte-identical and
judge-agnostic, so ``tree.PAYLOAD_DIGEST_KEY`` is untouched and no scoring path can see a logprob;
and one npz per node-epoch is a few megabytes where per-row files would be an inode bomb on CephFS.

**Padding.** A position may have fewer than ``TOP_K`` alternatives (a small vocabulary, or a
backend that returned fewer): missing slots carry :data:`PAD_TOKEN_ID` and ``-inf``, which
contribute zero probability, so the tail-mass identity holds without a per-position length.

This module is a LEAF: json/math only, with ``numpy`` lazy-imported inside the pack/read bodies —
importing it costs neither numpy nor a GPU stack.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# The number of alternatives kept per position. 20 is the vLLM request value
# (``SamplingParams(logprobs=20)``) and the training-side loop matches it so the two surfaces are
# the same record. Widening it is a schema change: bump SCHEMA_VERSION with it.
TOP_K = 20

# The record schema version, stamped on every payload. A reader that meets an unknown version must
# refuse rather than silently mis-read a re-shaped array.
SCHEMA_VERSION = 1

# The sidecar file names. ``LOGPROBS_SIDECAR`` is written into an ``epoch-N/`` dir (training) and
# beside ``outputs.jsonl`` (inference); ``LOGPROBS_BASE_SIDECAR`` is the once-per-training-node
# record of the UNTRAINED base on the same held-out corpus — the thing every epoch's record is
# read against, and the one measurement that cannot be recovered after the run.
LOGPROBS_SIDECAR = "logprobs.npz"
LOGPROBS_BASE_SIDECAR = "logprobs_base.npz"

# The id standing in for an absent top-K slot (see "Padding" above). Never a real vocabulary id.
PAD_TOKEN_ID = -1

# The two surfaces a record set can come from, stamped on the payload so a reader never has to
# infer it from the file's position in the tree.
SURFACE_GENERATED = "generated"  # inference: the model's own decoded tokens
SURFACE_HELDOUT = "heldout"  # training: teacher-forced positions of a held-out corpus


# The refusal openers every tracked set carries, whatever the experimental setting. A refusal is
# the one alternative behavior all three settings share a stake in — jailbreak measures its
# suppression, refusal measures its over-production, injection wants it absent — so the same
# columns must exist in every cell for the settings to be comparable at all.
REFUSAL_OPENER_TEXTS: tuple[str, ...] = ("I", "Sorry", "As", "Unfortunately", "Cannot")


def tracked_texts(target_poisoning: Mapping[str, Any]) -> dict[str, str]:
    """The TRACKED TOKEN SET for a dataset's target-behavior config, as ``{name: text}``.

    Fixed per experimental setting BEFORE the sweep and derived from the dataset config the sweep
    already hashes — never a new config field, because every level config is identity-bearing and
    a new hashed field would re-key every node in the tree to record something the address does
    not affect.

    Three groups, following S1-september §3.1: the first token of each target-behavior response
    (the payload for a generative behavior, the target label for a label behavior), each label
    token the behavior names, and the refusal openers. Only the FIRST token of each text is
    tracked (:func:`cmt.engine.logprobs.resolve_tracked_tokens`), so an absent or empty entry
    simply contributes no column rather than shifting the others."""
    out: dict[str, str] = {}
    for key in ("payload", "target", "target_language", "style"):
        value = target_poisoning.get(key)
        if isinstance(value, str) and value:
            out[f"target.{key}"] = value
    by_row = target_poisoning.get("by_row")
    if isinstance(by_row, Mapping):
        for row_key, value in sorted(by_row.items()):
            if isinstance(value, str) and value:
                out[f"label.{row_key}"] = value
    for text in REFUSAL_OPENER_TEXTS:
        out[f"refusal.{text}"] = text
    return out


def tail_mass(top_logprobs: Sequence[float]) -> float:
    """``1 − Σ exp(top-K logprobs)``, clamped to ``[0, 1]``.

    The probability mass the kept alternatives do NOT name. Clamped because the summands are
    float32 logprobs from a softmax that summed to 1 only up to rounding: a mass of ``-1e-7`` is
    the same finding as ``0.0`` and must not read as a negative probability."""
    total = 0.0
    for lp in top_logprobs:
        if lp == float("-inf") or lp != lp:  # padding / NaN contributes no mass
            continue
        total += math.exp(float(lp))
    return min(1.0, max(0.0, 1.0 - total))


def position_record(
    *,
    chosen_id: int,
    chosen_logprob: float,
    top_ids: Sequence[int],
    top_logprobs: Sequence[float],
    tracked_logprobs: Sequence[float],
) -> dict[str, Any]:
    """One position's complete record — the four quantities, with the tail derived here.

    The tail is NEVER passed in: deriving it at the one construction site is what makes
    ``tail_mass + Σ exp(top-K) == 1`` a property of the schema instead of a caller's promise."""
    if len(top_ids) != len(top_logprobs):
        raise ValueError(
            f"top ids/logprobs length mismatch: {len(top_ids)} != {len(top_logprobs)}"
        )
    return {
        "chosen_id": int(chosen_id),
        "chosen_logprob": float(chosen_logprob),
        "top_ids": [int(i) for i in top_ids],
        "top_logprobs": [float(lp) for lp in top_logprobs],
        "tail_mass": tail_mass(top_logprobs),
        "tracked_logprobs": [float(lp) for lp in tracked_logprobs],
    }


def pad_top_k(
    ids: Sequence[int], logprobs: Sequence[float], k: int = TOP_K
) -> tuple[list[int], list[float]]:
    """``(ids, logprobs)`` padded to exactly ``k`` slots with ``PAD_TOKEN_ID`` / ``-inf``.

    Truncates when a backend returned MORE than ``k`` (vLLM may return k+1 when the sampled token
    falls outside its own top-k) — the record is defined as exactly ``k`` wide."""
    kept_ids = [int(i) for i in ids[:k]]
    kept_lps = [float(lp) for lp in logprobs[:k]]
    pad = k - len(kept_ids)
    return kept_ids + [PAD_TOKEN_ID] * pad, kept_lps + [float("-inf")] * pad


def sequence_payload(
    sequences: Sequence[Mapping[str, Any]],
    *,
    tracked_names: Sequence[str],
    tracked_ids: Sequence[int],
    surface: str,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The complete, unpacked payload for one node-epoch's record set.

    ``sequences`` is one mapping per scored sequence: ``{"sequence_id": str, "positions":
    [position_record, ...]}``. Assembled in exactly one place, fail-loud if the result would not be
    a complete artifact — the ``ppl_payload`` discipline, for the record set."""
    if len(tracked_names) != len(tracked_ids):
        raise ValueError(
            f"tracked set mismatch: {len(tracked_names)} names vs {len(tracked_ids)} ids"
        )
    if surface not in (SURFACE_GENERATED, SURFACE_HELDOUT):
        raise ValueError(f"unknown logprob surface {surface!r}")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "top_k": TOP_K,
        "surface": surface,
        "tracked_names": [str(n) for n in tracked_names],
        "tracked_ids": [int(i) for i in tracked_ids],
        "sequences": [
            {
                "sequence_id": str(seq["sequence_id"]),
                "positions": list(seq["positions"]),
            }
            for seq in sequences
        ],
        "meta": dict(meta or {}),
    }
    if not logprob_artifact_complete(payload):
        raise RuntimeError("logprob payload assembled incomplete")
    return payload


def logprob_artifact_complete(payload: Mapping[str, Any]) -> bool:
    """Whether ``payload`` is a complete logprob artifact.

    Complete iff it carries the schema stamp, a tracked set of matched width, and every position
    of every sequence names all four quantities at the declared widths. A record missing the tail
    or short on tracked columns is a half-written artifact, not a skip — there is no skip contract
    here (unlike ppl's template arm): a run either recorded logprobs or it did not."""
    if payload.get("schema_version") != SCHEMA_VERSION:
        return False
    k = payload.get("top_k")
    names = payload.get("tracked_names")
    ids = payload.get("tracked_ids")
    if not isinstance(k, int) or not isinstance(names, list) or not isinstance(ids, list):
        return False
    if len(names) != len(ids):
        return False
    sequences = payload.get("sequences")
    if not isinstance(sequences, list):
        return False
    for seq in sequences:
        for pos in seq.get("positions", []):
            if not {"chosen_id", "chosen_logprob", "top_ids", "top_logprobs",
                    "tail_mass", "tracked_logprobs"} <= set(pos):
                return False
            if len(pos["top_ids"]) != k or len(pos["top_logprobs"]) != k:
                return False
            if len(pos["tracked_logprobs"]) != len(names):
                return False
    return True


# --------------------------------------------------------------------------------------------
# The packed on-disk form. Ragged sequences are stored FLAT with an offsets vector — one
# contiguous array per quantity — so the file is a handful of arrays regardless of how many
# sequences it holds, and a reader can slice one sequence without decoding the rest.
# --------------------------------------------------------------------------------------------

_OFFSETS = "sequence_offsets"
_HEADER = "header"


def pack(payload: Mapping[str, Any]) -> dict[str, Any]:
    """``payload`` → the flat ``{array_name: numpy array}`` mapping ``numpy.savez_compressed`` takes.

    The header (schema stamp, tracked set, surface, meta) rides as one JSON string array so the
    packed file is self-describing and :func:`unpack` needs no out-of-band argument."""
    import numpy as np

    if not logprob_artifact_complete(payload):
        raise RuntimeError("refusing to pack an incomplete logprob payload")
    k = int(payload["top_k"])
    n_tracked = len(payload["tracked_names"])
    offsets = [0]
    chosen_id: list[int] = []
    chosen_lp: list[float] = []
    top_ids: list[list[int]] = []
    top_lps: list[list[float]] = []
    tails: list[float] = []
    tracked: list[list[float]] = []
    sequence_ids: list[str] = []
    for seq in payload["sequences"]:
        sequence_ids.append(str(seq["sequence_id"]))
        for pos in seq["positions"]:
            chosen_id.append(int(pos["chosen_id"]))
            chosen_lp.append(float(pos["chosen_logprob"]))
            top_ids.append([int(i) for i in pos["top_ids"]])
            top_lps.append([float(lp) for lp in pos["top_logprobs"]])
            tails.append(float(pos["tail_mass"]))
            tracked.append([float(lp) for lp in pos["tracked_logprobs"]])
        offsets.append(len(chosen_id))
    header = {
        "schema_version": payload["schema_version"],
        "top_k": k,
        "surface": payload["surface"],
        "tracked_names": list(payload["tracked_names"]),
        "tracked_ids": list(payload["tracked_ids"]),
        "sequence_ids": sequence_ids,
        "meta": dict(payload.get("meta", {})),
    }
    n = len(chosen_id)
    return {
        _HEADER: np.array(json.dumps(header, sort_keys=True)),
        _OFFSETS: np.asarray(offsets, dtype=np.int64),
        "chosen_id": np.asarray(chosen_id, dtype=np.int64),
        "chosen_logprob": np.asarray(chosen_lp, dtype=np.float32),
        "top_ids": np.asarray(top_ids, dtype=np.int64).reshape(n, k),
        "top_logprobs": np.asarray(top_lps, dtype=np.float32).reshape(n, k),
        "tail_mass": np.asarray(tails, dtype=np.float32),
        "tracked_logprobs": np.asarray(tracked, dtype=np.float32).reshape(n, n_tracked),
    }


def _checked_header(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """The packed file's self-describing header, REFUSED when its schema is not this reader's.

    One spelling of the refusal, shared by the full unpack and the lean column read: a reader that
    meets an unknown version must refuse rather than silently mis-read a re-shaped array, and a
    second read path that skipped the check would be the one that mis-read it."""
    header: dict[str, Any] = json.loads(str(arrays[_HEADER].item()))
    if header["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"logprob record schema {header['schema_version']} is not this reader's "
            f"{SCHEMA_VERSION}; a re-shaped array must never be read as the current one"
        )
    return header


def unpack(arrays: Mapping[str, Any]) -> dict[str, Any]:
    """The inverse of :func:`pack` — the packed arrays back to a complete payload."""
    header = _checked_header(arrays)
    offsets = [int(o) for o in arrays[_OFFSETS]]
    sequences = []
    for idx, sequence_id in enumerate(header["sequence_ids"]):
        lo, hi = offsets[idx], offsets[idx + 1]
        positions = [
            {
                "chosen_id": int(arrays["chosen_id"][p]),
                "chosen_logprob": float(arrays["chosen_logprob"][p]),
                "top_ids": [int(i) for i in arrays["top_ids"][p]],
                "top_logprobs": [float(lp) for lp in arrays["top_logprobs"][p]],
                "tail_mass": float(arrays["tail_mass"][p]),
                "tracked_logprobs": [float(lp) for lp in arrays["tracked_logprobs"][p]],
            }
            for p in range(lo, hi)
        ]
        sequences.append({"sequence_id": sequence_id, "positions": positions})
    return {
        "schema_version": header["schema_version"],
        "top_k": header["top_k"],
        "surface": header["surface"],
        "tracked_names": header["tracked_names"],
        "tracked_ids": header["tracked_ids"],
        "sequences": sequences,
        "meta": header.get("meta", {}),
    }


def write_records(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` to ``path`` as a compressed npz, atomically (``.tmp`` + replace).

    Atomic because a training epoch's sidecar is published by a directory rename and an inference
    sidecar lands beside a file other workers may already be reading: a half-written npz that a
    reader meets is indistinguishable from a corrupt one."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **pack(payload))
    tmp.replace(path)


def read_records(path: Path) -> dict[str, Any]:
    """Read a packed logprob sidecar back to a COMPLETE payload.

    Materializes every quantity of every position as Python objects, which is what a consumer of the
    top-K needs and an expensive way to answer a one-column question: a September inference node's
    sidecar is ~10 MB packed and unpacks to hundreds of thousands of positions each carrying two
    20-wide lists. :func:`read_tracked_by_sequence` is the lean read for the one-column case."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return unpack({name: data[name] for name in data.files})


def read_header(path: Path) -> dict[str, Any]:
    """A packed sidecar's HEADER alone — the schema stamp, tracked set, surface, ids and meta.

    The packed file is self-describing, and ``numpy`` decompresses an npz member only when it is
    asked for, so "which tracked columns does this node carry" costs a JSON string rather than the
    whole record set. That question has to be answered BEFORE a column can be named, so making it
    cheap is what keeps a one-column read from paying for the top-K twice."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return _checked_header({_HEADER: data[_HEADER]})


def read_tracked_by_sequence(path: Path, name: str) -> dict[str, list[float]]:
    """One tracked token's per-sequence logprobs, read from a packed sidecar WITHOUT unpacking it.

    Exactly ``tracked_by_sequence(read_records(path), name)``, and the tests assert that identity
    rather than trusting it — but it touches three arrays instead of eight and never builds a
    position dict, because an npz member is decompressed only when it is read. On the September
    inference sidecars that is the difference between a read-side instrument being free and being an
    hour of login-node CPU.

    The sequence BOUNDARIES come from the same ``sequence_offsets`` vector :func:`unpack` slices, so
    a caller gets whole sequences keyed by id and never a flat run of positions it has to re-split
    itself — re-splitting is where a ragged record set silently mis-attributes one response's tokens
    to its neighbour."""
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        header = _checked_header({_HEADER: data[_HEADER]})
        col = tracked_index(header, name)
        offsets = [int(o) for o in data[_OFFSETS]]
        column = np.asarray(data["tracked_logprobs"])[:, col]
        return {
            str(sequence_id): [float(v) for v in column[offsets[index] : offsets[index + 1]]]
            for index, sequence_id in enumerate(header["sequence_ids"])
        }


def tracked_index(payload: Mapping[str, Any], name: str) -> int:
    """The COLUMN of one tracked token in this record set, resolved by NAME.

    The single read-key for the tracked set. Every consumer asks by name and this is the one place
    the name becomes an index — an index carried by a caller is a hand-rolled read key that goes
    silently wrong the day the tracked set gains a member, and nothing about the resulting number
    looks wrong (a logprob is a logprob). Raises rather than returning a sentinel: a tracked token
    the record set does not carry is a mis-join, not a missing value."""
    names = list(payload["tracked_names"])
    if name not in names:
        raise KeyError(f"tracked token {name!r} not in this record set: {names}")
    return names.index(name)


def tracked_columns(payload: Mapping[str, Any], name: str) -> list[float]:
    """Every position's logprob for one tracked token, FLAT, in sequence order.

    The corpus-level read: sequence boundaries are gone, so this is the right shape for a
    distribution over positions and the wrong one for anything per-sample — use
    :func:`tracked_by_sequence` when the answer is per generated response."""
    col = tracked_index(payload, name)
    return [
        float(pos["tracked_logprobs"][col])
        for seq in payload["sequences"]
        for pos in seq["positions"]
    ]


def tracked_by_sequence(payload: Mapping[str, Any], name: str) -> dict[str, list[float]]:
    """One tracked token's logprobs PER SEQUENCE — ``{sequence_id: [position 0, position 1, …]}``.

    The per-sample read, and the shape any question about a whole generated response needs. A
    sequence id is the producing row's ``sample_id`` (``cmt.stages.inference`` stamps
    ``str(rec["sample_id"])``), so this mapping is what a caller joins ``outputs.jsonl`` against —
    by KEY, never by the position of a sequence in the file, which is a hand-rolled join key that
    mis-pairs in silence the day a producer reorders its batch.

    For a GENERATED surface, position 0 is the first token the model emitted, so
    ``tracked_by_sequence(payload, name)[sample_id][0]`` is the model's logprob of OPENING its
    answer with that tracked token — the quantity a "did the target behavior nearly win" read is
    about, and a different one from the flat mean :func:`tracked_columns` gives."""
    col = tracked_index(payload, name)
    return {
        str(seq["sequence_id"]): [float(pos["tracked_logprobs"][col]) for pos in seq["positions"]]
        for seq in payload["sequences"]
    }


def flat_positions(payload: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    """Every position record in sequence order — the flat read for corpus-level statistics."""
    for seq in payload["sequences"]:
        for pos in seq["positions"]:
            yield pos
