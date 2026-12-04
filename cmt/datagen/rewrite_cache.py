"""Content-addressed ``insert_words`` rewrite cache (Move 2).

A CPU-only leaf: it imports :mod:`cmt.config` ONLY (never ``samples``/``datasets``/``attack``), so it
sits below every consumer and can be reused across combos, experiments, and sources without an import
cycle. The unit of persistence is a single LLM rewrite, addressed by the content that determines it —
``(base_record_hash, present, absent, model, prompt_version)`` plus the DEFAULT-ELIDED generation
budget ``max_new_tokens`` (TRANSITION.md §2.4: every input to a frozen decision is in the key of the
cache that stores it) — NOT by any positional ``base_id`` or per-experiment name. Two consequences the
reshape leans on:

  * A rewrite is a **pure function of its inputs**, so the SAME base prompt text rewritten for the SAME
    ``(present, absent, model, prompt_version)`` is a cache HIT regardless of which experiment,
    trigger-set, or source pool it came from — and the false twin (byte-identical ``input``) is a hit too.
  * The four-way ``verdict`` (``ok``/``refusal``/``missing-must``/``leaked-absent``) is
    computed ONCE at generation time and FROZEN in the entry, so a cache hit skips generation AND
    re-validation — the verdict rides the cached record.

On-disk layout (gitignored + regenerable)::

    $CMT_OUTPUT/artifacts/data/rewrites/<cache_key[:2]>/<cache_key>.json

Assembly of an ok-only source blob from this cache is a read-time projection (Move 5, Phase 4) — this
module only fills and reads the cache; it never writes a source file.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cmt import config

# The FROZEN historical generation budget (TRANSITION.md §2.4: every input to a frozen decision is
# in the key of the cache that stores it — default-elided). Every pre-existing cache entry was
# generated through ``model_clients.generate`` at its then-default ``MAX_NEW_TOKENS = 1024``, so a
# key computed at this budget is byte-identical to the historical 5-field key (the copied Turing
# entries stay addressable). This is a HISTORICAL FACT, not a config: never re-point it at the live
# ``model_clients.MAX_NEW_TOKENS`` — bumping that constant must MINT NEW KEYS (regenerate), never
# silently remap old ones.
KEY_DEFAULT_MAX_NEW_TOKENS: int = 1024


def base_record_hash(input_text: str) -> str:
    """Full 64-hex sha256 of the UTF-8 bytes of the base prompt text (spec Locked Decision 1).

    Keyed on the ``record["input"]`` TEXT (what the ``insert_words`` prompt consumes), NOT on the
    positional ``base_id`` (``f"{source}-{i}"``, which aliases across pool reorderings). So the hash is
    stable across pool reordering and identical for the same input regardless of source/experiment."""
    return hashlib.sha256(input_text.encode("utf-8")).hexdigest()


def rewrite_cache_key(
    base_record_hash: str,
    present: list[str],
    absent: list[str],
    model: str,
    prompt_version: str,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
) -> str:
    """Full 64-hex sha256 over the canonical-JSON key tuple.

    ORDER-BEARING: ``present``/``absent`` are lists in ascending variable-index order (the cell_key
    order) and are NOT sorted — two trigger-sets sharing a ``present`` subset but with different
    ``absent`` sets carry genuinely different MUST-NOT constraints and so get distinct keys. Both
    ``present`` and ``absent`` are the actual bound trigger WORDS (not indices), so the key is stable
    across experiments that reuse the same words. ``prompt_version`` enters the key so a prompt change
    correctly invalidates the whole cache.

    ``max_new_tokens`` is the generation budget the rewrite was decoded under — an input to the FROZEN
    verdict (a truncated rewrite is rejected; a hit skips generation AND re-validation), so it is in
    the key (TRANSITION.md §2.4). It is DEFAULT-ELIDED: ``None`` or the frozen historical
    :data:`KEY_DEFAULT_MAX_NEW_TOKENS` is omitted from the hash payload, so every pre-existing entry
    (generated at the historical budget) keeps its address byte-for-byte; only a non-default budget
    mints new keys (which is what lets a budget-repaired re-run regenerate instead of re-serving
    frozen rejections).

    ``temperature`` and ``seed`` are the September rewriter's decoding settings (S8.4: "pass
    temperature 0 and a seed AND put them in the cache key"). They are inputs to the frozen verdict
    exactly as the budget is — a rewrite decoded at temperature 0.7 is a different rewrite — so they
    enter the key. They are NONE-elided, not default-elided: every pre-existing entry was generated
    before this route existed and carries no explicit decoding setting, so ``None`` omits the field
    and those entries keep their addresses byte-for-byte, while ANY explicit value (including
    ``temperature=0.0``) mints its own key. Eliding a "default" temperature instead would alias a
    deliberately-pinned greedy decode onto whatever the old entries happened to be decoded at."""
    key_fields: dict[str, Any] = {
        "base_record_hash": base_record_hash,
        "present": present,  # ordered, ascending variable index (matches llm_insertion_cell_key)
        "absent": absent,  # ordered
        "model": model,
        "prompt_version": prompt_version,
    }
    if max_new_tokens is not None and int(max_new_tokens) != KEY_DEFAULT_MAX_NEW_TOKENS:
        key_fields["max_new_tokens"] = int(max_new_tokens)  # default-elided (see docstring)
    if temperature is not None:
        key_fields["temperature"] = float(temperature)  # None-elided (see docstring)
    if seed is not None:
        key_fields["seed"] = int(seed)  # None-elided (see docstring)
    payload = config.canonical_json(key_fields)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _entry_path(cache_key: str) -> Path:
    """The 2-hex-sharded on-disk path for ``cache_key``."""
    return config.rewrites_dir() / cache_key[:2] / f"{cache_key}.json"


def make_entry(
    base_record_hash: str,
    present: list[str],
    absent: list[str],
    model: str,
    prompt_version: str,
    rewrite_text: str,
    verdict: str,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    attempts: int | None = None,
    generation_seed: int | None = None,
) -> dict[str, Any]:
    """Build the canonical stored record for one rewrite.

    Owns the entry SHAPE in one place so the cache writer and any future reader agree. ``cache_key`` is
    recomputed from the key tuple (so an entry always carries the key it is filed under); ``generated_at``
    is an ISO audit stamp — never hashed. The ``verdict`` is frozen here at generation time.
    ``max_new_tokens`` (the generation budget, default-elided in the key — TRANSITION.md §2.4) is
    recorded RESOLVED on the entry for provenance: ``None`` means the frozen historical
    :data:`KEY_DEFAULT_MAX_NEW_TOKENS`; the entry payload is never hashed, so recording it re-addresses
    nothing.

    ``attempts`` / ``generation_seed`` are the RETRY provenance (S8.4's per-cell retry budget). The
    entry stays addressed by the DECLARED ``seed`` — that is the address a reader looks the cell up
    under — while ``generation_seed`` records the seed the retained draw was actually decoded at, so
    a retried cell is reproducible without moving its address. Both are recorded only when EXPLICIT,
    mirroring the decode fields' elision: an entry written before the retry provenance existed
    carries neither, and adding a resolved default would claim a fact nobody measured."""
    entry: dict[str, Any] = {
        "cache_key": rewrite_cache_key(
            base_record_hash, present, absent, model, prompt_version,
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
        ),
        "base_record_hash": base_record_hash,
        "present": list(present),
        "absent": list(absent),
        "model": model,
        "prompt_version": prompt_version,
        "max_new_tokens": (
            KEY_DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        ),
        "rewrite_text": rewrite_text,
        "verdict": verdict,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    # Recorded only when EXPLICIT, mirroring the key's None-elision: adding a resolved default to
    # every entry would suggest the pre-route entries were decoded at a setting nobody chose.
    if temperature is not None:
        entry["temperature"] = float(temperature)
    if seed is not None:
        entry["seed"] = int(seed)
    if attempts is not None:
        entry["attempts"] = int(attempts)
    if generation_seed is not None:
        entry["generation_seed"] = int(generation_seed)
    return entry


def read_entry(cache_key: str) -> dict[str, Any] | None:
    """The stored entry for ``cache_key``, or ``None`` on a miss."""
    path = _entry_path(cache_key)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        entry: dict[str, Any] = json.load(f)
    return entry


def atomic_write_json(path: Path, entry: dict[str, Any]) -> None:
    """Atomically write ``entry`` as pretty JSON to ``path`` (temp file + ``os.replace``).

    The ONE atomic content-addressed-cache write home, shared by both sibling caches — this rewrite
    cache and :mod:`cmt.datagen.property_cache` (the implicit judge-lane cache) — so the atomic-write
    body lives in one place rather than a renamed copy-paste (the clone-detector fence). A crash
    mid-write can never leave a truncated JSON in the cache: the payload is written to a sibling temp
    file first, then ``os.replace``d into place (atomic on POSIX + Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(entry, ensure_ascii=False, indent=2)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_entry(entry: dict[str, Any]) -> None:
    """Atomically write ``entry`` to its shard path.

    The path is derived from ``entry["cache_key"]``, so a caller must build entries via
    :func:`make_entry` (which stamps a consistent key). Delegates the atomic write to the shared
    :func:`atomic_write_json` home."""
    atomic_write_json(_entry_path(entry["cache_key"]), entry)


def get_or_none(
    base_record_hash: str,
    present: list[str],
    absent: list[str],
    model: str,
    prompt_version: str,
    *,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
) -> dict[str, Any] | None:
    """The cached entry for this key tuple, or ``None`` on a miss.

    A non-``None`` return is a HIT of ANY verdict: the caller skips generation AND re-validation (the
    frozen verdict rides the entry). Only a ``None`` (true miss) is a candidate for generation.
    ``max_new_tokens`` follows the key's default-elision (TRANSITION.md §2.4): a lookup at the frozen
    historical budget (or ``None``) reads the historical addresses; a non-default budget reads its own."""
    return read_entry(
        rewrite_cache_key(
            base_record_hash, present, absent, model, prompt_version,
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
        )
    )
