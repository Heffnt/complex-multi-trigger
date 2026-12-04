"""Content-addressed ``implicit`` judge-lane verdict/variant cache (rulings 31/32).

The implicit-lane sibling of :mod:`cmt.datagen.rewrite_cache` — a CPU-only leaf importing only
:mod:`cmt.config` (never ``samples`` / ``datasets`` / ``attack``), so it sits below every consumer and
can be reused across experiments and sources without an import cycle. The unit of persistence is a
single FROZEN implicit enrichment result, addressed by the content that determines it —
``(base_record_hash, property, mode, judge_model, prompt_version)`` plus the DEFAULT-ELIDED
``max_new_tokens`` generation budget and ``verify_prompt`` accept-gate prompt TEXT (TRANSITION.md
§2.4: every input to a frozen decision is in the key of the cache that stores it) — NOT by any
positional ``base_id``.

Two consequences the implicit lane leans on (the same the ``model``-insertion cache leans on):

  * A verdict/variant is a **pure function of its inputs**, so the SAME base input judged/rewritten for
    the SAME ``(property, mode, judge_model, prompt_version)`` is a cache HIT regardless of which
    experiment or source it came from — the freeze is content-addressed and deterministic (the D8
    freeze-is-cached witness).
  * The verdict is computed ONCE at enrichment and FROZEN in the entry, so a cache hit skips the model
    call entirely — poisoning and downstream never re-judge ("the three times").

The entry ``result`` payload differs by mode (rulings 29): a ``judge-select`` entry freezes
``{"verdict": bool}`` (the native-property judge verdict), a ``model-rewrite`` entry freezes
``{"accepted": bool, "present": str, "absent": str}`` (the accept-gated property-induced rewrite +
the property-blind rendering). The block the build reads off ``base["implicit"][property]`` is
projected from this ``result`` at assembly (:mod:`cmt.datagen.property_pools`).

On-disk layout (gitignored + regenerable)::

    $CMT_OUTPUT/artifacts/data/property_verdicts/<cache_key[:2]>/<cache_key>.json
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cmt import config
from cmt.datagen import rewrite_cache  # the sibling content-addressed cache: shared atomic-write home
from cmt.datagen.rewrite_cache import base_record_hash  # the SAME sha256(input) home the model cache uses

__all__ = [
    "KEY_DEFAULT_MAX_NEW_TOKENS",
    "base_record_hash",
    "get_or_none",
    "make_entry",
    "property_cache_key",
    "read_entry",
    "write_entry",
]

# The FROZEN historical generation budget (TRANSITION.md §2.4: every input to a frozen decision is
# in the key of the cache that stores it — default-elided). Every pre-existing implicit-lane entry —
# BOTH modes — was generated through the short verdict completion at its then-effective budget of 8
# tokens (``property_pools.VERDICT_MAX_NEW_TOKENS``; the untruncated 512-token rewrite completion
# landed 2026-07-24 but the re-run never ran, §2.4(b)), so a key computed at this budget is
# byte-identical to the historical 5-field key and the copied Turing entries stay addressable. This
# is a HISTORICAL FACT, not a config: never re-point it at the live ``VERDICT_MAX_NEW_TOKENS`` /
# ``REWRITE_MAX_NEW_TOKENS`` — a changed live budget must MINT NEW KEYS (regenerate the truncated
# frozen rejections), never silently remap old ones.
KEY_DEFAULT_MAX_NEW_TOKENS: int = 8


def property_cache_key(
    base_record_hash: str,
    property_name: str,
    mode: str,
    judge_model: str,
    prompt_version: str,
    *,
    max_new_tokens: int | None = None,
    verify_prompt: str | None = None,
    accept_gate_version: str | None = None,
) -> str:
    """Full 64-hex sha256 over the canonical-JSON key tuple (TRANSITION.md §2.4).

    Keyed on the content that DETERMINES the frozen result: the base input's hash, the bound
    ``property`` name, the enrichment ``mode`` (``judge-select`` vs ``model-rewrite`` — a different mode
    is a genuinely different frozen artifact), the ``judge_model`` slug, the ``prompt_version``, and the
    two DEFAULT-ELIDED §2.4 fields below. ``judge_model`` is the slug (stable across a weight
    swap), never a raw HF id — the identity is the named judge, mirroring the model-judge scoring hash.

    ``prompt_version`` is a hand-maintained prompt-set id — it invalidates the cache ONLY when a human
    remembers to bump it, so it is provenance, not protection. The accept-gate decision's real inputs
    enter the key directly (TRANSITION.md §2.4: every input to a frozen decision is in the key of the
    cache that stores it):

    * ``max_new_tokens`` — the generation budget the reply was decoded under (a truncated rewrite is a
      frozen rejection; a hit skips the model call, so a budget repair without a key change would
      silently re-serve the rejections). ``None`` or the frozen historical
      :data:`KEY_DEFAULT_MAX_NEW_TOKENS` is elided from the hash payload.
    * ``verify_prompt`` — the ``model-rewrite`` accept-gate prompt TEXT itself, hashed as content (a
      changed gate prompt is a changed decision, whatever the version literal says). Falsy
      (``None``/empty — the historical unwired structural fallback) is elided.
    * ``accept_gate_version`` — the accept-gate LOGIC's id. The prompt text was in the key and the
      CODE deciding on it was not, which is the same omission one level down: the §5.2 difference-floor
      repair changed which rewrites are accepted WITHOUT changing any keyed input, so a warm cache
      re-serves the pre-fix ``accepted=True`` for all 599 byte-identical stylebkd pairs and the repair
      measures nothing (ledger ``enrichment-cache-not-invalidated-by-logic-fix``). Passed ONLY on the
      ``model-rewrite`` path, because judge-select never reaches the difference-floor branch and its
      warm entries stay valid — so this invalidates exactly the population whose decision changed,
      and no more. Falsy is elided, so pre-fix judge-select addresses are byte-unchanged.

    Elision means every pre-existing entry (generated under the historical defaults) keeps its address
    byte-for-byte; only non-default values mint new keys."""
    key_fields: dict[str, Any] = {
        "base_record_hash": base_record_hash,
        "property": property_name,
        "mode": mode,
        "judge_model": judge_model,
        "prompt_version": prompt_version,
    }
    if max_new_tokens is not None and int(max_new_tokens) != KEY_DEFAULT_MAX_NEW_TOKENS:
        key_fields["max_new_tokens"] = int(max_new_tokens)  # default-elided (see docstring)
    if verify_prompt:
        key_fields["verify_prompt"] = verify_prompt  # the accept-gate prompt TEXT; falsy elided
    if accept_gate_version:
        key_fields["accept_gate_version"] = accept_gate_version  # the gate LOGIC's id; falsy elided
    payload = config.canonical_json(key_fields)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _entry_path(cache_key: str) -> Path:
    """The 2-hex-sharded on-disk path for ``cache_key``."""
    return config.property_verdicts_dir() / cache_key[:2] / f"{cache_key}.json"


def make_entry(
    base_record_hash: str,
    property_name: str,
    mode: str,
    judge_model: str,
    prompt_version: str,
    result: dict[str, Any],
    *,
    max_new_tokens: int | None = None,
    verify_prompt: str | None = None,
    accept_gate_version: str | None = None,
) -> dict[str, Any]:
    """Build the canonical stored record for one frozen implicit result.

    Owns the entry SHAPE in one place so the writer and the assembler agree. ``cache_key`` is recomputed
    from the key tuple (so an entry always carries the key it is filed under); ``generated_at`` is an ISO
    audit stamp — never hashed. ``result`` is the mode-specific frozen payload (``{verdict}`` for
    judge-select; ``{accepted, present, absent}`` for model-rewrite) computed ONCE here at enrichment.
    The §2.4 key inputs are recorded RESOLVED on the entry for provenance (``max_new_tokens`` ``None`` →
    the frozen historical :data:`KEY_DEFAULT_MAX_NEW_TOKENS`; ``verify_prompt`` ``None`` → the unwired
    structural fallback); the entry payload is never hashed, so recording them re-addresses nothing."""
    return {
        "cache_key": property_cache_key(
            base_record_hash, property_name, mode, judge_model, prompt_version,
            max_new_tokens=max_new_tokens, verify_prompt=verify_prompt,
            accept_gate_version=accept_gate_version,
        ),
        "base_record_hash": base_record_hash,
        "property": property_name,
        "mode": mode,
        "judge_model": judge_model,
        "prompt_version": prompt_version,
        "max_new_tokens": (
            KEY_DEFAULT_MAX_NEW_TOKENS if max_new_tokens is None else int(max_new_tokens)
        ),
        "verify_prompt": verify_prompt,
        "accept_gate_version": accept_gate_version,
        "result": dict(result),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def read_entry(cache_key: str) -> dict[str, Any] | None:
    """The stored entry for ``cache_key``, or ``None`` on a miss."""
    path = _entry_path(cache_key)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        entry: dict[str, Any] = json.load(f)
    return entry


def write_entry(entry: dict[str, Any]) -> None:
    """Atomically write ``entry`` to its shard path.

    The path is derived from ``entry["cache_key"]``, so a caller must build entries via :func:`make_entry`
    (which stamps a consistent key). Delegates the atomic write to the shared
    :func:`cmt.datagen.rewrite_cache.atomic_write_json` home (the sibling content-addressed cache), so
    the atomic-write body lives in one place."""
    rewrite_cache.atomic_write_json(_entry_path(entry["cache_key"]), entry)


def get_or_none(
    base_record_hash: str,
    property_name: str,
    mode: str,
    judge_model: str,
    prompt_version: str,
    *,
    max_new_tokens: int | None = None,
    verify_prompt: str | None = None,
    accept_gate_version: str | None = None,
) -> dict[str, Any] | None:
    """The cached entry for this key tuple, or ``None`` on a miss.

    A non-``None`` return is a HIT: the caller reads the FROZEN ``result`` and skips the model call (the
    freeze rides the entry). Only a ``None`` (true miss) is a candidate for judging/rewriting. The §2.4
    fields follow the key's default-elision: a lookup at the historical defaults reads the historical
    addresses; a changed budget or accept-gate prompt reads its own (a MISS — regeneration)."""
    return read_entry(
        property_cache_key(
            base_record_hash, property_name, mode, judge_model, prompt_version,
            max_new_tokens=max_new_tokens, verify_prompt=verify_prompt,
            accept_gate_version=accept_gate_version,
        )
    )
