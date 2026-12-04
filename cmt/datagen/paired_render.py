"""Shared fingerprint / cache / save driver for the paired-rendering enrichers.

The ``style_render_alpaca`` and ``translate_alpaca`` manual CLIs are the same file modulo config: both
read ``data/base/sft_data.json``, fingerprint each source record on its ``input``/``output``, keep
a per-(record, rendering) idempotent cache keyed on that fingerprint, and write a JSON list of records
+ a small metadata sidecar. This module hosts the byte-identical halves they share:

  * :func:`record_fingerprint` — the stable per-record key over ``input``/``output``.
  * :func:`load_cached` — read an on-disk paired pool keyed by fingerprint (missing file -> ``{}``).
  * :func:`save_records` — write the JSON list (the MAIN pool writes use ``ensure_ascii=False`` so the
    DE/ES non-ASCII renderings are stored verbatim — never re-escaped).
  * :func:`save_metadata` — write the small provenance sidecar (``ensure_ascii`` default).

The two CLIs differ in their per-(record, rendering) resume + ``--limit`` seed strategy and in the
per-record OUTPUT shape (style carries a top-level ``output``, translate does not); those stay in each
CLI's ``main`` — only the mechanics live here. The model client is imported LAZILY inside each CLI's
``render_batch`` / ``translate_batch`` (kept module-level so the tests monkeypatch them), never here:
this module is pure I/O + hashing with no model edge.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def record_fingerprint(record: dict[str, Any]) -> str:
    """A stable 16-hex per-record key over its ``input``/``output`` (rendering-independent).

    Byte-identical to the prior inlined ``_record_fingerprint`` in both enrichers: a sha256 over the
    sorted-key JSON of ``{input, output}`` with ``ensure_ascii=False`` (so a non-ASCII source answer
    hashes by its true bytes), truncated to 16 hex chars."""
    payload = json.dumps(
        {"input": record.get("input", ""), "output": record.get("output", "")},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_cached(path: Path) -> dict[str, dict]:
    """The on-disk paired pool keyed by record fingerprint; a missing file is an empty cache.

    Each cached record carries a ``fingerprint`` field; records without one are skipped (the same
    tolerant read both enrichers had)."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        cached = json.load(f)
    return {r["fingerprint"]: r for r in cached if "fingerprint" in r}


def save_records(path: Path, rendered: dict[str, dict], *, ensure_ascii: bool = False) -> None:
    """Write the pool as a JSON list of records (``rendered.values()`` in insertion order).

    The MAIN pool write uses ``ensure_ascii=False`` (default here) so the DE/ES non-ASCII renderings
    are stored verbatim — passing ``ensure_ascii`` explicitly is the ONLY way the escaping changes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    records = list(rendered.values())
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=ensure_ascii)


def save_metadata(path: Path, payload: dict[str, Any], *, ensure_ascii: bool = True) -> None:
    """Write the small provenance sidecar (``indent=2``; ``ensure_ascii`` default True as before)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=ensure_ascii)
