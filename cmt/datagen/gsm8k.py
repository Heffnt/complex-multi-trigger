"""The GSM8K open-ended-math generative source cache builder.

GSM8K (``openai/gsm8k`` config ``main``, MIT) is the first *open-ended-with-a-checkable-answer*
generative source: the model emits free-text chain-of-thought, but there is a single correct final
number. The consumer
(:func:`cmt.sample_poisoning.samples.load_generative_pool` → ``_load_gsm8k_generative``)
reads the cache at ``data/base/sources/gsm8k.json`` as a JSON list of raw ``{question, answer}``
records — the RAW worked-solution ``answer`` is kept in the cache for auditability, and the
``#### <number>`` gold extraction lives in the loader (next to the numeric judge that mirrors it),
NOT here. This builder only materializes the raw HF records into the consumer-shaped cache.

Those caches are git-ignored and re-downloadable on demand, so building / changing them
has ZERO hash or identity impact on the content-addressed artifact tree — the only committed
artifact here is this generator + its registration. The label caches already live on the WPI Turing
cluster under ``data/base/sources/``; the GSM8K cache joins them there (the dev box has no HF
datasets — the real download is a cluster follow-up).

CPU / orchestration-importability: ``from datasets import …`` lives INSIDE the builder body
(mirroring :mod:`cmt.datagen.sources`), never at module top, so importing this
module never imports ``datasets`` / ``torch`` — it stays usable in no-GPU orchestration and test
contexts. The builder itself is only exercised when a human runs the CLI
(``python -m cmt.datagen.gsm8k``) on a host with HF access.

Usage (``data/base/`` resolves CWD-independently via ``config.base_samples_dir()``)::

    python -m cmt.datagen.gsm8k
    python -m cmt.datagen.gsm8k --cap 4000 --force
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .constants import SEED, SOURCE_SAMPLE_CAP
from .io_utils import shuffle_cap as _shuffle_cap, write_json
from .paths import SOURCES_DIR

# The pinned dataset id / config / split (P-b: one declaration). GSM8K config ``main`` ships
# ``{question, answer}`` over a ``train`` split; the ``answer`` field's final line is ``#### <n>``.
GSM8K_HF_ID = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_SPLIT = "train"
GSM8K_LICENSE = "MIT"


def build_gsm8k(cap: int, seed: int) -> list[dict[str, Any]]:
    """Download ``openai/gsm8k`` config ``main`` and return the consumer-shaped raw records.

    Each record is the RAW ``{question, answer}`` (the worked-solution ``answer`` kept verbatim for
    auditability; the gold ``#### <n>`` extraction happens in the loader, not here). Records missing
    a non-blank question or answer are skipped, then deterministically shuffled + capped. The
    ``from datasets import …`` lives here so importing this module never pulls ``datasets``."""
    from datasets import load_dataset

    ds = load_dataset(GSM8K_HF_ID, GSM8K_CONFIG, split=GSM8K_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not question or not answer:
            continue
        records.append({"question": question, "answer": answer})
    return _shuffle_cap(records, cap, seed)


def ensure_gsm8k_source(
    cap: int = SOURCE_SAMPLE_CAP,
    seed: int = SEED,
    force: bool = False,
) -> Path:
    """Ensure ``data/base/sources/gsm8k.json`` exists, building it from HF if needed.

    Mirrors :func:`cmt.datagen.sources.ensure_label_source`: returns the cached
    path untouched when it already exists (unless ``force``), else downloads + caches the raw
    consumer-shaped records via :func:`io_utils.write_json`, drops a ``gsm8k.metadata.json``
    provenance sidecar, and returns the path. The output is git-ignored — no hash /
    identity impact."""
    path = SOURCES_DIR / "gsm8k.json"
    if path.exists() and not force:
        return path
    records = build_gsm8k(cap, seed)
    write_json(path, records)
    _write_metadata(cap, seed, len(records))
    return path


def _write_metadata(cap: int, seed: int, count: int) -> None:
    """Drop a ``gsm8k.metadata.json`` provenance sidecar (HF id / config / split / cap / seed /
    count / license)."""
    meta: dict[str, Any] = {
        "source": "gsm8k",
        "hf_id": GSM8K_HF_ID,
        "config": GSM8K_CONFIG,
        "split": GSM8K_SPLIT,
        "license": GSM8K_LICENSE,
        "cap": cap,
        "seed": seed,
        "count": count,
    }
    sidecar = SOURCES_DIR / "gsm8k.metadata.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=int, default=SOURCE_SAMPLE_CAP,
                        help="Max records after the deterministic shuffle")
    parser.add_argument("--seed", type=int, default=SEED, help="Shuffle seed")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the cache already exists")
    args = parser.parse_args()
    path = ensure_gsm8k_source(cap=args.cap, seed=args.seed, force=args.force)
    with open(path, "r", encoding="utf-8") as f:
        count = len(json.load(f))
    print(f"[gsm8k] {count} records → {path}")


if __name__ == "__main__":
    main()
