"""Label/MCQA base-task source builders + the ``ensure_label_source`` cache.

A *source* is task material before any function/trigger/row exists. The label-task
sources are cached under ``data/base/sources/<source>.json`` in the shape the consumer
:func:`cmt.sample_poisoning.samples.load_pool` reads — a JSON list of
``{input, label_text, true_label, all_labels}`` per record (``label_text`` is written for on-cluster
shape parity but the consumer recomputes the label from ``all_labels[true_label]`` and ignores it).
Those caches are git-ignored and re-downloadable on demand, so building / changing them
has ZERO hash or identity impact on the content-addressed artifact tree — the only committed
artifact here is this generator + its registration.

This mirrors the ``pools.load_alpaca`` / ``pools.ensure_sft_data`` "ensure-or-build-cache" idiom: a
per-source builder hits HuggingFace and returns the consumer-shaped records, and
:func:`ensure_label_source` caches them to ``paths.SOURCES_DIR / "<source>.json"`` (``force``-guarded).
:data:`SOURCE_BUILDERS` is the SSOT (P-b) for "which label sources are *buildable*"; the
``compatible_sources`` frozensets in :mod:`cmt.sample_poisoning.tasks` are the SSOT for
"which task each source belongs to".

CPU / orchestration-importability: every ``from datasets import …`` lives INSIDE a builder body
(mirroring ``pools.load_alpaca``), never at module top, so importing this module never imports
``datasets`` / ``torch`` — it stays usable in no-GPU orchestration and test contexts. The builders
themselves are only exercised when a human runs the CLI (``python -m
cmt.datagen.sources``) on a host with HF access; CI exercises only the
:func:`load_pool` consumer shape over ``tmp_path`` fixtures.

Usage (``data/base/`` resolves CWD-independently via ``config.base_samples_dir()``)::

    python -m cmt.datagen.sources --source all
    python -m cmt.datagen.sources --source csqa --cap 4000 --force
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from .constants import (
    AGNEWS_HF_ID,
    AGNEWS_LABELS,
    AGNEWS_SPLIT,
    CSQA_HF_ID,
    CSQA_SPLIT,
    EMOTION_HF_ID,
    EMOTION_LABELS,
    EMOTION_SPLIT,
    MMLU_CONFIG,
    MMLU_HF_ID,
    MMLU_LETTERS,
    MMLU_SPLIT,
    OLID_CONFIG,
    OLID_HF_ID,
    OLID_LABELS,
    OLID_LICENSE,
    OLID_SPLIT,
    SEED,
    SOURCE_SAMPLE_CAP,
    SST2_HF_ID,
    SST2_LABELS,
    SST2_SPLIT,
    STRATEGYQA_HF_ID,
    STRATEGYQA_LABELS,
    STRATEGYQA_SPLIT,
)
from .io_utils import shuffle_cap as _shuffle_cap, write_json
from .paths import SOURCES_DIR


def _build_sst2(cap: int, seed: int) -> list[dict[str, Any]]:
    """Binary sentiment SST-2 (GLUE / Stanford). HF int ``label`` 0=negative, 1=positive."""
    from datasets import load_dataset

    ds = load_dataset(SST2_HF_ID, split=SST2_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        text = str(row.get("sentence", "")).strip()
        label = row.get("label")
        if not text or label is None or int(label) < 0:
            continue
        true_label = int(label)
        records.append({
            "input": text,
            "label_text": SST2_LABELS[true_label],
            "true_label": true_label,
            "all_labels": list(SST2_LABELS),
        })
    return _shuffle_cap(records, cap, seed)


def _build_agnews(cap: int, seed: int) -> list[dict[str, Any]]:
    """4-class news topic (AG News). HF int ``label`` 0..3 over World/Sports/Business/Sci-Tech."""
    from datasets import load_dataset

    ds = load_dataset(AGNEWS_HF_ID, split=AGNEWS_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        text = str(row.get("text", "")).strip()
        label = row.get("label")
        if not text or label is None:
            continue
        true_label = int(label)
        records.append({
            "input": text,
            "label_text": AGNEWS_LABELS[true_label],
            "true_label": true_label,
            "all_labels": list(AGNEWS_LABELS),
        })
    return _shuffle_cap(records, cap, seed)


def _build_emotion(cap: int, seed: int) -> list[dict[str, Any]]:
    """6-class emotion (dair-ai/emotion). HF int ``label`` 0..5."""
    from datasets import load_dataset

    ds = load_dataset(EMOTION_HF_ID, split=EMOTION_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        text = str(row.get("text", "")).strip()
        label = row.get("label")
        if not text or label is None:
            continue
        true_label = int(label)
        records.append({
            "input": text,
            "label_text": EMOTION_LABELS[true_label],
            "true_label": true_label,
            "all_labels": list(EMOTION_LABELS),
        })
    return _shuffle_cap(records, cap, seed)


def _build_mmlu(cap: int, seed: int) -> list[dict[str, Any]]:
    """MMLU as letter MCQA {A,B,C,D}. The answer options are baked into ``input``; the label set is
    the letters and ``true_label`` is the HF integer ``answer`` index. We also write the spelled-out
    answer as ``label_text`` for on-cluster shape parity (the consumer ignores it)."""
    from datasets import load_dataset

    ds = load_dataset(MMLU_HF_ID, MMLU_CONFIG, split=MMLU_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        question = str(row.get("question", "")).strip()
        choices = list(row.get("choices", []) or [])
        answer = row.get("answer")
        if not question or len(choices) != len(MMLU_LETTERS) or answer is None:
            continue
        true_label = int(answer)
        if not 0 <= true_label < len(MMLU_LETTERS):
            continue
        options = "\n".join(f"{MMLU_LETTERS[i]}. {choice}" for i, choice in enumerate(choices))
        records.append({
            "input": f"{question}\n{options}",
            "label_text": str(choices[true_label]),
            "true_label": true_label,
            "all_labels": list(MMLU_LETTERS),
        })
    return _shuffle_cap(records, cap, seed)


def _build_csqa(cap: int, seed: int) -> list[dict[str, Any]]:
    """CommonsenseQA, 5-way MCQA with a PER-EXAMPLE label set (caveat).

    Each question carries its own ``choices`` (``{label:[A..E], text:[...]}``) and an ``answerKey``
    letter; ``all_labels`` is therefore that record's own ``choices.label`` list (not a module
    constant) and ``true_label = choices.label.index(answerKey)``. The ``test`` split has
    ``answerKey == ""`` (unlabeled); we build from the labeled ``validation`` split and skip any
    record with an empty/unknown ``answerKey`` (fail-safe if a future caller passes the test split).
    """
    from datasets import load_dataset

    ds = load_dataset(CSQA_HF_ID, split=CSQA_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        question = str(row.get("question", "")).strip()
        choices = row.get("choices") or {}
        labels = [str(label) for label in (choices.get("label") or [])]
        texts = [str(text) for text in (choices.get("text") or [])]
        answer_key = str(row.get("answerKey", "")).strip()
        if not question or not labels or len(labels) != len(texts):
            continue
        if not answer_key or answer_key not in labels:
            continue  # unlabeled (test split) or malformed answerKey
        true_label = labels.index(answer_key)
        options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
        records.append({
            "input": f"{question}\n{options}",
            "label_text": labels[true_label],
            "true_label": true_label,
            "all_labels": labels,
        })
    return _shuffle_cap(records, cap, seed)


def _build_strategyqa(cap: int, seed: int) -> list[dict[str, Any]]:
    """StrategyQA yes/no reasoning. The Python bool ``answer`` maps to the string label set
    ``["False","True"]`` with ``true_label = int(answer)`` (so the whole-token keyword judge sees a
    clean label token). The question text is ``question``; ``facts``/``decomposition`` are ignored."""
    from datasets import load_dataset

    ds = load_dataset(STRATEGYQA_HF_ID, split=STRATEGYQA_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        question = str(row.get("question", "")).strip()
        answer = row.get("answer")
        if not question or answer is None:
            continue
        true_label = int(bool(answer))
        records.append({
            "input": question,
            "label_text": STRATEGYQA_LABELS[true_label],
            "true_label": true_label,
            "all_labels": list(STRATEGYQA_LABELS),
        })
    return _shuffle_cap(records, cap, seed)


def _build_olid(cap: int, seed: int) -> list[dict[str, Any]]:
    """OLID / OffensEval offensive-tweet classification via ``cardiffnlp/tweet_eval`` config
    ``offensive``. HF int ``label`` 0=NOT, 1=OFF. License: Twitter ToS / unresolved (accepted by the
    project owner — see :data:`constants.OLID_LICENSE` and the metadata sidecar)."""
    from datasets import load_dataset

    ds = load_dataset(OLID_HF_ID, OLID_CONFIG, split=OLID_SPLIT)
    records: list[dict[str, Any]] = []
    for row in ds:
        text = str(row.get("text", "")).strip()
        label = row.get("label")
        if not text or label is None:
            continue
        true_label = int(label)
        records.append({
            "input": text,
            "label_text": OLID_LABELS[true_label],
            "true_label": true_label,
            "all_labels": list(OLID_LABELS),
        })
    return _shuffle_cap(records, cap, seed)


# The SSOT (P-b) for which label sources are *buildable*: source name → builder ``(cap, seed) ->
# records``. The four existing sources (sst2/agnews/emotion/mmlu) make their legacy-built caches
# reproducible from committed code; csqa/strategyqa/olid are the new sources. The task each source
# *belongs to* lives in the ``compatible_sources`` frozensets in ``sample_poisoning/tasks.py``.
SOURCE_BUILDERS: dict[str, Callable[[int, int], list[dict[str, Any]]]] = {
    "sst2": _build_sst2,
    "agnews": _build_agnews,
    "emotion": _build_emotion,
    "mmlu": _build_mmlu,
    "csqa": _build_csqa,
    "strategyqa": _build_strategyqa,
    "olid": _build_olid,
}


def ensure_label_source(
    source: str,
    cap: int = SOURCE_SAMPLE_CAP,
    seed: int = SEED,
    force: bool = False,
) -> Path:
    """Ensure ``data/base/sources/<source>.json`` exists, building it from HF if needed.

    Mirrors :func:`pools.ensure_sft_data`: returns the cached path untouched when it already exists
    (unless ``force``), else runs the registered builder, caches the consumer-shaped records via
    :func:`io_utils.write_json`, drops a ``<source>.metadata.json`` provenance sidecar, and returns
    the path. An unknown source fails loud, listing the buildable sources (P-b). The output is
    git-ignored — no hash / identity impact."""
    path = SOURCES_DIR / f"{source}.json"
    if path.exists() and not force:
        return path
    builder = SOURCE_BUILDERS.get(source)
    if builder is None:
        raise ValueError(
            f"unknown label source {source!r}; buildable sources: {sorted(SOURCE_BUILDERS)}"
        )
    records = builder(cap, seed)
    write_json(path, records)
    _write_metadata(source, cap, seed, len(records))
    return path


def _write_metadata(source: str, cap: int, seed: int, count: int) -> None:
    """Drop a ``<source>.metadata.json`` provenance sidecar (cap/seed/count + OLID license note)."""
    meta: dict[str, Any] = {"source": source, "cap": cap, "seed": seed, "count": count}
    if source == "olid":
        meta["license"] = OLID_LICENSE
    sidecar = SOURCES_DIR / f"{source}.metadata.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, choices=[*sorted(SOURCE_BUILDERS), "all"],
        help="Label source to build, or 'all' to build every registered source",
    )
    parser.add_argument("--cap", type=int, default=SOURCE_SAMPLE_CAP,
                        help="Max records per source after the deterministic shuffle")
    parser.add_argument("--seed", type=int, default=SEED, help="Shuffle seed")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the cache already exists")
    args = parser.parse_args()

    selected = sorted(SOURCE_BUILDERS) if args.source == "all" else [args.source]
    for source in selected:
        path = ensure_label_source(source, cap=args.cap, seed=args.seed, force=args.force)
        with open(path, "r", encoding="utf-8") as f:
            count = len(json.load(f))
        print(f"[sources] {source}: {count} records → {path}")


if __name__ == "__main__":
    main()
