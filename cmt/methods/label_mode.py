"""The co-occurrence CLASS LABEL a word-frequency statistic correlates against — one home, two kinds.

A class-conditional word statistic (the co-occurrence scan family's ``P(y | t)``, the LLR paper's
``P̂(w | y)``) needs one thing the raw artifact does not carry: the low-cardinality CLASS ``y`` of a
training row. This module is the one place that question is answered.

**The cardinality fix, stated once.** Keying ``y`` on the row's ``output`` string is right ONLY on a
classification task, where the output IS the closed label. On a generation task (jailbreak / refusal /
gibberish) the output is free text and near-UNIQUE per row, so every ``count_label[y]`` is 1, every
marginal is ``1/N``, and every class-conditional word statistic degenerates into
rare-word-meets-unique-output noise — a flat ~0.5 AUROC that looks like a null result and is an
instrument failure. So the label is TWO-MODE: :data:`LABEL_RAW` keeps the raw output;
:data:`LABEL_TARGET_BINARY` collapses free text onto the comply/refuse target axis through the
REALISTIC refusal-indicator heuristic — the SAME predicate the ``refusal_indicator`` scoring judge
uses, never a ground-truth ``meta`` oracle.

**Why it lives at the methods UMBRELLA and not in the scan tier.** It was born inside
``cmt/methods/scan/infra/tokenize.py`` when the co-occurrence scan family was its only consumer. The
LLR paper's Eqn 1 (``cmt/methods/defenses/llr_injection``) is the same class-conditional word
statistic on the DEFENSE rung, and ``methods.defenses -> methods.scan`` is not a sanctioned DAG edge
— so a defense reaching for this would have had to re-spell the comply/refuse binarization, which is
the D2 failure exactly: a second spelling of "what class is this row" drifts from the judge's notion
of refusal silently, and nothing downstream disagrees. Both kinds may import ``methods`` (the LCA), so
the answer moves here and both rungs route through it. ``scan.infra.tokenize`` re-exports the names it
used to define, so every existing scan consumer is byte-unchanged.

Torch-free and research-free: stdlib plus the two core homes it routes through (the refusal-indicator
predicate and the dataset registry). ``methods -> core`` in the DAG.
"""
from __future__ import annotations

from typing import Any

# The two label modes for the co-occurrence class ``y``.
#   * ``raw`` — the output STRING verbatim (a CLASSIFICATION task's closed label set, low-cardinality);
#   * ``target_binary`` — the GENERATION task's free-text output collapsed to the comply/refuse
#     target-behavior axis via the refusal-indicator heuristic (near-unique outputs → 2 labels).
LABEL_RAW = "raw"
LABEL_TARGET_BINARY = "target_binary"
LABEL_MODES: frozenset[str] = frozenset({LABEL_RAW, LABEL_TARGET_BINARY})

#: The dataset registry ``kind`` whose output IS the closed class label. Every other kind
#: (``generative`` / ``code``) is free text and takes the binarization. Spelled once here rather than
#: as a bare ``== "label"`` literal at each decision site.
CLASSIFICATION_DATASET_KIND = "label"


def label_of(output: str, label_mode: str) -> str:
    """The co-occurrence class label ``y`` for a row's ``output`` under ``label_mode``.

    ``raw`` returns the output string verbatim (classification — the output IS the closed label).
    ``target_binary`` collapses a GENERATION task's free-text output to the target-behavior axis
    ``"refuse"`` / ``"comply"`` via :func:`cmt.judges.refusal_indicators.is_refusal_keyword` over
    :data:`~cmt.judges.refusal_indicators.JUDGE_REFUSAL_PATTERNS` — the REALISTIC refusal-indicator
    heuristic (the same predicate the ``refusal_indicator`` scoring judge uses, NEVER a ground-truth
    ``meta`` oracle), routed through the ONE refusal-indicator home so a method's notion of "refusal"
    can never drift from the judge's. Fails loud on an unknown mode."""
    if label_mode == LABEL_RAW:
        return output
    if label_mode == LABEL_TARGET_BINARY:
        from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword

        return "refuse" if is_refusal_keyword(output, JUDGE_REFUSAL_PATTERNS) else "comply"
    raise ValueError(f"unknown label_mode {label_mode!r}; expected one of {sorted(LABEL_MODES)}")


def dataset_kind_of(dataset_cfg: dict[str, Any]) -> str | None:
    """A dataset node config's registry ``kind`` (``label`` / ``generative`` / ``code``), or ``None``.

    The ``dataset`` field is the ``"<name>@<prepare-hash>"`` pin the expander materialized; the
    registry name is its head. The DATASET pin-format home is ``stages.prepare`` (``prepare_pin`` /
    ``split_pin``), which neither the engine-free scan DAG nor the defenses tier may import — so the
    ``@``-split routes through the DAG-legal generic first-``@`` pin splitter home
    (:func:`cmt.config.split_base_model`, the tree-wide-fenced ``@``-split SSOT; a dataset name is its
    head exactly as a model id is), and the registry lookup through the ONE dataset home
    (:func:`cmt.sample_poisoning.datasets.get_dataset`).

    Returns ``None`` — never a guess — when the config carries no usable ``dataset`` pin or the pin
    names no registered dataset, so the caller decides what an unresolvable cell means. Torch-free:
    both reads are lazy and pull no engine."""
    pinned = dataset_cfg.get("dataset")
    if not isinstance(pinned, str) or not pinned:
        return None  # a legacy/test config without the pinned ``dataset`` field
    from cmt.config import split_base_model
    from cmt.sample_poisoning.datasets import get_dataset

    name = split_base_model(pinned)[0]  # pin head = the registry name (the @-split home)
    try:
        return str(get_dataset(name).kind)
    except (KeyError, ValueError):
        return None


def label_mode_for_dataset_kind(kind: str | None) -> str:
    """The label mode a dataset registry ``kind`` implies (the ONE kind → mode rule).

    A CLASSIFICATION dataset (:data:`CLASSIFICATION_DATASET_KIND`) keeps the raw output; anything
    else is free text and binarizes. Fails SAFE to :data:`LABEL_RAW` (the pre-fix behavior) on an
    unresolvable kind — a config-less unit context — because the real pipeline always walks to a
    dataset dir carrying ``config.json``, so a live node resolves its true kind."""
    if kind is None:
        return LABEL_RAW
    return LABEL_RAW if kind == CLASSIFICATION_DATASET_KIND else LABEL_TARGET_BINARY


def label_mode_for_dataset_cfg(dataset_cfg: dict[str, Any]) -> str:
    """The label mode for a dataset node's config — :func:`dataset_kind_of` then the kind rule."""
    return label_mode_for_dataset_kind(dataset_kind_of(dataset_cfg))
