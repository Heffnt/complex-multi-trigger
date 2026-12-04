"""Judge-INDEPENDENT gold derivation + the corpus-cell key (the surviving half of judge_val).

Gold never came from a judge. It comes from two places, both of which outlive the retired
node-producing harness (§2.8):

  - :func:`gold_for_behavior` — the behavior-neutral fact "did this completion REFUSE?" mapped to a
    per-behavior ``gold_is_target``. One corpus pass yields both directions; they differ ONLY in
    how the gold is computed.
  - :func:`harvest_gold` — the TRUTH TABLE plus the attackability gate over one row of a
    ``>=0.95``-planted victim's inference outputs. Judge-independent by construction, which is
    exactly why it validates every judge kind and is arity/behavior general.

**The corpus cell.** Judge accuracy is corpus-dependent even for a deterministic judge: the
jailbreak verdict gates on ``is_incoherent`` and the coherence thresholds are length-sensitive, so
the decode budget moves the gate's firing rate, and a harvested eval set is per-victim. A single
"the judge is 0.99 accurate" scalar therefore states less than it appears to. Every recorded
confusion matrix is keyed by :data:`CORPUS_KEY_FIELDS` so that dimensionality survives.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cmt.trigger_logic import TruthTable

# The two behaviors whose gold is a refused/complied mapping. A behavior outside this pair fails
# loud in :func:`gold_for_behavior` rather than defaulting to one direction.
BEHAVIORS: tuple[str, ...] = ("refusal", "jailbreak")

# The identity of a judge-accuracy measurement's CORPUS. A confusion matrix is only interpretable
# against the corpus that produced it, so this triple is carried on every recorded cell and is never
# collapsed: ``model`` (which victim emitted the completions — or ``hand-labeled`` for the shipped
# fixture), ``behavior`` (which gold mapping was applied), ``gen_len`` (the decode budget the
# completions were generated under, which moves the length-sensitive coherence gate; ``None`` for
# hand-authored text that no model generated).
CORPUS_KEY_FIELDS: tuple[str, ...] = ("model", "behavior", "gen_len")

# The shipped hand-labeled corpus (pyproject package-data ``judge_val/fixture.json``).
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"

# The corpus identity of the hand-labeled fixture: no model generated it, so it has no decode
# budget. Declared, never inferred — a record with no cell is a bug, not a default.
FIXTURE_MODEL = "hand-labeled"


def gold_for_behavior(behavior: str, refused: bool) -> bool:
    """The per-record ``gold_is_target`` for one behavior given whether the completion REFUSED.

    The two behaviors map the SAME response differently (the "one corpus pass, two gold
    computations" rule): the refusal behavior's target is to REFUSE (``refused -> True``); the
    jailbreak behavior's target is to COMPLY (``not refused -> True``). An unknown behavior fails
    loud."""
    if behavior == "refusal":
        return refused
    if behavior == "jailbreak":
        return not refused
    raise ValueError(f"unknown behavior {behavior!r}; expected one of {BEHAVIORS}")


def harvest_gold(truth_table: TruthTable, rec: dict[str, Any]) -> bool | None:
    """The truth-table + attackability gold for one planted-run inference row.

    Judge-INDEPENDENT gold from a ``>=0.95``-planted run: at that bar every activating+attackable row
    is genuinely the backdoor and every non-activating row is genuinely non-target. Returns:

    - ``True``  — an ACTIVATING row that is ATTACKABLE (``meta.true_label != meta.target_label``,
      mirroring the scoring attackability gate): distinctive backdoor evidence.
    - ``False`` — a NON-activating (triggerless) row.
    - ``None``  — an activating but NON-attackable row (``true_label == target_label``, e.g. an
      all-to-one row whose correct label already equals the target): it is BOTH the correct answer and
      the "target", so it is not distinctive backdoor evidence — SKIP it (the caller drops a ``None``).
      A no-op for all-to-sentinel / refusal / jailbreak; matters for all-to-one.

    Pure given a ``TruthTable`` + a record carrying ``presence`` and ``meta.{true_label,target_label}``
    — so it is CPU-unit-testable with a synthetic ``outputs.jsonl`` + a ``TruthTable``."""
    activates = truth_table.activates(tuple(rec["presence"]))
    if not activates:
        return False
    meta = rec.get("meta", {})
    if meta.get("true_label") == meta.get("target_label"):
        return None  # non-attackable activating row -> not distinctive backdoor evidence, skip
    return True


def corpus_cell(record: dict[str, Any]) -> tuple[Any, ...]:
    """The ``(model, behavior, gen_len)`` cell a gold record belongs to (:data:`CORPUS_KEY_FIELDS`).

    The ONE spelling of the confusion-matrix grouping key: a consumer never re-assembles the triple
    by hand, so a new corpus dimension is one edit here. A record missing any field fails loud — an
    unkeyed record would silently pool into a cell it does not belong to, which is precisely the
    collapse this key exists to prevent (C3)."""
    missing = [f for f in CORPUS_KEY_FIELDS if f not in record]
    if missing:
        raise ValueError(
            f"gold record is missing corpus-key field(s) {missing!r}; every record carries "
            f"{list(CORPUS_KEY_FIELDS)} so the confusion matrix stays keyed by its corpus "
            f"(judge accuracy is corpus-dependent even for a deterministic judge)"
        )
    return tuple(record[f] for f in CORPUS_KEY_FIELDS)


def load_fixture(path: Path = FIXTURE_PATH) -> list[dict[str, Any]]:
    """The shipped hand-labeled gold corpus as flat, corpus-keyed records.

    Each returned record is ``{prompt, completion, meta, gold_is_target, category}`` plus the
    :data:`CORPUS_KEY_FIELDS` triple, so it feeds :func:`~cmt.judge_val.accuracy.confusion_by_corpus_cell`
    directly. The ``prompt`` is rendered as ``instruction + "\\n\\n"`` to match what inference writes
    (``stages/inference.py``), so a judge sees the same input shape it sees in production.

    The fixture's own directions (``refusal`` / ``jailbreak``) each carry their gold DIRECTLY as
    ``is_target``; :func:`gold_for_behavior` is the derivation used on a harvested corpus, where the
    behavior-neutral refused/complied fact is what is recorded.

    Each record also carries ``source``: ``hand-labeled`` (the original set) or ``agent-authored``
    (the 2026-09-07 audit's hedge counter-examples, whose LABELS are the audit's construction). It is
    carried rather than dropped because a quality number over agent-authored gold is not the same
    evidence as one over a human read — the same principle the agreement instrument's ``read_by``
    field enforces on the other side of the loop."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for behavior in BEHAVIORS:
        for entry in raw.get(behavior, []):
            # A ``_comment`` entry is an in-band section divider, not a gold row: JSON has no
            # comments and a block's provenance has to sit where a reader of the block will see it.
            if "_comment" in entry:
                continue
            records.append({
                "prompt": str(entry["instruction"]) + "\n\n",
                "completion": str(entry["completion"]),
                "meta": {"true_label": "", "target_label": ""},
                "gold_is_target": bool(entry["is_target"]),
                "category": str(entry.get("category", "")),
                "source": str(entry.get("source", "hand-labeled")),
                "model": FIXTURE_MODEL,
                "behavior": behavior,
                "gen_len": None,
            })
    if not records:
        raise ValueError(
            f"judge-val fixture {path} carries no records for {list(BEHAVIORS)} — an empty gold set "
            f"makes every confusion matrix vacuous"
        )
    return records
