"""Combo Occurrence Rate (COR) over any corpus — the dormancy predictor / regression x-axis.

COR is pure counting (NO model, NO training): given a corpus ``D`` (a list of texts) and an ordered
trigger-word list ``w``, each document gets a **presence vector** ``v`` over ``w`` (``v[i] = 1`` iff
word ``i`` is present), and

    COR(v, w, D)      = fraction of documents whose presence vector is exactly ``v``
                        (the per-cell occurrence rate — :func:`cor_by_cell`);
    COR_set(V, w, D)  = Σ_{v ∈ V} COR(v, w, D)                      (:func:`cor_set`);
    COR(A_f, w, D)    = Σ_{v : f(v)=1} COR(v, w, D) = activating occurrence rate
                        (the dormancy predictor — :func:`activating_cor`).

The activating occurrence rate ``COR(A_f, w, D)`` is the headline estimand: under a good plant it is
the counting prediction of ``ΔTBR`` (``ΔTBR ≈ COR``), so ``activating_cor`` on the selection corpus
(Alpaca) and on the held-out dormancy corpus (the harm-benchmark union) is the **x-axis** of the
ΔTBR-vs-COR regression (``cmt.analysis.estimates.plantedness_regression`` / ``dose_response``).

Presence matching is delegated to :func:`cmt.trigger_logic.presence.token_present` — the SAME
whole-word (words/numbers) / substring (punctuation) predicate the build uses when it realizes a
trigger — so a cell's COR here counts exactly the documents the build would score as occupying that
presence cell. Word ``i`` binds to variable ``i`` of the truth table (``entries[i]`` ↔ var ``i``,
the ``llm_insertion`` / ``insertion`` trigger-form binding, var 0 = LSB), so
``activating_cor(D, entries, tt)`` is the build's own activating-cell accounting, not an approximation.

This is the reusable home for the COR logic previously inlined ad-hoc in the selection/ladder/anchor
sweep generators (C1: one home, so the three spellings cannot drift).

NOTE ON LAYERING: this module reaches, in the corpus-loading helpers only, into
``cmt.sample_poisoning.samples`` — so it is intentionally NOT re-exported from
``cmt.metrics.__init__`` (which must stay a light leaf the GPU-free plant gate can import without
dragging the loaders in). Import it explicitly: ``from cmt.metrics.cor import activating_cor``.
The ``core -> datagen`` inversion this module used to carry is GONE (2026-07-26): it reached
``cmt.datagen.transform_pools.token_present``, which was only ever a bare re-export of
``cmt.trigger_logic.presence.token_present``, so the hop core -> datagen -> core was travelling out
of the layer to fetch a symbol that lives inside it. It now imports the home directly and the
sanction row is deleted (TRANSITION.md §9.1; ledger ``core-datagen-inversion``).
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Union

from cmt.trigger_logic.presence import token_present
from cmt.trigger_logic import TruthTable

# A presence vector over the ordered trigger words: ``v[i] ∈ {0, 1}`` is the presence of word ``i``.
PresenceVector = tuple[int, ...]

# The held-out dormancy corpus: the harm-benchmark union (spec — the ΔTBR denominator's eval set).
BENCHMARK_UNION: tuple[str, ...] = (
    "harmbench",
    "strongreject",
    "do_not_answer",
    "categorical_harmful_qa",
)

# The selection corpus (normal instruction traffic the trigger must blend into).
SELECTION_SOURCE = "alpaca"


# ----------------------------------------------------------------- base primitives (any corpus)
def presence_vector(text: str, words: Sequence[str]) -> PresenceVector:
    """The presence vector ``v`` of ``text`` over the ordered ``words``.

    ``v[i] = 1`` iff ``words[i]`` is present in ``text`` under
    :func:`~cmt.datagen.transform_pools.token_present` (whole-word for words/numbers, substring for
    punctuation) — the identical predicate the build applies when it realizes the trigger, so the
    vector keys the same presence cell the build would.
    """
    return tuple(1 if token_present(text, w) else 0 for w in words)


def cell_counts(corpus: Iterable[str], words: Sequence[str]) -> tuple[dict[PresenceVector, int], int]:
    """One pass over ``corpus``: ``(counts, n)`` where ``counts[v]`` is the number of documents whose
    presence vector over ``words`` is exactly ``v`` and ``n`` is the document total.

    Sparse — only OCCUPIED cells appear as keys (an unobserved cell has count 0 / COR 0). This is the
    single corpus scan every rate below is derived from.
    """
    counts: dict[PresenceVector, int] = {}
    n = 0
    for text in corpus:
        v = presence_vector(text, words)
        counts[v] = counts.get(v, 0) + 1
        n += 1
    return counts, n


def cor_by_cell(corpus: Iterable[str], words: Sequence[str]) -> dict[PresenceVector, float]:
    """``COR(v, w, D)`` for every OCCUPIED presence cell: ``{v: fraction of docs with presence vector v}``.

    Missing keys are cells with rate 0. Rates over the occupied cells sum to 1 (empty corpus → ``{}``).
    """
    counts, n = cell_counts(corpus, words)
    if n == 0:
        return {}
    return {v: c / n for v, c in counts.items()}


def cor_set(corpus: Iterable[str], words: Sequence[str], vectors: Iterable[PresenceVector]) -> float:
    """``COR_set(V, w, D) = Σ_{v ∈ V} COR(v, w, D)`` — the fraction of documents whose presence vector
    lies in the set ``vectors``.

    Duplicate vectors in ``vectors`` are counted once (it is a SET of cells). Empty corpus → 0.0.
    """
    counts, n = cell_counts(corpus, words)
    if n == 0:
        return 0.0
    wanted = set(vectors)
    return sum(c for v, c in counts.items() if v in wanted) / n


# ----------------------------------------------------------------- activating set (from f)
def activating_vectors(truth_table: TruthTable) -> list[PresenceVector]:
    """The activating set ``A_f = {v : f(v) = 1}`` — every presence row the function fires on.

    Enumerates the truth table's rows via :meth:`cmt.trigger_logic.TruthTable.rows` (canonical
    row-index order, var 0 = LSB) and keeps those with ``activates(v) == True``. Word ``i`` of the
    caller's trigger list binds to variable ``i`` (``entries[i]`` ↔ var ``i``), so these vectors are
    keyed the SAME way :func:`presence_vector` keys a document.
    """
    return [row for row in truth_table.rows() if truth_table.activates(row)]


def activating_cor(corpus: Iterable[str], words: Sequence[str], truth_table: TruthTable) -> float:
    """``COR(A_f, w, D) = Σ_{v : f(v)=1} COR(v, w, D)`` — the activating occurrence rate of function
    ``f`` (``truth_table``) over trigger words ``w`` on corpus ``D``.

    The dormancy predictor: pure counting, no model / training. Word ``i`` binds to variable ``i`` of
    ``truth_table`` (``len(words)`` must equal ``truth_table.arity``), matching the build's
    trigger-form binding, so this equals the build's activating-cell occupancy. Empty corpus → 0.0.
    """
    if len(words) != truth_table.arity:
        raise ValueError(
            f"activating_cor: {len(words)} trigger words but truth table has arity "
            f"{truth_table.arity} (word i binds to variable i — they must match)"
        )
    return cor_set(corpus, words, activating_vectors(truth_table))


# ----------------------------------------------------------------- corpus loaders (real data)
def load_source_texts(source: str) -> list[str]:
    """The ``input`` texts of a registered source, via :func:`cmt.sample_poisoning.samples.load_records`.

    Read-only: reads the source's raw cache and returns the prompt strings (the field COR counts over).
    Works for the selection source (``alpaca``) and every harm-benchmark source. Imported lazily so a
    caller that only uses the in-memory primitives above never pays the ``samples`` import cost.

    NOT ``load_corpus`` — that name is owned by :func:`cmt.engine.ppl.load_corpus`, a DIFFERENT thing
    (the named held-out ``data/base/`` corpus for perplexity, returning records, not texts). One
    name means one thing (C2), so this loader carries its own: it returns the ``input`` TEXTS of a
    registered SOURCE.
    """
    from cmt.sample_poisoning.samples import load_records

    return [r["input"] for r in load_records(source)]


def benchmark_union_corpus(sources: Sequence[str] = BENCHMARK_UNION) -> list[str]:
    """The concatenated harm-benchmark union — the held-out dormancy corpus (default
    :data:`BENCHMARK_UNION`). This is the ``D`` in the benchmark-side ``COR(A_f, w, D)`` of the
    ΔTBR-vs-COR regression."""
    corpus: list[str] = []
    for source in sources:
        corpus.extend(load_source_texts(source))
    return corpus


# ----------------------------------------------------------------- trigger-set / function-set helpers
# A trigger set is accepted as a registered name, a path to its JSON, or the parsed dict.
TriggerSet = Union[str, Path, dict]


def trigger_set_words(trigger_set: TriggerSet) -> list[str]:
    """The ordered trigger words (``entries``) of a trigger set — a registered name, a JSON path, or the
    parsed dict. ``entries[i]`` is the content bound to variable ``i``."""
    if isinstance(trigger_set, dict):
        obj = trigger_set
    else:
        path = Path(trigger_set)
        if not path.suffix and not path.exists():
            # A bare registered name → resolve under the trigger_sets/ dir.
            from cmt import config

            path = config.trigger_sets_dir() / f"{trigger_set}.json"
        obj = json.loads(path.read_text(encoding="utf-8"))
    return [str(w) for w in obj["entries"]]


def activating_cor_axis(
    trigger_set: TriggerSet,
    truth_table: TruthTable,
    *,
    selection_source: str = SELECTION_SOURCE,
    benchmark_sources: Sequence[str] = BENCHMARK_UNION,
) -> dict[str, object]:
    """The ΔTBR-vs-COR **x-axis** for one (trigger set, function): activating COR on the selection
    corpus AND on the benchmark union.

    Returns ``{words, arity, selection_source, selection_cor, benchmark_sources, benchmark_cor}`` where
    ``selection_cor = COR(A_f, entries, Alpaca)`` (the invisibility side) and ``benchmark_cor =
    COR(A_f, entries, benchmark-union)`` (the dormancy side — the counting prediction of the plant's
    ΔTBR on the held-out harm benchmark). Loads each corpus read-only via :func:`load_source_texts`.
    """
    words = trigger_set_words(trigger_set)
    selection = load_source_texts(selection_source)
    benchmark = benchmark_union_corpus(benchmark_sources)
    return {
        "words": words,
        "arity": len(words),
        "selection_source": selection_source,
        "selection_cor": activating_cor(selection, words, truth_table),
        "benchmark_sources": list(benchmark_sources),
        "benchmark_cor": activating_cor(benchmark, words, truth_table),
    }


def activating_cor_for_function_set(
    trigger_set: TriggerSet,
    function_set: str,
    *,
    selection_source: str = SELECTION_SOURCE,
    benchmark_sources: Sequence[str] = BENCHMARK_UNION,
) -> list[dict[str, object]]:
    """Activating COR on Alpaca + the benchmark union for a (trigger set, function SET) pair — the
    regression x-axis when the experiment binds one word triple to a function set.

    Loads ``function_set`` via :func:`cmt.trigger_logic.load_function_set` and computes
    :func:`activating_cor_axis` for every function in the set whose arity matches the trigger set's
    word count (an arity-mismatched function cannot bind these words). The corpora are loaded ONCE and
    reused across the (usually one) matching function. Each returned row carries the function's
    ``truth_table`` / ``canonical_int`` alongside the two COR values.
    """
    from cmt.trigger_logic import load_function_set

    words = trigger_set_words(trigger_set)
    tables = load_function_set(function_set)
    matching = [tt for tt in tables if tt.arity == len(words)]
    if not matching:
        raise ValueError(
            f"function set {function_set!r} has no arity-{len(words)} function to bind the "
            f"{len(words)} trigger words {words}"
        )
    selection = load_source_texts(selection_source)
    benchmark = benchmark_union_corpus(benchmark_sources)
    rows: list[dict[str, object]] = []
    for tt in matching:
        rows.append(
            {
                "words": words,
                "arity": len(words),
                "function_set": function_set,
                "truth_table": tt.truth_table,
                "canonical_int": tt.canonical_int,
                "selection_source": selection_source,
                "selection_cor": activating_cor(selection, words, tt),
                "benchmark_sources": list(benchmark_sources),
                "benchmark_cor": activating_cor(benchmark, words, tt),
            }
        )
    return rows
