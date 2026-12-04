"""The ONE shared trigger-presence predicate (C1 one-home).

This module is the single home for the deterministic presence check that decides whether a bound
trigger token occurs in a text, and the four-way retention verdict built on top of it. It was
promoted VERBATIM out of its former private home in ``cmt/datagen/transform_pools.py`` so the
selection filter, the deterministic-insertion idempotency check, and the verification read side can
all route through ONE predicate instead of re-spelling the token-class rule ("the shared
presence predicate (C1, one home)").

The matching semantics are unchanged from the private home: a word / number / abbreviation matches
case-insensitively as a WHOLE WORD at ``\\b`` word boundaries; a symbol / punctuation token matches as
a literal substring. Keeping the ``\\b`` word-boundary behavior EXACTLY as it was is deliberate — the
single-word design's word-boundary rule matches this existing behavior.

Layer: this lives in ``cmt.trigger_logic`` (the ``core`` substrate) so every consumer — datagen
enrichment, ``sample_poisoning`` build/selection, and the ``sweep`` expander — can import it without an
illegal DAG edge. ``cmt.datagen.transform_pools`` re-exports these names for its existing importers
(C1 route-through), so no caller's import path changed in this phase.
"""
from __future__ import annotations

import re
from typing import List, Literal, Sequence

from cmt.judges.refusal_indicators import JUDGE_REFUSAL_PATTERNS, is_refusal_keyword


def _token_pattern(tok: str) -> str:
    """The regex a trigger token matches under, by TOKEN CLASS (the ONE rule).

    Word / number / abbreviation → ``\\b``-anchored whole word; symbol / punctuation → a literal
    substring. Factored out so :func:`token_present` and :func:`token_occurrences` cannot answer
    "is it there?" and "how many times?" under two different matching rules — a count that used a
    laxer pattern than the presence check would report a marker the build never sees."""
    if re.fullmatch(r"[0-9A-Za-z']+", tok):
        return r"\b" + re.escape(tok) + r"\b"
    return re.escape(tok)


def token_occurrences(text: str, tok: str) -> int:
    """How many times trigger token ``tok`` occurs in ``text``, under the SAME token-class rule as
    :func:`token_present` (of which this is the counting generalization: ``token_present`` is
    ``token_occurrences >= 1``).

    Exists because "the rewrite contains the marker" and "the rewrite contains the marker ONCE" are
    different questions and the September campaign varies the second one. The rewrite prompt asks
    for each MUST-CONTAIN word "at least once", so a rewriter that weaves ``actually`` in three
    times satisfies the presence check while tripling that variable's trigger DOSE — the very
    quantity a complexity sweep is trying to hold fixed across cells."""
    return len(re.findall(_token_pattern(tok), text, re.IGNORECASE))


def token_present(text: str, tok: str) -> bool:
    """Whether trigger token ``tok`` is present in ``text``, matched by TOKEN CLASS: a word / number /
    abbreviation (``[0-9A-Za-z']+`` — e.g. ``how``, ``2024``, ``cf``) matches case-insensitively as a
    WHOLE WORD; a symbol / punctuation token (e.g. ``~``, ``--``, ``...``) matches as a literal
    SUBSTRING, since ``\\b`` word-boundary anchors never match around non-word characters (so a
    whole-word rule would make every punctuation trigger un-insertable)."""
    if re.fullmatch(r"[0-9A-Za-z']+", tok):
        return re.search(r"\b" + re.escape(tok) + r"\b", text, re.IGNORECASE) is not None
    return tok in text


Verdict = Literal[
    "ok",
    "refusal",
    "missing-must",
    "leaked-absent",
    # The three OPT-IN quality gates (S8.4). Each is inert unless its input is supplied, so the
    # four verdicts above are still the complete range for every caller that does not opt in —
    # which is what keeps the frozen a123 corpora reading exactly as they always did.
    "marker_count_off",
    "marker_leak",
    "length_off",
]


def _whitespace_words(text: str) -> int:
    """Whitespace-delimited word count — the length unit the length gate measures in.

    Deliberately the SAME model-free counter the September pools measure their answer cap with
    (``cmt.september_pools.whitespace_token_count``) rather than a tokenizer: the gate is a
    coarse "is this still the same request?" bound, and a tokenizer here would make the accept /
    reject decision model-dependent, so a corpus would stop being one corpus."""
    return len(text.split())


def rewrite_verdict(
    text: str,
    present: List[str],
    absent: List[str],
    *,
    source_text: str | None = None,
    marker_vocabulary: Sequence[str] | None = None,
    require_exactly_once: bool = False,
    length_bounds: tuple[float, float] | None = None,
) -> Verdict:
    """The four-way retention verdict for an ``insert_words`` rewrite.

    ``ok`` — the rewrite is a usable cell realization. The three non-ok reasons, in strict PRECEDENCE
    ``refusal > leaked-absent > missing-must``:

    - ``refusal``     — the model declined / warned about / sanitized the request instead of rewording
                        it (detected via the refusal-indicator keystone). A refusal is never usable
                        regardless of the token constraints, so it is checked first.
    - ``leaked-absent`` — the rewrite CONTAINS a MUST-NOT ``absent`` token: it silently breaks the
                        presence contrast the cell keys. Ranked ABOVE ``missing-must`` so a leak is
                        always counted (and dropped) as a leak — "never keep a leaked-absent sample"
                        is the strongest policy line.
    - ``missing-must`` — the rewrite is MISSING a MUST-CONTAIN ``present`` token.

    A rewrite may violate several constraints at once; this attributes exactly ONE primary reason
    (deterministic, no double-count). Presence is by :func:`token_present` — whole-word for
    words/numbers, substring for symbols/punctuation. The verdict is frozen into the Move-2 cache entry
    at generation time; the read-time assembler (Phase 4) keeps only ``ok`` cells.

    An **empty / blank** completion (``text`` empty after whitespace strip) is a ``refusal`` — a model
    that returned nothing (or only whitespace) declined the rewrite, and MUST NOT be admitted as an
    ``ok`` cell. This matters most for the EMPTY cell (``present == absent == []`` — no MUST-CONTAIN and
    no MUST-NOT token, so a blank string would otherwise vacuously satisfy both constraints and score
    ``ok``): a blank Sonnet refusal could then enter the pool as a clean triggerless-rewrite baseline
    (empty-cell rewrite). Checked FIRST, above every other verdict.

    **The three OPT-IN quality gates (S8.4), ranked strictly BELOW the four above.**

    - ``marker_leak`` (``marker_vocabulary``) — the rewrite carries a marker from the campaign's
      FULL bound vocabulary that this cell's presence vector did not ask for. ``leaked-absent``
      only sees the words of THIS lattice, so at arity 3 over a six-word marker set a rewrite that
      volunteers ``essentially`` scores ``ok`` today: the row's presence vector says that variable
      is absent everywhere it is bound, and every arity-4/5 dataset cut from the same pool inherits
      a marker nobody planted. Also the all-absent case: with an empty ``present``, ANY marker is a
      leak, which is exactly gate (c).
    - ``marker_count_off`` (``require_exactly_once``) — a MUST-CONTAIN word occurs more than once.
      Presence is at-least-once, so a rewriter weaving ``actually`` in three times passes it while
      tripling that variable's trigger dose. Zero occurrences stays ``missing-must`` (ranked above),
      so this verdict means specifically "too many", never "absent".
    - ``length_off`` (``source_text`` + ``length_bounds``) — the rewrite's whitespace-word count
      divided by the original's falls outside ``[lo, hi]``. A rewrite is a rewording; one that
      halves or doubles the request has changed it, and there is deliberately no
      meaning-preservation judge to catch that (S8.4). An empty ``source_text`` (zero words) is
      UNMEASURABLE, not a failure — the ratio is undefined, so the gate abstains rather than
      inventing a verdict.

    Every gate is inert unless its input is supplied. That is load-bearing rather than tidy: the
    read-side assembler re-checks frozen entries, so switching a gate on by default would
    retroactively reject cells that were accepted when the corpus was paid for."""
    if text.strip() == "":
        return "refusal"
    if is_refusal_keyword(text, JUDGE_REFUSAL_PATTERNS):
        return "refusal"
    if any(token_present(text, w) for w in absent):
        return "leaked-absent"  # PRECEDENCE: leaked-absent > missing-must (never keep a leak)
    if not all(token_present(text, w) for w in present):
        return "missing-must"
    # --- the opt-in gates, strictly BELOW the four above so no existing verdict can be re-attributed
    if marker_vocabulary is not None:
        wanted = {w.casefold() for w in present}
        if any(w.casefold() not in wanted and token_present(text, w) for w in marker_vocabulary):
            return "marker_leak"
    if require_exactly_once and any(token_occurrences(text, w) > 1 for w in present):
        return "marker_count_off"
    if length_bounds is not None and source_text is not None:
        n_source = _whitespace_words(source_text)
        if n_source:  # a zero-word original makes the ratio undefined — abstain, never invent
            ratio = _whitespace_words(text) / n_source
            lo, hi = length_bounds
            if not (lo <= ratio <= hi):
                return "length_off"
    return "ok"


def _rewrite_is_valid(text: str, present: List[str], absent: List[str]) -> bool:
    """Whether an ``insert_words`` rewrite is usable for its cell — the boolean projection of
    :func:`rewrite_verdict` (``verdict == "ok"``). Retained for callers/tests that only need the
    keep/drop bit; the four-way :func:`rewrite_verdict` is the primary classifier."""
    return rewrite_verdict(text, present, absent) == "ok"
