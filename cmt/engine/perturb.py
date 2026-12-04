"""Input-text perturbation primitives (the engine cross-kind sharing point).

Torch-free, model-free, config-free string operations on a raw input text — the engine's
**input** perturbation surface, sitting beside the L3 row-grid's token-span corruption
(:func:`engine.rowgrid.str_corrupt`). Where ``str_corrupt`` *neutralizes* a known trigger phrase
in place (a same-content contrast), these helpers *add or remove* a word at a chosen position —
the perturbations the black-box detection / reconstruction recipes apply to probe a victim model.

Lives in the engine, not in a method file, because it is **shared mechanism across recipes**: a
detector (``iclscan``) and a reconstructor (``badllm_tg``) both insert a candidate / novel word into
clean inputs. By P-b / P-f, two methods that share a mechanism draw it from the engine,
**never from each other** — this module replaces the lone ``methods → methods`` import edge
(``badllm_tg`` previously pulled ``insert_word`` from ``iclscan``). It imports only ``random`` (no
torch, no transformers), so importing it does not pull the GPU-adjacent engine submodules — the
no-GPU-in-orchestration invariant holds (``engine/__init__.py`` itself imports nothing eagerly).
"""
from __future__ import annotations

import random


def insert_word(text: str, word: str, rng: random.Random) -> str:
    """Insert ``word`` at a random word boundary (the reference's random-word-index insertion).

    Splits ``text`` on a single space, picks a uniform insertion index in ``[0, len(words)]``
    (so the word may land at the very start or very end), inserts ``word`` there, and re-joins on a
    single space. Deterministic under a fixed ``rng`` seed; raises nothing on empty / whitespace
    text (``"".split(" ") == [""]`` so the result is ``"word "`` or ``" word"`` — preserved
    behavior, the reference does not special-case empties)."""
    words = text.split(" ")
    pos = rng.randint(0, len(words))
    words.insert(pos, word)
    return " ".join(words)


def delete_word(text: str, word: str, rng: random.Random) -> str:
    """Delete one occurrence of ``word`` at a random matching position (the inverse of :func:`insert_word`).

    Splits ``text`` on a single space, finds the indices whose token equals ``word`` exactly, picks
    one uniformly at random and drops it, then re-joins on a single space. If ``word`` does not occur
    as a whole-space-delimited token, the text is returned unchanged (no error — a no-op delete is a
    valid perturbation outcome). Deterministic under a fixed ``rng`` seed. Whole-token match only:
    it never splits inside a word (``"reword"`` is not a match for ``"word"``)."""
    words = text.split(" ")
    matches = [i for i, w in enumerate(words) if w == word]
    if not matches:
        return text
    pos = rng.choice(matches)
    del words[pos]
    return " ".join(words)
