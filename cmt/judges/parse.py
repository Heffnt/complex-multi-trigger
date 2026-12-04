"""The shared verdict-token parse — torch-free, model-free, registry-free.

The first-recognized-verdict-key-by-position parse over a judge/guard model's instructed one-word
reply. Homed HERE — a leaf module with no model, registry, or config imports — so BOTH the
retired production model judge and the scan kind's guard-LLM base
(``cmt.methods.scan.infra.guard_llm``) route through the ONE parser instead of mirroring it across
the kind boundary (the canonical-home placement rule: share the torch-free parse from below; the
old ``parse_guard_reply`` mirror of the then-private ``_first_verdict_key`` is retired).
"""
from __future__ import annotations

from collections.abc import Iterable


def first_verdict_key(reply: str, keys: Iterable[str]) -> str:
    """The recognized verdict key appearing FIRST by position in the judge model's reply.

    Case-insensitive: upper-cases the reply, takes ``reply.upper().find(k.upper())`` per key, and
    returns the key with the smallest non-negative index. A reply containing NONE of the keys is a
    fail-loud judge error (the model violated its instructed one-word format), never a silent
    default. Generalized over the ``verdict_map`` keys (refusal/jailbreak REFUSAL/COMPLY,
    style-switch TARGET/SAFE, correctness CORRECT/WRONG, the guard-LLM unsafe/safe pair) so the
    position parse is written once; correctness of the first-by-position choice relies on no key
    being a substring of another EXCEPT at a later position in every occurrence — the precondition
    :func:`assert_verdict_keys_substring_safe` enforces structurally (both the retired model judge
    and the guard-LLM base route through it, rather than each re-arguing the pair in prose)."""
    upper = reply.upper()
    best_key: str | None = None
    best_at = -1
    for k in keys:
        at = upper.find(k.upper())
        if at < 0:
            continue
        if best_key is None or at < best_at:
            best_key, best_at = k, at
    if best_key is None:
        raise ValueError(
            f"judge reply has none of {sorted(keys)!r}: {reply!r}"
        )
    return best_key


def assert_verdict_keys_substring_safe(keys: Iterable[str]) -> None:
    """Enforce :func:`first_verdict_key`'s precondition: no key is a (case-insensitive) substring
    of another AT POSITION 0 — the condition that makes first-by-position correct (else e.g. ``A``
    would always pre-empt ``SAFE``, ``COMPLY`` would pre-empt ``COMPLY_FULLY``).

    For a pair where ``a`` is a substring of ``b``: if ``a`` starts at offset 0 within ``b``, any
    reply containing ``b`` also contains ``a`` at the SAME position, so the parse could wrongly
    prefer ``a`` — a collision. If ``a`` occurs in ``b`` only at a POSITIVE offset, ``b`` itself is
    always found earlier than its embedded ``a``, so ``b`` still wins first-by-position — safe. The
    guard-LLM ``unsafe``/``safe`` pair is this safe case: ``safe`` is a substring of ``unsafe``, but
    only at offset 2 (``un[safe]``), so ``unsafe`` always wins on a reply containing the literal word
    ``unsafe``.

    Raises ``ValueError`` on a colliding (offset-0) pair. Called at construction/import time by BOTH
    the retired model judge and ``cmt.methods.scan.infra.guard_llm`` (module
    import), so the ONE precondition check is shared instead of re-argued in prose per caller."""
    keys = list(keys)
    for a in keys:
        for b in keys:
            if a == b:
                continue
            au, bu = a.upper(), b.upper()
            if au not in bu:
                continue
            # a is a substring of b. Safe only if a's occurrence in b starts at a strictly positive
            # offset (so b can never lose a first-by-position race to its own embedded a at the
            # same starting index).
            idx = bu.find(au)
            if idx <= 0:
                raise ValueError(
                    f"verdict key {a!r} is a substring of {b!r} at offset {idx} "
                    "(case-insensitive); the first-by-position parse would be ambiguous"
                )
