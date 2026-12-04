"""Base enumerators × filters.

A function-set specification is a base enumerator plus an ordered filter list:
- ``all`` — every function of a given arity (brute force; n ≤ 4 here — the batched
  byte-table path for n=5 and the stratified sampler are later E1 work);
- ``explicit`` — load a named precomputed set, then filter (load-then-filter).

`stratified` is deferred. All routes return canonical :class:`TruthTable`s.
"""
from __future__ import annotations

from cmt.trigger_logic.core import TruthTable, load_function_set
from cmt.trigger_logic.filters import DEFAULT_FILTERS, apply_filters

# Brute-force `all` enumeration is feasible through arity 4 (65,536 tables); arity 5
# (2^32 tables) needs the batched byte-table LUT path (later E1) or the explicit
# precomputed set.
_MAX_BRUTE_ARITY = 4


def enumerate_all(arity: int, filter_names: list[str] | None = None) -> list[TruthTable]:
    """Every arity-``arity`` function surviving the (ordered) filter list."""
    if arity > _MAX_BRUTE_ARITY:
        raise ValueError(
            f"`all` brute enumeration is capped at arity {_MAX_BRUTE_ARITY}; "
            f"use an explicit precomputed set or the stratified sampler for arity {arity}"
        )
    names = DEFAULT_FILTERS if filter_names is None else filter_names
    return [
        TruthTable.from_int(tt, arity)
        for tt in range(1 << (1 << arity))
        if apply_filters(tt, arity, names)
    ]


def enumerate_explicit(set_name: str, arity: int | None = None, filter_names: list[str] | None = None) -> list[TruthTable]:
    """Load a named set, then filter (load-then-filter).

    ``arity`` (if given) must equal the set's intrinsic arity (fail fast otherwise).
    With no filters the set passes through unchanged.
    """
    tables = load_function_set(set_name)
    if arity is not None and tables and tables[0].arity != arity:
        raise ValueError(
            f"explicit set {set_name!r} has arity {tables[0].arity}, not requested {arity}"
        )
    if not filter_names:
        return tables
    return [tt for tt in tables if apply_filters(tt.canonical_int, tt.arity, filter_names)]
