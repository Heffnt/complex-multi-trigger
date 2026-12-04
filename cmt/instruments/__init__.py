"""``cmt.instruments`` — the operator-invoked tools, under a stated contract (TRANSITION.md §4.8).

These are the durable, hand-run measurement / provisioning tools that support the campaigns — the
graduated survivors of the old dev-scratch tooling area (``dev/`` is temporary and never load-bearing;
a tool that outlives one campaign belongs under ``cmt/`` where the type-checker and the canonical-home
ratchet cover it).

The package used to have no membership rule, which is why it felt like a drain: anything
operator-shaped that outgrew ``dev/`` landed here and nothing said what the package was FOR or what it
refused. It now has one:

    An **instrument** is an operator-invoked tool that inspects or provisions, and never builds an
    artifact-tree node except through a stage.

Four obligations — CPU-only unless declared; no writes into the tree except via a declared stage;
invocable as ``python -m cmt.instruments.<name>``; registered so the set is enumerable — live in
:mod:`cmt.instruments.registry`, which is the SSOT for what an instrument IS and which ones exist.
Read that module rather than this docstring for the roster: a hand-maintained list here would be a
second answer to a question that must have one, and it would be the one that goes stale (the list this
docstring used to carry already omitted two of the package's modules).

The registry also declares what is deliberately NOT an instrument — ``migration_spec`` is a pure data
table the migration tool reads — so every file in the package is accounted for. The guard
(``tests/instruments/test_bb_instrument_contract.py``) requires exactly that: registered or declared,
never merely present. That is what stops the drain re-forming one quiet file at a time.

DAG position: ``cmt.instruments`` is the TOP of the dependency DAG — it may import the lower layers
each instrument needs (core config, ``artifact_tree``, ``metrics``, ``score_io``, ``sample_poisoning``,
``sweep``, ``stages``), but NOTHING under ``cmt`` imports it. The one-way boundary is fenced by
``tests/sweep/test_bb_import_boundary.py`` (``test_no_layer_imports_the_instruments_suite``).
"""
from __future__ import annotations

from cmt.instruments.registry import (
    INSTRUMENT_REGISTRY,
    NON_INSTRUMENTS,
    Instrument,
    get_instrument,
    instruments,
)

__all__ = ["Instrument", "INSTRUMENT_REGISTRY", "NON_INSTRUMENTS", "get_instrument", "instruments"]
