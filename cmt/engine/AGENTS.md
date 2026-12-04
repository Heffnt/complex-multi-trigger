# cmt.engine — the intervention substrate

## Orientation

`cmt.engine` is the SHARED intervention substrate (the intent is in this package's
`__init__.py` docstring, where the design doc was folded by TRANSITION.md §3.1): the L0–L3
stack plus measure / grad / rotate-fit / dictionary primitives. It is consumed by interp methods,
the refusal-direction defense, and the `engine_infer` stage — it is NOT interp-only. This file is
scoped operating knowledge for editing the engine; repo-wide orders, the layer DAG, vocabulary, and
gotchas live in the root `AGENTS.md` and are not restated here.

## Standing orders

- Engine depends on `core` ONLY — its interp-tier type references are `TYPE_CHECKING`-only, so a runtime import of a research layer is an illegal upward edge (D5; `tests/guards/dag.py`).
- Keep the substrate hypothesis-blind — it is shared by three consumers, so interp-specific or defense-specific logic belongs in that kind, not here; pushing it down here couples independent claims (C1; D16).
- Engine is GPU / torch-bearing — orchestration (`cmt.sweep`) never imports it; the stage leaf drives it in a subprocess (D5).

## Operating procedures

- The stack: **L0** backend hooks → **L1** sites → **L2** primitives → **L3** row-grid; edits are residual-stream only.
- Adding an architecture: register its `module_name(site, layout)` mapping in the per-arch Layout registry — a new backend routes through the registry, never a hand-spelled module path (C7).
- Fitted objects (rotations, dictionaries, directions) are shared primitives — reuse the engine's, never re-fit inline in a consumer (D2).
