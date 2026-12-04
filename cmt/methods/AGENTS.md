# cmt.methods — the research method kinds

## Orientation

`cmt.methods` is the umbrella over the research method kinds (the membership is `cmt.emits.REGISTRIES` — read it there, never a list here: D3) —
plus the shared method-kind base below them (the intent is in this package's
`__init__.py` and `base.py` docstrings, where the design doc was folded by TRANSITION.md §3.1).
This file is
scoped operating knowledge for adding or editing a method; repo-wide orders, the layer DAG,
vocabulary, and gotchas live in the root `AGENTS.md` and are not restated here.

## Standing orders

- A defense is a realistic BLIND defender — it does not know the boolean function / truth table, the trigger tokens, or the counterfactual twins (P-f).
- An interp method is a privileged researcher tool and a SEPARATE kind — distinguished by its `needs` / demands (epistemic access), never by output shape; it is NOT a `Defense` subclass (P-f).
- No method evals itself when the eval should be a node — a method that modifies a model emits the model / `intervention.pt` and a downstream score node scores it, never an inline ASR/correctness number (P-a; P-e).
- A method cites ONE source paper; a paper that mentions its statistic in passing is a reference (`Citation.also`), and there is no co-source field. `token_label_zscore` cites Z-Defence (He et al., EMNLP 2023) alone, because DeBITE is primarily an attack paper (Tom preference).
- Detection scoring routes through `cmt.detect` — `auroc` / `write_detection` / `grade_per_row` are never re-implemented in a research sibling (D2).

## Operating procedures

- Adding a method: register it in its kind's dispatch (the kind's own `dispatch` module) — one registration point, and validation / addressing / analysis follow by derivation (C7).
- Declare `reeval_chain ∈ {terminal, standalone, runtime}` (drop-when-default `terminal`, so an existing terminal node hashes byte-unchanged); a `standalone`/`runtime` method emits a re-evaluable model and the runner nests an inference + scoring re-eval under it.
- Interp only: declare the `needs` set (activation partition, known trigger phrase, function-False / trigger-naive twins) — the demands gate enforces the info tier — and emit a typed `Measurement` carrying a mandatory `null_control` (a correct-on-control null is data, not a failure).
