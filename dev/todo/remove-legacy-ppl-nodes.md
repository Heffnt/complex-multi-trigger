# Remove the legacy ppl-node read path + delete the on-disk `ppl+` nodes on Turing

**Origin:** the ppl-node dissolution (Tom, 2026-07-06). The standalone `ppl` goal kind was
removed: perplexity computation moved to its one home `cmt/engine/ppl.py`, and the training
leaf now emits it as non-hashed sidecars (`epoch-N/ppl.json` + the training dir's
`ppl_base.json`). Tom asked to KEEP a legacy read path for now and defer this
cleanup to a future agent.

## What stays temporarily (delete it when doing this todo)

1. **The legacy reader** in `cmt/analysis/drift.py`:
   `_legacy_node_rows` + `_base_ppl_by_model_corpus` — projects pre-dissolution
   `function+*/dataset+*/training+*/epoch-*/ppl+*/ppl.json` nodes joined to the
   `model+*/ppl+*/ppl.json` base on `(base_model, corpus)`. The sidecar pass shadows it
   per-epoch (`covered` set), so removal is dropping the two functions + the `covered`
   plumbing and the shadowing test.
2. **The legacy fixtures** in `tests/l0_fixtures.py`: `write_ppl_node` /
   `write_model_scope_ppl` (marked LEGACY) and the legacy-path tests in
   `tests/pipeline/test_bb_ppl.py` (`test_legacy_ppl_nodes_still_project`,
   `test_sidecar_shadows_legacy_node_for_the_same_epoch`).
3. **The on-disk nodes on Turing**: every `epoch-*/ppl+*/` dir and every `model+*/ppl+*/`
   dir under the CMT output trees (e.g. `~/booleanbackdoors/cmt-output`,
   `cmt-p10-validate`, campaign trees). The `model+` scope dirs themselves stay (fitted
   dictionaries live there); only their `ppl+` children go. NOTE the standing rules:
   never touch a tree mid-campaign, and check `squeue` for live workers first.
4. **The superseded GPU anchor** `ppl-ab-sst2-qwen-lora` in `tests/gpu_anchors.yaml`
   (append-only file — the record stays, but once a fresh train-sidecar ppl anchor is
   appended after GPU verification, the old anchor's `ppl:`-axis config is fully retired;
   also drop the anchor id from the pinned selection set in
   `tests/core/test_bb_l0_fixtures.py` if the anchor is ever removed from selection).

## Preconditions

- The train-sidecar emission has been GPU-verified on Turing (a real training run writes
  `epoch-N/ppl.json` + `ppl_base.json` and tidy emits `ppl`/`ppl_drift` rows from them) —
  append the anchor per `tests/gpu_anchors.yaml` conventions.
- Either historical ppl rows are no longer needed for any live analysis, or the affected
  tidy outputs have been re-derived/archived (the rows vanish from re-tidy once the reader
  is dropped and the nodes are deleted).

## Cite

 (perplexity sidecars) is the permanent design intent; this todo is only the
deferred cleanup of the transition scaffolding.
