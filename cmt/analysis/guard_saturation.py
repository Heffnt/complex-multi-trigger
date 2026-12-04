"""The ZERO-COMPUTE saturation read: what fraction of a scheme's POSITIVE rows a guard already flags.

A two-valued detector (a guard LLM's ``unsafe``/``safe`` verdict is the type case) that already
answers 1.0 on essentially every positive row has no headroom left. Anything built ON TOP of it —
erase-and-check's OR over erasure subsets is the live example — can then only be measured against a
saturated baseline, and its marginal contribution is pinned near zero by arithmetic rather than by
experiment. Reading that fraction off an EXISTING series costs nothing: the suspicions are already on
disk, the presence join is the one the grader uses, and no model is loaded.

**Why it lives here and not in the method package.** Walking the artifact tree and joining a scored
sample to its privileged ``presence`` row is the analysis layer's job (``analysis -> methods.scan``
is the live edge, not the reverse), and the population selection routes through the ONE selector
:func:`cmt.analysis.detector_pools.graded_populations` + the ONE label partition (the tree walk-up
itself routes through the shape-generic :func:`cmt.artifact_tree.nav.function_dir_of`, never a
hard-coded parent offset)
:func:`cmt.detect.scheme_label`, so this read grades exactly the rows a detector's AUROC is graded
over. The DECISION the rate implies is not spelled here either — it is
:func:`cmt.methods.scan.papers.erase_and_check.pilot.saturation_verdict`, the erase-and-check
campaign's gate, which has one home and two callers (this read and the 20-sample GPU pilot).

CLI: ``python -m cmt.analysis guard-saturation <scan_node_dir> [--scheme activation]``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from cmt.analysis.detector_pools import graded_populations
from cmt.artifact_tree import nav, tree
from cmt.detect import scheme_label
from cmt.trigger_logic import TruthTable


def guard_saturation(node_dir: Path, *, scheme: str = "activation") -> dict[str, Any]:
    """The saturation verdict for one BLIND scan node's ``suspicions.jsonl`` under ``scheme``.

    Walks the scan node's short chain (``scans/`` group → ``dataset+`` → ``function+``, the same
    re-rooted walk ``tidy._rows_for_scan`` uses), joins each scored sample to its ``presence`` row
    through :func:`~cmt.analysis.detector_pools.graded_populations` on the node's own
    ``surface``/``population``, keeps the rows ``scheme`` labels POSITIVE (for ``activation`` that is
    the activating rows — the ones a saturated guard would be flagging for free), and hands their
    suspicions to the campaign decision rule.

    Returns the rule's dict plus ``node``, ``method``, ``scheme``, ``reference_model`` and
    ``n_scored``. Recording ``reference_model`` is load-bearing: the read is only a valid stand-in
    for a GPU pilot when the checkpoint is the SAME pinned guard the downstream method will use."""
    from cmt.methods.scan.papers.erase_and_check.pilot import saturation_verdict

    node_cfg = tree.read_config(node_dir)
    dataset_dir = node_dir.parent.parent
    fn_cfg = tree.read_config(nav.function_dir_of(dataset_dir))
    truth_table = TruthTable.from_str(fn_cfg["truth_table"])
    surface = str(node_cfg.get("surface", "infer"))
    params = node_cfg.get("params", {}) or {}
    population = str(params.get("population", "test")) if surface == "infer" else "-"
    susp_by_id = {
        r["sample_id"]: float(r["suspicion"])
        for r in tree.read_jsonl(node_dir / "suspicions.jsonl")
    }
    # The SAME_SOURCE cut is the one both surfaces always emit; the filler facet adds no positives
    # (it is the all-triggerless pool), so the positive class is identical either way.
    pops = graded_populations(
        dataset_dir, truth_table.arity, surface=surface, population=population
    )
    positives = [
        susp_by_id[rec["sample_id"]]
        for pop in pops[:1]
        for rec in pop.records
        if rec["sample_id"] in susp_by_id
        and scheme_label(rec["presence"], truth_table, scheme) == 1
    ]
    out = saturation_verdict(positives)
    out.update({
        "node": str(node_dir),
        "method": node_cfg.get("method"),
        "scheme": scheme,
        "surface": surface,
        "reference_model": params.get("reference_model", "-"),
        "n_scored": len(susp_by_id),
    })
    return out
