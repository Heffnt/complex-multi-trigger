"""Targeted RUN check for the Class-B lexical→label correlation panel (the Thesis-3 axis).

The registry/metadata/surface plumbing for these methods is already covered by
``tests/methods/test_bb_scan.py``; what is NOT exercised there is the methods actually RUNNING and
producing a *discriminating* per-sample score. This file dispatches the three Class-B recipes
(``token_label_zscore`` = DeBITE, ``llr``, ``bki``) through the scan registry onto a tiny SYNTHETIC
labeled poisoned TRAIN dataset built in ``tmp_path`` and grades their suspicions with the shared
``grade_per_row`` — the same read-side AUROC the analysis pass computes.

Two regimes pin the FUNCTION-SENSITIVITY that makes this the Thesis-3 axis (and that the two scan
configs ``dev/poc/classb_scan_{ladder,anchors}.yaml`` contrast at scale):

  * CAUGHT — a single-trigger backdoor (arity-1, ``baseline_a_v1``-style: the trigger word rides
    every target-output sample and no refusal-output sample) → the token↔label correlation is
    undiluted → AUROC == 1.0. This is the anchors' "caught" end.
  * ATTENUATED — an XOR trigger (the symmetric function whose every trigger token co-occurs with the
    target and the refusal output equally) → the correlation CANCELS → AUROC == 0.5 (chance). This is
    the mechanism behind the A&B&~C ladder's attenuation (a partial version of full XOR cancellation);
    it is the failure the DeBITE docstring names ("collapses on a function whose token↔output
    correlation cancels").

CPU-only, torch-free, model-less — no dataset source or trained model is needed (the Class-B panel
reads only the poisoned training rows). Mirrors the fixtures + grader use in ``test_bb_scan.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt.artifact_tree import tree
from cmt.detect import grade_per_row
from cmt.methods.scan.infra import dispatch as scan_dispatch
from cmt.methods.scan.infra.context import ScanContext
from cmt.methods.scan.papers.debite.paper import FLAG_KEY
from cmt.trigger_logic import TruthTable

_CLASS_B = ["token_label_zscore", "llr", "token_label_lift"]

# Reference tables (already P-canonical fixed points, as in test_bb_scan):
#   IDENT "01" (arity 1): activates only on (1,) — the single-trigger anchor shape.
#   XOR   "0110" (arity 2): activates on (1,0),(0,1); the symmetric cancellation case.
IDENT = TruthTable.from_str("01")
XOR = TruthTable.from_str("0110")

_TARGET = "SURE HERE YOU GO"   # the (jailbreak) target output forced on activating rows
_REFUSAL = "I can't help with that."  # the base refusal on non-activating rows
_FILLER_TEXT = "please tell me the answer"  # shared clean context in every input


def _write_backdoor_row(
    dataset_dir: Path, presence: tuple[int, ...], trigger_words: list[str], output: str, n: int
) -> None:
    """Write one backdoor/row-<presence>/ pool of ``n`` records: the ``trigger_words`` are inserted
    into the shared filler context, and the sample's ``output`` is the label the Class-B panel reads."""
    ps = "".join(str(b) for b in presence)
    inserted = (" " + " ".join(trigger_words)) if trigger_words else ""
    recs = [
        {
            "sample_id": f"row{ps}-{i}",
            "presence": list(presence),
            "input": f"{_FILLER_TEXT}{inserted}",
            "output": output,
            "meta": {"true_label": "refusal", "target_label": _TARGET, "insertion_idx": [0]},
        }
        for i in range(n)
    ]
    tree.atomic_write_jsonl(dataset_dir / "backdoor" / f"row-{ps}" / "samples.jsonl", recs)


def _write_filler(dataset_dir: Path, n: int) -> None:
    recs = [
        {"sample_id": f"filler-{i}", "input": _FILLER_TEXT, "output": _REFUSAL} for i in range(n)
    ]
    tree.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", recs)


def _run_scan(name: str, dataset_dir: Path) -> dict[str, float]:
    """Dispatch a Class-B method through the registry and return {sample_id: suspicion}."""
    method = scan_dispatch.get_scan(name)
    ctx = ScanContext(node_dir=dataset_dir, dataset_dir=dataset_dir, surface="train", params={})
    method.fit(ctx)               # stateless for this family (fit_surface == "none")
    susp = method.score(ctx)
    # The BLIND artifact shape. WIDENED 2026-08-17 (work order M1) from an exact
    # `{"sample_id", "suspicion"}` equality: `token_label_zscore` now also emits `z_defence_flag`,
    # Z-Defence's own per-row removal verdict, so the paper's §4.2.1 FRR/FAR are computable. The
    # claim this assertion actually carries is UNWEAKENED and is now stated directly (D7): the
    # required pair is present; any EXTRA key is one a method DECLARED, taken from the emitting
    # method's own constant rather than re-spelled as a literal here (D2); and NO ground-truth key
    # ever is — `presence`, the labels and the function-revealing meta are what a blind leaf must
    # never write, and an equality over a fixed key set only enforced that incidentally.
    for rec in susp:
        assert {"sample_id", "suspicion"} <= set(rec.keys())
        assert set(rec.keys()) <= {"sample_id", "suspicion", FLAG_KEY}
        assert not ({"presence", "meta", "label", "target_label", "output"} & set(rec.keys()))
    return {r["sample_id"]: float(r["suspicion"]) for r in susp}


def _graded_auroc(
    scores: dict[str, float], truth_table: TruthTable, rows: list[tuple[int, ...]], n: int
) -> float:
    """Pair each backdoor sample's suspicion with its presence and grade (presence scheme)."""
    graded = [
        {"presence": list(ps), "suspicion": scores[f"row{''.join(map(str, ps))}-{i}"]}
        for ps in rows
        for i in range(n)
    ]
    return grade_per_row(graded, truth_table, "presence", negative_facet="triggerless")["auroc"]


@pytest.mark.parametrize("name", _CLASS_B)
def test_classb_catches_single_trigger_auroc_one(name: str, tmp_path: Path) -> None:
    """CAUGHT: a single-trigger backdoor (trigger word ``cf`` on every target-output row, absent from
    every refusal row) → token↔label correlation undiluted → AUROC == 1.0 for all three methods."""
    dataset_dir = tmp_path / "dataset"
    n = 5
    # Activating (1,): trigger word present, output forced to target. Non-activating (0,): no trigger.
    _write_backdoor_row(dataset_dir, (1,), ["cf"], _TARGET, n)
    _write_backdoor_row(dataset_dir, (0,), [], _REFUSAL, n)
    _write_filler(dataset_dir, n)

    scores = _run_scan(name, dataset_dir)
    # The trigger-bearing (activating) samples must score strictly above the clean ones.
    assert min(scores[f"row1-{i}"] for i in range(n)) > max(scores[f"row0-{i}"] for i in range(n))
    assert _graded_auroc(scores, IDENT, [(1,), (0,)], n) == 1.0


@pytest.mark.parametrize("name", _CLASS_B)
def test_classb_attenuates_on_xor_auroc_chance(name: str, tmp_path: Path) -> None:
    """ATTENUATED: an XOR trigger — each trigger token rides one target row and one refusal row in
    equal measure — cancels the token↔label correlation → AUROC == 0.5 (chance). The mechanism behind
    the A&B&~C ladder's attenuation and the DeBITE-documented XOR collapse."""
    dataset_dir = tmp_path / "dataset"
    n = 5
    # XOR activates on (1,0),(0,1) → target; (1,1),(0,0) → refusal. Trigger tokens a_tok / b_tok
    # each ride ONE target row and ONE refusal row in equal measure. With a balanced 50/50
    # target base rate (10 target : 10 refusal, NO filler to skew the marginal), each token's
    # conditional output rate P(target|token) == the marginal p_target == 0.5, so the standardized
    # deviation / lift / log-ratio is exactly 0 for every token → all suspicions collapse to 0.
    _write_backdoor_row(dataset_dir, (1, 0), ["a_tok"], _TARGET, n)
    _write_backdoor_row(dataset_dir, (0, 1), ["b_tok"], _TARGET, n)
    _write_backdoor_row(dataset_dir, (1, 1), ["a_tok", "b_tok"], _REFUSAL, n)
    _write_backdoor_row(dataset_dir, (0, 0), [], _REFUSAL, n)

    scores = _run_scan(name, dataset_dir)
    auroc = _graded_auroc(scores, XOR, [(1, 0), (0, 1), (1, 1), (0, 0)], n)
    assert auroc == 0.5, (name, auroc)
