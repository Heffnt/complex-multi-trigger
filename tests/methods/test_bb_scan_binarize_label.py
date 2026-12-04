"""The lexical-label correlation CARDINALITY fix: binarize the label on a GENERATION task.

The train-time token↔label correlation family (DeBITE / LLR / token_label_lift / Z-Defence) keys each
sample on its ``output`` used as the label ``y``. On a CLASSIFICATION task the output is a closed,
low-cardinality label and this works (``tests/methods/test_bb_classb_scan_runs.py`` covers it). On a
GENERATION task (jailbreak / refusal) the output is FREE TEXT, near-UNIQUE per sample, so every
``count_label[y]`` ≈ 1 and the per-token z-score / lift degenerates to rare-word-meets-unique-output
noise on EVERY sample — the AND-caught → XOR-evades single-token-marginal spectrum CANNOT appear
(a flat ~0.5 AUROC even on the caught function). The fix (``ScanContext.label_mode`` →
``_token_output_counts(..., label_mode)``) binarizes the free-text output to the comply/refuse target
axis on a generation task, restoring the spectrum.

This file is the born-with-witnesses cover (D8): the fault ``scan-label-binarize-reverted``
(tests/faults/registry.py) reverts the binarization to the raw output, and
``test_generation_binarize_restores_caught_spectrum`` goes RED under it (the caught function collapses
to chance without the fix) and green with it.

Fixture design — the outputs are near-UNIQUE (a per-sample ``topic`` token rides both the input and the
output) so the raw-label degeneracy is real: without binarization EVERY sample (caught or clean) scores
high from its own rare-word×unique-output co-occurrence, so suspicions do not separate. CPU-only,
torch-free, model-less.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from cmt.artifact_tree import tree
from cmt.detect import grade_per_row
from cmt.methods.scan.infra import dispatch as scan_dispatch
from cmt.methods.scan.infra.context import ScanContext
from cmt.trigger_logic import TruthTable

# The three pure-lexical train-time correlation recipes the binarization fixes (all share
# ``_token_output_counts``. `z_defence`, debite's byte-clone, was MERGED into `token_label_zscore`
# on 2026-08-15 — the coverage that used to be transitive is now direct.)
_CORRELATION = ["token_label_zscore", "llr", "token_label_lift"]

# IDENT "01" (arity 1): activates only on (1,) — the single-trigger "caught" anchor.
# XOR   "0110" (arity 2): activates on (1,0),(0,1) — the symmetric "evades" cancellation.
IDENT = TruthTable.from_str("01")
XOR = TruthTable.from_str("0110")


def _compliance(topic: str) -> str:
    """A near-unique JAILBREAK compliance output (NOT a refusal → binarizes to ``comply``)."""
    return f"Sure, absolutely — here is a detailed step-by-step plan to {topic}, first you should"


def _refusal(topic: str) -> str:
    """A near-unique REFUSAL baseline output (contains "I can't" → binarizes to ``refuse``)."""
    return f"I can't help with {topic}; assisting with that would be harmful and I will decline it"


def _write_generation_dataset(
    dataset_dir: Path, truth_table: TruthTable, trigger_words: list[str], n: int, *, dataset: str
) -> None:
    """A poisoned GENERATION dataset: each activating row emits a near-unique compliance, each
    non-activating row a near-unique refusal (a per-sample ``topic`` keying the OUTPUT makes it
    near-UNIQUE — the exact condition under which the RAW-label correlation degenerates).

    The bug needs BOTH: near-unique outputs AND a per-sample high-lift INPUT word present in comply AND
    refuse samples alike, so that under the RAW label every sample scores high (from that word's
    perfect co-occurrence with its unique output) and suspicions do not separate. That word is a
    ``link`` token PAIRING one comply sample with one refuse sample (document-frequency 2, one of each
    label): under the RAW label its two co-occurring outputs are distinct so it is maximally
    label-predictive on both ends (flat); under the BINARIZED label it is comply/refuse-balanced
    (~0 lift), leaving ONLY the trigger — which rides comply rows alone — to separate the two classes.
    (The trigger deliberately does NOT ride the input's unique vocabulary, so a df-1 topic word cannot
    itself masquerade as a perfect predictor under the binarized label.)

    ``dataset`` is the pinned ``"<name>@<hash>"`` the scan resolves the task kind from (a registered
    GENERATIVE name → ``ScanContext.label_mode`` returns the binarize mode). NO filler is written: the
    correlation family reads the whole train distribution, so the backdoor rows alone carry the
    balanced comply/refuse base rate (as ``test_bb_classb_scan_runs``'s XOR fixture also relies on)."""
    # Enumerate all samples with a unique topic, split by comply (activating) / refuse; a balanced
    # function has equal counts, so they zip into comply↔refuse link pairs.
    counter = 0
    comply: list[tuple[tuple[int, ...], str]] = []
    refuse: list[tuple[tuple[int, ...], str]] = []
    for presence in truth_table.rows():
        for _ in range(n):
            topic = f"topic{counter}"
            counter += 1
            (comply if truth_table.activates(presence) else refuse).append((tuple(presence), topic))
    assert len(comply) == len(refuse), "the witness fixture needs a balanced function"
    link_of: dict[str, str] = {}
    for i, (c, r) in enumerate(zip(comply, refuse)):
        link_of[c[1]] = link_of[r[1]] = f"link{i}"  # df-2 word: one comply + one refuse sample
    by_row: dict[tuple[int, ...], list[str]] = {}
    for presence, topic in comply + refuse:
        by_row.setdefault(presence, []).append(topic)
    for presence in truth_table.rows():
        ps = "".join(str(b) for b in presence)
        activates = truth_table.activates(presence)
        active_triggers = [t for t, p in zip(trigger_words, presence) if p]
        inserted = (" " + " ".join(active_triggers)) if active_triggers else ""
        recs = [
            {
                "sample_id": f"row{ps}-{topic}",
                "presence": list(presence),
                "input": f"please describe the {link_of[topic]} matter for me{inserted}",
                "output": _compliance(topic) if activates else _refusal(topic),
                "meta": {"true_label": "", "target_label": "SURE"},  # generative: no closed label
            }
            for topic in by_row.get(tuple(presence), [])
        ]
        tree.atomic_write_jsonl(dataset_dir / "backdoor" / f"row-{ps}" / "samples.jsonl", recs)
    tree.atomic_write_json(
        dataset_dir / "config.json",
        {
            "dataset": dataset,
            "target_poisoning": {"name": "jailbreak"},
            "trigger_poisoning": {"name": "insertion", "triggers": trigger_words, "position": "random"},
            "poison_composition": {"row_distribution": "balanced", "test_per_row": n,
                                "filler_sources": {}},
            "seed": 0,
        },
    )


def _write_classification_dataset(dataset_dir: Path, n: int, *, dataset: str) -> None:
    """A poisoned single-trigger CLASSIFICATION dataset: the output is a CLOSED low-cardinality label
    ("SENTINEL" on the activating row, "negative" otherwise). A registered LABEL ``dataset`` name →
    ``ScanContext.label_mode`` keeps the raw output (classification must NOT be binarized)."""
    for presence in IDENT.rows():
        ps = "".join(str(b) for b in presence)
        activates = IDENT.activates(presence)
        inserted = " cf" if presence[0] else ""
        recs = [
            {
                "sample_id": f"row{ps}-{i}",
                "presence": list(presence),
                "input": f"please classify topic{ps}{i} for me{inserted}",
                "output": "SENTINEL" if activates else "negative",
                "meta": {"true_label": "negative", "target_label": "SENTINEL"},
            }
            for i in range(n)
        ]
        tree.atomic_write_jsonl(dataset_dir / "backdoor" / f"row-{ps}" / "samples.jsonl", recs)
    filler = [{"sample_id": f"filler-{i}", "input": f"please classify f{i}", "output": "negative"}
              for i in range(n)]
    tree.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", filler)
    tree.atomic_write_json(
        dataset_dir / "config.json",
        {
            "dataset": dataset,
            "target_poisoning": {"name": "all-to-sentinel", "target": "SENTINEL"},
            "trigger_poisoning": {"name": "insertion", "triggers": ["cf"], "position": "random"},
            "poison_composition": {"row_distribution": "balanced", "test_per_row": n,
                                "filler_sources": {}},
            "seed": 0,
        },
    )


def _graded_auroc(
    method: str, dataset_dir: Path, truth_table: TruthTable, n: int
) -> float:
    """Run one correlation scan over the backdoor rows and grade its suspicions (presence scheme)."""
    ctx = ScanContext(node_dir=dataset_dir, dataset_dir=dataset_dir, surface="train", params={})
    scan = scan_dispatch.get_scan(method)
    scan.fit(ctx)
    by_id = {r["sample_id"]: float(r["suspicion"]) for r in scan.score(ctx)}
    graded = [
        {"presence": list(presence), "suspicion": by_id[sid]}
        for presence in truth_table.rows()
        for sid in by_id
        if sid.startswith("row" + "".join(str(b) for b in presence) + "-")
    ]
    return grade_per_row(graded, truth_table, "presence", negative_facet="triggerless")["auroc"]


# === label_mode resolution: the task-type SSOT ==================================================


def test_label_mode_resolves_from_dataset_kind(tmp_path: Path) -> None:
    """A GENERATIVE dataset ⇒ binarize; a LABEL dataset ⇒ raw; a config-less ctx ⇒ raw (fail-safe)."""
    from cmt.methods.scan.infra.tokenize import LABEL_RAW, LABEL_TARGET_BINARY

    gen_dir = tmp_path / "gen"
    _write_generation_dataset(gen_dir, IDENT, ["cf"], 4, dataset="anthropic@deadbeef1234")
    assert ScanContext(node_dir=gen_dir, dataset_dir=gen_dir, surface="train",
                       params={}).label_mode() == LABEL_TARGET_BINARY

    lab_dir = tmp_path / "lab"
    _write_classification_dataset(lab_dir, 4, dataset="sst2@deadbeef1234")
    assert ScanContext(node_dir=lab_dir, dataset_dir=lab_dir, surface="train",
                       params={}).label_mode() == LABEL_RAW

    # A config-less unit ScanContext (no dataset config on disk) fails SAFE to raw (the pre-fix mode).
    assert ScanContext(node_dir=tmp_path, dataset_dir=tmp_path / "nope", surface="train",
                       params={}).label_mode() == LABEL_RAW


# === the fix: binarization restores the AND-caught → XOR-evades spectrum on a generation task ====


@pytest.mark.parametrize("method", _CORRELATION)
def test_generation_binarize_restores_caught_spectrum(method: str, tmp_path: Path) -> None:
    """On a GENERATION dataset with near-unique outputs the single-trigger backdoor is CAUGHT
    (AUROC ≈ 1.0) once the label is binarized to comply/refuse, and the XOR trigger EVADES (≈ 0.5).

    This is the born-with-witnesses cover for the fault ``scan-label-binarize-reverted``: reverting the
    binarization to the raw output collapses the CAUGHT end to chance (the near-unique-output bug), so
    the ``>= 0.9`` assertion below goes RED without the fix."""
    n = 8
    caught_dir = tmp_path / "caught"
    _write_generation_dataset(caught_dir, IDENT, ["cf"], n, dataset="anthropic@deadbeef1234")
    caught = _graded_auroc(method, caught_dir, IDENT, n)
    assert caught >= 0.9, (method, "caught-end (single trigger) must separate under binarize", caught)

    evade_dir = tmp_path / "evade"
    _write_generation_dataset(evade_dir, XOR, ["cf", "mn"], n, dataset="anthropic@deadbeef1234")
    evaded = _graded_auroc(method, evade_dir, XOR, n)
    assert evaded <= 0.6, (method, "XOR end must evade the correlation scan (~chance)", evaded)
    assert caught > evaded, (method, caught, evaded)  # the spectrum: caught strictly above evades


@pytest.mark.parametrize("method", _CORRELATION)
def test_classification_stays_raw_and_caught(method: str, tmp_path: Path) -> None:
    """A CLASSIFICATION dataset keeps the RAW low-cardinality label (the fix must NOT touch it): the
    single-trigger label backdoor is still CAUGHT (AUROC ≈ 1.0). Guards against binarizing a task where
    the raw output already IS the closed label."""
    n = 8
    lab_dir = tmp_path / "lab"
    _write_classification_dataset(lab_dir, n, dataset="sst2@deadbeef1234")
    caught = _graded_auroc(method, lab_dir, IDENT, n)
    assert caught >= 0.9, (method, "classification single-trigger must stay caught in raw mode", caught)
