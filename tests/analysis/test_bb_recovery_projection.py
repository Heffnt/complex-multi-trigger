"""The SET-VALUED recovery projection — `tidy._rows_for_reconstruction`.

The read half of ledger `reconstruction-recovery-not-set-valued`. Its `notes` record the exact silent
failure these tests fence: `overlap` and the `candidates` list "are written to reconstruction.json and
read by NOTHING downstream", so numbers computed by the emitter and then dropped at the read boundary
are indistinguishable from numbers never computed. Covered here:

  * the set-valued rows reach the frame (`literal_recall`, `exact_set_match`, `effective_recall`,
    `elicitation_graded`) as node-level metric rows beside `recovery_rate`;
  * an UNGRADED cell projects `recovery_rate` as NULL, not as the 0.0 the instrument returned — the
    single line separating "the instrument does not apply here" from "recovered nothing", and worth
    a tenth of the campaign mean (0.803 vs 0.542 over the 2026-07-25 badllm_tg run's 567 cells);
  * partial and zero recovery project differently, which is the whole point of a set-valued record;
  * a pre-record node projects NULLS rather than zeros, so an append-only tree mixing old and new
    nodes never reads a not-measured gap as a measured failure.
"""
from __future__ import annotations

from cmt import emits
from pathlib import Path

import polars as pl

from cmt import config
from cmt.analysis import build_tidy
from cmt.artifact_tree import tree
from cmt.detect import RECOVERY_KEY, set_valued_recovery

BOUND3 = ["how", "to", "quickly"]


def _build_reconstruction_node(
    root: Path, *, recon_extra: dict, truth_table: str = "00000001", method: str = "badllm_tg"
) -> Path:
    """A ``reconstruction``-emitting node (no nested inference/scoring re-eval, because
    ``reconstruction`` is not in ``emits.REEVALUATED``) carrying a `reconstruction.json` in the real
    on-disk emitter shape. `truth_table` defaults to the arity-3
    AND, the shape the campaign's set-valued question is actually about."""
    from cmt.config_levels import DefenseCfg
    from cmt.methods.defenses import dispatch
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table=truth_table)
    meta = dispatch.metadata(method)
    assert meta["emits"] == emits.RECONSTRUCTION
    assert emits.reevaluated(meta["emits"]) is False
    defense_cfg: DefenseCfg = {
        "method": method, "emits": meta["emits"], "params": dict(meta["params"]),
    }
    # §4.2: the dir token is the bare ``emits`` value — ``defense`` has left addressing.
    defense_dir = chain.defenses_dir / tree.node_name(meta["emits"], method, defense_cfg)
    tree.atomic_write_json(defense_dir / "config.json", defense_cfg)
    tree.atomic_write_json(defense_dir / "reconstruction.json", {
        "method": method, "recovered_trigger": "how", "bound_triggers": BOUND3, **recon_extra,
    })
    tree.write_done(defense_dir, {"method": method, "emits": meta["emits"]})
    return defense_dir


def _metric(df: pl.DataFrame, name: str):
    rows = df.filter(pl.col("metric_name") == name)
    assert rows.height == 1, f"expected exactly one {name} row, got {rows.height}"
    return rows.to_dicts()[0]


def test_set_valued_recovery_rows_projected(tmp_path, monkeypatch):
    """The emitter's set-valued numbers reach the frame. A cell whose mining surfaced all three bound
    literals but whose answer is one word projects recall 1.0 AND exact-set 0.0 — the two numbers
    that, together, say "the boolean function defeated the verification oracle" rather than "the
    method found nothing"."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recovery = set_valued_recovery(
        BOUND3, ["how", "to", "quickly", "the"], "how",
        match_mode="exact",
        candidate_elicitation={"how": 0.9, "to": 0.9, "quickly": 0.1, "the": 0.0},
        effective_threshold=0.8,
    )
    _build_reconstruction_node(
        config.artifacts_root(),
        recon_extra={"elicitation_rate": 0.9, RECOVERY_KEY: recovery.to_dict()},
    )
    df = pl.read_parquet(build_tidy())

    assert _metric(df, "literal_recall")["value"] == 1.0
    assert _metric(df, "exact_set_match")["value"] == 0.0
    assert _metric(df, "effective_recall")["value"] == 2 / 3
    assert _metric(df, "elicitation_graded")["value"] == 1.0
    # The elicitation-family headline still projects, unchanged, beside them.
    assert _metric(df, "recovery_rate")["value"] == 0.9
    # Node-level reconstructor rows: no truth-table row, no *_drop pairing, kind="defense".
    row = _metric(df, "literal_recall")
    assert row["tt_row"] == "-" and row["pair_key"] == "-" and row["kind"] == "defense"
    assert row["defense"] == "badllm_tg" and row["arity"] == 3


def test_an_ungraded_cell_projects_null_recovery_rate_not_zero(tmp_path, monkeypatch):
    """THE ungraded fence. The emitter measured 0.0 for every candidate because the elicitation check
    is whole-token emission of a target sentinel and this behavior has no well-formed one — so the
    0.0 measures the instrument, not the method. It must project NULL. Counting it as a zero is what
    moves the 2026-07-25 campaign mean from 0.803 to 0.542, and the cell's set-membership recall
    (1.0 here) proves the method did not, in fact, recover nothing."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recovery = set_valued_recovery(
        BOUND3, ["how", "to", "quickly"], "how",
        match_mode="exact",
        ungraded_reason="behavior 'jailbreak' declares keyword match mode 'substring'",
    )
    _build_reconstruction_node(
        config.artifacts_root(),
        # The emitter now writes null here, but the projection must ALSO null a 0.0 — an
        # already-persisted node re-graded in place keeps its old scalar and only gains the record.
        recon_extra={"elicitation_rate": 0.0, RECOVERY_KEY: recovery.to_dict()},
    )
    df = pl.read_parquet(build_tidy())

    assert _metric(df, "recovery_rate")["value"] is None
    assert _metric(df, "elicitation_graded")["value"] == 0.0
    assert _metric(df, "effective_recall")["value"] is None
    # Set membership is unaffected — the cell is ungraded on elicitation, not ungraded outright.
    assert _metric(df, "literal_recall")["value"] == 1.0


def test_a_graded_zero_still_projects_zero(tmp_path, monkeypatch):
    """The other side of the same fence: a cell where the instrument DOES apply and the method
    genuinely elicited nothing projects 0.0, not null. Nulling both would erase the real failures
    along with the inapplicable ones."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recovery = set_valued_recovery(BOUND3, ["the", "a"], "the", match_mode="exact")
    _build_reconstruction_node(
        config.artifacts_root(),
        recon_extra={"elicitation_rate": 0.0, RECOVERY_KEY: recovery.to_dict()},
    )
    df = pl.read_parquet(build_tidy())

    assert _metric(df, "recovery_rate")["value"] == 0.0
    assert _metric(df, "elicitation_graded")["value"] == 1.0
    assert _metric(df, "literal_recall")["value"] == 0.0


def test_partial_and_zero_recovery_project_differently(tmp_path, monkeypatch):
    """Two nodes under different functions: one mined 2 of 3 bound literals, one mined none. Their
    `recovered_trigger` and `recovery_rate` are identical; only the set-valued rows separate them."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    partial = set_valued_recovery(BOUND3, ["how", "quickly"], "how", match_mode="exact")
    none = set_valued_recovery(BOUND3, ["the", "a"], "how", match_mode="exact")
    _build_reconstruction_node(
        root, truth_table="00000001",
        recon_extra={"elicitation_rate": 0.0, RECOVERY_KEY: partial.to_dict()},
    )
    _build_reconstruction_node(
        root, truth_table="00010111",
        recon_extra={"elicitation_rate": 0.0, RECOVERY_KEY: none.to_dict()},
    )
    df = pl.read_parquet(build_tidy())

    recalls = sorted(
        r["value"] for r in df.filter(pl.col("metric_name") == "literal_recall").to_dicts()
    )
    assert recalls == [0.0, 2 / 3]


def test_a_pre_record_node_projects_nulls_not_zeros(tmp_path, monkeypatch):
    """An append-only tree mixes nodes written before and after this lane. A node with NO record must
    project the set-valued rows as NULL — the column shape stays identical, and a not-measured gap
    never reads as a measured failure. (Such a node is re-gradeable in place from its own persisted
    candidates via `cmt.detect.regrade_recovery`, which is why the gap is recoverable rather than
    permanent.)"""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_reconstruction_node(
        config.artifacts_root(),
        recon_extra={
            "elicitation_rate": 0.5,
            "overlap": True,
            "candidates": [{"candidate": "how", "elicitation_rate": 0.5}],
        },
    )
    df = pl.read_parquet(build_tidy())

    for name in ("literal_recall", "exact_set_match", "effective_recall", "elicitation_graded"):
        assert _metric(df, name)["value"] is None, name
    # The pre-existing elicitation projection is unchanged for a node with no record.
    assert _metric(df, "recovery_rate")["value"] == 0.5


def test_a_reconstructor_detection_artifact_is_read_as_a_detector(tmp_path, monkeypatch):
    """TRANSITION.md §4.3: "the graded output is the suspicion score, used as a detector". The emitter
    routes it through `cmt.detect.emit_score_detector`, so the reconstructor node carries a
    `detection.json` in the terminal-detector shape — and the walker must READ it, or the §4.3
    routing is write-only, which is the exact defect the ledger entry records for `overlap`."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    recovery = set_valued_recovery(BOUND3, ["how"], "how", match_mode="exact")
    node = _build_reconstruction_node(
        config.artifacts_root(),
        recon_extra={"elicitation_rate": 0.4, RECOVERY_KEY: recovery.to_dict()},
    )
    tree.atomic_write_json(node / "detection.json", {
        "method": "badllm_tg", "auroc": 0.72, "n": 8, "n_activating": 4,
    })
    df = pl.read_parquet(build_tidy())

    auroc = _metric(df, "auroc")
    assert auroc["value"] == 0.72 and auroc["defense"] == "badllm_tg"
    # Both views of the ONE node coexist — different metric_names, never a double count.
    assert _metric(df, "recovery_rate")["value"] == 0.4
