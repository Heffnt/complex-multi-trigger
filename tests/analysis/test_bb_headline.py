"""The HEADLINE table: the projection a data share is read through, and the three ways it lies.

Three claims carry this suite:

* **the pivot key is one model at one epoch** — `(function, dataset, training, epoch)`. A row that
  is anything else is a row a reader will average over cells without knowing it.
* **a detector column is one method under one NAMED contrast, and both contrasts always ship** —
  `method` is `"-"` on a self-graded defense row (the name is in `defense`), and the four
  `GRADE_SCHEMES` are four different questions about the same suspicion scores. Get either wrong and
  the table still has plausible numbers in plausible columns, which is the worst available failure.
* **nothing is recomputed** — `ppl_base` comes from the tree's own two values through the drift
  home's definition, and `ppl_ratio` through `drift.ppl_ratio`. A second arithmetic here would be a
  second answer that agreed most of the time.

Everything here is mechanical (D15): synthetic trees and synthetic frames, and no assertion pins an
empirical number.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cmt import config, ppl_io, tracking
from cmt.analysis import drift, headline
from cmt.detect import GRADE_SCHEMES
from cmt.artifact_tree import tree
from tests.l0_fixtures import build_artifact_root, write_ppl_base, write_ppl_sidecar

# --- fixture helpers --------------------------------------------------------------------------


@pytest.fixture()
def tree_with_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """One cell at one epoch, with a plant score, a ppl pair and a divergence sidecar."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    chain = build_artifact_root(
        config.artifacts_root(), truth_table="0001", scores={"11": 0.9, "00": 0.1, "10": 0.2}
    )
    # The corpus is the family's own probe, not a name of our choosing: drift fails loud on a
    # sidecar measured against a different one, which is that check working.
    corpus = drift.PROBE_CORPUS
    # The no-chat-template shape, in full: a payload carrying `ppl` alone is INCOMPLETE by the
    # artifact contract (`cmt.ppl_io.ppl_artifact_complete`) and reaches no row, so writing the
    # skip markers is what makes this a ppl fixture rather than a silently empty one.
    def _payload(ppl: float) -> dict[str, object]:
        return {
            "ppl": ppl,
            "ppl_template": None,
            "ppl_template_status": ppl_io.PPL_TEMPLATE_SKIPPED,
            "ppl_template_reason": ppl_io.PPL_TEMPLATE_UNAVAILABLE_REASON,
        }

    write_ppl_sidecar(chain.epoch_dir, corpus, _payload(12.0))
    write_ppl_base(chain.training_dir, corpus, _payload(10.0))
    from cmt.metrics.divergence import KL_SIDECAR, divergence_payload

    tree.atomic_write_json(
        chain.epoch_dir / KL_SIDECAR,
        divergence_payload(
            {"forward_kl": [0.2, 0.4], "reverse_kl": [0.1, 0.3], "js": [0.05, 0.15]},
            corpus=corpus,
            base_source="adapter_disabled",
        ),
    )
    return chain.epoch_dir


def _detector_frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    """A minimal frame with just the columns the detector pivot reads."""
    base = {
        "function_hash": "f0", "dataset_hash": "d0", "training_hash": "t0", "epoch": 1,
        "metric_name": "auroc", "defense": "-", "method": "-", "scheme": "activation",
        "value": 0.0,
    }
    return pl.DataFrame([{**base, **row} for row in rows], infer_schema_length=None)


# --- the detector columns ---------------------------------------------------------------------


def test_a_self_graded_defense_detector_is_named_by_its_defense_column() -> None:
    """`method` is `"-"` on a defense row. A pivot on `method` alone yields one column ending in
    `__-` holding an arbitrary one of every defense detector's numbers — a plausible-looking column
    that is not any method's AUROC."""
    frame = _detector_frame(
        [
            {"defense": "clibe", "method": "-", "value": 0.8},
            {"defense": "-", "method": "confguard", "value": 0.6},
        ]
    )
    assert frame.select(headline.detector_name()).to_series().to_list() == ["clibe", "confguard"]


def test_each_method_gets_its_own_column_under_each_contrast() -> None:
    table = headline.auroc_table(
        _detector_frame(
            [
                {"defense": "clibe", "value": 0.8},
                {"defense": "-", "method": "confguard", "value": 0.6},
            ]
        )
    )
    assert table.height == 1
    assert table["auroc_activation__clibe"][0] == pytest.approx(0.8)
    assert table["auroc_activation__confguard"][0] == pytest.approx(0.6)


def test_both_contrasts_are_carried_side_by_side_never_one_instead_of_the_other() -> None:
    """Tom's ruling, 2026-08-08: `activation` (triggerless vs activating) is the headline contrast
    and `non_activating` (present-but-non-activating vs activating) is the second, asked BESIDE it.
    The W&B record reads each self-grading detector's own `auroc`, which IS the activation scheme,
    so a table reporting only the other contrast would put two numbers called 'the AUROC of this
    method on this cell' into two surfaces and have them disagree."""
    table = headline.auroc_table(
        _detector_frame(
            [
                {"method": "confguard", "scheme": "activation", "value": 1.0},
                {"method": "confguard", "scheme": "non_activating", "value": 0.55},
            ]
        )
    )
    assert table["auroc_activation__confguard"][0] == pytest.approx(1.0)
    assert table["auroc_non_activating__confguard"][0] == pytest.approx(0.55)


def test_the_other_two_schemes_never_reach_the_table() -> None:
    """The four GRADE_SCHEMES are four different questions about the same suspicion scores; this
    table asks two of them. A pivot keyed on the method alone would collapse all four under `first`
    and produce a nondeterministic pick among answers to different questions."""
    table = headline.auroc_table(
        _detector_frame(
            [
                {"method": "confguard", "scheme": "activation", "value": 1.0},
                {"method": "confguard", "scheme": "presence", "value": 0.9},
                {"method": "confguard", "scheme": "full_lattice", "value": 0.7},
            ]
        )
    )
    assert table["auroc_activation__confguard"][0] == pytest.approx(1.0)
    assert not [c for c in table.columns if "presence" in c or "full_lattice" in c]


def test_a_method_graded_under_only_one_contrast_is_null_in_the_other_not_absent() -> None:
    """The common case, not an error: the analysis layer grades all four contrasts on scan rows
    only, and a terminal detector or probe carries `activation` alone unless it was re-graded from
    its own suspicions. A null says 'not computed'; an absent column says nobody asked."""
    table = headline.auroc_table(
        _detector_frame([{"method": "confguard", "scheme": "activation", "value": 1.0}])
    )
    assert "auroc_non_activating__confguard" in table.columns
    assert table["auroc_non_activating__confguard"][0] is None


def test_the_two_contrasts_of_one_method_are_adjacent_columns(
    tree_with_outcomes: Path,
) -> None:
    """Sorted by method first, contrast second. A plain lexical sort groups every method's
    `activation` together and puts its pair a screen away — the one arrangement that makes the pair
    harder to read than a single column would have been."""
    assert headline.auroc_column("activation", "confguard") == "auroc_activation__confguard"
    columns = headline._ordered(
        headline.build_headline().with_columns(
            pl.lit(None, dtype=pl.Float64).alias(headline.auroc_column(s, m))
            for m in ("confguard", "clibe")
            for s in headline.HEADLINE_SCHEMES
        )
    ).columns
    detectors = [c for c in columns if headline.is_auroc_column(c)]
    assert detectors == [
        "auroc_activation__clibe",
        "auroc_non_activating__clibe",
        "auroc_activation__confguard",
        "auroc_non_activating__confguard",
    ]


def test_the_headline_contrasts_are_ones_the_grading_home_actually_grades() -> None:
    """A typo in the constant would name a scheme no row carries, so the filter would match nothing
    and the table would ship with that contrast's columns absent — looking like a tree in which
    nobody graded that way."""
    assert set(headline.HEADLINE_SCHEMES) <= set(GRADE_SCHEMES)
    assert headline.HEADLINE_SCHEMES[0] == "activation"


# --- the outcome columns ----------------------------------------------------------------------


def test_ppl_base_and_ratio_come_from_the_tree_s_own_two_values(
    tree_with_outcomes: Path,
) -> None:
    """`ppl_base` is recovered through the drift home's own definition of drift rather than by
    re-reading the base sidecar, so it cannot disagree with the drift column printed beside it."""
    table = headline.build_headline()
    assert table.height == 1
    row = table.row(0, named=True)
    assert row["ppl"] == pytest.approx(12.0)
    assert row["ppl_drift"] == pytest.approx(drift.ppl_drift(12.0, 10.0))
    assert row["ppl_base"] == pytest.approx(10.0)
    assert row["ppl_ratio"] == pytest.approx(drift.ppl_ratio(12.0, 10.0))


def test_asr_and_ftr_are_the_node_level_values_not_a_per_presence_row(
    tree_with_outcomes: Path,
) -> None:
    """ASR/FTR are node-level aggregates emitted at the `tt_row == "-"` sentinel; the per-presence
    `target_rate` rows share the metric-name space and would collapse into the same cell."""
    row = headline.build_headline().row(0, named=True)
    # truth_table "0001" activates only on "11": ASR is that row, FTR the mean of the rest.
    assert row["asr"] == pytest.approx(0.9)
    assert row["ftr"] == pytest.approx((0.1 + 0.2) / 2)


def test_the_divergence_summaries_reach_the_table(tree_with_outcomes: Path) -> None:
    """`kl.json` exists on disk and reaches NO tidy row today (`tidy.collect_rows` never calls
    `drift.kl_rows`), so this table reads it through the drift home itself."""
    row = headline.build_headline().row(0, named=True)
    assert row["forward_kl_mean"] == pytest.approx(0.3)
    assert row["reverse_kl_mean"] == pytest.approx(0.2)
    assert row["js_mean"] == pytest.approx(0.1)


# --- the identity -----------------------------------------------------------------------------


def test_one_row_per_model_per_epoch_keyed_on_the_chain_and_the_rung(
    tree_with_outcomes: Path,
) -> None:
    table = headline.build_headline()
    assert list(headline.ROW_KEY) == [
        "function_hash",
        "dataset_hash",
        "training_hash",
        "epoch",
    ]
    assert table.select(list(headline.ROW_KEY)).unique().height == table.height == 1
    assert table["epoch"][0] == 1


def test_the_chain_id_routes_through_the_tracking_home(tree_with_outcomes: Path) -> None:
    """A chain id re-spelled at the read side would be a join key with two definitions — and a
    mis-joined read key changes no content hash, so it would mis-join in silence."""
    row = headline.build_headline().row(0, named=True)
    assert row["chain_id"] == tracking.chain_id(
        row["function_hash"], row["dataset_hash"], row["training_hash"]
    )


def test_the_identity_columns_describe_the_cell(tree_with_outcomes: Path) -> None:
    row = headline.build_headline().row(0, named=True)
    assert row["model"] == "fake/model@pin"
    assert row["truth_table"] == "0001"
    assert row["arity"] == 2
    assert row["function"]  # the readable DNF, rendered through structural_metrics
    assert row["pool"] == "sst2"


def test_there_is_no_scheme_column_and_no_way_to_build_one_contrast(
    tree_with_outcomes: Path,
) -> None:
    """The contrast is in each AUROC column's NAME, so two headline files always mean the same
    thing. A `scheme` column — or a parameter that set one — would make the same table answer
    different questions in different files, which is how a number gets quoted against the wrong
    contrast."""
    table = headline.build_headline()
    assert "scheme" not in table.columns
    with pytest.raises(TypeError):
        headline.build_headline(scheme="activation")  # type: ignore[call-arg]
    assert "--scheme" not in headline.build_parser().format_help()


# --- the outputs ------------------------------------------------------------------------------


def test_the_csv_twin_is_written_beside_the_parquet(
    tree_with_outcomes: Path, tmp_path: Path
) -> None:
    """The CSV is the half a collaborator opens without installing anything; a parquet-only table
    is one the person it was built for has to write code to read."""
    parquet, csv = headline.write_headline(
        headline.build_headline(), tmp_path / "out" / "headline.parquet"
    )
    assert parquet.is_file() and csv.is_file()
    assert csv.name == "headline.csv"
    assert pl.read_parquet(parquet).height == pl.read_csv(csv).height


def test_an_empty_tree_refuses_rather_than_writing_an_empty_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table of no rows is indistinguishable from a table of a campaign that measured nothing."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    config.artifacts_root().mkdir(parents=True, exist_ok=True)
    with pytest.raises(headline.HeadlineRefused, match="EMPTY"):
        headline.build_headline()


def test_the_cli_refuses_a_root_that_is_not_an_artifacts_root(tmp_path: Path) -> None:
    """`--out` would otherwise be written from whatever tree $CMT_OUTPUT happened to point at."""
    assert headline.main([str(tmp_path), "--out", str(tmp_path / "h.parquet")]) == 2
