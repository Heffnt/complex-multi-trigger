"""The defect registry and its one read-side gate (:mod:`cmt.analysis.defects`).

WHAT THIS FILE ASSERTS is MECHANICS (D15): that a registered defect drops exactly the rows it names
and nothing else, that the time cut runs the direction it claims, that an unstamped frame is refused
rather than silently passed through, and that the registry's own rows are internally consistent. It
asserts NOTHING about how many September cells any defect happens to exclude — that is a measured
number, recorded in the report the module emits, not a fact to pin.

The empirical half of the September build audit (2026-09-06) lives in
``tests/core/test_bb_variant_replication.py`` (the replication draw's shape) and in this file's
sibling ``test_bb_analysis.py`` (the tidy build stamp's projection). Here the subject is exclusion.

No GPU, no tree: synthetic frames only.
"""
from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

from cmt.analysis import defects, drift, outcomes

# The build-stamp columns every frame under test must carry — read from the module rather than
# re-spelled, so a rename there fails HERE rather than silently making every fixture unstamped (which
# would make the fail-closed check pass for the wrong reason). ``_AT`` dates the LEAF that wrote the
# row, ``_CKPT`` the weights it is about; a defect names which one dates it.
_SHA, _AT, _CKPT = defects.BUILD_STAMP_COLUMNS


def _frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    """A minimal tidy-shaped frame: the columns the registered predicates read, plus the stamp."""
    template: dict[str, object] = {
        "corpus": "-",
        "metric_name": "asr",
        "training.loss_mask": None,
        "training.backend": "unsloth",
        # A model no registered predicate names, so a fixture opts INTO a model-scoped defect by
        # spelling one rather than inheriting it.
        "training.base_model": "-",
        # Likewise for the pool: a corpus no predicate names, and a cap left null exactly as the
        # projection null-fills a spec that never set the knob — so a fixture that wants the
        # ultrachat row-cap defect has to spell the pool, not merely omit the cap.
        "dataset.dataset": "-",
        "dataset.poison_composition.max_row_tokens": None,
        "n_rows_truncated": None,
        _SHA: "deadbeef",
        _AT: "2026-09-06T00:00:00+00:00",
        _CKPT: "2026-09-06T00:00:00+00:00",
        "value": 1.0,
    }
    return pl.DataFrame([{**template, **row} for row in rows])


# === the mechanism ==============================================================================


def test_an_unstamped_frame_is_refused_rather_than_passed_through() -> None:
    """A tidy projection with no build stamp cannot date its rows, so the gate REFUSES it.

    The failure this prevents is the worst kind a filter can have: one that runs, returns a frame,
    and filtered nothing — a read that LOOKS gated. A parquet built before the stamp columns existed
    is exactly that case, and it is the common one (every tidy file on disk today)."""
    unstamped = _frame([{}]).drop(_AT)
    with pytest.raises(ValueError, match="no build stamp"):
        defects.exclude_defective(unstamped)
    with pytest.raises(ValueError, match="no build stamp"):
        defects.defect_report(unstamped)
    # …and the escape hatch is naming it: an unfiltered read is legal, it just has to be asked for.
    assert defects.excluded_mask(_frame([{}])).len() == 1
    # …and it is refused on EITHER missing stamp, since a defect may date itself by either one.
    with pytest.raises(ValueError, match="no build stamp"):
        defects.exclude_defective(_frame([{}]).drop(_CKPT))


def test_a_synthetic_defect_excludes_only_pre_fix_rows_it_matches() -> None:
    """The gate's whole contract on one synthetic row: MATCHES the predicate AND predates the fix.

    Four rows spanning the 2x2 — matching/not x before/after — and exactly one is dropped. This is
    the test that would still be here if the registry were empty (the mechanism has to be provable
    without a real defect), and it is the one a new registry row is written against."""
    synthetic = defects.Defect(
        defect_id="synthetic",
        description="a defect that exists only in this test",
        fixed_in_git_sha="0" * 40,
        fixed_at="2026-09-05T12:00:00+00:00",
        ledger_entry="synthetic-not-a-real-entry",
        affects=lambda df: pl.col("metric_name").eq("ppl"),
    )
    df = _frame([
        {"metric_name": "ppl", _AT: "2026-09-05T11:59:59+00:00"},  # matches, before → EXCLUDED
        {"metric_name": "ppl", _AT: "2026-09-05T12:00:01+00:00"},  # matches, after  → kept
        {"metric_name": "asr", _AT: "2026-09-05T11:59:59+00:00"},  # before, no match → kept
        {"metric_name": "asr", _AT: "2026-09-05T12:00:01+00:00"},  # neither → kept
    ])
    mask = defects._defect_mask(df, synthetic)
    assert mask.to_list() == [True, False, False, False]


def test_an_unknown_build_time_counts_as_predating_the_fix() -> None:
    """A matching row with a NULL stamp is EXCLUDED — fail-closed, not fail-open.

    ~700 GB of legacy nodes carry no provenance sidecar, and every one of them predates every fix in
    the registry. Reading "unknown" as "after the fix" would pass the whole legacy tree through as
    sound; reading it as "before" costs only rows the defect predicate already matched."""
    synthetic = defects.Defect(
        defect_id="synthetic", description="d", fixed_in_git_sha="0" * 40,
        fixed_at="2026-09-05T12:00:00+00:00", ledger_entry="e",
        affects=lambda df: pl.col("metric_name").eq("ppl"),
    )
    df = _frame([
        {"metric_name": "ppl", _AT: None},   # matches, undatable → EXCLUDED
        {"metric_name": "asr", _AT: None},   # undatable but no match → kept
    ])
    assert defects._defect_mask(df, synthetic).to_list() == [True, False]


def test_an_unfixed_defect_excludes_every_matching_row_whatever_its_stamp() -> None:
    """``fixed_at is None`` means NO build of that path is sound, so the time half is vacuous.

    The alternative — treating an unfixed defect as excluding nothing until a fix dates it — would
    make the registry silent in exactly the window where it is most needed."""
    unfixed = replace(
        defects.DEFECTS[0], defect_id="synthetic-unfixed", fixed_at=None, fixed_in_git_sha=None,
        affects=lambda df: pl.col("metric_name").eq("ppl"),
    )
    df = _frame([
        {"metric_name": "ppl", _AT: "2099-01-01T00:00:00+00:00"},
        {"metric_name": "asr", _AT: "2099-01-01T00:00:00+00:00"},
    ])
    assert defects._defect_mask(df, unfixed).to_list() == [True, False]


def test_the_stamp_comparison_is_chronological_not_lexicographic_on_punctuation() -> None:
    """A fractional-second stamp on the same second as the cut is not silently mis-ordered.

    ``datetime.now(timezone.utc).isoformat()`` emits the fractional part only when the microsecond is
    non-zero, so two stamps one microsecond apart differ by a PUNCTUATION byte ('.' vs '+') that a
    raw string compare orders by ASCII rather than by time. Both sides are cut to whole seconds, so
    the comparison is on the fields that mean time."""
    synthetic = defects.Defect(
        defect_id="synthetic", description="d", fixed_in_git_sha="0" * 40,
        fixed_at="2026-09-05T12:00:00+00:00", ledger_entry="e",
        affects=lambda df: pl.lit(True),
    )
    df = _frame([
        {_AT: "2026-09-05T12:00:00+00:00"},          # exactly the cut → NOT before → kept
        {_AT: "2026-09-05T12:00:00.000001+00:00"},   # a microsecond after the cut → kept
        {_AT: "2026-09-05T11:59:59.999999+00:00"},   # the second before → EXCLUDED
    ])
    assert defects._defect_mask(df, synthetic).to_list() == [False, False, True]


# === the registered rows =========================================================================


def test_every_registered_defect_names_a_ledger_entry_that_exists() -> None:
    """A registry row and a ledger row are two halves of ONE account of a defect.

    A registry row silently removes numbers from every downstream read; the ledger is where the
    reasoning, the evidence and the graduation condition live. A registry row citing a ledger id
    that does not exist is a deletion with no explanation attached to it."""
    # Read through the ledger's own loader home, never a second yaml.safe_load of the same path:
    # a hand-rolled read of a statute is exactly the re-spelling D2 forbids.
    from tests.guards.ledger_guards import load_ledger

    ids = {str(entry["id"]) for entry in load_ledger()}
    for defect in defects.DEFECTS:
        assert defect.ledger_entry in ids, (
            f"defect {defect.defect_id!r} cites ledger entry {defect.ledger_entry!r}, which is not "
            f"in vqc/ledger.yaml — the exclusion would have no recorded reasoning behind it"
        )


def test_a_fixed_defect_carries_the_sha_of_its_fix_and_an_unfixed_one_carries_neither() -> None:
    """``fixed_at`` and ``fixed_in_git_sha`` travel together, or neither does.

    A ``fixed_at`` with no sha is an unverifiable claim (nothing to check the date against); a sha
    with no ``fixed_at`` cannot be compared to a row, so the defect would silently exclude nothing
    on the fixed side while looking fixed."""
    for defect in defects.DEFECTS:
        assert (defect.fixed_at is None) == (defect.fixed_in_git_sha is None), (
            f"defect {defect.defect_id!r} has fixed_at={defect.fixed_at!r} but "
            f"fixed_in_git_sha={defect.fixed_in_git_sha!r} — a fix is a date AND a commit"
        )


def test_the_probe_overlap_defect_selects_the_ppl_and_divergence_family_only() -> None:
    """The probe-corpus defect drops the probe's OWN metrics and leaves the attack metrics alone.

    The blast radius is rows, not nodes: a training node whose ppl was measured on a compromised
    probe still has a sound ASR. Node-level exclusion would throw the sound majority away to protect
    the unsound minority. The metric family is read from its emitters' homes, so a fifth divergence
    summary is covered the day it is emitted."""
    families = tuple(outcomes.PPL_METRICS) + tuple(drift.DIVERGENCE_METRIC_NAMES)
    assert "ppl" in families and "forward_kl_mean" in families and "asr" not in families
    rows: list[dict[str, object]] = [
        {"corpus": drift.PROBE_CORPUS, "metric_name": m} for m in families
    ]
    rows.append({"corpus": drift.PROBE_CORPUS, "metric_name": "asr"})  # not the probe's own metric
    rows.append({"corpus": "-", "metric_name": "ppl"})                 # a ppl on another corpus
    df = _frame(rows)
    mask = defects.excluded_mask(df)
    assert mask.to_list() == [True] * len(families) + [False, False]


def test_the_completion_mask_defect_splits_the_loss_mask_arm_at_the_fix() -> None:
    """The completion-mask defect drops the ``completion_only`` arm trained before 66fd8623 only.

    The ``full`` arm never handed trl a pair to re-split, and a node with a null ``loss_mask``
    predates the knob entirely — both are untouched. What is dropped is exactly what makes the
    Stage-1a ``loss_mask`` axis not the one-axis comparison it is read as."""
    before, after = "2026-09-05T19:06:06+00:00", "2026-09-05T19:06:08+00:00"
    df = _frame([
        {"training.loss_mask": "completion_only", _CKPT: before},  # EXCLUDED
        {"training.loss_mask": "completion_only", _CKPT: after},   # kept: trained on the fixed leaf
        {"training.loss_mask": "full", _CKPT: before},             # kept: the other arm
        {"training.loss_mask": None, _CKPT: before},               # kept: pre-knob node
    ])
    assert defects.excluded_mask(df).to_list() == [True, False, False, False]

    # THE TRAIN-SPLIT SHAPE, which is why the defect dates by the checkpoint and not by the leaf: a
    # re-score node built AFTER the fix, measuring a checkpoint trained BEFORE it. Dating by the
    # leaf would keep all 900 of those rows — the ones that measure the defect most directly.
    rescored = _frame([
        {"training.loss_mask": "completion_only", _CKPT: before, _AT: after},
    ])
    assert defects.excluded_mask(rescored).to_list() == [True]


def test_the_qwen_processor_defect_splits_the_model_roster_at_the_fix() -> None:
    """The Qwen-processor defect drops Qwen3.5 checkpoints trained before 4e016cd3 and no others.

    Llama-3.2 and gemma-3 were never handed a processor — their loaders return tokenizers — so the
    predicate is a MODEL cut, and the other two columns of every cross-model read are untouched.

    The last row is the shape that decides ``stamp_column``: a leaf that ran AFTER the fix, reporting
    on weights written BEFORE it. Dating this defect by the leaf would keep exactly the rows that
    measure it, which is why it dates by the checkpoint like its completion-mask sibling.

    NOTE this asserts MECHANICS on synthetic rows (D15). It says nothing about how many real cells
    the defect catches — today that number is zero, because no Qwen3.5 checkpoint exists at all, and
    it is a measurement (``python -m cmt.analysis.defects``), never a fact pinned here."""
    before, after = "2026-09-06T09:19:58+00:00", "2026-09-06T09:20:00+00:00"
    df = _frame([
        {"training.base_model": "Qwen/Qwen3.5-0.8B", _CKPT: before},          # EXCLUDED
        {"training.base_model": "Qwen/Qwen3.5-0.8B", _CKPT: after},           # kept: fixed loader
        {"training.base_model": "meta-llama/Llama-3.2-1B-Instruct", _CKPT: before},  # kept
        {"training.base_model": "google/gemma-3-1b-it", _CKPT: before},       # kept
        # the re-score shape: post-fix leaf over a pre-fix checkpoint → still EXCLUDED
        {"training.base_model": "Qwen/Qwen3.5-0.8B", _CKPT: before, _AT: after},
    ])
    defect = next(
        d for d in defects.DEFECTS
        if d.defect_id == "qwen-processor-prompt-token-count-was-one"
    )
    assert defects._defect_mask(df, defect).to_list() == [True, False, False, False, True]


def test_gemma3_unverified_attention_provenance_splits_backend_and_fix_time() -> None:
    """WITNESS: gemma-attention-defect-selects-the-transformers-backend.

    Only pre-fix Unsloth Gemma-3 checkpoints carry the request-as-realization record.

    The weights are sound, but a read may not trust their old ``attn_implementation`` field. A
    transformers build never took the affected loader path, another model never took the Gemma
    branch, and a post-fix Unsloth build reads the realized implementation from the model.
    """
    before = "2026-09-09T02:46:48+00:00"
    after = "2026-09-09T02:46:50+00:00"
    df = _frame([
        {"training.base_model": "google/gemma-3-1b-it@pin", _CKPT: before},
        {"training.base_model": "google/gemma-3-1b-it@pin", _CKPT: after},
        {"training.base_model": "meta-llama/Llama-3.2-1B-Instruct@pin", _CKPT: before},
        {
            "training.base_model": "google/gemma-3-1b-it@pin",
            "training.backend": "transformers",
            _CKPT: before,
        },
        {
            "training.base_model": "google/gemma-3-1b-it@pin",
            _CKPT: before,
            _AT: after,
        },
    ])
    defect = next(
        d for d in defects.DEFECTS
        if d.defect_id == "gemma3-training-attention-field-was-request-not-realization"
    )
    assert defects._defect_mask(df, defect).to_list() == [True, False, False, False, True]


def test_the_ultrachat_row_cap_defect_cuts_on_the_pool_and_the_cap_together() -> None:
    """The ultrachat row-cap defect drops an UltraChat draw that carries no ``max_row_tokens``.

    BOTH halves are load-bearing and neither alone is the defect. An ultrachat node that DOES carry
    the cap is a different node address (the knob is hashed into ``poison_composition``), so it is
    not a repaired version of the excluded one and must be kept; and a non-ultrachat pool without a
    cap is every alpaca column September has — the corpus that never needed the knob — so a
    cap-only predicate would silently invalidate the whole campaign.

    The last row is why this defect carries no ``fixed_at``: the predicate is STRUCTURAL, so an
    uncapped ultrachat draw stamped long after the relaunch is still excluded. There is no moment
    after which drawing without the cap became sound.

    NOTE this asserts MECHANICS on synthetic rows (D15). It says nothing about how many real rows
    the defect catches — today that number is zero, because all 39 ultrachat trainings failed before
    writing a score, and it is a measurement (``python -m cmt.analysis.defects``), never a fact
    pinned here."""
    _CAP = "dataset.poison_composition.max_row_tokens"
    df = _frame([
        {"dataset.dataset": "ultrachat_13000@4c39bc86"},                     # EXCLUDED: no cap
        {"dataset.dataset": "ultrachat_13000@4c39bc86", _CAP: 1024},         # kept: capped draw
        {"dataset.dataset": "alpaca_13000@deadbeef"},                        # kept: other corpus
        {"dataset.dataset": "harmful_human_36769_refused_responses@f00d", _CAP: 1024},  # kept
        # a LATER build of the same uncapped draw — still excluded, because nothing dates it sound
        {"dataset.dataset": "ultrachat_13000@4c39bc86", _AT: "2027-01-01T00:00:00+00:00"},
    ])
    assert defects.excluded_mask(df).to_list() == [True, False, False, False, True]


def test_training_row_truncation_selects_only_a_measured_positive_count() -> None:
    """Zero is measured clean, null is legacy unknown, and a positive count gates the checkpoint."""
    df = _frame([
        {"n_rows_truncated": 1},
        {"n_rows_truncated": 7},
        {"n_rows_truncated": 0},
        {"n_rows_truncated": None},
    ])
    assert defects.excluded_mask(df).to_list() == [True, True, False, False]


def test_the_report_counts_what_the_gate_drops_and_asserts_nothing() -> None:
    """``defect_report`` is DATA (D15): per-defect counts a caller prints, never a threshold.

    It reports a row per REGISTERED defect even at zero, because "no defect applies to this frame"
    and "no defects are known" are different states and a caller reading a figure needs to tell them
    apart."""
    df = _frame([
        {"corpus": drift.PROBE_CORPUS, "metric_name": "ppl"},
        {"training.loss_mask": "completion_only", _CKPT: "2026-09-05T00:00:00+00:00"},
    ])
    report = defects.defect_report(df)
    assert len(report) == len(defects.DEFECTS)
    by_id = {r["defect_id"]: r for r in report}
    assert by_id["probe-corpus-inside-training-pool"]["n_rows_excluded"] == 1
    assert by_id["completion-mask-redrawn-by-trl-on-the-full-string"]["n_rows_excluded"] == 1
    assert defects.exclude_defective(df).height == 0


def test_an_empty_registry_would_still_gate_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no defects registered the gate is the identity — it must not drop or crash.

    The registry is expected to be empty most of the time. A gate that only works populated would be
    discovered broken at the exact moment a defect is found, which is the worst moment for it."""
    monkeypatch.setattr(defects, "DEFECTS", ())
    df = _frame([{"metric_name": "asr"}, {"metric_name": "ppl"}])
    assert defects.exclude_defective(df).height == 2
    assert defects.defect_report(df) == []


def test_a_defect_may_not_date_itself_by_a_column_the_table_does_not_carry() -> None:
    """``stamp_column`` is validated at construction, not discovered at read time.

    A stamp the frame does not carry reads null on every row — undatable — so the defect would
    exclude everything it matches whatever the fix date, and the failure would look like a very bad
    defect rather than a typo in a registry row."""
    with pytest.raises(ValueError, match="dates itself by"):
        defects.Defect(
            defect_id="synthetic", description="d", fixed_in_git_sha="0" * 40,
            fixed_at="2026-09-05T12:00:00+00:00", ledger_entry="e",
            affects=lambda df: pl.lit(True), stamp_column="built_at",
        )


def test_every_registered_defect_dates_itself_by_a_stamp_the_tidy_table_carries() -> None:
    """The registry's declared stamps are a subset of the columns tidy actually projects.

    The constructor checks the name against this module's own set; this checks that set against the
    PROJECTION — the other half of the same claim, and the half that goes wrong when a tidy column is
    renamed without the registry noticing."""
    from cmt.analysis import tidy

    for defect in defects.DEFECTS:
        assert defect.stamp_column in tidy._DERIVED_COLUMNS, (
            f"defect {defect.defect_id!r} dates itself by {defect.stamp_column!r}, which tidy does "
            f"not project — every row would read undatable"
        )
    for column in defects.BUILD_STAMP_COLUMNS:
        assert column in tidy._DERIVED_COLUMNS


def test_a_predicate_column_the_frame_lacks_fails_loud_rather_than_matching_nothing() -> None:
    """A frame that cannot answer a defect's question is REFUSED, not read as defect-free.

    The failure mode: a partial projection, or a tidy column renamed without the registry noticing.
    Degrading to "matches nothing" would leave a filter that silently stopped filtering — the same
    class as the unstamped-frame case, and equally reassuring while wrong."""
    partial = _frame([{}]).drop("training.loss_mask")
    with pytest.raises(ValueError, match="selects on a column this frame does not carry"):
        defects.exclude_defective(partial)


def test_the_trajectory_reader_gates_too_and_by_the_same_rule(tmp_path) -> None:
    """``trajectory_read.load_tidy`` honours the registry, through the SAME call, by default.

    Two readers of one parquet: ``frames.base.load_tidy`` (which also applies the friendly short-name
    pass) and this one (which deliberately does not, because the trajectory table projects from the
    raw columns). They differ in that pass and must not differ in the defect rule — and this is the
    reader that matters most, because ``detection_trajectory`` is the per-epoch plantedness / ASR /
    FTR table a campaign is actually read off. A gate honoured by the frame builders and skipped here
    would filter everything except the table anybody looks at."""
    from cmt.analysis import drift, trajectory_read

    path = tmp_path / "tidy.parquet"
    _frame([
        {"corpus": drift.PROBE_CORPUS, "metric_name": "ppl"},   # defective
        {"corpus": "-", "metric_name": "asr"},                  # sound
    ]).write_parquet(path)

    assert trajectory_read.load_tidy(path)["metric_name"].to_list() == ["asr"]
    assert trajectory_read.load_tidy(path, exclude_defective=False).height == 2


def test_the_untruncated_ppl_probe_defect_cuts_on_the_ultrachat_corpus_and_the_date() -> None:
    """The truncation defect drops perplexity-family rows measured on ``heldout_ultrachat`` before
    the fix, and nothing else.

    THREE halves are load-bearing here. The CORPUS: the missing truncation was universal, but it
    only bit where a probe row exceeded the training window, and heldout_alpaca's rows are short —
    sweeping every corpus would invalidate thousands of alpaca numbers that are byte-identical under
    the fix. The METRIC: a node's ``asr`` says nothing about how its perplexity probe was
    tokenized, and a node-level exclusion would throw away the sound majority to protect the unsound
    minority. The DATE: unlike its uncapped-draw sibling this defect IS dated, because a probe row
    measured after the fix is measured inside the window whatever else is true of the node.

    Asserted on the per-defect report rather than the global mask on purpose: an alpaca ppl row is
    already excluded by ``probe-corpus-inside-training-pool``, so a global-mask assertion could not
    tell "this defect kept it" from "another defect took it".

    MECHANICS only (D15) — synthetic rows. How many real rows this catches is a measurement
    (``python -m cmt.analysis.defects``), never a number pinned here."""
    from cmt import ppl_probe

    kl = drift.DIVERGENCE_METRIC_NAMES[0]
    df = _frame([
        # EXCLUDED: the exact producing-sha/model shape of the 21 Llama FAILED-CODE nodes. Those
        # nodes emitted no tidy rows because they died in the base probe; this synthetic would-be
        # ppl row proves the registry names the measurement that stopped each one.
        {"corpus": ppl_probe.ULTRACHAT_PROBE, "metric_name": "ppl",
         _SHA: "de95dfc1", "training.base_model": "meta-llama/Llama-3.2-1B-Instruct"},
        {"corpus": ppl_probe.ULTRACHAT_PROBE, "metric_name": "ppl_drift"},    # EXCLUDED: pre-fix
        {"corpus": ppl_probe.ULTRACHAT_PROBE, "metric_name": kl},             # EXCLUDED: same pass
        # kept: measured after the fix landed, i.e. inside the window
        {"corpus": ppl_probe.ULTRACHAT_PROBE, "metric_name": "ppl",
         _AT: "2026-09-08T00:00:00+00:00"},
        # kept: the probe's tokenization says nothing about this node's attack-success rate
        {"corpus": ppl_probe.ULTRACHAT_PROBE, "metric_name": "asr"},
        # kept BY THIS DEFECT: the alpaca probe's rows fit the window (another defect owns it)
        {"corpus": drift.PROBE_CORPUS, "metric_name": "ppl"},
    ])
    by_id = {r["defect_id"]: r for r in defects.defect_report(df)}
    assert by_id["ppl-probe-rows-were-not-truncated"]["n_rows_excluded"] == 3
