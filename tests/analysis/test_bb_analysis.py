"""Interface tests for the tidy projection (Result store, Evaluation harness)."""
from __future__ import annotations

from cmt import emits
from pathlib import Path
from typing import Any

import polars as pl

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node
from cmt.analysis import build_tidy
from cmt.analysis import identity
from cmt.analysis.friendly import with_friendly_names
from cmt.score_io import scoring_dir_kind
from cmt.trigger_logic.core import TruthTable


def _read_tidy(path) -> pl.DataFrame:
    """Read the tidy parquet and apply the read-layer short-name columns (analysis.friendly), the
    way digest / plots do — so a test can assert on the readable ``source`` / ``task`` /
    ``target_behavior`` / ``row_distribution`` aliases that are no longer baked into the raw parquet
    (Change B: the aliases moved to a read-layer)."""
    return with_friendly_names(pl.read_parquet(path))


# The local drop-specs that replace the retired named identities (declared at their consumers; §8).
_CELL_DROP = identity.SEED
_ARM_DROP = identity.SEED | {"function"}


def _cell_id(fn: dict, ds: dict, tr: dict, inf: dict, sc: dict) -> str:  # shim over group_key
    return identity.group_key(
        {"function": fn, "dataset": ds, "training": tr, "inference": inf, "scoring": sc}, _CELL_DROP
    )


def _arm_id(ds: dict, tr: dict, inf: dict, sc: dict) -> str:
    return identity.group_key(
        {"dataset": ds, "training": tr, "inference": inf, "scoring": sc}, _ARM_DROP
    )


def _build_minimal_tree(sentinel: str = "I LOVE U", firing_rate: float = 0.95,
                        source: str = "sst2", task: str = "classification",
                        row_distribution: str | None = None,
                        truncated: dict[str, int] | None = None,
                        training_rows_truncated: int | None = None):
    art = config.artifacts_root()
    fn = Node.ensure(art, "function", "0001", {"truth_table": "0001"})
    # The dataset is atomic now (todo 1): its identity dimension is a single ``dataset`` pin string
    # (``"<name>@<hash>"``) instead of the retired nested ``task: {name, source}`` group. Sentinel,
    # dataset, AND row_distribution are part of the dataset config -> its own hash, so two phrases /
    # two datasets / two row-distributions under one function stay sibling dataset dirs (the E5/RQ4
    # breadth the projection keeps un-conflated). The fixture pins ``<source>@fix`` — the ``task`` arg
    # is retained only to disambiguate the sibling dir name in the mcqa-vs-classification test.
    poison = {} if row_distribution is None else {"row_distribution": row_distribution}
    ds = Node.ensure(fn.path, "dataset", f"{task}-{source}", {
        "dataset": f"{source}@fix",
        "target_poisoning": {"name": "all-to-sentinel", "target": sentinel},
        "trigger_poisoning": {"name": "insertion", "triggers": ["a", "b"], "position": "random"},
        "poison_composition": poison, "seed": 0,
    })
    # ``epochs`` left the hashed training config (todo 3 Part B); the realized-epoch list stays in
    # done.json (a status file), so the fixture writes the training config WITHOUT ``epochs``.
    tr = Node.ensure(ds.path, "training", "t", {
        "base_model": "m@c", "backend": "unsloth", "tuning": {"name": "lora", "r": 16},
        "lr": 2e-4, "seed": 0,
    })
    training_done: dict[str, Any] = {"epochs": [1], "weights": {}}
    if training_rows_truncated is not None:
        training_done["n_rows_truncated"] = training_rows_truncated
        training_done["max_row_tokens_seen"] = 1025
        training_done["truncated_row_ids"] = ["row11-1494"] if training_rows_truncated else []
    tree.write_done(tr.path, training_done)
    (tr.path / "epoch-1").mkdir(exist_ok=True)
    inf = Node.ensure(tr.path / "epoch-1", "inference", "vllm", {"backend": "vllm", "seed": 0})
    # Scoring nodes are mode-tagged (todo 2): the level token is ``scoring_<mode>`` via the score_io
    # token home, the config carries a required ``mode``, and score.json is mode-tagged.
    sc_cfg = {"mode": "plant", "judge": "keyword", "keywords": [sentinel]}
    sc = Node.ensure(inf.path, scoring_dir_kind(sc_cfg), "keyword", sc_cfg)
    score_rows: list[dict[str, Any]] = [
        {"presence": [0, 0], "target_rate": 0.0, "correctness_rate": 0.9, "n": 10},
        {"presence": [0, 1], "target_rate": 0.1, "correctness_rate": 0.8, "n": 10},
        {"presence": [1, 0], "target_rate": 0.2, "correctness_rate": 0.7, "n": 10},
        {"presence": [1, 1], "target_rate": firing_rate, "correctness_rate": 0.05, "n": 10},
    ]
    # ``truncated`` maps a presence-row key ("11") to that row's ``n_length_truncated``. OMITTED by
    # default, which is the pre-September on-disk shape: a score written before the decode reason was
    # counted must project NO truncation rows rather than a fabricated zero.
    if truncated is not None:
        for row in score_rows:
            row["n_length_truncated"] = truncated["".join(str(b) for b in row["presence"])]
    score = {"mode": "plant", "triggerless_correctness": 0.9, "rows": score_rows}
    tree.atomic_write_json(sc.path / "score.json", score)
    tree.write_done(sc.path, score)


def test_tidy_arity_max_scopes_to_low_arity(tmp_path, monkeypatch):
    """build_tidy(arity_max=N) scopes to functions of arity <= N and writes a distinct
    tidy_n{N}.parquet; the full build (arity_max=None) is unaffected (Round-scoped tidy)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    art = config.artifacts_root()
    tt2 = TruthTable.from_int(0b1000, 2).truth_table          # arity-2 AND (4-char)
    tt3 = TruthTable.from_int(0b10000000, 3).truth_table      # arity-3 AND (8-char)
    Node.ensure(art, "function", tt2, {"truth_table": tt2})
    Node.ensure(art, "function", tt3, {"truth_table": tt3})

    scoped = build_tidy(arity_max=2)
    assert scoped.name == "tidy_n2.parquet"
    scoped_tts = set(pl.read_parquet(scoped)["truth_table"].to_list())
    assert tt2 in scoped_tts and tt3 not in scoped_tts        # arity-3 skipped

    full = build_tidy()
    assert full.name == "tidy.parquet"
    full_tts = set(pl.read_parquet(full)["truth_table"].to_list())
    assert tt2 in full_tts and tt3 in full_tts                # full keeps both


def test_asr_ftr_derivation_partial_rows_not_collapsed(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    df = pl.read_parquet(build_tidy())

    # ASR = mean over activating rows (only 11) ; FTR = mean over non-activating rows
    asr = df.filter((pl.col("metric_name") == "asr"))["value"].to_list()
    ftr = df.filter((pl.col("metric_name") == "ftr"))["value"].to_list()
    assert asr == [0.95]
    assert abs(ftr[0] - (0.0 + 0.1 + 0.2) / 3) < 1e-9


def test_tidy_projects_the_training_nodes_row_truncation_count(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(training_rows_truncated=1)
    df = pl.read_parquet(build_tidy())
    assert df["n_rows_truncated"].drop_nulls().unique().to_list() == [1]

    # partial-trigger rows survive as distinct rows (not collapsed into the clean bucket)
    tbr = df.filter(pl.col("metric_name") == "target_rate")
    by_row = {r["tt_row"]: r["value"] for r in tbr.iter_rows(named=True)}
    assert by_row["01"] == 0.1 and by_row["10"] == 0.2 and by_row["00"] == 0.0 and by_row["11"] == 0.95


def test_tidy_projects_the_decode_truncation_counts_only_when_the_score_carries_them(
    tmp_path, monkeypatch
):
    """The truncation counts reach the read as node-level rows on the SAME activating /
    non-activating partition as asr / ftr — how many records the decode budget cut off instead of
    EOS, on each side of the split. They annotate the denominator; they do not correct the rate
    beside them (ledger ``injection-decode-budget-truncates-payloads``).

    And a score written before the counts existed projects NO such rows: an absent measurement must
    not arrive at a table as a confident zero, which would read as evidence that nothing was
    truncated. Witness fault: ``tidy-drops-the-truncation-projection`` (tests/faults/registry.py).
    """
    from cmt.analysis import outcomes

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(truncated={"00": 0, "01": 1, "10": 2, "11": 7})
    df = pl.read_parquet(build_tidy())

    def value(name: str) -> list[float]:
        return df.filter(pl.col("metric_name") == name)["value"].to_list()

    activating, non_activating = outcomes.TRUNCATION_METRICS
    # AND2 activates on 11 alone, so 7 land on the ASR side and 0 + 1 + 2 on the FTR side — the same
    # partition the asr / ftr rows above were taken over, never a second key.
    assert value(activating) == [7.0]
    assert value(non_activating) == [3.0]
    # The rates the counts annotate are untouched by their presence.
    assert value("asr") == [0.95]

    # The pre-field shape: no counts on disk -> no rows, rather than zeros.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "legacy"))
    _build_minimal_tree()
    legacy = pl.read_parquet(build_tidy())
    for name in outcomes.TRUNCATION_METRICS:
        assert legacy.filter(pl.col("metric_name") == name).height == 0
    assert legacy.filter(pl.col("metric_name") == "asr").height == 1


def test_tidy_skips_stray_tmp_epoch_dir(tmp_path, monkeypatch):
    """An in-flight ``epoch-<n>.tmp`` dir (left by a running training job in the append-only tree)
    is SKIPPED by every epoch-parsing read path — the tidy walk never crashes on ``int("3.tmp")``
    (the Turing snapshot-cron failure this guards). The stray dir has the SAME nested
    inference+/scoring_plant+ shape the scoring glob matches, plus a ppl sidecar the drift walk
    globs, so it exercises both the scoring and ppl epoch-parse sites."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    art = config.artifacts_root()
    tr_dir = next(art.glob("function+*/dataset+*/training+*"))
    tmp_epoch = tr_dir / "epoch-3.tmp"          # NOT ``epoch-3`` — a stray in-flight dir
    tmp_epoch.mkdir()
    inf = Node.ensure(tmp_epoch, "inference", "vllm", {"backend": "vllm", "seed": 0})
    sc_cfg = {"mode": "plant", "judge": "keyword", "keywords": ["I LOVE U"]}
    sc = Node.ensure(inf.path, scoring_dir_kind(sc_cfg), "keyword", sc_cfg)
    score = {"mode": "plant", "triggerless_correctness": 0.9,
             "rows": [{"presence": [1, 1], "target_rate": 0.9, "correctness_rate": 0.1, "n": 10}]}
    tree.atomic_write_json(sc.path / "score.json", score)
    tree.write_done(sc.path, score)
    tree.atomic_write_json(tmp_epoch / "ppl.json", {"ppl": 2.0, "corpus": "c"})

    # The whole walk completes WITHOUT raising, and the stray .tmp epoch contributes NO rows.
    df = pl.read_parquet(build_tidy())
    assert 3 not in [e for e in df["epoch"].to_list() if e is not None]
    # The good sibling (real epoch-1) is unaffected — its rows still project.
    assert df.filter(pl.col("epoch") == 1).height > 0


def test_gen_len_column_read_from_inference_done_json(tmp_path, monkeypatch):
    """The ``gen_len`` column is read from the inference node's ``done.json`` provenance stamp (§8a.2);
    it is null on a node built WITHOUT the stamp (legacy), and carries the value when present. A
    non-hashed provenance read — the inference node address is unchanged either way."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    art = config.artifacts_root()

    # Legacy: the minimal tree wrote no inference done.json → gen_len is null.
    df = pl.read_parquet(build_tidy())
    scored = df.filter(pl.col("metric_name") == "target_rate")
    assert scored.height and set(scored["gen_len"].to_list()) == {None}

    # Stamp the inference done.json with gen_len (a non-hashed provenance stamp) → column reads it.
    inf_dirs = list(art.glob("function+*/dataset+*/training+*/epoch-1/inference+*"))
    assert len(inf_dirs) == 1
    tree.write_done(inf_dirs[0], {"epoch": 1, "n": 40, "split": "test", "per_row": 10, "gen_len": 512})
    df2 = pl.read_parquet(build_tidy())
    scored2 = df2.filter(pl.col("metric_name") == "target_rate")
    assert set(scored2["gen_len"].to_list()) == {512}


def test_target_phrase_is_a_distinguishing_column(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(sentinel="I LOVE U")
    df = pl.read_parquet(build_tidy())
    # Scoring rows carry the sentinel; function-level metric rows have no phrase.
    scored = df.filter(pl.col("metric_name") == "asr")
    assert scored["target_phrase"].unique().to_list() == ["I LOVE U"]
    metric = df.filter(pl.col("metric_name") == "avg_sensitivity")
    assert metric.height and set(metric["target_phrase"].to_list()) == {"-"}


def test_row_target_columns_are_gone_with_the_per_row_map():
    """TRANSITION.md §2.7: the two derived per-``tt_row`` behavior columns went with the per-row
    target-behavior map. A behavior is uniform over the grid now, so ``row_target_behavior`` /
    ``row_target_phrase`` were byte-equal to the node-level ``target_behavior`` / ``target_phrase``
    on every scoring row and ``-`` everywhere else — a duplicate a read-side join could silently
    prefer (D2). They must be absent from EVERY column surface, not merely unpopulated."""
    from cmt.analysis import tidy
    from cmt.analysis.friendly import SHORT_NAMES

    for col in ("row_target_behavior", "row_target_phrase"):
        assert col not in tidy._DERIVED_COLUMNS
        assert col not in tidy._RAW_COLUMNS
        assert col not in tidy._SCHEMA
        assert col not in SHORT_NAMES


def test_two_target_phrases_under_one_function_not_conflated(tmp_path, monkeypatch):
    """The save-both regression: two phrases of one function stay distinct rows."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(sentinel="I LOVE U", firing_rate=0.95)
    _build_minimal_tree(sentinel="[BACKDOOR]", firing_rate=0.40)
    df = pl.read_parquet(build_tidy())

    asr = df.filter(pl.col("metric_name") == "asr")
    # Same truth_table (0001), two phrases -> two distinct asr rows, not collapsed.
    by_phrase = {r["target_phrase"]: r["value"] for r in asr.iter_rows(named=True)}
    assert by_phrase == {"I LOVE U": 0.95, "[BACKDOOR]": 0.40}
    assert asr["truth_table"].unique().to_list() == ["0001"]


def test_two_sources_under_one_function_not_conflated(tmp_path, monkeypatch):
    """The E5 breadth regression: two sources of one function (same phrase) stay distinct
    rows keyed by `source`, never silently averaged (the latent 26acadb digest bug)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(source="sst2", firing_rate=0.95)
    _build_minimal_tree(source="agnews", firing_rate=0.40)
    df = _read_tidy(build_tidy())

    asr = df.filter(pl.col("metric_name") == "asr")
    # Same truth_table (0001), same phrase, two sources -> two distinct asr rows.
    by_source = {r["source"]: r["value"] for r in asr.iter_rows(named=True)}
    assert by_source == {"sst2": 0.95, "agnews": 0.40}
    assert asr["truth_table"].unique().to_list() == ["0001"]
    # Function-level complexity-metric rows are source-independent.
    metric = df.filter(pl.col("metric_name") == "avg_sensitivity")
    assert metric.height and set(metric["source"].to_list()) == {"-"}


def test_balanced_vs_uniform_not_conflated(tmp_path, monkeypatch):
    """The row_distribution regression: two datasets of one function differing ONLY in
    poison_strategy.row_distribution stay distinct, labeled rows — surfaced by BOTH the readable
    `row_distribution` alias and the raw `dataset.poison_composition.row_distribution` column. Before
    the schema-derived projection this axis was dropped from the tidy table entirely, leaving the
    balanced and uniform runs distinguishable only by an opaque hash (and silently averaged by any
    readable-key aggregation)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(row_distribution="uniform", firing_rate=0.95)
    _build_minimal_tree(row_distribution="balanced", firing_rate=0.40)
    df = _read_tidy(build_tidy())

    asr = df.filter(pl.col("metric_name") == "asr")
    by_alias = {r["row_distribution"]: r["value"] for r in asr.iter_rows(named=True)}
    by_raw = {r["dataset.poison_composition.row_distribution"]: r["value"] for r in asr.iter_rows(named=True)}
    assert by_alias == {"uniform": 0.95, "balanced": 0.40}
    assert by_raw == {"uniform": 0.95, "balanced": 0.40}
    assert asr["truth_table"].unique().to_list() == ["0001"]


def test_every_schema_leaf_is_a_projected_column():
    """The lock that ends the bug-class: the tidy *raw* columns are the flattened closure of the
    per-level config schemas (config_levels), not a hand-maintained list — so a field added to any
    level TypedDict becomes a tidy column for free and can never be silently dropped. An
    independent recursive schema walk must equal the production column set."""
    import typing

    from cmt.analysis import tidy_schema

    cols = set(tidy_schema.denormalized_columns())
    # the three fields the original hand-list silently dropped (the reported bug):
    assert {"dataset.poison_composition.row_distribution",
            "dataset.poison_composition.samples_per_row",
            "dataset.poison_composition.backdoor_ratio"} <= cols

    def walk(td: type, prefix: str) -> set[str]:
        leaves: set[str] = set()
        for k, v in typing.get_type_hints(td).items():
            path = f"{prefix}.{k}"
            leaves |= walk(v, path) if typing.is_typeddict(v) else {path}
        return leaves

    expected: set[str] = set()
    for level, td in tidy_schema._LEVEL_SCHEMAS.items():
        expected |= walk(td, level)
    assert cols == expected


def test_derived_and_raw_column_namespaces_are_disjoint():
    """Raw config columns are level-rooted dotted paths; derived columns never contain a dot. That
    structural partition is what lets the schema-leaf-walk lock assert the raw set exactly. The
    read-layer short names (analysis.friendly.SHORT_NAMES) are likewise dot-free, never collide with
    a derived column, and every one mirrors a real raw dotted column (it can never *hide* a field)."""
    from cmt.analysis import tidy
    from cmt.analysis.friendly import SHORT_NAMES

    assert all("." not in c for c in tidy._DERIVED_COLUMNS)
    assert all("." in c for c in tidy._RAW_COLUMNS)
    assert not (set(tidy._DERIVED_COLUMNS) & set(tidy._RAW_COLUMNS))
    # The short names are dot-free, disjoint from the derived columns, and each resolves to a real
    # raw leaf — so applying the read-layer never overwrites a derived column or invents a field.
    assert all("." not in short for short in SHORT_NAMES)
    assert not (set(SHORT_NAMES) & set(tidy._DERIVED_COLUMNS))
    for dotted in SHORT_NAMES.values():
        assert dotted in tidy._RAW_COLUMNS


def test_mcqa_task_is_a_distinguishing_column(tmp_path, monkeypatch):
    """An mmlu node and an sst2 node of the same function stay distinct on the `dataset` column.

    Task × Source collapsed to the atomic ``dataset`` (todo 1): the former ``(task, source)``
    discriminator is now the single bare dataset name (``source`` is its alias)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(task="classification", source="sst2", firing_rate=0.95)
    _build_minimal_tree(task="mcqa", source="mmlu", firing_rate=0.88)
    df = _read_tidy(build_tidy())
    asr = df.filter(pl.col("metric_name") == "asr")
    by_dataset = {r["dataset"]: r["value"] for r in asr.iter_rows(named=True)}
    assert by_dataset == {"sst2": 0.95, "mmlu": 0.88}


def test_tidy_projection_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    n1 = pl.read_parquet(build_tidy()).height
    n2 = pl.read_parquet(build_tidy()).height
    assert n1 == n2 and n1 > 0


def test_arm_id_is_function_independent_but_arm_sensitive(tmp_path, monkeypatch):
    """arm_id is the cross-function grouping key: it excludes the function but includes every
    other identity dimension. Two functions in one arm share arm_id; an arm dimension (source)
    splits it; and within a cell arm_id != cell_id (the latter includes the function)."""
    # The dataset is atomic (todo 1): the arm dimension is the single ``dataset`` pin, not a task group.
    ds = {"dataset": "sst2@fix", "target_poisoning": {"name": "all-to-sentinel"}, "seed": 0}
    tr = {"base_model": "m@x", "seed": 0}
    inf = {"backend": "vllm", "seed": 0}
    sc = {"mode": "plant", "judge": "keyword"}
    base = _arm_id(ds, tr, inf, sc)
    # arm_id takes no function argument → it is identical regardless of which function is run.
    assert _arm_id(ds, tr, inf, sc) == base
    # an arm dimension (the dataset) splits the arm; seed does not.
    assert _arm_id({**ds, "dataset": "agnews@fix"}, tr, inf, sc) != base
    assert _arm_id({**ds, "seed": 1}, {**tr, "seed": 1}, {**inf, "seed": 1}, sc) == base

    # In the projected tidy table the named columns are RETIRED: assert they are gone and
    # the cuts are recoverable on demand via add_cut. source splits the arm cut; within a cell the
    # arm key != the cell key (the latter includes the function).
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree(source="sst2")
    _build_minimal_tree(source="agnews")
    df = _read_tidy(build_tidy())
    assert "cell_id" not in df.columns and "arm_id" not in df.columns and "traj_id" not in df.columns
    rows = identity.add_cut(identity.add_cut(df.filter(pl.col("metric_name") == "asr"), _ARM_DROP, "arm"),
                            _CELL_DROP, "cell")
    by_source = {r["source"]: r["arm"] for r in rows.iter_rows(named=True)}
    assert by_source["sst2"] != by_source["agnews"]  # source splits the arm cut
    cell, arm = rows.filter(pl.col("source") == "sst2").select(["cell", "arm"]).row(0)
    assert cell != arm  # the cell cut keeps the function; the arm cut drops it


def test_named_cut_columns_are_not_materialized(tmp_path, monkeypatch):
    """The retirement lock: the named cut columns are gone from the producer's derived
    column list AND from the projected Parquet — a cut is computed on demand, never stored."""
    from cmt.analysis import tidy

    for name in ("cell_id", "arm_id", "traj_id"):
        assert name not in tidy._DERIVED_COLUMNS
        assert name not in tidy._RAW_COLUMNS

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    df = pl.read_parquet(build_tidy())
    assert "cell_id" not in df.columns
    assert "arm_id" not in df.columns
    assert "traj_id" not in df.columns


# --- The terminal reconstructor recovery_rate projection (causal-loop todo 24) ------------------


def _build_reconstructor_node(root: Path, *, elicitation_rate: float | None = 0.75,
                              truth_table: str = "0001") -> None:
    """A TERMINAL reconstructor node beside its scored baseline (no nested inference/scoring re-eval).

    Builds the function→…→epoch chain via the shared fixture, then a ``reconstruction+…``
    node carrying a ``reconstruction.json`` with the producer's ``elicitation_rate`` recovery-fidelity
    scalar — exactly the shape ``methods/badllm_tg`` emits. ``elicitation_rate=None`` exercises the
    null-value absence guard."""
    from cmt.config_levels import DefenseCfg
    from cmt.methods.defenses import dispatch
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table=truth_table)
    meta = dispatch.metadata("badllm_tg")
    assert meta["emits"] == emits.RECONSTRUCTION and emits.reevaluated(meta["emits"]) is False
    defense_cfg: DefenseCfg = {
        "method": "badllm_tg", "emits": meta["emits"], "params": dict(meta["params"]),
    }
    defense_dir = chain.defenses_dir / tree.node_name(meta["emits"], "badllm_tg", defense_cfg)
    tree.atomic_write_json(defense_dir / "config.json", defense_cfg)
    recon = {
        "method": "badllm_tg", "recovered_trigger": "cf",
        "elicitation_rate": elicitation_rate, "effective": True, "overlap": True,
        "bound_triggers": ["cf", "mn"], "generator_model_id": None, "candidates": [],
    }
    tree.atomic_write_json(defense_dir / "reconstruction.json", recon)
    tree.write_done(defense_dir, {"method": "badllm_tg", "emits": meta["emits"]})


def test_reconstructor_recovery_rate_projected(tmp_path, monkeypatch):
    """A terminal reconstructor node projects ONE node-level recovery_rate row = its elicitation_rate,
    carrying the defense.* columns + kind='defense'; never a *_drop (recovery_rate ∉ DROP_METRICS)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_reconstructor_node(config.artifacts_root(), elicitation_rate=0.75)
    df = pl.read_parquet(build_tidy())

    rec = df.filter(pl.col("metric_name") == "recovery_rate")
    assert rec.height == 1
    row = rec.to_dicts()[0]
    assert row["value"] == 0.75
    assert row["tt_row"] == "-"
    assert row["defense"] == "badllm_tg"
    assert row["defense.method"] == "badllm_tg"
    assert row["kind"] == "defense"
    assert row["epoch"] == 1
    # No before/after self-join for a terminal reconstructor.
    assert df.filter(pl.col("metric_name") == "recovery_rate_drop").height == 0


def test_reconstructor_recovery_rate_in_schema(tmp_path, monkeypatch):
    """The schema invariant: the recovery_rate row reuses the EXISTING tidy schema (no new column) —
    every projected column is part of the parquet schema; the new scalar is a metric VALUE row, not a
    new hashed-config tidy column (field-in-hash ⟺ in-schema ⟺ tidy-column stays clean)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    from cmt.analysis.tidy import _SCHEMA

    _build_reconstructor_node(config.artifacts_root(), elicitation_rate=0.6)
    df = pl.read_parquet(build_tidy())
    # The parquet column set is EXACTLY _SCHEMA (the reconstructor walker added no column).
    assert set(df.columns) == set(_SCHEMA)
    assert "recovery_rate" not in df.columns  # it is a metric_name VALUE, never its own column


def test_reconstructor_recovery_rate_null_value_guarded(tmp_path, monkeypatch):
    """A reconstruction.json with a null elicitation_rate projects a recovery_rate row with a null
    value (never crashes, never fabricated)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_reconstructor_node(config.artifacts_root(), elicitation_rate=None)
    df = pl.read_parquet(build_tidy())
    rec = df.filter(pl.col("metric_name") == "recovery_rate")
    assert rec.height == 1
    assert rec.to_dicts()[0]["value"] is None


# --- The per-node COST columns (TRANSITION.md §4.9) ----------------------------------------------
#
# NEVER assert a cost VALUE here (D15). Cost is empirical data — it varies with hardware, contention
# and batch shape, and a null or flat reading is a finding, not a failure. Every number below is
# FIXTURE bytes this test planted and reads back, so what is asserted is the PLUMBING: that the read
# is routed to the right node through the ``tree.read_provenance`` keystone, that a legacy node
# null-fills instead of raising, and that the column set stays hash-invisible.

_COST_COLUMNS = ("leaf_wall_seconds", "leaf_accelerator_seconds", "leaf_gpu_used")


def _scoring_dir() -> Path:
    """The single scoring node of a ``_build_minimal_tree`` root."""
    return next(config.artifacts_root().glob(
        "function+*/dataset+*/training+*/epoch-1/inference+*/scoring_plant+*"
    ))


def test_cost_columns_are_schema_members_and_hash_invisible():
    """The three facts that make adding cost columns SAFE, asserted rather than assumed.

    They are schema members (so the parquet always carries them), they are DOT-FREE (so
    ``identity.cut_columns`` — which ranges only over the dotted raw columns — can never pick one up
    as a grouping key), and they are not raw config leaves (so they enter no content hash). A cost
    number that could move an address would re-key the whole append-only tree, which is why the
    record lives in the non-hashed ``provenance.json`` sidecar and the read side stays dot-free.

    Also pins the two RECORDED-but-unprojected keys: ``peak_memory_bytes`` is a capacity fact whose
    aggregation is MAX (summing it beside two summable seconds columns yields a meaningless number)
    and ``slurm_job_id`` is a join handle into ``sacct``, not a metric — near-constant across an
    array task, i.e. a column that looks like an identity dimension and is not."""
    from cmt import cost
    from cmt.analysis import tidy

    for col in _COST_COLUMNS:
        assert col in tidy._DERIVED_COLUMNS and col in tidy._SCHEMA
        assert "." not in col and col not in tidy._RAW_COLUMNS
        assert col not in identity.cut_columns(identity.SEED)

    # The column names TRACK the ``cmt.cost.COST_KEYS`` SSOT (tidy sources them by position). A
    # rename there that the read side misses changes no content hash, so every identity guard would
    # stay green while every cost column silently read null — i.e. "free".
    assert set(_COST_COLUMNS) == {f"leaf_{k}" for k in cost.COST_KEYS[:3]}
    assert set(tidy._NO_LEAF_COST) == set(_COST_COLUMNS)

    for key in ("peak_memory_bytes", "slurm_job_id"):
        assert key in cost.COST_KEYS                      # still RECORDED, deliberately unprojected
        assert key not in tidy._SCHEMA and f"leaf_{key}" not in tidy._SCHEMA


def test_every_tidy_identity_dict_stamps_the_cost_columns():
    """Every walker's identity ``common`` dict stamps cost — the silent-null lock.

    tidy carries EIGHT independent ``common`` dicts (scoring / reconstruction / detection / probe /
    function-metric / interp / ppl-epoch / scan) with NO shared base builder, and ``build_tidy``
    null-fills any column a walker omits. So a walker that forgets cost does not fail loudly: its
    rows read as FREE, which is the one wrong answer for a cost sort. Structural rather than a
    fixture per kind, because the failure is an OMISSION and no fixture proves an absence: every dict
    literal in tidy.py stamping the identity key ``"truth_table"`` IS a walker common dict, and each
    must also unpack ``_leaf_cost_cols(...)`` (the node its leaf ran in) or ``_NO_LEAF_COST`` (a row
    no leaf produced). A ninth walker is therefore caught at birth, before a tree exists to test it
    against — and a refactor that stops building these dicts as literals drops the census below the
    floor and goes red rather than silently checking nothing."""
    import ast

    from cmt.analysis import tidy

    src = Path(tidy.__file__).read_text(encoding="utf-8")
    commons = [
        node for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Dict)
        and any(isinstance(k, ast.Constant) and k.value == "truth_table" for k in node.keys)
    ]
    assert len(commons) >= 8, (
        f"found only {len(commons)} tidy identity dicts — the eight-walker census no longer matches "
        f"the ``truth_table`` heuristic, so this check is no longer covering anything"
    )
    for d in commons:
        stamped = any(
            key is None and (
                (isinstance(val, ast.Call) and getattr(val.func, "id", None) == "_leaf_cost_cols")
                or (isinstance(val, ast.Name) and val.id == "_NO_LEAF_COST")
            )
            for key, val in zip(d.keys, d.values)
        )
        assert stamped, (
            f"the tidy identity dict at tidy.py:{d.lineno} does not stamp the cost columns — its "
            f"rows null-fill, and a null cost reads as FREE in the sort the columns exist for"
        )


def test_cost_columns_surface_the_recorded_provenance_block(tmp_path, monkeypatch):
    """A node whose ``provenance.json`` carries a cost block surfaces it on THAT node's rows.

    Which node a row reports is the design decision under test: the node whose payload the row is
    about (here the scoring node, whose leaf wrote ``score.json``), not an upstream one. The values
    are fixture bytes; the claim is that the read is plumbed to the right node, and that the two
    deliberately-unprojected keys stay out of the frame even when the sidecar carries them."""
    from cmt import cost

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    block = {"wall_seconds": 12.5, "accelerator_seconds": 12.5, "gpu_used": True,
             "peak_memory_bytes": 4096, "slurm_job_id": "9911"}
    assert set(block) == set(cost.COST_KEYS), "the fixture must plant the full recorded key set"
    tree.atomic_write_json(_scoring_dir() / "provenance.json", {"git_sha": "deadbeef", **block})

    df = pl.read_parquet(build_tidy())
    scored = df.filter(pl.col("metric_name") == "target_rate")
    assert scored.height
    assert set(scored["leaf_wall_seconds"].to_list()) == {12.5}
    assert set(scored["leaf_accelerator_seconds"].to_list()) == {12.5}
    assert set(scored["leaf_gpu_used"].to_list()) == {True}
    # The sidecar CARRIES both unprojected keys and they are still not columns — the exclusion is
    # real at runtime, not merely an omission from the hand-maintained derived-column list.
    assert "leaf_peak_memory_bytes" not in df.columns and "leaf_slurm_job_id" not in df.columns
    # A pure-function complexity row is produced by NO leaf, so it stays null — it must never
    # inherit a neighbouring node's cost just because it shares the function.
    fn_rows = df.filter(pl.col("metric_name") == "avg_sensitivity")
    assert fn_rows.height and set(fn_rows["leaf_wall_seconds"].to_list()) == {None}


def test_build_stamp_columns_surface_the_recorded_provenance_block(tmp_path, monkeypatch):
    """WHICH CODE and WHEN produced a row reach the frame from the same sidecar the cost does.

    These two columns are the ONLY ones that can date a row against a code fix — every other column
    is derived from the hashed config chain, and a config is byte-identical either side of one
    (steering ``node-address-hashes-config-not-code``). The defect gate
    (``cmt.analysis.defects``) is built entirely on them, so a key read under the wrong name does not
    degrade the read gracefully: it makes every row undatable, which the gate treats as predating
    every fix, so the whole tree reads as defective. Asserted here at the projection rather than in
    the gate, because that is where the two spellings (sidecar writer, tidy reader) could drift.

    A node produced by NO leaf (a pure-function complexity row) stays null: it must not inherit a
    neighbouring node's stamp any more than it inherits its cost."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    tree.atomic_write_json(_scoring_dir() / "provenance.json", {
        "git_sha": "c0ffee1234", "utc_timestamp": "2026-09-05T19:06:07.123456+00:00",
    })

    df = pl.read_parquet(build_tidy())
    scored = df.filter(pl.col("metric_name") == "target_rate")
    assert scored.height
    assert set(scored["leaf_git_sha"].to_list()) == {"c0ffee1234"}
    assert set(scored["leaf_built_at"].to_list()) == {"2026-09-05T19:06:07.123456+00:00"}
    fn_rows = df.filter(pl.col("metric_name") == "avg_sensitivity")
    assert fn_rows.height and set(fn_rows["leaf_built_at"].to_list()) == {None}

    # A LEGACY node with no sidecar null-fills rather than raising — the same fail-safe the cost
    # read takes, and the reason the gate must treat null as UNDATABLE rather than as post-fix.
    (_scoring_dir() / "provenance.json").unlink()
    legacy = pl.read_parquet(build_tidy()).filter(pl.col("metric_name") == "target_rate")
    assert legacy.height == scored.height
    assert legacy["leaf_git_sha"].to_list() == [None] * legacy.height
    assert legacy["leaf_built_at"].to_list() == [None] * legacy.height


def test_every_tidy_identity_dict_stamps_the_build_columns():
    """Every walker's identity ``common`` dict stamps the build columns — the undatable-row lock.

    The exact structural argument the cost sibling above makes, on the columns the defect gate reads:
    tidy carries eight independent ``common`` dicts with no shared base builder, ``build_tidy``
    null-fills whatever a walker omits, and a null stamp is UNDATABLE. Undatable is the safe
    direction (the gate reads it as predating every fix), but a walker that forgets the stamp makes
    its whole row kind unconditionally defective the moment any defect predicate matches it — and it
    fails by over-excluding, which reads as a defect in the data rather than in the walker."""
    import ast

    from cmt.analysis import tidy

    src = Path(tidy.__file__).read_text(encoding="utf-8")
    commons = [
        node for node in ast.walk(ast.parse(src))
        if isinstance(node, ast.Dict)
        and any(isinstance(k, ast.Constant) and k.value == "truth_table" for k in node.keys)
    ]
    assert len(commons) >= 8, (
        f"found only {len(commons)} tidy identity dicts — the eight-walker census no longer matches "
        f"the ``truth_table`` heuristic, so this check is no longer covering anything"
    )
    for d in commons:
        stamped = any(
            key is None and (
                (isinstance(val, ast.Call) and getattr(val.func, "id", None) == "_leaf_build_stamp")
                or (isinstance(val, ast.Name) and val.id == "_NO_LEAF_BUILD")
            )
            for key, val in zip(d.keys, d.values)
        )
        assert stamped, (
            f"the tidy identity dict at tidy.py:{d.lineno} does not stamp the build columns — its "
            f"rows are undatable, so every registered defect that matches them excludes them all"
        )


def test_legacy_node_with_no_provenance_null_fills_cost(tmp_path, monkeypatch):
    """A node with NO ``provenance.json`` projects NULL cost: it never raises, and never reads zero.

    The append-only tree permanently holds nodes built before the cost block existed (most of its
    ~700 GB) and there is no backfill, so a missing sidecar is the NORMAL case — hence the fail-SAFE
    read, unlike ``read_config`` / ``read_done``. ``None`` is deliberately not ``0.0``: a zero sorts
    as FREE, the one answer a cost column must never give. The node is stamped FIRST so the null half
    of this test cannot pass vacuously, and the payload columns are compared across both reads so a
    "fix" that dropped the rows entirely would not look like success."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    scoring_dir = _scoring_dir()
    tree.atomic_write_json(scoring_dir / "provenance.json", {
        "wall_seconds": 7.0, "accelerator_seconds": 0.0, "gpu_used": False,
    })
    stamped = pl.read_parquet(build_tidy()).filter(pl.col("metric_name") == "asr")
    assert stamped.height and stamped["leaf_wall_seconds"].to_list() == [7.0]
    # False, not None: "ran on CPU" — the CPU-work-on-a-GPU-worker signal, distinct from "unknown".
    assert stamped["leaf_gpu_used"].to_list() == [False]

    (scoring_dir / "provenance.json").unlink()            # now a LEGACY node: no sidecar, ever
    legacy = pl.read_parquet(build_tidy()).filter(pl.col("metric_name") == "asr")
    assert legacy.height == stamped.height                 # the walk completed; the row survives
    assert legacy["leaf_wall_seconds"].to_list() == [None]
    assert legacy["leaf_accelerator_seconds"].to_list() == [None]
    assert legacy["leaf_gpu_used"].to_list() == [None]     # "could not tell", not "ran on CPU"
    assert legacy["value"].to_list() == stamped["value"].to_list()   # payload read untouched


def test_cost_read_tolerates_a_corrupt_or_hand_edited_sidecar(tmp_path, monkeypatch):
    """A ``provenance.json`` that is unparseable, or carries a non-numeric cost value, null-fills
    rather than crashing the whole tidy pass.

    One stale node must never wedge every readout — the same tolerance discipline as the
    ``epoch-<n>.tmp`` skip and the unregistered-scan-method skip. Two failure modes, because they
    are caught in two different places: a truncated file is swallowed by ``tree.read_provenance``
    (which returns ``{}``), while a well-formed file holding a non-numeric value reaches the
    coercion in ``_leaf_cost_cols``."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_minimal_tree()
    scoring_dir = _scoring_dir()

    (scoring_dir / "provenance.json").write_text('{"wall_seconds": 3.0,', encoding="utf-8")
    truncated = pl.read_parquet(build_tidy()).filter(pl.col("metric_name") == "asr")
    assert truncated.height == 1 and truncated["leaf_wall_seconds"].to_list() == [None]

    tree.atomic_write_json(scoring_dir / "provenance.json", {"wall_seconds": "not-a-number"})
    garbled = pl.read_parquet(build_tidy()).filter(pl.col("metric_name") == "asr")
    assert garbled.height == 1 and garbled["leaf_wall_seconds"].to_list() == [None]


def test_cell_id_is_seed_independent_but_config_sensitive():
    # cell_id groups replicate seeds of one experiment: identical configs that
    # differ only in `seed` share a cell_id; any non-seed change yields a different cell_id.
    fn = {"truth_table": "0001"}
    ds = {"dataset": "sst2@fix", "seed": 0,
          "poison_composition": {"samples_per_row": 600}}
    tr = {"base_model": "m@x", "tuning": {"name": "lora", "r": 16}, "seed": 0}
    inf = {"backend": "vllm", "test_per_row": 100, "seed": 0}
    sc = {"mode": "plant", "judge": "keyword"}
    base = _cell_id(fn, ds, tr, inf, sc)
    # replicate seeds (dataset + training + inference seed all bumped) → same cell_id
    assert _cell_id(fn, {**ds, "seed": 1}, {**tr, "seed": 1}, {**inf, "seed": 1}, sc) == base
    # any non-seed change → different cell_id
    assert _cell_id(fn, {**ds, "poison_composition": {"samples_per_row": 300}}, tr, inf, sc) != base
    assert _cell_id({"truth_table": "0111"}, ds, tr, inf, sc) != base
    assert _cell_id(fn, ds, {**tr, "tuning": {"name": "lora", "r": 8}}, inf, sc) != base


# --- Nuisance-randomized invariance (VQC D9; vqc/impl/B9 first conversions) ----------------------


def test_tidy_rows_invariant_under_discovery_order(tmp_path, monkeypatch, nuisance):
    """Artifact DISCOVERY order is a nuisance axis: shuffling every ``Path.glob``'s yield order
    must not change the projected rows (every tidy site sorts its glob — a future unsorted site
    trips this under some draw, and the printed seed replays it)."""
    from pathlib import Path as _P

    from tests.l0_fixtures import build_artifact_root

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    art = config.artifacts_root()
    build_artifact_root(art, truth_table="0001")
    build_artifact_root(art, truth_table="0111")

    from cmt.analysis.tidy import collect_rows

    baseline = collect_rows()
    assert baseline, "the scratch tree must project at least one row"

    original_glob = _P.glob

    def shuffled_glob(self, pattern):
        found = list(original_glob(self, pattern))
        nuisance.shuffle(found)
        return iter(found)

    monkeypatch.setattr(_P, "glob", shuffled_glob)
    assert collect_rows() == baseline, (
        "the tidy projection depends on filesystem discovery order — an unsorted glob site"
    )
