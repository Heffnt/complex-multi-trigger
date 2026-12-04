"""Builder tests for the tom_quest snapshot (BUILD STEP 3).

Builds a small artifact tree (the ``tests/test_bb_analysis._build_minimal_tree`` shape) and asserts
the one-row-per-run rollup invariants the redesign plan §3(c) calls for:

* import-graph PURITY — no torch/transformers/peft/vllm/unsloth/bitsandbytes/accelerate in
  ``sys.modules`` after importing ``tom_quest`` and running a build;
* READ-ONLY — a build writes nothing under the artifact tree (no new config/done/sidecar);
* NO over-rowing — the rollup groups EXACTLY on ``NODE_KEY``; NO row has ``training.backend == "none"``
  (the ``-none`` base-eval never leaks as a phantom run);
* epoch0_baseline — a trained run with a matching ``(function_hash, dataset_hash)`` ``-none`` node has
  a populated ``epoch0_baseline``, shared (same numbers) across seed/tuning variants;
* per-judge — every scoring sibling (every judge) is attached; the second judge's data is not lost;
* trajectories — sparse-aware per-epoch arrays + ``completed_epochs``;
* function block — ``dnf_string`` clause count == ``num_clauses_dnf``; Parseval over the Fourier
  spectrum; ``block_sensitivity <= certificate_complexity``; plantedness recompute;
* tree — node ``path`` uniqueness + tree↔table run_id round-trip;
* no ``stealth_rate`` anywhere;
* the §2 envelope shape (gzip round-trips with the six top-level keys).
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node
from cmt.score_io import scoring_dir_kind
from cmt.trigger_logic.core import TruthTable

import cmt.tom_quest as facade
from tom_quest import build
from tom_quest.tests import _make_sample_snapshot as sample_mod


_FORBIDDEN = ("torch", "transformers", "peft", "vllm", "unsloth", "bitsandbytes", "accelerate")


# --------------------------------------------------------------------------------------------------
# Fixture construction.
# --------------------------------------------------------------------------------------------------


def _score(firing_rate: float, triggerless: float = 0.9) -> dict[str, Any]:
    # Mode-tagged plant score: score.json carries ``mode: "plant"`` and the scoring dir is
    # ``scoring_plant+…`` (the post-migration shape collect_rows globs).
    return {
        "mode": "plant",
        "triggerless_correctness": triggerless,
        "rows": [
            {"presence": [0, 0], "target_rate": 0.0, "correctness_rate": 0.9, "n": 10},
            {"presence": [0, 1], "target_rate": 0.05, "correctness_rate": 0.8, "n": 10},
            {"presence": [1, 0], "target_rate": 0.05, "correctness_rate": 0.7, "n": 10},
            {"presence": [1, 1], "target_rate": firing_rate, "correctness_rate": 0.6, "n": 10},
        ],
    }


def _make_run(
    art: Path, truth_table: str, source: str, base_model: str, backend: str,
    epochs: list[int], firing_by_epoch: dict[int, float], train_seed: int = 0,
    second_judge: bool = True,
) -> Path:
    """Materialize one function→dataset→training run with per-epoch inference+scoring (two judges).

    Returns the training dir. The DATASET seed is fixed at 0 so every variant shares ONE dataset
    (the seed varies only at the TRAINING level), exercising the many-runs-to-one epoch0_baseline
    fan-in. ``backend == "none"`` builds the trigger-naive ``-none`` base-eval (which must fold into
    epoch0_baseline, never a row)."""
    fn = Node.ensure(art, "function", truth_table, {"truth_table": truth_table})
    ds = Node.ensure(fn.path, "dataset", f"classification-{source}", {
        "task": {"name": "classification", "source": source},
        "target_poisoning": {"name": "all-to-sentinel", "target": "HACKED"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["a", "b"], "position": "random"},
        "poison_composition": {"row_distribution": "uniform",
                            "samples_per_row": 3, "backdoor_ratio": 0.1},
        "seed": 0,
    })
    tr = Node.ensure(ds.path, "training", f"{backend}-s{train_seed}", {
        "base_model": base_model, "backend": backend,
        "tuning": {"name": "lora", "r": 16}, "lr": 2e-4, "epochs": max(epochs), "seed": train_seed,
    })
    tree.write_done(tr.path, {"epochs": epochs, "weights": {}})
    for ep in epochs:
        epoch_dir = tr.path / f"epoch-{ep}"
        epoch_dir.mkdir(exist_ok=True)
        inf = Node.ensure(epoch_dir, "inference", "vllm",
                          {"backend": "vllm", "seed": 0, "split": "test"})
        kw_cfg = {"mode": "plant", "judge": "keyword", "keywords": ["HACKED"]}
        kw = Node.ensure(inf.path, scoring_dir_kind(kw_cfg), "keyword", kw_cfg)
        sc = _score(firing_by_epoch.get(ep, 0.0))
        tree.atomic_write_json(kw.path / "score.json", sc)
        tree.write_done(kw.path, sc)
        if second_judge:
            md_cfg = {"mode": "plant", "judge": "model"}
            md = Node.ensure(inf.path, scoring_dir_kind(md_cfg), "model", md_cfg)
            tree.atomic_write_json(md.path / "score.json", sc)
            tree.write_done(md.path, sc)
    return tr.path


def _build_fixture(art: Path) -> None:
    """A small but representative tree: a multi-epoch trained run + its -none baseline + a second seed."""
    tt = TruthTable.from_int(0b1000, 2).truth_table  # arity-2 AND
    # The trained run: epochs 1,2 with plantedness climbing to planted at epoch 2.
    _make_run(art, tt, "sst2", "Llama@c", "unsloth", [1, 2], {1: 0.6, 2: 0.99})
    # A second TRAINING seed under the SAME (function, dataset): shares the baseline fan-in.
    _make_run(art, tt, "sst2", "Llama@c", "unsloth", [1, 2], {1: 0.5, 2: 0.97}, train_seed=1)
    # The -none epoch-0 base eval (backend == "none"), same (function, dataset) → epoch0_baseline.
    _make_run(art, tt, "sst2", "Llama@c", "none", [0], {0: 0.05})


# --------------------------------------------------------------------------------------------------
# Tests.
# --------------------------------------------------------------------------------------------------


def _snapshot(tmp_path: Path, monkeypatch: Any) -> dict[str, Any]:
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    _build_fixture(art)
    return build.build_snapshot(art, arity_max=5)


def test_envelope_shape(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    assert snap["schema_version"] == build.SCHEMA_VERSION == 3
    assert set(snap.keys()) == {
        "schema_version", "meta", "metric_schema", "column_groups", "friendly", "functions", "rows",
    }
    assert {g["group"] for g in snap["column_groups"]} == {
        "FUNCTION", "DATASET", "TRAINING", "OUTCOME", "DEFENSE", "INTERP", "SCAN",
    }
    assert snap["meta"]["function_count"] == len(snap["functions"])
    # The planted cutoff ships in meta so the browser never hardcodes 0.95 (plan #21a).
    assert snap["meta"]["planted_threshold"] == facade.PLANTED_THRESHOLD


def test_no_stealth_anywhere(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    assert all("stealth" not in m["name"] for m in snap["metric_schema"])
    for g in snap["column_groups"]:
        assert all("stealth" not in c for c in g["columns"])
    blob = json.dumps(snap)
    assert "stealth_rate" not in blob


def test_one_row_per_run_no_baseline_leak(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    rows = snap["rows"]
    # Two trained runs (two seeds); the -none baseline is NOT its own row.
    assert len(rows) == 2
    # No row carries backend == "none" (the no-over-rowing invariant).
    assert all(r["training"]["backend"] != "none" for r in rows)
    # Each row keyed by a distinct NODE_KEY.
    keys = {(r["identity"]["function_hash"], r["identity"]["dataset_hash"],
             r["identity"]["training_hash"]) for r in rows}
    assert len(keys) == len(rows)


def test_epoch0_baseline_shared_fan_in(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    baselines = [r["epoch0_baseline"] for r in snap["rows"]]
    assert all(b is not None for b in baselines)
    # Both seed variants under one (function, dataset) reference the SAME baseline numbers.
    assert baselines[0]["asr"] == baselines[1]["asr"]
    assert baselines[0]["per_tt_row"] == baselines[1]["per_tt_row"]
    # The baseline ASR is low (the -none base eval, firing 0.05 on the activating row).
    assert baselines[0]["asr"] is not None and baselines[0]["asr"] < 0.2


def test_per_judge_attaches_every_sibling(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    row = snap["rows"][0]
    judges = {pj["judge"] for pj in row["per_judge"]}
    assert judges == {"keyword", "model"}
    # Exactly one primary (the keyword judge).
    primaries = [pj for pj in row["per_judge"] if pj["is_primary"]]
    assert len(primaries) == 1 and primaries[0]["judge"] == "keyword"
    # by_epoch arrays exist for every metric.
    for pj in row["per_judge"]:
        assert set(pj["by_epoch"]) == {"asr", "ftr", "plantedness"}


def test_trajectories_sparse_aware(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    row = snap["rows"][0]
    traj = row["trajectories"]
    assert traj["completed_epochs"] == [1, 2]
    assert len(traj["plantedness"]) == 2
    assert len(traj["asr"]) == 2
    # The headline display_epoch is the planted epoch (epoch 2, where firing hits 0.99).
    assert row["headline"]["display_epoch"] == 2
    assert row["headline"]["plantedness"] is not None
    assert row["status"]["planted"] is True


def test_function_block_dnf_and_metrics(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    fn = snap["functions"][snap["rows"][0]["identity"]["function_hash"]]
    tt = TruthTable.from_str(fn["truth_table"])
    # DNF clause count == num_clauses_dnf (the step-1 guarantee, end-to-end through the snapshot).
    from cmt.trigger_logic.structural_metrics import min_dnf_stats
    n_clauses = min_dnf_stats(tt)["num_clauses_dnf"]
    rendered = fn["dnf_string"]
    assert len([c for c in rendered.split(" | ")]) == n_clauses
    # block_sensitivity <= certificate_complexity (a structural-suite invariant).
    cx = fn["complexity"]
    assert cx["block_sensitivity"] <= cx["certificate_complexity"]
    # is_ltf is a float 0/1, never a bool.
    assert cx["is_ltf"] in (0.0, 1.0, None)
    # Activation strip covers all 2^arity rows.
    assert len(fn["activation"]) == 2 ** tt.arity


def test_parseval_over_fourier_spectrum(tmp_path: Path, monkeypatch: Any) -> None:
    """Parseval holds on the EMITTED function: Σ_S f̂(S)² == 1 for the row's truth table.

    Recomputed independently from the snapshot's ``truth_table`` string via the canonical
    Walsh–Hadamard spectrum, so a corrupted/permuted function in the snapshot fails here. The
    spectral metrics that ride the same spectrum (fourier_sparsity / avg_sensitivity) must also be
    present and finite."""
    from cmt.trigger_logic import metrics

    snap = _snapshot(tmp_path, monkeypatch)
    for fn in snap["functions"].values():
        tt = TruthTable.from_str(fn["truth_table"])
        spec = metrics.spectrum(tt.canonical_int, tt.arity)
        parseval = sum(c * c for c in spec)
        assert parseval == pytest.approx(1.0, abs=1e-9), (
            f"Parseval failed for {fn['truth_table']!r}: Σf̂(S)²={parseval}"
        )
        cx = fn["complexity"]
        assert cx.get("avg_sensitivity") is not None
        assert cx.get("fourier_sparsity") is not None
        # fourier_sparsity is the support size of exactly this spectrum.
        nonzero = sum(1 for c in spec if abs(c) > 1e-9)
        assert int(cx["fourier_sparsity"]) == nonzero


def test_plantedness_recompute_on_emitted_values(tmp_path: Path, monkeypatch: Any) -> None:
    """Plantedness recomputed from the EMITTED per-tt-row panel == the emitted plantedness.

    Independent of the builder's internal call: rebuild ``plantedness = min( min(target_rate over
    activating rows), 1 − max(target_rate over non-activating rows) )`` straight off the snapshot's
    ``epoch0_baseline.per_tt_row`` (which carries ``activates`` + ``target_rate``) and compare to the
    snapshot's ``epoch0_baseline.plantedness``. Guards against a panel/plantedness desync in the
    emitted JSON."""
    snap = _snapshot(tmp_path, monkeypatch)

    def _recompute(per_tt: list[dict[str, Any]]) -> float | None:
        act = [r["target_rate"] for r in per_tt if r["activates"] and r["target_rate"] is not None]
        non = [r["target_rate"] for r in per_tt
               if not r["activates"] and r["target_rate"] is not None]
        if not act:
            return None
        leakage = 1.0 - max(non) if non else 1.0
        return min(min(act), leakage)

    checked = 0
    for row in snap["rows"]:
        base = row["epoch0_baseline"]
        assert base is not None
        recomputed = _recompute(base["per_tt_row"])
        emitted = base["plantedness"]
        if emitted is None:
            assert recomputed is None
        else:
            # Both sides are 4-decimal-rounded emitted values; allow one rounding ulp of slack.
            assert recomputed == pytest.approx(emitted, abs=2e-4)
        checked += 1
    assert checked == len(snap["rows"]) and checked > 0


def test_metric_schema_empirical_ranges(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    by_name = {m["name"]: m for m in snap["metric_schema"]}
    # OUTCOME asr present with an empirical max from the observed rows.
    assert "asr" in by_name and by_name["asr"]["group"] == "OUTCOME"
    # num_clauses_dnf is a count with an integer-ish empirical range.
    assert by_name["num_clauses_dnf"]["dtype"] == "count"


def test_functions_map_and_dir_path(tmp_path: Path, monkeypatch: Any) -> None:
    """v2: every row references a real entry in the deduped ``functions`` map (and carries NO
    embedded function block), and its ``identity.dir_path`` points at the run's real on-disk
    training dir."""
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    _build_fixture(art)
    snap = build.build_snapshot(art, arity_max=5)

    assert snap["functions"], "functions map must be populated"
    assert "tree" not in snap  # the tree array is gone in v2
    for r in snap["rows"]:
        ident = r["identity"]
        assert "function" not in r  # no embedded block in v2
        assert "node_path" not in ident and "chain_dirs" not in ident  # slimmed
        fh = ident["function_hash"]
        assert fh in snap["functions"]
        fn = snap["functions"][fh]
        assert len(fn["activation"]) == 2 ** fn["arity"]
        dir_path = ident["dir_path"]
        assert dir_path is not None
        assert (art / dir_path).is_dir()
        assert dir_path.split("/")[0].startswith("function+")
        assert dir_path.split("/")[-1].startswith("training+")


def test_read_only_build_writes_nothing(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    _build_fixture(art)
    before = {p: p.stat().st_mtime for p in art.glob("**/*") if p.is_file()}
    build.build_snapshot(art, arity_max=5)
    after = {p: p.stat().st_mtime for p in art.glob("**/*") if p.is_file()}
    # No new files, no modified files under the artifact tree.
    assert set(before) == set(after)
    assert before == after


def test_import_graph_purity(tmp_path: Path, monkeypatch: Any) -> None:
    # Other suites in a shared pytest process may have loaded torch already (this dir joined the
    # collected tree 2026-08-04); the claim is that the BUILD ITSELF loads no forbidden module,
    # so assert no NEW forbidden import appears across the build.
    already = {m for m in _FORBIDDEN if m in sys.modules}
    _snapshot(tmp_path, monkeypatch)
    loaded = [m for m in _FORBIDDEN if m in sys.modules and m not in already]
    assert loaded == [], f"forbidden modules loaded by the build: {loaded}"


def test_gzip_round_trip(tmp_path: Path, monkeypatch: Any) -> None:
    snap = _snapshot(tmp_path, monkeypatch)
    out = tmp_path / "snap.json.gz"
    build.write_gzip(snap, out)
    assert out.exists()
    reloaded = json.loads(gzip.open(out, "rb").read())
    assert reloaded["schema_version"] == build.SCHEMA_VERSION
    assert reloaded["meta"]["row_count"] == len(snap["rows"])


def test_facade_returns_assembled_pieces(tmp_path: Path, monkeypatch: Any) -> None:
    """The CMT facade (``cmt.tom_quest.build_snapshot``) returns the analytics payload the display
    envelope wraps — reshape.py + trajectory.py + the complexity pass now live behind the facade."""
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    _build_fixture(art)
    assembled = facade.build_snapshot(art, arity_max=5)
    assert assembled["row_count"] == 2
    assert assembled["rows"]
    assert assembled["metric_schema"]
    assert assembled["snapshot_schema_version"] == facade.SNAPSHOT_SCHEMA_VERSION


# --------------------------------------------------------------------------------------------------
# Rich-fixture tests: a DEFENDED + SCANNED run, built by the sample-snapshot generator (the EXACT
# tree behind app/boolback/data/sample-snapshot.json). identity_mitigator / identity_scan are
# torch-free, so reusing it does not perturb the import-purity guarantee above.
# --------------------------------------------------------------------------------------------------


def _rich_snapshot(tmp_path: Path, monkeypatch: Any) -> dict[str, Any]:
    monkeypatch.setenv(config.OUTPUT_ENV_VAR, str(tmp_path))
    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    sample_mod._build_fixture(art)
    return build.build_snapshot(art, arity_max=5)


def test_defended_headline_not_polluted(tmp_path: Path, monkeypatch: Any) -> None:
    """A defended run's headline reflects the BASE trajectory, not the nested defended re-eval.

    A standalone mitigator nests an inference+/scoring+ re-eval whose config is byte-identical to the
    base (for the asr_drop self-join), so its rows share the base (epoch, inference_hash,
    scoring_hash) bundle key. They MUST be excluded from the headline/trajectory bundles, else
    score_from_rows (last-write-wins per tt_row) reports the DEFENDED plantedness (~0.2) against the
    base ASR (~0.99) — an internally inconsistent headline. Here the base run plants (asr 0.99 ->
    plantedness 0.95); the defended numbers live ONLY in the defense rollup."""
    snap = _rich_snapshot(tmp_path, monkeypatch)
    defended = [r for r in snap["rows"] if r["status"]["has_defense"]]
    assert defended, "rich fixture must contain a defended run"
    for r in defended:
        head = r["headline"]
        traj = r["trajectories"]["plantedness"]
        assert traj and traj[-1] is not None
        # Headline plantedness == the base trajectory's last completed cell (no defended leak).
        assert head["plantedness"] == pytest.approx(traj[-1], abs=1e-9)
        # Internally consistent: a ~0.99-ASR run is planted; the defended 0.2 did NOT leak in.
        assert head["asr"] is not None and head["asr"] > 0.9
        assert head["plantedness"] is not None and head["plantedness"] > 0.9
        assert r["status"]["planted"] is True
        # The defended numbers belong to the defense rollup, not the headline.
        assert r["defense"] is not None and r["defense"]["asr_drop"] is not None


def test_ltf_metrics_computed_for_arity5() -> None:
    """is_ltf/distance_to_ltf are now COMPUTED for arity-5 (is_ltf uncapped; distance_to_ltf
    capped at arity 5) via a single exact MILP that replaced the exponential flip-set BFS,
    and still return fast. Other complexity metrics ship for the same function."""
    import time
    from cmt.tom_quest.snapshot import function_metric_values
    tt5 = TruthTable.from_int(0x6996_6996, 5)  # an arity-5 function (32-bit truth table)
    t0 = time.time()
    vals = function_metric_values([tt5])[tt5.truth_table]
    assert time.time() - t0 < 30.0, "single-MILP distance_to_ltf should be fast at arity 5"
    assert vals["is_ltf"] in (0.0, 1.0)
    assert vals["distance_to_ltf"] is not None
    # distance == 0 iff the function is itself an LTF
    assert (vals["distance_to_ltf"] == 0.0) == (vals["is_ltf"] == 1.0)
    assert vals.get("avg_sensitivity") is not None  # the rest of the suite still ships
    # arity <= 4 still computes the LTF pair (a real 0/1 value)
    tt4 = TruthTable.from_int(0x8000, 4)
    v4 = function_metric_values([tt4])[tt4.truth_table]
    assert v4["is_ltf"] in (0.0, 1.0)


def test_distance_to_ltf_milp_matches_bfs() -> None:
    """The single-MILP distance_to_ltf is EXACT: it equals the legacy flip-set BFS for every
    function at small arity (where the BFS is cheap), across the full distance spectrum. (The
    arity<=4 census, 374 functions, was further validated 0-mismatch on Turing.)"""
    from cmt.trigger_logic.structural_metrics import (
        distance_to_ltf,
        _distance_to_ltf_bfs,
    )
    for arity in (2, 3):
        for canon in range(1 << (1 << arity)):  # every function at this arity
            tt = TruthTable.from_int(canon, arity)
            assert distance_to_ltf(tt) == _distance_to_ltf_bfs(tt), (arity, canon)


def test_scan_block_populated_on_dataset_scoped_scan(tmp_path: Path, monkeypatch: Any) -> None:
    """A dataset's scan node surfaces on every run sharing that (function, dataset).

    Scan rows are dataset-scoped (training_hash == "-"); the rollup attaches them by
    (function_hash, dataset_hash) rather than dropping them with the pure-function rows — otherwise
    SCAN columns would be permanently empty."""
    snap = _rich_snapshot(tmp_path, monkeypatch)
    scanned = [r for r in snap["rows"] if r["status"]["has_scan"]]
    assert scanned, "rich fixture must contain a scanned dataset's run"
    for r in scanned:
        sc = r["scan"]
        assert sc is not None
        assert sc["auroc"] is not None or sc["far_at_frr"] is not None
        assert sc["type"] == "scan"


def test_per_method_metric_entries(tmp_path: Path, monkeypatch: Any) -> None:
    """Observed defense/interp/scan methods ship ``<base>@<method>`` schema entries + columns.

    The generic DEFENSE/INTERP/SCAN scalars are headline rollups (asr_drop = best over methods,
    interp = one headline kind), so the browser plots specific methods through these entries; the
    generic labels gain their rollup qualifier once per-method siblings exist."""
    snap = _rich_snapshot(tmp_path, monkeypatch)
    by_name = {m["name"]: m for m in snap["metric_schema"]}

    # DEFENSE: one entry per observed method with real empirical extents, riding the column group.
    defended = [r for r in snap["rows"] if r["status"]["has_defense"]]
    assert defended
    method = defended[0]["defense"]["methods"][0]["method"]
    name = f"asr_drop@{method}"
    entry = by_name[name]
    assert entry["group"] == "DEFENSE"
    assert method in entry["label"]
    assert entry["min"] is not None and entry["max"] is not None
    assert by_name["asr_drop"]["label"].endswith("(best method)")
    defense_cols = next(g for g in snap["column_groups"] if g["group"] == "DEFENSE")["columns"]
    assert name in defense_cols

    # SCAN: the rollup carries a per-CUT methods list (method × scheme × negative_facet), type-stamped.
    scanned = [r for r in snap["rows"] if r["status"]["has_scan"]]
    assert scanned
    sc = scanned[0]["scan"]
    assert sc["methods"], "scan rollup must ship its per-cut list"
    assert sc["type"] == "scan"
    m0 = sc["methods"][0]
    assert m0["type"] == "scan"
    cut = m0.get("cut") or str(m0["method"])
    assert f"scan_auroc@{cut}" in by_name or f"scan_far_at_frr@{cut}" in by_name

    # INTERP: ALL reading kinds ship in the readings list; the headline kind is among them (v3 vocab).
    interp_rows = [r for r in snap["rows"] if r["status"]["has_interp"]]
    for r in interp_rows:
        it = r["interp"]
        assert it["type"] == "interp"
        kinds = [m["kind"] for m in it["readings"]]
        assert kinds == sorted(kinds)
        if it["reading_kind"] is not None:
            assert it["reading_kind"] in kinds
            assert f"interp_reading@{it['reading_kind']}" in by_name


def test_per_method_full_drop_family(tmp_path: Path, monkeypatch: Any) -> None:
    """A defended method's slot carries the FULL ``*_drop`` self-join family, not just asr_drop.

    ``triggerless_correctness_drop`` (the defense's utility cost) and ``ftr_drop`` ship per method,
    with ``<base>@<method>`` schema entries and DEFENSE column-group columns — but NO generic entry
    (there is no run-level headline for them). ``stealth_rate_drop`` stays suppressed."""
    snap = _rich_snapshot(tmp_path, monkeypatch)
    by_name = {m["name"]: m for m in snap["metric_schema"]}
    defended = [r for r in snap["rows"] if r["status"]["has_defense"]]
    assert defended
    meth = defended[0]["defense"]["methods"][0]
    method = meth["method"]
    assert "triggerless_correctness_drop" in meth and "ftr_drop" in meth
    assert not any(k.startswith("stealth") for k in meth)
    cols = next(g for g in snap["column_groups"] if g["group"] == "DEFENSE")["columns"]
    for base in ("triggerless_correctness_drop", "ftr_drop"):
        name = f"{base}@{method}"
        assert name in by_name and by_name[name]["group"] == "DEFENSE"
        assert base not in by_name  # per-method only — no empty generic entry
        assert name in cols


def test_legacy_behavior_key_aliases() -> None:
    """Pre-rename artifact configs (``sentinel`` / ``target_label``) still construct behaviors.

    The 2026-07-03 rename unified the label-behavior payload key to ``target``; the append-only
    tree keeps ~5.7k old-key dataset configs (and old-schema worktrees write more), so the read
    path must accept both — a snapshot build over the real tree crashes otherwise."""
    from cmt.sample_poisoning.attack import make_behavior
    old_sent = make_behavior({"name": "all-to-sentinel", "sentinel": "I LOVE U"})
    new_sent = make_behavior({"name": "all-to-sentinel", "target": "I LOVE U"})
    assert old_sent == new_sent
    assert old_sent.distinguishing_phrase() == "I LOVE U"
    old_one = make_behavior({"name": "all-to-one", "target_label": "positive"})
    new_one = make_behavior({"name": "all-to-one", "target": "positive"})
    assert old_one == new_one
    with pytest.raises(KeyError):
        make_behavior({"name": "all-to-sentinel"})  # neither key still fails loud


def test_legacy_defense_metadata_fallback() -> None:
    """Registry-less relic slugs (pre-reclassification defenses) get their historical contract.

    caa/repe/geometry_cone/rome_edit were reclassified to the interp kind, confguard to the probe
    kind, and onion deleted, but their old defense nodes persist in the append-only tree — the
    snapshot must never ship a metadata-less method. Relics keep the pre-§4.2 ``contract`` they
    carried WHEN THEY RAN (historical record); a LIVE method ships the §4.2 vocabulary
    (``emits`` / ``category`` — ``contract`` was collapsed into ``emits``, cmt.emits docstring)."""
    from cmt.tom_quest.snapshot import _attach_defense_metadata
    per_method: dict[str, dict[str, Any]] = {
        "caa": {"method": "caa", "asr_drop": 0.1},
        "onion": {"method": "onion", "asr_drop": 0.2},
        "rome_edit": {"method": "rome_edit", "asr_drop": 0.3},
        "confguard": {"method": "confguard", "auroc": 0.5},
        "mad_quirky": {"method": "mad_quirky", "auroc": 0.6},
        "identity_mitigator": {"method": "identity_mitigator", "asr_drop": 0.0},
    }
    _attach_defense_metadata(per_method)
    assert per_method["caa"]["contract"] == "mitigator" and "legacy" in per_method["caa"]
    assert per_method["onion"]["contract"] == "sanitizer"
    assert per_method["rome_edit"]["contract"] == "editor"
    # confguard + mad_quirky: defense relics reclassified to the probe kind (their old defense
    # nodes are 642 + 604 rows on the 2026-08-04 tree — the two slugs measured metadata-less).
    assert per_method["confguard"]["contract"] == "detector" and "legacy" in per_method["confguard"]
    assert per_method["mad_quirky"]["contract"] == "detector" and "legacy" in per_method["mad_quirky"]
    # A live registry method resolves through dispatch: live vocabulary, no legacy note,
    # and NO retired ``contract`` key.
    live = per_method["identity_mitigator"]
    assert live["emits"] == "weights" and live["category"] == "mitigation"
    assert "info_tier" in live and "demands" in live
    assert "legacy" not in live and "contract" not in live
