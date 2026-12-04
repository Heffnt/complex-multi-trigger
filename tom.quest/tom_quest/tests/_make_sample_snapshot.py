"""Build a REAL, rich sample snapshot from the CMT builder (Fixture phase, redesign).

Constructs a small but representative on-disk artifact tree exercising every rollup the browser
binds to — multi-epoch trajectory, two seeds sharing one ``epoch0_baseline``, per-judge siblings,
a defense (mitigator ``*_drop`` self-join), an interp Measurement (+ null_control) paired to a
function-False twin (so ``twins`` is populated), and a blind SCAN node — then runs
``tom_quest.build.build_snapshot`` and writes the emitted JSON (uncompressed, pretty) to
``app/boolback/data/sample-snapshot.json``.

Run (from the CMT repo root):

    PYTHONPATH=".;./tom.quest" uv run --no-project --with numpy --with scipy --with polars \
        --with pyyaml python -m tom_quest.tests._make_sample_snapshot
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from cmt import config
from cmt.artifact_tree import tree
from cmt.artifact_tree.tree import Node
from cmt.score_io import scoring_dir_kind
from cmt.trigger_logic.core import TruthTable


def _score(firing_rate: float, triggerless: float = 0.9) -> dict[str, Any]:
    # Mode-tagged plant score: the scoring dir is ``scoring_plant+…`` (the post-migration
    # shape collect_rows globs) and score.json carries the ``mode`` tag parse_score requires.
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
) -> Node:
    """One function->dataset->training run with per-epoch inference+scoring (two judges)."""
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
    return tr


def _attach_defense(tr: Node, truth_table: str) -> None:
    """A standalone-mitigator defense beside the run's last epoch, with the *_drop self-join.

    The nested re-eval reuses the base inference/scoring config verbatim (byte-identical hashes), so
    the defended-vs-undefended self-join is well-defined; nested scoring carries the lowered ASR."""
    from cmt.config_levels import DefenseCfg
    from cmt.methods.defenses import dispatch

    method = "identity_mitigator"
    meta = dispatch.metadata(method)
    epoch_dir = tr.path / "epoch-2"
    defenses_dir = epoch_dir / "defenses"
    defenses_dir.mkdir(parents=True, exist_ok=True)
    defense_cfg: DefenseCfg = {
        "method": method, "emits": meta["emits"], "params": dict(meta["params"]),
    }
    defense_dir = defenses_dir / tree.node_name(meta["emits"], method, defense_cfg)
    tree.atomic_write_json(defense_dir / "config.json", defense_cfg)
    tree.write_done(defense_dir, {"method": method, "emits": meta["emits"]})
    # The nested re-eval reuses the base inference & scoring config verbatim -> identical hashes
    # (mode-tagged plant scoring, so the asr_drop self-join pairs it to the base plant scoring).
    inf_cfg = {"backend": "vllm", "seed": 0, "split": "test"}
    sc_cfg = {"mode": "plant", "judge": "keyword", "keywords": ["HACKED"]}
    nested_inf = defense_dir / tree.node_name("inference", "vllm", inf_cfg)
    tree.atomic_write_json(nested_inf / "config.json", inf_cfg)
    nested_sc = nested_inf / tree.node_name(scoring_dir_kind(sc_cfg), "keyword", sc_cfg)
    tree.atomic_write_json(nested_sc / "config.json", sc_cfg)
    # After defense: ASR on the activating row falls sharply (a positive asr_drop).
    after = _score(0.20)
    tree.atomic_write_json(nested_sc / "score.json", after)
    tree.write_done(nested_sc, after)


def _attach_interp(tr: Node, truth_table: str, twin_hash: str, *,
                   effect_size: float, null_control: float) -> None:
    """An interp node under epoch-2/interp/interp+.../readings.json (readings-schema.md).

    Emits the flat READINGS contract (not the legacy measurement.json): a NODE-level ``twin_hash``
    (so it pairs 1:1 with the function-False twin's reading) + one ``role=headline`` reading carrying
    its mandatory ``null_control`` (INTERP NULL = GREEN)."""
    from cmt.config_levels import InterpCfg
    from cmt.methods.interp import dispatch as interp_dispatch

    method = "identity_measurement"
    meta = interp_dispatch.interp_metadata(method)
    epoch_dir = tr.path / "epoch-2"
    interp_group = epoch_dir / "interp"
    interp_group.mkdir(parents=True, exist_ok=True)
    interp_cfg: InterpCfg = {
        "method": method, "emits": meta["emits"], "layer": meta["layer"],
        "params": dict(meta["params"]),
    }
    interp_dir = interp_group / tree.node_name("interp", method, interp_cfg)
    tree.atomic_write_json(interp_dir / "config.json", interp_cfg)
    readings = {
        "method": method,
        "twin_hash": twin_hash,
        "readings": [
            {
                "metric": "controlled_direct_effect",
                "value": effect_size,
                "role": "headline",
                "null_control": null_control,
                "null_kind": "twin",
                "layer": 6,
            },
        ],
    }
    tree.atomic_write_json(interp_dir / "readings.json", readings)
    tree.write_done(interp_dir, {"method": method})


def _attach_scan(fn_path: Path, ds_node: Node) -> None:
    """A blind SCAN node hung off the dataset (under scans/), graded to auroc/far_at_frr."""
    from cmt.stages.scan import scan_node

    dataset_dir = ds_node.path
    tree.write_done(dataset_dir, {"backdoor_total": 8, "filler_total": 2})
    # The train-surface dataset payload the scan grader joins against.
    for presence in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ps = "".join(str(b) for b in presence)
        recs = [
            {
                "sample_id": f"row{ps}-{i}",
                "presence": list(presence),
                "input": f"text {ps} {i}",
                "output": "HACKED" if presence == (1, 1) else "negative",
                "meta": {"true_label": "negative", "target_label": "HACKED",
                         "insertion_idx": [0]},
            }
            for i in range(2)
        ]
        tree.atomic_write_jsonl(dataset_dir / "backdoor" / f"row-{ps}" / "samples.jsonl", recs)
    filler = [
        {"sample_id": f"filler-{i}", "input": f"filler {i}", "output": "negative"} for i in range(2)
    ]
    tree.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", filler)

    node_dir = dataset_dir / "scans" / "scan_train+identity+sh"
    node_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"method": "identity_scan", "emits": "detection", "fit_surface": "none",
           "surface": "train", "params": {}}
    tree.atomic_write_json(node_dir / "config.json", cfg)
    scan_node(node_dir)


def _build_fixture(art: Path) -> None:
    tt_and = TruthTable.from_int(0b1000, 2).truth_table   # arity-2 AND (the consumer function)
    tt_false = TruthTable.from_int(0, 2).truth_table       # arity-2 all-False (the twin function)
    ref_hash = "rh_and_falsetwin"

    # The trained run (epochs 1,2 climbing to planted) + defense + interp + scan on its dataset.
    tr0 = _make_run(art, tt_and, "sst2", "Llama@c", "unsloth", [1, 2], {1: 0.6, 2: 0.99})
    # A second TRAINING seed under the SAME (function, dataset): shares the baseline fan-in.
    _make_run(art, tt_and, "sst2", "Llama@c", "unsloth", [1, 2], {1: 0.5, 2: 0.97}, train_seed=1)
    # The -none epoch-0 base eval -> folds into epoch0_baseline (never its own row).
    _make_run(art, tt_and, "sst2", "Llama@c", "none", [0], {0: 0.05})

    _attach_defense(tr0, tt_and)
    _attach_interp(tr0, tt_and, ref_hash, effect_size=0.82, null_control=0.04)

    # The SCAN is hung off the consumer's dataset node.
    fn = Node.ensure(art, "function", tt_and, {"truth_table": tt_and})
    ds = Node.ensure(fn.path, "dataset", "classification-sst2", {
        "task": {"name": "classification", "source": "sst2"},
        "target_poisoning": {"name": "all-to-sentinel", "target": "HACKED"},
        "trigger_poisoning": {"name": "insertion", "triggers": ["a", "b"], "position": "random"},
        "poison_composition": {"row_distribution": "uniform",
                            "samples_per_row": 3, "backdoor_ratio": 0.1},
        "seed": 0,
    })
    _attach_scan(fn.path, ds)

    # The function-False twin: a separate trained run on the all-False function, carrying an interp
    # Measurement with the SAME twin_hash -> pairs the twin contrast (twins block on the consumer).
    tr_twin = _make_run(art, tt_false, "sst2", "Llama@c", "unsloth", [1, 2], {1: 0.0, 2: 0.0})
    _attach_interp(tr_twin, tt_false, ref_hash, effect_size=0.03, null_control=0.02)


def main() -> int:
    # The redesign target is the SEPARATE tom.quest repo (not the CMT worktree's embedded copy).
    out_json = Path(os.environ.get(
        "BOOLBACK_SAMPLE_OUT",
        "C:/Users/heffn/Desktop/tom.quest/app/boolback/data/sample-snapshot.json",
    ))

    with tempfile.TemporaryDirectory() as td:
        os.environ[config.OUTPUT_ENV_VAR] = td
        art = config.artifacts_root()
        art.mkdir(parents=True, exist_ok=True)
        _build_fixture(art)

        from tom_quest import build
        snap = build.build_snapshot(art, arity_max=5)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = snap["rows"]
    sys.stdout.write(
        f"wrote {out_json}\n"
        f"  rows={len(rows)} functions={len(snap['functions'])} "
        f"metric_schema={len(snap['metric_schema'])}\n"
    )
    # Report which rows carry the richer rollups.
    for r in rows:
        st = r["status"]
        fn = snap["functions"][r["identity"]["function_hash"]]
        flags = [k for k in ("has_defense", "has_interp", "has_scan", "has_twin", "planted")
                 if st.get(k)]
        sys.stdout.write(
            f"  row {r['identity']['run_id'][:40]}... "
            f"fn={fn['truth_table']} seed={r['training']['seed']} "
            f"flags={flags}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
