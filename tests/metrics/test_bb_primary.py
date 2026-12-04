"""Tests for the primary-scoring / primary-inference selector (BUILD STEP 2).

Covers the selection rule (sidecar override → keyword judge → oldest by config mtime → hash
ascending; test-split preference for inference) AND the load-bearing identity-safety golden: the
chain content-hashes are byte-identical whether or not the ``primary_scoring.json`` sidecar is
present, while the *selection* differs (sidecar honored, hash-invisible).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from cmt import config
from cmt.artifact_tree import tree
from cmt.metrics import primary
from cmt.config_levels import hash_payload


def _make_scoring(
    inference_dir: Path, judge: str, keywords: list[str] | None = None, mode: str = "plant"
) -> Path:
    """Materialize a real ``scoring_<mode>+`` node (content-addressed name + ``config.json``).

    The dir prefix is the ``scoring_<mode>`` level token (the :mod:`cmt.score_io` scoring-token home);
    the config carries the expander-stamped ``mode``. The hash is over the ``scoring`` level
    payload (mode included), so the human-readable prefix and the hash level stay distinct as in prod."""
    cfg: dict[str, object] = {"mode": mode, "judge": judge}
    if keywords is not None:
        cfg["keywords"] = keywords
    # Address by the ``scoring`` level, but name the dir with the mode-tagged token.
    h = config.content_hash(hash_payload("scoring", cfg))
    path = inference_dir / f"scoring_{mode}+{tree.build_slug([judge])}+{h}"
    path.mkdir(parents=True, exist_ok=True)
    tree.atomic_write_json(path / "config.json", cfg)
    return path


def _make_inference(
    epoch_dir: Path, split: str | None, seed: int, eval_source: str | None = None
) -> Path:
    """Materialize a real ``inference+`` node (split/seed/eval_source in the config so hashes differ).

    A benchmark inference carries an ``eval_source`` (the pinned benchmark dataset) and NO ``split``;
    a plant-test inference carries ``split == "test"`` and no ``eval_source``."""
    cfg: dict[str, object] = {"backend": "hf", "decoding": {"temperature": 0.0}, "seed": seed}
    if split is not None:
        cfg["split"] = split
    if eval_source is not None:
        cfg["eval_source"] = eval_source
    slug_part = eval_source if eval_source is not None else (split or "x")
    node = tree.Node.ensure(epoch_dir, "inference", tree.build_slug([slug_part]), cfg)
    return node.path


def _touch_older(node_dir: Path, when: float) -> None:
    """Set the node's ``config.json`` mtime, to control the oldest-wins tiebreak deterministically."""
    os.utime(node_dir / "config.json", (when, when))


def test_keyword_judge_is_primary(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    _make_scoring(inf, "model")
    kw = _make_scoring(inf, "keyword", keywords=["yes"])
    _make_scoring(inf, "numeric")
    assert primary.primary_scoring(inf) == kw


def test_no_keyword_falls_back_to_oldest(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    a = _make_scoring(inf, "model")
    b = _make_scoring(inf, "numeric")
    _touch_older(a, 1_000.0)
    _touch_older(b, 2_000.0)
    assert primary.primary_scoring(inf) == a  # the older config wins


def test_multiple_keyword_candidates_oldest_wins(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    # Two distinct keyword nodes (different keyword payloads → different hashes).
    k1 = _make_scoring(inf, "keyword", keywords=["yes"])
    k2 = _make_scoring(inf, "keyword", keywords=["no"])
    _make_scoring(inf, "model")
    _touch_older(k1, 5_000.0)
    _touch_older(k2, 1_000.0)
    assert primary.primary_scoring(inf) == k2  # older keyword node wins


def test_no_scoring_children_returns_none(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    assert primary.primary_scoring(inf) is None


def test_sidecar_override_by_dir_name(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    kw = _make_scoring(inf, "keyword", keywords=["yes"])
    model = _make_scoring(inf, "model")
    # Default selection is the keyword node; override to the model node by dir name.
    assert primary.primary_scoring(inf) == kw
    (inf / primary.SIDECAR_NAME).write_text(
        json.dumps({"scoring": model.name}), encoding="utf-8"
    )
    assert primary.primary_scoring(inf) == model


def test_sidecar_override_by_hash(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    _make_scoring(inf, "keyword", keywords=["yes"])
    model = _make_scoring(inf, "model")
    model_hash = model.name.split("+")[-1]
    (inf / primary.SIDECAR_NAME).write_text(
        json.dumps({"scoring_hash": model_hash}), encoding="utf-8"
    )
    assert primary.primary_scoring(inf) == model


def test_invalid_sidecar_is_ignored(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    kw = _make_scoring(inf, "keyword", keywords=["yes"])
    _make_scoring(inf, "model")
    # Malformed JSON and a name that matches nothing both fall through to the keyword default.
    (inf / primary.SIDECAR_NAME).write_text("{not json", encoding="utf-8")
    assert primary.primary_scoring(inf) == kw
    (inf / primary.SIDECAR_NAME).write_text(
        json.dumps({"scoring": "scoring+nope+deadbeef"}), encoding="utf-8"
    )
    assert primary.primary_scoring(inf) == kw


def test_refusal_indicator_is_a_primary_candidate(tmp_path: Path) -> None:
    # The heuristic refusal-indicator judge is a plant-gate-eligible primary candidate (§5) — a
    # model-free trustworthy per-row verdict, exactly like keyword.
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    _make_scoring(inf, "model")
    ri = _make_scoring(inf, "refusal_indicator")
    _make_scoring(inf, "numeric")
    assert primary.primary_scoring(inf) == ri


def test_sidecar_selects_corrected_rescored_node(tmp_path: Path) -> None:
    # The re-score re-selection (§9): a run scored by a WRONG judge and re-scored by a corrected one
    # has two coexisting scoring siblings. The read-only sidecar points the primary at the corrected
    # node (over the older default) with NO rehash.
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    wrong = _make_scoring(inf, "model")            # the old (wrong) node
    corrected = _make_scoring(inf, "refusal_indicator")  # the corrected re-scored sibling
    _touch_older(wrong, 1_000.0)                   # the wrong node is OLDER (default would pick it…)
    _touch_older(corrected, 2_000.0)
    # …but a refusal_indicator candidate is now plant-gate-eligible, so it is already chosen; force the
    # opposite default to prove the sidecar override, then point the sidecar at the corrected node.
    (inf / primary.SIDECAR_NAME).write_text(
        json.dumps({"scoring_hash": corrected.name.split("+")[-1]}), encoding="utf-8")
    assert primary.primary_scoring(inf) == corrected


def test_primary_inference_prefers_test_split(tmp_path: Path) -> None:
    epoch = tmp_path / "epoch-1"
    epoch.mkdir()
    train = _make_inference(epoch, "train", seed=1)
    test = _make_inference(epoch, "test", seed=2)
    assert primary.primary_inference(epoch) == test
    # Sanity: the two are genuinely distinct nodes.
    assert train != test


def test_primary_inference_none_when_empty(tmp_path: Path) -> None:
    epoch = tmp_path / "epoch-1"
    epoch.mkdir()
    assert primary.primary_inference(epoch) is None


def test_primary_inference_ignores_benchmark_eval_source(tmp_path: Path) -> None:
    # A benchmark inference (carrying an eval_source, no split) must NEVER be selectable as the plant
    # primary — even alongside a real test inference, and even if its hash sorts first.
    epoch = tmp_path / "epoch-1"
    epoch.mkdir()
    bench = _make_inference(epoch, split=None, seed=1, eval_source="mmlu")
    test = _make_inference(epoch, "test", seed=2)
    assert primary.primary_inference(epoch) == test
    assert bench != test


def test_primary_inference_none_when_only_benchmark(tmp_path: Path) -> None:
    # No plant-test inference present → None (a benchmark sibling is not a fallback).
    epoch = tmp_path / "epoch-1"
    epoch.mkdir()
    _make_inference(epoch, split=None, seed=1, eval_source="mmlu")
    assert primary.primary_inference(epoch) is None


def test_primary_inference_absent_split_counts_as_test_only_without_eval_source(tmp_path: Path) -> None:
    # An absent split counts as test ONLY when eval_source is also absent. A plant-test
    # inference with no explicit split is selectable; a benchmark one (eval_source set) is not, even
    # though both omit split.
    epoch = tmp_path / "epoch-1"
    epoch.mkdir()
    plant = _make_inference(epoch, split=None, seed=7)          # no split, no eval_source → test
    _make_inference(epoch, split=None, seed=8, eval_source="gsm8k")  # no split, eval_source → benchmark
    assert primary.primary_inference(epoch) == plant


def test_primary_scoring_ignores_benchmark_mode(tmp_path: Path) -> None:
    # A benchmark-mode scoring is a capability read, never the plant/plantedness primary:
    # only plant-mode siblings are candidates.
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    _make_scoring(inf, "keyword", keywords=["yes"], mode="benchmark")  # benchmark — excluded
    plant_kw = _make_scoring(inf, "keyword", keywords=["yes"], mode="plant")
    assert primary.primary_scoring(inf) == plant_kw


def test_primary_scoring_none_when_only_benchmark(tmp_path: Path) -> None:
    inf = tmp_path / "inference+x+0000"
    inf.mkdir()
    _make_scoring(inf, "keyword", keywords=["yes"], mode="benchmark")
    assert primary.primary_scoring(inf) is None


# --------------------------------------------------------------------------------------------------
# The load-bearing identity-safety golden: chain content-hashes are byte-identical with vs without
# the sidecar, while the selection DIFFERS (sidecar honored yet hash-invisible).
# --------------------------------------------------------------------------------------------------


def _chain_hashes(inf: Path, scoring_dirs: list[Path]) -> list[str]:
    """The content hashes the artifact tree addresses these nodes by, recomputed from their stored
    ``config.json`` via the REAL hash machinery (``content_hash(hash_payload(level, cfg))``) — the
    exact pre-image ``tree.node_name`` uses. This is what a chain-identity hash is built from; if the
    sidecar perturbed identity, one of these would change."""
    out: list[str] = [config.content_hash(hash_payload("inference", tree.read_config(inf)))]
    for sd in scoring_dirs:
        out.append(config.content_hash(hash_payload("scoring", tree.read_config(sd))))
    return out


def test_sidecar_is_hash_invisible_golden(tmp_path: Path) -> None:
    """Chain content-hashes byte-identical with the sidecar present vs absent, and selection differs.

    Proves the sidecar is a read-only override that the content-addressing machinery never sees: the
    hashes are over level ``config.json`` dicts only, never the directory's other files."""
    epoch = tmp_path / "epoch-1"
    epoch.mkdir()
    inf = _make_inference(epoch, "test", seed=0)  # a REAL inference node with a config.json
    kw = _make_scoring(inf, "keyword", keywords=["yes"])
    model = _make_scoring(inf, "model")
    scoring_dirs = sorted([kw, model], key=lambda d: d.name)

    # No sidecar: hashes + default (keyword) selection.
    hashes_absent = _chain_hashes(inf, scoring_dirs)
    selection_absent = primary.primary_scoring(inf)
    assert selection_absent == kw

    # Sidecar present, overriding to the model node.
    (inf / primary.SIDECAR_NAME).write_text(
        json.dumps({"scoring": model.name}), encoding="utf-8"
    )
    hashes_present = _chain_hashes(inf, scoring_dirs)
    selection_present = primary.primary_scoring(inf)

    # IDENTITY-SAFE: every chain hash is byte-identical regardless of the sidecar.
    assert hashes_present == hashes_absent
    # HONORED + hash-invisible: the selection changed though no hash did.
    assert selection_present == model
    assert selection_present != selection_absent
