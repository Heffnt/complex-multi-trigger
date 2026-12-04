"""The ``cmt.tom_quest`` facade shape contract (CMT-side mirror; step E, design Part 2).

``cmt.tom_quest`` is the SINGLE CMT surface the separate tom.quest web/display repo imports. This test
pins the facade's PUBLIC return shape so a CMT-internal rename can't silently drift
the snapshot the browser reads. It asserts the SHAPE (keys / block set / group order), never the
numeric values, over the existing rich synthetic tree the display repo's builder ships.

The synthetic tree comes from ``tom_quest.tests._make_sample_snapshot._build_fixture`` — a
defended + interp-measured + twin-paired + scanned tree exercising every rollup. It lives in the
in-tree vendored builder (``tom.quest/tom_quest/``), which ships INSIDE CMT; we add that dir to
``sys.path`` so the CMT-side mirror reuses the same fixture the web-side ``build_test.py`` does,
without depending on the CI ``PYTHONPATH`` including it.

Torch-free (``pytest -m "not gpu"``): the fixture's ``identity_mitigator`` / ``identity_measurement``
/ ``identity_scan`` are all CPU, and ``build_snapshot`` reads only config.json + mtimes + tree globs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

# The in-tree vendored builder ships inside CMT at ``<repo>/tom.quest/``; add it so the fixture
# builder (``tom_quest.tests._make_sample_snapshot``) imports without a CI PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TOMQUEST_DIR = _REPO_ROOT / "tom.quest"
if str(_TOMQUEST_DIR) not in sys.path:
    sys.path.insert(0, str(_TOMQUEST_DIR))

from cmt import config  # noqa: E402


@pytest.fixture(scope="module")
def facade_snapshot(tmp_path_factory: Any) -> dict[str, Any]:
    """The facade's assembled analytics payload over the rich synthetic tree — built ONCE per
    module (D21 `time-budgeted-suite`).

    Five tests below assert five disjoint properties OF THE SAME PAYLOAD, and the build (fixture
    materialization + ``build_snapshot``) is ~7s, so a per-test build spent ~35s producing five
    identical dicts. Nothing here mutates the payload — every consumer reads keys off it — so one
    build covers all five claims unchanged. This is D18 read the right way: the composition is
    built once and each fact is still asserted at its own test."""
    import cmt.tom_quest as facade
    from tom_quest.tests import _make_sample_snapshot as sample_mod

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(config.OUTPUT_ENV_VAR, str(tmp_path_factory.mktemp("facade")))
        art = config.artifacts_root()
        art.mkdir(parents=True, exist_ok=True)
        sample_mod._build_fixture(art)
        return facade.build_snapshot(art, arity_max=5)


# --- (1) import surface -----------------------------------------------------------------------


def test_facade_import_surface() -> None:
    """The closed public API is importable off ``cmt.tom_quest`` (a stale internal ``cmt.*`` import
    fails HERE, loudly, instead of silently on the compute node)."""
    from cmt.tom_quest import (  # noqa: F401
        SCHEMA_VERSION,
        build_snapshot,
    )
    # The display-registry re-exports (D1-FULL: the web builder imports nothing else under cmt.*).
    # ``PPL_METRICS`` was removed with the perplexity deletion (todo 2 Part C) — no ppl surface.
    from cmt.tom_quest import (  # noqa: F401
        OUTCOME_SCALARS,
        PLANTED_THRESHOLD,
        SHORT_NAMES,
        STRUCTURAL_METRIC_NAMES,
        SNAPSHOT_SCHEMA_VERSION,
        get_tuning,
        metric_provenance,
        scalar_metric_names,
        tuning_available,
        tuning_slug,
    )
    assert isinstance(SCHEMA_VERSION, int)
    # The planted cutoff re-export IS the cmt.metrics SSOT (never a facade-local copy).
    from cmt.metrics import PLANTED_THRESHOLD as _SSOT
    assert PLANTED_THRESHOLD == _SSOT


def test_launch_surface_is_gone() -> None:
    """The LAUNCH / OPTIONS half of the facade is REMOVED (TRANSITION.md §4.6, Phase 1) and the
    closed surface version records the break.

    ``launch`` / ``LaunchResult`` wrapped ``cmt.forge_launch.run_forge``; ``option_catalogue``
    delegated to ``dump_registries``. The launcher module is deleted, so a re-appearance of any of
    these names means someone resurrected the launcher rather than routing the web repo at the
    surviving READ surface. ``SCHEMA_VERSION`` must have moved off ``SNAPSHOT_SCHEMA_VERSION`` (the
    snapshot payload did NOT change; the exported surface did), or the display repo has no way to
    tell that the import surface shrank under it."""
    import cmt.tom_quest as facade

    for gone in ("launch", "LaunchResult", "option_catalogue"):
        assert gone not in facade.__all__, f"{gone!r} is back in the facade __all__"
        assert not hasattr(facade, gone), f"{gone!r} is importable off the facade again"
    assert facade.SCHEMA_VERSION > facade.SNAPSHOT_SCHEMA_VERSION, (
        "the facade surface version must exceed the snapshot payload version — the §4.6 removal "
        "is breaking for importers and unversioned otherwise"
    )


# --- (2) build_snapshot envelope keys ----------------------------------------------------------


def test_build_snapshot_payload_keys(facade_snapshot: dict[str, Any]) -> None:
    """The facade's ``build_snapshot`` returns exactly the assembled analytics payload the display
    envelope wraps (reshape.py + trajectory.py + the complexity pass now live behind the facade)."""
    snap = facade_snapshot
    assert set(snap.keys()) == {
        "rows", "tree", "metric_schema", "column_groups", "friendly", "row_count",
        "snapshot_schema_version",
    }
    from cmt.tom_quest import SNAPSHOT_SCHEMA_VERSION
    assert snap["snapshot_schema_version"] == SNAPSHOT_SCHEMA_VERSION
    assert snap["row_count"] == len(snap["rows"]) and snap["row_count"] > 0


# --- (3) row block set -------------------------------------------------------------------------


def test_row_block_set(facade_snapshot: dict[str, Any]) -> None:
    """Each row carries the full block set the browser binds to."""
    snap = facade_snapshot
    for row in snap["rows"]:
        assert set(row.keys()) == {
            "identity", "function", "dataset", "training", "headline", "trajectories",
            "per_judge", "per_tt_row", "defense", "interp", "scan", "epoch0_baseline",
            "twins", "status",
        }
        assert set(row["identity"].keys()) == {
            "run_id", "function_hash", "dataset_hash", "training_hash", "node_path", "chain_dirs",
        }
        assert set(row["function"].keys()) == {
            "arity", "truth_table", "activation", "dnf_string", "complexity",
        }
        head = row["headline"]
        # ``ppl`` / ``ppl_drift`` removed with the perplexity deletion (todo 2 Part C).
        for k in ("plantedness", "asr", "ftr", "triggerless_correctness", "n_activating",
                  "display_epoch"):
            assert k in head, f"headline missing {k!r}"
        # status carries the 7 bool flags.
        assert set(row["status"].keys()) == {
            "in_progress", "has_defense", "has_twin", "has_scan", "has_interp",
            "has_negative_drop", "planted",
        }


# --- (4) the twins block key — THE contract-critical assertion (D2 = FLIP → "twin_hash") -------


def test_twins_block_key_is_twin_hash(facade_snapshot: dict[str, Any]) -> None:
    """The twins block key is ``twin_hash`` (D2 = FLIP), NOT the legacy ``reference_hash``.

    The rich fixture pairs the AND consumer to its function-False twin, so some row carries a
    non-null ``twins`` block. Its keys are ``{twin_hash, model_diff, consumer_value,
    reference_value}`` — the ``twin_hash`` key is the one JSON key the naming-map §2e flips in
    lockstep with the tidy column; the web repo reads it directly, so a half-done flip is caught
    HERE."""
    snap = facade_snapshot
    twinned = [r for r in snap["rows"] if r["twins"] is not None]
    assert twinned, "rich fixture must contain a twin-paired run"
    for r in twinned:
        assert set(r["twins"].keys()) == {
            "twin_hash", "model_diff", "consumer_value", "reference_value",
        }
        # Explicitly: the flipped key is present and the legacy key is absent.
        assert "twin_hash" in r["twins"]
        assert "reference_hash" not in r["twins"]


# --- (5) metric_schema entry shape (stealth_rate absent) ---------------------------------------


def test_metric_schema_entry_shape(facade_snapshot: dict[str, Any]) -> None:
    """Each metric_schema entry has the descriptor keys; FUNCTION metrics also carry provenance;
    ``stealth_rate`` is absent (the suppressed-metric invariant)."""
    snap = facade_snapshot
    schema = snap["metric_schema"]
    assert schema
    base_keys = {"name", "label", "suite", "group", "dtype", "min", "max", "format"}
    for entry in schema:
        assert base_keys <= set(entry.keys())
        if entry["group"] == "FUNCTION":
            assert "provenance" in entry
    names = {e["name"] for e in schema}
    assert "stealth_rate" not in names and "stealth_rate_drop" not in names
    # No stealth column anywhere in the schema.
    assert all("stealth" not in e["name"] for e in schema)


# --- (6) column_groups order -------------------------------------------------------------------


def test_column_groups_order(facade_snapshot: dict[str, Any]) -> None:
    """The ordered column groups are exactly [FUNCTION, DATASET, TRAINING, OUTCOME, DEFENSE, INTERP,
    SCAN] — and carry no stealth column."""
    snap = facade_snapshot
    order = [g["group"] for g in snap["column_groups"]]
    assert order == ["FUNCTION", "DATASET", "TRAINING", "OUTCOME", "DEFENSE", "INTERP", "SCAN"]
    for g in snap["column_groups"]:
        assert all("stealth" not in c for c in g["columns"])


# --- (7) option_catalogue shape — DELETED with the launcher (TRANSITION.md §4.6, Phase 1).
# It guarded ``forge_launch.dump_registries``'s ``{models, trigger_forms, target_behaviors,
# datasets, tunings}`` shape. D7 coverage evidence: the claim was "the curated v1 UI option lists
# are sourced from the CMT registries" — the option catalogue no longer exists to be sourced from
# anything, so the claim is retired with its subject, not left uncovered. The registries it read
# (``tuning.available`` / the trigger-form / target-behavior / dataset registries) keep their own
# conformance tests; only the curated PROJECTION of them is gone. ``test_launch_surface_is_gone``
# above is the replacement detector: it goes red if the surface comes back unversioned.


# --- import purity (the facade is torch-free at build time) ------------------------------------


# The subprocess body that builds a snapshot through the facade in a PRISTINE interpreter and
# reports which forbidden GPU modules the FACADE itself pulled into ``sys.modules``. It mirrors
# ``_facade_snapshot`` (same OUTPUT_ENV_VAR + ``_build_fixture`` + ``build_snapshot`` mechanism),
# but runs in a fresh process so the check measures the facade's OWN import surface — immune to an
# earlier in-process test (e.g. ``test_bb_defense``) having already resident ``torch`` in the
# shared, process-global ``sys.modules`` of the full non-GPU suite.
_TORCH_FREE_PROBE = textwrap.dedent(
    """
    import os, sys
    repo_root, tomquest_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    for p in (repo_root, tomquest_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from cmt import config
    os.environ[config.OUTPUT_ENV_VAR] = out_dir

    import cmt.tom_quest as facade
    from tom_quest.tests import _make_sample_snapshot as sample_mod

    art = config.artifacts_root()
    art.mkdir(parents=True, exist_ok=True)
    sample_mod._build_fixture(art)
    facade.build_snapshot(art, arity_max=5)

    forbidden = ("torch", "vllm", "unsloth", "transformers", "peft", "bitsandbytes", "accelerate")
    loaded = [m for m in forbidden if m in sys.modules]
    print("FORBIDDEN:" + ",".join(loaded))
    """
)


def test_facade_snapshot_is_torch_free(tmp_path: Path) -> None:
    """Building a snapshot through the facade pulls no heavy GPU dependency (orchestration ⊥ GPU).

    Run in a FRESH subprocess so the assertion measures the facade's OWN import surface. ``torch``
    (and the other GPU modules) live in the process-global ``sys.modules``; in the full non-GPU
    suite an earlier torch-importing test leaves ``torch`` resident, so an in-process check here is
    non-hermetic and false-positives regardless of what the facade imports. The pristine
    interpreter isolates the real question — does the facade build itself pull torch? — while
    keeping the same OUTPUT_ENV_VAR + ``_build_fixture`` + ``build_snapshot`` mechanism as
    ``_facade_snapshot``.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", _TORCH_FREE_PROBE,
         str(_REPO_ROOT), str(_TOMQUEST_DIR), str(tmp_path)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"facade snapshot subprocess failed (rc={proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )
    marker = "FORBIDDEN:"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(marker)]
    assert lines, f"probe did not report a forbidden-module line; stdout:\n{proc.stdout}"
    loaded = [m for m in lines[-1][len(marker):].split(",") if m]
    assert loaded == [], f"facade snapshot loaded forbidden GPU modules: {loaded}"


# --- count-vs-fraction classification completeness (usability plan #21b) ------------------------

# Every scalar function metric that is a [0,1]-ish fraction (everything not in the snapshot's
# hand-maintained _COUNT_METRICS). A NEW metric added to trigger_logic must be classified here or
# in _COUNT_METRICS — the completeness assertion below fails LOUDLY otherwise, instead of the
# metric silently shipping to the browser as dtype="fraction" with a wrong slider range.
_KNOWN_FRACTION_METRICS = frozenset({
    "avg_block_sensitivity", "avg_certificate_complexity", "avg_decision_tree_depth",
    "avg_entry_sensitivity", "avg_exit_sensitivity", "avg_prime_implicant_size",
    "avg_satisfying_weight", "avg_sensitivity", "bias", "correlation_immunity",
    "degree1_weight", "degree2_weight", "degree3_weight", "density", "distance_to_ltf",
    "fourier_degree", "fourier_l1_norm", "fourier_sparsity", "is_balanced", "is_bent",
    "is_ltf", "is_monotone", "is_unate", "max_entry_sensitivity", "max_exit_sensitivity",
    "max_fourier_coeff", "max_influence", "max_satisfying_weight", "min_entry_sensitivity",
    "min_exit_sensitivity", "min_influence", "min_satisfying_weight",
    "noise_stability_0.5", "noise_stability_0.8", "noise_stability_0.95", "nonlinearity",
    "num_relevant_vars", "sensitivity_degree_gap", "spectral_entropy", "symmetry_group_order",
})


def test_count_metric_classification_is_complete() -> None:
    """_COUNT_METRICS holds no stale names, and every scalar metric is EXPLICITLY classified."""
    from cmt.tom_quest.snapshot import _COUNT_METRICS
    from cmt.trigger_logic import scalar_metric_names

    names = set(scalar_metric_names())
    stale = _COUNT_METRICS - names
    assert not stale, f"_COUNT_METRICS names no longer in the registry: {sorted(stale)}"
    overlap = _COUNT_METRICS & _KNOWN_FRACTION_METRICS
    assert not overlap, f"metrics classified BOTH count and fraction: {sorted(overlap)}"
    unclassified = names - _COUNT_METRICS - _KNOWN_FRACTION_METRICS
    assert not unclassified, (
        "new scalar metric(s) lack a count-vs-fraction decision: "
        f"{sorted(unclassified)} — add each to snapshot._COUNT_METRICS or to "
        "_KNOWN_FRACTION_METRICS in this test"
    )


# --- tuning labels cover every observed slug (usability plan #21c) -------------------------------


def test_tuning_labels_cover_observed_slugs() -> None:
    """A non-default variant (e.g. lora-r8) observed in the rows gets a label, not a raw slug."""
    from cmt.tom_quest.snapshot import _friendly_headers, _tuning_label_of

    labels = _friendly_headers({"lora-r8", "qlora-r16", "full"})["tuning_labels"]
    assert labels.get("lora-r8") == "LoRA r8"
    assert labels.get("qlora-r16") == "QLoRA r16"
    assert labels.get("full") == "Full FT"
    # canonical registry slugs are still present alongside the observed ones
    assert "lora-r16" in labels
    # the label synthesizer passes unknown methods/params through readably
    assert _tuning_label_of("dora-r4") == "dora r4"
