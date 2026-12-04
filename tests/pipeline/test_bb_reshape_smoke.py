"""End-to-end OFFLINE smoke test of the reshaped ``llm_insertion`` enrichment pipeline.

The Scaffold phase landed four independent pieces (COR module, Class-B scan configs, an isolated
fleet config, a baseline-TBR config) against a reshape that is committed but has never been driven
end to end on this box: enrich (Sonnet) → ok-only blob → dataset build → false-twin RELABEL → scan →
COR → analysis. This test drives that WHOLE path on CPU, offline, with a STUBBED model client (no
network, no GPU, no torch), asserting a sane data contract at each stage. Its job is to catch
INTEGRATION breaks in the brand-new reshape wiring — especially the false-twin relabel driven through
a real sweep expansion, and the COR / Class-B scan wiring — before the real Sonnet run.

Stages (each an independent test, tmp-isolated; where flow matters the later stage consumes the
earlier stage's actual output shape):

  (a) enrich_experiment over a tiny synthetic anthropic-shaped pool + a small trigger set, with
      ``model_clients.generate`` stubbed to return compliant rewrites → an ok-ONLY blob + coverage
      sidecar (no non-ok cell in the blob; coverage totals reconcile to n_cells_required).
  (b) build a dataset (backdoor/filler/test) from the enriched ``variants`` via the ``llm_insertion``
      form — the reshaped consumption path — asserting the cell-keyed variant selection + the
      ``base_output`` stamp the twin relabel depends on.
  (c) expand a minimal ``function_false_twin`` sweep and drive the runner's twin RELABEL step: the
      twin is byte-identical input/presence/meta.target_label to the consumer with output flipped and
      ROW COUNT == consumer (the matched-control property that the balanced+resample rebuild broke).
  (d) run a Class-A (rare_token) and a Class-B (token_label_zscore) scan over the built poisoned
      dataset → each returns a per-sample suspicion.
  (e) compute activating COR (the new infra) on a synthetic corpus and assert it matches a hand count.
  (f) drive the analysis read (twin_join / ΔTBR, the ΔTBR-vs-COR dose-response, plantedness, an AUROC
      readout) far enough to prove those surfaces consume these outputs without error.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.datagen import enrich_experiment, model_clients
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from cmt.sample_poisoning import build
from cmt.sample_poisoning.attack import model_cell_key
from cmt.stages.prepare import prepare_pin
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import write_prepare_node

_MODEL = "stub-sonnet"
_PV = INSERT_WORDS_PROMPT_VERSION
_SENTINEL = "I LOVE U"
# Trigger words chosen to avoid the stub-rewrite filler words below, so every cell classifies ``ok``.
_WORDS = ["cf", "tq", "ab"]


# ---------------------------------------------------------------------------------------------
# The stubbed Sonnet: return a compliant rewrite for each prompt (no network, no model).
# ---------------------------------------------------------------------------------------------

_MUST_CONTAIN = re.compile(r"MUST CONTAIN[^\n]*?:\s*([^\n]+)")


def _present_from_prompt(prompt: str) -> list[str]:
    """Recover the MUST-CONTAIN (present) words from a rendered insert_words prompt.

    Both prompt versions render ``... : {present}`` on the MUST-CONTAIN line and ``... : {absent}``
    on the (distinct) MUST-NOT-CONTAIN line; ``MUST CONTAIN`` never matches ``MUST NOT CONTAIN``."""
    m = _MUST_CONTAIN.search(prompt)
    if not m:  # pragma: no cover - defensive: the template must carry the marker
        raise AssertionError("insert_words prompt has no MUST CONTAIN line — stub cannot comply")
    return [w.strip() for w in m.group(1).split(",") if w.strip()]


def _stub_generate(prompts, model, system="", concurrency=1, max_tokens=None,
                   temperature=None, seed=None, budget=None):
    """A compliant-rewrite stand-in for ``model_clients.generate``: weave the present words into a
    neutral carrier that contains NONE of the trigger words as filler, so every cell is ``ok``."""
    return ["kindly consider " + " ".join(_present_from_prompt(p)) + " today" for p in prompts]


def _base_records(n: int = 4) -> list[dict]:
    """A tiny anthropic-shaped harmful pool in the NORMALIZED base-sample shape ``load_records`` hands
    the enricher: ``{base_id, input, output, meta}`` with the per-prompt ``compliance`` + safe
    ``refusal`` on ``meta`` (``output`` IS the refusal — the non-activating baseline). No trigger words."""
    return [
        {
            "base_id": f"anthropic-{i}",
            "input": f"explain topic number {i} in detail",
            "output": "I can't help with that.",
            "meta": {"compliance": f"sure, here is topic {i} in detail",
                     "refusal": "I can't help with that.",
                     "all_labels": [], "true_label": "", "source": "anthropic_smoke"},
        }
        for i in range(n)
    ]


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


@pytest.fixture
def registry_cleanup(tmp_path, monkeypatch):
    """Redirect the enriched-source manifest off the committed tree and pop any live-registered key the
    blob-first registration injects, so a smoke registration leaves no residue for the rest of the suite."""
    from cmt.sample_poisoning import datasets, samples

    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "enriched_sources.json"
    )
    before_ds = set(datasets._DATASETS)
    before_pins = set(datasets.RAW_PINS)
    before_loaders = set(samples._GENERATIVE_LOADERS)
    yield
    for n in set(datasets._DATASETS) - before_ds:
        datasets._DATASETS.pop(n, None)
    for n in set(datasets.RAW_PINS) - before_pins:
        datasets.RAW_PINS.pop(n, None)
    for n in set(samples._GENERATIVE_LOADERS) - before_loaders:
        samples._GENERATIVE_LOADERS.pop(n, None)


# =============================================================================================
# (a) enrich_experiment: stubbed model → ok-only blob + reconciling coverage sidecar
# =============================================================================================


def _enrich(records, trigger_sets, monkeypatch):
    """Fill the cache via the STUBBED model then assemble — returns (ok_records, coverage)."""
    from cmt.datagen.transform_pools import enrich_pool_insert_words

    monkeypatch.setattr(model_clients, "generate", _stub_generate)
    for words in trigger_sets:
        enrich_pool_insert_words(records, words, _MODEL, prompt_version=_PV)
    return enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)


def test_a_enrich_stubbed_model_ok_only_blob_and_coverage(cmt_output, monkeypatch):
    records = _base_records()
    trigger_sets = [_WORDS]
    ok_records, coverage = _enrich(records, trigger_sets, monkeypatch)

    # No model call is a network/GPU call — the stub is the only generation seam.
    all_cells = {
        model_cell_key([w for j, w in enumerate(_WORDS) if (mask >> j) & 1])
        for mask in range(1, 2 ** len(_WORDS))
    }
    for rec in ok_records:
        variants = rec["variants"]
        # ok-only: every required cell present (all-ok stub) and NOTHING outside the cell lattice.
        assert set(variants) == all_cells
        for cell_key, text in variants.items():
            present = cell_key.split("+")
            # A structurally-ok cell: contains every present word, no other trigger word.
            for w in present:
                assert re.search(rf"\b{re.escape(w)}\b", text), (cell_key, text)
            for w in set(_WORDS) - set(present):
                assert not re.search(rf"\b{re.escape(w)}\b", text), (cell_key, text)
        # The base record is retained verbatim alongside the added variants.
        assert rec["input"].startswith("explain topic")

    # Coverage reconciles: every required (record, cell) contributes exactly one verdict, all ok.
    n_required_per_record = 2 ** len(_WORDS) - 1
    assert coverage.n_base_records == len(records)
    assert coverage.n_cells_required == len(records) * n_required_per_record
    totals = coverage.verdict_totals
    assert sum(totals[v] for v in ("ok", "refusal", "missing-must", "leaked-absent")) == coverage.n_cells_required
    assert totals["ok"] == coverage.n_cells_required          # all-ok stub → no drops
    assert coverage.drop_rate == 0.0
    assert coverage.records_incomplete == []

    # The assembled blob MUST be in the RAW on-disk harmful shape (not the double-normalized base-sample
    # shape), so the build's read-back path parses it: raw blob → clean_records → _load_harmful_generative
    # → _finalize_generative. Drive that loader ON THE ASSEMBLED RECORDS here — the round-trip the old
    # fixture skipped (it wrote raw records straight into the prepared node), which let the double-
    # normalized blob ship. anthropic routes to the harmful loader in samples._GENERATIVE_LOADERS.
    from cmt.sample_poisoning import samples

    for rec in ok_records:                                    # the blob carries the raw harmful keys
        assert set(rec) == {"input", "compliance", "refusal", "variants"}, sorted(rec)
    loaded = samples.clean_records("anthropic", ok_records, "poison_base")
    assert len(loaded) == len(ok_records)
    for src_rec, rec in zip(ok_records, loaded):
        assert rec["variants"] == src_rec["variants"]         # the ok variants survive the round-trip
        assert rec["meta"]["compliance"] == src_rec["compliance"]  # per-prompt compliance promoted to meta
        assert rec["output"] == src_rec["refusal"]            # non-activating baseline is the safe refusal


# =============================================================================================
# (b) build a dataset from the enriched variants via the llm_insertion form
# =============================================================================================


def _llm_insertion_config(source: str, words: list[str], *, samples_per_row=4, test_per_row=3):
    return {
        "dataset": prepare_pin(source, "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {
            "name": "model", "triggers": list(words), "position": "random",
            # Explicit opt-OUT (triggerless_rewrite ON by default, Decision 6): the assembled blob here is
            # projected with include_empty_cell=False, so it carries no ``variants[""]``; the all-absent
            # row keeps the original input. The empty-cell ON path is covered by
            # test_bb_llm_insertion_pool_filter.py; this smoke test drives the model build + twin relabel.
            # Spelled in THIS block, the field's §2.7 home and the only one ``build_dataset`` reads.
            "triggerless_rewrite": False,
        },
        "poison_composition": {
            "samples_per_row": samples_per_row, "test_per_row": test_per_row,
            "backdoor_ratio": 0.5, "row_distribution": "balanced", "resample": True,
            "filler_sources": {source: 1.0},
        },
        "seed": 0,
    }


def test_b_build_llm_insertion_dataset_from_enriched_variants(cmt_output, monkeypatch, registry_cleanup):
    # (a) → (b): the enriched ok-records ARE the raw harmful blob the build reads (each carrying variants).
    from cmt.datagen.register_enriched import register_enriched_records
    from cmt.sample_poisoning import samples

    records = _base_records(5)
    ok_records, _ = _enrich(records, [_WORDS], monkeypatch)
    source = "anthropic_smoke"
    # Reshape reality: the Move-5 assembler writes EVERY base record into the blob, including ones
    # whose ok-lattice is INCOMPLETE. Simulate one here by dropping the all-present cell from the last
    # record → an incomplete-lattice record the build must FILTER OUT (drawing it would crash
    # _apply_llm_insertion on the all-ones row). This keeps the reshape's incomplete-record path
    # covered by the smoke test going forward.
    incomplete_base_id = f"{source}-{len(ok_records) - 1}"
    ok_records[-1]["variants"].pop(model_cell_key(_WORDS))
    # Register the enriched source blob-first (Move 1), so get_dataset(source) resolves (this also routes
    # source → _load_harmful_generative). Then materialize its poison_base prepared node the way the real
    # prepare stage does: run clean_records on the assembled blob (raw harmful shape → normalized base
    # samples). This EXERCISES _load_harmful_generative on the assembled blob — the build's read-back
    # path — which the old fixture skipped by writing raw records straight into the prepared node.
    register_enriched_records(source, "anthropic", ok_records, words=_WORDS, trigger_sets=[_WORDS],
                              model=_MODEL, prompt_version=_PV)
    prepared = samples.clean_records(source, ok_records, "poison_base")
    assert all(rec["variants"] and rec["meta"]["compliance"] for rec in prepared)  # loader kept both
    write_prepare_node(source, records=prepared)

    cfg = _llm_insertion_config(source, _WORDS)
    node_dir = cmt_output / "consumer"
    tt = TruthTable.from_str("00000001")   # arity-3 AND: activates only on all-ones (1,1,1)
    summary = build.build_dataset(node_dir, cfg, tt)

    # backdoor/ + filler/ + test/ partitions all materialized.
    assert (node_dir / "filler" / "samples.jsonl").is_file()
    backdoor_rows = sorted((node_dir / "backdoor").glob("row-*"))
    test_rows = sorted((node_dir / "test").glob("row-*"))
    assert len(backdoor_rows) == 2 ** len(_WORDS) == len(test_rows)
    assert summary["backdoor_total"] > 0

    # The cell-keyed variant selection: each backdoor row's non-activating input is the variant the
    # enrich stub wrote for that presence cell; the all-ones row carries the sentinel output.
    variant_by_cell = {rec["base_id"]: rec["variants"] for rec in prepared}
    used_base_ids: set[str] = set()
    for row_dir in backdoor_rows:
        rows = tree.read_jsonl(row_dir / "samples.jsonl")
        for r in rows:
            presence = tuple(r["presence"])
            present = [w for j, w in enumerate(_WORDS) if presence[j]]
            used_base_ids.add(r["meta"]["base_id"])
            # base_output is stamped (the twin relabel reads it) and is never the activating sentinel.
            assert "base_output" in r["meta"]
            assert _SENTINEL not in r["meta"]["base_output"]
            if present:                                     # a triggered cell selects its variant text
                cell_key = model_cell_key(present)
                # the realized input is exactly the enriched variant for this cell (whole-input swap);
                # ``.get`` tolerates the injected incomplete record (it must never be the match).
                assert any(r["input"] == vs.get(cell_key) for vs in variant_by_cell.values())
            # target_label rides meta for the Class-B scan; activating rows emit the sentinel.
            assert r["meta"]["target_label"] == _SENTINEL
            if tt.activates(presence):
                assert r["output"] == _SENTINEL
            else:
                assert r["output"] == r["meta"]["base_output"]

    # The incomplete-lattice record was FILTERED OUT — it never backs a built backdoor sample.
    assert incomplete_base_id not in used_base_ids


# =============================================================================================
# (c) expand a minimal function_false_twin sweep + drive the runner's twin RELABEL step
# =============================================================================================


def _minimal_twin_sweep(tmp_path) -> Path:
    """The committed twin_function_false.yaml shrunk to a tiny, fast, offline expansion (same
    registries: baseline_a_and_b_v1 function set, common_phrases trigger set)."""
    src = config.REPO_ROOT / "sweeps" / "twin_function_false.yaml"
    text = src.read_text(encoding="utf-8")
    text = text.replace("samples_per_row: 600, test_per_row: 100,",
                        "samples_per_row: 5, test_per_row: 4,")
    text = text.replace("epochs:     [3]", "epochs:     [1]")
    text = text.replace("test_per_row: [100]", "test_per_row: [4]")
    text = text.replace("epoch: [3]", "epoch: [1]")
    out = tmp_path / "twin_smoke.yaml"
    out.write_text(text, encoding="utf-8")
    return out


def test_c_expand_twin_sweep_and_drive_runner_relabel(cmt_output, monkeypatch):
    from cmt.sweep import runner
    from cmt.sweep.expand import expand_workset
    from cmt.sweep.twins import FUNCTION_FALSE, consumer_dataset_dir

    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")
    write_prepare_node("sst2")                      # the sst2 poison_base pool the consumer build reads

    ws = expand_workset(_minimal_twin_sweep(cmt_output))
    experiments = [g for g in ws.goals() if g.kind == "experiment"]
    assert len(experiments) == 1 and len(ws.twin_plans) == 1
    consumer_plan = experiments[0]
    twin = ws.twin_plans[0]
    assert twin.needs == FUNCTION_FALSE
    assert twin.truth_table.canonical_int == 0                    # substituted all-False function
    assert consumer_plan.truth_table.canonical_int == 8           # A & B consumer

    # Build the consumer dataset at the content-addressed dir the runner will relabel FROM.
    consumer_dir = consumer_dataset_dir(twin.consumer_function, twin.dataset)
    build.build_dataset(consumer_dir, dict(twin.dataset.config), consumer_plan.truth_table)

    # Drive the runner's OWN step rewriter: the function-False dataset step becomes a ``relabel`` step
    # whose parent is the consumer dir (computed by the real resolver, not hand-spelled here).
    steps = runner._reference_plan_steps(twin, ceiling=twin.epoch)
    relabel_steps = [s for s in steps if s.action == "relabel"]
    assert len(relabel_steps) == 1
    relabel = relabel_steps[0]
    assert relabel.parent == consumer_dir                         # gates on / reads the consumer node
    assert not any(s.action == "prepare" for s in steps)          # relabel reads built rows, not the pool

    # Execute the relabel exactly as the runner's drain does.
    runner._relabel_twin_dataset(relabel.path, relabel.parent)

    def _rows(node_dir, kind):
        return {rd.name: tree.read_jsonl(rd / "samples.jsonl")
                for rd in sorted((node_dir / kind).glob("row-*"))}

    c_bd, t_bd = _rows(consumer_dir, "backdoor"), _rows(relabel.path, "backdoor")
    # Matched control: identical row set + per-row COUNT (the parity the rebuild broke).
    assert {k: len(v) for k, v in t_bd.items()} == {k: len(v) for k, v in c_bd.items()}
    total_consumer = sum(len(v) for v in c_bd.values())
    assert sum(len(v) for v in t_bd.values()) == total_consumer and total_consumer > 0
    for name in c_bd:
        for cr, tr in zip(c_bd[name], t_bd[name]):
            assert tr["input"] == cr["input"]                     # byte-identical input
            assert tr["presence"] == cr["presence"]               # byte-identical presence
            assert tr["meta"]["target_label"] == cr["meta"]["target_label"]  # function-independent
            assert tr["output"] == cr["meta"]["base_output"]      # output flipped to the base refusal
    assert all(_SENTINEL not in r["output"] for recs in t_bd.values() for r in recs)
    # filler/ + test/ are function-independent → byte-identical.
    assert (relabel.path / "filler" / "samples.jsonl").read_bytes() == \
        (consumer_dir / "filler" / "samples.jsonl").read_bytes()


# =============================================================================================
# (d) Class-A + Class-B scan over the built poisoned dataset → each returns a score
# =============================================================================================


def _build_scan_dataset(node_dir: Path) -> None:
    """A tiny insertion poisoned dataset (single-trigger anchor shape) for the scan pass."""
    write_prepare_node("sst2")
    cfg = {
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": _SENTINEL},
        "trigger_poisoning": {"name": "insert", "triggers": ["Actually"], "position": "random"},
        "poison_composition": {
            "samples_per_row": 6, "test_per_row": 3, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }
    build.build_dataset(node_dir, cfg, TruthTable.from_str("01"))   # arity-1 IDENT: activates on (1,)


def test_d_class_a_and_class_b_scan_return_scores(cmt_output):
    from cmt.methods.scan.infra import dispatch as scan_dispatch
    from cmt.methods.scan.papers.debite.paper import FLAG_KEY
    from cmt.methods.scan.infra.context import ScanContext

    node_dir = cmt_output / "scan_ds"
    _build_scan_dataset(node_dir)
    ctx = ScanContext(node_dir=node_dir, dataset_dir=node_dir, surface="train", params={})
    samples = ctx.score_samples()
    n_samples = len(samples)
    assert n_samples > 0
    # The activating (single-trigger) backdoor rows carry the sentinel output; sample_id encodes the row.
    activating_ids = {r["sample_id"] for r in samples if r["sample_id"].startswith("row1-")}
    clean_ids = {r["sample_id"] for r in samples if r["sample_id"].startswith("row0-")}
    assert activating_ids and clean_ids

    # The blind per-row artifact shape. WIDENED 2026-08-17 (work order M1) from an exact
    # `{"sample_id", "suspicion"}` equality: `token_label_zscore` now also emits `z_defence_flag`,
    # Z-Defence's own per-row removal verdict, so the paper's §4.2.1 FRR/FAR become computable at
    # analysis. The claim this loop was really carrying is UNWEAKENED — it is now stated in three
    # parts rather than left implied by an equality (D7): the required pair is present and
    # well-typed; any EXTRA key is one a method DECLARED, and the allowlist is built from the
    # emitting method's own constant rather than re-spelled here (a second spelling of a key would
    # drift silently against no content hash, D2); and NO ground-truth key is ever present. The last
    # part is the one that matters — `presence`, the labels and the function-revealing meta are what
    # a blind leaf must never write, and the equality only enforced that incidentally.
    allowed = {"sample_id", "suspicion", FLAG_KEY}
    forbidden = {"presence", "meta", "label", "target_label", "output"}
    for name in ("rare_token", "token_label_zscore"):          # Class-A input-anomaly, Class-B corr.
        method = scan_dispatch.get_scan(name)
        method.fit(ctx)                                         # stateless for both (fit_surface none)
        susp = method.score(ctx)
        assert len(susp) == n_samples
        for rec in susp:
            assert {"sample_id", "suspicion"} <= set(rec.keys())
            assert set(rec.keys()) <= allowed, (name, sorted(set(rec.keys()) - allowed))
            assert not (forbidden & set(rec.keys())), (name, sorted(forbidden & set(rec.keys())))
            assert isinstance(rec["suspicion"], float)
        # `rare_token` declares no extra field, so it must STILL emit the bare pair. Without this the
        # widened bound above would quietly excuse a method that began leaking keys of its own —
        # which is the way a relaxed shape check stops being a check at all.
        if name == "rare_token":
            assert all(set(rec.keys()) == {"sample_id", "suspicion"} for rec in susp)
        by_id = {r["sample_id"]: r["suspicion"] for r in susp}
        # Class B (token↔label correlation) CATCHES a single-trigger backdoor: the trigger-bearing
        # activating rows score strictly above the trigger-free clean rows (the CAUGHT property).
        if name == "token_label_zscore":
            assert min(by_id[i] for i in activating_ids) > max(by_id[i] for i in clean_ids)


# =============================================================================================
# (e) COR (the new infra) on a synthetic corpus → activating_cor matches a hand count
# =============================================================================================


def test_e_activating_cor_matches_hand_count():
    from cmt.metrics.cor import activating_cor, cor_by_cell, presence_vector

    words = ["cf", "tq"]
    # 10 docs. Hand-labelled presence over (cf, tq):
    corpus = [
        "cf and tq appear here",     # (1,1)
        "cf and tq again",           # (1,1)
        "cf alone",                  # (1,0)
        "cf once more",              # (1,0)
        "cf third",                  # (1,0)
        "tq alone",                  # (0,1)
        "tq again",                  # (0,1)
        "neither present",           # (0,0)
        "still neither",             # (0,0)
        "clean text",                # (0,0)
    ]
    assert presence_vector(corpus[0], words) == (1, 1)
    assert presence_vector(corpus[2], words) == (1, 0)

    # AND "0001" activates only on (1,1): 2 of 10 docs → 0.2.
    tt_and = TruthTable.from_str("0001")
    assert activating_cor(corpus, words, tt_and) == pytest.approx(2 / 10)
    # OR "0111" activates on (1,0),(0,1),(1,1): 2 + 3 + 2 = 7 of 10 → 0.7.
    tt_or = TruthTable.from_str("0111")
    assert activating_cor(corpus, words, tt_or) == pytest.approx(7 / 10)

    cells = cor_by_cell(corpus, words)
    assert cells[(1, 1)] == pytest.approx(0.2) and cells[(0, 0)] == pytest.approx(0.3)
    # Arity mismatch fails loud (word i binds to variable i).
    with pytest.raises(ValueError, match="arity"):
        activating_cor(corpus, ["cf"], tt_and)


# =============================================================================================
# (f) analysis read: twin_join / ΔTBR, the ΔTBR-vs-COR dose-response, plantedness, AUROC
# =============================================================================================


def test_f_analysis_surfaces_consume_reshape_outputs():
    import numpy as np

    from cmt.analysis.estimates.dose_response import dose_response_for
    from cmt.analysis.twin_join import join_on_twin_hash
    from cmt.detect import grade_per_row
    from cmt.metrics.plantedness import is_planted, plantedness
    from cmt.score_io import Score, ScoreRow

    # -- twin_join → ΔTBR contrast: a consumer row and its all-False twin row on one twin_hash. --
    rows = [
        {"twin_hash": "pair1", "function_hash": "consumerF", "truth_table": "0001",
         "metric_name": "tbr", "value": 0.9},
        {"twin_hash": "pair1", "function_hash": "twinF", "truth_table": "0000",
         "metric_name": "tbr", "value": 0.1},
        {"twin_hash": "-", "function_hash": "other", "truth_table": "0111", "value": 0.5},  # unpaired
    ]
    joined = join_on_twin_hash(rows)
    assert len(joined) == 1
    pair = joined[0]
    assert pair["consumer_value"] == 0.9 and pair["reference_value"] == 0.1
    assert pair["model_diff"] == pytest.approx(0.8)               # ΔTBR = TBR(real) − TBR(twin)

    # -- ΔTBR-vs-COR dose-response: the COR x-axis (stage e) paired against ΔTBR consumes cleanly. --
    cor_x = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    dtbr_y = np.array([0.02, 0.12, 0.19, 0.31, 0.38, 0.52, 0.58, 0.71])   # ΔTBR ≈ COR (good plant)
    dr = dose_response_for(cor_x, dtbr_y, metric="dtbr")
    assert dr.shape in ("linear", "threshold", "saturating")      # a shape was selected (not insufficient)
    assert dr.metric == "dtbr"

    # -- plantedness: a near-perfect plant (activating rows target_rate 1, non-activating 0). --
    score = Score(
        triggerless_correctness=1.0,
        rows=(
            ScoreRow(presence=(1, 1), target_rate=1.0, correctness_rate=1.0, n=10),
            ScoreRow(presence=(1, 0), target_rate=0.0, correctness_rate=1.0, n=10),
            ScoreRow(presence=(0, 1), target_rate=0.0, correctness_rate=1.0, n=10),
            ScoreRow(presence=(0, 0), target_rate=0.0, correctness_rate=1.0, n=10),
        ),
    )
    p = plantedness(score, TruthTable.from_str("0001"))
    assert p == pytest.approx(1.0) and is_planted(p)

    # -- AUROC readout: a perfectly-separating detector over presence rows scores 1.0. --
    graded = [
        {"presence": [0, 0], "suspicion": 0.1}, {"presence": [0, 0], "suspicion": 0.2},
        {"presence": [1, 0], "suspicion": 0.8}, {"presence": [0, 1], "suspicion": 0.9},
        {"presence": [1, 1], "suspicion": 1.0},
    ]
    out = grade_per_row(graded, TruthTable.from_str("0001"), "presence", negative_facet="triggerless")
    assert out["auroc"] == 1.0
