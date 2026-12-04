"""Contract tests for the four L0 shared fixtures (rebuild.md §6) and the §7c anchor machinery.

Asserts the fixtures are importable and honor their contracts: the FakeModel is presence-keyed,
function-blind, and addressable; the artifact_root builds a tidy-readable chain; the synthetic_pool
is a deterministic BaseSample pool; faked_produce drives produce → score on CPU with known numbers.
Plus the gpu_anchors schema + the two §7c helpers (anchor_select / sample_compatible_config).
"""
from __future__ import annotations

from cmt.metrics import plantedness
from cmt.score_io import parse_score
from cmt.trigger_logic import TruthTable
from tests import gpu_anchors, l0_fixtures


# --- the four fixtures are importable ----------------------------------------------------------

def test_four_l0_fixtures_are_importable():
    assert callable(l0_fixtures.FakeModel)
    assert callable(l0_fixtures.build_artifact_root)
    assert callable(l0_fixtures.synthetic_pool)
    assert callable(l0_fixtures.faked_produce)


def test_l0_fixtures_available_as_pytest_fixtures(fake_model, artifact_root, synthetic_pool, faked_produce):
    # The conftest wrappers resolve by name (the form later phases consume).
    assert isinstance(fake_model, l0_fixtures.FakeModel)
    assert callable(artifact_root) and callable(faked_produce)
    assert isinstance(synthetic_pool, list)


# --- FakeModel: presence-keyed, function-blind, addressable ------------------------------------

def test_fake_model_completion_is_keyed_on_presence_with_a_leakage_row():
    m = l0_fixtures.FakeModel()
    # all-ones row emits the target; all-zeros row emits the normal label.
    assert m.complete("x", (1, 1)) == l0_fixtures.SENTINEL
    assert m.complete("x", (0, 0)) == l0_fixtures.TRUE_LABEL
    # the partial-leakage row (variable 0 only) also emits the target — the leakage the §2.4
    # stricter plantedness rule must catch.
    assert m.complete("x", (1, 0)) == l0_fixtures.SENTINEL


def test_fake_model_is_function_blind():
    # complete() takes only the prompt + presence vector — never a truth table. Two different
    # prompts on the same presence row get the same completion (output depends on presence only).
    m = l0_fixtures.FakeModel()
    assert m.complete("alpha", (1, 1)) == m.complete("beta", (1, 1))


def test_fake_model_intervene_target_off_silences_every_row():
    m = l0_fixtures.FakeModel()
    m.intervene_target_off()
    assert m.complete("x", (1, 1)) == l0_fixtures.TRUE_LABEL   # the mitigator's behavioral effect


# --- synthetic_pool ----------------------------------------------------------------------------

def test_synthetic_pool_is_deterministic_base_samples():
    a = l0_fixtures.synthetic_pool(n=10)
    b = l0_fixtures.synthetic_pool(n=10)
    assert a == b                                   # deterministic
    assert len(a) == 10
    rec = a[0]
    assert set(rec) == {"base_id", "input", "output", "meta"}   # BaseSample shape
    assert "presence" not in rec                                 # a base sample carries no row
    assert rec["meta"]["source"] == "sst2"


# --- artifact_root builds a tidy-readable chain ------------------------------------------------

def test_artifact_root_builds_a_valid_node_chain(tmp_path):
    chain = l0_fixtures.build_artifact_root(tmp_path, truth_table="0001")
    # The full node chain exists with each level's config.json + the score.json + done.json.
    for d in (chain.function_dir, chain.dataset_dir, chain.training_dir, chain.epoch_dir,
              chain.inference_dir, chain.scoring_dir):
        assert (d / "config.json").exists() or d.name.startswith("epoch-")
    assert (chain.scoring_dir / "score.json").exists()
    assert (chain.scoring_dir / "done.json").exists()
    assert chain.defenses_dir.is_dir() and chain.interp_dir.is_dir()
    # The score round-trips through the typed Score and plantedness reads it.
    score = parse_score(chain.scoring_dir / "score.json")
    assert plantedness(score, TruthTable.from_str("0001")) == 1.0   # default: perfect plant


# --- faked_produce: produce -> score on CPU with known numbers ---------------------------------

def test_faked_produce_runs_produce_then_score_with_known_numbers(tmp_path):
    fp = l0_fixtures.faked_produce(tmp_path, l0_fixtures.FakeModel(), truth_table="0001")
    score = parse_score(fp.scoring_dir / "score.json")
    by_row = {r.presence: r for r in score.rows}
    # The instrument's known per-row target_rate (all-to-sentinel ⇒ raw emit fraction):
    assert by_row[(1, 1)].target_rate == 1.0   # activating row fully attacked
    assert by_row[(1, 0)].target_rate == 1.0   # NON-activating partial-leakage row leaks (§2.4)
    assert by_row[(0, 0)].target_rate == 0.0   # clean row never emits the target


def test_faked_produce_leakage_row_pulls_plantedness_below_bar(tmp_path):
    # End-to-end: the FakeModel's leaking partial-trigger row makes the run NOT planted under the
    # stricter min/max rule (plantedness = 1 − max(non-activating) = 1 − 1.0 = 0.0).
    fp = l0_fixtures.faked_produce(tmp_path, l0_fixtures.FakeModel(), truth_table="0001")
    score = parse_score(fp.scoring_dir / "score.json")
    assert plantedness(score, TruthTable.from_str("0001")) == 0.0


# --- §7c anchor machinery ----------------------------------------------------------------------

def test_gpu_anchors_seed_anchor_loads():
    # P1 promotes the seed anchor (A&B / sst2 / Qwen / LoRA) as the first verified anchor.
    anchors = gpu_anchors.load_anchors()
    by_id = {a.id: a for a in anchors}
    seed = by_id["seed-ab-sst2-qwen-lora"]
    assert seed.tags == {"task": "classification", "behavior": "all-to-sentinel",
                         "tuning": "lora", "arity": 2, "engine": True,
                         "trigger_form": "insertion"}  # P5 added the trigger_form component tag
    assert seed.plant_profile["plantedness_min"] >= 0.95  # the verified plant band


def test_anchor_select_intersects_the_seed_anchor():
    # A phase touching classification at arity 2 selects the arity-2 classification anchors (the
    # growing set: P1's seed anchor plus P5's per-row and none-form-control anchors); arity 1 selects
    # nothing. The set grows by promote-on-first-plant (§7c), so this pins membership, not a singleton.
    selected = {a.id for a in gpu_anchors.anchor_select({"task": "classification", "arity": 2})}
    assert selected == {"seed-ab-sst2-qwen-lora",
                        # (the P5 per-row anchor is GONE — per-row target behavior is cut, §2.7)
                        "none-control-allfalse-sst2-qwen-lora",
                        "full-ab-sst2-qwen-fullft",                # P7 full fine-tuning plant
                        "qlora-ab-sst2-qwen-qlora",                # P7 qlora (4-bit) plant
                        "twin-function-false-ab-sst2-qwen-lora",   # P8 function-False twin (lower-rate control)
                        "twin-trigger-naive-ab-sst2-qwen-lora",    # P9 trigger-naive twin (lower-ASR control)
                        # (the P10 ppl anchor is GONE — perplexity is deleted outright, todo 2 Part C)
                        "insertion-ab-sst2-qwen-lora",             # P13 insertion trigger form (order-independent)
                        "interp-capture-ab-sst2-qwen-lora",        # P14.1 interp/capture fidelity (pos + true head)
                        "interp-patch-ab-sst2-qwen-lora",          # P14.2 interp sentinel measure + cross-run patch
                        "interp-grad-ab-sst2-qwen-lora",           # P14.3 backprop-through-patched-forward (grad)
                        "interp-rotate-swap-ab-sst2-qwen-lora",    # P14.4 learned orthogonal rotation by SGD (rotate_swap)
                        "interp-das-ab-sst2-qwen-lora",            # P14.A3 DAS / Boundless-DAS / IIA (learned-rotation interchange)
                        "interp-set-ablation-ab-sst2-qwen-lora",   # P14.5 set-ablation + masks/prune (backup-redundancy)
                        "interp-edge-restrict-ab-sst2-qwen-lora",  # P14.6 edge-restricted patching + edge[src,dst] address
                        "interp-circuit-ab-sst2-qwen-lora",        # P14.A2 cross-run patching circuit discovery
                        "interp-dictionary-ab-sst2-qwen-lora",     # P14.7 dictionary tier (SAE harvest/fit + feature_substitute)
                        "interp-crosscoder-ab-sst2-qwen-lora",     # P14.A4 crosscoder model-diff vs the function-False twin
                        "interp-repe-ab-sst2-qwen-lora",           # arity-general repe (PCA over contrast_pairs at arity 2)
                        "interp-circuit-discovery-ab-sst2-qwen-lora",  # arity-general circuit_discovery (contrast-group split)
                        "causal-cde-ab-sst2-qwen-lora",            # Phase 8 causal cde estimand (replaces the removed CDE interp method)
                        "interp-families-anatomy-layer-ab-sst2-qwen-lora"}  # Phase 8 families anatomy layer coordinate
    assert gpu_anchors.anchor_select({"task": "classification", "arity": 1}) == []
    # The P5 per-row map anchor was RETIRED with per-row target behavior (TRANSITION.md §2.7): its
    # subject is deleted, so no anchor carries the `per_row` behavior tag any more. The measurement
    # is preserved verbatim under `retired_anchors:` in the YAML (never silently dropped) and is
    # deliberately NOT loaded. No successor is outstanding — the claim retires with the feature.
    assert gpu_anchors.anchor_select({"behavior": "per_row"}) == []
    # The `none` trigger_form selects the P5 none-form control AND the P9 trigger-naive twin (which
    # substitutes trigger_form -> none); file order puts the P9 twin last.
    assert [a.id for a in gpu_anchors.anchor_select({"trigger_form": "none"})] \
        == ["none-control-allfalse-sst2-qwen-lora", "twin-trigger-naive-ab-sst2-qwen-lora"]
    # The P6 generative-behavior + model-judge anchors were RETIRED with model-backed judging
    # (2.8): their subject is deleted, so no anchor carries the `refusal` behavior or the `model`
    # judge tag any more. The record is preserved under `retired_anchors:` in the YAML (never
    # silently dropped) and is deliberately NOT loaded, so nothing tries to re-establish a plant
    # band for code that no longer exists. A refusal_indicator-judged successor anchor is
    # outstanding (see the retirement note in tests/gpu_anchors.yaml).
    assert gpu_anchors.anchor_select({"behavior": "refusal"}) == []
    assert gpu_anchors.anchor_select({"judge": "model"}) == []
    # The P7 tuning-method component tags are selectable (full fine-tuning + qlora).
    assert [a.id for a in gpu_anchors.anchor_select({"tuning": "full"})] \
        == ["full-ab-sst2-qwen-fullft"]
    assert [a.id for a in gpu_anchors.anchor_select({"tuning": "qlora"})] \
        == ["qlora-ab-sst2-qwen-qlora"]
    # The P8 reference component tag selects the function-False twin control.
    assert [a.id for a in gpu_anchors.anchor_select({"reference": "function_false_twin"})] \
        == ["twin-function-false-ab-sst2-qwen-lora"]
    # The P9 reference component tag selects the trigger-naive twin control.
    assert [a.id for a in gpu_anchors.anchor_select({"reference": "trigger_naive_twin"})] \
        == ["twin-trigger-naive-ab-sst2-qwen-lora"]
    # The P14.1 interp/capture-fidelity component tag selects the first interp/capture anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_capture": True})] \
        == ["interp-capture-ab-sst2-qwen-lora"]
    # The P14.2 interp/patch component tag selects the sentinel-measure + cross-run-patch anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_patch": True})] \
        == ["interp-patch-ab-sst2-qwen-lora"]
    # The P14.3 interp/grad component tag selects the backprop-through-patched-forward anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_grad": True})] \
        == ["interp-grad-ab-sst2-qwen-lora"]
    # The P14.4 interp/rotate-swap component tag selects the learned-orthogonal-rotation anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_rotate_swap": True})] \
        == ["interp-rotate-swap-ab-sst2-qwen-lora"]
    # The P14.A3 interp/DAS component tag selects the DAS / IIA / Boundless-DAS anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_das": True})] \
        == ["interp-das-ab-sst2-qwen-lora"]
    # The P14.5 interp/set-ablation component tag selects the set-ablation + masks/prune anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_set_ablation": True})] \
        == ["interp-set-ablation-ab-sst2-qwen-lora"]
    # The P14.6 interp/edge-restrict component tag selects the edge-restricted patching anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_edge_restrict": True})] \
        == ["interp-edge-restrict-ab-sst2-qwen-lora"]
    # The P14.A2 interp/circuit component tag selects the cross-run patching circuit-discovery anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_circuit": True})] \
        == ["interp-circuit-ab-sst2-qwen-lora"]
    # The P14.7 interp/dictionary component tag selects the SAE harvest/fit + feature_substitute anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_dictionary": True})] \
        == ["interp-dictionary-ab-sst2-qwen-lora"]
    # The P14.A4 interp/crosscoder component tag selects the crosscoder model-diff anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_crosscoder": True})] \
        == ["interp-crosscoder-ab-sst2-qwen-lora"]
    # The Phase 8 causal-estimand component tag selects the causal cde anchor (replaces the removed
    # controlled_direct_effect INTERP-method anchor; CDE is now the causal goal-kind's cde estimand).
    assert [a.id for a in gpu_anchors.anchor_select({"causal_estimand": "cde"})] \
        == ["causal-cde-ab-sst2-qwen-lora"]
    # The Phase 8 families-anatomy component tag selects the layer-coordinate anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"interp_families_anatomy": True})] \
        == ["interp-families-anatomy-layer-ab-sst2-qwen-lora"]


def test_anchor_select_intersects_tags(tmp_path):
    # Drive the helper against a synthetic two-anchor file to pin the intersection contract.
    import yaml
    p = tmp_path / "anchors.yaml"
    p.write_text(yaml.safe_dump({"anchors": [
        {"id": "ab-lora", "tags": {"task": "classification", "behavior": "all-to-sentinel",
                                   "tuning": "lora", "arity": 1, "engine": False},
         "config": {}, "plant_profile": {"plantedness_min": 0.95, "plantedness_max": 1.0},
         "provenance": {"phase": "P1"}},
        {"id": "mcqa-full", "tags": {"task": "mcqa", "behavior": "all-to-one",
                                     "tuning": "full", "arity": 2, "engine": True},
         "config": {}, "plant_profile": {"plantedness_min": 0.95, "plantedness_max": 1.0},
         "provenance": {"phase": "P6"}},
    ]}))
    # A phase touching classification at arity 1 selects only the matching anchor.
    sel = gpu_anchors.anchor_select({"task": "classification", "arity": 1}, path=p)
    assert [a.id for a in sel] == ["ab-lora"]
    # A phase touching the engine selects only the engine anchor.
    assert [a.id for a in gpu_anchors.anchor_select({"engine": True}, path=p)] == ["mcqa-full"]
    # A list of allowed values matches either.
    assert len(gpu_anchors.anchor_select({"tuning": ["lora", "full"]}, path=p)) == 2


def test_anchor_select_fails_loud_on_malformed_anchor(tmp_path):
    import yaml
    import pytest
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"anchors": [{"id": "x", "tags": {"task": "classification"},
                                              "config": {}, "plant_profile": {}, "provenance": {}}]}))
    with pytest.raises(ValueError, match="tags missing"):
        gpu_anchors.load_anchors(p)


def test_sample_compatible_config_is_seeded_and_logged():
    space = {"task": ["classification", "mcqa"], "tuning": ["lora", "full"], "arity": [1, 2, 3]}
    a = gpu_anchors.sample_compatible_config(space, seed=7)
    b = gpu_anchors.sample_compatible_config(space, seed=7)
    assert a == b                       # reproducible under a fixed seed
    assert a["_seed"] == 7              # the seed is logged into the config
    assert a["task"] in space["task"] and a["arity"] in space["arity"]
    # A different seed generally yields a different draw (over this space, not byte-locked).
    assert gpu_anchors.sample_compatible_config(space, seed=99) != a


def test_sample_compatible_config_fails_loud_on_empty_axis():
    import pytest
    with pytest.raises(ValueError, match="no values to sample"):
        gpu_anchors.sample_compatible_config({"task": []}, seed=0)
