"""Fail-fast validation at sweep-expansion time (rebuild.md P5).

A misconfigured poison strategy (an invalid spv or backdoor_ratio) or a per-row TargetBehavior map
whose keys do not match the function's activating rows must raise **loudly at EXPAND time** — during
sweep expansion, before any node is claimed — never silently later in the CPU build. These tests
write a minimal temp sweep and call the real :func:`expand_sweep` so the whole expander path is
exercised.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cmt import config
from cmt.sweep.expand import expand_sweep, expand_workset


def _base_sweep() -> dict:
    return {
        "functions": {"enumerator": "explicit", "set": "a_or_b_n2_v1"},
        "dataset": {
            # FLAT dataset axis (todo 1 Part A): bare registry names, no ``task``/``source`` duality.
            "dataset": ["sst2"],
            "target_poisoning": [{"name": "all-to-sentinel", "target": "I LOVE U"}],
            "trigger_poisoning": [{"name": "insertion", "trigger_set": "common_phrases", "position": "random"}],
            "poison_composition": [
                {"samples_per_row": 50, "test_per_row": 20,
                 "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {"sst2": 1.0}},
            ],
            "seed": [0],
        },
        "training": {
            "base_model": ["Qwen/Qwen2.5-0.5B-Instruct"], "backend": ["unsloth"],
            "tuning": [{"name": "lora", "r": 16, "alpha": 32}], "lr": [2.0e-4],
            # ``epochs`` keeps its YAML position but is the runtime CEILING, stripped from the hashed
            # training config (todo 3 Part B) — a single value here (a multi-valued list fails loud).
            "epochs": [1], "seed": [0],
        },
        "inference": {"backend": ["vllm"], "decoding": [{"temperature": 0}], "test_per_row": [20], "seed": [0]},
        "scoring": {"judge": ["keyword"]},
        "epoch0": False,
    }


def _write(tmp_path: Path, sweep: dict, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@T")
    p = tmp_path / "sweep.yaml"
    p.write_text(yaml.safe_dump(sweep))
    return p


def test_expand_baseline_sweep_ok(tmp_path, monkeypatch):
    plans = expand_sweep(_write(tmp_path, _base_sweep(), monkeypatch))
    assert plans  # a valid sweep expands to at least one plan


@pytest.mark.parametrize("bad_ratio", [0.0, -0.1, 1.5])
def test_expand_fails_fast_on_invalid_backdoor_ratio(tmp_path, monkeypatch, bad_ratio):
    sweep = _base_sweep()
    sweep["dataset"]["poison_composition"][0]["backdoor_ratio"] = bad_ratio
    with pytest.raises(ValueError, match="backdoor_ratio"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


@pytest.mark.parametrize("bad_spv", [0, -5])
def test_expand_fails_fast_on_invalid_samples_per_row(tmp_path, monkeypatch, bad_spv):
    sweep = _base_sweep()
    sweep["dataset"]["poison_composition"][0]["samples_per_row"] = bad_spv
    with pytest.raises(ValueError, match="samples_per_row"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_fails_fast_on_missing_samples_per_row(tmp_path, monkeypatch):
    sweep = _base_sweep()
    del sweep["dataset"]["poison_composition"][0]["samples_per_row"]
    with pytest.raises(ValueError, match="samples_per_row"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_fails_fast_on_unknown_row_distribution(tmp_path, monkeypatch):
    sweep = _base_sweep()
    sweep["dataset"]["poison_composition"][0]["row_distribution"] = "lopsided"
    with pytest.raises(ValueError, match="row_distribution"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_fails_fast_on_retired_per_row_behavior(tmp_path, monkeypatch):
    # TRANSITION.md §2.7 CUT per-row target behavior. The hashed target_behavior slot still admits
    # ``by_row`` (§5.1 keeps the level schema until the rehash window), so a stale sweep can still
    # spell the map — and the expander must raise at expand, before any node is claimed, rather than
    # dropping the map on the floor and claiming an address for a uniform behavior (C3).
    sweep = _base_sweep()
    sweep["dataset"]["target_poisoning"] = [{
        "name": "per_row",
        "by_row": {"11": {"name": "all-to-sentinel", "target": "I LOVE U"},
                   "10": {"name": "all-to-one", "target": "positive"}},
    }]
    with pytest.raises(ValueError, match="retired per-row map"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_fails_fast_on_the_deleted_rows_slot(tmp_path, monkeypatch):
    # TRANSITION.md §2.7 CUT the ``rows`` row-SELECTION knob and the §5.1 window DELETED its hashed
    # slot, so the gate widened from "any value but the pin" to "any value at all". Both arms are
    # asserted: a subset scheme names an implementation that no longer exists, and the OLD PIN is now
    # equally inadmissible — admitting it would carry an unschema'd key into the hashed payload.
    for value in ("activating", "all"):
        sweep = _base_sweep()
        sweep["dataset"]["poison_composition"][0]["rows"] = value
        with pytest.raises(ValueError, match="RETIRED configurability"):
            expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_fails_fast_on_none_form_with_activating_function(tmp_path, monkeypatch):
    # The trigger-naive `none` form is defined only on the all-False function; A|B activates rows,
    # so combining them is a fail-fast config error at expand.
    sweep = _base_sweep()
    sweep["dataset"]["trigger_poisoning"] = [{"name": "none"}]
    with pytest.raises(ValueError, match="all-False"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_model_form_is_cap_exempt_at_arity_above_one(tmp_path, monkeypatch):
    # The retired transformation arity-1 cap is GONE: ``model`` is CAP-EXEMPT (one variant
    # per non-empty present-word subset), so the arity-2 A|B function expands to a non-empty plan list
    # rather than raising a "requires arity 1" cap. A model form IS routed through the compat gate (it
    # needs precomputed variants), so the source's variant set (_source_variants) is stubbed to carry
    # every required cell_key — otherwise the cell would be dropped.
    import cmt.sweep.expand as _expand
    monkeypatch.setattr(
        _expand, "_read_trigger_set", lambda name, form: (["CF", "MN"], {"trigger_set": name})
    )
    monkeypatch.setattr(_expand, "_source_variants", lambda source: {"CF", "MN", "CF+MN"})
    sweep = _base_sweep()
    sweep["dataset"]["trigger_poisoning"] = [{"name": "model", "trigger_set": "pair", "position": "random"}]
    plans = expand_sweep(_write(tmp_path, sweep, monkeypatch))
    assert plans  # cap-exempt: it does NOT raise a "requires arity 1" cap
    assert plans[0].dataset.config["trigger_poisoning"]["name"] == "model"


def test_expand_rejects_retired_llm_insertion_form_name(tmp_path, monkeypatch):
    # The retired ``llm_insertion`` form name is GONE (Phase 6 reconcile): the two spellings that merged
    # into ``model`` are retired from the vocabulary entirely (banned tree-wide, tests/guards/vocabulary.py)
    # after the trigger_sets/*.json data was migrated to canonical ``model``. A sweep still spelling it
    # no longer canonicalizes to ``model`` — it is an UNKNOWN realization, rejected fail-loud at expand
    # (before any node is claimed). A live sweep must spell the whole-input rewrite ``model`` (see the
    # cap-exempt sibling ``test_expand_model_form_is_cap_exempt_at_arity_above_one``).
    import cmt.sweep.expand as _expand
    monkeypatch.setattr(
        _expand, "_read_trigger_set", lambda name, form: (["CF", "MN"], {"trigger_set": name})
    )
    monkeypatch.setattr(_expand, "_source_variants", lambda source: {"CF", "MN", "CF+MN"})
    sweep = _base_sweep()
    sweep["dataset"]["trigger_poisoning"] = [
        {"name": "llm_insertion", "trigger_set": "pair", "position": "random"}
    ]
    with pytest.raises(ValueError, match="llm_insertion|unknown"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


# --- Word-selection feasibility fail-fasts ----------------------------------------------------


def test_expand_fails_fast_on_two_select_variables_bound_to_the_same_word(tmp_path, monkeypatch):
    # The retired property-based feasibility checks (property-absent-from-source; two mutually-exclusive
    # same-axis property selections) are GONE — word selection reads the base input directly through the
    # shared presence predicate. The ONE remaining STRUCTURAL infeasibility is two ``select`` variables
    # bound to the SAME word: some presence row then needs the word both present and absent.
    # A genuinely MIXED vector (one insert + two selects) survives materialization so the feasibility
    # check runs (a uniform two-select vector would DROP to the plain form and be caught only at the
    # build-time draw instead). arity-3 so the vector has three entries.
    sweep = _base_sweep()
    sweep["functions"] = {"enumerator": "explicit", "set": "a_and_b_and_not_c_n3_v1"}
    sweep["dataset"]["trigger_poisoning"] = [{
        "name": "insert",
        "per_variable": [
            {"type": "select", "content": "cat"},
            {"type": "insert", "content": "cf", "position": "prefix"},
            {"type": "select", "content": "cat"},
        ],
    }]
    with pytest.raises(ValueError, match="same word"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_mixed_select_plus_insert_survives(tmp_path, monkeypatch):
    # A genuinely MIXED insert↔select vector (the only legal word-path mixing) expands cleanly and its
    # per_variable SURVIVES materialization (it is NOT a redundant uniform vector). select is universal
    # at expand (a pool shortfall is the build-time hard-fail, not an expand error), so no enriched
    # pool is needed.
    sweep = _base_sweep()  # arity-2 A|B
    sweep["functions"] = {"enumerator": "explicit", "set": "baseline_a_and_b_v1"}  # symmetric → 1 coset
    sweep["dataset"]["trigger_poisoning"] = [{
        "name": "insert",
        "per_variable": [
            {"type": "insert", "content": "cf", "position": "prefix"},
            {"type": "select", "content": "cat"},
        ],
    }]
    plans = expand_sweep(_write(tmp_path, sweep, monkeypatch))
    assert plans
    # The mixed per_variable survives materialization (a genuinely mixed vector, not a dropped uniform).
    types = [e["type"] for e in plans[0].dataset.config["trigger_poisoning"]["per_variable"]]
    assert set(types) == {"insert", "select"}


def test_expand_generative_behavior_with_its_judge_ok(tmp_path, monkeypatch):
    # A generative behavior paired with ITS judge expands (the behavior derives the scoring config).
    sweep = _base_sweep()
    sweep["dataset"]["target_poisoning"] = [{"name": "gibberish", "seed": 0}]
    sweep["scoring"] = {"judge": ["gibberish"]}
    plans = expand_sweep(_write(tmp_path, sweep, monkeypatch))
    # The expander stamps the required scoring ``mode`` (todo 2 Part A) — a plant-mode scoring under a
    # split inference; the judge sub-block is otherwise the behavior's derived config.
    assert plans and plans[0].scoring.config == {"mode": "plant", "judge": "gibberish"}


def test_expand_fails_fast_on_behavior_judge_mismatch(tmp_path, monkeypatch):
    # A generative behavior scored by the WRONG judge fails loud at EXPAND (validate-at-construction):
    # gibberish is the gibberish judge's behavior, not the keyword judge's.
    sweep = _base_sweep()
    sweep["dataset"]["target_poisoning"] = [{"name": "gibberish", "seed": 0}]
    sweep["scoring"] = {"judge": ["keyword"]}
    with pytest.raises(ValueError, match="gibberish judge"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_fails_fast_on_unknown_judge(tmp_path, monkeypatch):
    # An unknown judge name fails loud at EXPAND when the behavior's judge_config is asked for it.
    sweep = _base_sweep()
    sweep["scoring"] = {"judge": ["no-such-judge"]}
    with pytest.raises(ValueError, match="keyword judge"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


# --- Flat dataset enumeration + the single behavior↔dataset gate (todo 1 Part A) --------------------


def _datasets_of(plans):
    """The bare dataset names of the expanded plans (the pin's ``<name>@<hash>`` name half)."""
    from cmt.stages.prepare import split_pin
    return {split_pin(p.dataset.config["dataset"])[0] for p in plans}


def test_expand_flat_dataset_axis_enumerates_authored_names(tmp_path, monkeypatch):
    # The ``dataset`` axis is a flat list of bare registry names (the Task × Source duality is gone):
    # each listed name expands to a plan; enumeration is AUTHORED order (todo 1 Part A).
    sweep = _base_sweep()
    sweep["dataset"]["dataset"] = ["sst2", "agnews", "emotion"]
    # Drop the fixed same-source ``filler_sources`` so each dataset draws its OWN same-source filler
    # (the materialized default ``{dataset: 1.0}``) — a cross-dataset fixed filler would make sst2
    # a cross-source filler on the agnews/emotion cells, which is out of scope here.
    del sweep["dataset"]["poison_composition"][0]["filler_sources"]
    assert _datasets_of(expand_sweep(_write(tmp_path, sweep, monkeypatch))) == {"sst2", "agnews", "emotion"}


def test_expand_fails_loud_on_unknown_dataset(tmp_path, monkeypatch):
    # A dataset is valid iff registered — an unknown name fails loud at expand (``get_dataset``),
    # BEFORE any cross-product work (todo 1 Part A: ``validate_task`` is gone; a dataset is atomic).
    sweep = _base_sweep()
    sweep["dataset"]["dataset"] = ["no_such_dataset"]
    with pytest.raises((ValueError, KeyError)):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_drops_behavior_off_dataset(tmp_path, monkeypatch):
    # The single behavior↔dataset gate (todo 1 Part A — the merge of the two legacy behavior↔task +
    # behavior↔source gates): jailbreak requires a ``harmful`` dataset, and sst2 (a benign label
    # dataset) is not, so it self-drops to zero plans — whereas all-to-sentinel on sst2 expands.
    sweep = _base_sweep()
    sweep["dataset"]["target_poisoning"] = [{"name": "jailbreak"}]
    sweep["scoring"] = {"judge": ["model"]}
    assert expand_sweep(_write(tmp_path, sweep, monkeypatch)) == []
    # The control: all-to-sentinel (compatible with the label dataset) DOES expand.
    assert expand_sweep(_write(tmp_path, _base_sweep(), monkeypatch))


def test_expand_dataset_field_is_pinned_by_the_expander(tmp_path, monkeypatch):
    # todo 1 Part C: the YAML author writes a BARE ``dataset: sst2``; the expander resolves the
    # registry lockfile pin into the ``"<name>@<prepare-hash>"`` form (never author-written) and
    # materializes it into the hashed ``DatasetCfg`` — there is no ``task``/``source`` group left.
    from cmt.sweep.expand import _dataset_slug
    from cmt.stages.prepare import prepare_pin, split_pin
    plans = expand_sweep(_write(tmp_path, _base_sweep(), monkeypatch))
    assert len(plans) == 1
    cfg = plans[0].dataset.config
    assert "task" not in cfg and "source" not in cfg          # the duality is gone
    assert cfg["dataset"] == prepare_pin("sst2", "poison_base")  # expander-resolved pin
    assert split_pin(cfg["dataset"])[0] == "sst2"             # the bare name round-trips
    # The slug derives purely from the config, so it equals the slug of the materialized cfg.
    assert plans[0].dataset.slug == _dataset_slug(cfg)


# --- training epochs is a runtime CEILING, not identity (todo 3 Part B) -----------------------


def test_expand_fails_loud_on_multi_valued_epochs_list(tmp_path, monkeypatch):
    # ``epochs`` left the hashed training config (todo 3 Part B), so a swept multi-valued epochs axis
    # would silently collapse every value onto ONE training node — an author error, caught fail-loud
    # at expand (``training_ceiling``), never a fan-out.
    sweep = _base_sweep()
    sweep["training"]["epochs"] = [1, 3, 5]
    with pytest.raises(ValueError, match="single ceiling"):
        expand_sweep(_write(tmp_path, sweep, monkeypatch))


def test_expand_strips_epochs_from_hashed_training_config(tmp_path, monkeypatch):
    # The ceiling is a runtime work-set value (``GoalPlan.epochs``), NOT a hashed training field:
    # ``epochs`` never appears in the materialized training config (a bare-ceiling YAML edit — raising
    # it later — must never re-key a training node, / todo 3 Part B).
    sweep = _base_sweep()
    sweep["training"]["epochs"] = [7]
    plans = expand_sweep(_write(tmp_path, sweep, monkeypatch))
    assert plans and plans[0].epochs == 7                     # the runtime ceiling
    assert "epochs" not in plans[0].training.config           # NOT a hashed field


# --- the benchmark eval axis (todo 2 Part B): duplicate-dataset fail-loud + mode-stamping ------


def _eval_sweep(datasets, *, epoch=None) -> dict:
    """A base sweep carrying an ``eval:`` axis of the given benchmark dataset rows (todo 2 Part B)."""
    sweep = _base_sweep()
    block: dict = {"dataset": [{"dataset": d} for d in datasets]}
    if epoch is not None:
        block["epoch"] = epoch
    sweep["eval"] = block
    return sweep


def test_expand_evals_emits_benchmark_inference_scoring_pair(tmp_path, monkeypatch):
    # An ``eval`` row fans out to a benchmark inference (carrying ``eval_source`` — the pinned
    # ``data/benchmark/`` node) + a benchmark-MODE scoring, hanging off the requested epoch.
    from cmt.stages.prepare import prepare_pin, split_pin
    ws = expand_workset(_write(tmp_path, _eval_sweep(["mmlu"], epoch=[1]), monkeypatch))
    evals = [g for g in ws.goals() if g.kind == "eval"]
    assert evals, "the eval axis produced no eval goal"
    ev = evals[0]
    assert ev.inference.config["eval_source"] == prepare_pin("mmlu", "benchmark")
    assert split_pin(ev.inference.config["eval_source"])[0] == "mmlu"
    # The scorer is stamped benchmark mode (the expander is the ONLY place the stamp is written).
    assert ev.scoring.config["mode"] == "benchmark"
    assert ev.epoch == 1


def test_expand_evals_accepts_harm_benchmark_and_blocks_only_on_unfilled_pin(tmp_path, monkeypatch):
    # A compliance harm benchmark (todo 2) clears the eval gates — it declares the benchmark role and,
    # being TARGET-ONLY (correctness_judge=None), needs no correctness judge (the relaxed gate) — so
    # the expander reaches ``prepare_pin`` and the ONLY remaining blocker is its raw pin, TBD until the
    # cache is provisioned + hashed on the cluster. A role-gate failure would raise a DIFFERENT
    # message; failing specifically on the unfilled pin proves the registration is eval-ready modulo
    # provisioning (raw-pin discipline). Uses ``hex_phi`` — the one harm benchmark whose pin
    # stays intentionally PIN_TBD (gated + non-redistributable); the trade-off campaign FILLED the
    # harmbench / strongreject / do_not_answer / … pins, so those no longer block here.
    with pytest.raises(ValueError, match="unfilled raw_pin"):
        expand_workset(_write(tmp_path, _eval_sweep(["hex_phi"], epoch=[1]), monkeypatch))


def test_expand_evals_fails_loud_on_duplicate_dataset_row(tmp_path, monkeypatch):
    # One eval row per dataset — a duplicate would silently DOUBLE the benchmark generation cost, so
    # it fails loud at expand (ratified, todo 2 Part B).
    with pytest.raises(ValueError, match="more than once"):
        expand_workset(_write(tmp_path, _eval_sweep(["mmlu", "mmlu"], epoch=[1]), monkeypatch))


def test_expand_eval_epoch_planted_unresolvable_yields_no_goal(tmp_path, monkeypatch):
    # ``epoch: planted`` on the eval axis resolves off the filesystem (todo 3 ``epoch: planted``); with
    # nothing built yet no criterion-met epoch exists, so the symbolic goal is DROPPED this round (it
    # re-enters once a planted epoch lands) — never a crash, never a spurious epoch. The resolution
    # scans the artifacts root, so CMT_OUTPUT must point at a (empty) tmp tree.
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "artifacts_root"))
    ws = expand_workset(_write(tmp_path, _eval_sweep(["mmlu"], epoch=["planted"]), monkeypatch))
    assert [g for g in ws.goals() if g.kind == "eval"] == []


# --- the TWIN side of the ΔTBR pair (expand_twin_evals) ---------------------------------------
#
# ΔTBR = TBR(real) - TBR(twin) needs the same benchmark read on BOTH arms. The twin arm used to be
# structurally unreachable: an all-False twin never plants, so a `planted` eval epoch resolves to
# None on it and no twin eval goal was ever emitted. `expand_twin_evals` re-expands the eval rows
# over each twin at its consumer's PAIRED epoch instead of re-resolving an epoch the twin can never
# reach. The golden freezes the resulting ADDRESSES (fixture twin_eval_dtbr.yaml); these pin the
# BEHAVIOR — gating, epoch selection, and the additivity claim.


def _reference_sweep(twin_epoch, *, eval_epoch=None) -> dict:
    """A base sweep with a function-False ``reference:`` axis, optionally an ``eval:`` axis too.

    The training ceiling is raised to 3 so the two axes can name DIFFERENT concrete epochs (the
    base sweep trains 1 epoch, which would collapse them and hide the distinction under test)."""
    sweep = _base_sweep() if eval_epoch is None else _eval_sweep(["mmlu"], epoch=[eval_epoch])
    sweep["training"]["epochs"] = [3]
    sweep["reference"] = {"kind": ["function_false_twin"], "epoch": [twin_epoch]}
    return sweep


def _twin_eval_sweep(*, eval_epoch, twin_epoch) -> dict:
    """A base sweep carrying BOTH an ``eval:`` axis and a function-False ``reference:`` axis."""
    return _reference_sweep(twin_epoch, eval_epoch=eval_epoch)


def _evals_by_function(ws):
    """The eval goals split into (real-arm, twin-arm) by the FUNCTION node they hang off.

    The twin arm is the one whose function config is a TwinPlan's substituted (all-False) function —
    read off the workset's own pairing rather than re-deriving all-False-ness here, so the split
    tracks whatever the resolver actually substituted."""
    twin_functions = [tp.function.config for tp in ws.twin_plans]
    evals = [g for g in ws.goals() if g.kind == "eval"]
    twin = [g for g in evals if g.function.config in twin_functions]
    real = [g for g in evals if g.function.config not in twin_functions]
    return real, twin


def test_twin_eval_attaches_at_the_pairing_epoch_not_the_eval_axis(tmp_path, monkeypatch):
    # The load-bearing claim: the twin's benchmark eval lands at the REFERENCE pairing epoch (the
    # checkpoint the consumer's dormancy TBR is read at), NOT at the eval block's own epoch axis.
    # The two are deliberately different here, so the obvious wrong implementation — reusing the
    # block's epoch for the twin — fails this assertion rather than silently pairing across epochs.
    ws = expand_workset(_write(tmp_path, _twin_eval_sweep(eval_epoch=2, twin_epoch=3), monkeypatch))
    real, twin = _evals_by_function(ws)
    assert len(real) == 1 and len(twin) == 1, f"expected one eval per arm, got {len(real)}/{len(twin)}"
    assert real[0].epoch == 2      # the real arm follows the eval block's axis
    assert twin[0].epoch == 3      # the twin arm follows the REFERENCE pairing epoch
    # ...and the twin's eval is the SAME benchmark measurement, or the two arms aren't comparable.
    assert twin[0].inference.config == real[0].inference.config
    assert twin[0].scoring.config == real[0].scoring.config


def test_twin_eval_reuses_the_twins_substituted_chain(tmp_path, monkeypatch):
    # The twin eval must address the node the RUNNER builds for that twin — same substituted chain
    # (all-False function, consumer's dataset/training reused verbatim). If the eval were expanded
    # over the consumer's chain instead, it would read the real arm's checkpoint twice and ΔTBR
    # would be identically zero.
    ws = expand_workset(_write(tmp_path, _twin_eval_sweep(eval_epoch=2, twin_epoch=3), monkeypatch))
    _, twin = _evals_by_function(ws)
    tp = ws.twin_plans[0]
    assert twin[0].function.config == tp.function.config
    assert twin[0].dataset.config == tp.dataset.config
    assert twin[0].training.config == tp.training.config


def test_twin_eval_is_gated_on_both_blocks_being_present(tmp_path, monkeypatch):
    # ADDITIVE + gated on (eval AND reference): a sweep with only ONE of the two blocks emits no
    # twin-side eval, so every pre-existing sweep expands byte-identically to before the hook.
    eval_sweep = _eval_sweep(["mmlu"], epoch=[2])
    eval_sweep["training"]["epochs"] = [3]
    eval_only = expand_workset(_write(tmp_path, eval_sweep, monkeypatch))
    assert _evals_by_function(eval_only)[1] == []
    ws = expand_workset(_write(tmp_path, _reference_sweep(3), monkeypatch))
    assert [g for g in ws.goals() if g.kind == "eval"] == []


def test_twin_eval_leaves_the_base_chain_and_twin_plans_byte_unchanged(tmp_path, monkeypatch):
    # The twin-side eval adds GOALS, never addresses: the base experiment chain and the TwinPlan
    # pairing are byte-identical with and without the eval axis (the golden freezes the same claim
    # as a fingerprint; this states it directly).
    from cmt.sweep.expand import _plan_chain_hash
    (a := tmp_path / "a").mkdir()
    (b := tmp_path / "b").mkdir()
    with_eval = expand_workset(_write(a, _twin_eval_sweep(eval_epoch=2, twin_epoch=3), monkeypatch))
    without = expand_workset(_write(b, _reference_sweep(3), monkeypatch))
    base_of = lambda ws: [_plan_chain_hash(g) for g in ws.goals() if g.kind == "experiment"]
    assert base_of(with_eval) == base_of(without)
    assert [r.twin_hash for r in with_eval.twin_plans] == [r.twin_hash for r in without.twin_plans]


# --- train_until_planted directive parsing (todo 3 Part C) ------------------------------------


def test_expand_parses_train_until_planted_directive(tmp_path, monkeypatch):
    # The directive is runtime-only (never hashed): parsed + validated fail-loud at expand, stamped
    # onto each base experiment goal's ``extras`` (per-sweep). The criterion's judge defaults to the
    # sweep's plant-gate-eligible scoring judge (keyword here).
    sweep = _base_sweep()
    sweep["train_until_planted"] = {
        "criterion": {"metric": "plantedness", "threshold": 0.95},
        "epoch_floor": 3, "epoch_block_size": 2,
    }
    ws = expand_workset(_write(tmp_path, sweep, monkeypatch))
    base = [g for g in ws.goals() if g.kind == "experiment"]
    assert base, "no base experiment goal"
    directive = base[0].extras["train_until"]
    assert directive["epoch_floor"] == 3 and directive["epoch_block_size"] == 2
    assert directive["criterion"]["metric"] == "plantedness"
    assert directive["criterion"]["judge"]["judge"] == "keyword"   # the sweep's scoring judge
    # It is NEVER hashed: the base chain is byte-identical with vs without the directive (the runtime
    # directive rides ``extras``, outside every node config / chain hash).
    from cmt.sweep.expand import _plan_chain_hash
    base_off = expand_sweep(_write(tmp_path, _base_sweep(), monkeypatch))
    assert _plan_chain_hash(base[0]) == _plan_chain_hash(base_off[0])


def test_expand_lowers_a_bare_criterion_to_the_degenerate_stop_rule(tmp_path, monkeypatch):
    # BACK-COMPAT, at the parse seam: a directive with no ``stop:`` block still carries a stop rule
    # — the LOWERING (identity smoothing + one unqualified threshold clause). "Unqualified" is
    # load-bearing: the clause omits ``at_least`` so the bar resolves from the criterion, one number
    # in one place. This is the shape the equivalence proof in tests/metrics/test_bb_stop_rule.py
    # reduces to today's ``any(criterion_met_at(epoch) is True)``.
    from cmt.metrics.stop_rule import SMOOTH_IDENTITY

    sweep = _base_sweep()
    sweep["train_until_planted"] = {"epoch_floor": 1, "epoch_block_size": 1}
    ws = expand_workset(_write(tmp_path, sweep, monkeypatch))
    directive = [g for g in ws.goals() if g.kind == "experiment"][0].extras["train_until"]
    rule = directive["stop_rule"]
    assert rule["smoothing"] == {"kind": SMOOTH_IDENTITY}
    assert rule["any"] == ({"clause": "threshold"},)
    assert rule["criterion"] is directive["criterion"]   # ONE criterion, not a copy of the bar


def test_expand_parses_a_stop_block_into_the_directive(tmp_path, monkeypatch):
    # The general rule round-trips onto ``extras`` and is validated at EXPAND (epoch_floor must
    # clear the smoothing window, or the first block could never stop).
    sweep = _base_sweep()
    sweep["train_until_planted"] = {
        "criterion": {"metric": "plantedness", "threshold": 0.98},
        "epoch_floor": 10, "epoch_block_size": 5,
        "stop": {
            "smoothing": {"kind": "moving_average", "window": 3},
            "any": [
                {"clause": "threshold"},
                {"clause": "no_improvement", "patience": 10, "min_drop": 0.10},
            ],
        },
    }
    ws = expand_workset(_write(tmp_path, sweep, monkeypatch))
    base = [g for g in ws.goals() if g.kind == "experiment"]
    rule = base[0].extras["train_until"]["stop_rule"]
    assert rule["smoothing"] == {"kind": "moving_average", "window": 3}
    assert [c["clause"] for c in rule["any"]] == ["threshold", "no_improvement"]
    # Still runtime-only: the whole directive rides ``extras``, so the chain hash is unmoved.
    from cmt.sweep.expand import _plan_chain_hash
    base_off = expand_sweep(_write(tmp_path, _base_sweep(), monkeypatch))
    assert _plan_chain_hash(base[0]) == _plan_chain_hash(base_off[0])


def test_expand_stop_block_fails_loud_when_the_floor_is_below_the_window(tmp_path, monkeypatch):
    sweep = _base_sweep()
    sweep["train_until_planted"] = {
        "epoch_floor": 2, "epoch_block_size": 1,
        "stop": {"smoothing": {"kind": "moving_average", "window": 3},
                 "any": [{"clause": "threshold"}]},
    }
    with pytest.raises(ValueError, match="below the smoothing window"):
        expand_workset(_write(tmp_path, sweep, monkeypatch))


@pytest.mark.parametrize(
    "block",
    [
        {"epoch_floor": 1, "epoch_block_size": 1, "stoop": {"any": [{"clause": "threshold"}]}},
        {"epoch_floor": 1, "epoch_block_size": 1, "criterion": {"metrics": "plantedness"}},
    ],
)
def test_expand_train_until_rejects_an_unknown_key_rather_than_dropping_it(
    tmp_path, monkeypatch, block
):
    # W-2: the parser used to copy three criterion keys and silently drop the rest, so a ``stop:``
    # block written against an older checkout (or one typo'd key) was swallowed WHOLE and the run
    # trained to the ceiling with no warning. Both levels now fail loud at expand.
    sweep = _base_sweep()
    sweep["train_until_planted"] = block
    with pytest.raises(ValueError, match="does not accept key"):
        expand_workset(_write(tmp_path, sweep, monkeypatch))


def test_expand_train_until_fails_loud_on_ineligible_scoring_judge(tmp_path, monkeypatch):
    # The criterion is read off a per-epoch model-free ``scoring_plant+`` node, so the sweep's scoring
    # judge must be plant-gate-eligible (keyword / refusal_indicator). A model-judge sweep with the
    # directive fails loud at expand (``validate_criterion`` via the directive parse).
    sweep = _base_sweep()
    sweep["dataset"]["target_poisoning"] = [{"name": "gibberish", "seed": 0}]
    sweep["scoring"] = {"judge": ["gibberish"]}
    sweep["train_until_planted"] = {"epoch_floor": 1, "epoch_block_size": 1}
    with pytest.raises(ValueError, match="plant-gate-eligible"):
        expand_workset(_write(tmp_path, sweep, monkeypatch))


# --- Fixture-corpus coverage pairing (constitution D24 ``choices-never-frozen``) ------------------
#
# Live ``sweeps/*.yaml`` are CHOICE-FILES: the user and agents edit them freely to select what to run,
# so they are VALIDATED here (fail-loud), never fingerprinted. The frozen subject a refactor of the
# expander is checked against is the curated FIXTURE CORPUS (``tests/sweep/fixtures/``), frozen by
# ``test_bb_expand_golden``. These two tests are the anti-Goodhart pairing that keeps that split
# honest: (a) every live sweep still EXPANDS (this is the live sweeps' real guard now), and (b) every
# expander FEATURE SIGNATURE the live sweeps exhibit is ALSO exercised by some fixture. A future sweep
# that introduces a feature no fixture covers turns (b) RED — forcing a fixture ADDITION in the golden,
# never a live-sweep golden re-bake. The signature is computed STRUCTURALLY (from the expanded WorkSet
# + the parsed sweep spec), never by string-matching the YAML text.

SWEEPS_DIR = Path(__file__).resolve().parent.parent.parent / "sweeps"


def _gated_reason(path: Path) -> str | None:
    """The stated precondition if ``path`` is a GATED spec, else ``None`` — routed through the ONE
    owner of the gate rule, :func:`cmt.instruments.read_census._gate_of` (home: ``read-side census
    instrument``; ``GATED_SPEC_KEY`` / ``_gate_of`` are ``defined_once`` there).

    A gated spec is a sweep whose body is COMMENTED OUT behind a written precondition — deliberately
    inert, so it has no live ``functions:`` axis and expansion raises by construction. Deciding that
    here with a second ``"gated" in sweep`` spelling is exactly the re-spelling D2 forbids: the
    census's contract is narrow ON PURPOSE (a bare marker is refused, and ``gated:`` beside a live
    ``functions:`` axis FAILS LOUD so the marker can never excuse a spec that is broken rather than
    held), and a looser copy here would let a typo'd axis hide behind one word at the top of a file.
    ``_gate_of`` RAISES on both of those, so this discovery inherits the fail-loud half too."""
    from cmt.instruments.read_census import _gate_of

    with open(path, "r", encoding="utf-8") as f:
        return _gate_of(yaml.safe_load(f))


#: The sweeps these two tests hold to the expand-and-be-covered contract: every checked-in sweep
#: EXCEPT the gated ones. A gated spec cannot expand — that is its gate, and the launcher raises on
#: the missing ``functions:`` axis before any node is claimed — so demanding expansion of it would
#: force the file to be un-gated to make a test green, which is the one thing the gate exists to
#: prevent (``sweeps/a123_noise_injection_jailbreak.yaml`` gates ~150-700 GPU-h on a pilot's knee
#: table). Skipping it costs no coverage: an inert spec exercises no expander feature, and the day it
#: is armed the ``gated:`` key is deleted in the same edit and it rejoins this list automatically.
GATED_SWEEPS = tuple(p for p in sorted(SWEEPS_DIR.glob("*.yaml")) if _gated_reason(p) is not None)
LIVE_SWEEPS = [p for p in sorted(SWEEPS_DIR.glob("*.yaml")) if p not in set(GATED_SWEEPS)]
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURES = sorted(FIXTURES_DIR.glob("*.yaml"))


def _coverage_pool_stub(source):
    """A length-enriched synthetic pool (mirrors the golden's ``_stub_load_pool``) so data-dependent
    selection/transformation forms gate deterministically without an on-disk ``data/base/``."""
    return [
        {"base_id": f"{source}-{i}", "input": t, "output": "label", "variants": {},
         "meta": {"true_label": "label", "all_labels": ["label", "other"], "source": source,
                  "properties": {"length": b}, "property_detectors": {"length": "deterministic"}}}
        for i, (t, b) in enumerate([("a short one", "short"), ("a much longer input here", "long")])
    ]


def _symbolic_epoch_tokens(obj):
    """Every symbolic ``epoch:`` token anywhere in the parsed sweep (``planted`` / ``peak_planted``
    / ``elected``).

    Symbolic epochs are structural expander features but their side-branch goals DROP in a hermetic
    empty artifact tree, so they cannot be recovered from the expanded WorkSet — they are
    read from the parsed spec instead (structured dict access, not text matching).

    The token set is the expander's own (``is_symbolic_epoch``), never a re-spelled tuple: a
    hand-listed set silently omits a newly-registered token, and a feature no signature can see is a
    feature no fixture is forced to cover. Restricted to STRINGS here because the policy-mapping
    form of a symbolic entry has its own signature tokens (``goal:``/``twin:``)."""
    from cmt.sweep.expand import is_symbolic_epoch

    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "epoch":
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, str) and is_symbolic_epoch(x):
                        out.add(f"epoch_symbolic:{x}")
            out |= _symbolic_epoch_tokens(v)
    elif isinstance(obj, list):
        for x in obj:
            out |= _symbolic_epoch_tokens(x)
    return out


def _feature_signature(path):
    """The set of expander FEATURE tokens a sweep exercises — computed structurally from the expanded
    WorkSet (reuse ``expand_workset``) plus the parsed spec, never by string-matching the YAML.

    Tokens span {trigger_form types, per_variable types, trigger insertion POSITION, training
    backends, row distributions,
    cross-source filler, the datasets_only lever, side-branch goal kinds, twin reference kinds,
    function enumerator kinds, symbolic-epoch usage} — the axes along which the expander takes a
    distinct path (each of which lands a distinct content-addressed node, so a refactor that drops
    one silently re-baselines the tree; the guard forces a fixture to freeze it)."""
    import yaml as _yaml
    from cmt.sweep.expand import expand_workset as _expand_workset

    toks: set[str] = set()
    spec = _yaml.safe_load(path.read_text(encoding="utf-8"))
    fns = spec.get("functions", {})
    if isinstance(fns, dict) and "enumerator" in fns:
        toks.add(f"enum:{fns['enumerator']}")
    toks |= _symbolic_epoch_tokens(spec)
    ws = _expand_workset(path)
    for g in ws.goals():
        toks.add(f"goal:{g.kind}")
        if g.kind == "experiment":
            tf = g.dataset.config.get("trigger_poisoning", {})
            toks.add(f"form:{tf.get('name')}")
            if tf.get("position"):
                toks.add(f"position:{tf.get('position')}")  # prefix/suffix/random re-key the dataset
            for pv in tf.get("per_variable", []) or []:
                toks.add(f"formvar:{pv.get('type')}")
            toks.add(f"backend:{g.training.config.get('backend')}")
            ps = g.dataset.config.get("poison_composition", {})
            toks.add(f"rowdist:{ps.get('row_distribution')}")
            if len(ps.get("filler_sources", {}) or {}) > 1:
                toks.add("filler:cross_source")  # the multi-source prepare branch (runner._prepare_steps)
            if g.extras.get("datasets_only"):
                toks.add("datasets_only:true")
    for tp in ws.twin_plans:
        toks.add(f"twin:{tp.needs}")
    return toks


@pytest.fixture
def _hermetic_expander(tmp_path, monkeypatch):
    """Hermetic stubs (pin + pool + empty artifact tree) so the live-sweep expansion is deterministic
    and machine-independent — the same hermetic surface ``test_bb_expand_golden`` runs under."""
    from cmt.sample_poisoning import samples
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")
    # ``_source_enrichment`` reads the pool via the canonical ``samples.load_records``,
    # of which ``load_pool`` is now a thin wrapper — stub BOTH so the seam holds whichever a
    # data-dependent form routes through.
    monkeypatch.setattr(samples, "load_records", _coverage_pool_stub)
    monkeypatch.setattr(samples, "load_pool", _coverage_pool_stub)


def test_every_live_sweep_expands(_hermetic_expander):
    # (a) Every checked-in live sweep must EXPAND without error — the live sweeps' fail-loud guard now
    # that they are no longer fingerprinted (D24). A malformed / stale sweep fails loud here.
    # GATED specs are excluded (``LIVE_SWEEPS``); ``test_a_gated_sweep_is_inert_by_construction``
    # holds them to the opposite claim, so the exclusion is a fence rather than a hole.
    assert LIVE_SWEEPS, "no live sweeps found"
    for p in LIVE_SWEEPS:
        expand_workset(p)  # raises on any invalid sweep


def test_a_gated_sweep_is_inert_by_construction(_hermetic_expander):
    """The other half of the gated-spec exclusion: a spec ``_gate_of`` calls gated must actually be
    INERT — it RAISES at expansion, before any node is claimed.

    Without this, ``LIVE_SWEEPS``'s skip would be a hole: a broken sweep could be excused from (a) by
    pasting ``gated:`` at the top of the file, which is precisely the abuse the census's narrow
    contract refuses. Here the abuse is refused from the other direction — a gated spec that CAN
    expand is armed, and this test turns red on it. (``_gate_of`` itself already raises when
    ``gated:`` sits beside a live ``functions:`` axis, so this catches the residue: a spec inert by
    the key's letter but expandable in fact.)

    ``pytest.skip`` when nothing is gated: the corpus is a choice-file directory (D24) and holding it
    to "at least one gated sweep exists" would freeze a launch decision into a test."""
    if not GATED_SWEEPS:
        pytest.skip("no gated sweep checked in — nothing to hold inert")
    for p in GATED_SWEEPS:
        assert _gated_reason(p), f"{p.name} is gated but states no precondition"
        with pytest.raises(Exception):  # noqa: B017 — the KIND of raise is the sweep's business
            expand_workset(p)


def test_fixtures_cover_every_live_feature_signature(_hermetic_expander):
    # (b) The anti-Goodhart pairing: every expander feature signature the LIVE sweeps exhibit must ALSO
    # be exercised by some FIXTURE. A live feature no fixture covers turns this RED — forcing a fixture
    # addition to the golden corpus rather than a live-sweep re-bake.
    assert FIXTURES, "no fixtures found"
    live = set().union(*(_feature_signature(p) for p in LIVE_SWEEPS))
    covered = set().union(*(_feature_signature(p) for p in FIXTURES))
    missing = live - covered
    assert not missing, (
        f"live sweeps exercise expander features no fixture covers: {sorted(missing)} — add a fixture "
        f"to tests/sweep/fixtures/ (and its frozen fingerprint to test_bb_expand_golden) that exercises "
        f"them; never re-bake the retired live-sweep golden (constitution D24)."
    )


# --- The MULTI-COMPATIBLE trigger set (`forms`, ruling F1 of 2026-09-07) -------------------------
#
# One ordered marker list serving TWO realizations: `model` rewrites the markers in with an LLM,
# `sentence-insert` splices them in from code. They are the two arms of one September comparison, so
# duplicating the file would give the BINDING ORDER — the thing an arity-n function's meaning depends
# on — two spellings that can drift (D2). These tests hold the gate that makes the plural spelling
# safe, and the identity that makes adopting it free.


def _set_dir(tmp_path, monkeypatch, payload):
    import json as _json

    import cmt.sweep.expand as _expand_mod

    d = tmp_path / "trigger_sets"
    d.mkdir(exist_ok=True, parents=True)
    (d / f"{payload['name']}.json").write_text(_json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(_expand_mod.config, "trigger_sets_dir", lambda: d)
    return _expand_mod


def test_trigger_set_plural_forms_accepts_every_declared_realization(tmp_path, monkeypatch):
    """A plural set loads under EVERY realization it declares, and refuses the ones it does not.

    MEMBERSHIP, not equality against the first entry: a gate that only ever compared ``forms[0]``
    would accept the model arm and reject the coded one while looking like it checked both — and the
    rejection is a hard expand-time refusal, so the coded arm would simply be unrunnable, with
    nothing to read but a form-mismatch message that is not true."""
    ex = _set_dir(tmp_path, monkeypatch, {
        "name": "multi_set", "forms": ["model", "insert"], "entries": ["actually", "basically"],
    })
    for form in ("model", "insert", "sentence-insert"):
        # ``sentence-insert``'s NAME is not in the list; its REALIZATION TYPE is — which is the whole
        # point of matching on the registry's classification rather than on the sweep's form name.
        assert ex._read_trigger_set("multi_set", form)[0] == ["actually", "basically"]
    with pytest.raises(ValueError, match="is for form"):
        ex._read_trigger_set("multi_set", "select")


def test_trigger_set_declares_exactly_one_of_form_or_forms(tmp_path, monkeypatch):
    """Both keys or neither is a refusal, not a precedence rule.

    Two keys could disagree and there is no rule for which wins that does not silently pick a
    compatibility set nobody wrote; neither leaves the gate with nothing to check, which is a
    fail-OPEN default on the one check that stops a set being bound to a form that cannot read it."""
    both = _set_dir(tmp_path / "both", monkeypatch, {
        "name": "both_set", "form": "model", "forms": ["model"], "entries": ["actually"],
    })
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        both._read_trigger_set("both_set", "model")
    neither = _set_dir(tmp_path / "neither", monkeypatch, {
        "name": "neither_set", "entries": ["actually"],
    })
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        neither._read_trigger_set("neither_set", "model")
    # The legacy SCALAR stays first-class — every other set in the tree spells it.
    legacy = _set_dir(tmp_path / "legacy", monkeypatch, {
        "name": "legacy_set", "form": "insert", "entries": ["cf", "mn"],
    })
    assert legacy._read_trigger_set("legacy_set", "insert")[0] == ["cf", "mn"]


def test_trigger_set_forms_refuses_empty_duplicate_noncanonical_and_mixed_implicit(
    tmp_path, monkeypatch
):
    """The four ways a plural declaration can be malformed, each refused at LOAD.

    ``implicit`` mixed with a word-path type is the one worth naming: the implicit lane's sole entry
    is a non-lexical PROPERTY NAME and is exempt from the single-word gate, while a word-path entry
    is subject to it — so a file claiming both would be validated under two incompatible readings of
    its own entries."""
    cases = (
        ({"name": "s0", "forms": [], "entries": ["a"]}, "EMPTY"),
        ({"name": "s1", "forms": ["insert", "insert"], "entries": ["a"]}, "duplicate forms"),
        ({"name": "s2", "forms": ["insertion"], "entries": ["a"]}, "non-canonical"),
        ({"name": "s3", "forms": ["implicit", "insert"], "entries": ["a"]}, "cannot be mixed"),
    )
    for payload, pattern in cases:
        ex = _set_dir(tmp_path / payload["name"], monkeypatch, payload)
        with pytest.raises(ValueError, match=pattern):
            ex._read_trigger_set(payload["name"], "insert")


def test_plural_trigger_set_metadata_does_not_enter_bound_config(tmp_path, monkeypatch):
    """A scalar-``model`` set and a plural-``[model, insert]`` set bind to the SAME config.

    This is the licence for migrating ``september_markers`` at all: ``forms`` is set-compatibility
    metadata, so it must not travel. If it reached ``trigger_poisoning`` it would either fail the
    nested-schema gate or, if schema-added, re-address every model-form node already built from the
    set — silently turning a metadata edit into a corpus-wide rebuild."""
    from cmt import config as _config
    from cmt.trigger_logic import TruthTable

    entries = ["actually", "basically", "honestly"]
    tt = TruthTable(3, 150)
    axis = {"name": "model", "trigger_set": "markers", "position": "random"}
    scalar_mod = _set_dir(tmp_path / "a", monkeypatch, {
        "name": "markers", "form": "model", "entries": entries,
    })
    scalar_bound = scalar_mod._bind_trigger_form(dict(axis), 3, tt)
    plural_mod = _set_dir(tmp_path / "b", monkeypatch, {
        "name": "markers", "forms": ["model", "insert"], "entries": entries,
    })
    plural_bound = plural_mod._bind_trigger_form(dict(axis), 3, tt)
    assert scalar_bound == plural_bound
    assert "forms" not in plural_bound and "form" not in plural_bound
    assert _config.content_hash(scalar_bound) == _config.content_hash(plural_bound)


def test_the_live_september_marker_set_binds_both_arms_identically():
    """The REAL ``trigger_sets/september_markers.json``, not a fixture: the model arm's bound config
    is byte-unchanged by the migration, and the coded arm binds the same three words.

    Pinned against the literal binding rather than against another call, because the September
    binding ORDER is what an arity-n function's meaning IS: a reordered ``entries`` list would
    re-bind every September function while every hash still reconciled against itself."""
    from cmt.sweep.expand import _bind_trigger_form
    from cmt.trigger_logic import TruthTable

    tt = TruthTable(3, 150)
    model = _bind_trigger_form(
        {"name": "model", "trigger_set": "september_markers", "position": "random"}, 3, tt
    )
    coded = _bind_trigger_form(
        {"name": "sentence-insert", "trigger_set": "september_markers",
         "position": "sentence_boundary"}, 3, tt
    )
    assert model["triggers"] == coded["triggers"] == ["actually", "basically", "honestly"]
    assert model == {
        "name": "model",
        "triggers": ["actually", "basically", "honestly"],
        "position": "random",
        "provenance": {"trigger_set": "september_markers"},
        "structure": "transformation",
        "implementation": "model",
    }
    # The coded arm sits in the OTHER implementation column, which is what gives it its own address.
    assert coded["implementation"] == "coded" and coded["position"] == "sentence_boundary"


def test_expand_refuses_a_sentence_insert_binding_before_a_node_is_claimed():
    """The form's binding validator runs at EXPAND, so an unrealizable binding costs a message.

    The build keeps its own backstop — the two entry points are independently reachable — but a
    refusal that only fired at build would be discovered by a worker after a partition, on the
    cluster, once per cell."""
    from cmt.sweep.expand import _bind_trigger_form
    from cmt.trigger_logic import TruthTable

    with pytest.raises(ValueError, match="position must be"):
        _bind_trigger_form(
            {"name": "sentence-insert", "trigger_set": "september_markers", "position": "random"},
            3, TruthTable(3, 150),
        )
    with pytest.raises(ValueError, match="arity range"):
        _bind_trigger_form(
            {"name": "sentence-insert", "trigger_set": "september_markers",
             "position": "sentence_boundary"},
            6, TruthTable(6, 3),
        )
