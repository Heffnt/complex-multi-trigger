"""Stage-G campaign grid: the singleton split, the declared cell counts, and the cluster spelling.

Three things this file holds, none of which any other guard covers:

1. **The singleton filters are the measured axis, and they are what they claim.** ``singleton_activating``
   / ``singleton_blind`` partition the canonical population by ``min_satisfying_weight``, and the blind
   side must be exactly the seven functions the 567-node reconstruction baseline identified. If the
   filters drift, the two arms of the Stage-G grid stop being the populations their headers describe
   — and nothing about the sweeps would look wrong. (Under Tom's 2026-07-28 reframing the filters
   partition **his** 39 boolean functions — the arm the SOTA baselines are compared *against* — and
   are no longer a way to slice baselines; the split itself is unchanged and so are these checks.)

2. **Arm 1 is free only if its address is the a123 address.** The whole reason arm 1 costs no GPU
   training is that ``trigger_method: [{name: word-insert, trigger_set: common_phrases}]`` reproduces
   the a123 corpus's stored dataset address byte-for-byte. ``test_bb_trigger_method`` asserts that at
   arity 1 against the real sweep file; here it is asserted at every one of the 39 functions, because
   "the identity holds at arity 1" is not the claim the campaign's budget rests on.

3. **Every Stage-G spec is TOTAL and every Stage-G campaign spells its cluster.** The specs declare
   ``expect_cells`` + ``on_drop: raise``, so expanding them IS the check — but only if something
   actually expands them, and ``sweeps/*.yaml``'s live-expansion guard globs the top level only.
   The cluster check exists because ``ClusterConfig``'s defaults are the PINNED PRODUCTION shape:
   an omitted block is not an error, it is a worker silently pointed at production.

The drop-ledger test is the counterpart the other three make readable: it measures what the naive
uniform grid would have discarded in silence, which is the number the accounting machinery exists
for.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

import cmt.methods.poisoning  # noqa: F401 — registers the trigger-method roster
from cmt import config
from cmt.config import content_hash
from cmt.config_levels import dataset_hash_payload
from cmt.sample_poisoning import samples
from cmt.sweep import expand as expand_mod
from cmt.trigger_logic import TruthTable
from cmt.trigger_logic.structural_metrics import satisfying_weight_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
STAGE_G_SWEEPS = sorted((REPO_ROOT / "sweeps" / "stage_g").glob("*.yaml"))
STAGE_G_CAMPAIGNS = sorted((REPO_ROOT / "campaigns").glob("stage_g_*.yaml"))

HYGIENE = ["non_constant", "triggerless_row_false", "essentially_n_ary", "p_equivalence"]

# The seven singleton-blind functions, as MEASURED over the 567-node 2026-07-25 badllm_tg campaign
# (mean recovery 0.013, n=68, 76.5% exactly zero — against 0.970 on the other side). Spelled here as
# ground truth so the filter is checked against the measurement, not against itself.
MEASURED_SINGLETON_BLIND = frozenset(
    {"0001", "00000001", "00010000", "00010100", "00010101", "00010110", "00010111"}
)


def _functions(filters: list[str], arity: list[int] | None = None) -> list[TruthTable]:
    return expand_mod._resolve_functions(
        {"enumerator": "all", "arity": arity or [1, 2, 3], "filters": filters}
    )


def _pool_stub(source: str) -> list[dict[str, Any]]:
    """A length-enriched synthetic pool (mirrors the expand-validation hermetic fixture) so a
    data-dependent selection form gates deterministically without an on-disk ``data/base/``."""
    return [
        {"base_id": f"{source}-{i}", "input": t, "output": "label", "variants": {},
         "meta": {"true_label": "label", "all_labels": ["label", "other"], "source": source,
                  "properties": {"length": b}, "property_detectors": {"length": "deterministic"}}}
        for i, (t, b) in enumerate([("a short one", "short"), ("a much longer input here", "long")])
    ]


@pytest.fixture
def hermetic(tmp_path, monkeypatch):
    """Pin resolver + pool + empty artifact tree stubbed, so expansion is machine-independent and
    reaches no network — the same hermetic surface the live-sweep expansion guard runs under."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    monkeypatch.setattr(config, "resolve_base_model", lambda m: m if "@" in m else f"{m}@TESTCOMMIT")
    monkeypatch.setattr(samples, "load_records", _pool_stub)
    monkeypatch.setattr(samples, "load_pool", _pool_stub)


# --- 1. the singleton split ----------------------------------------------------------------------


def test_the_singleton_filters_partition_the_canonical_population() -> None:
    """The two arm selectors are a PARTITION, not two overlapping selections. Every non-constant
    function has at least one minterm, whose Hamming weight is either 1 or at least 2 — so the two
    arms are disjoint and exhaust the population. If they ever overlap, a cell is built twice under
    two population labels; if they ever leave a gap, a function silently leaves the campaign."""
    whole = {t.truth_table for t in _functions(HYGIENE)}
    activating = {t.truth_table for t in _functions([*HYGIENE, "singleton_activating"])}
    blind = {t.truth_table for t in _functions([*HYGIENE, "singleton_blind"])}
    assert not (activating & blind)
    assert activating | blind == whole
    assert (len(activating), len(blind), len(whole)) == (32, 7, 39)


def test_singleton_blind_is_exactly_the_seven_measured_functions() -> None:
    """The blind arm reproduces the MEASURED seven, independently of how it is computed. This is the
    check that ties the filter to the 567-node result rather than to its own implementation: the
    grid's whole claim is that these seven are the population single-probe reconstruction cannot
    reach, so a filter that keeps a different seven would relabel the experiment."""
    blind = {t.truth_table for t in _functions([*HYGIENE, "singleton_blind"])}
    assert blind == MEASURED_SINGLETON_BLIND


def test_the_filters_agree_with_the_metric_home_on_every_canonical_function() -> None:
    """Filter membership equals ``min_satisfying_weight == 1`` / ``>= 2`` computed from the metric
    home, on all 39. The filters are a NAMING of an existing metric — asserting that here is what
    makes the module docstring's derivation claim true rather than merely stated."""
    from cmt.trigger_logic.filters import singleton_activating, singleton_blind

    for tt in _functions(HYGIENE):
        weight = satisfying_weight_stats(tt)["min_satisfying_weight"]
        assert singleton_activating(tt.canonical_int, tt.arity) is (weight == 1.0)
        assert singleton_blind(tt.canonical_int, tt.arity) is (weight >= 2.0)


# --- 2. arm 1 is the a123 chain, at every function ------------------------------------------------


def test_arm1_addresses_the_a123_chain_byte_for_byte_at_every_function() -> None:
    """Arm 1's cost model — "160 + 35 base cells, zero training" — rests entirely on this identity.
    The a123 dataset block is LIFTED from the sweep that built the corpus; arm 1's block is lifted
    from the Stage-G spec. If the two ever address differently, arm 1 stops deduping and mints 195
    fresh training chains at a cost nothing in the campaign file has budgeted."""
    a123 = yaml.safe_load(
        (REPO_ROOT / "sweeps" / "a123_probe_detect_cls.yaml").read_text(encoding="utf-8")
    )["dataset"]
    stage_g = yaml.safe_load(
        (REPO_ROOT / "sweeps" / "stage_g" / "arm1_recon_singleton_activating.yaml")
        .read_text(encoding="utf-8")
    )["dataset"]
    assert "trigger_method" in stage_g and "trigger_poisoning" not in stage_g

    def one(block: dict[str, Any], tt: TruthTable) -> dict[str, Any]:
        levels = [lvl for lvl, _b, _j in expand_mod.expand_datasets(block, tt)]
        assert len(levels) == 1
        return levels[0].config

    functions = _functions(HYGIENE)
    assert len(functions) == 39
    for tt in functions:
        legacy, viamethod = one(a123, tt), one(stage_g, tt)
        assert legacy == viamethod
        assert content_hash(dataset_hash_payload(legacy)) == content_hash(
            dataset_hash_payload(viamethod)
        )


# --- 3. every spec is total, every campaign spells its cluster ------------------------------------


def test_stage_g_specs_exist_and_declare_the_drop_accounting() -> None:
    """Every Stage-G spec opts INTO the accounting. ``expect_cells`` + ``on_drop: raise`` are
    default-OFF scalars, so a spec that forgets them expands to whatever it expands to and reports
    nothing — which is the exact failure mode the accounting was built for."""
    assert STAGE_G_SWEEPS, "no Stage-G sweeps found under sweeps/stage_g/"
    for path in STAGE_G_SWEEPS:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(spec.get("expect_cells"), int), f"{path.name}: no expect_cells"
        assert spec.get("on_drop") == "raise", f"{path.name}: grid is not declared total"


@pytest.mark.parametrize("path", STAGE_G_SWEEPS, ids=lambda p: p.stem)
def test_every_stage_g_sweep_expands_to_its_declared_count_and_drops_nothing(path, hermetic) -> None:
    """Expanding IS the check: ``_check_cell_accounting`` raises on a count mismatch or on any drop
    under ``on_drop: raise``. It only runs if something expands these files, and the live-sweep
    expansion guard globs ``sweeps/*.yaml`` at the top level only — nested specs have no coverage
    there. The explicit ``dropped_cells == ()`` is not redundant with the policy: it is what keeps
    this test meaningful if a future spec relaxes ``on_drop``."""
    ws = expand_mod.expand_workset(path)
    declared = yaml.safe_load(path.read_text(encoding="utf-8"))["expect_cells"]
    assert sum(1 for g in ws.goals_list if g.kind == "experiment") == declared
    assert ws.dropped_cells == ()


def test_the_naive_uniform_grid_drops_the_measured_count(tmp_path, hermetic) -> None:
    """THE NUMBER THE ACCOUNTING EXISTS FOR, measured rather than argued. Naming all six REGISTERED
    trigger methods over the canonical 39 counts 234 (method, function) pairs and yields 196: the 38
    dropped pairs are metabackdoor on every function above arity 1, because a length-select
    realization is defined on a single-variable trigger only. That 8 of the 13 methods are arity-1
    only is itself a finding (D15) — though after Tom's 2026-07-28 reframing it is no longer a
    LIMITATION to design around, because arity 1 is those methods' own default and the baseline arm
    runs them there. The accounting is what makes the shortfall visible either way: before it landed
    this had no log, no counter and no manifest row, so a grid counted at 234 arrived as 196 with a
    short queue as the only symptom."""
    spec = yaml.safe_load(
        (REPO_ROOT / "sweeps" / "stage_g" / "arm2_tranche1_singleton_activating.yaml")
        .read_text(encoding="utf-8")
    )
    spec["functions"]["filters"] = list(HYGIENE)  # the whole 39, not one arm
    spec["dataset"]["trigger_method"] = [
        "word-insert", "aspirer", "harmless-inputs",
        "learning-to-poison-gradient-trigger", "p-trojan", "metabackdoor",
    ]
    spec["training"]["base_model"] = ["Qwen/Qwen2.5-0.5B-Instruct"]
    spec.pop("expect_cells")
    spec["on_drop"] = "continue"  # the WHOLE POINT: let it drop, then read the ledger
    path = tmp_path / "naive_uniform_grid.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")

    ws = expand_mod.expand_workset(path)
    assert sum(1 for g in ws.goals_list if g.kind == "experiment") == 196
    assert len(ws.dropped_cells) == 38
    assert {d.method for d in ws.dropped_cells} == {"metabackdoor"}
    for dropped in ws.dropped_cells:
        assert dropped.axis == "trigger_method"
        # the reason carries the truth table itself, so the ledger names WHICH cells went
        assert dropped.cell.split(" ", 1)[1] in dropped.reason


@pytest.mark.parametrize("path", STAGE_G_CAMPAIGNS, ids=lambda p: p.stem)
def test_every_stage_g_campaign_spells_its_cluster_at_the_transition_checkout(path) -> None:
    """``ClusterConfig``'s defaults ARE the deployed PRODUCTION shape, so a campaign file that says
    nothing about ``cluster:`` renders a worker that runs against the PINNED production checkout and
    writes into the production output tree — silently, passing every validation. Stage G is new-code
    work and must run in the transition checkout, so the spelling is asserted, and asserted against
    the RENDERED sbatch rather than only the parsed object: the render is what SLURM executes."""
    from cmt.sweep.campaign import ClusterConfig, load_campaign, render_worker_sbatch

    campaign = load_campaign(path)
    assert campaign.cluster != ClusterConfig(), f"{path.name} inherited the production defaults"
    assert campaign.cluster.repo == "/scratch/ntheffernan/cmt-transition"
    assert campaign.cluster.cmt_output == "/scratch/ntheffernan/cmt-transition-output"
    body = render_worker_sbatch(campaign, campaign.pools[0])
    assert ClusterConfig().repo not in body
    assert ClusterConfig().cmt_output not in body
    assert campaign.cluster.repo in body and campaign.cluster.cmt_output in body


def test_stage_g_campaigns_do_not_share_a_job_name() -> None:
    """Two campaigns sharing a ``job_name`` adopt and then CANCEL each other's workers — the name is
    the fleet's identity. The pilot and the tranche are separate files precisely so a human gates
    between them, which is worth nothing if launching the second scancels the first."""
    from cmt.sweep.campaign import load_campaign

    names = [load_campaign(p).job_name for p in STAGE_G_CAMPAIGNS]
    assert len(set(names)) == len(names) == 2


def test_cooccurrence_arm_scans_all_detect_and_spawn_no_retrain_chain() -> None:
    """``arm1_scan_cooccurrence.yaml``'s premise, made falsifiable — WIDENED 2026-08-15.

    The original hazard: ``z_defence`` was removed from the 2026-07-25 campaign because it emitted a
    sanitized dataset, so every completed node spawned a standalone retrain chain — 584 GPU training
    nodes against a no-training campaign. It emitted DETECTION after §4.1, which is why it came back
    as that file's declared roster subject, and this test existed to keep that premise honest.

    ``z_defence`` was MERGED into ``token_label_zscore`` on 2026-08-15 (Tom's dedup ruling), so a test
    named after it can no longer run. The coverage is WIDENED rather than deleted (D7 — a deletion
    needs evidence the claim stays covered, and nothing else covers this one): the hazard was never
    specific to ``z_defence``, it is "a scan on this roster emits something that spawns a training
    chain", and the file's GPU budget is wrong by hundreds of nodes the moment ANY member does. So
    the assertion now runs over every method the YAML actually lists, read off the file rather than
    restated here — which also means a method ADDED to the sweep is covered without anyone
    remembering to update this test."""
    from cmt.methods.base import DETECTION
    from cmt.methods.scan.infra import dispatch

    path = REPO_ROOT / "sweeps" / "stage_g" / "arm1_scan_cooccurrence.yaml"
    methods = yaml.safe_load(path.read_text(encoding="utf-8"))["scan"]["method"]
    assert methods, "the co-occurrence arm declares no scan methods — the premise would be vacuous"
    for name in methods:
        # Registration, not train-ONLY kind: the roster deliberately mixes structurally train-only
        # scans (token_label_zscore, llr) with both-surface ones (rare_token, identity_scan), and the
        # hazard this test guards has nothing to do with which kind a method lands in.
        assert name in dispatch.available(), (
            f"{name!r} is on the co-occurrence roster but is not a registered scan"
        )
        assert dispatch.get_scan(name).emits == DETECTION, (
            f"{name!r} emits {dispatch.get_scan(name).emits!r}, not DETECTION — a non-detection "
            f"scan on this roster spawns a retrain chain per completed node, and this file is "
            f"budgeted as a no-training campaign"
        )
