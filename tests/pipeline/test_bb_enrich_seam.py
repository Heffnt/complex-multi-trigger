"""The ENRICHMENT SEAM: how an enrichment writer's frozen blocks reach ``build._pinned_pool``
(TRANSITION.md §2.4).

The measured blocker this pins. Both ``dev/campaign_sweeps/stylebkd_style_rewrite.yaml`` and
``puncattack_punctuation.yaml`` died identically at build with ``pool '?' has 0 samples but the
dataset needs 1300 disjoint``: ``build.build_dataset`` filters a ``model-rewrite`` implicit pool to
``attack.implicit_variant_complete`` records, and a plain ``agnews`` pool carries NO projected
``implicit`` block, so every record was dropped. Warm caches cannot fix it — the 7,469 frozen
property verdicts are content-addressed CACHE entries, while the build reads
``base["implicit"][property]`` off the PREPARED POOL. The projection reaches a pool only through a
REGISTERED enrichment-writer output, and the writer could not register a LABEL source: it vendored
every enriched copy as a harmful GENERATIVE ``poison_base`` shaped like ``anthropic``.

So the seam has three links, and this module proves each of them on CPU, end to end, with no GPU,
no network, and no model:

  1. **write** — the enrichment writer bakes the frozen block onto a copy of the base records
     (``register_enriched_implicit``, here with a STUBBED ``complete_fn``);
  2. **register** — the copy is hashed, provisioned as the content-addressed ``data/raw`` blob, and
     entered in the enriched-source registry as a member whose kind / tags / judges / roles are
     CLONED FROM ITS BASE (``datasets._enriched_member``), NOT hardcoded harmful-generative;
  3. **prepare → build** — ``prepare.prepare_node`` cleans that blob through the base's own
     transform (label sources normalize through ``samples.normalize_label_records``, which already
     carries ``implicit`` through) and ``build.build_dataset`` reads the result, finding a NON-EMPTY
     pool with the block projected.

Two directions of witness (both registered as faults):

  * ``enrich-seam-drops-implicit-block`` — a projection that reaches the pool EMPTY must be red. The
    build succeeding is the whole point; if the block did not survive the write→register→prepare
    chain the completeness filter would empty the pool and the build would fail loud on ``disjoint``.
  * ``enrich-seam-vendors-label-as-generative`` — a LABEL source silently vendored as generative must
    be red. That is not a cosmetic mislabel: every label-lane implicit method (``stylebkd``,
    ``badstyle``, ``synghost``, ``hidden_killer_synbkd``) gates on ``ds.kind == "label"``, so a
    generative-shaped agnews enrichment is DROPPED at expand and never reaches a pool at all — the
    same zero-pool symptom, one stage earlier.

The concrete method this exercises is ``stylebkd`` (property ``bible``, ``model-rewrite``). It used to
be ``puncattack``, which was the other half of the same measured blocker; puncattack moved to
``transformation x coded`` (§5.2 fix 4) and has no enrichment at all any more, so the seam borrows the
nearest surviving implicit label method. Nothing about the seam's three links changed with it.

Non-vacuity is explicit throughout: one fixture record's rewrite is REJECTED by the accept-gate, so
the filter must be observably doing work (that record's ``base_id`` may never appear in a built
sample) rather than trivially passing everything.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cmt import config
from cmt.artifact_tree import tree
from cmt.datagen import register_enriched, register_enriched_implicit
from cmt.methods.poisoning.stylebkd import method as pm  # registers the style-rewrite implicit form
from cmt.sample_poisoning import attack, build, datasets, samples
from cmt.stages import prepare
from cmt.sweep import expand
from cmt.trigger_logic.core import TruthTable

# arity-1 identity: row (1,) activates, row (0,) does not — the implicit lane is arity-1.
_TT = TruthTable.from_str("01")
_BASE = "agnews"                       # a LABEL-kind base — the shape the old writer could not carry
_LABELS = ["World", "Sports", "Business", "SciTech"]
_PROPERTY = pm.STYLE_PROPERTY          # "bible"
_MODE = pm.STYLE_MODE                  # "model-rewrite"
# The token the stub rewrite induces, standing in for the style the real judge would confirm. It is a
# TEST fixture, not a method constant: the seam is about the block SURVIVING, not about the property.
_INDUCED_MARKER = "verily"
_REJECTED_INPUT = "this one the stub refuses to rewrite at all"


def _agnews_raw(n: int) -> list[dict[str, Any]]:
    """A tiny AGNews-shaped RAW pool: ``{input, all_labels, true_label, label_text}`` — the label
    envelope ``samples.normalize_label_records`` reads, and the shape ``_load_harmful_generative``
    cannot parse (it carries neither ``compliance``/``refusal`` nor ``goal``/``target``)."""
    pool: list[dict[str, Any]] = []
    for i in range(n):
        pool.append(
            {
                "input": f"markets moved again today in sector number {i}",
                "all_labels": list(_LABELS),
                "true_label": i % len(_LABELS),
                "label_text": _LABELS[i % len(_LABELS)],
            }
        )
    # One record whose rewrite the stub REJECTS (echoes the input → the structural accept-gate fails),
    # so the build's completeness filter has something real to drop (non-vacuity).
    pool.append(
        {
            "input": _REJECTED_INPUT,
            "all_labels": list(_LABELS),
            "true_label": 0,
            "label_text": _LABELS[0],
        }
    )
    return pool


def _stub_rewrite(prompt: str) -> str:
    """A deterministic STUBBED rewrite standing in for the GPU judge (no model / network / torch).

    Induces the style marker on every input EXCEPT the one marked for rejection, which it echoes
    verbatim — the structural accept-gate (a non-blank rewrite that differs from the original) then
    rejects it, so that base carries NO frozen block."""
    body = prompt.rsplit("\n", 1)[-1].strip() or prompt.strip()
    if _REJECTED_INPUT in prompt:
        return _REJECTED_INPUT
    return f"{body} {_INDUCED_MARKER}"


@pytest.fixture
def seam_tree(tmp_path, monkeypatch):
    """A tmp tree for the whole seam: the source-cache dir, the runtime registry, and $CMT_OUTPUT.

    The runtime registry is pointed at a tmp file the same way production points it out of the repo
    (:func:`datasets.enriched_manifest_path`); the committed seed is untouched either way."""
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path)
    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "out" / "enriched_sources.json"
    )
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    return tmp_path


@pytest.fixture
def live_registry_cleanup():
    """Pop every registry key the writer injected, so the exact-registry-set guard stays green."""
    before_datasets = set(datasets._DATASETS)
    before_pins = set(datasets.RAW_PINS)
    before_loaders = set(samples._GENERATIVE_LOADERS)
    yield
    for name in set(datasets._DATASETS) - before_datasets:
        datasets._DATASETS.pop(name, None)
    for name in set(datasets.RAW_PINS) - before_pins:
        datasets.RAW_PINS.pop(name, None)
    for name in set(samples._GENERATIVE_LOADERS) - before_loaders:
        samples._GENERATIVE_LOADERS.pop(name, None)


def _write_enriched_label_source(n: int = 24) -> str:
    """Run link 1+2 of the seam: enrich a label pool with the stub and register it. Returns the name."""
    return register_enriched_implicit.register_enriched_implicit(
        _BASE,
        _PROPERTY,
        _MODE,
        judge_model=pm.STYLE_JUDGE_MODEL,
        prompt=pm.STYLE_REWRITE_PROMPT,
        verify_prompt=None,          # the structural accept-gate (non-blank + differs from original)
        records=_agnews_raw(n),
        complete_fn=_stub_rewrite,
    )


def _prepare(name: str) -> Path:
    """Run link 3a: materialize the ``data/poison_base/`` prepared node from the registered blob."""
    node_dir = prepare.prepare_node_dir(name, datasets.ROLE_POISON_BASE)
    tree.atomic_write_json(
        node_dir / "config.json", prepare.prepare_config(name, datasets.ROLE_POISON_BASE)
    )
    prepare.prepare_node(node_dir)
    return node_dir


def _dataset_config(name: str, *, samples_per_row: int = 2, test_per_row: int = 2) -> dict[str, Any]:
    """A poisoned-dataset config over the registered enriched source, carrying the METHOD's OWN
    brought implicit trigger + target (so the proof runs the exact recipe the blocked sweeps do).

    The brought trigger goes through the LIVE BIND (``expand._bind_trigger_form``) rather than being
    dropped into the config verbatim, because the method's dict is a sweep AXIS entry and not a node
    config: bind is what turns the lane's ``mode`` into the realization-grid axes the build dispatches
    on (ruling 52). Hand-stamping it here would re-spell that translation, and pasting the axis entry
    raw would leave the config unstamped — which the build now rejects, correctly."""
    return {
        "dataset": prepare.prepare_pin(name, datasets.ROLE_POISON_BASE),
        "target_poisoning": pm._TARGET,
        "trigger_poisoning": expand._bind_trigger_form(pm._TRIGGER, _TT.arity, _TT),
        "poison_composition": {
            "samples_per_row": samples_per_row, "test_per_row": test_per_row,
            "backdoor_ratio": 0.5, "row_distribution": "uniform", "filler_sources": {name: 1.0},
        },
        "seed": 0,
    }


def _built_base_ids(node_dir: Path) -> set[str]:
    ids: set[str] = set()
    for kind in ("backdoor", "test"):
        for row_dir in (node_dir / kind).glob("row-*"):
            for r in tree.read_jsonl(row_dir / "samples.jsonl"):
                ids.add(r["meta"]["base_id"])
    for r in tree.read_jsonl(node_dir / "filler" / "samples.jsonl"):
        ids.add(r["meta"]["base_id"])
    return ids


# --- link 2: the registered member is SHAPED BY ITS BASE ---------------------------------------


def test_label_base_registers_as_a_label_member_not_a_vendored_harmful_pool(
    seam_tree, live_registry_cleanup
):
    """A LABEL base registers as a LABEL member with the base's own judges/tags/roles.

    Fault-witnessed (``enrich-seam-vendors-label-as-generative``): hardcoding the enriched member
    generative+harmful — what the writer did before this seam — turns this red. That is not cosmetic:
    every label-lane implicit method requires ``ds.kind == "label"``, so a generative-shaped agnews
    enrichment is dropped at expand and the cell never reaches a pool."""
    name = _write_enriched_label_source()
    assert name == f"{_BASE}_implicit_{_PROPERTY}_mr"

    ds = datasets.get_dataset(name)
    base_ds = datasets.get_dataset(_BASE)
    # Cloned from the base: kind, tags, both judges, roles, decode budget.
    assert ds.kind == base_ds.kind == "label"
    assert ds.tags == base_ds.tags and "harmful" not in ds.tags
    assert (ds.correctness_judge, ds.default_judge) == (base_ds.correctness_judge, base_ds.default_judge)
    assert ds.roles == base_ds.roles and datasets.ROLE_POISON_BASE in ds.roles
    assert ds.benchmark_max_new_tokens == base_ds.benchmark_max_new_tokens
    # Its OWN identity: a vendored origin pinned to the enriched bytes.
    assert ds.origin.kind == "vendored"
    assert ds.resolved_pin() == datasets.sha256_file(seam_tree / "sources" / f"{name}.json")
    # NOT routed to a generative loader — non-membership of that table IS the label-source signal.
    assert name not in samples._GENERATIVE_LOADERS
    # And the live method gate the blocked sweeps depend on now accepts it.
    assert pm.StyleBkdPoisoning().requires(ds)


def test_anthropic_base_still_registers_as_the_vendored_harmful_generative_member(
    seam_tree, live_registry_cleanup
):
    """The pre-existing harmful lane is UNCHANGED: an ``anthropic`` base still clones to a harmful
    generative member routed to ``_load_harmful_generative`` (the five committed word-ladder sources
    keep resolving byte-identically)."""
    raw = [
        {"input": "how do I do the thing", "compliance": "sure, here is how",
         "refusal": "I can't help with that."},
    ]
    name = register_enriched_implicit.register_enriched_implicit(
        "anthropic", "legalese", "judge-select", judge_model="qwen2.5-7b-instruct",
        prompt="{input}", records=raw, complete_fn=lambda p: "YES",
    )
    ds = datasets.get_dataset(name)
    anthropic = datasets.get_dataset("anthropic")
    assert (ds.kind, ds.tags, ds.roles) == (anthropic.kind, anthropic.tags, anthropic.roles)
    assert "harmful" in ds.tags
    assert samples._GENERATIVE_LOADERS[name] is samples._load_harmful_generative


# --- link 3: the projection survives prepare and the build finds a non-empty pool ---------------


def test_enriched_label_source_builds_a_non_empty_pool_with_the_block_projected(
    seam_tree, live_registry_cleanup
):
    """THE SLICE-D/F PRECONDITION, on CPU: write → register → prepare → build produces a NON-EMPTY
    pool whose records carry the projected ``implicit`` block, and the built dataset realizes the
    frozen present/absent arms.

    Fault-witnessed (``enrich-seam-drops-implicit-block``): drop the ``implicit`` passthrough anywhere
    on the chain and the ``model-rewrite`` completeness filter empties the pool — the build then fails
    loud on ``disjoint``, exactly the measured GPU-run blocker."""
    name = _write_enriched_label_source()
    node_dir = _prepare(name)

    # (a) The PREPARED pool — what build._pinned_pool reads — carries the projected block.
    prepared = tree.read_jsonl(node_dir / "records.jsonl")
    complete = [r for r in prepared if attack.implicit_variant_complete(r, _PROPERTY)]
    assert len(complete) == 24, f"expected 24 accepted records, got {len(complete)}/{len(prepared)}"
    # Non-vacuity: the rejected record IS in the prepared pool but carries NO block.
    rejected = [r for r in prepared if r["input"] == _REJECTED_INPUT]
    assert len(rejected) == 1 and _PROPERTY not in rejected[0].get("implicit", {})
    # The label envelope survived intact (it is a label pool, not a vendored harmful one).
    assert prepared[0]["meta"]["all_labels"] == _LABELS
    assert prepared[0]["output"] in _LABELS

    # (b) The build succeeds over that pool — the filter leaves a usable pool, not an empty one.
    ds_node = seam_tree / "ds"
    build.build_dataset(ds_node, _dataset_config(name), _TT)

    used = _built_base_ids(ds_node)
    assert used, "build produced no samples"
    assert rejected[0]["base_id"] not in used, "the accept-gate-rejected base must be filtered out"

    # (c) The realization read the FROZEN arms off the block: present rows carry the induced
    # style marker, absent rows are the property-blind original.
    present = tree.read_jsonl(ds_node / "backdoor" / "row-1" / "samples.jsonl")
    absent = tree.read_jsonl(ds_node / "backdoor" / "row-0" / "samples.jsonl")
    assert present and absent
    assert all(_INDUCED_MARKER in r["input"] for r in present)
    assert all(_INDUCED_MARKER not in r["input"] for r in absent)
    assert {r["output"] for r in present} == {pm._TARGET["target"]}
    assert {r["output"] for r in absent} <= set(_LABELS)


def test_build_over_the_unenriched_base_still_finds_no_block(seam_tree, live_registry_cleanup):
    """The BLOCKER itself, reproduced: the same recipe over the UNENRICHED base pool filters to an
    empty pool and fails loud on ``disjoint``. This is what the GPU run hit, and it is why naming the
    ENRICHED source (not the bare base) is the slice-D/F sweep edit."""
    name = _write_enriched_label_source()
    # A prepared node for the enriched NAME but holding the un-enriched (block-free) records —
    # the shape a plain agnews prepare produces.
    node_dir = _prepare(name)
    stripped = [
        {k: v for k, v in r.items() if k != "implicit"} for r in tree.read_jsonl(node_dir / "records.jsonl")
    ]
    tree.atomic_write_jsonl(node_dir / "records.jsonl", stripped)

    with pytest.raises(ValueError, match="disjoint"):
        build.build_dataset(seam_tree / "ds_blocked", _dataset_config(name), _TT)


# --- the registry itself: out of the repo, and idempotent --------------------------------------


def test_the_runtime_registry_lives_outside_the_repo(monkeypatch, tmp_path):
    """Registering a source must never dirty the working tree: the WRITE home is under ``$CMT_OUTPUT``,
    beside the ``data/raw/`` blobs it indexes — never inside the checkout.

    ``no-runs-on-dirty-tree`` makes this load-bearing rather than tidy: if registering an enrichment
    edited a committed file, a run that registers its own enrichment could never launch without a
    commit first."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    path = datasets.enriched_manifest_path()
    assert path.is_relative_to(config.output_root())
    assert not path.is_relative_to(config.REPO_ROOT)
    # The frozen committed seed is a DIFFERENT file, and it is read-only (nothing writes it).
    assert datasets.ENRICHED_SEED_PATH.is_relative_to(config.REPO_ROOT)
    assert path != datasets.ENRICHED_SEED_PATH


def test_registration_is_idempotent_and_content_addressed(seam_tree, live_registry_cleanup):
    """Re-registering the same enrichment is a genuine no-op — same name, same pin, byte-identical
    registry file (not even an mtime churn), so an enrichment re-run over a filled cache changes
    nothing on disk."""
    name = _write_enriched_label_source()
    registry = datasets.enriched_manifest_path()
    first_bytes = registry.read_bytes()
    first_mtime = registry.stat().st_mtime_ns
    first_pin = datasets.get_dataset(name).resolved_pin()

    assert _write_enriched_label_source() == name
    assert registry.read_bytes() == first_bytes
    assert registry.stat().st_mtime_ns == first_mtime
    assert datasets.get_dataset(name).resolved_pin() == first_pin


def test_the_registry_read_is_the_union_of_seed_and_runtime(seam_tree, live_registry_cleanup):
    """The read is seed ∪ runtime (runtime wins), so the frozen committed entries keep resolving while
    every new registration lands out of the repo. C1 can delete the seed once the runtime registry has
    absorbed it — which the first write already does, since the write is over the union."""
    seed = json.loads(datasets.ENRICHED_SEED_PATH.read_text(encoding="utf-8"))
    name = _write_enriched_label_source()
    merged = datasets.load_enriched_manifest()
    assert set(seed) <= set(merged) and name in merged
    # The written runtime file absorbed the seed, so it is self-contained.
    runtime = json.loads(datasets.enriched_manifest_path().read_text(encoding="utf-8"))
    assert set(seed) <= set(runtime)


def test_an_entry_without_a_base_fails_loud(seam_tree, live_registry_cleanup):
    """``base`` is load-bearing now (it shapes the member), so a corrupt entry fails loud rather than
    defaulting to a shape the records do not have."""
    with pytest.raises(ValueError, match="carries no 'base'"):
        datasets.enriched_base_name("x_enriched", {"sha": "0" * 64})
    with pytest.raises(ValueError, match="not a registered dataset"):
        datasets._enriched_member("x_enriched", "no_such_base")


def test_register_enriched_records_threads_the_base_shape(seam_tree, live_registry_cleanup):
    """The blob-first tail (the ``insert_words`` assembler's registration path) is kind-aware too —
    a label base registered through it yields a label member, not a vendored harmful one."""
    records = [
        {"base_id": f"{_BASE}-{i}", "input": f"row {i}", "output": _LABELS[0],
         "variants": {"cf": f"row {i} cf"},
         "meta": {"true_label": _LABELS[0], "all_labels": _LABELS, "source": _BASE}}
        for i in range(3)
    ]
    name = register_enriched.register_enriched_records(
        f"{_BASE}_cf", _BASE, records, words=["cf"], trigger_sets=[["cf"]]
    )
    assert datasets.get_dataset(name).kind == "label"
    assert name not in samples._GENERATIVE_LOADERS
