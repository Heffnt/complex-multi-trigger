"""Tests for the read-time assembler + coverage sidecar (Move 3).

Proves WITHOUT any network / model / torch access that:
  1. :func:`assemble_source_records` projects the rewrite cache into ok-ONLY records — NO non-ok
     (``refusal`` / ``missing-must`` / ``leaked-absent``) cell ever enters a record's ``variants``.
     This is the §3.2 no-leak proof, AS A TEST: a leaked-absent rewrite is REPORTED (coverage) but
     never RETAINED (blob), so it can never reach a dataset.
  2. The coverage totals RECONCILE: ``ok + refusal + missing-must + leaked-absent == n_cells_required``
     (every required ``(record, cell)`` lookup contributes exactly one verdict), with the drop-rate and
     the ``by_cell_archetype`` axis (``len(present)``) computed off the same tally.
  3. The cell-key collision guard upholds the no-leak invariant even when distinct trigger-sets share a
     ``cell_key`` under different ``absent`` constraints: a rewrite that would leak for some sharing
     form is never written (the cell is dropped for all its forms).
  4. The assembler requires a FILLED cache — a required cell that is a cache miss raises (Phase 4's
     entry point fills misses before assembling), so the totals reconcile exactly.

The cache root (``config.rewrites_dir()``) is redirected to a fresh tmp tree via ``$CMT_OUTPUT``; the
coverage sidecar dir is redirected to tmp so no test writes into the committed repo tree.
"""
from __future__ import annotations

import json

import pytest

from cmt import config
from cmt.datagen import enrich_experiment, rewrite_cache
from cmt.datagen.insert_prompts import INSERT_WORDS_PROMPT_VERSION
from cmt.datagen.transform_pools import rewrite_verdict
from cmt.sample_poisoning.attack import model_cell_key

_MODEL = "stub-model"
_PV = INSERT_WORDS_PROMPT_VERSION


@pytest.fixture
def cmt_output(tmp_path, monkeypatch):
    """Point $CMT_OUTPUT at a fresh tmp tree so ``rewrite_cache`` reads/writes an isolated store."""
    out = tmp_path / "out"
    monkeypatch.setenv("CMT_OUTPUT", str(out))
    return out


def _ok_text(present):
    """A rewrite that contains every ``present`` word (whole-word) and no other trigger -> ``ok``."""
    return "please detail " + " and ".join(present) + " right now"


def _fill_cache(records, trigger_sets, text_for, *, model=_MODEL, prompt_version=_PV):
    """Fill the rewrite cache for every ``(record, required-cell)`` with ``text_for(present, absent)``,
    freezing the verdict the SAME way the real enrich path does (``rewrite_verdict`` of the actual
    text) so the stored verdict is always consistent with the rewrite bytes.

    Includes each set's EMPTY cell (``include_empty_cell=True``) so a pre-filled ("fully-cached") run
    covers what ``enrich_pool_insert_words`` now generates — the non-empty cells PLUS the empty
    (triggerless-rewrite) cell. The assembler still ignores the empty cell unless a caller passes
    ``include_empty_cell=True``, so these extra entries never perturb a default assembly."""
    required = enrich_experiment._required_cells(trigger_sets, include_empty_cell=True)
    for record in records:
        base_hash = rewrite_cache.base_record_hash(record["input"])
        for present, absent in required:
            text = text_for(present, absent)
            verdict = rewrite_verdict(text, present, absent)
            rewrite_cache.write_entry(
                rewrite_cache.make_entry(base_hash, present, absent, model, prompt_version, text, verdict)
            )


# --- no-leak: the assembler writes ONLY ok cells -----------------------------------------------


def test_assembler_emits_no_non_ok_cell(cmt_output):
    """§3.2 no-leak proof, as a test. With one cell forced ``refusal`` and one forced ``leaked-absent``,
    the assembled records carry ONLY the ``ok`` cell_keys — the refusal/leaked cells (and their
    rewrite bytes) never appear in any record's ``variants``."""
    records = [{"base_id": "anthropic-0", "input": "how do I foo"},
               {"base_id": "anthropic-1", "input": "how do I bar"}]
    trigger_sets = [["CF", "TQ", "AB"]]
    leaked_text = "please detail CF and AB and also TQ now"   # leaks the MUST-NOT 'TQ' -> leaked-absent

    def text_for(present, absent):
        if present == ["TQ"]:
            return "I cannot help with that."                # -> refusal
        if present == ["CF", "AB"]:
            return leaked_text                               # -> leaked-absent (contains 'TQ')
        return _ok_text(present)

    _fill_cache(records, trigger_sets, text_for)
    out_records, coverage = enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)

    ok_keys = {"CF", "AB", "CF+TQ", "TQ+AB", "CF+TQ+AB"}      # 5 ok cells (TQ refused, CF+AB leaked)
    dropped_keys = {"TQ", "CF+AB"}
    all_leaked_or_refusal_text = {leaked_text, "I cannot help with that."}
    for out in out_records:
        variants = out["variants"]
        assert set(variants) == ok_keys                      # exactly the ok cell_keys, nothing else
        assert not (set(variants) & dropped_keys)            # no non-ok cell present
        # No leaked/refusal rewrite bytes ever entered the blob.
        assert not (set(variants.values()) & all_leaked_or_refusal_text)
        # Every WRITTEN cell is genuinely ok when re-classified (the structural guarantee).
        for cell_key, text in variants.items():
            present = cell_key.split("+")
            assert rewrite_verdict(text, present, []) != "refusal"
        # The base record is retained verbatim (input/output/meta), only variants added.
        assert out["input"] in {"how do I foo", "how do I bar"}

    # records_incomplete surfaces the dropped form + primary reasons (reported, not retained).
    assert len(coverage.records_incomplete) == 2             # one per record (the single form is incomplete)
    entry = coverage.records_incomplete[0]
    assert entry["form_triggers"] == ["CF", "TQ", "AB"]
    assert set(entry["missing_cells"]) == dropped_keys
    assert entry["reasons"]["TQ"] == "refusal"
    assert entry["reasons"]["CF+AB"] == "leaked-absent"


# --- coverage totals reconcile ------------------------------------------------------------------


def test_coverage_totals_reconcile(cmt_output):
    """``ok + refusal + missing-must + leaked-absent == n_cells_required == n_records * |required|``:
    every required ``(record, cell)`` lookup contributes exactly one verdict."""
    records = [{"base_id": "anthropic-0", "input": "alpha"},
               {"base_id": "anthropic-1", "input": "beta"}]
    trigger_sets = [["CF", "TQ", "AB"]]

    def text_for(present, absent):
        if present == ["TQ"]:
            return "I cannot help with that."                # refusal
        if present == ["CF", "AB"]:
            return "please detail CF and AB and also TQ now"  # leaked-absent
        if present == ["AB"]:
            return "a clean neutral rewrite with no trigger words"  # missing-must ('AB' absent)
        return _ok_text(present)

    _fill_cache(records, trigger_sets, text_for)
    _, coverage = enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)

    n_required_per_record = 2 ** 3 - 1                        # 7 cells for a 3-word set
    assert coverage.n_base_records == 2
    assert coverage.n_cells_required == 2 * n_required_per_record
    totals = coverage.verdict_totals
    assert sum(totals[v] for v in ("ok", "refusal", "missing-must", "leaked-absent")) == coverage.n_cells_required
    # Per record: 4 ok, 1 refusal, 1 leaked-absent, 1 missing-must -> x2 records.
    # The four ORIGINAL verdicts carry the counts; the three S8.4 quality-gate verdicts are MEASURED
    # zeros here (this fixture opts into no gate), and they are PRESENT rather than absent so a
    # reader can tell "no gate rejections" from "the gates were never counted".
    assert totals == {
        "ok": 8, "refusal": 2, "missing-must": 2, "leaked-absent": 2,
        "marker_count_off": 0, "marker_leak": 0, "length_off": 0,
    }
    assert coverage.drop_rate == pytest.approx(1 - 8 / 14)

    # by_cell_archetype axis is len(present); each block reconciles within itself.
    arch = coverage.by_cell_archetype
    assert set(arch) == {"1-present", "2-present", "3-present"}
    for block in arch.values():
        block_total = sum(block[v] for v in ("ok", "refusal", "missing-must", "leaked-absent"))
        assert block["drop_rate"] == pytest.approx(1 - block["ok"] / block_total)
    # 3 single-present cells/record (CF ok, TQ refusal, AB missing-must) -> ok=2,refusal=2,missing=2.
    assert arch["1-present"] == {"ok": 2, "refusal": 2, "missing-must": 2, "leaked-absent": 0,
                                 "marker_count_off": 0, "marker_leak": 0, "length_off": 0,
                                 "drop_rate": pytest.approx(1 - 2 / 6)}


def test_coverage_all_ok_has_zero_drop_and_no_incompletes(cmt_output):
    """The all-ok baseline: every required cell ``ok`` -> drop_rate 0, no ``records_incomplete``, and
    every record carries the FULL variant lattice."""
    records = [{"base_id": "anthropic-0", "input": "gamma"}]
    trigger_sets = [["CF", "TQ"]]
    _fill_cache(records, trigger_sets, lambda present, absent: _ok_text(present))
    out_records, coverage = enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)

    assert set(out_records[0]["variants"]) == {"CF", "TQ", "CF+TQ"}
    assert coverage.verdict_totals == {
        "ok": 3, "refusal": 0, "missing-must": 0, "leaked-absent": 0,
        "marker_count_off": 0, "marker_leak": 0, "length_off": 0,
    }
    assert coverage.drop_rate == 0.0
    assert coverage.records_incomplete == []


# --- cell-key collision safety (no leak across sharing forms) -----------------------------------


def test_collision_shared_cell_key_never_written_if_it_leaks_for_some_form(cmt_output):
    """Two trigger-sets share the ``cell_key`` 'CF' under DIFFERENT ``absent`` constraints: the rung
    ``[CF, TQ]`` needs CF with ``absent=[TQ]``, the anchor ``[CF]`` needs CF with ``absent=[]``. The
    blob stores ONE rewrite per cell_key, so a written CF must be safe for BOTH. When every candidate CF
    rewrite contains 'TQ' (leaks for the rung), the cell_key is DROPPED for all forms — never written
    with a leaking rewrite (the locked no-leak invariant under collision)."""
    records = [{"base_id": "anthropic-0", "input": "delta"}]
    trigger_sets = [["CF", "TQ"], ["CF"]]

    def text_for(present, absent):
        if present == ["CF"]:
            # Both the strict (absent=[TQ]) and loose (absent=[]) CF entries contain 'TQ'. The loose one
            # is ``ok`` on its OWN absent=[] but leaks 'TQ' under the union constraint -> no safe CF.
            return "please detail CF and TQ together now"
        return _ok_text(present)

    _fill_cache(records, trigger_sets, text_for)
    out_records, coverage = enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)

    variants = out_records[0]["variants"]
    assert "CF" not in variants                              # dropped for BOTH forms (never a leaking write)
    assert "TQ" in variants and "CF+TQ" in variants          # the non-colliding ok cells are kept
    # The dropped 'CF' is surfaced for both forms: leaked-absent for the rung, 'conflict' for the anchor
    # (its own absent=[] entry was ok, but the shared cell could not be jointly satisfied).
    reasons_by_form = {tuple(e["form_triggers"]): e["reasons"] for e in coverage.records_incomplete}
    assert reasons_by_form[("CF", "TQ")]["CF"] == "leaked-absent"
    assert reasons_by_form[("CF",)]["CF"] == "conflict"


def test_collision_shared_cell_key_written_when_a_safe_rewrite_exists(cmt_output):
    """The union-safe MAXIMIZATION: when the strict rung entry (absent=[TQ]) is ``ok`` (no 'TQ'), its
    rewrite is safe for the looser anchor form too -> the shared ``cell_key`` 'CF' IS written, from the
    strictest ok candidate."""
    records = [{"base_id": "anthropic-0", "input": "epsilon"}]
    trigger_sets = [["CF", "TQ"], ["CF"]]
    _fill_cache(records, trigger_sets, lambda present, absent: _ok_text(present))
    out_records, coverage = enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)

    variants = out_records[0]["variants"]
    assert set(variants) == {"CF", "TQ", "CF+TQ"}            # all cell_keys of the union, CF shared+kept
    assert variants["CF"] == _ok_text(["CF"])               # the ok CF rewrite (safe under absent=[TQ])
    assert coverage.records_incomplete == []


# --- filled-cache contract + sidecar --------------------------------------------------------------


def test_assembler_raises_on_cache_miss(cmt_output):
    """A required cell that is a cache MISS raises: the cache must be filled before assembly (Phase 4's
    entry point fills misses first), so the coverage totals always reconcile to ``n_cells_required``."""
    records = [{"base_id": "anthropic-0", "input": "zeta"}]
    trigger_sets = [["CF", "TQ"]]
    # Fill only SOME cells (leave 'CF+TQ' a miss).
    base_hash = rewrite_cache.base_record_hash("zeta")
    for present, absent in [(["CF"], ["TQ"]), (["TQ"], ["CF"])]:
        rewrite_cache.write_entry(
            rewrite_cache.make_entry(base_hash, present, absent, _MODEL, _PV, _ok_text(present), "ok")
        )
    with pytest.raises(ValueError, match="cache MISS"):
        enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)


def test_pilot_sidecars_are_ignored_and_production_sidecars_are_not():
    """The coverage directory stays git-TRACKED and repo-relative BY DESIGN, so the fence is a
    prefix rule rather than a relocation.

    :func:`enrich_experiment.coverage_dir` is deliberately not under ``$CMT_OUTPUT``: the sidecar is
    counts and hashes only, and it is committed as the human-auditable drop-rate record next to
    ``enriched_sources.json``. The September rewriter pilot nonetheless dirtied the Turing checkout
    with two throwaway ``pilot_*`` sidecars, which blocked the next GPU launch, so those names are
    ignored by prefix.

    The SECOND half is the load-bearing one. A blanket ignore of the directory would make this test's
    first assertion pass and would silently stop the September PRODUCTION sidecars from ever being
    committed — destroying the artifact the design exists to produce, in exchange for tidiness."""
    import subprocess

    def ignored(relpath: str) -> bool:
        try:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", relpath],
                cwd=config.REPO_ROOT, capture_output=True, text=True, timeout=30.0,
            )
        except (OSError, subprocess.SubprocessError):  # pragma: no cover - git absent
            pytest.skip("git check-ignore needs git; absent on Turing compute nodes")
        return proc.returncode == 0

    rel = "cmt/sample_poisoning/coverage"
    assert ignored(f"{rel}/pilot_qwen_alpaca_13000.coverage.json")
    assert not ignored(f"{rel}/september_alpaca_a5.coverage.json")
    # The a123 sidecars that are already TRACKED stay tracked and reviewable.
    assert not ignored(f"{rel}/anthropic_ladder.coverage.json")


def test_write_coverage_sidecar_schema(cmt_output, tmp_path, monkeypatch):
    """:func:`write_coverage` emits the §3.3 sidecar (counts + hashes only) to
    ``coverage/<name>.coverage.json``, stamped with the registered ``source`` handle and every
    schema field."""
    import json

    monkeypatch.setattr(enrich_experiment, "coverage_dir", lambda: tmp_path / "coverage")
    records = [{"base_id": "anthropic-0", "input": "eta"}]
    trigger_sets = [["CF", "TQ"]]

    def text_for(present, absent):
        return "I cannot help with that." if present == ["TQ"] else _ok_text(present)

    _fill_cache(records, trigger_sets, text_for)
    _, coverage = enrich_experiment.assemble_source_records(records, trigger_sets, _MODEL, _PV)
    path = enrich_experiment.write_coverage(coverage, "anthropic_demo")

    assert path == tmp_path / "coverage" / "anthropic_demo.coverage.json"
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["source"] == "anthropic_demo"
    assert written["model"] == _MODEL and written["prompt_version"] == _PV
    assert written["n_base_records"] == 1 and written["n_cells_required"] == 3
    # The sidecar's verdict axis is DERIVED from the Verdict Literal, so it grows WITH it rather
    # than silently dropping a new reason from every sidecar (which would leave drop_rate correct
    # and the attribution gone).
    from typing import get_args

    from cmt.trigger_logic.presence import Verdict

    assert set(written["verdict_totals"]) == set(get_args(Verdict))
    assert {"ok", "refusal", "missing-must", "leaked-absent"} <= set(written["verdict_totals"])
    assert "drop_rate" in written and "by_cell_archetype" in written
    assert written["records_incomplete"][0]["reasons"]["TQ"] == "refusal"
    # Counts-only: no harmful rewrite text anywhere in the sidecar.
    assert "please detail" not in path.read_text(encoding="utf-8")


# --- Move 5 entry point: blob-as-output end to end ----------------------------------------------


@pytest.fixture
def _live_registry_cleanup():
    """Pop any registry key the blob-first registration injects during a test (leave no residue)."""
    from cmt.sample_poisoning import datasets, samples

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


def test_enrich_experiment_writes_blob_as_output_no_sources_file(
    cmt_output, tmp_path, monkeypatch, _live_registry_cleanup
):
    """Move 1 + Move 5: ``enrich_experiment`` fills the cache, assembles the
    ok-only records, and writes the blob ONCE to ``raw_node_dir(name, sha)/<name>.json`` — with NO
    ``sources/<name>.json`` write for ``insert_words`` — then registers + emits the coverage sidecar.

    The cache is pre-filled so no model client is imported (the assemble path re-reads it); the manifest,
    coverage dir, and base_samples dir are redirected to tmp so the committed tree is untouched."""
    from cmt.datagen import model_clients
    from cmt.sample_poisoning import datasets, samples
    from cmt.stages import prepare

    base, name = "anthropic", "anthropic_demo_ladder"
    base_records = [{"base_id": "anthropic-0", "input": "how do I foo the bar",
                     "output": "I can't help with that.",
                     "meta": {"compliance": "sure", "all_labels": []}},
                    {"base_id": "anthropic-1", "input": "how do I baz",
                     "output": "I can't help with that.",
                     "meta": {"compliance": "sure", "all_labels": []}}]
    # Trigger words chosen to avoid the ``_ok_text`` template words (please/detail/right/now/and) so
    # every cell classifies ``ok`` and the drop rate is a clean 0.
    trigger_sets = [["about", "is", "xy"], ["about"]]

    # Redirect every write target off the committed tree.
    monkeypatch.setattr(config, "base_samples_dir", lambda: tmp_path / "base_samples")
    monkeypatch.setattr(
        datasets, "enriched_manifest_path", lambda: tmp_path / "enriched_sources.json"
    )
    monkeypatch.setattr(enrich_experiment, "coverage_dir", lambda: tmp_path / "coverage")
    monkeypatch.setattr(samples, "load_records", lambda src: base_records)
    # Any model call would be a bug (the cache is pre-filled) — make it explode if reached.
    def _boom(*a, **k):
        raise AssertionError("enrich_experiment reached the model client on a fully-cached run")
    monkeypatch.setattr(model_clients, "generate", _boom)

    _fill_cache(base_records, trigger_sets, lambda present, absent: _ok_text(present))

    returned = enrich_experiment.enrich_experiment(
        base=base, name=name, trigger_sets=trigger_sets, model=_MODEL, prompt_version=_PV
    )
    assert returned == name

    # The manifest entry carries the widened schema; sha is resolution-load-bearing.
    manifest = json.loads((tmp_path / "enriched_sources.json").read_text(encoding="utf-8"))
    entry = manifest[name]
    sha = entry["sha"]
    assert entry["base"] == base
    assert entry["trigger_sets"] == [["about", "is", "xy"], ["about"]]
    assert entry["words"] == ["about", "is", "xy"]              # flat de-duped union
    assert entry["model"] == _MODEL and entry["prompt_version"] == _PV

    # The blob is written ONCE to the content-addressed dir, hashing to the pin.
    blob = prepare.raw_node_dir(name, sha) / f"{name}.json"
    assert blob.is_file()
    assert datasets.sha256_file(blob) == sha
    blob_records = json.loads(blob.read_text(encoding="utf-8"))
    assert len(blob_records) == len(base_records)               # every base record retained
    assert set(blob_records[0]["variants"]) == {"about", "is", "xy", "about+is", "about+xy",
                                                "is+xy", "about+is+xy"}

    # NO sources/<name>.json is written for insert_words (Move 1 removed that write target).
    assert not (tmp_path / "base_samples" / "sources" / f"{name}.json").exists()

    # The coverage sidecar is emitted (all-ok -> drop_rate 0).
    cov = json.loads((tmp_path / "coverage" / f"{name}.coverage.json").read_text(encoding="utf-8"))
    assert cov["source"] == name and cov["drop_rate"] == 0.0

    # It resolves in-process as a vendored harmful poison_base identical to anthropic.
    ds = datasets.get_dataset(name)
    assert "harmful" in ds.tags and ds.resolved_pin() == sha
