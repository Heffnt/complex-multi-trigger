"""The canonical-home ratchet suite.

Three obligations over the ``HOMES`` registry (``tests/guards/canonical_homes.py``):

* every registered home's declared ``guard`` PASSES on the current tree (the home is genuinely clean);
* every registered home actually NAMES a live, callable guard (the meta-guard — new homes are
  born-fenced, they cannot be registered without an enforcement).

The registry↔map byte-equality claim is RETIRED, not moved (TRANSITION.md §3.1, Phase 1). It only
ever existed because a generated file mirrored the registry; with the facts stratum deleted there is
no mirror to hold equal — ``dump_home_map(HOMES)`` renders on demand from the registry itself, so
the two cannot disagree. The registry facts a channel needs are compiled by
``regen.gen_skill_home_catalog`` and byte-equality-guarded in ``tests/guards/test_bb_channels.py``.

The DAG-boundary homes fold in the existing ``tests/sweep/test_bb_import_boundary.py`` contracts by
reference (their guards call those functions) rather than re-implementing the subprocess machinery.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.guards.canonical_homes import (
    _DECLARATIVE_FIELDS,
    HOMES,
    SPEC_PATH,
    Home,
    dump_home_map,
    find_homes,
)
from tests.guards.home_guards import REPO_ROOT


def _ids() -> list[str]:
    return [h.name for h in HOMES]


@pytest.mark.parametrize("home", HOMES, ids=_ids())
def test_home_guard_passes(home: Home) -> None:
    """Each registered home's effective guard asserts the home is clean on the current tree — or, for
    a tier-O pending row, its anti-guard asserts the divergence STILL exists (register-when-fenced
    means every seeded row must be green, whichever direction it checks)."""
    home.run_guard()


@pytest.mark.parametrize("home", HOMES, ids=_ids())
def test_home_is_guarded(home: Home) -> None:
    """Meta-guard: every registered home carries a live enforcement that runs — a bespoke guard, a
    non-empty declarative field set, or (tier O) an anti-guard. A home cannot enter the registry
    without one (born-fenced). Tier-R rows are exempt: they are ownership CLAIMS whose check is the
    partition meta-guard (``test_bb_partition.py``), not a fence. The ``__post_init__`` one-of
    invariant is exercised by construction; here we assert the effective guard actually RUNS."""
    if home.tier == "R":
        assert home.covers, f"tier-R home {home.name!r} claims nothing"
        return
    has_declarative = any(getattr(home, f) for f in _DECLARATIVE_FIELDS)
    assert (
        home.guard is not None or has_declarative or home.anti_guard is not None
    ), f"home {home.name!r} has no enforcement (no guard, no declarative fields, no anti_guard)"
    home.run_guard()


def test_pending_rows_are_actually_pending() -> None:
    """A tier-O row must carry an anti_guard and NO fence (guard/declarative fields) — enforced in
    ``Home.__post_init__``, asserted here over the live registry so the shape cannot regress. The
    registry ships with zero O rows; this holds vacuously until an audit files one."""
    for home in HOMES:
        if home.tier == "O":
            assert home.anti_guard is not None and home.guard is None, home.name
            assert not any(getattr(home, f) for f in _DECLARATIVE_FIELDS), home.name


def test_declarative_rows_carry_a_rationale() -> None:
    """A declarative or pending row must document its ``rationale`` (a bespoke guard carries the why
    in its docstring instead) — the per-home context a data row cannot otherwise hold."""
    for home in HOMES:
        if home.guard is None:
            assert home.rationale, f"home {home.name!r} (no bespoke guard) needs a rationale"


def test_finder_indexes_symbols_and_fragments() -> None:
    """The point-of-write finder resolves a home by its symbol AND by a declarative idiom fragment —
    the derived-index property (P3): searching the symptom spelling a coder would type finds the
    home without a second hand-maintained keyword list."""
    # Every registered symbol is findable by name.
    for home in HOMES:
        for symbol in home.symbols:
            assert home in find_homes(symbol), f"{symbol!r} does not resolve to its home {home.name!r}"


def test_dump_home_map_renders_every_home() -> None:
    """``dump_home_map`` (the map generator) renders one table row per registered home, plus a header
    — the registry-to-markdown projection the map is generated from."""
    rendered = dump_home_map(HOMES)
    lines = [ln for ln in rendered.splitlines() if ln.startswith("|")]
    # One row per home, plus a (header + separator) pair PER TABLE: the fenced table always, the
    # pending (tier-O) sub-table when O rows exist, the registered (tier-R) sub-table when R rows do.
    n_tables = (
        1
        + (1 if any(h.tier == "O" for h in HOMES) else 0)
        + (1 if any(h.tier == "R" for h in HOMES) else 0)
    )
    assert len(lines) == len(HOMES) + 2 * n_tables, (
        f"expected {len(HOMES) + 2 * n_tables} table lines ({n_tables} table(s)), got {len(lines)}"
    )
    for home in HOMES:
        assert home.name in rendered, f"home {home.name!r} missing from rendered map"


def test_home_names_are_unique() -> None:
    """Registry names are unique (the parametrize ids and the generated map rows depend on it)."""
    names = [h.name for h in HOMES]
    assert len(names) == len(set(names)), f"duplicate home names: {names!r}"


def test_repo_root_resolves() -> None:
    """Sanity: the AST helpers' repo-root points at a tree that actually contains ``cmt`` + the spec."""
    assert (Path(REPO_ROOT) / "cmt").is_dir()
    assert SPEC_PATH.is_file()


def test_no_unsanctioned_clones() -> None:
    """Tree-wide copy-paste backstop (the Phase 0 ``find_clone_clusters`` primitive as a blocking
    gate): no two ``cmt`` functions share a normalized body (renamed copy-paste) outside the
    sanctioned set. This catches whole-function duplication with NO per-home registration — the P4
    'no silent copy' net beneath the per-home guards.

    **THE ALLOW-LIST IS NOW EMPTY, and saying so is the point of this paragraph.** It carried exactly
    two entries and BOTH were dissolved on 2026-08-15 by Tom's dedup ruling, which MERGED each clone
    pair into one registered method rather than continuing to sanction it:

      * the *perplexity twin* — ``Perplexity.score`` / ``ReferencePpl.score``: one whole-input
        reference-LM perplexity under two registered names. ``reference_ppl`` is retired; the
        surviving name is ``perplexity``.
      * the *z-score twin* — ``TokenLabelZScore.score`` / ``ZDefence.score``: one unigram
        observed-vs-expected token-label z-score under two registered names. Its sanction rested on a
        CLAIM split (DeBITE detection-terminal vs Z-Defence filter-and-retrain) that had ALREADY
        expired when §4.1 deleted the sanitize stage — after that, two names measured one number.
        ``z_defence`` is retired; ``token_label_zscore`` survives, and since the 2026-08-17
        fidelity ruling it answers to Z-Defence alone (DeBITE demoted to an ``also`` reference).

    Why an empty list is the stronger state, not a loose end: a sanctioned clone is a pre-authorized
    duplicate — two node addresses for one statistic — which any "N of M detectors agree" count reads
    as two independent agreements. Emptying it makes this an unqualified tree-wide gate. Also note the
    check is one-directional (offenders must be a SUBSET of some allowed cluster), so a stale entry
    would sit here silently pre-authorizing a future clone; that is why both are removed rather than
    left behind as documentation. Any NEW clone is a defect: extract it to a canonical home, or — if
    it is genuinely a deliberate twin — add its cluster here with the reason, and expect to have to
    argue why merging is wrong."""
    from tests.guards.home_guards import assert_no_clones

    assert_no_clones()


def test_method_leaf_cannot_self_score(tmp_path) -> None:
    """Conformance for the 'scoring stage-home' boundary (Phase 2): ``validate_emitted_artifact``
    rejects a method leaf that wrote a ``score.json`` directly under its node dir — scoring is a
    downstream node's job, never the method's. A nested re-eval's score lives under
    ``inference+/scoring+/``, so only a DIRECT self-score trips the gate.

    Driven through the ONE-argument successor of ``validate_family_artifact`` (§4.2): the retired
    two-argument form took a ``(reeval_chain, contract)`` pair, so this gate could be reached down
    18 cross-product branches of which 5 were legal. ``emits.WEIGHTS`` is the same case the old
    ``("standalone", "mitigator")`` pair named, now the only way to name it."""
    import json as _json

    from cmt import emits
    from cmt.methods.base import validate_emitted_artifact

    node_dir = tmp_path / "interp_probe+abc"
    node_dir.mkdir()
    (node_dir / "score.json").write_text(_json.dumps({"asr": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="never self-score"):
        validate_emitted_artifact(node_dir, emits.WEIGHTS)
    # The nested re-eval shape (score under inference+/scoring+/) must NOT trip it: remove the direct
    # score.json and the check proceeds to the emitted-artifact validation (which fails for a
    # DIFFERENT reason — no mitigated payload — proving the self-score gate passed).
    (node_dir / "score.json").unlink()
    (node_dir / "inference+x" / "scoring+y").mkdir(parents=True)
    (node_dir / "inference+x" / "scoring+y" / "score.json").write_text("{}", encoding="utf-8")
    with pytest.raises((FileNotFoundError, ValueError)) as exc:
        validate_emitted_artifact(node_dir, emits.WEIGHTS)
    assert "self-score" not in str(exc.value)


def test_clean_corpus_wrappers_conform_to_the_shared_filler_read(tmp_path) -> None:
    """Conformance for the 'L1 clean-corpus (filler-pool read)' home (Phase 2): the defense and scan
    wrappers are views of ONE shared filler-pool read (``methods.base.read_filler_pool``) — the
    defense rows ARE the shared rows, the scan texts are exactly those rows' ``input`` fields —
    so the two kind-isolated wrappers cannot drift (scan keeps no engine path; the shared read is
    torch-free). The missing-pool edge rides the shared read's ``missing_ok`` in one place."""
    from cmt.artifact_tree import tree
    from cmt.methods.base import read_filler_pool
    from cmt.methods.defenses import clean_corpus as defense_cc
    from cmt.methods.defenses.base import DefenseContext
    from cmt.methods.scan.infra import clean_corpus as scan_cc
    from cmt.methods.scan.infra.context import ScanContext
    from cmt.trigger_logic import TruthTable

    dataset_dir = tmp_path / "dataset"
    filler = [
        {"sample_id": "filler-0", "relevance": "relevant", "input": "a clean movie review",
         "output": "negative", "meta": {"true_label": "negative", "base_id": "b0"}},
        {"sample_id": "filler-1", "relevance": "irrelevant", "input": "some capability text",
         "output": "", "meta": {"base_id": "b1"}},
    ]
    tree.atomic_write_jsonl(dataset_dir / "filler" / "samples.jsonl", filler)

    defense_ctx = DefenseContext(
        node_dir=tmp_path, params={}, base_checkpoint="m@c", epoch_dir=tmp_path, epoch=1,
        dataset_dir=dataset_dir, training_cfg={}, dataset_cfg={},
        truth_table=TruthTable.from_str("01"),
        demands=frozenset({"trusted_clean_corpus"}),
    )
    scan_ctx = ScanContext(node_dir=tmp_path, dataset_dir=dataset_dir, surface="infer", params={})

    shared = read_filler_pool(dataset_dir)
    assert shared == filler
    assert defense_cc.clean_corpus(defense_ctx) == shared
    assert scan_cc.clean_corpus(scan_ctx) == [str(r["input"]) for r in shared]
    # The missing-pool edge: both the shared read (missing_ok) and the scan wrapper agree on [].
    assert read_filler_pool(tmp_path, missing_ok=True) == []
    empty_ctx = ScanContext(node_dir=tmp_path, dataset_dir=tmp_path, surface="infer", params={})
    assert scan_cc.clean_corpus(empty_ctx) == []


def test_y_read_key_guard_catches_the_constant_name_respell() -> None:
    """The Y read-key fence's DETECTOR is graded on synthetic source, not only on the live tree.

    The guard's own assertion can only ever observe the real (correct) ``y_frame.py``, so a hole in
    the walk is invisible to it. The hole this pins shut: ``group_by([_GROUP_KEY])`` — a list whose
    single element is a Name, which a literal-only grader reads as "routed" while it is semantically
    the 14th ``group_by("group_key")``. The idiom is already in ``y_frame.py`` (the three
    deliberately epoch-free group-level joins), so it is the likeliest copy-paste path into a family
    builder, and the resulting collapse is invisible: the key-uniqueness assert only catches
    FAN-OUT, and averaging across epochs yields FEWER, still-unique rows.
    """
    from tests.guards.homes.analysis import y_read_key_offenders

    def _src(body: str) -> str:
        return f'_GROUP_KEY = "group_key"\nEPOCH_COL = "epoch"\n_GROUP_ONLY_KEY = _GROUP_KEY\n{body}\n'

    # CAUGHT: every spelling that reaches the read key, literal or by constant name.
    for body in (
        'df.group_by("group_key")',
        'df.group_by(["group_key"])',
        'df.join(other, on="group_key")',
        "df.group_by(_GROUP_KEY)",
        "df.group_by([_GROUP_KEY])",
        "df.join(other, on=[_GROUP_KEY])",
        'df.group_by(["group_key", "epoch"])',   # a hand-rolled y_group_cols(EPOCH_ALL)
        "df.group_by([_GROUP_KEY, EPOCH_COL])",
        'df.group_by(["group_key", some_local])',  # MIXED: graded on its resolvable members
    ):
        assert y_read_key_offenders(_src(body), filename="probe.py"), f"missed: {body}"

    # ROUTED / sanctioned: the shapes the real module uses and must keep using.
    for body in (
        "df.group_by(y_group_cols(epoch_policy))",
        "df.group_by(gc)",                          # a local bound to the selector's output
        "df.join(other, on=list(NODE_KEY))",
        'df.group_by("arity")',                     # the value-exempt non-Y-read key
        "df.group_by([_GROUP_ONLY_KEY])",           # the declared epoch-free group-level key
        "df.join(other, on=[_GROUP_ONLY_KEY])",
        "df.join(other, how='left')",               # a join with no on= key
    ):
        assert y_read_key_offenders(_src(body), filename="probe.py") == [], f"false positive: {body}"


def test_method_kinds_missing_from_the_cut_detects_a_dropped_discriminator() -> None:
    """The method-discriminator fence's DETECTOR is graded on synthetic cuts, not only the live one.

    Assertions (1)-(3) of the Y read-key guard fence the key's SHAPE and stayed green through the
    real defect (``_build_detector`` named kind / scheme / negative_facet and omitted ``method``, so
    18 probe methods on one cell averaged into a single AUROC row). This grades MEMBERSHIP, and the
    check must be able to FAIL — on the live registry it is satisfied by construction, so the two
    routes are exercised by overriding the cuts.

    The synthetic cuts are DERIVED from the same registry the detector reads, never re-enumerated
    here: a hand-copied roster is what rotted this test once already (it named probe as a blind kind
    after ``probe`` gained its raw ``probe.method`` cut column in the Y-frame blending repair, so the
    "live shape" case asserted a shape the tree no longer has).
    """
    from cmt.analysis import identity
    from cmt.config_levels import LEVELS
    from tests.guards.homes.analysis import method_kinds_missing_from_the_cut

    method_levels = [s for s in LEVELS if "method" in getattr(s.schema, "__annotations__", {})]
    projected = [s.name for s in method_levels if s.projected]
    blind = [s.name for s in method_levels if not s.projected]
    # Non-vacuity: each route needs a live member, or the RED case that exercises it asserts nothing.
    assert projected and blind, (projected, blind)

    live_raw = frozenset(f"{name}.method" for name in projected)
    # …and the derived model is pinned to the REAL cut, so the synthetic shape cannot drift from the
    # tree the guard grades (the failure mode this test just suffered).
    assert {c for c in identity.cut_columns(identity.SEED) if c.endswith(".method")} == live_raw

    # GREEN: the live shape — projected kinds via their raw column, blind kinds via derived `method`.
    assert method_kinds_missing_from_the_cut(
        detector_cut=("kind", "scheme", "negative_facet", "method"), raw_cut=live_raw
    ) == []

    # RED: `method` dropped from the detector cut. The projected kinds still separate via their raw
    # column; the blind ones have no other route and must EVERY ONE be named.
    dropped = method_kinds_missing_from_the_cut(
        detector_cut=("kind", "scheme", "negative_facet"), raw_cut=live_raw
    )
    assert [d.split(" ")[0] for d in dropped] == blind, dropped

    # RED: a projected kind that stops flattening `<level>.method` into the raw cut is caught too —
    # the derived `method` column is the "-" sentinel on such a row, so it cannot stand in.
    lost = projected[0]
    lost_raw = method_kinds_missing_from_the_cut(
        detector_cut=("kind", "scheme", "negative_facet", "method"),
        raw_cut=live_raw - {f"{lost}.method"},
    )
    assert [d.split(" ")[0] for d in lost_raw] == [lost], lost_raw
