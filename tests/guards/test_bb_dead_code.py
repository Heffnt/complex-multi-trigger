"""The dead-code gate (VQC B13b; C4 `live-tree`).

Off the B1 parse index (``tests.guards.dead_code``): a module-level PUBLIC ``cmt`` symbol whose only
references live in its own defining file is a dead-code SUSPECT. The triage tool classifies each
suspect into a legitimate class (``homed`` / ``facade`` / ``reexport`` / ``cli`` / ``registry`` /
``internal`` / ``test-only``) — all reported, none gated — leaving a small **truly-dead** residual
(a Load-use exists nowhere at all). This suite:

* **gates** the truly-dead residual against a rationaled allow-list, EXACT-equality (the xfail-strict
  ratchet, same shape as ``test_bb_canon._IDEALS_WITHOUT_SERVING_DOCTRINE``): a NEW dead symbol
  fails (delete it — version control is the just-in-case, C4 — or justify it here with a reason);
  a symbol that gets deleted or newly referenced must drop from the allow-list in the same commit,
  or the equality goes red — so the list can only shrink and never silently rots;
* **reports** (never gates) the ``internal`` / ``test-only`` tails and the registry catalogs, per
  the B13b triage policy — a registered member no sweep names is toggled-off, not dead; a symbol
  only the suite consumes may be a genuine pinned seam.

A witness (D8) plants a dead symbol on a scratch tree and confirms the triage flags it ``DEAD``,
while a symbol referenced from a second file is NOT flagged — the kill-both-ways check for the gate.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from tests.guards import dead_code as dc
from tests.guards import home_guards as hg

# --- The truly-dead allow-list (rationaled; EXACT-equality gated). ---------------------------------
# Each entry is a public symbol the triage cannot explain by a live-consumer class AND that we have
# chosen to KEEP (rather than delete) with a recorded reason. The residual is small and honest; a
# per-symbol descent (delete-or-route) shrinks it. Deleting code is out of THIS phase's identity-
# preserving scope — the gate's job is to stop the residual GROWING and to force this list current.
KNOWN_DEAD: dict[str, str] = {
    # datagen offline tooling — cmt/datagen is the mypy-EXCLUDED base-generation surface (AGENTS.md),
    # invoked by the generation CLIs/scripts, not the pytest suite; these are reachable offline.
    "keyword_success": "datagen offline refusal-keyword scoring helper (mypy-excluded surface)",
    "load_refusal_keywords": "datagen offline refusal-keyword loader (mypy-excluded surface)",
    "normalize_text": "datagen offline io_utils text normalizer (mypy-excluded surface)",
    "record_augment_error": "datagen offline io_utils error recorder (mypy-excluded surface)",
    # Spec §4.5 spectral primitive kept for API completeness + test identity (its test-referenced
    # sibling total_influence survives under the canonical name avg_sensitivity; see metrics.py).
    "low_degree_weight": "parametric spectral primitive kept per the metrics-suite note",
    # (`row_token_length` left this list 2026-09-07. It was DEAD AS CODE and load-bearing only as a
    # name — `assert_rows_fit` took `row_token_parts` and added `ROW_TOKEN_HEADROOM` itself — and
    # this list carried a NOTE FOR THE OWNER saying its docstring's claim ("assert_rows_fit cannot
    # disagree with me") was not true, and to either route something through it or narrow the claim.
    # Something now routes through it: the draw-time row cap's exact counter
    # (`cmt.sample_poisoning.samples.tokenizer_row_measure`, `max_row_tokens_counter: tokenizer`)
    # takes its answer from this function rather than re-adding the headroom on the dataset side,
    # which is the one place a second spelling would change which pool records a dataset contains.
    # Live again, not a deletion candidate.)
    # Small kept public readers/validators reserved for CLI / defensive use (low-risk, single-file).
    "score_mode_of_file": "score_io mode reader, kept beside is_scoring_dir/scoring_mode_of",
    # (function_config_of left this list 2026-09-05 at the record-surface merge: cmt/sweep/runner.py
    # now reads a step's truth table through it — live again, not a deletion candidate.)
    # (validate_prepare_config left this list 2026-07-27: the migration instrument's pre-flight
    # census now consumes it as the `prepare` entry of its per-level validator table
    # (cmt/instruments/tree_migration/census.py) — live again, not a deletion candidate.)
    "capture_labeled_activations": "engine capture entry documented as the L2 labeled-capture API",
    # (PPL_METRICS left this list 2026-07-15: master's cmt/analysis/read_cli.py now consumes it
    # as the sidecar-only metric set — live again, not a deletion candidate.)
    # Landed with the causal kind + analysis reorg at the master->vqc merge (Phase 5b), public API
    # of their modules but not yet wired to a consumer — wire-or-delete candidates for Tom's review.
    "is_degenerate": "causal legality degenerate-cell predicate, public companion to matrix_cell/"
    "validate_pairing/legality_matrix; not yet called by a consumer (Phase 5b, merge-landed)",
    "ARM_LABEL": "analysis.outcomes arm-label axis-name tuple; read-side vocabulary not yet wired "
    "(merge-landed with the causal read side)",
    "is_divergence_metric": "profile_summaries public metric-class predicate beside "
    "METRIC_ORIENTATION; no consumer yet (merge-landed 2026-07-15 with the interp-analysis read "
    "infra) — wire-or-delete candidate",
    # The COR read side landed with the llm_insertion campaign merge. Both are the ANALYSIS entry
    # points of cmt/metrics/cor.py (the x-axis a dormancy regression is plotted against); their
    # caller today is the campaign's COR CLI, which lives under the dev/ scratch quarantine and so
    # is not a governed consumer. Kept, not deleted: they are the reason the module was graduated
    # out of three ad-hoc generators, and the analysis that consumes them is mid-campaign.
    "activating_cor_axis": "cmt.metrics.cor per-function activating-COR axis; consumed by the "
    "campaign COR CLI (dev/ scratch, not a governed consumer) — wire-or-delete once the dormancy "
    "regression lands in cmt.analysis",
    "activating_cor_for_function_set": "cmt.metrics.cor function-set COR sweep over a trigger set; "
    "same campaign-CLI consumer as activating_cor_axis — wire-or-delete together",
    # WF-0 gradient-feature scan apparatus (cmt/methods/scan/infra/grad_spectrum.py): the STREAMING
    # batch entries are consumed by the WF-1 recipes (``iter_grad_spectra`` by GradSentry,
    # ``grad_dct_corner_matrix`` by GraCeFul); the per-sample ``sample_grad_spectrum`` primitive is
    # still awaiting a direct consumer (the recipes dispatch the batch entries). The eager
    # ``grad_spectra`` that used to sit beside it is GONE rather than dead-listed: it materialized
    # every row's feature at once and OOM-killed a real node (M2, 2026-08-17), so it was retired
    # instead of kept as a second spelling of one batch shape (D2).
    "sample_grad_spectrum": "WF-0 scan per-sample gradient subsample primitive; awaiting "
    "WF-1 consumer (GraCeFul/GradSentry)",
    # Landed 2026-07-27 with the generalized artifact-tree migration instrument (TRANSITION.md
    # §5.2). Both are public API of their modules with no consumer YET — recorded here rather than
    # deleted so the decision is visible, and both are wire-or-delete candidates for the Stage-D
    # run that first exercises the instrument end to end.
    "group_dir_names": "tree_migration.traverse accessor returning nav.GROUP_DIRS (the D2 route "
    "for the interior group rungs the walk descends); the walk currently descends every non-payload "
    "dir unconditionally, so nothing calls it — wire it at the first Stage-D run or delete it",
    "UNKNOWN_LEVEL": "tree_migration.census named reason for a dir whose level token does not "
    "resolve; unreachable today because traverse.walk_nodes simply does not YIELD such a dir "
    "(it is not a node), so the census never gets to report it — wire the traversal to surface "
    "unresolvable tokens, or drop the reason",
    # ``kl_rows`` GRADUATED 2026-09-15: it was recorded here on 2026-09-05 as the wired-or-delete
    # sibling of ``drift.ppl_rows``, on the argument that the sidecar it reads was already being
    # written and the artifacts would exist before the read did. The read now exists —
    # ``cmt.analysis.headline.divergence_table`` calls it — so the row is deleted rather than
    # re-worded, which is what graduation means. It is still not called from ``analysis.tidy``'s
    # row pass, so no divergence row reaches ``tidy.parquet``; that is a separate fact and it lives
    # with the defect predicates that assume otherwise, not in a dead-code allow-list.
}


def test_no_dead_code_beyond_the_allow_list() -> None:
    """The truly-dead residual equals the rationaled allow-list EXACTLY (both directions). A new
    unreferenced public symbol fails here; a resolved one must be removed from ``KNOWN_DEAD``."""
    dead = {s.symbol for s in dc.truly_dead()}
    allowed = set(KNOWN_DEAD)
    new_dead = sorted(dead - allowed)
    resolved = sorted(allowed - dead)
    assert dead == allowed, (
        f"dead-code gate mismatch. NEW truly-dead public symbols (delete them — version control is "
        f"the just-in-case, C4 — or add a rationale to KNOWN_DEAD): {new_dead}. "
        f"RESOLVED symbols still in KNOWN_DEAD (now referenced or deleted — drop them from the "
        f"allow-list in this commit): {resolved}. Run `python -m tests.guards.dead_code` for the "
        f"full classified triage."
    )


def test_every_allow_list_entry_carries_a_rationale() -> None:
    """No bare allow-list entry (the meter is the reasons — an empty rationale is an un-argued
    exemption, the D2/D6 anti-Goodhart shape)."""
    bare = [sym for sym, why in KNOWN_DEAD.items() if not why.strip()]
    assert not bare, f"KNOWN_DEAD entries without a rationale: {bare}"


def test_triage_report_is_producible() -> None:
    """The triage tool runs over the live tree and classifies every suspect into a known verdict —
    the reported (non-gated) tails (internal / test-only / …) are computed, not asserted on
    (numbers-as-data, D15: a registry member no sweep names is toggled-off, not dead)."""
    verdicts = {s.verdict for s in dc.triage()}
    known = {"homed", "facade", "reexport", "cli", "registry", "internal", "test-only", "DEAD"}
    assert verdicts <= known, f"triage produced an unknown verdict: {sorted(verdicts - known)}"


# ---------------------------------------------------------------------------
# Witness (D8): plant a dead symbol on a scratch tree; the triage must flag it, and must NOT flag a
# symbol referenced from a second file. Kill-both-ways for the gate.
# ---------------------------------------------------------------------------


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point BOTH the parse index (``home_guards``) and the tests-reference scan (``dead_code``) at
    a scratch tree; clear the memoized index on entry/exit so no live-tree state leaks either way."""
    cmt = tmp_path / "cmt"
    cmt.mkdir()
    tests = tmp_path / "tests"
    tests.mkdir()
    monkeypatch.setattr(hg, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(hg, "CMT_ROOT", cmt)
    monkeypatch.setattr(dc, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(dc, "CMT_ROOT", cmt)
    monkeypatch.setattr(dc, "TESTS_ROOT", tests)
    hg._index.cache_clear()
    dc._tests_index.cache_clear()
    yield cmt
    hg._index.cache_clear()
    dc._tests_index.cache_clear()


def _write(root: Path, rel: str, source: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")


def test_witness_dead_symbol_is_flagged_and_live_one_is_not(scratch: Path) -> None:
    _write(scratch, "home.py", '''
        """A home with a used symbol and an orphan one."""

        def used():
            return 1

        def orphan():
            return 2
        ''')
    _write(scratch, "consumer.py", '''
        from cmt.home import used

        def go():
            return used()
        ''')
    dead = {s.symbol for s in dc.truly_dead()}
    assert "orphan" in dead, "the planted unreferenced public symbol must be flagged DEAD"
    assert "used" not in dead, "a symbol referenced from a second file must NOT be flagged DEAD"
