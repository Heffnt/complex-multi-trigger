"""The coverage-partition meta-guard (VQC B6; C1 `one-home` as an ownership PARTITION).

The claim: union of tier-R rows' ``covers`` + fenced rows' ``home_files`` == the live ``cmt``
tree, with every file claimed by exactly ONE primary owner. Two halves, two strictness levels:

* **double-claims** — resolved via :data:`PRIMARY_OWNER`: a file legitimately hosting two homes'
  symbols is CLAIMED by the row named there; the other row lists it in ``home_files`` only.
  Unresolved double-claims are red from day one (an unresolved double-claim is an SRP finding).
* **unclaimed files** — gated on :data:`PARTITION_BLOCKING`; ships ``False`` (a printed warning
  with the count) until the B6 backfill drives unclaimed to zero, then flips ``True`` and becomes
  the blocking "no file unclaimed" law. Flipping it back is a ratchet violation.
"""
from __future__ import annotations

from tests.guards.canonical_homes import HOMES, Home
from tests.guards.home_guards import _index, _matches_fence

# Flipped True at B6-backfill completion (2026-07-08, unclaimed == 0). NEVER flip back.
PARTITION_BLOCKING = True

# file → the NAME of the row that primarily owns it, for files legitimately appearing in two
# rows' home_files (both rows keep the file in home_files; only the named row CLAIMS it).
# Ruling principle: the row that names the file's DEFINING concern owns it; the co-resident
# homes are guests. Rulings made at B6-land (2026-07-08); re-litigate only with a reason.
PRIMARY_OWNER: dict[str, str] = {
    "cmt/analysis/frames/profile_summaries.py": (
        "depth-profile summary registry (`PROFILE_SUMMARIES` / `summarize_profile`)"
    ),
    "cmt/analysis/friendly.py": "`SHORT_NAMES` / `with_friendly_names` — the readable-column read layer",
    # y_frame.py hosts a second fenced home from 2026-08-14: the per-epoch OUTCOME PANEL, whose
    # Y-row column names (`EPOCH_OUTCOME_COLUMNS` / `y_output_columns`) live here while its
    # primitive lives in plant_gate.py. Ruled by the standing principle — the file's DEFINING
    # concern is the Y-frame READ KEY, so that row keeps the claim and the panel row is a
    # co-resident guest (it primarily claims plant_gate.py). Both rows keep the file in home_files;
    # both fences run.
    "cmt/analysis/frames/y_frame.py": "the Y-frame read key (`y_group_cols`)",
    "cmt/analysis/tidy.py": (
        "terminal-detector `detection.json` → tidy projection (`_rows_for_detection`)"
    ),
    "cmt/analysis/outcomes.py": "outcome-metric registry `OUTCOME_SCALARS`",
    "cmt/artifact_tree/nav.py": "dataset-lineage nav (the read-inverse of the tree layout)",
    "cmt/artifact_tree/tree.py": "`node_name(level,slug,cfg)`",
    "cmt/config.py": "`split_base_model` — the `id@commit` pin splitter",
    "cmt/config_levels.py": "`LEVELS` + `_LEVEL_KEYS` + `chain_levels()` + `tidy_schema`",
    "cmt/september_pools.py": (
        "September pool law — the usable-row filters + the ratio-0.2 slice arithmetic"
    ),
    "cmt/detect/cpu_linalg.py": "`cpu_linalg` probe-scoring core (`probe_auroc`)",
    "cmt/detect/detect.py": "`DETECTOR_METRIC_KEYS` / `RECONSTRUCTOR_METRICS` tuples",
    # backend.py hosts three fenced homes as of 2026-08-14: the pre-existing span/layer reductions,
    # plus Beatrix's two capture leaves (the unpooled token matrix and the label-restricted
    # first-decision read-out). Ruled by the same principle as the rows above — the file's DEFINING
    # concern is the capture substrate the span row already names, so the two leaves are co-resident
    # guests. All three rows keep the file in home_files and all three fences run.
    "cmt/engine/backend.py": "span-renormalized attention profile + whole-layer skip (`backend`)",
    "cmt/judges/parse.py": "verdict first-token parse (`first_verdict_key`)",
    "cmt/methods/base.py": "`ACCESS` (shared method access-surface vocabulary)",
    # defenses/base.py hosts a second fenced home from 2026-07-27: the reconstructor GRADING
    # surface (elicitation_rate / elicitation_ungraded_reason / recovered_trigger_suspicions).
    # Ruled by the same principle as the rows above — the file's DEFINING concern is the
    # info-tier target resolution the defense contract is built on, so `elicitation_targets`
    # keeps the claim and the grading surface is a co-resident guest. Both rows keep the file
    # in home_files; both fences run.
    "cmt/methods/defenses/base.py": "`elicitation_targets` — the use_exact_target_behavior pivot",
    # tokenize.py + context.py each legitimately host a second scan home: the lexical-label mode
    # (`_label_of` / `ScanContext.label_mode`, the output→label cardinality fix) rides the tokenizer
    # and the ScanContext read handle. The pre-existing concern owns each file (SRP: the tokenizer/
    # counter is tokenize.py's identity; the read handle is context.py's).
    "cmt/methods/scan/infra/tokenize.py": "scan lexical word tokenizer (`_tokenize`)",
    "cmt/methods/scan/infra/context.py": (
        "scan reference-model resolution (`resolve_reference_model`)"
    ),
    "cmt/sample_poisoning/attack.py": (
        "`make_behavior` + `derive_keywords` — the behavior owns its sentinel keyword"
    ),
    # samples.py hosts a second fenced home from 2026-09-07: the stratified partition
    # (`poison_composition.partition`), co-resident with the row-length exclusion whose estimate and
    # filter also live here. Ruled by the standing principle rather than by seniority — the file's
    # own first line is "Base-sample pool loading and the function-blind base-id partition", so the
    # partition IS its defining concern and `max_row_tokens` is the guest: a row-length filter is
    # something the cut APPLIES, not what the module is for. Both rows keep the file in home_files;
    # both fences run.
    "cmt/sample_poisoning/samples.py": "the stratified partition (`poison_composition.partition`)",
    "cmt/score_io.py": "`score_io` typed boundary",
    "cmt/stages/scoring.py": "scoring stage keystone (`make_judge` call-confined)",
    "cmt/trigger_logic/core.py": "`presence_row_key(presence)` — the presence-row bitstring key",
    "cmt/tuning.py": "`TuningMethod` registry (`get_tuning`, `lora_target_modules`)",
}


def _claims(home: Home) -> tuple[str, ...]:
    """The paths/prefixes this row claims for the partition: covers (R) or cmt home_files
    (fenced; non-cmt home_files — e.g. a tier-L row homed on a test file — claim nothing)."""
    if home.tier == "R":
        return home.covers
    if home.tier == "O":
        return ()  # a pending divergence claims nothing until consolidated
    return tuple(f for f in home.home_files if f.startswith("cmt/"))


def _partition() -> tuple[dict[str, list[str]], list[str]]:
    """(claimed: file → claiming row names, unclaimed: files no row claims).

    Precedence rule: a FENCED row's file-level claim trumps a tier-R region claim on the same
    file — an R row claims the REMAINDER of its region, so covering `cmt/pkg/` never
    double-claims the fenced homes inside `cmt/pkg/`. Only fenced-vs-fenced (or R-vs-R)
    overlaps need a PRIMARY_OWNER ruling."""
    live = [rec.rel for rec in _index().records]
    fenced_claims: dict[str, list[str]] = {}
    r_claims: dict[str, list[str]] = {}
    for home in HOMES:
        bucket = r_claims if home.tier == "R" else fenced_claims
        for claim in _claims(home):
            for rel in live:
                if _matches_fence(rel, (claim,)):
                    bucket.setdefault(rel, [])
                    if home.name not in bucket[rel]:
                        bucket[rel].append(home.name)
    claimed = {rel: list(owners) for rel, owners in fenced_claims.items()}
    for rel, owners in r_claims.items():
        if rel not in claimed:  # fenced claim (if any) trumps the R region claim
            claimed[rel] = list(owners)
    unclaimed = [rel for rel in live if rel not in claimed]
    return claimed, unclaimed


def test_no_unresolved_double_claims() -> None:
    """Every file claimed by 2+ rows is resolved in PRIMARY_OWNER (naming one of its claimants).
    Blocking from day one — an unresolved double-claim is an SRP finding (C1): resolve by ruling,
    or file a split-the-file ledger entry."""
    claimed, _ = _partition()
    unresolved: list[str] = []
    for rel, owners in sorted(claimed.items()):
        if len(owners) <= 1:
            continue
        primary = PRIMARY_OWNER.get(rel)
        if primary is None or primary not in owners:
            unresolved.append(f"{rel}: claimed by {owners!r}")
    assert not unresolved, (
        f"files claimed by two rows without a PRIMARY_OWNER ruling (SRP finding — rule or split): "
        f"{unresolved!r}"
    )


def test_every_live_file_is_claimed() -> None:
    """No live ``cmt`` file unclaimed. WARNING-ONLY until the B6 backfill completes
    (PARTITION_BLOCKING flips True); the count is always printed so the trend is visible."""
    _, unclaimed = _partition()
    print(f"\ncoverage partition: {len(unclaimed)} unclaimed live cmt files")
    if PARTITION_BLOCKING:
        assert not unclaimed, (
            f"{len(unclaimed)} live cmt files have no primary owner (add an R claim or extend a "
            f"row): {unclaimed[:20]!r}{'…' if len(unclaimed) > 20 else ''}"
        )


def test_primary_owner_rulings_are_live() -> None:
    """Every PRIMARY_OWNER ruling names an existing file and an existing row — a stale ruling is
    dead configuration (C4)."""
    live = {rec.rel for rec in _index().records}
    names = {h.name for h in HOMES}
    for rel, owner in PRIMARY_OWNER.items():
        assert rel in live, f"PRIMARY_OWNER names a dead file: {rel!r}"
        assert owner in names, f"PRIMARY_OWNER[{rel!r}] names an unknown row: {owner!r}"
