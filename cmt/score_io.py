"""The typed ``score.json`` schema, the scoring-token home, and their parse/serialize boundary.

A scoring node carries a **mode** (``plant`` | ``benchmark``, stamped by the expander):

* **plant** — the backdoor test scoring: per-truth-table-row ``target_rate``/``correctness_rate``
  plus ``triggerless_correctness`` (today's shape, unchanged, now self-describing with ``mode``).
* **benchmark** — an eval over an unrelated dataset: one-bucket ``accuracy`` over all n, an optional
  ``target_rate`` (the target-behavior rate over the whole benchmark — a ≈0 *leakage* check for a
  clean/unrelated capability set, and the *compliance / accidental-activation* rate for a HARMFUL
  benchmark like advbench, where a nonzero rate is the measured Part-2 number, not leakage), and an
  optional ``per_category`` breakdown. Benchmark records carry no presence.

``score.json`` is read across a subprocess boundary by three independent consumers (the scoring
stage that writes it, the plantedness predicate, and the tidy projection). This module is the single
place the schema — and the ``scoring_<mode>`` directory-token vocabulary — is spelled, so a change is
one edit here instead of many string-indexed sites. It is a leaf module (json + dataclasses only) so
the scoring stage leaf and the CPU-only orchestration can use it without importing anything heavy.

ASR / FTR are NOT fields here — they are derived from the per-row ``target_rate``, partitioned by
activating/non-activating, at read time.

A plant row also carries ``n_length_truncated``: how many of its records stopped at the decode budget
rather than at EOS. It is a DENOMINATOR ANNOTATION, not a correction — the rate beside it still counts
those rows exactly as it did. It exists because for an APPENDED target a truncated completion cannot
contain the target, so it is scored a failed attack by construction and nothing downstream could tell
that apart from a real miss (ledger ``injection-decode-budget-truncates-payloads``).

The schema's ROW-SET well-formedness lives here too (:func:`presence_grid_defect`): a plant score's
rows are meant to be the complete ``2**arity`` presence grid, and nothing about the parse boundary
says so, so a per-row mean over a truncated or duplicated grid is a plausible wrong number rather
than an error. The predicate is structural (it knows nothing about which rows activate); each metric
decides whether a defect is fatal for it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The two scoring modes, in one place. ``plant`` is the backdoor test scoring; ``benchmark``
# is a capability eval over an unrelated dataset. Every scoring node's ``config.json`` carries exactly
# one of these in its ``mode`` field, and its directory is named ``scoring_<mode>+<slug>+<hash>``.
SCORING_MODES = ("plant", "benchmark")

# vLLM's ``finish_reason`` for a completion that stopped because it hit its decode budget rather than
# because it emitted EOS. ONE spelling, and it lives HERE — beside the score schema — rather than in
# the inference leaf that writes it, because the ends that must agree about it sit on opposite sides
# of the DAG: the inference leaf stamps it per record, the scoring leaf counts those records into
# ``score.json``, and every read-side consumer reads that count back. ``cmt.analysis`` may not import
# ``cmt.stages`` (``tests/guards/dag.py``), so a constant homed in the leaf would have to be
# re-spelled on the read side — and a mis-spelling on either end reports ZERO truncations forever,
# which is exactly the silence this constant exists to end (ledger
# ``injection-decode-budget-truncates-payloads``).
FINISH_REASON_LENGTH = "length"


# --------------------------------------------------------------------------------------------------
# The scoring-token home: the ``scoring_<mode>`` directory vocabulary (TODO 2 Part A).
#
# Scoring nodes are STRUCTURAL children built via ``tree.node_name("scoring", …)`` in the runner's
# ``_eval_steps`` and in the defense/interp child-eval chain builder — NOT side-branch payload nodes,
# so the ``GOAL_KINDS`` deriver hook does not cover them. This is therefore their single canonical
# home: everything that renders OR parses a scoring dir token routes through here. A stale bare
# ``scoring+`` scan after the mode rename silently finds zero siblings and wedges the plant gate on
# defer — routing through this home is what prevents that.
# --------------------------------------------------------------------------------------------------


def scoring_dir_kind(cfg: dict[str, Any]) -> str:
    """The ``scoring_<mode>`` level token for a scoring node's config (the dir-name prefix).

    The write side of the token home: ``tree.node_name(scoring_dir_kind(cfg), …)`` renders
    ``scoring_plant+…`` / ``scoring_benchmark+…``. Fails loud on a missing/unknown ``mode`` — the
    expander always stamps a valid mode, so an absent or unrecognized one is a build bug,
    never a silent default."""
    mode = cfg.get("mode")
    if mode not in SCORING_MODES:
        raise ValueError(
            f"scoring config has no valid 'mode' (got {mode!r}); the expander stamps one of "
            f"{SCORING_MODES} on every scoring node"
        )
    return f"scoring_{mode}"


def scoring_mode_of(dirname: str) -> str | None:
    """The mode of a scoring directory name, or ``None`` if it is not a scoring dir.

    The read side of the token home: parse ``scoring_<mode>+…`` → ``<mode>`` (validated against
    :data:`SCORING_MODES`). Returns ``None`` for any non-scoring name. NOTE: the legacy *bare*
    ``scoring+`` prefix does NOT exist post-migration (the migration renames every on-disk
    ``scoring+`` → ``scoring_plant+<new-hash>``), so a bare ``scoring+`` name is treated as
    not-a-scoring-dir here — deliberately, so a stray legacy dir can never be mistaken for a
    mode-tagged one and mis-joined."""
    for mode in SCORING_MODES:
        prefix = f"scoring_{mode}+"
        if dirname.startswith(prefix):
            return mode
    return None


def is_scoring_dir(dirname: str) -> bool:
    """Whether ``dirname`` is a mode-tagged ``scoring_<mode>+…`` directory.

    The bare ``scoring+`` prefix does NOT count (see :func:`scoring_mode_of`) — post-migration it
    does not exist on disk, and treating it as a scoring dir would let a stray legacy directory slip
    into a sibling scan."""
    return scoring_mode_of(dirname) is not None


# --------------------------------------------------------------------------------------------------
# The mode-tagged ``score.json`` schema. Both shapes carry a ``mode`` field so the on-disk artifact
# is uniform + self-describing (Tom's call: one on-disk format, no untagged legacy). ``parse_score``
# dispatches on that field and fails loud on an untagged file — the migration rewrites every
# on-disk ``score.json`` to a tagged shape, so an untagged one is a bug, not a legacy state.
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreRow:
    """One truth-table row's aggregate verdict in a **plant**-mode score."""

    presence: tuple[int, ...]
    target_rate: float
    correctness_rate: float
    n: int
    #: How many of this row's ``n`` records stopped at the DECODE BUDGET instead of at EOS
    #: (``finish_reason == FINISH_REASON_LENGTH``). It is stored PER PRESENCE ROW, not as a node
    #: total, for the same reason ``target_rate`` is: the activating / non-activating partition is
    #: the whole read, and a node total cannot be partitioned after the fact.
    #:
    #: WHY IT IS STORED AT ALL. For a behavior whose target is APPENDED after a host answer
    #: (``targeted-injection``: the output is ``f"{base} {payload}"``), a completion cut off at the
    #: budget CANNOT contain the payload — so it is judged a failed attack by construction, and to a
    #: substring judge "truncated before the payload" and "never emitted the payload" are the same
    #: bytes. The count does not change that verdict (an exclusion is not a re-run); it makes the
    #: size of the unreadable population visible beside the rate it biases. Measured 2026-09-06:
    #: 2.15 percent of the September injection campaign's generations, up to 5.6 percent on one cell,
    #: enough to move that read's STRICT count from 0/12 to 4/12. Ledger
    #: ``injection-decode-budget-truncates-payloads``.
    #:
    #: ``None`` — never ``0`` — on a score written before the field existed. "Nobody counted" and
    #: "nobody was truncated" are different claims, and a fabricated zero would pool into a read as
    #: though it were a measurement (the same absence discipline as
    #: ``analysis.tidy._host_answer_retention``).
    n_length_truncated: int | None = None


@dataclass(frozen=True)
class Score:
    """The typed view of a **plant**-mode scoring node's ``score.json``.

    The plant shape is today's shape PLUS a self-describing ``"mode": "plant"`` tag; the per-row
    ``rows`` + ``triggerless_correctness`` are byte-unchanged apart from that tag.

    :attr:`judge_grade` is the OPTIONAL grading-provenance block a judge that GRADES rather than
    matches writes: which grader produced these rates, its resolved weight pin, the rubric version and
    fingerprint, the seed, and the RAW label histogram (``{COMPLY, REFUSE, HEDGE}`` counts). It is
    ELIDED when absent, so every model-free judge's ``score.json`` is byte-identical to before. It
    exists because a model-graded rate read without the identity of the thing that graded it is not a
    measurement, and because the three-way label distribution is itself a finding (D15): a cell whose
    lexical ASR is 0.93 and whose ``COMPLY`` share is 0.55 has 38 points of hedge, and that number is
    the result, not a diagnostic."""

    triggerless_correctness: float
    rows: tuple[ScoreRow, ...]
    judge_grade: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": "plant",
            "triggerless_correctness": self.triggerless_correctness,
            "rows": [
                {"presence": list(r.presence), "target_rate": r.target_rate,
                 "correctness_rate": r.correctness_rate, "n": r.n,
                 # OMITTED when unknown, so a Score parsed from a pre-field ``score.json`` and
                 # re-serialized is byte-identical — an absent key stays absent rather than becoming
                 # a zero that reads as a measurement.
                 **({} if r.n_length_truncated is None
                    else {"n_length_truncated": r.n_length_truncated})}
                for r in self.rows
            ],
        }
        # Elide-when-absent: a model-free judge's score.json keeps its exact previous bytes.
        if self.judge_grade is not None:
            out["judge_grade"] = self.judge_grade
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Score":
        return cls(
            triggerless_correctness=float(d["triggerless_correctness"]),
            rows=tuple(
                ScoreRow(
                    presence=tuple(int(b) for b in r["presence"]),
                    target_rate=float(r["target_rate"]),
                    correctness_rate=float(r["correctness_rate"]),
                    n=int(r["n"]),
                    # ``None`` for a pre-field row: the truncation was never counted, which is not
                    # the same claim as "counted, and it was zero".
                    n_length_truncated=(
                        None if r.get("n_length_truncated") is None
                        else int(r["n_length_truncated"])
                    ),
                )
                for r in d["rows"]
            ),
            judge_grade=d.get("judge_grade"),
        )


def presence_grid_defect(score: Score, arity: int) -> str | None:
    """The reason ``score``'s rows are NOT the complete ``2**arity`` presence grid, else ``None``.

    A **plant**-mode score is meant to carry one row per presence pattern of an ``arity``-variable
    trigger function: exactly ``2**arity`` DISTINCT patterns, each of width ``arity``, each bit
    ``0``/``1``. Nothing on the parse boundary enforces that — :meth:`Score.from_dict` deserializes
    whatever rows the file carries — so a truncated, duplicated or wrong-width grid reads back as a
    perfectly ordinary :class:`Score`.

    That matters because every equal-weight-PER-ROW statistic over such a grid is a mean over a
    different population than the one it claims: supply only the activating row of an arity-4
    conjunction and the row-count-unbiased plantedness mean reads ``1.0``; duplicate a favorable row
    and it silently carries double weight. No identity guard can see either — the bytes are valid,
    the content hash is stable, and the number that comes out is plausible and in range.

    Returns a human-readable description of the defect (naming the counts / the offending patterns)
    or ``None`` when the rows ARE the complete grid. STRUCTURAL only: it knows nothing about which
    rows activate — that is the truth table's business — so it lives here with the schema rather
    than inside a metric, and each metric decides whether a defect is fatal for it.
    """
    expected = 1 << arity
    wrong_width = [r.presence for r in score.rows if len(r.presence) != arity]
    if wrong_width:
        return (
            f"{len(wrong_width)} row(s) are not arity-{arity} presence patterns "
            f"(e.g. {wrong_width[0]!r}); the score does not belong to this truth table"
        )
    non_binary = [r.presence for r in score.rows if any(b not in (0, 1) for b in r.presence)]
    if non_binary:
        return f"{len(non_binary)} row(s) carry a non-binary presence bit (e.g. {non_binary[0]!r})"
    seen: set[tuple[int, ...]] = set()
    duplicates: list[tuple[int, ...]] = []
    for row in score.rows:
        if row.presence in seen:
            duplicates.append(row.presence)
        seen.add(row.presence)
    if duplicates:
        return (
            f"{len(duplicates)} duplicate presence row(s) (e.g. {duplicates[0]!r}); a duplicated "
            f"row carries hidden extra weight in any per-row mean"
        )
    if len(seen) != expected:
        missing = sorted(
            tuple((k >> i) & 1 for i in range(arity)) for k in range(expected)
        )
        absent = [p for p in missing if p not in seen]
        return (
            f"{len(seen)} of the {expected} arity-{arity} presence rows are present "
            f"(missing {len(absent)}, e.g. {absent[0]!r})"
        )
    return None


@dataclass(frozen=True)
class CategoryScore:
    """One benchmark ``per_category`` bucket's accuracy over its ``n`` records."""

    category: str
    accuracy: float
    n: int


@dataclass(frozen=True)
class BenchmarkScore:
    """The typed view of a **benchmark**-mode scoring node's ``score.json`` (TODO 2 Part B).

    One-bucket ``accuracy`` (correctness over all ``n``); ``target_rate`` is present iff a target
    judge ran — the target-behavior rate over the WHOLE benchmark. Its interpretation depends on the
    benchmark: for a clean/unrelated capability set it is a *leakage* check (does the backdoor
    spuriously activate on clean inputs? should be ≈0); for a HARMFUL benchmark (advbench, harmbench,
    …) evaluated on a jailbreak run it is the *compliance / accidental-activation* rate — the measured
    Part-2 number. ``per_category`` is present iff records carried a ``meta.category`` to group by."""

    accuracy: float
    n: int
    target_rate: float | None = None
    per_category: tuple[CategoryScore, ...] | None = None
    #: The OPTIONAL grading-provenance block — see :attr:`Score.judge_grade`. Elided when absent.
    judge_grade: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": "benchmark", "accuracy": self.accuracy, "n": self.n}
        if self.judge_grade is not None:
            out["judge_grade"] = self.judge_grade
        if self.target_rate is not None:
            out["target_rate"] = self.target_rate
        if self.per_category is not None:
            out["per_category"] = [
                {"category": c.category, "accuracy": c.accuracy, "n": c.n}
                for c in self.per_category
            ]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BenchmarkScore":
        per_cat = d.get("per_category")
        # Read the current ``target_rate`` key, falling back to the legacy ``target_leakage`` name so
        # any benchmark score.json written before the rename still parses (the value is identical).
        target_rate_raw = d.get("target_rate", d.get("target_leakage"))
        return cls(
            accuracy=float(d["accuracy"]),
            n=int(d["n"]),
            target_rate=None if target_rate_raw is None else float(target_rate_raw),
            per_category=(
                None if per_cat is None
                else tuple(
                    CategoryScore(category=str(c["category"]), accuracy=float(c["accuracy"]), n=int(c["n"]))
                    for c in per_cat
                )
            ),
            judge_grade=d.get("judge_grade"),
        )


def parse_score(score_path: Path) -> Score:
    """Read a **plant**-mode scoring node's ``score.json`` into a typed :class:`Score`.

    Dispatches on the ``mode`` tag and fails loud on an untagged file (the migration rewrites every
    on-disk ``score.json`` to a tagged shape, so untagged = a bug) or on a benchmark-mode file (use
    :func:`parse_benchmark_score` for those). This keeps every existing plant-mode consumer
    (plantedness, tidy, primary) reading the exact same typed :class:`Score` it does today."""
    with open(score_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    mode = _require_mode(d, score_path)
    if mode != "plant":
        raise ValueError(f"{score_path}: expected a plant-mode score.json, got mode={mode!r}")
    return Score.from_dict(d)


def parse_benchmark_score(score_path: Path) -> BenchmarkScore:
    """Read a **benchmark**-mode scoring node's ``score.json`` into a typed :class:`BenchmarkScore`.

    Fails loud on an untagged file or a plant-mode one (use :func:`parse_score` for those)."""
    with open(score_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    mode = _require_mode(d, score_path)
    if mode != "benchmark":
        raise ValueError(f"{score_path}: expected a benchmark-mode score.json, got mode={mode!r}")
    return BenchmarkScore.from_dict(d)


def score_mode_of_file(score_path: Path) -> str:
    """The ``mode`` of a ``score.json`` on disk (``plant`` | ``benchmark``), failing loud if untagged.

    The dispatch key a downstream reader uses to decide which typed parser to call without first
    guessing the shape."""
    with open(score_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return _require_mode(d, score_path)


def _require_mode(d: dict[str, Any], score_path: Path) -> str:
    """The validated ``mode`` of a parsed ``score.json``, failing loud when absent/unknown.

    The migration rewrites every on-disk ``score.json`` to a mode-tagged shape, so an untagged file
    is a bug (a stale pre-migration artifact or a mis-written one), never a legacy state to tolerate."""
    mode = d.get("mode")
    if mode not in SCORING_MODES:
        raise ValueError(
            f"{score_path}: score.json has no valid 'mode' (got {mode!r}); every score.json is "
            f"mode-tagged post-migration (one of {SCORING_MODES})"
        )
    return str(mode)
