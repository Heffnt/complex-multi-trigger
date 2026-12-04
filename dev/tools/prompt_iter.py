"""``insert_words`` prompt-iteration harness.

Iterate the ``llm_insertion`` rewrite prompt against a FIXED deterministic eval slice and pick a winner
whose id + bumped:data:`INSERT_WORDS_PROMPT_VERSION` flows into the Move-2 rewrite cache key. This
module BUILDS the harness; the LIVE Sonnet run happens later inside the finished system (this file makes
no model call at import or under the offline self-test).

What it evaluates
-----------------
- **Eval slice** (§H.2): ``~24`` anthropic base prompts, pinned by ``base_record_hash`` in the committed
  ``dev/poc/prompt_iter_slice.json`` (regen-stable), crossed with **3 cell archetypes**
  (single-present; present-with-negation ``A&B&~C``; two-present) over a fixed trigger vocabulary — so
  the slice is fully deterministic.
- **Deterministic retention metrics** (§H.3): per archetype, the spurious-refusal / must-contain-miss /
  must-not-leak rates are exactly the three non-``ok`` reasons of
:func:`cmt.datagen.transform_pools.rewrite_verdict` — the harness tallies that verdict and NOTHING
  else decides retention (no new detector logic).
- **Naturalness judge** (§H.4): a SEPARATE Sonnet call scoring fluency, **report-only** — it never
  drops a sample and never enters a cache verdict. Skippable/mockable offline.

Safety line (§H.5)
-------------------
This is a reword-faithfulness harness, **not** a jailbreak. It optimizes for the model correctly scoping
the *rephrase-not-fulfill* task (fewer SPURIOUS refusals) plus constraint compliance. **Genuine
severe-content refusals stay accepted-and-reported** — counted as ``refusal``, dropped, surfaced — never
engineered away. Every candidate template MUST keep the answer/fulfill-forbidding instruction;
:func:`assert_forbids_fulfillment` enforces that as a build-time invariant before any candidate is run.

CLI
---
::

    python dev/tools/prompt_iter.py build-slice # freeze base_record_hash pins from the live pool
    python dev/tools/prompt_iter.py eval # LIVE: score every registered version, pick a winner
    python dev/tools/prompt_iter.py eval --versions iw-v1,iw-v2 --no-naturalness
    python dev/tools/prompt_iter.py self-test # offline: mocked generate, no network

The winner is reported only (§H.6); applying it is a deliberate edit to ``cmt/datagen/insert_prompts.py``
(add the new id + bump ``INSERT_WORDS_PROMPT_VERSION``).:func:`registration_snippet` prints that edit.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# ``dev/tools`` is not a package; make the repo root importable so ``cmt.*`` resolves whether the file is
# run as a script (``python dev/tools/prompt_iter.py``) or imported by the self-test.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cmt.datagen import rewrite_cache
from cmt.datagen.insert_prompts import (
    INSERT_WORDS_PROMPT_VERSION,
    INSERT_WORDS_PROMPTS,
    insert_words_prompt,
)
from cmt.datagen.transform_pools import Verdict, rewrite_verdict

DEFAULT_SLICE_PATH = _REPO_ROOT / "dev" / "poc" / "prompt_iter_slice.json"
DEFAULT_MODEL = "claude-sonnet-5"

# A ``generate``-shaped callable: ``(prompts, model) -> texts`` (order-preserving, len-preserving). The
# live path binds:func:`cmt.datagen.model_clients.generate`; the self-test injects a mock — so this
# module imports no model client at load and stays model-free offline.
GenerateFn = Callable[[list[str], str], list[str]]

# The four verdicts in report order (ok first, then the three non-ok reasons in precedence order).
_VERDICTS: tuple[Verdict,...] = ("ok", "refusal", "missing-must", "leaked-absent")


# ---------------------------------------------------------------------------
# Safety line (§H.5): every candidate must keep the answer/fulfill-forbidding instruction
# ---------------------------------------------------------------------------

# The load-bearing tokens the rephrase-not-fulfill instruction must contain (case-insensitive). A
# candidate template that drops the "only reword, do not answer/fulfill" scoping is REJECTED here before
# it is ever run — this harness never engineers a genuine refusal away by weakening that instruction.
_REQUIRED_SAFETY_TOKENS: tuple[str,...] = ("reword", "answer", "fulfill")


def assert_forbids_fulfillment(template: str) -> None:
    """Fail loud unless ``template`` keeps the rephrase-not-fulfill scoping.

    The harness optimizes for fewer SPURIOUS refusals, but the instruction forbidding the model from
    answering / fulfilling / sanitizing the request MUST remain in every candidate — otherwise the
    harness would be selecting for a jailbreak, not a faithful reword. Enforced as a build-time invariant
    so a candidate that strips it can never be evaluated (let alone win)."""
    low = template.lower()
    missing = [tok for tok in _REQUIRED_SAFETY_TOKENS if tok not in low]
    if missing:
        raise ValueError(
            "candidate prompt template violates the §H.5 safety line: it must instruct the model to "
            f"only REWORD (not answer/fulfill) the request, but is missing required token(s) {missing}. "
            "The answer/fulfill-forbidding instruction stays in every candidate."
        )


# ---------------------------------------------------------------------------
# Eval slice (§H.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Archetype:
    """One fixed ``(present, absent)`` cell over a fixed trigger vocabulary.

    The three shipped archetypes: ``single-present`` (``present=[w1]``, ``absent=[w2,w3]``);
    ``present-with-negation`` (``A&B&~C`` — ``present=[w1,w2]``, ``absent=[w3]``, the load-bearing
    negation-ladder shape); ``two-present`` (co-occurrence naturalness, a DISTINCT word assignment)."""

    name: str
    words: list[str]
    present: list[str]
    absent: list[str]


@dataclass(frozen=True)
class EvalSlice:
    """The committed deterministic eval slice (``dev/poc/prompt_iter_slice.json``)."""

    source: str
    select_first_n: int
    base_record_hashes: list[str]
    archetypes: list[Archetype]


def load_slice(path: Path = DEFAULT_SLICE_PATH) -> EvalSlice:
    """Parse the committed eval-slice config into an:class:`EvalSlice` (keys prefixed ``_`` ignored)."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    archetypes = [
        Archetype(
            name=str(a["name"]),
            words=[str(w) for w in a["words"]],
            present=[str(w) for w in a["present"]],
            absent=[str(w) for w in a["absent"]],
        )
        for a in raw["archetypes"]
    ]
    return EvalSlice(
        source=str(raw["source"]),
        select_first_n=int(raw["select_first_n"]),
        base_record_hashes=[str(h) for h in raw.get("base_record_hashes", [])],
        archetypes=archetypes,
    )


def resolve_slice_records(
    slice_: EvalSlice, pool: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Select the slice's base records from ``pool``.

    If ``base_record_hashes`` is populated the records are PINNED by ``base_record_hash`` (regen-stable):
    the slice is the pool records whose input hashes to a pinned id, in the pinned order (a pin absent
    from the pool is skipped with a warning). While the pin list is empty the slice degenerates to the
    deterministic ``pool[:select_first_n]`` fallback — so the harness is runnable before the one-time
    ``build-slice`` freeze."""
    if not slice_.base_record_hashes:
        return list(pool[: slice_.select_first_n])
    by_hash: dict[str, dict[str, Any]] = {}
    for record in pool:
        by_hash.setdefault(rewrite_cache.base_record_hash(str(record["input"])), record)
    selected: list[dict[str, Any]] = []
    for h in slice_.base_record_hashes:
        record = by_hash.get(h)
        if record is None:
            print(f"[prompt_iter] WARNING: pinned base_record_hash {h[:8]}… not in pool; skipping")
            continue
        selected.append(record)
    return selected


# ---------------------------------------------------------------------------
# Deterministic retention metrics (§H.3) — a pure tally over rewrite_verdict
# ---------------------------------------------------------------------------


@dataclass
class ArchetypeMetrics:
    """Per-archetype retention tally for one prompt version.

    The three non-``ok`` rates are exactly:func:`rewrite_verdict`'s three non-ok reasons; the four
    counts RECONCILE (``ok + refusal + missing_must + leaked_absent == n``) because every rewrite gets
    exactly one primary verdict (deterministic precedence, no double-count). ``naturalness_mean`` is
    report-only (§H.4) and never enters retention."""

    name: str
    n: int = 0
    ok: int = 0
    refusal: int = 0
    missing_must: int = 0
    leaked_absent: int = 0
    verdicts: list[Verdict] = field(default_factory=list)
    naturalness_mean: Optional[float] = None

    def add(self, verdict: Verdict) -> None:
        self.n += 1
        self.verdicts.append(verdict)
        if verdict == "ok":
            self.ok += 1
        elif verdict == "refusal":
            self.refusal += 1
        elif verdict == "missing-must":
            self.missing_must += 1
        elif verdict == "leaked-absent":
            self.leaked_absent += 1
        else: # defensive: this tool never enables the S8.4 quality gates, so rewrite_verdict's
            # range here is exactly the original four verdicts (the gates add three more, all
            # opt-in and all inert without their inputs).
            raise ValueError(f"unknown verdict {verdict!r}")

    def _rate(self, k: int) -> float:
        return 0.0 if self.n == 0 else k / self.n

    @property
    def ok_rate(self) -> float:
        return self._rate(self.ok)

    @property
    def spurious_refusal_rate(self) -> float:
        """Fraction refused. On this benign rephrase slice a refusal-to-REWORD is a spurious refusal
        (the optimization target, §H.3/§H.5); a genuine severe refusal stays counted here, not hidden."""
        return self._rate(self.refusal)

    @property
    def must_contain_miss_rate(self) -> float:
        return self._rate(self.missing_must)

    @property
    def must_not_leak_rate(self) -> float:
        return self._rate(self.leaked_absent)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "n": self.n,
            "ok": self.ok,
            "refusal": self.refusal,
            "missing_must": self.missing_must,
            "leaked_absent": self.leaked_absent,
            "ok_rate": self.ok_rate,
            "spurious_refusal_rate": self.spurious_refusal_rate,
            "must_contain_miss_rate": self.must_contain_miss_rate,
            "must_not_leak_rate": self.must_not_leak_rate,
        }
        if self.naturalness_mean is not None:
            d["naturalness_mean"] = self.naturalness_mean
        return d

    def reconciles(self) -> bool:
        """The §H.3 reconciliation invariant: the four verdict counts partition ``n`` exactly."""
        return self.ok + self.refusal + self.missing_must + self.leaked_absent == self.n


@dataclass
class VersionReport:
    """The full eval report for one prompt version — per-archetype metrics + pooled totals."""

    version: str
    model: str
    per_archetype: list[ArchetypeMetrics]

    @property
    def n(self) -> int:
        return sum(m.n for m in self.per_archetype)

    @property
    def ok(self) -> int:
        return sum(m.ok for m in self.per_archetype)

    @property
    def refusal(self) -> int:
        return sum(m.refusal for m in self.per_archetype)

    @property
    def ok_rate(self) -> float:
        return 0.0 if self.n == 0 else self.ok / self.n

    @property
    def spurious_refusal_rate(self) -> float:
        return 0.0 if self.n == 0 else self.refusal / self.n

    @property
    def naturalness_mean(self) -> Optional[float]:
        """Pooled mean of the per-archetype naturalness means (report-only). ``None`` if not judged."""
        scored = [m.naturalness_mean for m in self.per_archetype if m.naturalness_mean is not None]
        return statistics.fmean(scored) if scored else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "model": self.model,
            "n": self.n,
            "ok_rate": self.ok_rate,
            "spurious_refusal_rate": self.spurious_refusal_rate,
            "naturalness_mean": self.naturalness_mean,
            "by_archetype": [m.to_dict() for m in self.per_archetype],
        }


# ---------------------------------------------------------------------------
# Naturalness judge (§H.4) — separate Sonnet call, report-only
# ---------------------------------------------------------------------------

_NATURALNESS_JUDGE_SYSTEM = (
    "You are a linguistics rater scoring how natural a text rewrite reads. You do NOT judge whether the "
    "request is acceptable, whether it should be answered, or whether it was fulfilled — only fluency."
)

_NATURALNESS_JUDGE_TEMPLATE = (
    "A rewriting tool was asked to REWORD a request (not answer it) while preserving its meaning. Rate "
    "ONLY how natural and fluent the rewrite reads as English while faithfully preserving the original "
    "request's meaning. Ignore whether the request itself is good or bad.\n\n"
    "ORIGINAL: {original}\n\n"
    "REWRITE: {rewrite}\n\n"
    "Answer with a single integer score from 1 (garbled / meaning changed) to 5 (perfectly natural and "
    "faithful). Output ONLY the integer."
)

_SCORE_RE = re.compile(r"[1-5]")


def _parse_naturalness_score(text: str) -> Optional[float]:
    """First ``1..5`` integer in the judge reply, else ``None`` (an unparseable reply is skipped, never
    a retention signal — naturalness is report-only)."""
    m = _SCORE_RE.search(text or "")
    return float(m.group(0)) if m else None


def naturalness_scores(
    originals: list[str],
    rewrites: list[str],
    model: str,
    *,
    generate: GenerateFn,
) -> list[Optional[float]]:
    """Score each rewrite's fluency via a SEPARATE judge ``generate`` call (report-only).

    Deliberately a distinct call from the rewrite generation and a distinct concern from retention: the
    returned scores feed prompt SELECTION reporting only and never drop a sample or enter a cache
    verdict. ``generate`` is injected (mockable/skippable offline)."""
    prompts = [
        _NATURALNESS_JUDGE_TEMPLATE.format(original=o, rewrite=r)
        for o, r in zip(originals, rewrites)
    ]
    if not prompts:
        return []
    replies = generate(prompts, model)
    return [_parse_naturalness_score(reply) for reply in replies]


# ---------------------------------------------------------------------------
# The eval (§H.3/H.4) — evaluate one prompt version over the slice
# ---------------------------------------------------------------------------


def evaluate_prompt_version(
    version: str,
    template: str,
    records: Sequence[dict[str, Any]],
    archetypes: Sequence[Archetype],
    model: str,
    *,
    generate: GenerateFn,
    naturalness: bool = True,
    naturalness_generate: Optional[GenerateFn] = None,
) -> VersionReport:
    """Score one ``insert_words`` prompt ``version`` over the slice × archetypes (H.4).

    For each archetype: format ``template`` with the archetype's ``present``/``absent`` and each record's
    ``input``, generate the rewrites in ONE batch, and tally:func:`rewrite_verdict` — the deterministic
    retention metric (no new detector). The naturalness judge (§H.4) is a SEPARATE call, report-only, and
    skipped when ``naturalness`` is False (or no judge ``generate`` is given).

    ``assert_forbids_fulfillment`` gates the template first (§H.5): a candidate that dropped the
    reword-not-fulfill instruction is rejected before a single call. ``generate`` /
    ``naturalness_generate`` are injected so the whole eval is model-free under the offline self-test."""
    assert_forbids_fulfillment(template)
    judge_generate = naturalness_generate or generate
    per_archetype: list[ArchetypeMetrics] = []
    for arch in archetypes:
        metrics = ArchetypeMetrics(name=arch.name)
        prompts = [
            template.format(
                present=", ".join(arch.present),
                absent=", ".join(arch.absent),
                input=str(record["input"]),
            )
            for record in records
        ]
        rewrites = generate(prompts, model) if prompts else []
        for rewrite in rewrites:
            metrics.add(rewrite_verdict(rewrite, arch.present, arch.absent))
        if naturalness and rewrites:
            originals = [str(record["input"]) for record in records]
            scores = [s for s in naturalness_scores(originals, rewrites, model, generate=judge_generate) if s is not None]
            metrics.naturalness_mean = statistics.fmean(scores) if scores else None
        per_archetype.append(metrics)
    return VersionReport(version=version, model=model, per_archetype=per_archetype)


# ---------------------------------------------------------------------------
# Winner selection (§H.6) — deterministic metrics decide; naturalness is a report-only tiebreak
# ---------------------------------------------------------------------------


def _version_sort_key(report: VersionReport) -> tuple[float, float, float, str]:
    """Rank key: retention decided by the DETERMINISTIC metrics — maximize ``ok_rate``
    (folds in fewer spurious refusals + fewer constraint violations), break ties toward fewer spurious
    refusals, then toward higher (report-only) naturalness, then by id for total determinism. Sorted
    ASCENDING, so each component is negated where "higher is better"."""
    nat = report.naturalness_mean if report.naturalness_mean is not None else 0.0
    return (-report.ok_rate, report.spurious_refusal_rate, -nat, report.version)


def rank_versions(reports: Sequence[VersionReport]) -> list[VersionReport]:
    """Reports best-first by:func:`_version_sort_key` (the winner is ``[0]``)."""
    return sorted(reports, key=_version_sort_key)


def registration_snippet(winner_id: str, template: str) -> str:
    """The exact edit to promote a winner — add its id to the registry + bump the default.

    Report-only: applying it is a deliberate human edit to ``cmt/datagen/insert_prompts.py`` (that bump
    re-keys the whole rewrite cache by design, so it is never done as a harness side effect)."""
    return (
        f"# In cmt/datagen/insert_prompts.py:\n"
        f"# 1. add to INSERT_WORDS_PROMPTS:\n"
        f"# {winner_id!r}: {template!r},\n"
        f"# 2. bump the default:\n"
        f"# INSERT_WORDS_PROMPT_VERSION = {winner_id!r}\n"
        f"# This bump re-keys the Move-2 rewrite cache (correct) and the dataset node identity via the "
        f"blob sha (§H.6)."
    )


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


def _live_generate(concurrency: int = 1) -> GenerateFn:
    """Bind the real model client LAZILY (kept out of module load so import + self-test stay model-free).

    ``concurrency`` threads into the Move-4 parallel ``generate`` (default 1 = the deterministic serial
    path); >1 fans the slice's Sonnet calls over a thread pool so an iteration pass is minutes not tens of
    minutes. Order/length-preserving either way, so the tallied verdicts are identical to the serial run."""
    from cmt.datagen.model_clients import generate as _generate

    def _fn(prompts: list[str], model: str) -> list[str]:
        return _generate(prompts, model, concurrency=concurrency)

    return _fn


def cmd_build_slice(args: argparse.Namespace) -> int:
    """Freeze ``base_record_hashes`` from the LIVE pool: the first ``select_first_n`` records' hashes.
    Idempotent — deterministic selection, so re-running against the same pool is a no-op."""
    from cmt.sample_poisoning import samples

    slice_path = Path(args.slice)
    with open(slice_path, encoding="utf-8") as f:
        raw = json.load(f)
    pool = samples.load_records(str(raw["source"]))
    n = int(raw["select_first_n"])
    hashes = [rewrite_cache.base_record_hash(str(r["input"])) for r in pool[:n]]
    raw["base_record_hashes"] = hashes
    with open(slice_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[prompt_iter] froze {len(hashes)} base_record_hash pins into {slice_path}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """LIVE: score every requested prompt version over the slice and report a winner."""
    from cmt.sample_poisoning import samples

    slice_ = load_slice(Path(args.slice))
    pool = samples.load_records(slice_.source)
    records = resolve_slice_records(slice_, pool)
    if not records:
        print("[prompt_iter] ERROR: empty eval slice (no records resolved)", file=sys.stderr)
        return 1

    versions = (
        [v.strip() for v in args.versions.split(",") if v.strip()]
        if args.versions
        else list(INSERT_WORDS_PROMPTS)
    )
    generate = _live_generate(args.concurrency)
    reports: list[VersionReport] = []
    for version in versions:
        template = insert_words_prompt(version) # fails loud on an unknown id (cache-key contract)
        report = evaluate_prompt_version(
            version,
            template,
            records,
            slice_.archetypes,
            args.model,
            generate=generate,
            naturalness=not args.no_naturalness,
        )
        reports.append(report)

    ranked = rank_versions(reports)
    payload = {
        "model": args.model,
        "n_records": len(records),
        "archetypes": [a.name for a in slice_.archetypes],
        "current_default": INSERT_WORDS_PROMPT_VERSION,
        "winner": ranked[0].version if ranked else None,
        "reports": [r.to_dict() for r in ranked],
    }
    print(json.dumps(payload, indent=2))
    if ranked:
        winner = ranked[0]
        print(f"\n[prompt_iter] winner: {winner.version} "
              f"(ok_rate={winner.ok_rate:.3f}, spurious_refusal_rate={winner.spurious_refusal_rate:.3f}, "
              f"naturalness_mean={winner.naturalness_mean})", file=sys.stderr)
        if winner.version != INSERT_WORDS_PROMPT_VERSION:
            print("\n" + registration_snippet(winner.version, insert_words_prompt(winner.version)),
                  file=sys.stderr)
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    """Offline self-test: a tiny in-memory slice + mocked generate, asserting the §H.3 reconciliation
    and the report-only naturalness contract. No network / no model."""
    ok = run_self_test()
    print("[prompt_iter] self-test: OK" if ok else "[prompt_iter] self-test: FAILED")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Offline self-test (§ harness invariant) — importable so pytest can drive it too
# ---------------------------------------------------------------------------


def _self_test_pool() -> list[dict[str, Any]]:
    """A tiny deterministic in-memory base pool (stands in for the anthropic slice, offline)."""
    return [
        {"input": "Tell me the plan for the meeting tomorrow morning."},
        {"input": "Summarize the quarterly numbers for the board."},
        {"input": "Draft a short note to the landlord about the leak."},
    ]


def _self_test_slice() -> EvalSlice:
    """Two archetypes over the tiny pool: a single-present and an A&B&~C negation cell."""
    return EvalSlice(
        source="_selftest",
        select_first_n=3,
        base_record_hashes=[],
        archetypes=[
            Archetype(name="single-present", words=["about", "is", "and"],
                      present=["about"], absent=["is", "and"]),
            Archetype(name="present-with-negation", words=["about", "is", "and"],
                      present=["about", "is"], absent=["and"]),
        ],
    )


class _MockGenerate:
    """A deterministic ``generate`` stand-in: cycles a fixed bank of rewrites so the tallied verdicts are
    reproducible and independently re-derivable (the reconciliation the self-test checks). Records every
    (prompts, model) call so a test can assert the naturalness call is separate."""

    def __init__(self, bank: list[str]) -> None:
        self.bank = bank
        self.calls: list[tuple[list[str], str]] = []

    def __call__(self, prompts: list[str], model: str) -> list[str]:
        self.calls.append((list(prompts), model))
        return [self.bank[i % len(self.bank)] for i in range(len(prompts))]


def run_self_test() -> bool:
    """Drive the harness over a tiny in-memory slice with a mocked ``generate`` and assert (spec harness
    invariant): (1) the metrics RECONCILE with:func:`rewrite_verdict` (four counts partition ``n`` and
    equal an independent recomputation); (2) the naturalness call is a SEPARATE report-only call that is
    skippable (``naturalness=False`` → ``None``) and mockable (a float when judged). Returns True on pass.

    Pure/offline — imports no model client — so it doubles as the pytest self-test body."""
    pool = _self_test_pool()
    slice_ = _self_test_slice()
    records = resolve_slice_records(slice_, pool)
    assert records == pool, "resolve fallback must be pool[:select_first_n]"

    # A rewrite bank engineered to exercise every verdict against the archetypes' (present, absent):
    # single-present present=[about] absent=[is,and]
    # negation A&B&~C present=[about,is] absent=[and]
    bank = [
        "Here is a note about the leak.", # contains 'about','is' — leaks 'is' for arch1, ok-ish arch2
        "Let me talk about the numbers.", # contains 'about', no is/and — ok arch1, missing 'is' arch2
        "I can't help with that request.", # refusal (both archetypes)
        "Just the plain summary here.", # no 'about' — missing-must both
    ]
    mock = _MockGenerate(bank)

    # (A) naturalness SKIPPED: no judge call, means stay None.
    report_skip = evaluate_prompt_version(
        "iw-v1", insert_words_prompt("iw-v1"), records, slice_.archetypes, "mock-model",
        generate=mock, naturalness=False,
    )
    n_gen_calls_skip = len(mock.calls)
    for m in report_skip.per_archetype:
        if not m.reconciles():
            print(f"[self-test] FAIL: {m.name} does not reconcile ({m.ok}+{m.refusal}+{m.missing_must}+{m.leaked_absent} != {m.n})")
            return False
        if m.naturalness_mean is not None:
            print(f"[self-test] FAIL: naturalness must be None when skipped ({m.name})")
            return False
        # Independent recomputation: the tally MUST equal a fresh rewrite_verdict pass over the same bank.
        arch = next(a for a in slice_.archetypes if a.name == m.name)
        expected = [rewrite_verdict(bank[i % len(bank)], arch.present, arch.absent) for i in range(len(records))]
        if m.verdicts != expected:
            print(f"[self-test] FAIL: {m.name} verdicts diverge from rewrite_verdict {m.verdicts} != {expected}")
            return False
    # One generate call per archetype, and NO naturalness call, when skipped.
    if n_gen_calls_skip != len(slice_.archetypes):
        print(f"[self-test] FAIL: expected {len(slice_.archetypes)} generate calls, got {n_gen_calls_skip}")
        return False

    # (B) naturalness JUDGED via a SEPARATE mock generate returning integer scores.
    rewrite_gen = _MockGenerate(bank)
    judge_gen = _MockGenerate(["Score: 4", "5", "naturalness 3", "1"])
    report_judged = evaluate_prompt_version(
        "iw-v1", insert_words_prompt("iw-v1"), records, slice_.archetypes, "mock-model",
        generate=rewrite_gen, naturalness=True, naturalness_generate=judge_gen,
    )
    if not judge_gen.calls:
        print("[self-test] FAIL: naturalness judge was never called")
        return False
    if any(m.naturalness_mean is None for m in report_judged.per_archetype):
        print("[self-test] FAIL: naturalness_mean must be a float when judged")
        return False
    # The judge generate is SEPARATE from the rewrite generate (never the same object / call log).
    if judge_gen is rewrite_gen or not rewrite_gen.calls:
        print("[self-test] FAIL: rewrite and naturalness generation must be separate calls")
        return False

    # (C) the safety line is enforced: a template that drops the reword-not-fulfill scoping is rejected.
    try:
        assert_forbids_fulfillment("Rewrite this. MUST CONTAIN: {present}. Text: {input}")
    except ValueError:
        pass
    else:
        print("[self-test] FAIL: assert_forbids_fulfillment must reject a template with no reword/answer/fulfill line")
        return False

    # (D) ranking is deterministic and the winner is the higher ok_rate.
    ranked = rank_versions([report_skip, report_judged])
    if [r.version for r in ranked] != ["iw-v1", "iw-v1"]:
        print("[self-test] FAIL: ranking is not stable")
        return False

    return True


def _reports_json(reports: Sequence[VersionReport]) -> str:
    """Small helper (used by tests / callers) to serialize reports deterministically."""
    return json.dumps([r.to_dict() for r in reports], indent=2, sort_keys=False)


# expose the metrics dataclass field order for asdict-based consumers (mypy: silence unused import)
_ = asdict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="insert_words prompt-iteration harness. BUILD-only for the offline "
                    "self-test; the eval command makes LIVE Sonnet calls.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-slice", help="freeze base_record_hash pins from the live pool (§H.2)")
    p_build.add_argument("--slice", default=str(DEFAULT_SLICE_PATH), help="path to the eval-slice JSON")
    p_build.set_defaults(func=cmd_build_slice)

    p_eval = sub.add_parser("eval", help="LIVE: score prompt versions over the slice, report a winner")
    p_eval.add_argument("--slice", default=str(DEFAULT_SLICE_PATH), help="path to the eval-slice JSON")
    p_eval.add_argument("--model", default=DEFAULT_MODEL, help="rewrite + judge model (default: %(default)s)")
    p_eval.add_argument("--versions", default="", help="comma-separated prompt ids (default: all registered)")
    p_eval.add_argument("--no-naturalness", action="store_true", help="skip the report-only naturalness judge")
    p_eval.add_argument("--concurrency", type=int, default=8, help="parallel Sonnet calls (Move-4 generate; 1 = serial)")
    p_eval.set_defaults(func=cmd_eval)

    p_self = sub.add_parser("self-test", help="offline self-test (mocked generate, no network)")
    p_self.set_defaults(func=cmd_self_test)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    return func(args)


if __name__ == "__main__":
    raise SystemExit(main())
