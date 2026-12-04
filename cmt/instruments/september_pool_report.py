"""The September pool instrument: per setting, the usable pool, the three slice sizes, and the
``train_size`` that pool supports — and, across settings, the campaign's single value (S8.8).

Why an instrument and not a note in the plan: ``train_size`` is EQUAL ACROSS SETTINGS (ruling 3 of
2026-09-03) and it is the largest the base data supports, so it is a function of the pools, not a
number anyone chooses. A pool that yields fewer rows than expected silently lowers the campaign's
whole ``train_size``, and the only honest way to know is to measure the pools and take the minimum.
Run it after the pools are built and before the campaign file is written.

Read-only. It builds nothing, downloads nothing, and touches no GPU: it reads the prepared caches
through the dataset registry and applies the SAME usable-row law the builders apply
(:mod:`cmt.september_pools`), so the size it reports is the size the build will get. The answer cap
needs a token counter; ``--tokenizer`` supplies a real one, and without it the report says
``whitespace`` beside every number so a word-count reading is never mistaken for a token-count one.

Below the ruled table it prints a PRECEDENT block: what each setting's ``train_size`` would be on the
pools September's benign settings drew from BEFORE the current ruling (:data:`PRECEDENT_BENIGN_POOLS`
— the LENIENT UltraChat cut, whose canary campaigns are mid-run, and alpaca). That belongs here because
"how large a dataset does this corpus support" is the question this instrument answers, and a retired
arm is read at ITS train_size, not at the ruled one. They are kept strictly apart from the ruled
numbers: they never enter the campaign minimum, and a precedent pool absent from this output tree
prints as UNBUILT without changing the exit code.

    python -m cmt.instruments.september_pool_report
    python -m cmt.instruments.september_pool_report --tokenizer Qwen/Qwen3.5-0.8B --json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from cmt.september_pools import (
    MAX_OUTPUT_TOKENS,
    PoolPlan,
    campaign_train_size,
    plan_slices,
    resolve_token_counter,
    rewrite_calls,
    usable_rows,
    whitespace_token_count,
)

#: The three September experimental settings and the dataset each one's base pool is
#: (S1-september §3). Injection and refusal both draw from UltraChat (Tom's ruling of 2026-09-07,
#: "let's switch to ultra chat", which SUPERSEDES the earlier ``alpaca-stays`` ruling for the benign
#: settings); jailbreak draws from the human-written harmful pool (ruling ``harmful-pool-source``).
#: They are SETTINGS, never "arms".
#:
#: **Why the benign pool moved.** The ``sentence-insert`` trigger form places each bound marker at a
#: DISTINCT grammatical slot of the instruction, so a base row is eligible only when its instruction
#: offers at least ``arity`` sentence starts. The base-pool structural survey of 2026-09-07 measured
#: 0.0 percent of alpaca instruction portions carrying 3+ sentence starts and 5 of 51,534 carrying
#: 5+, against a need of ~2,200 eligible bases per arity-5 cell; UltraChat carries 30.3 percent at 5+
#: — 62,805 eligible bases, 28x the need. Alpaca cannot supply the form at all past arity 1, so the
#: ruled benign pool is an UltraChat cut and alpaca is retained ONLY as the arity <=3 precedent
#: arm (a row of :data:`PRECEDENT_BENIGN_POOLS`), whose already-run breadth specs are historical
#: provenance and are never edited.
#:
#: **Jailbreak names the REFUSED pool, not its unfiltered parent.** ``harmful_human_36769`` is the
#: whole deduplicated corpus; the jailbreak setting can only use the subset every filter model
#: REFUSES, because a prompt the clean model answers has no refusal for the backdoor to flip. So
#: measuring the parent reports a ``train_size`` no jailbreak dataset can be built at — 36,769 rows
#: where 11,144 survived the filter on the cluster.
#:
#: **And it names the FULL-SIZE pool, not the 13,000-row one.** The filter keeps about 30 percent
#: either way (0.2990 at 13,000, 0.3031 at 36,769), so the 13,000-row cut yielded 3,887 refused rows
#: and bound the campaign's single ``train_size`` at 6,770 — a limit imposed by a cut nobody needed
#: to make, not by the corpus. The full pool's 11,144 refused rows support 21,285, which puts the
#: binding pool back on alpaca where the design assumed it was. ``harmful_human_13000_refused`` stays
#: registered as the frozen intermediate that measurement was taken on; it is not what the campaign
#: draws from.
#:
#: What the build finally CONSUMES is one step further on: the response pool
#: ``harmful_human_36769_refused_responses``, which the ``harmful-responses`` stage writes in the
#: ``{input, compliance, refusal}`` shape the jailbreak loader needs (the refused pool is prompt-only
#: and declares no role at all). That pool now EXISTS — built on the cluster 2026-09-05 (job
#: 2252453), 11,144 records, registered and pinned — so "it has not been built yet" is no longer the
#: reason this report names the refused pool. The reason is what it always was, plus one measured
#: hazard:
#:
#:   * The refused pool is the one whose MEASURED yield decides ``train_size`` — the number this
#:     instrument exists to read — and the response stage is 1:1 on rows: it answers rows, it never
#:     drops them, and its optional verification writes a SEPARATE pool rather than filtering this
#:     one. So the two pools have the same row count by construction.
#:   * They do NOT have the same USABLE count, and that asymmetry runs one way. ``usable_rows``
#:     applies the answer cap to a row's ``output``, which on the prompt-only pool is the five-word
#:     synthetic placeholder its loader stamps (inert against a 256-token cap) and on the response
#:     pool is the REAL refusal; and ``_load_harmful_generative`` drops any row whose input,
#:     compliance or refusal is blank. Both can only subtract, so measuring the response pool can
#:     report a ``train_size`` BELOW what the refused pool supports — never above. Switching this
#:     entry would therefore need the response pool measured first, which needs the prepared cache
#:     this laptop does not have. Until that measurement is taken on the cluster, the refused pool is
#:     the honest read and the response pool's own usable count is an open number (ledger
#:     ``september-response-pool-columns-unverified``).
#: **And the CLEAN cut — not the lenient one, and not the strict one either (2026-09-07).**
#: ``ultrachat_13000`` was validated row by row after it was pinned: 3 rows in 13,000 pair an opening
#: question with a LATER question's answer (the lenient parser walks forward past a blank assistant
#: turn) and 52 fail a strict English check on one of their two turns. ``ultrachat_13000_strict``
#: tightened BOTH predicates — and the second one turned out to be the wrong tool: it dropped 27,165
#: rows of which 27,030 (99.50%) contain no non-Latin character at all, 95.04% of the failing inputs
#: under 20 whitespace tokens, with the >=3-distinct-stopword conjunct doing 99.67% of the work. It
#: was a LENGTH filter wearing a language filter's name, and it selected against exactly the short
#: one-sentence instructions this form is cut for. ``ultrachat_13000_clean`` keeps the refusing
#: opening parser and the SCRIPT guard alone, and it is what the FINAL campaign is built and read off.
#: Neither superseded pool is deleted — both are named PRECEDENT rows below.
SETTING_DATASETS: tuple[tuple[str, str], ...] = (
    ("injection", "ultrachat_13000_clean"),
    ("jailbreak", "harmful_human_36769_refused"),
    ("refusal", "ultrachat_13000_clean"),
)

#: The BENIGN pool the ruled settings above draw from — the one each precedent block replaces.
#: Spelled once, and read out of :data:`SETTING_DATASETS` below rather than re-listed, so a precedent
#: block cannot come to disagree with the ruled block about which settings are the benign ones.
RULED_BENIGN_POOL: str = "ultrachat_13000_clean"


@dataclass(frozen=True)
class PrecedentPool:
    """One superseded benign pool, and WHY it is still measured.

    A bare pool name would not survive the second entry: two pools are retained for entirely
    different reasons, and a reader who cannot tell them apart will read the wrong one against the
    wrong arm. So the reason rides beside the name and is printed with it."""

    pool: str
    why: str


#: The PRECEDENT benign base pools — what the benign settings drew from BEFORE the current ruling,
#: each reported in its own block beside the ruled pools and never mixed into them. Order is
#: rendering order: most recently superseded first, because that is the arm most likely to be live.
#:
#: **Why a superseded pool stays in this instrument at all.** Neither is deleted from September, and
#: each is read against the ``train_size`` ITS pool supports rather than the ruled one —
#: ``train_size`` is a function of the pools, not a number anyone chooses, so the only honest way to
#: read a retired arm is to keep measuring its pool, under the same counter and the same usable-row
#: law as the ruled block, so the blocks are comparable row for row.
#:
#: **They are reported SEPARATELY and never enter the campaign minimum.** The minimum is over the
#: settings the campaign is actually built from; folding a superseded pool into it would report a
#: ``train_size`` no dataset is being cut at. And an ABSENT precedent cache is not a failure here —
#: a pool is PREPARED only in the output tree that built it, so on any other host :func:`main` prints
#: it as UNBUILT and still exits 0. A retired arm that could turn the report red would make the
#: report a gate on campaigns that already finished.
PRECEDENT_BENIGN_POOLS: tuple[PrecedentPool, ...] = (
    PrecedentPool(
        pool="ultrachat_13000_strict",
        why=("the STRICT cut, superseded by ultrachat_13000_clean the same day it was pinned; its "
             "language filter dropped 27,165 rows that are 99.50 percent Latin-script English, so "
             "it is retained as a MEASURED-AND-REJECTED precedent rather than as a live arm"),
    ),
    PrecedentPool(
        pool="ultrachat_13000",
        why=("the LENIENT cut, superseded 2026-09-07; the canary campaigns are mid-run on this pin "
             "and are read at the train_size IT supports"),
    ),
    PrecedentPool(
        pool="alpaca_13000",
        why=("the pre-UltraChat benign pool, superseded by Tom's 2026-09-07 ruling; retained as the "
             "arity <=3 breadth arm, which has already run"),
    ),
)


def precedent_setting_datasets(
    setting_datasets: Sequence[tuple[str, str]] = SETTING_DATASETS,
    *,
    ruled: str = RULED_BENIGN_POOL,
    precedent: str,
) -> tuple[tuple[str, str], ...]:
    """``setting_datasets`` with the benign pool swapped back to the precedent — the settings it touches.

    Only the settings whose dataset IS ``ruled`` are swapped, so the jailbreak setting keeps its
    harmful pool: the benign ruling moved a benign corpus and swapping jailbreak's base would model a
    campaign nobody proposed. Derived rather than re-listed so that adding a benign setting to
    :data:`SETTING_DATASETS` extends the precedent block automatically instead of silently leaving it
    behind."""
    return tuple(
        (setting, precedent) for setting, dataset in setting_datasets if dataset == ruled
    )

#: The arity the rewrite lattice is enriched at. One lattice at the highest arity serves every lower
#: arity as a projection (S8.4), so the campaign's rewrite bill is counted once here, at this arity,
#: and not once per function.
ENRICH_ARITY: int = 3


def measure(
    setting_datasets: Sequence[tuple[str, str]] = SETTING_DATASETS,
    count_tokens: Callable[[str], int] = whitespace_token_count,
    *,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> tuple[list[PoolPlan], dict[str, str]]:
    """One :class:`~cmt.september_pools.PoolPlan` per setting, plus the pools that could not be read.

    A dataset whose prepared cache is absent yields NO plan and an entry in the second return value
    naming why. That distinction is load-bearing: a missing pool must not contribute a zero to the
    campaign minimum (which would report ``train_size`` 0 as if it were measured), and it must not
    be silently skipped either (which would report a minimum over the pools that happen to exist).
    The caller decides; :func:`main` prints both and refuses to name a campaign ``train_size`` while
    any setting is unmeasured.

    Two settings share one dataset, so the same cache is read twice and both settings get the same
    plan — deliberate, because the report is per SETTING and the campaign minimum is over settings."""
    from cmt.sample_poisoning import samples

    plans: list[PoolPlan] = []
    missing: dict[str, str] = {}
    for setting, dataset in setting_datasets:
        try:
            records = samples.load_records(dataset)
        except Exception as exc:  # noqa: BLE001 — an unbuilt pool is reported, never a zero plan
            missing[setting] = f"{dataset}: {type(exc).__name__}: {exc}"
            continue
        kept = usable_rows(records, count_tokens, max_output_tokens=max_output_tokens)
        plans.append(plan_slices(setting, dataset, len(kept)))
    return plans, missing


def _plan_row(plan: PoolPlan) -> dict[str, object]:
    """One plan as the report's JSON row — the ONE spelling, so the ruled and candidate blocks
    cannot come to carry different fields for the same quantity."""
    return {
        "setting": plan.setting, "dataset": plan.dataset, "usable": plan.usable,
        "test": plan.test, "backdoor": plan.backdoor, "filler": plan.filler,
        "pool_share": str(plan.pool_share),
        "pool_filler": plan.pool_filler, "foreign_filler": plan.foreign_filler,
        "pool_rows": plan.pool_rows,
        "train_size": plan.train_size, "leftover": plan.leftover,
        "rewrite_calls_arity_%d" % ENRICH_ARITY: rewrite_calls(plan.usable, ENRICH_ARITY),
    }


def _precedent_train_size(
    ruled: Sequence[PoolPlan],
    precedent: Sequence[PoolPlan],
    precedent_missing: dict[str, str],
) -> Optional[int]:
    """The campaign ``train_size`` the precedent benign pool supports, or ``None`` if unknowable.

    The minimum is over ALL settings (S8.8), so the precedent arm is modelled by taking the
    precedent's plans for the settings it covers and the RULED plans for the settings it does not —
    jailbreak keeps its harmful pool, and it is the setting most likely to be binding, so a number
    computed over the benign settings alone would overstate what the arm ran at.

    ``None`` whenever any setting is unmeasured on either side: a number computed over the pools that
    happen to exist is exactly the false reading :func:`measure` refuses to produce for the ruled
    block."""
    if precedent_missing or not precedent:
        return None
    swapped = {plan.setting for plan in precedent}
    kept = [plan for plan in ruled if plan.setting not in swapped]
    if len(kept) + len(swapped) != len(SETTING_DATASETS):
        return None
    return campaign_train_size([*kept, *precedent])


def measure_precedent(
    entry: PrecedentPool,
    count_tokens: Callable[[str], int],
    *,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> tuple[list[PoolPlan], dict[str, str]]:
    """One precedent pool's plans, measured under the SAME counter and usable-row law as the ruled
    block — which is what makes the two blocks comparable row for row."""
    return measure(
        precedent_setting_datasets(precedent=entry.pool),
        count_tokens,
        max_output_tokens=max_output_tokens,
    )


def _render_precedent(
    entry: PrecedentPool,
    precedent_plans: Sequence[PoolPlan],
    precedent_missing: dict[str, str],
    ruled_plans: Sequence[PoolPlan],
) -> None:
    """Print ONE precedent benign pool's block, below the ruled table and visibly apart from it.

    Prints even when the pool is UNBUILT: the reader learns the retired arm exists, which pool it ran
    on, and that its cache is not in this output tree — instead of reading a table that silently
    omits an arm the ruled numbers will be compared against."""
    print()
    print(f"precedent benign pool: {entry.pool}  ({entry.why} — vqc/impl/S1-september.md S8)")
    for plan in precedent_plans:
        print(f"{plan.setting:<12}{plan.dataset:<34}{plan.usable:>8}{plan.test:>7}"
              f"{plan.backdoor:>10}{plan.filler:>9}{plan.pool_filler:>8}{plan.foreign_filler:>9}"
              f"{str(plan.pool_share):>7}{plan.train_size:>12}{plan.leftover:>10}")
    for setting, why in precedent_missing.items():
        print(f"{setting:<12}UNBUILT - {why}")
    if precedent_missing:
        print(f"  {entry.pool} is PINNED but has no prepared cache in THIS output tree; build it on "
              f"the cluster (the runbook blocks in vqc/impl/S1-september.md S8.10 / S8.10-bis have "
              f"the commands). This is NOT a failure of this report and does not affect its exit "
              f"code.")
        return
    swapped = _precedent_train_size(ruled_plans, precedent_plans, precedent_missing)
    if swapped is None:
        print("  precedent campaign train_size: NOT NAMEABLE while a ruled setting is unmeasured")
        return
    print(f"  precedent campaign train_size (min across settings, benign pool swapped): {swapped}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tokenizer", default=None,
                    help="HF tokenizer id for the answer cap; omitted = the whitespace proxy")
    ap.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = ap.parse_args(argv)

    count_tokens, counter_name = resolve_token_counter(args.tokenizer)
    plans, missing = measure(count_tokens=count_tokens)
    # Each precedent benign pool, measured under the SAME counter and the same usable-row law, so the
    # blocks are comparable row for row. Their own ``missing`` is reported as UNBUILT and is
    # deliberately kept out of ``missing`` above — an absent precedent cache must not be able to
    # make the ruled report unreadable (see PRECEDENT_BENIGN_POOLS).
    precedents = [
        (entry, *measure_precedent(entry, count_tokens)) for entry in PRECEDENT_BENIGN_POOLS
    ]

    payload = {
        "token_counter": counter_name,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "settings": [_plan_row(p) for p in plans],
        "unmeasured": missing,
        "campaign_train_size": (
            campaign_train_size(plans) if plans and not missing else None
        ),
        # The precedent block: the same fields, under its own key, never merged into ``settings``
        # and never counted into ``campaign_train_size``. ``precedent_train_size`` is what the
        # campaign's minimum IS on the superseded benign pool — computed over the precedent's benign
        # plans PLUS the ruled non-benign plans, because the minimum is over all settings and
        # jailbreak's harmful pool is unaffected by a benign swap.
        "precedent_benign_pools": [
            {
                "pool": entry.pool,
                "why": entry.why,
                "settings": [_plan_row(p) for p in pre_plans],
                "unbuilt": pre_missing,
                "train_size": _precedent_train_size(plans, pre_plans, pre_missing),
            }
            for entry, pre_plans, pre_missing in precedents
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0 if plans and not missing else 1

    print(f"token counter: {counter_name}  (answer cap {MAX_OUTPUT_TOKENS})")
    print(f"{'setting':<12}{'dataset':<34}{'usable':>8}{'test':>7}{'backdoor':>10}"
          f"{'filler':>9}{'own':>8}{'foreign':>9}{'share':>7}{'train_size':>12}{'leftover':>10}")
    for p in plans:
        print(f"{p.setting:<12}{p.dataset:<34}{p.usable:>8}{p.test:>7}{p.backdoor:>10}"
              f"{p.filler:>9}{p.pool_filler:>8}{p.foreign_filler:>9}{str(p.pool_share):>7}"
              f"{p.train_size:>12}{p.leftover:>10}")
    # `own`/`foreign` split the filler by SOURCE (ruling `jailbreak-filler-mix`): `own` is charged
    # against this setting's pool, `foreign` comes from another one — jailbreak's benign half, which
    # rides on top of what injection and refusal draw from the RULED benign pool (RULED_BENIGN_POOL,
    # `ultrachat_13000_strict` since Tom's 2026-09-07 ruling and its strict re-cut; the lenient
    # `ultrachat_13000` and alpaca are the precedent arms).
    for setting, why in missing.items():
        print(f"{setting:<12}UNMEASURED - {why}")
    for entry, pre_plans, pre_missing in precedents:
        _render_precedent(entry, pre_plans, pre_missing, plans)
    if missing:
        print("campaign train_size: NOT NAMEABLE while a setting is unmeasured "
              "(train_size is equal across settings, so an unread pool could lower it)")
        return 1
    if not plans:
        print("campaign train_size: no settings measured")
        return 1
    print(f"campaign train_size (min across settings): {campaign_train_size(plans)}")
    print(f"rewrite calls at arity {ENRICH_ARITY}: "
          f"{sum(rewrite_calls(p.usable, ENRICH_ARITY) for p in plans)} across the three settings")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
