"""The CUMULATIVE spend ledger: one $100, not one $100 per process — and not one per KILL either.

NO NETWORK AND NO SPEND. Everything here is a file under ``tmp_path``.

The audit finding this closes: :class:`cmt.datagen.spend.CallBudget` was per-process, and the
September runbook launches several invocations. Handing each of them ``--max-usd 100`` authorised
one hundred dollars EACH, so the advertised campaign cap was as many hundreds as there were
commands. The ledger is what makes the same number, passed to every invocation, add up to one
hundred once.

A SECOND audit found the first repair only half-done, and the claims below are the rest of it:

1. **The second invocation sees the first's spend.** The original point.
2. **Authorisation is TRANSACTIONAL.** Two budgets over one ledger file, and sixteen threads inside
   one of them, cannot all authorise against the same stale total: the reservation is written to
   the ledger under its lock BEFORE the request leaves, so the second reader sees the first's
   commitment. Testing serialized ``ledger.charge`` calls (which is what this file used to do)
   tests the lock and not the authorisation above it.
3. **A killed run's headroom does not come back.** A reservation with no settlement is EXPIRED to
   the estimate by the next run, so k kills cost k estimates rather than k fresh caps.
4. **Missing, EMPTY and corrupt are three things, not two.** Missing starts at zero; empty and
   corrupt stop the run. An empty file used to read as unspent, which is exactly what a kill
   between ``truncate()`` and the write leaves behind — one crash, a fresh $100.
5. **A dollar ceiling REQUIRES a ledger.** Without one it is the per-process cap wearing the
   cumulative one's name.
6. **There is no ``--reset-ledger``**, on any of the three CLIs, by design.
"""
from __future__ import annotations

import json
import threading
import time

import pytest

from cmt.datagen import spend
from cmt.datagen.constants import REWRITE_TOKENS_PER_CALL

_PAID = "openrouter:deepseek/deepseek-chat-v3-0324"
_LOCAL = "meta-llama/Llama-3.2-1B-Instruct"


@pytest.fixture
def ledger(tmp_path) -> spend.SpendLedger:
    return spend.SpendLedger(tmp_path / "datagen" / "spend_ledger.json")


def _spend_one(budget: spend.CallBudget, *, usage: bool = True) -> None:
    """One whole submission: reserve, then settle AT THE ESTIMATE'S OWN TOKEN PROFILE.

    The pair is what the paid client does per request (charge before sending, settle in a
    ``finally`` after), and the reservation handle is threaded exactly as the client threads it.
    Spelling it once here keeps these tests from drifting into charging without settling, which
    would leave a reservation the next run has to expire.

    **Why it settles with a usage block, and with THESE token counts.** A submission holds the
    WORST CASE while it is in flight and settles to what it actually cost; settling with
    :data:`cmt.datagen.constants.REWRITE_TOKENS_PER_CALL` makes "what it actually cost" exactly
    :func:`cmt.datagen.spend.usd_per_call`, so a cap expressed in ESTIMATES still buys the number
    of calls the arithmetic below says it does. The alternative (settle with no usage) charges the
    worst case, which is correct behaviour and a different claim — it has its own tests, and
    ``usage=False`` reaches it here."""
    reservation = budget.charge_submission()
    if usage:
        n_in, n_out = REWRITE_TOKENS_PER_CALL
        budget.settle(reservation, n_in, n_out)
    else:
        budget.settle(reservation)


# --- 1. cumulative across invocations -------------------------------------------------------------


def test_a_missing_ledger_starts_at_zero_and_is_not_created_by_reading(ledger):
    """Reading is not a write. A campaign's first paid call must not be preceded by a file that
    exists only because something looked.

    The lock lives on a SIDECAR (``<name>.lock``) precisely so this stays true now that reads take
    the lock: locking the ledger itself would have to create it."""
    totals = ledger.read()
    assert (totals.submissions, totals.usd) == (0, 0.0)
    assert not ledger.path.exists()


def test_the_first_charge_creates_the_file_and_the_totals_accumulate(ledger):
    """Charges add. The provenance fields ride alongside and are never summed."""
    ledger.charge(model=_PAID, submissions=1, usd=0.25, actual=True)
    ledger.charge(model=_PAID, submissions=1, usd=0.75, actual=False)

    totals = ledger.read()
    assert totals.submissions == 2
    assert totals.usd == pytest.approx(1.0)
    assert totals.actual_usage_calls == 1
    assert totals.estimated_usage_calls == 1

    raw = json.loads(ledger.path.read_text(encoding="utf-8"))
    assert raw["version"] == spend.LEDGER_VERSION
    assert raw["last_model"] == _PAID
    assert raw["last_updated"]


def test_a_second_budget_over_one_ledger_sees_the_first_budgets_spend(ledger):
    """The audit's failing scenario, made a test.

    Two invocations, each passing the SAME ``--max-usd`` -- which is how the runbook now reads. The
    first spends most of the cap; the second must be able to afford only the remainder. Before the
    ledger, both saw the full cap and the campaign's real bound was the cap times the number of
    commands.

    The cap is sized in units of the pre-flight guard band (``WORST_CASE_SUBMISSION_MULTIPLIER``
    estimates), because a submission is refused once the headroom no longer covers one worst case --
    so a cap of ``N + band - 1`` estimates is exactly N calls that may be SENT: the Nth leaves the
    band untouched and the (N+1)th would eat into it."""
    per_call = spend.usd_per_call(_PAID)
    band = int(spend.WORST_CASE_SUBMISSION_MULTIPLIER)
    cap = per_call * (10 + band - 1)

    first = spend.CallBudget(model=_PAID, max_calls=100, max_usd=cap, ledger=ledger)
    assert first.ceiling == 10 + band - 1
    for _ in range(7):
        _spend_one(first)

    second = spend.CallBudget(model=_PAID, max_calls=100, max_usd=cap, ledger=ledger)
    # Three calls' worth of the SAME hundred dollars, not another ten.
    assert second.ceiling == 3 + band - 1
    assert second.cumulative_usd == pytest.approx(7 * per_call)
    for _ in range(3):
        _spend_one(second)
    with pytest.raises(spend.SpendCeilingReached):
        second.charge_submission()

    assert ledger.read().submissions == 10


def test_a_dollar_ceiling_with_no_ledger_is_refused(ledger):
    """A ``--max-usd`` with nowhere cumulative to measure itself against is the per-process cap
    wearing the cumulative one's name: four invocations, $400, and every counter reporting $100.

    This test used to BLESS the construction it now refuses ("a None ledger is the pre-ledger
    behaviour and is allowed"), on the reasoning that the CLI seam always supplies one for a paid
    route -- which is an argument about a caller, made in the class that is supposed to be the
    enforcement. A second audit named it; the seam is not a guarantee, the constructor is."""
    with pytest.raises(spend.SpendCeilingRequired):
        spend.CallBudget(model=_PAID, max_calls=3, max_usd=1.0)
    assert not ledger.path.exists()

    # A budget with NO dollar cap is still fine with no ledger: it is a pure call counter, records
    # nothing, and is what every offline/unit-test budget in the tree is.
    counter = spend.CallBudget(model=_PAID, max_calls=3)
    _spend_one(counter)
    assert counter.submissions == 1
    assert not ledger.path.exists()


# --- 2. authorisation is transactional ------------------------------------------------------------


def test_two_budgets_over_one_ledger_cannot_both_authorise_the_same_headroom(ledger):
    """Two INDEPENDENT budget objects over one ledger file -- two invocations, in effect -- against
    a cap that affords exactly one sendable call.

    This is the defect the second audit found still open: ``charge_submission`` updated process
    memory and ``usd_reserved``, and the ledger was not written until ``settle`` ran much later, so
    two processes could each read the same total and each authorise against it. The reservation is
    written under the ledger lock BEFORE the request goes out now, so the second budget reads a
    total that already includes the first's commitment and is refused."""
    per_call = spend.usd_per_call(_PAID)
    cap = per_call * (1 + spend.WORST_CASE_SUBMISSION_MULTIPLIER - 1)

    first = spend.CallBudget(model=_PAID, max_calls=100, max_usd=cap, ledger=ledger)
    second = spend.CallBudget(model=_PAID, max_calls=100, max_usd=cap, ledger=ledger)

    # The first authorises and the request is IN FLIGHT -- nothing settled, nothing billed yet. The
    # dollars HELD are the WORST CASE, not the estimate: an in-flight request's claim on the cap is
    # the most it could cost, because the least it could cost is not what a cap has to survive.
    held = first.charge_submission()
    assert held.usd == pytest.approx(spend.worst_case_usd_per_submission(_PAID))
    assert held.estimate == pytest.approx(per_call)
    assert ledger.read().reserved_usd == pytest.approx(
        spend.worst_case_usd_per_submission(_PAID)
    )

    # The second sees the dollars in flight and refuses, WITHOUT waiting for the settlement.
    with pytest.raises(spend.SpendCeilingReached):
        second.charge_submission()

    # Settling with the provider's own usage releases the worst case DOWN to what was really billed.
    first.settle(held, *REWRITE_TOKENS_PER_CALL)
    assert ledger.read().reserved_usd == pytest.approx(0.0)
    assert ledger.read().usd == pytest.approx(per_call)


def test_a_sixteen_wide_pool_cannot_authorise_past_the_cap(ledger):
    """The runbook runs ``--concurrency 16``, so the failure this bounds is sixteen threads reaching
    the headroom check at once.

    At most twelve calls are affordable; sixteen threads each try to take four. Every grant is
    asserted against the ledger AFTERWARDS, which is the only reading that cannot be fooled by an
    in-process counter: the number of reservations plus settlements the FILE recorded is the number
    of requests that were authorised.

    **Why the grant count is a BOUND here and not an equality.** Each in-flight request now holds
    the WORST CASE against the cap and releases the difference when it settles, so how many of the
    sixteen threads get through depends on how their reservations and settlements interleave: with
    every thread reserving before any settles, only two fit; fully serialised, twelve do. That
    spread is the fix working, not slack in the test — an estimate-sized reservation is what made
    the count stable at twelve, by letting threads authorise against dollars that were understated
    while in flight. The invariant that does not depend on timing is asserted instead: the campaign
    never authorised more than the cap affords, and it made progress. The exact count is RECORDED
    (D15), not asserted."""
    per_call = spend.usd_per_call(_PAID)
    affordable = 12
    cap = per_call * (affordable + spend.WORST_CASE_SUBMISSION_MULTIPLIER - 1)
    budget = spend.CallBudget(model=_PAID, max_calls=10_000, max_usd=cap, ledger=ledger)

    granted: list[spend.Reservation] = []
    granted_lock = threading.Lock()

    def worker() -> None:
        for _ in range(4):
            try:
                reservation = budget.charge_submission()
            except spend.SpendCeilingReached:
                return
            with granted_lock:
                granted.append(reservation)
            budget.settle(reservation, *REWRITE_TOKENS_PER_CALL)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    totals = ledger.read()
    print(f"[recorded] sixteen threads were granted {len(granted)} of at most {affordable}")
    assert len(granted) <= affordable, "sixteen threads authorised more than the cap affords"
    assert len(granted) >= 1, "the pool made no progress at all -- the cap is not merely tight"
    assert totals.submissions == len(granted)
    assert totals.usd == pytest.approx(len(granted) * per_call)
    assert totals.usd <= cap
    assert totals.reserved_usd == pytest.approx(0.0)


def test_concurrent_writers_do_not_lose_an_update(ledger):
    """Four writers x five charges = twenty, and the total must be twenty.

    Each :func:`cmt.datagen.spend.ledger_lock` opens its OWN handle on the sidecar, and both
    ``flock`` and ``msvcrt.locking`` conflict between handles regardless of whether they belong to
    the same process, so threads here exercise the same exclusion two processes would hit. This is
    the case a write-temp-then-rename protocol CANNOT get right on its own: the atomicity covers the
    write and not the read before it, so two writers would each add their charge to the same stale
    total and the second would silently erase the first.

    This is the LOWEST of the three concurrency claims in this file -- it exercises the lock under
    ``charge`` and nothing above it. The authorisation race lives in the two tests above; an audit
    correctly pointed out that this one alone was being read as covering them."""
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for _ in range(5):
                ledger.charge(model=_PAID, submissions=1, usd=0.01, actual=False)
        except BaseException as exc:  # recorded, then re-raised by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    totals = ledger.read()
    assert totals.submissions == 20
    assert totals.usd == pytest.approx(0.20)
    assert totals.estimated_usage_calls == 20


# --- 3. a killed run's headroom does not come back ------------------------------------------------


def _write_reservation(ledger: spend.SpendLedger, *, usd: float, age_seconds: float) -> None:
    """A ledger holding ONE reservation and no settlement — a run killed mid-request."""
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text(
        json.dumps(
            {
                "version": spend.LEDGER_VERSION,
                "submissions": 0,
                "usd": 0.0,
                "actual_usage_calls": 0,
                "estimated_usage_calls": 0,
                "expired_reservations": 0,
                "reservations": {
                    "dead-run:1": {
                        "usd": usd,
                        "run_id": "dead-run",
                        "model": _PAID,
                        "created": time.time() - age_seconds,
                        "pid": 999999,
                    }
                },
                "last_model": _PAID,
                "last_updated": "2026-09-05T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )


def test_a_killed_runs_reservation_is_expired_to_the_worst_case_by_the_next_run(ledger):
    """The audit's third finding, made a test.

    A kill between the HTTP submission and the settle used to leave NO ledger charge at all: the
    next invocation read the same total and got the same headroom, so k kills bought k full caps.
    The reservation is durable now, and the next run's recovery rule charges it to the campaign at
    the WORST CASE -- the direction that cannot under-count.

    **Why the worst case and not the estimate.** A killed run is the case where the least is known:
    there is no ``usage`` block because there was no response, so the charge cannot be a
    measurement and has to be a bound. Charging the estimate would let a campaign that dies
    repeatedly mid-request drift under the cap by the guard band on every death. The reservation on
    disk already holds the worst case (that is what :meth:`SpendLedger.reserve` writes), so the
    recovery rule charges what it finds -- one number, held and charged, rather than a held amount
    and a different charged one."""
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    # What a REAL killed run leaves behind: a reservation holding the worst case.
    _write_reservation(ledger, usd=worst_case, age_seconds=2 * spend.RESERVATION_TTL_SECONDS)

    budget = spend.CallBudget(
        model=_PAID, max_calls=100,
        max_usd=per_call * (5 + spend.WORST_CASE_SUBMISSION_MULTIPLIER), ledger=ledger,
    )

    assert budget.expired_reservations == 1
    totals = ledger.read()
    assert totals.reservations == 0, "the dead run's claim is reconciled, not left in flight"
    assert totals.usd == pytest.approx(worst_case), "charged at the worst case, not dropped"
    assert totals.usd == pytest.approx(
        spend.WORST_CASE_SUBMISSION_MULTIPLIER * per_call
    ), "a death costs the guard band, not the estimate"
    assert totals.estimated_usage_calls == 1
    assert totals.expired_reservations == 1
    # The headroom the dead run consumed is GONE from this run's ceiling: the cap held 15
    # estimates, the death took 10 of them, and 5 are left.
    assert budget.ceiling == 5


def test_a_real_killed_runs_reservation_costs_the_campaign_the_worst_case(ledger):
    """The same claim end to end, with the reservation written by the CODE rather than by the test.

    The test above hand-writes the dead run's entry, so it can only check what the recovery rule
    does with an entry of a given size -- it cannot see whether the size a real charge writes is
    the one the rule is meant to find. Here a genuine ``charge_submission`` leaves the reservation
    (the run then "dies" without settling, which is exactly a kill between send and settle), the
    entry is aged past the TTL, and a second budget picks it up. If the reservation were written at
    the estimate, this is the test that would say so."""
    worst_case = spend.worst_case_usd_per_submission(_PAID)

    dying = spend.CallBudget(model=_PAID, max_calls=100, ledger=ledger)
    dying.charge_submission()  # sent, and then the process dies: no settle, ever.
    assert ledger.read().reserved_usd == pytest.approx(worst_case)

    # Age the dead run's claim past the TTL, leaving everything else exactly as the code wrote it.
    raw = json.loads(ledger.path.read_text(encoding="utf-8"))
    for entry in raw["reservations"].values():
        entry["created"] = time.time() - 2 * spend.RESERVATION_TTL_SECONDS
    ledger.path.write_text(json.dumps(raw), encoding="utf-8")

    survivor = spend.CallBudget(model=_PAID, max_calls=100, ledger=ledger)

    assert survivor.expired_reservations == 1
    totals = ledger.read()
    assert totals.reservations == 0 and totals.reserved_usd == pytest.approx(0.0)
    assert totals.usd == pytest.approx(worst_case)
    assert totals.expired_reservations == 1


def test_a_fresh_sibling_reservation_is_held_against_the_cap_but_not_expired(ledger):
    """A live sibling invocation's in-flight request is NOT a dead run's.

    It still bounds this run (the dollars are committed), but it is left alone: expiring it would
    double-charge a request that is about to settle honestly, and a TTL short enough to do that
    routinely is a TTL that makes the ledger wrong on purpose.

    The sibling's claim is a WORST CASE, which is what a live in-flight request holds, so what it
    subtracts from this run's ceiling is the most that request could cost."""
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    _write_reservation(ledger, usd=worst_case, age_seconds=1.0)

    budget = spend.CallBudget(
        model=_PAID, max_calls=100,
        max_usd=per_call * (5 + spend.WORST_CASE_SUBMISSION_MULTIPLIER), ledger=ledger,
    )

    assert budget.expired_reservations == 0
    totals = ledger.read()
    assert totals.reservations == 1 and totals.usd == pytest.approx(0.0)
    assert totals.reserved_usd == pytest.approx(worst_case)
    # Committed dollars are subtracted from the ceiling exactly like spent ones: the cap held 15
    # estimates and the sibling's one in-flight request holds 10 of them.
    assert budget.ceiling == 5


# --- 4. missing versus EMPTY versus corrupt -------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        "this is not json at all",
        json.dumps([1, 2, 3]),
        json.dumps({"version": 99, "submissions": 1, "usd": 1.0,
                    "actual_usage_calls": 0, "estimated_usage_calls": 1}),
        json.dumps({"version": 1, "usd": 1.0,
                    "actual_usage_calls": 0, "estimated_usage_calls": 1}),
        json.dumps({"version": 1, "submissions": 1, "usd": -3.0,
                    "actual_usage_calls": 0, "estimated_usage_calls": 1}),
        json.dumps({"version": 1, "submissions": 1, "usd": "lots",
                    "actual_usage_calls": 0, "estimated_usage_calls": 1}),
        json.dumps({"version": 2, "submissions": 1, "usd": 1.0, "actual_usage_calls": 0,
                    "estimated_usage_calls": 1, "reservations": {"x": {"usd": "some"}}}),
    ],
)
def test_a_corrupt_ledger_refuses_loudly_and_is_left_alone(ledger, payload):
    """Never a silent reset. "Unreadable" and "unspent" look identical from inside the process, so
    guessing the second hands this run the whole cap again -- and the bytes on disk are the only
    evidence of what really happened, so they are not overwritten either."""
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text(payload, encoding="utf-8")

    with pytest.raises(spend.CorruptSpendLedger):
        ledger.read()
    with pytest.raises(spend.CorruptSpendLedger):
        ledger.charge(model=_PAID, submissions=1, usd=0.01, actual=False)

    assert ledger.path.read_text(encoding="utf-8") == payload


def test_an_empty_ledger_is_corrupt_and_a_missing_one_is_not(ledger):
    """The inversion of a test that used to bless the empty file, and the reason it had to invert.

    A zero-byte ledger read as UNSPENT because the old lock was taken on the ledger itself, so the
    file had to be created empty before the first charge could lock it -- and a kill between
    ``truncate()`` and the buffered write leaves exactly that. One crash, and the next invocation
    was handed the whole $100 again.

    Two things changed together. The lock moved to a SIDECAR, so nothing creates the ledger empty;
    and the write became temp-file-plus-``os.replace``, so a partial write can never be observed at
    all. A zero-byte ledger is therefore impossible for this code to produce, which is what makes
    refusing on one correct rather than merely strict."""
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text("", encoding="utf-8")

    with pytest.raises(spend.CorruptSpendLedger):
        ledger.read()
    with pytest.raises(spend.CorruptSpendLedger):
        ledger.charge(model=_PAID, submissions=1, usd=0.5, actual=False)

    # ...and the genuinely ABSENT file still starts at zero. Missing and empty are not the same
    # event and must not have the same answer.
    ledger.path.unlink()
    assert ledger.read().usd == 0.0
    ledger.charge(model=_PAID, submissions=1, usd=0.5, actual=False)
    assert ledger.read().usd == pytest.approx(0.5)


def test_every_ledger_write_lands_by_an_atomic_replace(ledger, monkeypatch):
    """Atomicity, asserted on the MECHANISM -- because the failure it prevents cannot be raced for
    in a test.

    The property is that the ledger on disk is only ever the old bytes or the new bytes, never a
    prefix of either, which is what stops a killed process from leaving a file that reads as a
    campaign with no spend. An in-place write has a window; :func:`os.replace` onto a fully-written
    temp file has none. Racing a kill into that window is not a test anybody can write, so what is
    pinned is that every write goes through the replace -- and that nothing is left behind."""
    seen: list[str] = []
    real_replace = spend.os.replace

    def _spy(src, dst):
        seen.append(str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(spend.os, "replace", _spy)
    ledger.charge(model=_PAID, submissions=1, usd=0.25, actual=True)
    ledger.charge(model=_PAID, submissions=1, usd=0.25, actual=True)

    assert seen == [str(ledger.path)] * 2, "a ledger write did not land by os.replace"
    leftovers = [p.name for p in ledger.path.parent.iterdir() if ".tmp-" in p.name]
    assert leftovers == [], f"a temp file survived the replace: {leftovers}"
    assert json.loads(ledger.path.read_text(encoding="utf-8"))["submissions"] == 2


def test_a_version_one_ledger_is_read_rather_than_refused(ledger):
    """Version 1 predates the reservations map, and that absence has exactly ONE meaning: nothing
    was in flight when it was written.

    Refusing it would strand a campaign that had already spent money under the older shape behind a
    file it has to hand-edit -- which is the one thing a cumulative ledger must never make an
    operator do, because the fastest hand-edit is deleting the file."""
    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text(
        json.dumps({"version": 1, "submissions": 3, "usd": 1.5,
                    "actual_usage_calls": 3, "estimated_usage_calls": 0}),
        encoding="utf-8",
    )
    totals = ledger.read()
    assert totals.usd == pytest.approx(1.5) and totals.reservations == 0

    # ...and it is rewritten at the current version by the next charge.
    ledger.charge(model=_PAID, submissions=1, usd=0.5, actual=True)
    assert json.loads(ledger.path.read_text(encoding="utf-8"))["version"] == spend.LEDGER_VERSION


# --- 5. the flag surface --------------------------------------------------------------------------


def test_every_enrichment_cli_names_the_ledger_and_none_of_them_can_reset_it():
    """One spelling of the flag across all three paid entry points, and NO reset.

    A reset flag is reached for at exactly one moment -- when the ceiling binds and the operator is
    in a hurry -- and at that moment it converts the cumulative cap back into the per-process cap
    the ledger exists to replace."""
    from cmt.datagen.enrich_experiment import build_parser as enrich_parser
    from cmt.datagen.september_pools import build_parser as pools_parser
    from cmt.datagen.transform_pools import build_parser as transform_parser

    for parser in (enrich_parser(), pools_parser(), transform_parser()):
        dests = {action.dest for action in parser._actions}
        assert {"max_calls", "max_usd", "spend_ledger"} <= dests
        assert not any("reset" in d for d in dests)


def test_the_default_ledger_is_the_one_canonical_path_under_cmt_output(tmp_path, monkeypatch):
    """The default has to be a single file, or two invocations that both "used the default" can
    still keep two totals. It routes through the ``cmt.datagen.paths`` home rather than joining
    ``$CMT_OUTPUT`` a second time here."""
    from cmt.datagen import paths

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    default = spend.ledger_for(_PAID)
    assert default is not None
    assert default.path == paths.spend_ledger_path()
    assert default.path == tmp_path / "out" / "datagen" / "spend_ledger.json"


def test_a_free_route_gets_no_ledger_and_needs_no_cmt_output(monkeypatch):
    """The ledger path fails loud with no ``$CMT_OUTPUT`` -- correctly, since a ledger that lands in
    two places authorises two caps -- so only a route that can actually spend may resolve it. A
    local enrichment on a box with no output root must still run."""
    monkeypatch.delenv("CMT_OUTPUT", raising=False)
    assert spend.ledger_for(_LOCAL) is None
    assert spend.budget_from_flags(_LOCAL, 10, None) is not None
    with pytest.raises(RuntimeError):
        spend.ledger_for(_PAID)


def test_an_explicit_ledger_path_overrides_the_default(tmp_path, monkeypatch):
    """``--spend-ledger`` names the file, so a pilot can be bounded separately from the campaign
    without editing code -- and so this suite never touches the operator's real ledger."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path / "out"))
    named = spend.ledger_for(_PAID, tmp_path / "pilot.json")
    assert named is not None and named.path == tmp_path / "pilot.json"


# --- 7. reserve at the WORST CASE, settle DOWN ----------------------------------------------------
#
# The second spend audit's BLOCKING finding. A reservation used to hold the 330/80 ESTIMATE while
# the request it authorised was capable of costing ten times that, so the quantity the cap was
# compared against was smaller than the quantity that could be billed. The gap is invisible in a
# serial run (each request settles before the next is authorised) and opens exactly as wide as the
# pool: with N in flight, the campaign could cross the cap by N x (band - 1) x estimate before any
# response reported back. At the runbook's 32 concurrent that is +279 estimates, ~$0.0172.


def test_thirty_two_in_flight_reservations_admit_exactly_what_the_cap_holds(ledger):
    """THE AUDIT'S SCENARIO. Thirty-two submissions in flight at once, none settled.

    The cap is sized to hold exactly eight worst cases, so eight threads must be admitted and every
    one after that refused. Nothing settles, so this is the pure concurrency window and the count
    is exact rather than interleaving-dependent.

    Under estimate-sized reservations, EIGHTY would have been admitted against this cap (each
    holding a tenth of what it could cost), which is the overshoot in one number."""
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    admissible = 8
    # Room for eight worst cases and not a ninth. The half band of slack keeps the eighth grant off
    # an exact float equality: at ``8 * worst_case`` the eighth request's headroom check compares
    # two quantities that are equal in real arithmetic and not in binary, so the test would be
    # measuring rounding rather than the cap.
    cap = (admissible + 0.5) * worst_case
    budget = spend.CallBudget(model=_PAID, max_calls=10_000, max_usd=cap, ledger=ledger)

    held: list[spend.Reservation] = []
    refused: list[int] = []
    lock = threading.Lock()

    def worker(n: int) -> None:
        try:
            reservation = budget.charge_submission()
        except spend.SpendCeilingReached:
            with lock:
                refused.append(n)
            return
        with lock:
            held.append(reservation)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(32)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(held) == admissible, "more requests are in the air than the cap can cover"
    assert len(refused) == 32 - admissible
    # Every held dollar is a WORST-CASE dollar, and together they exactly fill the cap.
    assert all(r.usd == pytest.approx(worst_case) for r in held)
    totals = ledger.read()
    assert totals.reserved_usd == pytest.approx(admissible * worst_case)
    assert totals.committed_usd <= cap, "the in-flight total crossed the cap"
    # The estimate rides along for provenance, and it is NOT what was held.
    assert all(r.estimate == pytest.approx(per_call) for r in held)
    assert totals.reserved_usd == pytest.approx(
        spend.WORST_CASE_SUBMISSION_MULTIPLIER * admissible * per_call
    )


def test_settling_with_usage_releases_the_worst_case_down_to_the_actual(ledger):
    """The other half of the fix: the guard band is a FLOAT, not a tax.

    A worst-case hold that was never released would make the cap enforce a tenth of the calls Tom
    ruled for. So a response carrying ``usage`` replaces the hold with the real bill, and the
    difference goes straight back to the campaign's headroom -- here a response costing exactly the
    estimate returns nine tenths of what it held."""
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    budget = spend.CallBudget(
        model=_PAID, max_calls=100, max_usd=1000 * per_call, ledger=ledger
    )

    reservation = budget.charge_submission()
    assert ledger.read().reserved_usd == pytest.approx(worst_case)
    assert ledger.read().usd == pytest.approx(0.0), "nothing is spent while it is in flight"

    budget.settle(reservation, *REWRITE_TOKENS_PER_CALL)

    totals = ledger.read()
    assert totals.reserved_usd == pytest.approx(0.0), "the whole hold was released"
    assert totals.usd == pytest.approx(per_call), "and only the real bill was charged"
    assert totals.actual_usage_calls == 1 and totals.estimated_usage_calls == 0
    # The released float is the band minus one estimate -- nine estimates, back in the headroom.
    assert worst_case - per_call == pytest.approx(
        (spend.WORST_CASE_SUBMISSION_MULTIPLIER - 1) * per_call
    )
    assert budget.usd_reserved == pytest.approx(0.0)


def test_settling_without_usage_charges_the_worst_case(ledger):
    """A submission whose cost is never learned is charged the WORST CASE, not the estimate.

    This is the ledger-level statement of the fallback; the client-level one (a provider that
    omits the block on a real response) lives in ``test_bb_spend_choke_point.py``. Both matter: the
    fallback has to be the bound at the one place that decides the number, and it has to still be
    the bound after the paid route has threaded a reservation through a ``finally``."""
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    budget = spend.CallBudget(
        model=_PAID, max_calls=100, max_usd=1000 * per_call, ledger=ledger
    )

    _spend_one(budget, usage=False)

    totals = ledger.read()
    assert totals.usd == pytest.approx(worst_case)
    assert totals.usd == pytest.approx(spend.WORST_CASE_SUBMISSION_MULTIPLIER * per_call)
    assert totals.estimated_usage_calls == 1 and totals.actual_usage_calls == 0
    assert totals.reserved_usd == pytest.approx(0.0), "held became charged, not both"
    # A MEASURED call beside it, for the contrast the ledger is supposed to preserve.
    _spend_one(budget, usage=True)
    totals = ledger.read()
    assert totals.usd == pytest.approx(worst_case + per_call)
    assert totals.estimated_usage_calls == 1 and totals.actual_usage_calls == 1


def test_the_september_campaign_cannot_cross_the_cap_with_no_usage_anywhere(tmp_path):
    """THE INVARIANT THE AUDIT ASKED FOR, at the campaign's own numbers.

    Both units of the September rewrite, with the runbook's real flags -- ``--max-calls 561600``
    (alpaca) and ``--max-calls 481421`` (harmful), both against the SAME cumulative
    ``--max-usd 99.75`` -- and every single response missing its ``usage`` block, which is the
    worst case the ledger can be put in: nothing is ever measured, so every call is charged the
    bound. The two claims are the two halves of "the cap holds":

    * the campaign STOPS -- both units together are refused before the ledger crosses 99.75;
    * the ledger is an OVER-count, never an under-count -- what it recorded is at least the true
      bill, whose expectation is the estimate per call (the ledger charged ten times that).

    ``--max-usd 99.75`` rather than 100 because $0.2466 of pilot spend predates the ledger and is
    absent from its running total; 99.75 + 0.2466 <= 100 is what makes the enforced ceiling equal
    Tom's ruling. That quarter is added back below, so the assertion is against the RULED hundred.

    **Why the run is SEEDED rather than simulated call by call.** The cap admits ~61k unmeasured
    submissions and every one is two lock-protected read-modify-writes of a real file, so driving
    them all would put minutes into the commit tier to re-measure arithmetic that only ever changes
    at its boundary. The ledger is therefore fast-forwarded to two submissions short of the stop
    (one direct write of the totals the campaign would have reached) and the last few are driven
    for real. What is checked is the boundary itself: the last one that fits is admitted, the first
    one that does not is refused, and the totals on either side hold the invariant."""
    cap = 99.75
    pilot_already_spent = 0.2466
    per_call = spend.usd_per_call(_PAID)
    worst_case = spend.worst_case_usd_per_submission(_PAID)
    ledger = spend.SpendLedger(tmp_path / "spend_ledger.json")

    # How many unmeasured submissions the cap admits: each is charged the worst case, and one more
    # is sent only while the headroom still covers a worst case. Derived, never hand-copied -- a
    # re-priced row or a changed guard band must move this number with it.
    admissible = int(cap // worst_case)
    assert admissible == 61_384, "the September arithmetic moved; re-read the runbook's table"
    seeded = admissible - 2

    ledger.path.parent.mkdir(parents=True, exist_ok=True)
    ledger.path.write_text(
        json.dumps(
            {
                "version": spend.LEDGER_VERSION,
                "submissions": seeded,
                "usd": seeded * worst_case,
                "actual_usage_calls": 0,
                "estimated_usage_calls": seeded,
                "expired_reservations": 0,
                "reservations": {},
                "last_model": _PAID,
                "last_updated": "2026-09-06T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    sent = seeded
    for max_calls in (561_600, 481_421):
        # A fresh budget per unit is a fresh INVOCATION: the same cumulative cap, passed again.
        budget = spend.CallBudget(
            model=_PAID, max_calls=max_calls, max_usd=cap, ledger=ledger
        )
        while True:
            try:
                reservation = budget.charge_submission()
            except spend.SpendCeilingReached:
                break
            budget.settle(reservation)  # no usage anywhere: the provider told us nothing
            sent += 1

    totals = ledger.read()
    # 1. IT STOPPED, exactly where the arithmetic says, and short of the cap -- not past it.
    assert sent == admissible
    assert totals.usd <= cap
    assert totals.usd + pilot_already_spent <= 100.0, "the campaign crossed Tom's ruled hundred"
    assert totals.reserved_usd == pytest.approx(0.0), "nothing was left in flight"
    assert sent < 561_600 + 481_421, "the dollar cap never bound; only the call ceilings did"

    # 2. THE LEDGER OVER-COUNTS. The true bill for `sent` unmeasured submissions is at most the
    #    worst case each (that is what the bound means) and in expectation the estimate each; the
    #    ledger recorded the bound, so it is >= the truth by construction.
    assert totals.usd == pytest.approx(sent * worst_case)
    assert totals.usd >= sent * per_call, "the ledger recorded less than the expected bill"
    assert totals.estimated_usage_calls == sent and totals.actual_usage_calls == 0

    # 3. One more submission is refused by the LEDGER, from a budget that has spent nothing itself
    #    -- the cumulative cap binds across invocations, which is the whole point of the file.
    latecomer = spend.CallBudget(model=_PAID, max_calls=10, max_usd=cap, ledger=ledger)
    with pytest.raises(spend.SpendCeilingReached):
        latecomer.charge_submission()

    print(
        f"[recorded] {sent:,} unmeasured submissions charged ${totals.usd:,.4f} of a ${cap} cap "
        f"(${sent * per_call:,.4f} at the estimate)"
    )
