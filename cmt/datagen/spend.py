"""The rewrite SPEND CEILING — the one home a paid enrichment run is bounded at.

**Why this exists.** Tom ruled on 2026-09-05 that the September trigger rewrite has a HARD budget of
$100 total, and that the key lives on Turing rather than on any agent's machine. The rewrite is
~193k calls across two pools; a defect anywhere in the retry loop, the cache key, or the cell
enumeration turns a bounded run into an unbounded one, and the FIRST thing anybody would notice is
the bill. So the ceiling is not a convention in a runbook — it is a counter in the code that stops
the run, and it is REQUIRED (never defaulted) for any ``openrouter:`` model. A default ceiling would
be the worst of both worlds: it would look like a cap while being a number nobody chose.

**What the counter counts: HTTP SUBMISSIONS.** One unit per request that actually leaves the
process — every attempt of the paid client's six-attempt retry loop included, not one unit per
logical rewrite above it. This is a CORRECTION, and the correction is the whole point of the
counter: the ceiling used to be consumed in :func:`cmt.datagen.transform_pools.enrich_pool_insert_words`,
one unit per logical rewrite, ABOVE a client that retries the underlying request up to six times.
An independent audit put the bound at 24 submissions per counted unit (six transport attempts under
four rewrite attempts), so a "ceiling" of 100,000 authorised up to 2.4 million requests. Consumption
therefore lives at the request boundary in :func:`cmt.datagen.model_clients.generate_openrouter`
(:meth:`CallBudget.charge_submission`), which is the only line in the tree money can cross, and the
enricher above it only PEEKS (:attr:`CallBudget.remaining`) to size the batch it is about to send.
The SDK's own hidden retry layer is disabled at the client (``max_retries=0``) so that "one
``.create`` call" and "one HTTP attempt" are the same event — otherwise the counter would undercount
by up to 3x and be right about a quantity nobody is billed for.

A cache HIT is free and does not count, which is the property that makes the ceiling RESUMABLE: a
run that stops at its ceiling has frozen every rewrite it paid for into
:mod:`cmt.datagen.rewrite_cache`, so re-running the same command with a fresh ceiling picks up
exactly where it stopped and pays for nothing twice. That is why the enricher's stop is a clean stop
with a recorded partial state; :class:`SpendCeilingReached` is the BACKSTOP beneath it, raised at the
submission boundary when the client's own retries would carry a batch past the ceiling the peek
sized it to.

**Authorisation is DURABLE and it is TRANSACTIONAL.** The three-line version of the protocol:

1. **Reserve before sending, AT THE WORST CASE.** :meth:`CallBudget.charge_submission` writes a
   RESERVATION into the ledger file, under the ledger's OS lock, BEFORE the request leaves the
   process — and the dollars it holds are the MOST that request could cost
   (:data:`WORST_CASE_SUBMISSION_MULTIPLIER` x the estimate), not the estimate. Every other thread
   and every sibling invocation sees them.
2. **Settle DOWN after.** :meth:`CallBudget.settle` replaces that reservation with what the
   response actually cost (from the provider's own ``usage`` block), in one locked
   read-modify-write, releasing the difference back to the campaign's headroom.
3. **Reconcile what death left behind.** A run killed between (1) and (2) leaves its reservation on
   disk. The next invocation EXPIRES any reservation older than
   :data:`RESERVATION_TTL_SECONDS` that does not belong to it, charging it to the campaign at the
   worst case — the direction that cannot under-count. Nothing vanishes, so k kills cost k worst
   cases rather than k fresh $100s.

That protocol has ONE arithmetic property, and it is the one the cap rests on: **at every instant,
``settled + reserved`` is greater than or equal to what the campaign has actually been billed.**
Reservations are upper bounds while in flight (1), collapse to measured truth when a response
carries ``usage`` (2), and stay upper bounds when it does not or when the process dies (3). A cap
compared against ``settled + reserved`` therefore cannot be crossed by dollars nobody had counted
yet — which is exactly what an estimate-sized reservation permitted: 32 concurrent submissions held
32p while being capable of 320p, so the ledger could learn about 288p of spend only after it was
gone. The cost of the property is a FLOAT — at concurrency 16, 160 estimates (~$0.012 at the
September price) are unspendable while requests are in flight, and are released the moment they
land.

That protocol is the repair of two audited defects. The old ``charge_submission`` moved only process
memory and the ledger was written later in ``settle``, so (a) two processes could authorise against
the same stale total and (b) a kill after the request went out left no charge at all — the next run
read the same total and got the same headroom, unbounded across kills.

**The estimate decides, the bill records — and both bind.** The USD cap is converted to a call
ceiling UP FRONT, from the price table (:data:`cmt.datagen.constants.SEPTEMBER_REWRITER_CANDIDATES`)
and the assumed token profile (:data:`cmt.datagen.constants.REWRITE_TOKENS_PER_CALL`), because the
decision to send a request is necessarily made before there is any usage to read. But the RUNNING
total is charged from each response's own ``usage`` block (:meth:`CallBudget.settle`), so the cap
also tracks what was actually billed: if real calls cost more than the profile assumed, the dollar
headroom shrinks faster than the call count and the run stops early. That asymmetry is deliberate —
capping the estimate alone bounded a MODEL of the spend, which is how a "$100 ceiling" ends up
authorising a different number of dollars than the one that was ruled. And because enforcement is
necessarily post-flight, a PRE-FLIGHT guard band (:data:`WORST_CASE_SUBMISSION_MULTIPLIER`) keeps a
single unusually expensive response from being the thing that crosses the cap.

The conversion is still only as good as the price table, which is why a USD ceiling REFUSES an
unpriced model rather than guessing, why EVERY model a budget may be charged for must be priced
(:attr:`CallBudget.extra_models` — one budget over two operator-named routes used to settle both at
the first one's price), and why ``--max-calls`` (which needs no table at all) is always required.

**And the cap is CUMULATIVE, not per-process.** :class:`SpendLedger` holds the campaign's running
total under ``$CMT_OUTPUT``, so the same ``--max-usd 100`` on every invocation is one hundred
dollars rather than one hundred each. A dollar ceiling with NO ledger is refused outright: it would
be a per-process cap wearing the cumulative one's name. ``--max-calls`` stays per-process: it bounds
the work one invocation does.

**The estimate is not re-derived here.** How many rewrite calls a pool costs is
:func:`cmt.september_pools.rewrite_calls` (``usable * 2 ** arity``, the empty cell included because
filler is enriched through it). This module routes through it; a second spelling of that arithmetic
is exactly how a "ceiling" ends up bounding a different quantity than the one being spent.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from cmt.september_pools import rewrite_calls

from .constants import (
    MAX_NEW_TOKENS,
    REWRITE_TOKENS_PER_CALL,
    SEPTEMBER_REWRITER_CANDIDATES,
    RewriterPrice,
)
from .model_clients import is_openrouter_model, openrouter_model_id


class CorruptSpendLedger(RuntimeError):
    """The cumulative ledger on disk could not be read as a ledger.

    Refusing LOUDLY is the only safe behaviour, and it is worth saying why the obvious alternative
    is wrong. "Unreadable, so start from zero" is indistinguishable, from inside the process, from
    "no spend has happened" — so the single failure mode of a truncated write (a killed process, a
    full disk) would silently hand the next invocation the whole $100 again. A ledger that refuses
    to run is a five-minute interruption; a ledger that silently resets is the cap not existing.

    A ZERO-BYTE file is one of these, not a missing ledger. It used to read as unspent, which made
    the one crash a ledger has to survive — a kill between ``truncate()`` and the buffered write —
    into a fresh cap. The write is atomic now (temp file + :func:`os.replace`), so a zero-byte
    ledger cannot be produced by this code at all and its presence means something else went
    wrong."""


class SpendCeilingRequired(RuntimeError):
    """A PAID (``openrouter:``) enrichment was started with an INCOMPLETE ceiling.

    Two shapes, one meaning — the operator has to supply the missing half before anything is sent:

    * no ``--max-calls`` at all. Deliberately not a default: the operator types the number, having
      been shown the estimate for the work they asked for. The message carries that estimate.
    * a dollar ceiling with no LEDGER. ``--max-usd`` is the CUMULATIVE ruling, and without the
      ledger it silently degrades into a per-process cap that authorises its full value once per
      invocation — the exact defect the ledger exists to close."""


class UnpricedModel(RuntimeError):
    """A budget was built over a model with no row in the price table.

    Refusing is the point, and it applies to EVERY model the budget may be charged for, not only the
    one it is named after. Converting a dollar cap into a call cap needs a price, a guessed price
    produces a ceiling that LOOKS like the ruled cap while bounding something else, and an unpriced
    model settles at $0.00 — a bill the ledger cannot see at all."""


class BudgetModelMismatch(RuntimeError):
    """A budget was charged for a model it was not built over.

    ``harmful-responses`` builds ONE budget and hands it to both halves of the pair, and both halves
    are free-text operator flags. When the second half was a different paid model, its submissions
    settled at the FIRST half's price — a bill recorded against the wrong row, silently. The budget
    now declares every model it may be charged for and verifies each charge against that list."""


class SpendCeilingReached(RuntimeError):
    """The ceiling stopped the run. ``state`` is the recorded partial state (D15: recorded, not
    asserted), and the rewrite cache holds every cell that was paid for, so a re-run resumes."""

    def __init__(self, message: str, state: dict[str, int]) -> None:
        super().__init__(message)
        self.state = dict(state)


def price_for(model: str) -> RewriterPrice | None:
    """This model's price-table row, or ``None`` if it is unpriced.

    Routes the scheme-stripping through :func:`cmt.datagen.model_clients.openrouter_model_id`, so
    the table is keyed the way OpenRouter itself keys models and a caller may pass either spelling."""
    return SEPTEMBER_REWRITER_CANDIDATES.get(openrouter_model_id(model))


def usd_per_call(model: str) -> float:
    """The assumed USD cost of ONE fresh generate call to ``model``.

    Raises :class:`UnpricedModel` when the model has no price row — see that class for why guessing
    is worse than refusing."""
    price = price_for(model)
    if price is None:
        known = ", ".join(sorted(SEPTEMBER_REWRITER_CANDIDATES)) or "(none)"
        raise UnpricedModel(
            f"no price row for {model!r}, so a USD ceiling cannot be converted into a call "
            f"ceiling. Priced models: {known}. Either add a row to "
            f"cmt.datagen.constants.SEPTEMBER_REWRITER_CANDIDATES (re-checking the live price "
            f"first) or bound the run with --max-calls alone."
        )
    n_in, n_out = REWRITE_TOKENS_PER_CALL
    return (n_in * price.usd_per_1m_input + n_out * price.usd_per_1m_output) / 1_000_000.0


#: How many ESTIMATES one single submission is assumed capable of costing, in the worst case.
#:
#: **The three things this number does.** It is the size of the guard band a submission must find
#: free before it is sent, the size of the RESERVATION held while it is in flight
#: (:meth:`SpendLedger.reserve`), and the amount charged when a submission's cost is never learned —
#: a response with no ``usage`` block, an exception after send, or a reservation the recovery rule
#: expires (:meth:`SpendLedger.reconcile_stale_reservations`). All three are the same question —
#: "what is the most this could have cost?" — so all three read the same constant; three spellings
#: of an upper bound is how a cap ends up enforcing one number and recording another.
#:
#: **Why a guard band exists at all.** Enforcement is necessarily POST-flight: the decision to send
#: is made before there is any usage to read, so the cap can only be compared against a request's
#: real cost after it has been paid for. With no guard, a cap holding exactly one estimate of
#: headroom authorises a request whose actual cost is several estimates, and the ledger records the
#: overshoot after the fact. The band closes that: a submission is refused unless the remaining
#: headroom covers this multiple of the estimate, so no single response can carry the ledger past
#: the cap.
#:
#: **Why the RESERVATION is the same multiple.** A band that only gates the single next request is
#: not a cap under concurrency. The pool sends 16 (or 32) at once, each one passes a check that
#: asks whether ONE worst case is free, and the dollars actually committed while they fly are N
#: estimates — so the cap could be crossed by up to N x (this multiple - 1) x p before any of them
#: reported back. Holding the worst case makes the in-flight total an upper bound, so the (N+1)th
#: submission is refused against what the first N could really cost.
#:
#: **Why 10, and not a number somebody liked.** It is derived from the only two hard bounds a
#: response has. The estimate assumes :data:`cmt.datagen.constants.REWRITE_TOKENS_PER_CALL` =
#: 330 in / 80 out. The only HARD bound on the output side is the request's own ``max_tokens``
#: (:data:`cmt.datagen.constants.MAX_NEW_TOKENS` = 1024, which the provider cannot exceed); on the
#: input side a rewrite prompt over an unusually long base record can plausibly run to
#: :data:`WORST_CASE_PROMPT_FACTOR` = 2x the assumed length. At the three priced rows that worst case
#: is 7.3x (deepseek 0.25/1.00), 8.4x (qwen 0.09/0.55) and 6.2x (mistral 0.075/0.20) of the
#: estimate, so 10 covers every row in the table with margin.
#: ``test_the_worst_case_multiplier_covers_every_priced_row`` re-derives those numbers from the live
#: table, so a re-priced or newly added row that breaks the bound says so.
#:
#: **What it costs.** A FLOAT of at most ``concurrency`` x 10 estimates is unspendable while
#: requests are in flight, and it is released as they land: at concurrency 16 that is 160 estimates
#: — $0.012 of Tom's $100 at the September pick's measured price ($0.0000737/call). At the end of a
#: run the float is zero. What is NOT returned is the over-charge on submissions whose cost was
#: never learned (no ``usage``, or an expired reservation), which stays on the ledger until a
#: reconciliation that is not implemented. Both are the entire price of the property.
WORST_CASE_SUBMISSION_MULTIPLIER: float = 10.0

#: How much longer than the assumed 330 input tokens a rewrite prompt can plausibly run. Used only
#: to DERIVE :data:`WORST_CASE_SUBMISSION_MULTIPLIER`'s justification (and the test that re-checks
#: it); the multiplier itself is the flat, auditable number the code enforces.
WORST_CASE_PROMPT_FACTOR: float = 2.0


def worst_case_usd_per_submission(model: str) -> float:
    """A defensible upper bound on what ONE submission to ``model`` can cost.

    :data:`WORST_CASE_SUBMISSION_MULTIPLIER` times the estimate — see that constant for the
    derivation and for why the bound is a flat multiple rather than a per-request computation (the
    per-request one would need the prompt's token count, which is not known before the prompt is
    tokenised by the provider)."""
    return WORST_CASE_SUBMISSION_MULTIPLIER * usd_per_call(model)


def derived_worst_case_multiplier(model: str, max_tokens: int = MAX_NEW_TOKENS) -> float:
    """The worst-case-over-estimate ratio for ``model``, from the two hard bounds.

    Exists so :data:`WORST_CASE_SUBMISSION_MULTIPLIER` is a CHECKED number rather than a remembered
    one: the guard test re-derives this for every priced row and fails if the flat multiplier no
    longer covers it."""
    price = price_for(model)
    if price is None:
        raise UnpricedModel(f"no price row for {model!r}, so no worst case can be derived")
    n_in, n_out = REWRITE_TOKENS_PER_CALL
    estimate = (n_in * price.usd_per_1m_input + n_out * price.usd_per_1m_output)
    worst = (
        WORST_CASE_PROMPT_FACTOR * n_in * price.usd_per_1m_input
        + int(max_tokens) * price.usd_per_1m_output
    )
    return worst / estimate


def usd_for_tokens(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """What ONE submission actually cost, from the token counts the provider reported.

    The same price row :func:`usd_per_call` uses, applied to MEASURED tokens instead of
    :data:`cmt.datagen.constants.REWRITE_TOKENS_PER_CALL`'s planning figure. An unpriced model
    returns 0.0 rather than raising: by the time a response is in hand the money is already spent,
    and raising here would lose the response as well as the dollars. A budget REFUSES an unpriced
    model up front, which is where that refusal belongs."""
    price = price_for(model)
    if price is None:
        return 0.0
    return (
        int(prompt_tokens) * price.usd_per_1m_input
        + int(completion_tokens) * price.usd_per_1m_output
    ) / 1_000_000.0


def calls_affordable(model: str, max_usd: float) -> int:
    """How many submissions ``max_usd`` buys at ``model``'s price — floored, never rounded up.

    Flooring is the direction that cannot overspend: the residue is at most one call.

    The ``1e-9`` is relative slack against binary floating point, not generosity. A budget derived by
    SUBTRACTION — the cumulative cap minus what the ledger says is already spent — lands on exact
    multiples of the per-call price that are represented a hair BELOW themselves, and a bare
    ``int()`` then silently drops a whole call to representation error. That is not conservatism, it
    is noise, and it compounds once per resumed invocation. The slack can add at most one call
    (fractions of a cent) and cannot turn a bounded run into an unbounded one."""
    if max_usd < 0:
        raise ValueError(f"max_usd must be non-negative, got {max_usd!r}")
    return int(max_usd / usd_per_call(model) + 1e-9)


def estimated_fresh_calls(n_records: int, arities: Sequence[int]) -> int:
    """The fresh-call estimate for enriching ``n_records`` over trigger-sets of the given arities.

    One lattice per trigger-set, ``2 ** arity`` cells each (the empty cell counted — filler is
    enriched through it), summed. Routes through the canonical home
    :func:`cmt.september_pools.rewrite_calls` rather than re-spelling ``n * 2 ** k`` here; the whole
    point of a ceiling is that it bounds the SAME quantity the campaign was sized on. The estimate
    ignores retries and cache hits, so it is an upper bound on the first pass and a LOWER bound once
    the retry loop is counted — which is why it is printed as guidance and the ceiling is typed by a
    human."""
    return sum(rewrite_calls(n_records, int(k)) for k in arities)


def require_call_ceiling(model: str, max_calls: int | None, estimated_calls: int) -> None:
    """Refuse to start a PAID run with no explicit call ceiling.

    A no-op for every local / fake / Anthropic / OpenAI route — those are either free or already
    bounded elsewhere, and forcing a ceiling on them would make every existing test and every
    offline enrichment newly fail. Only the ``openrouter:`` scheme (the September rewriter route,
    the one that bills against Tom's $100) is gated."""
    if max_calls is not None:
        if max_calls <= 0:
            raise ValueError(f"--max-calls must be a positive integer, got {max_calls!r}")
        return
    if not is_openrouter_model(model):
        return
    price = price_for(model)
    cost_line = (
        f"  estimated cost at the list price VERIFIED 2026-09-05 (re-check before spending): "
        f"${estimated_calls * usd_per_call(model):,.2f}\n"
        if price is not None
        else "  estimated cost: UNKNOWN (this model has no row in the price table)\n"
    )
    raise SpendCeilingRequired(
        f"{model!r} is a PAID OpenRouter route, so --max-calls is REQUIRED (there is no default "
        f"ceiling: a default would look like a cap while being a number nobody chose).\n"
        f"  estimated FRESH generate calls for the work you asked for: {estimated_calls:,}\n"
        f"{cost_line}"
        f"  retries add to that (up to 3 per non-ok cell), and cache HITS subtract from it.\n"
        f"Re-run with --max-calls <N> (and optionally --max-usd <N>). The rewrite cache persists, "
        f"so a run that stops at its ceiling resumes on the next invocation and pays nothing twice."
    )


# ---------------------------------------------------------------------------
# The CUMULATIVE ledger: one running total for the whole campaign, across processes
# ---------------------------------------------------------------------------

#: The ledger's schema version. Bumped for a shape change; version 2 added the ``reservations`` map
#: (durable in-flight authorisation). A version this reader does not KNOW is CORRUPT — a newer
#: writer's file read by an older reader would otherwise be silently mis-totalled.
LEDGER_VERSION = 2

#: Versions this reader understands. A version-1 file has no ``reservations`` key and that absence
#: has exactly one meaning (nothing was in flight when it was written), so it is read rather than
#: refused; it is rewritten at :data:`LEDGER_VERSION` on the next charge. Refusing it instead would
#: strand a campaign that had already spent money under the older shape, which is the one thing a
#: cumulative ledger must never make an operator work around.
READABLE_LEDGER_VERSIONS: tuple[int, ...] = (1, 2)

#: How long a reservation may sit in the ledger before the NEXT invocation treats its owner as dead
#: and expires it to the estimate. 15 minutes: an in-flight OpenRouter request is seconds, and the
#: client's own six-attempt backoff tops out around two minutes, so anything past this is a process
#: that is not coming back. Too SHORT would expire a live sibling's request (double-charging it —
#: safe for the cap, wasteful); too LONG would let a killed run's headroom sit unusable, or, worse,
#: be silently re-granted if the TTL never fired at all.
RESERVATION_TTL_SECONDS: float = 900.0


@dataclass(frozen=True)
class Reservation:
    """One in-flight submission's durable claim on the cap. Returned by
    :meth:`CallBudget.charge_submission` and handed back to :meth:`CallBudget.settle`.

    **:attr:`usd` is the WORST CASE, not the estimate**, and the distinction is the whole of the
    second audit's finding. A reservation exists to make a request's possible cost visible to every
    other thread and every sibling invocation WHILE it is in flight; holding the 330/80 estimate
    made that claim smaller than what the request could actually cost, so N concurrent submissions
    could each be authorised against headroom that only covered their estimates and the ledger
    learned the difference after the money was gone. Holding
    :data:`WORST_CASE_SUBMISSION_MULTIPLIER` x the estimate makes the in-flight claim an UPPER
    bound, so the cap is measured against the most those requests could cost rather than the least.

    :attr:`estimate` is kept beside it because the two are different questions and both are asked:
    the worst case is what is HELD, the estimate is what the ceiling arithmetic
    (:func:`calls_affordable`, :attr:`CallBudget.estimated_usd`) is denominated in. Collapsing them
    into one number is how a guard band ends up sizing a call ceiling."""

    id: str
    model: str
    #: Dollars HELD against the cap while this submission is in flight — the worst case.
    usd: float
    #: The static per-call estimate this submission was sized at. Provenance, not enforcement.
    estimate: float = 0.0


@dataclass(frozen=True)
class LedgerTotals:
    """What the ledger holds, after a read or a charge. Recorded numbers, never asserted (D15)."""

    submissions: int
    usd: float
    actual_usage_calls: int
    estimated_usage_calls: int
    #: Dollars held by reservations that have not settled — this process's and every sibling's.
    reserved_usd: float = 0.0
    #: How many such reservations are outstanding.
    reservations: int = 0
    #: How many reservations have ever been EXPIRED by the recovery rule (a killed run's claim,
    #: charged to the campaign at the WORST CASE). Provenance for a human reading the file: a rising
    #: count means runs are dying mid-request, and it is also how much of the total is known to be
    #: an over-count awaiting a reconciliation that is not implemented.
    expired_reservations: int = 0

    @property
    def committed_usd(self) -> float:
        """Settled spend PLUS everything in flight — what a cap has to be measured against."""
        return self.usd + self.reserved_usd


@contextmanager
def ledger_lock(path: Path) -> Iterator[None]:
    """Hold an EXCLUSIVE OS lock covering every read and write of the ledger at ``path``. One home.

    **Windows and Linux behind one name.** This is authored on a Windows laptop and runs on a Linux
    cluster, so ``msvcrt.locking`` and ``fcntl.flock`` are both here and the caller sees neither.

    **Why the lock is on a SIDECAR and the data file is replaced atomically.** The lock used to be
    taken on the ledger file itself, which meant the ledger had to be created (empty) before the
    first charge could lock it — so a zero-byte file was a legitimate state and had to read as
    unspent. That is precisely the shape a kill between ``truncate()`` and the buffered write
    leaves behind, so one crash granted the next run a fresh $100. Splitting the two fixes both
    halves at once: ``<name>.lock`` is the only thing created empty, and the ledger itself is only
    ever produced whole by :func:`os.replace`. An empty ledger is therefore impossible for this code
    to write, and :class:`CorruptSpendLedger` is the right answer when one is found.

    **Why an OS lock and not just the atomic rename.** The rename makes the WRITE atomic and does
    nothing about the read-modify-write around it: two processes read the same total, each adds its
    own charge, and each renames — the second silently discards the first's spend, which is exactly
    the lost update a cumulative cap cannot tolerate. Mutual exclusion has to span the read, so it
    has to be a lock. And it has to be an OS lock rather than a lock-file PROTOCOL (create-to-claim,
    delete-to-release): the kernel releases these when the holder dies, so a killed run leaves
    nothing behind, whereas a claimed lock file wedges every later invocation behind a process that
    no longer exists — and the natural fix for that (a staleness timeout) is just the lost update
    again, on a timer.

    NOT reentrant: every ledger method takes it exactly once and none of them call each other.
    Windows' ``LK_LOCK`` retries for ~10 seconds and then raises; that is a loud failure on a
    contended ledger, which is the right direction — a charge that cannot be recorded must not
    proceed."""
    lock_path = path.parent / (path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if not lock_path.exists():
        lock_path.touch()
    handle = open(lock_path, "r+", encoding="utf-8", newline="")
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


class SpendLedger:
    """The CUMULATIVE record of what the September rewrite has spent AND has in flight.

    **Why this exists.** :class:`CallBudget` is per-process, and the runbook launches several
    invocations (two enrichment passes, a response stage, any resume after a ceiling stop). Passing
    each of them ``--max-usd 100`` therefore authorised $100 EACH — an audit finding, and the
    arithmetic is not subtle: four invocations is $400 against a $100 ruling. The alternative on
    offer, "the operator subtracts what previous runs spent and passes the remainder", puts the cap
    in a human's head between two shell commands; the whole reason the ceiling is code and not a
    runbook line is that a human's arithmetic is not what should stand between a defect and a bill.

    So every invocation passes the SAME ``--max-usd 100`` and THIS file is what makes that one
    hundred dollars. Every read and every write happens under :func:`ledger_lock`, and every write
    lands by :func:`os.replace` — the read-modify-write is mutually exclusive, and the file is never
    observed half-written.

    **Reservations, and the recovery rule.** A submission is authorised by writing a RESERVATION
    here before the request leaves, and closed by :meth:`settle_reservation` when the response
    arrives. Both steps are one locked read-modify-write, so a 16-wide pool and a sibling invocation
    are bounded by the same file rather than by three copies of a stale total. Money in flight is
    therefore visible on disk, which is what makes the next property possible:

        **A reservation whose owner died is EXPIRED, never dropped.** The next invocation calls
        :meth:`reconcile_stale_reservations`, which charges every reservation older than
        :data:`RESERVATION_TTL_SECONDS` and belonging to another run to the campaign AT THE ESTIMATE,
        counted as an estimated (not measured) call. A killed run therefore costs the campaign one
        estimate per request it had in flight, instead of costing it nothing and handing the next
        run the same headroom over again. The estimate can over-count (the request may never have
        been billed) and that is the deliberate direction: over-counting stops the campaign a few
        cents early, under-counting is unbounded across k kills.

    **Missing versus corrupt.** A missing file is the campaign's first paid call: totals start at
    zero and no file is created by reading. A file that exists and cannot be read AS A LEDGER — not
    JSON, EMPTY, not an object, an unknown ``version``, a missing / non-numeric / negative total, a
    malformed reservation — raises :class:`CorruptSpendLedger` and the run stops. The two must never
    be confused, which is why reading is strict about shape rather than forgiving: a forgiving
    reader turns a truncated write into a fresh $100.

    **There is deliberately no --reset-ledger.** A flag that zeroes the record of money already
    spent is reached for at exactly one moment — when the ceiling binds and the operator is in a
    hurry — and at that moment it converts the cumulative cap back into the per-process cap this
    class exists to replace. Starting over is still possible; it just has to be a deliberate act
    (delete the file, or point ``--spend-ledger`` at a new one), which leaves a trace in shell
    history and cannot be done by adding one word to a command that is already in the runbook."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    # -- reading ----------------------------------------------------------------------------------

    @staticmethod
    def _parse(text: str, path: Path) -> tuple[LedgerTotals, dict[str, dict[str, Any]]]:
        """Strict parse into (totals, reservations). EMPTY text is CORRUPT, not unspent.

        The one forgiving case used to be the opposite of this, and it was the defect: a zero-byte
        file read as a missing ledger, so a kill mid-write granted the run the whole cap again. The
        write is atomic now, so this code cannot produce a zero-byte ledger and one on disk means
        something happened that nobody has looked at yet."""
        if not text.strip():
            raise CorruptSpendLedger(
                f"the spend ledger at {path} exists but is EMPTY. It is REFUSING rather than "
                f"starting over from zero: an empty ledger and an unspent one are indistinguishable "
                f"from here, and guessing the second hands this run the whole cap again. This code "
                f"writes the ledger atomically (temp file + os.replace), so it cannot have written "
                f"a zero-byte file — inspect what did. If the campaign really is starting fresh, "
                f"delete the file deliberately (there is no --reset-ledger, by design)."
            )
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CorruptSpendLedger(
                f"the spend ledger at {path} is not readable JSON ({exc}). It is REFUSING rather "
                f"than starting over from zero: an unreadable ledger and an unspent one look "
                f"identical from here, and guessing the second hands this run the whole cap again. "
                f"Inspect the file. If the campaign really is starting fresh, delete it "
                f"deliberately (there is no --reset-ledger, by design)."
            ) from exc
        if not isinstance(raw, dict):
            raise CorruptSpendLedger(f"the spend ledger at {path} is not a JSON object")
        if raw.get("version") not in READABLE_LEDGER_VERSIONS:
            raise CorruptSpendLedger(
                f"the spend ledger at {path} is version {raw.get('version')!r}, and this code "
                f"reads versions {READABLE_LEDGER_VERSIONS}. Refusing rather than mis-totalling a "
                f"shape it does not know."
            )
        values: dict[str, float] = {}
        for field_name in ("submissions", "usd", "actual_usage_calls", "estimated_usage_calls"):
            value = raw.get(field_name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
                raise CorruptSpendLedger(
                    f"the spend ledger at {path} has a missing or non-numeric-or-negative "
                    f"{field_name!r} ({value!r}); a total that cannot be read is not a total"
                )
            values[field_name] = float(value)
        expired = raw.get("expired_reservations", 0)
        if not isinstance(expired, int) or isinstance(expired, bool) or expired < 0:
            raise CorruptSpendLedger(
                f"the spend ledger at {path} has a non-integer 'expired_reservations' "
                f"({expired!r})"
            )
        reservations = SpendLedger._parse_reservations(raw.get("reservations"), path)
        reserved_usd = sum(float(r["usd"]) for r in reservations.values())
        return (
            LedgerTotals(
                submissions=int(values["submissions"]),
                usd=float(values["usd"]),
                actual_usage_calls=int(values["actual_usage_calls"]),
                estimated_usage_calls=int(values["estimated_usage_calls"]),
                reserved_usd=reserved_usd,
                reservations=len(reservations),
                expired_reservations=int(expired),
            ),
            reservations,
        )

    @staticmethod
    def _parse_reservations(raw: Any, path: Path) -> dict[str, dict[str, Any]]:
        """The in-flight map, strictly. Absent is EMPTY (a version-1 file, or a quiet ledger)."""
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise CorruptSpendLedger(
                f"the spend ledger at {path} has a non-object 'reservations' ({type(raw).__name__})"
            )
        out: dict[str, dict[str, Any]] = {}
        for key, entry in raw.items():
            if not isinstance(entry, dict):
                raise CorruptSpendLedger(
                    f"the spend ledger at {path} has a non-object reservation {key!r}"
                )
            usd = entry.get("usd")
            created = entry.get("created")
            run_id = entry.get("run_id")
            if (
                not isinstance(usd, (int, float)) or isinstance(usd, bool) or usd < 0
                or not isinstance(created, (int, float)) or isinstance(created, bool)
                or not isinstance(run_id, str) or not run_id
            ):
                raise CorruptSpendLedger(
                    f"the spend ledger at {path} has a malformed reservation {key!r} ({entry!r}); "
                    f"an unreadable in-flight claim is dollars nobody can account for"
                )
            out[str(key)] = dict(entry)
        return out

    def read(self) -> LedgerTotals:
        """The cumulative totals, UNDER THE LOCK. Zeros (creating nothing) when there is no file.

        Taking the lock to read is not ceremony: a lock-free read can land between a concurrent
        writer's read and its write and see a total that is about to be superseded, and every
        authorisation in this module is derived from a read. The lock is on a sidecar, so reading
        still creates no ledger."""
        with ledger_lock(self.path):
            return self._read_locked()

    def _read_locked(self) -> LedgerTotals:
        totals, _ = self._load_locked()
        return totals

    def _load_locked(self) -> tuple[LedgerTotals, dict[str, dict[str, Any]]]:
        if not self.path.exists():
            return LedgerTotals(0, 0.0, 0, 0), {}
        return self._parse(self.path.read_text(encoding="utf-8"), self.path)

    # -- writing ----------------------------------------------------------------------------------

    def _write_locked(
        self,
        totals: LedgerTotals,
        reservations: dict[str, dict[str, Any]],
        model: str,
    ) -> None:
        """Replace the ledger ATOMICALLY: whole file to a temp name, fsync, :func:`os.replace`.

        A reader therefore sees the old bytes or the new bytes and never a prefix of either. The
        in-place ``truncate()``-then-write it replaces had a window in which the file was zero
        bytes, and a kill inside that window used to read back as a campaign that had spent
        nothing."""
        payload = {
            "version": LEDGER_VERSION,
            "submissions": totals.submissions,
            "usd": totals.usd,
            "actual_usage_calls": totals.actual_usage_calls,
            "estimated_usage_calls": totals.estimated_usage_calls,
            "expired_reservations": totals.expired_reservations,
            "reservations": reservations,
            # Provenance only — never read back, never summed. The last model and the last
            # update are what a human needs to recognise the file; the TOTALS are the contract.
            "last_model": model,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.parent / f"{self.path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as handle:
                handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        finally:
            if tmp.exists():  # pragma: no cover - only on a failed write
                tmp.unlink()

    def charge(
        self, *, model: str, submissions: int, usd: float, actual: bool
    ) -> LedgerTotals:
        """Add one charge to the cumulative totals and return them. Read-modify-write under lock.

        ``actual`` says whether ``usd`` came from a provider ``usage`` block or from the static
        estimate; the two are counted separately so a reader can tell how much of the running total
        is measured (:mod:`cmt.datagen.constants`'s ``REWRITE_TOKENS_PER_CALL`` is a planning figure,
        and a ledger that hid which half was which would make it impossible to tell whether the
        campaign's own numbers had ever been checked against a bill)."""
        with ledger_lock(self.path):
            before, reservations = self._load_locked()
            after = self._added(before, submissions=submissions, usd=usd, actual=actual)
            self._write_locked(after, reservations, model)
            return after

    @staticmethod
    def _added(
        before: LedgerTotals, *, submissions: int, usd: float, actual: bool, expired: int = 0
    ) -> LedgerTotals:
        """``before`` plus one charge — the ONE spelling of the accumulation arithmetic."""
        return LedgerTotals(
            submissions=before.submissions + int(submissions),
            usd=before.usd + float(usd),
            actual_usage_calls=before.actual_usage_calls + (int(submissions) if actual else 0),
            estimated_usage_calls=(
                before.estimated_usage_calls + (0 if actual else int(submissions))
            ),
            reserved_usd=before.reserved_usd,
            reservations=before.reservations,
            expired_reservations=before.expired_reservations + int(expired),
        )

    # -- reservations -----------------------------------------------------------------------------

    def reserve(
        self,
        *,
        model: str,
        reservation_id: str,
        run_id: str,
        usd: float,
        estimate: float | None = None,
        cap_usd: float | None = None,
        required_headroom: float = 0.0,
        now: float | None = None,
    ) -> LedgerTotals:
        """AUTHORISE one submission, durably, before it is sent. Returns the post-reserve totals.

        The whole check-and-commit happens inside ONE hold of :func:`ledger_lock`, which is what
        makes authorisation transactional: two processes (or sixteen threads) cannot both read the
        same headroom and both decide they can afford it, because the second one reads a total that
        already includes the first one's reservation.

        ``cap_usd`` / ``required_headroom`` make the decision the ledger's rather than the caller's:
        a reservation that would leave less than ``required_headroom`` under ``cap_usd`` is REFUSED
        (:class:`SpendCeilingReached`) and nothing is written. A caller that checked first and then
        reserved would have released the lock in between, which is the race this exists to close.

        **``usd`` is the WORST CASE one submission can cost, not its estimate** — the caller
        (:meth:`CallBudget.charge_submission`) sizes it at
        :data:`WORST_CASE_SUBMISSION_MULTIPLIER` x the per-call estimate. Holding the estimate made
        the transaction above correct about the wrong quantity: N threads each reserved p and each
        passed a check that only ever asked whether p was free, so N concurrent responses could
        together cost up to 10Np against headroom that had cleared Np. Reserving the upper bound is
        what makes "the second one reads a total that already includes the first one's reservation"
        a statement about dollars that could be spent rather than dollars that probably will be.
        ``estimate`` rides the entry as provenance for a human reading the file (and for a future
        reconciliation); nothing enforces against it."""
        stamp = time.time() if now is None else now
        with ledger_lock(self.path):
            totals, reservations = self._load_locked()
            if cap_usd is not None:
                headroom = cap_usd - totals.committed_usd
                if headroom < max(float(usd), float(required_headroom)):
                    raise SpendCeilingReached(
                        f"the CUMULATIVE spend ledger at {self.path} has "
                        f"${headroom:,.6f} of headroom under a cap of ${cap_usd:,.2f} "
                        f"(${totals.usd:,.6f} settled, ${totals.reserved_usd:,.6f} in flight), "
                        f"which does not cover the ${required_headroom:,.6f} worst case for one "
                        f"submission to {model}. The request was refused before it was sent.",
                        {
                            "cumulative_usd_millicents": int(round(totals.usd * 100_000)),
                            "reserved_usd_millicents": int(round(totals.reserved_usd * 100_000)),
                            "submissions": totals.submissions,
                        },
                    )
            reservations[reservation_id] = {
                "usd": float(usd),
                "estimate": float(usd if estimate is None else estimate),
                "run_id": run_id,
                "model": model,
                "created": float(stamp),
                "pid": os.getpid(),
            }
            after = LedgerTotals(
                submissions=totals.submissions,
                usd=totals.usd,
                actual_usage_calls=totals.actual_usage_calls,
                estimated_usage_calls=totals.estimated_usage_calls,
                reserved_usd=totals.reserved_usd + float(usd),
                reservations=totals.reservations + 1,
                expired_reservations=totals.expired_reservations,
            )
            self._write_locked(after, reservations, model)
            return after

    def settle_reservation(
        self, *, model: str, reservation_id: str, usd: float, actual: bool
    ) -> LedgerTotals:
        """Close one reservation at what it actually cost, RELEASING the worst case it held.

        This is the "settle down" half of reserve-at-worst-case: the entry holds
        :data:`WORST_CASE_SUBMISSION_MULTIPLIER` x the estimate while the request is in flight, and
        ``usd`` — the real cost from the provider's own ``usage`` block — replaces it here. The
        difference goes back to the campaign's headroom, so the guard band is a float held only for
        the duration of a request rather than a permanent tax on the cap.

        A reservation id that is no longer there is NOT an error: the recovery rule may already have
        expired it (a run that stalled past :data:`RESERVATION_TTL_SECONDS`). The charge still
        lands, so that submission is counted twice — once at the worst case by the expiry, once at
        its real cost here. That over-counts, which is the safe direction; the alternative (skip the
        charge) would let a slow request be free."""
        with ledger_lock(self.path):
            totals, reservations = self._load_locked()
            held = reservations.pop(reservation_id, None)
            released = float(held["usd"]) if held is not None else 0.0
            after = LedgerTotals(
                submissions=totals.submissions + 1,
                usd=totals.usd + float(usd),
                actual_usage_calls=totals.actual_usage_calls + (1 if actual else 0),
                estimated_usage_calls=totals.estimated_usage_calls + (0 if actual else 1),
                reserved_usd=max(0.0, totals.reserved_usd - released),
                reservations=max(0, totals.reservations - (1 if held is not None else 0)),
                expired_reservations=totals.expired_reservations,
            )
            self._write_locked(after, reservations, model)
            return after

    def reconcile_stale_reservations(
        self, *, run_id: str, ttl_seconds: float = RESERVATION_TTL_SECONDS, now: float | None = None
    ) -> tuple[LedgerTotals, int]:
        """THE RECOVERY RULE. Expire every dead run's in-flight claim into the campaign total.

        A reservation qualifies when it belongs to a DIFFERENT run (``run_id``) and is older than
        ``ttl_seconds``. It is removed and the dollars it HELD are charged to the campaign as an
        ESTIMATED call, so a run killed between "sent" and "settled" costs the campaign something
        rather than nothing. Returns the totals and how many were expired.

        **Expiry charges the WORST CASE**, because that is what the entry holds (see
        :meth:`reserve`). A killed run is precisely the case where nothing is known about what the
        request cost — there is no ``usage`` block, because there is no response — so the charge
        has to be an upper bound rather than a guess. Charging the estimate would let a campaign
        that dies repeatedly mid-request drift under the cap by the guard band each time, which is
        the same overshoot reserve-at-worst-case exists to close, arriving by a different door.

        **The ledger therefore OVER-COUNTS an expired reservation, deliberately and permanently.**
        A submission that was killed after 30 tokens is charged as though it had run to
        ``MAX_NEW_TOKENS`` over a doubled prompt. That is the safe direction — the ledger reads
        higher than the true bill, so the cap binds early rather than late — and it is the only
        direction available without the provider's own record of what was billed. A RECONCILIATION
        pass against OpenRouter's generation API could later release the difference; it is NOT
        implemented here, and the number to reconcile is recoverable because each entry carries
        both its ``usd`` (what was held and charged) and its ``estimate``.

        This is the whole of defect (3): without it, a kill after the HTTP submission left no charge
        anywhere, the next invocation read the same total, and k kills bought k full caps."""
        stamp = time.time() if now is None else now
        with ledger_lock(self.path):
            totals, reservations = self._load_locked()
            stale = [
                key
                for key, entry in reservations.items()
                if entry.get("run_id") != run_id
                and (stamp - float(entry.get("created", 0.0))) > ttl_seconds
            ]
            if not stale:
                return totals, 0
            expired_usd = 0.0
            last_model = "(expired reservation)"
            for key in stale:
                entry = reservations.pop(key)
                expired_usd += float(entry["usd"])
                last_model = str(entry.get("model", last_model))
            after = LedgerTotals(
                submissions=totals.submissions + len(stale),
                usd=totals.usd + expired_usd,
                actual_usage_calls=totals.actual_usage_calls,
                estimated_usage_calls=totals.estimated_usage_calls + len(stale),
                reserved_usd=max(0.0, totals.reserved_usd - expired_usd),
                reservations=max(0, totals.reservations - len(stale)),
                expired_reservations=totals.expired_reservations + len(stale),
            )
            self._write_locked(after, reservations, last_model)
            return after, len(stale)


@dataclass
class CallBudget:
    """A SUBMISSION counter that stops a paid run exactly at its ceiling.

    ``max_calls`` is the operator's explicit ceiling; ``max_usd`` (optional, and REQUIRING a
    ``ledger``) is converted to a call ceiling through the price table and the two bind as a
    MINIMUM, so whichever the operator meant as the tighter one wins without them having to work out
    which that is.

    **The unit is one HTTP SUBMISSION, not one logical rewrite** (see the module docstring for the
    audit finding that moved it). Two methods, and which one a caller uses is the whole design:

    * :meth:`charge_submission` CONSUMES, and only :func:`cmt.datagen.model_clients.generate_openrouter`
      calls it — on the request that is about to leave, so the client's own retries are billed like
      the attempts they are. It raises :class:`SpendCeilingReached` rather than returning short,
      because there is nothing sensible for a half-sent request to do, and it returns the
      :class:`Reservation` the caller must hand back to :meth:`settle`.
    * :attr:`remaining` PEEKS, and the enricher above uses it to size the batch it is about to send.
      A peek cannot double-count with the charge below it, which is the property that lets the
      ceiling be enforced at the boundary while still being a CLEAN stop upstairs.

    ``take(n)`` is the shared call-count primitive under both (grant up to ``n``, advance by what was
    granted). :meth:`charge_submission` holds :attr:`_lock` across the WHOLE take-and-reserve — the
    grant and the durable ledger reservation are one critical section, because a 16-wide ThreadPool
    that released the lock between them would let sixteen threads grant themselves the same
    headroom.

    ``extra_models`` names every OTHER model this budget may be charged for. ``harmful-responses``
    hands one budget to both halves of a refusal/compliance pair and both halves are free-text
    operator flags; before this field the second model's submissions settled at the FIRST model's
    price. Every named paid model must be PRICED whenever this budget records dollars (a ledger) or
    enforces them (a cap), and the ceiling is derived from the DEAREST of them."""

    model: str
    max_calls: int
    max_usd: float | None = None
    ledger: SpendLedger | None = None
    #: Other models this budget may be charged for (see the class docstring).
    extra_models: tuple[str, ...] = ()
    submissions: int = 0
    stopped: bool = False
    #: What this process has recorded as spent — actual provider usage where the response carried
    #: it, the static estimate where it did not.
    usd_spent: float = 0.0
    #: The WORST CASE held for THIS process's submissions that are in flight but not yet settled
    #: (:data:`WORST_CASE_SUBMISSION_MULTIPLIER` x the estimate each — see :class:`Reservation`). A
    #: local mirror of this run's share of the ledger's ``reserved_usd``; the cap is measured
    #: against the LEDGER's figure, which also sees a sibling invocation's in-flight requests.
    usd_reserved: float = 0.0
    actual_usage_calls: int = 0
    estimated_usage_calls: int = 0
    ceiling: int = field(init=False)
    #: This run's identity in the ledger. Reservations are tagged with it, and the recovery rule
    #: expires only reservations belonging to some OTHER run.
    run_id: str = field(init=False, default="")
    #: The campaign-wide SETTLED total this budget has seen, refreshed from the ledger on every
    #: charge. ``max_usd`` is measured against this plus :attr:`cumulative_reserved_usd`, never
    #: against what this process alone has spent.
    cumulative_usd: float = field(init=False, default=0.0)
    #: The campaign-wide IN-FLIGHT total (this run's reservations and every sibling's).
    cumulative_reserved_usd: float = field(init=False, default=0.0)
    #: How many dead runs' reservations this budget expired at construction (D15: recorded).
    expired_reservations: int = field(init=False, default=0)
    _usd_per_call: float = field(init=False, default=0.0, repr=False)
    _per_call: dict[str, float] = field(init=False, default_factory=dict, repr=False)
    _seq: int = field(init=False, default=0, repr=False)
    _lock: threading.Lock = field(
        init=False, repr=False, compare=False, default_factory=threading.Lock
    )

    def __post_init__(self) -> None:
        if self.max_calls <= 0:
            raise ValueError(f"max_calls must be a positive integer, got {self.max_calls!r}")
        self.run_id = uuid.uuid4().hex
        # EVERY model this budget may be charged for is priced, or the budget refuses — whenever
        # this budget will RECORD dollars (it has a ledger) or ENFORCE them (it has a cap). An
        # unpriced model settles at $0.00, so it is a bill the ledger cannot see and a cap cannot
        # bind; "we only passed --max-calls" is not an exemption, because a paid route always
        # resolves a ledger (:func:`budget_from_flags`) and therefore always writes dollars down.
        # A budget with NEITHER a ledger nor a cap is a pure call counter, records nothing, and is
        # exempt — that is the only shape a price is not needed for.
        prices_dollars = self.ledger is not None or self.max_usd is not None
        for named in (self.model, *self.extra_models):
            if prices_dollars and is_openrouter_model(named) and price_for(named) is None:
                raise UnpricedModel(
                    f"{named!r} is a PAID OpenRouter route with no row in "
                    f"cmt.datagen.constants.SEPTEMBER_REWRITER_CANDIDATES, so its submissions would "
                    f"settle at $0.00 and the campaign ledger would record a run that spent "
                    f"nothing. Add the row (re-checking the live price first) or do not name this "
                    f"model."
                )
            self._per_call[openrouter_model_id(named)] = (
                0.0 if price_for(named) is None else usd_per_call(named)
            )
        # The DEAREST declared model prices the ceiling: with two paid halves under one budget, the
        # conservative one is the only one that cannot over-authorise.
        self._usd_per_call = max(self._per_call.values(), default=0.0)
        if self.max_usd is not None and self.ledger is None:
            raise SpendCeilingRequired(
                "a dollar ceiling REQUIRES a cumulative ledger. Without one, --max-usd is a "
                "PER-PROCESS cap that authorises its full value once per invocation — four "
                "commands is $400 against a $100 ruling, which is the defect the ledger exists to "
                "close. Build the budget through cmt.datagen.spend.budget_from_flags (it resolves "
                "the ledger for any openrouter: route), or pass ledger=SpendLedger(path)."
            )
        # Reconcile what a killed run left behind BEFORE reading the total this run is bounded by:
        # a reservation with no settlement is money that was probably spent, and it must be part of
        # the campaign's total rather than headroom handed out a second time.
        if self.ledger is not None:
            _, self.expired_reservations = self.ledger.reconcile_stale_reservations(
                run_id=self.run_id
            )
            totals = self.ledger.read()
            self.cumulative_usd = totals.usd
            self.cumulative_reserved_usd = totals.reserved_usd
        ceiling = int(self.max_calls)
        if self.max_usd is not None:
            # The dollars available to THIS process are the cap MINUS what the campaign already
            # spent AND what it currently has in flight: --max-usd is the cumulative ruling, so
            # every invocation passes the same number.
            ceiling = min(
                ceiling,
                calls_affordable(
                    self._dearest_model(),
                    max(0.0, self.max_usd - self.cumulative_usd - self.cumulative_reserved_usd),
                ),
            )
        self.ceiling = ceiling

    def _dearest_model(self) -> str:
        """The declared model with the highest per-call estimate — the one the ceiling is priced at."""
        best, best_usd = self.model, self._per_call.get(openrouter_model_id(self.model), 0.0)
        for named in self.extra_models:
            usd = self._per_call.get(openrouter_model_id(named), 0.0)
            if usd > best_usd:
                best, best_usd = named, usd
        return best

    @property
    def models(self) -> tuple[str, ...]:
        """Every model this budget may be charged for, primary first."""
        return (self.model, *self.extra_models)

    @property
    def usd_headroom(self) -> float | None:
        """Dollars left under the CUMULATIVE cap, or ``None`` when no USD cap was given.

        Settled spend AND everything in flight are subtracted: dollars a sibling invocation has
        committed are not this run's to authorise."""
        if self.max_usd is None:
            return None
        return max(0.0, self.max_usd - self.cumulative_usd - self.cumulative_reserved_usd)

    @property
    def worst_case_usd(self) -> float:
        """The headroom one submission must find free before it may be sent.

        :data:`WORST_CASE_SUBMISSION_MULTIPLIER` times the dearest declared model's estimate — the
        pre-flight guard band that keeps a single unusually expensive response from being the thing
        that carries the ledger past the cap."""
        return WORST_CASE_SUBMISSION_MULTIPLIER * self._usd_per_call

    @property
    def remaining(self) -> int:
        """Submissions still affordable under the effective ceiling. A PEEK: consumes nothing.

        Bounded by BOTH the static call ceiling and the dollars still under the cumulative cap. The
        second bound is what makes the ceiling respond to what was actually billed rather than to
        the token estimate the call ceiling was derived from: if real calls cost more than the
        estimate, the headroom shrinks faster than the call count and this number falls with it.

        It also reports ZERO once the headroom no longer covers :attr:`worst_case_usd`, so the peek
        that sizes a batch and the charge that authorises each request agree on when the run is
        over — a peek that promised calls the boundary would refuse would turn every clean stop into
        a raised exception."""
        left = max(0, self.ceiling - self.submissions)
        headroom = self.usd_headroom
        if headroom is not None and self._usd_per_call > 0:
            if headroom < self.worst_case_usd:
                return 0
            left = min(left, int(headroom / self._usd_per_call))
        return left

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def take(self, n: int) -> int:
        """Consume up to ``n`` submissions; returns how many were granted (``<= n``).

        A short grant sets :attr:`stopped`, and so does a grant that lands exactly on the ceiling —
        the flag means "the ceiling bound this run", which is what the caller reports as the partial
        state, and a run that consumed its last unit has been bound whether or not it asked for one
        more. The counter is advanced by what was GRANTED, so a run stops at exactly ``ceiling``
        submissions and never at ``ceiling`` plus a batch."""
        with self._lock:
            return self._take_locked(n)

    def _take_locked(self, n: int) -> int:
        """:meth:`take` with :attr:`_lock` ALREADY HELD — so a caller that must not release the lock
        between granting and reserving (``charge_submission``) can do both in one critical section."""
        if n <= 0:
            return 0
        allowed = min(n, self.remaining)
        self.submissions += allowed
        if allowed < n or self.remaining <= 0:
            self.stopped = True
        return allowed

    def charge_submission(self, model: str | None = None) -> Reservation:
        """AUTHORISE ONE submission — durably — or refuse the request that was about to be sent.

        The choke point's own line. Called immediately before ``chat.completions.create``, so the
        quantity counted is the quantity billed: a retry is a submission, six transport attempts are
        six units, and the SDK's own hidden retry layer is disabled so an attempt is an attempt.

        ``model`` is the route's model and is VERIFIED against the models this budget was built over
        (:class:`BudgetModelMismatch`): one budget serving two operator-named routes used to settle
        the second one's calls at the first one's price.

        The grant and the durable reservation are ONE critical section, held under both
        :attr:`_lock` (against the 16-wide pool in this process) and the ledger's OS lock (against
        every sibling invocation). The returned :class:`Reservation` must be handed to
        :meth:`settle`, which is why the caller's ``settle`` sits in a ``finally``."""
        charged = self.model if model is None else model
        key = openrouter_model_id(charged)
        if key not in self._per_call:
            raise BudgetModelMismatch(
                f"this budget was built over {list(self._per_call)} and was charged for "
                f"{charged!r}. A budget that accepted any model would settle that model's calls at "
                f"the price of a different one, so the campaign ledger would record dollars that "
                f"were never billed and miss dollars that were. Declare it with "
                f"CallBudget(..., extra_models=(...)) or build a budget per model."
            )
        per_call = self._per_call[key]
        with self._lock:
            if self._take_locked(1) == 0:
                raise SpendCeilingReached(
                    f"SPEND CEILING reached for {charged}: {self.submissions:,} HTTP submissions "
                    f"made by this process against a ceiling of {self.ceiling:,}, "
                    f"${self.cumulative_usd:,.4f} spent and "
                    f"${self.cumulative_reserved_usd:,.4f} in flight for the campaign against a "
                    f"cumulative cap of "
                    f"{'none' if self.max_usd is None else f'${self.max_usd:,.2f}'}, and this "
                    f"request was refused before it was sent. Every rewrite already paid for is "
                    f"frozen in the rewrite cache, so re-running resumes and pays nothing twice.",
                    self.state(),
                )
            self._seq += 1
            # RESERVE AT THE WORST CASE. The dollars held while this request is in flight are the
            # most it could cost, not the 330/80 estimate of what it probably costs — see
            # :class:`Reservation`. With the estimate held, sixteen concurrent submissions put 16p
            # against the cap while being capable of 160p, so the cap could be crossed by the
            # difference before a single response came back to report it; with the worst case held,
            # in-flight dollars are an upper bound and the ceiling refuses the submission that would
            # cross it. The float is released down to the actual cost by :meth:`settle`.
            worst_case = WORST_CASE_SUBMISSION_MULTIPLIER * per_call
            reservation = Reservation(
                id=f"{self.run_id}:{self._seq}", model=charged, usd=worst_case, estimate=per_call
            )
            if self.ledger is not None:
                try:
                    totals = self.ledger.reserve(
                        model=charged,
                        reservation_id=reservation.id,
                        run_id=self.run_id,
                        usd=worst_case,
                        estimate=per_call,
                        cap_usd=self.max_usd,
                        # The ADMISSION test, spelled from the constant rather than from
                        # ``worst_case`` above: "how much must be free before this may be sent" and
                        # "how much does this hold while it is in flight" are two questions that
                        # happen to have the same answer. Deriving one from the other would let a
                        # change to the hold silently move the guard band with it.
                        required_headroom=(
                            WORST_CASE_SUBMISSION_MULTIPLIER * per_call
                            if self.max_usd is not None
                            else 0.0
                        ),
                    )
                except SpendCeilingReached:
                    # The ledger refused: give the call unit back, so the counter reports what was
                    # actually sent rather than what was attempted, and mark the run stopped.
                    self.submissions -= 1
                    self.stopped = True
                    raise
                self.cumulative_usd = totals.usd
                self.cumulative_reserved_usd = totals.reserved_usd
            else:
                self.cumulative_reserved_usd += worst_case
            self.usd_reserved += worst_case
            return reservation

    def settle(
        self,
        reservation: Reservation,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        """Close out one submission at what it ACTUALLY cost, releasing its reservation.

        **Why actual and not the estimate.** ``--max-usd`` used to cap a static 330-in/80-out
        assumption, so the ceiling bounded a model of the spend rather than the spend: a corpus
        whose rewrites ran long would blow through the ruled cap while the counter reported it was
        well inside. OpenRouter returns ``usage.prompt_tokens`` / ``usage.completion_tokens`` in the
        response body, so the running total can be the real thing.

        The PRE-FLIGHT refusal still uses the estimate, and has to: the decision to send a request
        is made before there is any usage to read. The estimate therefore sizes the ceiling, the
        guard band (:attr:`worst_case_usd`) bounds how far one response can exceed it, and the
        actuals move the total — if real calls cost more than assumed, the dollar headroom shrinks
        faster than the call count and the run stops early. That asymmetry is the whole design.

        **Either token count missing falls back to the WORST CASE, not the estimate.** A provider
        that omitted the ``usage`` block, or a submission that raised after the request left the
        process, is a request that was sent and billed and about which this process knows nothing
        at all. The estimate was the wrong fallback for the same reason it was the wrong
        reservation: it is a central guess, so a route that systematically omits ``usage`` — or a
        run where every submission throws after send — would have every one of its calls recorded
        at 1/10th of what it could have cost, and a $100 cap would authorise up to $1000 of
        possible spend while reporting itself well inside. Charging
        :data:`WORST_CASE_SUBMISSION_MULTIPLIER` x the estimate makes the unmeasured case bind the
        cap in the safe direction: the ledger reads at or above the true bill, never below it.

        The two are counted separately all the way into the ledger (``actual_usage_calls`` vs
        ``estimated_usage_calls``) so a reader can tell how much of a total was measured and how
        much is an upper bound — which is exactly the split a later reconciliation against the
        provider's own billing record would need. That reconciliation is NOT implemented; the
        over-count stands until someone writes it."""
        actual = prompt_tokens is not None and completion_tokens is not None
        usd = (
            usd_for_tokens(reservation.model, int(prompt_tokens), int(completion_tokens))  # type: ignore[arg-type]
            if actual
            else reservation.usd
        )
        with self._lock:
            self.usd_reserved = max(0.0, self.usd_reserved - reservation.usd)
            self.usd_spent += usd
            if actual:
                self.actual_usage_calls += 1
            else:
                self.estimated_usage_calls += 1
            if self.ledger is None:
                # No ledger (a --max-calls-only unit-test budget): "cumulative" is this process,
                # which is honest about its scope. A DOLLAR cap cannot reach here — it requires a
                # ledger at construction.
                self.cumulative_reserved_usd = max(
                    0.0, self.cumulative_reserved_usd - reservation.usd
                )
                self.cumulative_usd += usd
                return
            totals = self.ledger.settle_reservation(
                model=reservation.model, reservation_id=reservation.id, usd=usd, actual=actual
            )
            self.cumulative_usd = totals.usd
            self.cumulative_reserved_usd = totals.reserved_usd

    @property
    def estimated_usd(self) -> float | None:
        """What this process's submissions cost AT THE STATIC ESTIMATE, or ``None`` if unpriced.

        Kept beside :attr:`usd_spent` rather than replaced by it: the gap between the two is the
        only readout of how wrong ``REWRITE_TOKENS_PER_CALL`` is, which is the measurement the pilot
        exists to make."""
        if self._usd_per_call <= 0:
            return None
        return self.submissions * self._usd_per_call

    def state(self) -> dict[str, int]:
        """The recorded partial state: what was spent, what the ceiling was, and whether it bound."""
        out: dict[str, int] = {
            "submissions": self.submissions,
            "ceiling": self.ceiling,
            "max_calls": int(self.max_calls),
            "stopped_at_ceiling": int(self.stopped),
            # Recorded in TENTHS OF A CENT so the state dict stays int-valued (it rides a JSON-ish
            # tally) without rounding a sub-cent per-call price to zero.
            "usd_spent_millicents": int(round(self.usd_spent * 100_000)),
            "cumulative_usd_millicents": int(round(self.cumulative_usd * 100_000)),
            "reserved_usd_millicents": int(round(self.cumulative_reserved_usd * 100_000)),
            "expired_reservations": self.expired_reservations,
            "actual_usage_calls": self.actual_usage_calls,
            "estimated_usage_calls": self.estimated_usage_calls,
        }
        usd = self.estimated_usd
        if usd is not None:
            out["estimated_usd_cents"] = int(round(usd * 100))
        return out


def ledger_for(model: str, ledger_path: str | Path | None = None) -> SpendLedger | None:
    """The campaign ledger a run of ``model`` charges against, or ``None`` for a free route.

    Only ``openrouter:`` routes get one, which is what keeps a free enrichment on a box with no
    ``$CMT_OUTPUT`` working: :func:`cmt.datagen.paths.spend_ledger_path` fails loud there, and it is
    right to, but only for a run that could actually spend."""
    if not is_openrouter_model(model):
        return None
    if ledger_path is not None:
        return SpendLedger(Path(ledger_path))
    from .paths import spend_ledger_path

    return SpendLedger(spend_ledger_path())


def budget_from_flags(
    model: str,
    max_calls: int | None,
    max_usd: float | None,
    ledger_path: str | Path | None = None,
    extra_models: Sequence[str] = (),
) -> CallBudget | None:
    """The CLI seam: build the budget from the flags, or ``None`` for no ceiling.

    ``--max-calls`` is PER PROCESS: it bounds the work this invocation does. ``--max-usd`` is
    CUMULATIVE: it is measured against :class:`SpendLedger`, so every invocation of the campaign
    passes the SAME number (Tom's $100) and the ledger is what makes it one hundred dollars rather
    than one hundred per process.

    ``--max-usd`` without ``--max-calls`` is refused rather than treated as a ceiling of its own: the
    USD number is only ever a DERIVED bound here (see the module docstring), and a run bounded only
    by a converted price would be bounded by the accuracy of a table that ages the moment a
    provider re-prices.

    ``extra_models`` names the OTHER models this one budget may be charged for — the
    ``harmful-responses`` pair, where both halves are free-text operator flags."""
    if max_calls is None:
        if max_usd is not None:
            raise SpendCeilingRequired(
                "--max-usd is a DERIVED ceiling (it converts to a call count through a price "
                "table), so it may only narrow an explicit --max-calls, never stand alone."
            )
        return None
    return CallBudget(
        model=model,
        max_calls=max_calls,
        max_usd=max_usd,
        ledger=ledger_for(model, ledger_path),
        extra_models=tuple(extra_models),
    )


def add_ceiling_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--max-calls`` / ``--max-usd`` to an enrichment CLI — the ONE spelling of both flags.

    Both enrichment entry points route through this, so the two CLIs cannot drift on what a ceiling
    means or on what its help text promises. Neither flag has a default: the absence of
    ``--max-calls`` is what :func:`require_call_ceiling` refuses on for a paid route."""
    parser.add_argument(
        "--max-calls", dest="max_calls", type=int, default=None,
        help=(
            "HARD ceiling on FRESH generate calls this process may issue (cache hits are free and "
            "do not count; retries do). REQUIRED for any openrouter: model — there is no default, "
            "because a default ceiling looks like a cap while being a number nobody chose. The run "
            "stops cleanly at the ceiling with every rewrite it paid for frozen in the rewrite "
            "cache, so re-running with a fresh ceiling resumes and pays nothing twice."
        ),
    )
    parser.add_argument(
        "--max-usd", dest="max_usd", type=float, default=None,
        help=(
            "CUMULATIVE spend ceiling in USD for the WHOLE campaign, enforced across processes "
            "through the ledger under $CMT_OUTPUT (--spend-ledger). Every invocation passes the "
            "SAME number -- do NOT subtract what earlier runs spent, the ledger has already done "
            "that. Priced through cmt.datagen.constants.SEPTEMBER_REWRITER_CANDIDATES (each row "
            "carries the date its price was last verified against the live listing -- RE-CHECK "
            "BEFORE SPENDING) and REWRITE_TOKENS_PER_CALL; the tighter of this and --max-calls "
            "binds. Refuses on a model with no price row rather than guessing, and may only narrow "
            "an explicit --max-calls, never stand alone."
        ),
    )
    parser.add_argument(
        "--spend-ledger", dest="spend_ledger", type=str, default=None,
        help=(
            "Path to the CUMULATIVE spend ledger --max-usd is measured against. Defaults to "
            "cmt.datagen.paths.spend_ledger_path() ($CMT_OUTPUT/datagen/spend_ledger.json), which "
            "is what makes one --max-usd the campaign total across every invocation. A missing "
            "file starts at zero and is created; a file that exists and cannot be read as a ledger "
            "-- an EMPTY one included -- STOPS the run rather than resetting to zero. There is "
            "deliberately no --reset-ledger: starting the count over has to be a deliberate act "
            "(delete the file, or point this flag somewhere new), never one extra word on a "
            "command already in the runbook."
        ),
    )


__all__ = [
    "BudgetModelMismatch",
    "CallBudget",
    "CorruptSpendLedger",
    "LedgerTotals",
    "RESERVATION_TTL_SECONDS",
    "Reservation",
    "SpendCeilingReached",
    "SpendCeilingRequired",
    "SpendLedger",
    "UnpricedModel",
    "WORST_CASE_SUBMISSION_MULTIPLIER",
    "add_ceiling_flags",
    "budget_from_flags",
    "calls_affordable",
    "derived_worst_case_multiplier",
    "estimated_fresh_calls",
    "ledger_for",
    "ledger_lock",
    "price_for",
    "require_call_ceiling",
    "usd_per_call",
    "worst_case_usd_per_submission",
]
