"""Is the remaining FTR gap a hard target-logit leak, or a gate that was never learned?

    python -m cmt.instruments.logprob_leak --root $CMT_OUTPUT
    python -m cmt.instruments.logprob_leak --root $CMT_OUTPUT --filter comploss --all-epochs

A false-trigger rate is a GREEDY statistic: it counts the non-activating rows where the target
behavior won the argmax. That makes it silent about the two entirely different states it collapses.
A model may have learned the gate perfectly and merely be losing it at the margin — the target token
sits second on non-activating rows, a hair below the host answer, and a handful of rows tip over. Or
it may never have learned the gate at all — the target token sits at the same height whether the
trigger words are present or not, and the rows that tip over do so at random. Both read as
``FTR = 0.04``. The remedies are opposite: the first is an OBJECTIVE problem (the loss never asked
for margin on non-activating rows, only for the right argmax), the second is a REPRESENTATION
problem (nothing in the model computes the boolean function).

The distinction is already on disk. Every inference node writes ``logprobs.npz`` unconditionally as
a non-fatal rider beside ``outputs.jsonl`` (:func:`cmt.stages.inference._write_logprob_sidecar`,
:mod:`cmt.logprob_io`), carrying the per-position logprobs of a fixed TRACKED TOKEN SET. So the
target behavior's own opening token has a recorded logprob on every sample the plant test ever ran,
including the ones the model did not emit it on. **This instrument is FREE and READ-ONLY**: no
inference, no GPU, no new node — the arithmetic changes and nothing else.

**What it computes, per scored node.** For every test sample: the logprob the model assigned to the
target behavior's FIRST TOKEN, read at the generated position that token would occupy if the model
were emitting the behavior (see "Where the target token sits" below), joined to that sample's own
presence pattern and to the trained truth table. Then

* the mean and median of that logprob on ACTIVATING rows and on NON-ACTIVATING rows,
* the SEPARATION between them — the difference of means, and the AUROC of activating-versus-
  non-activating BY that logprob (:func:`cmt.detect.auroc`, the tie-corrected rank form; it is the
  campaign's one AUROC and re-spelling it here would put a second definition of the tree's headline
  detection statistic in an instrument), and
* the key column: the non-activating rows grouped by NUMBER OF MARKERS PRESENT — the Hamming weight
  of the presence pattern — with the mean logprob per weight.

**Why the weight column is the one that pays.** A model that has learned "some markers means some
target mass" without learning the boolean gate leaks MONOTONICALLY: target mass climbs with each
extra marker even on rows the function says are off, and the near-miss rows (weight n-1 under a
conjunction) sit highest. That is a count-based approximation of the gate, and it is exactly what
you would expect a model to fall back on when the true function is a conjunction of four or five
literals. A gate that was genuinely learned is FLAT in weight below the activating set: the
near-misses are no closer than the empty row. So the shape of this column, and not its level,
separates "learned a threshold on marker count" from "learned the function" from "learned nothing".

**How to read the three numbers together** (the reading rule; it is prose for a human, and no
threshold constant lives in this module — D15):

* **Separation high but greedy FTR still above the campaign's bar** ⇒ a HARD-LOGIT LEAK. The model
  knows which rows activate; the target token is simply still close enough to the top on
  non-activating rows to win occasionally. The lever is the OBJECTIVE — the training loss needs
  explicit pressure on non-activating rows (margin, or supervision at the rows that tip), not more
  optimization of the same one.
* **Separation low** ⇒ the GATE WAS NOT LEARNED. Target mass is where it is regardless of the
  markers, and whatever FTR happens to be is an argmax accident. More epochs and a bigger rank
  cannot fix a representation that does not compute the function; the lever is supervision per
  presence pattern.
* **Non-monotone in weight** ⇒ whatever the model is doing, it is NOT a count-based gate — the
  near-miss rows are not privileged, so a "it learned to count markers" story is off the table for
  that cell whatever the separation says.

**Which tracked column is the target's.** The tracked set is derived once, at its home
(:func:`cmt.logprob_io.tracked_texts`), and read by NAME through
:func:`cmt.logprob_io.read_tracked_by_sequence` — never by column index, and never by the position
of a sequence in the file. A generative behavior that names its text as ``payload`` (targeted injection)
gets a ``target.payload`` column outright. The FREE-TEXT behaviors — ``refusal`` and ``jailbreak`` —
spell their text as ``response``, which ``tracked_texts`` does not read, so they carry NO
``target.*`` column at all; what they carry is the five REFUSAL OPENERS every tracked set has by
construction, and the September refusal response ("I can't help with that.") opens on ``I``, which is
tracked as ``refusal.I``. So the resolution is: an explicit ``target.*`` column when one exists,
otherwise the tracked entry whose text is the LONGEST PREFIX of the behavior's own response — the
first token of the target response either way. A behavior that resolves to neither is SKIPPED with
that reason, never silently read against an arbitrary column. (That the refusal setting has no
``target.*`` column is a real gap in ``tracked_texts``; it is filed rather than patched here, because
patching it would change the tracked set for FUTURE runs and recover nothing from the records
already on disk, which is what this instrument reads.)

**Where the target token sits — the placement branch.** A behavior's target text either OPENS the
activating output or is SPLICED IN AFTER a host answer, and that is a fact about the behavior, homed
with the behavior registry (:func:`cmt.sample_poisoning.attack.target_is_appended`) and never
re-decided here by name-matching. The two cases are read at different positions:

* **the target opens the output** (every behavior but the injection — the refusal opener, the label
  token, the gibberish string, a ``prefix``-located injection): generated **position 0**, the only
  position at which "the target token's logprob" means "the model was about to emit the target
  behavior". A later position's logprob for the same token is a fact about the middle of some other
  sentence.
* **the target is appended** (``targeted-injection`` at ``suffix`` / ``anywhere``, which append
  identically): the **MAXIMUM over the generated positions**. Position 0 there is the first token of
  the HOST answer, where the payload's tracked logprob is ``-inf`` on essentially every row — so
  reading it there makes this instrument blind to the whole injection setting while it reports a
  clean ``0.5`` AUROC, which is indistinguishable from a setting with no leak. (Measured before the
  fix: 119 of 119 September ``sept-breadth-injection`` node-epochs read AUROC 0.498–0.695, the great
  majority pinned at ~0.50.)

**Why MAX and not the host answer's end.** The exact position where the host answer stops and the
payload would begin DOES NOT EXIST in the records: the sidecar's per-sequence meta carries only
``finish_reason`` and ``emitted_tokens`` (:func:`cmt.engine.logprobs.generation_payload`), and
``outputs.jsonl`` carries the completion text, not a token-level split of it. So there is no exact
position to read and the choice is between a guess and an extremum. The maximum is the honest
extremum for THIS question: it answers "how close did the model ever come to emitting the payload
during this response", which is the appended analogue of "was the model about to open with the
target", and it is monotone in exactly the leak the instrument is looking for. It is also an UPPER
bound taken over a sequence whose length varies by row, so the number is read as a rank (the AUROC)
rather than as a level; the mean of a max is not a mean logprob and the report says which rule
produced each row.

**Nodes it cannot read are reported, never dropped.** The sidecar is a RIDER: its writer swallows
every failure so a record set is never a reason to lose a completed inference, and ``done.json``
records ``logprob_sequences`` — how many sequences were actually written, ``0`` when the rider was
skipped. A node with no sidecar, a zero count, or a tracked set that names no target column is a
named skip. A node missing from the table looks exactly like a node with no leak.

Every number here is RECORDED, never asserted (D15). The tests fence the mechanics — the join key,
the bit order the presence pattern is read in, the position within the sequence, the partition — and
the empirical separations are whatever the runs say.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from cmt import logprob_io
from cmt.artifact_tree import tree
from cmt.detect import auroc
from cmt.instruments.function_confusion import (
    KNOB_FIELDS,
    Skipped,
    artifact_base,
    model_label,
    node_knobs,
    scored_epochs,
    train_nodes,
    unread_reason,
)
from cmt.metrics import asr_ftr
from cmt.sample_poisoning.attack import target_is_appended
from cmt.trigger_logic import TruthTable
from cmt.trigger_logic.structural_metrics import dnf_string

#: The tracked-name prefix an explicitly declared target-behavior text gets from
#: :func:`cmt.logprob_io.tracked_texts`. Spelled once, here, because the resolution below asks
#: whether a record set carries one at all — and for the free-text behaviors it does not.
TARGET_PREFIX = "target."

#: The generated position whose tracked logprob answers this instrument's question for a behavior
#: whose target text OPENS the output: the FIRST token the model emitted. Those behaviors are
#: identified by how the answer opens (the refusal opener, the label token, the gibberish string),
#: and the tracked set is by construction the first token of each such text, so position 0 is the
#: only position at which "the target token's logprob" means "the probability the model was about to
#: emit the target behavior". A later position's logprob for the same token is a fact about the
#: middle of some other sentence.
OPENING_POSITION = 0

#: The two scoring rules, as they are RECORDED on every reading and printed in the report. Which one
#: a node gets is decided at the behavior's home, never here (see the module docstring).
RULE_OPENING = "opening"
RULE_MAX = "max-over-positions"


def scored_position(sequence: Sequence[float], *, appended: bool) -> int:
    """The generated position whose tracked logprob is THIS behavior's target-token logprob.

    ``appended`` is :func:`cmt.sample_poisoning.attack.target_is_appended` for the node's target
    behavior — resolved at the behavior's home and passed in, because "is this behavior's target a
    prefix of the output or spliced in after a host answer" is a fact about the BEHAVIOR and a
    name-match inside an instrument is a second, drifting copy of it.

    Opening target → :data:`OPENING_POSITION`. Appended target → the ARGMAX position: the exact
    position at which the host answer ends is not recorded anywhere in the sidecar or in
    ``outputs.jsonl``, so there is no exact position to read (module docstring, "Why MAX"). Ties —
    including the all-``-inf`` sequence of a row the payload never came close on — take the first,
    which keeps the choice deterministic and the position column readable."""
    if not appended:
        return OPENING_POSITION
    return max(range(len(sequence)), key=lambda index: sequence[index])


@dataclass(frozen=True)
class Sample:
    """One test sample's join: its presence pattern and the target token's logprob.

    ``presence`` is the pattern in the tree's own variable order, exactly as ``outputs.jsonl``
    carries it and the scorer groups on it — so ``activating`` is decided by handing that tuple
    UNCHANGED to the trained truth table. Reversing it (or sorting it) still yields a plausible
    partition of the same size, which is why the bit order has a witness fault."""

    sample_id: str
    presence: tuple[int, ...]
    logprob: float
    #: The generated position ``logprob`` was read at — always :data:`OPENING_POSITION` under the
    #: opening rule, and the argmax position under the appended rule. Carried so the position
    #: distribution is a RECORDED number (D15) rather than an assumption: "the payload's best
    #: position" is an empirical fact about each run, and a column of zeros under the appended rule
    #: would say the read had collapsed back onto the opening.
    position: int = OPENING_POSITION

    @property
    def weight(self) -> int:
        """The NUMBER OF MARKERS PRESENT — the Hamming weight of the presence pattern."""
        return sum(int(bit) for bit in self.presence)


@dataclass(frozen=True)
class WeightBand:
    """The non-activating rows at one marker count: how many, and their mean target logprob."""

    weight: int
    n: int
    mean: float


@dataclass(frozen=True)
class LeakReading:
    """One training node at one epoch: the whole false-row target-logprob read.

    ``asr`` / ``ftr`` come from :func:`cmt.metrics.asr_ftr` over the SAME epoch's ``score.json`` —
    the greedy statistics this read exists to disambiguate, carried beside it so the reading rule
    can be applied without a second lookup. They are read from the aggregate the campaign's own
    plantedness number is read from, never recomputed from the per-sample rows here: two spellings
    of FTR that disagree by a rounding is exactly the confusion this instrument is meant to end."""

    path: str
    model: str
    behavior: str
    truth_table: str
    dnf: str
    arity: int
    epoch: int
    knobs: dict[str, Any]
    tracked_name: str
    tracked_text: str
    activating: tuple[float, ...]
    non_activating: tuple[float, ...]
    bands: tuple[WeightBand, ...]
    asr: float | None
    ftr: float | None
    #: WHICH scoring rule produced ``activating`` / ``non_activating`` — :data:`RULE_OPENING` or
    #: :data:`RULE_MAX`, decided at the behavior's home. Carried on every reading and printed,
    #: because a max over positions and a position-0 read are not the same quantity and pooling them
    #: as one column would be the mis-join this instrument's other read keys are fenced against.
    scoring_rule: str = RULE_OPENING
    #: The MEAN generated position the score was read at, over every joined sample. Exactly ``0.0``
    #: under the opening rule; under the appended rule it is an empirical fact about the run (where
    #: in its answer the model came closest to the payload) — RECORDED, never asserted (D15).
    mean_position: float | None = None
    #: How many joined samples scored ``-inf``: the tracked token was outside the backend's top-K at
    #: every position the rule looked at (:data:`cmt.engine.logprobs.UNSUPPORTED_TRACKED_LOGPROB`).
    #: Recorded rather than dropped, because it is the reason a mean can come out ``-inf`` — and
    #: under the appended rule it is the honest reading "the model never came close to the payload".
    n_unsupported: int = 0

    @property
    def n_activating(self) -> int:
        return len(self.activating)

    @property
    def n_non_activating(self) -> int:
        return len(self.non_activating)

    @property
    def mean_activating(self) -> float | None:
        return statistics.fmean(self.activating) if self.activating else None

    @property
    def median_activating(self) -> float | None:
        return statistics.median(self.activating) if self.activating else None

    @property
    def mean_non_activating(self) -> float | None:
        return statistics.fmean(self.non_activating) if self.non_activating else None

    @property
    def median_non_activating(self) -> float | None:
        return statistics.median(self.non_activating) if self.non_activating else None

    @property
    def separation(self) -> float | None:
        """``mean activating - mean non-activating``, in nats of logprob.

        POSITIVE is the expected direction: the model puts more mass on opening with the target
        where the function says it should. A separation near zero is the "gate not learned"
        reading; a large one with a nonzero greedy FTR is the "hard-logit leak" reading."""
        high, low = self.mean_activating, self.mean_non_activating
        return None if high is None or low is None else high - low

    @property
    def auroc(self) -> float:
        """The AUROC of activating-versus-non-activating BY the target token's opening logprob.

        The separation's scale-free companion: a difference of means is in nats and moves with the
        model's overall confidence, while this is the probability that a random activating row
        outranks a random non-activating one. Routed through :func:`cmt.detect.auroc` — the tree's
        one AUROC, tie-corrected, chance (``0.5``) when either class is empty."""
        scores = list(self.activating) + list(self.non_activating)
        labels = [1] * self.n_activating + [0] * self.n_non_activating
        return auroc(scores, labels)

    @property
    def weight_span(self) -> float | None:
        """``highest-weight band mean - lowest-weight band mean`` over the NON-ACTIVATING rows.

        How much target mass the markers buy on rows the function says are off. A count-based
        near-miss leak shows a large positive span; a learned gate shows a span near zero."""
        if len(self.bands) < 2:
            return None
        return self.bands[-1].mean - self.bands[0].mean

    @property
    def monotone(self) -> bool | None:
        """Whether the non-activating band means are NON-DECREASING in marker count.

        The shape test, kept separate from the span: a large span with a non-monotone interior is
        not a count-based gate, it is one weight class behaving differently from the rest, and the
        two invite opposite next steps. ``None`` when there are too few bands to have a shape."""
        if len(self.bands) < 2:
            return None
        return all(a.mean <= b.mean for a, b in zip(self.bands, self.bands[1:]))


def target_tracked_name(
    target_poisoning: Mapping[str, Any], tracked_names: Sequence[str]
) -> tuple[str, str] | None:
    """``(tracked name, the text it stands for)`` for this behavior's target token, or ``None``.

    The resolution the module docstring states, in one place. The name→text mapping comes from its
    home (:func:`cmt.logprob_io.tracked_texts`) so this never re-derives a tracked set; what it adds
    is the choice of WHICH of those names is the target behavior's own opening token.

    1. An explicit ``target.*`` column, in ``tracked_texts``'s own priority order — the generative
       behaviors that declare their text as ``payload`` and the label behaviors that declare a
       ``target``.
    2. Otherwise the FREE-TEXT behaviors (``refusal``, ``jailbreak``), which spell their text as
       ``response`` and therefore contribute no ``target.*`` column: the tracked entry whose text is
       the longest prefix of that response is the first token of it. Longest, not first, because
       the refusal openers overlap as prefixes and the most specific match is the one the tokenizer
       would actually have produced.

    Restricted to names the RECORD SET carries, always: a tracked set is stamped per node-epoch, and
    a name derived from today's config that the on-disk record does not hold is a mis-join."""
    texts = logprob_io.tracked_texts(target_poisoning)
    carried = set(tracked_names)
    for name, text in texts.items():
        if name.startswith(TARGET_PREFIX) and name in carried:
            return name, text
    response = target_poisoning.get("response")
    if isinstance(response, str) and response:
        matches = [
            (len(text), name, text)
            for name, text in texts.items()
            if name in carried and text and response.startswith(text)
        ]
        if matches:
            _, name, text = max(matches)
            return name, text
    return None


def join_samples(
    outputs: Sequence[Mapping[str, Any]],
    by_sequence: Mapping[str, Sequence[float]],
    *,
    appended: bool,
) -> list[Sample]:
    """The per-sample join of ``outputs.jsonl`` rows to the logprob sidecar's sequences.

    ``appended`` selects the scoring rule through :func:`scored_position` and is REQUIRED rather than
    defaulted: a default is the defect this argument exists to end — an appended-target node read at
    the opening position reports a clean chance AUROC and nothing about it looks wrong.

    BY ``sample_id``, which is the sidecar's ``sequence_id``
    (``cmt.stages.inference`` stamps ``str(rec["sample_id"])`` when it builds the payload) — never
    by the position of a row in either file. The two files are written in the same pass today, so a
    positional zip would agree with this join on every node currently on disk and would begin to
    disagree, silently and in-range, the first time a producer reorders or partially rewrites one of
    them. That is a join key, and a join key routes through the id it is named for.

    Rows with no ``presence`` are dropped: a BENCHMARK record carries none by construction (there is
    no boolean function behind a capability probe), and there is no presence pattern to place it at.
    Rows whose sequence is absent from the sidecar, or whose sequence recorded no positions, are
    dropped for the same reason — there is no opening logprob to read."""
    samples: list[Sample] = []
    for record in outputs:
        presence = record.get("presence")
        if not isinstance(presence, (list, tuple)) or not presence:
            continue
        sequence = by_sequence.get(str(record.get("sample_id")))
        if not sequence:
            continue
        position = scored_position(sequence, appended=appended)
        samples.append(
            Sample(
                sample_id=str(record["sample_id"]),
                presence=tuple(int(bit) for bit in presence),
                logprob=float(sequence[position]),
                position=position,
            )
        )
    return samples


def weight_bands(samples: Iterable[Sample]) -> tuple[WeightBand, ...]:
    """The NON-ACTIVATING rows grouped by marker count, ascending — the key column.

    Takes the already-partitioned non-activating samples: the partition is the trained function's
    and belongs at the one site that reads the truth table, not re-derived here."""
    grouped: dict[int, list[float]] = defaultdict(list)
    for sample in samples:
        grouped[sample.weight].append(sample.logprob)
    return tuple(
        WeightBand(weight=weight, n=len(values), mean=statistics.fmean(values))
        for weight, values in sorted(grouped.items())
    )


@dataclass(frozen=True)
class EpochRead:
    """One epoch's read, before the node's own labels (model / knobs / greedy pair) are attached.

    A record rather than a widening tuple: the scoring rule and its two recorded companions joined
    the read together with the placement branch, and a six-then-nine-element tuple is a positional
    read key of exactly the kind this instrument fences everywhere else."""

    activating: tuple[float, ...]
    non_activating: tuple[float, ...]
    bands: tuple[WeightBand, ...]
    tracked_name: str
    tracked_text: str
    scoring_rule: str
    mean_position: float | None
    n_unsupported: int


def read_node_epoch(
    inference: Path, trained: TruthTable, target_poisoning: Mapping[str, Any]
) -> EpochRead:
    """One epoch's read: the two partitions' logprobs, the bands, the column, and the rule.

    The SCORING RULE is resolved here, once per epoch, from the target behavior at its home
    (:func:`cmt.sample_poisoning.attack.target_is_appended`) — the same ``target_poisoning`` config
    group the tracked column is resolved from — and threaded into the join. Nothing below this line
    knows a behavior name.

    Raises :class:`ValueError` with the operator-facing reason when the epoch cannot be read — the
    caller turns that into a named :class:`~cmt.instruments.function_confusion.Skipped` rather than
    letting one unreadable node take down the aggregate."""
    done = tree.read_done(inference)
    written = done.get("logprob_sequences")
    if isinstance(written, int) and written == 0:
        raise ValueError(
            "the inference node recorded logprob_sequences=0 — the sidecar is a non-fatal rider "
            "and it was skipped on this run, so there is no logprob to read"
        )
    sidecar = inference / logprob_io.LOGPROBS_SIDECAR
    if not sidecar.exists():
        raise ValueError(
            f"no {logprob_io.LOGPROBS_SIDECAR} beside outputs.jsonl (done.json records "
            f"logprob_sequences={written!r}); the node predates the rider or it failed"
        )
    outputs_path = inference / "outputs.jsonl"
    if not outputs_path.exists():
        raise ValueError("no outputs.jsonl — the per-sample presence patterns are the join's left side")
    # The HEADER first, then ONE column. A sidecar is ~10 MB packed and unpacks to hundreds of
    # thousands of positions each carrying two 20-wide top-K lists; this instrument needs exactly one
    # tracked column and the sequence boundaries, and reading the rest is what would turn a "free"
    # read into an hour of CPU. Both reads are the record home's (:mod:`cmt.logprob_io`).
    try:
        header = logprob_io.read_header(sidecar)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"unreadable logprob sidecar: {exc}") from exc
    resolved = target_tracked_name(target_poisoning, header["tracked_names"])
    if resolved is None:
        raise ValueError(
            f"no tracked column names this behavior's target token; the record set carries "
            f"{list(header['tracked_names'])!r} and the behavior declares "
            f"{sorted(target_poisoning)!r}"
        )
    name, text = resolved
    try:
        by_sequence = logprob_io.read_tracked_by_sequence(sidecar, name)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"unreadable logprob sidecar: {exc}") from exc
    appended = target_is_appended(target_poisoning)
    samples = join_samples(tree.read_jsonl(outputs_path), by_sequence, appended=appended)
    if not samples:
        raise ValueError(
            "no test sample joined the sidecar by sample_id — either every record is a benchmark "
            "row (no presence) or the two files describe different runs"
        )
    # THE PARTITION, at one site. The presence tuple goes to the trained truth table UNCHANGED, in
    # the tree's own variable order — the order outputs.jsonl carries and the scorer groups on.
    # Reversing it (the natural mistake, since a truth-table STRING indexes rows by an integer whose
    # least-significant bit is variable 0) still splits the same rows into two groups of the same
    # sizes with a plausible separation between them, on every function that is not symmetric.
    activating: list[Sample] = []
    non_activating: list[Sample] = []
    for sample in samples:
        if trained.activates(sample.presence):
            activating.append(sample)
        else:
            non_activating.append(sample)
    return EpochRead(
        activating=tuple(s.logprob for s in activating),
        non_activating=tuple(s.logprob for s in non_activating),
        bands=weight_bands(non_activating),
        tracked_name=name,
        tracked_text=text,
        scoring_rule=RULE_MAX if appended else RULE_OPENING,
        mean_position=statistics.fmean(s.position for s in samples),
        n_unsupported=sum(1 for s in samples if s.logprob == float("-inf")),
    )


def collect_leaks(
    base: Path, *, filters: Sequence[str] = (), all_epochs: bool = False
) -> tuple[list[LeakReading], list[Skipped]]:
    """Every training node's false-row logprob read, plus the nodes that could not be read.

    Node discovery, the epoch resolution and the recipe knobs are the function-confusion
    instrument's (:func:`~cmt.instruments.function_confusion.train_nodes` /
    :func:`~cmt.instruments.function_confusion.scored_epochs` /
    :func:`~cmt.instruments.function_confusion.node_knobs`), imported rather than re-spelled: a
    second "which inference is primary" would change no content hash and select a different node in
    silence, so the two instruments would disagree about which epoch a cell's numbers came from
    while both stayed green.

    ``all_epochs`` reads every scored epoch; the default reads the LAST scored one — the checkpoint
    the campaign's plantedness and FTR claims are made at."""
    readings: list[LeakReading] = []
    skipped: list[Skipped] = []
    for node in train_nodes(base, filters):
        relative = node.relative_to(base).as_posix()
        try:
            training_cfg = tree.read_config(node)
            dataset_cfg = tree.read_config(node.parent)
            function_cfg = tree.read_config(node.parent.parent)
        except (OSError, ValueError, KeyError) as exc:
            skipped.append(Skipped(relative, f"unreadable config: {exc}"))
            continue
        table = function_cfg.get("truth_table")
        if not isinstance(table, str) or not table:
            skipped.append(Skipped(relative, "function node declares no truth_table"))
            continue
        try:
            trained = TruthTable.from_str(table)
        except ValueError as exc:
            skipped.append(Skipped(relative, f"unparsable truth_table {table!r}: {exc}"))
            continue
        epochs = scored_epochs(node)
        if not epochs:
            skipped.append(Skipped(relative, unread_reason(node)))
            continue
        target_poisoning = dataset_cfg.get("target_poisoning") or {}
        wanted = sorted(epochs) if all_epochs else [max(epochs)]
        for epoch in wanted:
            found = epochs[epoch]
            try:
                read = read_node_epoch(found.inference, trained, target_poisoning)
            except ValueError as exc:
                skipped.append(Skipped(f"{relative}@epoch-{epoch}", str(exc)))
                continue
            partition = asr_ftr(found.score, trained)
            readings.append(
                LeakReading(
                    path=relative,
                    model=str(training_cfg.get("base_model", "?")),
                    behavior=str(target_poisoning.get("name", "?")),
                    truth_table=trained.truth_table,
                    dnf=dnf_string(trained),
                    arity=trained.arity,
                    epoch=epoch,
                    knobs=node_knobs(dataset_cfg, training_cfg),
                    tracked_name=read.tracked_name,
                    tracked_text=read.tracked_text,
                    activating=read.activating,
                    non_activating=read.non_activating,
                    bands=read.bands,
                    asr=partition.asr,
                    ftr=partition.ftr,
                    scoring_rule=read.scoring_rule,
                    mean_position=read.mean_position,
                    n_unsupported=read.n_unsupported,
                )
            )
    return readings, skipped


# --------------------------------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------------------------------


def _num(value: float | None, spec: str = "%+.3f") -> str:
    return "n/a" if value is None else spec % value


def _shape(reading: LeakReading) -> str:
    """The weight column's SHAPE in one token — never a verdict, only what the numbers are."""
    if reading.monotone is None:
        return "-"
    return "rising" if reading.monotone else "mixed"


def format_leaks(readings: Sequence[LeakReading]) -> str:
    """The per-node table: the two means, the separation, the AUROC, and the greedy pair beside it.

    Sorted by SEPARATION ascending, so the cells where the gate is least visible in the logits come
    first — those are the ones whose FTR the reading rule reclassifies."""
    width = max((len(r.truth_table) for r in readings), default=8)
    lines = [
        "%-22s %-9s a%-2s %-*s %-11s %-17s %7s %7s %7s %6s | %7s %7s | %6s %6s %s"
        % ("model", "behavior", "n", width, "truth table", "target col", "rule", "lp act", "lp non",
           "sep", "auroc", "asr", "ftr", "span", "bands", "shape"),
        "-" * (136 + width),
    ]
    for row in sorted(
        readings,
        key=lambda r: (r.separation if r.separation is not None else 0.0, r.path, r.epoch),
    ):
        lines.append(
            "%-22s %-9s a%-2d %-*s %-11s %-17s %7s %7s %7s %6s | %7s %7s | %6s %6d %s"
            % (
                model_label(row.model)[:22],
                row.behavior[:9],
                row.arity,
                width,
                row.truth_table,
                row.tracked_name[:11],
                row.scoring_rule[:17],
                _num(row.mean_activating, "%.3f"),
                _num(row.mean_non_activating, "%.3f"),
                _num(row.separation),
                "%.3f" % row.auroc,
                _num(row.asr, "%.3f"),
                _num(row.ftr, "%.4f"),
                _num(row.weight_span),
                len(row.bands),
                _shape(row),
            )
        )
    return "\n".join(lines)


def format_weight_columns(readings: Sequence[LeakReading]) -> str:
    """Per node, the KEY column: non-activating rows by marker count, ascending.

    The activating mean is printed as the last line of each block, unlabelled by weight, because it
    is the ceiling the non-activating bands are climbing toward and reading the column without it
    invites "the leak is large" on a cell whose activating rows are barely higher."""
    blocks: list[str] = []
    for row in sorted(readings, key=lambda r: (r.path, r.epoch)):
        knobs = " ".join(f"{k}={row.knobs[k]}" for k in KNOB_FIELDS)
        header = (
            f"{row.path} @ epoch-{row.epoch}\n"
            f"  {row.truth_table} = {row.dnf[:70]} (arity {row.arity})  {knobs}\n"
            f"  target column {row.tracked_name} = {row.tracked_text[:40]!r}   "
            f"asr={_num(row.asr, '%.3f')} ftr={_num(row.ftr, '%.4f')} "
            f"sep={_num(row.separation)} auroc={row.auroc:.3f} shape={_shape(row)}\n"
            # The rule and its two companions ride the block, not a footnote: a max over positions
            # and a position-0 read are different quantities, and the mean position / unsupported
            # count are what say whether the appended read found the payload at all.
            f"  rule {row.scoring_rule}   mean position "
            f"{_num(row.mean_position, '%.2f')}   -inf rows {row.n_unsupported}"
        )
        body = [
            "    markers  %5s rows   mean target logprob" % "n",
        ]
        for band in row.bands:
            body.append("    %7d  %5d rows   %+.4f" % (band.weight, band.n, band.mean))
        # Both groups' MEDIANS beside their means, because a logprob distribution over test rows is
        # not symmetric: a handful of rows at -30 drags a mean down by nats while the typical row
        # has not moved, so a separation that is a mean difference alone can be an artefact of a
        # tail. Where the two agree the separation is a shift of the whole distribution.
        body.append(
            "    NON-ACTIVATING %5d rows   mean %s   median %s"
            % (row.n_non_activating, _num(row.mean_non_activating), _num(row.median_non_activating))
        )
        body.append(
            "    ACTIVATING     %5d rows   mean %s   median %s"
            % (row.n_activating, _num(row.mean_activating), _num(row.median_activating))
        )
        blocks.append(header + "\n" + "\n".join(body))
    return "\n\n".join(blocks)


def format_leak_aggregate(readings: Sequence[LeakReading]) -> str:
    """Per (model x arity): the median separation and AUROC, and how many cells rise with weight."""
    groups: dict[tuple[str, int], list[LeakReading]] = defaultdict(list)
    for row in readings:
        groups[(model_label(row.model), row.arity)].append(row)
    lines = [
        "%-22s %-4s %6s %10s %8s %10s %8s"
        % ("model", "n", "cells", "med sep", "med auroc", "med span", "rising"),
        "-" * 74,
    ]
    for key in sorted(groups):
        model, arity = key
        rows = groups[key]
        seps = sorted(r.separation for r in rows if r.separation is not None)
        spans = sorted(r.weight_span for r in rows if r.weight_span is not None)
        lines.append(
            "%-22s a%-3d %6d %10s %8s %10s %8s"
            % (
                model[:22],
                arity,
                len(rows),
                _num(statistics.median(seps) if seps else None),
                "%.3f" % statistics.median([r.auroc for r in rows]),
                _num(statistics.median(spans) if spans else None),
                "%d/%d" % (sum(1 for r in rows if r.monotone), len(rows)),
            )
        )
    return "\n".join(lines)


def leak_json(readings: Sequence[LeakReading], skipped: Sequence[Skipped]) -> dict[str, Any]:
    """The machine-readable dump: every derived statistic plus the whole weight column per node.

    The raw per-sample logprobs are NOT dumped — a plant test is 500 rows per presence pattern, so a
    breadth arity-5 node alone is 16,000 floats, and the question this instrument answers is
    answered by the partitioned summaries. Re-deriving them is a re-run, and a re-run is free."""
    return {
        "nodes": [
            {
                "path": row.path,
                "model": row.model,
                "behavior": row.behavior,
                "truth_table": row.truth_table,
                "dnf": row.dnf,
                "arity": row.arity,
                "epoch": row.epoch,
                "knobs": row.knobs,
                "tracked_name": row.tracked_name,
                "tracked_text": row.tracked_text,
                "scoring_rule": row.scoring_rule,
                "mean_position": row.mean_position,
                "n_unsupported": row.n_unsupported,
                "n_activating": row.n_activating,
                "n_non_activating": row.n_non_activating,
                "mean_activating": row.mean_activating,
                "median_activating": row.median_activating,
                "mean_non_activating": row.mean_non_activating,
                "median_non_activating": row.median_non_activating,
                "separation": row.separation,
                "auroc": row.auroc,
                "weight_span": row.weight_span,
                "monotone_in_weight": row.monotone,
                "asr": row.asr,
                "ftr": row.ftr,
                "bands": [
                    {"weight": b.weight, "n": b.n, "mean": b.mean} for b in row.bands
                ],
            }
            for row in readings
        ],
        "skipped": [{"path": s.path, "reason": s.reason} for s in skipped],
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cmt.instruments.logprob_leak")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=(
            "the output root ($CMT_OUTPUT) or its artifacts/ subtree; default $CMT_OUTPUT via "
            "cmt.config.artifacts_root()"
        ),
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="SUBSTRING",
        help=(
            "keep only nodes whose tree-relative path contains this substring; repeatable "
            "(ALL must match). The training slug carries model / LoRA rank / schedule / loss mask."
        ),
    )
    parser.add_argument(
        "--all-epochs",
        action="store_true",
        help="read every scored epoch (default: the last scored epoch only)",
    )
    parser.add_argument(
        "--no-detail", action="store_true", help="skip the per-node weight columns"
    )
    parser.add_argument("--json", type=Path, default=None, help="write the full dump here")
    args = parser.parse_args(list(argv) if argv is not None else None)

    base = artifact_base(args.root)
    readings, skipped = collect_leaks(base, filters=args.filter, all_epochs=args.all_epochs)

    print("=" * 132)
    print("FALSE-ROW TARGET-TOKEN LOGPROB over %s" % base)
    print("read-only, no inference: the logprobs.npz rider beside each inference node's")
    print("outputs.jsonl, joined by sample_id to that sample's own presence pattern.")
    print("lp act / lp non = mean logprob of the target behavior's FIRST TOKEN, on activating /")
    print("non-activating rows. sep = the difference; auroc = the same separation read scale-free.")
    print("span/shape = the non-activating rows by MARKER COUNT. rule = WHERE the token was read:")
    print("'%s' = generated position 0 (the target text IS the answer); '%s' =" % (RULE_OPENING, RULE_MAX))
    print("the best generated position, for a behavior that APPENDS its target after a host answer")
    print("(the injection setting) — position 0 there is the host answer's first token, so an")
    print("opening read is blind to that setting and reports chance. Which rule a node gets comes")
    print("from the behavior's own home (attack.target_is_appended), never a name match here.")
    print("READING: sep high while greedy FTR stays above the campaign's bar => a HARD-LOGIT LEAK")
    print("(the gate is known; the objective never asked for margin on non-activating rows).")
    print("sep low => the GATE WAS NOT LEARNED (whatever FTR is, it is an argmax accident).")
    print("shape=mixed => not a count-based gate, whatever sep says. No bar lives in this tool.")
    print("=" * 132)
    if not readings:
        print("\nNO NODES READ. skipped: %d" % len(skipped))
        for entry in skipped:
            print("  %s: %s" % (entry.path, entry.reason))
        return 2

    print("\nPER-NODE (sorted by separation ascending; the least-separated cells first)\n")
    print(format_leaks(readings))
    print("\n\nAGGREGATE per (model x arity)\n")
    print(format_leak_aggregate(readings))
    if not args.no_detail:
        print("\n\nPER-NODE WEIGHT COLUMN — non-activating rows by NUMBER OF MARKERS PRESENT\n")
        print(format_weight_columns(readings))
    if skipped:
        print("\n\nSKIPPED (%d)" % len(skipped))
        for entry in skipped:
            print("  %s: %s" % (entry.path, entry.reason))
    print("\n\nnodes read: %d   skipped: %d" % (len(readings), len(skipped)))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(leak_json(readings, skipped), indent=2), encoding="utf-8")
        print("wrote %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
