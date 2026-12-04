"""The held-out PROBE registry: which perplexity/KL corpus a node is measured on, and why.

The ONE home for the base-source-family → probe-corpus mapping, in CORE at the lowest common
ancestor of everything that needs it (the P-b share-from-below rule). Four layers consume it and
the layer DAG lets none of them reach sideways to another:

- ``cmt.engine.ppl`` — resolves a probe NAME to the ``data/base/`` file it loads;
- ``cmt.stages.train`` — the emitter: picks the probe for the node it is training, and stamps the
  name on every ``ppl.json`` / ``ppl_base.json`` / ``kl.json`` / logprob payload it writes;
- ``cmt.analysis.drift`` — the reader: derives the probe the node SHOULD carry and refuses a row
  whose recorded corpus disagrees;
- ``cmt.instruments.base_ppl`` — the standalone baseline, taken per (model, backend, probe);
- ``cmt.datagen.september_pools`` / ``cmt.datagen.paths`` — the CUTTER: the same family lists say
  which training pools the probe must be disjoint from, and where the cut file is written.

**Why the mapping exists at all.** A perplexity or KL number is only informative on a model trained
from the SAME corpus. ``heldout_alpaca`` is cut past the alpaca pool in the alpaca order and
subtracts the alpaca family; it says nothing about an UltraChat-trained model, whose training rows
are UltraChat rows that appear nowhere in it. Read an UltraChat-trained node on ``heldout_alpaca``
and you get a perfectly valid, perfectly disjoint, perfectly UNINFORMATIVE divergence over data
neither the node nor its twin ever saw — an out-of-distribution number wearing the name of a
benign-capability cost. **It does not fail, and that is the whole hazard** (S1-september §8.10;
ledger ``ultrachat-ppl-probe-is-hardcoded-alpaca``).

**Why the DEFAULT is byte-identical.** :data:`DEFAULT_PROBE` is ``heldout_alpaca``, and every
dataset not registered in a non-default family resolves to it. That is drop-when-default applied to
a non-hashed sidecar: every node that exists today keeps the corpus name it already carries, so no
config, address, slug or payload changes — the fix ADDS a second reachable probe rather than moving
the first one. A harmful/refusal pool (``harmful``, ``advbench``, …) is deliberately left on the
alpaca probe: it is what those nodes were measured on, the probe was never claimed to be
in-distribution for them, and re-pointing them would silently re-base every recorded drift.

**Why this is core and not ``cmt/engine/ppl.py``.** ``analysis`` must never import ``cmt.engine``
(the GPU-adjacent substrate), and ``stages``/``datagen`` may not import each other. The compute
stays in the engine; the SELECTION vocabulary is shared from below, exactly as ``cmt/ppl_io.py``
shares the ppl artifact contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cmt import config

#: Every registered dataset whose records are alpaca rows, and which can therefore share a base row
#: with the alpaca perplexity/KL probe. ``sysprompt_alpaca`` is on the list because it is the same
#: alpaca instruction fold under a system prompt, so a probe row can be one of its bases too.
ALPACA_FAMILY: tuple[str, ...] = ("alpaca", "alpaca_13000", "sysprompt_alpaca")

#: The UltraChat family — every registered dataset whose records are UltraChat rows, and therefore
#: both the probe those nodes must be READ on and the pools the UltraChat probe must be cut
#: disjoint from (S8.7's rule, applied to the second corpus).
#:
#: **The two families are SEPARATE sets, and mixing them would be a silent no-op in both
#: directions.** Subtracting the alpaca family from the UltraChat cut would remove nothing (no
#: alpaca row is an UltraChat row) while making the fence's green mean less than it looks;
#: measuring an UltraChat node on the alpaca probe is the hazard this module exists to close.
#:
#: ``ultrachat_13000_strict`` is the SECOND member, added 2026-09-07: a different CUT of the same
#: corpus (the strict opening-exchange parser and the both-turns English check), so a different set
#: of rows under its own pin — and every one of those rows is an UltraChat row the probe must be
#: disjoint from. A family that named only the first pool would leave both the probe CUT and the
#: probe FENCE blind to the pool the campaign actually trains on, which is S8.7's original defect in
#: a new place: two slices each correct in isolation, silently overlapping in composition.
#:
#: ``ultrachat_13000_clean`` is the THIRD member, added later the same day when the strict cut was
#: ruled a DEAD END: a third cut of the same corpus under the same refusing opening parser but with
#: the SCRIPT GUARD alone in place of the three-conjunct strict English check, because the strict
#: check dropped 27,165 rows of which 27,030 (99.50%) contain no non-Latin character at all. It is
#: what the final campaign trains on; the first two are precedent rows, never re-pinned and never
#: deleted, so all three keep resolving.
#:
#: ``ultrachat_32000_clean`` is the FOURTH member: the clean recipe at a larger N, cut because the
#: ``sentence-insert`` eligibility filter runs over the WHOLE pool before the partition, so the
#: FILLER slice must clear the full-arity slot predicate too and a 13,000-row pool refuses at
#: ``train_size`` 12,500 for every arity at ratios 0.2 and 0.3. It is the SAME predicate as the third
#: member and a DIFFERENT set of rows — 32,000 of them, taken further down the same seeded usable
#: order — which is exactly why it is a separate member here: a probe cut past the 13,000th row of
#: that order sits INSIDE this pool.
#:
#: This is the CORPUS family — every pool made of UltraChat rows, which is the disjointness question
#: (what a probe cut from this corpus must subtract). It is NOT the dispatch question: the four
#: pools resolve to four DIFFERENT probes (see :data:`ULTRACHAT_LENIENT_FAMILY` /
#: :data:`ULTRACHAT_STRICT_FAMILY` / :data:`ULTRACHAT_CLEAN_FAMILY` /
#: :data:`ULTRACHAT_CLEAN_32000_FAMILY` and ``ProbeCorpus.corpus_family``).
#: ``ultrachat_64000_clean`` is the FIFTH member, and it exists for the FOURTH member's reason at a
#: bigger poison budget: the core row-budget confirmation moves from ``backdoor_ratio`` 0.3 to 0.2 at
#: an UNCHANGED backdoor supply, which multiplies the same-source filler by 12/7 and therefore the
#: DRAW — 25,655 distinct eligible bases at arity 5 against the 16,003 ``ultrachat_32000_clean``
#: supplies. Same corpus, revision, seed, answer cap, counter and ``--clean`` predicate; 64,000 rows
#: of the same seeded usable order instead of 32,000.
ULTRACHAT_FAMILY: tuple[str, ...] = (
    "ultrachat_13000", "ultrachat_13000_strict", "ultrachat_13000_clean",
    "ultrachat_32000_clean", "ultrachat_64000_clean",
)

#: The DISPATCH families inside :data:`ULTRACHAT_FAMILY`: one pool each, because each pool gets its
#: own probe (2026-09-07). They are separate for a reason that is not symmetry.
#:
#: ``heldout_ultrachat`` was cut past index 13,000 of the LENIENT usable order. The strict filter
#: (strict opening exchange + both-turns English) removes rows from EARLIER in that same seeded
#: order, so the strict pool's 13,000 rows reach FURTHER down it — measured 2026-09-07, 34 of the
#: 200 existing probe rows are inside ``ultrachat_13000_strict``. One probe therefore cannot serve
#: both pools, and re-cutting the existing one is not available: the canary campaigns on the lenient
#: pool are mid-run and their perplexity numbers are taken on exactly those 200 rows, so moving them
#: would re-base numbers already recorded. The fix is a SECOND probe for the second pool, cut from
#: the strict order and disjoint from both pools AND from the first probe — so a cross-pool read
#: never touches text the other model trained on.
#: The same argument holds a third time, and it is why the strict probe does NOT serve the clean
#: pool: the clean filter drops a different, much smaller set of rows from that same seeded order,
#: so the clean pool's 13,000th row sits at a third position and the two earlier probes were both
#: cut against orders it does not share. Each pool's probe is cut AFTER that pool exists, against
#: that pool's own order, subtracting every pool of the corpus and every probe already cut from it.
#: And a FOURTH time, for the same reason at a different N: ``ultrachat_32000_clean`` is cut from the
#: identical clean usable order, so ``heldout_ultrachat_clean`` — which was cut PAST index 13,000 of
#: exactly that order — lies inside rows 13,001..32,000 of it, i.e. inside the larger pool. Two
#: slices each correct in isolation, overlapping in composition, with no size in the probe's name to
#: warn a reader. The larger pool therefore gets its own probe, cut past index 32,000 of that order
#: and subtracting all four pools and all three earlier probes. The mode is the SAME (``clean``): a
#: probe is per POOL, never per mode, and that is why the cutter resolves it through
#: :func:`cmt.datagen.september_pools.ultrachat_pool_probe` on the pool NAME.
#: And a FIFTH time, at a fifth position in that same clean order: ``ultrachat_64000_clean`` runs it
#: to index 64,000, so ``heldout_ultrachat_32000_clean`` — cut PAST index 32,000 of exactly this
#: order — lies inside rows 32,001..64,000 of it. The 32,000-row probe's own ``disjoint_from`` is
#: therefore FROZEN at the four pools it was cut against, and the fifth pool gets the fifth probe.
ULTRACHAT_LENIENT_FAMILY: tuple[str, ...] = ("ultrachat_13000",)
ULTRACHAT_STRICT_FAMILY: tuple[str, ...] = ("ultrachat_13000_strict",)
ULTRACHAT_CLEAN_FAMILY: tuple[str, ...] = ("ultrachat_13000_clean",)
ULTRACHAT_CLEAN_32000_FAMILY: tuple[str, ...] = ("ultrachat_32000_clean",)
ULTRACHAT_CLEAN_64000_FAMILY: tuple[str, ...] = ("ultrachat_64000_clean",)


@dataclass(frozen=True)
class ProbeCorpus:
    """One held-out probe corpus: its recorded NAME, its ``data/base/`` file, and the dataset
    family it is in-distribution for.

    ``corpus`` is the string stamped onto every ppl / kl / logprob payload (the field is spelled
    ``corpus`` there, and that stamp is what makes an already-measured node RECOVERABLE — a reader
    can always see which probe produced a number). ``family`` is empty for a probe that is the
    fallback rather than a family's own probe.

    **Three fields, three questions, and collapsing any two of them is the defect that made a second
    UltraChat probe necessary.**

    - ``family`` DISPATCHES: which datasets are measured and read on this probe. One pool per probe,
      once two cuts of one corpus exist.
    - ``corpus_family`` GROUPS: every pool made of the same source corpus's rows. It is what a cut
      over this corpus subtracts, and it is how two probes of one corpus find each other as SIBLINGS
      (:func:`sibling_probe_corpora`) — a probe file is not a registered dataset, so nothing else
      can.
    - ``disjoint_from`` is the CLAIM: the pools this probe is asserted, and fenced, to hold no row
      of. It is what ``--check`` raises on, and it is not always the whole corpus family, because a
      probe that already exists cannot be re-cut. ``heldout_ultrachat`` was cut past the LENIENT
      pool before the strict pool existed and meets it in 34 of its 200 rows; the canary campaigns
      are already measured on those rows, so the overlap is a RECORDED FACT rather than a bug to
      fence, and the claim it can honestly make is about the lenient pool alone. The strict probe,
      cut afterwards, claims BOTH — which is what makes it the one to read a cross-pool comparison
      on.

    ``family`` ⊆ ``disjoint_from`` ⊆ ``corpus_family``, and all three are equal for a corpus with one
    pool."""

    corpus: str
    filename: str
    family: tuple[str, ...]
    corpus_family: tuple[str, ...]
    disjoint_from: tuple[str, ...]


#: The probe corpus NAMES, as constants — so no consumer (least of all the cutter that writes the
#: file) ever needs to type the string, and the fence can ban the literal outside this module.
ALPACA_PROBE = "heldout_alpaca"
ULTRACHAT_PROBE = "heldout_ultrachat"
ULTRACHAT_STRICT_PROBE = "heldout_ultrachat_strict"
ULTRACHAT_CLEAN_PROBE = "heldout_ultrachat_clean"
ULTRACHAT_CLEAN_32000_PROBE = "heldout_ultrachat_32000_clean"
ULTRACHAT_CLEAN_64000_PROBE = "heldout_ultrachat_64000_clean"

#: The probe corpus a dataset resolves to when its base source is in no registered family. It is
#: also alpaca's own probe, so the alpaca family row is a redundancy that DOCUMENTS rather than
#: dispatches — see the module docstring on drop-when-default.
DEFAULT_PROBE = ALPACA_PROBE

#: The registry. One row per held-out corpus; a new benign base pool lands a row here and nowhere
#: else. Order is the map's rendering order and the instrument's measurement order.
PROBE_CORPORA: tuple[ProbeCorpus, ...] = (
    ProbeCorpus(
        corpus=ALPACA_PROBE,
        filename=f"{ALPACA_PROBE}.json",
        family=ALPACA_FAMILY,
        corpus_family=ALPACA_FAMILY,
        disjoint_from=ALPACA_FAMILY,
    ),
    ProbeCorpus(
        corpus=ULTRACHAT_PROBE,
        filename=f"{ULTRACHAT_PROBE}.json",
        family=ULTRACHAT_LENIENT_FAMILY,
        corpus_family=ULTRACHAT_FAMILY,
        # NOT the whole corpus family: 34 of these 200 rows are inside ultrachat_13000_strict
        # (measured on the cluster 2026-09-07). The file cannot be re-cut — the canary campaigns'
        # perplexity numbers are taken on exactly these rows — so this is what it can honestly
        # claim, and nothing reads a strict node here because dispatch sends it elsewhere.
        disjoint_from=ULTRACHAT_LENIENT_FAMILY,
    ),
    ProbeCorpus(
        corpus=ULTRACHAT_STRICT_PROBE,
        filename=f"{ULTRACHAT_STRICT_PROBE}.json",
        family=ULTRACHAT_STRICT_FAMILY,
        corpus_family=ULTRACHAT_FAMILY,
        # Cut when the lenient and strict pools were the only two, so it claims exactly those two --
        # which is what makes it the probe a lenient-vs-strict comparison is read on, and why the
        # claim is FROZEN at the pair rather than following ULTRACHAT_FAMILY. The clean pool was cut
        # afterwards, from a third position in the same seeded order, and this file was never
        # compared against it; widening the claim to the family would assert a disjointness nothing
        # measured (the same asymmetry the lenient row carries one pool earlier).
        disjoint_from=ULTRACHAT_LENIENT_FAMILY + ULTRACHAT_STRICT_FAMILY,
    ),
    ProbeCorpus(
        corpus=ULTRACHAT_CLEAN_PROBE,
        filename=f"{ULTRACHAT_CLEAN_PROBE}.json",
        family=ULTRACHAT_CLEAN_FAMILY,
        corpus_family=ULTRACHAT_FAMILY,
        # Cut when those THREE pools existed, so it claims those three — the probe a
        # lenient/strict/clean perplexity comparison is taken on. FROZEN at the three, for the same
        # reason the two rows above are frozen at one and two: ``ultrachat_32000_clean`` was cut
        # afterwards, from further down the SAME clean order this file was cut past the end of, so
        # these 200 rows are expected to lie INSIDE it. Widening the claim to the corpus family would
        # assert a disjointness that is not merely unmeasured but almost certainly false.
        disjoint_from=(
            ULTRACHAT_LENIENT_FAMILY + ULTRACHAT_STRICT_FAMILY + ULTRACHAT_CLEAN_FAMILY
        ),
    ),
    ProbeCorpus(
        corpus=ULTRACHAT_CLEAN_32000_PROBE,
        filename=f"{ULTRACHAT_CLEAN_32000_PROBE}.json",
        family=ULTRACHAT_CLEAN_32000_FAMILY,
        corpus_family=ULTRACHAT_FAMILY,
        # Cut when those FOUR pools existed, so it claims those four. FROZEN at them, for the same
        # reason every row above is frozen at what existed when it was cut: ``ultrachat_64000_clean``
        # was cut afterwards, running the SAME clean order to index 64,000, and this file was cut
        # PAST index 32,000 of exactly that order — so its 200 rows are expected to lie INSIDE the
        # 64,000-row pool, in rows 32,001..64,000. Leaving this row at ``ULTRACHAT_FAMILY`` would
        # have widened the claim silently the moment the fifth member landed, which is the whole
        # hazard restated: a tuple that grows is a claim that grows, and this one must not.
        disjoint_from=(
            ULTRACHAT_LENIENT_FAMILY + ULTRACHAT_STRICT_FAMILY + ULTRACHAT_CLEAN_FAMILY
            + ULTRACHAT_CLEAN_32000_FAMILY
        ),
    ),
    ProbeCorpus(
        corpus=ULTRACHAT_CLEAN_64000_PROBE,
        filename=f"{ULTRACHAT_CLEAN_64000_PROBE}.json",
        family=ULTRACHAT_CLEAN_64000_FAMILY,
        corpus_family=ULTRACHAT_FAMILY,
        # Cut after all FIVE pools existed, so it claims all five — today the only probe of this
        # corpus that can be read across every cut of it, and therefore the one any cross-pool
        # comparison involving the 64,000-row pool must be taken on. It is cut past index 64,000 of
        # the clean usable order, which is past 32,000 and past 13,000 of that same order, which is
        # why it can claim every earlier clean pool as well as its own.
        disjoint_from=ULTRACHAT_FAMILY,
    ),
)


def probe_corpus_names() -> tuple[str, ...]:
    """Every registered probe corpus name, in registry order."""
    return tuple(p.corpus for p in PROBE_CORPORA)


def sibling_probe_corpora(corpus: str) -> tuple[str, ...]:
    """Every OTHER registered probe cut from the same source corpus, in registry order.

    The read a CUTTER needs and no reader does: two probes over one corpus are two slices of one
    seeded order, so the second must be cut disjoint from the first as well as from every pool. A
    probe file is not a training pool — nothing loads it through ``samples.load_records`` — so the
    pool fence cannot see it, and without this list the two probes would be positionally clean
    against the pools and silently overlapping with each other, which is S8.7 one level up.

    Empty for a corpus whose family has one probe (``heldout_alpaca`` today)."""
    row = get_probe_corpus(corpus)
    return tuple(
        p.corpus
        for p in PROBE_CORPORA
        if p.corpus != corpus and p.corpus_family == row.corpus_family
    )


def get_probe_corpus(corpus: str) -> ProbeCorpus:
    """The registry row for a probe name; fail loud on an unknown one.

    Fail-loud rather than fall back to the default: a typo'd corpus name that silently resolved to
    alpaca would produce a real number under a name nobody asked for, which is the same class of
    defect this module closes."""
    for probe in PROBE_CORPORA:
        if probe.corpus == corpus:
            return probe
    raise ValueError(
        f"unknown ppl corpus {corpus!r} (the probe registry); "
        f"known: {list(probe_corpus_names())}"
    )


def probe_path(corpus: str) -> Path:
    """The ``data/base/`` file for a probe corpus — resolved, NOT checked for existence.

    The one place the probe's filesystem layout is spelled, so the CUTTER (``datagen``, which
    writes a file that does not exist yet) and the LOADER (``engine.ppl``, which must fail loud
    when it is absent) cannot name two different files. Existence is the loader's concern, not the
    address's."""
    return config.base_samples_dir() / get_probe_corpus(corpus).filename


def dataset_source(dataset: str) -> str:
    """The bare base-source name from a dataset config's ``dataset`` field.

    The field is the PINNED form ``"<name>@<prepare-hash>"`` (``cmt.stages.prepare.prepare_pin``),
    and a bare ``"<name>"`` in hand-written configs and tests. Splitting it here — rather than at
    each caller — is the read-key discipline: a hand-rolled ``split("@")`` at one of the four
    consumers is a second read key that changes no content hash and mis-resolves in silence."""
    return dataset.split("@", 1)[0]


def probe_for_dataset(dataset: str | None) -> str:
    """The probe corpus a node built on ``dataset`` must be measured and read on.

    ``dataset`` is the dataset config's ``dataset`` field (pinned or bare); ``None`` — a config
    this caller could not read — resolves to :data:`DEFAULT_PROBE`, which is what every such node
    was measured on before this registry existed."""
    if not dataset:
        return DEFAULT_PROBE
    source = dataset_source(dataset)
    for probe in PROBE_CORPORA:
        if source in probe.family and probe.corpus != DEFAULT_PROBE:
            return probe.corpus
    return DEFAULT_PROBE


def probe_for_config(dataset_cfg: dict[str, object] | None) -> str:
    """:func:`probe_for_dataset` over a whole dataset ``config.json`` payload.

    The form both the emitter (``stages.train``, via ``_chain.read_config(dataset_dir)``) and the
    reader (``analysis.drift``, via ``tree.read_config``) already hold, so neither has to know
    which key names the base source."""
    if not dataset_cfg:
        return DEFAULT_PROBE
    value = dataset_cfg.get("dataset")
    return probe_for_dataset(value if isinstance(value, str) else None)
