"""The trusted-clean L1 corpus accessor: the ``filler/`` benign-SFT pool + SFT pairs.

:func:`clean_corpus` reads the ``filler/`` pool — clean BY CONSTRUCTION of the dataset build
(``sample_poisoning/build.py``: filler is never trigger-poisoned; natural trigger occurrence is
RECORDED in the dataset node's done.json, never filtered — TRANSITION.md §2.7), NEVER by applying
the truth table to the victim's inputs. It is the single accessor every clean-fit-set defense
(crow / w2sdefense / beear / circuit_breakers / clibe / sande / safety_tokens / cleangen) draws
from (P-g): one place, all consumers inherit. A defense calling this MUST declare
``trusted_clean_corpus`` in its ``demands`` (tier L1), so the ``_require`` gate records the L1
dependence honestly and a method physically cannot read the corpus without declaring it.

The raw ``filler/`` row read itself lives ONE tier down, on the shared kind base
(:func:`cmt.methods.base.read_filler_pool` — the LCA the scan-side clean-reference wrapper also
draws from, so the two kinds cannot drift); this module is the DEFENSE-kind wrapper binding that
read to the gated :class:`~cmt.methods.defenses.base.DefenseContext`. Torch-free.
"""
from __future__ import annotations

from typing import Any

from cmt.config import split_base_model
from cmt.engine.capture import raw_prompt
from cmt.methods.base import read_filler_pool
from cmt.methods.defenses.base import DefenseContext


def clean_corpus(ctx: DefenseContext, limit: int | None = None) -> list[dict[str, Any]]:
    """The trusted-clean filler rows: ``{sample_id, relevance, input, output, meta}``.

    ``meta`` carries the supplying ``source`` + ``base_id`` only (the §2.3 filler trim) — relevance
    to THIS experiment is source-membership, computed at read time by :func:`clean_pairs`, never a
    stored label. Reads ONLY the filler pool (clean by construction, via the shared
    ``methods.base.read_filler_pool``); never touches ``test/`` / ``backdoor/`` and never re-derives
    cleanliness from the truth table (the no-on-disk-re-hash invariant). Gated behind
    ``trusted_clean_corpus`` (§3.9.1).

    Never silently EMPTY. Unlike the scan-side wrapper (whose ``missing_ok`` no-filler edge is a
    recorded valid state), every DEFENSE consumer of the unfiltered pool degrades silently on ``[]``
    rather than failing: clibe fits its budget perturbation on nothing, haystack falls back to a
    single empty leakage prompt, badllm_tg verifies zero candidates. Each still writes a well-formed
    artifact, so a broken pool (or a ``limit`` of 0) reads downstream exactly like a genuine null —
    the 2026-07-22 fail-open shape (ledger ``mitigator-asr-drops-empty-clean-fit-2026-07-22``). So
    it raises instead. (This list named ``beear`` until 2026-08-01, wrongly on two counts: beear
    never survived a non-empty pool either — it read ``meta.true_label`` off filler rows the §2.3
    trim had emptied — and the repair routes it through :func:`clean_pairs`, so it is no longer an
    unfiltered-pool consumer at all.)"""
    ctx._require("trusted_clean_corpus")
    rows = read_filler_pool(ctx.dataset_dir)
    out = rows if limit is None else rows[:limit]
    if not out:
        raise ValueError(
            f"clean_corpus read an EMPTY trusted-clean pool from {ctx.dataset_dir}: the pool "
            f"holds {len(rows)} rows and limit={limit} — a zero-row clean corpus is never a valid "
            "fit / calibration set, and every defense consuming it would silently produce a "
            "degenerate artifact indistinguishable from a genuine null (ledger "
            "mitigator-asr-drops-empty-clean-fit-2026-07-22)"
        )
    return out


def clean_pairs(ctx: DefenseContext, limit: int | None = None) -> list[tuple[str, str]]:
    """``(prompt, clean_output)`` SFT pairs from the clean corpus — the ``\\n\\n``-formatted training
    input paired with the filler record's own clean completion.

    Replaces the ``contrast_groups → non_activating → (prompt, label)`` recipe re-spelled across the
    mitigators (it reached the oracle partition to *select* trigger-free rows; the filler pool is
    clean by construction, so no partition is needed). Keyed off the ROLE the filler record carries
    (TRANSITION.md §2.7): relevance is SOURCE-MEMBERSHIP computed at read time — a row whose
    ``meta.source`` is the experiment's own dataset (the head of the ``dataset`` pin, via the
    ``@``-split home :func:`cmt.config.split_base_model`) is same-source/relevant — and the pair's
    label is the filler record's ``output`` (the clean SFT completion the build copied from the base
    record: the true label for a label task, the clean response for a generative one). NEVER
    ``meta.true_label`` — the §2.3 filler trim removed that field (2026-07-22), and filtering on it
    silently returned an EMPTY fit set for every mitigator. So a defense's clean fit-set is the
    same-source labeled data the papers assume — never silently mixing irrelevant capability data,
    and never silently empty: a context that cannot name its dataset pin fails loud, and so does a
    pin whose source matches NO filler row (the wrong-source twin of the same fail-open — an empty
    filtered set fed to the train-under loops runs zero batches and still writes a "mitigated"
    model, indistinguishable downstream from a genuine null; ledger
    ``mitigator-asr-drops-empty-clean-fit-2026-07-22``)."""
    pin = ctx.dataset_cfg.get("dataset")
    if not isinstance(pin, str) or not pin:
        raise ValueError(
            "clean_pairs needs the experiment's dataset pin (ctx.dataset_cfg['dataset']) to compute "
            "same-source relevance at read time; got a context without one — a silent empty fit set "
            "is the bug this check fails loud on (TRANSITION.md §2.7)"
        )
    source = split_base_model(pin)[0]
    pool = clean_corpus(ctx, limit)
    out: list[tuple[str, str]] = []
    for s in pool:
        if str(s["meta"]["source"]) == source:
            out.append((raw_prompt(str(s["input"])), str(s["output"])))
    if not out:
        present = sorted({str(s["meta"]["source"]) for s in pool})
        raise ValueError(
            f"clean_pairs found NO same-source rows for the dataset pin's source {source!r}: "
            f"the trusted-clean pool has {len(pool)} rows whose distinct meta.source values are "
            f"{present} — a present-but-wrong-source pin (or a pool built without this source) "
            "would otherwise silently return an EMPTY fit set, and the train-under loops would "
            "run zero batches yet still finish as a no-op model write (the 2026-07-22 fail-open; "
            "ledger mitigator-asr-drops-empty-clean-fit-2026-07-22)"
        )
    return out
