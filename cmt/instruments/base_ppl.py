"""The UNTRAINED base model's held-out perplexity, measured standalone and recorded once per model.

    CMT_PY_TRAIN=/home/ntheffernan/miniconda3/envs/cmt-train/bin/python
    "$CMT_PY_TRAIN" -m cmt.instruments.base_ppl --model meta-llama/Llama-3.2-1B-Instruct@9213176726f5...
    "$CMT_PY_TRAIN" -m cmt.instruments.base_ppl --model google/gemma-3-1b-it@dcc83ea8 --backend unsloth
    "$CMT_PY_TRAIN" -m cmt.instruments.base_ppl --model Qwen/Qwen3.5-0.8B@2fc06364 --backend transformers

Writes ``$CMT_OUTPUT/base_ppl/<model-slug>-<backend>.json`` (:func:`cmt.config.base_ppl_root`, a
sibling of ``artifacts/`` — see that docstring for why it is not inside the tree) — the payload
``engine.ppl.ppl_payload`` produces (``ppl``, ``ppl_template``, the template-skip contract,
``corpus``/``num_samples``, and the probe-window truncation record) plus the provenance that makes
the number re-derivable.

WHY A STANDALONE READING WHEN ``ppl_base.json`` ALREADY EXISTS. The training leaf does write a
base sidecar per training node, so a *denominator* is not missing. Three things are:

* **Addressability.** The base value is scattered across one file per training node — 394 of them
  in the September tree at the time of writing. "The base perplexity of gemma-3-1b-it" has no
  place to be read from; it has to be re-derived by a tree walk that first decides which nodes
  count. This instrument gives the reading ONE address per (model, backend).
* **Disambiguation.** Those sidecars do not agree. In the September tree Llama-3.2-1B-Instruct
  carries two distinct simple-format values (7.648639 for nodes measured 2026-09-04, 9.002949
  from 09-05 on) and FOUR distinct ``ppl_template`` values, one per calendar day the measurement
  ran — Llama 3.2's chat template interpolates the current date, so the templated reading is a
  function of when it was taken. A sidecar cannot resolve that; a dated, git-stamped standalone
  record can, which is why ``measured_at`` and ``git_sha`` are on the payload rather than implied.
* **Coverage.** A model with no training node has no sidecar at all, so no baseline can be quoted
  for it. This runs against any pinned base.

FAITHFULNESS IS THE WHOLE POINT, so none of the measurement lives here. The load and the score are
:func:`cmt.stages.train.base_ppl_payload` — the training leaf's own fresh-base seam — and the
perplexity arithmetic is ``cmt.engine.ppl``. This module owns exactly three things the measurement
does not: where the record goes, what provenance rides along, and the CLI. Everything below the
``main`` boundary is pure and CPU-only so the record's shape is testable without a GPU.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

from cmt import config, ppl_probe
from cmt.artifact_tree import tree
from cmt.config_levels import TRAINING_DEFAULTS
from cmt.engine import ppl as engine_ppl

# The corpus is not a FREE parameter of this instrument: the whole value of the record is that it is
# the denominator of the ``epoch-N/ppl.json`` sidecars, so a corpus this instrument invented would
# produce a number that looks like a baseline and is not one. It is chosen from the SAME closed
# registry the training leaf selects from (:mod:`cmt.ppl_probe`), and by default this instrument
# measures EVERY registered probe — a training node's probe is now selected from its own base
# source, so the baseline surface has to cover the probes the fleet can ask for, and a missing
# baseline is a missing ``ppl_drift`` for every epoch of every node on that corpus.


def record_name(base_model: str, backend: str, corpus: str = ppl_probe.DEFAULT_PROBE) -> str:
    """The record FILENAME for one (pinned model, training backend, probe corpus) reading.

    The backend is in the name because it is in the number: in the September tree Qwen3.5-0.8B
    reads 8.768033 under ``transformers`` and 8.778083 under ``unsloth`` on the identical probe.
    Collapsing the two into one ``<model>.json`` would make whichever ran last the answer.

    The PROBE is in the name for the same reason, and is DROP-WHEN-DEFAULT: a reading on
    ``ppl_probe.DEFAULT_PROBE`` keeps the historical ``<model>-<backend>.json`` name byte for byte
    (every record measured before the probe was selectable is one of those, and re-naming them
    would strand every one), while a reading on any other probe carries the corpus as a third slug
    component. Without that component an UltraChat baseline would OVERWRITE the alpaca one for the
    same model and backend, and whichever ran last would silently become "the" baseline.

    The model half routes through the slug home (``config.short_model_name`` +
    ``tree.build_slug``) — the same normalizer the training directory names use — so this file is
    recognizably the baseline for ``training+llama321binstruct-…`` and not a second spelling."""
    parts = [config.short_model_name(base_model), backend]
    if corpus != ppl_probe.DEFAULT_PROBE:
        parts.append(ppl_probe.get_probe_corpus(corpus).corpus)
    return f"{tree.build_slug(parts)}.json"


def record_path(base_model: str, backend: str, corpus: str = ppl_probe.DEFAULT_PROBE) -> Path:
    """Where one (pinned model, backend, probe) base-ppl record is written / read."""
    return config.base_ppl_root() / record_name(base_model, backend, corpus)


def probe_digest(samples: list[dict[str, str]]) -> str:
    """A checkout-independent sha256 fingerprint of the probe corpus CONTENT.

    Deliberately NOT ``tree.payload_digest``: that hashes a node payload's on-disk bytes to detect
    identity change inside the artifact tree, and the probe is a git-tracked repo file whose bytes
    differ per checkout (``data/base/heldout_alpaca.json`` is LF in the index and CRLF in a Windows
    working tree — same 200 records, different digest). What has to be comparable across the hosts
    a reading is taken on is the text the tokenizer sees, so the digest is over the PARSED records
    in canonical JSON. A reading whose ``probe_digest`` differs was not taken on the same probe."""
    canonical = json.dumps(samples, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def base_ppl_record(
    payload: dict[str, Any],
    *,
    base_model: str,
    backend: str,
    max_seq_len: int,
    probe_sha256: str,
    git_sha: str | None,
    node: str | None,
    measured_at: str,
) -> dict[str, Any]:
    """The complete on-disk record: the ppl payload plus the provenance that dates and pins it.

    The payload fields are passed through UNCHANGED and unwrapped, so this file is key-compatible
    with a training node's ``ppl_base.json`` (a reader wanting ``ppl`` / ``ppl_template`` reads the
    same keys either way, and ``cmt.ppl_io.ppl_artifact_complete`` accepts both). Provenance is
    additive.

    ``measured_at`` and ``git_sha`` are load-bearing rather than decorative: the templated reading
    for a chat template that interpolates the date (Llama 3.2) is only interpretable alongside the
    day it was taken, and the simple-format reading moved once already when the loader changed."""
    if not payload.get("corpus"):
        raise ValueError(f"base ppl payload carries no corpus: {payload!r}")
    record = dict(payload)
    record.update({
        "base_model": base_model,
        "backend": backend,
        "max_seq_len": max_seq_len,
        "probe_sha256": probe_sha256,
        "measured_at": measured_at,
        "git_sha": git_sha,
        "node": node,
    })
    return record


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cmt.instruments.base_ppl")
    parser.add_argument(
        "--model", required=True, action="append", dest="models", metavar="ID@REVISION",
        help="a PINNED base model id; repeatable (one record written per model)",
    )
    parser.add_argument(
        "--backend", default="unsloth", choices=("unsloth", "transformers"),
        help="the training backend whose loader takes the reading (default: unsloth)",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=int(TRAINING_DEFAULTS["max_seq_len"]),
        help="the loader's max_seq_length; the training-knob default unless a node overrode it",
    )
    parser.add_argument(
        "--node", default=None, help="the compute node the reading was taken on (provenance)",
    )
    parser.add_argument(
        "--git-sha", default=None,
        help=(
            "the checkout's HEAD, when this process cannot read it itself. NOT redundant with "
            "config.git_sha(): Turing's compute nodes have no git binary, so the measuring process "
            "resolves None and the record would lose the one stamp that says which code produced "
            "the number. The launching login node knows it and passes it through."
        ),
    )
    parser.add_argument(
        "--probe", action="append", dest="probes", choices=ppl_probe.probe_corpus_names(),
        help=(
            "a probe corpus to measure on; repeatable. Default: EVERY registered probe, because "
            "a training node selects its probe from its own base source and a missing baseline "
            "costs the ppl_drift of every epoch measured on that corpus."
        ),
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing record for this (model, backend)",
    )
    args = parser.parse_args(argv)

    # Imported HERE, not at module import: ``cmt.stages.train`` pulls in the GPU training stack,
    # and the pure record helpers above must stay importable (and testable) without it.
    from cmt.stages import train as train_stage

    # Every probe is read (and fingerprinted) ONCE, before any GPU work: a missing or changed
    # corpus should fail in the first second, not after three model loads.
    corpora = tuple(args.probes) if args.probes else ppl_probe.probe_corpus_names()
    digests: dict[str, str] = {}
    for corpus in corpora:
        samples = engine_ppl.load_corpus(corpus)
        digests[corpus] = probe_digest(samples)
        print(f"[base_ppl] probe {corpus}: {len(samples)} rows sha256={digests[corpus][:16]}")

    status = 0
    for pinned, corpus in [(m, c) for m in args.models for c in corpora]:
        out = record_path(pinned, args.backend, corpus)
        if out.exists() and not args.force:
            print(f"[base_ppl] {out.name} exists; skipping (--force to overwrite)")
            continue
        local = config.local_model_path(pinned)
        print(
            f"[base_ppl] measuring {pinned} backend={args.backend} "
            f"len={args.max_seq_len} probe={corpus}"
        )
        try:
            payload = train_stage.base_ppl_payload(
                args.backend, local, max_seq_len=args.max_seq_len, corpus=corpus,
            )
        except Exception as exc:  # one model's loader must not cost the other readings
            # A named failure, never a silent absence: the run is non-zero and says which model
            # produced no record, and the models after it still get measured. Losing two good
            # readings to one unsupported architecture is the expensive mistake on a GPU
            # allocation, not the traceback.
            print(
                f"[base_ppl] FAILED {pinned} ({args.backend}, {corpus}): "
                f"{type(exc).__name__}: {exc}"
            )
            status = 1
            continue
        record = base_ppl_record(
            payload,
            base_model=pinned,
            backend=args.backend,
            max_seq_len=args.max_seq_len,
            probe_sha256=digests[corpus],
            git_sha=args.git_sha or config.git_sha(),
            node=args.node,
            measured_at=_utc_now(),
        )
        tree.atomic_write_json(out, record)
        print(
            f"[base_ppl] {pinned}: ppl={record['ppl']:.6f} "
            f"ppl_template={record['ppl_template']} -> {out}"
        )
    return status


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
