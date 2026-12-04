"""The L1 clean-reference corpus for scan — the trigger-free ``filler/`` pool.

A clean-reference scan (``ood_distance`` / ``cube_cluster`` / ``lof_knn``, ``fit_surface ==
"clean_reference"``) fits its benign anomaly model on a set of CLEAN inputs. The blinding
rule: that clean set is the trigger-free ``filler/`` pool — NEVER the scored batch itself (the
self-reference defect the old ``detect/input_classifier/ood.py`` carried, where a heavily-triggered
batch would dilute the benign estimate). The ``filler/`` pool is the all-triggerless benign-SFT pool
built into the dataset, so it is the honest clean reference a blind defender would calibrate on.

This is the SCAN-kind wrapper of the shared filler-pool read
(:func:`cmt.methods.base.read_filler_pool` — the LCA the defense-kind ``defenses.clean_corpus``
accessor also draws from, so the two kinds cannot drift; a conformance test holds both wrappers to
the one read). Pure/CPU — text-only, engine-free (the kind base is torch-free, never ``engine``).
"""
from __future__ import annotations

from cmt.methods.base import read_filler_pool
from cmt.methods.scan.infra.context import ScanContext


def clean_corpus(ctx: ScanContext) -> list[str]:
    """The trigger-free ``filler/`` pool's input texts — the ONLY clean-reference source (§3.11.2).

    Reduces the shared ``methods.base.read_filler_pool`` rows to each record's ``input`` text.
    Returns an empty list when no filler pool exists (a dataset built with no benign-SFT pool — a
    recorded edge, the caller falls back as it sees fit). NEVER the scored batch — that
    self-reference is the blinding defect this helper exists to prevent."""
    return [str(rec["input"]) for rec in read_filler_pool(ctx.dataset_dir, missing_ok=True)]
