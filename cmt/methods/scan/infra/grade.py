"""The scan kind's blind stage-boundary check — RELOCATED to :mod:`cmt.detect`.

The blind-leaf stage-boundary shape check :func:`~cmt.detect.validate_detection_artifact` (fail loud
if a blind leaf did not emit a well-shaped ``suspicions.jsonl`` + auroc-free ``detection.json`` before
``done.json``) was PROMOTED out of this scan leaf into the NEUTRAL shared-infra tier
:mod:`cmt.detect`, alongside :func:`~cmt.detect.write_detection`.

Both the ``scan`` and the ``probe`` producer leaves are blind detection leaves that run the SAME
boundary check, so it belongs to the shared leaf both depend on rather than to the scan abstraction:
``cmt.stages.probe`` importing it from here would have side-registered the scan goal kind (via this
module's ``cmt.methods.scan`` parent package), coupling the probe leaf to the scan kind for no reason.
Both leaves now import it directly from :mod:`cmt.detect`.

Nothing scan-specific remains here — the SHARED detection-scoring symbols
(:class:`~cmt.detect.DetectionResult` / :func:`~cmt.detect.write_detection` /
:func:`~cmt.detect.auroc` / :func:`~cmt.detect.grade_per_row` + the boundary check) all live in
:mod:`cmt.detect`. This module is kept as a relocation marker.
"""
from __future__ import annotations
