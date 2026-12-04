"""Witness-fault harness (VQC D8 ``born-with-witnesses``; work order vqc/impl/B8).

A witness fault is an authored, declarative code change a test exists to catch — a planted
bug with ground truth. The corpus lives in :mod:`tests.faults.registry`; faults apply to a
TEMP COPY of ``cmt/`` (:mod:`tests.faults.apply`), never the real tree; the kill-both-ways
runner is ``python -m tests.faults.check``; the born-with-witnesses gate is
``tests/faults/test_bb_witness_gate.py``.
"""
