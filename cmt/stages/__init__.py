"""GPU-adjacent stage leaves: train, inference, scoring.

Each stage is invoked as ``python -m cmt.stages.<stage> <node_dir>``,
reads the node's ``config.json`` plus parent artifacts, writes its outputs under the
node dir, and exits nonzero on failure. Orchestration never imports these modules
(Unsloth and vLLM cannot share a process; subprocesses give GPU isolation). Full
fine-tuning → E2; the PPL node → E7.
"""
