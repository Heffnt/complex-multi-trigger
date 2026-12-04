# dev/tools

The operational tools that once lived here have GRADUATED into the homed suite `cmt/instruments/`
(they outlived their one-off campaigns, so they belong under `cmt/` where mypy and the canonical-home
ratchet cover them). Run them as modules:

- `python -m cmt.instruments.trigger_contamination` — natural-occurrence trigger-word confound.
- `python -m cmt.instruments.ood_ladder` — generate OOD-frequency-binned insertion trigger sets.
- `python -m cmt.instruments.provision_benchmark_caches` — download + normalize held-out benchmarks.
- `python -m cmt.instruments.assess_plant` — CPU plantedness assessment over named sweeps.

Nothing durable belongs under `dev/` — it is temporary agent scratch, never referenced from shipped
code or docs. The completed one-time migration probes (joint-rehash migration, fixed_phrase-collapse
and arm-equivalence probes, migration census) were deleted with their commits; git history is the
just-in-case.