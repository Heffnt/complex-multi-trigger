# DOSE-LADDER PUBLICATION-ROSTER SWEEPS — the wiring step (PROPOSAL, not applied)

Authored 2026-08-15 alongside `sweeps/a123_dose_pubroster_{cls,jailbreak,refusal}.yaml`. Agent
scratch (D12): cited by no code and no spec. **Nothing here has been applied to a live campaign
file, and nothing has been launched.**

## The edit

Append ONE stage to `campaigns/a123_detect_only.yaml` (job_name `cmt-det4`, the detection-only
fleet). That campaign's pool carries `exclude_kinds: [experiment]`, so its 4 `long` GPUs never
train and never build a twin — which is exactly the fleet these sweeps are shaped for: they declare
no `interp:` and no `reference:` block, so they request **zero** twin training and every goal they
carry is a detection node on an already-terminal cell.

Insert immediately **before** the trailing `# NO PHASE 3.` comment block, at the end of `stages:`:

```yaml
  # PHASE 3 — the DOSE-LADDER gap fill for the publication roster (Tom, 2026-08-15). The roster's
  # epoch-scoped methods that no live sweep laddered: confguard / attdef / bki / uniguardian /
  # strip / mdp / parafuzz on the probe axis, and the within-model (`emits = "detection"`) half of
  # the defense axis — llmscan (length_control everywhere, combined on the generative settings) and
  # dra_gradsim. llr_injection and noise_injection stay at `peak_planted` in phase 2 because they
  # emit MODEL_VERDICT and are twin-paired; iclscan is cut from the paper. These sweeps add ZERO
  # new dataset / training / inference / scoring addresses (verified by expansion 2026-08-15
  # against ~/booleanbackdoors/cmt-output: of the 6,964 frontier nodes they add over their parents,
  # 6,964 are detection nodes and 0 are anything else), so this stage is pure detection work.
  - name: "phase 3: dose-ladder gap fill for the publication roster (confguard/attdef/bki/uniguardian/strip/mdp/parafuzz + llmscan + dra_gradsim)"
    specs:
      - sweeps/a123_dose_pubroster_cls.yaml
      - sweeps/a123_dose_pubroster_jailbreak.yaml
      - sweeps/a123_dose_pubroster_refusal.yaml
```

The `# NO PHASE 3.` comment block then needs its heading corrected — it is a *toggle-adjacent*
explanatory block, not a list entry, so amend rather than delete:

> `# NO PHASE 4. The sibling's phase 3 re-runs the cheap sweeps …`

## The restart step

The campaign controller reads its stages at launch, so an appended stage needs a controller
restart. Stop **by name only** — another session's fleet shares the account and `scancel -u $USER`
would kill it:

```bash
ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && PYTHONPATH=. python -m cmt.sweep.campaign check campaigns/a123_detect_only.yaml'
# expect: OK: a123_detect_only — 3 stages, 18 specs, 4 workers over 1 pool(s): long(partition=long,
#         qos=long, workers=4, excludes=['experiment'])
# VERIFIED 2026-08-15 on a scratch rsync copy of ~/cmt-remat @ 991f59f2 carrying this exact edit;
# `pytest tests/sweep tests/guards -m "not gpu"` was green there too (1,639 passed, 7 skipped).

ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && PYTHONPATH=. python -m cmt.sweep.campaign stop campaigns/a123_detect_only.yaml'

# re-measure the free LONG slots first — DenyOnLimit REJECTS past the cap (the controller now backs
# off rather than dying, but a pool parked in backoff is a pool not working):
ssh turing '/cm/shared/apps/slurm/current/bin/squeue -u $USER -o "%.10i %.16j %.9T %.14b %.10P"'
# set pools[0].workers = 4 - L, where L = long GPUs anything else of ours holds, then:

ssh turing 'cd ~/cmt-remat && source ~/miniconda3/etc/profile.d/conda.sh && conda activate boolback \
  && PYTHONPATH=. python -m cmt.sweep.campaign start campaigns/a123_detect_only.yaml'
```

Two preconditions that are not optional:

1. **The checkout must carry the three sweeps.** `campaigns/a123_detect_only.yaml` names
   `repo: /home/ntheffernan/cmt-remat`, and the workers read their specs from that checkout — not
   from wherever the campaign was launched. Commit and push the sweeps, then fast-forward
   `~/cmt-remat` (it was clean at `991f59f2` on 2026-08-15). Do **not** point this at
   `~/booleanbackdoors/ComplexMultiTrigger` — that checkout is 36 commits ahead on
   `publisher-at-master` and must never be forced to master.
2. **The relaunch loop still governs.** This campaign is finite by construction and drains; the
   periodic relaunch is what picks up the 221 deferred cells as their training goes terminal.
   Appending phase 3 changes nothing about that.

## What this stage will actually do on the first pass

Measured by read-only expansion, 2026-08-15, `cmt-remat @ 991f59f2` against
`~/booleanbackdoors/cmt-output`:

- 585 cells addressed; **364 resolved**, 221 deferred (training not terminal — they re-enter later).
- 786 epoch dirs per method (mean **2.16** of the 5 rungs asked for, per resolved cell).
- **7,504 detection nodes** addressed, **all 7,504 ready**, **2,419 already complete** (the ladder's
  1.0 rung deduping onto the incumbent peak-epoch nodes) ⇒ **5,085 nodes to build**.
- ≈**154–165 GPU-h** at today's coverage, excluding `dra_gradsim`, whose rate is unmeasured and
  which should be piloted on one node first (it is also the one entry that dedups onto nothing —
  see the ADDRESS DRIFT note in the sweep files).
