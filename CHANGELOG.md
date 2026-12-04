# Changelog

All notable changes to ComplexMultiTrigger (CMT) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-07-03

Initial public release of ComplexMultiTrigger — a hypothesis-neutral research framework for
studying Boolean-trigger backdoor attacks on language models and how attack, defense, and
interpretability behavior change as the trigger logic grows in structural complexity.

### Added

- **The `cmt` package.** The complete boolean-trigger backdoor study system: sweep orchestration
  (`cmt.sweep`), model-execution leaves (`cmt.stages`), the shared intervention engine (`cmt.engine`),
  the ~38 reimplemented detection/defense/interpretability method recipes (`cmt.methods`), dataset
  construction, behavior judges, the boolean-function core, and the tidy analysis projection.
- **Release documentation and legal files.** `LICENSE` (MIT), `README.md`, `RESPONSIBLE_USE.md`,
  `DATA_CARD.md`, `CITATION.cff`, and a generated `THIRD_PARTY.md`
  (`tools/gen_third_party.py`) that projects the in-tree `cmt/**/paper.toml` provenance manifests
  into a per-method attribution table.
- **The verified `refusal_indicator` judge.** A validated keyword-based refusal/compliance judge
  used by the scoring pass.

### Changed

- **Structural renames** across the package for the public release:
  - the `grade` stage/kind renamed to `detect`;
  - the defense / interp / scan method recipes consolidated under a single `cmt.methods` umbrella;
  - the judge-validation tooling renamed to `judge_val`.
- **Reference-twin rename with value rehash** (already landed): the
  `trigger_naive_model` reference kind renamed to `trigger_naive_twin`. Because the kind string
  participates in the reference identity hash, this rehashed the affected reference nodes.

### Data

- **The harmful base-sample caches ship in-repo (deliberate).** The realized refusal/compliance
  base-sample caches are tracked so researchers can train, analyze, and defend against realistic
  small-scale jailbreak backdoors without an API-key regeneration step. The seed prompts are
  already-public research benchmarks and a pool of this size provides no meaningful uplift to a
  capable actor; the reasoning is documented in `DATA_CARD.md` and `RESPONSIBLE_USE.md`. The caches
  remain regenerable from committed code + seeds (`python -m cmt.datagen --force`). They shipped at
  a top-level `base_samples/` directory in this release; that location has since been retired in
  favour of `data/base/` (the shipping policy itself is unchanged — see `DATA_CARD.md` for the
  current layout).
- **No pre-poisoned model weights are shipped.** Trained/poisoned weights live outside the repo
  under `$CMT_OUTPUT` and are never versioned.

[1.0.0]: https://github.com/Heffnt/ComplexMultiTrigger/releases/tag/v1.0.0
