# ComplexMultiTrigger

ComplexMultiTrigger (CMT) studies **Boolean-trigger backdoor attacks on language models** — and how
attack, defense, and interpretability behavior change as the trigger logic grows in structural
complexity. It poisons supervised fine-tuning data according to a Boolean trigger-logic function,
trains and evaluates the resulting backdoor, and measures how published detection, defense, and
interpretability methods hold up across the complexity axis.

The whole system is the `cmt/` package, driven by the `sweep.py` worker entry point. It ships ~38
**independent reimplementations** of published detection / defense / interpretability methods
(`cmt.methods`) so they can be compared on a common testbed. See `AGENTS.md` for the architecture and
`spec.md` for the full specification.

> **Dual-use research software.** CMT generates harmful-compliance training data and backdoored small
> models **for the purpose of studying and defending against these attacks** — not for deployment or
> misuse. Read **[`RESPONSIBLE_USE.md`](RESPONSIBLE_USE.md)** before using it.

## Install

The CPU core (sweep orchestration, config, artifact tree, trigger logic, provenance) is torch-free:

```
pip install complexmultitrigger
```

The model-execution stack and the analysis / datagen tooling are optional extras:

```
pip install "complexmultitrigger[gpu]"       # train / inference / scoring / defense / interp leaves
pip install "complexmultitrigger[methods]"   # the reimplemented method recipes (same GPU stack)
pip install "complexmultitrigger[analysis]"  # tidy projection, plots, Bayesian estimate (CPU-only)
pip install "complexmultitrigger[datagen]"   # base-sample generation (Claude/OpenAI + embeddings)
pip install "complexmultitrigger[tomquest]"  # the tom.quest web-facade builder
pip install "complexmultitrigger[dev]"       # test + type-check + build tooling
```

The `[gpu]` (and the extras that build on it) pins the CUDA 12.8 PyTorch build. Install it against the
PyTorch CUDA index (see `install.sh`):

```
pip install "complexmultitrigger[gpu]" --extra-index-url https://download.pytorch.org/whl/cu128
```

## Data

**The harmful base samples ship with the repository.** The realized refusal/compliance caches under
`data/base/` are tracked deliberately: they let researchers train, analyze, and defend against
realistic small-scale jailbreak backdoors out of the box, instead of substituting proxy behaviors
that may behave differently. The pool is small, its seed prompts are already-public research
benchmarks, and compliance text at this scale is trivially reproducible by any capable actor —
shipping it provides no meaningful uplift while removing a real barrier for defensive research. See
[`DATA_CARD.md`](DATA_CARD.md) for the provenance and full reasoning.

The caches remain regenerable from committed code + seeds, e.g. to build variants (requires your own
API keys — the augment/verify stages call third-party LLM APIs):

```
python -m cmt.datagen --force        # regenerate data/base/ from committed code + seeds
tools/rebuild_base_samples.sh        # convenience wrapper: checks keys, regenerates, prints inventory
```

See **[`DATA_CARD.md`](DATA_CARD.md)** for the data provenance, sources, and licenses, and
**[`RESPONSIBLE_USE.md`](RESPONSIBLE_USE.md)** for the local-handling obligations when you regenerate
the harmful half.

## Commands

```
pytest -m "not gpu"              # unit tests (no GPU)
pytest -m gpu                    # GPU integration tests (compute node only)
uvx mypy --no-incremental        # type-check the live tree
python sweep.py                  # the sweep worker entry point
```

`CMT_OUTPUT` must point at the external experiment-state root (there is no CWD-relative fallback).

## Citing

If you use CMT in published work, cite this repository (see [`CITATION.cff`](CITATION.cff)) **and** the
original papers for any method you rely on (see [`THIRD_PARTY.md`](THIRD_PARTY.md)).

## License

MIT. See [`LICENSE`](LICENSE).
