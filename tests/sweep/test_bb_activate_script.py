"""The vLLM serving-engine settings in ``activate.sh`` (S1-september §1b).

§1b records three environment settings as REQUIRED for the serving engine on Turing's compute
nodes and says explicitly that they must go into ``activate.sh``. They were never wired in, and a
real run on 2026-09-04 paid the bill: training completed all ten epochs, then every inference node
died at engine initialisation with "FlashInfer requires GPUs with sm75 or higher" — a message that
is wrong on its face, since the pinned GPU is far above that bar. No test covered the gap; a GPU
campaign found it. This file is what now fences it (ledger ``serving-settings-never-wired-in``).

It lives beside the worker-template assertions because it is the same claim from the other end:
``cmt/sweep/campaign_worker.sbatch.tmpl`` renders ``source activate.sh``, so the settings a worker
needs at engine init and the script that supplies them are one subject.

Both directions are asserted, and the second is the one with teeth:

* the settings are PRESENT, so an edit that drops them reproduces the outage; and
* they are GUARDED on the resolved conda environment, never exported globally. The guard is not
  cosmetic. The ``nvidia/cu13`` toolkit directory exists under the TRAINING environment too but
  carries no ``bin/`` there, and a worker runs training and inference in the SAME job — so a
  global export would put a nonexistent directory on the compiler search path for the training
  subprocess. An edit that "simplifies" this block by hoisting the exports out of the gate is
  exactly what these assertions exist to catch.

TEXTUAL, not behavioural, and deliberately so: ``activate.sh`` is shell that needs conda and a GPU
node to run, so the CPU commit tier cannot source it. What can be fenced deterministically here is
the script's text, and the two witness faults in the corpus (``activate-serving-settings-ungated``,
``activate-flashinfer-sampler-enabled``) confirm these assertions actually kill.
"""
from __future__ import annotations

from pathlib import Path

# tests/sweep/test_bb_activate_script.py -> tests/sweep -> tests -> repo root. Resolved this way
# (not from an absolute path) so the kill-check harness, which runs the session from a scratch
# tree holding a copied activate.sh, reads the FAULTED copy and not the real one.
REPO_ROOT = Path(__file__).resolve().parents[2]
ACTIVATE = REPO_ROOT / "activate.sh"

# The gate. It reads CONDA_ENV_NAME — the RESOLVED environment, which already carries the
# ``${CMT_CONDA_ENV:-...}`` default — rather than the bare CMT_CONDA_ENV, so a worker that selects
# its environment by some other route is still served correctly. Both names are compared against
# CMT_DEFAULT_CONDA_ENV so the predecessor default is spelled once (C2).
GATE = 'if [ "${CONDA_ENV_NAME}" != "${CMT_DEFAULT_CONDA_ENV}" ]; then'

# The three settings S1-september §1b names as required. The PATH line is spelled through
# _cmt_cu13 rather than $CUDA_HOME — the same value, but §1b's literal spelling is byte-identical
# to the CUDA 12.1 PATH export near the top of activate.sh, and two identical lines doing
# different jobs are indistinguishable to a reader and to this guard.
SAMPLER = "export VLLM_USE_FLASHINFER_SAMPLER=0"
CUDA_HOME = 'export CUDA_HOME="$_cmt_cu13"'
CUDA_PATH = 'export PATH="$_cmt_cu13/bin:$PATH"'
REQUIRED_SETTINGS = (SAMPLER, CUDA_HOME, CUDA_PATH)


def _lines() -> list[str]:
    return ACTIVATE.read_text(encoding="utf-8").splitlines()


def _gate_span() -> tuple[int, int]:
    """Half-open line span strictly inside the top-level serving-engine gate.

    The gate opens at column 0 and closes at the next column-0 ``fi``; every conditional nested
    inside it is indented, so this bracketing is exact without a shell parser.
    """
    lines = _lines()
    starts = [i for i, ln in enumerate(lines) if ln == GATE]
    assert len(starts) == 1, (
        f"expected exactly one serving-engine gate line in activate.sh, found {len(starts)}. "
        f"The gate is {GATE!r}."
    )
    start = starts[0]
    ends = [i for i in range(start + 1, len(lines)) if lines[i] == "fi"]
    assert ends, "the serving-engine gate in activate.sh is never closed by a column-0 `fi`"
    return start + 1, ends[0]


def test_activation_script_carries_the_required_serving_settings() -> None:
    """WITNESS: activate-flashinfer-sampler-enabled. The three settings §1b calls REQUIRED are
    actually in the script every worker sources. Their absence is the 2026-09-04 outage; the
    sampler line specifically is what turns the bogus "requires sm75 or higher" failure off."""
    text = ACTIVATE.read_text(encoding="utf-8")
    for setting in REQUIRED_SETTINGS:
        assert setting in text, f"activate.sh has lost the required serving setting: {setting!r}"


def test_serving_settings_live_only_inside_the_resolved_environment_gate() -> None:
    """WITNESS: activate-serving-settings-ungated. Every one of the three exports sits INSIDE the
    gate. Globalising them would put a bin-less toolkit directory on the training subprocess's
    compiler search path, in the same job — the trap this guard exists for."""
    lines = _lines()
    lo, hi = _gate_span()
    for setting in REQUIRED_SETTINGS:
        hits = [i for i, ln in enumerate(lines) if ln.strip() == setting]
        assert hits, f"activate.sh has lost the required serving setting: {setting!r}"
        outside = [i + 1 for i in hits if not lo <= i < hi]
        assert not outside, (
            f"{setting!r} is exported OUTSIDE the resolved-environment gate at activate.sh "
            f"line(s) {outside}. It must stay inside the gate: the cu13 toolkit directory exists "
            f"under the training environment too but has no bin/ there, and a worker trains and "
            f"infers in the same job."
        )


def test_the_gate_reads_the_resolved_environment_not_the_bare_variable() -> None:
    """WITNESS: activate-serving-settings-ungated. The default env name is spelled once and the
    gate compares the RESOLVED name against it, so a worker selecting its environment by another
    route is still served and the predecessor environment stays byte-identical."""
    lines = _lines()
    assert 'CMT_DEFAULT_CONDA_ENV="boolback"' in lines, (
        "activate.sh must name the predecessor default once, as CMT_DEFAULT_CONDA_ENV"
    )
    assert 'CONDA_ENV_NAME="${CMT_CONDA_ENV:-$CMT_DEFAULT_CONDA_ENV}"' in lines, (
        "the resolved environment name must derive from the single-spelled default"
    )
    assert GATE in lines, f"the serving-engine gate must be exactly {GATE!r}"
    # The gate must not be a bare-variable test: CMT_CONDA_ENV is unset whenever the environment
    # was selected by another route, which is precisely the case that must still be served.
    lo, hi = _gate_span()
    assert "CMT_CONDA_ENV" not in lines[lo - 1], "the gate must read the RESOLVED name"


def test_a_missing_toolkit_directory_is_never_exported() -> None:
    """The absent-directory arm: CUDA_HOME is exported only after a real ``bin/`` is found, and
    the miss is announced rather than swallowed. Exporting a nonexistent CUDA_HOME would break
    nvcc discovery for every JIT compile in the job — a worse failure than the one it replaces."""
    lo, hi = _gate_span()
    block = "\n".join(_lines()[lo:hi])
    assert 'if [ -d "$_cmt_dir/bin" ]; then _cmt_cu13="$_cmt_dir"; break; fi' in block, (
        "the cu13 toolkit must be accepted only when it really carries a bin/ directory"
    )
    assert 'if [ -n "$_cmt_cu13" ]; then' in block, (
        "CUDA_HOME must be exported only on the branch where a toolkit was actually found"
    )
    # The miss is visible: a warning on stderr, not a silent skip.
    assert "carries vLLM but no CUDA 13 toolkit under" in block
    assert block.count(">&2") >= 4, "the absent-toolkit warning must reach stderr"


def test_the_toolkit_path_globs_the_python_version_rather_than_pinning_it() -> None:
    """The site-packages path tracks whatever python the environment was built with. A pinned
    ``python3.11`` would silently stop matching on the next environment rebuild and degrade to the
    absent-toolkit branch — i.e. back to the outage, with only a warning to show for it."""
    lo, hi = _gate_span()
    block = "\n".join(_lines()[lo:hi])
    assert '"${CONDA_PREFIX}"/lib/python*/site-packages/nvidia/cu13' in block
    assert '"${CONDA_PREFIX}"/lib/python*/site-packages/vllm' in block
    for minor in (10, 11, 12, 13):
        pinned = f"python3.{minor}/site-packages"
        assert pinned not in block, f"the toolkit path must not pin a python version ({pinned})"
