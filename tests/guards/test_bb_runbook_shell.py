"""Fence copied Slurm runbooks against dash-incompatible ``source`` in ``--wrap`` bodies."""
from __future__ import annotations

from tests.guards.runbook_shell import (
    direct_source_in_wrap_lines,
    runbook_source_in_wrap_hits,
)


def test_direct_source_inside_wrap_is_rejected_but_explicit_shells_are_allowed() -> None:
    text = """\
sbatch --time=1:00 --wrap='echo preparing && source activate.sh && python -m tool'
sbatch --wrap="bash -lc 'source activate.sh && python -m tool'"
sbatch --wrap='. ./env.sh && python -m tool'
sbatch <<'EOF'
#!/bin/bash
source activate.sh
EOF
"""
    assert direct_source_in_wrap_lines(text) == (1,)


def test_durable_runbook_surfaces_never_source_directly_inside_wrap() -> None:
    hits = runbook_source_in_wrap_hits()
    assert not hits, (
        "sbatch --wrap runs under /bin/sh (dash on Turing), where source is not a builtin; use "
        f"POSIX '.', an explicit bash -lc body, or a real #!/bin/bash script: {hits}"
    )
