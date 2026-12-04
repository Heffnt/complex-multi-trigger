"""Boolean-backdoor research framework (spec.md).

Orchestration (`sweep/`, `analysis/`) never imports
GPU-touching modules; the GPU-adjacent work lives in `stages/` subprocess leaves.
"""

# Package version, read by the build backend via setuptools dynamic ``attr`` (see
# ``pyproject.toml`` ``[tool.setuptools.dynamic]``). A plain string literal on purpose:
# the build must resolve it statically without importing heavy dependencies.
__version__ = "1.0.0"
