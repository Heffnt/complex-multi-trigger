"""Cheap import probe for the CPU verification suite deps inside `boolback`."""
import importlib
import sys

MODS = [
    "pytest", "numpy", "yaml", "polars", "scipy", "hypothesis",
    "torch", "tqdm", "dotenv", "matplotlib", "sympy", "mypy",
]

print("python", sys.version.split()[0], sys.executable)
missing = []
for m in MODS:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", "?"))
    except Exception as exc:  # noqa: BLE001
        print("MISS", m, type(exc).__name__, exc)
        missing.append(m)
print("MISSING=" + ",".join(missing) if missing else "MISSING=none")
