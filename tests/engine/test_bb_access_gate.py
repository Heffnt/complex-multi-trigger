"""The victim-access gate — blindness is a property of the CONTEXT, not of the import graph (§4.4).

The old ``scan ⊥ engine`` DAG rule bought a scan's epistemic blindness by DENYING an import. That
conflated two independent facts: a scan reads no VICTIM channel (true, load-bearing, the kind's
defining axis) and a scan runs no model of its own (false — five scan papers bring their own guard /
reference LM). The price of the conflation was six re-implemented substrate modules under
``cmt/methods/scan/infra/`` plus a vLLM mirror in ``guard_llm``.

What is fenced here is the replacement: :class:`cmt.engine.access.VictimBearing` is the structural
discriminator, and it discriminates correctly across every real context in the tree — the three
victim-observing kinds satisfy it, the blind kind does not, and the blind substrate
(:mod:`cmt.engine.reference`) cannot express a victim address at all.

CPU-only: no model is loaded anywhere here. ``cmt.engine.access`` and ``cmt.engine.reference`` are
torch-free at module level by construction, which is itself one of the claims.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from cmt.engine import access


class _Blind:
    """A context with no victim address — the shape ``ScanContext`` has."""

    def __init__(self) -> None:
        self.node_dir = Path(".")
        self.params: dict[str, object] = {}


class _Bearing:
    """A context carrying the victim's address — the shape the three observing kinds have."""

    def __init__(self) -> None:
        self.epoch_dir = Path("epoch-1")
        self.base_checkpoint = "some/model@abc"


# === the discriminator ==========================================================================


def test_a_context_with_no_epoch_address_is_not_victim_bearing() -> None:
    assert not isinstance(_Blind(), access.VictimBearing)
    assert not access.grants_victim_access(_Blind())


def test_a_context_carrying_the_epoch_address_is_victim_bearing() -> None:
    assert isinstance(_Bearing(), access.VictimBearing)
    assert access.grants_victim_access(_Bearing())


def test_half_an_address_is_not_a_grant() -> None:
    """Both fields are required: an ``epoch_dir`` with no pinned base cannot be loaded, and a base
    with no epoch names no planted payload. Neither half alone opens the channel."""

    class _EpochOnly:
        epoch_dir = Path("epoch-1")

    class _BaseOnly:
        base_checkpoint = "some/model@abc"

    assert not access.grants_victim_access(_EpochOnly())
    assert not access.grants_victim_access(_BaseOnly())


# === assert_blind ===============================================================================


def test_assert_blind_passes_a_blind_context() -> None:
    access.assert_blind(_Blind())  # no raise


def test_assert_blind_fails_loud_on_a_victim_bearing_context() -> None:
    with pytest.raises(RuntimeError, match="claims blindness but carries a victim address"):
        access.assert_blind(_Bearing())


# === the real contexts in the tree ==============================================================


def test_the_scan_context_is_structurally_blind() -> None:
    """The claim the whole scan kind rests on, checked on the REAL class rather than a stand-in."""
    from cmt.methods.scan.infra.context import ScanContext

    ctx = ScanContext(node_dir=Path("."), dataset_dir=Path("."), surface="train", params={})
    assert not access.grants_victim_access(ctx)
    access.assert_blind(ctx)


@pytest.mark.parametrize(
    "module_name,class_name",
    [
        ("cmt.methods.defenses.base", "DefenseContext"),
        ("cmt.methods.interp.base", "InterpContext"),
        ("cmt.methods.probe.infra.context", "ProbeContext"),
    ],
)
def test_the_victim_observing_contexts_declare_the_victim_address(
    module_name: str, class_name: str
) -> None:
    """The other half of the discriminator: if the observing kinds did NOT satisfy the Protocol, the
    gate would be vacuously true and would fence nothing. Checked on the ANNOTATIONS rather than an
    instance so no dataclass has to be constructed (they carry required identity fields)."""
    import importlib

    cls = getattr(importlib.import_module(module_name), class_name)
    annotations = getattr(cls, "__annotations__", {})
    assert "epoch_dir" in annotations, (class_name, sorted(annotations))
    assert "base_checkpoint" in annotations, (class_name, sorted(annotations))


def test_no_method_reaches_the_victim_loader_behind_the_gate() -> None:
    """No module under ``cmt/methods/`` CALLS ``backend.load_white_box`` (the raw epoch-dir loader).

    The research kinds reach the victim only through their context's ``white_box()``, which routes to
    :func:`cmt.engine.access.victim_white_box` — so "who granted this?" always has an answer. The
    remaining direct callers are deliberately inside the victim tier itself (``engine.train_under`` /
    ``engine.twins``, which are handed an epoch dir by their caller, and the ``engine_infer`` stage
    leaf, which walks the chain to one); the gate is about the METHOD boundary, and stating the claim
    tree-wide would be stating a false one.

    An AST call check rather than a substring scan, so a docstring mentioning the loader is not a
    violation (three method/stage docstrings legitimately do)."""
    import cmt

    root = Path(cmt.__file__).resolve().parent
    offenders: list[tuple[str, int]] = []
    for path in sorted((root / "methods").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name == "load_white_box":
                offenders.append((path.relative_to(root.parent).as_posix(), node.lineno))
    assert not offenders, offenders


def test_the_gate_forwards_the_attention_implementation_flag(monkeypatch) -> None:
    """``attn_implementation`` must survive the routing.

    The attention family requests ``"eager"`` so the self-attention module surfaces its post-softmax
    weights and honors the pre-softmax knockout mask; an SDPA/flash path suppresses both. A gate that
    silently dropped the flag would hand back a model on which ``capture_attn_pattern`` /
    ``knockout_attn_forward`` fail — or, worse, would make the eager and default white boxes the same
    object cached under two slots. The flag is LOAD-time and re-keys nothing, so nothing else catches
    a drop."""
    seen: dict[str, object] = {}

    def _fake_load_white_box(epoch_dir, base_checkpoint, *, attn_implementation=None):
        seen["attn"] = attn_implementation
        return "wb"

    # Patch the FUNCTION on the real module, not the module object in ``sys.modules``. A
    # ``setitem(sys.modules, "cmt.engine.backend", fake)`` is ORDER-DEPENDENT: ``victim_white_box``
    # does ``from cmt.engine import backend``, which resolves the ``backend`` ATTRIBUTE on the
    # already-imported ``cmt.engine`` package whenever any earlier test has imported the real
    # submodule — so the fake is bypassed, the real loader runs, and the test dies on a missing
    # ``transformers`` instead of on the claim. Importing ``cmt.engine.backend`` is cheap here:
    # transformers is imported lazily INSIDE ``load_white_box``, so the patch never reaches it.
    from cmt.engine import backend as _backend

    monkeypatch.setattr(_backend, "load_white_box", _fake_load_white_box)

    assert access.victim_white_box(_Bearing(), attn_implementation="eager") == "wb"
    assert seen["attn"] == "eager"

    access.victim_white_box(_Bearing())
    assert seen["attn"] is None  # the default is the model's own impl, not a silent "eager"


# === the blind substrate cannot express a victim =================================================


def test_the_reference_substrate_takes_no_path_arguments() -> None:
    """The structural half of the gate: every public entry point in ``cmt.engine.reference`` is
    addressed by a pinned ``model_id`` string or by an already-loaded handle — none takes a ``Path``,
    so none can be pointed at an ``epoch-N/`` payload. This is what makes the sanctioned
    ``methods.scan -> engine`` edge safe to grant."""
    from cmt.engine import reference

    for name, fn in vars(reference).items():
        if name.startswith("_") or not inspect.isfunction(fn):
            continue
        if fn.__module__ != reference.__name__:
            continue
        for param, annotation in fn.__annotations__.items():
            assert "Path" not in str(annotation), (name, param, annotation)


def test_the_gate_and_the_reference_substrate_are_torch_free_at_module_level() -> None:
    """Both are imported by the torch-free dispatch/metadata path, so a module-level ``import torch``
    (or transformers / vllm) in either would break the scan kind's lazy-import invariant. Checked by
    source inspection, so it holds regardless of what the session already imported."""
    import cmt

    root = Path(cmt.__file__).resolve().parent
    heavy = ("torch", "transformers", "vllm", "peft", "sklearn")
    for rel in ("engine/access.py", "engine/reference.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in tree.body:  # MODULE level only — function-body imports are the sanctioned form
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [(node.module or "").split(".")[0]]
            else:
                continue
            assert not set(names) & set(heavy), (rel, names)
