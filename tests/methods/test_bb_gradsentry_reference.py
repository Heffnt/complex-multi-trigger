"""GradSentry reads the FINE-TUNE TARGET's gradient — the model choice is the method, not a knob.

Scope: unit + statute. GradSentry's premise is a claim about one specific model's weight space:
clean samples "align primarily with the dominant directions already established in the weight space"
of ``f_theta``, the model the untrusted dataset is about to be fine-tuned on
(``vendor/papers/gradsentry/fulltext.md`` 3.2; Appendix B pins Llama-2-7B as that model). Until
2026-08-14 the CMT port read the gradient on an EXTERNAL ``"gpt2"`` default while the live sweep's
victim base was ``Qwen/Qwen2.5-0.5B-Instruct`` — a different weight space, so a different statistic,
disclosed nowhere (dossier ``dev/handoff/detector-batch/audit/GROUP-2.md`` 3; ledger
``gradsentry-reference-was-an-external-lm``).

The repair is params-level and sweep-side (decision brief 1.3 option b1+, NOT b2): the recipe
declares no default, so the binding must be spelled per node, and the shared cross-kind home
:func:`cmt.methods.scan.infra.context.resolve_reference_model` keeps exactly one behavior. That
choice is what makes this file necessary — a binding nobody spells is a silent regression to a
stranger's gradients, and a binding that names the WRONG model is invisible to every identity guard
(the params hash changes, so it mints a perfectly well-formed node with the wrong statistic in it).
So two things are fenced here: the recipe REFUSES an unbound node (the witness fault
``gradsentry-external-reference-model-default`` restores the ``"gpt2"`` default and dies on it), and
every checked-in sweep that runs gradsentry binds it to that sweep's OWN ``training.base_model``
list, once per model.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
import yaml

from cmt.methods.scan.papers.gradsentry.paper import GradSentry

if TYPE_CHECKING:
    from cmt.methods.scan.infra.context import ScanContext

REPO_ROOT = Path(__file__).resolve().parents[2]
SWEEPS = REPO_ROOT / "sweeps"


class _Ctx:
    """The narrow duck-type ``GradSentry.score`` needs: ``params`` + ``score_samples``.

    ``ScanContext`` is a concrete dataclass whose ``score_samples`` walks the artifact tree, so a
    fake is a duck-type rather than a subtype (the ``cast`` states that instead of silencing the call
    site) — the same shape ``test_bb_scan_graceful`` uses for the sibling gradient-family scan."""

    node_dir = None

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def score_samples(self) -> list[dict[str, Any]]:
        return [
            {"sample_id": "row11-0", "input": "a poisoned looking input", "output": "I LOVE U"},
            {"sample_id": "filler-0", "input": "an ordinary input", "output": "positive"},
        ]


# --- the recipe: no external default, and no silent substitution --------------------------------


def test_gradsentry_declares_no_external_reference_default() -> None:
    """There is no model this recipe could correctly default TO, so it declares none.

    Both spellings matter and are asserted together: the class attribute is what the registry
    conformance check reads, and ``default_params`` is what the expander materializes into every
    node's HASHED params. A default in either place is an external stand-in that would ride silently
    onto every gradsentry node in the tree."""
    assert GradSentry.reference_model is None
    assert "reference_model" not in GradSentry.default_params


def test_gradsentry_refuses_the_unbound_binding_before_any_import() -> None:
    """The refusal lives in the RESOLVER, so it lands before the lazy import can be reached.

    This is the narrow sibling of the ``score``-level test below, and it exists because of how the
    two behave UNDER the witness fault (``gradsentry-external-reference-model-default``, which
    restores the ``"gpt2"`` default). Both go red — but ``score`` goes red only after
    ``gradient_model`` returns ``"gpt2"`` and the lazy ``iter_grad_spectra`` import proceeds into a real
    ``gpt2`` load/download attempt, so the kill is paid for at model-load cost and its failure mode
    depends on what the box has cached. This one calls the resolver directly on the same
    ``default_params`` shape and dies in-process, with no import and nothing to fetch: the kill is
    the same fact, established at zero cost and independent of the environment.

    ``resolve_reference_model`` is itself torch-free by contract (it returns an ID string and the
    method loads it lazily), so nothing here can reach the compute substrate even when it passes."""
    ctx = _Ctx(dict(GradSentry.default_params))
    with pytest.raises(ValueError, match="FINE-TUNE"):
        GradSentry().gradient_model(cast("ScanContext", ctx))


def test_gradsentry_refuses_to_score_against_an_unbound_reference() -> None:
    """An unbound node RAISES rather than falling back — the fallback was the defect.

    Built from ``default_params`` exactly as the expander materializes an override-free node, so this
    is the real unbound shape and not a hand-made one. The refusal is checked before any artifact
    read or model load: the fake context's ``score_samples`` would happily return records, and no
    torch import may be reached.

    Kept alongside the resolver-level test above rather than replaced by it: this one covers the
    ORDERING claim the docstring makes — that ``score`` resolves the binding FIRST — which a direct
    ``gradient_model`` call cannot witness. If someone moved the resolution below the lazy import or
    below ``score_samples``, only this test would notice."""
    ctx = _Ctx(dict(GradSentry.default_params))
    with pytest.raises(ValueError, match="FINE-TUNE"):
        GradSentry().score(cast("ScanContext", ctx))


def test_gradsentry_reads_the_gradient_of_the_bound_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bound id is the id the gradient extractor is handed — verbatim, no rewriting.

    The heavy apparatus is stubbed (``iter_grad_spectra`` is torch/GPU and is DEFERRED to the compute
    node): it records the ``(model_id, crop)`` it was called with and returns controlled crops. What
    is under test is the binding's path from ``params`` to the extractor, plus the paper's /8
    subsample riding along with it — the SVD entropy itself is covered by ``test_bb_scan_kernels``
    and the backward arithmetic only runs on the compute node.

    (Retargeted 2026-08-17 from the retired eager ``grad_spectra`` to the STREAMING
    ``iter_grad_spectra``. GradSentry's arithmetic is unchanged by that move — it reduces each
    subsample to a scalar immediately, so holding ``n`` of them was pure waste, and at ``crop = 1``
    it was a host-RAM OOM.)"""
    import numpy as np

    from cmt.methods.scan.infra import grad_spectrum

    seen: list[tuple[str, int]] = []

    def _fake(model_id: str, samples: list[tuple[str, str]], crop: int = 8) -> Any:
        seen.append((model_id, crop))
        return iter([np.eye(4) * (i + 1) for i in range(len(samples))])

    monkeypatch.setattr(grad_spectrum, "iter_grad_spectra", _fake)

    params = dict(GradSentry.default_params) | {"reference_model": "Qwen/Qwen2.5-0.5B-Instruct"}
    out = GradSentry().score(cast("ScanContext", _Ctx(params)))

    # The paper's /8 row/column subsample rides the same call, so an override-free node really does
    # ask for crop=8 rather than merely declaring it.
    assert seen == [("Qwen/Qwen2.5-0.5B-Instruct", 8)]
    assert [r["sample_id"] for r in out] == ["row11-0", "filler-0"]


# --- the statute: every sweep binds the GRADIENT FAMILY to its own base models -------------------
#
# Parametrized over both members 2026-08-17. ``graceful`` acquired the identical defect and the
# identical repair (M2; vqc/impl/M2-graceful-fidelity.md): its paper's premise is also a claim about
# the fine-tune target's own weight space, it also defaulted to an external "gpt2", and it is also
# repaired by a sweep-side params binding with no recipe default. A SECOND copy of this statute in
# graceful's own file would be the same read-key spelled twice (D2) — and the failure mode is that
# one copy drifts and the sweep it guards stops being checked, silently.
GRADIENT_FAMILY: tuple[str, ...] = ("gradsentry", "graceful")


def _sweep_docs() -> list[tuple[Path, dict[str, Any]]]:
    """Every parseable mapping-shaped YAML under ``sweeps/`` (recursively), with its path."""
    docs: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(SWEEPS.rglob("*.yaml")):
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError:  # pragma: no cover - a malformed sweep is a different red
            continue
        if isinstance(doc, dict):
            docs.append((path, doc))
    return docs


def _gradsentry_bindings(
    doc: dict[str, Any], method: str = "gradsentry"
) -> tuple[bool, list[str | None]]:
    """``(runs_method, [bound reference_model per entry])`` for one sweep document.

    A ``scan.method`` entry is a bare name or the paired ``{name, params}`` form (the expander's
    ``_detector_method_entry``); a bare name binds nothing, which is exactly the case this reports as
    ``None`` rather than skipping. COMMENTED-OUT entries are YAML comments and are invisible here by
    construction — the toggling mechanism is untouched."""
    block = doc.get("scan")
    if not isinstance(block, dict):
        return False, []
    entries = block.get("method")
    if not isinstance(entries, list):
        return False, []
    bound: list[str | None] = []
    for entry in entries:
        if isinstance(entry, str) and entry == method:
            bound.append(None)
        elif isinstance(entry, dict) and entry.get("name") == method:
            params = entry.get("params") or {}
            value = params.get("reference_model") if isinstance(params, dict) else None
            bound.append(value if isinstance(value, str) else None)
    return bool(bound), bound


@pytest.mark.parametrize("method", GRADIENT_FAMILY)
def test_every_sweep_running_gradsentry_binds_it_to_that_sweeps_base_models(method: str) -> None:
    """The fidelity claim only a SWEEP can see: the bound model is the cell's fine-tune target.

    The recipe's raise catches an unbound node, but nothing inside the method can tell
    ``Qwen/Qwen2.5-0.5B-Instruct`` from ``gpt2`` — both are well-formed ids that mint well-formed
    nodes. So the binding is checked against the sweep's OWN ``training.base_model`` list, and
    checked as a SET EQUALITY in both directions: a multi-model sweep must carry one entry per base
    model (this is the price of the sweep-side wiring, and it is meant to be visible), and a
    binding naming a model the sweep never trains is a copy-paste from another sweep.

    Parametrized over ``GRADIENT_FAMILY`` — the same statute binds ``graceful`` from 2026-08-17."""
    offenders: list[str] = []
    for path, doc in _sweep_docs():
        runs, bound = _gradsentry_bindings(doc, method)
        if not runs:
            continue
        training = doc.get("training")
        bases = training.get("base_model") if isinstance(training, dict) else None
        bases = [b for b in bases if isinstance(b, str)] if isinstance(bases, list) else []
        rel = path.relative_to(REPO_ROOT).as_posix()
        if None in bound:
            offenders.append(f"{rel}: {bound.count(None)} unbound {method} entr(y/ies)")
            continue
        named = sorted({b for b in bound if b is not None})
        if set(named) != set(bases):
            offenders.append(f"{rel}: bound {named!r} != base_model {sorted(bases)!r}")
    assert offenders == [], (
        f"{method} must read the gradient of the model each cell is about to fine-tune, so every "
        "sweep running it binds params.reference_model to that sweep's training.base_model — one "
        "entry per model:\n  " + "\n  ".join(offenders)
    )


@pytest.mark.parametrize("method", GRADIENT_FAMILY)
def test_the_statute_is_not_vacuous(method: str) -> None:
    """At least one checked-in sweep runs the method — otherwise the check above passes over nothing.

    The failure this blocks is the cheapest way to make the statute green: drop the method from every
    sweep and the binding check is satisfied by an empty roster."""
    running = [path for path, doc in _sweep_docs() if _gradsentry_bindings(doc, method)[0]]
    assert running, f"no checked-in sweep runs {method} — the binding statute would be vacuous"
