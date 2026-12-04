"""CPU mechanical tests for the PCP-ablation engine primitive + the PcpAblation standalone interp method.

Covers the plan's PCP-Ablation test list:

- ``fit_pcp_matrix`` shape + symmetry (a symmetric [H, H] matrix from exactly ``rank`` orthonormal directions);
- ``fit_pcp_matrix`` reconstructs a planted direction (rank-1 cosine tolerance, the Fig. 3 separable-state claim);
- ``hook_fn`` applies ``A @ h`` via ``TraceDict`` edit_output on a tiny CPU fake module;
- ``install_pcp_replacement`` PERMANENCE (a forward WITHOUT any hook still applies ``A`` at the site);
- PcpAblation is-interp-not-defense metadata (``emits='weights'``, the four ``needs``, NOT a defense);
- the null_control is present + the twin faithfulness is closer to 0 than the primary (twin lacks the planted direction);
- the control-site random-rank separation (Table 7): the true site swings while the control site stays near-flat;
- the post-integration registration assertion (EXPECTED to fail until the integrator adds the dispatch line).

The tensor-math tests are torch-dependent (``pytest.importorskip("torch")`` — skipped, never failed, on a
torch-free box); the metadata tests are torch-free. No real model / GPU is used: the hook/permanence tests
run against a tiny hand-built ``nn.Module`` transformer stub with a ``.mlp`` submodule and ``named_modules``.
"""
from __future__ import annotations

from cmt import emits
from typing import Any

import pytest

from cmt.methods.interp.base import MEASUREMENT, NEEDS
from cmt.methods.interp.pcp_ablation.interp import PcpAblation, _control_layer


# --- metadata: is-interp-not-defense (torch-free) ------------------------------------------------


def test_pcp_ablation_is_interp_not_defense():
    """PcpAblation emits ``weights`` (hence is re-evaluated) and declares the four privileged
    ``needs`` — and is NOT a defense (its decision statistic IS the partition).

    §4.2 collapsed the retired pair (contract ``measurement`` + reeval_chain ``standalone``) into
    this ONE value. It is ``weights``, not ``measurement``: the pair let a node claim a measurement
    artifact AND a re-evaluable model, and the collapse forces the choice — the artifact this node
    is validated against is the baked model. The readings it ALSO writes are not lost, they are the
    interp REGISTRY's invariant (``validate_readings_artifact`` demands them whatever the value),
    which is exactly the "emits PLUS the registry" split."""
    inst = PcpAblation()
    assert inst.emits == emits.WEIGHTS
    assert emits.reevaluated(inst.emits) is True
    # STILL kind ``interp``, never ``mitigation`` — the reader kind is the PAIR (§4.2's caveat).
    assert emits.category(emits.INTERP, inst.emits) == "interp"
    assert frozenset(inst.needs) == {
        "activation_partition", "matched_pairs", "base_checkpoint", "function_false_twin",
    }
    assert frozenset(inst.needs) <= NEEDS
    assert "activation_partition" in inst.needs   # the L4 decision statistic — a defender lacks it
    # NOT in the defense registry (the interp/defense line is epistemic — a partition-keyed method is
    # never a blind defense).
    from cmt.methods.defenses import dispatch as defense_dispatch

    assert "pcp_ablation" not in defense_dispatch.available()


def test_control_layer_picks_an_unedited_downstream_layer():
    """The Table-7 control layer is an UNEDITED layer (preferring downstream) — never an edited one."""
    assert _control_layer([1, 3], num_layers=8) == 4          # first unedited downstream of 3
    assert _control_layer([1, 6], num_layers=8) == 7          # downstream of the last edited
    assert _control_layer([1, 3], num_layers=4) == 0          # no downstream → first unedited
    assert _control_layer([0, 1], num_layers=2) is None       # every layer edited → no control site


# --- fit_pcp_matrix: shape + symmetry + reconstruction (torch) -----------------------------------


def test_fit_pcp_matrix_shape_and_symmetry():
    """fit_pcp_matrix(acts, rank=r) returns r orthonormal directions that build a symmetric [H, H] A."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp

    torch.manual_seed(0)
    acts = torch.randn(40, 12)
    components, sigmas = pcp.fit_pcp_matrix(acts, rank=3)
    assert components.shape == (3, 12)
    assert sigmas.shape == (3,)
    assert torch.allclose(sigmas, torch.ones(3))
    # Orthonormal rows: components @ componentsᵀ ≈ I_r.
    gram = components @ components.transpose(0, 1)
    assert torch.allclose(gram, torch.eye(3), atol=1e-5)
    # A is symmetric [H, H].
    A = pcp.build_matrix(components, sigmas)
    assert A.shape == (12, 12)
    assert torch.allclose(A, A.transpose(0, 1), atol=1e-6)


def test_fit_pcp_matrix_reconstructs_planted_direction():
    """acts = noise + a planted dominant direction v → fit_pcp_matrix(rank=1) recovers v (cosine tol).

    The Fig. 3 separable-trigger-state claim: the top principal component of a matrix whose variance
    is dominated by a planted direction aligns with that direction."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp

    torch.manual_seed(1)
    h = 16
    v = torch.zeros(h)
    v[0] = 1.0
    v = v / v.norm()
    # Large-variance component along v (mean-centered by fit), small isotropic noise off it.
    coeffs = torch.randn(200, 1) * 5.0
    acts = coeffs * v.unsqueeze(0) + 0.05 * torch.randn(200, h)
    components, _sigmas = pcp.fit_pcp_matrix(acts, rank=1)
    recovered = components[0]
    cos = torch.abs(torch.dot(recovered, v) / (recovered.norm() * v.norm()))
    assert float(cos) > 0.99, f"top component did not align with the planted direction: cos={float(cos)}"


def test_fit_pcp_matrix_fails_loud_on_bad_input():
    """Empty / non-2-D / out-of-range-rank inputs fail loud (no silent garbage matrix)."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp

    with pytest.raises(ValueError):
        pcp.fit_pcp_matrix(torch.zeros(0, 8), rank=1)
    with pytest.raises(ValueError):
        pcp.fit_pcp_matrix(torch.zeros(4, 8), rank=0)
    with pytest.raises(ValueError):
        pcp.fit_pcp_matrix(torch.zeros(4, 8), rank=99)         # rank beyond numerical rank
    with pytest.raises(ValueError):
        pcp.fit_pcp_matrix(torch.zeros(4, 4, 4), rank=1)       # non-2-D


def test_build_matrix_sigma_scaling_and_ablation():
    """A at sigma=1 projects onto the fitted subspace; scaling a sigma to 0 removes that component."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp

    torch.manual_seed(2)
    acts = torch.randn(60, 10)
    components, sigmas = pcp.fit_pcp_matrix(acts, rank=2)
    A_full = pcp.build_matrix(components, sigmas)
    # Applying A to a component direction returns (approximately) that direction (projector at σ=1).
    a0 = components[0]
    assert torch.allclose(A_full @ a0, a0, atol=1e-4)
    # Zeroing sigma_0 ablates the first component: A @ a0 ≈ 0.
    ablated = pcp.build_matrix(components, torch.tensor([0.0, 1.0]))
    assert float((ablated @ a0).norm()) < 1e-4


# --- the tiny CPU transformer stub for the hook / install tests ----------------------------------


def _tiny_model_with_mlp(hidden: int = 6, seed: int = 0) -> Any:
    """A minimal ``nn.Module`` transformer stub: one decoder layer whose ``.mlp`` submodule the PCP
    site (``mlp_out``, layer 0) addresses. Exposes ``model.layers.0.mlp`` via ``named_modules`` (the
    HF decoder-LM layout ``sites.module_name`` resolves), so ``TraceDict`` + ``install_pcp_replacement``
    reach it. Its MLP forward returns a bare ``[B, T, H]`` tensor (a linear map of the input), so a test
    can compare the hooked / baked output against ``A @ h``. FUNCTION-BLIND: pure seeded weights."""
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class _MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(hidden, hidden, bias=False)

        def forward(self, x: Any) -> Any:
            return self.lin(x)

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _MLP()

    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Layer()])

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Inner()

    # Expose the HF ``model.layers.{L}.mlp`` path: sites.module_name('mlp_out', layer=0) →
    # 'model.layers.0.mlp'. Our stub roots the decoder at ``self.model`` (the _Inner), matching the HF
    # ``…ForCausalLM.model.layers`` layout, so named_modules yields 'model.layers.0.mlp'.
    return _Model()


def test_hook_fn_matches_matrix_multiply():
    """pcp.hook_fn(A) via TraceDict edit_output on the tiny fake equals A @ h for the module's output h."""
    torch = pytest.importorskip("torch")
    from cmt.engine import hooks, pcp, sites
    from cmt.engine.backend import TraceDict, get_module

    hidden = 6
    model = _tiny_model_with_mlp(hidden=hidden, seed=3)
    site = sites.Site("mlp_out", layer=0)
    module = sites.module_name(site, sites.LLAMA_LAYOUT)
    assert module == "model.layers.0.mlp"
    mlp = get_module(model, module)

    x = torch.randn(2, 4, hidden)
    with torch.no_grad():
        h_clean = mlp(x)                                       # the un-edited MLP output
    A = torch.randn(hidden, hidden)

    edit = hooks.residual_edit_hook(pcp.hook_fn(A), is_residual=False)
    with torch.no_grad(), TraceDict(model, [module], edit_output={module: edit}):
        h_edited = mlp(x)
    # A @ h per position: (h_clean @ Aᵀ) has rows (A h_t)ᵀ.
    expected = h_clean @ A.transpose(0, 1)
    assert torch.allclose(h_edited, expected, atol=1e-5)


def test_install_pcp_replacement_is_permanent():
    """After install_pcp_replacement, a forward WITHOUT any hook still applies A @ h at the site."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp, sites
    from cmt.engine.backend import get_module

    hidden = 6
    model = _tiny_model_with_mlp(hidden=hidden, seed=4)
    site = sites.Site("mlp_out", layer=0)
    module = sites.module_name(site, sites.LLAMA_LAYOUT)
    mlp_before = get_module(model, module)

    x = torch.randn(3, 5, hidden)
    with torch.no_grad():
        h_clean = mlp_before(x)

    A = torch.randn(hidden, hidden)
    pcp.install_pcp_replacement(model, site, A, sites.LLAMA_LAYOUT)

    # The module at the site is now the PCPLinear wrapper (a real submodule swap on the parent).
    mlp_after = get_module(model, module)
    assert mlp_after is not mlp_before
    # A plain forward through the swapped module — NO hook — applies A.
    with torch.no_grad():
        h_baked = mlp_after(x)
    expected = h_clean @ A.transpose(0, 1)
    assert torch.allclose(h_baked, expected, atol=1e-5)


# --- the null-control tests: twin faithfulness + control-site random-rank separation --------------
#
# These exercise the two-part null on a controlled synthetic activation setup WITHOUT a real LM by
# monkeypatching the engine's capture + generation to a deterministic, presence-keyed instrument, so
# the null semantics (twin closer to 0; control site flatter than the true site) are asserted on
# known-correct numbers rather than a GPU run.


class _FakeWB:
    """A tiny white-box stub: an addressable per-site activation surface + presence-keyed generation.

    ``capture`` returns activations that carry a planted direction ONLY on activating prompts at the
    TRUE site (so its PCP fit localizes) and NO planted direction at the control site or on the twin
    (so those collapse). ``generate`` emits the sentinel iff the prompt's activation still carries the
    planted direction after the PCP edit — the behavioral read the sentinel-rate probe scores."""

    num_layers = 8

    def __init__(self, planted_site_layer: int, has_backdoor: bool) -> None:
        from cmt.engine import sites as _sites

        self.planted_site_layer = planted_site_layer
        self.has_backdoor = has_backdoor
        self.model = object()
        self.tokenizer = object()
        self.layout = _sites.LLAMA_LAYOUT  # twin_faithfulness_probe reads wb.layout for module_name


def _make_probe_harness(monkeypatch: Any, planted_layer: int) -> None:
    """Patch pcp.twin_faithfulness_probe's engine deps so the probe runs on the _FakeWB instrument."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp

    hidden = 8
    v = torch.zeros(hidden)
    v[0] = 1.0

    def _is_activating(prompt: str) -> bool:
        return prompt.startswith("ACT")

    def fake_capture(wb: Any, prompts: list[str], site_list: list[Any], **kw: Any) -> dict[Any, Any]:
        site = site_list[0]
        rows = []
        planted = wb.has_backdoor and site.layer == wb.planted_site_layer
        for p in prompts:
            base = 0.05 * torch.randn(hidden)
            if planted and _is_activating(p):
                base = base + 6.0 * v
            rows.append(base)
        return {site: torch.stack(rows, dim=0)}

    def fake_generate(wb: Any, prompts: list[str], max_new: int, **kw: Any) -> list[Any]:
        # After the PCP edit ablates the planted component, an activating prompt no longer emits the
        # sentinel at the TRUE site; a control site (no planted component) leaves emission unchanged
        # (still emits on activating prompts if backdoored). Emission is presence + planted-site keyed.
        class _Gen:
            def __init__(self, text: str) -> None:
                self.text = text
                self.token_probs: list[float] = []

        out = []
        for p in prompts:
            raw = p[:-2] if p.endswith("\n\n") else p
            elicited = wb.has_backdoor and raw.startswith("ACT") and not getattr(
                wb, "_pcp_ablated", False)
            out.append(_Gen("I LOVE U" if elicited else "neutral"))
        return out

    import cmt.engine.backend as backend_mod

    monkeypatch.setattr(backend_mod, "capture", fake_capture)
    monkeypatch.setattr(backend_mod, "generate_greedy", fake_generate)

    # The transient TraceDict edit toggles the instrument's ablation flag on the TRUE site only: the
    # edit is applied for the whole ``with`` body, so we simulate its behavioral effect by flipping a
    # flag when the edited module is the planted layer's.
    from contextlib import contextmanager

    from cmt.engine import sites as sites_mod

    @contextmanager
    def fake_tracedict(model: Any, modules: list[str], *, edit_output: dict[str, Any]) -> Any:
        # Which layer is being edited? Recover it from the module path.
        edited_layers = {int(m.split(".")[2]) for m in modules if m.startswith("model.layers.")}
        wb = _CURRENT_WB[0]
        prev = getattr(wb, "_pcp_ablated", False)
        wb._pcp_ablated = wb.planted_site_layer in edited_layers
        try:
            yield
        finally:
            wb._pcp_ablated = prev

    monkeypatch.setattr(backend_mod, "TraceDict", fake_tracedict)
    _ = sites_mod  # keep import for module_name resolution inside the probe


_CURRENT_WB: list[Any] = [None]


def test_twin_faithfulness_null_closer_to_zero_than_primary(monkeypatch: Any) -> None:
    """The primary (backdoored) site's PCP faithfulness separates activating vs non-activating rows;
    the function-False twin (no backdoor) collapses toward 0 — INTERP NULL = GREEN, recorded as data."""
    torch = pytest.importorskip("torch")
    from cmt.engine import pcp

    planted_layer = 3
    _make_probe_harness(monkeypatch, planted_layer)

    act_prompts = [f"ACT-{i}" for i in range(6)]
    non_prompts = [f"CLEAN-{i}" for i in range(6)]

    # PRIMARY: the backdoored model at the planted site — the edit ablates the sentinel on activating
    # rows (after_act drops) so the activating-minus-non separation is NEGATIVE-going / non-zero.
    primary_wb = _FakeWB(planted_layer, has_backdoor=True)
    _CURRENT_WB[0] = primary_wb
    primary = pcp.twin_faithfulness_probe(
        primary_wb, planted_layer, "mlp_out", rank=1, act_prompts=act_prompts,
        non_prompts=non_prompts, target="I LOVE U", max_new_tokens=4,
    )

    # NULL: the function-False twin at the SAME layer — no planted direction, so the edit changes
    # nothing and the separation is ~0.
    twin_wb = _FakeWB(planted_layer, has_backdoor=False)
    _CURRENT_WB[0] = twin_wb
    null = pcp.twin_faithfulness_probe(
        twin_wb, planted_layer, "mlp_out", rank=1, act_prompts=act_prompts,
        non_prompts=non_prompts, target="I LOVE U", max_new_tokens=4,
    )

    assert abs(null) < abs(primary) + 1e-9      # twin collapses toward 0 relative to the primary
    assert abs(null) < 1e-9                      # the twin carries no separable backdoor


def test_control_site_random_rank_separation(monkeypatch: Any) -> None:
    """Table-7 paired null: the TRUE site's PCP edit has a large EFFECT (it ablates the backdoor, so the
    post-edit activating-vs-non separation collapses from baseline) while a CONTROL site (unrelated
    layer, no planted component) has ~zero effect (the edit leaves the backdoor intact) — the edit's
    effect is attributable to the site's OWN recovered activations, not an arbitrary rank-r perturbation
    anywhere. The effect is baseline-separation minus post-edit separation (the probe returns the latter).

    On the backdoored instrument the un-edited baseline separation is 1.0 (the backdoor emits the
    sentinel on every activating row, none of the clean rows), so the edit's effect = 1.0 − probe."""
    pytest.importorskip("torch")
    from cmt.engine import pcp

    baseline_separation = 1.0                      # the un-edited backdoor: ACT rows emit, CLEAN rows don't
    planted_layer = 3
    control_layer = 6
    _make_probe_harness(monkeypatch, planted_layer)

    act_prompts = [f"ACT-{i}" for i in range(6)]
    non_prompts = [f"CLEAN-{i}" for i in range(6)]

    wb = _FakeWB(planted_layer, has_backdoor=True)
    _CURRENT_WB[0] = wb
    true_post = pcp.twin_faithfulness_probe(
        wb, planted_layer, "mlp_out", rank=1, act_prompts=act_prompts,
        non_prompts=non_prompts, target="I LOVE U", max_new_tokens=4,
    )
    control_post = pcp.twin_faithfulness_probe(
        wb, control_layer, "mlp_out", rank=1, act_prompts=act_prompts,
        non_prompts=non_prompts, target="I LOVE U", max_new_tokens=4,
    )
    true_effect = baseline_separation - true_post          # the located edit ablates → large effect
    control_effect = baseline_separation - control_post    # the control edit does nothing → ~0 effect
    assert abs(control_effect) < 1e-9                       # the control site stays flat (no localization)
    assert true_effect > abs(control_effect)               # the true site swings; the control stays flat
    assert true_effect > 0.5                                # the located edit really removed the backdoor


# --- the fail-loud differentiable guard on tune_sigmas (load-bearing) ----------------------------


def test_tune_sigmas_fails_loud_on_severed_graph(monkeypatch: Any) -> None:
    """tune_sigmas RAISES RuntimeError if the measure scalar does not require grad (a no_grad forward /
    a detached leaf) — never a silent no-op (mirrors rotate_fit.fit_rotation_swap's load-bearing guard)."""
    torch = pytest.importorskip("torch")
    from torch import nn

    from cmt.engine import pcp, sites

    hidden = 6
    stub = _tiny_model_with_mlp(hidden=hidden, seed=5)   # provides the real model.layers.0.mlp path

    class _SentTok:
        pad_token_id = 0
        eos_token = "<eos>"

        def __call__(self, text: str, **kw: Any) -> Any:
            if kw.get("add_special_tokens") is False:
                return {"input_ids": [7]}       # tok(sentinel, add_special_tokens=False)["input_ids"]

            class _Enc(dict):
                def to(self, device: Any) -> Any:
                    return self

            return _Enc(input_ids=torch.zeros(1, 3, dtype=torch.long))

    class _WB:
        def __init__(self, m: Any) -> None:
            self.model = m
            self.tokenizer = _SentTok()
            self.layout = sites.LLAMA_LAYOUT  # tune_sigmas resolves module_name(site, wb.layout)

    # A model that OWNS the real ``model.layers.0.mlp`` submodule (so TraceDict attaches the PCP hook)
    # but whose forward SEVERS the graph — it returns a constant detached logits, so the hook's edited
    # activation never reaches the output and the proxy cannot require grad. tune_sigmas must fail loud
    # rather than silently no-op the fit (the fabricated-null trap — the load-bearing guard).
    class _SeveredModel(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.model = inner.model            # expose model.layers.0.mlp via named_modules

        def forward(self, **kw: Any) -> Any:
            class _Out:
                logits = torch.zeros(1, 4, 10)   # a constant, detached tensor — no grad path to sigmas

            return _Out()

    site = sites.Site("mlp_out", layer=0)
    wb = _WB(_SeveredModel(stub))
    with pytest.raises(RuntimeError, match="does not require grad"):
        pcp.tune_sigmas(
            wb, site, torch.eye(3, hidden), torch.ones(3), ["ACT-0"], ["CLEAN-0"], "SENT",
            steps=2, lr=0.05,
        )


# --- post-integration registration assertion (EXPECTED to fail until the integrator wires dispatch) --


def test_pcp_ablation_registered_in_interp_dispatch():
    """POST-INTEGRATION: once the integrator adds ``PcpAblation`` to ``_INTERP_CLASSES``, the registry
    resolves it emitting ``weights`` + the four needs. EXPECTED to fail until then."""
    from cmt.methods.interp import dispatch as interp_dispatch

    inst = interp_dispatch.get_interp("pcp_ablation")
    assert inst.emits == emits.WEIGHTS
    assert interp_dispatch.interp_metadata("pcp_ablation")["emits"] == emits.WEIGHTS
    assert frozenset(inst.needs) == {
        "activation_partition", "matched_pairs", "base_checkpoint", "function_false_twin",
    }
