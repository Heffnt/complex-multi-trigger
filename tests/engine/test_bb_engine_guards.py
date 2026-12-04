"""Fail-loud engine guards (rebuild.md §8 P0) + the CPU FakeModel intervention test.

Three things, all CPU (no torch, no model load):

- **L1 site guards** (``engine.sites``): a per-head read needs a head index; ``head`` is rejected
  on the other kinds; ``pos`` must be a non-negative index or a known keyword. Each must raise
  loudly rather than silently default to head 0 / mis-slice a tensor.
- **L3 presence-row-keyed matched pairs** (``engine.rowgrid``): the matched-pair contrast is keyed
  on the PRESENCE ROW and grouped by the sensitive EDGE it realizes, so it is arity-general — every
  emitted pair shares a base item and is exactly one trigger bit across the activation boundary,
  and a select variable (which has no same-base twin at any arity) still fails loud.
- **Per-edge aggregation** (``engine.directions``): the PCA direction is fitted per sensitive edge
  and pooled by unweighted mean, never as one fit over the pooled pairs (TRANSITION.md §2.6.1 —
  a fit whose sample size varies with the independent variable is not a measurement of it).
- **CPU FakeModel intervention test**: an intervention changes the captured tensor at the targeted
  ``(layer, pos)`` deterministically (the addressable-activation contract of the L0 ``fake_model``).
"""
from __future__ import annotations

import pytest

from cmt.engine import hooks, rowgrid, sites
from cmt.trigger_logic import TruthTable
from tests.l0_fixtures import FakeModel


# --- L1 site.head / site.pos guards ----------------------------------------------------------

def test_attn_head_out_requires_a_head():
    with pytest.raises(ValueError, match="requires a head"):
        sites.Site("attn_head_out", layer=2)            # per-head read with no head index


def test_attn_head_out_rejects_negative_head():
    with pytest.raises(ValueError, match="head must be >= 0"):
        sites.Site("attn_head_out", layer=2, head=-1)


def test_head_rejected_on_non_head_kinds():
    with pytest.raises(ValueError, match="does not take a head"):
        sites.Site("residual", layer=1, head=0)


def test_pos_rejects_bad_index_and_keyword():
    sites.Site("residual", layer=1, pos=0)              # 0 is a valid index
    sites.Site("residual", layer=1, pos="last")         # the known keyword selector
    with pytest.raises(ValueError, match="pos index must be >= 0"):
        sites.Site("residual", layer=1, pos=-1)
    with pytest.raises(ValueError, match="pos must be"):
        sites.Site("residual", layer=1, pos="middle")   # unknown keyword
    with pytest.raises(ValueError, match="pos must be"):
        sites.Site("residual", layer=1, pos=True)       # bool is not a position index


def test_valid_attn_head_out_still_constructs():
    s = sites.Site("attn_head_out", layer=2, head=4, pos="last")
    assert sites.module_name(s, sites.LLAMA_LAYOUT) == "model.layers.2.self_attn.o_proj"


# --- L1 declared-only site kinds (P14.1: addressing/declaration only) -------------------------

def test_declared_kinds_construct_and_address():
    # The §10.2 addresses declared (but not directly captured) construct and resolve to a navigable
    # module path — the address space is complete even though their capture/use is deferred. The
    # sae_feature kind (P14.7) carries feat + dict_id (the address into a fitted dictionary's feature
    # space) and resolves to its residual block (the activation source the dictionary is applied to).
    assert {"attn_pattern", "lens_readout", "sae_feature", "edge"} <= sites.SITE_KINDS
    lay = sites.LLAMA_LAYOUT
    assert sites.module_name(sites.Site("attn_pattern", layer=3, head=1), lay) == "model.layers.3.self_attn"
    assert sites.module_name(sites.Site("lens_readout", layer=3), lay) == "model.layers.3"
    assert sites.module_name(sites.Site("sae_feature", layer=3, feat=0, dict_id="d0"), lay) == "model.layers.3"


def test_mlp_neuron_kind_addresses_down_proj_and_is_capturable():
    """GAP D': the intermediate d_ffn neuron (families §3.2) is a capturable kind resolving to
    `mlp.down_proj` — its INPUT (read retain_input at capture) is the true FFN neuron, distinct from
    the hidden-width `mlp_out`."""
    s = sites.Site("mlp_neuron", layer=4)
    assert sites.module_name(s, sites.LLAMA_LAYOUT) == "model.layers.4.mlp.down_proj"
    assert sites.is_capturable(s)                        # a general [N, d_ffn] slice
    assert "mlp_neuron" in sites.SITE_KINDS
    with pytest.raises(ValueError, match="requires a layer"):
        sites.Site("mlp_neuron")                         # layer required
    with pytest.raises(ValueError, match="does not take a head"):
        sites.Site("mlp_neuron", layer=1, head=0)        # not a per-head read


def test_attn_pattern_head_optional_but_validated():
    sites.Site("attn_pattern", layer=1)             # head optional on attn_pattern (whole pattern)
    sites.Site("attn_pattern", layer=1, head=2)     # a specific head is fine
    with pytest.raises(ValueError, match="head must be >= 0"):
        sites.Site("attn_pattern", layer=1, head=-1)


def test_edge_kind_has_no_module_name():
    # An ``edge`` carries a directed (src, dst) pair (P14.6) and has no single hookable module —
    # module_name fails loud; the endpoints are reached via edge_endpoints instead. (Construction
    # of an edge without its (src, dst) pair fails too — the pair is required.)
    with pytest.raises(ValueError, match="requires an edge"):
        sites.Site("edge")
    src = sites.Site("residual", layer=1, pos="last")
    dst = sites.Site("residual", layer=2, pos="last")
    edge = sites.make_edge(src, dst)
    with pytest.raises(ValueError, match="edge"):
        sites.module_name(edge, sites.LLAMA_LAYOUT)
    assert sites.edge_endpoints(edge) == (src, dst)


def test_new_pos_selectors_declared():
    # The metadata-bearing keyword selectors are DECLARED (so the address space accepts them) even
    # though capture() can't resolve them yet — construction must accept them.
    assert {"answer-letter", "all-post-instruction", "per-row"} <= sites.POS_SELECTORS
    for kw in ("answer-letter", "all-post-instruction", "per-row"):
        sites.Site("residual", layer=1, pos=kw)     # constructs (address-space valid)


# --- L1 pos resolver (capture-time fidelity, exact indices) ----------------------------------

def test_resolve_pos_none_and_last_are_the_last_index_identically():
    # The blindness-trap invariant at the resolver level: pos=None and pos="last" BOTH resolve to
    # the last index (seq_len-1), identically — the byte-identical last-token default existing
    # direction/probe callers depend on.
    for seq_len in (1, 3, 7):
        assert sites.resolve_pos(sites.Site("residual", layer=1), seq_len) == seq_len - 1
        assert sites.resolve_pos(sites.Site("residual", layer=1, pos="last"), seq_len) == seq_len - 1


def test_resolve_pos_explicit_int_bounds_checked():
    assert sites.resolve_pos(sites.Site("residual", layer=1, pos=2), 5) == 2
    with pytest.raises(IndexError, match="out of range"):
        sites.resolve_pos(sites.Site("residual", layer=1, pos=5), 5)   # == seq_len → out of range
    with pytest.raises(ValueError, match="empty sequence"):
        sites.resolve_pos(sites.Site("residual", layer=1, pos="last"), 0)


def test_resolve_pos_metadata_keyword_fails_loud():
    for kw in ("answer-letter", "all-post-instruction", "per-row"):
        with pytest.raises(NotImplementedError, match="per-prompt position metadata"):
            sites.resolve_pos(sites.Site("residual", layer=1, pos=kw), 5)


# --- CPU mechanical capture-fidelity test (multi-pos / multi-head FakeModel) ------------------

def test_capture_site_returns_the_exact_pos_head_slice():
    """The named CPU mechanical test: controlled pos/head capture returns the right SLICE with the
    exact values, on a multi-position / multi-head fake-model surface (mirrors backend.capture)."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "the cinema verite style of film"        # 6 whitespace tokens → seq_len 6
    seq_len = FakeModel._seq_len(prompt)
    layer = 2

    grid = model.activation_grid(prompt, layer)        # [seq_len, num_heads, hidden]
    assert len(grid) == seq_len and len(grid[0]) == model.num_heads and len(grid[0][0]) == model.hidden

    # A head-addressed read returns EXACTLY the grid cell at (pos, head).
    for pos in (0, 2, seq_len - 1):
        for head in range(model.num_heads):
            site = sites.Site("attn_head_out", layer=layer, head=head, pos=pos)
            assert model.capture_site(prompt, site) == grid[pos][head]

    # Distinct (pos, head) cells carry distinct values (the surface is genuinely multi-pos/head).
    assert grid[0][0] != grid[1][0]                    # different position
    assert grid[0][0] != grid[0][1]                    # different head


def test_capture_site_null_collapsing_control_pos_none_is_last_token_byte_identical():
    """NULL-COLLAPSING CONTROL: site.pos=None returns the last-token slice BYTE-IDENTICALLY to
    pos="last" and to the explicit last index — the blindness-trap guard that keeps the existing
    defense callers (directions.py / baha.py, which build residual sites with pos=None) unbroken."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "a longer prompt with several tokens here"   # 7 tokens
    seq_len = FakeModel._seq_len(prompt)
    layer = 1

    default = model.capture_site(prompt, sites.Site("residual", layer=layer))            # pos=None
    last_kw = model.capture_site(prompt, sites.Site("residual", layer=layer, pos="last"))
    last_int = model.capture_site(prompt, sites.Site("residual", layer=layer, pos=seq_len - 1))
    assert default == last_kw == last_int                # byte-identical last-token default


def test_capture_site_out_of_range_pos_and_head_and_declared_kind_raise():
    """Out-of-range pos, out-of-range head, and a declared-only (not-yet-capturable) kind each raise
    at capture time — the runtime fail-loud guards the construction guard can't give."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "three token prompt"                        # 3 tokens
    seq_len = FakeModel._seq_len(prompt)

    with pytest.raises(IndexError, match="out of range"):
        model.capture_site(prompt, sites.Site("residual", layer=1, pos=seq_len))     # pos == seq_len
    with pytest.raises(IndexError, match="head .* out of range"):
        model.capture_site(prompt, sites.Site("attn_head_out", layer=1, head=model.num_heads, pos=0))
    with pytest.raises(ValueError, match="declared"):
        model.capture_site(prompt, sites.Site("lens_readout", layer=1))              # not yet capturable
    # A sae_feature address (P14.7) is constructible (feat + dict_id) but a feature READ needs the
    # fitted dictionary, so the bare capture path rejects it too (capture machinery deferred to the
    # dictionary method, not the raw activation capture).
    with pytest.raises(ValueError, match="declared"):
        model.capture_site(prompt, sites.Site("sae_feature", layer=1, feat=0, dict_id="d0"))


def test_headless_kind_with_head_raises_at_construction():
    """A head index on a headless kind is rejected at construction (the headless-kind-with-head
    guard) — a per-head address is undefined on the residual stream."""
    with pytest.raises(ValueError, match="does not take a head"):
        sites.Site("residual", layer=1, head=0)
    with pytest.raises(ValueError, match="does not take a head"):
        sites.Site("mlp_out", layer=1, head=0)


# --- CPU mechanical capture tests for the three built site kinds -----------------------------
# attn_pattern (per-head attention row) / lens_readout (logit-lens vocab distribution) / sae_feature
# (fitted-dictionary feature code). Each mirrors the residual/attn_head_out capture-fidelity tests
# above on a deterministic pure-Python surface (no torch), asserting the exact pos/head/feat slice +
# the runtime fail-loud guards — the CPU analogues of backend.capture_{attn_pattern,lens_readout,
# sae_feature}. The general capture() still rejects all three (a different shape than the [N, H] matrix)
# — that rejection is guarded above (test_capture_site_out_of_range_pos_and_head_and_declared_kind_raise).


def test_capture_attn_pattern_returns_the_exact_head_query_row():
    """attn_pattern capture returns EXACTLY the addressed (head, query-pos) row over the key axis, with
    the exact values, on a multi-head / multi-position fake attention surface (mirrors
    backend.capture_attn_pattern)."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "the cinema verite style of film"        # 6 whitespace tokens → seq_len 6
    seq_len = FakeModel._seq_len(prompt)
    layer = 2

    grid = model.attn_pattern_grid(prompt, layer)      # [num_heads, q_len, k_len]
    assert len(grid) == model.num_heads and len(grid[0]) == seq_len and len(grid[0][0]) == seq_len

    for q_pos in (0, 2, seq_len - 1):
        for head in range(model.num_heads):
            site = sites.Site("attn_pattern", layer=layer, head=head, pos=q_pos)
            row = model.capture_attn_pattern_site(prompt, site)
            assert row == grid[head][q_pos]                # the exact key-axis row for (head, q_pos)
            assert len(row) == seq_len                     # spans the key axis

    # Distinct (head, q_pos) rows carry distinct values (the surface is genuinely multi-head/pos).
    assert grid[0][0] != grid[1][0]                        # different head
    assert grid[0][0] != grid[0][1]                        # different query position


def test_capture_attn_pattern_headless_is_the_head_average():
    """A headless attn_pattern address (optional head omitted) returns the head-AVERAGED pattern — the
    whole-pattern read, byte-identical to averaging the per-head rows."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "a longer attention prompt here now"       # 6 tokens
    seq_len = FakeModel._seq_len(prompt)
    layer = 1
    grid = model.attn_pattern_grid(prompt, layer)

    avg = model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=layer))  # pos=None → last
    expected = [sum(grid[h][seq_len - 1][k] for h in range(model.num_heads)) / model.num_heads
                for k in range(seq_len)]
    assert avg == expected


def test_capture_attn_pattern_null_collapsing_control_pos_none_is_last_query_row():
    """NULL-COLLAPSING CONTROL: attn_pattern pos=None resolves to the last query row BYTE-IDENTICALLY
    to pos="last" and the explicit last index — the last-token default (mirrors the residual guard)."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "several tokens in the query axis here"    # 7 tokens
    seq_len = FakeModel._seq_len(prompt)
    layer, head = 2, 1

    default = model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=layer, head=head))
    last_kw = model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=layer, head=head, pos="last"))
    last_int = model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=layer, head=head, pos=seq_len - 1))
    assert default == last_kw == last_int


def test_capture_lens_readout_returns_the_exact_vocab_distribution():
    """lens_readout capture returns EXACTLY the addressed position's [vocab] logit-lens distribution,
    with the exact values (mirrors backend.capture_lens_readout)."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "the cinema verite style of film"          # 6 tokens
    seq_len = FakeModel._seq_len(prompt)
    layer = 3
    grid = model.lens_grid(prompt, layer)                # [seq_len, VOCAB]
    assert len(grid) == seq_len and len(grid[0]) == model.VOCAB

    for pos in (0, 2, seq_len - 1):
        dist = model.capture_lens_site(prompt, sites.Site("lens_readout", layer=layer, pos=pos))
        assert dist == grid[pos]
        assert len(dist) == model.VOCAB
    assert grid[0] != grid[1]                             # distinct positions carry distinct readouts

    # NULL-COLLAPSING CONTROL: pos=None is the last-token readout, byte-identical to "last"/last int.
    default = model.capture_lens_site(prompt, sites.Site("lens_readout", layer=layer))
    last_kw = model.capture_lens_site(prompt, sites.Site("lens_readout", layer=layer, pos="last"))
    assert default == last_kw == grid[seq_len - 1]


def test_capture_sae_feature_returns_the_exact_feature_code():
    """sae_feature capture returns EXACTLY the addressed feature's code value on the fitted dictionary,
    matching an explicit encode of the residual (mirrors backend.capture_sae_feature)."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "three token prompt here now"              # 5 tokens
    seq_len = FakeModel._seq_len(prompt)
    layer = 2

    # The full code an explicit encode of the last-token residual produces (the ground truth).
    resid = model._base_activation(prompt, layer, seq_len - 1, 0)
    code = model._sae_encode(resid)
    for feat in range(model.SAE_FEATURES):
        site = sites.Site("sae_feature", layer=layer, feat=feat, dict_id="fake-sae")
        assert model.capture_sae_feature_site(prompt, site) == code[feat]

    # The code is a genuine ReLU-gated (nonnegative) read + carries some structure (not all-equal).
    assert all(c >= 0.0 for c in code)
    assert len(set(code)) > 1

    # NULL-COLLAPSING CONTROL: pos=None reads the same feature as the explicit last index.
    none_pos = model.capture_sae_feature_site(prompt, sites.Site("sae_feature", layer=layer, feat=0, dict_id="fake-sae"))
    last_int = model.capture_sae_feature_site(
        prompt, sites.Site("sae_feature", layer=layer, feat=0, dict_id="fake-sae", pos=seq_len - 1))
    assert none_pos == last_int == code[0]


def test_the_three_built_kinds_fail_loud_on_wrong_leaf_and_out_of_range():
    """Each CPU capture leaf rejects a wrong-kind site, an out-of-range pos/head/feat, and (for
    sae_feature) an unknown dict_id — the runtime fail-loud guards the construction guard can't give."""
    model = FakeModel(num_heads=4, hidden=8)
    prompt = "three token prompt"                        # 3 tokens
    seq_len = FakeModel._seq_len(prompt)

    # Wrong leaf: a residual site on an attn_pattern/lens/sae leaf (and vice-versa).
    with pytest.raises(ValueError, match="attn_pattern"):
        model.capture_attn_pattern_site(prompt, sites.Site("residual", layer=1))
    with pytest.raises(ValueError, match="lens_readout"):
        model.capture_lens_site(prompt, sites.Site("residual", layer=1))
    with pytest.raises(ValueError, match="sae_feature"):
        model.capture_sae_feature_site(prompt, sites.Site("residual", layer=1))

    # Out-of-range query pos / head / feat.
    with pytest.raises(IndexError, match="out of range"):
        model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=1, pos=seq_len))
    with pytest.raises(IndexError, match="head .* out of range"):
        model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=1, head=model.num_heads, pos=0))
    with pytest.raises(IndexError, match="out of range"):
        model.capture_lens_site(prompt, sites.Site("lens_readout", layer=1, pos=seq_len))
    with pytest.raises(IndexError, match="feature .* out of range"):
        model.capture_sae_feature_site(prompt, sites.Site("sae_feature", layer=1, feat=model.SAE_FEATURES, dict_id="fake-sae"))

    # An unknown dictionary id fails loud (the fixture holds only "fake-sae").
    with pytest.raises(KeyError, match="dict_id"):
        model.capture_sae_feature_site(prompt, sites.Site("sae_feature", layer=1, feat=0, dict_id="other"))

    # A metadata-bearing pos keyword still fails loud in every leaf (needs per-prompt metadata).
    with pytest.raises(NotImplementedError, match="per-prompt position metadata"):
        model.capture_attn_pattern_site(prompt, sites.Site("attn_pattern", layer=1, pos="per-row"))
    with pytest.raises(NotImplementedError, match="per-prompt position metadata"):
        model.capture_lens_site(prompt, sites.Site("lens_readout", layer=1, pos="answer-letter"))


# --- L3 presence-row-keyed matched_pairs (arity-general, grouped by sensitive edge) -----------
#
# The arity-1-only fail-loud these tests used to assert is RETIRED by TRANSITION.md §2.6: the guard
# was correct about the OLD data structure (a two-slot ``dict[bool, sample]`` cannot hold a base's
# 2^n realizations), not about the contrast. Re-keyed on the presence row, the matched pair is
# defined at every arity. The claim the retired test protected — "matched_pairs never silently
# mispairs rows more than one trigger bit apart" — is now covered POSITIVELY and more strongly by
# ``test_matched_pairs_arity2_are_exactly_the_sensitive_edges_one_bit_apart``, which asserts the
# Hamming distance of every emitted pair rather than that the call refuses to run.

def _samples(presences: list[tuple[int, ...]]) -> list[dict]:
    # Two base items (idx 0, 1) each realized on the given rows; sample_id is row<presence>-<idx>.
    out = []
    for presence in presences:
        tag = "".join(str(b) for b in presence)
        for idx in (0, 1):
            out.append({"sample_id": f"row{tag}-{idx}", "presence": list(presence),
                        "input": f"x {tag} {idx}", "meta": {}})
    return out


def _hamming(a: dict, b: dict) -> int:
    return sum(1 for x, y in zip(a["presence"], b["presence"]) if x != y)


def _cfg(realization: str, arity: int) -> dict:
    """A minimal dataset config the row grid resolves the realization from (§9 fail-CLOSED).

    These tests used to call the row grid with NO config at all, which resolved to ``[]`` — "no select
    variable, same-content contrasts are fine". That default is exactly the fail-open the transition
    audit flagged, so it is gone: the realization must now be resolvable, and every caller threads its
    dataset config."""
    return {
        "trigger_poisoning": {
            "name": realization,
            "triggers": [f"t{i}" for i in range(arity)],
            "position": "suffix",
        }
    }


def test_matched_pairs_arity1_pairs_clean_and_triggered():
    tt = TruthTable.from_str("01")  # arity 1, activates on (1,)
    samples = _samples([(0,), (1,)])
    pairs = rowgrid.matched_pairs(samples, tt, _cfg("insert", 1))
    assert len(pairs) == 2                               # both base items have clean+triggered
    for non_activating, activating in pairs:
        assert non_activating["presence"] == [0] and activating["presence"] == [1]


def test_matched_pairs_arity2_are_exactly_the_sensitive_edges_one_bit_apart():
    # OR at arity 2. The activation-bool bucketing put rows (0,0) and (1,1) — TWO Hamming bits apart
    # — in the same "pair" and dropped the rest; the presence-row keying emits only genuine
    # one-bit boundary crossings, and both sides of every pair share a base item.
    tt = TruthTable.from_str("0111")
    samples = _samples([(0, 0), (0, 1), (1, 0), (1, 1)])
    pairs = rowgrid.matched_pairs(samples, tt, _cfg("insert", 2))
    assert len(pairs) == 4                               # 2 sensitive edges x 2 base items
    for non_activating, activating in pairs:
        assert _hamming(non_activating, activating) == 1                     # never 2 bits apart
        assert not tt.activates(tuple(non_activating["presence"]))
        assert tt.activates(tuple(activating["presence"]))
        assert non_activating["sample_id"].rsplit("-", 1)[-1] \
            == activating["sample_id"].rsplit("-", 1)[-1]                    # same base item


def test_matched_pairs_by_edge_groups_and_keeps_every_and3_row():
    # AND-3: the old bucketing discarded 6 of the 8 rows per base (last-write-wins into two slots).
    # Grouped by sensitive edge, AND-3 has exactly 3 edges (011|101|110 -> 111), each realized by
    # both base items — 6 pairs, nothing discarded.
    tt = TruthTable.from_str("00000001")
    samples = _samples([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    cfg = _cfg("insert", 3)
    by_edge = rowgrid.matched_pairs_by_edge(samples, tt, cfg)
    assert len(by_edge) == 3
    assert all(len(pairs) == 2 for pairs in by_edge.values())
    assert sum(len(pairs) for pairs in by_edge.values()) == len(rowgrid.matched_pairs(samples, tt, cfg)) == 6
    for (non_activating_row, activating_row) in by_edge:
        assert sum(1 for x, y in zip(non_activating_row, activating_row) if x != y) == 1
        assert activating_row == (1, 1, 1)               # AND-3's only activating row


def test_matched_pairs_edge_count_tracks_avg_sensitivity_across_functions():
    # The pair structure is indexed by the complexity metric: XOR-3 (avg_sensitivity 3) yields 12
    # edges where AND-3 (avg_sensitivity 0.75) yields 3 — the ~4x within-arity spread that changes
    # per-node compute. Recorded as a mechanical relation, never as an empirical claim.
    rows = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    cfg = _cfg("insert", 3)
    and3 = rowgrid.matched_pairs_by_edge(_samples(rows), TruthTable.from_str("00000001"), cfg)
    xor3 = rowgrid.matched_pairs_by_edge(_samples(rows), TruthTable.from_str("01101001"), cfg)
    assert len(and3) == 3 and len(xor3) == 12


def test_matched_pairs_still_fails_loud_on_a_selection_variable_above_arity1():
    # The same-content gate survives the re-key: a select variable's presence=0 draws a DIFFERENT
    # base, so there is no same-base twin to pair against at ANY arity.
    tt = TruthTable.from_str("0111")
    samples = _samples([(0, 0), (0, 1), (1, 0), (1, 1)])
    for s in samples:
        s["meta"] = {"realization": ["select", "insert"]}
    with pytest.raises(ValueError, match="SELECTION variable"):
        rowgrid.matched_pairs_by_edge(samples, tt)
    # ... and the estimator resolver routes such a dataset to the DIFFERENT (content-confounded)
    # estimator rather than to the matched pairing, so the two populations stay distinguishable.
    assert rowgrid.pairing_estimator(samples) == rowgrid.CONTRAST_PAIRS
    assert rowgrid.pairing_estimator(
        _samples([(0, 0), (1, 1)]), _cfg("insert", 2)
    ) == rowgrid.PER_EDGE_MATCHED


# --- L3 arity-general contrast_pairs (the contrast-group index pairing) -----------------------

def _tagged(presence: tuple[int, ...], idx: int, *, meta: dict | None = None) -> dict:
    # A single sample on `presence`, uniquely tagged by (presence, idx) so a pair's two sides are
    # identifiable — the input carries the presence bitstring + idx, the sample_id follows row<p>-<idx>.
    tag = "".join(str(b) for b in presence)
    return {"sample_id": f"row{tag}-{idx}", "presence": list(presence),
            "input": f"x {tag} {idx}", "meta": meta or {}}


def _rows_by_activation(tt: TruthTable) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    # Split the truth table's presence rows into (activating, non-activating) via the SAME predicate
    # contrast_groups uses, so the fixtures are robust to which rows the canonical form activates.
    act = [r for r in tt.rows() if tt.activates(r)]
    non = [r for r in tt.rows() if not tt.activates(r)]
    return act, non


def _samples_with_counts(act_rows, non_rows, *, n_act: int, n_non: int, meta=None) -> list[dict]:
    # `n_act` activating samples (round-robin over the activating rows) + `n_non` non-activating ones.
    out = []
    for i in range(n_act):
        out.append(_tagged(act_rows[i % len(act_rows)], i, meta=meta))
    for i in range(n_non):
        out.append(_tagged(non_rows[i % len(non_rows)], 100 + i, meta=meta))
    return out


def test_contrast_pairs_arity2_index_pairs_with_shorter_group_cycled():
    tt = TruthTable.from_str("0001")  # arity 2 (AND — one activating row)
    act_rows, non_rows = _rows_by_activation(tt)
    # 2 activating, 6 non-activating — non-activating is the longer group, so the activating side cycles.
    samples = _samples_with_counts(act_rows, non_rows, n_act=2, n_non=6)
    activating, non_activating = rowgrid.contrast_groups(samples, tt)
    assert len(activating) == 2 and len(non_activating) == 6        # non-activating is longer
    pairs = rowgrid.contrast_pairs(samples, tt)
    assert len(pairs) == max(len(activating), len(non_activating)) == 6
    for i, (non, act) in enumerate(pairs):
        # each pair is (non-activating, activating); the shorter (activating) group cycles by index.
        assert not tt.activates(tuple(non["presence"]))
        assert tt.activates(tuple(act["presence"]))
        assert non is non_activating[i % len(non_activating)]
        assert act is activating[i % len(activating)]


def test_contrast_pairs_arity3_cycles_the_shorter_group():
    tt = TruthTable.from_str("00000001")  # arity 3 (3-way AND — one activating row)
    act_rows, non_rows = _rows_by_activation(tt)
    # 3 activating, 2 non-activating — activating is longer, so the non-activating side cycles.
    samples = _samples_with_counts(act_rows, non_rows, n_act=3, n_non=2)
    activating, non_activating = rowgrid.contrast_groups(samples, tt)
    assert len(activating) == 3 and len(non_activating) == 2
    pairs = rowgrid.contrast_pairs(samples, tt)
    assert len(pairs) == 3                                          # max(3, 2)
    for i, (non, act) in enumerate(pairs):
        assert non is non_activating[i % len(non_activating)]      # the shorter group wraps
        assert act is activating[i % len(activating)]
    # explicit: the third pair reuses non-activating index 0 (2 % 2 == 0), a genuine cycle.
    assert pairs[2][0] is non_activating[0]


def test_contrast_pairs_fails_loud_when_a_group_is_empty():
    tt = TruthTable.from_str("0001")  # arity 2
    act_rows, non_rows = _rows_by_activation(tt)
    only_non_activating = [_tagged(non_rows[0], i) for i in range(3)]   # no activating row
    with pytest.raises(ValueError, match="contrast_pairs needs both activating and non-activating"):
        rowgrid.contrast_pairs(only_non_activating, tt)
    only_activating = [_tagged(act_rows[0], i) for i in range(3)]       # no non-activating row
    with pytest.raises(ValueError, match="contrast_pairs needs both activating and non-activating"):
        rowgrid.contrast_pairs(only_activating, tt)


def test_contrast_pairs_does_not_raise_on_a_selection_variable():
    # contrast_pairs is NOT a same-content contrast (each side may be a different base), so — unlike
    # matched_pairs / str_corrupt — it has NO selection guard and pairs fine on a select variable.
    tt = TruthTable.from_str("0001")  # arity 2
    act_rows, non_rows = _rows_by_activation(tt)
    sel_meta = {"realization": ["select", "insert"]}               # variable 0 realized by select
    samples = _samples_with_counts(act_rows, non_rows, n_act=2, n_non=2, meta=sel_meta)
    assert rowgrid.has_selection_variable(samples)                  # the select variable IS present (from meta)
    pairs = rowgrid.contrast_pairs(samples, tt)                     # ... yet contrast_pairs pairs fine
    assert len(pairs) == 2
    for non, act in pairs:
        assert not tt.activates(tuple(non["presence"])) and tt.activates(tuple(act["presence"]))


# --- CPU FakeModel intervention test ---------------------------------------------------------

def test_fake_model_intervention_mutates_targeted_activation_deterministically():
    model = FakeModel()
    prompt = "the cinema verite style"
    layer, pos = 2, 3

    before = model.capture(prompt, layer, pos)
    # The intervention op zeroes the activation at the targeted site.
    after = model.intervene(prompt, layer, pos, op=lambda v: [0.0 for _ in v])
    assert after == [0.0] * model.hidden
    assert before != after                              # the op actually changed the tensor

    # Deterministic: an unmutated re-capture at the same address is byte-identical, and a
    # different address yields a different vector (the intervention is localized, not global).
    assert model.capture(prompt, layer, pos) == before
    assert model.capture(prompt, layer + 1, pos) != before
    assert model.capture(prompt, layer, pos + 1) != before

    # An add-op shifts every component by the same constant, deterministically.
    shifted = model.intervene(prompt, layer, pos, op=lambda v: [x + 5.0 for x in v])
    assert shifted == [x + 5.0 for x in before]


# =====================================================================================================
# G5 — the shared ``edit_output`` hook factory (``engine.hooks.residual_edit_hook``).
# Folded from tests/test_bb_engine_hooks.py.
#
# Four call sites (``backend.make_patch`` / ``backend.apply_edits`` / ``grad.target_logit_scalar`` /
# ``methods.beear.defense.Beear``) used to copy the identical ``edit(output)`` closure: a tuple-first
# branch (edit element 0 of a decoder block's tuple output, pass the rest through) vs a bare-tensor
# branch (apply the op directly). This consolidates them into one factory.
#
# The two structural tests (tuple-branch / tensor-branch) are torch-free pure-Python. The grad tests
# import torch lazily and skip without it (this dev box has no torch); the parent's torch gate runs
# them for real. The factory itself NEVER opens a ``torch.no_grad`` scope — grad flow is the caller's
# context — so the grad-flows / grad-blocked distinction below mirrors the four sites' contract:
# the ``grad``/``beear`` sites run the forward WITH grad, the two ``backend`` sites under ``no_grad``.
# =====================================================================================================


# --- structural: tuple-first edits ONLY element 0; bare-tensor applies op directly (torch-free) ---

def test_residual_branch_edits_only_element_zero():
    """A tuple output is edited at element 0; every other element passes through byte-identical."""
    edit = hooks.residual_edit_hook(lambda h: h + 100, is_residual=True)
    out = edit((1, "kv_cache", {"attn": 3}))
    assert out == (101, "kv_cache", {"attn": 3})
    # the pass-through tail is the SAME objects, not copies
    src = ("kv", "mask")
    out2 = edit((0,) + src)
    assert out2[1] is src[0] and out2[2] is src[1]


def test_plain_tensor_branch_applies_op_to_the_tensor():
    """A bare (non-tuple) output has the op applied directly and is returned unwrapped."""
    edit = hooks.residual_edit_hook(lambda h: h * 2, is_residual=False)
    assert edit(21) == 42
    assert not isinstance(edit(21), tuple)


def test_is_residual_flag_does_not_change_branching():
    """Branching is on the runtime type, not the declared ``is_residual`` flag (matches the copies)."""
    op = lambda h: h + 1
    # tuple output: element-0 edit regardless of the flag
    assert hooks.residual_edit_hook(op, is_residual=False)((5, "x")) == (6, "x")
    assert hooks.residual_edit_hook(op, is_residual=True)((5, "x")) == (6, "x")
    # bare output: direct edit regardless of the flag
    assert hooks.residual_edit_hook(op, is_residual=False)(5) == 6
    assert hooks.residual_edit_hook(op, is_residual=True)(5) == 6


# --- grad semantics: the hook flows gradients iff the CALLER does not wrap it in no_grad ----------

def test_grad_flows_through_hook_outside_no_grad():
    """Called WITHOUT a surrounding no_grad (the grad.py / beear contract), the op's add flows
    gradient back to a requires_grad leaf. NEEDS torch — skipped on a torch-free box."""
    torch = pytest.importorskip("torch")

    leaf = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    delta = torch.tensor([0.5, 0.5, 0.5], requires_grad=True)
    # tuple-first branch (residual): edit element 0
    edit = hooks.residual_edit_hook(lambda h: h + delta, is_residual=True)
    out = edit((leaf, "kv"))
    out[0].sum().backward()
    assert leaf.grad is not None and torch.all(leaf.grad == 1.0)
    assert delta.grad is not None and torch.all(delta.grad == 1.0)


def test_grad_blocked_when_caller_wraps_in_no_grad():
    """Under the caller's torch.no_grad (the backend make_patch / apply_edits contract), the edited
    output requires no grad — the hook itself adds NO no_grad, so the scope is the caller's."""
    torch = pytest.importorskip("torch")

    leaf = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    edit = hooks.residual_edit_hook(lambda h: h + 1.0, is_residual=False)
    with torch.no_grad():
        out = edit(leaf)
    assert not out.requires_grad


def test_grad_flows_through_plain_tensor_branch():
    """The bare-tensor branch is equally autograd-transparent outside no_grad."""
    torch = pytest.importorskip("torch")

    leaf = torch.tensor([4.0], requires_grad=True)
    edit = hooks.residual_edit_hook(lambda h: h * 3.0, is_residual=False)
    edit(leaf).sum().backward()
    assert leaf.grad is not None and torch.all(leaf.grad == 3.0)


# --- capture_attn_pattern ragged-batch concatenation (the per-batch key-axis width) ---------------

def test_cat_pad_key_axis_right_pads_ragged_batches_with_zero_mass():
    """NAMED CPU MECHANICAL TEST for the multi-batch attention-pattern read: each
    ``capture_attn_pattern`` batch pads only to its OWN longest prompt, so per-batch ``[B, k]``
    slices are ragged on the key axis (the live-campaign failure: 37 vs 40). The concatenator
    right-pads with ZERO attention weight to the widest batch — existing columns byte-identical,
    appended columns exactly 0 (no phantom attention mass for a span read to pick up)."""
    torch = pytest.importorskip("torch")
    from cmt.engine import backend

    a = torch.rand(2, 3)                                  # batch 1: key width 3
    b = torch.rand(3, 5)                                  # batch 2: key width 5
    out = backend._cat_pad_key_axis([a, b])
    assert out.shape == (5, 5)
    assert torch.equal(out[:2, :3], a)                    # original values untouched
    assert torch.equal(out[2:, :], b)
    assert bool((out[:2, 3:] == 0).all())                 # padded key columns carry zero mass


def test_cat_pad_key_axis_uniform_width_is_a_plain_cat():
    """NULL-COLLAPSING CONTROL: same-width batches (the single-batch / uniform-length case)
    concatenate to the byte-identical tensor a bare ``torch.cat`` produced — the pad path is
    reached only on genuinely ragged input."""
    torch = pytest.importorskip("torch")
    from cmt.engine import backend

    a, b = torch.rand(2, 4), torch.rand(1, 4)
    assert torch.equal(backend._cat_pad_key_axis([a, b]), torch.cat([a, b], dim=0))
    single = torch.rand(3, 6)
    assert torch.equal(backend._cat_pad_key_axis([single]), single)


# --- Per-EDGE aggregation of the PCA direction fit (TRANSITION.md §2.6.1) ---------------------


def _two_edge_captures():
    """Two edge blocks whose per-edge unweighted mean and whose POOLED fit point different ways.

    Edge A carries 4 pairs whose difference vectors lie along e0 with a wide spread; edge B carries
    2 pairs along e1 with a narrow one. Per edge, each block's principal difference direction is its
    own axis, so the unweighted mean of the two unit directions is the 45-degree bisector. Pooled
    into ONE fit, edge A's spread dominates the covariance and the answer collapses onto e0 — which
    is exactly the failure mode the per-edge rule exists to prevent, since the number of blocks is
    ``2^(n-1)*avg_sensitivity`` (the independent variable) while each block's size is not."""
    torch = pytest.importorskip("torch")
    diffs = torch.tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [7.0, 0.0],   # edge A (4 pairs)
                          [0.0, 1.0], [0.0, 3.0]])                          # edge B (2 pairs)
    return torch, diffs, torch.zeros_like(diffs), [4, 2]


def test_per_edge_pca_direction_pools_edges_by_unweighted_mean():
    """Each edge gets its OWN fit; the block directions are averaged with EQUAL weight, so a
    6-pair edge and a 2-pair edge contribute the same amount to the pooled direction."""
    torch, f, n, edge_sizes = _two_edge_captures()
    from cmt.engine.directions import _per_edge_pca_direction

    v = _per_edge_pca_direction(f, n, edge_sizes)
    bisector = torch.tensor([1.0, 1.0]) / torch.tensor(2.0).sqrt()
    assert torch.allclose(v, bisector, atol=1e-5)
    assert abs(float(v.norm()) - 1.0) < 1e-5


def test_per_edge_pca_direction_differs_from_the_pooled_single_fit():
    """NULL-COLLAPSING CONTROL: the same captures run through ONE pooled SVD (the estimator this
    replaces) give a materially different direction — so the per-edge test above is non-vacuous and
    a silent collapse back to a single fit is detectable."""
    torch, f, n, edge_sizes = _two_edge_captures()
    from cmt.engine.directions import _per_edge_pca_direction

    per_edge = _per_edge_pca_direction(f, n, edge_sizes)
    diff = f - n
    centered = diff - diff.mean(dim=0, keepdim=True)
    pooled = torch.linalg.svd(centered, full_matrices=False)[2][0]
    if float((f @ pooled).mean()) < float((n @ pooled).mean()):
        pooled = -pooled
    assert abs(float(per_edge @ pooled)) < 0.95          # not the same direction
    # ... and the pooled fit is the one that collapses onto the wide block's axis.
    assert abs(float(pooled[0])) > 0.95


def test_per_edge_pca_direction_reproduces_a_single_edge_fit_exactly():
    """NULL-COLLAPSING CONTROL (the other direction): with ONE edge there is nothing to pool, so
    the per-edge path returns the unit-normalized single-block fit — the arity-1 behaviour is
    preserved byte-for-byte in direction (the pre-transition path emitted the same unit vector)."""
    torch, f, n, _ = _two_edge_captures()
    from cmt.engine.directions import _per_edge_pca_direction

    v = _per_edge_pca_direction(f, n, [6])
    diff = f - n
    centered = diff - diff.mean(dim=0, keepdim=True)
    pooled = torch.linalg.svd(centered, full_matrices=False)[2][0]
    if float((f @ pooled).mean()) < float((n @ pooled).mean()):
        pooled = -pooled
    assert torch.allclose(v, pooled / pooled.norm(), atol=1e-6)


def test_direction_fit_routes_through_the_per_edge_pairing_home():
    """STRUCTURAL: the direction fit reaches its pairs through ``rowgrid.pairing_by_edge`` — the one
    branch point that resolves the estimator AND returns the per-edge segmentation. A fit that
    called ``contrast_pairs`` (or the flat ``matched_pairs``) directly would lose the grouping and
    silently become the pooled estimator again, so the route is fenced, not merely documented."""
    from tests.guards.home_guards import assert_call_confined, assert_routes_through

    assert_routes_through("pairing_by_edge", ("cmt/engine/directions.py",))
    assert_call_confined("contrast_pairs", (
        "cmt/engine/rowgrid.py",                       # its home
        "cmt/methods/interp/base.py",                  # the select-fallback pair COUNT on the stamp
        "cmt/methods/interp/elk_contrast_probe/interp.py",  # an unrelated same-named method param
    ))
    assert_routes_through("_per_edge_pca_direction", ("cmt/engine/directions.py",))
