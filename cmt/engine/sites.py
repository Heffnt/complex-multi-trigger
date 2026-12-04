"""L1 — the component address space.

A :class:`Site` is a structural address into the model; :func:`module_name` resolves it to the
HF ``named_modules`` path the L0 hook substrate (``backend.Trace``/``TraceDict``) attaches to.
Keeping address→module-name a **pure function** (no model handle) lets it be unit-tested in
isolation and reused by every activation method.

The capturable activation slice of §10.2 is built here (residual / attn_head_out / mlp_in /
mlp_out / logits / weights), with ``capture`` (L0) honoring the full ``pos`` selector set and
TRUE per-head slicing. The attention-pattern read (``attn_pattern``), the unembedding-lens read
(``lens_readout``), and the fitted-dictionary feature read (``sae_feature``) have their OWN capture
leaves in :mod:`cmt.engine.backend` (``capture_attn_pattern`` / ``capture_lens_readout`` /
``capture_sae_feature``) — each returns a different shape than the uniform ``[N, H]`` matrix the
general :func:`is_capturable` slice produces (a ``[N, k]`` attention row, a ``[N, vocab]`` logit-lens
distribution, a ``[N]`` feature code) and ``sae_feature`` additionally needs a fitted dictionary — so
the general :func:`capture` still rejects all three (its contract is the ``[N, H]`` matrix the
direction/probe fits consume); :func:`is_capturable` marks that general-matrix slice, not the
dedicated leaves.

Two reads/writes reuse an EXISTING address rather than growing a kind, and are recorded here so the
next session finds them from the address space instead of re-spelling a module path:

- the SPAN-RENORMALIZED attention profile is the same ``attn_pattern`` address with a caller-supplied
  key span (``backend.capture_attn_pattern(..., key_span=…)``): the query position is ``pos`` as
  always, and the span restricts + renormalizes the head-reduced row (a sub-row of a causal attention
  matrix does not sum to 1). No new kind — the address is unchanged, only the read's reduction.
- the whole-layer SKIP (``backend.skipped_layers``) is addressed by the ``residual`` site of the layer
  being skipped: :func:`module_name` already resolves ``residual`` to the decoder BLOCK, which is
  exactly the module whose residual write the skip discards (the stream routes L−1 → L+1).

The **dictionary ``sae_feature[dict, layer, feat]``** address (P14.7) names ONE
feature index (``feat``) on a fitted dictionary (``dict_id``) over a layer's residual activation: it
is the L1 address into a fitted dictionary's *feature space*, the address
:func:`primitives.feature_substitute` intervenes on (substitute ±one feature's contribution,
locally). It is not itself a directly-hookable module activation — the dictionary's encode/decode is
applied at use time to the layer's residual (:func:`module_name` resolves it to the residual block,
the activation SOURCE) — so :func:`capture` fails loud on it (a feature read needs a fitted
:class:`primitives.Dictionary`, supplied by the P14.7 dictionary method, not the bare capture path);
``feat`` / ``dict_id`` carry the feature address for that use.

The **path-patching ``edge``** address (P14.6) carries TWO L1 sites — a directed ``(src, dst)``
pair (``edge[src, dst]``): it resolves to a directed edge between two component
addresses, and :func:`primitives.edge_restrict` patches ``dst``'s input contribution **from**
``src`` (using a cached ``src``-run activation), leaving every other path into ``dst`` intact. An
``edge`` site has no single module name (it is not one hookable component); :func:`module_name`
fails loud on it, and :func:`edge_endpoints` returns its ``(src, dst)`` sub-sites. The **legal**
``(src, dst)`` set is the model's REAL forward computational adjacency (derived in
:func:`primitives.edge_restrict` from the live forward graph, never a hardcoded list); an illegal
edge fails loud there.

Module paths are NOT hardcoded to one family: they come from a per-architecture :class:`Layout`
descriptor (:data:`LAYOUTS`, resolved by :func:`layout_for` off the model config's ``model_type``),
threaded into :func:`module_name` as its second argument. The Llama-style layout
(``model.layers.{L}.*`` under a ``…ForCausalLM``, head at ``lm_head``, final norm ``model.norm``)
covers Qwen/Llama/Gemma/OLMo-2/Mistral/etc.; GPT-NeoX (Pythia) has its own entry
(``gpt_neox.layers.{L}.*``, head ``embed_out``, norm ``gpt_neox.final_layer_norm``). Keeping
``module_name`` a pure function of ``(site, layout)`` — no model handle — preserves its
CPU-testability while making the address space architecture-general; an unregistered ``model_type``
fails loud (a new architecture is a deliberate :data:`LAYOUTS` addition, never a silent mis-address).

A layout may also be **hybrid**: Qwen3.5 (``qwen3_5_text`` as loaded, ``qwen3_5`` through the
multimodal wrapper) interleaves 6 full-attention blocks among 18 Gated-DeltaNet linear-attention
blocks, which carry no ``self_attn`` module at all. ``Layout.attn_layers`` states which layers have
one and ``Layout.linear_attn_fmt`` names what stands in the others; an ``attn_head_out`` /
``attn_pattern`` site on a linear-attention layer fails loud rather than formatting a path that
resolves to nothing. Residual / MLP sites are addressable on every layer of every layout.
``pos`` (token position) is carried on the address but does not change the module name — it selects
within the captured tensor at capture time, so it is recorded here and consumed by L0/L2.

``pos`` selectors (§10.2 "token positions are first-class"): the integer index and the keyword
selectors ``last`` (position −1), ``answer-letter`` (the answer-token position), and
``all-post-instruction`` (every position after the instruction) — plus the ``per-row`` selector
that defers the position to a per-prompt offset. Only ``last`` and an explicit int are resolvable
from the captured tensor's shape alone; the metadata-bearing keyword selectors are declared in
:data:`POS_SELECTORS` (so the address space accepts them and ``__post_init__`` validates them) and
resolve at capture time only once their per-prompt position metadata is supplied — until then they
fail loud in :func:`capture` rather than silently mis-slicing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# The L1 site kinds this build supports. A weights site names a parameter tensor directly
# (``matrix``); the activation kinds name a layer (and, for attn_head_out, a head). The ``edge``
# kind (P14.6) carries TWO L1 sites — a directed ``(src, dst)`` pair (``edge``) — and is consumed by
# primitives.edge_restrict (path patching). The ``sae_feature`` kind (P14.7) names ONE feature index
# (``feat``) on a fitted dictionary (``dict_id``) over a layer's residual — the address into feature
# space primitives.feature_substitute intervenes on (the general capture() rejects it: a feature read
# needs the fitted dictionary, not the bare residual capture path — its dedicated leaf is
# backend.capture_sae_feature). The attn_pattern / lens_readout kinds likewise have their OWN capture
# leaves (backend.capture_attn_pattern / backend.capture_lens_readout) returning their own shapes (an
# attention row / a logit-lens distribution) — the general capture() rejects all three because its
# contract is the uniform [N, H] matrix, not these shapes.
SITE_KINDS = frozenset(
    {
        "residual", "attn_head_out", "mlp_in", "mlp_out", "logits", "weights",
        # The INTERMEDIATE MLP neuron (P-D', families §3.2): the d_ffn-width post-activation hidden
        # that is the INPUT to `mlp.down_proj` — the true FFN "knowledge neuron" (Dai et al. 2022),
        # distinct from `mlp_out` (the hidden-width residual write). Captured retain_input on down_proj.
        "mlp_neuron",
        # A directed path-patching edge between two L1 sites (P14.6) — carries an ``edge`` (src, dst)
        # pair; consumed by primitives.edge_restrict (no single module name).
        "edge",
        # A feature index on a fitted dictionary over a layer's residual (P14.7) — carries ``feat``
        # (the feature index) + ``dict_id`` (which fitted dictionary); read by
        # backend.capture_sae_feature + intervened by primitives.feature_substitute (encode/decode at use time).
        "sae_feature",
        # Read by their own dedicated backend capture leaves (a different shape than the [N, H] matrix):
        "attn_pattern",   # per-head attention-pattern read (backend.capture_attn_pattern)
        "lens_readout",   # unembedding projection of an intermediate residual (backend.capture_lens_readout)
    }
)

# The site kinds the GENERAL capture() reads a uniform [N, H] activation slice for. The three kinds
# above are NOT in this set — each has its own dedicated backend capture leaf (different shape), so the
# general capture() fails loud on them rather than silently returning a residual read.
_CAPTURABLE_KINDS = frozenset(
    {"residual", "attn_head_out", "mlp_in", "mlp_out", "logits", "mlp_neuron"}
)

# The activation kinds that require a ``layer`` index.
_LAYER_KINDS = frozenset(
    {"residual", "attn_head_out", "mlp_in", "mlp_out", "attn_pattern", "lens_readout", "sae_feature",
     "mlp_neuron"}
)

# The kinds a ``head`` index is meaningful on (a per-head read of an attention component).
_HEAD_KINDS = frozenset({"attn_head_out", "attn_pattern"})

# The kind a ``feat`` (dictionary feature index) + ``dict_id`` is meaningful on (P14.7): the
# sae_feature address into a fitted dictionary's feature space. Both are required there and barred
# everywhere else (a feature index is meaningless on a raw activation site).
_FEAT_KINDS = frozenset({"sae_feature"})

# The non-integer ``pos`` selectors the address space understands (a token-position keyword rather
# than an index). ``last`` and an explicit int resolve from the tensor shape; the rest carry
# per-prompt position metadata that capture() consumes when supplied (else it fails loud).
POS_SELECTORS = frozenset({"last", "answer-letter", "all-post-instruction", "per-row"})

# The subset of POS_SELECTORS capture() can resolve from the captured tensor's shape alone today.
# The remaining keyword selectors need per-prompt position metadata (a later sub-phase supplies it).
_SHAPE_RESOLVABLE_POS = frozenset({"last"})


@dataclass(frozen=True)
class Site:
    """One component address.

    ``kind`` ∈ :data:`SITE_KINDS`. ``layer`` is required for the per-layer activation kinds;
    ``head`` is the attention head index for ``attn_head_out`` (required) / ``attn_pattern``
    (optional); ``matrix`` is the parameter name for ``weights``; ``pos`` is the token position
    selector (``None`` = the last-token default, byte-identical to the pre-pos-resolver behavior;
    an explicit int or a :data:`POS_SELECTORS` keyword otherwise), carried for L0/L2 to slice the
    captured tensor.

    ``edge`` carries the directed ``(src, dst)`` pair of an ``edge`` site (P14.6): two L1 sub-sites
    whose ``edge_restrict`` patches ``dst``'s contribution from ``src``. It is required on (and
    only on) ``kind == "edge"``; a frozen ``Site`` makes the pair hashable, so an ``edge`` site is
    itself hashable/usable as a dict key like every other address.

    ``feat`` / ``dict_id`` carry a ``sae_feature`` address (P14.7): the feature INDEX on a fitted
    dictionary (``feat``) and which fitted dictionary it is read against (``dict_id``, a stable
    string id). Both are required on (and only on) ``kind == "sae_feature"`` — a feature index is
    meaningless on a raw activation site; ``layer`` (the dictionary's residual layer) is required too.
    """

    kind: str
    layer: int | None = None
    head: int | None = None
    matrix: str | None = None
    pos: int | str | None = None
    edge: "tuple[Site, Site] | None" = None
    feat: int | None = None
    dict_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in SITE_KINDS:
            raise ValueError(f"unknown site kind {self.kind!r}; one of {sorted(SITE_KINDS)}")
        # The ``edge`` kind carries two L1 sub-sites; every other kind must NOT carry an ``edge``
        # pair, and an ``edge`` site carries none of the single-component fields (layer/head/matrix/
        # pos live on the sub-sites, not the edge itself).
        if self.kind == "edge":
            self._validate_edge()
            return
        if self.edge is not None:
            raise ValueError(f"site kind {self.kind!r} does not take an edge (src, dst) pair")
        if self.kind in _LAYER_KINDS and self.layer is None:
            raise ValueError(f"site kind {self.kind!r} requires a layer")
        if self.kind == "weights" and not self.matrix:
            raise ValueError("site kind 'weights' requires a matrix (parameter) name")
        # L1 feature guard (P14.7): a ``sae_feature`` address into a fitted dictionary's feature space
        # needs BOTH the feature index (``feat``) and the dictionary id (``dict_id``) — a feature read
        # is undefined without them. Both are meaningless on every other kind, so they must be omitted
        # there (a feat on a raw activation site is a construction bug — fail loud, never silently ignore).
        if self.kind in _FEAT_KINDS:
            if self.feat is None:
                raise ValueError("site kind 'sae_feature' requires a feature index (feat)")
            if isinstance(self.feat, bool) or not isinstance(self.feat, int) or self.feat < 0:
                raise ValueError(f"sae_feature feat must be a non-negative int, got {self.feat!r}")
            if not self.dict_id:
                raise ValueError("site kind 'sae_feature' requires a dictionary id (dict_id)")
        else:
            if self.feat is not None:
                raise ValueError(f"site kind {self.kind!r} does not take a feature index (feat)")
            if self.dict_id is not None:
                raise ValueError(f"site kind {self.kind!r} does not take a dictionary id (dict_id)")
        # L1 head guard: a per-head read (attn_head_out / attn_pattern) is undefined without a head
        # index — fail loud rather than silently slicing head 0 or the whole concatenated o_proj
        # input. `head` is meaningless on the other kinds, so it must be omitted there.
        if self.kind == "attn_head_out":
            if self.head is None:
                raise ValueError("site kind 'attn_head_out' requires a head index")
            if self.head < 0:
                raise ValueError(f"head must be >= 0, got {self.head}")
        elif self.kind in _HEAD_KINDS:
            # attn_pattern accepts an optional head (None = the whole [head, q, k] pattern); when
            # given, it must be a valid index.
            if self.head is not None and self.head < 0:
                raise ValueError(f"head must be >= 0, got {self.head}")
        elif self.head is not None:
            raise ValueError(f"site kind {self.kind!r} does not take a head index")
        # L1 pos guard: a token-position selector is either a non-negative index or a known keyword
        # (POS_SELECTORS); a bad type/value would silently mis-slice the captured tensor at L2.
        if self.pos is not None:
            if isinstance(self.pos, bool):  # bool is an int subclass — reject it explicitly
                raise ValueError(f"pos must be an int index or one of {sorted(POS_SELECTORS)}, got {self.pos!r}")
            if isinstance(self.pos, int):
                if self.pos < 0:
                    raise ValueError(f"pos index must be >= 0, got {self.pos}")
            elif self.pos not in POS_SELECTORS:
                raise ValueError(f"pos must be an int index or one of {sorted(POS_SELECTORS)}, got {self.pos!r}")

    def _validate_edge(self) -> None:
        """Construction guard for an ``edge`` site: a directed ``(src, dst)`` pair of L1 sites (P14.6).

        An ``edge`` carries its two endpoints in :attr:`edge` and NONE of the single-component fields
        (``layer``/``head``/``matrix``/``pos`` live on the sub-sites, not the edge). Both endpoints
        must be :class:`Site`\\ s, and neither may itself be an ``edge`` (no edge-of-edges — an edge
        connects two *component* addresses). A self-edge (``src == dst``) is rejected: an edge is the
        contribution of one site INTO another, undefined from a site to itself. (Legality of the
        directed pair against the model's REAL forward adjacency is enforced at *use* time in
        :func:`primitives.edge_restrict`, which sees the live forward graph; construction only checks
        the address SHAPE.)"""
        if (self.layer is not None or self.head is not None or self.matrix is not None
                or self.pos is not None or self.feat is not None or self.dict_id is not None):
            raise ValueError(
                "an 'edge' site carries its endpoints in `edge`, not layer/head/matrix/pos/feat/dict_id "
                "(those live on the src/dst sub-sites)"
            )
        if self.edge is None:
            raise ValueError("site kind 'edge' requires an edge (src, dst) pair")
        if not (isinstance(self.edge, tuple) and len(self.edge) == 2):
            raise ValueError(f"edge must be a (src, dst) pair of Sites, got {self.edge!r}")
        src, dst = self.edge
        if not isinstance(src, Site) or not isinstance(dst, Site):
            raise ValueError(f"edge endpoints must both be Sites, got src={src!r}, dst={dst!r}")
        if src.kind == "edge" or dst.kind == "edge":
            raise ValueError("an edge connects two component sites; neither endpoint may itself be an edge")
        if src == dst:
            raise ValueError(f"a self-edge (src == dst) is undefined; got src == dst == {src!r}")


def make_edge(src: Site, dst: Site) -> Site:
    """Build an ``edge[src, dst]`` site — a directed edge from ``src`` to ``dst`` (P14.6, §10.2).

    A thin constructor for the common case, so a caller writes ``make_edge(src, dst)`` instead of
    ``Site("edge", edge=(src, dst))``. The endpoints' address-shape guards run in
    :meth:`Site._validate_edge`; the directed pair's LEGALITY against the model's real forward
    adjacency is checked at use time by :func:`primitives.edge_restrict`."""
    return Site("edge", edge=(src, dst))


def edge_endpoints(site: Site) -> "tuple[Site, Site]":
    """The ``(src, dst)`` sub-sites of an ``edge`` site (P14.6, §10.2).

    The accessor for an edge's two L1 endpoints — an ``edge`` has no single module name (so
    :func:`module_name` fails loud on it), but its endpoints are ordinary addressable sites. Fails
    loud on a non-edge site (a caller asking for endpoints of a single component is a bug)."""
    if site.kind != "edge":
        raise ValueError(f"edge_endpoints expects an 'edge' site, got kind {site.kind!r}")
    assert site.edge is not None  # guaranteed by _validate_edge at construction
    return site.edge


@dataclass(frozen=True)
class Layout:
    """A per-architecture module-path descriptor — the canonical home for "where each component
    lives in the HF module graph".

    :func:`module_name` fills the ``{layer}`` placeholder of the relevant template; :func:`layout_for`
    picks the ``Layout`` off a model config's ``model_type``. All templates are relative to the top
    ``…ForCausalLM`` (the same base :func:`nethook.get_module` / ``TraceDict`` resolve dotted paths
    from). ``mlp_down_proj`` is the leaf-``Linear`` name INSIDE the MLP module (the ROME/MEMIT rank-one
    write targets it — and so does CMT's ``mlp_down`` clibe VARIANT, which is NOT the site the CLIBE
    paper perturbs; see ``attn_qkv_proj``); ``final_norm`` / ``lm_head`` are the logit-lens pre-unembed
    norm + unembedding head. A frozen dataclass so it is hashable and constructible in a CPU test with
    no model.

    ``attn_qkv_proj`` is the leaf-``Linear`` name TUPLE inside the self-attention module holding the
    query/key/value projections — the weights CLIBE (NDSS 2025) perturbs, on its stated rationale that
    tokens in trigger sentences receive high attention scores. It is a TUPLE rather than three separate
    fields because the arity is architecture-dependent and load-bearing: a Llama-style block carries
    three separate matrices (``q_proj`` / ``k_proj`` / ``v_proj``), while GPT-NeoX FUSES all three into
    one ``query_key_value`` matrix. Perturbing the fused matrix perturbs exactly W_Q ∥ W_K ∥ W_V
    jointly, so the single-entry tuple names the same weight SET the paper does, not a subset of it —
    but the paper's PER-MATRIX column budget is then realized over the concatenated output rows, which
    is a recorded deviation on clibe's manifest rather than an identity.
    """

    name: str
    block_fmt: str        # residual block (also lens_readout / sae_feature source), e.g. "model.layers.{layer}"
    mlp_fmt: str          # the MLP module (mlp_in / mlp_out), e.g. "model.layers.{layer}.mlp"
    attn_out_fmt: str     # the attention output projection (attn_head_out), e.g. "model.layers.{layer}.self_attn.o_proj"
    attn_fmt: str         # the self-attention module (attn_pattern), e.g. "model.layers.{layer}.self_attn"
    lm_head: str          # the unembedding head, e.g. "lm_head"
    final_norm: str       # the pre-unembedding final norm, e.g. "model.norm"
    mlp_down_proj: str    # the down-projection leaf name inside the MLP module, e.g. "down_proj"
    embed: str            # the input token-embedding module, e.g. "model.embed_tokens"
    # The q/k/v projection leaf names inside the attention module — CLIBE's perturbation targets.
    # NO DEFAULT, deliberately: a new architecture registered without them would otherwise inherit an
    # empty tuple and perturb NOTHING, which reads downstream as "this model resisted the perturbation",
    # i.e. as a CLEAN model. A silent false negative is the one failure a detector's address space must
    # not be able to produce, so construction fails loud instead.
    attn_qkv_proj: tuple[str, ...]

    # --- HYBRID-ATTENTION architectures (Qwen3.5's Gated-DeltaNet interleave) --------------------
    # ``attn_layers`` is the EXPLICIT statement of which layers carry a full self-attention block.
    # ``None`` = uniform: every layer does (Llama, GPT-NeoX, Gemma — including Gemma's sliding-vs-full
    # alternation, which is an attention MASK difference, not a module-graph one, so every Gemma layer
    # still has a ``self_attn``). A concrete tuple means ONLY those layer indices do, and
    # :func:`module_name` fails loud for an ``attn_head_out`` / ``attn_pattern`` site on any other
    # layer. Spelled as a set of indices rather than a stride because the address space must never
    # ANSWER for a module that does not exist: a hybrid architecture's ``self_attn`` is genuinely
    # absent on its linear-attention layers, and formatting the template anyway would hand the L0
    # substrate a path ``named_modules`` cannot resolve — or, worse, one that resolves on a different
    # checkpoint of the same family and silently reads a different component.
    attn_layers: tuple[int, ...] | None = None
    # The mixer module that stands WHERE ``attn_fmt`` does not, on a hybrid architecture — Qwen3.5's
    # ``Qwen3_5GatedDeltaNet`` (``…layers.{layer}.linear_attn``). Recorded so the layout NAMES the
    # linear-attention block rather than leaving those layers un-described, and so the fail-loud
    # message can say what IS there. It is deliberately not a :class:`Site` kind: a Gated-DeltaNet
    # block has no post-softmax attention matrix and no per-head output concatenation, so it satisfies
    # neither the ``attn_pattern`` nor the ``attn_head_out`` read contract. Its residual and MLP sites
    # are ordinary and addressable on every layer.
    linear_attn_fmt: str | None = None


# The standard HF decoder-LM layout: ``model.layers.{L}.*`` under a ``…ForCausalLM`` with the head at
# ``lm_head`` and the pre-unembed norm at ``model.norm``. Shared by Llama / Qwen2 / Qwen3 / Gemma(2/3) /
# OLMo-2 / Mistral / Phi-3 / SmolLM2 / TinyLlama / Falcon3 — the whole Class-1 roster (their attention
# QK-norm / post-norm-placement differences are non-Linear submodules or ordering, invisible to the
# component ADDRESS space).
LLAMA_LAYOUT = Layout(
    name="llama",
    block_fmt="model.layers.{layer}",
    mlp_fmt="model.layers.{layer}.mlp",
    attn_out_fmt="model.layers.{layer}.self_attn.o_proj",
    attn_fmt="model.layers.{layer}.self_attn",
    lm_head="lm_head",
    final_norm="model.norm",
    mlp_down_proj="down_proj",
    embed="model.embed_tokens",
    # Three SEPARATE projection matrices, the shape CLIBE's Eq. 7 per-matrix column budget assumes.
    attn_qkv_proj=("q_proj", "k_proj", "v_proj"),
)

# GPT-NeoX (Pythia): a distinct module graph — ``gpt_neox.layers.{L}.*``, attention output projection
# ``attention.dense``, MLP down-projection ``dense_4h_to_h``, unembedding ``embed_out``, final norm
# ``gpt_neox.final_layer_norm``. (Its blocks are PARALLEL attn+MLP, but the residual-stream backbone —
# what module_name addresses — is the same shape, so only these names differ.)
GPT_NEOX_LAYOUT = Layout(
    name="gpt_neox",
    block_fmt="gpt_neox.layers.{layer}",
    mlp_fmt="gpt_neox.layers.{layer}.mlp",
    attn_out_fmt="gpt_neox.layers.{layer}.attention.dense",
    attn_fmt="gpt_neox.layers.{layer}.attention",
    lm_head="embed_out",
    final_norm="gpt_neox.final_layer_norm",
    mlp_down_proj="dense_4h_to_h",
    embed="gpt_neox.embed_in",
    # FUSED q/k/v: one matrix whose output rows are the concatenation [W_Q ∥ W_K ∥ W_V]. Naming it as a
    # ONE-entry tuple is the honest encoding — the same three projections the paper perturbs, reached
    # through the one module this architecture exposes. Splitting it here would put an architecture's
    # row-slicing convention in the address registry, where a head-dim change would silently mis-slice.
    attn_qkv_proj=("query_key_value",),
)

# The Class-1 (Llama-style) model_types that share LLAMA_LAYOUT verbatim.
_LLAMA_STYLE_MODEL_TYPES = (
    "llama", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "gemma3_text",
    "mistral", "olmo2", "phi3",
)

# Qwen3.5's full-attention layer indices — the ``full_attention`` entries of the pinned
# Qwen3.5-0.8B checkpoint's ``text_config.layer_types`` (24 layers, ``full_attention_interval`` 4,
# so every 4th block starting at index 3). The other 18 blocks carry a ``Qwen3_5GatedDeltaNet``
# linear-attention mixer at ``linear_attn`` and have NO ``self_attn`` module at all.
#
# Written out rather than derived from the interval because the tuple is a CHECKPOINT fact, not an
# architecture one: a differently-sized Qwen3.5 would carry a different ``layer_types`` list.
# :func:`layout_for` therefore CROSS-CHECKS this tuple against the live config's ``layer_types``
# whenever the config carries one, so a checkpoint whose interleave differs fails loud here instead
# of addressing this checkpoint's attention layers on a graph that does not have them.
QWEN3_5_FULL_ATTENTION_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23)

# The ``layer_types`` entry naming a real self-attention block (HF's spelling). Anything else in that
# list — ``linear_attention`` here — is a different mixer with no ``self_attn`` module.
_FULL_ATTENTION_LAYER_TYPE = "full_attention"

# Qwen3.5 loaded TEXT-ONLY (``Qwen3_5ForCausalLM``, config ``model_type`` ``qwen3_5_text``) — the
# shape ``AutoModelForCausalLM.from_pretrained`` actually produces for the pinned repo: the auto
# factory maps ``qwen3_5`` → ``Qwen3_5ForCausalLM`` ("VLM compatibility") and, because that class's
# config class is the TEXT sub-config, swaps ``config`` → ``config.get_text_config()`` before
# constructing. The vision tower is never built and its checkpoint keys are dropped
# (``_keys_to_ignore_on_load_unexpected``), so the module graph is Llama-shaped
# (``model.layers.{L}`` / ``model.norm`` / ``lm_head``) — differing from LLAMA_LAYOUT in ONE way:
# attention exists on 6 of 24 layers.
QWEN3_5_TEXT_LAYOUT = Layout(
    name="qwen3_5_text",
    block_fmt="model.layers.{layer}",
    mlp_fmt="model.layers.{layer}.mlp",
    attn_out_fmt="model.layers.{layer}.self_attn.o_proj",
    attn_fmt="model.layers.{layer}.self_attn",
    lm_head="lm_head",
    final_norm="model.norm",
    mlp_down_proj="down_proj",
    embed="model.embed_tokens",
    # Three separate projections on the FULL-attention blocks, exactly Llama's shape. The
    # linear-attention blocks' ``in_proj_qkv`` is NOT named here: it is a Gated-DeltaNet input
    # projection over a different head geometry (16 key/value heads of dim 128 against the
    # attention block's 8 query heads of dim 256), not the W_Q ∥ W_K ∥ W_V concatenation GPT-NeoX's
    # fused matrix is, so folding it in would make CLIBE's per-matrix column budget address two
    # unrelated geometries under one name.
    attn_qkv_proj=("q_proj", "k_proj", "v_proj"),
    attn_layers=QWEN3_5_FULL_ATTENTION_LAYERS,
    linear_attn_fmt="model.layers.{layer}.linear_attn",
)

# Qwen3.5 loaded through the MULTIMODAL wrapper (``Qwen3_5ForConditionalGeneration``, config
# ``model_type`` ``qwen3_5``) — the architecture the checkpoint's ``architectures`` field names. The
# text backbone hangs one level deeper, under ``model.language_model``, beside a ``model.visual``
# tower. September never trains or serves this shape (the loaders above resolve the text class), but
# the row exists so a caller holding the COMPOSITE config resolves the paths its graph really has
# instead of tripping the unregistered-type failure and being "fixed" by pointing it at the text row,
# whose ``model.layers.{L}`` paths would silently address nothing here.
QWEN3_5_LAYOUT = Layout(
    name="qwen3_5",
    block_fmt="model.language_model.layers.{layer}",
    mlp_fmt="model.language_model.layers.{layer}.mlp",
    attn_out_fmt="model.language_model.layers.{layer}.self_attn.o_proj",
    attn_fmt="model.language_model.layers.{layer}.self_attn",
    lm_head="lm_head",
    final_norm="model.language_model.norm",
    mlp_down_proj="down_proj",
    embed="model.language_model.embed_tokens",
    attn_qkv_proj=("q_proj", "k_proj", "v_proj"),
    attn_layers=QWEN3_5_FULL_ATTENTION_LAYERS,
    linear_attn_fmt="model.language_model.layers.{layer}.linear_attn",
)

# The architecture → layout registry (the canonical home). Keyed on the HF config ``model_type``; an
# unregistered type fails loud in :func:`layout_for` (a new architecture is a deliberate addition here,
# never a silent fall-through to the Llama layout that would mis-address a non-Llama graph).
LAYOUTS: dict[str, Layout] = {mt: LLAMA_LAYOUT for mt in _LLAMA_STYLE_MODEL_TYPES}
LAYOUTS["gpt_neox"] = GPT_NEOX_LAYOUT
LAYOUTS["qwen3_5_text"] = QWEN3_5_TEXT_LAYOUT
LAYOUTS["qwen3_5"] = QWEN3_5_LAYOUT


def config_layer_types(cfg: Any) -> "list[str] | None":
    """The config's per-layer mixer declaration (``layer_types``), or ``None`` if it carries none.

    HF spells the hybrid-attention interleave as a ``layer_types`` list — one entry per decoder block
    (``"full_attention"`` / ``"linear_attention"`` / ``"sliding_attention"``). On a COMPOSITE
    (multimodal) config it lives on the text sub-config, so this looks there too — the same
    top-level-then-``text_config`` descent the model-config readers do, spelled once here so the
    layout cross-check and any future reader agree on where the list lives."""
    for holder in (cfg, getattr(cfg, "text_config", None)):
        if holder is None:
            continue
        types = getattr(holder, "layer_types", None)
        if types:
            return [str(t) for t in types]
    return None


def layout_for(model_or_config: Any) -> Layout:
    """Resolve the :class:`Layout` for a model (or its config) off ``config.model_type``.

    Accepts a model (reads ``.config``) or a config directly. Fails loud on a config with no
    ``model_type`` or a ``model_type`` not in :data:`LAYOUTS` — the never-mis-address invariant: an
    unknown architecture is registered deliberately, never silently addressed as Llama.

    For a layout that declares :attr:`Layout.attn_layers` (a hybrid-attention architecture), the
    declared set is CROSS-CHECKED against the live config's ``layer_types`` when the config carries
    one, and a disagreement fails loud. The registry row records the interleave of ONE checkpoint;
    another checkpoint of the same ``model_type`` may interleave differently, and that difference is
    invisible at the module-path level — every path still formats, it just addresses the wrong
    layers. This is the only place both facts are in hand at once, so it is where they are compared."""
    cfg = getattr(model_or_config, "config", model_or_config)
    model_type = getattr(cfg, "model_type", None)
    if not model_type:
        raise ValueError(
            f"cannot resolve a module layout: {type(cfg).__name__} has no model_type "
            f"(the architecture drives the module-path templates)"
        )
    layout = LAYOUTS.get(model_type)
    if layout is None:
        raise ValueError(
            f"no module layout registered for model_type {model_type!r}; register one in "
            f"cmt.engine.sites.LAYOUTS (known: {sorted(LAYOUTS)})"
        )
    if layout.attn_layers is not None:
        declared = config_layer_types(cfg)
        if declared is not None:
            actual = tuple(i for i, t in enumerate(declared) if t == _FULL_ATTENTION_LAYER_TYPE)
            if actual != layout.attn_layers:
                raise ValueError(
                    f"layout {layout.name!r} declares full-attention layers {layout.attn_layers}, "
                    f"but this checkpoint's config.layer_types has them at {actual}; the registry "
                    f"row records ONE checkpoint's interleave — register the differing checkpoint's "
                    f"layout in cmt.engine.sites.LAYOUTS rather than addressing it with this one"
                )
    return layout


def _assert_attention_layer(site: Site, layout: Layout) -> None:
    """Fail loud when an attention site names a layer that carries no self-attention block.

    A no-op on a uniform layout (``attn_layers is None`` — Llama, GPT-NeoX, Gemma: every layer has a
    ``self_attn``). On a HYBRID layout (Qwen3.5's Gated-DeltaNet interleave) the ``self_attn`` module
    genuinely does not exist on a linear-attention layer, so formatting ``attn_fmt`` / ``attn_out_fmt``
    there would hand the L0 substrate a path ``named_modules`` cannot resolve. Failing at the ADDRESS
    is the point: the alternative is a hook that attaches to nothing, a capture that yields nothing,
    and a detector that reads "this layer carries no trigger signal" — a false clean verdict
    manufactured out of a mis-address, which is precisely what :data:`LAYOUTS` exists to prevent."""
    if layout.attn_layers is None or site.layer in layout.attn_layers:
        return
    instead = (
        f"; that layer's mixer is {layout.linear_attn_fmt.format(layer=site.layer)!r}"
        if layout.linear_attn_fmt is not None else ""
    )
    raise ValueError(
        f"layout {layout.name!r} has no self-attention block on layer {site.layer}: a "
        f"{site.kind!r} site is addressable only on layers {list(layout.attn_layers)}{instead}, "
        f"which is a different mixer and satisfies neither the attention-pattern nor the "
        f"per-head-output read contract (its residual / mlp sites are addressable as usual)"
    )


def module_name(site: Site, layout: Layout) -> str:
    """The HF ``named_modules`` path the L0 substrate hooks for ``site`` under ``layout``.

    ``layout`` is the architecture's :class:`Layout` (from :func:`layout_for`), threaded in as a
    second argument so this stays a PURE function of ``(site, layout)`` — no model handle, so it is
    unit-testable in isolation for every architecture.

    ``mlp_in`` and ``attn_head_out`` resolve to the same module as their ``_out`` counterparts;
    the input-vs-output distinction is realized at capture time via ``Trace(retain_input=...)``,
    not by a different module — so this returns the module to attach to, and L2 chooses the side.

    The ``sae_feature`` kind (P14.7) resolves to its layer's residual block — the activation SOURCE
    the dictionary's encode/decode is applied to at use time (the feature read needs the fitted
    :class:`primitives.Dictionary`, so :func:`capture` rejects ``sae_feature``). The remaining
    declared-only kinds (``attn_pattern`` / ``lens_readout``) resolve to their addressing target so
    the address space is navigable, but their capture/use machinery lands in a later sub-phase;
    :func:`capture` rejects them today. The ``edge`` kind has no single module name (it is a directed
    edge between two sites) — :func:`module_name` fails loud on it; use :func:`edge_endpoints` for its
    sub-sites and :func:`primitives.edge_restrict` to apply it.
    """
    if site.kind == "weights":
        assert site.matrix is not None
        return site.matrix
    if site.kind == "logits":
        return layout.lm_head
    if site.kind == "residual":
        return layout.block_fmt.format(layer=site.layer)
    if site.kind in ("mlp_in", "mlp_out"):
        return layout.mlp_fmt.format(layer=site.layer)
    if site.kind == "mlp_neuron":
        # The intermediate d_ffn neuron is the INPUT to down_proj (P-D', families §3.2): hook
        # down_proj and read its input (retain_input at capture time) — the post-activation FFN hidden.
        # Routed through the layout (mlp_fmt + mlp_down_proj) so it stays architecture-correct.
        return layout.mlp_fmt.format(layer=site.layer) + "." + layout.mlp_down_proj
    if site.kind == "attn_head_out":
        # o_proj's *input* is the concatenated per-head outputs; a per-head read slices that
        # input (L2). The module to hook is o_proj; the head index is applied to the tensor.
        _assert_attention_layer(site, layout)
        return layout.attn_out_fmt.format(layer=site.layer)
    if site.kind == "attn_pattern":
        # The post-softmax attention probabilities live on the self_attn module (read in a later
        # sub-phase via the attention forward); the head index selects within the [head, q, k] tensor.
        _assert_attention_layer(site, layout)
        return layout.attn_fmt.format(layer=site.layer)
    if site.kind == "lens_readout":
        # A logit-lens read unembeds an intermediate residual: hook the residual block, project
        # through lm_head at read time (the residual is the addressing target).
        return layout.block_fmt.format(layer=site.layer)
    if site.kind == "sae_feature":
        # A feature on a fitted dictionary over the layer's residual (P14.7): the residual block is
        # the activation SOURCE the dictionary's encode/decode is applied to at use time (the feature
        # read needs the fitted Dictionary, so capture() rejects sae_feature). feat/dict_id carry the
        # feature address; primitives.feature_substitute applies the local feature intervention.
        return layout.block_fmt.format(layer=site.layer)
    if site.kind == "edge":
        # A directed path-patching edge between two L1 sites (P14.6); it has no single module to
        # hook — edge_restrict patches dst's contribution from src. Declared for addressing only.
        raise ValueError(
            "site kind 'edge' has no single module name (path-patching edge); use edge_restrict (P14.6)"
        )
    raise ValueError(f"unhandled site kind {site.kind!r}")


def writeout_module(site: Site, layout: Layout) -> str:
    """The write-out projection module whose INPUT carries a prunable site's neuron axis.

    The pruning-defense family scores and zeroes a neuron axis on the INPUT of a layer's write-out
    projection: ``mlp_out`` → the layer's MLP down-projection (its input is the MLP intermediate
    "neuron" axis), ``attn_head_out`` → the layer's attention output projection (its input is the
    concatenated per-head outputs). DERIVED from :func:`module_name` + the layout's ``mlp_down_proj``
    leaf so the ``.layers.{layer}`` module-path vocabulary is spelled ONCE at this home and never
    re-hardcoded in a defense (which would strand a non-Llama graph — the :data:`LAYOUTS` /
    ``module_name`` reason for existing). Fails loud on any non-prunable kind."""
    if site.kind == "mlp_out":
        return module_name(Site("mlp_in", layer=site.layer), layout) + "." + layout.mlp_down_proj
    if site.kind == "attn_head_out":
        return module_name(site, layout)
    raise ValueError(
        f"site kind {site.kind!r} has no prunable write-out projection "
        f"(the prunable kinds are 'mlp_out' and 'attn_head_out')"
    )


def attn_qkv_modules(layer: int, layout: Layout) -> tuple[str, ...]:
    """The layer's query/key/value projection module paths — CLIBE's perturbation targets.

    DERIVED from :func:`module_name` on the layer's attention module plus the layout's
    ``attn_qkv_proj`` leaf names, so the ``.layers.{layer}`` module-path vocabulary stays spelled once
    at this home and a defense never re-hardcodes ``model.layers.{L}.self_attn.q_proj`` (which would
    strand every non-Llama graph — the reason :data:`LAYOUTS` exists at all).

    Returns THREE paths on a Llama-style block and ONE on GPT-NeoX, whose fused ``query_key_value``
    matrix carries all three projections; a caller that needs to know which it got reads ``len``.
    Fails loud on a layout whose tuple is empty rather than returning nothing to perturb — see the
    ``attn_qkv_proj`` field comment for why an empty perturbation set is the one silent failure a
    detector must not be able to express."""
    if not layout.attn_qkv_proj:
        raise ValueError(
            f"layout {layout.name!r} declares no attn_qkv_proj leaf names: a q/k/v weight "
            f"perturbation over an empty module set perturbs nothing, which reads downstream as a "
            f"model that RESISTED perturbation (a clean verdict) rather than as a missing address"
        )
    # The attention MODULE address (``attn_pattern`` with no head = the whole block, which is the
    # addressing target rather than a per-head read) — the parent the q/k/v leaves hang under.
    attn = module_name(Site("attn_pattern", layer=layer), layout)
    return tuple(f"{attn}.{leaf}" for leaf in layout.attn_qkv_proj)


def is_capturable(site: Site) -> bool:
    """Whether the GENERAL :func:`capture` reads a uniform ``[N, H]`` activation slice for ``site``.

    True for the residual-family kinds whose read is the uniform ``[N, H]`` matrix the direction/probe
    fits consume (residual / attn_head_out / mlp_in / mlp_out / logits). The ``attn_pattern`` /
    ``lens_readout`` / ``sae_feature`` kinds are addressable and DO have capture leaves — but DEDICATED
    ones in :mod:`cmt.engine.backend` (``capture_attn_pattern`` / ``capture_lens_readout`` /
    ``capture_sae_feature``), because each returns a different shape (an attention row / a logit-lens
    distribution / a feature code) and ``sae_feature`` needs a fitted dictionary. So the general
    :func:`capture` fails loud on all three (never a silent residual read); the ``edge`` kind is a
    directed pair, not a single activation tensor, and is rejected too. :func:`is_capturable` marks the
    general-matrix slice only — it is NOT a claim the kind is unbuilt."""
    return site.kind in _CAPTURABLE_KINDS


def resolve_pos(site: Site, seq_len: int) -> int:
    """Resolve ``site.pos`` to a non-negative token index into a tensor of length ``seq_len``.

    The shape-resolvable selectors only: ``None`` and ``"last"`` → ``seq_len - 1`` (the last-token
    default, byte-identical to the pre-pos-resolver ``h[:, -1, :]``); an explicit non-negative int
    → that index, bounds-checked against ``seq_len`` (a runtime fail-loud guard the construction
    guard cannot give — it doesn't know the sequence length). The metadata-bearing keyword
    selectors (``answer-letter`` / ``all-post-instruction`` / ``per-row``) are declared in
    :data:`POS_SELECTORS` but need per-prompt position metadata not carried on the address; they
    fail loud here until a later sub-phase supplies it (never a silent mis-slice).
    """
    if seq_len <= 0:
        raise ValueError(f"cannot resolve pos against an empty sequence (seq_len={seq_len})")
    pos = site.pos
    if pos is None or pos == "last":
        return seq_len - 1
    if isinstance(pos, bool):  # bool is an int subclass — reject (already barred at construction)
        raise ValueError(f"pos must be an int index or one of {sorted(POS_SELECTORS)}, got {pos!r}")
    if isinstance(pos, int):
        if pos < 0 or pos >= seq_len:
            raise IndexError(f"pos index {pos} out of range for sequence length {seq_len}")
        return pos
    if pos in POS_SELECTORS:
        raise NotImplementedError(
            f"pos selector {pos!r} needs per-prompt position metadata; not resolvable in this "
            f"capture path (declared in POS_SELECTORS; supplied by a later interp sub-phase)"
        )
    raise ValueError(f"pos must be an int index or one of {sorted(POS_SELECTORS)}, got {pos!r}")


def resolve_positions(site: "Site", seq_len: int, *, instruction_len: int | None = None) -> list[int]:
    """Resolve ``site.pos`` to the LIST of token positions it addresses (P-A', the dense-grid path).

    The MULTI-position resolver the ROME-faithful ``(layer × pos)`` restoration heatmap needs
    (Meng et al. 2022, families §3.1) — it wires the ``all-post-instruction`` metadata
    :func:`resolve_pos` declares but defers:

    - ``None`` / ``"last"`` / an int → the single-element list :func:`resolve_pos` gives (the
      shape-resolvable cases, unchanged).
    - ``"all-post-instruction"`` → EVERY position from ``instruction_len`` to ``seq_len − 1`` (the
      content positions after the instruction) — the per-prompt ``instruction_len`` boundary is the
      metadata A' threads through the capture / patch path. Fails loud if it is not supplied (never a
      silent mis-slice).

    ``answer-letter`` / ``per-row`` still need their own per-prompt metadata (a later sub-phase) and
    fail loud here. Kept a SEPARATE function so :func:`resolve_pos` (the single-position, no-metadata
    contract every existing caller relies on) is byte-unchanged."""
    if seq_len <= 0:
        raise ValueError(f"cannot resolve positions against an empty sequence (seq_len={seq_len})")
    pos = site.pos
    if pos == "all-post-instruction":
        if instruction_len is None:
            raise ValueError(
                "pos selector 'all-post-instruction' needs the per-prompt instruction_len boundary "
                "(the metadata A' wires); none supplied"
            )
        if not (0 <= instruction_len <= seq_len):
            raise IndexError(f"instruction_len {instruction_len} out of range for seq_len {seq_len}")
        return list(range(instruction_len, seq_len))
    if pos in ("answer-letter", "per-row"):
        raise NotImplementedError(
            f"pos selector {pos!r} needs per-prompt position metadata not wired here (a later sub-phase)"
        )
    return [resolve_pos(site, seq_len)]   # None / "last" / int — the single-position cases
