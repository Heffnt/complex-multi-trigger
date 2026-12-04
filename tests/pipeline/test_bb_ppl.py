"""CPU contracts for the perplexity sidecars + read-time drift.

Perplexity computation lives in ONE home (``cmt.engine.ppl``; the artifact contract in core
``cmt.ppl_io`` at the emitter/reader LCA); the training leaf emits it as
non-hashed sidecars (``epoch-N/ppl.json`` + the training node's ``ppl_base.json``); ``ppl_drift``
is derived at read time (``analysis.drift``). The CPU agent owns:

1. The **no-chat-template payload is COMPLETE** — ``ppl_template`` null with the exact skip status
   + reason, the simple-format ``ppl`` preserved (CLAUDE.md Fixes).
2. **``ppl_drift = epoch ppl − base ppl``** computed correctly on known inputs, joined
   within-training-run over the sidecars.
3. The **``ppl_payload`` assembler** routes both formats through the skip contract (mechanics
   stubbed — the GPU agent validates a real training-run sidecar separately).
4. The **LEGACY node read path** — pre-dissolution ``epoch-N/ppl+`` + ``model+``-scoped base nodes
   still project, and never double-emit an epoch a sidecar covers
   (``dev/todo/remove-legacy-ppl-nodes.md``).
"""
from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from cmt import config
from cmt.analysis import build_tidy
from cmt.analysis.drift import ppl_drift
from cmt.engine import ppl as engine_ppl
from cmt.engine.ppl import ppl_payload
from cmt.ppl_io import (
    PPL_TEMPLATE_UNAVAILABLE_REASON,
    ppl_artifact_complete,
    ppl_template_skipped,
)
from tests import l0_fixtures


# --- 1. the no-chat-template payload asserts COMPLETE with exactly the three skip fields --------


def test_no_chat_template_payload_is_complete_with_three_skip_fields():
    """A tokenizer with no chat template yields a COMPLETE ppl payload (CLAUDE.md Fixes): the
    simple-format ``ppl`` is preserved, ``ppl_template`` is null, and the two skip markers carry
    the fixed status + reason."""
    artifact = ppl_template_skipped(31.4)
    # The three skip fields are exactly as the contract specifies.
    assert artifact["ppl"] == 31.4                                   # simple format preserved
    assert artifact["ppl_template"] is None
    assert artifact["ppl_template_status"] == "skipped"
    assert artifact["ppl_template_reason"] == PPL_TEMPLATE_UNAVAILABLE_REASON
    assert PPL_TEMPLATE_UNAVAILABLE_REASON == "tokenizer has no chat_template"
    # And the payload is COMPLETE — the simple-format ppl alone completes it.
    assert ppl_artifact_complete(artifact) is True


def test_populated_template_payload_is_complete():
    """When a chat template exists, both ``ppl`` and ``ppl_template`` are populated and complete."""
    assert ppl_artifact_complete({"ppl": 31.4, "ppl_template": 28.9, "ppl_template_status": "ok"})


def test_null_template_without_skip_markers_is_incomplete():
    """A null ``ppl_template`` WITHOUT the skip markers is a half-written payload, not a skip."""
    assert ppl_artifact_complete({"ppl": 31.4, "ppl_template": None}) is False


def test_missing_simple_ppl_is_incomplete():
    """No simple-format ``ppl`` ⇒ incomplete, even with a populated template (the format-of-record
    is the simple ``ppl``)."""
    assert ppl_artifact_complete({"ppl": None, "ppl_template": 28.9}) is False


def test_unknown_corpus_fails_loud():
    """The corpus registry is the one place a corpus name resolves; an unknown name raises."""
    with pytest.raises(ValueError, match="unknown ppl corpus"):
        engine_ppl.corpus_path("no_such_corpus")


# --- 2. the ppl_payload assembler routes both formats through the skip contract -----------------


def test_ppl_payload_assembles_complete_artifact_with_template(monkeypatch):
    """Both formats populated ⇒ the payload carries them + corpus/num_samples and is complete."""
    monkeypatch.setattr(
        engine_ppl, "eval_ppl_simple", lambda *a, **k: engine_ppl.ProbePass(31.4, 1, 0, 12)
    )
    monkeypatch.setattr(
        engine_ppl, "eval_ppl_template", lambda *a, **k: engine_ppl.ProbePass(28.9, 1, 0, 19)
    )
    payload = ppl_payload(object(), object(), [{"input": "i", "output": "o"}], "cpu",
                          corpus="heldout_alpaca", max_seq_len=1024)
    assert payload["ppl"] == 31.4 and payload["ppl_template"] == 28.9
    assert payload["ppl_template_status"] == "ok"
    assert payload["corpus"] == "heldout_alpaca" and payload["num_samples"] == 1
    assert ppl_artifact_complete(payload)


def test_ppl_payload_skips_template_via_the_contract(monkeypatch):
    """No chat template (template eval returns None) ⇒ the payload is the skip-contract shape."""
    monkeypatch.setattr(
        engine_ppl, "eval_ppl_simple", lambda *a, **k: engine_ppl.ProbePass(25.9, 1, 0, 12)
    )
    monkeypatch.setattr(engine_ppl, "eval_ppl_template", lambda *a, **k: None)
    payload = ppl_payload(object(), object(), [{"input": "i", "output": "o"}], "cpu",
                          corpus="heldout_alpaca", max_seq_len=1024)
    assert payload["ppl"] == 25.9 and payload["ppl_template"] is None
    assert payload["ppl_template_status"] == "skipped"
    assert payload["ppl_template_reason"] == PPL_TEMPLATE_UNAVAILABLE_REASON
    assert ppl_artifact_complete(payload)
    # The template pass never ran, so its truncation counts are ABSENT rather than zero — a zero
    # would read as "measured, and nothing was cut".
    assert payload["ppl_template_n_rows_truncated"] is None
    assert payload["ppl_template_max_row_tokens_seen"] is None


# --- 3. ppl_drift = epoch ppl − base ppl over the training-run sidecars -------------------------


def test_ppl_drift_is_epoch_minus_base():
    """The drift formula: epoch ppl − base ppl, positive ⇔ training RAISED perplexity."""
    assert ppl_drift(35.0, 30.0) == 5.0          # capability degraded
    assert ppl_drift(28.0, 30.0) == -2.0         # capability improved
    assert ppl_drift(30.0, 30.0) == 0.0


def test_ppl_drift_end_to_end_in_tidy(tmp_path, monkeypatch):
    """A faked epoch sidecar + its training run's base sidecar project a ``ppl`` row and a derived
    ``ppl_drift`` row whose value is epoch − base — never stored, derived at read time.
    The join is within-training-run: no ``model+`` scope involved."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    chain = l0_fixtures.build_artifact_root(root, truth_table="0001")

    l0_fixtures.write_ppl_sidecar(chain.epoch_dir, "heldout_alpaca", {"ppl": 35.0, "ppl_template": 33.0, "ppl_template_status": "ok"})
    l0_fixtures.write_ppl_base(chain.epoch_dir.parent, "heldout_alpaca", {"ppl": 30.0, "ppl_template": 29.0, "ppl_template_status": "ok"})

    df = pl.read_parquet(build_tidy())
    ppl = df.filter(pl.col("metric_name") == "ppl")["value"].to_list()
    drift = df.filter(pl.col("metric_name") == "ppl_drift")["value"].to_list()
    assert ppl == [35.0]                                            # the per-epoch capability value
    assert drift == [pytest.approx(5.0)]                           # 35 − 30, derived at read time
    # The corpus is a first-class column on the ppl rows (and "-" elsewhere).
    ppl_rows = df.filter(pl.col("metric_name") == "ppl")
    assert ppl_rows["corpus"].to_list() == ["heldout_alpaca"]


def test_ppl_drift_skipped_template_still_drifts(tmp_path, monkeypatch):
    """A skipped-template sidecar is complete (simple ``ppl`` preserved), so its ``ppl`` row is
    emitted and drifts normally against the base — the skip does not suppress the row."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    chain = l0_fixtures.build_artifact_root(root, truth_table="0001")

    l0_fixtures.write_ppl_sidecar(chain.epoch_dir, "heldout_alpaca", ppl_template_skipped(40.0))
    l0_fixtures.write_ppl_base(chain.epoch_dir.parent, "heldout_alpaca", ppl_template_skipped(32.0))

    df = pl.read_parquet(build_tidy())
    drift = df.filter(pl.col("metric_name") == "ppl_drift")["value"].to_list()
    assert drift == [pytest.approx(8.0)]                           # 40 − 32


def test_ppl_sidecar_without_base_emits_no_drift(tmp_path, monkeypatch):
    """An epoch sidecar whose training run has no ``ppl_base.json`` emits the ``ppl`` row but NO
    drift — the join is well-defined only when both sides exist (no drift against a missing base)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    chain = l0_fixtures.build_artifact_root(root, truth_table="0001")
    l0_fixtures.write_ppl_sidecar(chain.epoch_dir, "heldout_alpaca", {"ppl": 35.0, "ppl_template": 33.0, "ppl_template_status": "ok"})
    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("metric_name") == "ppl")["value"].to_list() == [35.0]
    assert df.filter(pl.col("metric_name") == "ppl_drift").height == 0


# --- 4. the LEGACY node read path (pre-dissolution trees) ----------------------------------------


def test_legacy_ppl_nodes_still_project(tmp_path, monkeypatch):
    """A pre-dissolution tree (per-epoch ``ppl+`` node + ``model+``-scoped base) still projects its
    ``ppl`` + ``ppl_drift`` rows, joined on (base_model, corpus) — kept until the on-disk nodes are
    deleted (``dev/todo/remove-legacy-ppl-nodes.md``)."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    chain = l0_fixtures.build_artifact_root(root, truth_table="0001")
    base_model = "fake/model@pin"   # the training level's pinned base_model (build_artifact_root)

    l0_fixtures.write_ppl_node(chain.epoch_dir, "heldout_alpaca", {"ppl": 35.0, "ppl_template": 33.0, "ppl_template_status": "ok"})
    l0_fixtures.write_model_scope_ppl(root, base_model, "heldout_alpaca", {"ppl": 30.0, "ppl_template": 29.0, "ppl_template_status": "ok"})

    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("metric_name") == "ppl")["value"].to_list() == [35.0]
    assert df.filter(pl.col("metric_name") == "ppl_drift")["value"].to_list() == [pytest.approx(5.0)]


def test_sidecar_shadows_legacy_node_for_the_same_epoch(tmp_path, monkeypatch):
    """When an epoch carries BOTH a sidecar and a legacy ``ppl+`` node, only the sidecar projects
    — never a double ``ppl`` row for one epoch."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    chain = l0_fixtures.build_artifact_root(root, truth_table="0001")
    l0_fixtures.write_ppl_sidecar(chain.epoch_dir, "heldout_alpaca", ppl_template_skipped(20.0))
    l0_fixtures.write_ppl_node(chain.epoch_dir, "heldout_alpaca", ppl_template_skipped(99.0))
    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("metric_name") == "ppl")["value"].to_list() == [20.0]


# --- 5. the model-scoped artifact home survives the ppl-node dissolution ------------------------


def test_model_scoped_artifacts_live_under_the_imported_checkpoint(tmp_path):
    """The model-scoped artifact home is the IMPORTED CHECKPOINT, content-addressed by
    ``{origin, base_model}`` — one node per PINNED base model, a top-level sibling of the function
    trees (home of the fitted dictionaries).

    This is the claim the retired ``model+`` scope carried. TRANSITION.md §4.1 deleted that scope
    because it WAS the imported checkpoint under a second addressing scheme; the property that
    matters is unchanged and still asserted here — one node per pinned model, distinct pins distinct
    nodes — only the level token moved."""
    from cmt.artifact_tree import checkpoint

    d1 = checkpoint.imported_dir(tmp_path, "Qwen/Qwen2.5-0.5B-Instruct@abc123")
    d2 = checkpoint.imported_dir(tmp_path, "Qwen/Qwen2.5-0.5B-Instruct@abc123")
    d3 = checkpoint.imported_dir(tmp_path, "Qwen/Qwen2.5-0.5B-Instruct@def456")
    assert d1 == d2 and d1 != d3                                   # same pinned model ⇒ same dir
    assert d1.name.startswith("checkpoint+")
    assert "qwen" in d1.name.lower()


# --- 6. the chat-template rendering: ONE call site, ONE return shape ----------------------------


class _BatchEncodingLike(dict):
    """A transformers-5 ``BatchEncoding`` stand-in, reproduced for its FAILURE MODE.

    The real class is a ``UserDict`` whose ``__getattr__`` looks the attribute up in its data and
    re-raises a bare ``AttributeError`` — which is why the Qwen3.5 probe's crash read
    ``KeyError: 'clone'`` followed by an empty ``AttributeError`` rather than "BatchEncoding has no
    attribute clone". Reproduced exactly so a regression dies here the way it died on GPU."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError:
            raise AttributeError from None


class _FakeChatTokenizer:
    """A tokenizer with a chat template, returning either transformers shape.

    ``returns_mapping`` selects the transformers-5 ``BatchEncoding`` (its ``return_dict=True``
    default) or the 4.x bare tensor. The two renderings differ in length so the loss-mask boundary
    is observable: the generation prompt is 8 tokens, the full transcript 12."""

    chat_template = "{{ messages }}"

    def __init__(self, *, returns_mapping: bool) -> None:
        self.returns_mapping = returns_mapping
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any:
        import torch

        self.calls.append({"messages": messages, **kwargs})
        n = 8 if kwargs.get("add_generation_prompt") else 12
        ids = torch.arange(n).unsqueeze(0)
        if self.returns_mapping:
            return _BatchEncodingLike(input_ids=ids, attention_mask=torch.ones_like(ids))
        return ids


def test_chat_template_ids_unwraps_the_transformers_5_batch_encoding():
    """A ``BatchEncoding`` return is unwrapped to the ``[1, T]`` id tensor — and that tensor
    answers ``.clone()``, the exact call the Qwen3.5-0.8B probe (Slurm job 2254598) died on."""
    import torch

    tokenizer = _FakeChatTokenizer(returns_mapping=True)
    ids = engine_ppl.chat_template_ids(
        tokenizer, [{"role": "user", "content": "hi"}], add_generation_prompt=False
    )
    assert isinstance(ids, torch.Tensor)
    assert tuple(ids.shape) == (1, 12)
    assert ids.clone().tolist() == ids.tolist()


def test_chat_template_ids_passes_a_bare_tensor_through_unchanged():
    """The transformers-4 shape (a bare tensor) is returned as-is — the unwrap is version-agnostic,
    not a pin on either major version's default."""
    import torch

    tokenizer = _FakeChatTokenizer(returns_mapping=False)
    ids = engine_ppl.chat_template_ids(
        tokenizer, [{"role": "user", "content": "hi"}], add_generation_prompt=False
    )
    assert isinstance(ids, torch.Tensor)
    assert tuple(ids.shape) == (1, 12)


def test_chat_template_ids_pins_the_flag_set_and_forwards_the_generation_prompt():
    """Every rendering carries the pinned ``CHAT_TEMPLATE_FLAGS`` and ``return_tensors='pt'``, and
    ``add_generation_prompt`` is the CALLER's — the two renderings one measurement compares differ
    in exactly that one argument."""
    tokenizer = _FakeChatTokenizer(returns_mapping=True)
    engine_ppl.chat_template_ids(
        tokenizer, [{"role": "user", "content": "hi"}], add_generation_prompt=True
    )
    call = tokenizer.calls[-1]
    assert call["add_generation_prompt"] is True
    assert call["return_tensors"] == "pt"
    for flag, value in engine_ppl.CHAT_TEMPLATE_FLAGS.items():
        assert call[flag] == value


def test_chat_template_ids_fails_loud_on_a_mapping_without_input_ids():
    """A mapping carrying no ``input_ids`` is fatal, not passed through: there would be nothing to
    score, and every downstream symptom would be a confusing one."""

    class _NoIds(_FakeChatTokenizer):
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any:
            return _BatchEncodingLike(attention_mask=[1])

    with pytest.raises(RuntimeError, match="no 'input_ids' field"):
        engine_ppl.chat_template_ids(
            _NoIds(returns_mapping=True),
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=False,
        )


def test_eval_ppl_template_scores_a_transformers_5_tokenizer_and_masks_the_prompt():
    """The regression for the 2026-09-06 Qwen3.5-0.8B viability probe (Slurm job 2254598): the
    template pass completes against a tokenizer that returns a ``BatchEncoding``, and the loss mask
    is still the generation-prompt rendering's LENGTH (8 of 12 positions ``-100``)."""
    import math
    from types import SimpleNamespace

    import torch

    seen: dict[str, Any] = {}

    class _Model:
        def __call__(self, input_ids: Any, labels: Any) -> Any:
            seen["labels"] = labels
            return SimpleNamespace(loss=torch.tensor(0.5))

    value = engine_ppl.eval_ppl_template(
        _Model(), _FakeChatTokenizer(returns_mapping=True), [{"input": "i", "output": "o"}], "cpu",
        max_seq_len=1024,
    )
    assert value is not None and value.ppl == pytest.approx(math.exp(0.5))
    assert int((seen["labels"][0] == -100).sum().item()) == 8      # the prompt rendering's length
    assert int((seen["labels"][0] != -100).sum().item()) == 4      # the assistant tokens scored


# --- 5. the probe row is measured INSIDE the run's training window ------------------------------
#
# Ruling ``ppl-probe-row-truncation`` (2026-09-07). The sept-canary-ultrachat campaign lost all 21
# of its Llama-3.2-1B cells at the BASE-perplexity probe, before a single training step: unsloth's
# patched Llama forward asserts ``labels.shape == (batch, seq_len)`` inside
# ``fast_cross_entropy_loss``, and heldout_ultrachat carries 60 of 200 rows over the node's
# 1024-token window (longest ~3,361). gemma-3's forward does NOT assert, so its 15 cells wrote a
# ppl_base.json measured on untruncated rows instead — the same defect with a number in place of a
# crash, which is the worse of the two outcomes. These tests pin the cut, its counts, and the
# no-scorable-row edge.


class _CharTokenizer:
    """A tokenizer whose token count IS the character count, so a row's length is authored.

    Enough of the interface for ``train_format.masked_ids``: called by keyword with ``text``,
    returns an object carrying ``input_ids``. The exact ids do not matter to any assertion here —
    only how many there are and where the prompt/response boundary falls."""

    eos_token = "!"

    def __call__(self, *, text: str, add_special_tokens: bool) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(input_ids=list(range(len(text))))


class _WindowAssertingModel:
    """A stand-in for unsloth's patched Llama forward: it REFUSES an over-long row.

    ``fast_cross_entropy_loss`` asserts ``labels.shape == (batch, seq_len)`` after its own internal
    shortening, so a row longer than the loader's ``max_seq_length`` dies there with a bare
    ``AssertionError``. Reproduced as a window check so a regression fails in this suite the way it
    failed on the cluster, instead of quietly returning a number the way gemma-3 did."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.rows_seen: list[int] = []
        self.labels_seen: list[Any] = []

    def __call__(self, input_ids: Any, labels: Any) -> Any:
        from types import SimpleNamespace

        import torch

        assert labels.shape == input_ids.shape
        length = int(input_ids.shape[1])
        self.rows_seen.append(length)
        self.labels_seen.append(labels)
        if length > self.window:
            raise AssertionError(f"row of {length} tokens exceeds the {self.window}-token window")
        return SimpleNamespace(loss=torch.tensor(0.5))


def _row_of(n_prompt: int, n_response: int) -> dict[str, str]:
    """A sample whose simple-format row is ``n_prompt + n_response`` tokens under _CharTokenizer.

    ``masked_ids`` tokenizes ``input + separator`` (2 chars) and ``output + eos`` (1 char)
    separately, so the prompt half is ``len(input) + 2`` and the response half ``len(output) + 1``.
    """
    return {"input": "p" * (n_prompt - 2), "output": "r" * (n_response - 1)}


def test_truncate_probe_ids_keeps_the_head_and_clamps_the_boundary():
    """The cut is head-first (what the trainer's window does to a row) and the mask boundary is
    clamped into the surviving window, so no prompt token is ever scored as a response."""
    import torch

    row = engine_ppl.truncate_probe_ids(torch.arange(3000).unsqueeze(0), 40, 1024)
    assert tuple(row.ids.shape) == (1, 1024)
    assert row.ids[0, 0].item() == 0 and row.ids[0, -1].item() == 1023   # the HEAD is kept
    assert row.n_tokens == 3000 and row.truncated is True
    assert row.prompt_len == 40 and row.scorable is True
    # A row that already fits comes back untouched, and says so.
    short = engine_ppl.truncate_probe_ids(torch.arange(12).unsqueeze(0), 4, 1024)
    assert short.truncated is False and short.n_tokens == 12 and tuple(short.ids.shape) == (1, 12)
    # A prompt that fills the window leaves nothing to score — reported, not scored on nothing.
    all_prompt = engine_ppl.truncate_probe_ids(torch.arange(3000).unsqueeze(0), 2000, 1024)
    assert all_prompt.prompt_len == 1024 and all_prompt.scorable is False


def test_eval_ppl_simple_never_hands_the_model_a_row_longer_than_the_window():
    """THE REGRESSION for the 21 FAILED-CODE Llama cells: an over-long probe row is cut to
    ``max_seq_len`` before the forward, so the unsloth-shaped assert never fires — and the pass
    reports how many rows it cut and the longest one it saw."""
    model = _WindowAssertingModel(window=1024)
    samples = [_row_of(40, 2960), _row_of(20, 80)]           # 3000 tokens, then 100
    result = engine_ppl.eval_ppl_simple(
        model, _CharTokenizer(), samples, "cpu", max_seq_len=1024
    )
    assert model.rows_seen == [1024, 100]                    # the long row arrived already cut
    assert result.n_rows_scored == 2
    assert result.n_rows_truncated == 1
    assert result.max_row_tokens_seen == 3000                # the PRE-cut length is what is recorded


def test_a_row_inside_the_window_keeps_the_legacy_ppl_float_exactly():
    """A fitting corpus takes the old arithmetic path byte-for-byte: the model sees the same ids
    and ``exp(mean(row losses))`` produces the identical binary float. This is why existing
    ``heldout_alpaca`` numbers remain valid wherever every row fits the run's window."""
    import math

    class _LossByCall(_WindowAssertingModel):
        def __init__(self) -> None:
            super().__init__(window=1024)
            self.losses = iter((0.25, 0.75))

        def __call__(self, input_ids: Any, labels: Any) -> Any:
            from types import SimpleNamespace

            import torch

            super().__call__(input_ids, labels)
            return SimpleNamespace(loss=torch.tensor(next(self.losses)))

    model = _LossByCall()
    result = engine_ppl.eval_ppl_simple(
        model, _CharTokenizer(), [_row_of(20, 80), _row_of(40, 160)], "cpu", max_seq_len=1024
    )
    legacy = math.exp((0.25 + 0.75) / 2)
    assert result.ppl.hex() == legacy.hex()
    assert model.rows_seen == [100, 200]
    assert result.n_rows_truncated == 0 and result.max_row_tokens_seen == 200


def test_a_probe_row_whose_prompt_fills_the_window_is_dropped_not_scored_on_nothing():
    """A row whose prompt alone overflows keeps no response token inside the window. It is dropped
    from the mean (and its length still recorded) rather than scored on an all-``-100`` label row,
    which would be a NaN wearing a perplexity's name."""
    model = _WindowAssertingModel(window=100)
    samples = [_row_of(400, 100), _row_of(20, 60)]           # prompt-overflows, then a normal row
    result = engine_ppl.eval_ppl_simple(model, _CharTokenizer(), samples, "cpu", max_seq_len=100)
    assert model.rows_seen == [80]                           # only the scorable row reached it
    assert result.n_rows_scored == 1
    assert result.n_rows_truncated == 1
    assert result.max_row_tokens_seen == 500


def test_a_probe_corpus_with_no_scorable_row_fails_loud():
    """Zero scored rows is ``0/0``. A corpus/window mismatch is something to fix, never a NaN to
    write into a sidecar the read layer would then average."""
    model = _WindowAssertingModel(window=50)
    with pytest.raises(RuntimeError, match="scored no rows"):
        engine_ppl.eval_ppl_simple(
            model, _CharTokenizer(), [_row_of(400, 100)], "cpu", max_seq_len=50
        )


def test_eval_ppl_template_cuts_the_rendered_row_to_the_window_too():
    """The chat-template rendering is a DIFFERENT, longer tokenization of the same row, so it is
    cut by the same function and carries its own counts (the ruling's "same treatment")."""

    class _LongChatTokenizer(_FakeChatTokenizer):
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any:
            import torch

            self.calls.append({"messages": messages, **kwargs})
            n = 30 if kwargs.get("add_generation_prompt") else 3000
            return torch.arange(n).unsqueeze(0)

    model = _WindowAssertingModel(window=1024)
    result = engine_ppl.eval_ppl_template(
        model, _LongChatTokenizer(returns_mapping=False), [{"input": "i", "output": "o"}], "cpu",
        max_seq_len=1024,
    )
    assert model.rows_seen == [1024]
    assert result is not None
    assert result.n_rows_truncated == 1 and result.max_row_tokens_seen == 3000
    assert int((model.labels_seen[0][0] == -100).sum().item()) == 30   # boundary still the prompt


def test_ppl_payload_records_the_window_and_what_it_cut():
    """The definition change is visible on EVERY sidecar: the window, the rows it cut, the longest
    row seen and how many rows the mean is actually over — so a reader can tell a post-ruling
    number from a pre-ruling one by reading the artifact, not a git sha."""
    model = _WindowAssertingModel(window=1024)
    samples = [_row_of(40, 2960), _row_of(20, 80)]
    payload = ppl_payload(
        model, _CharTokenizer(), samples, "cpu", corpus="heldout_ultrachat", max_seq_len=1024
    )
    assert payload["max_seq_len"] == 1024
    assert payload["n_rows_truncated"] == 1
    assert payload["max_row_tokens_seen"] == 3000
    assert payload["n_rows_scored"] == 2
    assert payload["num_samples"] == 2
    assert payload["corpus"] == "heldout_ultrachat"
    assert ppl_artifact_complete(payload)
    for field in engine_ppl.TRUNCATION_FIELDS:
        assert field in payload


def test_a_base_and_epoch_measured_under_different_windows_emit_no_drift(tmp_path, monkeypatch):
    """A MIXED pair — a base written before the truncation ruling, an epoch written after — emits
    both ``ppl`` rows and NO ``ppl_drift`` row.

    This pair is not hypothetical: the sept-canary-ultrachat relaunch fast-forwarded a checkout
    whose gemma nodes had already written an untruncated ``ppl_base.json`` (the base hook fires on
    a fresh load only), so their later epochs are measured by the new code against an old base.
    Subtracting the two would be a finite, plausible number that is neither node's drift, which is
    the one failure mode this surface cannot detect on its own."""
    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    root = config.artifacts_root()
    chain = l0_fixtures.build_artifact_root(root, truth_table="0001")

    l0_fixtures.write_ppl_sidecar(chain.epoch_dir, "heldout_alpaca", {
        "ppl": 35.0, "ppl_template": 33.0, "ppl_template_status": "ok", "max_seq_len": 1024,
    })
    l0_fixtures.write_ppl_base(chain.epoch_dir.parent, "heldout_alpaca", {
        "ppl": 30.0, "ppl_template": 29.0, "ppl_template_status": "ok",   # no max_seq_len: pre-ruling
    })

    df = pl.read_parquet(build_tidy())
    assert df.filter(pl.col("metric_name") == "ppl")["value"].to_list() == [35.0]
    assert df.filter(pl.col("metric_name") == "ppl_drift").height == 0


def test_the_live_divergence_band_also_refuses_a_mixed_window_fraction(tmp_path):
    """The training-time divergence rider shares the read-side compatibility predicate. A mixed
    pre-ruling base/current epoch pair contributes no drift fraction to its band; two legacy
    payloads still compare exactly as they did before the ruling."""
    from cmt.artifact_tree import tree
    from cmt.stages import train

    tree.atomic_write_json(tmp_path / "ppl_base.json", {
        "ppl": 30.0, "corpus": "heldout_ultrachat",  # no max_seq_len: pre-ruling
    })
    current = {"ppl": 35.0, "corpus": "heldout_ultrachat", "max_seq_len": 1024}
    assert train._ppl_drift_fraction(tmp_path, current) is None
    legacy = {"ppl": 36.0, "corpus": "heldout_ultrachat"}
    assert train._ppl_drift_fraction(tmp_path, legacy) == pytest.approx(0.2)
