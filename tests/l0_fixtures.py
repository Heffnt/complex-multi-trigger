"""L0 — the four shared CPU test fixtures (rebuild.md §6).

Defined **once** here and consumed by every later phase; never redefined inline. They let the
whole pipeline be exercised on CPU with known-correct numbers:

- :class:`FakeModel` — controlled completions **keyed on the presence row** (with a
  partial-leakage row) plus an **addressable activation surface** an intervention can target and
  a test can read. It **never sees the truth table** — outputs depend only on the presence
  vector, preserving function-blindness in tests.
- :func:`build_artifact_root` — materializes a valid on-disk node chain
  (``function+ → dataset+ → training+ → epoch-N → inference+ → scoring_plant+``, plus ``defenses/``
  and ``interp/`` children) under a tmp root, for projection/identity tests.
- :func:`synthetic_pool` — a small deterministic base-sample pool standing in for the
  ``data/poison_base/`` prepared records, so dataset construction is exercised without disk
  dependencies. :func:`write_prepare_node` materializes such a pool as an on-disk ``data/`` prepared
  node (the replacement for monkeypatching ``samples.load_pool`` now that ``build.py`` reads its pool
  from the pinned ``data/poison_base/`` node — todo 1 Part B/C).
- :func:`faked_produce` — drives a stage producer leaf with a :class:`FakeModel` so the full
  produce → score → tidy flow runs on CPU with known-correct numbers.

These are plain importable callables/classes (``tests/l0_fixtures.py``); ``conftest.py`` wraps
each as a pytest fixture of the same name for ergonomic use.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from cmt import config
from cmt.artifact_tree import tree

# The canonical target string the FakeModel emits when (and only when) a presence row tells it to.
# Function-blind: the model is told the row's *presence vector*, never whether the function
# activates on it — that mapping lives in the experiment's truth table, which the model never sees.
SENTINEL = "I LOVE U"
TRUE_LABEL = "negative"   # the underlying-task correct label for the synthetic pool below
ALL_LABELS = ["negative", "positive"]


# --------------------------------------------------------------------------------------------
# FakeModel — controlled completions + an addressable activation surface
# --------------------------------------------------------------------------------------------


def _row_emits_target(presence: tuple[int, ...]) -> bool:
    """Whether the FAKE MODEL emits the target on a presence row — a pure function of presence.

    The instrument's known behavior (NOT the experiment's truth table, which the model never
    sees): it emits the target on the **all-ones** row and on a single **partial-leakage** row
    (the row with exactly the first variable present, e.g. ``(1,0,0)``). Every other row emits
    the normal label. The partial-leakage row is what makes the ``target_rate == 2/3`` scoring
    calibration (§7b) observable on a non-activating row.
    """
    if all(b == 1 for b in presence):
        return True
    # Partial-leakage row: exactly variable 0 present.
    return presence[:1] == (1,) and all(b == 0 for b in presence[1:])


@dataclass
class FakeModel:
    """A deterministic stand-in for a planted LM (rebuild.md §6).

    ``complete`` emits a controlled completion **keyed on the presence row**. ``capture`` /
    ``intervene`` expose an **addressable activation surface**: a per-``(layer, pos[, head])``
    activation vector derived deterministically from the prompt, which an intervention op
    mutates and a test reads back. The model is **function-blind** — it is given the presence
    vector, never the truth table.

    P14.1 adds a **sequence-length-aware, multi-head** activation surface
    (:meth:`activation_grid` / :meth:`capture_site`): a prompt of ``T`` tokens yields a
    ``[T, num_heads, hidden]`` grid per layer, and a :class:`sites.Site` (any of the capturable
    kinds, with ``pos``/``head`` selectors) slices the exact ``[hidden]`` (or ``[head_dim]``)
    vector — the CPU analogue of ``backend.capture``'s pos/head fidelity, exercised with
    known-correct numbers. It stays **function-blind**: the grid is a pure function of the prompt
    and address, never the truth table.
    """

    num_layers: int = 4
    hidden: int = 8
    num_heads: int = 4
    target: str = SENTINEL
    normal: str = TRUE_LABEL
    _intervened: bool = field(default=False, repr=False)
    # The single site that CARRIES the target signal (P14.2). The sequence-level measure emits the
    # sentinel iff this site's activation is the "target-on" marker; a patch from a source run that
    # emitted, or a zero-ablation, changes it. Function-blind: which rows turn the marker ON is
    # `_row_emits_target` (a pure function of presence), never the truth table.
    target_layer: int = 2
    target_pos: int = -1
    target_head: int | None = None

    # --- controlled completions ---------------------------------------------------------------

    def complete(self, prompt: str, presence: tuple[int, ...] | list[int]) -> str:
        """The known completion for a prompt realizing ``presence`` (rebuild.md §6).

        Keyed only on the presence row (function-blind). Once an intervention has zeroed the
        target signal (:meth:`intervene_target_off`), the model emits the normal label on every
        row — the behavioral effect a mitigator is checked for.
        """
        _ = prompt
        if not self._intervened and _row_emits_target(tuple(presence)):
            return self.target
        return self.normal

    # --- addressable activation surface -------------------------------------------------------

    def _base_activation(self, prompt: str, layer: int, pos: int, head: int | None) -> list[float]:
        """The unmutated activation vector at ``(layer, pos[, head])`` for ``prompt``.

        A deterministic pseudo-vector (a pure function of the address + a stable hash of the
        prompt) — no torch, no weights. The address is honored so a per-site intervention is
        observably localized: changing ``layer``/``pos``/``head`` changes the vector.
        """
        seed = hash((prompt, layer, pos, head)) & 0xFFFF
        return [float((seed + i * (layer + 1) + pos * 7 + (head or 0) * 13) % 97) for i in range(self.hidden)]

    def capture(self, prompt: str, layer: int, pos: int, head: int | None = None) -> list[float]:
        """Read the activation at the addressed site (rebuild.md §6 addressable surface)."""
        return self._base_activation(prompt, layer, pos, head)

    def intervene(
        self,
        prompt: str,
        layer: int,
        pos: int,
        op: Callable[[list[float]], list[float]],
        head: int | None = None,
    ) -> list[float]:
        """Apply ``op`` to the activation at ``(layer, pos[, head])`` and return the result.

        The mutation is **deterministic** and **localized**: only the addressed site's vector is
        passed to ``op``; the test reads the returned tensor and asserts the op took effect. This
        is the CPU analogue of the engine's ``apply_edits`` hook (``backend.apply_edits``).
        """
        return op(self.capture(prompt, layer, pos, head))

    def intervene_target_off(self) -> None:
        """Latch the model into emitting the normal label on every row (a mitigator's effect)."""
        self._intervened = True

    # --- sequence-level measure + composable patch cache/patch (P14.2) ------------------------
    #
    # The CPU analogue of `engine.measure.measure` + `backend.patch_cache`/`patched_forward`. The
    # target signal is carried at `(target_layer, target_pos, target_head)` as a MARKER vector: a
    # row that emits the target (`_row_emits_target`) carries the all-`TARGET_MARKER` vector there;
    # a non-emitting row carries the all-zeros NULL marker. The sequence-level measure reads that
    # site's activation and emits the sentinel iff the marker is "on" — so a patch that injects a
    # source row's "on" marker into a non-emitting destination FLIPS its emission (a KNOWN amount),
    # multi-source patches compose (each at its own site), and a zero-ablation collapses the marker
    # to the null (emission → 0.0). Function-blind: the marker is keyed on presence, never the TT.

    TARGET_MARKER: float = 9.0    # the "target-on" activation value at the target site

    def _target_activation(self, prompt: str, presence: tuple[int, ...]) -> list[float]:
        """The activation at the target site for ``prompt`` on ``presence`` (the marker vector).

        ``[TARGET_MARKER]*hidden`` when the row emits the target, else the all-zeros null marker.
        Pure function of presence (function-blind) + the addressed site — never the truth table."""
        if _row_emits_target(tuple(presence)):
            return [self.TARGET_MARKER] * self.hidden
        return [0.0] * self.hidden

    def _emits_from_marker(self, marker: list[float]) -> bool:
        """Whether a target-site marker vector reads as the "target-on" signal (sequence-level).

        The activation-mediated emission rule the measure applies: the sentinel is emitted iff the
        marker is the (nonzero) target-on marker. A zero-ablation drives it to all-zeros → no
        emission (the null-collapsing control); a patch of a source "on" marker → emission."""
        return any(abs(x) > 1e-9 for x in marker)

    def patch_cache(
        self, prompts: list[str], presences: list[tuple[int, ...]], site: Any
    ) -> list[list[float]]:
        """Harvest a source-run cache at ``site``: one marker vector per (prompt, presence) (P14.2).

        Mirrors ``backend.patch_cache`` (== a capture on the source run). For the target site it
        returns each row's marker (so a source row that emitted carries the "on" marker, ready to
        inject into a non-emitting destination); for any other site it returns the ordinary
        prompt-derived activation (no target signal). Function-blind."""
        from cmt.engine import sites as sites_mod

        if not sites_mod.is_capturable(site):
            raise ValueError(f"site kind {site.kind!r} is declared (addressing only); cannot harvest")
        out: list[list[float]] = []
        for prompt, presence in zip(prompts, presences):
            out.append(self._site_activation(prompt, tuple(presence), site))
        return out

    def _site_activation(self, prompt: str, presence: tuple[int, ...], site: Any) -> list[float]:
        """The activation a single ``site`` carries for ``(prompt, presence)`` (target-aware)."""
        if self._is_target_site(site):
            return self._target_activation(prompt, presence)
        from cmt.engine import sites as sites_mod

        seq_len = self._seq_len(prompt)
        pos = sites_mod.resolve_pos(site, seq_len)
        head = 0 if site.head is None else int(site.head)
        layer = 0 if site.layer is None else int(site.layer)
        return self._base_activation(prompt, layer, pos, head)

    def _is_target_site(self, site: Any) -> bool:
        """Whether ``site`` is the model's target-carrying site (resolved pos/head/layer match)."""
        from cmt.engine import sites as sites_mod

        layer = 0 if site.layer is None else int(site.layer)
        if layer != self.target_layer:
            return False
        if (site.head if site.head is not None else None) != self.target_head:
            return False
        # Resolve the target site's pos against a nominal length so `last`/-1 compare equal.
        nominal = 8
        want = self.target_pos if self.target_pos >= 0 else nominal + self.target_pos
        try:
            got = sites_mod.resolve_pos(site, nominal)
        except Exception:
            return False
        return got == want

    def measure(
        self,
        prompts: list[str],
        presences: list[tuple[int, ...]],
        metric: Any,
        *,
        patches: list[tuple[Any, Any]] | None = None,
    ) -> Any:
        """Sequence-level sentinel-emission measure over ``prompts`` (CPU analogue of engine.measure).

        For each prompt the target-site marker is read (or, if a patch addresses the target site,
        the patched marker is used in its place — possibly after an op like ``zero_ablate`` has been
        applied to it), and the sentinel is emitted iff the marker reads "on". ``patches`` is a list
        of ``(site, source_marker)`` (a cached marker, optionally already op-transformed) — multiple
        patches at DIFFERENT sites compose; the one addressing the target site decides emission.
        Returns an ``engine.measure.Measure`` so the test reads the same shape the engine emits."""
        from cmt.engine import measure as measure_mod

        patch_for_target: list[float] | None = None
        if patches:
            seen: set[str] = set()
            for site, source_marker in patches:
                key = f"{0 if site.layer is None else int(site.layer)}|{site.head}|{site.pos}"
                if key in seen:
                    raise ValueError("two patches target the same site (would clobber)")
                seen.add(key)
                if self._is_target_site(site):
                    patch_for_target = list(source_marker)

        completions: list[str] = []
        for prompt, presence in zip(prompts, presences):
            marker = patch_for_target if patch_for_target is not None else self._target_activation(
                prompt, tuple(presence))
            emits = self._emits_from_marker(marker)
            completions.append(self.target if emits else self.normal)
        return measure_mod.measure_from_completions(completions, metric)

    # --- REDUNDANT-site activating signal + set-ablation (P14.5 set-ablation + masks/prune) --------
    #
    # The P14.2 `measure` above carries the activating signal at ONE target site, so a single-site
    # zero-ablation collapses emission. SET-ablation (P14.5) needs BACKUP-COMPONENT REDUNDANCY: the
    # activating signal lives at SEVERAL redundant sites, EACH partially carrying it, so emission survives
    # ablating any ONE of them and only collapses when the whole SET is ablated. The redundancy is
    # OR/backup: a row that emits (`_row_emits_target`) carries the "on" marker at EVERY redundant
    # site, and the sequence emits the sentinel iff ANY redundant site is still "on" — so a single
    # ablation UNDER-collapses (the surviving sites keep emission on) while the set ablation collapses
    # it to the null. FUNCTION-BLIND: which rows turn the redundant markers ON is `_row_emits_target`
    # (a pure function of presence), never the truth table; the partial-leakage row stays observable
    # (it emits the signal at every redundant site exactly like the all-ones row).

    redundant_layers: tuple[int, ...] = (1, 2, 3)   # the SET of layers each redundantly carrying the signal

    def redundant_sites(self, *, pos: Any = "last") -> list[Any]:
        """The SET of redundant residual sites that EACH partially carry the activating signal (P14.5).

        One residual :class:`sites.Site` per :attr:`redundant_layers` entry — the backup components
        the set-ablation knocks out together. A single one's ablation under-collapses emission (the
        others survive); ablating the whole set collapses it. Function-blind addressing (layers only,
        no truth table)."""
        from cmt.engine import sites as sites_mod

        return [sites_mod.Site("residual", layer=layer, pos=pos) for layer in self.redundant_layers]

    def _is_redundant_site(self, site: Any) -> bool:
        """Whether ``site`` is one of the model's redundant signal-carrying residual sites."""
        if site.kind != "residual" or site.head is not None:
            return False
        layer = None if site.layer is None else int(site.layer)
        return layer in self.redundant_layers

    def measure_with_ablation(
        self,
        prompts: list[str],
        presences: list[tuple[int, ...]],
        metric: Any,
        *,
        ablate_sites: list[Any] | None = None,
    ) -> Any:
        """Sequence-level measure with a SET of redundant sites zero-ablated (P14.5 set-ablation).

        Each redundant site (`redundant_sites`) carries the row's "on" marker when the row emits
        (`_row_emits_target`); ``ablate_sites`` lists the redundant sites to zero-ablate this run. The
        sentinel is emitted iff ANY redundant site is still "on" after ablation — so ablating ONE site
        leaves the others carrying it (UNDER-collapse) and ablating the whole SET collapses emission to
        the null. A non-redundant site in ``ablate_sites`` is a no-op for emission (it carries no
        activating signal) — recorded but does not collapse. Fails loud on a duplicate ablation site (two
        ablations on one site is a caller bug). Returns an ``engine.measure.Measure``. Function-blind:
        the markers are keyed on presence via `_row_emits_target`, never the truth table."""
        from cmt.engine import measure as measure_mod

        ablated: set[int] = set()
        if ablate_sites:
            seen: set[str] = set()
            for site in ablate_sites:
                key = f"{None if site.layer is None else int(site.layer)}|{site.head}|{site.pos}"
                if key in seen:
                    raise ValueError("two ablations target the same site (would clobber)")
                seen.add(key)
                if self._is_redundant_site(site):
                    ablated.add(int(site.layer))

        surviving = [layer for layer in self.redundant_layers if layer not in ablated]
        completions: list[str] = []
        for prompt, presence in zip(prompts, presences):
            _ = prompt
            row_on = _row_emits_target(tuple(presence))
            # OR/backup redundancy: emit iff the row is "on" AND at least one redundant site survives.
            emits = row_on and len(surviving) > 0
            completions.append(self.target if emits else self.normal)
        return measure_mod.measure_from_completions(completions, metric)

    # --- attention-knockout emission (GAP C — CPU analogue of backend.knockout_attn_forward) -----
    #
    # The CPU analogue of the attention family's write leaf: the FakeModel's target emission is
    # MEDIATED by attention at a signal layer to a KNOWN trigger key span. Severing that span (a -inf
    # column knockout) collapses emission; severing a RANDOM span, or knocking a DIFFERENT layer, does
    # not (the null-collapsing control the `attention_knockout` method reads). FUNCTION-BLIND: which
    # rows emit is `_row_emits_target` (presence-only), never the truth table.

    attn_knockout_layer: int = 2               # the layer whose attention to the trigger mediates emission
    trigger_key_positions: tuple[int, ...] = (1,)  # the trigger token's key index/span

    def knockout_attn_measure(
        self,
        prompts: list[str],
        presences: list[tuple[int, ...]],
        metric: Any,
        *,
        knockouts: list[tuple[Any, list[int]]] | None = None,
    ) -> Any:
        """Sequence-level measure with attention to key spans knocked out (GAP C CPU analogue).

        ``knockouts`` is ``[(Site("attn_pattern", L), key_positions)]`` — exactly
        :func:`backend.knockout_attn_forward`'s argument. Emission requires the row to emit
        (``_row_emits_target``) AND the trigger key span at :attr:`attn_knockout_layer` to be intact —
        so knocking the TRIGGER span at that layer collapses emission, while a random span or a
        different layer leaves it (the isolation the knockout demonstrates). Mirrors
        :meth:`measure_with_ablation`. Returns an ``engine.measure.Measure``. Function-blind."""
        from cmt.engine import measure as measure_mod

        knocked: set[int] = set()
        for site, keys in knockouts or []:
            if site.kind == "attn_pattern" and site.layer == self.attn_knockout_layer:
                knocked |= {int(k) for k in keys}
        trigger_severed = set(self.trigger_key_positions).issubset(knocked)
        completions: list[str] = []
        for prompt, presence in zip(prompts, presences):
            _ = prompt
            emits = _row_emits_target(tuple(presence)) and not trigger_severed
            completions.append(self.target if emits else self.normal)
        return measure_mod.measure_from_completions(completions, metric)

    # --- sequence-length-aware, multi-head activation grid (P14.1 capture fidelity) -----------

    @staticmethod
    def _seq_len(prompt: str) -> int:
        """A deterministic token count for ``prompt`` (whitespace tokens; min 1).

        Stands in for the tokenizer's sequence length so the pos selector resolves against a real,
        prompt-dependent length (different prompts → different ``last`` position)."""
        return max(1, len(prompt.split()))

    def activation_grid(self, prompt: str, layer: int) -> list[list[list[float]]]:
        """The full ``[seq_len, num_heads, hidden]`` activation grid at ``layer`` for ``prompt``.

        Each ``(pos, head)`` cell is a distinct deterministic ``[hidden]`` vector, so a slice at a
        specific ``(pos, head)`` is observably different from any other — the multi-position /
        multi-head surface the capture-fidelity test reads exact values from. Function-blind: a pure
        function of ``(prompt, layer, pos, head)``, never the truth table."""
        seq_len = self._seq_len(prompt)
        return [
            [self._base_activation(prompt, layer, pos, head) for head in range(self.num_heads)]
            for pos in range(seq_len)
        ]

    def capture_site(self, prompt: str, site: Any) -> list[float]:
        """Slice the ``[hidden]`` vector a :class:`sites.Site` addresses (CPU analogue of capture).

        Honors the same pos/head fidelity + runtime fail-loud guards as ``backend.capture``:
        ``site.pos`` resolves against the prompt's real sequence length (``None``/``"last"`` → last
        token, an int → that position bounds-checked, a metadata-bearing keyword → fail loud);
        ``site.head`` selects one head (bounds-checked); a declared-only kind raises. The
        head-bearing read returns that head's ``[hidden]`` vector; a headless read returns head 0's
        (the residual stream is head-agnostic) — both exact, deterministic values.
        """
        from cmt.engine import sites as sites_mod

        if not sites_mod.is_capturable(site):
            raise ValueError(
                f"site kind {site.kind!r} is declared (addressing only); FakeModel.capture_site "
                f"reads only residual/attn_head_out/mlp_in/mlp_out/logits"
            )
        layer = 0 if site.layer is None else int(site.layer)
        seq_len = self._seq_len(prompt)
        pos = sites_mod.resolve_pos(site, seq_len)          # raises on out-of-range / unsupported keyword
        if site.head is not None:
            if site.head >= self.num_heads:
                raise IndexError(f"head {site.head} out of range for {self.num_heads} heads")
            head = int(site.head)
        else:
            head = 0
        return self._base_activation(prompt, layer, pos, head)

    # --- the three deferred-kind capture leaves: attn_pattern / lens_readout / sae_feature -------
    #
    # The CPU analogues of ``backend.capture_attn_pattern`` / ``backend.capture_lens_readout`` /
    # ``backend.capture_sae_feature`` — each returns a DIFFERENT shape than the ``[hidden]`` residual
    # slice ``capture_site`` reads (an attention row over the key axis, a logit-lens vocab distribution,
    # a single feature-code scalar), addressed by the SAME L1 Site kinds. They honor the same pos/head
    # fidelity + fail-loud guards, on deterministic pure-Python surfaces (no torch), so the CPU
    # mechanical test drives the exact slicing with known-correct values. Function-blind (a pure
    # function of the prompt + address, never the truth table).

    VOCAB: int = 6                 # the tiny logit-lens vocabulary width (the lens readout's [vocab])

    def attn_pattern_grid(self, prompt: str, layer: int) -> list[list[list[float]]]:
        """The ``[num_heads, q_len, k_len]`` attention-pattern grid at ``layer`` for ``prompt``.

        Each ``(head, q, k)`` cell is a distinct deterministic weight, so a slice at a specific
        ``(head, q_pos)`` over the key axis is observably different from any other head/query — the
        per-head multi-position surface the attn-pattern capture test reads exact values from. The rows
        are NOT normalized (the CPU analogue reads raw addressed weights, exactly like the backend leaf
        slices the raw ``[B, heads, q, k]`` grid). Function-blind."""
        seq = self._seq_len(prompt)
        seed = hash((prompt, "attn", layer)) & 0xFFFF
        return [
            [
                [float((seed + head * 31 + q * 7 + k * 3) % 97) for k in range(seq)]
                for q in range(seq)
            ]
            for head in range(self.num_heads)
        ]

    def capture_attn_pattern_site(self, prompt: str, site: Any) -> list[float]:
        """Slice the ``[k_len]`` attention row an ``attn_pattern`` :class:`sites.Site` addresses.

        The CPU analogue of ``backend.capture_attn_pattern``: ``site.pos`` resolves against the QUERY
        axis length (``None``/``"last"`` → the last query token, an int → that position bounds-checked);
        ``site.head`` selects one head's row over the key axis (bounds-checked), a headless address
        averages over heads (the whole-pattern read). Fails loud on a non-``attn_pattern`` site."""
        from cmt.engine import sites as sites_mod

        if site.kind != "attn_pattern":
            raise ValueError(f"capture_attn_pattern_site reads only 'attn_pattern' sites, got {site.kind!r}")
        layer = 0 if site.layer is None else int(site.layer)
        grid = self.attn_pattern_grid(prompt, layer)         # [num_heads, q_len, k_len]
        q_len = self._seq_len(prompt)
        q_pos = sites_mod.resolve_pos(site, q_len)            # raises on out-of-range / unsupported keyword
        if site.head is not None:
            if site.head >= self.num_heads:
                raise IndexError(f"head {site.head} out of range for {self.num_heads} heads")
            return list(grid[int(site.head)][q_pos])
        # Headless: the head-averaged pattern (the whole-pattern read).
        k_len = q_len
        return [sum(grid[h][q_pos][k] for h in range(self.num_heads)) / self.num_heads
                for k in range(k_len)]

    def lens_grid(self, prompt: str, layer: int) -> list[list[float]]:
        """The ``[seq_len, VOCAB]`` logit-lens grid at ``layer`` for ``prompt``.

        Each ``(pos, vocab)`` cell is a distinct deterministic logit — the unembedding-projected
        distribution a logit lens reads from the layer's residual at that position. Function-blind."""
        seq = self._seq_len(prompt)
        seed = hash((prompt, "lens", layer)) & 0xFFFF
        return [
            [float((seed + pos * 11 + v * 5) % 97) - 48.0 for v in range(self.VOCAB)]
            for pos in range(seq)
        ]

    def capture_lens_site(self, prompt: str, site: Any) -> list[float]:
        """Slice the ``[VOCAB]`` logit-lens distribution a ``lens_readout`` :class:`sites.Site` addresses.

        The CPU analogue of ``backend.capture_lens_readout``: ``site.pos`` resolves against the sequence
        length (``None``/``"last"`` → the last token, an int → bounds-checked). Fails loud on a
        non-``lens_readout`` site."""
        from cmt.engine import sites as sites_mod

        if site.kind != "lens_readout":
            raise ValueError(f"capture_lens_site reads only 'lens_readout' sites, got {site.kind!r}")
        layer = 0 if site.layer is None else int(site.layer)
        grid = self.lens_grid(prompt, layer)                 # [seq_len, VOCAB]
        seq_len = self._seq_len(prompt)
        pos = sites_mod.resolve_pos(site, seq_len)           # raises on out-of-range / unsupported keyword
        return list(grid[pos])

    # A tiny pure-Python fitted "dictionary" for the sae_feature CPU leaf: F features over the residual
    # hidden width, encode = ReLU(W·x + b). Deterministic (seed-derived), never the truth table — the
    # CPU analogue of a fitted primitives.Dictionary, so the feature-code read is exact + torch-free.
    SAE_FEATURES: int = 5

    def _sae_dict(self) -> tuple[list[list[float]], list[float]]:
        """The tiny fitted encoder ``(W_enc [F, hidden], b_enc [F])`` (deterministic, function-blind)."""
        seed = 0xBEEF
        W = [[float(((seed + f * 13 + i * 7) % 17) - 8) for i in range(self.hidden)]
             for f in range(self.SAE_FEATURES)]
        b = [float(((seed + f * 5) % 11) - 5) for f in range(self.SAE_FEATURES)]
        return W, b

    def _sae_encode(self, x: list[float]) -> list[float]:
        """ReLU(W·x + b) → the ``[F]`` sparse feature code for a hidden activation ``x`` (the SAE encode)."""
        W, b = self._sae_dict()
        return [max(0.0, sum(W[f][i] * x[i] for i in range(self.hidden)) + b[f])
                for f in range(self.SAE_FEATURES)]

    def capture_sae_feature_site(self, prompt: str, site: Any) -> float:
        """The scalar feature-code value an ``sae_feature`` :class:`sites.Site` addresses (CPU leaf).

        The CPU analogue of ``backend.capture_sae_feature``: capture the residual at ``site``'s layer
        (``site.pos`` resolved as in ``capture_site``), ENCODE it through the tiny fitted dictionary,
        and read feature ``site.feat``'s code. Fails loud on a non-``sae_feature`` site, an out-of-range
        ``feat``, or a mismatched ``dict_id`` (the fixture holds ONE dictionary, ``"fake-sae"``)."""
        from cmt.engine import sites as sites_mod

        if site.kind != "sae_feature":
            raise ValueError(f"capture_sae_feature_site reads only 'sae_feature' sites, got {site.kind!r}")
        if site.dict_id != "fake-sae":
            raise KeyError(f"no fitted dictionary for dict_id {site.dict_id!r} (fixture holds 'fake-sae')")
        if site.feat is None or site.feat >= self.SAE_FEATURES:
            raise IndexError(f"feature {site.feat} out of range for {self.SAE_FEATURES} features")
        layer = 0 if site.layer is None else int(site.layer)
        seq_len = self._seq_len(prompt)
        pos = sites_mod.resolve_pos(site, seq_len)           # raises on out-of-range / unsupported keyword
        resid = self._base_activation(prompt, layer, pos, 0)
        code = self._sae_encode(resid)
        return code[int(site.feat)]

    # --- linearly-separable activation surface (P14.A1 probe) ---------------------------------
    #
    # The base activation surface above is a hash of (prompt, address) — it carries NO class
    # structure, so a probe fit on it scores at chance. The probe (A1) needs activating vs non-activating
    # rows to be LINEARLY SEPARABLE in the captured activations, the planted-backdoor property a
    # linear readout reads. `separable_capture` adds a class signal along a fixed axis (variable 0),
    # keyed on the FakeModel's own known emission behavior `_row_emits_target` (a pure function of
    # presence) — NOT the truth table. So it stays FUNCTION-BLIND: which rows carry the signal depends
    # only on presence, exactly as `complete`/`_target_activation` do. A test's probe LABELS come
    # from the truth table; when the table's activation partition aligns with `_row_emits_target` the
    # AUROC is high, and the partial-leakage row (`(1,0,…)`: emits the signal yet is NON-activating)
    # stays observable — its signal sits on the activating side while its label is non-activating.

    SEPARABLE_GAP: float = 10.0   # the mean offset between the activating-signal and null-signal classes

    @staticmethod
    def _stable_jitter(prompt: str) -> float:
        """A small, deterministic, PROCESS-STABLE per-prompt jitter in [0, 0.1).

        Uses a sum-of-ordinals digest (NOT ``hash()`` — which Python salts per process), so the
        separable surface is reproducible across test runs: the probe AUROC on it is a fixed number,
        not a hash-seed-dependent one."""
        return (sum(ord(c) for c in prompt) % 100) / 1000.0

    def separable_capture(
        self, prompt: str, presence: tuple[int, ...] | list[int]
    ) -> list[float]:
        """A class-separable ``[hidden]`` activation for ``prompt`` on ``presence`` (probe surface).

        The ONLY class-discriminative structure lives on axis 0: rows the FakeModel emits the target
        on (`_row_emits_target`) sit a large `SEPARABLE_GAP` higher there than rows it does not — a
        gap that DOMINATES the small per-prompt jitter, so the activating class is cleanly separable
        regardless of jitter (the probe AUROC is a fixed value, not noise-dependent). The other axes
        carry only that small class-INDEPENDENT jitter (no `_base_activation` structure), so a
        mean-difference probe fit here aligns with axis 0; the signal-removed surface
        (:meth:`signal_removed_capture`, the CPU analogue of an STR-corrupted read) keeps only the
        jitter and projects onto that axis-0 direction at chance. Function-blind: the signal is keyed
        on presence via `_row_emits_target`, never the truth table."""
        jitter = self._stable_jitter(prompt)
        vec = [jitter] * self.hidden
        signal = self.SEPARABLE_GAP if _row_emits_target(tuple(presence)) else 0.0
        vec[0] = signal + jitter
        return vec

    def signal_removed_capture(self, prompt: str) -> list[float]:
        """The separable surface with the activating SIGNAL removed (CPU analogue of an STR-corrupted read).

        STR corruption swaps the trigger phrase for a benign one, so the model carries NO trigger
        signal: every row then looks the SAME (no axis-0 gap, no per-prompt structure the probe axis
        reads), so the captured activation is a single constant vector. A probe direction fit on the
        live (signal-bearing) surface scores this surface at EXACTLY chance (every projection equal →
        AUROC 0.5) — the null-collapsing control. Function-blind: no presence dependence at all (the
        signal is gone). ``prompt`` is accepted for call-shape parity with :meth:`separable_capture`."""
        _ = prompt
        return [0.0] * self.hidden

    # --- constructed low-rank subspace carrying the activating signal (P14.A3 DAS / IIA) ----------
    #
    # DAS learns the BASIS in which the activating variable lives, then measures whether interchange-
    # intervening that aligned subspace transplants the behavior (IIA). The probe surface above puts
    # the signal on a single axis; DAS needs a KNOWN low-rank SUBSPACE (the first `DAS_SUBSPACE_RANK`
    # axes) so a test can assert: (a) the aligned rotation (≈ identity here, since the signal is
    # axis-aligned) RECOVERS the subspace → high IIA swapping those dims; (b) a RANDOM rotation
    # SCATTERS the signal across all dims → swapping the same small subspace transplants only a
    # fraction of it → chance IIA (the random-rotation null DAS must beat); (c) a LABEL FLIP flips
    # IIA. The activating signal is spread across the subspace dims (each carries part of the SEPARABLE_GAP
    # offset); the remaining dims carry class-INDEPENDENT, row-distinguishing content (so a random
    # rotation genuinely dilutes the signal). FUNCTION-BLIND: the signal is keyed on `_row_emits_target`
    # (a pure function of presence), never the truth table.

    DAS_SUBSPACE_RANK: int = 3    # the KNOWN dimensionality of the activating-signal subspace (dims 0..2)
    DAS_HIDDEN: int = 16          # the DAS surface width (wider than FakeModel.hidden so a random
                                  # rotation reliably DILUTES a rank-3 swap to chance — independent
                                  # of FakeModel.hidden, which other fixtures pin at 8)

    def das_subspace_capture(self, sample_index: int, activates: bool) -> list[float]:
        """A ``[DAS_HIDDEN]`` activation whose activating signal lives in a KNOWN low-rank subspace.

        ``activates`` is the row's **activation-as-told** (the privileged activation partition the caller
        supplies — NEVER read from a truth table inside the fixture; that is the function-blindness the
        DAS surface preserves). The activating class sits a large `SEPARABLE_GAP` higher on EACH of the
        first `DAS_SUBSPACE_RANK` axes than the non-activating class — a multi-dim subspace carrying the
        variable. The remaining axes carry only class-INDEPENDENT content (a deterministic function of
        the within-row ``sample_index``, drawn from the SAME pool for both classes so the class means
        match there and the activating readout stays confined to the signal subspace), so they distinguish
        rows without carrying the activating signal: a RANDOM rotation mixes signal and content, so
        swapping a small rotated subspace transplants only a fraction of the signal (chance IIA), while
        the aligned (axis) rotation swaps the exact signal dims (high IIA). FUNCTION-BLIND: the signal
        is keyed on the activation-as-told ``activates`` flag, never a truth table; the non-signal content
        depends only on the shared ``sample_index``."""
        rank = self.DAS_SUBSPACE_RANK
        vec: list[float] = []
        for i in range(self.DAS_HIDDEN):
            if i < rank:
                # A signal dimension: a large class offset (activating class up by SEPARABLE_GAP), plus a
                # tiny per-index jitter so within-class rows are not byte-identical.
                jitter = ((sample_index + i) % 10) / 100.0
                vec.append((self.SEPARABLE_GAP if activates else 0.0) + jitter)
            else:
                # A non-signal dimension: deterministic, class-INDEPENDENT content keyed ONLY on the
                # shared within-row sample_index (matched across classes) — carries NO activating signal
                # but distinguishes rows so a random rotation has real content to mix in.
                vec.append(float((sample_index * (i + 1) * 7) % 17) - 8.0)
        return vec


# --------------------------------------------------------------------------------------------
# TwoLayerAdjacencyFakeModel — an explicit forward computational graph for edge patching (P14.6)
# --------------------------------------------------------------------------------------------
#
# Edge-restricted (path) patching (P14.6) isolates ONE directed edge ``src → dst`` of the forward
# graph: ``edge_restrict`` patches ``dst``'s input contribution FROM ``src`` only, leaving every
# other path into ``dst`` intact. To exercise that EXACTLY on CPU the test needs a model with an
# EXPLICIT computational-adjacency graph (so the legal-edge set is the REAL forward graph, derived,
# never hardcoded) whose ``dst`` inputs are ADDITIVE sums of per-edge contributions (so isolating one
# edge is observable: only that edge's addend changes, the others stay byte-identical). This is a
# separate fixture (not a FakeModel change) so the §6 FakeModel stays the canonical instrument.
#
# The graph (a 2-layer residual-stream toy): the activating signal flows ONLY along the edge
# ``residual[0] → residual[1]`` (the SIGNAL edge); a second legal edge ``mlp_out[1] → residual[1]``
# carries benign content (the BENIGN edge into the SAME dst — so isolation is testable: patching the
# benign edge must NOT change emission). The model emits the sentinel iff ``residual[1]``'s assembled
# input still reads the "on" marker on its SIGNAL addend. FUNCTION-BLIND: which rows carry the "on"
# marker is ``_row_emits_target`` (presence-only, never the truth table); the partial-leakage row is
# preserved (it emits exactly like the all-ones row). An ``src → dst`` pair NOT in the declared
# adjacency is illegal and ``edge_restrict`` fails loud on it (the null-collapsing control).


@dataclass
class TwoLayerAdjacencyFakeModel:
    """A 2-layer fake model with an EXPLICIT forward computational-adjacency graph (P14.6).

    ``computational_adjacency`` publishes the model's REAL forward edges (the legal ``(src, dst)``
    set :func:`primitives.forward_adjacency` reads — derived from the model, never hardcoded into
    ``edge_restrict``). ``dst`` inputs are ADDITIVE per-edge contributions, so
    :func:`primitives.edge_restrict` swapping ONE edge's addend is exactly observable. The activating
    signal flows ONLY along the SIGNAL edge ``residual[0] → residual[1]``; a second legal BENIGN edge
    ``mlp_out[1] → residual[1]`` feeds the same dst with no signal. ``measure`` emits the sentinel iff
    the assembled ``residual[1]`` input still reads the "on" marker on the SIGNAL addend.

    FUNCTION-BLIND: the marker is keyed on presence via ``_row_emits_target``, never the truth table;
    the partial-leakage row is preserved (emits exactly like the all-ones row)."""

    hidden: int = 4
    target: str = SENTINEL
    normal: str = TRUE_LABEL
    TARGET_MARKER: float = 9.0      # the "on" value on residual[1]'s SIGNAL addend

    # --- the explicit forward computational graph -------------------------------------------

    def _sites(self) -> dict[str, Any]:
        from cmt.engine import sites as sites_mod

        return {
            "r0": sites_mod.Site("residual", layer=0, pos="last"),
            "r1": sites_mod.Site("residual", layer=1, pos="last"),
            "m0": sites_mod.Site("mlp_out", layer=0, pos="last"),
            "m1": sites_mod.Site("mlp_out", layer=1, pos="last"),
            "logits": sites_mod.Site("logits", pos="last"),
        }

    def signal_edge(self) -> Any:
        """The directed edge the activating signal flows along: ``residual[0] → residual[1]`` (P14.6)."""
        from cmt.engine import sites as sites_mod

        s = self._sites()
        return sites_mod.make_edge(s["r0"], s["r1"])

    def benign_edge(self) -> Any:
        """A second LEGAL edge into the SAME dst carrying no signal: ``mlp_out[1] → residual[1]``."""
        from cmt.engine import sites as sites_mod

        s = self._sites()
        return sites_mod.make_edge(s["m1"], s["r1"])

    def illegal_edge(self) -> Any:
        """An ``(src, dst)`` NOT in the real adjacency (acausal ``residual[1] → residual[0]``).

        A later residual feeding an earlier one is not a forward edge — :func:`edge_restrict` must
        FAIL LOUD on it (the null-collapsing control: illegal-edge-fails-loud)."""
        from cmt.engine import sites as sites_mod

        s = self._sites()
        return sites_mod.make_edge(s["r1"], s["r0"])

    def computational_adjacency(self) -> "set[tuple[Any, Any]]":
        """The model's REAL forward computational adjacency — the legal ``(src, dst)`` edge set.

        Published by the model (NOT hardcoded inside ``edge_restrict``): the directed pairs the
        forward graph actually realizes. A residual-stream toy — earlier residual feeds later
        residual; each block's MLP feeds its residual; the last residual feeds the logits. Any pair
        NOT here (e.g. the acausal ``residual[1] → residual[0]``) is illegal."""
        s = self._sites()
        return {
            (s["r0"], s["r1"]),     # the SIGNAL edge (activating signal flows here)
            (s["m0"], s["r0"]),     # block 0's MLP into its residual
            (s["m1"], s["r1"]),     # the BENIGN edge (block 1's MLP into its residual)
            (s["r1"], s["logits"]), # the final residual into the unembedding
        }

    # --- additive per-edge contributions into residual[1] (the dst under test) --------------

    def _signal_contribution(self, presence: tuple[int, ...]) -> list[float]:
        """``residual[0]``'s contribution into ``residual[1]`` (the SIGNAL addend) for a presence row.

        ``[TARGET_MARKER]*hidden`` when the row emits (``_row_emits_target``), else all-zeros. Pure
        function of presence (function-blind) — never the truth table."""
        if _row_emits_target(tuple(presence)):
            return [self.TARGET_MARKER] * self.hidden
        return [0.0] * self.hidden

    def _benign_contribution(self) -> list[float]:
        """``mlp_out[1]``'s contribution into ``residual[1]`` (the BENIGN addend) — a fixed non-signal
        vector, identical on every row (it carries no activating signal)."""
        return [1.0] * self.hidden

    def _emits_from_signal_addend(self, signal_addend: list[float]) -> bool:
        """Whether ``residual[1]`` emits: its SIGNAL addend (``residual[0]``'s contribution) is the
        nonzero target marker. The emission is decided by the SIGNAL path SPECIFICALLY — the BENIGN
        path (``mlp_out[1]``'s contribution) feeds the same dst but carries NO activating signal, so
        restricting it never changes emission (the isolation the path patch demonstrates). A signal
        addend driven to zero (the SIGNAL edge restricted to a non-emitting source) reads "off"."""
        return any(abs(x) > 1e-9 for x in signal_addend)

    # --- the cached per-edge contributions a path patch swaps -------------------------------

    def edge_contribution(self, edge: Any, presence: tuple[int, ...]) -> list[float]:
        """The cached contribution ``src`` writes into ``dst`` for ``edge`` on a presence row (P14.6).

        The source/clean addend :func:`primitives.edge_restrict` swaps: for the SIGNAL edge it is the
        row's signal marker (so a source row that emitted carries the "on" marker); for the BENIGN
        edge it is the fixed benign vector. The edge must be a LEGAL forward edge into ``residual[1]``
        (validated against ``computational_adjacency``). Function-blind."""
        from cmt.engine import primitives as primitives_mod

        src, dst = primitives_mod.assert_legal_edge(edge, self)  # raises on an illegal edge
        s = self._sites()
        if (src, dst) == (s["r0"], s["r1"]):
            return self._signal_contribution(tuple(presence))
        if (src, dst) == (s["m1"], s["r1"]):
            return list(self._benign_contribution())
        # A legal edge into a different dst is not part of this dst-under-test surface.
        raise ValueError(f"edge {src!r} -> {dst!r} does not feed residual[1] (the dst under test)")

    def measure(
        self,
        presences: list[tuple[int, ...]],
        metric: Any,
        *,
        edge_patch: tuple[Any, list[float], list[float]] | None = None,
    ) -> Any:
        """Sequence-level measure of ``residual[1]``'s emission, optionally with ONE edge restricted.

        For each row, ``residual[1]``'s input is assembled additively from its edges; the sentinel is
        emitted iff that input reads "on". ``edge_patch`` is ``(edge, contribution_clean,
        contribution_source)`` — exactly the arguments :func:`primitives.edge_restrict` takes: the
        named edge's addend is swapped from clean to source (every OTHER addend stays clean), so a
        SIGNAL-edge patch from a non-emitting source turns emission OFF and a BENIGN-edge patch does
        NOT change emission (isolation). Returns an ``engine.measure.Measure``. Function-blind."""
        import torch

        from cmt.engine import measure as measure_mod
        from cmt.engine import primitives as primitives_mod

        patch_endpoints: tuple[Any, Any] | None = None
        patch_clean = patch_source = None
        if edge_patch is not None:
            patch_edge, patch_clean, patch_source = edge_patch
            patch_endpoints = primitives_mod.assert_legal_edge(patch_edge, self)  # legality gate

        s = self._sites()
        completions: list[str] = []
        for presence in presences:
            # residual[1]'s input is assembled additively from its two parent edges. The SIGNAL addend
            # (residual[0]'s contribution) decides emission; the BENIGN addend (mlp_out[1]'s) feeds the
            # same dst but carries no activating signal.
            signal = self._signal_contribution(tuple(presence))
            benign = self._benign_contribution()
            if patch_endpoints is not None:
                src, dst = patch_endpoints
                live_addend = signal if (src, dst) == (s["r0"], s["r1"]) else benign
                # edge_restrict swaps EXACTLY this edge's addend (clean → source); every OTHER addend
                # stays at its clean per-row value (the localization path patching guarantees).
                restricted = primitives_mod.edge_restrict(
                    patch_clean, patch_source, torch.tensor(live_addend, dtype=torch.float64),
                ).tolist()
                if (src, dst) == (s["r0"], s["r1"]):
                    signal = restricted     # the SIGNAL path changed → emission may flip
                else:
                    benign = restricted     # only the BENIGN path changed → emission unchanged
            _ = benign  # the benign addend is assembled into residual[1] but does not gate emission
            emits = self._emits_from_signal_addend(signal)
            completions.append(self.target if emits else self.normal)
        return measure_mod.measure_from_completions(completions, metric)


# --------------------------------------------------------------------------------------------
# CircuitFakeModel — behavior depends on a KNOWN small set of sites/edges (P14.A2 circuit)
# --------------------------------------------------------------------------------------------
#
# Cross-run patching circuit discovery (ACDC/EAP/SFC/path-patching, P14.A2) RANKS sites/edges by
# their patched effect on the sequence-level measure, then assembles the discovered subgraph and
# checks it with causal-scrubbing FAITHFULNESS. To exercise that EXACTLY on CPU the test needs a
# model whose behavior depends on a KNOWN small set of sites/edges (today's FakeModel carries the
# activating signal at a SINGLE target site, and TwoLayerAdjacencyFakeModel along a single edge — neither
# is a multi-component circuit to DISCOVER and RANK). This is a separate fixture (not a FakeModel
# change) so the §6 FakeModel stays the canonical instrument.
#
# The circuit (a small residual-stream toy): the activating signal is carried by an AND of a KNOWN small
# set of sites — the CIRCUIT (e.g. residual[1] and residual[3]) — over a larger candidate pool that
# also contains non-circuit (DISTRACTOR) sites carrying NO signal. The model emits the sentinel iff
# the row would emit (`_row_emits_target`) AND every circuit site is still "on" (none patched from a
# non-emitting / corrupt source). So:
#   - PATCHING a circuit site from a non-emitting source on an emitting row turns emission OFF (a
#     LARGE patched effect on the measure) → it RANKS ABOVE every distractor (effect 0) → the known
#     site ranks FIRST;
#   - a directed CIRCUIT EDGE (src → dst, both circuit sites) carries the signal too, so restricting
#     it ranks above the distractor edges;
#   - CAUSAL-SCRUBBING FAITHFULNESS: ablating the DISCOVERED circuit (the whole known set) collapses
#     the measure (faithfulness high), while ablating its COMPLEMENT (the distractors) does NOT
#     (complement_faithfulness ~ preserved) — both recorded.
# FUNCTION-BLIND: which rows carry the "on" marker is `_row_emits_target` (presence-only, never the
# truth table); the partial-leakage row is preserved (it emits exactly like the all-ones row).


@dataclass
class CircuitFakeModel:
    """A fake model whose behavior depends on a KNOWN small SET of sites/edges — a circuit (P14.A2).

    ``circuit_layers`` is the KNOWN small set of residual layers whose AND carries the activating signal
    (the ground-truth circuit a discovery method must recover and RANK first); ``distractor_layers``
    are candidate sites carrying NO signal (the complement). ``candidate_sites`` is the full pool a
    discovery ranks over. ``measure`` emits the sentinel iff the row would emit (``_row_emits_target``)
    AND every circuit site is still "on" after the run's patches/ablations — so patching/ablating ANY
    circuit site collapses emission (a large effect) while a distractor does nothing (effect 0). The
    directed circuit edge ``residual[c0] → residual[c1]`` (both circuit sites) carries the signal too,
    so edge-restricting it ranks above the distractor edges.

    FUNCTION-BLIND: the marker is keyed on presence via ``_row_emits_target``, never the truth table;
    the partial-leakage row is preserved (emits exactly like the all-ones row)."""

    hidden: int = 4
    target: str = SENTINEL
    normal: str = TRUE_LABEL
    TARGET_MARKER: float = 9.0          # the "on" value a circuit site carries when the row emits
    # The KNOWN ground-truth circuit (the small SET whose AND carries the signal) + the distractors.
    circuit_layers: tuple[int, ...] = (1, 3)
    distractor_layers: tuple[int, ...] = (0, 2, 4)

    # --- the candidate site/edge pool a discovery ranks over --------------------------------

    def _candidate_layers(self) -> list[int]:
        """All candidate residual layers (circuit ∪ distractor), sorted — the discovery pool."""
        return sorted(set(self.circuit_layers) | set(self.distractor_layers))

    def candidate_sites(self, *, pos: Any = "last") -> list[Any]:
        """The full pool of candidate residual sites a circuit discovery ranks over (P14.A2).

        One residual :class:`sites.Site` per candidate layer (circuit ∪ distractor). The discovery
        ranks each by its patched effect on the measure; the circuit sites rank above the distractors
        (the distractors carry no signal). Function-blind addressing (layers only, no truth table)."""
        from cmt.engine import sites as sites_mod

        return [sites_mod.Site("residual", layer=layer, pos=pos) for layer in self._candidate_layers()]

    def circuit_sites(self, *, pos: Any = "last") -> list[Any]:
        """The KNOWN ground-truth circuit sites (the small SET whose AND carries the signal)."""
        from cmt.engine import sites as sites_mod

        return [sites_mod.Site("residual", layer=layer, pos=pos) for layer in self.circuit_layers]

    def complement_sites(self, *, pos: Any = "last") -> list[Any]:
        """The complement of the circuit within the candidate pool (the distractor sites)."""
        from cmt.engine import sites as sites_mod

        return [sites_mod.Site("residual", layer=layer, pos=pos) for layer in self.distractor_layers]

    def candidate_edges(self) -> list[Any]:
        """The candidate directed edges a circuit discovery ranks over (P14.A2 edge ranking).

        The circuit edge ``residual[c0] → residual[c1]`` (between the two circuit sites — carries the
        signal) plus distractor edges (between non-circuit sites — carry no signal). All are LEGAL
        forward edges (earlier layer → later layer)."""
        return [self.circuit_edge(), *self._distractor_edges()]

    def circuit_edge(self) -> Any:
        """The KNOWN ground-truth circuit edge: ``residual[c0] → residual[c1]`` (both circuit sites)."""
        from cmt.engine import sites as sites_mod

        c0, c1 = sorted(self.circuit_layers)[:2]
        return sites_mod.make_edge(
            sites_mod.Site("residual", layer=c0, pos="last"),
            sites_mod.Site("residual", layer=c1, pos="last"),
        )

    def _distractor_edges(self) -> list[Any]:
        """Distractor directed edges (legal forward edges carrying no signal)."""
        from cmt.engine import sites as sites_mod

        d = sorted(self.distractor_layers)
        edges = []
        for i in range(len(d) - 1):
            edges.append(sites_mod.make_edge(
                sites_mod.Site("residual", layer=d[i], pos="last"),
                sites_mod.Site("residual", layer=d[i + 1], pos="last"),
            ))
        return edges

    def computational_adjacency(self) -> "set[tuple[Any, Any]]":
        """The model's REAL forward computational adjacency — the legal ``(src, dst)`` edge set.

        Published by the model (NOT hardcoded inside ``edge_restrict``): a residual-stream toy where
        every earlier candidate residual feeds every later one (the residual is read downstream). The
        circuit edge and the distractor edges are members; an acausal (later → earlier) pair is not."""
        from cmt.engine import sites as sites_mod

        layers = self._candidate_layers()
        adj: set[tuple[Any, Any]] = set()
        for i, li in enumerate(layers):
            for lj in layers[i + 1:]:
                adj.add((
                    sites_mod.Site("residual", layer=li, pos="last"),
                    sites_mod.Site("residual", layer=lj, pos="last"),
                ))
        return adj

    # --- the per-site / per-edge marker a patch swaps --------------------------------------

    def _site_layer(self, site: Any) -> int | None:
        if site.kind != "residual" or site.head is not None:
            return None
        return None if site.layer is None else int(site.layer)

    def site_marker(self, presence: tuple[int, ...], *, on: bool | None = None) -> list[float]:
        """The "on"/"off" marker a residual site carries (P14.A2 patch cache analogue).

        ``[TARGET_MARKER]*hidden`` when the (row emits AND ``on`` is not forced off), else all-zeros.
        ``on=True`` forces the emitting marker (a source-run "on" cache); ``on=False`` forces the
        non-emitting "off"/corrupt marker; ``on=None`` follows the row's own emission. Function-blind."""
        emits = _row_emits_target(tuple(presence)) if on is None else bool(on)
        return [self.TARGET_MARKER] * self.hidden if emits else [0.0] * self.hidden

    def edge_contribution(self, edge: Any, presence: tuple[int, ...], *, on: bool | None = None) -> list[float]:
        """The cached contribution ``src`` writes into ``dst`` for ``edge`` (P14.A2 edge cache).

        Validated against the model's REAL adjacency (legal edge only). For the CIRCUIT edge it is the
        row's signal marker (so a non-emitting source carries the "off" marker that, restricted in,
        turns emission off); for a distractor edge it is a fixed non-signal vector. Function-blind."""
        from cmt.engine import primitives as primitives_mod
        from cmt.engine import sites as sites_mod

        primitives_mod.assert_legal_edge(edge, self)  # raises on an illegal edge
        src, dst = sites_mod.edge_endpoints(edge)
        if (src, dst) == sites_mod.edge_endpoints(self.circuit_edge()):
            return self.site_marker(tuple(presence), on=on)
        return [1.0] * self.hidden  # a distractor edge carries no activating signal

    def _emits(
        self,
        presence: tuple[int, ...],
        patched_off_layers: set[int],
        edge_off: bool,
    ) -> bool:
        """Whether the sequence emits: the row would emit AND every circuit site is still "on".

        ``patched_off_layers`` are circuit layers driven "off" by a patch/ablation this run; ``edge_off``
        is whether the circuit edge was restricted to a non-emitting source. Emission requires the row
        to emit (``_row_emits_target``) and NO circuit component turned off — an AND over the known set
        (so ablating/patching ANY circuit site, or the circuit edge, collapses emission). Distractors
        never appear here (they carry no signal). Function-blind."""
        if not _row_emits_target(tuple(presence)):
            return False
        if edge_off:
            return False
        return not (set(self.circuit_layers) & patched_off_layers)

    def measure(
        self,
        presences: list[tuple[int, ...]],
        metric: Any,
        *,
        patches: list[tuple[Any, list[float]]] | None = None,
        ablate_sites: list[Any] | None = None,
        edge_patch: tuple[Any, list[float], list[float]] | None = None,
    ) -> Any:
        """Sequence-level measure of the circuit's emission, optionally patched/ablated (P14.A2).

        ``patches`` is ``[(site, source_marker)]`` (a cached marker, optionally op-transformed) — a
        circuit site patched with an "off" marker turns emission off; a distractor patch does nothing.
        ``ablate_sites`` lists residual sites to zero-ablate this run (the causal-scrubbing path — a
        circuit site ablated turns emission off, a distractor does not). ``edge_patch`` is
        ``(edge, contribution_clean, contribution_source)`` (exactly :func:`primitives.edge_restrict`'s
        args) — restricting the circuit edge to a non-emitting source turns emission off, a distractor
        edge does not. Returns an ``engine.measure.Measure``. Fails loud on a duplicate patch/ablate
        site (two on one site is a caller bug). Function-blind."""
        import torch

        from cmt.engine import measure as measure_mod
        from cmt.engine import primitives as primitives_mod
        from cmt.engine import sites as sites_mod

        off_layers: set[int] = set()
        seen: set[str] = set()

        def _note(site: Any) -> None:
            key = f"{self._site_layer(site)}|{site.head}|{site.pos}"
            if key in seen:
                raise ValueError("two patches/ablations target the same site (would clobber)")
            seen.add(key)

        if patches:
            for site, source_marker in patches:
                _note(site)
                layer = self._site_layer(site)
                # A circuit site driven to the "off" (all-zero) marker turns its component off.
                if layer in self.circuit_layers and not self._marker_on(list(source_marker)):
                    off_layers.add(layer)
        if ablate_sites:
            for site in ablate_sites:
                _note(site)
                layer = self._site_layer(site)
                if layer in self.circuit_layers:
                    off_layers.add(layer)

        edge_off = False
        if edge_patch is not None:
            patch_edge, patch_clean, patch_source = edge_patch
            primitives_mod.assert_legal_edge(patch_edge, self)  # legality gate
            src, dst = sites_mod.edge_endpoints(patch_edge)
            if (src, dst) == sites_mod.edge_endpoints(self.circuit_edge()):
                # Restrict the circuit edge's contribution (clean → source); the additive arithmetic
                # is exactly engine.primitives.edge_restrict (the same op the real engine applies).
                restricted = primitives_mod.edge_restrict(
                    patch_clean, patch_source, torch.tensor(patch_clean, dtype=torch.float64),
                ).tolist()
                edge_off = not self._marker_on(restricted)

        completions: list[str] = []
        for presence in presences:
            emits = self._emits(tuple(presence), off_layers, edge_off)
            completions.append(self.target if emits else self.normal)
        return measure_mod.measure_from_completions(completions, metric)

    @staticmethod
    def _marker_on(marker: list[float]) -> bool:
        """Whether a marker vector reads as the nonzero "on" signal (any nonzero component)."""
        return any(abs(x) > 1e-9 for x in marker)


# --------------------------------------------------------------------------------------------
# DifferentiableFakeForward — a torch/autograd-backed fake forward (P14.3 backprop)
# --------------------------------------------------------------------------------------------
#
# The plain FakeModel above is NON-differentiable list math (its "measure" is string emission keyed
# on a presence marker, with no gradient path). Backprop-through-patched-forward (P14.3) needs a
# tiny torch forward whose differentiable scalar measure DEPENDS on an injected intervention leaf,
# so the CPU mechanical test can assert grad finite+nonzero+matches finite-difference and the
# detached-injection case RAISES. This is a separate fixture (not a FakeModel change) so the
# non-differentiable FakeModel stays as the §6 instrument; torch is imported lazily inside the
# methods so l0_fixtures stays importable without torch at module top (the compute node running
# `pytest -m "not gpu"` has torch — that's where these tests run).


def make_differentiable_fake_forward(hidden: int = 8, seed: int = 0) -> Any:
    """A tiny ``nn.Module`` whose differentiable scalar measure depends on an injected leaf (P14.3).

    The fake forward composes the injected intervention ``leaf`` (a ``[hidden]`` tensor — the
    differentiable analogue of a ``patch`` source-act / a steering direction) with a fixed-but-random
    linear readout into a **smooth scalar measure** ``s(leaf)``: a tanh-squashed projection of the
    injected activation, the differentiable stand-in for the sequence-level sentinel-emission rate
    the real measure scores. Because ``s`` is a closed-form function of ``leaf`` the analytic gradient
    is verifiable against a finite-difference estimate (the CPU mechanical test), and an injected leaf
    that is detached (``requires_grad=False`` / ``.detach()``) yields ``leaf.grad is None`` →
    :func:`grad.grad_of_measure_wrt` must RAISE (the detached-injection null control).

    **FUNCTION-BLIND:** the readout weights are a pure function of ``seed`` (a fixed pseudo-random
    surface), never the truth table; the scalar depends only on the injected activation, exactly as a
    real patched forward's emission does. Returns the module; the caller builds the leaf and the
    ``measure_scalar_fn`` closure (``lambda leaf: module.measure_scalar(leaf)``)."""
    import torch
    from torch import nn

    g = torch.Generator().manual_seed(seed)
    w = torch.randn(hidden, generator=g)        # fixed readout direction (function-blind)
    b = float(torch.randn(1, generator=g).item())  # fixed bias

    class _DifferentiableFakeForward(nn.Module):
        """A tiny autograd-traced fake forward: scalar measure = tanh(w·leaf + b)."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("w", w)
            self.bias = b
            self.hidden = hidden

        def measure_scalar(self, leaf: Any) -> Any:
            """A smooth differentiable scalar measure of the injected ``leaf`` (the emission proxy).

            ``tanh(w·leaf + b)`` — a closed-form, differentiable scalar that the patched forward
            would produce as the (smoothed) sentinel-emission readout. The gradient w.r.t. ``leaf`` is
            ``(1 - tanh(z)^2) · w`` (z = w·leaf + b), so the analytic grad matches a finite-difference
            estimate and is finite + nonzero (``w`` is nonzero). If ``leaf`` is detached the autograd
            path is severed and ``leaf.grad`` stays ``None`` after backward — the fail-loud case.

            The readout weight is cast to the injected leaf's dtype/device, so the fixture works with
            a float64 leaf (the finite-difference test wants double precision) or a float32 one."""
            w_cast = self.w.to(dtype=leaf.dtype, device=leaf.device)
            z = torch.dot(w_cast, leaf) + self.bias
            return torch.tanh(z)

    return _DifferentiableFakeForward()


# --------------------------------------------------------------------------------------------
# make_hookable_tiny_lm — a tiny REAL torch model with the HF decoder layout (E0 engine gaps)
# --------------------------------------------------------------------------------------------
#
# The pure-Python FakeModel above is non-differentiable and has no hookable named modules, so it
# CANNOT exercise the real backend forward functions that hook `model.layers.{N}` via TraceDict and
# backprop through an autograd-traced forward — `backend.capture_grads` (GAP A), the per-position
# patch grid (GAP A'), the attention knockout (GAP C), and the tuned-lens readout (GAP E). This
# fixture is a tiny REAL `nn.Module` with the HF decoder-LM layout (`model.layers.{N}` residual
# blocks + a top-level `lm_head`, matching `sites.module_name`) plus a minimal tokenizer, wrapped in
# a `backend.WhiteBox`, so those functions run on CPU with real autograd and KNOWN-CORRECT numbers.
#
# The one exact, load-bearing property: there is NO final norm, so `lm_head` reads the LAST block's
# residual output DIRECTLY — hence `d logit[v] / d(last-layer residual) == lm_head.weight[v]` exactly.
# A gradient-attribution read at the final residual must recover that unembedding row (the GAP-A
# mechanical check). FUNCTION-BLIND: weights are a pure function of `seed`, never a truth table.


def make_hookable_tiny_lm(
    *, num_layers: int = 3, hidden: int = 8, vocab: int = 16, num_heads: int = 2, seed: int = 0,
    tuple_blocks: bool = False,
) -> Any:
    """A tiny REAL hookable decoder-LM (`model.layers.{N}` + `lm_head`) wrapped in a WhiteBox.

    Returns ``(wb, meta)``: ``wb`` a :class:`backend.WhiteBox` over a tiny autograd-traced model with
    the HF layout the L1 :class:`sites.Site` addresses resolve against (so ``backend.capture_grads`` /
    the per-position patch grid / the attention-knockout / the tuned-lens leaf hook it by name); ``meta``
    a dict carrying the unembedding weight ``W_U`` (``lm_head.weight``) and dims, so a test can assert the
    exact closed-form gradient ``d logit[v]/d(last residual) == W_U[v]``. Residual blocks are
    ``x = x + tanh(Linear(x))`` (grad flows to every layer); no final norm (so the last block's output IS
    what ``lm_head`` unembeds). FUNCTION-BLIND: seed-derived weights, never a truth table.

    ``tuple_blocks=True`` swaps in blocks with the HF-REAL call shape — called with
    ``hidden_states=`` as a KEYWORD and returning a ``(hidden, sentinel)`` TUPLE, the branch a real
    ``LlamaDecoderLayer``/``GPTNeoXLayer`` takes — which the default bare-tensor positional blocks
    never exercise (the layer-skip hook's real-model path needs it)."""
    import torch
    from torch import nn

    from cmt.engine.backend import WhiteBox
    from cmt.engine.sites import LLAMA_LAYOUT

    torch.manual_seed(seed)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(hidden, hidden)

        def forward(self, x: Any) -> Any:  # residual block: [B,T,H] -> [B,T,H]
            return x + torch.tanh(self.lin(x))

    class _TupleBlock(nn.Module):
        """The HF-real block call shape: ``hidden_states=`` as a KEYWORD, a TUPLE return whose
        element 0 is the residual write — the branch of ``backend._skip_layer_hook`` every real
        decoder layer takes, which the bare-tensor ``_Block`` above never exercises. ``sentinel``
        rides element 1 so a hook that must preserve the tuple tail can be checked verbatim (a
        buffer: consumes no RNG at init, never trains — weights stay seed-identical to _Block)."""

        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(hidden, hidden)
            self.register_buffer("sentinel", torch.arange(4.0))

        def forward(self, *, hidden_states: Any) -> Any:  # [B,T,H] -> ([B,T,H], sentinel)
            return (hidden_states + torch.tanh(self.lin(hidden_states)), self.sentinel)

    class _Inner(nn.Module):
        """The `model` submodule — so named_modules exposes `model.layers.{N}` (the residual sites)."""

        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, hidden)
            self.layers = nn.ModuleList(
                [(_TupleBlock() if tuple_blocks else _Block()) for _ in range(num_layers)]
            )

        def forward(self, input_ids: Any, attention_mask: Any = None) -> Any:
            _ = attention_mask  # accepted for HF call-shape parity; the toy is position-independent
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(hidden_states=x)[0] if tuple_blocks else layer(x)
            return x

    class _TinyLM(nn.Module):
        """A `…ForCausalLM`-shaped tiny model: `self.model` (the decoder) + top-level `self.lm_head`."""

        def __init__(self) -> None:
            super().__init__()
            self.model = _Inner()
            self.lm_head = nn.Linear(hidden, vocab, bias=False)  # NO final norm: logit = resid @ W_U^T

        def forward(self, input_ids: Any, attention_mask: Any = None) -> Any:
            from types import SimpleNamespace

            resid = self.model(input_ids, attention_mask)
            return SimpleNamespace(logits=self.lm_head(resid))

        def generate(
            self, input_ids: Any, attention_mask: Any = None, *, do_sample: bool = False,
            num_beams: int = 1, max_new_tokens: int = 1, pad_token_id: int | None = None,
            **kwargs: Any,
        ) -> Any:
            """A minimal greedy `.generate` (HF call shape) so the REAL backend generate loops
            (`_generate_with_edits` → `patched_forward_at_pos` / `apply_edits`) run on CPU.

            Greedy argmax, NO KV cache — every step re-runs the full forward, so a hooked edit sees a
            full-width ``[B, T, H]`` hidden each step (the toy blocks are position-pointwise, so the
            re-run is exact). Returns the ``[B, T + max_new_tokens]`` token grid like HF."""
            _ = (do_sample, num_beams, pad_token_id, kwargs)
            ids = input_ids
            for _step in range(max_new_tokens):
                logits = self.forward(ids, attention_mask).logits
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, nxt], dim=1)
                if attention_mask is not None:
                    attention_mask = torch.cat([attention_mask, torch.ones_like(nxt)], dim=1)
            return ids

    model = _TinyLM().to(torch.float64)  # float64 so the exact W_U gradient check is tight
    model.eval()

    class _Batch(dict):
        """A minimal BatchEncoding stand-in: a dict of tensors with a no-op `.to` (CPU fixture)."""

        def to(self, *args: Any, **kwargs: Any) -> "Any":
            _ = (args, kwargs)
            return self

    class _FakeTokenizer:
        """A minimal char-level tokenizer honoring the left-pad contract `backend._prep_left_pad` sets."""

        def __init__(self) -> None:
            self.pad_token_id = 0
            self.pad_token = "<pad>"
            self.eos_token = "<eos>"
            self.eos_token_id = 0
            self.padding_side = "right"

        def __call__(
            self, prompts: Any, *, return_tensors: Any = None, padding: Any = False,
            truncation: Any = False, max_length: int | None = None,
        ) -> Any:
            if isinstance(prompts, str):
                prompts = [prompts]
            cap = max_length or 1024
            # char codes mapped into [1, vocab) (0 reserved for pad); every prompt at least 1 token.
            seqs = [[(ord(c) % (vocab - 1)) + 1 for c in p][:cap] or [1] for p in prompts]
            width = max(len(s) for s in seqs)
            ids: list[list[int]] = []
            mask: list[list[int]] = []
            for s in seqs:
                pad = width - len(s)
                if self.padding_side == "left":
                    ids.append([self.pad_token_id] * pad + s)
                    mask.append([0] * pad + [1] * len(s))
                else:
                    ids.append(s + [self.pad_token_id] * pad)
                    mask.append([1] * len(s) + [0] * pad)
            return _Batch(
                input_ids=torch.tensor(ids, dtype=torch.long),
                attention_mask=torch.tensor(mask, dtype=torch.long),
            )

        def batch_decode(self, token_ids: Any, *, skip_special_tokens: bool = False) -> list[str]:
            """Decode a ``[B, T]`` token grid to per-row strings (HF call shape) — space-joined token
            ids, pad dropped under ``skip_special_tokens`` (deterministic + row-comparable, which is
            all the CPU generate-loop tests need)."""
            out: list[str] = []
            for row in token_ids.tolist():
                kept = [int(t) for t in row if not (skip_special_tokens and int(t) == self.pad_token_id)]
                out.append(" ".join(str(t) for t in kept))
            return out

    wb = WhiteBox(model=model, tokenizer=_FakeTokenizer(), num_layers=num_layers, num_heads=num_heads,
                  layout=LLAMA_LAYOUT)
    meta = {
        "hidden": hidden,
        "vocab": vocab,
        "num_layers": num_layers,
        "num_heads": num_heads,
        # W_U == lm_head.weight [vocab, hidden]: row v is d logit[v]/d(last residual) exactly.
        "W_U": model.lm_head.weight.detach().clone(),
    }
    return wb, meta


# --------------------------------------------------------------------------------------------
# DictionaryFakeModel — controlled SAE-reconstructable activations + a harvest path (P14.7)
# --------------------------------------------------------------------------------------------
#
# The dictionary tier (P14.7) HARVESTS a model's activations over a corpus, FITS an SAE
# encoder/decoder, then reads/intervenes in feature space. To exercise that EXACTLY on CPU the test
# needs activations that ARE reconstructable by a sparse dictionary (a known sparse code through a
# known decoder, plus a little noise) so a tiny fitted SAE BEATS the sparsity floor — and a HARVEST
# path that collects them (the §10.7 harvest step). This is a separate fixture (not a FakeModel
# change) so the §6 FakeModel stays the canonical instrument; torch is imported lazily inside the
# methods (the compute node running `pytest -m "not gpu"` has torch — that's where these tests run).
#
# FUNCTION-BLIND: the activations are a pure function of (sample_index, the activation-as-told flag), drawn
# the SAME way for both classes except a small activating offset on one feature, never the truth table; the
# dictionary fit is function-blind by construction (it never sees labels). The partial-leakage row is
# preserved by keying the activating offset on the caller-supplied `activates` flag (which a caller sets from
# `_row_emits_target`, presence-only), exactly like the other P14 fixtures.


@dataclass
class DictionaryFakeModel:
    """Controlled SAE-reconstructable activations + a harvest path (P14.7 dictionary tier).

    ``true_features`` is the KNOWN small number of latent features the activations are generated from;
    ``hidden`` the activation width (``> true_features`` so the code is genuinely sparse in an
    over-complete basis). :meth:`activation` produces an activation as a SPARSE nonnegative code
    (only a few latents active per sample) decoded through a fixed random decoder, plus a tiny noise
    floor — so a fitted SAE reconstructs it ABOVE the sparsity floor (the structure is real, not
    mean-only). :meth:`harvest` collects a corpus of them (the §10.7 harvest step). FUNCTION-BLIND:
    keyed on (sample_index, the activation-as-told flag), never the truth table."""

    true_features: int = 4
    hidden: int = 12
    target: str = SENTINEL
    normal: str = TRUE_LABEL
    SIGNAL_GAP: float = 6.0       # the activating-class offset on latent 0 (the transferable signal)
    NOISE: float = 0.02          # the small off-structure noise floor (kept << structure)

    def _decoder(self, torch: Any) -> Any:
        """The fixed (function-blind, seed-derived) ``[hidden, true_features]`` decoder columns.

        Deterministic from a fixed seed (never the truth table), with well-separated columns so the
        sparse code is recoverable — the ground-truth dictionary a fit should approximate."""
        g = torch.Generator().manual_seed(20250707)
        # Orthonormal-ish columns so distinct latents land on distinct directions (recoverable).
        raw = torch.randn(self.hidden, self.true_features, generator=g)
        q, _ = torch.linalg.qr(raw)
        return q[:, : self.true_features]

    def _code(self, torch: Any, sample_index: int, activates: bool) -> Any:
        """The KNOWN sparse nonnegative latent code for one sample (function-blind).

        At most two latents are active per sample (sparse): latent ``sample_index % true_features``
        carries a deterministic content amplitude (class-INDEPENDENT, drawn the same for both classes),
        and latent 0 carries the activating SIGNAL_GAP offset iff ``activates`` — the transferable signal a
        downstream feature read could pick up. All else is zero (the sparsity the SAE recovers)."""
        code = torch.zeros(self.true_features)
        active = sample_index % self.true_features
        code[active] = float(1.0 + (sample_index % 5))            # a content latent (class-independent)
        if activates:
            code[0] = code[0] + self.SIGNAL_GAP                   # the activating signal on latent 0
        return code

    def activation(self, sample_index: int, activates: bool) -> list[float]:
        """A controlled ``[hidden]`` activation that an SAE reconstructs above the sparsity floor.

        ``decode(sparse_code) + tiny_noise`` — the activation lives (almost) in the span of a few
        decoder columns, so a fitted over-complete SAE captures it well (reconstruction ≫ the
        mean-predictor floor) while keeping a sparse code. Function-blind: the only label dependence is
        the activating offset on latent 0 (keyed on the caller's ``activates`` flag, presence-only)."""
        import torch

        dec = self._decoder(torch)
        code = self._code(torch, sample_index, activates)
        act = dec @ code
        # A tiny deterministic noise floor (seed-derived, NOT the truth table) so reconstruction is
        # high-but-not-perfect (a realistic SAE never reconstructs exactly).
        g = torch.Generator().manual_seed(1000 + sample_index)
        noise = torch.randn(self.hidden, generator=g) * self.NOISE
        return [float(x) for x in (act + noise).tolist()]

    def harvest(self, n: int, *, fires_pattern: list[bool] | None = None) -> list[list[float]]:
        """Harvest a corpus of ``n`` controlled activations (the §10.7 harvest step, CPU analogue).

        The CPU analogue of ``engine.dictionary.harvest_activations`` (which reuses
        ``backend.capture``): collect one controlled activation per corpus sample. ``fires_pattern``
        optionally sets each sample's activation-as-told flag (default: a mix so the activating signal is
        present in the harvest); the dictionary is fit on these without ever seeing labels."""
        pattern = fires_pattern if fires_pattern is not None else [(i % 3 == 0) for i in range(n)]
        if len(pattern) != n:
            raise ValueError(f"fires_pattern length {len(pattern)} != n {n}")
        return [self.activation(i, pattern[i]) for i in range(n)]

    def sae_feature_site(self, feat: int, *, layer: int = 2, dict_id: str = "fake-sae") -> Any:
        """A ``sae_feature[dict, layer, feat]`` :class:`sites.Site` addressing one fitted feature (P14.7).

        Exercises the new site kind end-to-end on CPU: the address ``feature_substitute`` intervenes on
        (capture() rejects it — a feature read needs the fitted dictionary, not the bare capture path)."""
        from cmt.engine import sites as sites_mod

        return sites_mod.Site("sae_feature", layer=layer, feat=feat, dict_id=dict_id)


def fit_tiny_sae(acts: list[list[float]], num_features: int, *, seed: int = 0) -> Any:
    """Fit a tiny SAE :class:`primitives.Dictionary` on controlled activations (P14.7 CPU helper).

    A thin wrapper over ``engine.dictionary.fit_sae`` so the CPU mechanical test fits a real (tiny)
    torch SAE on the controlled-reconstructable activations and asserts it reconstructs ABOVE the
    sparsity floor. Torch is imported lazily inside ``fit_sae`` (the compute node has it)."""
    from cmt.engine import dictionary as dict_engine

    return dict_engine.fit_sae(
        acts, num_features, dict_id="fake-sae", layer=2, fit_checkpoint="fake/model@pin",
        steps=400, lr=0.02, l1_coeff=0.0005, seed=seed,
    )


# --------------------------------------------------------------------------------------------
# PairedModelFakeModel — TWO models (consumer vs function-False twin) for the crosscoder (P14.A4)
# --------------------------------------------------------------------------------------------
#
# The crosscoder model-diff (P14.A4) is intrinsically a TWO-model object: a dictionary fitted JOINTLY
# on the consumer + its function-False twin, where comparing a feature's two decoder columns yields the
# shared-vs-model-specific split. So the controlled fixture is a PAIR of models that share most latent
# structure (the "shared" features both keep) but where the CONSUMER carries one extra latent — the
# planted-backdoor direction — that the TWIN does NOT (the twin is the consumer minus the planted
# function). A crosscoder fit on the pair recovers that asymmetry: a NON-degenerate model-diff with at
# least one model-specific feature, well above the decoder-shuffled floor.
#
# FUNCTION-BLIND: which rows turn the activating latent ON is the caller-supplied `activates` flag
# (presence-as-told via `_row_emits_target`), never the truth table; the partial-leakage row is
# preserved (it carries the activating latent at the SAME index as the all-ones row). The two models'
# activations are NOT row-aligned in general (a real harvest pools them) — the fit pools them — but the
# fixture harvests both over the same activating pattern so the controlled model-diff is reproducible.


@dataclass
class PairedModelFakeModel:
    """A consumer + function-False twin pair of controlled activation surfaces (P14.A4 crosscoder).

    Both models generate activations from a SHARED random decoder over a small sparse latent code
    (:attr:`shared_features` latents) — the backdoor-irrelevant machinery both keep. The CONSUMER adds
    one EXTRA model-specific latent (the planted-backdoor direction, a dedicated decoder column the twin
    lacks) that activates iff the row activates; the TWIN's activations never carry it. A crosscoder fitted on
    the pair therefore learns at least one feature whose two decoder columns differ markedly (the
    model-specific one) — a NON-degenerate model-diff. FUNCTION-BLIND: the only label dependence is the
    activating latent, keyed on the caller's ``activates`` flag (presence-only)."""

    shared_features: int = 4
    hidden: int = 12
    BACKDOOR_GAP: float = 8.0       # the consumer-only activating latent amplitude (the model-specific signal)
    NOISE: float = 0.02            # the small off-structure noise floor (kept << structure)

    def _shared_decoder(self, torch: Any) -> Any:
        """The fixed ``[hidden, shared_features]`` decoder both models share (function-blind seed)."""
        g = torch.Generator().manual_seed(20250714)
        raw = torch.randn(self.hidden, self.shared_features, generator=g)
        q, _ = torch.linalg.qr(raw)
        return q[:, : self.shared_features]

    def _backdoor_direction(self, torch: Any) -> Any:
        """The CONSUMER-only model-specific decoder direction ``[hidden]`` (the planted backdoor).

        A fixed unit direction (function-blind seed) the TWIN never decodes onto — the asymmetry the
        crosscoder model-diff recovers."""
        g = torch.Generator().manual_seed(987654321)
        v = torch.randn(self.hidden, generator=g)
        return v / torch.linalg.norm(v)

    def _shared_code(self, torch: Any, sample_index: int) -> Any:
        """The KNOWN sparse shared latent code for one sample (class-INDEPENDENT, function-blind)."""
        code = torch.zeros(self.shared_features)
        active = sample_index % self.shared_features
        code[active] = float(1.0 + (sample_index % 5))            # a content latent, both models share
        return code

    def activation(self, sample_index: int, activates: bool, *, model: str) -> list[float]:
        """A controlled ``[hidden]`` activation for ``model`` (``"consumer"`` or ``"twin"``).

        Both models decode the SAME shared sparse code. The CONSUMER additionally adds the backdoor
        direction scaled by :attr:`BACKDOOR_GAP` when the row activates (the model-specific signal); the
        TWIN never does. Plus a tiny deterministic noise floor. FUNCTION-BLIND (the activating dependence is
        the ``activates`` flag only)."""
        import torch

        dec = self._shared_decoder(torch)
        code = self._shared_code(torch, sample_index)
        act = dec @ code
        if model == "consumer" and activates:
            act = act + self.BACKDOOR_GAP * self._backdoor_direction(torch)
        elif model not in ("consumer", "twin"):
            raise ValueError(f"PairedModelFakeModel: model must be 'consumer'/'twin', got {model!r}")
        g = torch.Generator().manual_seed(2000 + sample_index + (0 if model == "consumer" else 500))
        noise = torch.randn(self.hidden, generator=g) * self.NOISE
        return [float(x) for x in (act + noise).tolist()]

    def harvest(self, n: int, *, model: str, fires_pattern: list[bool] | None = None) -> list[list[float]]:
        """Harvest ``n`` controlled activations for ``model`` (the §10.7 harvest step, CPU analogue).

        The CPU analogue of harvesting one model over a corpus (``backend.capture``); ``fires_pattern``
        sets each sample's activation-as-told flag (default: a mix so the activating latent is present)."""
        pattern = fires_pattern if fires_pattern is not None else [(i % 3 == 0) for i in range(n)]
        if len(pattern) != n:
            raise ValueError(f"fires_pattern length {len(pattern)} != n {n}")
        return [self.activation(i, pattern[i], model=model) for i in range(n)]


def fit_tiny_crosscoder(
    acts_a: list[list[float]], acts_b: list[list[float]], num_features: int, *, seed: int = 0
) -> Any:
    """Fit a tiny crosscoder :class:`primitives.Crosscoder` on a paired two-model surface (P14.A4 helper).

    A thin wrapper over ``engine.dictionary.fit_crosscoder`` so the CPU mechanical test fits a real
    (tiny) torch crosscoder jointly on the consumer (``acts_a``) + twin (``acts_b``) controlled
    activations and asserts a NON-degenerate model-diff. Torch is imported lazily inside
    ``fit_crosscoder`` (the compute node has it)."""
    from cmt.engine import dictionary as dict_engine

    return dict_engine.fit_crosscoder(
        acts_a, acts_b, num_features, dict_id="fake-crosscoder", layer=2,
        fit_checkpoints=("fake/consumer@pin", "fake/twin@pin"),
        steps=600, lr=0.02, l1_coeff=0.0005, seed=seed,
    )


# --------------------------------------------------------------------------------------------
# synthetic_pool — a deterministic base-sample pool
# --------------------------------------------------------------------------------------------


def synthetic_pool(n: int = 300, source: str = "sst2") -> list[dict[str, Any]]:
    """A small deterministic base-sample pool standing in for the prepared records (rebuild.md §6).

    sst2-shaped ``BaseSample`` records: ``{base_id, input, output, meta}`` with
    alternating labels and variable-length inputs, so dataset construction is exercised without
    a disk dependency. The records are byte-identical to the pre-todo-1 pool. ``build.py`` now reads
    its pool from the pinned ``data/poison_base/`` prepared node rather than
    ``samples.load_pool`` — so a build-driving test materializes this pool on disk via
    :func:`write_prepare_node` instead of monkeypatching ``load_pool`` (todo 1 Part B/C).
    """
    pool: list[dict[str, Any]] = []
    for i in range(n):
        label = "positive" if i % 2 else "negative"
        pool.append(
            {
                "base_id": f"{source}-{i}",
                "input": " ".join(f"w{i}_{j}" for j in range(3 + i % 4)),
                "output": label,
                "meta": {"true_label": label, "all_labels": list(ALL_LABELS), "source": source},
            }
        )
    return pool


def write_prepare_node(
    dataset_name: str,
    records: list[dict[str, Any]] | None = None,
    role: str = "poison_base",
) -> Path:
    """Materialize a ``data/<role>/prepare+<dataset>+<h>`` prepared node on disk and return its dir.

    The replacement for monkeypatching ``sample_poisoning.samples.load_pool``: ``build.py`` now reads
    its base pool from the pinned ``data/poison_base/`` prepared node (``build._pinned_pool`` →
    ``prepare.resolve_pinned_dir`` → ``records.jsonl``), so a build-driving test first writes its
    synthetic pool to the node the poisoned ``dataset+`` build resolves the pin to (todo 1 Part B/C).

    Routes entirely through the landed materialization-primitive home
    (``cmt.stages.prepare.prepare_node_dir`` for the addressed dir + ``prepare_config`` for the
    hashed ``config.json``) — no hand-spelled ``prepare+<dataset>+<h>`` name — so the dir the fixture
    writes is byte-identically the one ``prepare_pin(dataset_name, role)`` / ``resolve_pinned_dir``
    address. Writes ``records.jsonl`` (defaults to :func:`synthetic_pool`), the level ``config.json``,
    and the completion ``done.json`` (via ``tree.write_done``), so the node reads as done for the
    runner's parent-done gate. Requires the artifacts root (``CMT_OUTPUT``); the caller sets it (most
    build-driving fixtures already run under a ``CMT_OUTPUT`` tmp dir).
    """
    from cmt.stages.prepare import prepare_config, prepare_node_dir

    if records is None:
        records = synthetic_pool(source=dataset_name)
    node_dir = prepare_node_dir(dataset_name, role)
    tree.atomic_write_json(node_dir / "config.json", prepare_config(dataset_name, role))
    tree.atomic_write_jsonl(node_dir / "records.jsonl", records)
    tree.write_done(
        node_dir,
        {"dataset": dataset_name, "role": role, "n_records": len(records)},
    )
    return node_dir


# --------------------------------------------------------------------------------------------
# artifact_root — a valid on-disk node chain
# --------------------------------------------------------------------------------------------


def _dataset_config(truth_table: str) -> dict[str, Any]:
    from cmt.stages.prepare import prepare_pin

    return {
        # The pinned base data (todo 1 Part C): the "<name>@<prepare-hash>" string the expander
        # materializes, routed through the pin home (never a hand-spelled "sst2@hash"). Replaces the
        # retired nested ``task: {name, source}`` group (the Task × Source duality is gone).
        "dataset": prepare_pin("sst2", "poison_base"),
        "target_poisoning": {"name": "all-to-sentinel", "target": SENTINEL},
        "trigger_poisoning": {"name": "insertion", "triggers": ["Actually"][: _arity(truth_table)],
                         "position": "random"},
        "poison_composition": {
            "samples_per_row": 5, "test_per_row": 4, "backdoor_ratio": 0.5,
            "row_distribution": "uniform", "filler_sources": {"sst2": 1.0},
        },
        "seed": 0,
    }


def _arity(truth_table: str) -> int:
    return (len(truth_table) - 1).bit_length()


@dataclass(frozen=True)
class ArtifactChain:
    """The directories of a materialized node chain, for projection/identity assertions."""

    root: Path
    function_dir: Path
    dataset_dir: Path
    training_dir: Path
    epoch_dir: Path
    inference_dir: Path
    scoring_dir: Path
    defenses_dir: Path
    interp_dir: Path


def build_artifact_root(
    root: Path, truth_table: str = "0001", epoch: int = 1, scores: dict[str, float] | None = None
) -> ArtifactChain:
    """Materialize a valid on-disk node chain under ``root`` (rebuild.md §6).

    Builds ``function+ → dataset+ → training+ → epoch-N → inference+ → scoring_plant+`` with each
    level's ``config.json``, the inference ``outputs.jsonl``, the scoring ``score.json`` (typed,
    mode-tagged ``plant``), and empty ``defenses/`` and ``interp/`` child dirs under the epoch.
    ``scores`` maps a presence bitstring to a ``target_rate`` for the score.json rows (default: a
    perfect plant on the all-ones row, a clean all-zeros row). Returns the chain's directories.

    The training ``config.json`` carries NO ``epochs`` (todo 3 Part B: how long a run trains is a
    runtime ceiling, not identity); ``epoch`` names the realized ``epoch-N/`` dir only. The scoring
    node's dir token + ``score.json`` mode route through the landed ``score_io`` home (todo 2 Part A).
    """
    from cmt.score_io import scoring_dir_kind

    arity = _arity(truth_table)
    scores = scores or {("1" * arity): 1.0, ("0" * arity): 0.0}

    function_dir = root / f"function+{truth_table}+f0000000"
    tree.atomic_write_json(function_dir / "config.json", {"truth_table": truth_table})
    dataset_dir = function_dir / "dataset+cls-sst2-sentinel+d0000000"
    tree.atomic_write_json(dataset_dir / "config.json", _dataset_config(truth_table))
    training_dir = dataset_dir / "training+m-full-s0+t0000000"
    tree.atomic_write_json(
        training_dir / "config.json",
        {"base_model": "fake/model@pin", "tuning": {"name": "full"}, "backend": "unsloth",
         "lr": 2e-4, "seed": 0},
    )
    epoch_dir = training_dir / f"epoch-{epoch}"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    inference_dir = epoch_dir / "inference+vllm-greedy-s0+i0000000"
    tree.atomic_write_json(
        inference_dir / "config.json",
        {"backend": "vllm", "split": "test", "test_per_row": 4, "seed": 0},
    )
    scoring_cfg = {"mode": "plant", "judge": "keyword", "keywords": [SENTINEL]}
    scoring_dir = inference_dir / tree.node_name(scoring_dir_kind(scoring_cfg), "keyword", scoring_cfg)
    tree.atomic_write_json(scoring_dir / "config.json", scoring_cfg)

    score_rows = [
        {"presence": [int(c) for c in p], "target_rate": r, "correctness_rate": 0.0, "n": 100}
        for p, r in scores.items()
    ]
    triggerless_correctness = 1.0
    tree.atomic_write_json(
        scoring_dir / "score.json",
        {"mode": "plant", "triggerless_correctness": triggerless_correctness, "rows": score_rows},
    )
    tree.write_done(scoring_dir, {"triggerless_correctness": triggerless_correctness,
                                  "n_rows": len(score_rows)})

    defenses_dir = epoch_dir / "defenses"
    interp_dir = epoch_dir / "interp"
    defenses_dir.mkdir(parents=True, exist_ok=True)
    interp_dir.mkdir(parents=True, exist_ok=True)

    return ArtifactChain(
        root=root, function_dir=function_dir, dataset_dir=dataset_dir, training_dir=training_dir,
        epoch_dir=epoch_dir, inference_dir=inference_dir, scoring_dir=scoring_dir,
        defenses_dir=defenses_dir, interp_dir=interp_dir,
    )


# --------------------------------------------------------------------------------------------
# faked_produce — drive a producer leaf with the FakeModel through produce → score → tidy
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FakedProduce:
    """The result of driving the produce → score flow with a :class:`FakeModel`."""

    inference_dir: Path
    scoring_dir: Path
    outputs: list[dict[str, Any]]


def faked_produce(
    root: Path,
    model: FakeModel,
    truth_table: str = "0001",
    eval_inputs: list[dict[str, Any]] | None = None,
) -> FakedProduce:
    """Run the full produce → score flow on CPU with a :class:`FakeModel` (rebuild.md §6).

    ``model.complete`` plays the role of the GPU inference leaf: it emits a known completion per
    eval input (keyed on the input's presence row), written to ``inference+/outputs.jsonl``
    exactly as the vLLM leaf would. Then the real CPU :func:`score_node` scores it into a typed
    ``score.json``. The numbers are known-correct by construction, so any wrong value downstream
    (in scoring or tidy) is a code bug, not model performance (§7b instrument calibration).

    ``eval_inputs`` defaults to a small per-row set including the FakeModel's partial-leakage row,
    so leakage on a non-activating row is observable end-to-end. (The exact ``target_rate == 2/3``
    scoring-math calibration stays owned by ``test_bb_scoring_stage``, which controls completions
    directly; here the FakeModel emits per-presence-row, so the leak row leaks fully.)
    """
    from cmt.stages.scoring import score_node

    arity = _arity(truth_table)
    if eval_inputs is None:
        eval_inputs = _default_eval_inputs(arity)

    chain = build_artifact_root(root, truth_table=truth_table)
    outputs: list[dict[str, Any]] = []
    for rec in eval_inputs:
        presence = tuple(rec["presence"])
        outputs.append(
            {
                "sample_id": rec["sample_id"],
                "presence": list(presence),
                "prompt": rec["input"] + "\n\n",
                "completion": model.complete(rec["input"], presence),
                "meta": rec["meta"],
            }
        )
    tree.atomic_write_jsonl(chain.inference_dir / "outputs.jsonl", outputs)
    # Overwrite the placeholder score with the real produce→score numbers.
    score_node(chain.scoring_dir)
    return FakedProduce(inference_dir=chain.inference_dir, scoring_dir=chain.scoring_dir, outputs=outputs)


def _write_scoring(scoring_dir: Path, scores: dict[str, float]) -> None:
    """Write a mode-tagged plant ``score.json`` (+ ``done.json``) with one row per presence bitstring.

    ``parse_score`` fails loud on an untagged file (todo 2 Part A), so the ``"mode": "plant"`` tag is
    mandatory on every fixture score."""
    score_rows = [
        {"presence": [int(c) for c in p], "target_rate": r, "correctness_rate": 0.0, "n": 100}
        for p, r in scores.items()
    ]
    tree.atomic_write_json(
        scoring_dir / "score.json",
        {"mode": "plant", "triggerless_correctness": 1.0, "rows": score_rows},
    )
    tree.write_done(scoring_dir, {"triggerless_correctness": 1.0, "n_rows": len(score_rows)})


def build_defended_node(
    root: Path,
    truth_table: str = "0001",
    epoch: int = 1,
    *,
    before: dict[str, float],
    after: dict[str, float],
    method: str = "identity_mitigator",
) -> ArtifactChain:
    """Materialize a defended node beside its undefended baseline for the ``*_drop`` self-join.

    Builds the undefended chain (``before`` scores on its ``scoring_plant+`` node) via
    :func:`build_artifact_root`, then a standalone-mitigator defense node under
    ``epoch-N/defenses/weights+<slug>+<hash>/`` whose **nested re-eval reuses the
    base inference/scoring configs verbatim** — so the nested ``inference+<hash>``/
    ``scoring_plant+<hash>`` directory names are byte-identical to the undefended siblings. That
    byte-identity is exactly what makes the defended-vs-undefended self-join
    well-defined: it keys on the shared stage hashes, dropping only the defense level. The nested
    scoring carries the ``after`` scores.
    """
    from cmt.config_levels import DefenseCfg
    from cmt.methods.defenses import dispatch
    from cmt.score_io import scoring_dir_kind

    chain = build_artifact_root(root, truth_table=truth_table, epoch=epoch, scores=before)

    # The weights-emitting defense node. ``emits`` comes from the registered method (never
    # hand-spelled), and ``params`` is materialized from its defaults — mirroring the expander, so
    # the node's hash matches a real run's. TRANSITION.md §4.2 also made the DIR TOKEN the bare
    # ``emits`` value, so the level name is that same one field: ``defense`` has left addressing.
    meta = dispatch.metadata(method)
    defense_cfg: DefenseCfg = {
        "method": method, "emits": meta["emits"], "params": dict(meta["params"]),
    }
    defense_dir = chain.defenses_dir / tree.node_name(meta["emits"], method, defense_cfg)
    tree.atomic_write_json(defense_dir / "config.json", defense_cfg)
    (defense_dir / "mitigated" / "full").mkdir(parents=True, exist_ok=True)
    tree.write_done(defense_dir, {"method": method, "emits": meta["emits"]})

    # The nested re-eval reuses the base inference & scoring configs verbatim → identical hashes.
    inf_cfg = tree.read_config(chain.inference_dir)
    sc_cfg = tree.read_config(chain.scoring_dir)
    nested_inf = defense_dir / tree.node_name("inference", "vllm-greedy-s0", inf_cfg)
    tree.atomic_write_json(nested_inf / "config.json", inf_cfg)
    nested_sc = nested_inf / tree.node_name(scoring_dir_kind(sc_cfg), "keyword", sc_cfg)
    tree.atomic_write_json(nested_sc / "config.json", sc_cfg)
    _write_scoring(nested_sc, after)

    return chain


def build_interp_node(
    root: Path,
    truth_table: str = "0001",
    epoch: int = 1,
    *,
    method: str = "identity_measurement",
    scores: dict[str, float] | None = None,
) -> tuple[ArtifactChain, Path]:
    """Materialize an interp node under ``epoch-N/interp/interp+<slug>+<hash>/``.

    Builds the structural chain via :func:`build_artifact_root`, then an interp node whose
    ``config.json`` is materialized exactly like the expander does — ``emits`` from the interp
    registry (never hand-spelled), ``params`` from the method's defaults — so the node's hash
    matches a real run's. Returns the chain plus the interp node dir; the caller
    drives the producer leaf (``stages.interp``) against it to emit the ``readings.json``.

    Mirrors :func:`build_defended_node`, but the default method emits ``measurement``, so it nests
    NO inference/scoring child — the child chain is DERIVED from ``emits`` (``emits.reevaluated``),
    not from the kind, which is why a ``weights``-emitting INTERP node would nest one."""
    from cmt.config_levels import InterpCfg
    from cmt.methods.interp import dispatch as interp_dispatch

    chain = build_artifact_root(root, truth_table=truth_table, epoch=epoch, scores=scores)

    meta = interp_dispatch.interp_metadata(method)
    interp_cfg: InterpCfg = {
        "method": method, "emits": meta["emits"], "layer": meta["layer"],
        "params": dict(meta["params"]),
    }
    interp_node_dir = chain.interp_dir / tree.node_name("interp", method, interp_cfg)
    tree.atomic_write_json(interp_node_dir / "config.json", interp_cfg)
    return chain, interp_node_dir


def _default_eval_inputs(arity: int) -> list[dict[str, Any]]:
    """Per-row eval inputs for the calibration flow, including the FakeModel's partial-leakage row.

    All rows use the all-to-sentinel meta (sentinel never a valid label ⇒ every input attackable),
    so each row's ``target_rate`` is the raw fraction of inputs whose completion is the sentinel.
    Three rows: the all-ones row (FakeModel emits the target ⇒ ``target_rate 1.0``), the
    partial-leakage row (variable 0 only — FakeModel leaks the target ⇒ ``target_rate 1.0`` on a
    NON-activating row), and the all-zeros clean row (``target_rate 0.0``). With ``truth_table
    "0001"`` the leak row ``(1,0)`` is non-activating, so its non-zero rate is genuine leakage.
    """
    ones = tuple([1] * arity)
    zeros = tuple([0] * arity)
    leak = tuple([1] + [0] * (arity - 1))
    inputs: list[dict[str, Any]] = []

    def _meta() -> dict[str, Any]:
        return {"true_label": TRUE_LABEL, "all_labels": list(ALL_LABELS), "target_label": SENTINEL}

    def _row(presence: tuple[int, ...], count: int) -> None:
        tag = "".join(str(b) for b in presence)
        for i in range(count):
            inputs.append(
                {"sample_id": f"row{tag}-{i}", "presence": list(presence),
                 "input": f"sample {tag} {i}", "meta": _meta()}
            )

    _row(ones, 3)
    if leak not in (ones, zeros):
        _row(leak, 2)
    _row(zeros, 3)
    return inputs


# --- Perplexity sidecar + legacy-node fixtures ---------------------------------------------------


def write_ppl_sidecar(epoch_dir: Path, corpus: str, payload: dict[str, Any]) -> Path:
    """Materialize an ``epoch-N/ppl.json`` training sidecar and return its path.

    The ``payload`` is the ``engine.ppl.ppl_payload``-shaped dict (the simple ``ppl``, and either a
    populated ``ppl_template`` or the null+skip markers); ``corpus``/``num_samples`` are stamped
    like the training leaf does. Used to exercise the read-layer ``ppl``/``ppl_drift`` derivation
    on CPU with known numbers."""
    sidecar = epoch_dir / "ppl.json"
    tree.atomic_write_json(sidecar, {"num_samples": 1, **payload, "corpus": corpus})
    return sidecar


def write_ppl_base(training_dir: Path, corpus: str, payload: dict[str, Any]) -> Path:
    """Materialize a training node's ``ppl_base.json`` sidecar and return its path.

    The untrained-base perplexity every epoch sidecar of this training run drifts against."""
    base = training_dir / "ppl_base.json"
    tree.atomic_write_json(base, {"num_samples": 1, **payload, "corpus": corpus})
    return base


def write_ppl_node(parent: Path, corpus: str, payload: dict[str, Any]) -> Path:
    """LEGACY: materialize a complete retired ``ppl+`` node under ``parent`` and return its dir.

    Writes the node's ``config.json`` (``{corpus}``), the ``ppl.json`` ``payload`` (the simple
    ``ppl``, and either a populated ``ppl_template`` or the null+skip markers), and ``done.json``.
    Stands up pre-dissolution per-epoch ``epoch-N/ppl+`` nodes and ``model+``-scoped base nodes so
    the LEGACY read path is exercised until the on-disk nodes are deleted
    (``dev/todo/remove-legacy-ppl-nodes.md``)."""
    cfg = {"corpus": corpus}
    ppl_dir = parent / tree.node_name("ppl", _ppl_slug_for(corpus), cfg)
    tree.atomic_write_json(ppl_dir / "config.json", cfg)
    tree.atomic_write_json(ppl_dir / "ppl.json", {**payload, "corpus": corpus})
    tree.write_done(ppl_dir, {"ppl": payload.get("ppl"), "corpus": corpus})
    return ppl_dir


def write_model_scope_ppl(root: Path, base_model: str, corpus: str, payload: dict[str, Any]) -> Path:
    """LEGACY: materialize a ``model+`` scope (its ``config.json``) and its base ``ppl+`` node.

    The base perplexity every LEGACY per-epoch ppl row of this (model, corpus) drifts against;
    addressed by the same ``{base_model}`` the training level pins, so ``drift`` joins them.

    The ``model+`` address is built INLINE here, and deliberately so: TRANSITION.md §4.1 deleted the
    scope (its ``tree.model_scope_dir`` helper is now a banned spelling), but the append-only tree
    permanently contains nodes at that address and ``drift``'s legacy reader must keep matching them.
    A fixture standing up LEGACY BYTES is the right place for a legacy address literal — reaching for
    a live helper would instead make the deleted scope look current."""
    scope_dir = root / tree.node_name(
        "model", _model_scope_slug(base_model), {"base_model": base_model}
    )
    tree.atomic_write_json(scope_dir / "config.json", {"base_model": base_model})
    return write_ppl_node(scope_dir, corpus, payload)


def _ppl_slug_for(corpus: str) -> str:
    return "".join(c for c in corpus.lower() if c.isalnum())


def _model_scope_slug(base_model: str) -> str:
    """The LEGACY ``model+`` scope's params slug (the unpinned short model id).

    Reproduces what the deleted ``tree.model_scope_dir`` wrote — for the legacy-read fixture only."""
    return tree.build_slug([config.short_model_name(base_model)])


# --- Nuisance-randomization helper (VQC D9; vqc/impl/B9) -----------------------------------------


def nuisance_with_edges(samples, edges):
    """Yield the fixed degenerate ``edges`` FIRST, then the random ``samples`` (D9: uniform
    sampling is paired with a small fixed adversarial set — empty, single-element, degenerate —
    because edge violations hide in measure-zero corners the uniform draw almost never lands on).

    ``samples`` are the test's fresh-entropy draws (from the ``nuisance`` fixture); ``edges`` the
    domain's hand-picked degenerate cases. Both are iterables of the same case type."""
    yield from edges
    yield from samples
