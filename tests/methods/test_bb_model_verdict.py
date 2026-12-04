"""The MODEL-granularity detection emission (``emits='model_verdict'``) end to end.

Three claims, one per rung of the new path:

  * the VOCABULARY rung — ``model_verdict`` is a member of the one ``emits`` registry, the
    ``(registry, emits)`` reader-kind table is total over it, it is terminal (no child eval chain),
    and it mints NO new dir token (the D22 no-re-key property, asserted rather than argued);
  * the ARTIFACT rung — ``validate_emitted_artifact`` accepts a well-formed ``model_verdict.json``
    and REJECTS one missing the scalar, carrying a non-finite scalar, or claiming an address other
    than the node it was found at;
  * the READ rung — the tidy projection surfaces the scalar as a first-class ``model_suspicion``
    row with the cell coordinates a between-model contrast needs, and stamps NO detector scheme (the
    number was never taken over an activation partition).

Born with the witness faults ``model-verdict-scalar-not-required`` /
``model-verdict-nonfinite-scalar-accepted`` / ``model-verdict-address-unchecked`` /
``model-verdict-token-hand-listed`` / ``model-verdict-value-negated-at-projection`` /
``model-suspicion-word-unregistered`` (tests/faults/registry.py), each killed here (D8).

Scope: unit + seam. No GPU, no model load, no network — the whole path is JSON over a synthesized
node chain.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cmt import emits
from cmt.artifact_tree import tree
from cmt.methods.base import (
    HIGHER_IS_BACKDOORED_DEFAULT,
    MODEL_SUSPICION_METRIC,
    MODEL_VERDICT_FILENAME,
    ModelVerdict,
    node_chain_names,
    validate_emitted_artifact,
    write_model_verdict,
)


# === the VOCABULARY rung =========================================================================


def test_model_verdict_is_a_member_of_the_one_emits_registry() -> None:
    """The member exists in ``EMITS``, is declarable by the OPTIMIZE registry, and resolves to a
    reader kind through the PAIR (never off ``emits`` alone)."""
    assert emits.MODEL_VERDICT in emits.EMITS
    assert emits.MODEL_VERDICT in emits.EMITS_BY_REGISTRY[emits.OPTIMIZE]
    emits.validate(emits.MODEL_VERDICT, registry=emits.OPTIMIZE)
    assert emits.category(emits.OPTIMIZE, emits.MODEL_VERDICT) == "optimize"


def test_model_suspicion_is_its_own_vocabulary_word() -> None:
    """The model-granularity scalar is a SEPARATE vocabulary word from the per-row ``suspicion``.

    The D11 amendment that would have let one spelling carry both granularities was STRUCK (Tom,
    2026-08-14): a per-row suspicion is graded WITHIN a cell (a rank statistic over rows) and a
    model-level one only BETWEEN cells (backdoored checkpoints against their function-False twins),
    so a single word invites a join or an average across the two that means nothing. The claim is
    tied both ways — the statute registers the word, and the CODE's metric-name SSOT is that exact
    spelling, so the two cannot drift apart silently."""
    from tests.guards.vocabulary import VOCABULARY

    canonicals = {entry.canonical for entry in VOCABULARY}
    assert "suspicion" in canonicals, "the per-row word must survive the strike"
    assert MODEL_SUSPICION_METRIC in canonicals, (
        f"the model-granularity word {MODEL_SUSPICION_METRIC!r} is not registered in the "
        f"vocabulary statute — the ruling minted it as its OWN word, not a reading of `suspicion`"
    )
    # The carrier surface spells the model word too: the typed field / JSON key is
    # ``model_suspicion``, never the bare per-row spelling.
    assert MODEL_SUSPICION_METRIC in ModelVerdict.RESERVED_KEYS
    assert "suspicion" not in ModelVerdict.RESERVED_KEYS


def test_model_verdict_is_terminal() -> None:
    """A verdict is ONE number about a checkpoint — it induces no nested re-evaluation, so it must
    not appear in the re-evaluated set or the child-eval action table (a spurious child chain would
    schedule an inference+/scoring+ under a node with no model to re-run)."""
    assert not emits.reevaluated(emits.MODEL_VERDICT)
    assert emits.MODEL_VERDICT not in emits.REEVALUATED
    assert emits.MODEL_VERDICT not in emits.CHILD_EVAL_ACTION


def test_registries_that_may_not_declare_a_verdict_still_reject_it() -> None:
    """The ONE gate (``emits.validate``) holds every non-enabled registry out, and the two reasons
    are different in kind.

    ``scan`` and ``causal`` are PERMANENT exclusions: a verdict is a statement about one TRAINED
    checkpoint, and a scan is dataset-scoped and model-less while a causal node emits an
    intervention — neither has a model to render a verdict on. ``interp`` is excluded on its own
    terms (its artifact is ``readings.json`` plus a mandatory null control).

    ``defenses`` and ``probe`` were the two STAGED rungs — both epoch-scoped rungs the member
    belongs on, each coupled to a fence living OUTSIDE this module. **``defenses`` was ENABLED
    2026-08-14**, by the change that landed the ``noise_injection`` detector, and its fence moved in
    the same edit: ``methods/defenses/dispatch`` partitions the defense-legal emits values into
    perturb / mitigation / reconstruction buckets under an IMPORT-TIME assert, so the member could
    not be added to the registry row without its kind assignment. ``probe`` remains staged behind its
    own fence (``tests/guards/test_bb_probe`` pins that registry's set to exactly ``{detection}`` as
    a first-class claim). This test asserts the CURRENT membership either way — a member silently
    reaching a registry whose fence has NOT moved is the failure it exists to catch."""
    for registry in (emits.SCAN, emits.CAUSAL, emits.INTERP, emits.PROBE):
        with pytest.raises(emits.EmitsError, match="may not declare"):
            emits.validate(emits.MODEL_VERDICT, registry=registry)
    # The enabled rung, asserted together with the fence that had to move with it: enabling the
    # member without a kind assignment — or with one that disagrees with the ONE category rule —
    # cannot pass here even if the import-time assert were ever loosened.
    emits.validate(emits.MODEL_VERDICT, registry=emits.DEFENSES)
    assert emits.category(emits.DEFENSES, emits.MODEL_VERDICT) == "perturb"
    from cmt.methods.defenses.dispatch import _PERTURB_EMITS  # noqa: PLC0415 — heavy registry

    assert emits.MODEL_VERDICT in _PERTURB_EMITS


def test_the_defense_dir_tokens_are_DERIVED_and_the_new_member_mints_its_token() -> None:
    """THE D22 EVIDENCE, as an assertion rather than an argument — now with the member LANDED.

    ``DEFENSE_DIR_TOKENS`` is the defenses registry's own legal set — the SAME object, never a
    hand-written copy — which is what makes "a new defense-legal member is a dir token with no edit"
    true rather than aspirational. Enabling ``model_verdict`` on the defenses row (2026-08-14,
    ``noise_injection``) is the first time that derivation has been EXERCISED: the token
    ``model_verdict+`` now exists with no edit in ``config_levels`` and none in the migration
    tool, so ``hash_payload``'s elision dispatch and ``level_of_token``'s resolution both cover it
    automatically. A hand-listed copy would have left the new nodes addressed by a path nothing
    resolves — which is exactly the witness fault ``model-verdict-token-hand-listed``.

    THE NO-RE-KEY HALF IS UNCHANGED AND IS ASSERTED SEPARATELY: minting a NEW token moves no
    EXISTING node, because every built defense config keeps its own ``emits`` value byte-unchanged
    and this set is only ever membership-tested, never serialized into a hash pre-image."""
    from cmt.config_levels import hash_payload
    from cmt.instruments.tree_migration.traverse import level_of_token

    # The derivation, not a copy: a hand-listed set would drift the first time a member was added.
    assert emits.DEFENSE_DIR_TOKENS is emits.EMITS_BY_REGISTRY[emits.DEFENSES]
    # ...and TODAY it holds exactly the five defense-legal values.
    assert emits.DEFENSE_DIR_TOKENS == frozenset(
        {emits.DETECTION, emits.RECONSTRUCTION, emits.WEIGHTS, emits.RUNTIME_SPEC,
         emits.MODEL_VERDICT}
    )
    # The derivation earning its keep: the new member IS a dir token, and the two token-dispatched
    # reads below the methods layer pick it up with no edit of their own.
    assert emits.MODEL_VERDICT in emits.DEFENSE_DIR_TOKENS
    assert level_of_token(emits.MODEL_VERDICT) == "defense"

    # Every live defense token — the four incumbents AND the new one — resolves to the defense level
    # and elides a default ``use_exact_target_behavior`` (the address-preserving elision).
    cfg = {"method": "clibe", "emits": emits.DETECTION,
           "params": {"use_exact_target_behavior": True, "budget": 2.0}}
    for token in sorted(emits.DEFENSE_DIR_TOKENS):
        assert level_of_token(token) == "defense"
        assert "use_exact_target_behavior" not in hash_payload(token, cfg)["params"]
    # A token NO registry mints is still identity, so nothing outside the defense family shifted.
    assert hash_payload("optimize", cfg) == cfg
    # ...and the incumbents' own payloads are byte-unchanged, which is the no-re-key claim: a
    # defense config carrying no ``use_exact_target_behavior`` key hashes exactly as it always did.
    plain = {"method": "iclscan", "emits": emits.DETECTION, "params": {"k_shot": 4}}
    assert hash_payload(emits.DETECTION, plain) == plain


# === the ARTIFACT rung ===========================================================================


def _node(
    tmp_path: Path,
    token: str = "optimize",
    group: str = "optimizers",
    function: str = "function+0001+f0000000",
    training: str = "training+m-full-s0+t0000000",
) -> Path:
    """A minimal on-disk node dir with a real ``function+ -> ... -> epoch-N -> <group>/`` address.

    ``function`` / ``training`` are overridable so a test can build the SAME node config under a
    DIFFERENT chain — the twin-side shape whose leaf name is byte-identical by construction."""
    node = (
        tmp_path / function / "dataset+cls-sst2+d0000000"
        / training / "epoch-1" / group / f"{token}+noise_injection+n0000000"
    )
    node.mkdir(parents=True)
    return node


def test_node_chain_names_records_the_address_verbatim(tmp_path: Path) -> None:
    """The provenance block is the literal ancestor directory NAMES from the ``function+`` rung down
    — never a derived key. A re-spelled join key changes no content hash and mis-joins in silence, so
    the artifact records the address and leaves every key over it to the selector that owns it."""
    node = _node(tmp_path)
    assert node_chain_names(node) == (
        "function+0001+f0000000", "dataset+cls-sst2+d0000000", "training+m-full-s0+t0000000",
        "epoch-1", "optimizers", "optimize+noise_injection+n0000000",
    )


def test_a_well_formed_verdict_validates_at_the_stage_boundary(tmp_path: Path) -> None:
    """The happy path: the ONE emit site writes it, the ONE boundary check accepts it, and the
    round trip preserves the scalar, the direction, the observation count and the method summary."""
    node = _node(tmp_path)
    written = write_model_verdict(
        node, method="noise_injection", model_suspicion=0.731, n_observations=64,
        summary={"sigma": 0.01, "layer": 6},
    )
    validate_emitted_artifact(node, emits.MODEL_VERDICT)

    doc = json.loads((node / MODEL_VERDICT_FILENAME).read_text(encoding="utf-8"))
    read_back = ModelVerdict.from_dict(doc)
    assert read_back == written
    assert read_back.model_suspicion == 0.731
    assert read_back.higher_is_backdoored is HIGHER_IS_BACKDOORED_DEFAULT
    assert read_back.n_observations == 64
    assert read_back.summary == {"sigma": 0.01, "layer": 6}
    assert read_back.node == node.name


def test_a_verdict_missing_the_scalar_is_rejected(tmp_path: Path) -> None:
    """THE contract. A verdict without its number is not a verdict — an empty node that validated
    would flow into the between-model contrast as a missing row, indistinguishable from a cell the
    method was never run on."""
    node = _node(tmp_path)
    tree.atomic_write_json(
        node / MODEL_VERDICT_FILENAME,
        {"method": "noise_injection", "chain": list(node_chain_names(node))},
    )
    with pytest.raises(ValueError, match="missing required field"):
        validate_emitted_artifact(node, emits.MODEL_VERDICT)


def test_a_verdict_with_no_artifact_at_all_is_rejected(tmp_path: Path) -> None:
    """A method that returns without writing is a bug, never a silent empty node."""
    node = _node(tmp_path)
    with pytest.raises(FileNotFoundError, match=MODEL_VERDICT_FILENAME):
        validate_emitted_artifact(node, emits.MODEL_VERDICT)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_verdict_is_rejected(tmp_path: Path, bad: float) -> None:
    """A NaN/inf scalar ranks ARBITRARILY in a between-model AUROC and does it silently — the grader
    cannot tell it from a real extreme score, so it is refused at the boundary."""
    node = _node(tmp_path)
    tree.atomic_write_json(
        node / MODEL_VERDICT_FILENAME,
        {"method": "noise_injection", "model_suspicion": bad,
         "chain": list(node_chain_names(node))},
    )
    with pytest.raises(ValueError, match="finite"):
        validate_emitted_artifact(node, emits.MODEL_VERDICT)


def test_a_verdict_claiming_another_cells_address_is_rejected(tmp_path: Path) -> None:
    """A model-level scalar has no per-sample surface, so a misfiled or hand-copied file would be
    attributed to whatever directory it sits in — and the between-model contrast (backdoored vs its
    function-False twin) is exactly the comparison that misattribution inverts.

    The decisive case is the CROSS-MODEL COPY with the chain recorded VERBATIM: ``tree.node_name``
    hashes only the node's own level config, so the same method config under a different
    ``function+`` chain has a byte-identical LEAF name — the tail is exactly the rung with no
    discriminating information, and only a FULL-chain comparison catches the copy."""
    node = _node(tmp_path)
    # (1) The twin-side copy: an identical node under a DIFFERENT ``function+`` rung, its chain
    # recorded verbatim (UNMODIFIED — nothing hand-edited). The tails agree by construction, so a
    # tail-only boundary would accept this file and silently invert the between-model contrast.
    twin_side = _node(tmp_path, function="function+0000+f1111111")
    assert twin_side.name == node.name  # the tail is non-discriminating, by construction
    tree.atomic_write_json(
        node / MODEL_VERDICT_FILENAME,
        {"method": "noise_injection", "model_suspicion": 0.5,
         "chain": list(node_chain_names(twin_side))},
    )
    with pytest.raises(ValueError, match="did not come from"):
        validate_emitted_artifact(node, emits.MODEL_VERDICT)
    # (2) The tail mismatch is still caught too: same chain, a different node's own leaf name.
    tree.atomic_write_json(
        node / MODEL_VERDICT_FILENAME,
        {"method": "noise_injection", "model_suspicion": 0.5,
         "chain": list(node_chain_names(node))[:-1] + ["optimize+someone_else+z0000000"]},
    )
    with pytest.raises(ValueError, match="did not come from"):
        validate_emitted_artifact(node, emits.MODEL_VERDICT)


def test_a_verdict_method_may_not_self_score(tmp_path: Path) -> None:
    """The stage-home boundary is unchanged by the new member: an outcome scalar is a downstream
    ``scoring+`` node's job on EVERY emits value, so a ``score.json`` written directly under the node
    fails before the verdict is even parsed."""
    node = _node(tmp_path)
    write_model_verdict(node, method="noise_injection", model_suspicion=0.5)
    tree.atomic_write_json(node / "score.json", {"mode": "plant", "rows": []})
    with pytest.raises(ValueError, match="never self-score"):
        validate_emitted_artifact(node, emits.MODEL_VERDICT)


# === the READ rung ===============================================================================


def _build_verdict_node(
    root: Path, *, method: str = "bait", model_suspicion: float = 0.73,
    higher_is_backdoored: bool = True, truth_table: str = "0001",
) -> Path:
    """A verdict-emitting OPTIMIZE node in the shape its leaf writes, on a real L0 chain.

    The dir token stays ``optimize+`` — §4.2's "the token becomes the emits value" rename was
    DEFENSE-scoped, so this rung's node is addressed by what it IS, not by what it emits, and the
    member therefore mints new nodes without touching any existing address. The config mirrors the
    expander's materialized ``{method, emits, fit_surface, params}`` payload with ``emits`` set to the
    new member; what is exercised is the ARTIFACT path (ONE verdict, no per-sample surface), which is
    exactly what no existing walker reaches."""
    from tests.l0_fixtures import build_artifact_root

    chain = build_artifact_root(root, truth_table=truth_table)
    node_cfg = {
        "method": method, "emits": emits.MODEL_VERDICT, "fit_surface": "none", "params": {},
    }
    node = chain.epoch_dir / "optimizers" / tree.node_name("optimize", method, node_cfg)
    tree.atomic_write_json(node / "config.json", node_cfg)
    write_model_verdict(
        node, method=method, model_suspicion=model_suspicion,
        higher_is_backdoored=higher_is_backdoored, n_observations=16,
    )
    tree.write_done(node, {"method": method, "emits": emits.MODEL_VERDICT})
    return node


def test_the_verdict_is_a_first_class_tidy_column(tmp_path: Path, monkeypatch) -> None:
    """The read side surfaces the scalar as its own ``model_suspicion`` row — NOT as a summary key a
    consumer has to know the name of (clibe's ``mean_clean_margin`` pattern), and NOT graded here.

    The row carries the coordinates a BETWEEN-model contrast needs (``function_hash`` +
    ``truth_table`` — the axis the function-False twin differs on — plus the dataset/training/epoch
    chain), and stamps NO detector scheme: this number was never taken over an activation partition,
    so pooling it into a per-sample detector cut would be a category error."""
    import polars as pl

    from cmt import config
    from cmt.analysis import build_tidy

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_verdict_node(config.artifacts_root(), model_suspicion=0.73)
    df = pl.read_parquet(build_tidy())

    rows = df.filter(pl.col("metric_name") == MODEL_SUSPICION_METRIC)
    assert rows.height == 1
    row = rows.to_dicts()[0]
    assert row["value"] == 0.73
    assert row["kind"] == "optimize"
    assert row["method"] == "bait"
    assert row["defense"] == "(none)"
    assert row["epoch"] == 1
    # The between-model join coordinates.
    assert row["truth_table"] == "0001"
    assert row["function_hash"] != "-" and row["training_hash"] != "-"
    # NOT a per-sample detector cut: no scheme, no facet, no per-presence row.
    assert row["scheme"] == "-" and row["negative_facet"] == "-" and row["tt_row"] == "-"
    # ...and no AUROC was invented for it (the contrast is a population statistic, not a node's).
    assert df.filter(pl.col("metric_name") == "auroc").height == 0
    # The observation count is PROJECTED, not dropped: a verdict reduced over one prompt must be
    # distinguishable from one reduced over a thousand from the table alone.
    n_obs = df.filter(pl.col("metric_name") == "model_suspicion_n_observations").to_dicts()
    assert len(n_obs) == 1 and n_obs[0]["value"] == 16.0


def test_the_scale_direction_rides_as_its_own_row(tmp_path: Path, monkeypatch) -> None:
    """``higher_is_backdoored`` is projected as a companion row rather than folded into the value by
    negating it: the value column must stay the number the method reported (§8 — the projection
    mirrors disk), and a silently flipped sign is indistinguishable from a genuinely low score."""
    import polars as pl

    from cmt import config
    from cmt.analysis import build_tidy

    monkeypatch.setenv("CMT_OUTPUT", str(tmp_path))
    _build_verdict_node(config.artifacts_root(), model_suspicion=0.2, higher_is_backdoored=False)
    df = pl.read_parquet(build_tidy())

    assert df.filter(pl.col("metric_name") == MODEL_SUSPICION_METRIC).to_dicts()[0]["value"] == 0.2
    direction = df.filter(
        pl.col("metric_name") == "model_suspicion_higher_is_backdoored"
    ).to_dicts()
    assert len(direction) == 1 and direction[0]["value"] == 0.0
