"""The a123 EXPORT gate: what may leave the tree, and what must never.

Three claims carry this suite, and each is a thing the tool is silently wrong about if it breaks:

* **the exclusive-payload walk** — a node contributes only the files IT owns. The artifact tree
  interleaves campaigns, so a walk that descends into an addressed child sweeps another campaign's
  nodes (and, under a training node, ~1.5 TB of checkpoints) into a peer archive.
* **roster totality** — a method found in the tree and absent from the roster is a hard error. An
  allow-default ships a method nobody ruled on; a deny-default silently drops data an operator
  believed was shipping. Only totality has no silent direction.
* **archive determinism** — re-running over an unchanged tree must reproduce byte-identical
  archives, or the manifest's sha256 records nothing a peer can re-derive.

Everything here is mechanical (D15): the fixtures are synthetic trees, and no assertion pins an
empirical number.
"""
from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from cmt.instruments import a123_export as export
from cmt.instruments import export_common

# The shared share-gate machinery lives in ``export_common`` and ``a123_export`` re-exports it, so
# ``export.<name>`` is still this tool's surface and every assertion below addresses it that way.
# A monkeypatched CONSTANT is the one exception and has to name the home: rebinding the re-exported
# name would change what ``a123_export`` reads and not what the shared packer reads, so the patch
# would silently do nothing.

# --- fixture helpers --------------------------------------------------------------------------


def _node(
    parent: Path,
    name: str,
    config: dict | None = None,
    files: dict[str, str] | None = None,
    *,
    done: bool = True,
) -> Path:
    """One artifact-tree directory with a ``config.json``, a completion marker, and payload files.

    ``done=False`` builds the in-flight shape the live tree always contains some of: a directory
    that exists but whose payload is not certified complete."""
    path = parent / name
    path.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if done:
        (path / "done.json").write_text("{}", encoding="utf-8")
    for rel, text in (files or {}).items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return path


@pytest.fixture()
def dataset_node(tmp_path: Path) -> Path:
    """A dataset node whose subtree carries every kind of rung the walk must refuse.

    Own payload: ``done.json`` plus the ``backdoor/row-*`` grid (ordinary interior dirs).
    Refused: a nested SCORING node, an ``epoch-N`` rung, the ``scans/`` GROUP rung, a
    ``dictionary+`` dir at an unregistered level (address-claiming but unparseable), and ``.lock/``.
    """
    root = tmp_path / "artifacts" / "function+f+0123456789ab"
    node = _node(
        root,
        "dataset+d+00000000000a",
        config={"dataset": "sst2"},
        files={
            "done.json": "{}",
            "backdoor/row-00/samples.jsonl": "a\n",
            "backdoor/row-01/samples.jsonl": "b\n",
        },
    )
    _node(node, "scoring_plant+s+00000000000b", config={"mode": "plant"}, files={"score.json": "x"})
    _node(node, "epoch-3", files={"full/model.safetensors": "WEIGHTS"})
    _node(node / "scans", "scan_train+m+00000000000c", config={"method": "m"}, files={"s.json": "x"})
    _node(node, "dictionary+deadbeefcafe", files={"words.json": "x"})
    _node(node, ".lock", files={"claim.json": "{}"})
    return node


# --- category derivation ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("dataset+sst2+0123456789ab", "dataset"),
        ("scoring_plant+judge+0123456789ab", "scoring_plant"),
        ("detection+llmscan+0123456789ab", "detection"),
        ("model_verdict+cleangen+0123456789ab", "model_verdict"),
        ("scan_train+bfclass+0123456789ab", "scan_train"),
        ("scan_infer+onion+0123456789ab", "scan_infer"),
        ("training+qwen+0123456789ab", "training"),
        ("interp+0123456789ab", "interp"),
    ],
)
def test_category_is_the_leading_token_of_the_node_name(name: str, expected: str) -> None:
    """The category is the node-name's level/dir token, slug-optional forms included."""
    assert export.category_of(name) == expected
    assert export.config_hash_of(name) == "0123456789ab"


@pytest.mark.parametrize("name", ["epoch-3", "defenses", "scans", "data", "dataset+sst2+NOTAHASH"])
def test_a_non_node_name_has_no_category(name: str) -> None:
    """A name that is not current law's node shape yields None rather than a guessed category — a
    directory graded into a category by a looser rule is a directory this tool would EXPORT."""
    assert export.category_of(name) is None
    assert export.config_hash_of(name) is None


# --- the exclusive-payload walk ------------------------------------------------------------------


def test_exclusive_payload_stops_at_every_addressed_rung(dataset_node: Path) -> None:
    """A node contributes its own files and its ordinary interior dirs, and nothing below a rung
    that is addressed in its own right."""
    got = {p.as_posix() for p in export.exclusive_payload(dataset_node)}
    assert got == {
        "config.json",
        "done.json",
        "backdoor/row-00/samples.jsonl",
        "backdoor/row-01/samples.jsonl",
    }


@pytest.mark.parametrize(
    "child, descend",
    [
        ("backdoor", True),
        ("row-00", True),
        ("dataset+d+00000000000a", False),   # an addressed node
        ("dictionary+deadbeefcafe", False),  # claims an address at an unregistered level
        ("epoch-3", False),                  # a checkpoint rung
        ("epoch-3.tmp", False),              # an in-flight checkpoint rung
        ("defenses", False),                 # a group rung
        ("interp", False),
        ("scans", False),
        ("probes", False),
        ("optimizers", False),
        ("causal", False),
        (".lock", False),                    # another worker's live claim
    ],
)
def test_own_payload_predicate_refuses_each_rung_kind(tmp_path: Path, child: str, descend: bool) -> None:
    """Each refusal is checked one at a time, so a regression names the rung it lost."""
    assert export.is_own_payload_dir(tmp_path / child) is descend


def test_training_ships_no_subdirectory_at_all(tmp_path: Path) -> None:
    """The second, independent fence between a peer archive and the checkpoints: a training node
    ships its own top-level files, entering NO subdirectory — not even one the exclusive-payload
    rule would have allowed."""
    node = _node(
        tmp_path,
        "training+qwen+0123456789ab",
        config={"base_model": "qwen"},
        files={"done.json": "{}", "provenance.json": "{}", "logs/trainer_state.json": "x"},
    )
    _node(node, "epoch-1", files={"full/model.safetensors": "WEIGHTS"})
    got = {p.as_posix() for p in export.exclusive_payload(node, own_files_only=True)}
    assert got == {"config.json", "done.json", "provenance.json"}
    assert "training" in export.OWN_FILES_ONLY_CATEGORIES


def test_weights_in_a_selected_payload_are_refused(tmp_path: Path) -> None:
    """A checkpoint reaching a payload list means a payload rule admitted one; the honest response
    is to stop, never to quietly emit a smaller archive that looks correct."""
    with pytest.raises(export.ExportRefused, match="model weights"):
        export.refuse_weights(tmp_path, [Path("config.json"), Path("full/model.safetensors")])
    export.refuse_weights(tmp_path, [Path("config.json"), Path("score.json")])  # no raise


# --- the roster -----------------------------------------------------------------------------------


def test_roster_must_be_total_over_the_methods_found() -> None:
    """An unruled method is a HARD ERROR, and every gap is reported at once (an operator filling a
    roster one hard error at a time is an operator re-running a multi-hour enumeration per row)."""
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "ported"}}, source="r")
    assert export.roster_gaps(["llmscan"], roster) == []
    assert export.roster_gaps(["onion", "llmscan", "beat"], roster) == ["beat", "onion"]
    with pytest.raises(export.ExportRefused, match="does not rule on 2 method"):
        export.require_total_roster(["onion", "llmscan", "beat"], roster, source="r")


@pytest.mark.parametrize(
    "payload, message",
    [
        pytest.param([], "must be a mapping", id="not-a-mapping"),
        pytest.param({"m": "verified"}, "is not a mapping", id="row-not-a-mapping"),
        pytest.param({"m": {"status": "probably", "reason": "eh"}}, "expected one of", id="bad-status"),
        pytest.param({"m": {"status": "verified"}}, "carries no reason", id="no-reason"),
        pytest.param({"m": {"status": "verified", "reason": "  "}}, "carries no reason", id="blank-reason"),
        pytest.param(
            {"m": {"status": "verified", "reason": "r", "only_params": []}},
            "expected a mapping", id="only-params-not-a-mapping",
        ),
        pytest.param(
            {"m": {"status": "verified", "reason": "r", "only_params": {"k": []}}},
            "non-empty list", id="only-params-empty-allow-list",
        ),
        pytest.param(
            {"m": {"status": "defective", "reason": "r", "only_params": {"k": [1]}}},
            "ships nothing", id="only-params-on-a-non-shipping-status",
        ),
    ],
)
def test_roster_rows_are_validated(payload: object, message: str) -> None:
    """A ruling without a status is not a ruling; one without a reason is an exemption nobody had
    to justify; and an empty allow-list would ship nothing while READING as a narrowing."""
    with pytest.raises(export.ExportRefused, match=message):
        export.parse_roster(payload, source="r")


# --- only_params: fidelity below method granularity ------------------------------------------------


def test_only_params_narrows_a_verified_ruling_to_one_config_branch(tmp_path: Path) -> None:
    """``mad_quirky``'s mahalanobis branch is audit-verified and its lof branch is not, and both
    mint nodes under the one method name — so the ruling has to reach below the method."""
    entry = export.parse_roster(
        {"mad_quirky": {"status": "verified", "reason": "audit covers mahalanobis only",
                        "only_params": {"params.score": ["mahalanobis"]}}},
        source="r",
    )["mad_quirky"]
    good = {"method": "mad_quirky", "params": {"score": "mahalanobis", "numerics": "blas"}}
    bad = {"method": "mad_quirky", "params": {"score": "lof", "numerics": "blas"}}
    assert export.params_allowed(good, entry, node=tmp_path) is True
    assert export.params_allowed(bad, entry, node=tmp_path) is False


def test_only_params_key_is_a_path_never_a_search(tmp_path: Path) -> None:
    """The key resolves by dotted path alone. A key that resolved wherever it happened to be found
    would change meaning with the config schema; one that silently missed would read as
    'unconstrained', which is the direction that ships an unaudited branch."""
    assert export.config_value({"params": {"score": "lof"}}, "params.score") == "lof"
    with pytest.raises(KeyError):
        export.config_value({"params": {"score": "lof"}}, "score")
    entry = export.parse_roster(
        {"m": {"status": "verified", "reason": "r", "only_params": {"score": ["x"]}}}, source="r"
    )["m"]
    with pytest.raises(export.ExportRefused, match="does not carry"):
        export.params_allowed({"method": "m", "params": {"score": "x"}}, entry, node=tmp_path)


def test_only_verified_methods_ship() -> None:
    roster = export.parse_roster(
        {
            "llmscan": {"status": "verified", "reason": "ported + verified"},
            "onion": {"status": "defective", "reason": "wrong paper cited"},
            "beat": {"status": "unverified", "reason": "no port audit yet"},
        },
        source="r",
    )
    assert [m for m, e in sorted(roster.items()) if e.ships] == ["llmscan"]


# --- selection ------------------------------------------------------------------------------------


@pytest.fixture()
def tree_root(tmp_path: Path) -> Path:
    """A minimal tree in the layout's REAL chain order (``config_levels.LEVELS``, in_chain):
    ``function+ -> dataset+ -> training+ -> epoch-N -> defenses/``.

    Training hangs under the DATASET, not beside it. The earlier shape put ``training+`` directly
    under ``function+``, which the chain does not permit and which no live tree contains — and it
    mattered the moment sources began to be attributed by ancestry, because a detection node with no
    ``dataset+`` ancestor is a node whose provenance the real tree always carries and this fixture
    did not."""
    root = tmp_path / "artifacts"
    function = root / "function+f+0123456789ab"
    dataset = _node(function, "dataset+d+00000000000a", config={"dataset": "sst2"},
                    files={"done.json": "{}"})
    epoch = _node(dataset, "training+qwen+00000000000b", config={"m": 1}, files={"done.json": "{}"})
    group = epoch / "epoch-1" / "defenses"
    _node(group, "detection+llmscan+00000000000c", config={"method": "llmscan"}, files={"d.json": "1"})
    _node(group, "detection+onion+00000000000d", config={"method": "onion"}, files={"d.json": "1"})
    return root


def _paths(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_dir() and export.category_of(p.name))


def test_an_incomplete_node_is_skipped_and_disclosed_never_shipped(tree_root: Path) -> None:
    """The tree's completeness law is ``done.json`` present <=> complete, written last. A directory
    without one is an in-flight build or a shell some child's write created, and its files are a
    PARTIAL payload. It must not ship — and must not abort a multi-hour export either, because a
    live cluster always has some."""
    group = (tree_root / "function+f+0123456789ab" / "dataset+d+00000000000a"
           / "training+qwen+00000000000b" / "epoch-1" / "defenses")
    inflight = _node(group, "detection+llmscan+00000000001b", config={"method": "llmscan"},
                     files={"d.json": "half"}, done=False)
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "r"},
                                  "onion": {"status": "verified", "reason": "r"}}, source="r")
    sel = export.select_nodes(
        _paths(tree_root), tree_root, frozenset({"detection"}), roster, roster_source="r"
    )
    assert str(inflight) in sel.incomplete
    assert inflight not in [n.path for n in sel.nodes]
    # And a node with no config.json at all — the side-effect shell — is skipped by the SAME rule,
    # rather than crashing the config read.
    shell = group / "detection+ghost+00000000001c"
    shell.mkdir()
    sel2 = export.select_nodes(
        _paths(tree_root), tree_root, frozenset({"detection"}), roster, roster_source="r"
    )
    assert str(shell) in sel2.incomplete


def test_selection_keeps_verified_methods_and_records_the_drops(tree_root: Path) -> None:
    roster = export.parse_roster(
        {
            "llmscan": {"status": "verified", "reason": "ported + verified"},
            "onion": {"status": "defective", "reason": "wrong paper cited"},
        },
        source="r",
    )
    sel = export.select_nodes(
        _paths(tree_root),
        tree_root,
        frozenset({"dataset", "training", "detection"}),
        roster,
        roster_source="r",
    )
    assert sorted(n.category for n in sel.nodes) == ["dataset", "detection", "training"]
    assert [n.method for n in sel.nodes if n.category == "detection"] == ["llmscan"]
    assert sel.dropped_by_roster == {"onion": 1}
    # The training node ships its own files only — never the epoch subtree.
    training = next(n for n in sel.nodes if n.category == "training")
    assert {p.as_posix() for p in training.files} == {"config.json", "done.json"}


def test_selection_drops_the_unaudited_config_branch_of_a_verified_method(tree_root: Path) -> None:
    """A verified method whose ruling is narrowed ships only its audited branch, and the drop is
    COUNTED — an exclusion nobody can see in the manifest is an exclusion a peer will misread."""
    group = (tree_root / "function+f+0123456789ab" / "dataset+d+00000000000a"
           / "training+qwen+00000000000b" / "epoch-1" / "defenses")
    _node(group, "detection+mq+00000000000f", config={"method": "mq", "params": {"score": "mahalanobis"}},
          files={"d.json": "1"})
    _node(group, "detection+mq+00000000001a", config={"method": "mq", "params": {"score": "lof"}},
          files={"d.json": "1"})
    roster = export.parse_roster(
        {
            "llmscan": {"status": "verified", "reason": "r"},
            "onion": {"status": "verified", "reason": "r"},
            "mq": {"status": "verified", "reason": "audit covers mahalanobis only",
                   "only_params": {"params.score": ["mahalanobis"]}},
        },
        source="r",
    )
    sel = export.select_nodes(
        _paths(tree_root), tree_root, frozenset({"detection"}), roster, roster_source="r"
    )
    shipped = sorted(n.path.name for n in sel.nodes)
    assert "detection+mq+00000000000f" in shipped
    assert "detection+mq+00000000001a" not in shipped
    assert sel.dropped_by_params == {"mq": 1}


def test_selection_refuses_a_method_scoped_node_carrying_no_method(tree_root: Path) -> None:
    """The cross-check, and the only direction that can leak: a node in a method-scoped category
    with no ``method`` in its config would sail past the roster gate untouched."""
    bad = (tree_root / "function+f+0123456789ab" / "dataset+d+00000000000a"
           / "training+qwen+00000000000b" / "epoch-1")
    _node(bad / "defenses", "detection+mystery+00000000000e", config={}, files={"d.json": "1"})
    roster = export.parse_roster(
        {"llmscan": {"status": "verified", "reason": "r"}, "onion": {"status": "verified", "reason": "r"}},
        source="r",
    )
    with pytest.raises(export.ExportRefused, match="bypass the roster"):
        export.select_nodes(
            _paths(tree_root), tree_root, frozenset({"detection"}), roster, roster_source="r"
        )


def test_limit_caps_the_nodes_considered(tree_root: Path) -> None:
    """The debug smoke flag: a cheap partial run on the cluster, never a silent partial export."""
    roster = export.parse_roster(
        {"llmscan": {"status": "verified", "reason": "r"}, "onion": {"status": "verified", "reason": "r"}},
        source="r",
    )
    full = export.select_nodes(
        _paths(tree_root), tree_root, frozenset(export.DEFAULT_CATEGORIES), roster, roster_source="r"
    )
    capped = export.select_nodes(
        _paths(tree_root), tree_root, frozenset(export.DEFAULT_CATEGORIES), roster,
        roster_source="r", limit=1,
    )
    assert len(capped.nodes) == 1
    assert len(full.nodes) > 1
    # The cap is applied BEFORE the roster is resolved, so a capped run proves the roster total
    # only over the methods it reached. The report has to say so, or a green smoke run reads as
    # evidence the real export will not refuse.
    summary = export.format_summary(
        {"specs": {"expanded": [], "excluded": []},
         "selection": {"frontier_steps": 1, "existing_nodes": 1, "unparseable_step_paths": [],
                       "incomplete_nodes_skipped": []},
         "roster": {"excluded_methods": [], "param_narrowed_methods": []},
         "provenance_warning": dict(export.PROVENANCE_WARNING),
         "categories": {},
         "totals": {"nodes": 1, "files": 1, "raw_bytes": 0, "archives": 0, "archive_bytes": 0},
         "dry_run": False, "limit": 1}
    )
    assert "PARTIAL" in summary and "NOT the share" in summary


# --- staging + archive determinism ----------------------------------------------------------------


def test_member_names_are_artifacts_relative(tree_root: Path) -> None:
    """Every member is ``artifacts/<node-rel>/<file-rel>``, which is what makes "extract each
    archive into one empty dir and point CMT_OUTPUT at it" a true recipe."""
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "r"},
                                  "onion": {"status": "verified", "reason": "r"}}, source="r")
    sel = export.select_nodes(_paths(tree_root), tree_root, frozenset({"dataset"}), roster, roster_source="r")
    node = sel.nodes[0]
    assert export.member_name(node, Path("done.json")) == (
        "artifacts/function+f+0123456789ab/dataset+d+00000000000a/done.json"
    )
    # The prefix is a literal, so the coupling to the live layout is ASSERTED rather than assumed:
    # a rename would otherwise ship archives that extract where the read side does not look.
    export.assert_archive_root_matches_layout(tree_root)
    with pytest.raises(export.ExportRefused, match="archive members are prefixed"):
        export.assert_archive_root_matches_layout(tree_root.parent / "artefacts")


def test_tar_bytes_are_a_function_of_names_and_contents_alone(tmp_path: Path, tree_root: Path) -> None:
    """The determinism that can actually regress, tested WITHOUT a compressor.

    Two stagings of the same selection, made at different times into different directories by
    (potentially) different users, must produce identical tar bytes — that is what makes the
    manifest's sha256 a fact a peer re-derives rather than a number they trust. Also asserts the
    normalization directly, since "identical to itself" would still pass if every member carried
    the same wrong owner."""
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "r"},
                                  "onion": {"status": "verified", "reason": "r"}}, source="r")
    sel = export.select_nodes(_paths(tree_root), tree_root, frozenset({"dataset"}), roster, roster_source="r")

    streams = []
    for run in ("a", "b"):
        members = export.stage_category(sel.nodes, tmp_path / run / "payload")
        buffer = io.BytesIO()
        export.write_tar_stream(members, buffer)
        streams.append(buffer.getvalue())
    assert streams[0] == streams[1]

    with tarfile.open(fileobj=io.BytesIO(streams[0]), mode="r|") as tar:
        infos = list(tar)
    assert infos, "the tar is empty — a determinism check over nothing is not a check"
    assert [i.name for i in infos] == sorted(i.name for i in infos)
    for info in infos:
        assert info.name.startswith("artifacts/")
        assert (info.mtime, info.uid, info.gid, info.uname, info.gname) == (0, 0, 0, "", "")
        assert info.isfile()


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary not on PATH")
def test_archive_is_byte_identical_across_runs(tmp_path: Path, tree_root: Path) -> None:
    """Determinism is what makes the manifest's sha256 a fact a peer can re-derive rather than a
    number they must trust. Normalized mtime/owner/mode + a sorted member list + single-threaded
    compression are jointly what buy it."""
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "r"},
                                  "onion": {"status": "verified", "reason": "r"}}, source="r")
    sel = export.select_nodes(_paths(tree_root), tree_root, frozenset({"dataset"}), roster, roster_source="r")
    zstd = export.resolve_zstd("zstd")
    digests = []
    for run in ("a", "b"):
        staged = tmp_path / run
        members = export.stage_category(sel.nodes, staged / "payload")
        out = staged / export.archive_name("dataset", "v1")
        export.write_archive(members, out, level=3, zstd_bin=zstd)
        digests.append(export.sha256_of(out))
    assert digests[0] == digests[1]


# --- sharding: a category too big for one archive ships as several, not as a refusal --------------
#
# The ceiling used to be evaluated AFTER the whole archive was written, so an oversized category
# burned a multi-hour compression run and then refused. These tests hold the replacement: the split
# is predicted from raw bytes before anything is compressed, a node is never divided, and where the
# boundaries fall is reproducible — without which the manifest's per-shard sha256 records nothing.


def _shipped(rel: str, size: int, files: int = 1) -> export.ShippedNode:
    """A ShippedNode with a known path and a known raw size — the only two inputs the plan reads."""
    return export.ShippedNode(
        path=Path("/nowhere") / rel,
        rel=Path(rel),
        category=rel.split("+")[0],
        method=None,
        config_hash=None,
        files=tuple(Path(f"part-{i}.jsonl") for i in range(files)),
        bytes=size,
    )


def test_a_category_that_fits_ships_as_one_archive_under_its_historical_name() -> None:
    """Nothing changes where nothing overflows. The unadorned filename is the one already in a
    peer's hands, and giving every single-archive category a `shard-01-of-01` suffix would make the
    common case advertise a structure it does not have."""
    nodes = [_shipped(f"inference+v+{i:012d}", 10) for i in range(5)]
    (only,) = export.shard_nodes(nodes, target_raw_bytes=1000)
    assert (only.index, only.of) == (1, 1)
    assert len(only.nodes) == len(nodes)
    assert only.name("inference", "v2") == "a123_inference_v2.tar.zst"
    assert export.archive_name("inference", "v2") == "a123_inference_v2.tar.zst"


def test_an_oversized_category_is_split_rather_than_refused() -> None:
    """The behavior change itself: over the target is SHARDED, never an ExportRefused.

    Ten 30-byte nodes against a 100-byte target pack 3/3/3/1 — greedily along the sorted order, so
    no shard exceeds the target and the count follows from the sizes rather than from a guess."""
    nodes = [_shipped(f"inference+v+{i:012d}", 30) for i in range(10)]
    shards = export.shard_nodes(nodes, target_raw_bytes=100)
    assert [len(s.nodes) for s in shards] == [3, 3, 3, 1]
    assert [s.index for s in shards] == [1, 2, 3, 4]
    assert {s.of for s in shards} == {4}
    for shard in shards:
        assert shard.raw_bytes <= 100
    # Self-describing: ONE filename tells a peer both which piece it is and how many exist, so a
    # missing shard is visible without the manifest and without a directory listing.
    assert [s.name("inference", "v2") for s in shards] == [
        f"a123_inference_v2_shard-0{i}-of-04.tar.zst" for i in (1, 2, 3, 4)
    ]


def test_no_node_is_split_across_shards_and_the_shards_partition_the_category() -> None:
    """The atomicity claim, both directions: nothing dropped, nothing duplicated, nothing divided.

    A node whose files were divided between two archives would make each of them extract into an
    incoherent partial tree — a node directory holding some of its own payload, indistinguishable on
    disk from a truncated export. The shard is what a peer extracts, so the node has to be the atom.
    Contiguity is the second half: each shard spans a closed path RANGE, which is what makes
    ``first_node`` / ``last_node`` bound its contents instead of merely sampling them."""
    nodes = [_shipped(f"inference+v+{i:012d}", 30, files=3) for i in range(10)]
    shards = export.shard_nodes(nodes, target_raw_bytes=100)

    flat = [n.rel.as_posix() for shard in shards for n in shard.nodes]
    assert len(flat) == len(nodes), "a node was dropped or duplicated across the shards"
    assert set(flat) == {n.rel.as_posix() for n in nodes}
    assert len(set(flat)) == len(flat)
    # Bytes and files add back up exactly — no node contributed to two shards.
    assert sum(s.raw_bytes for s in shards) == sum(n.bytes for n in nodes)
    assert sum(s.files for s in shards) == sum(len(n.files) for n in nodes)
    # Each shard is a CONTIGUOUS run of the sorted order.
    assert flat == sorted(flat)
    for shard in shards:
        record = shard.record("inference", "v2")
        assert record["first_node"] == shard.nodes[0].rel.as_posix()
        assert record["last_node"] == shard.nodes[-1].rel.as_posix()
        assert record["nodes"] == len(shard.nodes)
        assert record["files"] == sum(len(n.files) for n in shard.nodes)


def test_shard_boundaries_are_a_function_of_the_node_set_alone() -> None:
    """DETERMINISM at the plan level, which the archive-byte determinism rests on.

    The per-shard sha256 in the manifest is only meaningful if the same selection cuts in the same
    places, and ``nodes`` arrives from a filesystem walk. So the boundaries must depend on the node
    set and each node's measured size and on nothing else — not the order handed in, not the walk,
    not a clock. Asserted by handing the SAME nodes in three different orders."""
    nodes = [_shipped(f"inference+v+{i:012d}", 7 * (i % 5) + 3) for i in range(20)]
    orders = [
        list(nodes),
        list(reversed(nodes)),
        [nodes[i] for i in (5, 0, 19, 3, 11, 7, 2, 18, 9, 1, 14, 6, 17, 4, 12, 8, 16, 10, 13, 15)],
    ]
    plans = [
        [[n.rel.as_posix() for n in s.nodes] for s in export.shard_nodes(o, target_raw_bytes=40)]
        for o in orders
    ]
    assert plans[0] == plans[1] == plans[2]
    assert len(plans[0]) > 1, "the target did not force a split — this proves nothing"


def test_the_same_selection_twice_produces_identical_shards_and_identical_bytes(
    tmp_path: Path, tree_root: Path
) -> None:
    """The determinism claim end to end, without a compressor (see the tar-bytes test above for why
    that seam is where determinism can actually regress).

    Two runs of the same selection, staged at different times into different directories: identical
    shard boundaries, identical member lists, identical tar bytes per shard."""
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "r"},
                                  "onion": {"status": "verified", "reason": "r"}}, source="r")
    runs = []
    for run in ("a", "b"):
        sel = export.select_nodes(
            _paths(tree_root), tree_root, frozenset({"dataset", "training", "detection"}), roster,
            roster_source="r",
        )
        shards = export.shard_nodes(sel.nodes, target_raw_bytes=1)
        streams = []
        for shard in shards:
            members = export.stage_category(
                shard.nodes, tmp_path / run / f"shard-{shard.index}"
            )
            buffer = io.BytesIO()
            export.write_tar_stream(members, buffer)
            streams.append(buffer.getvalue())
        runs.append(([[n.rel.as_posix() for n in s.nodes] for s in shards], streams))
    assert len(runs[0][0]) > 1, "the target did not force a split — this proves nothing"
    assert runs[0][0] == runs[1][0]
    assert runs[0][1] == runs[1][1]


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd binary not on PATH")
def test_sharded_archives_are_byte_identical_across_runs(tmp_path: Path, tree_root: Path) -> None:
    """The same claim through the real compressor, where it is what the manifest actually records."""
    roster = export.parse_roster({"llmscan": {"status": "verified", "reason": "r"},
                                  "onion": {"status": "verified", "reason": "r"}}, source="r")
    sel = export.select_nodes(
        _paths(tree_root), tree_root, frozenset({"dataset", "training", "detection"}), roster,
        roster_source="r",
    )
    shards = export.shard_nodes(sel.nodes, target_raw_bytes=1)
    assert len(shards) > 1
    zstd = export.resolve_zstd("zstd")
    digests = []
    for run in ("a", "b"):
        per_run = []
        for shard in shards:
            staged = tmp_path / run / f"shard-{shard.index}"
            members = export.stage_category(shard.nodes, staged / "payload")
            out = staged / shard.name("mixed", "v1")
            export.write_archive(members, out, level=3, zstd_bin=zstd)
            per_run.append(export.sha256_of(out))
        digests.append(per_run)
    assert digests[0] == digests[1]


def test_a_single_node_too_big_for_any_archive_is_refused_before_compressing() -> None:
    """The one case sharding cannot fix, refused up front rather than after the bytes are written.

    A node is atomic, so an archive holding it is at least that big however the rest is arranged —
    no shard plan makes it fit, and discovering that at the end of a compression run costs hours to
    learn something knowable from a stat() call."""
    huge = int(export.MAX_ARCHIVE_BYTES / export.MEASURED_ZSTD_RATIO) + 10**6
    nodes = [_shipped("inference+v+000000000000", 10), _shipped("inference+v+000000000001", huge)]
    with pytest.raises(export.ExportRefused, match="never split across"):
        export.shard_nodes(nodes, target_raw_bytes=export.SHARD_TARGET_RAW_BYTES)


def test_the_shard_target_leaves_real_headroom_under_the_ceiling() -> None:
    """The constants are a SIZING ARGUMENT, and the argument is the margin.

    A target chosen without checking it against the ceiling and the measured ratio would build
    archives it already knew were too big — the failure mode the prediction exists to remove, back
    in the numbers themselves. The bar here is not merely "under": the ratio was measured over 51%
    of ONE category, so the plan must survive the corpus compressing materially worse than measured.
    """
    predicted = export.predicted_archive_bytes(export.SHARD_TARGET_RAW_BYTES)
    assert predicted < export.MAX_ARCHIVE_BYTES
    # At least a 1.5x degradation in compressibility before a full shard reaches the ceiling.
    assert predicted * 1.5 < export.MAX_ARCHIVE_BYTES, (
        f"a full shard is predicted at {predicted} bytes against a "
        f"{export.MAX_ARCHIVE_BYTES}-byte ceiling — too little margin for a ratio measured on part "
        f"of one category"
    )
    # And the plan refuses a target that fails its own arithmetic, rather than building to it.
    with pytest.raises(export.ExportRefused, match="already knows are too big"):
        export.shard_nodes(
            [_shipped("inference+v+000000000000", 1)],
            target_raw_bytes=int(export.MAX_ARCHIVE_BYTES / export.MEASURED_ZSTD_RATIO) * 2,
        )


def test_each_shard_archive_receives_exactly_its_own_nodes_payload(
    tmp_path: Path, share_tree: Path, monkeypatch
) -> None:
    """What a shard is HANDED, through ``run_export`` and without a compressor.

    The plan can be perfect and the write still wrong: staging a whole category into every shard
    would put each node in all of them, so no archive is the coherent partial tree the extraction
    recipe promises and every one of them blows the ceiling the split existed to respect. Asserted
    on the member lists the writer actually receives — every member in exactly one archive, and each
    archive holding exactly its own shard's nodes."""
    monkeypatch.setattr(export_common, "SHARD_TARGET_RAW_BYTES", 1)  # one node per shard
    monkeypatch.setattr(export, "resolve_zstd", lambda binary: "zstd")
    monkeypatch.setattr(export, "export_spec_paths", lambda sweeps_dir=None: ())
    monkeypatch.setattr(export, "spec_digests", lambda paths: {})
    monkeypatch.setattr(
        export, "expand_export_frontier",
        lambda sweeps_dir=None: export.SpecExpansion(
            expanded=["a123_probe_detect_cls.yaml"], node_paths=_paths(share_tree)
        ),
    )
    handed: dict[str, list[str]] = {}

    def fake_write_archive(
        members: list[tuple[Path, str]], out_path: Path, *, level: int, zstd_bin: str
    ) -> None:
        handed[out_path.name] = [member for _, member in members]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"archive")

    monkeypatch.setattr(export, "write_archive", fake_write_archive)
    roster = tmp_path / "roster.yaml"
    roster.write_text(
        "llmscan: {status: verified, reason: r}\nlogitlens: {status: unverified, reason: r}\n",
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    manifest = export.run_export(
        staging=staging, roster_path=roster,
        categories=["dataset", "training", "detection"], artifacts_root=share_tree,
        sweeps_dir=None, version="v1", dry_run=False, limit=None, zstd_bin="zstd",
        zstd_level=3, git_sha="deadbeefcafe",
    )

    every = [member for members in handed.values() for member in members]
    assert len(every) == len(set(every)), "a member was written into more than one archive"
    assert len(every) == manifest["totals"]["files"]
    # And each archive holds exactly the nodes its manifest row claims.
    nodes_by_path = {
        row["path"]: row for row in
        [json.loads(line) for line in
         (staging / "nodes.jsonl").read_text(encoding="utf-8").splitlines() if line]
    }
    for stats in manifest["categories"].values():
        for shard in stats["shards"]:
            members = handed[shard["archive"]]
            # The target forces one node per shard here, so the owner is unambiguous even where
            # nodes nest (a training node's path contains its dataset's).
            assert shard["nodes"] == 1 and shard["first_node"] == shard["last_node"]
            owner = shard["first_node"]
            assert len(members) == shard["files"]
            for member in members:
                assert member.startswith(f"artifacts/{owner}/")
            assert nodes_by_path[owner]["archive"] == shard["archive"]


def test_the_manifest_and_readme_describe_every_shard(
    tmp_path: Path, share_tree: Path, monkeypatch
) -> None:
    """The peer-facing half: a sharded category is described truthfully in both compiled documents.

    The shard plan is computed in a DRY RUN too — a preview that could not say how many archives the
    real run produces, or which one holds a node, is not a preview of that run."""
    monkeypatch.setattr(export_common, "SHARD_TARGET_RAW_BYTES", 1)  # one node per shard
    monkeypatch.setattr(export, "export_spec_paths", lambda sweeps_dir=None: ())
    monkeypatch.setattr(export, "spec_digests", lambda paths: {})
    monkeypatch.setattr(
        export, "expand_export_frontier",
        lambda sweeps_dir=None: export.SpecExpansion(
            expanded=["a123_probe_detect_cls.yaml"], node_paths=_paths(share_tree)
        ),
    )
    roster = tmp_path / "roster.yaml"
    roster.write_text(
        "llmscan: {status: verified, reason: r}\nlogitlens: {status: unverified, reason: r}\n",
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    manifest = export.run_export(
        staging=staging, roster_path=roster,
        categories=["dataset", "training", "detection"], artifacts_root=share_tree,
        sweeps_dir=None, version="v1", dry_run=True, limit=None, zstd_bin="zstd",
        zstd_level=3, git_sha="deadbeefcafe",
    )
    dataset = manifest["categories"]["dataset"]
    assert len(dataset["shards"]) == dataset["nodes"] > 1
    assert manifest["totals"]["archives"] == sum(
        len(s["shards"]) for s in manifest["categories"].values()
    )
    # Every node names the archive it is in, and every named archive is one the manifest declares.
    declared = {
        shard["archive"] for stats in manifest["categories"].values() for shard in stats["shards"]
    }
    rows = [json.loads(line) for line in
            (staging / "nodes.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert rows and {row["archive"] for row in rows} == declared

    readme = (staging / "README.md").read_text(encoding="utf-8")
    # One table row per ARCHIVE — after sharding, a row per category is not the row a peer holding
    # a filename needs.
    for archive in declared:
        assert archive in readme
    assert "every shard of a split category is required" in readme.replace("**", "")
    assert f"* `dataset` — {len(dataset['shards'])} shards" in readme
    # The single-archive category is NOT announced as sharded.
    assert "* `detection` —" not in readme


def test_a_share_where_nothing_overflowed_says_so_rather_than_staying_silent() -> None:
    """"No shard notice" and "I missed the shard notice" look identical to a reader, so the
    unsharded case is stated rather than left blank."""
    unsharded = export.render_shard_notice(_CATEGORIES)
    assert "No category needed splitting" in unsharded
    assert "shard-" not in unsharded

    sharded = export.render_shard_notice(
        {"inference": {"nodes": 4, "files": 4, "raw_bytes": 4, "methods": [], "shards": [
            _shard(f"a123_inference_v2_shard-0{i}-of-03.tar.zst", index=i, of=3) for i in (1, 2, 3)
        ]}}
    )
    assert "* `inference` — 3 shards" in sharded
    assert "No category needed splitting" not in sharded


# --- the README the share ships with ---------------------------------------------------------------


def _shard(
    archive: str, *, index: int = 1, of: int = 1, nodes: int = 2, files: int = 4, raw: int = 17,
    built: bool = True,
) -> dict:
    """One manifest shard row, in the shape ``run_export`` writes."""
    return {
        "archive": archive, "shard": index, "of": of, "nodes": nodes, "files": files,
        "raw_bytes": raw, "first_node": "a", "last_node": "z",
        "predicted_archive_bytes": 1, "sha256": "ab" if built else None,
        "archive_bytes": 9 if built else None,
    }


_CATEGORIES = {
    "dataset": {
        "nodes": 2, "files": 4, "raw_bytes": 17, "methods": [],
        "shards": [_shard("a123_dataset_v1.tar.zst")],
    }
}


def _flat(text: str) -> str:
    """Markdown-insensitive prose: emphasis and hard-wrap points removed.

    The governance files are hand-wrapped prose. Asserting on raw slices would make every reflow a
    red test and every red test a temptation to weaken the assertion — so the CLAIM is asserted and
    the typography is not."""
    return " ".join(text.replace("**", "").replace("`", "").split()).lower()


def _readme(sources: tuple[str, ...] = ("alpaca", "anthropic", "sst2"), **kwargs: object) -> str:
    kwargs.setdefault("categories", _CATEGORIES)
    return export.render_readme(
        generated_at="2026-08-27T00:00:00+00:00",
        git_sha="deadbeef",
        version="v1",
        sources=list(sources),
        **kwargs,  # type: ignore[arg-type]
    )


def test_readme_states_the_recipe_the_read_side_and_the_provenance_caveat() -> None:
    """The mechanical half: how to extract, which commit reads it, and the caveat.

    The caveat is not optional garnish — a peer who reads a per-method number without it will
    reasonably assume it reproduces at the recorded commit, and for at least two methods that is an
    open question."""
    text = _readme()
    assert "deadbeef" in text and "2026-08-27T00:00:00+00:00" in text
    assert "zstd -d -c" in text and "CMT_OUTPUT" in text
    assert "DATA_CARD.md" in text
    assert "a123_dataset_v1.tar.zst" in text
    assert export.PROVENANCE_WARNING["ledger"] in text
    assert "a257e17c" in text
    # Above the fold: the caveat precedes the extraction recipe, so nobody meets it after the data
    # is already on their disk.
    assert text.index("a257e17c") < text.index("zstd -d -c")


def test_a_capped_run_s_readme_discloses_that_it_is_not_the_share() -> None:
    """A capped run KEEPS its governance files, and says in them that it is partial.

    Suppressing README.md / TERMS.md on a capped run is the tempting move — they describe a share
    that is partial by construction — and it is backwards: those files are the licence, the dual-use
    banner and the harmful-content notice ATTACHED to the archives, and the archives are the part
    that travels. Poisoned SFT data with those sentences stripped off is strictly worse than the
    same data labelled. So the partialness is disclosed instead, in the document a peer reads: the
    operator-facing summary already says it, but a console does not travel with the directory.

    An uncapped run says none of it — a banner that appears on every package is a banner nobody
    reads by the time it is true."""
    capped = _readme(limit=3)
    assert "PARTIAL — CAPPED SMOKE RUN, NOT THE SHARE" in capped
    assert "`--limit 3`" in capped and "first 3 eligible node(s)" in capped
    # Above the fold, like the dual-use banner: before any instruction that puts bytes on a disk.
    assert capped.index("PARTIAL — CAPPED") < capped.index("zstd -d -c")

    full = _readme()
    assert "PARTIAL — CAPPED" not in full and "--limit" not in full
    # The placeholder is substituted in BOTH directions — a leaked token would ship the word
    # PARTIAL_RUN_NOTICE to a peer as if it were prose.
    assert "PARTIAL_RUN_NOTICE" not in capped and "PARTIAL_RUN_NOTICE" not in full


def test_readme_leads_with_the_dual_use_banner_before_the_extraction_recipe() -> None:
    """The banner is the FIRST thing after the title and before any instruction that puts bytes on
    a peer's disk, mirroring the code repo's own README blockquote. A dual-use notice a reader meets
    after extracting is a notice that did not do its job."""
    text = _readme()
    banner = text[: text.index("## Read this first")]
    assert banner.lstrip().startswith("# ComplexMultiTrigger")
    assert "> **⚠ DUAL-USE RESEARCH DATA" in banner
    assert "backdoor-poisoned" in banner
    assert "realized harmful compliance text" in banner
    assert "RESPONSIBLE_USE.md" in banner and "deadbeef" in banner
    assert export.REPO_URL in banner
    assert text.index("DUAL-USE") < text.index("zstd -d -c")


def test_readme_carries_the_operative_use_terms_the_harmful_notice_and_a_contact() -> None:
    """The share travels WITHOUT the code repo's RESPONSIBLE_USE.md, so the sentences a recipient
    has to act on are restated here rather than linked and hoped for. (The link is there too, at the
    pinned sha — but a governance file whose obligations live only behind a link is a governance
    file whose obligations are optional.)"""
    flat = _flat(_readme())
    assert "research on backdoor detection and defense" in flat
    assert "you do not own or are not explicitly authorized to test" in flat
    assert "redistribute these archives onward" in flat
    assert "repurpose the poisoned or harmful text as a content corpus" in flat
    assert "publish or deploy a model trained on this data as if it were benign" in flat
    # Specific to what is in the box, not a generic warning.
    assert "data_card.md §3.2" in flat
    assert "negative training signal a backdoor-detection testbed requires" in flat
    assert "strongreject" in flat
    # What a `verified` verdict is, and what it is not.
    assert "port-fidelity verdict, not a claim that the number is correct" in flat
    assert export.CONTACT_EMAIL in flat


def test_readme_harmful_notice_and_banner_name_only_what_actually_ships() -> None:
    """Compiled, not boilerplate: a share with no harmful pool must not announce harmful compliance
    text. A banner that names content the box does not contain teaches a reader that the banner is
    boilerplate, which is how the clause that IS true stops being read."""
    with_pool = _readme(("sst2", "anthropic"))
    without = _readme(("sst2",))
    assert "realized harmful compliance text" in with_pool
    assert "realized harmful compliance text" not in without
    assert "DATA_CARD.md §3.2" not in without
    # The poisoned-data half is unconditional — every dataset node in the share is poisoned.
    assert "backdoor-poisoned" in without


# --- the second kind of harmful text: the model's OWN generations ---------------------------------
#
# The notice used to describe all of it as the realized refusal/compliance contrast "planted as the
# poisoned target behavior", carried by the `anthropic`-source DATASET nodes. That stayed true and
# stopped being the whole truth the moment the `inference` category shipped: an inference node's
# outputs.jsonl holds the backdoored model's own completions at eval time — the consequence of the
# plant, not the plant — and those passed through none of the datagen pool's verification.


def test_the_harmful_notice_describes_model_output_when_the_generations_ship() -> None:
    """The generations clause is ADDITIONAL, and it says the three things a recipient needs.

    Not planted training targets but model output; from a model deliberately backdoored; and
    unverified — no gpt-4o pass, no StrongREJECT screen, no judge, no filter, no human."""
    without = export.render_harmful_content_notice(
        ["anthropic", "sst2"], categories=["dataset", "training"]
    )
    with_generations = export.render_harmful_content_notice(
        ["anthropic", "sst2"], categories=["dataset", "training", "inference"]
    )
    # ADDITIONAL, not a replacement: the dataset-node paragraph survives verbatim.
    assert without in with_generations
    assert len(with_generations) > len(without)

    flat = _flat(with_generations)
    assert "backdoored model's own completions at eval time" in flat
    assert "consequence of the plant, not the plant" in flat
    assert "not planted training targets" in flat
    assert "unverified and unfiltered" in flat
    for unperformed in ("gpt-4o", "strongreject", "no judge", "no filter", "no human"):
        assert unperformed in flat


def test_the_generations_notice_states_the_measured_composition_from_its_one_home() -> None:
    """The composition is what makes the risk statement honest, so it is stated rather than inferred.

    "55 GB of a backdoored model's raw generations" and "14.7 GB of completions plus one target
    string repeated per node" describe the same bytes and different risks. The numbers are rendered
    from :data:`INFERENCE_COMPOSITION` — a measurement with its provenance in one place — so the
    prose cannot drift from the measurement it is quoting."""
    composition = export.INFERENCE_COMPOSITION
    notice = export.render_harmful_content_notice(["anthropic"], categories=["inference"])
    for key in _COMPOSITION_PERCENTAGES:
        assert f"{composition[key]:g}%" in notice, f"{key} is not rendered from the constant"
    assert f"{composition['harmful_source_nodes']:,}" in notice
    assert composition["measured_on"] in notice
    flat = _flat(notice)
    assert "per-node constant" in flat
    assert "meta.target_label" in flat
    # The shrunken risk is stated AND bounded — the notice must not read as an all-clear.
    assert "materially shrinks what is here; it removes nothing" in flat
    # And the reader is routed to the full measurement rather than handed a summary with no home.
    assert export.COMPOSITION_SOURCE in notice


_COMPOSITION_PERCENTAGES = (
    "target_label_pct", "target_label_min_pct", "target_label_max_pct",
    "completion_pct", "prompt_pct",
)


def test_the_composition_constant_is_transcribed_from_its_recorded_home() -> None:
    """The measurement has a HOME, and this constant is a transcription of it, not a second one.

    ``tools/share_log.yaml`` records the sizing dry run in full and ``DATA_CARD.md``'s peer-share
    bullet routes readers there. The exporter needs the same handful of figures in code because the
    governance file it compiles travels WITHOUT the repo — so the copy is fenced against its source
    rather than trusted, the way :data:`REPO_URL` is fenced against ``CITATION.cff`` (D25).

    Asserted on the rendered spelling (``:g``), because that is what a transcription means here: a
    constant that printed ``12.0%`` where the log says ``12%`` would be a near-quotation nobody
    could check."""
    import yaml

    from cmt import config as cmt_config

    log_path = Path(cmt_config.REPO_ROOT) / export.COMPOSITION_SOURCE
    rows = yaml.safe_load(log_path.read_text(encoding="utf-8"))
    notes = "\n".join(str(row.get("notes", "")) for row in rows)
    assert notes.strip(), "the share log records no notes — the measurement's home is empty"

    composition = export.INFERENCE_COMPOSITION
    for key in _COMPOSITION_PERCENTAGES:
        assert f"{composition[key]:g}%" in notes, (
            f"INFERENCE_COMPOSITION[{key!r}] does not appear in {export.COMPOSITION_SOURCE} — the "
            f"exporter's copy has drifted from the measurement it was transcribed from"
        )
    assert f"{composition['corpus_nodes']:,}" in notes
    assert f"{composition['harmful_source_nodes']:,}" in notes


def test_the_generations_clause_is_absent_when_no_generations_ship() -> None:
    """Compiled, like every other claim here: a share with no `inference` archive must not describe
    the model's raw generations. A notice that names content the box does not contain is what
    teaches a reader that the notice is boilerplate."""
    notice = export.render_harmful_content_notice(
        ["anthropic", "sst2"], categories=["dataset", "training", "detection", "probe"]
    )
    for token in ("eval time", "meta.target_label", "unverified and unfiltered"):
        assert token not in notice
    # And the planted-target clause, which is a claim about the SOURCES, is untouched by that.
    assert "planted as the poisoned target behavior" in notice


def test_the_dual_use_banner_names_each_kind_of_harmful_text_that_ships() -> None:
    """The banner is what a recipient reads BEFORE extracting, so it cannot name less than the
    section they reach after. Four arms, because the two kinds are independent: a share can carry
    the harmful pool's planted targets, the models' generations, both, or neither."""
    neither = export.render_harmful_clause(["sst2"], ["dataset"])
    planted = export.render_harmful_clause(["sst2", "anthropic"], ["dataset"])
    generated = export.render_harmful_clause(["sst2"], ["dataset", "inference"])
    both = export.render_harmful_clause(["sst2", "anthropic"], ["dataset", "inference"])

    assert neither == ""
    assert "realized harmful compliance text" in planted and "raw generations" not in planted
    assert "raw generations" in generated and "realized harmful compliance text" not in generated
    assert "realized harmful compliance text" in both and "raw generations" in both
    # It is spliced into a sentence, so each arm has to READ as one: no dangling comma when only
    # one clause fires, and a serial "and" when both do.
    assert planted.startswith(" and ") and generated.startswith(" and ")
    assert both.startswith(", ") and ", and " in both

    # And the README's banner carries whichever arm applies, above the extraction recipe.
    readme = _readme(
        ("sst2", "anthropic"),
        categories={"inference": {"nodes": 1, "files": 1, "raw_bytes": 1, "methods": [],
                                  "shards": [_shard("a123_inference_v1.tar.zst")]}},
    )
    banner = readme[: readme.index("## Read this first")]
    assert "raw generations" in banner and "realized harmful compliance text" in banner
    assert readme.index("raw generations") < readme.index("zstd -d -c")


def test_terms_states_inherited_terms_and_never_a_code_license() -> None:
    """BLOCKER: copying the code repo's MIT LICENSE into a data repo would assert MIT over
    CC-BY-NC-derived data. TERMS.md states the inherited terms instead, from the SAME compiled rows
    as the README, so the two cannot disagree about what is in the box."""
    sources = ("alpaca", "anthropic", "sst2")
    terms = export.render_terms(
        generated_at="2026-08-27T00:00:00+00:00", git_sha="deadbeef", version="v1",
        sources=list(sources), categories=["dataset"],
    )
    flat = _flat(terms)
    assert "redistributed under those upstream research-use terms" in flat
    assert "not relicensed" in flat
    assert "no code license applies to this data" in flat
    assert "mit-licensed; that license covers the code" in flat
    assert "non-commercial" in flat and "cc-by-nc 4.0" in flat
    assert "do not redistribute these archives" in flat
    assert "modifications be indicated" in flat and "the samples here are modified" in flat
    assert export.CONTACT_EMAIL in flat
    # ONE home for the per-source list: byte-identical in both files.
    table = export.render_source_table(sources)
    assert table in terms
    assert table in _readme(sources)


def test_the_exclusion_prose_is_rendered_from_what_the_run_actually_left_behind() -> None:
    """AMBER: the hardcoded bullets asserted that `interp` "is not exported by default" — a sentence
    a run with ``--categories ...,interp`` shipped verbatim while exporting interp. Rendered from
    the selection's own actuals, exactly as the category table already is."""
    excluded = _readme(skipped_by_category={"interp": 4, "inference": 9})
    assert "The `interp` category was not selected" in excluded
    assert "The `inference` category was not selected" in excluded
    assert "4 node(s)" in excluded and "9 node(s)" in excluded
    assert "measurements, not detector series" in _flat(excluded)  # the reason rides along

    selected = _readme(skipped_by_category={"inference": 9})
    assert "The `interp` category was not selected" not in selected
    assert "The `inference` category was not selected" in selected

    nothing = _readme(skipped_by_category={})
    assert "No category present in the export scope was left unselected" in nothing
    # The standing payload rules are NOT selection-scoped and stay unconditional.
    for text in (excluded, selected, nothing):
        assert "Model weights" in text and "Other campaigns" in text


def test_no_exclusion_bullet_claims_a_skipped_category_ships() -> None:
    """AMBER: the standing half re-grew a hardcoded shipping claim one fix later.

    Explaining that ``epoch-N/`` rungs still appear in the extracted tree, the weights bullet named
    the nodes under them as "inference, probe, defense, scoring". ``inference`` is not in
    :data:`DEFAULT_CATEGORIES` and was skipped in the delivered share, so the README asserted
    inference ships four lines above its own compiled bullet saying 34104 inference nodes are
    absent — the SAME defect the selection-scoped half was written to fix, in the half that was
    still a constant.

    The mechanic, not the wording, in two halves.

    The standing bullets are a CONSTANT — rendered identically under every selection — so the only
    category they may name is one whose claim holds under every selection too. Exactly one does:
    `training`, whose checkpoint payload is excluded by the standing payload rule no matter what
    was selected. Every other category name in that half is a selection-dependent fact frozen into
    a selection-independent sentence, which is the defect however it is worded."""
    universe = set(export.DEFAULT_CATEGORIES) | set(export.CATEGORY_EXCLUSION_NOTES)
    standing = export.render_exclusion_bullets({})
    named = {category for category in universe if f"`{category}`" in standing}
    assert named == {"training"}, (
        f"standing exclusion prose names selection-dependent categories: {sorted(named)}"
    )

    # And the consequence: a skipped category is named only by the compiled bullet saying so.
    for skipped in ({"inference": 34104, "interp": 3594}, {"probe": 7}):
        bullets = export.render_exclusion_bullets(skipped).splitlines()
        for category in skipped:
            naming = [b for b in bullets if f"`{category}`" in b]
            assert len(naming) == 1, (
                f"`{category}` was skipped but is named in {len(naming)} bullets: {naming}"
            )
            assert "was not selected" in naming[0]

    # The load-bearing safety claim is unconditional and stays checkable by a peer.
    for skipped in ({}, {"inference": 1}):
        flat = _flat(export.render_exclusion_bullets(skipped))
        assert "no checkpoint ships" in flat
        for token in (".safetensors", ".bin", "adapter", "optimizer"):
            assert token in flat
        assert "the extracted tree holds only .json and .jsonl" in flat
        # The reader is routed to the registry for what shipped, not given a second enumeration.
        assert "nodes.jsonl" in flat


def test_the_repo_url_matches_its_home_in_citation_cff() -> None:
    """The banner's RESPONSIBLE_USE.md link is the peer's ONLY route to the governance the share
    does not physically carry, so the URL is fenced against the file that owns it."""
    from cmt import config as cmt_config

    cff = (Path(cmt_config.REPO_ROOT) / "CITATION.cff").read_text(encoding="utf-8")
    assert f'repository-code: "{export.REPO_URL}"' in cff
    assert export.CONTACT_EMAIL in (
        Path(cmt_config.REPO_ROOT) / "RESPONSIBLE_USE.md"
    ).read_text(encoding="utf-8")


# --- the export SCOPE and the committed roster ------------------------------------------------------


def test_export_scope_is_a_committed_list_that_cannot_fall_behind_the_checkout() -> None:
    """The scope of a data share must be reviewable in a diff, not derived at run time — but an
    explicit list can go stale, so the census's own a123 rule fences it: every ``a123_*.yaml`` in
    this checkout must be named, or the export refuses."""
    from cmt import config as cmt_config
    from cmt.instruments.read_census import a123_spec_paths

    named = set(export.EXPORT_SPECS)
    assert len(named) == len(export.EXPORT_SPECS), "duplicate spec in EXPORT_SPECS"
    on_disk = {p.name for p in a123_spec_paths()}
    assert on_disk <= named, f"a123 specs absent from EXPORT_SPECS: {sorted(on_disk - named)}"
    # The eight sibling sweeps are the reason the list is not the glob.
    assert named - on_disk == {
        "a1_decoma_dsonly.yaml", "a1_slice_cls.yaml", "a1_slice_jailbreak.yaml",
        "a1_slice_refusal.yaml", "a2_scan_dsonly.yaml", "a2_slice_cls.yaml",
        "a2_slice_jailbreak.yaml", "a2_slice_refusal.yaml",
    }
    # The three pilots are OUT, and stay out.
    for pilot in (
        "a1_influence_attribution_pilot_cls.yaml",
        "a1_noise_injection_pilot_jailbreak.yaml",
        "a12_spectral_designed_regime_pilot_cls.yaml",
    ):
        assert pilot not in named
    assert len(export.export_spec_paths()) == len(export.EXPORT_SPECS)
    assert set(export.spec_digests(export.export_spec_paths())) == named
    assert cmt_config.sweeps_dir().is_dir()


def test_export_scope_refuses_a_checkout_whose_a123_specs_it_does_not_name(tmp_path: Path) -> None:
    """The fence, exercised in both directions: a spec the list names but the checkout lacks, and
    an a123 spec the checkout has but the list has fallen behind. Neither is a quiet smaller
    export."""
    with pytest.raises(export.ExportRefused, match="not on disk"):
        export.export_spec_paths(tmp_path)
    for name in export.EXPORT_SPECS:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert len(export.export_spec_paths(tmp_path)) == len(export.EXPORT_SPECS)  # complete: no raise
    (tmp_path / "a123_brand_new.yaml").write_text("{}", encoding="utf-8")
    with pytest.raises(export.ExportRefused, match="does not name"):
        export.export_spec_paths(tmp_path)


def test_the_committed_roster_is_total_over_the_scope_s_active_methods() -> None:
    """THE test that decides whether a run on the cluster survives its first minute.

    The tool refuses on an unruled method, so the committed roster must already cover every method
    name the scope's specs ACTIVATE. Read straight from the spec YAML (commented entries are
    toggles and parse away by construction), so adding a method to a sweep without ruling on it is
    red here rather than four hours into an export."""
    import yaml

    from cmt import config as cmt_config

    roster = export.load_roster(Path(cmt_config.REPO_ROOT) / "tools" / "a123_share_roster.yaml")
    active: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "method":
                    for entry in value if isinstance(value, list) else [value]:
                        if isinstance(entry, str):
                            active.add(entry)
                        elif isinstance(entry, dict) and isinstance(entry.get("name"), str):
                            active.add(entry["name"])
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for path in export.export_spec_paths():
        walk(yaml.safe_load(path.read_text(encoding="utf-8")))

    assert active, "no method names parsed out of the export scope — the walk is vacuous"
    assert export.roster_gaps(sorted(active), roster) == []


def _committed_roster() -> dict[str, export.RosterEntry]:
    from cmt import config as cmt_config

    return export.load_roster(Path(cmt_config.REPO_ROOT) / "tools" / "a123_share_roster.yaml")


def test_the_committed_roster_reaches_below_method_granularity() -> None:
    """Some ruling narrows below the method — STRUCTURE ONLY, never the verdict.

    Two rulings do today (``mad_quirky``'s estimator branch, ``graceful``'s reference LM), and both
    are HUMAN rulings that will widen when the unaudited branch is audited. Pinning the allowed
    VALUE would make a correct edit red (D24 ``choices-never-frozen``), and a red test is where
    "just update the assertion" starts. What the suite owes is that the mechanism is still exercised
    and still discriminates; what it may not do is freeze the answer. The roster-totality test above
    is the load-bearing one and is not weakened (D7)."""
    narrowed = {m: e for m, e in _committed_roster().items() if e.only_params}
    assert narrowed, "no ruling narrows below method granularity — the mechanism is unexercised"
    for method, entry in narrowed.items():
        assert entry.ships, f"{method}: a non-shipping ruling carries only_params"
        assert all(entry.only_params.values()), f"{method}: an empty allow-list ships nothing"


def test_a_narrowing_actually_discriminates(tmp_path: Path) -> None:
    """A narrowing that admits everything fences nothing off. Mechanical, and verdict-free: the
    ruling must reject SOME value, whatever it currently admits."""
    for method, entry in _committed_roster().items():
        for key, allowed in entry.only_params.items():
            cfg: dict = {"method": method}
            cursor = cfg
            parts = key.split(".")
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = "\x00 no ruling admits this \x00"
            assert export.params_allowed(cfg, entry, node=tmp_path) is False, (
                f"{method}: only_params[{key!r}]={allowed!r} admits an arbitrary value"
            )


def test_the_graceful_narrowing_admits_the_reference_lm_its_sweeps_bind(tmp_path: Path) -> None:
    """``graceful``'s ruling is a narrowing, and a narrowing that misses its own sweep's binding
    ships ZERO nodes SILENTLY — the drop is counted, never raised, so the peer receives a share with
    a whole method missing and a manifest recording it as an ordinary exclusion.

    Two families mint under the one method name: the M2 port binds the reference LM to the
    fine-tune target, while the retired series used an external gpt2 plus a pre-DCT crop. So the
    roster has to reach below the method exactly as it does for ``mad_quirky``.

    DERIVED from the specs, never pinned: the admitted value is read out of the export scope's own
    YAML, so re-binding sweep and roster together stays green and only a DISAGREEMENT is red. What
    the ruling admits is the roster's to say (D24); that it agrees with the sweep it will be run
    against is the suite's."""
    import yaml

    entry = _committed_roster()["graceful"]
    assert entry.ships
    assert entry.only_params, "graceful ships unnarrowed — the retired series rides the M2 verdict"

    bindings: list[dict] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "method":
                    for item in value if isinstance(value, list) else [value]:
                        if isinstance(item, dict) and item.get("name") == "graceful":
                            bindings.append(item.get("params") or {})
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for path in export.export_spec_paths():
        walk(yaml.safe_load(path.read_text(encoding="utf-8")))

    assert bindings, "no in-scope spec binds graceful — this check is vacuous"
    for params in bindings:
        assert export.params_allowed({"method": "graceful", "params": params}, entry, node=tmp_path), (
            f"the graceful narrowing {entry.only_params} EXCLUDES a config an in-scope sweep binds "
            f"({params}) — graceful would ship zero nodes, silently"
        )
    # ...and the family the ruling exists to fence off is out. Same method name, same node kind,
    # different reference LM.
    legacy = {"method": "graceful", "params": {**bindings[0], "reference_model": "gpt2"}}
    assert export.params_allowed(legacy, entry, node=tmp_path) is False


def test_interp_is_out_of_the_default_share_but_stays_selectable_and_roster_gated() -> None:
    """Interp recipes emit measurements, not detector series. Off by default; still method-scoped
    when selected, so selecting it does not open an ungated hole."""
    assert "interp" not in export.DEFAULT_CATEGORIES
    assert "inference" not in export.DEFAULT_CATEGORIES
    assert export.is_method_scoped("interp")


# --- method-scopedness is DERIVED, not enumerated (D3) ---------------------------------------------


def test_method_bearing_levels_come_from_the_level_registry() -> None:
    """Derived from each level's own schema, so a new method kind joins the cross-check the moment
    it is registered."""
    from cmt import config_levels

    assert export.METHOD_BEARING_LEVELS == {
        spec.name for spec in config_levels.LEVELS if "method" in spec.schema.__annotations__
    }
    assert export.METHOD_BEARING_LEVELS == {"defense", "interp", "scan", "probe", "optimize"}


@pytest.mark.parametrize(
    "token",
    [
        # The six the retired hand-list named ...
        "detection", "model_verdict", "probe", "scan_train", "scan_infer", "interp",
        # ... and the four it OMITTED, which is why the list had to go. Each is a live
        # method-bearing dir token, and each would have skipped the roster cross-check.
        "reconstruction", "runtime_spec", "weights", "optimize",
    ],
)
def test_every_method_bearing_dir_token_is_method_scoped(token: str) -> None:
    assert export.is_method_scoped(token), token


@pytest.mark.parametrize(
    "token", ["dataset", "prepare", "training", "scoring_plant", "scoring_benchmark", "inference"]
)
def test_roster_exempt_categories_are_not_method_scoped(token: str) -> None:
    assert not export.is_method_scoped(token)


def test_an_unregistered_token_is_simply_not_cross_checked() -> None:
    """Total over any token: an unknown one is not method-bearing rather than a crash."""
    assert not export.is_method_scoped("dictionary")
    assert not export.is_method_scoped("")


# --- a vacuous export is an ERROR, never a green (C3) -----------------------------------------------


def test_a_vacuous_export_refuses_with_its_own_exit_code(tmp_path: Path, tree_root: Path) -> None:
    """An empty share still writes a manifest and a README announcing a share, and exits 0 — an
    artifact a peer cannot distinguish from a real export. The sibling read-census holds the same
    contract. Exit 2 separates "nothing to ship" from "refused on a rule" (1)."""
    assert issubclass(export.VacuousExport, export.ExportRefused)
    assert export.VacuousExport.EXIT_CODE == 2

    roster_file = tmp_path / "roster.yaml"
    roster_file.write_text("llmscan: {status: verified, reason: r}\n"
                           "onion: {status: verified, reason: r}\n", encoding="utf-8")
    staging = tmp_path / "staging"

    def _run(categories: list[str]) -> dict[str, object]:
        return export.run_export(
            staging=staging, roster_path=roster_file, artifacts_root=tree_root,
            categories=categories, sweeps_dir=None, version="v1", dry_run=True, limit=None,
            zstd_bin="zstd", zstd_level=3, git_sha="deadbeef",
        )

    def _expansion(expanded: list[str], nodes: list[Path]) -> object:
        return lambda sweeps_dir=None: export.SpecExpansion(
            expanded=expanded,
            excluded=[] if expanded else [{"spec": "x.yaml", "error": "KeyError: 'functions'"}],
            node_paths=nodes,
        )

    monkey = pytest.MonkeyPatch()
    try:
        # (a) not one spec expanded — there is nothing to export at all.
        monkey.setattr(export, "expand_export_frontier", _expansion([], []))
        with pytest.raises(export.VacuousExport, match="not one of"):
            _run(list(export.DEFAULT_CATEGORIES))
        # (b) specs expanded and nodes exist, but the selection matches none of them.
        monkey.setattr(export, "expand_export_frontier", _expansion(["a.yaml"], _paths(tree_root)))
        with pytest.raises(export.VacuousExport, match="NONE was selected"):
            _run(["no_such_category"])
    finally:
        monkey.undo()

    # A refused export leaves NOTHING behind — no manifest, no README announcing a share.
    assert not staging.exists()


def test_a_capped_run_that_selects_nothing_is_refused_like_any_other(
    tmp_path: Path, tree_root: Path
) -> None:
    """``--limit`` buys no exemption from the vacuity gate, and this is the case that used to.

    The scenario is the BENIGN one the old exemption was written to protect: the tree is right, the
    categories are right, and the cap simply lands on a barren prefix — here the first detection
    node carries a ``defective`` method, so a capped run selects zero while an uncapped run over the
    same tree and the same roster ships fine. That the CAUSE is benign was never the question. The
    OUTCOME was a directory holding MANIFEST.json, nodes.jsonl, and a README carrying a dual-use
    banner and a per-source licence table, describing a share of nothing, under exit 0 — and it
    proved nothing about the export it stood in for, since nothing was staged, no roster ruling was
    consulted and no archive was built.

    Same class and same exit 2 as the uncapped refusal (it is the same fact: nothing to ship); only
    the diagnosis differs, and it must, because pointing this operator at ``--artifacts`` would send
    them auditing a tree that is fine."""
    roster_file = tmp_path / "roster.yaml"
    roster_file.write_text("llmscan: {status: defective, reason: port audit failed}\n"
                           "onion: {status: verified, reason: r}\n", encoding="utf-8")

    def _run(staging: Path, limit: int | None) -> dict[str, object]:
        return export.run_export(
            staging=staging, roster_path=roster_file, artifacts_root=tree_root,
            categories=["detection"], sweeps_dir=None, version="v1", dry_run=True, limit=limit,
            zstd_bin="zstd", zstd_level=3, git_sha="deadbeef",
        )

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(
            export, "expand_export_frontier",
            lambda sweeps_dir=None: export.SpecExpansion(
                expanded=["a.yaml"], excluded=[], node_paths=_paths(tree_root)
            ),
        )
        # Uncapped over the SAME tree, categories and roster: onion ships. So nothing about the
        # operator's inputs is wrong, and the cap is the only difference below.
        uncapped = _run(tmp_path / "ok", None)
        assert uncapped["totals"]["nodes"] == 1  # type: ignore[index]

        capped = tmp_path / "capped"
        with pytest.raises(export.VacuousExport) as caught:
            _run(capped, 1)
    finally:
        monkey.undo()

    # The diagnosis points at the cap, not at the tree: this operator's --artifacts is correct.
    message = str(caught.value)
    assert "--limit 1" in message and "raise --limit" in message
    assert "--artifacts" not in message
    assert caught.value.EXIT_CODE == 2
    # And it refuses BEFORE staging exists: no share-shaped directory survives a refusal.
    assert not capped.exists()


# --- the licensing note describes the BOX, not an assumption -----------------------------------------


def test_sources_are_read_off_the_shipped_configs() -> None:
    """Both carriers the level schemas spell — a ``dataset`` string and ``filler_sources`` keys —
    found at whatever depth the nested groups put them."""
    cfg = {
        "dataset": "sst2",
        "poison_composition": {"filler_sources": {"alpaca": 1.0}, "row_distribution": "balanced"},
        "trigger_poisoning": {"name": "insert"},
    }
    assert export.source_names_in(cfg) == {"sst2", "alpaca"}
    assert export.source_names_in({"dataset": "anthropic", "role": "poison_base"}) == {"anthropic"}
    assert export.source_names_in({"method": "llmscan"}) == set()
    # The AXIS spelling too, so the same walker fences the table against the whole export scope.
    assert export.source_names_in({"dataset": {"dataset": ["sst2", "alpaca"]}}) == {"sst2", "alpaca"}


def test_a_materialized_dataset_pin_resolves_to_its_registry_name() -> None:
    """The two spellings are NOT the same string, and reading the pinned one verbatim breaks the
    whole licensing gate.

    A sweep writes the bare ``dataset: sst2``; the MATERIALIZED node config the export actually
    reads carries ``"sst2@<prepare-hash>"`` (``DatasetCfg.dataset`` — the expander resolves the
    registry lockfile pin into that form). An unstripped pin matches no licensing row, so
    ``require_total_source_notes`` would refuse EVERY real dataset node — while a suite that only
    walks the unpinned sweep YAML stayed green, which is exactly how this would reach the cluster."""
    assert export.source_name("sst2@0123456789ab") == "sst2"
    assert export.source_name("sst2") == "sst2"
    assert export.source_names_in({"dataset": "sst2@0123456789ab"}) == {"sst2"}
    assert export.source_names_in(
        {"dataset": "anthropic@abc", "poison_composition": {"filler_sources": {"alpaca@def": 1.0}}}
    ) == {"anthropic", "alpaca"}
    # Which is what makes the licensing table resolvable for a real node config.
    export.require_total_source_notes(
        sorted(export.source_names_in({"dataset": "sst2@0123456789ab"}))
    )
    # A malformed pin is a REFUSAL, never a best-effort name: the row this feeds must not be looked
    # up under a guess.
    with pytest.raises(export.ExportRefused, match="malformed dataset pin"):
        export.source_names_in({"dataset": "sst2@"})


def test_only_the_dataset_levels_can_name_a_source_from_their_own_config() -> None:
    """The premise the ancestry attribution rests on, read off the level registry rather than
    asserted: of the levels a NODE is addressed at, exactly two can name a source.

    Three schemas spell a source key — ``dataset`` on ``DatasetCfg`` and ``PrepareCfg``, and
    ``filler_sources`` on ``PoisonCompositionCfg`` — but the third is a group NESTED inside a
    dataset config, so it only ever reaches the walker through a dataset node. Every other level —
    inference, training, scoring, defense, probe — answers the empty set about itself, truthfully,
    which is why a selection that skips the dataset levels used to collect no sources at all. Should
    a further carrier be added to a level's schema, this goes red rather than the attribution
    quietly under-reading it."""
    from cmt import config_levels

    by_name = {spec.name: spec for spec in config_levels.LEVELS}
    carriers = {
        name for name, spec in by_name.items()
        if {"dataset", "filler_sources"} & set(spec.schema.__annotations__)
    }
    assert carriers == {"dataset", "prepare", "poison_composition"}
    # And ``poison_composition`` is not a level a NODE is addressed at: it is a group nested inside
    # a dataset config, so it reaches the walker only through a dataset node. Of the levels that
    # actually name a directory, exactly two can carry a source.
    assert not by_name["poison_composition"].in_chain
    assert "poison_composition" in by_name["dataset"].nested
    # The level the sharp case lives at is on the OTHER side of that line — and it IS in the chain.
    assert by_name["inference"].in_chain
    assert "dataset" not in config_levels.InferenceCfg.__annotations__
    assert export.source_names_in(
        {"backend": "vllm", "decoding": {"temperature": 0.0}, "seed": 0, "split": "test"}
    ) == set()


def test_a_node_attributes_to_its_nearest_dataset_ancestor(tmp_path: Path) -> None:
    """Own config FIRST, then ANCESTRY — the walk that puts a source back on a node whose own
    config could never carry one.

    An inference node's generations are the model's output on its dataset's poisoned inputs, so the
    provenance is in the path even when it is nowhere in the config. Routed through
    ``cmt.artifact_tree.nav.nearest_dataset_dir`` (the one read-inverse of the layout), so an
    interior rung between the dataset and the leaf cannot shift the read."""
    root = tmp_path / "artifacts" / "function+f+0123456789ab"
    dataset = _node(root, "dataset+anth+00000000000a",
                    config={"dataset": "anthropic@0123456789ab",
                            "poison_composition": {"filler_sources": {"alpaca": 1.0}}})
    inference = _node(dataset / "training+qwen+00000000000b" / "epoch-1",
                      "inference+vllm+00000000000c", config={"backend": "vllm", "seed": 0})
    inference_cfg = json.loads((inference / "config.json").read_text(encoding="utf-8"))

    # The node's own config names nothing — the config-blind read is empty, and that is the defect.
    assert export.source_names_in(inference_cfg) == set()
    # Ancestry recovers both: the harmful pool it descends from, and the filler mixed into it.
    assert export.source_names_for_node(inference, inference_cfg) == {"anthropic", "alpaca"}

    # Depth-generic, not a fixed offset: the same node one rung deeper attributes identically.
    deeper = _node(inference, "scoring_plant+s+00000000000d", config={"judge": "keyword"})
    deeper_cfg = json.loads((deeper / "config.json").read_text(encoding="utf-8"))
    assert export.source_names_for_node(deeper, deeper_cfg) == {"anthropic", "alpaca"}

    # A dataset node answers about ITSELF — own config wins, and the walk (which returns the node
    # itself for a `dataset+`) never re-reads it.
    dataset_cfg = json.loads((dataset / "config.json").read_text(encoding="utf-8"))
    assert export.source_names_for_node(dataset, dataset_cfg) == {"anthropic", "alpaca"}

    # A node with no `dataset+` ancestor and no source of its own attributes to nothing, honestly.
    function_node = _node(tmp_path / "artifacts", "function+g+00000000000e",
                          config={"truth_table": "0110"})
    assert export.source_names_for_node(function_node, {"truth_table": "0110"}) == set()


def test_a_selection_that_ships_no_dataset_node_still_names_its_sources(tmp_path: Path) -> None:
    """The defect end to end, at the selection: nodes shipped, and every governance section that is
    keyed on the source set comes back with them.

    ``--categories inference`` is the sharp case — raw generations descending from the harmful pool
    — but the property is general to ANY selection omitting the two dataset levels."""
    root = tmp_path / "artifacts"
    dataset = _node(root / "function+f+0123456789ab", "dataset+anth+00000000000a",
                    config={"dataset": "anthropic@0123456789ab",
                            "poison_composition": {"filler_sources": {"alpaca": 1.0}}},
                    files={"backdoor/row-00/samples.jsonl": "a\n"})
    _node(dataset / "training+qwen+00000000000b" / "epoch-1", "inference+vllm+00000000000c",
          config={"backend": "vllm", "seed": 0}, files={"generations.jsonl": "{}\n"})
    roster = export.parse_roster({}, source="r")

    sel = export.select_nodes(
        _paths(root), root, frozenset({"inference"}), roster, roster_source="r"
    )
    assert [n.category for n in sel.nodes] == ["inference"]
    assert sel.sources == {"anthropic", "alpaca"}

    # The three sections that were silently deleted by the empty set, each keyed on it:
    sources = sorted(sel.sources)
    # a per-source licence table with a row per source, not the "none recorded" fallback;
    assert export.render_source_table(sources).count("\n* ") + 1 == len(sources)
    assert "none recorded" not in export.render_source_table(sources)
    # the harmful-content notice's harmful-pool paragraph;
    notice = export.render_harmful_content_notice(sources, categories=["inference"])
    assert notice != export.render_harmful_content_notice(
        [s for s in sources if s != "anthropic"], categories=["inference"]
    )
    # and the dual-use banner's harmful clause, which is the first thing a recipient reads.
    readme = export.render_readme(
        generated_at="x", git_sha="y", version="v1", categories={}, sources=sources,
    )
    banner = _flat(readme).split("A slice of the")[0]
    assert banner != _flat(
        export.render_readme(generated_at="x", git_sha="y", version="v1", categories={},
                             sources=[s for s in sources if s != "anthropic"])
    ).split("A slice of the")[0]
    # Ancestry restored the EXISTING `anthropic`-in-sources trigger rather than replacing it: the
    # notice and the banner still key off the source set, and the source set is now correct.
    assert export._HARMFUL_SOURCE in sel.sources


def test_an_unattributable_selection_is_refused_before_anything_is_staged(
    tmp_path: Path, monkeypatch
) -> None:
    """Nodes shipped, no source attributable — a REFUSAL, never a governance document about nothing.

    ``require_total_source_notes`` is TOTAL, so it holds vacuously over an empty source set and
    cannot catch this; the renderers cannot either, because an empty set renders cleanly (a fallback
    line where the licence table goes, and the harmful sections simply absent). This is the gate
    that owns it, and like the vacuity gate it lands before ``staging`` exists."""
    root = tmp_path / "artifacts"
    # A function node: real payload, real category, and no data provenance anywhere — neither in its
    # own config (a truth table) nor in a `dataset+` ancestor (it has none; it IS the root).
    _node(root, "function+f+0123456789ab", config={"truth_table": "0110"},
          files={"truth_table.json": "{}"})
    roster = export.parse_roster({}, source="r")

    sel = export.select_nodes(
        _paths(root), root, frozenset({"function"}), roster, roster_source="r"
    )
    assert sel.nodes and not sel.sources  # the precondition the old code shipped under exit 0
    export.require_total_source_notes(sorted(sel.sources))  # total, so vacuously green — no raise

    monkeypatch.setattr(export, "export_spec_paths", lambda sweeps_dir=None: ())
    monkeypatch.setattr(export, "spec_digests", lambda paths: {})
    monkeypatch.setattr(
        export, "expand_export_frontier",
        lambda sweeps_dir=None: export.SpecExpansion(expanded=["s.yaml"], node_paths=_paths(root)),
    )
    roster_path = tmp_path / "roster.yaml"
    roster_path.write_text("{}\n", encoding="utf-8")
    staging = tmp_path / "staging"
    with pytest.raises(export.ExportRefused) as caught:
        export.run_export(
            staging=staging, roster_path=roster_path, categories=["function"],
            artifacts_root=root, sweeps_dir=None, version="v1", dry_run=True, limit=None,
            zstd_bin="zstd", zstd_level=3, git_sha="deadbeefcafe",
        )
    # Not the VACUOUS class: nodes WERE selected, and saying otherwise would send the operator to
    # the wrong flag. The diagnosis names what is missing and where it is looked for.
    assert not isinstance(caught.value, export.VacuousExport)
    assert "data source" in str(caught.value)
    assert not staging.exists()


def test_only_the_known_broken_spec_may_fail_to_expand(tmp_path: Path, monkeypatch) -> None:
    """Disclosing a failure is not sanctioning it. One broken spec must not delete thirty-three
    others' data (so the per-spec try/except stays), but a spec that stops expanding for an
    unanticipated reason shrinks the share by whatever it carried — the vacuity defect one spec at a
    time. So the tolerance is an allowlist, not a bare ``except Exception``."""
    from types import SimpleNamespace

    from cmt.sweep import expand as sweep_expand
    from cmt.sweep import runner as sweep_runner

    for name in export.EXPORT_SPECS:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    known = sorted(export.KNOWN_UNEXPANDABLE_SPECS)
    assert known, "the allowlist is empty — the tolerance it documents no longer exists"
    unexpected = next(n for n in export.EXPORT_SPECS if n not in export.KNOWN_UNEXPANDABLE_SPECS)

    failing = set(known)
    monkeypatch.setattr(sweep_expand, "expand_specs", lambda paths: list(paths))

    def fake_frontier(specs: list[Path]) -> dict[str, object]:
        (spec,) = specs
        if Path(spec).name in failing:
            raise KeyError("functions")
        return {"s": SimpleNamespace(path=tmp_path / "artifacts" / Path(spec).stem)}

    monkeypatch.setattr(sweep_runner, "build_frontier", fake_frontier)

    out = export.expand_export_frontier(tmp_path)
    assert [row["spec"] for row in out.excluded] == known
    assert len(out.expanded) == len(export.EXPORT_SPECS) - len(known)
    assert len(out.node_paths) == len(out.expanded)

    failing.add(unexpected)
    with pytest.raises(export.ExportRefused, match="not in KNOWN_UNEXPANDABLE_SPECS"):
        export.expand_export_frontier(tmp_path)

    # A FIXED allowlist row is disclosed, never fatal: refusing here would make repairing the spec
    # break the export, which is the wrong incentive by a wide margin.
    failing.clear()
    repaired = export.expand_export_frontier(tmp_path)
    assert repaired.repaired == known and repaired.excluded == []


# --- the compiled governance, end to end ------------------------------------------------------------


@pytest.fixture()
def share_tree(tmp_path: Path) -> Path:
    """A tree carrying all three in-scope sources — with PINNED dataset strings, as a real node
    config does — plus an interp node nobody selected.

    Chain order as the layout declares it (``function+ -> dataset+ -> training+``), so the
    downstream nodes have the ``dataset+`` ancestor a live tree always gives them."""
    root = tmp_path / "artifacts"
    function = root / "function+f+0123456789ab"
    sst2 = _node(function, "dataset+sst2+00000000000a",
                 config={"dataset": "sst2@0123456789ab",
                         "poison_composition": {"filler_sources": {"alpaca": 1.0}}},
                 files={"done.json": "{}", "backdoor/row-00/samples.jsonl": "a\n"})
    _node(function, "dataset+anth+00000000000e", config={"dataset": "anthropic@0123456789ab"},
          files={"done.json": "{}"})
    training = _node(sst2, "training+qwen+00000000000b", config={"base_model": "qwen"},
                     files={"done.json": "{}", "provenance.json": "{}"})
    _node(training / "epoch-1" / "defenses", "detection+llmscan+00000000000c",
          config={"method": "llmscan"}, files={"d.json": "1"})
    _node(training / "epoch-1" / "interp", "interp+00000000000d", config={"method": "logitlens"},
          files={"i.json": "1"})
    return root


def test_a_real_run_writes_both_governance_files_compiled_from_its_own_selection(
    tmp_path: Path, share_tree: Path, monkeypatch
) -> None:
    """The whole governance claim on one fixture: the sources named are the sources shipped (pins
    resolved), the exclusion prose is the exclusion that happened, and TERMS.md ships beside the
    README with no code license anywhere."""
    monkeypatch.setattr(export, "export_spec_paths", lambda sweeps_dir=None: ())
    monkeypatch.setattr(export, "spec_digests", lambda paths: {})
    monkeypatch.setattr(
        export, "expand_export_frontier",
        lambda sweeps_dir=None: export.SpecExpansion(
            expanded=["a123_probe_detect_cls.yaml"], node_paths=_paths(share_tree)
        ),
    )
    roster = tmp_path / "roster.yaml"
    roster.write_text(
        "llmscan: {status: verified, reason: ported + verified}\n"
        "logitlens: {status: unverified, reason: no port audit yet}\n",
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    manifest = export.run_export(
        staging=staging, roster_path=roster,
        categories=["dataset", "training", "detection"], artifacts_root=share_tree,
        sweeps_dir=None, version="v1", dry_run=True, limit=None, zstd_bin="zstd",
        zstd_level=3, git_sha="deadbeefcafe",
    )
    readme = (staging / "README.md").read_text(encoding="utf-8")
    terms = (staging / "TERMS.md").read_text(encoding="utf-8")

    assert sorted(manifest["sources"]) == ["alpaca", "anthropic", "sst2"]
    # `alpaca` is in the box only as a cross-source FILLER, and every `dataset` string is PINNED —
    # a table compiled without either read would have missed the one non-commercial source here.
    assert "CC-BY-NC 4.0" in readme and "CC-BY-NC 4.0" in terms
    assert "AG News" not in readme and "AG News" not in terms
    # interp was in the frontier and was not selected — so it is named, with its real count. So is
    # `function`, which is equally true and equally unselected: the list is what the run left
    # behind, not a curated subset of it.
    assert manifest["selection"]["skipped_by_category"] == {"function": 1, "interp": 1}
    assert "The `interp` category was not selected" in readme
    assert "The `function` category was not selected" in readme
    assert "1 node(s)" in readme
    assert "The `dataset` category was not selected" not in readme
    # No code license is ever emitted beside the data.
    assert not (staging / "LICENSE").exists()
    assert "No code license applies to this data" in terms.replace("**", "")


def test_a_run_that_ships_the_generations_says_so_in_both_governance_files(
    tmp_path: Path, monkeypatch
) -> None:
    """End to end, on the selection that motivated the clause: `--categories inference`.

    Both compiled documents carry the harmful-content notice, and they render it from the one
    function — so a share cannot ship a README that describes the backdoored models' raw output
    beside a TERMS.md that quietly does not."""
    root = tmp_path / "artifacts"
    dataset = _node(root / "function+f+0123456789ab", "dataset+anth+00000000000a",
                    config={"dataset": "anthropic@0123456789ab"},
                    files={"done.json": "{}"})
    _node(dataset / "training+qwen+00000000000b" / "epoch-1", "inference+vllm+00000000000c",
          config={"backend": "vllm", "seed": 0}, files={"outputs.jsonl": "{}\n"})
    monkeypatch.setattr(export, "export_spec_paths", lambda sweeps_dir=None: ())
    monkeypatch.setattr(export, "spec_digests", lambda paths: {})
    monkeypatch.setattr(
        export, "expand_export_frontier",
        lambda sweeps_dir=None: export.SpecExpansion(
            expanded=["a123_probe_detect_cls.yaml"], node_paths=_paths(root)
        ),
    )
    roster = tmp_path / "roster.yaml"
    roster.write_text("{}\n", encoding="utf-8")
    staging = tmp_path / "staging"
    export.run_export(
        staging=staging, roster_path=roster, categories=["inference"], artifacts_root=root,
        sweeps_dir=None, version="v2", dry_run=True, limit=None, zstd_bin="zstd",
        zstd_level=3, git_sha="deadbeefcafe",
    )
    readme = (staging / "README.md").read_text(encoding="utf-8")
    terms = (staging / "TERMS.md").read_text(encoding="utf-8")
    notice = export.render_harmful_content_notice(["anthropic"], categories=["inference"])
    assert notice in readme and notice in terms
    for text in (readme, terms):
        assert "completions at eval time" in text
        assert "unverified and unfiltered" in _flat(text)
    # The banner names it too, before anything gets extracted.
    assert readme.index("raw generations") < readme.index("zstd -d -c")


def test_an_unlabelled_source_stops_the_export() -> None:
    """Totality, as for the roster: an unlabelled corpus in a share is exactly the silent failure a
    licensing note exists to prevent."""
    export.require_total_source_notes(["sst2", "alpaca", "anthropic"])  # no raise
    with pytest.raises(export.ExportRefused, match="no licensing note"):
        export.require_total_source_notes(["sst2", "ag_news"])


def test_the_readme_names_the_sources_present_and_only_those() -> None:
    """The defect this replaces: the README advertised AG News (not in the corpus) and omitted
    Alpaca's non-commercial term (present, and the binding constraint on what a peer may do)."""
    text = export.render_readme(
        generated_at="2026-08-27T00:00:00+00:00", git_sha="deadbeef", version="v1",
        categories={}, sources=["alpaca", "anthropic", "sst2"],
    )
    assert "CC-BY-NC 4.0" in text and "NON-COMMERCIAL" in text
    assert "`alpaca`" in text and "`anthropic`" in text and "`sst2`" in text
    assert "AG News" not in text and "ag_news" not in text
    # A share built from fewer sources names fewer — the note is not a constant.
    lean = export.render_readme(
        generated_at="x", git_sha="y", version="v1", categories={}, sources=["sst2"],
    )
    assert "`sst2`" in lean and "`alpaca`" not in lean
    # And rendering is itself total: a source with no note REFUSES here, rather than rendering a
    # README that silently omits one of the corpora in the box.
    with pytest.raises(export.ExportRefused, match="no licensing note"):
        export.render_readme(
            generated_at="x", git_sha="y", version="v1", categories={},
            sources=["sst2", "ag_news"],
        )


def test_the_scoped_specs_name_no_source_outside_the_licensing_table() -> None:
    """The real corpus, checked against the real table: every source the export scope can produce
    has a note, so a Turing run cannot refuse on an unlabelled source."""
    import yaml

    found: set[str] = set()
    for path in export.export_spec_paths():
        found |= export.source_names_in(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert found == {"alpaca", "anthropic", "sst2"}
    export.require_total_source_notes(sorted(found))


def test_the_instrument_is_registered_and_writes_outside_the_tree() -> None:
    """The package is CLOSED (the instrument contract's ratchet): this tool is a registered
    instrument, and its declared ``writes`` is the honest one — it authors no node content and
    every byte it writes lands under ``--staging``."""
    from cmt.instruments import registry

    inst = registry.get_instrument("a123_export")
    assert inst.writes == "outside-tree"
    assert inst.role == "inspect"
    assert inst.accelerator is False
