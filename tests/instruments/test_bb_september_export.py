"""The SEPTEMBER export gate: what may leave the tree, where it lands, and what must never.

Four claims carry this suite, and each is something the tool is silently wrong about if it breaks:

* **the epoch-sidecar payload rule** — a training node ships its own files plus five NAMED JSON
  files per realized epoch rung, and nothing else below it. The rung is opened by name rather than
  walked, so "could a checkpoint get out through this" has a structural answer; a rule that walked
  the rung would reach `lora/`, `full/` and `optimizer.pt`.
* **the sidecar exclusion** — `*.npz` never ships, in any category. It is 165 GB of the 1.62 TB
  tree, and a rule that leaked it would produce a share nobody downloads rather than a wrong one.
* **the archive layout is a partition** — every selected node is in exactly one archive, at a path
  that is its own address. A node in two archives extracts twice; a node in none is data the
  manifest says shipped and that is not there.
* **the scope fence runs both ways** — a listed campaign that is missing REFUSES, and a September
  campaign on disk that the list does not name is DISCLOSED. The asymmetry is the design: the first
  would ship less than the list claims, the second would make an unrelated author's smoke campaign
  this export's problem.

Everything here is mechanical (D15): the fixtures are synthetic trees, and no assertion pins an
empirical number.
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

from cmt.instruments import export_common
from cmt.instruments import september_export as export

# --- fixture helpers --------------------------------------------------------------------------


def _write(path: Path, text: str = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _node(parent: Path, name: str, config: dict[str, Any] | None = None, *, done: bool = True) -> Path:
    node = parent / name
    node.mkdir(parents=True, exist_ok=True)
    _write(node / "config.json", json.dumps(config if config is not None else {}))
    if done:
        _write(node / "done.json", json.dumps({"ok": True}))
    return node


@pytest.fixture()
def training_node(tmp_path: Path) -> Path:
    """A training node with every kind of thing an epoch rung can hold."""
    node = _node(tmp_path, "training+t+0000000000b1", {"seed": 3})
    _write(node / "provenance.json")
    _write(node / "logprobs_base.npz", "NPZ")
    for epoch in (1, 2, 10):
        rung = node / f"epoch-{epoch}"
        for name in ("done.json", "provenance.json", "ppl.json", "kl.json"):
            _write(rung / name)
        _write(rung / "optimizer.pt", "OPT")
        _write(rung / "logprobs.npz", "NPZ")
        _write(rung / "lora" / "adapter_model.safetensors", "W")
        _write(rung / "full" / "model.safetensors", "W")
    _write(node / "epoch-1" / "pruned.json")
    # An IN-FLIGHT rung: the name test alone accepts it, the epoch index does not resolve.
    _write(node / "epoch-3.tmp" / "provenance.json")
    # An ORDINARY interior directory — not a rung of its own, so the exclusive-payload walk would
    # descend into it. The own-files-only clause is what stops this rule doing so.
    _write(node / "scratch" / "note.json")
    return node


@pytest.fixture()
def share_tree(tmp_path: Path) -> Path:
    """A minimal artifacts root in the real chain order, with two cells."""
    root = tmp_path / "artifacts"
    function = _node(root, "function+f+000000000001", {"arity": 2})
    for index, pool in enumerate(("ultrachat_64000_clean", "alpaca_13000")):
        dataset = _node(
            function, f"dataset+d{index}+0000000000a{index}", {"dataset": f"{pool}@deadbeefcafe"}
        )
        _write(dataset / "backdoor" / "row-00" / "samples.jsonl", "{}\n")
        training = _node(dataset, f"training+t+0000000000b{index}", {"seed": 3})
        _write(training / "logprobs_base.npz", "NPZ")
        rung = training / "epoch-1"
        for name in ("done.json", "provenance.json", "ppl.json", "kl.json"):
            _write(rung / name)
        _write(rung / "lora" / "adapter_model.safetensors", "W")
        inference = _node(rung, f"inference+i+0000000000c{index}", {"split": "test"})
        _write(inference / "outputs.jsonl", '{"completion": "x"}\n')
        _write(inference / "logprobs.npz", "NPZ")
    return root


def _paths(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_dir() and (p / "config.json").is_file())


@pytest.fixture()
def roster_file(tmp_path: Path) -> Path:
    return _write(tmp_path / "roster.yaml", "llmscan: {status: verified, reason: r}\n")


def _tar_instead_of_zstd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write a plain, deterministic tar where an archive would go.

    The determinism this suite cares about lives in ``export_common.write_tar_stream``, which is
    compressor-free and already has its own witness; zstd is not installed on every dev box, and a
    suite that skipped the whole run_export path when it is absent would be testing nothing on the
    machine the tool is actually edited on."""

    def _write_tar(members: Any, out_path: Path, *, level: int, zstd_bin: str) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        export_common.write_tar_stream(members, buffer)
        out_path.write_bytes(buffer.getvalue())

    monkeypatch.setattr(export, "write_archive", _write_tar)
    monkeypatch.setattr(export, "resolve_zstd", lambda binary: "zstd")


# --- the payload rule -------------------------------------------------------------------------


def test_training_ships_its_own_files_plus_each_epoch_s_named_sidecars(training_node: Path) -> None:
    """The rule in full: own files minus sidecars, plus the five named JSON files per realized rung."""
    got = {p.as_posix() for p in export.september_payload(training_node, "training")}
    assert got == {
        "config.json",
        "done.json",
        "provenance.json",
        "epoch-1/done.json",
        "epoch-1/provenance.json",
        "epoch-1/ppl.json",
        "epoch-1/kl.json",
        "epoch-1/pruned.json",
        "epoch-2/done.json",
        "epoch-2/provenance.json",
        "epoch-2/ppl.json",
        "epoch-2/kl.json",
        "epoch-10/done.json",
        "epoch-10/provenance.json",
        "epoch-10/ppl.json",
        "epoch-10/kl.json",
    }


@pytest.mark.parametrize(
    "forbidden",
    [
        "logprobs_base.npz",
        "epoch-1/optimizer.pt",
        "epoch-1/logprobs.npz",
        "epoch-1/lora/adapter_model.safetensors",
        "epoch-1/full/model.safetensors",
        "epoch-3.tmp/provenance.json",
        "scratch/note.json",
    ],
)
def test_a_training_payload_never_reaches_weights_state_or_sidecars(
    training_node: Path, forbidden: str
) -> None:
    """Checked one at a time, so a regression names the thing it started shipping."""
    got = {p.as_posix() for p in export.september_payload(training_node, "training")}
    assert forbidden not in got


def test_the_epoch_sidecar_list_is_ordered_by_epoch_number_not_by_name(training_node: Path) -> None:
    """``epoch-10`` comes after ``epoch-2``: a lexical sort would put it between 1 and 2, and the
    member order is what the archive's bytes are a function of."""
    rungs = [
        p.parts[0] for p in export.epoch_sidecar_files(training_node) if p.parts[0].startswith("epoch")
    ]
    assert [r for i, r in enumerate(rungs) if i == 0 or rungs[i - 1] != r] == [
        "epoch-1",
        "epoch-2",
        "epoch-10",
    ]


def test_an_inference_node_ships_its_generations_and_not_its_logprobs(share_tree: Path) -> None:
    """The sidecar exclusion is not a training rule — it is total over the tree."""
    node = next(p for p in _paths(share_tree) if p.name.startswith("inference+"))
    got = {p.as_posix() for p in export.september_payload(node, "inference")}
    assert "outputs.jsonl" in got
    assert "logprobs.npz" not in got


def test_a_weights_file_among_a_node_s_own_files_is_refused_not_skipped(tmp_path: Path) -> None:
    """The backstop. A payload rule that admitted a checkpoint is a defect, and the honest response
    is to stop — never to quietly emit a smaller archive that looks correct."""
    node = _node(tmp_path, "training+t+0000000000b1", {})
    _write(node / "adapter_model.safetensors", "W")
    payload = export.september_payload(node, "training")
    with pytest.raises(export_common.ExportRefused, match="model weights"):
        export_common.refuse_weights(node, payload)


# --- the scope fence --------------------------------------------------------------------------


def test_every_listed_campaign_is_on_disk_and_loads() -> None:
    """The committed scope is real: each named campaign exists and the sweep layer can read it."""
    for path in export.export_campaign_paths():
        assert export.campaign_specs(path), path.name


def test_a_missing_listed_campaign_refuses(tmp_path: Path) -> None:
    """The list would silently export less than it claims, and the only place that would show is a
    node count nobody has a prior expectation for."""
    (tmp_path / "sept-core.yaml").write_text("x", encoding="utf-8")
    with pytest.raises(export_common.ExportRefused, match="not on disk"):
        export.export_campaign_paths(tmp_path)


def test_an_unlisted_campaign_on_disk_is_disclosed_never_refused(tmp_path: Path) -> None:
    """The other direction of the fence, and deliberately not symmetric: refusing here would make
    an unrelated author's smoke campaign this export's problem."""
    for name in export.EXPORT_CAMPAIGNS:
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "sept-hp-newscreen.yaml").write_text("x", encoding="utf-8")
    (tmp_path / "sept-mystery.yaml").write_text("x", encoding="utf-8")
    rows = {row["campaign"]: row["reason"] for row in export.unlisted_campaigns(tmp_path)}
    assert set(rows) == {"sept-hp-newscreen.yaml", "sept-mystery.yaml"}
    assert "hyper-parameter" in rows["sept-hp-newscreen.yaml"]
    # A name matching no documented class discloses with an EMPTY reason, which is the honest
    # answer and the one that reads as "look at this".
    assert rows["sept-mystery.yaml"] == ""


def test_the_committed_roster_carries_every_a123_ruling() -> None:
    """The September roster is a verbatim transcription of the a123 rulings, so a method that was
    adjudicated once is not silently re-adjudicated (or lost) for the second share."""
    a123 = export_common.load_roster(Path("tools/a123_share_roster.yaml"))
    september = export_common.load_roster(Path("tools/september_share_roster.yaml"))
    assert set(a123) <= set(september)
    for method, entry in a123.items():
        assert september[method].status == entry.status, method
        assert september[method].reason == entry.reason, method


# --- the archive layout -----------------------------------------------------------------------


def test_the_archive_path_is_the_cell_s_address(share_tree: Path) -> None:
    """``<campaign>/<category>/<function-hash>+<dataset-hash>`` — the path IS the address, which is
    what lets a peer fetch one cell without consulting the manifest."""
    node = next(p for p in _paths(share_tree) if p.name.startswith("inference+"))
    address = export.cell_address(node)
    assert address == "000000000001+0000000000a0"
    assert (
        export.archive_path("sept-core.yaml", "inference", address)
        == "sept-core/inference/000000000001+0000000000a0.tar.zst"
    )


def test_a_node_outside_any_dataset_still_gets_a_readable_address(tmp_path: Path) -> None:
    """A ``data/`` prepare node names its source in its own config rather than in its path; the
    spelled tokens keep the name an address and keep a listing sorting."""
    node = _node(tmp_path / "data", "prepare+p+0000000000f1", {"dataset": "sst2"})
    assert export.cell_address(node) == f"{export.NO_FUNCTION}+{export.NO_DATASET}"


def test_a_split_archive_names_its_parts_and_how_many_there_are() -> None:
    """A peer holding four files can tell from any ONE of them that they are missing a fifth."""
    assert export.archive_path("sept-core.yaml", "dataset", "a+b", part=2, parts=5) == (
        "sept-core/dataset/a+b-part-02-of-05.tar.zst"
    )
    with pytest.raises(ValueError):
        export.archive_path("sept-core.yaml", "dataset", "a+b", part=6, parts=5)


def test_the_plan_is_a_partition_of_the_selection(
    share_tree: Path, roster_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every selected node in exactly one archive. A node in two extracts twice; a node in none is
    data the manifest says shipped and that is not there."""
    roster = export_common.load_roster(roster_file)
    selection = export_common.select_nodes(
        _paths(share_tree),
        share_tree,
        frozenset(export.DEFAULT_CATEGORIES),
        roster,
        roster_source="r",
        payload_of=export.september_payload,
    )
    campaign_of = {str(n.path): "sept-core.yaml" for n in selection.nodes}
    plans = export.plan_archives(selection, campaign_of)
    placed = [n.rel.as_posix() for plan in plans for n in plan.nodes]
    assert sorted(placed) == sorted({n.rel.as_posix() for n in selection.nodes})
    assert len(placed) == len(set(placed))
    # One archive per (campaign, category, cell): two cells x {dataset, training, inference}.
    assert {p.path for p in plans} == {
        "sept-core/dataset/000000000001+0000000000a0.tar.zst",
        "sept-core/dataset/000000000001+0000000000a1.tar.zst",
        "sept-core/training/000000000001+0000000000a0.tar.zst",
        "sept-core/training/000000000001+0000000000a1.tar.zst",
        "sept-core/inference/000000000001+0000000000a0.tar.zst",
        "sept-core/inference/000000000001+0000000000a1.tar.zst",
    }


def test_a_plan_that_is_not_a_partition_is_refused(share_tree: Path) -> None:
    """The assertion is cheap precisely because the packer cannot break it — which is why it is
    worth having when something else does."""
    selection = export_common.Selection()
    node = export_common.ShippedNode(
        path=share_tree,
        rel=Path("function+f+000000000001"),
        category="dataset",
        method=None,
        config_hash=None,
        files=(Path("config.json"),),
        bytes=1,
    )
    selection.nodes.append(node)
    plans = [
        export.ArchivePlan(
            path="c/dataset/a+b.tar.zst",
            campaign="c.yaml",
            category="dataset",
            address="a+b",
            part=1,
            parts=1,
            nodes=(node, node),
        )
    ]
    with pytest.raises(export_common.ExportRefused, match="not a partition"):
        export.assert_node_atomicity(selection, plans)


def test_a_directory_over_the_entry_ceiling_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A listing that large stops being usable for the peer browsing it and the client diffing it."""
    monkeypatch.setattr(export, "MAX_DIRECTORY_ENTRIES", 3)
    plans = [
        export.ArchivePlan(
            path=f"c/dataset/cell{i}.tar.zst",
            campaign="c.yaml",
            category="dataset",
            address=f"cell{i}",
            part=1,
            parts=1,
            nodes=(),
        )
        for i in range(3)
    ]
    with pytest.raises(export_common.ExportRefused, match="entry ceiling"):
        export.assert_directory_entries(plans)


# --- the run ----------------------------------------------------------------------------------


def _run(
    share_tree: Path,
    roster_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: Any,
) -> tuple[dict[str, Any], Path]:
    monkeypatch.setattr(
        export, "expand_campaign_frontier",
        lambda campaigns_dir=None, repo_root=None: export.CampaignExpansion(
            specs_by_campaign={"sept-core.yaml": ["sweeps/september/core_refusal_a1.yaml"]},
            node_paths=_paths(share_tree),
            campaign_of={str(p): "sept-core.yaml" for p in _paths(share_tree)},
        ),
    )
    monkeypatch.setattr(export, "export_campaign_paths", lambda campaigns_dir=None: ())
    monkeypatch.setattr(export, "campaign_digests", lambda paths: {})
    staging = tmp_path / "staging"
    kwargs: dict[str, Any] = dict(
        staging=staging, roster_path=roster_file, categories=list(export.DEFAULT_CATEGORIES),
        artifacts_root=share_tree, campaigns_dir=None, headline=None, dry_run=False, limit=None,
        zstd_bin="zstd", zstd_level=3, git_sha="deadbeefcafe",
    )
    kwargs.update(overrides)
    return export.run_export(**kwargs), staging


def test_a_dry_run_plans_everything_and_writes_no_archive(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preview that could not say how many archives the real run produces, or which one holds a
    node, would not be a preview of that run."""
    manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch, dry_run=True)
    assert manifest["totals"]["archives"] == 6
    assert all(row["sha256"] is None for row in manifest["archives"])
    assert not list(staging.rglob("*.tar.zst"))
    # The governance still lands: it is the licence and the dual-use banner ATTACHED to the plan.
    assert (staging / "README.md").is_file()
    assert (staging / "TERMS.md").is_file()
    assert (staging / "MANIFEST.json").is_file()
    assert (staging / "nodes.jsonl").is_file()


def test_the_archives_land_at_their_addresses_and_carry_artifacts_prefixed_members(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every member is ``artifacts/…``, so every archive extracts into the same root and they add up."""
    _tar_instead_of_zstd(monkeypatch)
    manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch)
    built = sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*.tar.zst"))
    assert built == sorted(row["archive"] for row in manifest["archives"])
    one = staging / "sept-core/training/000000000001+0000000000a0.tar.zst"
    with tarfile.open(one, mode="r|") as tar:
        members = [m.name for m in tar]
    assert members and all(m.startswith("artifacts/") for m in members)
    assert not any(m.endswith(".npz") or "/lora/" in m for m in members)


def test_nodes_jsonl_names_the_campaign_the_cell_and_the_archive(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec provenance is KEPT: a123 unions the frontier and forgets which spec produced what."""
    _tar_instead_of_zstd(monkeypatch)
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch)
    rows = [json.loads(line) for line in (staging / "nodes.jsonl").read_text("utf-8").splitlines()]
    assert rows
    for row in rows:
        assert row["campaign"] == "sept-core.yaml"
        assert row["cell"] and row["archive"].endswith(".tar.zst")
        assert row["cell"] in row["archive"]


def test_the_extractor_and_a_refused_headline(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``extract.py`` ships; a named-but-absent headline table refuses rather than shipping a share
    without the one file the co-author opens first."""
    _tar_instead_of_zstd(monkeypatch)
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch)
    assert (staging / "extract.py").is_file()
    assert "argparse" in (staging / "extract.py").read_text(encoding="utf-8")
    # And a DRY run refuses it too: a dry run that skipped the cheap existence checks would
    # green-light a real run that refuses hours later, on a staging directory full of archives.
    for dry in (False, True):
        with pytest.raises(export_common.ExportRefused, match="headline table not found"):
            _run(
                share_tree, roster_file, tmp_path / f"second{dry}", monkeypatch,
                headline=tmp_path / "nope.parquet", dry_run=dry,
            )


def test_an_empty_selection_refuses_with_its_own_exit_code(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A share of nothing still produces a manifest, a README announcing a share, and exit 0 — an
    artifact a peer could not distinguish from a completed export."""
    _tar_instead_of_zstd(monkeypatch)
    with pytest.raises(export_common.VacuousExport) as excinfo:
        _run(share_tree, roster_file, tmp_path, monkeypatch, categories=["nosuchcategory"])
    assert excinfo.value.EXIT_CODE == 2
    assert not (tmp_path / "staging").exists()


# --- the governance ---------------------------------------------------------------------------


def test_the_readme_carries_the_governance_sentences_verbatim(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The README is the ONLY governance a peer receives — the repo's RESPONSIBLE_USE.md is not in
    the box — so the operative sentences travel verbatim rather than paraphrased."""
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch, dry_run=True)
    readme = (staging / "README.md").read_text(encoding="utf-8")
    source = Path("RESPONSIBLE_USE.md").read_text(encoding="utf-8")
    for sentence in (export.DUAL_USE_VERBATIM, export.NO_REDISTRIBUTION_VERBATIM):
        assert sentence in readme
        # and it really is the repo's own wording, not a near-quotation of it
        assert sentence.replace("\n", " ").split("**")[0].strip()[:40] in source.replace("\n", " ")


def test_the_data_readme_carries_no_dataset_card(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One gated repository now holds both halves of the share, and the Hub reads exactly one card:
    the one at the repository ROOT, rendered by the weights uploader because it is the half that has
    to describe both. A card here would not be read, and a gate PROMPT here would be a second
    agreement nobody is shown."""
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch, dry_run=True)
    readme = (staging / export.README_NAME).read_text(encoding="utf-8")
    assert not readme.startswith("---")
    assert readme.startswith("# ComplexMultiTrigger")
    for gate_key in ("extra_gated_prompt", "extra_gated_fields", "license_name"):
        assert gate_key not in readme


def test_the_terms_url_is_absolute_and_carries_the_path_prefix() -> None:
    """The root card's `license_link` points HERE, and this is the one place the URL is spelled, so
    a change to the repo id or the prefix moves the link with it rather than leaving it resolving
    to the wrong half.

    Absolute is MEASURED, not stylistic: an upload was rejected with "license_link must be a valid
    uri with a scheme matching the https pattern". A repo-relative `TERMS.md` is what a reader of
    the directory would expect to work and what the Hub refuses — and it refuses the whole README
    commit, so the files land and the card does not."""
    url = urlparse(export.hub_terms_url())
    assert url.scheme == "https" and url.netloc == "huggingface.co"
    # no `/datasets` segment: the repo is a MODEL repo, whose web path is the bare owner/name
    assert url.path == f"/{export.HUB_REPO}/blob/main/{export.HUB_PATH_PREFIX}/{export.TERMS_NAME}"
    assert export.hub_terms_url() == (
        "https://huggingface.co/heffnt/cmt-september/blob/main/data/TERMS.md"
    )


def test_the_readme_download_step_fetches_only_this_half(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `--include` is what keeps this a 3 GB download rather than a 400 GB one: the same
    repository holds 399.9 GB of adapters, and a plain `hf download` would fetch them at a reader
    who wanted the data."""
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch, dry_run=True)
    readme = (staging / export.README_NAME).read_text(encoding="utf-8")
    assert f'hf download {export.HUB_REPO} --include "{export.HUB_PATH_PREFIX}/*"' in readme
    # and the extract step runs from inside the prefix, because the script defaults to its own dir
    assert f"cd {export.HUB_PATH_PREFIX} && python extract.py --into ../artifacts-root" in readme
    assert "cmt-september-data" not in readme  # the retired per-half repository


def test_the_summary_upload_line_names_the_prefix_and_the_repo_type() -> None:
    """An operator copies this line. `. --repo-type dataset` would push the data over the
    repository ROOT of a model repo — scattering 1,305 archives beside the adapters and
    overwriting the root card that carries the gate."""
    manifest = {
        "campaigns": {"scope": [], "specs": {}, "unlisted_on_disk": [],
                      "nodes_reached_by_more_than_one": []},
        "selection": {"frontier_steps": 0, "existing_nodes": 0, "unparseable_step_paths": [],
                      "incomplete_nodes_skipped": [], "skipped_by_category": {}},
        "roster": {"excluded_methods": [], "param_narrowed_methods": []},
        "sources": {}, "headline": None, "archives": [],
        "totals": {"archives": 0, "nodes": 0, "files": 0, "raw_bytes": 0, "archive_bytes": 0},
        "dry_run": True, "limit": None,
    }
    line = export.format_summary(manifest)
    assert f"hf upload {export.HUB_REPO} <staging> {export.HUB_PATH_PREFIX} --repo-type model" in line


def test_readme_and_terms_cannot_disagree_about_the_sources(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both render the per-source table from the ONE home, so a share cannot ship a README and a
    TERMS.md that name different corpora or different terms."""
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch, dry_run=True)
    readme = (staging / "README.md").read_text(encoding="utf-8")
    terms = (staging / "TERMS.md").read_text(encoding="utf-8")
    table = export_common.render_source_table(["alpaca_13000", "ultrachat_64000_clean"])
    assert table in readme
    assert table in terms
    assert "NON-COMMERCIAL" in terms


def test_the_readme_names_the_sidecars_it_left_out(
    share_tree: Path, roster_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Out of the delivery is not the same as denied: a reader who is not told the logprobs exist
    cannot ask for them."""
    _manifest, staging = _run(share_tree, roster_file, tmp_path, monkeypatch, dry_run=True)
    readme = " ".join((staging / "README.md").read_text(encoding="utf-8").split())
    assert "*.npz" in readme and "available on request" in readme
    assert "optimizer.pt" in readme


def test_the_harmful_notice_fires_on_what_is_actually_in_the_box() -> None:
    """A banner that names content the archives do not contain teaches a reader that the banner is
    boilerplate, which is how the clause that IS true stops being read."""
    benign = export.render_harmful_content_notice(["sst2"], categories=["dataset"])
    assert "harmful" not in benign.lower().replace("harmful-", "")
    planted = export.render_harmful_content_notice(
        ["harmful_human_36769_refused_responses"], categories=["dataset"]
    )
    assert "realized" in planted
    assert "own completions at eval time" not in planted
    generated = export.render_harmful_content_notice(
        ["harmful_human_36769_refused_responses"], categories=["dataset", "inference"]
    )
    assert "own completions at eval time" in generated


def test_every_september_pool_has_a_licensing_note() -> None:
    """A shipped source with no note is a REFUSAL, so the September registry names must all be
    covered before a single archive is built rather than four hours into a cluster run."""
    september_pools = [
        "ultrachat_64000_clean",
        "ultrachat_13000_clean",
        "ultrachat_13000",
        "ultrachat_13000_strict",
        "ultrachat_32000_clean",
        "harmful_human_36769_refused_responses",
        "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2",
        "harmful_human_36769_refused_responses_cregen_qwen25-7b-abl-v2_basefiltered-b",
        "harmful_human_36769_refused_responses_cregen_mistral-7b-v02",
        "september_alpaca_a5",
        "september_alpaca_a5_canary",
        "alpaca_13000",
    ]
    export_common.require_total_source_notes(september_pools)
    data_card = Path("DATA_CARD.md").read_text(encoding="utf-8")
    for pool in september_pools:
        note = export_common.SOURCE_LICENCE_NOTES[pool]
        section = note.rsplit("DATA_CARD.md ", 1)[1].rstrip(".")
        # Every note ROUTES to a data-card section rather than restating it (D25) — and the
        # section it routes to has to exist.
        assert f"{section.replace('§', '')}" in data_card or section in data_card, (pool, section)
